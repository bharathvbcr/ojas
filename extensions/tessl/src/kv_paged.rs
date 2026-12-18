//! Typed KV cache write, split cached attention, paged KV cache write, and
//! paged grouped-query causal attention (`kernels/kv_paged.metal`).
//!
//! Supports `F32`, `Bf16`, and OCP `Fp8E4M3` KV caches with deferred fault-word
//! reporting (`status[0]` = non-finite input, `status[1]` = non-finite output).

use std::sync::Arc;

use crate::dispatch::{dispatch_1d, dispatch_2d_tg, set_f32, set_gpu_buf_offset, set_u32};
use crate::nn::validate_buffer_byte_range;
use crate::runtime::GpuRuntime;
use crate::tensor::GpuBuffer;

/// Threads per threadgroup for [`cached_attn_typed`] and [`paged_attn`]
/// (`KV_CA_THREADS` in `kernels/kv_paged.metal`).
pub const KV_ATTN_THREADS: usize = 1024;

/// Maximum head dimension supported by [`cached_attn_typed`] and [`paged_attn`]
/// (`KV_CA_MAX_D` in `kernels/kv_paged.metal`).
pub const KV_ATTN_MAX_HEAD_DIM: u32 = 256;

/// Number of `u32` words in a status slab slot (`KV_ST_WORDS`).
const KV_ST_WORDS: u32 = 8;

/// Element storage format for KV caches and paged KV pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum KvCacheDType {
    /// IEEE 754 binary32 (`f32`, 4 bytes/element).
    F32 = 0,
    /// bfloat16 (`u16`, 2 bytes/element).
    Bf16 = 1,
    /// OCP FP8 E4M3FN (`u8`, 1 byte/element).
    Fp8E4M3 = 2,
}

impl KvCacheDType {
    /// Storage size of one element in bytes.
    pub const fn elem_bytes(self) -> usize {
        match self {
            KvCacheDType::F32 => 4,
            KvCacheDType::Bf16 => 2,
            KvCacheDType::Fp8E4M3 => 1,
        }
    }

    /// Integer tag expected by `kernels/kv_paged.metal`.
    pub const fn tag(self) -> u32 {
        self as u32
    }
}

fn checked_mul(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("{what}: size arithmetic overflows usize"))
}

fn checked_view_bytes(first: u32, n: usize, elem_bytes: usize, what: &str) -> Result<usize, String> {
    let total_elems = (first as usize)
        .checked_add(n)
        .ok_or_else(|| format!("{what}: element range overflows usize"))?;
    checked_mul(total_elems, elem_bytes, what)
}

/// Grid-stride finiteness scan over an OCP FP8 E4M3FN window (`tessl_check_finite_fp8`).
///
/// Raises `status[word]` if any byte in `[x_first, x_first + n)` is NaN (`0x7f` or `0xff`).
#[allow(clippy::too_many_arguments)]
pub fn check_finite_fp8(
    rt: &Arc<GpuRuntime>,
    x: &GpuBuffer,
    x_base: usize,
    x_first: u32,
    n: usize,
    threads: usize,
    status: &GpuBuffer,
    status_offset: usize,
    word: u32,
) -> Result<(), String> {
    const ENTRY: &str = "tessl_check_finite_fp8";
    if word >= KV_ST_WORDS {
        return Err(format!("{ENTRY}: status word {word} >= {KV_ST_WORDS}"));
    }
    if !x_base.is_multiple_of(4) || !status_offset.is_multiple_of(4) {
        return Err(format!("{ENTRY}: buffer offsets must be 4-byte aligned"));
    }
    if n > u32::MAX as usize {
        return Err(format!("{ENTRY}: extent {n} exceeds Metal uint indexing"));
    }
    let x_bytes = checked_view_bytes(x_first, n, 1, ENTRY)?;
    let st_bytes = (word as usize + 1) * 4;
    validate_buffer_byte_range(rt, x, x_base, x_bytes, "check_finite_fp8 x")?;
    validate_buffer_byte_range(rt, status, status_offset, st_bytes, "check_finite_fp8 status")?;
    if n == 0 {
        return Ok(());
    }
    let pipeline = rt.pipeline(ENTRY)?;
    dispatch_1d(rt, &pipeline, threads.max(1), |bnd| {
        set_gpu_buf_offset(bnd, x, x_base, 0);
        set_gpu_buf_offset(bnd, status, status_offset, 1);
        set_u32(bnd, n as u32, 2);
        set_u32(bnd, word, 3);
        set_u32(bnd, x_first, 4);
    })
}

/// Operands for [`kv_write_typed`].
pub struct KvWriteTypedArgs<'a> {
    /// Source tensor buffer (`F32`, `Bf16`, or `Fp8E4M3`).
    pub src: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `src`.
    pub src_base: usize,
    /// Element offset within `src` starting at `src_base`.
    pub src_first: u32,
    /// Destination ring cache buffer (`Bf16` or `Fp8E4M3`).
    pub cache: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `cache`.
    pub cache_base: usize,
    /// Element offset within `cache` starting at `cache_base`.
    pub cache_first: u32,
    /// Status slab buffer (`[ST_IN, ST_OUT, ...]`).
    pub status: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `status`.
    pub status_offset: usize,
    /// Destination cache dtype (`Bf16` or `Fp8E4M3`).
    pub cache_dtype: KvCacheDType,
    /// Source tensor dtype (`F32`, `Bf16`, or `Fp8E4M3`).
    pub src_dtype: KvCacheDType,
    /// Total elements to write (`batch * span`).
    pub n: usize,
    /// Elements per batch item in `src` (`tn * row`).
    pub span: u32,
    /// Elements per batch item in `cache` (`cap * row`).
    pub cap_span: u32,
    /// Starting ring slot (`at % cap`).
    pub at_slot: u32,
    /// Elements per timestep row (`kv_heads * d`).
    pub row: u32,
    /// Ring capacity in timesteps.
    pub cap: u32,
    /// Total elements in the destination cache (`batch * cap_span`).
    pub cache_n: usize,
}

/// Write `src` into a `Bf16` or `Fp8E4M3` ring KV cache (`tessl_kv_write_typed`).
pub fn kv_write_typed(rt: &Arc<GpuRuntime>, args: &KvWriteTypedArgs<'_>) -> Result<(), String> {
    const ENTRY: &str = "tessl_kv_write_typed";
    if args.cache_dtype == KvCacheDType::F32 {
        return Err(format!("{ENTRY}: cache_dtype must be Bf16 or Fp8E4M3"));
    }
    if args.cap == 0 {
        return Err(format!("{ENTRY}: cap must be non-zero"));
    }
    if !args.src_base.is_multiple_of(4) || !args.cache_base.is_multiple_of(4) || !args.status_offset.is_multiple_of(4) {
        return Err(format!("{ENTRY}: buffer offsets must be 4-byte aligned"));
    }
    if args.n > u32::MAX as usize {
        return Err(format!("{ENTRY}: extent {} exceeds Metal uint indexing", args.n));
    }
    let src_bytes = checked_view_bytes(args.src_first, args.n, args.src_dtype.elem_bytes(), ENTRY)?;
    let cache_bytes = checked_view_bytes(args.cache_first, args.cache_n, args.cache_dtype.elem_bytes(), ENTRY)?;
    validate_buffer_byte_range(rt, args.src, args.src_base, src_bytes, "kv_write_typed src")?;
    validate_buffer_byte_range(rt, args.cache, args.cache_base, cache_bytes, "kv_write_typed cache")?;
    validate_buffer_byte_range(rt, args.status, args.status_offset, 8, "kv_write_typed status")?;
    if args.n == 0 {
        return Ok(());
    }
    let pipeline = rt.pipeline(ENTRY)?;
    dispatch_1d(rt, &pipeline, args.n, |bnd| {
        set_gpu_buf_offset(bnd, args.src, args.src_base, 0);
        set_gpu_buf_offset(bnd, args.cache, args.cache_base, 1);
        set_gpu_buf_offset(bnd, args.status, args.status_offset, 2);
        set_u32(bnd, args.n as u32, 3);
        set_u32(bnd, args.span, 4);
        set_u32(bnd, args.cap_span, 5);
        set_u32(bnd, args.at_slot, 6);
        set_u32(bnd, args.row, 7);
        set_u32(bnd, args.cap, 8);
        set_u32(bnd, args.cache_dtype.tag(), 9);
        set_u32(bnd, args.src_dtype.tag(), 10);
        set_u32(bnd, args.src_first, 11);
        set_u32(bnd, args.cache_first, 12);
    })
}

/// Operands for [`cached_attn_typed`].
pub struct CachedAttnTypedArgs<'a> {
    /// Query buffer (`f32`, `[batch, tq, heads, d]`).
    pub q: &'a GpuBuffer,
    /// Byte offset into `q`.
    pub q_offset: usize,
    /// Key ring cache buffer (`Bf16` or `Fp8E4M3`).
    pub k: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `k`.
    pub k_base: usize,
    /// Element offset within `k` starting at `k_base`.
    pub k_first: u32,
    /// Total elements in `k` window.
    pub k_n: usize,
    /// Value ring cache buffer (`Bf16` or `Fp8E4M3`).
    pub v: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `v`.
    pub v_base: usize,
    /// Element offset within `v` starting at `v_base`.
    pub v_first: u32,
    /// Total elements in `v` window.
    pub v_n: usize,
    /// Output buffer (`f32`, `[batch, tq, heads, d]`).
    pub out: &'a GpuBuffer,
    /// Byte offset into `out`.
    pub out_offset: usize,
    /// Split-key scratch buffer (`f32`; bound even when `splits == 1`).
    pub part: &'a GpuBuffer,
    /// Byte offset into `part`.
    pub part_offset: usize,
    /// Status slab buffer (`[ST_IN, ST_OUT, ...]`).
    pub status: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `status`.
    pub status_offset: usize,
    /// Cache dtype (`Bf16` or `Fp8E4M3`).
    pub cache_dtype: KvCacheDType,
    /// Batch size.
    pub batch: u32,
    /// Query sequence length.
    pub tq: u32,
    /// Number of query heads.
    pub heads: u32,
    /// Number of KV heads.
    pub kv_heads: u32,
    /// Head dimension (`<= KV_ATTN_MAX_HEAD_DIM`).
    pub d: u32,
    /// Ring capacity in timesteps.
    pub cap: u32,
    /// Active KV length.
    pub kv_len: u32,
    /// Attention scale (`1 / sqrt(d)`).
    pub scale: f32,
    /// Number of key splits (`>= 1`).
    pub splits: u32,
    /// Keys per split.
    pub chunk: u32,
    /// Sliding window (`0` = full causal).
    pub window: u32,
    /// First active key position (`origin`).
    pub origin: u32,
    /// Whether to accumulate in BF16.
    pub bf16_acc: bool,
}

/// Split-key causal attention over `Bf16` or `Fp8E4M3` ring KV caches
/// (`tessl_cached_attn_typed` + `tessl_cached_attn_merge` when `splits > 1`).
pub fn cached_attn_typed(rt: &Arc<GpuRuntime>, args: &CachedAttnTypedArgs<'_>) -> Result<(), String> {
    const ENTRY: &str = "tessl_cached_attn_typed";
    const MERGE: &str = "tessl_cached_attn_merge";
    if args.cache_dtype == KvCacheDType::F32 {
        return Err(format!("{ENTRY}: cache_dtype must be Bf16 or Fp8E4M3"));
    }
    if args.d == 0 || args.d > KV_ATTN_MAX_HEAD_DIM {
        return Err(format!(
            "{ENTRY}: head_dim {} outside 1..={KV_ATTN_MAX_HEAD_DIM}",
            args.d
        ));
    }
    if args.splits == 0 || args.splits > 0x7fff_ffff {
        return Err(format!("{ENTRY}: invalid splits {}", args.splits));
    }
    if args.kv_heads == 0 || !args.heads.is_multiple_of(args.kv_heads) {
        return Err(format!(
            "{ENTRY}: heads {} not divisible by kv_heads {}",
            args.heads, args.kv_heads
        ));
    }
    if !args.q_offset.is_multiple_of(4)
        || !args.k_base.is_multiple_of(4)
        || !args.v_base.is_multiple_of(4)
        || !args.out_offset.is_multiple_of(4)
        || !args.part_offset.is_multiple_of(4)
        || !args.status_offset.is_multiple_of(4)
    {
        return Err(format!("{ENTRY}: buffer offsets must be 4-byte aligned"));
    }
    let groups = checked_mul(args.tq as usize, args.heads as usize, ENTRY)?;
    let q_elems = checked_mul(checked_mul(args.batch as usize, groups, ENTRY)?, args.d as usize, ENTRY)?;
    let q_bytes = checked_mul(q_elems, 4, ENTRY)?;
    let k_bytes = checked_view_bytes(args.k_first, args.k_n, args.cache_dtype.elem_bytes(), ENTRY)?;
    let v_bytes = checked_view_bytes(args.v_first, args.v_n, args.cache_dtype.elem_bytes(), ENTRY)?;
    validate_buffer_byte_range(rt, args.q, args.q_offset, q_bytes, "cached_attn_typed q")?;
    validate_buffer_byte_range(rt, args.k, args.k_base, k_bytes, "cached_attn_typed k")?;
    validate_buffer_byte_range(rt, args.v, args.v_base, v_bytes, "cached_attn_typed v")?;
    validate_buffer_byte_range(rt, args.out, args.out_offset, q_bytes, "cached_attn_typed out")?;
    validate_buffer_byte_range(rt, args.status, args.status_offset, 8, "cached_attn_typed status")?;
    if args.splits > 1 {
        let part_elems = checked_mul(
            checked_mul(
                checked_mul(args.batch as usize, groups, ENTRY)?,
                args.splits as usize,
                ENTRY,
            )?,
            args.d as usize + 2,
            ENTRY,
        )?;
        let part_bytes = checked_mul(part_elems, 4, ENTRY)?;
        validate_buffer_byte_range(rt, args.part, args.part_offset, part_bytes, "cached_attn_typed part")?;
    } else {
        validate_buffer_byte_range(rt, args.part, args.part_offset, 0, "cached_attn_typed part")?;
    }
    if q_elems == 0 {
        return Ok(());
    }
    let splits_flag = args.splits | if args.bf16_acc { 0x8000_0000 } else { 0 };
    let gx = checked_mul(groups, args.splits as usize, ENTRY)?;
    let pipeline = rt.pipeline(ENTRY)?;
    dispatch_2d_tg(rt, &pipeline, gx, args.batch as usize, KV_ATTN_THREADS, |bnd| {
        set_gpu_buf_offset(bnd, args.q, args.q_offset, 0);
        set_gpu_buf_offset(bnd, args.k, args.k_base, 1);
        set_gpu_buf_offset(bnd, args.v, args.v_base, 2);
        set_gpu_buf_offset(bnd, args.out, args.out_offset, 3);
        set_gpu_buf_offset(bnd, args.status, args.status_offset, 4);
        set_u32(bnd, args.tq, 5);
        set_u32(bnd, args.heads, 6);
        set_u32(bnd, args.kv_heads, 7);
        set_u32(bnd, args.d, 8);
        set_u32(bnd, args.cap, 9);
        set_u32(bnd, args.kv_len, 10);
        set_f32(bnd, args.scale, 11);
        set_u32(bnd, splits_flag, 12);
        set_u32(bnd, args.chunk, 13);
        set_gpu_buf_offset(bnd, args.part, args.part_offset, 14);
        set_u32(bnd, args.window, 15);
        set_u32(bnd, args.origin, 16);
        set_u32(bnd, args.cache_dtype.tag(), 17);
        set_u32(bnd, args.k_first, 18);
        set_u32(bnd, args.v_first, 19);
    })?;
    if args.splits > 1 {
        let merge = rt.pipeline(MERGE)?;
        dispatch_2d_tg(rt, &merge, groups, args.batch as usize, args.d as usize, |bnd| {
            set_gpu_buf_offset(bnd, args.part, args.part_offset, 0);
            set_gpu_buf_offset(bnd, args.out, args.out_offset, 1);
            set_gpu_buf_offset(bnd, args.status, args.status_offset, 2);
            set_u32(bnd, args.d, 3);
            set_u32(bnd, splits_flag, 4);
        })?;
    }
    Ok(())
}

/// Operands for [`paged_kv_write`].
pub struct PagedKvWriteArgs<'a> {
    /// Source tensor buffer (`F32`, `Bf16`, or `Fp8E4M3`).
    pub src: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `src`.
    pub src_base: usize,
    /// Element offset within `src` starting at `src_base`.
    pub src_first: u32,
    /// Destination paged KV pool (`F32`, `Bf16`, or `Fp8E4M3`).
    pub pool: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `pool`.
    pub pool_base: usize,
    /// Element offset within `pool` starting at `pool_base`.
    pub pool_first: u32,
    /// Total elements in `pool` window.
    pub pool_n: usize,
    /// Token-to-slot mapping (`u32`, `[num_tokens]`).
    pub slot_mapping: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `slot_mapping`.
    pub slot_mapping_offset: usize,
    /// Status slab buffer (`[ST_IN, ST_OUT, ...]`).
    pub status: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `status`.
    pub status_offset: usize,
    /// Pool element dtype.
    pub pool_dtype: KvCacheDType,
    /// Source element dtype.
    pub src_dtype: KvCacheDType,
    /// Number of tokens in `src` / `slot_mapping`.
    pub num_tokens: u32,
    /// Elements per token row (`kv_heads * d`).
    pub row: u32,
}

/// Scatter `src` (`[num_tokens, row]`) into a paged KV pool via `slot_mapping`
/// (`tessl_paged_kv_write`).
pub fn paged_kv_write(rt: &Arc<GpuRuntime>, args: &PagedKvWriteArgs<'_>) -> Result<(), String> {
    const ENTRY: &str = "tessl_paged_kv_write";
    if !args.src_base.is_multiple_of(4)
        || !args.pool_base.is_multiple_of(4)
        || !args.slot_mapping_offset.is_multiple_of(4)
        || !args.status_offset.is_multiple_of(4)
    {
        return Err(format!("{ENTRY}: buffer offsets must be 4-byte aligned"));
    }
    let n = checked_mul(args.num_tokens as usize, args.row as usize, ENTRY)?;
    if n > u32::MAX as usize {
        return Err(format!("{ENTRY}: extent {n} exceeds Metal uint indexing"));
    }
    let src_bytes = checked_view_bytes(args.src_first, n, args.src_dtype.elem_bytes(), ENTRY)?;
    let pool_bytes = checked_view_bytes(args.pool_first, args.pool_n, args.pool_dtype.elem_bytes(), ENTRY)?;
    let sm_bytes = checked_mul(args.num_tokens as usize, 4, ENTRY)?;
    validate_buffer_byte_range(rt, args.src, args.src_base, src_bytes, "paged_kv_write src")?;
    validate_buffer_byte_range(rt, args.pool, args.pool_base, pool_bytes, "paged_kv_write pool")?;
    validate_buffer_byte_range(
        rt,
        args.slot_mapping,
        args.slot_mapping_offset,
        sm_bytes,
        "paged_kv_write slot_mapping",
    )?;
    validate_buffer_byte_range(rt, args.status, args.status_offset, 8, "paged_kv_write status")?;
    if n == 0 {
        return Ok(());
    }
    let pipeline = rt.pipeline(ENTRY)?;
    dispatch_1d(rt, &pipeline, n, |bnd| {
        set_gpu_buf_offset(bnd, args.src, args.src_base, 0);
        set_gpu_buf_offset(bnd, args.pool, args.pool_base, 1);
        set_gpu_buf_offset(bnd, args.slot_mapping, args.slot_mapping_offset, 2);
        set_gpu_buf_offset(bnd, args.status, args.status_offset, 3);
        set_u32(bnd, n as u32, 4);
        set_u32(bnd, args.row, 5);
        set_u32(bnd, args.pool_dtype.tag(), 6);
        set_u32(bnd, args.src_dtype.tag(), 7);
        set_u32(bnd, args.src_first, 8);
        set_u32(bnd, args.pool_first, 9);
    })
}

/// Operands for [`paged_attn`].
pub struct PagedAttnArgs<'a> {
    /// Query buffer (`f32`, `[total_q, heads, d]`).
    pub q: &'a GpuBuffer,
    /// Byte offset into `q`.
    pub q_offset: usize,
    /// Key paged pool (`F32`, `Bf16`, or `Fp8E4M3`).
    pub k_pool: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `k_pool`.
    pub k_base: usize,
    /// Element offset within `k_pool` starting at `k_base`.
    pub k_first: u32,
    /// Total elements in `k_pool` window.
    pub k_n: usize,
    /// Value paged pool (`F32`, `Bf16`, or `Fp8E4M3`).
    pub v_pool: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `v_pool`.
    pub v_base: usize,
    /// Element offset within `v_pool` starting at `v_base`.
    pub v_first: u32,
    /// Total elements in `v_pool` window.
    pub v_n: usize,
    /// Block tables (`u32`, `[num_seqs, max_blocks_per_seq]`).
    pub block_tables: &'a GpuBuffer,
    /// Byte offset into `block_tables`.
    pub block_tables_offset: usize,
    /// Context lengths (`u32`, `[num_seqs]`).
    pub context_lens: &'a GpuBuffer,
    /// Byte offset into `context_lens`.
    pub context_lens_offset: usize,
    /// Query prefix offsets (`u32`, `[num_seqs + 1]`).
    pub query_offsets: &'a GpuBuffer,
    /// Byte offset into `query_offsets`.
    pub query_offsets_offset: usize,
    /// Output buffer (`f32`, `[total_q, heads, d]`).
    pub out: &'a GpuBuffer,
    /// Byte offset into `out`.
    pub out_offset: usize,
    /// Status slab buffer (`[ST_IN, ST_OUT, ...]`).
    pub status: &'a GpuBuffer,
    /// 4-byte-aligned byte offset into `status`.
    pub status_offset: usize,
    /// Pool element dtype.
    pub cache_dtype: KvCacheDType,
    /// Total query tokens across all sequences.
    pub total_q: u32,
    /// Number of sequences.
    pub num_seqs: u32,
    /// Block table stride per sequence.
    pub max_blocks_per_seq: u32,
    /// Tokens per physical KV block.
    pub block_size: u32,
    /// Number of query heads.
    pub heads: u32,
    /// Number of KV heads.
    pub kv_heads: u32,
    /// Head dimension (`<= KV_ATTN_MAX_HEAD_DIM`).
    pub d: u32,
    /// Attention scale (`1 / sqrt(d)`).
    pub scale: f32,
    /// Sliding window (`0` = full causal).
    pub window: u32,
    /// Whether to accumulate in BF16.
    pub bf16_acc: bool,
}

/// Paged grouped-query causal attention over `F32`, `Bf16`, or `Fp8E4M3` pools
/// (`tessl_paged_attn`).
pub fn paged_attn(rt: &Arc<GpuRuntime>, args: &PagedAttnArgs<'_>) -> Result<(), String> {
    const ENTRY: &str = "tessl_paged_attn";
    if args.d == 0 || args.d > KV_ATTN_MAX_HEAD_DIM {
        return Err(format!(
            "{ENTRY}: head_dim {} outside 1..={KV_ATTN_MAX_HEAD_DIM}",
            args.d
        ));
    }
    if args.block_size == 0 {
        return Err(format!("{ENTRY}: block_size must be non-zero"));
    }
    if args.kv_heads == 0 || !args.heads.is_multiple_of(args.kv_heads) {
        return Err(format!(
            "{ENTRY}: heads {} not divisible by kv_heads {}",
            args.heads, args.kv_heads
        ));
    }
    if !args.q_offset.is_multiple_of(4)
        || !args.k_base.is_multiple_of(4)
        || !args.v_base.is_multiple_of(4)
        || !args.block_tables_offset.is_multiple_of(4)
        || !args.context_lens_offset.is_multiple_of(4)
        || !args.query_offsets_offset.is_multiple_of(4)
        || !args.out_offset.is_multiple_of(4)
        || !args.status_offset.is_multiple_of(4)
    {
        return Err(format!("{ENTRY}: buffer offsets must be 4-byte aligned"));
    }
    let q_elems = checked_mul(
        checked_mul(args.total_q as usize, args.heads as usize, ENTRY)?,
        args.d as usize,
        ENTRY,
    )?;
    let q_bytes = checked_mul(q_elems, 4, ENTRY)?;
    let k_bytes = checked_view_bytes(args.k_first, args.k_n, args.cache_dtype.elem_bytes(), ENTRY)?;
    let v_bytes = checked_view_bytes(args.v_first, args.v_n, args.cache_dtype.elem_bytes(), ENTRY)?;
    let bt_bytes = checked_mul(
        checked_mul(args.num_seqs as usize, args.max_blocks_per_seq as usize, ENTRY)?,
        4,
        ENTRY,
    )?;
    let cl_bytes = checked_mul(args.num_seqs as usize, 4, ENTRY)?;
    let qo_bytes = checked_mul(args.num_seqs as usize + 1, 4, ENTRY)?;
    validate_buffer_byte_range(rt, args.q, args.q_offset, q_bytes, "paged_attn q")?;
    validate_buffer_byte_range(rt, args.k_pool, args.k_base, k_bytes, "paged_attn k_pool")?;
    validate_buffer_byte_range(rt, args.v_pool, args.v_base, v_bytes, "paged_attn v_pool")?;
    validate_buffer_byte_range(
        rt,
        args.block_tables,
        args.block_tables_offset,
        bt_bytes,
        "paged_attn block_tables",
    )?;
    validate_buffer_byte_range(
        rt,
        args.context_lens,
        args.context_lens_offset,
        cl_bytes,
        "paged_attn context_lens",
    )?;
    validate_buffer_byte_range(
        rt,
        args.query_offsets,
        args.query_offsets_offset,
        qo_bytes,
        "paged_attn query_offsets",
    )?;
    validate_buffer_byte_range(rt, args.out, args.out_offset, q_bytes, "paged_attn out")?;
    validate_buffer_byte_range(rt, args.status, args.status_offset, 8, "paged_attn status")?;
    if q_elems == 0 {
        return Ok(());
    }
    let flags = args.cache_dtype.tag() | if args.bf16_acc { 0x8000_0000 } else { 0 };
    let pipeline = rt.pipeline(ENTRY)?;
    dispatch_2d_tg(
        rt,
        &pipeline,
        args.heads as usize,
        args.total_q as usize,
        KV_ATTN_THREADS,
        |bnd| {
            set_gpu_buf_offset(bnd, args.q, args.q_offset, 0);
            set_gpu_buf_offset(bnd, args.k_pool, args.k_base, 1);
            set_gpu_buf_offset(bnd, args.v_pool, args.v_base, 2);
            set_gpu_buf_offset(bnd, args.block_tables, args.block_tables_offset, 3);
            set_gpu_buf_offset(bnd, args.context_lens, args.context_lens_offset, 4);
            set_gpu_buf_offset(bnd, args.query_offsets, args.query_offsets_offset, 5);
            set_gpu_buf_offset(bnd, args.out, args.out_offset, 6);
            set_gpu_buf_offset(bnd, args.status, args.status_offset, 7);
            set_u32(bnd, args.heads, 8);
            set_u32(bnd, args.kv_heads, 9);
            set_u32(bnd, args.d, 10);
            set_u32(bnd, args.block_size, 11);
            set_u32(bnd, args.max_blocks_per_seq, 12);
            set_u32(bnd, args.num_seqs, 13);
            set_f32(bnd, args.scale, 14);
            set_u32(bnd, args.window, 15);
            set_u32(bnd, flags, 16);
            set_u32(bnd, args.k_first, 17);
            set_u32(bnd, args.v_first, 18);
        },
    )
}
