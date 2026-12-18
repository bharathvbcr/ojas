//! Host-only contracts for shader index arithmetic at the `u32` boundary.
//!
//! These tests deliberately inspect source rather than launching Metal work:
//! exercising the failing shapes would require multi-gigabyte allocations, and
//! a wrapped strided loop can hang a GPU instead of returning a test failure.

#![cfg(target_os = "macos")]

const DISPATCH_RS: &str = include_str!("../src/dispatch.rs");
const GEMM_RS: &str = include_str!("../src/gemm.rs");
const NN_RS: &str = include_str!("../src/nn.rs");
const EMBED: &str = include_str!("../kernels/embed_lookup.metal");
const GEMV_Q4: &str = include_str!("../kernels/gemv_q4.metal");
const GEMV_Q4_MLX: &str = include_str!("../kernels/gemv_q4_mlx.metal");
const GEMM_Q4_MLX: &str = include_str!("../kernels/gemm_q4_mlx.metal");
const CONV_RS: &str = include_str!("../src/conv.rs");
const EMBEDGEMMA2_VISION_RS: &str = include_str!("../src/embedgemma2_vision.rs");
const CONV2D_TENSOROPS: &str = include_str!("../kernels/conv2d_tensorops.metal");
const GEMM_Q4_MLX_TENSOROPS: &str = include_str!("../kernels/gemm_q4_mlx_tensorops.metal");
const GEMM_Q8_TENSOROPS: &str = include_str!("../kernels/gemm_q8_tensorops.metal");
/// The simdgroup GEMV / GEMM bodies the `*_simd*` entries of the two files above delegate to.
const GEMV_Q4_MLX_SIMD_H: &str = include_str!("../kernels/gemv_q4_mlx_simd.h");
const GEMM_Q4_MLX_SIMD_H: &str = include_str!("../kernels/gemm_q4_mlx_simd.h");
const GEMV_Q8: &str = include_str!("../kernels/gemv_q8.metal");
const REDUCE: &str = include_str!("../kernels/reduce.metal");
const RMS_NORM: &str = include_str!("../kernels/rms_norm.metal");
const SOFTCAP_SAMPLE: &str = include_str!("../kernels/softcap_sample.metal");
const SIMD_GEMM: &str = include_str!("../kernels/matmul_simdgroup.metal");
const UTILS: &str = include_str!("../kernels/utils.metal");
const KV_STORE: &str = include_str!("../kernels/kv_store.metal");
const QKV_ROPE: &str = include_str!("../kernels/rms_qkv_rope.metal");
const ATTN_DECODE: &str = include_str!("../kernels/flash_attn_decode.metal");
const ATTN_ROWS: &str = include_str!("../kernels/flash_attn_rows.metal");
const GQA_DECODE: &str = include_str!("../kernels/gqa_decode.metal");
const I8_PIPELINE_RS: &str = include_str!("../src/i8_pipeline.rs");
const I8_W8A8: &str = include_str!("../kernels/i8_w8a8.metal");
const I8_TILE_WALK_H: &str = include_str!("../kernels/i8_tile_walk.h");
const W4A8_TENSOROPS: &str = include_str!("../kernels/w4a8_tensorops.metal");
const ATTN_SWA_128: &str = include_str!("../kernels/flash_attn_swa_h128.metal");
const ATTN_SWA_256: &str = include_str!("../kernels/flash_attn_swa_h256.metal");
const ATTN_GLOBAL: &str = include_str!("../kernels/flash_attn_global_h512.metal");
const QWEN35_GDN: &str = include_str!("../kernels/qwen35_gdn.metal");
const QWEN35_ATTN: &str = include_str!("../kernels/qwen35_attn.metal");
const QWEN35_ATTN_TILED: &str = include_str!("../kernels/qwen35_attn_tiled.metal");
/// The tiled body both `qwen35_attn_tiled.metal` and `encoder_attn.metal` use.
const ATTN_TILED_H: &str = include_str!("../kernels/attn_tiled.h");
const QWEN35_MLP: &str = include_str!("../kernels/qwen35_mlp.metal");
const QWEN35_SCORE: &str = include_str!("../kernels/qwen35_score.metal");
const CROSS_ENTROPY: &str = include_str!("../kernels/cross_entropy.metal");
const GDN_TRAIN: &str = include_str!("../kernels/gdn_train.metal");
const QWEN35_BWD: &str = include_str!("../kernels/qwen35_bwd.metal");
const QWEN35_ATTN_BWD: &str = include_str!("../kernels/qwen35_attn_bwd.metal");
const QWEN35_ADAMW: &str = include_str!("../kernels/qwen35_adamw.metal");
const ENCODER_ATTN: &str = include_str!("../kernels/encoder_attn.metal");
const ATTN_FA2_H: &str = include_str!("../kernels/attn_fa2.h");
const ATTN_ROWS_H: &str = include_str!("../kernels/attn_rows.h");
/// The matrix-unit encoder entry points `encoder_attn.metal` and the tune rig instantiate.
const ENCODER_ATTN_TILED_H: &str = include_str!("../kernels/encoder_attn_tiled.h");
const EMBED_POOL: &str = include_str!("../kernels/embed_pool.metal");
const EMBEDGEMMA2_VISION: &str = include_str!("../kernels/embedgemma2_vision.metal");
const EMBEDGEMMA2_AUDIO: &str = include_str!("../kernels/embedgemma2_audio.metal");
const EMBEDGEMMA2_TEXT: &str = include_str!("../kernels/embedgemma2_text.metal");
const MTL_TENSOR: &str = include_str!("../kernels/mtl_tensor.metal");
const BERT: &str = include_str!("../kernels/bert.metal");
const EMEANS: &str = include_str!("../kernels/emeans.metal");
const EMEANS_RS: &str = include_str!("../src/emeans.rs");
const QWEN35_TRAIN_STORAGE: &str = include_str!("../kernels/qwen35_train_storage.metal");
const DEQUANT_AFFINE: &str = include_str!("../kernels/dequant_affine.metal");
const DEQUANT_FP8: &str = include_str!("../kernels/dequant_fp8.metal");
const DEQUANT_RS: &str = include_str!("../src/dequant.rs");
const KV_PAGED: &str = include_str!("../kernels/kv_paged.metal");
const TIMESFM3: &str = include_str!("../kernels/timesfm3.metal");
const TIMESFM3_RS: &str = include_str!("../src/timesfm3.rs");
const WHISPER: &str = include_str!("../kernels/whisper.metal");

/// Every `.metal` file this suite inspects.
///
/// Paired with `EXEMPT_KERNELS` and checked against the directory by
/// `every_kernel_source_is_inspected_or_explicitly_exempt`, so a new kernel
/// cannot join the build without someone deciding which list it belongs on.
const INSPECTED_KERNELS: &[&str] = &[
    "bert.metal",
    "conv2d_tensorops.metal",
    "cross_entropy.metal",
    "dequant_affine.metal",
    "dequant_fp8.metal",
    "embed_lookup.metal",
    "embed_pool.metal",
    "embedgemma2_vision.metal",
    "embedgemma2_audio.metal",
    "embedgemma2_text.metal",
    "emeans.metal",
    "encoder_attn.metal",
    "flash_attn_decode.metal",
    "flash_attn_global_h512.metal",
    "flash_attn_rows.metal",
    "flash_attn_swa_h128.metal",
    "flash_attn_swa_h256.metal",
    "gdn_train.metal",
    "gemm_q4_mlx.metal",
    "gemm_q4_mlx_tensorops.metal",
    "gemm_q8_tensorops.metal",
    "gemv_q4.metal",
    "gemv_q4_mlx.metal",
    "gemv_q8.metal",
    "gqa_decode.metal",
    "i8_w8a8.metal",
    "kv_paged.metal",
    "kv_store.metal",
    "matmul_simdgroup.metal",
    "mtl_tensor.metal",
    "qwen35_attn.metal",
    "qwen35_adamw.metal",
    "qwen35_attn_bwd.metal",
    "qwen35_attn_tiled.metal",
    "qwen35_bwd.metal",
    "qwen35_gdn.metal",
    "qwen35_mlp.metal",
    "qwen35_score.metal",
    "qwen35_train_storage.metal",
    "reduce.metal",
    "rms_norm.metal",
    "rms_qkv_rope.metal",
    "softcap_sample.metal",
    "timesfm3.metal",
    "utils.metal",
    "w4a8_tensorops.metal",
    "whisper.metal",
];

/// Kernels deliberately not inspected here, each with the reason it is safe.
const EXEMPT_KERNELS: &[(&str, &str)] = &[
    (
        "matmul_tensorops.metal",
        "TensorOps addresses through MTLTensor descriptors and `uint` tile \
         arithmetic. That is bounded by the host contract asserted in \
         `utility_and_simdgroup_pointer_math_is_explicitly_wide`: every public \
         entry point into this file — the Tensor GEMMs through \
         `validate_gemm`, `gemm_batched`, and the raw-buffer \
         `nn::gemm_i8_dequant` — refuses an operand over `i32::MAX` elements \
         through `gemm::require_i32_extent`, and `i32::MAX` is below \
         `u32::MAX`. The only raw pointer maths is the batch stride, which is \
         widened.",
    ),
    (
        "tune/matmul_tensorops_tune.metal",
        "Tile-tuning variants of matmul_tensorops.metal, built only by the \
         tuning binaries and never linked into the shipped metallib; same \
         addressing and same host bound.",
    ),
    (
        "tune/encoder_attn_tune.metal",
        "Geometry variants of encoder_attn.metal's tiled kernels, built only by \
         `TESSL_GEMM_TUNE` and timed by `bench_encoder_attn`; every entry is \
         one of `encoder_attn_tiled.h`'s macros (inspected in \
         `encoder_attn_offsets_are_widened`) and adds no arithmetic of its own.",
    ),
    (
        "mlp_gelu_tanh.metal",
        "Elementwise over a 1D grid: the only index is the thread id, whose \
         representability is the `dispatch.rs` guard already required below.",
    ),
    ("mlp_silu.metal", "Elementwise over a 1D grid, as mlp_gelu_tanh.metal."),
    (
        "matmul_fixed_order.metal",
        "One output per thread. Every address is a ulong product of the \
         uint extents. The only host entry points are gemm_fixed_order_nn, \
         gemm_fixed_order_tn and gemm_fixed_order_nt, and each refuses an \
         operand over i32::MAX elements through validate_gemm.",
    ),
];

fn require(source: &str, fragment: &str, label: &str) {
    assert!(
        source.contains(fragment),
        "{label} lost widened shader arithmetic: missing {fragment:?}"
    );
}

fn forbid(source: &str, fragment: &str, label: &str) {
    assert!(
        !source.contains(fragment),
        "{label} reintroduced narrow shader arithmetic: found {fragment:?}"
    );
}

/// Row-major quantized GEMV offsets (Q4, MLX Q4, Q8) are formed in 64 bits, and
/// the simd entry files still include the shared bodies whose checks cover them.
#[test]
fn row_major_quantized_offsets_cross_u32_without_wrapping() {
    let row = 1u32 << 16;
    let stride = 1u32 << 16;
    assert_eq!(row.wrapping_mul(stride), 0);
    assert_eq!(u64::from(row) * u64::from(stride), 1u64 << 32);

    require(GEMV_Q4, "const ulong row_base = (ulong)row * cols;", "Q4 GEMV");
    require(
        GEMV_Q4_MLX,
        "const ulong scale_base = (ulong)row * groups_per_row;",
        "MLX Q4 GEMV",
    );
    require(
        GEMV_Q8,
        "const ulong gi = (ulong)row * groups_per_row + g;",
        "Q8 GEMV scale table",
    );
    // The simd entries delegate to the shared bodies; each entry file must
    // still include its body, or the body's checks would say nothing of it.
    require(GEMV_Q4_MLX, "#include \"gemv_q4_mlx_simd.h\"", "MLX Q4 GEMV");
    require(GEMM_Q4_MLX, "#include \"gemm_q4_mlx_simd.h\"", "MLX Q4 GEMM");
    require(GEMM_Q4_MLX, "q4_simd_gemm<", "MLX Q4 GEMM");
    require(GEMV_Q4_MLX, "q4_simd_gemv<", "MLX Q4 GEMV");
    require(
        GEMM_Q4_MLX_SIMD_H,
        "sb[(ulong)row * gpr + g]",
        "MLX Q4 GEMM scale table",
    );
    forbid(GEMV_Q4, "const uint row_base = row * cols;", "Q4 GEMV");
    forbid(
        GEMV_Q4_MLX,
        "const uint scale_base = row * groups_per_row;",
        "MLX Q4 GEMV",
    );
    forbid(
        GEMV_Q8,
        "const uint gi = row * groups_per_row + g;",
        "Q8 GEMV scale table",
    );
    forbid(GEMM_Q4_MLX, "sb[row * gpr + g]", "MLX Q4 GEMM scale table");
    forbid(GEMM_Q4_MLX_SIMD_H, "sb[row * gpr + g]", "MLX Q4 GEMM scale table");
}

/// The embedding lookup widens its token x hidden grid, packed-row and scale-table
/// offsets before multiplying, and the 1D dispatch refuses a grid past `u32::MAX`.
#[test]
fn embedding_table_offsets_are_widened_before_multiplication() {
    let token = 1u32 << 16;
    let hidden = 1u32 << 16;
    assert_eq!(token.wrapping_mul(hidden), 0);
    assert_eq!(u64::from(token) * u64::from(hidden), 1u64 << 32);

    require(
        EMBED,
        "const ulong total = (ulong)n_tokens * hidden;",
        "embed grid guard",
    );
    require(EMBED, "const ulong idx = (ulong)tid * hidden + d;", "embed packed row");
    require(
        EMBED,
        "const ulong scale_i = (ulong)tid * groups_per_row + g;",
        "embed scale table",
    );
    require(
        DISPATCH_RS,
        "if n > u32::MAX as usize",
        "1D grid representability guard",
    );
    forbid(EMBED, "const uint total = n_tokens * hidden;", "embed grid guard");
    forbid(EMBED, "const uint idx = tid * hidden + d;", "embed packed row");
    forbid(
        EMBED,
        "const uint scale_i = tid * groups_per_row + g;",
        "embed scale table",
    );
}

/// A strided scan over a `uint` counter can wrap back to zero at the top of the
/// range (shown here with a step of 1024); each listed kernel keeps its counter in `ulong`.
#[test]
fn strided_shader_scans_cannot_roll_over_to_zero() {
    let step = 1_024u32;
    let last = u32::MAX - (u32::MAX % step);
    assert!(last < u32::MAX);
    assert_eq!(last.wrapping_add(step), 0);

    for (label, source, widened) in [
        (
            "row reductions",
            REDUCE,
            "for (ulong c = lid; c < (ulong)cols; c += tptg)",
        ),
        ("RMSNorm", RMS_NORM, "for (ulong d = lid; d < (ulong)dim; d += tptg)"),
        (
            "one-pass argmax",
            SOFTCAP_SAMPLE,
            "for (ulong i = lid; i < (ulong)n; i += tptg)",
        ),
        (
            "MLX Q4 GEMV (gemv_q4_mlx_simd.h)",
            GEMV_Q4_MLX_SIMD_H,
            "for (ulong k0 = 0ul; k0 < (ulong)cols; k0 += SIMD_BLOCK)",
        ),
        (
            "MLX Q4 GEMM (gemm_q4_mlx_simd.h)",
            GEMM_Q4_MLX_SIMD_H,
            "for (ulong k0 = 0ul; k0 < (ulong)cols; k0 += SIMD_BLOCK)",
        ),
    ] {
        require(source, widened, label);
    }
    require(
        GEMV_Q4,
        "for (ulong g = tid; g < (ulong)groups_per_row; g += GEMV_TG)",
        "tiled Q4 group scan",
    );
    require(
        GEMV_Q8,
        "for (ulong i = lane; i < (ulong)group_size; i += Q8_SIMD_SIZE)",
        "Q8 scalar group scan",
    );
    for (label, source, narrow) in [
        ("row reductions", REDUCE, "for (uint c = lid; c < cols; c += tptg)"),
        ("RMSNorm", RMS_NORM, "for (uint d = lid; d < dim; d += tptg)"),
        (
            "one-pass argmax",
            SOFTCAP_SAMPLE,
            "for (uint i = lid; i < n; i += tptg)",
        ),
        (
            "MLX Q4 GEMV",
            GEMV_Q4_MLX,
            "for (uint k0 = 0u; k0 < cols; k0 += SIMD_BLOCK)",
        ),
        (
            "MLX Q4 GEMV (gemv_q4_mlx_simd.h)",
            GEMV_Q4_MLX_SIMD_H,
            "for (uint k0 = 0u; k0 < cols; k0 += SIMD_BLOCK)",
        ),
        (
            "MLX Q4 GEMM",
            GEMM_Q4_MLX,
            "for (uint k0 = 0u; k0 < cols; k0 += SIMD_BLOCK)",
        ),
        (
            "MLX Q4 GEMM (gemm_q4_mlx_simd.h)",
            GEMM_Q4_MLX_SIMD_H,
            "for (uint k0 = 0u; k0 < cols; k0 += SIMD_BLOCK)",
        ),
    ] {
        forbid(source, narrow, label);
    }
    forbid(
        GEMV_Q4,
        "for (uint g = tid; g < groups_per_row; g += GEMV_TG)",
        "tiled Q4 group scan",
    );
    forbid(
        GEMV_Q8,
        "for (uint i = lane; i < group_size; i += Q8_SIMD_SIZE)",
        "Q8 scalar group scan",
    );
}

/// The Qwen3.5 kernels read the fused projection in place, so their row stride
/// is the projection's full width — about 12.5k columns for a GDN layer at
/// Qwen3.5's small sizes — and a row offset is `row * ld`. At an 8k-token
/// prefill that is 1e8 elements per sequence, so a batch of 43 crosses
/// `u32::MAX`, and a wrapped offset reads another sequence's activations
/// without faulting. Every row offset widens before it multiplies.
#[test]
fn qwen35_row_offsets_are_widened_before_multiplication() {
    let rows = 43u32 * 8192;
    let ld = 12_544u32;
    assert!(rows.checked_mul(ld).is_none());

    for (label, source, widened) in [
        ("GDN conv input", QWEN35_GDN, "(ulong)b * T * (ulong)ld_x"),
        ("GDN q/k/v rows", QWEN35_GDN, "((ulong)b * T + t) * (ulong)ld_qkv"),
        ("GDN chunk output", QWEN35_GDN, "((ulong)b * T + t) * (ulong)ld_out"),
        ("GDN recurrent row", QWEN35_GDN, "const ulong row = (ulong)b * T + t;"),
        (
            "GDN workspace row",
            QWEN35_GDN,
            "const ulong row_base = head * tp + t0;",
        ),
        ("gated norm x", QWEN35_GDN, "r * (ulong)ld_x"),
        ("gated norm z", QWEN35_GDN, "r * (ulong)ld_z"),
        ("attention projection", QWEN35_ATTN, "p + r * (ulong)ld_p"),
        ("attention gate", QWEN35_ATTN, "(ulong)r * ld_p"),
        (
            "attention cache slot",
            QWEN35_ATTN,
            "(((ulong)b * kv_capacity + cache_pos) * Hkv + h) * (ulong)D",
        ),
        (
            "shared-prefix suffix row",
            QWEN35_ATTN,
            "(ulong)b * suffix_cap * kv_pos_stride",
        ),
        ("shared-prefix query row", QWEN35_ATTN, "(ulong)b * Tq * q_pos_stride"),
        ("scoring row", QWEN35_SCORE, "(ulong)(row_ok ? row : 0u) * hidden"),
        (
            "scoring LM head row",
            QWEN35_SCORE,
            "(ulong)(ok ? answers[a] : 0u) * hidden",
        ),
        ("embedding table row", QWEN35_SCORE, "(ulong)(ok ? id : 0u) * hidden"),
        ("embedding output row", QWEN35_SCORE, "(ulong)r * hidden + col"),
    ] {
        require(source, widened, label);
    }
    for (label, source, narrow) in [
        ("GDN q/k/v rows", QWEN35_GDN, "(b * T + t) * ld_qkv"),
        ("GDN chunk output", QWEN35_GDN, "(b * T + t) * ld_out"),
        ("attention gate", QWEN35_ATTN, "p[r * ld_p"),
        ("scoring row", QWEN35_SCORE, "row * hidden"),
    ] {
        forbid(source, narrow, label);
    }
}

/// The KV cache is where a `u32` product is actually reachable.
///
/// `q_head_base` is `b * Tq * H * D`. At a 8192-token context with 32 heads of
/// 128 that is 33.5M elements per batch element, so a batch of 128 crosses
/// `u32::MAX` — and a wrapped base does not fault, it reads another sequence's
/// keys and returns plausible attention. Every one of these kernels widens
/// before multiplying; this is what keeps it that way.
#[test]
fn attention_and_kv_cache_offsets_are_widened_before_multiplication() {
    let batch = 1u32 << 8;
    let per_batch = 1u32 << 24;
    assert_eq!(batch.wrapping_mul(per_batch), 0);
    assert_eq!(u64::from(batch) * u64::from(per_batch), 1u64 << 32);

    // The three tiled kernels share one body (`attn_fa2.h`); each entry file
    // must still delegate to it, or the body's checks would say nothing of it.
    for (label, source) in [
        ("sliding-window h128", ATTN_SWA_128),
        ("sliding-window h256", ATTN_SWA_256),
        ("global h512", ATTN_GLOBAL),
    ] {
        require(source, "#include \"attn_fa2.h\"", label);
        require(source, "flash_attn_fa2_tiled<HEAD_DIM, BR, BC,", label);
    }
    require(
        ATTN_FA2_H,
        "(ulong)b * kv_capacity * kv_pos_stride",
        "tiled FA-2 body (attn_fa2.h)",
    );
    forbid(
        ATTN_FA2_H,
        "b * kv_capacity * kv_pos_stride + hkv",
        "tiled FA-2 body (attn_fa2.h)",
    );
    // Decode and rows take separate K and V head dims (DK, DV), so each has a
    // K and a V plane base; both are widened before the batch product.
    for (label, source) in [("decode attention", ATTN_DECODE), ("rows attention", ATTN_ROWS)] {
        for stride in ["k_pos_stride", "v_pos_stride"] {
            require(source, &format!("(ulong)b * kv_capacity * {stride}"), label);
            forbid(source, &format!("b * kv_capacity * {stride} + hkv"), label);
            require(source, &format!("const ulong {stride} = (ulong)Hkv * "), label);
        }
    }
    // The decode kernel holds one query position per dispatch, so it has no
    // `Tq`-strided query base to widen; the other four do.
    for (label, source) in [
        ("rows attention", ATTN_ROWS),
        ("tiled FA-2 body (attn_fa2.h)", ATTN_FA2_H),
    ] {
        require(source, "(ulong)b * Tq * q_pos_stride", label);
        forbid(source, "b * Tq * q_pos_stride + h *", label);
    }

    require(
        KV_STORE,
        "const ulong dst_offset = (ulong)*dst_offset_ptr;",
        "KV timestep store offset",
    );
    require(
        KV_STORE,
        "src[src_t * slot_width + e]",
        "KV ring densify source address",
    );
    // The bounds test is written as a subtraction precisely so that
    // `dst_offset + n` cannot wrap back inside the buffer.
    require(
        KV_STORE,
        "if (dst_offset > capacity || count > capacity - dst_offset) return;",
        "KV store bounds test",
    );
    forbid(
        KV_STORE,
        "if (dst_offset + count > capacity) return;",
        "KV store bounds test",
    );

    require(
        QKV_ROPE,
        "const ulong total_q = (ulong)T * (ulong)Hq;",
        "QKV RoPE query extent",
    );
    require(
        QKV_ROPE,
        "q + ((t * (ulong)Hq + h) * (ulong)D)",
        "QKV RoPE query row address",
    );
    forbid(QKV_ROPE, "const uint total_q = T * Hq;", "QKV RoPE query extent");
}

/// No kernel may join the build without a decision about this suite.
///
/// These tests inspect a hand-listed set of sources, which is silent by
/// construction about any file nobody remembered to add: eleven of the crate's
/// twenty-one kernels — including all five attention kernels and the KV cache —
/// were unlisted, so "shader index arithmetic is pinned" was true of half the
/// shaders and unexamined for the rest. A file must now be on one list or the
/// other, and the exempt list carries the reason.
/// The TensorOps prefill attention addresses one (batch, head) plane by a
/// 64-bit base pointer offset; MPP then indexes inside the plane with i32
/// extents and strides, which the host bounds (`qwen35::attn_prefill`).
/// `gqa_decode_h*` runs one thread per (batch, query head). Its grid guard
/// `uint total = batch * q_heads` is a 32-bit product, bounded because the
/// host sizes the 1D grid as that same product in `usize` and `dispatch_1d`
/// refuses a grid over `u32::MAX`. Every buffer address is widened first.
#[test]
fn gqa_decode_offsets_are_widened_and_its_grid_is_host_bounded() {
    let label = "gqa_decode";
    require(GQA_DECODE, "uint total = batch * q_heads;", label);
    require(
        I8_PIPELINE_RS,
        "let threads = numel(&[batch, q_heads], \"gqa_decode\")?;",
        label,
    );
    require(I8_PIPELINE_RS, "dispatch_1d(rt, &p, threads,", label);
    require(
        DISPATCH_RS,
        "if n > u32::MAX as usize",
        "1D grid representability guard",
    );
    require(GQA_DECODE, "Q + ((ulong)b * q_heads + h) * D", label);
    require(GQA_DECODE, "O + ((ulong)b * q_heads + h) * D", label);
    require(GQA_DECODE, "K + (((ulong)b * kv_len + t) * kv_heads + kv_h) * D", label);
    require(GQA_DECODE, "V + (((ulong)b * kv_len + t) * kv_heads + kv_h) * D", label);
    forbid(GQA_DECODE, "(b * kv_len + t) * kv_heads", label);
    forbid(GQA_DECODE, "(b * q_heads + h) * D", label);
}

/// The tiled attention query and K/V plane bases are formed in 64 bits, and the
/// live KV length is clamped to the cache capacity.
#[test]
fn qwen35_tiled_attention_plane_bases_are_widened() {
    require(
        ATTN_TILED_H,
        "const ulong q_base = (ulong)b * Tq * q_row + (ulong)h * D;",
        "tiled attention query plane base",
    );
    require(
        ATTN_TILED_H,
        "const ulong kv_base = (ulong)b * kv_capacity * kv_row + (ulong)hkv * D;",
        "tiled attention K/V plane base",
    );
    require(
        QWEN35_ATTN_TILED,
        "const uint Tkv = min(*Tkv_ptr, kv_capacity);",
        "tiled attention live length clamp",
    );
}

/// SwiGLU reads two windows and writes a third of `rows x ld` matrices; at
/// T = 8192 a fused `[gate | up]` row is 12288 wide, so the row offset is
/// widened before it is multiplied.
#[test]
fn qwen35_swiglu_row_offsets_are_widened() {
    require(
        QWEN35_MLP,
        "gate[(ulong)r * ld_gate + gate_off + col]",
        "SwiGLU gate address",
    );
    require(QWEN35_MLP, "up[(ulong)r * ld_up + up_off + col]", "SwiGLU up address");
    require(
        QWEN35_MLP,
        "out[(ulong)r * ld_out + out_off + col]",
        "SwiGLU output address",
    );
    require(
        QWEN35_MLP,
        "resid[(ulong)r * ld_resid + resid_off + col] += y[(ulong)r * ld_y + y_off + col];",
        "residual add addresses",
    );
    require(QWEN35_MLP, "x + (ulong)row * dim;", "residual norm input row");
    require(QWEN35_MLP, "out + (ulong)row * dim;", "residual norm output row");
    require(
        QWEN35_MLP,
        "for (ulong d = lid; d < (ulong)dim; d += tptg)",
        "residual norm column walk",
    );
}

/// Cross-entropy gathers rows of a `[T, ld]` hidden-state matrix and walks
/// `[n, chunk]` logits; at T = 8192 and ld = 2048 the gather offset alone is
/// past 2^24, and a chunk of 2^20 columns times a few hundred rows passes
/// `u32::MAX`, so each row offset is widened before it is multiplied.
#[test]
fn cross_entropy_row_offsets_are_widened() {
    require(
        CROSS_ENTROPY,
        "out[(ulong)n * hidden + c] = float(h[(ulong)rows[n] * ld + off + c]);",
        "cross-entropy gather addresses",
    );
    require(
        CROSS_ENTROPY,
        "device const float *row = logits + (ulong)n * ld;",
        "log-sum-exp row address",
    );
    require(
        CROSS_ENTROPY,
        "const ulong i = (ulong)n * ld + c;",
        "softmax-gradient address",
    );
}

/// The GDN training kernels index [B, T, H, D] rows and [B, H, NC, 128, Dv]
/// checkpoints; at B = 8, T = 8192, H = 16 a q row offset is already past
/// 2^30 elements, and the per-slice partials multiply that by Dv / 16. Every
/// row, state, checkpoint and partial offset is formed in 64 bits.
#[test]
fn gdn_train_offsets_are_widened() {
    for (needle, what) in [
        ("const ulong tok = (ulong)b * T + t;", "token"),
        ("const ulong r = tok * H + h;", "token row"),
        // Column windows: every (token, ld, off) offset is formed from the
        // 64-bit `tok`, so a matrix past 2^32 elements does not wrap.
        ("q[tok * ldq + offq + hk * GDN_TRAIN_DK + i]", "q window read"),
        ("k[tok * ldk + offk + hk * GDN_TRAIN_DK + i]", "k window read"),
        ("v[tok * ldv + offv + (ulong)h * Dv + j0 + j]", "v window read"),
        ("dv[tok * lddv + offdv + (ulong)h * Dv + j0 + i]", "dv window write"),
        (
            "const ulong qat = (ulong)tok * ldq + offq + (ulong)hk * GDN_TRAIN_DK + i;",
            "finish q window",
        ),
        (
            "const ulong kat = (ulong)tok * ldk + offk + (ulong)hk * GDN_TRAIN_DK + i;",
            "finish k window",
        ),
        (
            "const ulong vr = (ulong)tok * H + (ulong)hk * ratio + j;",
            "finish value-head row",
        ),
        (
            "dq[(ulong)tok * lddq + offdq + (ulong)hk * GDN_TRAIN_DK + i]",
            "dq window write",
        ),
        (
            "dk[(ulong)tok * lddk + offdk + (ulong)hk * GDN_TRAIN_DK + i]",
            "dk window write",
        ),
        (
            "const ulong srow = ((ulong)bh * GDN_TRAIN_DK + i) * Dv + j0;",
            "state row",
        ),
        (
            "const ulong c = ((ulong)bh * nc + t / GDN_TRAIN_CKPT) * GDN_TRAIN_DK + i;",
            "forward checkpoint",
        ),
        (
            "const ulong c = ((ulong)bh * nc + cc) * GDN_TRAIN_DK + i;",
            "backward checkpoint",
        ),
        (
            "scratch + ((ulong)bh * ns + tg.x) * C * GDN_TRAIN_DK * BV;",
            "scratch slab",
        ),
        ("const ulong part = (ulong)tg.x * rows + r;", "partial row"),
        ("dq_part[(ulong)s * rows * GDN_TRAIN_DK + at];", "finish partial read"),
    ] {
        require(GDN_TRAIN, needle, what);
    }
}

/// The row-local backward kernels walk [T, ld] rows of the 2B's projections
/// (ld up to 2 * 16 * 256 for the attention q|gate row) and write per-block
/// weight-gradient partials; every row, window and partial offset is formed
/// in 64 bits.
#[test]
fn qwen35_bwd_offsets_are_widened() {
    for (needle, what) in [
        ("const ulong r0 = (ulong)blk * rows_per_block;", "RMSNorm block rows"),
        ("for (ulong r = r0; r < r1; ++r) {", "RMSNorm row walk"),
        ("dw_part[(ulong)blk * D + d] = acc[k];", "RMSNorm dw partial"),
        ("s += part[(ulong)b * D + d];", "column-sum partial read"),
        ("const ulong units = (ulong)rows * H;", "gated norm units"),
        ("const ulong r = u / H, h = u % H;", "gated norm row and head"),
        (
            "device const float *xr = x + r * ld_x + x_off + h * D;",
            "gated norm x window",
        ),
        ("dw_part[(ulong)blk * D + d] = s;", "gated norm dw partial"),
        (
            "const float g = gate[(ulong)r * ld_gate + gate_off + col];",
            "SwiGLU gate window",
        ),
        (
            "dup[(ulong)r * ld_dup + dup_off + col] = d * tessl_silu(g);",
            "SwiGLU dup window",
        ),
        (
            "const ulong gi = (ulong)r * ld_p + q_off + (ulong)h * 2u * D + D + d;",
            "output gate column",
        ),
        ("d_attn[(ulong)r * Hq * D + col] = g * s;", "output gate d_attn row"),
        ("acc += wc[j] * xc[(ulong)(e - hist) * ld_x];", "conv tap read"),
        (
            "device const float *xc = x + b * T * (ulong)ld_x + x_off + c;",
            "conv x batch row",
        ),
        (
            "device const float *dyc = dy + b * T * (ulong)ld_dy + dy_off + c;",
            "conv dy batch row",
        ),
        ("dx[row * ld_dx + dx_off + c] = acc;", "conv dx row"),
        (
            "const float dpre = dy[row * ld_dy + dy_off + c] * qwen35_silu_grad(pre);",
            "conv dw dy row",
        ),
        (
            "device float *out = dw_part + blk * ((ulong)C * KW) + (ulong)c * KW;",
            "conv dw partial",
        ),
        ("const ulong u0 = r0 * heads, u1 = r1 * heads;", "q/k norm unit range"),
        ("device const float *row = p + r * ld_p;", "q/k norm projection row"),
        ("device float *drow = dp + r * ld_p;", "q/k norm gradient row"),
        ("const ulong col = q_off + (ulong)j * 2u * D;", "q head column"),
        ("dq + (r * Hq + j) * (ulong)D", "dq row"),
        ("dk + (r * Hkv + h) * (ulong)D", "dk row"),
        ("device const float *src = dv + (r * Hkv + h) * (ulong)D;", "dv row"),
        ("part[(nblocks + blk) * D + d] = sk;", "k-norm partial"),
        ("s += dh[(ulong)pos[i] * hidden + col];", "embedding dh row"),
        ("dw[(ulong)uniq[u] * hidden + col] += s;", "embedding table row"),
        ("device float *drow = dp + r * ld;", "gate gradient row"),
        ("part[(nblocks + blk) * H + h] = acc_dt;", "dt_bias partial"),
        (
            "dst[(ulong)r * ld_dst + dst_off + c] = src[(ulong)r * ld_src + src_off + c];",
            "window copy",
        ),
        (
            "dst[(ulong)pos[i] * width + c] += src[(ulong)i * width + c];",
            "row scatter",
        ),
    ] {
        require(QWEN35_BWD, needle, what);
    }
}

/// AdamW and the squared norm walk every parameter window of the model, the
/// tied embedding's `[vocab, hidden]` included (5.1e8 elements at the 2B's
/// 248320 x 2048, past 2^28 and an eighth of u32's range in elements, which
/// a larger vocab or hidden size crosses); each element offset and the
/// squared norm's piece base are formed in 64 bits. The piece loop counts in
/// `uint` within one piece (at most 4096 elements), and the exact sum's
/// loop over pieces in `uint` below the host's 2^27 cap, so neither wraps.
#[test]
fn qwen35_adamw_offsets_are_widened() {
    for (needle, what) in [
        ("const ulong i = (ulong)r * ld + off + c;", "AdamW element"),
        (
            "const ulong base = (ulong)row * s.ld + s.off + c0;",
            "squared-norm piece base",
        ),
        (
            "const uint n = min(QWEN35_SQ_PIECE, s.width - c0);",
            "squared-norm piece length",
        ),
        (
            "const float x = c < n ? float(g[base + c]) : 0.0f;",
            "squared-norm element",
        ),
    ] {
        require(QWEN35_ADAMW, needle, what);
    }
}

/// The training attention indexes [B, T, H, 256] rows and [B, H, T]
/// log-sum-exp rows; at B = 8, T = 8192, H = 8 a row offset is past 2^27
/// elements times 256. Every row, plane and log-sum-exp offset is formed in
/// 64 bits (the MPP tensor views take i32 extents within one plane, which the
/// host bounds).
#[test]
fn attn_train_offsets_are_widened() {
    for (needle, what) in [
        (
            "const ulong row = ((b * T + t) * H + h) * (ulong)ATTN_BWD_D;",
            "dvec row",
        ),
        ("dvec[(ulong)bh * T + t] = s;", "dvec store"),
        (
            "const ulong q_base = (ulong)b * T * q_row + (ulong)h * D;",
            "query plane",
        ),
        (
            "const ulong kv_base = (ulong)b * T * kv_row + (ulong)hkv * D;",
            "key/value plane",
        ),
        (
            "lse_row[tid] = live ? lse[(ulong)bh * T + q0 + tid] : FLT_MAX;",
            "dq log-sum-exp read",
        ),
        (
            "lse_col[tid] = live ? lse[(ulong)bh * T + qb + tid] : FLT_MAX;",
            "dk/dv log-sum-exp read",
        ),
    ] {
        require(QWEN35_ATTN_BWD, needle, what);
    }
    require(
        ATTN_TILED_H,
        "lse[(ulong)bh * Tq + q0 + tid] =",
        "forward log-sum-exp store",
    );
}

/// The training gate kernel reads one fused-projection row per token and
/// writes a dense [rows, H] value; both offsets are formed in 64 bits.
#[test]
fn gdn_gate_offsets_are_widened() {
    require(
        QWEN35_GDN,
        "device const float *row = p + (ulong)r * ld;",
        "gate logits row",
    );
    require(QWEN35_GDN, "const ulong o = (ulong)r * H + h;", "gate value");
}

/// Every multi-dimensional offset in `kernels/whisper.metal` (conv1d im2col,
/// bias+GELU, positional add, token+pos embedding with clamped OOB ID,
/// residual add, LayerNorm cast, cross-attention Q/K/V/O + alignment output,
/// STFT/log-mel stages, and alignment z-score/median/mean) is formed in 64-bit
/// `ulong` arithmetic and uses `ulong` strided loop counters where needed.
#[test]
fn whisper_offsets_are_widened() {
    for (needle, what) in [
        ("const ulong col_width = (ulong)C_in * 3ul;", "conv1d im2col width"),
        (
            "out[(ulong)gid.y * col_width + (ulong)gid.x] = OutT(val);",
            "conv1d im2col store",
        ),
        (
            "const ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;",
            "bias gelu index",
        ),
        (
            "const ulong p_idx = ((ulong)pos_offset + (ulong)gid.y) * (ulong)dim + (ulong)gid.x;",
            "positional table index",
        ),
        (
            "const ulong t_idx = (ulong)(bad ? 0u : id) * (ulong)dim + (ulong)gid.x;",
            "clamped token embed index",
        ),
        (
            "device const float *xr = x + (ulong)row * (ulong)dim;",
            "layer norm input row",
        ),
        (
            "const ulong q_base = ((ulong)t_q * (ulong)H + (ulong)h) * 64ul;",
            "cross-attn Q/O base",
        ),
        (
            "for (ulong t_k = sgid; t_k < (ulong)T_enc; t_k += n_sg)",
            "cross-attn strided key loop",
        ),
        (
            "const ulong k_off = (t_k * (ulong)H + (ulong)h) * 64ul;",
            "cross-attn K base",
        ),
        (
            "const ulong v_off = (t_k * (ulong)H + (ulong)h) * 64ul;",
            "cross-attn V base",
        ),
        (
            "(((ulong)slot * (ulong)T_q + (ulong)t_q) * (ulong)T_enc)",
            "cross-attn alignment base",
        ),
        ("const ulong frame_base = (ulong)t * (ulong)hop;", "STFT frame base"),
        (
            "power[(ulong)t * 201ul + (ulong)k] = re * re + im * im;",
            "STFT power store",
        ),
        (
            "const ulong t = (ulong)blk * (ulong)tg_w + (ulong)lid;",
            "mel frame index",
        ),
        ("mel[(ulong)m * (ulong)n_frames + t] = lv;", "mel log10 store"),
        (
            "const ulong row_base = ((ulong)h * (ulong)n_tok + (ulong)tok) * (ulong)n_frames;",
            "alignment post-proc row base",
        ),
        (
            "for (ulong f = lid; f < (ulong)n_frames; f += tptg)",
            "alignment post-proc strided scan",
        ),
    ] {
        require(WHISPER, needle, what);
    }
}

/// The encoder attention indexes [B, T, H, D] queries and [B, T, Hkv, D]
/// keys/values at D = 512; a batch of 256 sequences of 8192 tokens puts a
/// query row past 2^32 elements. Every row, plane, window bound and output
/// offset is formed in 64 bits, and the device length is clamped first.
#[test]
fn encoder_attn_offsets_are_widened() {
    for (needle, what) in [
        (
            "const ulong base_row = (ulong)tgpig.x * RPT + sg * RPS;",
            "query row block",
        ),
        ("const ulong len = (ulong)min(lens[b], T);", "clamped device length"),
        (
            "const ulong kv_pos_stride = (ulong)Hkv * (D);",
            "key/value position stride",
        ),
        (
            "const ulong kv_head_base = (ulong)b * kv_capacity * kv_pos_stride + (ulong)hkv * (D);",
            "key/value plane",
        ),
        (
            "const ulong q_head_base = (ulong)b * T * q_pos_stride + (ulong)h * (D);",
            "query plane",
        ),
        (
            "const ulong my_hi = (w == 0ul) ? len : min(len, (ulong)t_q + w + 1ul);",
            "window end",
        ),
        (
            "const ulong o_off = q_head_base + (ulong)t_q * q_pos_stride;",
            "output row",
        ),
        (
            "const ulong kv_base = kv_head_base + t * kv_pos_stride;",
            "key/value row",
        ),
    ] {
        require(ENCODER_ATTN, needle, what);
    }
    // No encoder entry takes an `out_bf16` argument: each hands the shared
    // body a literal store-type flag, and the K/V capacity is slot 10. (The
    // bf16 *operand* kernels store O as f32 and pass the literal 0u; only the
    // `bf16o` entries store bf16, through the same macro with `bfloat` and the
    // literal 1u, asserted below.)
    for (src, name) in [
        (ENCODER_ATTN, "encoder_attn.metal"),
        (ENCODER_ATTN_TILED_H, "encoder_attn_tiled.h"),
    ] {
        assert!(
            !src.contains("out_bf16"),
            "{name} has an out_bf16 argument no caller binds"
        );
        require(
            src,
            "constant uint &kv_capacity [[buffer(10)]],",
            "key/value capacity slot",
        );
    }
    // The tiled entries clamp the device length before it bounds an extent,
    // in both operand precisions, and hand the body a literal 0 for out_bf16.
    assert_eq!(
        ENCODER_ATTN_TILED_H
            .matches("const uint len = min(lens[tgpig.y / H], T);")
            .count(),
        2,
        "the f32 and the bf16 tiled entries each clamp the device length"
    );
    // The f32-operand entry passes the literal 0u; the bf16-operand body takes
    // the flag from its macro parameter, and its three instantiations are
    // fixed: float output (`0u`) for the operand kernels, bfloat output (`1u`)
    // for the `bf16o` ones.
    assert_eq!(
        ENCODER_ATTN_TILED_H
            .matches("0ul, 0ul, 0u, kv_capacity, window")
            .count(),
        1,
        "the f32 tiled entry passes no position offsets and no bf16 output"
    );
    assert_eq!(
        ENCODER_ATTN_TILED_H
            .matches("0ul, 0ul, OBF, kv_capacity, window")
            .count(),
        1,
        "the bf16 tiled body passes no position offsets and its macro's store flag"
    );
    for (needle, what) in [
        ("P, float, 0u)", "bf16 operand entries store f32"),
        ("P, bfloat, 1u)", "bf16o entries store bf16"),
        ("S, float, 0u)", "mixed-operand entries store f32"),
    ] {
        assert_eq!(
            ENCODER_ATTN_TILED_H.matches(needle).count(),
            1,
            "{what}: one macro each"
        );
    }
    assert_eq!(
        ENCODER_ATTN
            .matches("ENCODER_TILED_BF16_OUT_KERNEL(encoder_attn_tiled_bf16o_")
            .count(),
        3,
        "one bf16-output entry per bf16 head dim"
    );
    // The store is `attn_rows.h`'s, shared with `flash_attn_rows`.
    require(
        ATTN_ROWS_H,
        "const ulong d0 = o_off + 4u * (dl + j * R);",
        "output column (attn_rows.h)",
    );
}

/// The affine dequant forms its first code index (up to 8 codes per word, so
/// past `u32::MAX` for a `u32` grid) and its group index in 64 bits. The only
/// `uint` index is the thread's own word, and the host refuses more packed
/// words than `uint` holds before it dispatches.
#[test]
fn dequant_affine_offsets_are_widened() {
    for (needle, what) in [
        ("if (gid >= n_words) return;", "grid guard"),
        ("const ulong first = (ulong)gid * CODES;", "first code index"),
        ("const ulong group = first >> group_shift;", "group index"),
        ("store_pairs(out + first, pairs);", "output base"),
    ] {
        require(DEQUANT_AFFINE, needle, what);
    }
    forbid(DEQUANT_AFFINE, "const uint first", "dequant_affine first code index");
    forbid(DEQUANT_AFFINE, "const uint group", "dequant_affine group index");
    require(DEQUANT_RS, "if words > u32::MAX as usize {", "dequant host word bound");
    // `plan` drops its whole-word check on this premise: every group size is a power of two, a
    // multiple of 8 and at least 32 (the smallest the kernel is documented and tested for).
    require(
        DEQUANT_RS,
        "g.is_power_of_two() && g >= 32 && g.is_multiple_of(8)",
        "dequant group size premise",
    );
}

#[test]
fn dequant_fp8_and_kv_paged_offsets_are_widened() {
    for (needle, what) in [
        ("const ulong elem_idx = (ulong)i;", "dequant_fp8 elem_idx"),
        ("const ulong group = elem_idx >> group_shift;", "dequant_fp8 group"),
        ("data[(ulong)data_first + elem_idx]", "dequant_fp8 data read"),
        ("scales[(ulong)scales_first + group]", "dequant_fp8 scales read"),
    ] {
        require(DEQUANT_FP8, needle, what);
    }
    for (needle, what) in [
        ("x[(ulong)first + (ulong)j]", "check_finite_fp8 read"),
        (
            "const ulong dst_idx = (ulong)cache_first + (ulong)b * cap_span + (ulong)slot * row + (r - t * row);",
            "kv_write_typed dst_idx",
        ),
        (
            "const ulong qbase = (((ulong)b * tq + i) * heads + hh) * d;",
            "cached_attn_typed qbase",
        ),
        (
            "const ulong pb = ((((ulong)b * tq + i) * heads + hh) * splits + split) * (d + 2u);",
            "cached_attn_typed pb",
        ),
        (
            "const ulong at = pb + (ulong)s * (d + 2u);",
            "cached_attn_merge split offset",
        ),
        (
            "const ulong dst_idx = (ulong)pool_first + (ulong)slot * row + col;",
            "paged_kv_write dst_idx",
        ),
        (
            "const ulong kb = ((ulong)blk * block_size + off) * row_stride + (ulong)kh * d;",
            "paged_attn kb",
        ),
    ] {
        require(KV_PAGED, needle, what);
    }
}

/// Segment means read [rows, D] and write [S, D]; normalize walks rows spaced
/// `ld` apart. Every element and row offset is formed in 64 bits, and the
/// device ranges are clamped to `rows` before any address is formed.
#[test]
fn embed_pool_offsets_are_widened() {
    for (needle, what) in [
        ("const ulong n = (ulong)S * D;", "grid extent"),
        (
            "const uint end = min(segments[2u * s + 1u], rows);",
            "clamped segment end",
        ),
        ("acc += x[(ulong)r * D + d];", "segment row read"),
        ("out[(ulong)s * D + d] =", "segment mean store"),
        ("device float *r = x + (ulong)row * ld;", "normalize row"),
    ] {
        require(EMBED_POOL, needle, what);
    }
}

/// The vision tower's kernels form every row base, cache slot, table row and
/// member row in 64 bits, and clamp or bound the device-held indices (the
/// positions, the pool offsets and members) before any address is formed.
#[test]
fn embedgemma2_vision_offsets_are_widened() {
    for (needle, what) in [
        // The norm + axial RoPE + K/V store.
        ("const ulong unit = (ulong)tg * (tptg / 32u) + sg;", "simdgroup unit"),
        ("if (unit >= (ulong)B * T * per_row) return;", "unit bound"),
        ("if (t >= (ulong)kv_capacity) return;", "slot bound"),
        ("device const float *row = p + r * (ulong)ld_p;", "projection row"),
        ("const float pos_x = (float)positions[2ul * r];", "x position"),
        (
            "const ulong slot = ((b * kv_capacity + t) * Hkv + h) * (ulong)D;",
            "cache slot",
        ),
        // Both stored types run that one unit (the bf16 kernel is an
        // instantiation, not a second copy of the arithmetic).
        (
            "VISION_QKV_KERNEL(vision_qkv_norm_rope_f32, float)",
            "f32 instantiation",
        ),
        (
            "VISION_QKV_KERNEL(vision_qkv_norm_rope_bf16, bfloat)",
            "bf16 instantiation",
        ),
        (
            "vision_qkv_norm_rope_unit(p, q_norm_w, k_norm_w, q_out, k_cache, v_cache,",
            "kernels call the shared unit",
        ),
        // The position embedding add.
        ("const ulong o = (ulong)r * D + c;", "pos embed element"),
        ("const ulong xi = (ulong)clamp(x, 0, last);", "clamped x row"),
        ("float(table[((ulong)table_len + yi) * D + c])", "y table row"),
        // The pool.
        (
            "const uint end = min(offsets[s + 1u], n_members);",
            "clamped member range",
        ),
        ("if (m < rows) {", "member row bound"),
        ("acc += h[(ulong)m * D + c] * weight;", "member row read"),
        ("out[(ulong)s * D + c] = acc * scale;", "pooled store"),
    ] {
        require(EMBEDGEMMA2_VISION, needle, what);
    }
}

/// The audio tower's kernels address rows of up to 16384 frames, 64 mel
/// positions and 512 channels (`MAX_FRAMES_PER_FORWARD`, the first conv's
/// output), so every row base is formed in 64 bits before it is multiplied by
/// a width, and the clip table is indexed by a widened clip.
#[test]
fn embedgemma2_audio_offsets_are_widened() {
    for (needle, what) in [
        (
            "device const uint *c = clips + (ulong)tg.y * EGA_CLIP_WORDS;",
            "clip table row",
        ),
        ("feats[(ulong)(frame0 + (uint)r) * mels + (uint)col]", "frame read"),
        (
            "device float *o = out + ((ulong)(mid0 + t1) * mels1 + f1) * channels;",
            "first conv output row",
        ),
        (
            "const ulong row_base = (ulong)(mid0 + (uint)r1) * mels1;",
            "second conv input row",
        ),
        ("mid[(row_base + (uint)f) * c0 + ci]", "second conv input read"),
        (
            "device const float *wk = w + (ulong)(kh * 3u + kw) * c0 * c1;",
            "second conv tap weights",
        ),
        ("wk + (ulong)kt * c1 + n * 8u", "second conv weight tile"),
        ("wk[(ulong)kk * c1 + co]", "second conv weight edge tile"),
        (
            "device float *o = out + ((ulong)(row0 + t2) * mels2 + f2) * c1;",
            "second conv output row",
        ),
        ("const ulong base = (ulong)row * p.dim;", "norm row"),
        (
            "device const float *g = x + (ulong)(row0 + (uint)s) * 2u * hidden;",
            "light conv GLU input row",
        ),
        ("const ulong o = (ulong)(row0 + t) * hidden;", "light conv output row"),
        ("w[(ulong)ch * p.taps + j]", "light conv tap weight"),
        ("const ulong col0 = (ulong)h * p.head_dim;", "attention head column"),
        (
            "q[(ulong)(row0 + t) * p.stride + p.q_off + col0 + d]",
            "attention query row",
        ),
        (
            "k + (ulong)(row0 + (uint)kp) * p.stride + p.k_off + col0",
            "attention key row",
        ),
        (
            "v + (ulong)(row0 + kp) * p.stride + p.v_off + col0",
            "attention value row",
        ),
        ("rel + (ulong)(j - i) * hidden + col0", "relative key row"),
        (
            "const ulong o = (ulong)(row0 + t) * hidden + col0;",
            "attention output row",
        ),
    ] {
        require(EMBEDGEMMA2_AUDIO, needle, what);
    }
}

/// The text encoder's fused row passes take `rows` up to 32,768 sequences'
/// padded tokens (the per-layer-input norm sees `rows * layers` rows of 512),
/// so every row base is formed in 64 bits before it is multiplied by `dim`,
/// and the per-lane column scans cannot roll a `uint` counter over.
#[test]
fn embedgemma2_text_offsets_are_widened() {
    for (needle, what) in [
        (
            "device const float *yin = y + (ulong)row * dim;",
            "residual add input row",
        ),
        ("device float *rrow = resid + (ulong)row * dim;", "residual row"),
        ("device OUT_T *orow = out + (ulong)row * dim;", "normed output row"),
        ("device bfloat *crow = copy + (ulong)row * dim;", "bf16 copy row"),
        ("device float *xrow = x + (ulong)row * dim;", "scaled row"),
        ("for (ulong d = lid; d < (ulong)dim; d += tptg)", "column scan"),
    ] {
        require(EMBEDGEMMA2_TEXT, needle, what);
    }
    assert!(
        !EMBEDGEMMA2_TEXT.contains("for (uint d = lid; d < dim; d += tptg)"),
        "a 32-bit column counter could roll over on a wide row"
    );
}

/// The bound-tensor probes index the tensor only inside its own extents, and
/// widen the one raw buffer offset they form.
#[test]
fn mtl_tensor_probe_offsets_are_widened() {
    for (needle, what) in [
        ("if (c >= cols || r >= rows) { return; }", "extent guard"),
        ("out[(ulong)r * (ulong)cols + (ulong)c] =", "read-out store"),
    ] {
        require(MTL_TENSOR, needle, what);
    }
}

/// The BERT row kernels address `[rows, dim]` rows and the `[vocab, dim]`
/// embedding tables, and the sparse max reads `[rows, V]` logits: every row
/// base is formed in 64 bits. The bias kernels' flat `gid` and the sparse
/// max's `S * V` grid are bounded to `u32` on the host (`bert::bias_add` /
/// `bias_gelu_erf` refuse more elements, and `dispatch_1d` refuses a larger
/// grid).
#[test]
fn bert_offsets_are_widened() {
    for (needle, what) in [
        (
            "device const float *wr = word + (ulong)(bad ? 0u : id) * dim;",
            "word embedding row",
        ),
        (
            "device const float *pr = pos + (ulong)(row % seq) * dim;",
            "position embedding row",
        ),
        ("device float *o = out + (ulong)row * dim;", "output row"),
        ("device const float *yr = y + (ulong)row * dim;", "residual input row"),
        ("device float *rr = resid + (ulong)row * dim;", "residual row"),
        ("device const float *xr = x + (ulong)row * dim;", "layer-norm input row"),
        ("if ((ulong)gid >= (ulong)S * V) return;", "sparse max grid guard"),
        (
            "const uint end = min(segments[2u * s + 1u], rows);",
            "clamped segment end",
        ),
        ("m = max(m, logits[(ulong)r * V + v]);", "logits row"),
        ("device float *p = pooled + (ulong)s * V + v;", "pooled store"),
    ] {
        require(BERT, needle, what);
    }
}

/// The stored-precision AdamW and the window casts address packed `[in,
/// total]` projections through `(row, ld, off)`: every window element is
/// formed in 64 bits. Dense state indices are `uint`, bounded on the host by
/// `Window::check` (every count fits `u32`), so a grid of 256-thread blocks
/// over them ends at thread `2^32 - 1` at most. The head's chunks and the
/// token rows into a bank embedding (`[vocab, hidden]`, 6.4e8 elements at
/// the 4B's shapes) form every bank, chunk and side-row offset in 64 bits.
#[test]
fn qwen35_train_storage_offsets_are_widened() {
    for (needle, what) in [
        (
            "const ulong wi = (ulong)r * ld + off + (live ? i - r * width : 0u);",
            "AdamW window element",
        ),
        (
            "dst[(ulong)gid.y * dst_ld + dst_off + gid.x] = D(float(src[(ulong)gid.y * src_ld + src_off + gid.x]));",
            "window cast element",
        ),
        (
            "const float s = has_src != 0u ? src[(ulong)gid.y * hidden + gid.x] : 0.0f;",
            "head chunk element",
        ),
        ("side[(ulong)u * hidden + gid.x] = s;", "head chunk token row"),
        (
            "qwen35_deliver_into(bank[(ulong)row * hidden + gid.x], s, add);",
            "head chunk bank element",
        ),
        (
            "qwen35_deliver_into(bank[(ulong)uniq[gid.y] * hidden + gid.x], side[(ulong)gid.y * hidden + gid.x], add);",
            "token row bank and side elements",
        ),
    ] {
        require(QWEN35_TRAIN_STORAGE, needle, what);
    }
}

/// `i8_validate`'s host half, shared by the int8 and W4A8 tests: one validator
/// bounds every operand extent the kernels cast to `int`, and both public
/// entries run it before they encode (or, for W4A8, probe or unpack).
fn require_shared_i8_validator(label: &str) {
    require(GEMM_RS, "if numel > i32::MAX as usize", label);
    require(I8_PIPELINE_RS, "fn validate<'a>(", label);
    require(
        I8_PIPELINE_RS,
        "for (numel, what) in [(a_elems, \"a\"), (b_elems, \"b\"), (c_elems, \"c\")] {",
        label,
    );
    require(
        I8_PIPELINE_RS,
        "crate::gemm::require_i32_extent(numel, &format!(\"{entry} {what}\"))?;",
        label,
    );
    let validated = |entry: &str, first_work: &str| {
        let call = I8_PIPELINE_RS
            .find(&format!("entry: \"{entry}\","))
            .unwrap_or_else(|| panic!("{label}: {entry} no longer calls validate"));
        let work = I8_PIPELINE_RS[call..]
            .find(first_work)
            .unwrap_or_else(|| panic!("{label}: {entry} lost {first_work:?}"));
        assert!(work > 0, "{label}: {entry} does work before validating");
    };
    validated("gemm_i8", "dispatch_i8(rt, a, b, c, (m, n, k), &checked");
    validated("gemm_w4a8", "probe_int4b(rt)?;");
    validated("gemm_w4a8", "let count = numel(&[n, k], \"gemm_w4a8\")?;");
}

/// The int8 GEMM, GEMV and row quantize. The tiled kernels build their tensors
/// from `int` extents, so every operand is bounded by the host's
/// `require_i32_extent`; every raw address is widened before the multiply.
#[test]
fn i8_w8a8_extents_are_host_bounded_and_addresses_are_widened() {
    let label = "i8_w8a8";
    require_shared_i8_validator(label);
    require(I8_W8A8, "#include \"i8_tile_walk.h\"", label);
    require(I8_W8A8, "dextents<int, 2>{(int)K, (int)M}", label);
    require(I8_W8A8, "dextents<int, 2>{(int)N, (int)K}", label);
    require(I8_W8A8, "dextents<int, 2>{(int)K, (int)N}", label);
    require(I8_W8A8, "ulong i = (ulong)m * (ulong)N + (ulong)n;", label);
    require(I8_W8A8, "b_scale[(ulong)g * N + (ulong)n]", label);
    require(I8_W8A8, "b_scale[(ulong)g * N + n]", label);
    require(I8_W8A8, "B[(ulong)n * K + k]", label);
    require(I8_W8A8, "B[(ulong)k * N + n]", label);
    require(I8_W8A8, "x[(ulong)row * cols + c]", label);
    require(I8_W8A8, "q[(ulong)row * cols + c] = (int8_t)qi;", label);
    forbid(I8_W8A8, "B[n * K + k]", label);
    forbid(I8_W8A8, "B[k * N + n]", label);
    forbid(I8_W8A8, "b_scale[g * N + n]", label);
    forbid(I8_W8A8, "x[row * cols + c]", label);
    forbid(I8_W8A8, "q[row * cols + c]", label);
    forbid(I8_W8A8, "dextents<int64_t", label);
    // The tile walk's panel gate multiplies N * K, and its tile counts are
    // bounded by the m*n and n*k extents the validator caps.
    require(
        I8_TILE_WALK_H,
        "(ulong)N * (ulong)K >= I8_PANEL_MIN_B_ELEMS",
        "i8_tile_walk.h",
    );
    forbid(I8_TILE_WALK_H, "N * K >= I8_PANEL_MIN_B_ELEMS", "i8_tile_walk.h");
    // Row quantize has no i32 extent guard: its addresses are all `ulong`, and
    // its grid is one threadgroup per row (`rows` is a `u32`).
    require(
        I8_PIPELINE_RS,
        "dispatch_groups(rt, &p, rows as usize, 256, |bnd| {",
        "quantize_i8_rows grid",
    );
}

/// The W4A8 int4b kernels and the zero-point-8 unpack. Both arms run the shared
/// validator, so `a`, `n*k` and `c` are within `i32::MAX` before the `int`
/// extents here, or the unpack's `uint` thread id, can wrap.
#[test]
fn w4a8_extents_are_host_bounded_and_addresses_are_widened() {
    let label = "w4a8_tensorops";
    require_shared_i8_validator(label);
    require(W4A8_TENSOROPS, "#include \"i8_tile_walk.h\"", label);
    require(W4A8_TENSOROPS, "dextents<int32_t, 2>{K, N}, array<int, 2>{1, K}", label);
    require(
        W4A8_TENSOROPS,
        "dextents<int32_t, 2>{(int)K, (int)M}, array<int, 2>{1, (int)K}",
        label,
    );
    require(W4A8_TENSOROPS, "ulong i = (ulong)m * (ulong)N + (ulong)n;", label);
    require(W4A8_TENSOROPS, "b_scale[(ulong)g * N + (ulong)n]", label);
    require(W4A8_TENSOROPS, "ulong elems = (ulong)N * (ulong)K;", label);
    require(W4A8_TENSOROPS, "if ((ulong)gid >= elems) return;", label);
    require(W4A8_TENSOROPS, "packed[(ulong)n * (K / 2u) + (k >> 1u)]", label);
    forbid(W4A8_TENSOROPS, "packed[n * (K / 2u)", label);
    forbid(W4A8_TENSOROPS, "b_scale[g * N + n]", label);
    forbid(W4A8_TENSOROPS, "dextents<int64_t", label);
    // The unpack's `uint` thread id and its `out[gid]` store are in range
    // because the validator caps n * k at i32::MAX before the allocation.
    require(I8_PIPELINE_RS, "let count = numel(&[n, k], \"gemm_w4a8\")?;", label);
    require(I8_PIPELINE_RS, "dispatch_1d(rt, &p, count, |bnd| {", label);
}

/// TimesFM 3's QK prep and head-dim-80 attention. Every buffer address is
/// `ulong` arithmetic. The only 32-bit products are `rows * H` (and twice it)
/// in the QK prep and `seqs * H` in the attention grid: the host dispatches
/// the prep's `2 * rows * H` threads through `dispatch_1d`, which refuses a
/// grid over `u32::MAX`, and the forward refuses more than `MAX_ROWS` patch
/// rows, so neither wraps.
#[test]
fn timesfm3_addresses_are_widened_and_rows_are_host_capped() {
    let label = "timesfm3";
    require(
        TIMESFM3,
        "(is_k ? K : Q) + (ulong)m * H * TFM3_D + (ulong)h * TFM3_D;",
        label,
    );
    require(TIMESFM3, "const ulong t = (ulong)(m % n) * TFM3_HALF;", label);
    require(
        TIMESFM3,
        "const ulong base_row = (ulong)tgpig.x * RPT + sg * RPS;",
        label,
    );
    require(TIMESFM3, "const ulong row_stride = (ulong)H * 80u;", label);
    require(
        TIMESFM3,
        "const ulong seq_base = (ulong)(s / P) * S1 + (ulong)(s % P) * S2;",
        label,
    );
    require(
        TIMESFM3,
        "const ulong o_off = (seq_base + (ulong)t_q * S3) * row_stride + head;",
        label,
    );
    require(
        TIMESFM3,
        "const ulong kv = (seq_base + t * S3) * row_stride + head;",
        label,
    );
    forbid(TIMESFM3, "(is_k ? K : Q) + m * H", label);
    forbid(TIMESFM3, "(seq_base + t_q * S3)", label);
    require(TIMESFM3_RS, "let threads = 2 * rows * h as usize;", label);
    require(TIMESFM3_RS, "dispatch_1d(rt, &prep, threads, |bnd| {", label);
    require(DISPATCH_RS, "if n > u32::MAX as usize {", label);
    require(TIMESFM3_RS, "pub const MAX_ROWS: usize = 8192;", label);
    require(TIMESFM3_RS, "if rows > MAX_ROWS {", label);
}

/// Every `.metal` file under `kernels/` is either inspected by this file or listed
/// in `EXEMPT_KERNELS` with a real reason, and neither list names a missing file.
#[test]
fn every_kernel_source_is_inspected_or_explicitly_exempt() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/kernels");
    let mut found = Vec::new();
    let mut stack = vec![std::path::PathBuf::from(root)];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("kernels directory is readable") {
            let path = entry.expect("readable directory entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "metal") {
                let rel = path
                    .strip_prefix(root)
                    .expect("walked from the kernels root")
                    .to_string_lossy()
                    .into_owned();
                found.push(rel);
            }
        }
    }
    found.sort();
    assert!(!found.is_empty(), "no kernel sources found under {root}");

    let mut accounted: Vec<&str> = INSPECTED_KERNELS.to_vec();
    accounted.extend(EXEMPT_KERNELS.iter().map(|(name, _)| *name));
    accounted.sort_unstable();

    let unaccounted: Vec<&String> = found
        .iter()
        .filter(|name| !accounted.contains(&name.as_str()))
        .collect();
    assert!(
        unaccounted.is_empty(),
        "these kernel sources are neither inspected nor exempt: {unaccounted:?}. \
         Add index-arithmetic assertions for them, or list them in \
         EXEMPT_KERNELS with the reason they need none."
    );

    let stale: Vec<&&str> = accounted
        .iter()
        .filter(|name| !found.iter().any(|f| f == *name))
        .collect();
    assert!(
        stale.is_empty(),
        "these kernel sources are listed but no longer exist: {stale:?}"
    );

    for (name, reason) in EXEMPT_KERNELS {
        assert!(
            reason.len() > 40,
            "exemption for {name} needs a reason, not a placeholder"
        );
    }
}

/// The transpose and simdgroup GEMM address math is widened, and the TensorOps
/// tiles that keep `uint` arithmetic are safe only behind the host's signed-32-bit guard.
#[test]
fn utility_and_simdgroup_pointer_math_is_explicitly_wide() {
    require(
        UTILS,
        "if ((ulong)gid >= (ulong)rows * cols) return;",
        "transpose extent guard",
    );
    require(SIMD_GEMM, "A + (ulong)row0 * K + k0", "simdgroup A tile address");
    require(SIMD_GEMM, "C[(ulong)r*N+c]", "simdgroup edge store address");
    forbid(UTILS, "if (gid >= rows * cols) return;", "transpose extent guard");
    forbid(SIMD_GEMM, "A + row0 * K + k0", "simdgroup A tile address");
    forbid(SIMD_GEMM, "C[r*N+c]", "simdgroup edge store address");

    // TensorOps still uses some `uint` tile arithmetic. That is safe only while
    // every public GEMM operand stays below the stricter signed-32-bit MPP
    // contract, which also puts every logical element address below `u32::MAX`.
    require(
        GEMM_RS,
        "if numel > i32::MAX as usize",
        "TensorOps host addressability contract",
    );
    for (source, call, label) in [
        (
            GEMM_RS,
            "require_i32_extent(t.numel(), \"GEMM\")?",
            "validate_gemm extent guard",
        ),
        (
            GEMM_RS,
            "require_i32_extent(t.numel(), \"batched GEMM\")?",
            "gemm_batched extent guard",
        ),
        (
            NN_RS,
            "crate::gemm::require_i32_extent(numel, what)?",
            "gemm_i8_dequant extent guard",
        ),
    ] {
        require(source, call, label);
    }
    // Every TensorOps pipeline the crate looks up outside gemm.rs must be one
    // whose entry point is listed above.
    assert_eq!(
        NN_RS.matches("pipeline(\"matmul2d_tensorops").count(),
        1,
        "a new TensorOps entry point in nn.rs must pass require_i32_extent"
    );
    assert!((i32::MAX as u64) < u64::from(u32::MAX));
}

/// `gemm_q4_mlx_tensorops_g*` indexes in `int` (extents, strides, the scale/bias
/// table at `n * groups + g`) and widens only the activation row base. That is
/// safe exactly because the entry refuses every product it forms over
/// `i32::MAX` before any buffer length or encode; this pins both halves.
#[test]
fn gemm_q4_mlx_tensorops_ints_are_bounded_by_the_host_extent_guard() {
    require(
        GEMM_Q4_MLX_TENSOROPS,
        "A + (long)row * K",
        "MLX Q4 TensorOps activation row base",
    );
    require(
        GEMM_Q4_MLX_TENSOROPS,
        "sb[n * groups + g]",
        "MLX Q4 TensorOps scale table",
    );
    require(
        GEMM_Q4_MLX_TENSOROPS,
        "dextents<int32_t, 2>{K, N}",
        "MLX Q4 TensorOps weight extents",
    );
    let entry = NN_RS
        .split("pub fn gemm_q4_mlx_tensorops(")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("gemm_q4_mlx_tensorops body");
    // The products the kernel indexes with, as the guard list names them (the
    // text before the buffer-length checks, so a later reuse cannot satisfy it).
    let guard = entry
        .split("bank.validate")
        .next()
        .expect("guard precedes bank.validate");
    for products in [
        "elems(m, k, WHAT)?",
        "elems(n, k, WHAT)?",
        "elems(m, n, WHAT)?",
        "elems(n, groups, WHAT)?",
    ] {
        require(guard, products, "gemm_q4_mlx_tensorops extent guard");
    }
    require(
        entry,
        "crate::gemm::require_i32_extent(numel, what)?",
        "gemm_q4_mlx_tensorops extent guard",
    );
    assert!(
        entry.find("require_i32_extent").unwrap() < entry.find("bank.validate").unwrap(),
        "the extent guard must run before the buffer-length checks"
    );
}

/// `gemm_q8_tensorops_g*` indexes in `int` (extents, strides, the scale and
/// zero tables at `n * groups + g`) and widens the activation row base. The
/// entry refuses every product it forms over `i32::MAX` before any buffer
/// length or encode.
#[test]
fn gemm_q8_tensorops_ints_are_bounded_by_the_host_extent_guard() {
    require(
        GEMM_Q8_TENSOROPS,
        "A + (long)row * K",
        "Q8 TensorOps activation row base",
    );
    require(GEMM_Q8_TENSOROPS, "scales[n * groups + g]", "Q8 TensorOps scale table");
    require(GEMM_Q8_TENSOROPS, "zeros[n * groups + g]", "Q8 TensorOps zero table");
    require(
        GEMM_Q8_TENSOROPS,
        "dextents<int32_t, 2>{K, N}",
        "Q8 TensorOps weight extents",
    );
    let entry = NN_RS
        .split("pub fn gemm_q8_tensorops(")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("gemm_q8_tensorops body");
    let guard = entry
        .split("require::<i8>")
        .next()
        .expect("guard precedes the buffer-length checks");
    for products in [
        "elems(m, k, WHAT)?",
        "elems(n, k, WHAT)?",
        "elems(m, n, WHAT)?",
        "elems(n, groups, WHAT)?",
    ] {
        require(guard, products, "gemm_q8_tensorops extent guard");
    }
    require(
        entry,
        "crate::gemm::require_i32_extent(numel, what)?",
        "gemm_q8_tensorops extent guard",
    );
    assert!(
        entry.find("require_i32_extent").unwrap() < entry.find("require::<i8>").unwrap(),
        "the extent guard must run before the buffer-length checks"
    );
}

/// `conv2d_tensorops.metal` does its tensor-level arithmetic in `uint`/`int` (the pack's
/// `n * C + c` and `n * Hp + hp`, the weights kernel's `CO * CI * K * K`, the op's extents and
/// strides) and widens only the final element offsets. That is safe exactly because
/// `conv::conv2d_nchw` refuses, before any pipeline lookup, allocation or encode, every tensor the
/// kernels span (x, y, the padded NHWC scratch and the HWIO weights) over `i32::MAX` elements, and
/// refuses a pad whose padded size wraps. Every uint product is a sub-product of one of those
/// element counts (each factor is at least 1), so it is below `i32::MAX`, below `u32::MAX`.
#[test]
fn conv2d_tensorops_ints_are_bounded_by_the_host_extent_guard() {
    // Kernel: the products that stay narrow, and the offsets that widen.
    for (needle, what) in [
        (
            "x[((ulong)(n * C + c) * H + (uint)h) * W + (uint)w]",
            "pack source offset",
        ),
        (
            "xp[((ulong)(n * Hp + hp) * Wp + wp) * C + c]",
            "pack destination offset",
        ),
        ("const uint total = CO * CI * K * K;", "weights element count"),
        (
            "device float *yn = y + (ulong)n * CO * OH * OW + (ulong)h0 * OW;",
            "output image base",
        ),
        ("yn[(ulong)o * OH * OW + w]", "output channel plane"),
        ("array<int, 4>{1, CI, CI * Wp, CI * Wp * Hp}", "padded input strides"),
        ("array<int, 4>{1, CO, CO * CI, CO * CI * K}", "weights strides"),
        ("dextents<int, 4>{CI, Wp, Hp, N}", "padded input extents"),
        ("dextents<int, 4>{CO, CI, K, K}", "weights extents"),
    ] {
        require(CONV2D_TENSOROPS, needle, what);
    }
    // Host: the helper that names the bound, and the call that runs it before any work.
    let int_scratch = CONV_RS
        .split("fn int_scratch(")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("int_scratch body");
    for (needle, what) in [
        ("e <= i32::MAX as usize", "i32 bound"),
        ("int(xp).is_some()", "padded input scratch bound"),
        ("int(wh).is_some()", "HWIO weights bound"),
        ("int(&[n, c_out, oh, ow]).is_some()", "output bound"),
        ("int(&[n, c_in, h, wd]).is_some()", "input bound"),
        (
            ".try_fold(1usize, |a, &d| a.checked_mul(d))",
            "overflow-checked product",
        ),
    ] {
        require(int_scratch, needle, what);
    }
    require(
        CONV_RS,
        "pad.checked_mul(2).and_then(|p| p.checked_add(d))",
        "padded size is overflow-checked",
    );
    forbid(CONV_RS, "h + 2 * pad", "conv2d_nchw padded height");
    let entry = CONV_RS
        .split("pub fn conv2d_nchw(")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("conv2d_nchw body");
    let guard = entry
        .find("int_scratch(n, c_in, c_out, oh, ow, h, wd)")
        .expect("conv2d_nchw runs the int extent guard");
    for later in ["rt.pipeline(", "alloc_tensor_unzeroed(", "with_binder("] {
        assert!(
            guard < entry.find(later).expect("conv2d_nchw body has this step"),
            "the extent guard must run before {later}"
        );
    }
    // Every dispatch of these kernels lives in conv.rs: a second host entry would need the guard.
    assert_eq!(
        CONV_RS.matches("rt.pipeline(").count(),
        3,
        "a new conv2d pipeline lookup must pass int_scratch"
    );
    assert!((i32::MAX as u64) < u64::from(u32::MAX));
}

/// `conv2d_nchw` checks its three fixed-size launches against the resolved pipelines before it
/// allocates or encodes anything, and the check names the same constants the dispatches launch with.
#[test]
fn conv2d_checks_fixed_launch_geometry_before_encoding() {
    let entry = CONV_RS
        .split("pub fn conv2d_nchw(")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("conv2d_nchw body");
    let check = entry
        .find("check_launch_limits(")
        .expect("conv2d_nchw checks its launch geometry against the pipelines");
    for later in ["alloc_tensor_unzeroed(", "with_binder("] {
        assert!(
            check < entry.find(later).expect("conv2d_nchw body has this step"),
            "the launch-limit check must run before {later}"
        );
    }
    let checked = &entry[check..];
    let checked = &checked[..checked.find(")?;").expect("the check call ends")];
    for (named, launched) in [
        ("(&*weights_p, WEIGHTS_TG)", "mtl_size(WEIGHTS_TG, 1, 1)"),
        ("(&*pack_p, PACK_TG.0 * PACK_TG.1)", "mtl_size(PACK_TG.0, PACK_TG.1, 1)"),
        ("(&*tops_p, TOPS_TG)", "mtl_size(TOPS_TG, 1, 1)"),
    ] {
        assert!(checked.contains(named), "the launch check must cover {named}");
        assert_eq!(
            entry.matches(launched).count(),
            1,
            "the dispatch must launch with the checked size {launched}"
        );
    }
    assert_eq!(
        entry.matches("bnd.dispatch(").count(),
        3,
        "a new conv2d dispatch must be added to the launch-limit check"
    );
}

/// The vision qkv/norm/rope launch assumes `SIMD_WIDTH`-lane simdgroups, so it verifies the
/// pipeline's width before dispatching with that assumption.
#[test]
fn vision_qkv_norm_rope_checks_simd_width_before_dispatch() {
    let entry = EMBEDGEMMA2_VISION_RS
        .split("fn axial_qkv_norm_rope_to(")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("axial_qkv_norm_rope_to body");
    let check = entry
        .find("check_simd_width(rt, &p, SIMD_WIDTH)")
        .expect("axial_qkv_norm_rope_to checks the simdgroup width it launches with");
    let launch = entry
        .find("dispatch_2d_tg(")
        .expect("axial_qkv_norm_rope_to dispatches");
    assert!(check < launch, "the simd-width check must run before dispatch_2d_tg");
    assert!(
        entry[launch..].contains("SIMDGROUPS * SIMD_WIDTH"),
        "the launch must use the same SIMD_WIDTH the check verified"
    );
}

/// The emeans kernel forms its row, partition and histogram offsets in 64 bits
/// (no narrow form remains), and the host guards each extent against i32 overflow.
#[test]
fn emeans_offsets_are_widened() {
    let label = "emeans.metal";
    for fragment in [
        "const ulong base = (ulong)j * (ulong)d;",
        "const ulong base = (ulong)row * (ulong)d;",
        "ds_bf16_bits[(ulong)src_r * (ulong)d + (ulong)col]",
        "ds_f32[(ulong)src_r * (ulong)d + (ulong)col]",
        "device ElemT *C_part = C_eff + (ulong)c_start * (ulong)d;",
        "const ulong p_off = (ulong)part_c * (ulong)M + (ulong)row;",
        "X_bf16[(ulong)(row0 + r) * (ulong)d + k0 + (ulong)kk]",
        "C_bf16[(ulong)(c_start + loc_c) * (ulong)d + k0 + (ulong)kk]",
        "X_f32[(ulong)(row0 + r) * (ulong)d + k0 + (ulong)kk]",
        "C_f32[(ulong)(c_start + loc_c) * (ulong)d + k0 + (ulong)kk]",
        "const ulong off = (ulong)p * (ulong)M + (ulong)row;",
        "radix_hist[(ulong)tid * (ulong)num_tiles + (ulong)tg]",
        "slice_partials[(ulong)slice_id * (ulong)d + (ulong)col]",
        "const ulong out_idx = (ulong)j * (ulong)d + (ulong)col;",
        "const ulong donor_base = (ulong)donor * (ulong)d;",
        "const ulong target_base = (ulong)target * (ulong)d;",
    ] {
        require(EMEANS, fragment, label);
    }
    for narrow in [
        "const uint base = j * d;",
        "const uint base = row * d;",
        "const uint out_idx = j * d + col;",
        "slice_partials[slice_id * d + col]",
        "radix_hist[tid * num_tiles + tg]",
    ] {
        forbid(EMEANS, narrow, label);
    }
    for host_guard in [
        "require_i32_extent(chunk_elems, \"emeans chunk matrix\")?;",
        "require_i32_extent(part_elems, \"emeans cluster partition\")?;",
        "require_i32_extent(x_elems, \"emeans assign X\")?;",
        "require_i32_extent(c_elems, \"emeans assign C\")?;",
    ] {
        require(EMEANS_RS, host_guard, "src/emeans.rs");
    }
}

/// A token of the doc-comment scanner: only what it needs to find a `#[test]` and the docs
/// around it. Comments and literals are consumed whole, so a `#[test]` inside a string, a raw
/// string or a block comment is never seen.
#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Punct(char),
    /// A doc comment (`///` or `/** */`) with non-empty text.
    Doc(String),
    /// A string or character literal (its text, empty for a character).
    Lit(String),
}

/// End (exclusive) of the quoted string whose opening quote is `c[start]`, with escapes.
fn lex_quoted(c: &[char], start: usize) -> usize {
    let mut i = start + 1;
    while i < c.len() {
        match c[i] {
            '\\' => i += 2,
            '"' => return i + 1,
            _ => i += 1,
        }
    }
    c.len()
}

fn lex(src: &str) -> Vec<Tok> {
    let c: Vec<char> = src.chars().collect();
    let at = |i: usize| c.get(i).copied();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '/' && at(i + 1) == Some('/') {
            let end = c[i..].iter().position(|&x| x == '\n').map_or(c.len(), |p| i + p);
            let text: String = c[i..end].iter().collect();
            // `///` is a doc comment, `////` is not, and an empty one documents nothing.
            if text.starts_with("///") && !text.starts_with("////") && !text[3..].trim().is_empty() {
                toks.push(Tok::Doc(text[3..].trim().to_string()));
            }
            i = end;
        } else if ch == '/' && at(i + 1) == Some('*') {
            let start = i;
            let mut depth = 0;
            while i < c.len() {
                if c[i] == '/' && at(i + 1) == Some('*') {
                    depth += 1;
                    i += 2;
                } else if c[i] == '*' && at(i + 1) == Some('/') {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            let text: String = c[start..i.min(c.len())].iter().collect();
            if text.starts_with("/**") && !text.starts_with("/***") && text.len() >= 5 {
                let body = text[3..text.len() - 2].trim_matches(|x: char| x == '*' || x.is_whitespace());
                if !body.is_empty() {
                    toks.push(Tok::Doc(body.to_string()));
                }
            }
        } else if ch == '"' {
            let end = lex_quoted(&c, i);
            toks.push(Tok::Lit(c[i + 1..end.saturating_sub(1).max(i + 1)].iter().collect()));
            i = end;
        } else if ch == '\'' {
            if at(i + 1) == Some('\\') {
                let end = c[i + 3..]
                    .iter()
                    .position(|&x| x == '\'')
                    .map_or(c.len(), |p| i + 4 + p);
                toks.push(Tok::Lit(String::new()));
                i = end;
            } else if at(i + 2) == Some('\'') {
                toks.push(Tok::Lit(String::new()));
                i += 3;
            } else {
                toks.push(Tok::Punct('\''));
                i += 1;
            }
        } else if ch.is_alphanumeric() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            let ident: String = c[start..i].iter().collect();
            let hashes = c[i..].iter().take_while(|&&x| x == '#').count();
            if matches!(ident.as_str(), "r" | "br" | "cr") && at(i + hashes) == Some('"') {
                // A raw string ends at a quote followed by as many hashes as opened it.
                let body = i + hashes + 1;
                let closing: Vec<char> = std::iter::once('"').chain(std::iter::repeat_n('#', hashes)).collect();
                let end = (body..c.len())
                    .find(|&k| c[k..].starts_with(&closing))
                    .map_or(c.len(), |k| k + closing.len());
                toks.push(Tok::Lit(
                    c[body..end.saturating_sub(closing.len()).max(body)].iter().collect(),
                ));
                i = end;
            } else if matches!(ident.as_str(), "b" | "c") && at(i) == Some('"') {
                let end = lex_quoted(&c, i);
                toks.push(Tok::Lit(String::new()));
                i = end;
            } else {
                toks.push(Tok::Ident(ident));
            }
        } else {
            toks.push(Tok::Punct(ch));
            i += 1;
        }
    }
    toks
}

/// If an attribute (`#[..]`, `#![..]`) starts at `toks[i]`: the index after its closing
/// bracket, and its text when it is `doc = "non-empty"`.
fn attribute_at(toks: &[Tok], i: usize) -> Option<(usize, Option<String>)> {
    if toks.get(i) != Some(&Tok::Punct('#')) {
        return None;
    }
    let open = if toks.get(i + 1) == Some(&Tok::Punct('!')) {
        i + 2
    } else {
        i + 1
    };
    if toks.get(open) != Some(&Tok::Punct('[')) {
        return None;
    }
    let mut depth = 0;
    for (k, tok) in toks.iter().enumerate().skip(open) {
        match tok {
            Tok::Punct('[') => depth += 1,
            Tok::Punct(']') => {
                depth -= 1;
                if depth == 0 {
                    let doc = match &toks[open + 1..k] {
                        [Tok::Ident(name), Tok::Punct('='), Tok::Lit(text)]
                            if name == "doc" && !text.trim().is_empty() =>
                        {
                            Some(text.clone())
                        }
                        _ => None,
                    };
                    return Some((k + 1, doc));
                }
            }
            _ => {}
        }
    }
    None
}

/// The docs of the item whose attribute run and doc comments end just before `toks[end]`
/// (searched backwards over attributes and doc comments).
fn docs_before(toks: &[Tok], end: usize) -> Vec<String> {
    let mut docs = Vec::new();
    let mut k = end;
    while k > 0 {
        match &toks[k - 1] {
            Tok::Doc(text) => {
                docs.push(text.clone());
                k -= 1;
            }
            Tok::Punct(']') => {
                let mut depth = 0;
                let Some(open) = (0..k - 1).rev().find(|&m| match toks[m] {
                    Tok::Punct(']') => {
                        depth += 1;
                        false
                    }
                    Tok::Punct('[') if depth == 0 => true,
                    Tok::Punct('[') => {
                        depth -= 1;
                        false
                    }
                    _ => false,
                }) else {
                    break;
                };
                let hash = if open > 0 && toks[open - 1] == Tok::Punct('!') {
                    open.wrapping_sub(2)
                } else {
                    open.wrapping_sub(1)
                };
                match attribute_at(toks, hash) {
                    Some((_, doc)) => docs.extend(doc),
                    None => break,
                }
                k = hash;
            }
            _ => break,
        }
    }
    docs.reverse();
    docs
}

/// The docs after `toks[start]` up to the first token that is neither an attribute nor a
/// doc comment, and that token's index.
fn docs_after(toks: &[Tok], start: usize) -> (Vec<String>, usize) {
    let mut docs = Vec::new();
    let mut j = start;
    loop {
        match toks.get(j) {
            Some(Tok::Doc(text)) => {
                docs.push(text.clone());
                j += 1;
            }
            Some(Tok::Punct('#')) => match attribute_at(toks, j) {
                Some((end, doc)) => {
                    docs.extend(doc);
                    j = end;
                }
                None => break,
            },
            _ => break,
        }
    }
    (docs, j)
}

/// The name of the `fn` that starts within a few tokens of `toks[from]` (past `pub`, `async`
/// and the like), or "?".
fn fn_name_from(toks: &[Tok], from: usize) -> String {
    let Some(at) = (from..toks.len().min(from + 8)).find(|&k| toks[k] == Tok::Ident("fn".into())) else {
        return "?".into();
    };
    match (toks.get(at + 1), toks.get(at + 2)) {
        (Some(Tok::Ident(name)), _) => name.clone(),
        (Some(Tok::Punct('$')), Some(Tok::Ident(name))) => format!("${name}"),
        _ => "?".into(),
    }
}

/// How many `#[test]` attributes `source` has, and the names of the functions among them
/// that carry no doc comment (`///` or `/** */` with text, or `#[doc = ".."]`, before or
/// after the attribute run). A `#[test]` inside a `macro_rules!` body is seen once, at the
/// definition, not once per generated test, so a macro that generates tests is checked only
/// for the doc on its template; this file has none.
fn undocumented_tests(source: &str) -> (usize, Vec<String>) {
    let toks = lex(source);
    let (mut tests, mut undocumented) = (0, Vec::new());
    for i in 0..toks.len() {
        let is_test = matches!(
            toks.get(i..i + 4),
            Some([Tok::Punct('#'), Tok::Punct('['), Tok::Ident(t), Tok::Punct(']')]) if t == "test"
        );
        if !is_test {
            continue;
        }
        tests += 1;
        let (after, next) = docs_after(&toks, i + 4);
        if docs_before(&toks, i).is_empty() && after.is_empty() {
            undocumented.push(fn_name_from(&toks, next));
        }
    }
    (tests, undocumented)
}

/// The doc text above `fn name` in `source` (before its attributes, past `pub` and the like).
fn docs_of_fn(source: &str, name: &str) -> String {
    let toks = lex(source);
    let at = (0..toks.len())
        .find(|&k| toks[k] == Tok::Ident("fn".into()) && toks.get(k + 1) == Some(&Tok::Ident(name.into())))
        .unwrap_or_else(|| panic!("no fn {name}"));
    let mut start = at;
    while start > 0
        && matches!(&toks[start - 1], Tok::Ident(m) if matches!(m.as_str(), "pub" | "async" | "unsafe" | "const"))
    {
        start -= 1;
    }
    docs_before(&toks, start).join("\n")
}

/// Every `#[test]` in this file carries its own doc comment, so an inserted test cannot
/// steal a neighbour's doc (as the dequant test once did from the embed-pool one). The
/// scan is over tokens, not lines: see [`undocumented_tests`].
#[test]
fn every_test_carries_its_own_doc_comment() {
    const SELF_SOURCE: &str = include_str!("shader_index_arithmetic.rs");
    let (tests, undocumented) = undocumented_tests(SELF_SOURCE);
    assert!(tests > 30, "found only {tests} #[test] attributes; the scan is broken");
    assert!(undocumented.is_empty(), "tests without a doc comment: {undocumented:?}");

    assert!(
        docs_of_fn(SELF_SOURCE, "embed_pool_offsets_are_widened").contains("Segment means read [rows, D]"),
        "the embed-pool doc comment must sit on the embed-pool test"
    );
    assert!(
        !docs_of_fn(SELF_SOURCE, "dequant_affine_offsets_are_widened").contains("Segment means read"),
        "the dequant test must not carry the embed-pool doc comment"
    );
}

/// The scanner behind `every_test_carries_its_own_doc_comment` rejects a test whose doc is
/// missing, empty, a plain comment or somebody else's, however the attribute is spelled.
#[test]
fn the_doc_scan_rejects_tests_without_a_real_doc_comment() {
    for (what, source) in [
        ("one line", "#[test] fn x(){}"),
        ("trailing comment", "/// d\nfn other(){}\n#[test] // c\nfn x(){}"),
        ("spaced attribute", "#[ test ]\nfn x(){}"),
        ("four slashes", "//// not doc\n#[test]\nfn x(){}"),
        ("empty doc", "///\n#[test]\nfn x(){}"),
        ("blank doc", "///   \n#[test]\nfn x(){}"),
        ("empty block doc", "/** */\n#[test]\nfn x(){}"),
        ("plain block comment", "/* c */ #[test] fn x(){}"),
        ("empty doc attribute", "#[doc = \"\"]\n#[test]\nfn x(){}"),
        ("inner doc", "//! module\n#[test]\nfn x(){}"),
        ("doc of the previous item", "/// d\nstruct S;\n#[test]\nfn x(){}"),
    ] {
        let (tests, undocumented) = undocumented_tests(source);
        assert_eq!((tests, undocumented), (1, vec!["x".to_string()]), "{what}: {source:?}");
    }
}

/// The scanner accepts every real way to document a test, and ignores `#[test]` in
/// strings, raw strings and comments.
#[test]
fn the_doc_scan_accepts_every_real_doc_and_ignores_test_attributes_in_literals() {
    for (what, source) in [
        ("line doc", "/// d\n#[test]\nfn x(){}"),
        ("block doc", "/** d */\n#[test]\nfn x(){}"),
        ("doc attribute", "#[doc = \"d\"]\n#[test]\nfn x(){}"),
        (
            "multi-line attribute",
            "/// d\n#[cfg_attr(\n    all(),\n    allow(dead_code)\n)]\n#[test]\nfn x(){}",
        ),
        ("attribute after", "/// d\n#[test]\n#[ignore = \"why\"]\nfn x(){}"),
        ("doc after the attribute", "#[test]\n/// d\nfn x(){}"),
        ("same line", "/// d\n#[test] #[ignore] fn x() {}"),
        ("pub fn", "/// d\n#[test]\npub fn x(){}"),
    ] {
        assert_eq!(undocumented_tests(source), (1, vec![]), "{what}: {source:?}");
    }
    let hidden = "const S: &str = r#\"\n#[test]\nfn a(){}\n\"#;\n/* #[test] fn b(){} */\n\
                  const T: &str = \"#[test] \\\" #[test]\";\nconst C: char = '#';\n/// d\n#[test]\nfn x(){}";
    assert_eq!(
        undocumented_tests(hidden),
        (1, vec![]),
        "literals and comments hide no test"
    );
    assert_eq!(
        docs_of_fn("/// one\n/// two\n#[test]\npub fn x(){}", "x"),
        "one\ntwo",
        "docs_of_fn joins the doc lines above the attributes"
    );
}
