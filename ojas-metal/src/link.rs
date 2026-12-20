//! Messages between [`crate::MetalBackend`] handles and the device thread.
//!
//! tessl's `GpuRuntime` is `!Send`: it holds Metal objects behind `Retained`
//! pointers and a single host-access lease, and is not documented as safe to
//! use from more than one thread. The backend never moves it. One device
//! thread creates the runtime and every buffer, and owns them for their
//! whole lives. Handles on any thread send it a [`Cmd`] over an
//! `mpsc::Sender` (which is `Send + Sync`) and wait for the reply. A device
//! buffer crosses threads only as a `u64` id, so no `unsafe impl Send` is
//! needed anywhere in the crate.
//!
//! Commands run one at a time, in the order the channel delivers them.

use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use ojas_core::backend_contract::{cached_attention_partial_elems, window_start};
use ojas_core::{BackendId, CeChunk, CeGrads, DType, OjasError, MAX_PERMUTE_RANK};

/// Element storage dtype for KV-cache and paged-KV Metal kernels.
/// Tag values match `KV_DTYPE_*` in `ojas_backend.metal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvDtype {
    F32 = 0,
    Bf16 = 1,
    Fp8E4M3 = 2,
}

impl KvDtype {
    pub(crate) fn from_dtype(op: &'static str, dtype: DType) -> Res<Self> {
        match dtype {
            DType::F32 => Ok(Self::F32),
            DType::Bf16 => Ok(Self::Bf16),
            DType::Fp8E4M3 => Ok(Self::Fp8E4M3),
            got => Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got,
            }),
        }
    }

    pub(crate) fn tag(self) -> u32 {
        self as u32
    }

    pub(crate) fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
            Self::Fp8E4M3 => 1,
        }
    }
}

pub(crate) type Res<T> = Result<T, OjasError>;

/// Where [`Cmd::FailNextDequant`] fails the next dequant, in the order its steps run.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DequantFail {
    /// The waited commit that frees ring words, with every word in use.
    RingSettle,
    /// The status entry, after a ring word was taken.
    Status,
    /// After the status entry holds the word, where tessl's refusal would come.
    Dispatch,
    /// The zeroing of the first word a scan drains.
    Unzero,
}

/// Why the device thread made a waited commit: the trigger that called it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// A host upload while work was recorded (tessl maps a buffer for the
    /// host only after a waited commit).
    Upload,
    /// A raw read of a device buffer (`download`, `to_host`).
    Read,
    /// `ojas_core::BackendCore::sync`.
    Sync,
    /// `clip_grad_norm`, which returns the norm to the host.
    ClipNorm,
    /// The bytes allocated since the last wait passed the memory cap.
    MemCap,
    /// The device's working set passed its share of the recommended size.
    WorkingSet,
    /// Every status slot was taken.
    SlabFull,
    /// Every fault word of the dequant ring was held by a pending dequant
    /// (`DEQUANT_FAULT_WORDS`, `device.rs`).
    FaultRing,
    /// An allocation failed, and dropped buffers only recycle after a wait.
    Recycle,
    /// The bytes freed since the last wait passed the memory cap: their
    /// charges are already off the budget, their buffers still on the
    /// device until a commit after the free completes.
    Freed,
    /// A lend of device results to host code (`ojas_core::lend`).
    Lend,
}

const WAIT_KINDS: usize = 11;

/// The route a host-to-device upload took on the device thread. Each
/// accepted upload is counted under exactly one route, after it succeeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UploadRoute {
    /// Behind recorded work, small enough to ride in the command: the host
    /// encodes the bytes, they go into tessl's constant arena, and
    /// `ojas_upload_words` copies them into the new buffer.
    Inline,
    /// Waited (or nothing was recorded) and written by the host straight
    /// into the new buffer's mapping: one copy.
    MappedWrite,
    /// A `U32` upload behind recorded work, written by the host into a
    /// buffer fresh from the pool: one copy.
    FreshIds,
    /// A tessl `SharedBuf` taken over as is: no copy.
    Adopted,
    /// Written once by a caller's source straight into the new buffer's
    /// mapping (`ojas_core::upload_from`): no host tensor and no copy.
    Sourced,
}

const UPLOAD_ROUTES: usize = 5;

/// Waited commits by [`Wait`] trigger, and the compute dispatches encoded,
/// shared by the device thread and every handle on it.
#[derive(Default)]
pub(crate) struct Waits {
    by: [AtomicU64; WAIT_KINDS],
    /// Accepted uploads by [`UploadRoute`]: calls, then bytes.
    uploads: [AtomicU64; UPLOAD_ROUTES],
    upload_bytes: [AtomicU64; UPLOAD_ROUTES],
    /// Host copies of `U32` upload values kept for range checks
    /// (`Ids::Host`): calls, then bytes.
    id_snapshots: AtomicU64,
    id_snapshot_bytes: AtomicU64,
    /// Waits that ran out of their budget, classified as
    /// [`OjasError::WaitTimeout`]. Error-path only.
    timeouts: AtomicU64,
    dispatches: AtomicU64,
    /// Dispatches encoded by pipeline name: what ran, as opposed to what a
    /// planner says would. Telemetry for tests and benches.
    kernels: std::sync::Mutex<std::collections::HashMap<String, u64>>,
}

impl Waits {
    /// One dispatch of kernel `name` was encoded.
    pub(crate) fn note_kernel(&self, name: &str) {
        let mut kernels = self
            .kernels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match kernels.get_mut(name) {
            Some(n) => *n += 1,
            None => {
                kernels.insert(name.to_string(), 1);
            }
        }
    }

    /// Dispatches of kernel `name` encoded so far.
    pub(crate) fn kernel_count(&self, name: &str) -> u64 {
        self.kernels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(name)
            .copied()
            .unwrap_or(0)
    }

    /// A wait ran out of its budget.
    pub(crate) fn note_timeout(&self) {
        self.timeouts.fetch_add(1, Ordering::Relaxed);
    }

    /// Waits that ran out of their budget so far.
    #[cfg(test)]
    pub(crate) fn timeouts(&self) -> u64 {
        self.timeouts.load(Ordering::Relaxed)
    }

    pub(crate) fn count(&self, why: Wait) {
        self.by[why as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn add_dispatches(&self, n: usize) {
        self.dispatches.fetch_add(n as u64, Ordering::Relaxed);
    }

    /// One accepted upload of `bytes` took `route`.
    pub(crate) fn note_upload(&self, route: UploadRoute, bytes: usize) {
        self.uploads[route as usize].fetch_add(1, Ordering::Relaxed);
        self.upload_bytes[route as usize].fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// The host kept a copy of `bytes` of `U32` upload values.
    pub(crate) fn note_id_snapshot(&self, bytes: usize) {
        self.id_snapshots.fetch_add(1, Ordering::Relaxed);
        self.id_snapshot_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    pub(crate) fn upload_snapshot(&self) -> UploadCounts {
        let at = |route: UploadRoute| {
            (
                self.uploads[route as usize].load(Ordering::Relaxed),
                self.upload_bytes[route as usize].load(Ordering::Relaxed),
            )
        };
        UploadCounts {
            inline: at(UploadRoute::Inline),
            mapped_write: at(UploadRoute::MappedWrite),
            fresh_ids: at(UploadRoute::FreshIds),
            adopted: at(UploadRoute::Adopted),
            sourced: at(UploadRoute::Sourced),
            id_snapshots: (
                self.id_snapshots.load(Ordering::Relaxed),
                self.id_snapshot_bytes.load(Ordering::Relaxed),
            ),
        }
    }

    pub(crate) fn dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    pub(crate) fn snapshot(&self) -> WaitCounts {
        let at = |why: Wait| self.by[why as usize].load(Ordering::Relaxed);
        WaitCounts {
            upload: at(Wait::Upload),
            read: at(Wait::Read),
            sync: at(Wait::Sync),
            clip_norm: at(Wait::ClipNorm),
            mem_cap: at(Wait::MemCap),
            working_set: at(Wait::WorkingSet),
            slab_full: at(Wait::SlabFull),
            fault_ring: at(Wait::FaultRing),
            recycle: at(Wait::Recycle),
            freed: at(Wait::Freed),
            lend: at(Wait::Lend),
        }
    }
}

/// Host-to-device uploads a Metal backend has accepted since it opened, by
/// the route each took, as `(calls, bytes)`. Every accepted upload is
/// counted under exactly one route; a refused one is not counted. A tensor
/// already on this device is not an upload (it is shared) and is not
/// counted. `id_snapshots` is separate: the host-side copy of a `U32`
/// upload's values kept for range checks, which every `U32` upload makes in
/// addition to its route.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadCounts {
    /// Inline (`inline`).
    pub inline: (u64, u64),
    /// Mapped write (`mapped_write`).
    pub mapped_write: (u64, u64),
    /// Fresh ids (`fresh_ids`).
    pub fresh_ids: (u64, u64),
    /// Adopted (`adopted`).
    pub adopted: (u64, u64),
    /// Written once by a source (`ojas_core::upload_from`) into the new
    /// buffer: nothing copied from a host tensor.
    pub sourced: (u64, u64),
    /// Id snapshots (`id_snapshots`).
    pub id_snapshots: (u64, u64),
}

impl UploadCounts {
    /// `(calls, bytes)` of uploads whose bytes were copied into a device
    /// buffer from a host tensor: every route but [`Self::adopted`] and
    /// [`Self::sourced`]. `id_snapshots` is not included.
    pub fn copied(&self) -> (u64, u64) {
        let routes = [self.inline, self.mapped_write, self.fresh_ids];
        (
            routes.iter().map(|r| r.0).sum(),
            routes.iter().map(|r| r.1).sum(),
        )
    }

    /// The counts accumulated since `earlier` (a snapshot from the same
    /// backend), for measuring one phase.
    pub fn since(&self, earlier: &UploadCounts) -> UploadCounts {
        let d = |a: (u64, u64), b: (u64, u64)| (a.0.saturating_sub(b.0), a.1.saturating_sub(b.1));
        UploadCounts {
            inline: d(self.inline, earlier.inline),
            mapped_write: d(self.mapped_write, earlier.mapped_write),
            fresh_ids: d(self.fresh_ids, earlier.fresh_ids),
            adopted: d(self.adopted, earlier.adopted),
            sourced: d(self.sourced, earlier.sourced),
            id_snapshots: d(self.id_snapshots, earlier.id_snapshots),
        }
    }
}

/// Waited GPU commits a Metal backend's device thread has made since it
/// opened, counted by what triggered each one. Every commit that waits is
/// counted under exactly one trigger, so [`WaitCounts::total`] is the
/// number of waits. An upload, read or sync with nothing recorded does not
/// wait and is not counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitCounts {
    /// Upload (`upload`).
    pub upload: u64,
    /// Read (`read`).
    pub read: u64,
    /// Sync (`sync`).
    pub sync: u64,
    /// Clip norm (`clip_norm`).
    pub clip_norm: u64,
    /// Mem cap (`mem_cap`).
    pub mem_cap: u64,
    /// Working set (`working_set`).
    pub working_set: u64,
    /// Slab full (`slab_full`).
    pub slab_full: u64,
    /// Fault ring (`fault_ring`).
    pub fault_ring: u64,
    /// Recycle (`recycle`).
    pub recycle: u64,
    /// Freed (`freed`).
    pub freed: u64,
    /// Lend (`lend`).
    pub lend: u64,
}

impl WaitCounts {
    /// Executes or returns total.
    pub fn total(&self) -> u64 {
        self.upload
            + self.read
            + self.sync
            + self.clip_norm
            + self.mem_cap
            + self.working_set
            + self.slab_full
            + self.fault_ring
            + self.recycle
            + self.freed
            + self.lend
    }

    /// The waits made after `earlier` was taken, trigger by trigger.
    pub fn since(&self, earlier: &WaitCounts) -> WaitCounts {
        WaitCounts {
            upload: self.upload.saturating_sub(earlier.upload),
            read: self.read.saturating_sub(earlier.read),
            sync: self.sync.saturating_sub(earlier.sync),
            clip_norm: self.clip_norm.saturating_sub(earlier.clip_norm),
            mem_cap: self.mem_cap.saturating_sub(earlier.mem_cap),
            working_set: self.working_set.saturating_sub(earlier.working_set),
            slab_full: self.slab_full.saturating_sub(earlier.slab_full),
            fault_ring: self.fault_ring.saturating_sub(earlier.fault_ring),
            recycle: self.recycle.saturating_sub(earlier.recycle),
            freed: self.freed.saturating_sub(earlier.freed),
            lend: self.lend.saturating_sub(earlier.lend),
        }
    }
}

/// A contiguous element window of a device buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Arg {
    pub id: u64,
    /// Byte offset of element 0.
    pub off: usize,
    /// Element count, at most `u32::MAX`.
    pub n: usize,
}

/// How a device op reads an operand window, which decides whether it
/// copies the window to a buffer of its own first ([`copied_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadAs {
    /// tessl's row-local kernels take a buffer and a column window, not a
    /// byte offset (`Worker::wholes`).
    Whole,
    /// tessl's GEMMs take a tensor at a 16-byte-aligned offset
    /// (`Worker::mat`).
    Matrix,
}

/// The operands of one of a linear's GEMMs (`Worker::linear`,
/// `Worker::linear_bwd`, `Worker::linear_bwd_input`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    /// tessl `GemmOperands::ExactF32`: f32 operands, exact products, the
    /// 1-simdgroup tile. Fast untagged f32 uses this. It is not the
    /// ascending-k contract.
    ExactF32,
    /// [`Numerics::Exact`](ojas_core::Numerics::Exact) linear products:
    /// tessl `gemm_fixed_order_*`, one output per thread, ascending k.
    /// Not TensorOps, and not stolen by the bf16-accumulation flag.
    FixedOrder,
    /// Both operands bf16-exact (`Tensor::bf16_exact`, what `Autocast`
    /// hands its inner backend): tessl `GemmOperands::Bf16`, the
    /// 4-simdgroup cooperative TensorOps kernels (128×64 or 64×64 NN, the
    /// TN and NT ones), on bf16 copies tessl makes of the two operands. A
    /// product of two bf16 values is exact in f32, so only the order of the
    /// f32 sums differs from [`Lane::ExactF32`].
    Bf16,
    /// True bf16 accumulation (`ojas_gemm_bf16_accum`): operands, products
    /// and running sums are rounded to bf16 at every step.
    Bf16Accum,
}

impl Lane {
    /// [`Lane::Bf16`] when the device has TensorOps and both operands are
    /// bf16-exact. A device without them runs [`Lane::ExactF32`], and the
    /// backend charges no copies for it.
    pub(crate) fn of(tensorops: bool, a_bf16_exact: bool, b_bf16_exact: bool) -> Self {
        if tensorops && a_bf16_exact && b_bf16_exact {
            Self::Bf16
        } else {
            Self::ExactF32
        }
    }

    /// f32 values' worth of the bf16 copies tessl makes, for the call, of
    /// f32 operands of `a` and `b` elements: none on [`Lane::ExactF32`] or
    /// [`Lane::Bf16Accum`]. `None` on overflow.
    pub(crate) fn copies(self, a: usize, b: usize) -> Option<usize> {
        match self {
            Self::ExactF32 | Self::Bf16Accum | Self::FixedOrder => Some(0),
            Self::Bf16 => a.div_ceil(2).checked_add(b.div_ceil(2)),
        }
    }
}

/// Whether the device copies a window at byte offset `off` before reading
/// it `as`. The copy lives for the command, and the backend charges it
/// with the op's scratch.
pub(crate) fn copied_at(off: usize, how: ReadAs) -> bool {
    match how {
        ReadAs::Whole => off != 0,
        ReadAs::Matrix => !off.is_multiple_of(16),
    }
}

impl Arg {
    /// [`copied_at`] for this window.
    pub(crate) fn copied(&self, how: ReadAs) -> bool {
        copied_at(self.off, how)
    }
}

/// Threadgroups `ojas_cached_attn` splits the cache walk toward: below it a
/// decode leaves most of the GPU idle (one threadgroup per head reads at
/// about 180 GB/s against about 256 batched;
/// `bench/results/2026-10-04-percall/`).
const CA_TARGET_GROUPS: usize = 96;
/// Fewest keys one split walks: two per simdgroup.
const CA_MIN_KEYS: usize = 64;

/// How many splits `ojas_cached_attn` walks the cache in for `rows`
/// (query, head, batch) rows over `kv_len` keys: enough to reach
/// [`CA_TARGET_GROUPS`] threadgroups, each split at least [`CA_MIN_KEYS`]
/// keys. 1 means one pass and no merge.
///
/// This is Metal's own tuning, not a copy of `ojas_kernels::cached_attention_splits`:
/// that rule sizes WGSL workgroups of 64 lanes (512 groups, 1024-key
/// splits, a merge always run), this one sizes `ojas_cached_attn`
/// threadgroups (96 groups, 64-key splits, no merge at one split), and the
/// two answer differently at the edges (127 keys: one split here, two
/// there). Only the window origin and the partials' size are shared, from
/// `ojas-core`.
pub(crate) fn cached_attn_splits(rows: usize, kv_len: usize) -> usize {
    let want = CA_TARGET_GROUPS.div_ceil(rows.max(1));
    want.min(kv_len / CA_MIN_KEYS).max(1)
}

/// The first cached position `ojas_cached_attn` reads for `tq` new queries
/// over `kv_len` positions: query 0's window start, or 0 with no window.
/// Its splits cover `origin..kv_len`. The rule is `ojas_core::backend_contract::window_start`;
/// this only maps the device's raw counts (`window` 0 meaning none) to it.
pub(crate) fn cached_attn_origin(tq: u32, kv_len: u32, window: u32) -> u32 {
    let first = kv_len.saturating_sub(tq) as usize;
    let window = (window != 0).then_some(window as usize);
    // At most `first`, which came from a u32.
    window_start(first, window) as u32
}

/// f32 values of the split partials `ojas_cached_attn` writes for its
/// merge when it splits `rows` rows over `span` keys of head dim `d`: max,
/// sum and output per row and split, and none with one split. The backend
/// charges them as scratch; `None` on overflow.
pub(crate) fn cached_attn_part(rows: usize, span: usize, d: usize) -> Option<usize> {
    match cached_attn_splits(rows, span) {
        1 => Some(0),
        splits => cached_attention_partial_elems(rows, splits, d),
    }
}

/// A buffer the device thread allocated for an op output.
#[derive(Debug)]
pub(crate) struct NewBuf {
    pub id: u64,
    pub bytes: usize,
}

/// Which tokens feed each vocabulary row of an embedding gradient, built on
/// the host from the ids it already holds: for row `v`, `pos[starts[v] ..
/// starts[v] + counts[v]]` are its tokens in ascending order, the order the
/// CPU reference adds them. O(tokens + vocab), where the device ranking it
/// replaces compared every token with every earlier one.
#[derive(Clone, Debug)]
pub(crate) struct EmbedRows {
    pub counts: Vec<u32>,
    pub starts: Vec<u32>,
    pub pos: Vec<u32>,
}

impl EmbedRows {
    /// The grouping of `ids`, each already checked below `vocab`.
    pub(crate) fn new(ids: &[u32], vocab: usize) -> Self {
        let mut counts = vec![0u32; vocab];
        for &id in ids {
            counts[id as usize] += 1;
        }
        let mut starts = Vec::with_capacity(vocab);
        let mut run = 0u32;
        for &c in &counts {
            starts.push(run);
            run += c;
        }
        let mut next = starts.clone();
        let mut pos = vec![0u32; ids.len()];
        for (i, &id) in ids.iter().enumerate() {
            let at = &mut next[id as usize];
            pos[*at as usize] = i as u32;
            *at += 1;
        }
        Self {
            counts,
            starts,
            pos,
        }
    }
}

/// One RMSNorm operand set: `x [rows, dim]`, `w [dim]`, and for the
/// backward the output gradient `gy`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RmsSide {
    pub x: Arg,
    pub w: Arg,
    pub gy: Option<Arg>,
    pub rows: u32,
    pub dim: u32,
}

/// The gated delta rule's operands (`ojas_core::GdnInputs`) and dims, for
/// tessl's `gdn_train` kernels: `q`, `k` `[B, T, H, 128]`, `v`
/// `[B, T, H, v_dim]`, `g`, `beta` `[B, T, H]`, `s0` `[B, H, 128, v_dim]`.
/// `ws_elems` is the f32 count of tessl's backward workspace the backend
/// charged, taken from tessl's own `GdnTrainWorkspace::bytes_for`; the device
/// still refuses a command whose figure disagrees with tessl's.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GdnArgs {
    pub q: Arg,
    pub k: Arg,
    pub v: Arg,
    pub g: Arg,
    pub beta: Arg,
    pub s0: Option<Arg>,
    pub batch: u32,
    pub seq: u32,
    pub heads: u32,
    pub v_dim: u32,
    pub ws_elems: usize,
}

/// Input precision for Metal TensorOps attention kernels.
///
/// - [`AttentionPrecision::F32`] (default): `f32` inputs and `f32` accumulation
///   on the matrix units (`DType::Bf16` operands are widened to `f32` so mixed
///   and `Bf16` operands match all-`F32` bits).
/// - [`AttentionPrecision::Bf16Native`]: native `bfloat` inputs on the Metal
///   TensorOps matrix units with `f32` cooperative register accumulation for
///   both forward and backward, without widening `DType::Bf16` operands.
///   Unlike [`crate::MetalBackend::with_bf16_accumulation`], attention backward
///   is supported under this mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AttentionPrecision {
    /// `f32` inputs and `f32` accumulation on the matrix units (default).
    #[default]
    F32,
    /// Native `bfloat` inputs on the matrix units with `f32` register accumulation.
    Bf16Native,
}

/// One causal attention launch: `bh` query planes of `[t, d]`, `rep` query
/// planes per KV plane (`bh / rep` KV planes), and the sliding window, `0`
/// for every earlier key (the backend sends a window below `t`, or `0`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SdpaGeom {
    pub bh: u32,
    pub t: u32,
    pub d: u32,
    pub rep: u32,
    pub window: u32,
    /// Run native `bfloat` inputs with `f32` accumulation on TensorOps.
    pub bf16_native: bool,
}

/// One general attention launch: `bh` query planes of `[q_len, d]` over
/// `bh / rep` KV planes of `[kv_len, d]`, `heads` query heads per batch row.
/// `window` is `0` for none. `bias` is the extents `[batch, heads, queries]`
/// of an additive bias whose last axis is `kv_len` (each `1` to broadcast);
/// `has_lens` says the key-length buffer is bound.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttnGeom {
    pub bh: u32,
    pub heads: u32,
    pub rep: u32,
    pub q_len: u32,
    pub kv_len: u32,
    pub d: u32,
    pub causal: bool,
    pub window: u32,
    pub bias: Option<[u32; 3]>,
    pub mask: Option<[u32; 3]>,
    pub has_lens: bool,
    /// Key ranges of the unified TensorOps split-K pass, each `per_split` keys
    /// (a multiple of `ATT_FWD_BK = 64`); `0` means single-pass direct output.
    pub splits: u32,
    pub per_split: u32,
    /// Run the unified TensorOps forward (`ojas_attn_fwd_d{width}` with
    /// function constants); `false` runs the scalar `ojas_attn_gen_fwd`
    /// oracle/fallback.
    pub tensorops: bool,
    /// Run native `bfloat` inputs with `f32` accumulation on TensorOps.
    pub bf16_native: bool,
}

/// One general attention backward launch (`attn_gen_bwd.metal`): the forward's
/// geometry (`splits` and `per_split` are 0), the score `scale`, the symmetric
/// `radius` (`0`: none; bidirectional, `Tq == Tk` only) and whether query rows
/// past the key length are dead (`key_lens` with `Tq == Tk`: they sit outside
/// the sequence, see no key and have no gradient). With `bias_grad` the bias
/// is bound and its gradient is returned after dQ, dK and dV.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttnBwdGeom {
    pub attn: AttnGeom,
    pub scale: f32,
    pub radius: u32,
    pub dead_rows: bool,
    pub bias_grad: bool,
    pub allow_neg_inf_bias: bool,
}

/// What `AttentionOpts` adds to one general attention launch: the score
/// `scale`, the symmetric `radius` (`0`: none; bidirectional, `Tq == Tk` only)
/// and whether query rows past the key length are dead (`key_lens` with
/// `Tq == Tk`: they sit outside the sequence, see no key and write zeros and
/// an lse of 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AttnExtra {
    pub scale: f32,
    pub radius: u32,
    pub dead_rows: bool,
    pub has_mask: bool,
    pub allow_neg_inf_bias: bool,
}

/// GroupNorm over `rows` (image, group) rows of `width` contiguous values,
/// `per_group` channels of `spatial` each; every row is cut into `chunks`
/// ranges of `chunk_len` values, one threadgroup each.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GroupNormGeom {
    pub rows: u32,
    pub width: u32,
    pub chunks: u32,
    pub chunk_len: u32,
    pub spatial: u32,
    pub per_group: u32,
    pub groups: u32,
}

/// A bilinear resample of `planes` `[h, w]` images to `[oh, ow]`; `scale_y`
/// and `scale_x` are the axes' f32 source-index scales, formed on the host
/// as the CPU forms them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BilinearGeom {
    pub planes: u32,
    pub h: u32,
    pub w: u32,
    pub oh: u32,
    pub ow: u32,
    pub scale_y: f32,
    pub scale_x: f32,
    pub align_corners: bool,
}

/// Max pooling of `planes` `[h, w]` images to `[oh, ow]` with windows of
/// `kernel = [kh, kw]` at `stride = [sh, sw]` and no padding: window
/// `(oy, ox)` covers rows `oy * sh .. oy * sh + kh` and columns
/// `ox * sw .. ox * sw + kw`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PoolGeom {
    pub planes: u32,
    pub h: u32,
    pub w: u32,
    pub oh: u32,
    pub ow: u32,
    pub kernel: [u32; 2],
    pub stride: [u32; 2],
}

/// BatchNorm2d over `[batch, channels, spatial]` (`spatial` = height * width):
/// channel `c`'s values are `x[(n * channels + c) * spatial + s]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchNormGeom {
    pub batch: u32,
    pub channels: u32,
    pub spatial: u32,
}

/// One bilinear axis seen from the input side: input index `i` is read by the
/// outputs `taps[starts[i]..starts[i + 1]]` (ascending), each with the `f32`
/// weight whose bits are `weights[..]`. `starts` has `size + 1` entries.
#[derive(Debug)]
pub(crate) struct AxisTable {
    pub starts: Vec<u32>,
    pub taps: Vec<u32>,
    pub weights: Vec<u32>,
}

/// Whether `conv2d_forward` sends the convolutions tessl's matrix-unit op covers
/// (`tessl::conv`: 3x3, stride 1, one group, equal padding, output channels a
/// multiple of 16) to that op, and in which precision; everything else keeps
/// the im2col route. Both precisions accumulate in f32 and write f32: `F32`
/// measured a relative L2 error of about 1e-6 against an f64 reference at
/// K = 2304, `F16` (inputs and weights rounded to f16) about 3e-4. `Off` when
/// a backend opens, unless `OJAS_METAL_CONV2D_TENSOROPS` is `f32` or `f16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv2dTensorOps {
    /// `Off` variant (off).
    Off,
    /// `F32` variant (f32).
    F32,
    /// `F16` variant (f16).
    F16,
}

impl Conv2dTensorOps {
    /// `OJAS_METAL_CONV2D_TENSOROPS`: unset or `off` is `Off`; any other value
    /// than `f32` or `f16` is refused, so a typo cannot silently run the old route.
    pub(crate) fn from_env() -> Res<Self> {
        match std::env::var("OJAS_METAL_CONV2D_TENSOROPS").as_deref() {
            Err(_) | Ok("") | Ok("off") => Ok(Self::Off),
            Ok("f32") => Ok(Self::F32),
            Ok("f16") => Ok(Self::F16),
            Ok(other) => Err(OjasError::OutOfRange {
                op: "OJAS_METAL_CONV2D_TENSOROPS",
                detail: format!("{other:?} is not off, f32 or f16"),
            }),
        }
    }
}

/// A convolution as GEMM, validated and within the kernels' limits:
/// `[batch, c, h, w]` input, `[o, c, kh, kw]` weight, `[batch, o, oh, ow]`
/// output, dilation 1, one group.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvGeom {
    pub batch: u32,
    pub c: u32,
    pub h: u32,
    pub w: u32,
    pub o: u32,
    pub kernel: [u32; 2],
    pub stride: [u32; 2],
    pub padding: [u32; 2],
    pub oh: u32,
    pub ow: u32,
}

/// Causal conv1d geometry, validated and within the kernels' limits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Conv1dGeom {
    pub batch: u32,
    pub seq: u32,
    pub channels: u32,
    pub width: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RopeMode {
    /// cos/sin have the shape of x.
    Same,
    /// x is `[batch, time, heads, dim]`, cos/sin are `[time, dim]`.
    TimeDim { time: u32, heads: u32 },
    /// x is `[batch, time, heads, dim]`, cos/sin are `[batch, time, dim]`.
    BatchTimeDim { time: u32, heads: u32 },
    /// Interleaved pairs (`2i`, `2i + 1`) over `[batch, time, heads, dim]`
    /// with cos/sin `[time, dim / 2]`; `rotary == dim`.
    Interleaved { time: u32, heads: u32 },
}

/// One tensor of a lend: a contiguous window of `n` elements of `dtype`
/// from byte `off` of buffer `id`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LendArg {
    pub id: u64,
    pub off: usize,
    pub n: usize,
    pub dtype: ojas_core::DType,
}

/// A caller's object on its way to the device thread (a lend's fold, an
/// upload's source). Its `Drop` is the caller's code, so wherever the box is
/// dropped without being taken (a command refused on a poisoned backend, a
/// failed recycle before the command runs, a reply nobody reads) the drop
/// runs under `catch_unwind` and a panic in it is discarded: it neither
/// poisons the backend nor ends the device thread. The paths that take the
/// object out handle its panics themselves and send them back.
pub(crate) struct CallerBox<T: ?Sized>(Option<Box<T>>);

impl<T: ?Sized> CallerBox<T> {
    pub(crate) fn new(inner: Box<T>) -> Self {
        Self(Some(inner))
    }

    /// The object, once; `None` after it was taken.
    pub(crate) fn take(&mut self) -> Option<Box<T>> {
        self.0.take()
    }
}

impl<T: ?Sized> Drop for CallerBox<T> {
    fn drop(&mut self) {
        if let Some(inner) = self.0.take() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(inner)));
        }
    }
}

impl<T: ?Sized> fmt::Debug for CallerBox<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CallerBox(..)")
    }
}

/// A lend's fold on its way to the device thread and back
/// (`ojas_core::lend`).
pub(crate) type FoldBox = CallerBox<dyn ojas_core::HostFold>;

/// How a lend ended once the device thread began folding. A fold's own
/// error and a fold's panic travel here, not as the command's error, so
/// the serve seam neither retypes the one nor poisons the backend for the
/// other: they are the caller's.
pub(crate) enum LendOutcome {
    Done(FoldBox),
    Failed(OjasError),
    Panicked(Box<dyn Any + Send>),
}

impl fmt::Debug for LendOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LendOutcome::Done(_) => f.write_str("Done(..)"),
            LendOutcome::Failed(e) => f.debug_tuple("Failed").field(e).finish(),
            LendOutcome::Panicked(_) => f.write_str("Panicked(..)"),
        }
    }
}

/// An upload's source on its way to the device thread
/// (`ojas_core::upload_from`). It is not sent back: the source is spent once
/// it writes.
pub(crate) type SourceBox = CallerBox<dyn ojas_core::HostSource>;

/// How an upload from a source ended once the device thread began writing.
/// As for [`LendOutcome`], the source's own error and its panic travel here,
/// not as the command's error: they are the caller's. A buffer the source
/// did not fill is never adopted.
pub(crate) enum SourceOutcome {
    Done(NewBuf),
    Failed(OjasError),
    Panicked(Box<dyn Any + Send>),
}

impl fmt::Debug for SourceOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SourceOutcome::Done(nb) => f.debug_tuple("Done").field(nb).finish(),
            SourceOutcome::Failed(e) => f.debug_tuple("Failed").field(e).finish(),
            SourceOutcome::Panicked(_) => f.write_str("Panicked(..)"),
        }
    }
}

/// A provider closure bound for the device thread. This file builds without
/// tessl, so the runtime crosses as `&dyn Any` (the device thread passes its
/// `Arc<GpuRuntime>`); `MetalBackend::with_runtime`, which exists only where
/// tessl does, is the typed wrapper that downcasts it. Nothing `!Send` is in
/// the box: whatever the closure builds from the runtime is made on the
/// device thread and dropped there.
pub(crate) type RunFn = Box<dyn FnOnce(&dyn Any) -> Res<()> + Send + 'static>;
pub(crate) struct RunBox(pub RunFn);

impl fmt::Debug for RunBox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RunBox(..)")
    }
}

/// One op. Dimensions are validated by the caller. Before it binds anything
/// the device thread re-checks buffer ids and windows, and several ops add
/// relations of their own. This list is not exhaustive (it names the checks
/// read in `device.rs`, not every `metal_err` site); what it does not name
/// rests on the host validators. `view()` (`device.rs:1291-1313`): the buffer id is known,
/// the window offset is 4-byte aligned, and the window fits its buffer; it
/// does not compare windows with each other or with the dimensions. The
/// op-specific relations: attention planes (`sdpa_views`, `device.rs:3235`),
/// the KV write (`tn <= cap`, `cap > 0` and window sizes, `device.rs:5980`),
/// linear cross-entropy window sizes (`device.rs:5726`), the chunked-GDN
/// backward workspace charge equal to tessl's bytes (`device.rs:4707`), and
/// weight-gradient scratch charged equal to the scratch needed (`part()`,
/// `device.rs:4786`), and the dequant operands (whole parts at offset 0, `device.rs:5105`).
/// One entry of [`Cmd::AdamWBatch`].
#[derive(Debug)]
pub(crate) struct AdamWBatchArgs {
    pub(crate) p: Arg,
    pub(crate) g: Arg,
    pub(crate) m: Arg,
    pub(crate) v: Arg,
    pub(crate) scalars: [f32; 8],
}

#[derive(Debug)]
pub(crate) enum Cmd {
    /// A host tensor's contiguous window, encoded by the device thread
    /// straight into the new buffer (or, inline, into a bounded piece).
    Upload {
        src: ojas_core::Tensor,
    },
    /// A new buffer of `n` elements of `dtype` (`F32`, `Bf16` or `F16`),
    /// written once by the source straight into its mapping
    /// (`Worker::upload_from`).
    UploadFrom {
        n: usize,
        dtype: ojas_core::DType,
        source: SourceBox,
    },
    /// Run a provider closure on the device thread with that thread's own
    /// tessl runtime ([`RunBox`]).
    Run(RunBox),
    /// Wait for everything recorded, then report the pending fault.
    Sync,
    /// Wait for everything recorded and scan, as a raw read does, before a
    /// host lease on a buffer this device bound: a fault found stays pending
    /// for the next sync point.
    Flush,
    /// Wait for everything recorded, then copy the bytes out. A fault found
    /// stays pending.
    Read {
        id: u64,
        off: usize,
        len: usize,
    },
    /// Wait for everything recorded, report the pending fault, then lend
    /// each window in place, in order, to the fold (`Worker::lend`).
    Lend {
        args: Vec<LendArg>,
        fold: FoldBox,
    },
    Free {
        id: u64,
    },
    /// Read the device's working set and current allocation. Answered even
    /// on a poisoned backend: it records nothing and commits nothing.
    Memory {
        /// After the reading, restart the peak from what is allocated now.
        reset_peak: bool,
    },
    /// Release every freed buffer tessl's pool keeps for reuse, after a
    /// waited commit returns the ones freed since the last. Live buffers
    /// are untouched, and the pool's cap stays what it was.
    TrimPool,
    /// Carry small uploads inline while work is recorded (the default), or
    /// make every such upload wait, for before/after wait measurements.
    InlineUploads {
        on: bool,
    },
    /// Replace the byte cap the device thread compares against. The caller
    /// has already run [`check_mem_cap`]: `bytes` is non-zero and at most the
    /// opening backend's budget. The cap is what bytes allocated since the
    /// last waited commit (`WaitCounts::mem_cap`) and bytes freed since it
    /// (`WaitCounts::freed`) are compared with. Reading it is no command: it
    /// is `MetalMemory::mem_cap`, answered with [`Cmd::Memory`].
    SetMemCap {
        bytes: u64,
    },
    /// Replace the dispatches recorded between unwaited commits
    /// (`OVERLAP_DISPATCHES` by default). The caller has already run
    /// [`check_overlap_dispatches`]: `dispatches` is non-zero.
    SetOverlap {
        dispatches: usize,
    },
    /// Test hook: encode a dispatch, then panic on the device thread, as a
    /// bug mid-op would.
    #[cfg(test)]
    InjectPanic,
    /// Test hook: the next `Read` fails after its wait, as a mapping failure
    /// would.
    #[cfg(test)]
    FailNextRead,
    /// Test hook: the next dequant fails at `at`, as the failures that cannot be reached from
    /// outside would (the ring's settle, a status entry, tessl's refusal).
    #[cfg(test)]
    FailNextDequant {
        at: DequantFail,
    },
    /// Test hook: the next `settle` made for `why` fails as an event wait that ran out of its
    /// budget (`OjasError::WaitTimeout`) before it waits, whatever the GPU is doing. A settle made
    /// for any other reason is untouched, so a test pins the exact trigger.
    #[cfg(test)]
    FailNextSettle {
        why: Wait,
    },
    /// Test hook: set tessl's runtime poison through its own test door
    /// (`poison_as_shared_event_timeout_for_test`). It models a poisoned
    /// runtime, which is tessl's third consecutive event-wait timeout
    /// (`CONSECUTIVE_EVENT_WAIT_TIMEOUTS`) or a faulted command buffer. One
    /// wait that runs out of budget does NOT poison; see `SetEventWaitMs`.
    #[cfg(test)]
    PoisonRuntime,
    /// Test hook, served outside `command` (so it neither waits nor spends a
    /// timeout of its own, and still runs on a poisoned runtime): set
    /// tessl's event-wait budget with `set_event_wait_ms`.
    #[cfg(test)]
    SetEventWaitMs {
        ms: u64,
    },
    /// Test hook, served outside `command`: the next command's trigger check
    /// lowers the event-wait budget to `budget_ms` and waits, whatever the
    /// triggers say. The budget is lowered only there, so the op's own
    /// encoding never meets it.
    #[cfg(test)]
    ForceWaitNext {
        budget_ms: u64,
    },
    /// Test hook, served outside `command`: whether tessl's runtime is
    /// poisoned, as `Reply::Flag`.
    #[cfg(test)]
    RuntimePoisoned,
    /// Adversarial-test hook (e7adv), served outside `command`: the next
    /// `settle` that has work to wait for, and whose reason is `why`, lowers
    /// the event-wait budget to `budget_ms` first. It reaches the waits a
    /// trigger hook cannot: a scratch recycle, a full status slab, a freed
    /// bytes recycle, an upload or read.
    #[cfg(test)]
    ForceWaitAt {
        why: Wait,
        budget_ms: u64,
    },
    /// Adversarial-test hook, served outside `command`: every status slot
    /// taken, as after 4096 ops whose slots nothing has scanned yet.
    #[cfg(test)]
    FillSlab,
    /// Adversarial-test hook, served outside `command`: the bytes counted as
    /// freed since the last waited commit.
    #[cfg(test)]
    SetFreed {
        bytes: u64,
    },
    /// Adversarial-test hook, served outside `command`: whether the GPU still
    /// has submitted work tessl has not seen complete (`Reply::Flag`).
    #[cfg(test)]
    GpuOutstanding,
    /// Test hook: set tessl's pool cache cap, for an A/B of the cap a
    /// backend opens with against another.
    #[cfg(test)]
    SetPoolCap {
        bytes: usize,
    },
    /// Test hook: override the commit triggers, and after letting
    /// `fail_allocs.0` device allocations through, fail the next
    /// `fail_allocs.1` as an exhausted device would.
    #[cfg(test)]
    Tune {
        overlap: Option<usize>,
        ws_limit: Option<u64>,
        fail_allocs: (u32, u32),
    },
    /// Contiguous copy with axes reordered. `oshape` is the output shape and
    /// `istride[a]` the input stride (elements) of the axis output axis `a`
    /// came from; entries past `rank` are 1 and 0. `generic` forces
    /// `ojas_permute` over the kernel the pattern planner would pick.
    Permute {
        x: Arg,
        rank: u32,
        oshape: [u32; MAX_PERMUTE_RANK],
        istride: [u32; MAX_PERMUTE_RANK],
        generic: bool,
    },
    /// `LayerNorm(x) * w + b` over `rows` rows of `dim`, tessl's
    /// `bert::layer_norm`. `eps` is finite and positive.
    LayerNorm {
        x: Arg,
        w: Arg,
        b: Arg,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// The exact (erf) GELU of `x`: tessl's `bert::bias_gelu_erf` over a
    /// copy of `x` with a zero bias.
    GeluErf {
        x: Arg,
    },
    /// `x + y`, or `x * y` when `mul`, over the numpy broadcast of rank
    /// `rank`: `oshape` is the output shape and `xstride` / `ystride` each
    /// operand's element stride along every output axis (0 where it is
    /// stretched); entries past `rank` are 1 and 0.
    Bcast {
        x: Arg,
        y: Arg,
        mul: bool,
        rank: u32,
        oshape: [u32; MAX_PERMUTE_RANK],
        xstride: [u32; MAX_PERMUTE_RANK],
        ystride: [u32; MAX_PERMUTE_RANK],
    },
    /// `x * scale` into a new buffer.
    ScaleFwd {
        x: Arg,
        scale: f32,
    },
    /// Softmax over each of `rows` rows of `dim`.
    Softmax {
        x: Arg,
        rows: u32,
        dim: u32,
    },
    Embed {
        table: Arg,
        /// `table` is `Bf16`: `n` 2-byte elements, widened as gathered.
        half: bool,
        ids: Arg,
        vocab: u32,
        dim: u32,
    },
    /// Each row's argmax column, `[rows]` u32.
    Argmax {
        x: Arg,
        rows: u32,
        cols: u32,
    },
    /// Each row's `k` leaders: `[rows, k]` f32 values, then `[rows, k]` u32
    /// columns.
    Topk {
        x: Arg,
        rows: u32,
        cols: u32,
        k: u32,
    },
    /// `rows` is the host's grouping of the token ids ([`EmbedRows`]).
    EmbedBwd {
        table: Arg,
        /// `table` is `Bf16` (only scanned, on its bits).
        half: bool,
        grad: Arg,
        rows: EmbedRows,
        dim: u32,
    },
    Linear {
        x: Arg,
        w: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        lane: Lane,
    },
    /// Fused `C = A @ B^T + bias` with bias addition in registers.
    LinearBias {
        x: Arg,
        w: Arg,
        bias: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        lane: Lane,
    },
    /// `gx = gy @ w` on `gx_lane`, `gw = gyᵀ @ x` on `gw_lane`.
    LinearBwd {
        x: Arg,
        w: Arg,
        gy: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        gx_lane: Lane,
        gw_lane: Lane,
    },
    /// `LinearBwd`'s `grad_x` alone: no weight gradient is allocated.
    LinearBwdInput {
        x: Arg,
        w: Arg,
        gy: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        lane: Lane,
    },
    /// `LinearBwd`'s `grad_w` alone: no input gradient is computed. `x` and
    /// `gy` feed the one GEMM; `w` is scanned in place (as f32, or packed
    /// bf16 when `w_half` is set) without widening scratch, and a
    /// `freeze_checked` clean mark skips the scan.
    LinearBwdWeight {
        x: Arg,
        w: Arg,
        w_half: bool,
        gy: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        lane: Lane,
    },
    /// RMSNorm forward, or backward when the sides carry `gy`, of one side
    /// (`rms_norm_*`) or two (q then k, `rms_qk_norm_*`) in one command.
    Rms {
        sides: Vec<RmsSide>,
        eps: f32,
    },
    /// Half-split RoPE on the leading `rotary` values of each row of
    /// `dim`, the rest copied; `rotary == dim` rotates the whole row. `op`
    /// names a fault.
    Rope {
        op: &'static str,
        x: Arg,
        cos: Arg,
        sin: Arg,
        rows: u32,
        dim: u32,
        rotary: u32,
        mode: RopeMode,
        backward: bool,
    },
    /// Replies with the output and the `[bh, t]` row log-sum-exp.
    Sdpa {
        q: Arg,
        k: Arg,
        v: Arg,
        geom: SdpaGeom,
    },
    /// General attention forward; replies with the output and the `[bh,
    /// q_len]` row log-sum-exp. `bias` and `lens` are bound when present.
    /// `op` names a fault: the form that was called.
    Attn {
        op: &'static str,
        q: Arg,
        k: Arg,
        v: Arg,
        bias: Option<Arg>,
        lens: Option<Arg>,
        mask: Option<Arg>,
        geom: AttnGeom,
        extra: AttnExtra,
    },
    /// `conv2d_forward` as im2col, a GEMM on `lane` and a layout pass; replies
    /// with the NCHW output. `pointwise` (1 x 1, stride 1, no padding, views
    /// the GEMM reads in place; the backend decides) takes each image as the
    /// GEMM's `[c, pixels]` operand and writes the output layout directly, so
    /// neither im2col nor the layout pass runs. `op` names a fault, and `bias`
    /// is read when present.
    Conv2d {
        op: &'static str,
        x: Arg,
        w: Arg,
        bias: Option<Arg>,
        geom: ConvGeom,
        lane: Lane,
        pointwise: bool,
        /// The device takes tessl's matrix-unit op when this is not `Off`
        /// and the op covers `geom`.
        tops: Conv2dTensorOps,
    },
    /// `conv_transpose2d_forward` with kernel == stride: a permute to NHWC, a
    /// GEMM and a layout pass; `geom` holds the input extents, the output
    /// channels and the kernel, and `oh`, `ow` the output extents.
    ConvTranspose2d {
        op: &'static str,
        x: Arg,
        w: Arg,
        bias: Option<Arg>,
        geom: ConvGeom,
    },
    /// `conv2d_forward` with `groups == c == o`: one direct kernel, no
    /// im2col. `geom.c == geom.o`; `bias` is read when present.
    DepthwiseConv2d {
        op: &'static str,
        x: Arg,
        w: Arg,
        bias: Option<Arg>,
        geom: ConvGeom,
    },
    /// `group_norm_forward` in three passes (`ojas_gn_sum`, `ojas_gn_sq`,
    /// `ojas_gn_apply`); the per-chunk partial sums are scratch.
    GroupNorm {
        x: Arg,
        w: Arg,
        b: Arg,
        geom: GroupNormGeom,
        eps: f32,
    },
    /// `group_norm_backward` in multi-pass reduction (`ojas_gn_sum`,
    /// `ojas_gn_sq`, `ojas_gn_bwd_stats`, `ojas_gn_bwd_dx`, `ojas_gn_bwd_param`).
    GroupNormBwd {
        x: Arg,
        w: Arg,
        b: Arg,
        gy: Arg,
        geom: GroupNormGeom,
        batch: u32,
        eps: f32,
    },
    /// Declarative elementwise kernel generated by `ojas-kernelgen`
    /// (`kernels/generated_math.metal`).
    GenPointwise {
        op: &'static str,
        kernel: &'static str,
        inputs: Vec<Arg>,
        n_outputs: usize,
        scalars: Vec<u32>,
    },
    /// Two-stage deterministic scalar reduction generated by `ojas-kernelgen`
    /// (`ojas_gen_*_fwd_partial` + `ojas_gen_reduce_mean_finish`).
    GenLossReduce {
        op: &'static str,
        partial_kernel: &'static str,
        pred: Arg,
        target: Arg,
        extra: Option<f32>,
    },
    /// Two-pass max-rescaled deterministic scalar reduction generated by `ojas-kernelgen`
    /// (`ojas_gen_diff_max_{partial,finish}` + `ojas_gen_*_fwd_partial` +
    /// `ojas_gen_reduce_max_scaled_finish`).
    GenMaxScaledLossReduce {
        op: &'static str,
        partial_kernel: &'static str,
        loss_kind: u32,
        pred: Arg,
        target: Arg,
        extra: Option<f32>,
    },
    /// `log_sigmoid_forward` on tessl's `tessl_log_sigmoid_fwd`.
    LogSigmoidFwd {
        input: Arg,
    },
    /// `log_sigmoid_backward` on tessl's `tessl_log_sigmoid_bwd`.
    LogSigmoidBwd {
        input: Arg,
        grad_output: Arg,
    },
    /// Row-wise log-softmax forward/backward generated by `ojas-kernelgen`.
    GenLogSoftmax {
        op: &'static str,
        kernel: &'static str,
        x: Arg,
        g: Option<Arg>,
        rows: u32,
        cols: u32,
    },
    /// NLL loss forward generated by `ojas-kernelgen`.
    GenNllFwd {
        op: &'static str,
        log_probs: Arg,
        targets: Arg,
        rows: u32,
        cols: u32,
        ignore: Option<u32>,
        valid: u32,
    },
    /// NLL loss backward generated by `ojas-kernelgen`.
    GenNllBwd {
        op: &'static str,
        log_probs: Arg,
        targets: Arg,
        rows: u32,
        cols: u32,
        ignore: Option<u32>,
        scale: f32,
    },
    /// Configurable BCE / BCE-with-logits forward generated by `ojas-kernelgen`.
    GenBceOptsFwd {
        op: &'static str,
        from_logits: bool,
        x: Arg,
        target: Arg,
        pos_weight: Option<Arg>,
        weight: Option<Arg>,
        mask: Option<Arg>,
        mode: u32,
    },
    /// Configurable BCE / BCE-with-logits backward generated by `ojas-kernelgen`.
    GenBceOptsBwd {
        op: &'static str,
        from_logits: bool,
        x: Arg,
        target: Arg,
        pos_weight: Option<Arg>,
        weight: Option<Arg>,
        mask: Option<Arg>,
        grad_output: Option<Arg>,
        mode: u32,
    },
    /// `concat` of `xs` along an axis: one `ojas_concat_part` per input into
    /// the output, whose rows are `axis_lens.sum() * inner` long. Every
    /// input is `outer` rows of `axis_lens[i] * inner`.
    Concat {
        xs: Vec<Arg>,
        outer: u32,
        inner: u32,
        axis_lens: Vec<u32>,
    },
    /// `slice`: `len` rows of `inner` starting at row `start` of each of
    /// `outer` blocks of `axis_len` rows.
    Slice {
        x: Arg,
        outer: u32,
        inner: u32,
        axis_len: u32,
        start: u32,
        len: u32,
    },
    /// `fill`: a fresh buffer of `bytes` bytes whose every word is `word`.
    Fill {
        bytes: usize,
        word: u32,
    },
    /// `interpolate_bilinear_forward` on `ojas_bilinear`.
    Bilinear {
        x: Arg,
        geom: BilinearGeom,
    },
    /// `max_pool2d_forward` on `ojas_max_pool2d_fwd`.
    MaxPool2d {
        x: Arg,
        geom: PoolGeom,
    },
    /// `max_pool2d_backward` on `ojas_max_pool2d_bwd`: the forward's input
    /// `x` and the output gradient `dy`.
    MaxPool2dBwd {
        x: Arg,
        dy: Arg,
        geom: PoolGeom,
    },
    /// `relu_backward` on `ojas_relu_bwd`: the forward's input `x` and the
    /// output gradient `gy`.
    ReluBwd {
        x: Arg,
        gy: Arg,
    },
    /// `slice_backward` on `ojas_slice_bwd`; `dims` is `[outer, inner, axis_len,
    /// start, len]`.
    SliceBwd {
        g: Arg,
        dims: [u32; 5],
    },
    /// `interpolate_bilinear_backward` on `ojas_bilinear_bwd`: `x` (scanned,
    /// not read), the gradient `dy` and the host-built axis tables.
    BilinearBwd {
        x: Arg,
        dy: Arg,
        geom: BilinearGeom,
        ys: AxisTable,
        xs: AxisTable,
    },
    /// `avg_pool2d_forward` on `ojas_avg_pool2d_fwd`.
    AvgPool2d {
        x: Arg,
        geom: PoolGeom,
    },
    /// `avg_pool2d_backward` on `ojas_avg_pool2d_bwd`: only the output
    /// gradient `dy` is read (the forward's input supplies the shape).
    AvgPool2dBwd {
        dy: Arg,
        geom: PoolGeom,
    },
    /// `batch_norm_forward`. `args` is `[x, weight, bias, running_mean,
    /// running_var]`; replies with `y`, the saved mean and invstd and, in
    /// training mode only, the updated running mean and variance.
    BatchNorm {
        args: [Arg; 5],
        geom: BatchNormGeom,
        training: bool,
        momentum: f32,
        eps: f32,
    },
    /// `batch_norm_backward`. `args` is `[x, weight, saved_mean,
    /// saved_invstd, grad_output]`; replies with dx, dweight, dbias.
    BatchNormBwd {
        args: [Arg; 5],
        geom: BatchNormGeom,
        training: bool,
    },
    /// `[q, k, v, output, lse, grad_output]`; replies with dQ, dK, dV.
    SdpaBwd {
        args: [Arg; 6],
        geom: SdpaGeom,
    },
    /// With `save`, the reply carries the per-head sigmoid `[rows, heads]`
    /// after the output.
    Gate {
        x: Arg,
        w: Arg,
        b: Arg,
        attn: Arg,
        rows: u32,
        din: u32,
        heads: u32,
        dh: u32,
        save: bool,
    },
    /// With `scales` (a saving forward's sigmoid), the logits are not
    /// recomputed and `b` is not read.
    GateBwd {
        x: Arg,
        w: Arg,
        b: Arg,
        attn: Arg,
        gy: Arg,
        scales: Option<Arg>,
        rows: u32,
        din: u32,
        heads: u32,
        dh: u32,
    },
    Vres {
        v: Arg,
        v0: Arg,
        lam: Arg,
    },
    VresBwd {
        v: Arg,
        v0: Arg,
        lam: Arg,
        gy: Arg,
    },
    /// The gated delta rule's forward: `o`, the final state, the
    /// checkpoints.
    Gdn {
        x: GdnArgs,
    },
    /// Its backward: `dq`, `dk`, `dv`, `dg`, `dbeta`, then `ds0` when the
    /// forward had an initial state.
    GdnBwd {
        x: GdnArgs,
        ckpt: Arg,
        d_o: Arg,
        d_fin: Option<Arg>,
    },
    /// Depthwise causal conv + SiLU over `[batch, seq, channels]` from a
    /// zero state, `w` `[channels, width]`.
    Conv1d {
        x: Arg,
        w: Arg,
        geom: Conv1dGeom,
    },
    /// Its backward: `dx`, then `dw`. `part` is the weight-gradient
    /// scratch the backend charged, in f32 values.
    Conv1dBwd {
        x: Arg,
        w: Arg,
        gy: Arg,
        geom: Conv1dGeom,
        part: usize,
    },
    /// Gated RMSNorm over rows of `dim`, `w` `[dim]`.
    GatedRms {
        x: Arg,
        z: Arg,
        w: Arg,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// Its backward: `dx`, `dz`, then `dw`. `part` as for [`Cmd::Conv1dBwd`].
    GatedRmsBwd {
        x: Arg,
        z: Arg,
        w: Arg,
        gy: Arg,
        rows: u32,
        dim: u32,
        eps: f32,
        part: usize,
    },
    RoundBf16 {
        x: Arg,
    },
    /// A `Bf16` window (`n` 2-byte elements) widened exactly into a new
    /// `F32` buffer.
    ToF32 {
        x: Arg,
    },
    /// An `F16` window (`n` 2-byte elements) widened exactly into a new `F32` buffer.
    ToF32F16 {
        x: Arg,
    },
    /// Zero-copy strided + broadcasted F32/F16 binary forward (`mode`: 0=add, 1=mul, 2=sub, 3=div).
    StridedBinary {
        a: Arg,
        b: Arg,
        geom: Vec<u32>,
        out_elems: usize,
        rank: u32,
        mode: u32,
        flags: u32,
    },
    /// Zero-copy strided F32/F16 unary forward.
    StridedUnary {
        x: Arg,
        geom: Vec<u32>,
        out_elems: usize,
        rank: u32,
        mode: u32,
        is_f16: u32,
        scalar: f32,
    },
    /// An `F32` (or, with `half`, `Bf16`) window checked once for NaN and
    /// infinity, then marked frozen: later ops skip their scan of it and
    /// refuse to write its buffer. Answers `Done`.
    Freeze {
        x: Arg,
        half: bool,
    },
    /// An `F32` window rounded into a new `Bf16` buffer of `n` 2-byte
    /// elements.
    ToBf16 {
        x: Arg,
    },
    Silu {
        x: Arg,
    },
    SiluBwd {
        x: Arg,
        gy: Arg,
    },
    Swiglu {
        gate: Arg,
        up: Arg,
    },
    SwigluBwd {
        gate: Arg,
        up: Arg,
        gy: Arg,
    },
    Sigmoid {
        x: Arg,
    },
    /// `max(x, 0)` of `x`.
    Relu {
        x: Arg,
    },
    SigmoidBwd {
        x: Arg,
        gy: Arg,
    },
    /// The gated delta rule's log decay over `a` `[rows, heads]`.
    GdnDecay {
        a: Arg,
        a_log: Arg,
        dt_bias: Arg,
        heads: u32,
    },
    /// Its backward: `da`, `da_log`, then `ddt_bias`.
    GdnDecayBwd {
        a: Arg,
        a_log: Arg,
        dt_bias: Arg,
        gy: Arg,
        heads: u32,
    },
    Mul {
        a: Arg,
        b: Arg,
    },
    MulBwd {
        a: Arg,
        b: Arg,
        gy: Arg,
    },
    Add {
        x: Arg,
        y: Arg,
    },
    AddBwd {
        x: Arg,
        y: Arg,
        gy: Arg,
    },
    Ce {
        logits: Arg,
        targets: Arg,
        rows: u32,
        vocab: u32,
        ignore: Option<u32>,
        /// Targets neither ignored nor out of range, counted on the host.
        valid: u32,
        grad: bool,
    },
    SeqLogProbs {
        logits: Arg,
        targets: Arg,
        grad_output: Option<Arg>,
        rows: u32,
        vocab: u32,
        ignore: Option<u32>,
    },
    /// Checks every gradient, waits, reports a pending fault (this
    /// command's included), and otherwise returns the global L2 norm.
    ClipNorm {
        grads: Vec<Arg>,
    },
    /// Multiplies every gradient by `scale` in place.
    Scale {
        /// The public op that sent it, named in a frozen-buffer refusal.
        op: &'static str,
        grads: Vec<Arg>,
        scale: f32,
    },
    /// Mean cross-entropy of `x @ w^T` over `t`, one logits tile at a time;
    /// returns the loss and, with `geom.grad`, grad_input and grad_weight.
    LinearCe {
        x: Arg,
        w: Arg,
        t: Arg,
        geom: LceGeom,
        ignore: Option<u32>,
        /// Targets neither ignored nor out of range, counted on the host.
        valid: u32,
    },
    /// Grouped-query causal attention of `q [B, Tq, H, D]` against the
    /// `kv_len` positions written to the rings `k`, `v [B, cap, Hkv, D]`
    /// (position `j` in slot `j % cap`), each query seeing the last
    /// `window` of them (`0`: all).
    CachedAttn {
        q: Arg,
        k: Arg,
        v: Arg,
        kv_dtype: KvDtype,
        batch: u32,
        tq: u32,
        heads: u32,
        kv_heads: u32,
        d: u32,
        cap: u32,
        kv_len: u32,
        window: u32,
    },
    /// `cache[b, (at + t) % cap] = src[b, t]`, in place, only if `src` is
    /// finite. `row` is `Hkv * D`.
    KvWrite {
        cache: Arg,
        src: Arg,
        cache_dtype: KvDtype,
        src_dtype: KvDtype,
        batch: u32,
        tn: u32,
        cap: u32,
        row: u32,
        at: u32,
    },
    /// Paged KV cache write: `pool[slot_mapping[t]] = src[t]`, in place, only
    /// if `src` is finite and every slot is in `0..total_slots`.
    PagedKvWrite {
        pool: Arg,
        src: Arg,
        slot_mapping: Arg,
        pool_dtype: KvDtype,
        src_dtype: KvDtype,
        num_tokens: u32,
        row: u32,
        total_slots: u32,
        check_slots: bool,
    },
    /// Paged grouped-query causal attention over `k_pool`, `v_pool`
    /// `[num_blocks, block_size, Hkv, D]` with `U32` `block_tables`,
    /// `context_lens`, and `query_offsets`.
    PagedAttn {
        q: Arg,
        k_pool: Arg,
        v_pool: Arg,
        block_tables: Arg,
        context_lens: Arg,
        query_offsets: Arg,
        kv_dtype: KvDtype,
        total_q: u32,
        num_seqs: u32,
        max_blocks_per_seq: u32,
        num_blocks: u32,
        block_size: u32,
        heads: u32,
        kv_heads: u32,
        d: u32,
        window: u32,
        splits: u32,
    },
    /// `acc += g`, written only if every input and sum is finite. In place
    /// when `in_place`; otherwise into a new buffer that starts as a copy of
    /// `acc`, which is returned.
    Accumulate {
        acc: Arg,
        g: Arg,
        in_place: bool,
    },
    /// Writes `p`, `m`, `v` only if the whole step is finite.
    AdamW {
        p: Arg,
        g: Arg,
        m: Arg,
        v: Arg,
        /// tessl's `Qwen35AdamW` (`qwen35_adamw_math.h`), in field order.
        scalars: [f32; 8],
    },
    /// Batched multi-tensor AdamW step: checks all entries into one shared
    /// status slot before applying any update, all in one command buffer.
    AdamWBatch {
        entries: Vec<AdamWBatchArgs>,
    },
    /// Checks all gradient buffers for finiteness and optional `|v| <= max_abs`
    /// on device and settles synchronously.
    CheckGradsFinite {
        grads: Vec<Arg>,
        max_abs: Option<f32>,
    },
    /// Writes `p` and `m` only if the whole step is finite.
    Muon {
        p: Arg,
        g: Arg,
        m: Arg,
        rows: usize,
        cols: usize,
        momentum: f32,
        nesterov: bool,
        decay: f32,
        alpha: f32,
        /// Newton-Schulz at `Ns5Precision::Bf16`.
        bf16: bool,
    },
    /// `conv2d_backward` with one group: `ojas_im2col`, two exact-f32 GEMMs
    /// on the layout-permuted `gy` and `ojas_col2im`. Replies with `dx`,
    /// `dw`, then `db` when `bias` is given (it is scanned, not otherwise
    /// read; the gradient is the sum of `gy`). `op` names a fault.
    Conv2dBwd {
        op: &'static str,
        x: Arg,
        w: Arg,
        bias: Option<Arg>,
        gy: Arg,
        geom: ConvGeom,
    },
    /// `conv2d_backward` with `groups == c == o`: three direct kernels, no
    /// GEMM. Replies as [`Cmd::Conv2dBwd`].
    DepthwiseConv2dBwd {
        op: &'static str,
        x: Arg,
        w: Arg,
        bias: Option<Arg>,
        gy: Arg,
        geom: ConvGeom,
    },
    /// `conv_transpose2d_backward` with kernel == stride: `ojas_im2col` of
    /// `gy` read on the input's grid, two exact-f32 GEMMs and a layout pass.
    /// `geom` is the forward's (the input extents, the output channels and
    /// the kernel). Replies as [`Cmd::Conv2dBwd`].
    ConvTranspose2dBwd {
        op: &'static str,
        x: Arg,
        w: Arg,
        bias: Option<Arg>,
        gy: Arg,
        geom: ConvGeom,
    },
    /// `layer_norm_backward` (`kernels/encoder_bwd.metal`): `dx`, `dw`, then
    /// `db`. `b` is read only to be checked, as the forward's operand.
    LnBwd {
        x: Arg,
        w: Arg,
        b: Arg,
        gy: Arg,
        geom: crate::encoder_bwd::LnBwdGeom,
        eps: f32,
    },
    /// `channel_layer_norm_backward` over `[batch, channels, spatial]`
    /// (`spatial > 1`): `dx`, `dw`, then `db`.
    ClnBwd {
        x: Arg,
        w: Arg,
        b: Arg,
        gy: Arg,
        geom: crate::encoder_bwd::ClnBwdGeom,
        eps: f32,
    },
    /// `gelu_erf_backward`: `gy * gelu'(x)`.
    GeluErfBwd {
        x: Arg,
        gy: Arg,
    },
    /// `softmax_backward` from the forward's output `y`, over `rows` rows of
    /// `dim`.
    SoftmaxBwd {
        y: Arg,
        gy: Arg,
        rows: u32,
        dim: u32,
    },
    /// One operand's gradient of a broadcast add or multiply: `g` summed
    /// over the axes the operand was stretched along (each term times
    /// `other`, the other operand, for a multiply). `scan` names operands
    /// the kernel does not read that are checked for NaN and infinity.
    BcastGrad {
        op: &'static str,
        g: Arg,
        other: Option<Arg>,
        scan: Vec<Arg>,
        geom: crate::encoder_bwd::BcastGradGeom,
    },
    /// `attention_backward` (the general tiled backward, `attn_gen_bwd.metal`):
    /// `[q, k, v, output, lse, grad_output]` and the bias and key lengths when
    /// the call has them. Replies with dQ, dK, dV, then the bias gradient when
    /// `geom.bias_grad`. `op` names a fault.
    AttnBwd {
        op: &'static str,
        args: [Arg; 6],
        bias: Option<Arg>,
        lens: Option<Arg>,
        mask: Option<Arg>,
        geom: AttnBwdGeom,
    },
    /// `gelu_tanh_forward` (`kernels/gemma_ops.metal`): torch's
    /// `gelu(approximate="tanh")`, tessl's own formula.
    GeluTanh {
        x: Arg,
    },
    /// `gelu_tanh_backward`: `gy * gelu_tanh'(x)`.
    GeluTanhBwd {
        x: Arg,
        gy: Arg,
    },
    /// `tanh_forward` (`gy` is `None`), or `tanh_backward` with `x` the forward's
    /// output (`kernels/ojas_vision.metal`).
    Tanh {
        x: Arg,
        gy: Option<Arg>,
    },
    /// `reduce_sum` or, with `mean`, `reduce_mean` over the middle axis of
    /// `x` viewed as `dims = [outer, axis_len, inner]`.
    ReduceAxis {
        x: Arg,
        dims: [u32; 3],
        mean: bool,
    },
    /// The backward of `ReduceAxis`: `g` `[outer, inner]` spread along the
    /// axis, divided by its extent for the mean.
    ReduceAxisBwd {
        g: Arg,
        dims: [u32; 3],
        mean: bool,
    },
    /// `seq_mean_forward`: the mean of the first `min(lens[b], seq)` rows of
    /// each batch row of `x`, `[batch, dim]`, on tessl's `segment_mean_rows`.
    SeqMean {
        x: Arg,
        lens: Arg,
        geom: crate::gemma_ops::SeqMeanGeom,
    },
    /// `seq_mean_backward`: `grad` `[batch, dim]` spread back over the rows
    /// the mean read, `[batch, seq, dim]`, on `ojas_seq_mean_bwd`.
    SeqMeanBwd {
        grad: Arg,
        lens: Arg,
        geom: crate::gemma_ops::SeqMeanGeom,
    },
    /// `l2_normalize_forward` at eps `1e-12`, the only one tessl's
    /// `l2_normalize_rows` has: a copy of `x` normalized in place.
    L2Normalize {
        x: Arg,
        rows: u32,
        dim: u32,
    },
    /// `l2_normalize_backward` at the forward's eps, on
    /// `ojas_l2_normalize_bwd`.
    L2NormalizeBwd {
        x: Arg,
        grad: Arg,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// `dequant_affine_bf16`: the packed codes, scales and biases (whole
    /// buffers, byte offset 0) expanded into a new `Bf16` buffer of
    /// `rows * cols` elements for any supported `group_size` (32, 64, 128, 256).
    /// `bits` is the **ojas** width, because this file also builds without
    /// tessl; the device thread maps it (`affine.rs`). Any non-finite result
    /// is reported at the next sync point as
    /// `NonFinite { op: "dequant_affine_bf16" }`.
    DequantAffine {
        packed: Arg,
        scales: Arg,
        biases: Arg,
        bits: ojas_core::AffineBits,
        group_size: u32,
        rows: u32,
        cols: u32,
    },
    /// `dequant_fp8_bf16`: OCP FP8 E4M3FN codes and per-group `Bf16` scales
    /// expanded on device into a new `Bf16` buffer of `rows * cols` elements.
    /// Any NaN code, non-finite scale, or overflowing product raises the op's
    /// status slot, reported at the next sync point as
    /// `NonFinite { op: "dequant_fp8_bf16" }`.
    DequantFp8 {
        data: Arg,
        scales: Arg,
        group_size: u32,
        rows: u32,
        cols: u32,
    },
    /// Safe-math fixed-order `Numerics::Exact` non-GEMM ops (`tessl::exact_ops`).
    ExactRmsNormFwd {
        x: Arg,
        w: Arg,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    ExactRmsNormBwd {
        x: Arg,
        w: Arg,
        gy: Arg,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    ExactSoftmaxFwd {
        x: Arg,
        rows: u32,
        dim: u32,
    },
    ExactSoftmaxBwd {
        y: Arg,
        gy: Arg,
        rows: u32,
        dim: u32,
    },
    ExactCausalSdpaFwd {
        q: Arg,
        k: Arg,
        v: Arg,
        total_heads: u32,
        time: u32,
        dim: u32,
        scale: f32,
        kv_heads: u32,
        heads: u32,
        window: u32,
    },
    ExactCausalSdpaBwd {
        q: Arg,
        k: Arg,
        v: Arg,
        out: Arg,
        lse: Arg,
        gy: Arg,
        total_heads: u32,
        time: u32,
        dim: u32,
        scale: f32,
        kv_heads: u32,
        heads: u32,
        window: u32,
    },
    ExactCeFwd {
        logits: Arg,
        targets: Arg,
        rows: u32,
        vocab: u32,
        has_ignore: bool,
        ignore_index: u32,
        denom: f32,
    },
    ExactCeBwd {
        logits: Arg,
        targets: Arg,
        rows: u32,
        vocab: u32,
        has_ignore: bool,
        ignore_index: u32,
        denom: f32,
    },
    ExactUnary {
        kernel: &'static str,
        x: Arg,
    },
    ExactBinary {
        kernel: &'static str,
        a: Arg,
        b: Arg,
    },
    ExactScaleFwd {
        x: Arg,
        scale: f32,
    },
    ExactStridedUnary {
        x: Arg,
        geom: Vec<u32>,
        out_elems: usize,
        rank: u32,
        mode: u32,
        is_f16: u32,
        scalar: f32,
    },
    ExactStridedBinary {
        a: Arg,
        b: Arg,
        geom: Vec<u32>,
        out_elems: usize,
        rank: u32,
        mode: u32,
        flags: u32,
    },
    ExactAdamW {
        p: Arg,
        g: Arg,
        m: Arg,
        v: Arg,
        flags: u32,
        f64_scalars: [f64; 8],
    },
    /// Fused `linear_q_forward`: `y = x @ dequant(packed, scales, biases)^T`
    /// without materialising `[out, in]` bf16 weights.
    LinearQForward {
        x: Arg,
        packed: Arg,
        scales: Arg,
        biases: Arg,
        bits: ojas_core::AffineBits,
        rows: u32,
        kin: u32,
        nout: u32,
        exact: bool,
    },
    /// Fused `linear_q_backward_input`: `dx = gy @ dequant(packed, scales, biases)`
    /// without materialising `[out, in]` bf16 weights.
    LinearQBackwardInput {
        x: Arg,
        packed: Arg,
        scales: Arg,
        biases: Arg,
        gy: Arg,
        bits: ojas_core::AffineBits,
        rows: u32,
        kin: u32,
        nout: u32,
        exact: bool,
    },
    /// Unified fused quantized linear forward (`Affine` g=32/64/128, `GgufQ4K`,
    /// `GgufQ6K`, `Int8PerChannel`): `y = x @ dequant(W)^T`.
    LinearQuantForward {
        x: Arg,
        packed: Arg,
        scales: Option<Arg>,
        biases: Option<Arg>,
        scheme: u32,
        bits: u32,
        group_size: u32,
        rows: u32,
        kin: u32,
        nout: u32,
    },
    /// Unified paged-KV write for `KvPageDType::Q8`: quantizes `F32 [N, Hkv, D]`
    /// into `U32 [num_blocks, block_size, Hkv, 1 + ceil(D/4)]` in place.
    PagedKvWriteQ8 {
        pool: Arg,
        src: Arg,
        slot_mapping: Arg,
        num_tokens: u32,
        kv_heads: u32,
        head_dim: u32,
        pool_last: u32,
        total_slots: u32,
        check_slots: bool,
    },
    /// Unified paged-KV attention over `KvPageDType::Q8` pages.
    PagedKvAttnQ8 {
        q: Arg,
        k_pool: Arg,
        v_pool: Arg,
        block_tables: Arg,
        seq_lens: Arg,
        batch: u32,
        tq: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        max_blocks: u32,
        num_blocks: u32,
        pool_last: u32,
        window: u32,
    },
    /// Copy physical blocks inside a paged KV pool according to `block_mapping[num_pairs, 2]`.
    PagedKvCopyBlocks {
        pool: Arg,
        block_mapping: Arg,
        pool_dtype: KvDtype,
        num_pairs: u32,
        block_elems: u32,
        num_blocks: u32,
        check_blocks: bool,
    },
}

#[derive(Debug)]
pub(crate) enum Reply {
    Bufs(Vec<NewBuf>),
    Bytes(Vec<u8>),
    Lent(LendOutcome),
    Sourced(SourceOutcome),
    Norm(f32),
    Memory(crate::MetalMemory),
    Done,
    Trimmed(u64),
    #[cfg(test)]
    Flag(bool),
}

pub(crate) struct Msg {
    pub cmd: Cmd,
    pub bf16_accum: bool,
    pub reply: Option<mpsc::SyncSender<Res<Reply>>>,
}

/// Per-call cancellation predicate polled between bounded GPU batches and
/// wait slices. Returning `Err(msg)` aborts non-commit operations promptly.
pub type CancelPoll = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;

/// Default wait slice between cancellation polls on blocking Metal waits.
pub const DEFAULT_CHUNK_WAIT: Duration = Duration::from_millis(25);

/// Default maximum compute dispatches encoded before committing a chunk when
/// cancellation is armed.
pub const DEFAULT_CHUNK_DISPATCHES: usize = 32;

/// Process-wide Metal device memory telemetry reported to external allocators
/// (`gusset::set_external_memory_hook`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalProcessMemory {
    /// Process-wide `MTLDevice.currentAllocatedSize` across all active Metal
    /// backends and tessl pool caches (excludes Rust host staging buffers).
    pub device_live_bytes: u64,
    /// Unified-memory portion of `device_live_bytes` (equal to
    /// `device_live_bytes` on Apple Silicon / unified memory, `0` on discrete).
    pub unified_device_bytes: u64,
}

static METAL_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static METAL_UNIFIED_BYTES: AtomicU64 = AtomicU64::new(0);
static METAL_ACTIVE_DEVICES: AtomicUsize = AtomicUsize::new(0);

/// Returns the latest process-wide Metal device residency snapshot.
///
/// Safe to call from any thread without taking locks or allocating.
pub fn process_memory_stats() -> MetalProcessMemory {
    if METAL_ACTIVE_DEVICES.load(Ordering::Acquire) == 0 {
        return MetalProcessMemory::default();
    }
    MetalProcessMemory {
        device_live_bytes: METAL_LIVE_BYTES.load(Ordering::Relaxed),
        unified_device_bytes: METAL_UNIFIED_BYTES.load(Ordering::Relaxed),
    }
}

pub(crate) fn record_process_memory(allocated: u64, has_unified_memory: bool) {
    METAL_LIVE_BYTES.store(allocated, Ordering::Relaxed);
    METAL_UNIFIED_BYTES.store(
        if has_unified_memory { allocated } else { 0 },
        Ordering::Relaxed,
    );
}

pub(crate) struct MetalDeviceLease;

impl MetalDeviceLease {
    pub(crate) fn acquire() -> Self {
        METAL_ACTIVE_DEVICES.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for MetalDeviceLease {
    fn drop(&mut self) {
        if METAL_ACTIVE_DEVICES.fetch_sub(1, Ordering::AcqRel) == 1 {
            METAL_LIVE_BYTES.store(0, Ordering::Relaxed);
            METAL_UNIFIED_BYTES.store(0, Ordering::Relaxed);
        }
    }
}

/// Shared cancellation and chunking configuration between [`Link`] and the
/// Metal device thread.
pub(crate) struct CancelState {
    poll: Mutex<Option<CancelPoll>>,
    in_commit_phase: AtomicBool,
    chunk_wait_ns: AtomicU64,
    chunk_dispatches: AtomicUsize,
}

impl Default for CancelState {
    fn default() -> Self {
        Self {
            poll: Mutex::new(None),
            in_commit_phase: AtomicBool::new(false),
            chunk_wait_ns: AtomicU64::new(DEFAULT_CHUNK_WAIT.as_nanos() as u64),
            chunk_dispatches: AtomicUsize::new(DEFAULT_CHUNK_DISPATCHES),
        }
    }
}

impl CancelState {
    pub(crate) fn set_poll(&self, poll: Option<CancelPoll>) {
        *self
            .poll
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = poll;
    }

    pub(crate) fn is_armed(&self) -> bool {
        self.poll
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    pub(crate) fn check_cancel(&self) -> Result<(), String> {
        let poll = self
            .poll
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        match poll {
            Some(f) => f(),
            None => Ok(()),
        }
    }

    pub(crate) fn set_commit_phase(&self, in_commit: bool) {
        self.in_commit_phase.store(in_commit, Ordering::Release);
    }

    pub(crate) fn in_commit_phase(&self) -> bool {
        self.in_commit_phase.load(Ordering::Acquire)
    }

    pub(crate) fn set_chunk_wait(&self, wait: Duration) {
        let ns = wait.as_nanos().clamp(1, u64::MAX as u128) as u64;
        self.chunk_wait_ns.store(ns, Ordering::Relaxed);
    }

    pub(crate) fn chunk_wait(&self) -> Duration {
        Duration::from_nanos(self.chunk_wait_ns.load(Ordering::Relaxed).max(1))
    }

    pub(crate) fn set_chunk_dispatches(&self, dispatches: usize) {
        self.chunk_dispatches
            .store(dispatches.max(1), Ordering::Relaxed);
    }

    pub(crate) fn chunk_dispatches(&self) -> usize {
        self.chunk_dispatches.load(Ordering::Relaxed).max(1)
    }
}

/// The sending end. Shared by a backend, its clones, and every buffer it
/// made; the device thread exits when the last one drops.
pub(crate) struct Link {
    tx: mpsc::Sender<Msg>,
    device: DeviceInfo,
    waits: Arc<Waits>,
    /// The opening backend's budget: the upper bound of a memory cap
    /// ([`check_mem_cap`]). Fixed when the device opens, so it is read
    /// here, on the host, without a command.
    budget_cap: u64,
    cancel: Arc<CancelState>,
}

/// Whether `bytes` may be the memory cap of a device opened with a budget of
/// `budget_cap`. A zero cap is meaningless (a cap of 1 already waits after
/// every allocating command). A cap above the budget would void the
/// residency bound in the backend docs: what the device holds past the
/// budget's live bytes stays under one memory cap of frees, one of
/// temporaries, and the pool cap. It runs on the host, before any command,
/// so a refused cap costs the device nothing and a poisoned backend refuses
/// it the same way.
pub(crate) fn check_overlap_dispatches(dispatches: usize) -> Res<()> {
    if dispatches == 0 {
        return Err(OjasError::OutOfRange {
            op: "set_overlap_dispatches",
            detail:
                "zero dispatches between unwaited commits is meaningless: give a positive count"
                    .into(),
        });
    }
    Ok(())
}

pub(crate) fn check_mem_cap(bytes: u64, budget_cap: u64) -> Res<()> {
    if bytes == 0 {
        return Err(OjasError::OutOfRange {
            op: "set_mem_cap",
            detail: "a zero memory cap is meaningless: give a positive byte count".into(),
        });
    }
    if bytes > budget_cap {
        return Err(OjasError::OutOfRange {
            op: "set_mem_cap",
            detail: format!(
                "a memory cap of {bytes} bytes is above the backend's budget of {budget_cap}; the residency bound would not hold"
            ),
        });
    }
    Ok(())
}

/// What the device thread reports once its runtime is up.
#[derive(Debug)]
pub(crate) struct DeviceInfo {
    pub(crate) name: String,
    /// The device runs tessl's cooperative TensorOps kernels.
    pub(crate) tensorops: bool,
}

thread_local! {
    /// Set on every Metal device thread, for its whole life
    /// ([`mark_device_thread`]). A device thread is the only reader of its
    /// own channel and is busy while it runs a command, so a blocking
    /// [`Link::call_with`] from one can wait on a reply that never comes:
    /// on its own link, or on another backend's whose device thread is
    /// waiting back (a cycle).
    static ON_DEVICE_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Mark the calling thread as a Metal device thread. The device thread calls
/// this first thing, before its runtime opens.
pub(crate) fn mark_device_thread() {
    ON_DEVICE_THREAD.with(|flag| flag.set(true));
}

fn on_device_thread() -> bool {
    ON_DEVICE_THREAD.with(std::cell::Cell::get)
}

impl Link {
    pub(crate) fn new(
        tx: mpsc::Sender<Msg>,
        device: DeviceInfo,
        waits: Arc<Waits>,
        budget_cap: u64,
        cancel: Arc<CancelState>,
    ) -> Self {
        Self {
            tx,
            device,
            waits,
            budget_cap,
            cancel,
        }
    }

    pub(crate) fn set_cancel_poll(&self, poll: Option<CancelPoll>) {
        self.cancel.set_poll(poll);
    }

    pub(crate) fn set_commit_phase(&self, in_commit: bool) {
        self.cancel.set_commit_phase(in_commit);
    }

    pub(crate) fn set_chunk_wait(&self, wait: Duration) {
        self.cancel.set_chunk_wait(wait);
    }

    pub(crate) fn chunk_wait(&self) -> Duration {
        self.cancel.chunk_wait()
    }

    pub(crate) fn set_chunk_dispatches(&self, dispatches: usize) {
        self.cancel.set_chunk_dispatches(dispatches);
    }

    /// The budget the device opened with, the bound of a memory cap.
    pub(crate) fn budget_cap(&self) -> u64 {
        self.budget_cap
    }

    pub(crate) fn device_name(&self) -> &str {
        &self.device.name
    }

    pub(crate) fn has_tensorops(&self) -> bool {
        self.device.tensorops
    }

    /// The lane for a GEMM of two operands with these bf16-exact flags on
    /// this device ([`Lane::of`]).
    pub(crate) fn lane(&self, a_bf16_exact: bool, b_bf16_exact: bool) -> Lane {
        Lane::of(self.device.tensorops, a_bf16_exact, b_bf16_exact)
    }

    /// Waited GPU commits the device thread has made so far, by trigger.
    pub(crate) fn wait_counts(&self) -> WaitCounts {
        self.waits.snapshot()
    }

    /// Compute dispatches the device thread has encoded so far.
    pub(crate) fn dispatches(&self) -> u64 {
        self.waits.dispatches()
    }

    /// Uploads the device thread has accepted so far, by route.
    pub(crate) fn upload_counts(&self) -> UploadCounts {
        self.waits.upload_snapshot()
    }

    /// The host kept a copy of `bytes` of `U32` upload values.
    pub(crate) fn note_id_snapshot(&self, bytes: usize) {
        self.waits.note_id_snapshot(bytes);
    }

    /// Waits that ran out of their budget so far.
    #[cfg(test)]
    pub(crate) fn timeouts(&self) -> u64 {
        self.waits.timeouts()
    }

    /// Dispatches of the kernel named `name` the device thread has encoded.
    pub(crate) fn kernel_dispatches(&self, name: &str) -> u64 {
        self.waits.kernel_count(name)
    }

    /// Run `cmd` on the device thread and wait for its result (with `bf16_accum = false`).
    pub(crate) fn call(&self, cmd: Cmd) -> Res<Reply> {
        self.call_with(cmd, false)
    }

    /// Run `cmd` on the device thread with an explicit `bf16_accum` flag.
    ///
    /// Refused, before anything is sent, when called on any Metal device
    /// thread, this link's or another backend's (a `with_runtime` closure
    /// that runs an op, `sync`, `trim_pool`, or a budget trim it triggers).
    /// On this link's own thread the wait could never end, because that
    /// thread is the only reader of the channel. On another backend's it
    /// ends only if that thread is not itself waiting back on this one, and
    /// two closures that each call the other's backend are exactly that
    /// cycle. [`Link::post`] never waits and stays allowed.
    fn cmd_abortable(&self, cmd: &Cmd) -> bool {
        if self.cancel.in_commit_phase() {
            return false;
        }
        !matches!(
            cmd,
            Cmd::AdamW { .. }
                | Cmd::Muon { .. }
                | Cmd::Free { .. }
                | Cmd::Memory { .. }
                | Cmd::TrimPool
        )
    }

    pub(crate) fn call_with(&self, cmd: Cmd, bf16_accum: bool) -> Res<Reply> {
        if on_device_thread() {
            return Err(metal_err(
                "device-thread re-entry refused: a with_runtime closure (or a budget trim it triggered) \
                 made a blocking call into a Metal backend from a device thread; calls into the \
                 backend it runs on, and cross-backend waits, are refused",
            ));
        }
        let abortable = self.cmd_abortable(&cmd);
        if abortable {
            if let Err(msg) = self.cancel.check_cancel() {
                return Err(metal_err(msg));
            }
        }
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .send(Msg {
                cmd,
                bf16_accum,
                reply: Some(reply),
            })
            .map_err(|_| gone())?;
        if !abortable {
            return rx.recv().map_err(|_| gone())?;
        }
        let chunk_wait = self.cancel.chunk_wait();
        loop {
            match rx.recv_timeout(chunk_wait) {
                Ok(res) => return res,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Err(msg) = self.cancel.check_cancel() {
                        return Err(metal_err(msg));
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(gone()),
            }
        }
    }

    /// Queue `cmd` without waiting. Used for frees, which cannot fail in a
    /// way the dropping thread could act on.
    pub(crate) fn post(&self, cmd: Cmd) {
        // A closed channel means the device thread has exited, and its
        // buffer table, with this buffer in it, is already gone.
        let _ = self.tx.send(Msg {
            cmd,
            bf16_accum: false,
            reply: None,
        });
    }
}

fn gone() -> OjasError {
    OjasError::Backend {
        id: BackendId::Metal,
        detail: "Metal device thread has exited".to_string(),
    }
}

/// Rows per partial sum of the RMSNorm weight gradient (`RMS_W_CHUNK` in
/// the Metal source).
pub(crate) const RMS_W_CHUNK: u32 = 64;

/// Partial sums the RMSNorm weight gradient is reduced through. The backend
/// charges `rows + chunks * dim` scratch for them and the rstd vector.
pub(crate) fn rms_w_chunks(rows: u32) -> u32 {
    rows.div_ceil(RMS_W_CHUNK)
}

/// Tiling of a linear cross-entropy call, computed once on the host so the
/// budget charge and the device's allocations come from the same numbers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LceGeom {
    pub n: usize,
    pub d: usize,
    pub v: usize,
    /// Rows and vocabulary columns of one logits tile.
    pub rt: usize,
    pub ct: usize,
    /// Whether some x (or weight) row tile starts at a byte offset tessl's
    /// GEMMs cannot take (not 16-aligned), so it is staged in a copy. A
    /// `w_half` weight always is: each tile is widened into the stage.
    pub stage_x: bool,
    pub stage_w: bool,
    /// The gradients the call returns.
    pub grads: CeGrads,
    /// The weight is `Bf16` (the tied table at 2 bytes per element).
    pub w_half: bool,
}

/// Whether a row tile of a `[rows, step]` matrix at byte offset `off`, cut
/// every `tile` rows, can start off 16-byte alignment.
fn needs_stage(off: usize, step: usize, tile: usize, rows: usize) -> bool {
    let tiles = rows.div_ceil(tile);
    let tile_bytes = tile.saturating_mul(step).saturating_mul(4);
    !(off.is_multiple_of(16) && (tiles == 1 || tile_bytes.is_multiple_of(16)))
}

// `SQ_PIECE` (elements of one tessl `sq_norm` piece and of one
// `ojas_scale_multi` threadgroup, `NORM_CHUNK` in the Metal source) and
// `SQ_OUT_WORDS` (result words of `sq_norm`) are tessl's own constants,
// owned by `crate::layout`, which also covers a build without tessl.
pub(crate) use crate::layout::{SQ_OUT_WORDS, SQ_PIECE};

/// Chunks `clip_grad_norm` cuts `n` gradient values into: tessl `sq_norm`'s
/// pieces (two words each in its parts buffer, `SqNormPlan::parts_words`)
/// and `ojas_scale_multi`'s threadgroups.
pub(crate) fn norm_chunks(n: usize) -> usize {
    n.div_ceil(SQ_PIECE)
}

/// Partial sums `ojas_reduce_partial` uses for `n` values.
pub(crate) fn reduce_groups(n: usize) -> usize {
    n.div_ceil(4096).clamp(1, 1024)
}

impl LceGeom {
    /// The `(rt, ct)` tile of the caller's `chunk`, clamped to the problem
    /// and so that every matrix tessl's GEMMs see in one tile holds at most
    /// `i32::MAX` elements (`require_i32_extent`, `../tessl/src/gemm.rs`): the
    /// `[rt, ct]` logits, the `[rt, d]` input tile and input-gradient
    /// destination, and the `[ct, d]` weight tile and weight-gradient
    /// destination. A smaller tile only lowers scratch. A model dim whose
    /// single row, `[1, d]`, is past the limit cannot be tiled at all and is
    /// [`OjasError::Unsupported`], before any work.
    pub(crate) fn tiles(
        op: &'static str,
        n: usize,
        d: usize,
        v: usize,
        chunk: CeChunk,
    ) -> Result<(usize, usize), OjasError> {
        let limit = i32::MAX as usize;
        if d > limit {
            return Err(OjasError::Unsupported {
                op,
                detail: format!(
                    "a model dim of {d} elements puts one [1, {d}] tile row past the i32 \
                     indexing limit {limit}"
                ),
            });
        }
        let by_d = limit / d.max(1);
        let rt = chunk.rows.min(n).min(by_d).max(1);
        let ct = chunk.cols.min(v).min(by_d).min(limit / rt).max(1);
        Ok((rt, ct))
    }

    /// The tiling of `(rt, ct)` from [`Self::tiles`]. `w_half` is a `Bf16`
    /// weight, whose tiles are always staged ([`Self::scratch`] then charges
    /// one `[ct, d]` f32 tile).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        n: usize,
        d: usize,
        v: usize,
        rt: usize,
        ct: usize,
        x_off: usize,
        w_off: usize,
        grads: CeGrads,
        w_half: bool,
    ) -> Self {
        Self {
            n,
            d,
            v,
            rt,
            ct,
            stage_x: needs_stage(x_off, d, rt, n),
            stage_w: w_half || needs_stage(w_off, d, ct, v),
            grads,
            w_half,
        }
    }

    /// Elements of device scratch: the logits tile, per-row (max, sum,
    /// target logit, target-excluded sum), the loss rows and their reduction, and the GEMM
    /// destination of each gradient asked for (`[rt, d]` for the input's,
    /// `[ct, d]` for the weight's); plus any staging copies.
    pub(crate) fn scratch(&self) -> Option<usize> {
        let mut total = self.rt.checked_mul(self.ct)?;
        let mut add = |x: usize| -> Option<()> {
            total = total.checked_add(x)?;
            Some(())
        };
        add(self.rt.checked_mul(4)?)?;
        add(self.n)?;
        add(1 + reduce_groups(self.n))?;
        let x_tile = self.rt.checked_mul(self.d)?;
        let w_tile = self.ct.checked_mul(self.d)?;
        if self.grads.input {
            add(x_tile)?;
        }
        if self.grads.weight {
            add(w_tile)?;
        }
        if self.stage_x {
            add(x_tile)?;
        }
        if self.stage_w {
            add(w_tile)?;
        }
        Some(total)
    }
}

pub(crate) fn metal_err(detail: impl Into<String>) -> OjasError {
    OjasError::Backend {
        id: BackendId::Metal,
        detail: detail.into(),
    }
}

/// The Metal device can no longer run work (tessl poisoned its runtime).
pub(crate) fn device_lost(detail: impl Into<String>) -> OjasError {
    OjasError::DeviceLost {
        backend: BackendId::Metal,
        detail: detail.into(),
    }
}

#[cfg(test)]
mod cancel_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn link_call_aborts_on_cancel_outside_commit_phase_and_completes_in_commit_phase() {
        let (tx, rx) = mpsc::channel::<Msg>();
        let cancel = Arc::new(CancelState::default());
        let link = Link::new(
            tx,
            DeviceInfo {
                name: "mock-metal".to_string(),
                tensorops: false,
            },
            Arc::new(Waits::default()),
            1 << 20,
            cancel,
        );
        link.set_chunk_wait(Duration::from_millis(10));
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancelled);
        link.set_cancel_poll(Some(Arc::new(move || {
            if flag.load(Ordering::Acquire) {
                Err("cancelled: Deadline".to_string())
            } else {
                Ok(())
            }
        })));

        // Worker thread that delays reply by 150ms for the first command, then replies immediately.
        let worker = std::thread::spawn(move || {
            if let Ok(msg) = rx.recv() {
                std::thread::sleep(Duration::from_millis(150));
                if let Some(reply) = msg.reply {
                    let _ = reply.send(Ok(Reply::Done));
                }
            }
            if let Ok(msg) = rx.recv() {
                if let Some(reply) = msg.reply {
                    let _ = reply.send(Ok(Reply::Done));
                }
            }
        });

        // Trigger cancel after 25ms while Sync is waiting outside commit phase.
        let flag_bg = Arc::clone(&cancelled);
        let cancel_thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            flag_bg.store(true, Ordering::Release);
        });

        let t0 = Instant::now();
        let err = link
            .call(Cmd::Sync)
            .expect_err("sync outside commit phase must abort promptly on cancel");
        assert!(
            matches!(err, OjasError::Backend { ref detail, .. } if detail.contains("cancelled")),
            "unexpected error: {err:?}"
        );
        assert!(
            t0.elapsed() < Duration::from_millis(140),
            "abortable wait took too long: {:?}",
            t0.elapsed()
        );
        cancel_thread.join().unwrap();

        // Now enter commit phase: Sync must NOT abort even though cancel is tripped.
        link.set_commit_phase(true);
        let reply = link
            .call(Cmd::Sync)
            .expect("sync inside commit phase must stay uninterruptible");
        assert!(matches!(reply, Reply::Done));
        worker.join().unwrap();
    }

    #[test]
    fn process_memory_stats_tracks_unified_and_clears_on_last_device_drop() {
        assert_eq!(process_memory_stats(), MetalProcessMemory::default());
        {
            let _lease = MetalDeviceLease::acquire();
            record_process_memory(128 << 20, true);
            assert_eq!(
                process_memory_stats(),
                MetalProcessMemory {
                    device_live_bytes: 128 << 20,
                    unified_device_bytes: 128 << 20,
                }
            );
            record_process_memory(64 << 20, false);
            assert_eq!(
                process_memory_stats(),
                MetalProcessMemory {
                    device_live_bytes: 64 << 20,
                    unified_device_bytes: 0,
                }
            );
        }
        assert_eq!(process_memory_stats(), MetalProcessMemory::default());
    }
}
