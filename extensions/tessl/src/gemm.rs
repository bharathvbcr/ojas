//! GEMM dispatch: TensorOps `matmul2d` (preferred) or `simdgroup_matrix` fallback.
//!
//! GEMM v2: Morton 1D TG walk, one binder per GEMM (no C zero pass), MLP/bf16 split-K,
//! `execution_simdgroups<4>` on bf16/relaxed kernels (see matmul_tensorops.metal).
//!
//! Phase H: `PrecisionMode::Bf16` uses bf16 TensorOps GEMMs (f32 accumulate).
//! Callers may keep persistent bf16 activation/weight buffers; `ensure_bf16`
//! is a no-op when the operand is already bf16. Residual/RMSNorm/CE stay f32.
//! Optional `relaxed_precision` (tf32-class) on f32 GEMMs as a bridge; off by
//! default for golden parity.

// A GEMM dispatch takes A, B, C, four extents and a layout flag. Bundling
// them into a parameter struct would add a type whose only purpose is to
// satisfy a lint, and every call site would immediately destructure it.
#![allow(clippy::too_many_arguments)]

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputePipelineState;

use crate::runtime::{mtl_size, GpuRuntime, PrecisionMode};
use crate::tensor::{DType, Tensor};

#[derive(Clone, Copy)]
enum Layout {
    NN,
    TN,
    NT,
}

/// MPP uses signed 32-bit extents/offset arithmetic, and the TensorOps kernels
/// cast their extents to `int`. Every public GEMM operand — tensor or raw
/// buffer — passes this before encoding, which also keeps every logical element
/// address below `u32::MAX` for the kernels' `uint` tile arithmetic.
pub(crate) fn require_i32_extent(numel: usize, what: &str) -> Result<(), String> {
    if numel > i32::MAX as usize {
        return Err(format!("{what} exceeds signed 32-bit kernel indexing"));
    }
    Ok(())
}

/// All public GEMM paths validate before casting, allocating scratch, or encoding.
/// MPP uses signed 32-bit extents/offset arithmetic; reject larger matrices.
/// `entry` is the public function, named in the alignment error.
fn validate_gemm(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    layout: Layout,
    allow_bf16: bool,
    entry: &str,
) -> Result<(usize, usize, usize), String> {
    for (t, operand) in [(a, "A"), (b, "B"), (c, "C")] {
        t.validate()?;
        if t.shape.len() != 2 || t.shape.contains(&0) {
            return Err("GEMM requires nonempty rank-2 tensors".into());
        }
        require_i32_extent(t.numel(), "GEMM")?;
        require_view_alignment(t, entry, operand)?;
    }
    if !std::sync::Arc::ptr_eq(a.runtime(), b.runtime()) || !std::sync::Arc::ptr_eq(a.runtime(), c.runtime()) {
        return Err("GEMM tensors must belong to the same runtime".into());
    }
    if c.dtype != DType::F32 || (!allow_bf16 && (a.dtype != DType::F32 || b.dtype != DType::F32)) {
        return Err("GEMM operand dtype does not match the selected precision path".into());
    }
    let (m, k, k2, n) = match layout {
        Layout::NN => (a.shape[0], a.shape[1], b.shape[0], b.shape[1]),
        Layout::TN => (a.shape[1], a.shape[0], b.shape[0], b.shape[1]),
        Layout::NT => (a.shape[0], a.shape[1], b.shape[1], b.shape[0]),
    };
    if k != k2 || c.shape != [m, n] {
        return Err("GEMM inner dimensions or output shape do not match".into());
    }
    if a.overlaps(c) || b.overlaps(c) {
        return Err("GEMM output must not overlap either input".into());
    }
    Ok((m, n, k))
}

/// Byte alignment every GEMM operand view must start on — one rule for every
/// kernel family:
///
/// | family | kernels | rule |
/// |---|---|---|
/// | plain | exact f32 NN/TN/NT, split-K, simdgroup | 16 B |
/// | exact accumulate | `tn_accum_f32`, `nt_accum_f32` | 16 B |
/// | cooperative | bf16/f16/relaxed-f32 NN, bf16 TN/NT | 16 B |
/// | cooperative accumulate | `tn_accum_bf16_f32`, `nt_accum_bf16_f32` | 16 B |
/// | epilogue | `*_epi*` | 16 B |
/// | batched | `*_batched`, at every batch's start | 16 B |
///
/// Every kernel builds inline `tensor(ptr, extents, strides)` views over a
/// raw device pointer — not `MTLTensor` objects, whose alignment
/// `crate::mtl_tensor` checks separately — and each interior tile already
/// rebases that pointer to an arbitrary element (`A + ty * K`). The 64-byte
/// rule the cooperative, accumulate, epilogue and batched entries used to
/// enforce was not a hardware requirement. On the M5 Pro every family is
/// bit-identical to its 0-offset run at 4, 8, 16, 32 and 48 bytes, under Metal
/// API and shader validation (`bench/results/gemm_align_probe_m5pro.txt`, from
/// `alignment_probe::alignment_probe_report`). 16 bytes is the documented
/// contract, not a measured floor; nothing below it is relied on.
pub(crate) const GEMM_VIEW_ALIGN: usize = 16;

/// Refuse an operand view that does not start on [`GEMM_VIEW_ALIGN`]. The
/// error names the public entry point and the operand.
fn require_view_alignment(t: &Tensor, entry: &str, operand: &str) -> Result<(), String> {
    if !t.byte_offset.is_multiple_of(GEMM_VIEW_ALIGN) {
        return Err(format!(
            "{entry}: operand {operand} byte_offset {} is not {GEMM_VIEW_ALIGN}-byte aligned \
             (every GEMM operand view must start on a {GEMM_VIEW_ALIGN}-byte boundary)",
            t.byte_offset
        ));
    }
    Ok(())
}

/// Tall-K / small-MN → split-K: the bf16 lane's parallel split-K
/// ([`tn_par_bf16_k_tile`]) and exact f32's `C +=` (sequential split-K).
/// Attn dW: M=N=128, K=BT=4096. MLP dW: one side = mlp_dim=384.
fn prefer_tn_splitk(m: usize, n: usize, k: usize) -> bool {
    k >= 2048 && m <= 384 && n <= 384 && m.min(n) <= 128
}

/// Whether a remaining GEMM route decision changes products or their sum.
///
/// The accumulate-kernel environment flags are not decisions. They were
/// removed; a comment may still name them, and no string literal reads them.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RouteArithmetic {
    /// Different products, or the same products added in a different order.
    Changing,
    /// One kernel: the same products in the same order.
    Preserving,
}

/// Route decisions that remain after the accumulate-kernel flags were removed.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RouteDecision {
    /// [`prefer_tn_splitk`] sends tall-K, small-MN shapes to a split-K kernel.
    PreferTnSplitk,
    /// K partitions versus one dispatch over all of K.
    SplitKVersusOneLaunch,
    /// 64×64 versus 128×64 ([`coop_narrow`], [`epi_tile_auto`]).
    EpiTileWidth,
    /// bf16, f16, relaxed f32, or exact f32.
    Dtype,
    /// [`gemm`] with no tile override, on the cooperative-destination path.
    AutoCoopTile,
    /// [`gemm_tiled`] forced to the tile [`nn_coop_kernel`] already returns.
    ForcedMatchingCoopTile,
}

/// Classification of [`RouteDecision`].
///
/// [`RouteDecision::PreferTnSplitk`] and
/// [`RouteDecision::SplitKVersusOneLaunch`] change association: a split-K
/// kernel sums K in partitions, and [`gemm_tn_splitk_par_f32`] records that
/// this rounding differs from one dispatch over all of K.
/// [`RouteDecision::EpiTileWidth`] instantiates `matmul2d_descriptor(SM, SN, ...)`
/// at 64×64 or 128×64 (`kernels/gemm_coop.h` `mm_coop`). Those two geometries
/// were not measured bit-equal, so a width change is not a preserving route.
/// [`RouteDecision::Dtype`] changes the products (the element type, and
/// `RELAXED` on the f32 descriptor) and is left out of the bitwise sweep.
/// [`RouteDecision::AutoCoopTile`] and
/// [`RouteDecision::ForcedMatchingCoopTile`] preserve arithmetic when they
/// name the same kernel: [`gemm_dispatch`] then runs one
/// [`dispatch_tensorops_nn_coop`]. Forcing the other width is
/// [`RouteDecision::EpiTileWidth`], not this pair.
#[cfg(test)]
pub(crate) fn route_arithmetic(decision: RouteDecision) -> RouteArithmetic {
    match decision {
        RouteDecision::PreferTnSplitk
        | RouteDecision::SplitKVersusOneLaunch
        | RouteDecision::EpiTileWidth
        | RouteDecision::Dtype => RouteArithmetic::Changing,
        RouteDecision::AutoCoopTile | RouteDecision::ForcedMatchingCoopTile => RouteArithmetic::Preserving,
    }
}

/// Tile sizes for TensorOps kernels (must match matmul_tensorops.metal).
///
/// `tests/audit_gemm_tiles.rs` checks each `TILE_*` against the kernel it is
/// paired with: the arms of `coop_kernel`, `epi_kernel`, the batched `match` and
/// `SplitKPar::kernel`, and the kernel of every `pipeline("...")` call it
/// follows, in any file under `src/`. A dispatch outside this module takes its
/// geometry from here, not from local constants.
#[derive(Clone, Copy)]
pub(crate) struct TileGeom {
    pub(crate) sm: usize,
    pub(crate) sn: usize,
    /// Simdgroups per TG (`execution_simdgroups<N>`). Exact f32 uses 1.
    pub(crate) simdgroups: usize,
}

const TILE_F32: TileGeom = TileGeom {
    sm: 32,
    sn: 32,
    simdgroups: 1,
};
/// Coop TN/NT descriptor kernels (128×64 sg4; bench/results/
/// bf16_tnnt_coop_m5pro.txt: 1.5–2.0× over the multiply single-run kernels).
const TILE_COOP_TN_NT: TileGeom = TileGeom {
    sm: 128,
    sn: 64,
    simdgroups: 4,
};
/// Coop accumulate kernels (64×64 sg4; load-add-store, 1.4–1.5× over
/// multiply_accumulate at bandwidth-bound shapes).
const TILE_COOP_ACCUM: TileGeom = TileGeom {
    sm: 64,
    sn: 64,
    simdgroups: 4,
};

/// The bf16 parallel split-K's cooperative tile
/// (`matmul2d_tensorops_tn_splitk_par_bf16_f32`, 64×64 sg4).
const TILE_COOP_SPLITK: TileGeom = TileGeom {
    sm: 64,
    sn: 64,
    simdgroups: 4,
};

/// Exact 1D TG count for a `tiles_n × tiles_m` rectangle (no power-of-two pad —
/// padding blew up tall NN shapes like BT×C and erased the binder win).
fn morton_tg_count(tiles_n: usize, tiles_m: usize) -> usize {
    tiles_n.saturating_mul(tiles_m).max(1)
}

/// Live TN/NT TensorOps descriptors (transpose_left/right). Fixed multi-tile
/// slice axes: TN slices A's M on dim0; NT slices B's N on dim1.
const USE_TN_NT_DESCRIPTORS: bool = true;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmBackend {
    /// MPP TensorOps `matmul2d` (Metal 4 / macOS 26+, M5 accelerators).
    TensorOps,
    /// Hand-tiled `simdgroup_matrix` portable path.
    Simdgroup,
}

impl GemmBackend {
    pub fn kernel_name_f32(self) -> &'static str {
        match self {
            GemmBackend::TensorOps => "matmul2d_tensorops_f32",
            GemmBackend::Simdgroup => "matmul_simdgroup_f32",
        }
    }
}

/// Pick TensorOps when the metallib contains it; else simdgroup.
pub fn select_backend(rt: &GpuRuntime) -> GemmBackend {
    if rt.has_tensorops() {
        GemmBackend::TensorOps
    } else {
        GemmBackend::Simdgroup
    }
}

fn validate_cast_input(src: &Tensor, dtype: DType) -> Result<(), String> {
    src.validate()?;
    if src.dtype != dtype || src.numel() == 0 || src.numel() > u32::MAX as usize {
        return Err("cast requires the declared dtype and 1..=u32::MAX elements".into());
    }
    Ok(())
}

/// Cast f32 tensor → bf16 (GPU). Used at GEMM boundaries under `PrecisionMode::Bf16`.
pub fn cast_f32_to_bf16(src: &Tensor) -> Result<Tensor, String> {
    validate_cast_input(src, DType::F32)?;
    let rt = src.runtime();
    // The cast writes every element.
    let dst = rt.alloc_tensor_unzeroed(&src.shape, DType::BF16)?;
    cast_f32_to_bf16_into(src, &dst)?;
    Ok(dst)
}

/// Cast into an existing bf16 buffer (persistent weight banks).
pub fn cast_f32_to_bf16_into(src: &Tensor, dst: &Tensor) -> Result<(), String> {
    validate_cast_input(src, DType::F32)?;
    dst.validate()?;
    if dst.dtype != DType::BF16
        || src.shape != dst.shape
        || !std::sync::Arc::ptr_eq(src.runtime(), dst.runtime())
        || src.overlaps(dst)
    {
        return Err("cast destination must match shape/runtime, be bf16, and not overlap source".into());
    }
    cast_between(src, dst, "cast_f32_to_bf16")
}

/// Hot-resident bf16 clone of an f32 master (weights / EMA banks).
pub fn cast_f32_to_bf16_hot(src: &Tensor) -> Result<Tensor, String> {
    validate_cast_input(src, DType::F32)?;
    let rt = src.runtime();
    let dst = rt.alloc_tensor_bf16_hot(&src.shape)?;
    cast_f32_to_bf16_into(src, &dst)?;
    Ok(dst)
}

/// `dst = src^T` for f32 matrices `[rows, cols]` and `[cols, rows]` (GPU).
pub fn transpose_f32_into(src: &Tensor, dst: &Tensor) -> Result<(), String> {
    validate_cast_input(src, DType::F32)?;
    dst.validate()?;
    let (s, d) = (src.shape(), dst.shape());
    if s.len() != 2
        || d != [s[1], s[0]]
        || dst.dtype != DType::F32
        || !std::sync::Arc::ptr_eq(src.runtime(), dst.runtime())
        || src.overlaps(dst)
    {
        return Err(format!(
            "transpose: destination {d:?} must be f32 [cols, rows] of the 2-D source {s:?}, on its runtime, not overlapping it"
        ));
    }
    let rt = src.runtime();
    let p = rt.pipeline("transpose2d_f32")?;
    crate::dispatch::dispatch_1d(rt, &p, src.numel(), |bnd| {
        crate::dispatch::set_tensor(bnd, src, 0);
        crate::dispatch::set_tensor(bnd, dst, 1);
        crate::dispatch::set_u32(bnd, s[0] as u32, 2);
        crate::dispatch::set_u32(bnd, s[1] as u32, 3);
    })?;
    Ok(())
}

/// Cast bf16 tensor → f32 (GPU).
pub fn cast_bf16_to_f32(src: &Tensor) -> Result<Tensor, String> {
    validate_cast_input(src, DType::BF16)?;
    let rt = src.runtime();
    // The cast writes every element.
    let dst = rt.alloc_tensor_unzeroed(&src.shape, DType::F32)?;
    cast_bf16_to_f32_into(src, &dst)?;
    Ok(dst)
}

/// Widen bf16 into an existing f32 tensor (exact: every bf16 is an f32).
pub fn cast_bf16_to_f32_into(src: &Tensor, dst: &Tensor) -> Result<(), String> {
    validate_cast_input(src, DType::BF16)?;
    dst.validate()?;
    if dst.dtype != DType::F32
        || src.shape != dst.shape
        || !std::sync::Arc::ptr_eq(src.runtime(), dst.runtime())
        || src.overlaps(dst)
    {
        return Err("cast destination must match shape/runtime, be f32, and not overlap source".into());
    }
    cast_between(src, dst, "cast_bf16_to_f32")
}

/// `f32 -> f16`, allocating the destination.
pub fn cast_f32_to_f16(src: &Tensor) -> Result<Tensor, String> {
    validate_cast_input(src, DType::F32)?;
    let rt = src.runtime();
    // The cast writes every element.
    let dst = rt.alloc_tensor_unzeroed(&src.shape, DType::F16)?;
    cast_f32_to_f16_into(src, &dst)?;
    Ok(dst)
}

/// Cast f32 into an existing f16 buffer (persistent weight/activation banks).
pub fn cast_f32_to_f16_into(src: &Tensor, dst: &Tensor) -> Result<(), String> {
    validate_cast_input(src, DType::F32)?;
    dst.validate()?;
    if dst.dtype != DType::F16
        || src.shape != dst.shape
        || !std::sync::Arc::ptr_eq(src.runtime(), dst.runtime())
        || src.overlaps(dst)
    {
        return Err("cast destination must match shape/runtime, be f16, and not overlap source".into());
    }
    cast_between(src, dst, "cast_f32_to_f16")
}

/// `f16 -> f32`, allocating the destination.
pub fn cast_f16_to_f32(src: &Tensor) -> Result<Tensor, String> {
    validate_cast_input(src, DType::F16)?;
    let rt = src.runtime();
    // The cast writes every element.
    let dst = rt.alloc_tensor_unzeroed(&src.shape, DType::F32)?;
    cast_f16_to_f32_into(src, &dst)?;
    Ok(dst)
}

/// Widen f16 into an existing f32 tensor (exact: every f16 is an f32).
pub fn cast_f16_to_f32_into(src: &Tensor, dst: &Tensor) -> Result<(), String> {
    validate_cast_input(src, DType::F16)?;
    dst.validate()?;
    if dst.dtype != DType::F32
        || src.shape != dst.shape
        || !std::sync::Arc::ptr_eq(src.runtime(), dst.runtime())
        || src.overlaps(dst)
    {
        return Err("cast destination must match shape/runtime, be f32, and not overlap source".into());
    }
    cast_between(src, dst, "cast_f16_to_f32")
}

/// Shared elementwise cast dispatch.
fn cast_between(src: &Tensor, dst: &Tensor, kernel: &str) -> Result<(), String> {
    let n = src.numel();
    if n > u32::MAX as usize {
        return Err(format!("{kernel}: element count exceeds uint indexing"));
    }
    let rt = src.runtime();
    let p = rt.pipeline(kernel)?;
    crate::dispatch::dispatch_1d(rt, &p, n, |bnd| {
        crate::dispatch::set_tensor(bnd, src, 0);
        crate::dispatch::set_tensor(bnd, dst, 1);
        crate::dispatch::set_u32(bnd, n as u32, 2);
    })
}

/// `t` as a bf16 operand: borrowed when it already is one (no `Tensor`
/// clone, so no shape `Vec` and no refcount traffic per GEMM), a fresh
/// rounded copy when it is f32.
fn ensure_bf16(t: &Tensor) -> Result<std::borrow::Cow<'_, Tensor>, String> {
    match t.dtype {
        DType::BF16 => Ok(std::borrow::Cow::Borrowed(t)),
        DType::F32 => cast_f32_to_bf16(t).map(std::borrow::Cow::Owned),
        // Deliberately not a conversion. f16 -> bf16 loses three mantissa bits
        // *and* changes the exponent range, so a silent one would degrade the
        // caller's operands to buy a code path they did not ask for. An f16
        // operand belongs on the f16 GEMM.
        DType::F16 => Err("bf16 GEMM was asked for f16 operands; convert explicitly, or use \
             the f16 kernels, which accumulate in f32 just as bf16 does"
            .into()),
    }
}

/// `t` as an IEEE f16 operand: borrowed when already f16, a fresh rounded copy
/// when f32, and refused when bf16 (mirroring [`ensure_bf16`]).
fn ensure_f16(t: &Tensor) -> Result<std::borrow::Cow<'_, Tensor>, String> {
    match t.dtype {
        DType::F16 => Ok(std::borrow::Cow::Borrowed(t)),
        DType::F32 => cast_f32_to_f16(t).map(std::borrow::Cow::Owned),
        DType::BF16 => Err("f16 GEMM was asked for bf16 operands; convert explicitly, or use \
             the bf16 kernels, which accumulate in f32 just as f16 does"
            .into()),
    }
}

fn use_bf16_gemm(rt: &GpuRuntime, backend: GemmBackend) -> bool {
    rt.precision() == PrecisionMode::Bf16 && backend == GemmBackend::TensorOps && rt.has_tensorops()
}

impl GpuRuntime {
    /// Whether the f32 GEMMs of the TensorOps backend run relaxed (tf32-class)
    /// right now. The one question every "needs exact f32" refusal asks:
    /// [`GpuRuntime::relaxed_precision`] alone is ignored under
    /// `PrecisionMode::Bf16` and on a device without TensorOps, where the
    /// GEMMs stay exact, so refusing on the flag over-refuses.
    pub(crate) fn f32_gemm_runs_relaxed(&self) -> bool {
        use_relaxed_f32(self, GemmBackend::TensorOps)
    }
}

/// Whether an f32 [`gemm`] on `backend` runs the relaxed (tf32-class) kernel
/// right now: the one predicate for "the exact-f32 forward is not exact".
/// A session that must stay exact re-checks it on every entry, since the
/// runtime's relaxed switch can be thrown after the session began.
pub(crate) fn use_relaxed_f32(rt: &GpuRuntime, backend: GemmBackend) -> bool {
    rt.relaxed_precision()
        && rt.precision() == PrecisionMode::F32
        && backend == GemmBackend::TensorOps
        && rt.has_tensorops()
}

/// `C[M,N] = A[M,K] @ B[K,N]`. Overwrites C.
///
/// - f32×f32→f32 always supported (exact or relaxed via runtime flag)
/// - bf16×bf16→f32 accum (C must be f32) via TensorOps when available
///
/// The cooperative paths (bf16, f16, relaxed f32) run 64×64 tiles when N ≤
/// 512, and for bf16 also when M does not fill a 128-row tile or C has fewer
/// than 64 tiles of 128×64; 128×64 otherwise (`coop_narrow`). Both
/// geometries are the same cooperative helper and give the same bits.
pub fn gemm(a: &Tensor, b: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    gemm_dispatch(a, b, c, backend, None, Route::Default, None)
}

/// [`gemm`] with the call opting in to the parallel small-M split-K: an
/// exact-f32 NN whose C is a few tiles (N up to 512, K of 512 or more, under
/// 64 tiles of 32×32, `nn_small_par_k_tile`) runs every K-partition in one
/// dispatch into a scratch and `reduce_partitions_f32` adds the slices in
/// partition order, 2-3× faster than the single dispatch at 16 rows.
///
/// The opt-in is the call's, never a setting of the runtime or the process:
/// [`gemm`] and every other entry keep the route they had, so a caller that
/// pins bits (the vision and audio towers, Qwen3.5, external consumers) is
/// untouched. The sum is rounded in another order than the single dispatch,
/// so a row's bits at these shapes depend on M across the gate (M up to 96
/// and M of 97 or more at N 512), within the f32 dot-product bound every
/// exact-f32 GEMM meets; the result is deterministic. Operands other than
/// exact f32 (bf16, f16, relaxed f32) and the simdgroup backend take the
/// route [`gemm`] gives them.
///
/// `scratch` is where the K-partitions' slices go. Each of the
/// `P = ceil(K / k_tile)` slices starts on a multiple of 4 f32, so the lane
/// needs `P * ceil(M * N / 4) * 4` f32 (the padded length, which exceeds
/// `P * M * N` when M * N is not a multiple of 4). `None` takes a pool
/// allocation of that length per call (not recycled until the next commit, so
/// a forward of many such GEMMs holds them all); `Some` is a caller's f32
/// tensor that is idle at this point, of which the lane overwrites the first
/// padded-length elements (nothing in it is read first) and which must not be
/// bound by the dispatches around it as anything the lane would race with. A
/// scratch shorter than the padded length takes the single dispatch instead;
/// one of another dtype or runtime is an error.
pub fn gemm_small_m(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    backend: GemmBackend,
    scratch: Option<&Tensor>,
) -> Result<(), String> {
    gemm_dispatch(a, b, c, backend, None, Route::SmallM, scratch)
}

/// What a call asks of the exact-f32 NN's routing, beyond the shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    /// The route every caller had before the small-M split-K.
    Default,
    /// The call opted in to the small-M split-K ([`gemm_small_m`]).
    SmallM,
}

/// [`gemm`] on an explicit cooperative tile.
///
/// [`gemm`] picks the tile. This forces one so a numeric check or a paired
/// timing can run both geometries on the same buffers. Exact f32 and the
/// simdgroup backend have no cooperative tile and are refused. The call
/// validates with the same checks as [`gemm`] before a kernel is chosen.
pub fn gemm_tiled(a: &Tensor, b: &Tensor, c: &Tensor, backend: GemmBackend, tile: EpiTile) -> Result<(), String> {
    gemm_dispatch(a, b, c, backend, Some(tile), Route::Default, None)
}

fn gemm_dispatch(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    backend: GemmBackend,
    tile: Option<EpiTile>,
    route: Route,
    scratch: Option<&Tensor>,
) -> Result<(), String> {
    let (m, n, k) = validate_gemm(
        a,
        b,
        c,
        Layout::NN,
        true,
        if tile.is_some() { "gemm_tiled" } else { "gemm" },
    )?;

    let use_bf16 = a.dtype == DType::BF16 && b.dtype == DType::BF16;
    let use_f16 = a.dtype == DType::F16 && b.dtype == DType::F16;
    let narrow_dtype = use_bf16 || use_f16;
    if a.dtype != b.dtype || (narrow_dtype && backend != GemmBackend::TensorOps) {
        return Err("GEMM requires matching operand dtypes; bf16 and f16 require TensorOps".into());
    }

    let rt = a.runtime();
    let elem = if use_bf16 {
        CoopElem::Bf16
    } else if use_f16 {
        CoopElem::F16
    } else {
        CoopElem::RelaxedF32
    };
    let coop = narrow_dtype || use_relaxed_f32(rt, backend);
    if tile.is_some() && !(backend == GemmBackend::TensorOps && coop) {
        return Err(
            "GEMM tile override needs the cooperative-destination path: bf16 or f16 operands, \
             or f32 with relaxed precision, on the TensorOps backend"
                .into(),
        );
    }
    match backend {
        // Cooperative-destination NN kernels (bf16, f16 and relaxed f32):
        // register accumulator, C written exactly once — no zero pre-pass.
        GemmBackend::TensorOps if coop => {
            let (kernel, geom) = match tile {
                Some(forced) => nn_coop_kernel_for(elem, forced),
                None => nn_coop_kernel(m, n, k, elem),
            };
            let pipeline = rt.pipeline(kernel)?;
            dispatch_tensorops_nn_coop(rt, &pipeline, a, b, c, m, n, k, geom)?;
        }
        GemmBackend::TensorOps => match nn_f32_route(m, n, k, route) {
            NnF32Route::SequentialSplit(k_tile) => gemm_nn_splitk_f32(a, b, c, (m, n, k), k_tile)?,
            // A caller's f32 scratch shorter than `par_shape`'s padded length
            // keeps the single dispatch; the binder refuses exactly that
            // length, so the two cannot disagree. A dtype or runtime mismatch
            // is the binder's error to report, and so is a `par_shape` error
            // (unreachable here: the route is only chosen when it is Ok).
            NnF32Route::SmallPar(k_tile)
                if scratch.is_none_or(|s| {
                    let too_short = par_shape("gemm", (m, n, k), k_tile, SplitKPar::NnF32.kernel().1)
                        .is_ok_and(|p| s.numel() < p.scratch_len);
                    s.dtype != DType::F32 || !too_short
                }) =>
            {
                splitk_par_in(a, b, c, (m, n, k), k_tile, SplitKPar::NnF32, false, "gemm", scratch)?
            }
            NnF32Route::Single | NnF32Route::SmallPar(_) => {
                let pipeline = rt.pipeline(backend.kernel_name_f32())?;
                dispatch_tensorops_nn(rt, &pipeline, a, b, c, m, n, k, TILE_F32)?;
            }
        },
        GemmBackend::Simdgroup => dispatch_simdgroup(rt, a, b, c, m, n, k)?,
    }

    Ok(())
}

/// Encode one simdgroup-backend f32 NN GEMM. Validation, alignment included,
/// is the caller's.
fn dispatch_simdgroup(
    rt: &GpuRuntime,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    let kernel = if !m.is_multiple_of(16) || !n.is_multiple_of(16) || !k.is_multiple_of(8) {
        "matmul_simdgroup_edges_f32"
    } else {
        GemmBackend::Simdgroup.kernel_name_f32()
    };
    let pipeline = rt.pipeline(kernel)?;
    // Both simdgroup kernels overwrite every logical output element.
    // No pre-zero dispatch or barrier is needed (including offset views).
    let (tg_w, tg_h, tpt) = threadgroup_geometry_simdgroup(&pipeline, m, n);
    rt.with_binder(|bnd| {
        bnd.set_pipeline(&pipeline);
        bnd.bind_tensor(a, 0);
        bnd.bind_tensor(b, 1);
        bnd.bind_tensor(c, 2);
        bnd.bind_u32(m as u32, 3);
        bnd.bind_u32(n as u32, 4);
        bnd.bind_u32(k as u32, 5);
        bnd.dispatch(mtl_size(tg_w, tg_h, 1), mtl_size(tpt, 1, 1));
        Ok(())
    })
}

/// Element strides between consecutive batch elements.
///
/// A **zero** stride is the point of having three of these rather than one: it
/// broadcasts that operand across the batch. Batched activations against a
/// single shared weight matrix — the common shape — is `stride_b: 0`, which
/// needs no copies of B at all.
#[derive(Clone, Copy, Debug)]
pub struct BatchStrides {
    /// Elements between consecutive A matrices. Usually `m * k`.
    pub a: usize,
    /// Elements between consecutive B matrices. `0` broadcasts one B.
    pub b: usize,
    /// Elements between consecutive C matrices. Usually `m * n`.
    pub c: usize,
}

impl BatchStrides {
    /// Contiguous batches of all three operands.
    pub fn contiguous(m: usize, n: usize, k: usize) -> Self {
        Self {
            a: m.saturating_mul(k),
            b: k.saturating_mul(n),
            c: m.saturating_mul(n),
        }
    }

    /// Contiguous A and C against one shared B.
    pub fn shared_b(m: usize, n: usize, k: usize) -> Self {
        Self {
            a: m.saturating_mul(k),
            b: 0,
            c: m.saturating_mul(n),
        }
    }
}

/// A batched GEMM's shape: the dimensions of one matrix, how many there are,
/// and how to step between them.
///
/// The per-matrix dimensions are given explicitly rather than read off the
/// tensors' shapes. A rank-2 shape cannot express a batch — `[batch * m, k]`
/// and `[m, k]` are the same tensor to a shape check — and a zero stride makes
/// it worse, since a broadcast B is genuinely `[k, n]` while A is not. Stating
/// the dimensions removes the guess.
#[derive(Clone, Copy, Debug)]
pub struct BatchedGemm {
    /// Rows of one A, and of one C.
    pub m: usize,
    /// Columns of one B, and of one C.
    pub n: usize,
    /// The contracted dimension.
    pub k: usize,
    /// How many matrices.
    pub batch: usize,
    /// Element steps between consecutive matrices.
    pub strides: BatchStrides,
}

/// `C[i] = A[i] @ B[i]` for `spec.batch` matrices, in one dispatch.
///
/// The batch is the grid's second dimension, so batching costs a pointer offset
/// per threadgroup and nothing else — the tile geometry (the one [`gemm`]
/// picks for one `m × n` matrix), the register accumulator and the walk are
/// the single-matrix path's, and each element is bit-identical to the
/// [`gemm`] that would have produced it.
///
/// Measured batched (bench/results/gemm_coop_tiles_m5pro.txt), the 64×64
/// tile that rule picks was 1.03-1.25x faster for bf16 and f16 at every
/// shape, and for relaxed f32 at small grids (1.10-1.70x) but 0.90-0.93x at
/// 1024×256 ×4 and 2048×128 ×8. Batched keeps the single-matrix rule anyway,
/// so a batched call and its per-matrix calls run the same kernel; whether
/// relaxed f32 should leave 64×64 on large grids is a question for the
/// single-matrix rule, which was not measured there.
///
/// Requires the cooperative-destination path (bf16, f16, or f32 with relaxed
/// precision on TensorOps), for the same reason [`gemm_epilogue`] does.
///
/// `a`, `b` and `c` point at the *first* matrix; [`BatchStrides`] reaches the
/// rest. Every operand's last element is bounds checked against its buffer,
/// because an over-long batch reads past the end of device memory rather than
/// failing.
///
/// Every batch's view must start on a 16-byte boundary, as every GEMM operand
/// view must: each base, and each nonzero stride times the element size.
pub fn gemm_batched(a: &Tensor, b: &Tensor, c: &Tensor, backend: GemmBackend, spec: BatchedGemm) -> Result<(), String> {
    let BatchedGemm {
        m,
        n,
        k,
        batch,
        strides,
    } = spec;
    if batch == 0 {
        return Ok(());
    }
    if m == 0 || n == 0 || k == 0 {
        return Err("batched GEMM requires nonzero m, n and k".into());
    }
    for (name, value) in [("m", m), ("n", n), ("k", k), ("batch", batch)] {
        if value > i32::MAX as usize {
            return Err(format!("batched GEMM {name} exceeds signed 32-bit kernel indexing"));
        }
    }
    let matrix_a = m
        .checked_mul(k)
        .ok_or_else(|| "batched GEMM: A matrix extent overflows usize".to_string())?;
    let matrix_b = k
        .checked_mul(n)
        .ok_or_else(|| "batched GEMM: B matrix extent overflows usize".to_string())?;
    let matrix_c = m
        .checked_mul(n)
        .ok_or_else(|| "batched GEMM: C matrix extent overflows usize".to_string())?;
    for (t, operand) in [(a, "A"), (b, "B"), (c, "C")] {
        t.validate()?;
        require_i32_extent(t.numel(), "batched GEMM")?;
        require_view_alignment(t, "gemm_batched", operand)?;
    }
    if !std::sync::Arc::ptr_eq(a.runtime(), b.runtime()) || !std::sync::Arc::ptr_eq(a.runtime(), c.runtime()) {
        return Err("batched GEMM tensors must belong to the same runtime".into());
    }
    if a.overlaps(c) || b.overlaps(c) {
        return Err("batched GEMM output must not overlap either input".into());
    }
    if c.dtype != DType::F32 {
        return Err("batched GEMM writes f32 output".into());
    }
    if a.dtype != b.dtype {
        return Err("GEMM requires matching operand dtypes".into());
    }
    let rt = a.runtime();
    let use_bf16 = a.dtype == DType::BF16 && b.dtype == DType::BF16;
    let use_f16 = a.dtype == DType::F16 && b.dtype == DType::F16;
    if backend != GemmBackend::TensorOps || !(use_bf16 || use_f16 || use_relaxed_f32(rt, backend)) {
        return Err(
            "batched GEMM needs the cooperative-destination path: bf16 or f16 operands, \
             or f32 with relaxed precision, on the TensorOps backend"
                .into(),
        );
    }

    if batch > 1 && strides.c < matrix_c {
        return Err(format!(
            "batched GEMM output batches overlap: C stride {} is smaller than one matrix ({matrix_c} elements)",
            strides.c
        ));
    }

    // The last batch element must fit. Without this the kernel walks off the
    // end of whichever operand was sized for a smaller batch and reads whatever
    // happens to be resident.
    for (t, first, stride, what) in [
        (a, matrix_a, strides.a, "A"),
        (b, matrix_b, strides.b, "B"),
        (c, matrix_c, strides.c, "C"),
    ] {
        let need = stride
            .checked_mul(batch - 1)
            .and_then(|off| off.checked_add(first))
            .ok_or_else(|| format!("batched GEMM: {what} extent overflows usize"))?;
        if t.numel() < need {
            return Err(format!(
                "batched GEMM: {what} holds {} elements but batch {batch} at stride \
                 {stride} reaches {need}",
                t.numel()
            ));
        }
        if stride > u32::MAX as usize {
            return Err(format!("batched GEMM: {what} stride exceeds uint indexing"));
        }
        // The kernel starts batch `i` at `base + i * stride`, so the alignment
        // rule binds every batch, not only the first. The base is aligned
        // above; an aligned stride in bytes keeps every later start aligned.
        let stride_bytes = stride * t.dtype.size_of();
        if batch > 1 && stride_bytes % GEMM_VIEW_ALIGN != 0 {
            return Err(format!(
                "gemm_batched: operand {what} stride {stride} elements ({stride_bytes} bytes) puts batch 1 at \
                 byte_offset {}, not {GEMM_VIEW_ALIGN}-byte aligned (every batch's operand view must start on a \
                 {GEMM_VIEW_ALIGN}-byte boundary)",
                t.byte_offset + stride_bytes
            ));
        }
    }

    if batch == 1 {
        // Nothing to batch; the single-matrix kernel is already the best
        // implementation and keeps the documented bit-identity trivially true.
        let elem = coop_elem(use_bf16, use_f16);
        let (kernel, tile) = nn_coop_kernel(m, n, k, elem);
        let pipeline = rt.pipeline(kernel)?;
        return dispatch_tensorops_nn_coop(rt, &pipeline, a, b, c, m, n, k, tile);
    }

    let elem = coop_elem(use_bf16, use_f16);
    let (kernel, tile) = match (elem, coop_narrow(m, n, elem)) {
        (CoopElem::Bf16, false) => ("matmul2d_tensorops_bf16_f32_batched", TILE_COOP_DEFAULT),
        (CoopElem::F16, false) => ("matmul2d_tensorops_f16_f32_batched", TILE_COOP_DEFAULT),
        (CoopElem::RelaxedF32, false) => ("matmul2d_tensorops_f32_relaxed_batched", TILE_COOP_DEFAULT),
        (CoopElem::Bf16, true) => ("matmul2d_tensorops_bf16_f32_batched_64x64_sg4", TILE_COOP_NARROW),
        (CoopElem::F16, true) => ("matmul2d_tensorops_f16_f32_batched_64x64_sg4", TILE_COOP_NARROW),
        (CoopElem::RelaxedF32, true) => ("matmul2d_tensorops_f32_relaxed_batched_64x64_sg4", TILE_COOP_NARROW),
    };
    let pipeline = rt.pipeline(kernel)?;
    dispatch_tensorops_batched(rt, &pipeline, a, b, c, spec, tile)
}

/// Encode one batched cooperative GEMM. Validation, alignment included, is
/// the caller's.
fn dispatch_tensorops_batched(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    spec: BatchedGemm,
    tile: TileGeom,
) -> Result<(), String> {
    let BatchedGemm {
        m,
        n,
        k,
        batch,
        strides,
    } = spec;
    let tiles_n = n.div_ceil(tile.sn);
    let tiles_m = m.div_ceil(tile.sm);
    let tg = morton_tg_count(tiles_n, tiles_m);
    let tpt = threads_per_tg(pipeline, tile);
    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        bnd.bind_tensor(a, 0);
        bnd.bind_tensor(b, 1);
        bnd.bind_tensor(c, 2);
        bnd.bind_u32(m as u32, 3);
        bnd.bind_u32(n as u32, 4);
        bnd.bind_u32(k as u32, 5);
        bnd.bind_u32(tiles_n as u32, 6);
        bnd.bind_u32(tiles_m as u32, 7);
        bnd.bind_u32(strides.a as u32, 8);
        bnd.bind_u32(strides.b as u32, 9);
        bnd.bind_u32(strides.c as u32, 10);
        bnd.dispatch(mtl_size(tg, batch, 1), mtl_size(tpt, 1, 1));
        Ok(())
    })
}

fn coop_elem(use_bf16: bool, use_f16: bool) -> CoopElem {
    if use_bf16 {
        CoopElem::Bf16
    } else if use_f16 {
        CoopElem::F16
    } else {
        CoopElem::RelaxedF32
    }
}

/// Activation fused into a GEMM epilogue.
///
/// The discriminants are ABI: they cross to `GemmActivation` in
/// `matmul_tensorops.metal` as a `uint`, so reordering them changes what every
/// caller computes without changing any Rust that reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum Activation {
    /// No activation; the epilogue is scale, accumulate and bias only.
    #[default]
    None = 0,
    /// `max(x, 0)`.
    Relu = 1,
    /// `gelu_pytorch_tanh`, computed by `kernels/act.h` — the same function
    /// `nn::mlp_gelu_tanh` calls, not a second derivation. At `-O2` MSL lowers
    /// plain `tanh` to `air.fast_tanh`, which NaNs past roughly |10|.
    GeluTanh = 2,
    /// `x * sigmoid(x)`, computed by `kernels/act.h` — the same function
    /// `nn::mlp_silu` calls, in the form that never forms `e^|x|`, so it stays
    /// finite under fast math where `exp(-x)` would overflow.
    Silu = 3,
}

/// What a fused GEMM epilogue applies to the accumulator before it is stored.
///
/// `C = activation(alpha * (A @ B) + beta * C_prev + bias)`
///
/// # Why fuse
///
/// Every term here is otherwise a separate dispatch that reads all of `C` and
/// writes all of `C`. A bias-plus-GELU costs two extra full round-trips through
/// device memory, which on a bandwidth-bound machine is most of what the GEMM
/// saved. Applied here the accumulator is still in registers, so `C` is written
/// exactly once — and read at most once, only when `beta != 0`.
///
/// `bias` is per-column, length `N`, broadcast across every row. It is read
/// through a row-stride-0 tensor view, so the same cooperative `load` path that
/// fetches `C_prev` fetches the bias with no separate indexing.
#[derive(Clone, Copy, Debug)]
pub struct Epilogue<'a> {
    /// Scale on the product. `1.0` is the identity.
    pub alpha: f32,
    /// Scale on `C`'s prior contents. `0.0` skips reading `C` entirely, which
    /// is a bandwidth saving and not merely an arithmetic one.
    pub beta: f32,
    /// Per-column bias of length `N`, or `None`.
    pub bias: Option<&'a Tensor>,
    /// Activation applied last, after scale, accumulate and bias.
    pub activation: Activation,
}

impl Default for Epilogue<'_> {
    /// The identity epilogue: `C = A @ B`.
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 0.0,
            bias: None,
            activation: Activation::None,
        }
    }
}

impl Epilogue<'_> {
    /// Whether this epilogue would change the result at all.
    ///
    /// A caller passing the identity is dispatched to the plain kernel rather
    /// than paying for an epilogue that computes `C = 1.0 * C + 0.0`.
    pub fn is_identity(&self) -> bool {
        self.alpha == 1.0 && self.beta == 0.0 && self.bias.is_none() && self.activation == Activation::None
    }
}

/// `C = activation(alpha * (A @ B) + beta * C + bias)`, in one dispatch.
///
/// The fused form of a GEMM followed by a scale, an accumulate, a bias add and
/// an activation. See [`Epilogue`] for why that matters.
///
/// Runs on the TensorOps backend, on a cooperative destination that holds the
/// accumulator in registers: bf16 or f16 operands, f32 with
/// [`GpuRuntime::set_relaxed_precision`] on (tf32-class products), or f32 with
/// it off, which takes the exact-f32 epilogue kernels
/// (`matmul2d_tensorops_f32_exact_epi*`). Those keep exact f32 products and
/// round every epilogue step on its own (no fma contraction across scale,
/// accumulate and bias), so the result is bit-identical to [`gemm`] followed
/// by separate scale, accumulate, bias and activation passes, for the shapes
/// [`gemm`] runs as one dispatch (its K-split routes sum in another order).
/// The simdgroup backend has no register accumulator and is refused.
///
/// An identity epilogue dispatches to the plain [`gemm`].
///
/// The tile is the one the plain [`gemm`] picks for the same shape and
/// operands: fused, the epilogue measured 1.11-2.01x faster on 64×64 where
/// that rule picks it (bench/results/gemm_coop_tiles_m5pro.txt).
pub fn gemm_epilogue(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    backend: GemmBackend,
    epi: Epilogue<'_>,
) -> Result<(), String> {
    run_gemm_epilogue(a, b, c, backend, epi, None)
}

/// Cooperative epilogue geometry.
///
/// [`gemm_epilogue`] picks the tile the plain [`gemm`] would for the same
/// shape and operands. [`gemm_epilogue_tiled`] forces a geometry so a numeric
/// check or a paired timing can run both on the same shape. Both geometries
/// give the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpiTile {
    /// 128×64 simdgroup-4.
    Wide,
    /// 64×64 simdgroup-4.
    Narrow,
}

/// [`gemm_epilogue`] on an explicit tile.
///
/// An identity epilogue is refused. That path is the plain GEMM, which selects
/// its own tile from N and would ignore `tile`.
pub fn gemm_epilogue_tiled(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    backend: GemmBackend,
    epi: Epilogue<'_>,
    tile: EpiTile,
) -> Result<(), String> {
    run_gemm_epilogue(a, b, c, backend, epi, Some(tile))
}

fn run_gemm_epilogue(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    backend: GemmBackend,
    epi: Epilogue<'_>,
    tile: Option<EpiTile>,
) -> Result<(), String> {
    if epi.is_identity() {
        if tile.is_some() {
            return Err("GEMM epilogue: an explicit tile needs a non-identity epilogue; \
                 the identity path is the plain GEMM, which picks its own tile"
                .into());
        }
        // Validated here too, so a refusal names this entry, not `gemm`.
        validate_gemm(a, b, c, Layout::NN, true, "gemm_epilogue")?;
        return gemm(a, b, c, backend);
    }
    let entry = if tile.is_some() {
        "gemm_epilogue_tiled"
    } else {
        "gemm_epilogue"
    };
    let (m, n, k) = validate_gemm(a, b, c, Layout::NN, true, entry)?;
    if !epi.alpha.is_finite() || !epi.beta.is_finite() {
        return Err(format!(
            "GEMM epilogue: alpha and beta must be finite, got alpha={} beta={}",
            epi.alpha, epi.beta
        ));
    }

    let use_bf16 = a.dtype == DType::BF16 && b.dtype == DType::BF16;
    let use_f16 = a.dtype == DType::F16 && b.dtype == DType::F16;
    if a.dtype != b.dtype {
        return Err("GEMM requires matching operand dtypes".into());
    }
    let rt = a.runtime();
    // Exact f32 has its own epilogue kernels (exact products, same register
    // accumulator); only the simdgroup backend, which has none, is refused.
    let exact_f32 = !(use_bf16 || use_f16 || use_relaxed_f32(rt, backend));
    if backend != GemmBackend::TensorOps {
        return Err(
            "GEMM epilogue needs the cooperative-destination path on the TensorOps backend: the \
             simdgroup kernels write C straight from the matmul with no register accumulator to \
             fuse into"
                .into(),
        );
    }

    if let Some(bias) = epi.bias {
        bias.validate()?;
        if bias.dtype != DType::F32 {
            return Err("GEMM epilogue: bias must be f32".into());
        }
        if !std::sync::Arc::ptr_eq(rt, bias.runtime()) {
            return Err("GEMM epilogue: bias belongs to a different runtime".into());
        }
        if bias.numel() < n {
            return Err(format!(
                "GEMM epilogue: bias is per-column and must hold at least N = {n} elements, got {}",
                bias.numel()
            ));
        }
        // Bias is loaded while C is stored. Separate tile rows are separate
        // threadgroups, so a bias that aliases C races. M = 127 on the 64-row
        // tile is two rows; the 128-row tile is one.
        if bias.overlaps(c) {
            return Err("GEMM epilogue: bias must not overlap the output".into());
        }
    }

    let elem = if use_bf16 {
        CoopElem::Bf16
    } else if use_f16 {
        CoopElem::F16
    } else {
        CoopElem::RelaxedF32
    };
    let chosen = tile.unwrap_or_else(|| epi_tile_auto(m, n, elem));
    let (kernel, tile) = if exact_f32 {
        epi_exact_f32_kernel(chosen)
    } else {
        epi_kernel(elem, chosen)?
    };
    let pipeline = rt.pipeline(kernel)?;
    dispatch_tensorops_epi(rt, &pipeline, a, b, c, m, n, k, tile, epi)
}

/// Encode one cooperative epilogue GEMM. Validation, alignment included, is
/// the caller's.
fn dispatch_tensorops_epi(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    tile: TileGeom,
    epi: Epilogue<'_>,
) -> Result<(), String> {
    let tiles_n = n.div_ceil(tile.sn);
    let tiles_m = m.div_ceil(tile.sm);
    let tg = morton_tg_count(tiles_n, tiles_m);
    let tpt = threads_per_tg(pipeline, tile);
    let (alpha, beta, act) = (epi.alpha, epi.beta, epi.activation as u32);
    let has_bias = u32::from(epi.bias.is_some());
    // Buffer 8 is read unconditionally by the kernel binding, so it must be
    // bound even when unused: Metal faults on a declared-but-unbound buffer.
    // `has_bias` is what decides whether it is dereferenced.
    let bias_buf = epi.bias.unwrap_or(c);
    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        bnd.bind_tensor(a, 0);
        bnd.bind_tensor(b, 1);
        bnd.bind_tensor(c, 2);
        bnd.bind_u32(m as u32, 3);
        bnd.bind_u32(n as u32, 4);
        bnd.bind_u32(k as u32, 5);
        bnd.bind_u32(tiles_n as u32, 6);
        bnd.bind_u32(tiles_m as u32, 7);
        bnd.bind_tensor(bias_buf, 8);
        bnd.bind_f32(alpha, 9);
        bnd.bind_f32(beta, 10);
        bnd.bind_u32(act, 11);
        bnd.bind_u32(has_bias, 12);
        bnd.dispatch(mtl_size(tg, 1, 1), mtl_size(tpt, 1, 1));
        Ok(())
    })
}

/// Cooperative-destination NN tile geometries (must match the NN_COOP_KERNEL
/// instantiations in matmul_tensorops.metal).
pub(crate) const TILE_COOP_DEFAULT: TileGeom = TileGeom {
    sm: 128,
    sn: 64,
    simdgroups: 4,
};
const TILE_COOP_NARROW: TileGeom = TileGeom {
    sm: 64,
    sn: 64,
    simdgroups: 4,
};

/// Operand element type for the cooperative-destination NN kernels.
///
/// A three-way choice rather than the boolean this used to be: f16 and bf16
/// are both two bytes and both accumulate in f32, but their bit layouts differ,
/// so picking the wrong kernel is silently wrong rather than merely slower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoopElem {
    RelaxedF32,
    Bf16,
    F16,
}

/// The epilogue's tile: the plain path's ([`coop_narrow`]), so a fused GEMM
/// runs the geometry its unfused form would.
fn epi_tile_auto(m: usize, n: usize, elem: CoopElem) -> EpiTile {
    if coop_narrow(m, n, elem) {
        EpiTile::Narrow
    } else {
        EpiTile::Wide
    }
}

fn epi_kernel(elem: CoopElem, tile: EpiTile) -> Result<(&'static str, TileGeom), String> {
    Ok(match (elem, tile) {
        (CoopElem::Bf16, EpiTile::Narrow) => ("matmul2d_tensorops_bf16_f32_epi_64x64_sg4", TILE_COOP_NARROW),
        (CoopElem::Bf16, EpiTile::Wide) => ("matmul2d_tensorops_bf16_f32_epi", TILE_COOP_DEFAULT),
        (CoopElem::F16, EpiTile::Narrow) => ("matmul2d_tensorops_f16_f32_epi_64x64_sg4", TILE_COOP_NARROW),
        (CoopElem::F16, EpiTile::Wide) => ("matmul2d_tensorops_f16_f32_epi", TILE_COOP_DEFAULT),
        (CoopElem::RelaxedF32, EpiTile::Narrow) => ("matmul2d_tensorops_f32_relaxed_epi_64x64_sg4", TILE_COOP_NARROW),
        (CoopElem::RelaxedF32, EpiTile::Wide) => ("matmul2d_tensorops_f32_relaxed_epi", TILE_COOP_DEFAULT),
    })
}

/// The exact-f32 epilogue's kernel: exact products (the plain f32 kernels'
/// descriptor, not the relaxed one) with the cooperative epilogue. The tile
/// is [`epi_tile_auto`]'s rule for f32, N <= 512 narrow.
fn epi_exact_f32_kernel(tile: EpiTile) -> (&'static str, TileGeom) {
    match tile {
        EpiTile::Narrow => ("matmul2d_tensorops_f32_exact_epi_64x64_sg4", TILE_COOP_NARROW),
        EpiTile::Wide => ("matmul2d_tensorops_f32_exact_epi", TILE_COOP_DEFAULT),
    }
}

/// Whether the cooperative exact-f32 kernels take 64×64 rather than 128×64.
/// Matches [`coop_narrow`] for f32 (`N <= 512`), which [`epi_exact_f32_kernel`]
/// also uses.
fn exact_f32_coop_narrow(n: usize) -> bool {
    n <= 512
}

/// Exact-f32 cooperative kernel (`RELAXED=false`, 4 simdgroups) for NN, TN or NT.
fn exact_f32_coop_kernel(layout: Layout, narrow: bool) -> (&'static str, TileGeom) {
    match (layout, narrow) {
        (Layout::NN, true) => ("matmul2d_tensorops_f32_exact_64x64_sg4", TILE_COOP_NARROW),
        (Layout::NN, false) => ("matmul2d_tensorops_f32_exact", TILE_COOP_DEFAULT),
        (Layout::TN, true) => ("matmul2d_tensorops_tn_f32_exact_64x64_sg4", TILE_COOP_NARROW),
        (Layout::TN, false) => ("matmul2d_tensorops_tn_f32_exact", TILE_COOP_DEFAULT),
        (Layout::NT, true) => ("matmul2d_tensorops_nt_f32_exact_64x64_sg4", TILE_COOP_NARROW),
        (Layout::NT, false) => ("matmul2d_tensorops_nt_f32_exact", TILE_COOP_DEFAULT),
    }
}

/// Exact-f32 cooperative NT bias kernel (`RELAXED=false`, `STRICT=true`, 4
/// simdgroups). Uses the same tile rule as [`exact_f32_coop_kernel`] for NT so
/// fused bias matches `ExactF32.nt` + separate bias add bit-for-bit at every shape.
fn exact_f32_nt_bias_kernel(narrow: bool) -> (&'static str, TileGeom) {
    if narrow {
        ("matmul2d_tensorops_nt_f32_exact_bias_64x64_sg4", TILE_COOP_NARROW)
    } else {
        ("matmul2d_tensorops_nt_f32_exact_bias", TILE_COOP_DEFAULT)
    }
}

/// Fewer 128×64 tiles than this leave the M5 Pro's GPU underfilled, and the
/// 64×64 tile, four times as many threadgroups, wins (bf16, below).
const COOP_GRID_FILL_TILES: usize = 64;

/// Whether the cooperative NN kernels take 64×64 rather than 128×64: the one
/// rule the plain, epilogue and batched paths share.
///
/// - N ≤ 512, every element type: the 2026-08-30 M5 Pro tile tunes.
/// - bf16 with M < 128, whose rows do not fill a 128-row tile: paired timing
///   at the GDN in-projection (K=2048, N=8224) had non-overlapping ranges,
///   64×64 faster at M=61 and 128×64 faster at M=200.
/// - bf16 whose C has fewer than [`COOP_GRID_FILL_TILES`] tiles of 128×64:
///   `bench_gemm_routes` (bench/results/bf16_smallm_coop_reconciled_m5pro.txt)
///   measured 64×64 1.16-1.56x faster in every such case at M = 128-512, and
///   tied or slower (0.84-1.03x) from 64 tiles up, counting only shapes whose
///   baseline held within 10% across rounds. f16 and relaxed f32 were
///   not measured on the plain path and keep the N rule.
fn coop_narrow(m: usize, n: usize, elem: CoopElem) -> bool {
    if n <= 512 {
        return true;
    }
    elem == CoopElem::Bf16
        && (m < TILE_COOP_DEFAULT.sm
            || m.div_ceil(TILE_COOP_DEFAULT.sm) * n.div_ceil(TILE_COOP_DEFAULT.sn) < COOP_GRID_FILL_TILES)
}

/// Shape → coop NN kernel, by [`coop_narrow`]. K does not enter.
fn nn_coop_kernel(m: usize, n: usize, _k: usize, elem: CoopElem) -> (&'static str, TileGeom) {
    coop_kernel(elem, coop_narrow(m, n, elem))
}

fn nn_coop_kernel_for(elem: CoopElem, tile: EpiTile) -> (&'static str, TileGeom) {
    coop_kernel(elem, tile == EpiTile::Narrow)
}

fn coop_kernel(elem: CoopElem, narrow: bool) -> (&'static str, TileGeom) {
    if narrow {
        (
            match elem {
                CoopElem::Bf16 => "matmul2d_tensorops_bf16_f32_64x64_sg4",
                CoopElem::F16 => "matmul2d_tensorops_f16_f32_64x64_sg4",
                CoopElem::RelaxedF32 => "matmul2d_tensorops_f32_relaxed_64x64_sg4",
            },
            TILE_COOP_NARROW,
        )
    } else {
        (
            match elem {
                CoopElem::Bf16 => "matmul2d_tensorops_bf16_f32",
                CoopElem::F16 => "matmul2d_tensorops_f16_f32",
                CoopElem::RelaxedF32 => "matmul2d_tensorops_f32_relaxed",
            },
            TILE_COOP_DEFAULT,
        )
    }
}

/// Single-dispatch NN matmul for the cooperative-destination kernels: the
/// kernel overwrites every in-bounds C element (register accumulator plus a
/// bounds-checked store), so there is no zero pre-pass to pack.
fn dispatch_tensorops_nn_coop(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    tile: TileGeom,
) -> Result<(), String> {
    let tiles_n = n.div_ceil(tile.sn);
    let tiles_m = m.div_ceil(tile.sm);
    let tg = morton_tg_count(tiles_n, tiles_m);
    let tpt = threads_per_tg(pipeline, tile);
    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        bnd.bind_tensor(a, 0);
        bnd.bind_tensor(b, 1);
        bnd.bind_tensor(c, 2);
        bnd.bind_u32(m as u32, 3);
        bnd.bind_u32(n as u32, 4);
        bnd.bind_u32(k as u32, 5);
        bnd.bind_u32(tiles_n as u32, 6);
        bnd.bind_u32(tiles_m as u32, 7);
        bnd.dispatch(mtl_size(tg, 1, 1), mtl_size(tpt, 1, 1));
        Ok(())
    })
}

/// One exact-f32 `mode::multiply` dispatch (NN). The kernel writes every
/// in-bounds element of C, edge tiles and short K included, so C needs no
/// zero pass first (`tests/gemm_exact_f32_overwrite.rs` fills C with NaN and
/// large sentinels and requires the zeroed run's bits).
fn dispatch_tensorops_nn(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    tile: TileGeom,
) -> Result<(), String> {
    dispatch_tensorops_accum(rt, pipeline, a, b, c, m, n, k, tile)
}

fn dispatch_tensorops_tn_nt(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    tile: TileGeom,
) -> Result<(), String> {
    // The same single dispatch as NN.
    dispatch_tensorops_nn(rt, pipeline, a, b, c, m, n, k, tile)
}

/// One binder, one dispatch of a TensorOps tile kernel over its tile grid. What
/// the kernel does with C is its own business: `mode::multiply_accumulate`
/// adds into the C it is given, `mode::multiply` overwrites it. Nothing here
/// touches C beforehand.
fn dispatch_tensorops_accum(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    tile: TileGeom,
) -> Result<(), String> {
    let tiles_n = n.div_ceil(tile.sn);
    let tiles_m = m.div_ceil(tile.sm);
    let tg = morton_tg_count(tiles_n, tiles_m);
    let tpt = threads_per_tg(pipeline, tile);

    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        bnd.bind_tensor(a, 0);
        bnd.bind_tensor(b, 1);
        bnd.bind_tensor(c, 2);
        bnd.bind_u32(m as u32, 3);
        bnd.bind_u32(n as u32, 4);
        bnd.bind_u32(k as u32, 5);
        bnd.bind_u32(tiles_n as u32, 6);
        bnd.bind_u32(tiles_m as u32, 7);
        bnd.dispatch(mtl_size(tg, 1, 1), mtl_size(tpt, 1, 1));
        Ok(())
    })
}

/// Convenience: f32 GEMM (parity path). Honors `relaxed_precision` when set.
pub fn gemm_f32(a: &Tensor, b: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    gemm(a, b, c, backend)
}

/// Training GEMM: under `PrecisionMode::Bf16` uses bf16 TensorOps (f32 accum into
/// `c`). Already-bf16 operands skip cast (persistent bf16 activations/weights).
/// Falls back to f32 GEMM when TensorOps is absent.
pub fn gemm_train(a: &Tensor, b: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    validate_gemm(a, b, c, Layout::NN, true, "gemm_train")?;
    if use_bf16_gemm(a.runtime(), backend) {
        return gemm_bf16(a, b, c);
    }
    gemm_f32(a, b, c, backend)
}

/// The operand precision of a caller that chooses per call rather than
/// through the runtime's [`PrecisionMode`]. All accumulate in f32 into an f32
/// C on the TensorOps backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmOperands {
    /// f32 operands, exact (not `relaxed_precision`) products.
    ExactF32,
    /// f32 operands, relaxed-precision (`RELAXED=true`) cooperative 4-simdgroup
    /// TensorOps kernels, selected per call without toggling global
    /// `GpuRuntime::set_relaxed_precision`.
    RelaxedF32,
    /// Operands rounded to bf16 ([`gemm_bf16`], [`gemm_tn_bf16`], [`gemm_nt_bf16`]).
    Bf16,
}

impl GemmOperands {
    fn exact(rt: &GpuRuntime, what: &str) -> Result<(), String> {
        if rt.f32_gemm_runs_relaxed() {
            return Err(format!(
                "{what}: exact-f32 operands asked for, but the runtime's relaxed precision is on"
            ));
        }
        Ok(())
    }

    /// `C = A @ B`.
    pub fn nn(self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), String> {
        match self {
            Self::ExactF32 => {
                const WHAT: &str = "GemmOperands::nn";
                let rt = a.runtime();
                Self::exact(rt, WHAT)?;
                // `gemm` takes bf16 and f16 too; the exact lane must not.
                let (m, n, k) = validate_gemm(a, b, c, Layout::NN, false, WHAT)?;
                if !rt.has_tensorops() {
                    return Err(format!("{WHAT}: TensorOps is unavailable on this device"));
                }
                if let Some(k_tile) = nn_splitk_k_tile(m, n, k) {
                    return gemm_nn_splitk_f32(a, b, c, (m, n, k), k_tile);
                }
                let (kernel, tile) = exact_f32_coop_kernel(Layout::NN, exact_f32_coop_narrow(n));
                let pipeline = rt.pipeline(kernel)?;
                dispatch_tensorops_nn_coop(rt, &pipeline, a, b, c, m, n, k, tile)
            }
            Self::RelaxedF32 => gemm_f32_relaxed(a, b, c),
            Self::Bf16 => gemm_bf16(a, b, c),
        }
    }

    /// `C = A^T @ B`, A stored `[K, M]`.
    pub fn tn(self, a_km: &Tensor, b_kn: &Tensor, c: &Tensor) -> Result<(), String> {
        match self {
            Self::ExactF32 => {
                const WHAT: &str = "GemmOperands::tn";
                let rt = a_km.runtime();
                Self::exact(rt, WHAT)?;
                let (m, n, k) = validate_gemm(a_km, b_kn, c, Layout::TN, false, WHAT)?;
                if !rt.has_tensorops() {
                    return Err(format!("{WHAT}: TensorOps is unavailable on this device"));
                }
                if let Some(k_tile) = tn_par_k_tile(m, n, k) {
                    return gemm_tn_splitk_par_f32(a_km, b_kn, c, k_tile);
                }
                let (kernel, tile) = exact_f32_coop_kernel(Layout::TN, exact_f32_coop_narrow(n));
                let pipeline = rt.pipeline(kernel)?;
                dispatch_tensorops_nn_coop(rt, &pipeline, a_km, b_kn, c, m, n, k, tile)
            }
            Self::RelaxedF32 => gemm_tn_f32_relaxed(a_km, b_kn, c),
            Self::Bf16 => gemm_tn_bf16(a_km, b_kn, c),
        }
    }

    /// `C = A @ B^T`, B stored `[N, K]`.
    pub fn nt(self, a_mk: &Tensor, b_nk: &Tensor, c: &Tensor) -> Result<(), String> {
        match self {
            Self::ExactF32 => {
                const WHAT: &str = "GemmOperands::nt";
                let rt = a_mk.runtime();
                Self::exact(rt, WHAT)?;
                let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, false, WHAT)?;
                if !rt.has_tensorops() {
                    return Err(format!("{WHAT}: TensorOps is unavailable on this device"));
                }
                let (kernel, tile) = exact_f32_coop_kernel(Layout::NT, exact_f32_coop_narrow(n));
                let pipeline = rt.pipeline(kernel)?;
                dispatch_tensorops_nn_coop(rt, &pipeline, a_mk, b_nk, c, m, n, k, tile)
            }
            Self::RelaxedF32 => gemm_nt_f32_relaxed(a_mk, b_nk, c),
            Self::Bf16 => gemm_nt_bf16(a_mk, b_nk, c),
        }
    }

    /// `C = A @ B^T + bias[N]`, B stored `[N, K]`, fused in the cooperative
    /// register epilogue.
    pub fn nt_bias(self, a_mk: &Tensor, b_nk: &Tensor, c: &Tensor, bias: &Tensor) -> Result<(), String> {
        match self {
            Self::ExactF32 => {
                Self::exact(a_mk.runtime(), "GemmOperands::nt_bias")?;
                gemm_nt_f32_bias(a_mk, b_nk, c, bias)
            }
            Self::RelaxedF32 => gemm_nt_f32_relaxed_bias(a_mk, b_nk, c, bias),
            Self::Bf16 => gemm_nt_bf16_bias(a_mk, b_nk, c, bias, false),
        }
    }

    /// `C += A @ B`: [`Self::nn`] adding into what `C` holds instead of
    /// overwriting it, in the GEMM itself (no temporary, no second pass).
    /// Exact f32 accumulates the products into `C` as it goes, so the sum is
    /// rounded in a different order from `C + (A @ B)` and the bits differ;
    /// bf16 and relaxed f32 add the f32 product to `C` once, as `C + (A @ B)`
    /// does.
    pub fn nn_acc(self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), String> {
        const WHAT: &str = "GemmOperands::nn_acc";
        let dims = validate_gemm(a, b, c, Layout::NN, self == Self::Bf16, WHAT)?;
        self.accum_lane(a, c, WHAT)?;
        if self == Self::RelaxedF32 {
            return nn_accum_relaxed_f32(a, b, c, dims);
        }
        nn_accum(a, b, c, dims, self == Self::Bf16)
    }

    /// `C += A^T @ B`, A stored `[K, M]`: [`Self::tn`] adding into `C`, as
    /// [`Self::nn_acc`] does.
    pub fn tn_acc(self, a_km: &Tensor, b_kn: &Tensor, c: &Tensor) -> Result<(), String> {
        const WHAT: &str = "GemmOperands::tn_acc";
        let dims = validate_gemm(a_km, b_kn, c, Layout::TN, self == Self::Bf16, WHAT)?;
        self.accum_lane(a_km, c, WHAT)?;
        if self == Self::RelaxedF32 {
            let rt = a_km.runtime();
            let pipeline = rt.pipeline("matmul2d_tensorops_tn_accum_f32_relaxed")?;
            return dispatch_tensorops_accum(rt, &pipeline, a_km, b_kn, c, dims.0, dims.1, dims.2, TILE_COOP_ACCUM);
        }
        tn_accum(a_km, b_kn, c, dims, self == Self::Bf16)
    }

    /// `C += A @ B^T`, B stored `[N, K]`: [`Self::nt`] adding into `C`, as
    /// [`Self::nn_acc`] does.
    pub fn nt_acc(self, a_mk: &Tensor, b_nk: &Tensor, c: &Tensor) -> Result<(), String> {
        const WHAT: &str = "GemmOperands::nt_acc";
        let dims = validate_gemm(a_mk, b_nk, c, Layout::NT, self == Self::Bf16, WHAT)?;
        self.accum_lane(a_mk, c, WHAT)?;
        if self == Self::RelaxedF32 {
            let rt = a_mk.runtime();
            let pipeline = rt.pipeline("matmul2d_tensorops_nt_accum_f32_relaxed")?;
            return dispatch_tensorops_accum(rt, &pipeline, a_mk, b_nk, c, dims.0, dims.1, dims.2, TILE_COOP_ACCUM);
        }
        nt_accum(a_mk, b_nk, c, dims, self == Self::Bf16)
    }

    /// The accumulate kernels are TensorOps kernels on every lane.
    fn accum_lane(self, a: &Tensor, c: &Tensor, what: &str) -> Result<(), String> {
        let rt = a.runtime();
        match self {
            Self::ExactF32 => {
                Self::exact(rt, what)?;
                if !rt.has_tensorops() {
                    return Err(format!("{what}: the accumulate kernels need TensorOps"));
                }
                Ok(())
            }
            Self::RelaxedF32 => check_relaxed_f32_lane(rt, what),
            Self::Bf16 => check_bf16_lane(rt, c, what),
        }
    }
}

/// The relaxed-f32 lane's precondition: TensorOps.
fn check_relaxed_f32_lane(rt: &GpuRuntime, what: &str) -> Result<(), String> {
    if !rt.has_tensorops() {
        return Err(format!(
            "{what}: relaxed f32 GEMM needs TensorOps, which this device lacks"
        ));
    }
    Ok(())
}

/// `C[M,N] = A[M,K] @ B[K,N]` with relaxed-precision f32 products (`RELAXED=true`)
/// on the 4-simdgroup cooperative TensorOps kernels, selected per call without
/// toggling [`GpuRuntime::set_relaxed_precision`].
pub fn gemm_f32_relaxed(a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), String> {
    const ENTRY: &str = "gemm_f32_relaxed";
    let (m, n, k) = validate_gemm(a, b, c, Layout::NN, false, ENTRY)?;
    let rt = a.runtime();
    check_relaxed_f32_lane(rt, ENTRY)?;
    let (kernel, geom) = nn_coop_kernel(m, n, k, CoopElem::RelaxedF32);
    let pipeline = rt.pipeline(kernel)?;
    dispatch_tensorops_nn_coop(rt, &pipeline, a, b, c, m, n, k, geom)
}

/// `C[M,N] = A[K,M]^T @ B[K,N]` (TN) with relaxed-precision f32 products
/// (`RELAXED=true`) on the 4-simdgroup cooperative TensorOps kernel.
pub fn gemm_tn_f32_relaxed(a_km: &Tensor, b_kn: &Tensor, c: &Tensor) -> Result<(), String> {
    const ENTRY: &str = "gemm_tn_f32_relaxed";
    let (m, n, k) = validate_gemm(a_km, b_kn, c, Layout::TN, false, ENTRY)?;
    let rt = a_km.runtime();
    check_relaxed_f32_lane(rt, ENTRY)?;
    let pipeline = rt.pipeline("matmul2d_tensorops_tn_f32_relaxed")?;
    dispatch_tensorops_nn_coop(rt, &pipeline, a_km, b_kn, c, m, n, k, TILE_COOP_TN_NT)
}

/// `C[M,N] = A[M,K] @ B[N,K]^T` (NT) with relaxed-precision f32 products
/// (`RELAXED=true`) on the 4-simdgroup cooperative TensorOps kernel.
pub fn gemm_nt_f32_relaxed(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor) -> Result<(), String> {
    const ENTRY: &str = "gemm_nt_f32_relaxed";
    let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, false, ENTRY)?;
    let rt = a_mk.runtime();
    check_relaxed_f32_lane(rt, ENTRY)?;
    let pipeline = rt.pipeline("matmul2d_tensorops_nt_f32_relaxed")?;
    dispatch_tensorops_nn_coop(rt, &pipeline, a_mk, b_nk, c, m, n, k, TILE_COOP_TN_NT)
}

/// `C += A[M,K] @ B[K,N]` for [`GemmOperands::RelaxedF32`] via the cooperative
/// relaxed-f32 epilogue kernel (`beta = 1`), without toggling global
/// `relaxed_precision`.
fn nn_accum_relaxed_f32(a: &Tensor, b: &Tensor, c: &Tensor, (m, n, k): (usize, usize, usize)) -> Result<(), String> {
    let rt = a.runtime();
    let chosen = epi_tile_auto(m, n, CoopElem::RelaxedF32);
    let (kernel, tile) = epi_kernel(CoopElem::RelaxedF32, chosen)?;
    let pipeline = rt.pipeline(kernel)?;
    let epi = Epilogue {
        beta: 1.0,
        ..Epilogue::default()
    };
    dispatch_tensorops_epi(rt, &pipeline, a, b, c, m, n, k, tile, epi)
}

/// The bf16 lane's preconditions: TensorOps, and an f32 destination.
fn check_bf16_lane(rt: &GpuRuntime, c: &Tensor, what: &str) -> Result<(), String> {
    if !rt.has_tensorops() {
        return Err(format!("{what}: bf16 operands need TensorOps, which this device lacks"));
    }
    if c.dtype != DType::F32 {
        return Err(format!(
            "{what}: bf16 operands accumulate into an f32 C, got {:?}",
            c.dtype
        ));
    }
    Ok(())
}

/// The f16 lane's preconditions: TensorOps, an f32 destination, and no bf16
/// operands (checked before either operand is cast, so an error encodes zero
/// dispatches).
fn check_f16_lane(rt: &GpuRuntime, a: &Tensor, b: &Tensor, c: &Tensor, what: &str) -> Result<(), String> {
    if !rt.has_tensorops() {
        return Err(format!("{what}: f16 operands need TensorOps, which this device lacks"));
    }
    if c.dtype != DType::F32 {
        return Err(format!(
            "{what}: f16 operands accumulate into an f32 C, got {:?}",
            c.dtype
        ));
    }
    if a.dtype == DType::BF16 || b.dtype == DType::BF16 {
        return Err(format!(
            "{what}: f16 GEMM was asked for bf16 operands; convert explicitly, or use \
             the bf16 kernels, which accumulate in f32 just as f16 does"
        ));
    }
    Ok(())
}

/// `C[M,N] = A[M,K] @ B[K,N]` with bf16 operands and f32 accumulation,
/// whatever the runtime's [`PrecisionMode`]: f32 operands are rounded to bf16
/// first (into temporaries), bf16 ones are used as they are. The lane
/// [`gemm_train`] takes under `PrecisionMode::Bf16`, for callers that choose
/// it per call.
pub fn gemm_bf16(a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), String> {
    validate_gemm(a, b, c, Layout::NN, true, "gemm_bf16")?;
    check_bf16_lane(a.runtime(), c, "gemm_bf16")?;
    gemm(&*ensure_bf16(a)?, &*ensure_bf16(b)?, c, GemmBackend::TensorOps)
}

/// `C[M,N] = A[K,M]^T @ B[K,N]` (TN). A is stored `[K,M]`, B `[K,N]`.
pub fn gemm_tn_f32(a_km: &Tensor, b_kn: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    let (m, n, k) = validate_gemm(a_km, b_kn, c, Layout::TN, false, "gemm_tn_f32")?;

    if USE_TN_NT_DESCRIPTORS && backend == GemmBackend::TensorOps && a_km.runtime().has_tensorops() {
        if let Some(k_tile) = tn_par_k_tile(m, n, k) {
            return gemm_tn_splitk_par_f32(a_km, b_kn, c, k_tile);
        }
        let rt = a_km.runtime();
        let pipeline = rt.pipeline("matmul2d_tensorops_tn_f32")?;
        return dispatch_tensorops_tn_nt(rt, &pipeline, a_km, b_kn, c, m, n, k, TILE_F32);
    }

    // Default: explicit transpose + NN (golden-safe).
    let at = a_km.runtime().alloc_temp_f32(&[m, k])?;
    transpose_f32_into(a_km, &at)?;
    gemm_f32(&at, b_kn, c, backend)
}

/// Training TN GEMM — bf16 TensorOps descriptor when `PrecisionMode::Bf16`.
pub fn gemm_tn_train(a_km: &Tensor, b_kn: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    validate_gemm(
        a_km,
        b_kn,
        c,
        Layout::TN,
        use_bf16_gemm(a_km.runtime(), backend),
        "gemm_tn_train",
    )?;
    if use_bf16_gemm(a_km.runtime(), backend) {
        return gemm_tn_bf16(a_km, b_kn, c);
    }
    gemm_tn_f32(a_km, b_kn, c, backend)
}

/// `C[M,N] = A[K,M]^T @ B[K,N]` with bf16 operands and f32 accumulation,
/// whatever the runtime's [`PrecisionMode`] (see [`gemm_bf16`]).
pub fn gemm_tn_bf16(a_km: &Tensor, b_kn: &Tensor, c: &Tensor) -> Result<(), String> {
    let (m, n, k) = validate_gemm(a_km, b_kn, c, Layout::TN, true, "gemm_tn_bf16")?;
    let rt = a_km.runtime();
    check_bf16_lane(rt, c, "gemm_tn_bf16")?;
    let a_bf = ensure_bf16(a_km)?;
    let b_bf = ensure_bf16(b_kn)?;
    if prefer_tn_splitk(m, n, k) {
        let k_tile = tn_par_bf16_k_tile(m, n, k);
        return splitk_par(
            &a_bf,
            &b_bf,
            c,
            (m, n, k),
            k_tile,
            SplitKPar::Bf16,
            false,
            "gemm_tn_bf16",
        );
    }
    // Coop kernel: register accumulator, C written once, no zero pre-pass.
    let pipeline = rt.pipeline("matmul2d_tensorops_tn_bf16_f32")?;
    dispatch_tensorops_nn_coop(rt, &pipeline, &a_bf, &b_bf, c, m, n, k, TILE_COOP_TN_NT)
}

/// K-partition width of the exact-f32 sequential TN split-K (`C +=`).
const TN_SPLITK_K_TILE: usize = 256;

/// K-partition width of the bf16 parallel split-K at a [`prefer_tn_splitk`]
/// shape: the widest of 1024, 512 and 256 that still gives at least
/// `MIN_TGS` threadgroups of `TILE_COOP_SPLITK` tiles, else 256, widened
/// until the scratch fits `TN_PAR_MAX_SCRATCH`.
///
/// M5 Pro, `bench_gemm_routes` (bench/results/splitk_par_bf16_m5pro.txt):
/// against the sequential 64x32 lane this replaced, 2.4-19x (best width) at every gated
/// shape, overwriting and accumulating. The best width followed the
/// threadgroup count: 4 tiles over K = 4096 were best at 512 (32
/// threadgroups), 12 tiles at 1024 (48), and every shape at K >= 8192 at
/// 1024; one partition per 256 rows only paid when K was 2048 or the C
/// was a single tile (within 3% of the best there).
fn tn_par_bf16_k_tile(m: usize, n: usize, k: usize) -> usize {
    const MIN_TGS: usize = 32;
    let tiles = m.div_ceil(TILE_COOP_SPLITK.sm) * n.div_ceil(TILE_COOP_SPLITK.sn);
    let mut k_tile = [1024, 512, 256]
        .into_iter()
        .find(|&w| tiles.saturating_mul(k.div_ceil(w)) >= MIN_TGS)
        .unwrap_or(256);
    let slice = m.saturating_mul(n).div_ceil(4).saturating_mul(4);
    while slice.saturating_mul(k.div_ceil(k_tile)) > TN_PAR_MAX_SCRATCH {
        k_tile *= 2;
    }
    k_tile
}

/// The sequential exact-f32 TN split-K, now only for `C +=` (`tn_accum`):
/// its partitions add into C one after another.
/// An overwriting TN takes the parallel lane ([`tn_par_k_tile`]) instead.
fn gemm_tn_splitk_f32_opts(a_km: &Tensor, b_kn: &Tensor, c: &Tensor, k: usize, zero_first: bool) -> Result<(), String> {
    let (m, n) = (a_km.shape[1], b_kn.shape[1]);
    let rt = a_km.runtime();
    let pipeline = rt.pipeline("matmul2d_tensorops_tn_splitk_f32")?;
    dispatch_k_partitions(
        rt,
        &pipeline,
        a_km,
        b_kn,
        c,
        (m, n, k),
        TILE_F32,
        TN_SPLITK_K_TILE,
        zero_first,
    )
}

/// Exact-f32 NN with a long K whose B does not fit in cache: the K-partition
/// width, or `None` for the single-dispatch kernel.
///
/// One dispatch re-reads all of B (K×N) for every 32-row tile row, and since
/// each tile's A slab is K long too, a column-panel walk cannot keep either
/// operand resident. Partitions of `NN_SPLITK_B_ELEMS / N` rows of B (a
/// multiple of 256) keep each partition's slice of B in cache; C is read and
/// written once per partition, so they are only worth it when K is many
/// partitions long and there is more than one tile row to share them.
/// The LM head's input gradient (M 4096, N 768, K 50304) is the shape this
/// is for.
fn nn_splitk_k_tile(m: usize, n: usize, k: usize) -> Option<usize> {
    const NN_SPLITK_B_ELEMS: usize = 1 << 21; // 8 MiB of f32 per partition
    const MIN_PARTITIONS: usize = 4;
    if m <= TILE_F32.sm || n == 0 || k.checked_mul(n)? < (1 << 23) {
        return None;
    }
    let k_tile = (NN_SPLITK_B_ELEMS / n) / 256 * 256;
    (k_tile >= 256 && k >= MIN_PARTITIONS * k_tile).then_some(k_tile)
}

/// Largest scratch [`gemm_tn_splitk_par_f32`] allocates, in f32 elements
/// (16 MiB); a width that would need more is refused.
const TN_PAR_MAX_SCRATCH: usize = 1 << 22;

/// K-partition width for the parallel TN split-K, or `None` when the shape
/// is not one it is for: an exact-f32 TN whose C has fewer than
/// `TN_PAR_MAX_TILES` tiles over a K at least two partitions long. Such a C
/// gives one dispatch only a few threadgroups, each walking all of K: the
/// gate weight gradient `d_pre^T · x` (12 × 768 over 4096 rows) is 24 tiles
/// and ran at ~0.4 TFLOP/s. The width gives about `TN_PAR_TARGET_TGS`
/// threadgroups in all, in multiples of 256 (M5 Pro sweep, `metal_bench tn`:
/// within ~10% of the best width at every routed shape but 12 × 768 over
/// 1024, where a width of 128 was ~15% faster at the median).
/// It also takes the shapes [`prefer_tn_splitk`] picks, where the sequential
/// split-K ran 2.6–9.6× slower than this lane and slower than one dispatch
/// (attention dW, 128 × 128 over 4096: 186 µs sequential, 31 µs here).
/// The scratch stays under `TN_PAR_MAX_SCRATCH` by construction: at most
/// `TN_PAR_TARGET_TGS / tiles` partitions of `tiles · 1024` floats each.
fn tn_par_k_tile(m: usize, n: usize, k: usize) -> Option<usize> {
    const TN_PAR_MAX_TILES: usize = 128;
    const TN_PAR_TARGET_TGS: usize = 768;
    const STEP: usize = 256;
    if m == 0 || n == 0 {
        return None;
    }
    let tiles = m.div_ceil(TILE_F32.sm) * n.div_ceil(TILE_F32.sn);
    if tiles >= TN_PAR_MAX_TILES {
        return None;
    }
    let want = (TN_PAR_TARGET_TGS / tiles).max(2);
    let k_tile = k.div_ceil(want).div_ceil(STEP).max(1) * STEP;
    (k.div_ceil(k_tile) >= 2).then_some(k_tile)
}

/// NN of a skinny A over a C of few tiles, exact f32: the K-partition width of
/// the parallel split-K ([`SplitKPar::NnF32`]), or `None` for the single
/// dispatch.
///
/// One dispatch gives a C of `tiles` tiles only `tiles` threadgroups, each
/// walking all of K, so the GEMM runs at the latency of that walk and not at
/// the weights' bandwidth: at 16 rows the exact-f32 down GEMM (K 2048, N 512,
/// 16 tiles of 32×32) took 86-98 µs for 4 MiB, 45 GB/s of the ~220 GB/s a
/// copy reaches, while the gate|up GEMM (128 tiles over K 512) ran at
/// 185 GB/s. Cutting K into about 128 / `tiles_n` partitions (`tiles_n`: the
/// tiles across one row of C) restores the threadgroups, at the cost of a
/// scratch of one `M × N` slice per partition and the reduce dispatch.
/// The width is sized from one tile row and not from the whole grid so that it
/// does not move with M: inside the gate a row sums K in the same partitions,
/// in the same order, alone or in any batch. Across the gate (the single
/// dispatch above it) the order differs, the one place a row's bits depend
/// on M; only a call that opted in ([`gemm_small_m`]) reaches the gate.
///
/// The gate, measured on the M5 Pro by `bench_gemm_routes` lane `nnsmall`
/// (bench/results/embedgemma2_small_m_m5pro.txt):
/// * under 64 tiles of 32×32: from 64 tiles up the single dispatch already
///   fills the GPU (qkv at 64-192 tiles and gate|up at 128-256 measured the
///   split at 0.8-1.1x of it, a loss as often as a gain): an M of up to 96
///   against N 512;
/// * N of at most [`NN_SMALL_PAR_MAX_N`] and K of at least
///   [`NN_SMALL_PAR_MIN_K`]: the measured range (see the constants);
/// * about 128 threadgroups, which were best (width 256 at K 2048, 128 at
///   K 1024 and 512), within noise of 64 and 512 either side; the width is
///   rounded up to 128, and a K that gives fewer than two partitions keeps
///   the single dispatch.
fn nn_small_par_k_tile(m: usize, n: usize, k: usize) -> Option<usize> {
    const TARGET_TGS: usize = 128;
    const MAX_TILES: usize = 64;
    const STEP: usize = 128;
    let tile = TILE_F32;
    if m == 0 || n == 0 || n > NN_SMALL_PAR_MAX_N || k < NN_SMALL_PAR_MIN_K {
        return None;
    }
    let tiles_n = n.div_ceil(tile.sn);
    if m.div_ceil(tile.sm) * tiles_n >= MAX_TILES {
        return None;
    }
    // The width is sized from one tile row, not the whole grid: a row's K
    // partitions (hence its summation order) must not depend on how many
    // other rows share the dispatch.
    let want = (TARGET_TGS / tiles_n).max(2);
    let k_tile = k.div_ceil(want).div_ceil(STEP).max(1) * STEP;
    // A shape the binder would refuse (K·max(M, N) past a `u32`) keeps the
    // single dispatch it always had, rather than gaining an error.
    (k.div_ceil(k_tile) >= 2 && par_shape("gate", (m, n, k), k_tile, tile).is_ok()).then_some(k_tile)
}

/// The shortest K the lane takes: the measured range starts at K 512 (the
/// forward's smallest). Below it the lane measured 1.15-1.45x on the audio
/// tower's K 256 GEMMs of 11-16 µs (`bench_gemm_routes` lane `nnsmall`,
/// shapes `audio *`), a saving of 3-5 µs each, against 1.8-3x and 15-60 µs
/// from K 512; those shapes are left on the one route.
const NN_SMALL_PAR_MIN_K: usize = 512;

/// The widest N the lane takes: 16 tile columns, the range measured (every
/// GEMM it speeds up has N 512). The lane is kept to what was measured rather
/// than reaching every few-tile GEMM: past it the single dispatch already
/// fills the GPU at 16 rows (qkv, gate|up), and the forced lane measured
/// 0.6-1.2x there.
const NN_SMALL_PAR_MAX_N: usize = 512;

/// The path an exact-f32 NN takes: [`gemm`]'s one routing decision for the
/// non-cooperative lane. [`Route::Default`] never returns `SmallPar`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NnF32Route {
    /// One dispatch over all of K (`matmul2d_tensorops_f32`, which overwrites C).
    Single,
    /// A long K over a B too large for cache, in sequential partitions
    /// ([`nn_splitk_k_tile`]).
    SequentialSplit(usize),
    /// A skinny A over a C of few tiles, in parallel partitions
    /// ([`nn_small_par_k_tile`]).
    SmallPar(usize),
}

/// Which path an exact-f32 NN of this shape takes. The long-K lane is asked
/// first, so the shapes it already took (the LM head's input gradient, and
/// the ragged ones `tests/gemm_ragged_shapes.rs` pins) keep their kernel even
/// where their C is also a few tiles; the small-M lane takes what is left.
fn nn_f32_route(m: usize, n: usize, k: usize, route: Route) -> NnF32Route {
    if let Some(k_tile) = nn_splitk_k_tile(m, n, k) {
        NnF32Route::SequentialSplit(k_tile)
    } else if let Some(k_tile) = nn_small_par_k_tile(m, n, k).filter(|_| route == Route::SmallM) {
        NnF32Route::SmallPar(k_tile)
    } else {
        NnF32Route::Single
    }
}

/// `C [M, N] = A · B` for `A [M, K]` and `B [K, N]`, exact f32, as
/// `ceil(K / k_tile)` K-partitions computed in one dispatch into a scratch
/// and added in partition order (`matmul2d_tensorops_nn_splitk_par_f32`, then
/// `reduce_partitions_f32`). [`gemm_small_m`] routes the small-M shapes here
/// by `nn_small_par_k_tile`; this entry takes the width, so a bench can sweep
/// it and a test can force the lane at any shape.
pub fn gemm_nn_splitk_par_f32(a: &Tensor, b: &Tensor, c: &Tensor, k_tile: usize) -> Result<(), String> {
    const WHAT: &str = "gemm_nn_splitk_par_f32";
    let dims = validate_gemm(a, b, c, Layout::NN, false, WHAT)?;
    if !a.runtime().has_tensorops() {
        return Err(format!("{WHAT}: TensorOps is unavailable on this device"));
    }
    splitk_par(a, b, c, dims, k_tile, SplitKPar::NnF32, false, WHAT)
}

/// `C [M, N] = A^T · B` for `A [K, M]` and `B [K, N]`, exact f32, as
/// `ceil(K / k_tile)` K-partitions computed in one dispatch into a scratch
/// and added in partition order (`matmul2d_tensorops_tn_splitk_par_f32`,
/// then `reduce_partitions_f32`). Deterministic. The rounding differs from
/// one dispatch over all of K, within the same f32 bound. [`gemm_tn_f32`]
/// routes here by `tn_par_k_tile`; this entry takes the width, so a bench
/// can sweep it.
pub fn gemm_tn_splitk_par_f32(a_km: &Tensor, b_kn: &Tensor, c: &Tensor, k_tile: usize) -> Result<(), String> {
    const WHAT: &str = "gemm_tn_splitk_par_f32";
    let dims = validate_gemm(a_km, b_kn, c, Layout::TN, false, WHAT)?;
    if !a_km.runtime().has_tensorops() {
        return Err(format!("{WHAT}: TensorOps is unavailable on this device"));
    }
    splitk_par(a_km, b_kn, c, dims, k_tile, SplitKPar::F32, false, WHAT)
}

/// [`gemm_tn_splitk_par_f32`] on bf16 operands (f32 ones rounded first) with
/// f32 accumulation: each K-partition is one cooperative 64×64 tile
/// (`matmul2d_tensorops_tn_splitk_par_bf16_f32`) stored into its scratch
/// slice, then `reduce_partitions_f32`. This entry takes the width, so a
/// bench can sweep it.
pub fn gemm_tn_splitk_par_bf16(a_km: &Tensor, b_kn: &Tensor, c: &Tensor, k_tile: usize) -> Result<(), String> {
    const WHAT: &str = "gemm_tn_splitk_par_bf16";
    let dims = validate_gemm(a_km, b_kn, c, Layout::TN, true, WHAT)?;
    check_bf16_lane(a_km.runtime(), c, WHAT)?;
    let (a, b) = (ensure_bf16(a_km)?, ensure_bf16(b_kn)?);
    splitk_par(&a, &b, c, dims, k_tile, SplitKPar::Bf16, false, WHAT)
}

/// The kernel family of a parallel split-K.
#[derive(Clone, Copy)]
enum SplitKPar {
    /// `matmul2d_tensorops_tn_splitk_par_f32`, 32×32 on one simdgroup.
    F32,
    /// `matmul2d_tensorops_tn_splitk_par_bf16_f32`, 64×64 cooperative.
    Bf16,
    /// `matmul2d_tensorops_nn_splitk_par_f32`: the NN layout on 32×32 tiles
    /// of one simdgroup, the small-M lane ([`nn_small_par_k_tile`]).
    NnF32,
}

impl SplitKPar {
    fn kernel(self) -> (&'static str, TileGeom) {
        match self {
            Self::F32 => ("matmul2d_tensorops_tn_splitk_par_f32", TILE_F32),
            Self::Bf16 => ("matmul2d_tensorops_tn_splitk_par_bf16_f32", TILE_COOP_SPLITK),
            Self::NnF32 => ("matmul2d_tensorops_nn_splitk_par_f32", TILE_F32),
        }
    }
}

/// What a parallel split-K dispatch is sized to, every figure checked against
/// the kernels' `u32` arguments and the scratch cap.
struct ParShape {
    tiles_n: usize,
    tiles_m: usize,
    groups: usize,
    numel: usize,
    scratch_len: usize,
    m_u: u32,
    n_u: u32,
    k_u: u32,
    k_tile_u: u32,
    parts_u: u32,
    numel_u: u32,
    slice_u: u32,
}

/// The sizes of [`splitk_par`] at this shape and width on `tile`, or why it
/// refuses them. One owner for the limits, so a gate that asks first
/// ([`nn_small_par_k_tile`]) never picks a width the binder then refuses.
fn par_shape(what: &str, (m, n, k): (usize, usize, usize), k_tile: usize, tile: TileGeom) -> Result<ParShape, String> {
    // A multiple of 4 keeps every partition's start in A and B 16-byte
    // aligned for f32, as the scratch slices are, and 8-byte aligned for bf16
    // (16 when M and N are even). The kernel offsets its own pointers, so no
    // binding sees these starts; parallel_bf16_tn_partitions_cover_all_of_k
    // runs k_tile 4 at M = 13, N = 99.
    if k_tile == 0 || !k_tile.is_multiple_of(4) {
        return Err(format!(
            "{what}: a K partition of {k_tile}, not a positive multiple of 4"
        ));
    }
    let partitions = k.div_ceil(k_tile);
    let as_u32 = |v: usize, label: &str| -> Result<u32, String> {
        u32::try_from(v).map_err(|_| format!("{what}: {label} {v} does not fit the kernel's u32"))
    };
    let tiles_n = n.div_ceil(tile.sn);
    let tiles_m = m.div_ceil(tile.sm);
    let groups = tiles_n
        .checked_mul(tiles_m)
        .and_then(|t| t.checked_mul(partitions))
        .ok_or_else(|| format!("{what}: threadgroup count overflows"))?;
    let numel = m.checked_mul(n).ok_or_else(|| format!("{what}: M·N overflows"))?;
    // Each slice starts 16-byte aligned, as tessl asks of every GEMM operand.
    // The M5 Pro also computes correctly from 4-byte-aligned slices, so no
    // test observes this padding.
    let slice = numel.div_ceil(4) * 4;
    let scratch_len = slice
        .checked_mul(partitions)
        .ok_or_else(|| format!("{what}: scratch length overflows"))?;
    if scratch_len > TN_PAR_MAX_SCRATCH {
        return Err(format!(
            "{what}: {partitions} partitions of {m}x{n} need {scratch_len} scratch floats, over the cap of {TN_PAR_MAX_SCRATCH}"
        ));
    }
    as_u32(groups, "threadgroup count")?;
    // The kernel offsets A and B by k0·M and k0·N.
    as_u32(k.saturating_mul(m.max(n)), "K·max(M, N)")?;
    Ok(ParShape {
        tiles_n,
        tiles_m,
        groups,
        numel,
        scratch_len,
        m_u: as_u32(m, "M")?,
        n_u: as_u32(n, "N")?,
        k_u: as_u32(k, "K")?,
        k_tile_u: as_u32(k_tile, "k_tile")?,
        parts_u: as_u32(partitions, "partitions")?,
        numel_u: as_u32(numel, "M·N")?,
        slice_u: as_u32(slice, "slice")?,
    })
}

/// The parallel split-K's binder (TN, and NN for [`nn_small_par_k_tile`]):
/// every partition's tiles in one dispatch
/// into a scratch of `ceil(K / k_tile)` slices, then one reduce that writes
/// (or, with `accumulate`, adds into) C. Validation of the operands is the
/// caller's; the width and the scratch size are checked here.
#[allow(clippy::too_many_arguments)]
fn splitk_par(
    a_km: &Tensor,
    b_kn: &Tensor,
    c: &Tensor,
    dims: (usize, usize, usize),
    k_tile: usize,
    lane: SplitKPar,
    accumulate: bool,
    what: &str,
) -> Result<(), String> {
    splitk_par_in(a_km, b_kn, c, dims, k_tile, lane, accumulate, what, None)
}

/// [`splitk_par`] with the scratch the caller's own: `Some(scratch)` is used
/// in place of a pool allocation (f32, at least `par_shape`'s padded
/// `scratch_len` elements, `ceil(K / k_tile) * ceil(M * N / 4) * 4`, none of
/// it read before it is written), so a caller that holds a
/// buffer idle at that point (the text encoder's `qkv | gate_up`) adds no
/// device memory for the lane.
#[allow(clippy::too_many_arguments)]
fn splitk_par_in(
    a_km: &Tensor,
    b_kn: &Tensor,
    c: &Tensor,
    (m, n, k): (usize, usize, usize),
    k_tile: usize,
    lane: SplitKPar,
    accumulate: bool,
    what: &str,
    scratch_in: Option<&Tensor>,
) -> Result<(), String> {
    let rt = a_km.runtime();
    let (kernel, tile) = lane.kernel();
    let ParShape {
        tiles_n,
        tiles_m,
        groups,
        numel,
        scratch_len,
        m_u,
        n_u,
        k_u,
        k_tile_u,
        parts_u,
        numel_u,
        slice_u,
    } = par_shape(what, (m, n, k), k_tile, tile)?;
    // The TN exact kernel is zeroed by allocation (bump and pool both), as its
    // `mode::multiply` was written to need; the cooperative one overwrites its
    // slice. The NN lane overwrites every in-bounds element of every slice
    // (`nn_small_par_lane_writes_every_slice_element` poisons the scratch to
    // show it) and the reduce reads nothing else, so it takes the unzeroed
    // allocation: no host pass over the scratch ahead of a latency-bound GEMM.
    let owned;
    let scratch = match scratch_in {
        Some(s) => {
            if s.dtype != DType::F32 || s.numel() < scratch_len || !std::sync::Arc::ptr_eq(s.runtime(), rt) {
                return Err(format!(
                    "{what}: the caller's scratch ({:?}, {} elements) does not hold {scratch_len} f32 on this runtime",
                    s.dtype,
                    s.numel()
                ));
            }
            s
        }
        None => {
            owned = match lane {
                SplitKPar::NnF32 => rt.alloc_tensor_unzeroed(&[scratch_len], DType::F32)?,
                SplitKPar::F32 | SplitKPar::Bf16 => rt.alloc_temp_f32(&[scratch_len])?,
            };
            &owned
        }
    };
    let gemm_p = rt.pipeline(kernel)?;
    let reduce_p = rt.pipeline(if accumulate {
        "reduce_partitions_add_f32"
    } else {
        "reduce_partitions_f32"
    })?;
    let tpt = threads_per_tg(&gemm_p, tile);
    let r_tpt = reduce_p.threadExecutionWidth().min(numel).max(1);
    let r_groups = numel.div_ceil(r_tpt);
    rt.with_binder(|bnd| {
        let need_explicit = bnd.needs_explicit_barriers();
        bnd.set_pipeline(&gemm_p);
        bnd.bind_tensor(a_km, 0);
        bnd.bind_tensor(b_kn, 1);
        bnd.bind_tensor(scratch, 2);
        bnd.bind_u32(m_u, 3);
        bnd.bind_u32(n_u, 4);
        bnd.bind_u32(k_u, 5);
        bnd.bind_u32(k_tile_u, 6);
        bnd.bind_u32(tiles_n as u32, 7);
        bnd.bind_u32(tiles_m as u32, 8);
        bnd.bind_u32(parts_u, 9);
        bnd.bind_u32(slice_u, 10);
        bnd.dispatch(mtl_size(groups, 1, 1), mtl_size(tpt, 1, 1));
        if need_explicit {
            bnd.barrier();
        }
        bnd.set_pipeline(&reduce_p);
        bnd.bind_tensor(scratch, 0);
        bnd.bind_tensor(c, 1);
        bnd.bind_u32(numel_u, 2);
        bnd.bind_u32(parts_u, 3);
        bnd.bind_u32(slice_u, 4);
        bnd.dispatch(mtl_size(r_groups, 1, 1), mtl_size(r_tpt, 1, 1));
        Ok(())
    })
}

fn gemm_nn_splitk_f32(
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    (m, n, k): (usize, usize, usize),
    k_tile: usize,
) -> Result<(), String> {
    let rt = a.runtime();
    let pipeline = rt.pipeline("matmul2d_tensorops_nn_splitk_f32")?;
    dispatch_k_partitions(
        rt,
        &pipeline,
        a,
        b,
        c,
        (m, n, k),
        TILE_F32,
        k_tile,
        /*zero_first=*/ true,
    )
}

/// The split-K lanes' binder: zero C (when asked), then one dispatch of
/// `pipeline` per `k_tile`-wide partition of K, in order, each accumulating
/// into C. The partitions write the same C, so each runs after the last; the
/// order is fixed, so the result is deterministic.
#[allow(clippy::too_many_arguments)]
fn dispatch_k_partitions(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    (m, n, k): (usize, usize, usize),
    tile: TileGeom,
    k_tile: usize,
    zero_first: bool,
) -> Result<(), String> {
    let as_u32 = |v: usize, what: &str| -> Result<u32, String> {
        u32::try_from(v).map_err(|_| format!("split-K GEMM: {what} {v} does not fit the kernel's u32"))
    };
    if k_tile == 0 {
        return Err("split-K GEMM: a K partition of 0".into());
    }
    let (m_u, n_u, k_u, k_tile_u) = (
        as_u32(m, "M")?,
        as_u32(n, "N")?,
        as_u32(k, "K")?,
        as_u32(k_tile, "k_tile")?,
    );
    // The kernels offset B by k0·N (NN) or A and B by k0·M and k0·N (TN) in u32.
    as_u32(k.saturating_mul(m.max(n)), "K·max(M, N)")?;
    let zero_p = rt.pipeline("zero_f32")?;
    let tiles_n = n.div_ceil(tile.sn);
    let tiles_m = m.div_ceil(tile.sm);
    let tg = morton_tg_count(tiles_n, tiles_m);
    let tpt = threads_per_tg(pipeline, tile);
    let numel = c.numel();
    let z_width = zero_p.threadExecutionWidth();
    let z_tpt = z_width.min(numel).max(1);
    let z_groups = numel.div_ceil(z_tpt);
    let (m, n, k, k_tile) = (m_u, n_u, k_u, k_tile_u);

    // Zero once (optional) + all K-partitions in one binder.
    rt.with_binder(|bnd| {
        let need_explicit = bnd.needs_explicit_barriers();
        if zero_first {
            bnd.set_pipeline(&zero_p);
            bnd.bind_tensor(c, 0);
            bnd.bind_u32(numel as u32, 1);
            bnd.dispatch(mtl_size(z_groups, 1, 1), mtl_size(z_tpt, 1, 1));
            if need_explicit {
                bnd.barrier();
            }
        }

        bnd.set_pipeline(pipeline);
        // `k_tile != 0` was checked above; the partition starts are walked
        // in place rather than collected per call.
        for (pi, k0) in (0..k).step_by(k_tile as usize).enumerate() {
            if pi > 0 && need_explicit {
                bnd.barrier();
            }
            bnd.bind_tensor(a, 0);
            bnd.bind_tensor(b, 1);
            bnd.bind_tensor(c, 2);
            bnd.bind_u32(m, 3);
            bnd.bind_u32(n, 4);
            bnd.bind_u32(k, 5);
            bnd.bind_u32(k0, 6);
            bnd.bind_u32(k_tile, 7);
            bnd.bind_u32(tiles_n as u32, 8);
            bnd.bind_u32(tiles_m as u32, 9);
            bnd.dispatch(mtl_size(tg, 1, 1), mtl_size(tpt, 1, 1));
        }
        Ok(())
    })?;
    Ok(())
}

/// Fixed-order f32 GEMM. Each output is `acc = +0`, then `acc = acc + (a * b)`
/// for `k` ascending. The kernel is compiled with contraction off, so the
/// multiply and the add are two roundings and not an FMA. One thread writes
/// one output, so the reduction is not split and the bits do not depend on
/// the grid. This is not [`GemmBackend::TensorOps`] and not
/// [`GemmBackend::Simdgroup`]: those match this fold on short K and disagree
/// on order-sensitive products whose K fills a hardware chunk. f32 subnormals
/// are flushed to zero on the GPU; the public contract is on
/// [`gemm_fixed_order_nn`].
fn gemm_fixed_order(a: &Tensor, b: &Tensor, c: &Tensor, layout: Layout, kernel: &str) -> Result<(), String> {
    let (m, n, _k) = validate_gemm(a, b, c, layout, false, kernel)?;
    let rt = a.runtime();
    let pipeline = rt.pipeline(kernel)?;
    let (m_u, n_u, k_u) = (m as u32, n as u32, _k as u32);
    // Columns along x, rows along y: one thread per output.
    crate::dispatch::dispatch_2d(rt, &pipeline, n, m, |bnd| {
        bnd.bind_tensor(a, 0);
        bnd.bind_tensor(b, 1);
        bnd.bind_tensor(c, 2);
        bnd.bind_u32(m_u, 3);
        bnd.bind_u32(n_u, 4);
        bnd.bind_u32(k_u, 5);
    })
}

/// `C[M,N] = A[M,K] @ B[K,N]`, fixed order: each output is `acc = +0`, then
/// `acc = acc + (a * b)` for `k` ascending, as two f32 roundings (contraction
/// off), computed by one thread, so the bits do not depend on the grid. This
/// is not [`GemmBackend::TensorOps`] and not [`GemmBackend::Simdgroup`]: those
/// match this fold on short K and disagree on order-sensitive products whose K
/// fills a hardware chunk. [`gemm_fixed_order_tn`] and [`gemm_fixed_order_nt`]
/// are the same kernel family over the other layouts and share this contract.
///
/// # Subnormals
///
/// The GPU flushes f32 subnormals to zero in these kernels, and did so under
/// both math modes measured (`fast` and `safe`; `relaxed` was not measured).
/// Every subnormal operand, every product that is
/// subnormal, and every partial sum that is subnormal reads and writes as
/// zero, so a result that the IEEE fold would leave subnormal, or that
/// depends on a subnormal operand or product, comes back as zero. The flush
/// keeps the sign: a negative subnormal product or partial sum becomes
/// `-0.0` (`0x80000000`), not `+0.0`. Measured: the -1 ulp partial sum of
/// `[0x00800000, 0x00800001] . [1.0, -1.0]` came back as `0x80000000` on the
/// M5 Pro. The sign of a flushed value is observed only for that case (and the
/// negative-operand case, which read back as `+0.0` in the pin test), so do not
/// rely on a particular zero sign elsewhere.
/// Bit-identity with an IEEE CPU fold ([`gemm_f32_cpu`]) therefore holds only
/// when no operand, product or partial sum is subnormal. That is a condition
/// on the products and partial sums as well as the inputs: normal operands can
/// still produce a subnormal product or partial sum (2^-100 * 2^-30, or
/// `0x00800001 - 0x00800000`), and that result is flushed too. The minimum
/// normal (`0x00800000`) survives.
///
/// Evidence and scope: measured on an Apple M5 Pro on 2026-11-08, with the
/// kernel compiled `-fmetal-math-mode=fast` and again with `safe`, with the
/// same result in both, so the flush is not that compiler flag. The cause is
/// inferred, not shown: the GPU ALU or the driver's AIR-to-GPU compile. Other
/// GPUs, drivers, OS releases and math modes are unmeasured. The reproducible
/// evidence is `tests/gemm_fixed_order.rs`
/// (`fixed_order_flushes_f32_subnormals_to_zero_on_this_gpu`), which pins the
/// observed behaviour for all three layouts; a failure there means the
/// hardware or driver changed and this section needs revisiting (GitPulse
/// card ft-02eec315).
pub fn gemm_fixed_order_nn(a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), String> {
    gemm_fixed_order(a, b, c, Layout::NN, "matmul_fixed_order_nn_f32")
}

/// `C[M,N] = A[K,M]^T @ B[K,N]`, fixed order. Same fold and the same f32 subnormal
/// flush-to-zero contract as [`gemm_fixed_order_nn`] (see its `# Subnormals`).
pub fn gemm_fixed_order_tn(a_km: &Tensor, b_kn: &Tensor, c: &Tensor) -> Result<(), String> {
    gemm_fixed_order(a_km, b_kn, c, Layout::TN, "matmul_fixed_order_tn_f32")
}

/// `C[M,N] = A[M,K] @ B[N,K]^T`, fixed order. Same fold and the same f32 subnormal
/// flush-to-zero contract as [`gemm_fixed_order_nn`] (see its `# Subnormals`).
pub fn gemm_fixed_order_nt(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor) -> Result<(), String> {
    gemm_fixed_order(a_mk, b_nk, c, Layout::NT, "matmul_fixed_order_nt_f32")
}

/// `C[M,N] = A[M,K] @ B[N,K]^T` (NT). B is stored `[N,K]` (e.g. `W[in,out]`).
pub fn gemm_nt_f32(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, false, "gemm_nt_f32")?;

    if USE_TN_NT_DESCRIPTORS && backend == GemmBackend::TensorOps && a_mk.runtime().has_tensorops() {
        let rt = a_mk.runtime();
        let pipeline = rt.pipeline("matmul2d_tensorops_nt_f32")?;
        return dispatch_tensorops_tn_nt(rt, &pipeline, a_mk, b_nk, c, m, n, k, TILE_F32);
    }

    let bt = b_nk.runtime().alloc_temp_f32(&[k, n])?;
    transpose_f32_into(b_nk, &bt)?;
    gemm_f32(a_mk, &bt, c, backend)
}

/// Training NT GEMM — bf16 TensorOps descriptor when `PrecisionMode::Bf16`.
pub fn gemm_nt_train(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    validate_gemm(
        a_mk,
        b_nk,
        c,
        Layout::NT,
        use_bf16_gemm(a_mk.runtime(), backend),
        "gemm_nt_train",
    )?;
    if use_bf16_gemm(a_mk.runtime(), backend) {
        return gemm_nt_bf16(a_mk, b_nk, c);
    }
    gemm_nt_f32(a_mk, b_nk, c, backend)
}

/// `C[M,N] = A[M,K] @ B[N,K]^T` with bf16 operands and f32 accumulation,
/// whatever the runtime's [`PrecisionMode`] (see [`gemm_bf16`]).
pub fn gemm_nt_bf16(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor) -> Result<(), String> {
    let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, true, "gemm_nt_bf16")?;
    let rt = a_mk.runtime();
    check_bf16_lane(rt, c, "gemm_nt_bf16")?;
    let a_bf = ensure_bf16(a_mk)?;
    let b_bf = ensure_bf16(b_nk)?;
    // Coop kernel: register accumulator, C written once, no zero pre-pass.
    let pipeline = rt.pipeline("matmul2d_tensorops_nt_bf16_f32")?;
    dispatch_tensorops_nn_coop(rt, &pipeline, &a_bf, &b_bf, c, m, n, k, TILE_COOP_TN_NT)
}

/// `C[M,N] = round_opt(f32(A[M,K] @ B[N,K]^T) + bias[N])` in one dispatch: the
/// bf16 NT GEMM of [`gemm_nt_bf16`] whose register epilogue adds the f32
/// per-column `bias` and, with `round_bf16`, rounds each element to the
/// nearest bf16 (ties to even) and widens it back, so C is f32 holding bf16
/// values. The separate form is [`gemm_nt_bf16`], a bias-add pass and
/// [`cast_f32_to_bf16_into`] then [`cast_bf16_to_f32_into`]: two more
/// round-trips through C's memory that this does in registers.
///
/// Bit-identical to that sequence (`tests/gemm_nt_bf16_bias.rs`). The kernel
/// (`matmul2d_tensorops_nt_bf16_f32_bias`) is `gemm_nt_bf16`'s own `mm_coop`
/// instantiation (128x64 sg4, same descriptor, operand views and tile walk)
/// with the epilogue on: the epilogue runs after the K reduction returns,
/// reads no accumulator state `gemm_nt_bf16` does not also hold, and keeps
/// the bias add a single f32 add (no fma contraction).
///
/// `bias` is f32 with exactly N elements. A and B follow [`gemm_nt_bf16`]:
/// bf16 as they are, f32 rounded to bf16 first.
pub fn gemm_nt_bf16_bias(
    a_mk: &Tensor,
    b_nk: &Tensor,
    c: &Tensor,
    bias: &Tensor,
    round_bf16: bool,
) -> Result<(), String> {
    const ENTRY: &str = "gemm_nt_bf16_bias";
    let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, true, ENTRY)?;
    let rt = a_mk.runtime();
    check_bf16_lane(rt, c, ENTRY)?;
    bias.validate()?;
    if bias.dtype != DType::F32 {
        return Err(format!("{ENTRY}: bias must be f32, got {:?}", bias.dtype));
    }
    if !std::sync::Arc::ptr_eq(rt, bias.runtime()) {
        return Err(format!("{ENTRY}: bias belongs to a different runtime"));
    }
    if bias.numel() != n {
        return Err(format!(
            "{ENTRY}: bias is per-column and must hold exactly N = {n} elements, got {}",
            bias.numel()
        ));
    }
    require_view_alignment(bias, ENTRY, "bias")?;
    // The bias is read while C is stored, by threadgroups that run apart.
    if bias.overlaps(c) {
        return Err(format!("{ENTRY}: bias must not overlap the output"));
    }
    let a_bf = ensure_bf16(a_mk)?;
    let b_bf = ensure_bf16(b_nk)?;
    let pipeline = rt.pipeline("matmul2d_tensorops_nt_bf16_f32_bias")?;
    let tile = TILE_COOP_TN_NT;
    let tiles_n = n.div_ceil(tile.sn);
    let tiles_m = m.div_ceil(tile.sm);
    let tg = morton_tg_count(tiles_n, tiles_m);
    let tpt = threads_per_tg(&pipeline, tile);
    rt.with_binder(|bnd| {
        bnd.set_pipeline(&pipeline);
        bnd.bind_tensor(&a_bf, 0);
        bnd.bind_tensor(&b_bf, 1);
        bnd.bind_tensor(c, 2);
        bnd.bind_u32(m as u32, 3);
        bnd.bind_u32(n as u32, 4);
        bnd.bind_u32(k as u32, 5);
        bnd.bind_u32(tiles_n as u32, 6);
        bnd.bind_u32(tiles_m as u32, 7);
        bnd.bind_tensor(bias, 8);
        bnd.bind_u32(u32::from(round_bf16), 9);
        bnd.dispatch(mtl_size(tg, 1, 1), mtl_size(tpt, 1, 1));
        Ok(())
    })
}

/// `C[M,N] = A[M,K] @ B[N,K]^T` with IEEE f16 operands and f32 accumulation,
/// whatever the runtime's [`PrecisionMode`]: f16 operands are used as they are,
/// f32 operands are cast to f16 first, and bf16 operands are refused.
pub fn gemm_nt_f16(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor) -> Result<(), String> {
    let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, true, "gemm_nt_f16")?;
    let rt = a_mk.runtime();
    check_f16_lane(rt, a_mk, b_nk, c, "gemm_nt_f16")?;
    let a_h = ensure_f16(a_mk)?;
    let b_h = ensure_f16(b_nk)?;
    // Coop kernel: register accumulator, C written once, no zero pre-pass.
    let pipeline = rt.pipeline("matmul2d_tensorops_nt_f16_f32")?;
    dispatch_tensorops_nn_coop(rt, &pipeline, &a_h, &b_h, c, m, n, k, TILE_COOP_TN_NT)
}

/// `C[M,N] = f32(A[M,K] @ B[N,K]^T) + bias[N]` in one dispatch with IEEE f16
/// operands, f32 register accumulation, and strict f32 bias addition in the
/// cooperative epilogue.
///
/// `bias` is f32 with exactly N elements, 16-byte aligned, on the same runtime,
/// and disjoint from `c`. A and B follow [`gemm_nt_f16`]: f16 as they are, f32
/// cast to f16 first, bf16 refused.
pub fn gemm_nt_f16_bias(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor, bias: &Tensor) -> Result<(), String> {
    const ENTRY: &str = "gemm_nt_f16_bias";
    let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, true, ENTRY)?;
    let rt = a_mk.runtime();
    check_f16_lane(rt, a_mk, b_nk, c, ENTRY)?;
    bias.validate()?;
    if bias.dtype != DType::F32 {
        return Err(format!("{ENTRY}: bias must be f32, got {:?}", bias.dtype));
    }
    if !std::sync::Arc::ptr_eq(rt, bias.runtime()) {
        return Err(format!("{ENTRY}: bias belongs to a different runtime"));
    }
    if bias.numel() != n {
        return Err(format!(
            "{ENTRY}: bias is per-column and must hold exactly N = {n} elements, got {}",
            bias.numel()
        ));
    }
    require_view_alignment(bias, ENTRY, "bias")?;
    if bias.overlaps(c) {
        return Err(format!("{ENTRY}: bias must not overlap the output"));
    }
    let a_h = ensure_f16(a_mk)?;
    let b_h = ensure_f16(b_nk)?;
    let pipeline = rt.pipeline("matmul2d_tensorops_nt_f16_f32_bias")?;
    let tile = TILE_COOP_TN_NT;
    dispatch_nt_bias(rt, &pipeline, &a_h, &b_h, c, bias, m, n, k, false, tile)
}

/// Validate a per-column f32 `bias` for an NT-bias GEMM (`bias[N]`, 16-byte
/// aligned, same runtime as `rt`, disjoint from `c`).
fn validate_nt_bias(
    rt: &std::sync::Arc<GpuRuntime>,
    c: &Tensor,
    bias: &Tensor,
    n: usize,
    entry: &str,
) -> Result<(), String> {
    bias.validate()?;
    if bias.dtype != DType::F32 {
        return Err(format!("{entry}: bias must be f32, got {:?}", bias.dtype));
    }
    if !std::sync::Arc::ptr_eq(rt, bias.runtime()) {
        return Err(format!("{entry}: bias belongs to a different runtime"));
    }
    if bias.numel() != n {
        return Err(format!(
            "{entry}: bias is per-column and must hold exactly N = {n} elements, got {}",
            bias.numel()
        ));
    }
    require_view_alignment(bias, entry, "bias")?;
    if bias.overlaps(c) {
        return Err(format!("{entry}: bias must not overlap the output"));
    }
    Ok(())
}

/// Encode one cooperative NT-bias GEMM dispatch (`NT_COOP_EPI_KERNEL` /
/// `NT_COOP_RELAXED_EPI_KERNEL`).
#[allow(clippy::too_many_arguments)]
fn dispatch_nt_bias(
    rt: &GpuRuntime,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    bias: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    round_bf16: bool,
    tile: TileGeom,
) -> Result<(), String> {
    let tiles_n = n.div_ceil(tile.sn);
    let tiles_m = m.div_ceil(tile.sm);
    let tg = morton_tg_count(tiles_n, tiles_m);
    let tpt = threads_per_tg(pipeline, tile);
    crate::dispatch::check_threadgroup_limit(rt, pipeline, tpt)?;
    rt.with_binder(|bnd| {
        bnd.set_pipeline(pipeline);
        bnd.bind_tensor(a, 0);
        bnd.bind_tensor(b, 1);
        bnd.bind_tensor(c, 2);
        bnd.bind_u32(m as u32, 3);
        bnd.bind_u32(n as u32, 4);
        bnd.bind_u32(k as u32, 5);
        bnd.bind_u32(tiles_n as u32, 6);
        bnd.bind_u32(tiles_m as u32, 7);
        bnd.bind_tensor(bias, 8);
        bnd.bind_u32(u32::from(round_bf16), 9);
        bnd.dispatch(mtl_size(tg, 1, 1), mtl_size(tpt, 1, 1));
        Ok(())
    })
}

/// `C[M,N] = f32(A[M,K] @ B[N,K]^T) + bias[N]` in one dispatch with exact f32
/// operands (`RELAXED=false`), f32 register accumulation, and strict f32 bias
/// addition (`STRICT=true`) in the cooperative epilogue.
///
/// Uses the same tile geometry (`128×64` or `64×64` sg4) as
/// [`GemmOperands::ExactF32`]'s `nt`, so the fused output is bit-identical to
/// `GemmOperands::ExactF32.nt` followed by a separate f32 bias-add pass.
///
/// `bias` is f32 with exactly `N` elements, 16-byte aligned, on the same
/// runtime, and disjoint from `c`. Requires TensorOps; non-TensorOps devices
/// are refused.
pub fn gemm_nt_f32_bias(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor, bias: &Tensor) -> Result<(), String> {
    const ENTRY: &str = "gemm_nt_f32_bias";
    let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, false, ENTRY)?;
    let rt = a_mk.runtime();
    if !rt.has_tensorops() {
        return Err(format!(
            "{ENTRY}: exact-f32 NT bias needs TensorOps, which this device lacks"
        ));
    }
    validate_nt_bias(rt, c, bias, n, ENTRY)?;
    let (kernel, tile) = exact_f32_nt_bias_kernel(exact_f32_coop_narrow(n));
    let pipeline = rt.pipeline(kernel)?;
    dispatch_nt_bias(rt, &pipeline, a_mk, b_nk, c, bias, m, n, k, false, tile)
}

/// `C[M,N] = A[M,K] @ B[N,K]^T + bias[N]` in one dispatch with relaxed-precision
/// f32 products (`RELAXED=true`) and strict f32 bias addition (`STRICT=true`)
/// in the cooperative register epilogue (`matmul2d_tensorops_nt_f32_relaxed_bias`).
///
/// Selected per call without toggling [`GpuRuntime::set_relaxed_precision`].
/// `bias` is f32 with exactly N elements, 16-byte aligned, on the same runtime,
/// and disjoint from `c`. Requires TensorOps.
pub fn gemm_nt_f32_relaxed_bias(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor, bias: &Tensor) -> Result<(), String> {
    const ENTRY: &str = "gemm_nt_f32_relaxed_bias";
    let (m, n, k) = validate_gemm(a_mk, b_nk, c, Layout::NT, false, ENTRY)?;
    let rt = a_mk.runtime();
    check_relaxed_f32_lane(rt, ENTRY)?;
    validate_nt_bias(rt, c, bias, n, ENTRY)?;
    let pipeline = rt.pipeline("matmul2d_tensorops_nt_f32_relaxed_bias")?;
    dispatch_nt_bias(rt, &pipeline, a_mk, b_nk, c, bias, m, n, k, false, TILE_COOP_TN_NT)
}

/// `C += A[K,M]^T @ B[K,N]` on the accumulate kernels, C not zeroed: bf16
/// operands (f32 ones rounded first) or exact f32. Validation is the
/// caller's. Tall-K, small-MN shapes ([`prefer_tn_splitk`]) take a split-K
/// whose partitions add into C in order: for bf16 the parallel one, all
/// partitions in one dispatch and then `reduce_partitions_add_f32`; for exact
/// f32 the sequential one, one accumulate dispatch per partition.
fn tn_accum(
    a_km: &Tensor,
    b_kn: &Tensor,
    c: &Tensor,
    (m, n, k): (usize, usize, usize),
    bf16: bool,
) -> Result<(), String> {
    let rt = a_km.runtime();
    if bf16 {
        let (a, b) = (ensure_bf16(a_km)?, ensure_bf16(b_kn)?);
        if prefer_tn_splitk(m, n, k) {
            let k_tile = tn_par_bf16_k_tile(m, n, k);
            return splitk_par(&a, &b, c, (m, n, k), k_tile, SplitKPar::Bf16, true, "tn_accum");
        }
        let pipeline = rt.pipeline("matmul2d_tensorops_tn_accum_bf16_f32")?;
        return dispatch_tensorops_accum(rt, &pipeline, &a, &b, c, m, n, k, TILE_COOP_ACCUM);
    }
    if prefer_tn_splitk(m, n, k) {
        return gemm_tn_splitk_f32_opts(a_km, b_kn, c, k, /*zero_first=*/ false);
    }
    let pipeline = rt.pipeline("matmul2d_tensorops_tn_accum_f32")?;
    dispatch_tensorops_accum(rt, &pipeline, a_km, b_kn, c, m, n, k, TILE_F32)
}

/// `C += A[M,K] @ B[N,K]^T` on the accumulate kernels, as [`tn_accum`].
fn nt_accum(
    a_mk: &Tensor,
    b_nk: &Tensor,
    c: &Tensor,
    (m, n, k): (usize, usize, usize),
    bf16: bool,
) -> Result<(), String> {
    let rt = a_mk.runtime();
    if bf16 {
        let (a, b) = (ensure_bf16(a_mk)?, ensure_bf16(b_nk)?);
        let pipeline = rt.pipeline("matmul2d_tensorops_nt_accum_bf16_f32")?;
        return dispatch_tensorops_accum(rt, &pipeline, &a, &b, c, m, n, k, TILE_COOP_ACCUM);
    }
    let pipeline = rt.pipeline("matmul2d_tensorops_nt_accum_f32")?;
    dispatch_tensorops_accum(rt, &pipeline, a_mk, b_nk, c, m, n, k, TILE_F32)
}

/// `C += A[M,K] @ B[K,N]`, C not zeroed: exact f32 on the NN accumulate
/// kernel (or the NN split-K's partitions without their zero, on the shapes
/// [`gemm`] splits), bf16 on the cooperative epilogue with `beta = 1`, which
/// adds the f32 product to C once. Validation is the caller's.
fn nn_accum(a: &Tensor, b: &Tensor, c: &Tensor, (m, n, k): (usize, usize, usize), bf16: bool) -> Result<(), String> {
    let rt = a.runtime();
    if bf16 {
        let epi = Epilogue {
            beta: 1.0,
            ..Epilogue::default()
        };
        return run_gemm_epilogue(
            &*ensure_bf16(a)?,
            &*ensure_bf16(b)?,
            c,
            GemmBackend::TensorOps,
            epi,
            None,
        );
    }
    if let Some(k_tile) = nn_splitk_k_tile(m, n, k) {
        let pipeline = rt.pipeline("matmul2d_tensorops_nn_splitk_f32")?;
        return dispatch_k_partitions(
            rt,
            &pipeline,
            a,
            b,
            c,
            (m, n, k),
            TILE_F32,
            k_tile,
            /*zero_first=*/ false,
        );
    }
    let pipeline = rt.pipeline("matmul2d_tensorops_nn_accum_f32")?;
    dispatch_tensorops_accum(rt, &pipeline, a, b, c, m, n, k, TILE_F32)
}

/// `C += A[K,M]^T @ B[K,N]` (TN accumulate), C not zeroed, on the accumulate
/// kernels: [`GemmOperands::tn_acc`] with the operands the runtime's
/// [`PrecisionMode`] picks — bf16 under `PrecisionMode::Bf16` (f32 operands
/// rounded first), exact f32 otherwise.
///
/// These are the kernels training has used through [`GemmOperands`] since the
/// accumulate kernels lost their opt-in flags (`TESSL_GEMM_ACCUM`,
/// `TESSL_GEMM_ACCUM_DX`, read until 2026-10-10). Until then this entry
/// computed the product into a temporary and added it unless a flag was set;
/// the rounding now matches [`GemmOperands`]' instead (see its `nn_acc`).
/// The simdgroup backend has no accumulate kernel, so it keeps the temporary
/// (`simdgroup_accum`): it is [`select_backend`]'s pick on a GPU without
/// TensorOps.
pub fn gemm_tn_accum_train(a_km: &Tensor, b_kn: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    const WHAT: &str = "gemm_tn_accum_train";
    let bf16 = use_bf16_gemm(a_km.runtime(), backend);
    let dims = validate_gemm(a_km, b_kn, c, Layout::TN, bf16, WHAT)?;
    if backend == GemmBackend::Simdgroup {
        return simdgroup_accum(c, dims, |tmp| gemm_tn_train(a_km, b_kn, tmp, backend));
    }
    accum_train_lane(a_km.runtime(), c, bf16, WHAT)?;
    tn_accum(a_km, b_kn, c, dims, bf16)
}

/// `C += A[M,K] @ B[N,K]^T` (NT accumulate), C not zeroed: [`GemmOperands::nt_acc`]
/// on the runtime's precision, as [`gemm_tn_accum_train`].
pub fn gemm_nt_accum_train(a_mk: &Tensor, b_nk: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    const WHAT: &str = "gemm_nt_accum_train";
    let bf16 = use_bf16_gemm(a_mk.runtime(), backend);
    let dims = validate_gemm(a_mk, b_nk, c, Layout::NT, bf16, WHAT)?;
    if backend == GemmBackend::Simdgroup {
        return simdgroup_accum(c, dims, |tmp| gemm_nt_train(a_mk, b_nk, tmp, backend));
    }
    accum_train_lane(a_mk.runtime(), c, bf16, WHAT)?;
    nt_accum(a_mk, b_nk, c, dims, bf16)
}

/// The `*_accum_train` TensorOps lanes' preconditions: a device that has
/// TensorOps, and for bf16 an f32 C. Relaxed precision is not refused, as it
/// is by [`GemmOperands::ExactF32`]: the TN and NT kernels have no relaxed
/// form, so [`gemm_tn_train`] and [`gemm_nt_train`] run exact under it too.
fn accum_train_lane(rt: &GpuRuntime, c: &Tensor, bf16: bool, what: &str) -> Result<(), String> {
    if !rt.has_tensorops() {
        return Err(format!(
            "{what}: the TensorOps backend is unavailable on this device; pass select_backend's pick"
        ));
    }
    if bf16 {
        check_bf16_lane(rt, c, what)?;
    }
    Ok(())
}

/// The simdgroup backend's `C += product`: it has no accumulate kernel, so
/// `product` writes a temporary that `add_inplace_f32` adds into C. On a GPU
/// without TensorOps this is the only route; the TensorOps lanes accumulate
/// in the kernel instead. `dims` are the validated (M, N, K).
fn simdgroup_accum(
    c: &Tensor,
    (m, n, _): (usize, usize, usize),
    product: impl FnOnce(&Tensor) -> Result<(), String>,
) -> Result<(), String> {
    let rt = c.runtime();
    let tmp = rt.alloc_temp_f32(&[m, n])?;
    product(&tmp)?;
    let p = rt.pipeline("add_inplace_f32")?;
    crate::dispatch::dispatch_1d(rt, &p, c.numel(), |bnd| {
        crate::dispatch::set_tensor(bnd, c, 0);
        crate::dispatch::set_tensor(bnd, &tmp, 1);
        crate::dispatch::set_u32(bnd, c.numel() as u32, 2);
    })
}

/// Prefer bf16 / relaxed GEMM per runtime precision policy.
pub fn gemm_auto(a: &Tensor, b: &Tensor, c: &Tensor, backend: GemmBackend) -> Result<(), String> {
    gemm_train(a, b, c, backend)
}

pub(crate) fn threads_per_tg(pipeline: &ProtocolObject<dyn MTLComputePipelineState>, tile: TileGeom) -> usize {
    let width = pipeline.threadExecutionWidth();
    width * tile.simdgroups
}

fn threadgroup_geometry_simdgroup(
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    m: usize,
    n: usize,
) -> (usize, usize, usize) {
    let width = pipeline.threadExecutionWidth();
    let tg_w = n.div_ceil(16);
    let tg_h = m.div_ceil(16);
    (tg_w, tg_h, width * 4)
}

/// CPU reference GEMM for tests.
pub fn gemm_f32_cpu(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuRuntime;
    use std::sync::Arc;

    /// TensorOps is a hard requirement, not an optional extra: tessl is
    /// Apple-silicon-only and its README requires Neural Accelerators, so a
    /// metallib without `matmul2d_tensorops_f32` is a broken build, not a
    /// configuration to tolerate. These tests used to `return` silently when the
    /// probe came back false, which made "skipped" and "passed" print the same
    /// `ok` — the entire TensorOps half of the suite could stop running without
    /// a single red line. Assert instead, the way `stress_tests` already does.
    fn tensorops_runtime() -> Arc<GpuRuntime> {
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        assert!(
            rt.has_tensorops(),
            "matmul2d_tensorops_f32 missing from the metallib on device {}: \
             tessl requires Neural Accelerators, so this is a broken build \
             (rebuild kernels via build.rs), not a testable configuration",
            rt.device_name()
        );
        rt
    }

    /// Same rule one level down: a metallib that loaded but lacks the specific
    /// kernel a test drives means build.rs emitted a stale or partial kernel
    /// set. That must fail, not vacuously pass.
    fn require_pipeline(rt: &GpuRuntime, name: &str) {
        assert!(
            rt.pipeline(name).is_ok(),
            "kernel {name} missing from the metallib; rebuild it rather than \
             letting the test that covers it report `ok` without running"
        );
    }

    fn max_abs_err(got: &[f32], exp: &[f32]) -> f32 {
        assert_eq!(got.len(), exp.len(), "parity length mismatch");
        assert!(got.iter().chain(exp).all(|x| x.is_finite()), "nonfinite parity input");
        got.iter()
            .zip(exp.iter())
            .map(|(g, e)| (g - e).abs())
            .fold(0.0f32, f32::max)
    }

    /// Which exact-f32 NN shapes take K partitions. The two shapes
    /// `tests/gemm_ragged_shapes.rs` checks on the GPU must route here, or that
    /// test covers the single-dispatch kernel instead.
    #[test]
    fn long_k_nn_with_a_large_b_takes_k_partitions() {
        // LM-head input gradient at nanolab and at Lappi's vocabulary.
        assert_eq!(nn_splitk_k_tile(4096, 768, 50_304), Some(2560));
        assert_eq!(nn_splitk_k_tile(4096, 768, 248_320), Some(2560));
        // The GPU test's shapes: a short last partition each.
        assert_eq!(nn_splitk_k_tile(40, 520, 16_200), Some(3840));
        assert_eq!(nn_splitk_k_tile(33, 768, 11_008), Some(2560));
        // Transformer widths, a B that fits in cache, one tile row, or K
        // shorter than four partitions keep the single dispatch.
        for (m, n, k) in [
            (4096, 768, 2048),
            (4096, 2304, 768),
            (4096, 768, 8192),
            (32, 768, 50_304),
            (4096, 768, 10_239),
            (4096, 0, 50_304),
            (4096, 1 << 22, 4),
        ] {
            assert_eq!(nn_splitk_k_tile(m, n, k), None, "{m}x{n}x{k}");
        }
    }

    /// A TN whose C has few tiles over a long K takes the parallel
    /// K-partitions; the shapes `tests/gemm_ragged_shapes.rs` checks on the
    /// GPU through the router must route here.
    #[test]
    fn few_tile_long_k_tn_takes_parallel_partitions() {
        // The per-head gate weight gradient (12 heads, d 768, 4096 rows), at
        // shorter and longer K, and the swept shapes up to 96 tiles.
        assert_eq!(tn_par_k_tile(12, 768, 4096), Some(256));
        assert_eq!(tn_par_k_tile(12, 768, 1024), Some(256));
        assert_eq!(tn_par_k_tile(12, 768, 16_384), Some(512));
        assert_eq!(tn_par_k_tile(40, 520, 9000), Some(512));
        assert_eq!(tn_par_k_tile(64, 1024, 4096), Some(512));
        assert_eq!(tn_par_k_tile(128, 768, 4096), Some(512));
        // The GPU test's ragged shape: 12 partitions, the last 184 long.
        assert_eq!(tn_par_k_tile(13, 520, 3000), Some(256));
        // Two partitions is the least that routes.
        assert_eq!(tn_par_k_tile(12, 768, 257), Some(256));
        // Shapes the sequential split-K took before (`prefer_tn_splitk`):
        // attention dW, MLP dW, and the shorter K.
        assert_eq!(tn_par_k_tile(128, 128, 4096), Some(256));
        assert_eq!(tn_par_k_tile(128, 384, 4096), Some(256));
        assert_eq!(tn_par_k_tile(64, 64, 4096), Some(256));
        assert_eq!(tn_par_k_tile(128, 128, 2048), Some(256));
        // Every routed width keeps the scratch under the cap, including
        // all of the sequential lane's old domain.
        for m in (1..=384).step_by(31) {
            for n in (1..=384).step_by(29) {
                for k in [2, 257, 2048, 4096, 50_304, 1 << 20] {
                    if let Some(k_tile) = tn_par_k_tile(m, n, k) {
                        let scratch = k.div_ceil(k_tile) * (m * n).div_ceil(4) * 4;
                        assert!(scratch <= TN_PAR_MAX_SCRATCH, "({m}, {n}, {k}) at {k_tile}: {scratch}");
                    }
                }
            }
        }
        for (m, n, k) in [
            // 128 tiles or more keep the single dispatch.
            (96, 2048, 4096),
            (128, 1024, 4096),
            // One partition.
            (12, 768, 256),
            // Empty.
            (0, 768, 4096),
            (12, 0, 4096),
        ] {
            assert_eq!(tn_par_k_tile(m, n, k), None, "{m}x{n}x{k}");
        }
    }

    /// The bf16 parallel split-K's width at the gated dW shapes, where
    /// bench/results/splitk_par_bf16_m5pro.txt measured the best of 256, 512
    /// and 1024: the widest that keeps at least 32 threadgroups of 64x64
    /// tiles. Every gated width keeps the scratch under the cap and each
    /// partition's start 16-byte aligned.
    #[test]
    fn bf16_parallel_split_k_width_follows_the_threadgroup_count() {
        assert_eq!(tn_par_bf16_k_tile(128, 128, 4096), 512);
        assert_eq!(tn_par_bf16_k_tile(128, 384, 4096), 1024);
        assert_eq!(tn_par_bf16_k_tile(384, 128, 4096), 1024);
        assert_eq!(tn_par_bf16_k_tile(128, 384, 32_768), 1024);
        assert_eq!(tn_par_bf16_k_tile(128, 128, 2048), 256);
        assert_eq!(tn_par_bf16_k_tile(64, 64, 8192), 256);
        for m in (1..=384).step_by(31) {
            for n in (1..=384).step_by(29) {
                for k in [2048, 4096, 50_304, 1 << 20, 1 << 22] {
                    if !prefer_tn_splitk(m, n, k) {
                        continue;
                    }
                    let k_tile = tn_par_bf16_k_tile(m, n, k);
                    let scratch = k.div_ceil(k_tile) * (m * n).div_ceil(4) * 4;
                    assert!(scratch <= TN_PAR_MAX_SCRATCH, "({m}, {n}, {k}) at {k_tile}: {scratch}");
                    assert!(k_tile.is_multiple_of(4) && k_tile >= 256, "({m}, {n}, {k}): {k_tile}");
                }
            }
        }
    }

    #[test]
    fn parity_metric_rejects_nonfinite_and_length_mismatch() {
        for (got, expected) in [
            (vec![f32::NAN], vec![0.0]),
            (vec![f32::INFINITY], vec![f32::INFINITY]),
            (vec![0.0], vec![0.0, 1.0]),
        ] {
            assert!(std::panic::catch_unwind(|| max_abs_err(&got, &expected)).is_err());
        }
    }

    fn run_case(m: usize, n: usize, k: usize, backend: GemmBackend) {
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        eprintln!(
            "device={} encode=Metal4 tensorops={} backend={:?}",
            rt.device_name(),
            rt.has_tensorops(),
            backend
        );

        let mut a_host = vec![0.0f32; m * k];
        let mut b_host = vec![0.0f32; k * n];
        for (i, slot) in a_host.iter_mut().enumerate() {
            *slot = ((i % 17) as f32) * 0.1 - 0.8;
        }
        for (i, slot) in b_host.iter_mut().enumerate() {
            *slot = ((i % 13) as f32) * 0.07 - 0.4;
        }
        let expected = gemm_f32_cpu(&a_host, &b_host, m, n, k);

        let a = rt.alloc_tensor_f32(&[m, k]).unwrap();
        let b = rt.alloc_tensor_f32(&[k, n]).unwrap();
        let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
        a.buffer.write_f32(&a_host);
        b.buffer.write_f32(&b_host);

        gemm_f32(&a, &b, &c, backend).unwrap();
        rt.synchronize().unwrap();
        let got = c.buffer.read_f32();
        let err = max_abs_err(&got, &expected);
        assert!(err < 1e-4, "GEMM {m}x{k}@{k}x{n} backend={backend:?} max_abs_err={err}");
    }

    #[test]
    fn gemm_simdgroup_16() {
        run_case(16, 16, 16, GemmBackend::Simdgroup);
    }

    #[test]
    fn gemm_simdgroup_32() {
        run_case(32, 32, 32, GemmBackend::Simdgroup);
    }

    #[test]
    fn gemm_auto_small() {
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        let backend = select_backend(&rt);
        let dim = if backend == GemmBackend::TensorOps { 32 } else { 16 };
        run_case(dim, dim, dim, backend);
    }

    #[test]
    fn gemm_tensorops_32() {
        tensorops_runtime();
        run_case(32, 32, 64, GemmBackend::TensorOps);
        run_case(64, 32, 32, GemmBackend::TensorOps);
    }

    #[test]
    fn gemm_bf16_tensorops() {
        let rt = tensorops_runtime();
        rt.set_precision(crate::runtime::PrecisionMode::Bf16);
        let m = 32usize;
        let n = 32usize;
        let k = 64usize;
        let mut a_f = vec![0.0f32; m * k];
        let mut b_f = vec![0.0f32; k * n];
        for (i, slot) in a_f.iter_mut().enumerate() {
            *slot = ((i % 17) as f32) * 0.1 - 0.8;
        }
        for (i, slot) in b_f.iter_mut().enumerate() {
            *slot = ((i % 13) as f32) * 0.07 - 0.4;
        }
        let expected = gemm_f32_cpu(&a_f, &b_f, m, n, k);
        let a = rt.alloc_tensor_bf16(&[m, k]).unwrap();
        let b = rt.alloc_tensor_bf16(&[k, n]).unwrap();
        let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
        a.buffer.write_bf16_bits(&crate::tensor::f32_slice_to_bf16(&a_f));
        b.buffer.write_bf16_bits(&crate::tensor::f32_slice_to_bf16(&b_f));
        gemm(&a, &b, &c, GemmBackend::TensorOps).unwrap();
        rt.synchronize().unwrap();
        let got = c.buffer.read_f32();
        let err = max_abs_err(&got, &expected);
        // bf16 rounding — looser than f32
        assert!(err < 2e-2, "bf16 GEMM max_abs_err={err}");
    }

    /// Phase H: `gemm_train` under Bf16 casts f32 masters → bf16 TensorOps.
    #[test]
    fn gemm_train_bf16_casts_f32_operands() {
        let rt = tensorops_runtime();
        rt.set_precision(PrecisionMode::Bf16);
        let m = 32usize;
        let n = 32usize;
        let k = 64usize;
        let mut a_f = vec![0.0f32; m * k];
        let mut b_f = vec![0.0f32; k * n];
        for (i, slot) in a_f.iter_mut().enumerate() {
            *slot = ((i % 17) as f32) * 0.1 - 0.8;
        }
        for (i, slot) in b_f.iter_mut().enumerate() {
            *slot = ((i % 13) as f32) * 0.07 - 0.4;
        }
        let expected = gemm_f32_cpu(&a_f, &b_f, m, n, k);
        let a = rt.alloc_tensor_f32(&[m, k]).unwrap();
        let b = rt.alloc_tensor_f32(&[k, n]).unwrap();
        let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
        a.buffer.write_f32(&a_f);
        b.buffer.write_f32(&b_f);
        gemm_train(&a, &b, &c, GemmBackend::TensorOps).unwrap();
        rt.synchronize().unwrap();
        let got = c.buffer.read_f32();
        let err = max_abs_err(&got, &expected);
        assert!(err < 2e-2, "gemm_train bf16 max_abs_err={err}");
    }

    /// Phase H bridge: `relaxed_precision` numerics vs exact f32 / CPU.
    /// Kept behind a flag for train; documents whether 1e-5 goldens survive.
    #[test]
    fn gemm_relaxed_precision_numerics() {
        let rt = tensorops_runtime();
        // Phase H kernel: present in every metallib build.rs currently emits.
        require_pipeline(&rt, "matmul2d_tensorops_f32_relaxed");
        let m = 64usize;
        let n = 64usize;
        let k = 128usize;
        let mut a_f = vec![0.0f32; m * k];
        let mut b_f = vec![0.0f32; k * n];
        for (i, slot) in a_f.iter_mut().enumerate() {
            *slot = ((i % 17) as f32) * 0.1 - 0.8;
        }
        for (i, slot) in b_f.iter_mut().enumerate() {
            *slot = ((i % 13) as f32) * 0.07 - 0.4;
        }
        let expected = gemm_f32_cpu(&a_f, &b_f, m, n, k);

        let a = rt.alloc_tensor_f32(&[m, k]).unwrap();
        let b = rt.alloc_tensor_f32(&[k, n]).unwrap();
        let c_exact = rt.alloc_tensor_f32(&[m, n]).unwrap();
        let c_relax = rt.alloc_tensor_f32(&[m, n]).unwrap();
        a.buffer.write_f32(&a_f);
        b.buffer.write_f32(&b_f);

        rt.set_precision(PrecisionMode::F32);
        rt.set_relaxed_precision(false);
        gemm_f32(&a, &b, &c_exact, GemmBackend::TensorOps).unwrap();
        rt.set_relaxed_precision(true);
        gemm_f32(&a, &b, &c_relax, GemmBackend::TensorOps).unwrap();
        rt.synchronize().unwrap();

        let got_exact = c_exact.buffer.read_f32();
        let got_relax = c_relax.buffer.read_f32();
        let err_exact = max_abs_err(&got_exact, &expected);
        let err_relax = max_abs_err(&got_relax, &expected);
        let err_vs_exact = max_abs_err(&got_relax, &got_exact);
        eprintln!(
            "relaxed_precision: err_vs_cpu_exact={err_exact:.3e} err_vs_cpu_relax={err_relax:.3e} \
             err_relax_vs_exact={err_vs_exact:.3e}"
        );
        assert!(err_exact < 1e-4, "exact f32 GEMM drifted: {err_exact}");
        // Smoke: relaxed must be finite and within a generous bound (tf32-class).
        assert!(err_relax < 5e-2, "relaxed GEMM too far from CPU: {err_relax}");
        // Document 1e-5 golden gate: if this fails, keep --tf32 off for parity.
        if err_relax >= 1e-5 {
            eprintln!(
                "NOTE: relaxed_precision breaks 1e-5 golden atol (err={err_relax:.3e}); \
                 leave flag off for f32 parity / enable only for throughput experiments"
            );
        } else {
            eprintln!("relaxed_precision within 1e-5 of CPU on this shape");
        }
        rt.set_relaxed_precision(false);
    }

    #[test]
    fn gemm_train_bf16_awkward_k() {
        // sota shapes: bigram_dim=48, ve_dim=24 — must not NaN under bf16 TensorOps.
        let rt = tensorops_runtime();
        rt.set_precision(PrecisionMode::Bf16);
        for (m, n, k) in [(64usize, 128usize, 48usize), (64, 128, 24), (4096, 128, 48)] {
            let mut a_f = vec![0.0f32; m * k];
            let mut b_f = vec![0.0f32; k * n];
            for (i, slot) in a_f.iter_mut().enumerate() {
                *slot = ((i % 17) as f32) * 0.01 - 0.08;
            }
            for (i, slot) in b_f.iter_mut().enumerate() {
                *slot = ((i % 13) as f32) * 0.007 - 0.04;
            }
            let expected = gemm_f32_cpu(&a_f, &b_f, m, n, k);
            let a = rt.alloc_tensor_f32(&[m, k]).unwrap();
            let b = rt.alloc_tensor_f32(&[k, n]).unwrap();
            let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
            a.buffer.write_f32(&a_f);
            b.buffer.write_f32(&b_f);
            gemm_train(&a, &b, &c, GemmBackend::TensorOps).unwrap();
            rt.synchronize().unwrap();
            let got = c.buffer.read_f32();
            let n_bad = got.iter().filter(|x| !x.is_finite()).count();
            let err = max_abs_err(&got, &expected);
            eprintln!("bf16 awkward {m}x{k}@{k}x{n}: nonfinite={n_bad} err={err:.3e}");
            assert_eq!(n_bad, 0, "NaN/Inf in bf16 GEMM {m}x{k}@{k}x{n}");
            assert!(err < 5e-2, "bf16 awkward K err={err}");
        }
    }

    #[test]
    fn gemm_tn_nt_bf16_train_smoke() {
        let rt = tensorops_runtime();
        require_pipeline(&rt, "matmul2d_tensorops_tn_bf16_f32");
        rt.set_precision(PrecisionMode::Bf16);
        let m = 32usize;
        let n = 32usize;
        let k = 64usize;
        // TN: A[K,M], B[K,N] → C[M,N]
        let mut a_km = vec![0.0f32; k * m];
        let mut b_kn = vec![0.0f32; k * n];
        for (i, slot) in a_km.iter_mut().enumerate() {
            *slot = ((i % 11) as f32) * 0.05 - 0.2;
        }
        for (i, slot) in b_kn.iter_mut().enumerate() {
            *slot = ((i % 7) as f32) * 0.04 - 0.1;
        }
        // CPU: C = A^T @ B
        let mut a_mk = vec![0.0f32; m * k];
        for i in 0..k {
            for j in 0..m {
                a_mk[j * k + i] = a_km[i * m + j];
            }
        }
        let exp_tn = gemm_f32_cpu(&a_mk, &b_kn, m, n, k);
        let a_t = rt.alloc_tensor_f32(&[k, m]).unwrap();
        let b_t = rt.alloc_tensor_f32(&[k, n]).unwrap();
        let c_tn = rt.alloc_tensor_f32(&[m, n]).unwrap();
        a_t.buffer.write_f32(&a_km);
        b_t.buffer.write_f32(&b_kn);
        gemm_tn_train(&a_t, &b_t, &c_tn, GemmBackend::TensorOps).unwrap();

        // NT: A[M,K], B[N,K] → C[M,N]
        let mut b_nk = vec![0.0f32; n * k];
        for i in 0..n {
            for j in 0..k {
                b_nk[i * k + j] = b_kn[j * n + i];
            }
        }
        let mut b_kn_from_nk = vec![0.0f32; k * n];
        for i in 0..n {
            for j in 0..k {
                b_kn_from_nk[j * n + i] = b_nk[i * k + j];
            }
        }
        let exp_nt = gemm_f32_cpu(&a_mk, &b_kn_from_nk, m, n, k);
        let a_n = rt.alloc_tensor_f32(&[m, k]).unwrap();
        let b_n = rt.alloc_tensor_f32(&[n, k]).unwrap();
        let c_nt = rt.alloc_tensor_f32(&[m, n]).unwrap();
        a_n.buffer.write_f32(&a_mk);
        b_n.buffer.write_f32(&b_nk);
        gemm_nt_train(&a_n, &b_n, &c_nt, GemmBackend::TensorOps).unwrap();
        rt.synchronize().unwrap();

        let err_tn = max_abs_err(&c_tn.buffer.read_f32(), &exp_tn);
        let err_nt = max_abs_err(&c_nt.buffer.read_f32(), &exp_nt);
        assert!(err_tn < 2e-2, "tn bf16 err={err_tn}");
        assert!(err_nt < 2e-2, "nt bf16 err={err_nt}");
    }

    fn gemm_tn_cpu(a_km: &[f32], b_kn: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut a_mk = vec![0.0f32; m * k];
        for i in 0..k {
            for j in 0..m {
                a_mk[j * k + i] = a_km[i * m + j];
            }
        }
        gemm_f32_cpu(&a_mk, b_kn, m, n, k)
    }

    fn gemm_nt_cpu(a_mk: &[f32], b_nk: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut b_kn = vec![0.0f32; k * n];
        for i in 0..n {
            for j in 0..k {
                b_kn[j * n + i] = b_nk[i * k + j];
            }
        }
        gemm_f32_cpu(a_mk, &b_kn, m, n, k)
    }

    #[test]
    fn gemm_tn_nt_tensorops_descriptors() {
        let rt = tensorops_runtime();
        for (m, n, k) in [(32usize, 32, 64), (64, 128, 128), (128, 128, 256)] {
            let mut a_km = vec![0.0f32; k * m];
            let mut b_kn = vec![0.0f32; k * n];
            for (i, slot) in a_km.iter_mut().enumerate() {
                *slot = ((i % 11) as f32) * 0.05 - 0.2;
            }
            for (i, slot) in b_kn.iter_mut().enumerate() {
                *slot = ((i % 7) as f32) * 0.04 - 0.1;
            }
            let exp = gemm_tn_cpu(&a_km, &b_kn, m, n, k);
            let a = rt.alloc_tensor_f32(&[k, m]).unwrap();
            let b = rt.alloc_tensor_f32(&[k, n]).unwrap();
            let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
            a.buffer.write_f32(&a_km);
            b.buffer.write_f32(&b_kn);
            gemm_tn_f32(&a, &b, &c, GemmBackend::TensorOps).unwrap();
            rt.synchronize().unwrap();
            let err = max_abs_err(&c.buffer.read_f32(), &exp);
            assert!(err < 1e-4, "TN desc {m}x{k}^T@{k}x{n} err={err}");

            let mut a_mk = vec![0.0f32; m * k];
            let mut b_nk = vec![0.0f32; n * k];
            for i in 0..m {
                for j in 0..k {
                    a_mk[i * k + j] = ((i * k + j) % 13) as f32 * 0.03 - 0.15;
                }
            }
            for i in 0..n {
                for j in 0..k {
                    b_nk[i * k + j] = ((i * k + j) % 17) as f32 * 0.02 - 0.1;
                }
            }
            let exp_nt = gemm_nt_cpu(&a_mk, &b_nk, m, n, k);
            let a2 = rt.alloc_tensor_f32(&[m, k]).unwrap();
            let b2 = rt.alloc_tensor_f32(&[n, k]).unwrap();
            let c2 = rt.alloc_tensor_f32(&[m, n]).unwrap();
            a2.buffer.write_f32(&a_mk);
            b2.buffer.write_f32(&b_nk);
            gemm_nt_f32(&a2, &b2, &c2, GemmBackend::TensorOps).unwrap();
            rt.synchronize().unwrap();
            let err_nt = max_abs_err(&c2.buffer.read_f32(), &exp_nt);
            assert!(err_nt < 1e-4, "NT desc {m}x{k}@{n}x{k}^T err={err_nt}");
        }
    }

    #[test]
    fn gemm_tn_splitk_tall_dw_shape() {
        let rt = tensorops_runtime();
        // dW-shaped: M=N=128, K=4096 (BT).
        let m = 128usize;
        let n = 128usize;
        let k = 4096usize;
        let mut a_km = vec![0.0f32; k * m];
        let mut b_kn = vec![0.0f32; k * n];
        for (i, slot) in a_km.iter_mut().enumerate() {
            *slot = ((i % 19) as f32) * 0.01 - 0.08;
        }
        for (i, slot) in b_kn.iter_mut().enumerate() {
            *slot = ((i % 23) as f32) * 0.008 - 0.05;
        }
        let exp = gemm_tn_cpu(&a_km, &b_kn, m, n, k);
        let a = rt.alloc_tensor_f32(&[k, m]).unwrap();
        let b = rt.alloc_tensor_f32(&[k, n]).unwrap();
        let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
        a.buffer.write_f32(&a_km);
        b.buffer.write_f32(&b_kn);
        assert!(prefer_tn_splitk(m, n, k));
        gemm_tn_f32(&a, &b, &c, GemmBackend::TensorOps).unwrap();
        rt.synchronize().unwrap();
        let err = max_abs_err(&c.buffer.read_f32(), &exp);
        assert!(err < 1e-3, "split-K TN dW shape err={err}");
    }

    #[test]
    fn gemm_tn_splitk_mlp_dw_shape() {
        let rt = tensorops_runtime();
        // MLP-up dW: M=128, N=384, K=4096
        let m = 128usize;
        let n = 384usize;
        let k = 4096usize;
        assert!(prefer_tn_splitk(m, n, k));
        let mut a_km = vec![0.0f32; k * m];
        let mut b_kn = vec![0.0f32; k * n];
        for (i, slot) in a_km.iter_mut().enumerate() {
            *slot = ((i % 19) as f32) * 0.01 - 0.08;
        }
        for (i, slot) in b_kn.iter_mut().enumerate() {
            *slot = ((i % 23) as f32) * 0.008 - 0.05;
        }
        let exp = gemm_tn_cpu(&a_km, &b_kn, m, n, k);
        let a = rt.alloc_tensor_f32(&[k, m]).unwrap();
        let b = rt.alloc_tensor_f32(&[k, n]).unwrap();
        let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
        a.buffer.write_f32(&a_km);
        b.buffer.write_f32(&b_kn);
        gemm_tn_f32(&a, &b, &c, GemmBackend::TensorOps).unwrap();
        rt.synchronize().unwrap();
        let err = max_abs_err(&c.buffer.read_f32(), &exp);
        assert!(err < 1e-3, "MLP-up split-K TN err={err}");
    }
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    type Launch = fn(&Tensor, &Tensor, &Tensor, GemmBackend) -> Result<(), String>;
    const LAUNCHES: &[Launch] = &[
        gemm,
        gemm_train,
        gemm_tn_f32,
        gemm_nt_f32,
        gemm_tn_train,
        gemm_nt_train,
        gemm_tn_accum_train,
        gemm_nt_accum_train,
    ];

    #[test]
    fn rejects_invalid_metadata_and_mixed_runtimes() {
        let rt = GpuRuntime::new().unwrap();
        let other = GpuRuntime::new().unwrap();
        let a = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let b = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let c = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let foreign = other.alloc_tensor_f32(&[16, 16]).unwrap();
        let mut cases = Vec::new();
        for (shape, offset, dtype) in [
            (vec![0, 16], 0, DType::F32),
            (vec![16, 16], 1, DType::F32),
            (vec![16, 16], 4, DType::F32),
            (vec![usize::MAX, usize::MAX], 0, DType::F32),
            (vec![16, 16], 0, DType::BF16),
            (vec![16, 15], 0, DType::F32),
        ] {
            let mut bad = c.clone();
            bad.shape = shape;
            bad.byte_offset = offset;
            bad.dtype = dtype;
            cases.push(bad);
        }
        for precision in [PrecisionMode::F32, PrecisionMode::Bf16] {
            rt.set_precision(precision);
            for launch in LAUNCHES {
                for bad in &cases {
                    assert!(launch(&a, &b, bad, GemmBackend::TensorOps).is_err());
                }
                assert!(launch(&a, &foreign, &c, GemmBackend::TensorOps).is_err());
                // A mismatched inner dimension must fail before any bf16 cast.
                let bad_b = b.view(&[16, 15], 0);
                assert!(launch(&a, &bad_b, &c, GemmBackend::TensorOps).is_err());
            }
        }
        assert_eq!(rt.take_dispatch_count(), 0);
    }

    #[test]
    fn in_bounds_four_byte_offset_is_refused_as_misaligned() {
        let rt = GpuRuntime::new().unwrap();
        let a = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let b = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        // One f32 of headroom so elem_offset=1 stays inside the bank — this is
        // an alignment probe, not the OOB case already covered above.
        let bank = rt.alloc_tensor_f32(&[16 * 16 + 1]).unwrap();
        let c = bank.view(&[16, 16], 1);
        assert_eq!(c.byte_offset, 4);
        let err = gemm(&a, &b, &c, GemmBackend::Simdgroup).expect_err("offset 4 must fail");
        assert!(
            err.contains("16-byte aligned"),
            "expected 16-byte alignment refusal, got: {err}"
        );
        assert_eq!(rt.take_dispatch_count(), 0);
    }

    #[test]
    fn disjoint_bank_views_work_and_overlap_is_rejected() {
        let rt = GpuRuntime::new().unwrap();
        let bank = rt.alloc_tensor_f32(&[3 * 256]).unwrap();
        bank.buffer.write_f32(&vec![1.0; 3 * 256]);
        let a = bank.view(&[16, 16], 0);
        let b = bank.view(&[16, 16], 256);
        let c = bank.view(&[16, 16], 512);
        for launch in LAUNCHES {
            let overlap = bank.view(&[16, 16], 128);
            assert!(launch(&a, &b, &overlap, GemmBackend::TensorOps).is_err());
        }
        rt.take_dispatch_count();
        gemm(&a, &b, &c, GemmBackend::Simdgroup).unwrap();
        rt.synchronize().unwrap();
        assert_eq!(rt.take_dispatch_count(), 1, "simdgroup must not pre-zero C");
        let got = bank.buffer.read_f32();
        assert!(got[..512].iter().all(|&x| x == 1.0));
        assert!(got[512..].iter().all(|&x| x == 16.0));
    }

    #[test]
    fn transpose_edges_precision_and_accumulation() {
        let rt = GpuRuntime::new().unwrap();
        assert!(rt.has_tensorops(), "TensorOps coverage requires the actual metallib");
        for (m, n, k) in [(1, 3, 1), (17, 31, 9), (33, 65, 129), (17, 31, 2049)] {
            for backend in [GemmBackend::Simdgroup, GemmBackend::TensorOps] {
                for precision in [PrecisionMode::F32, PrecisionMode::Bf16] {
                    rt.set_precision(precision);
                    for (tn, accum) in [(true, false), (false, false), (true, true), (false, true)] {
                        let ashape = if tn { [k, m] } else { [m, k] };
                        let bshape = if tn { [k, n] } else { [n, k] };
                        let av: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 / 16.0 - 0.25).collect();
                        let bv: Vec<f32> = (0..n * k).map(|i| (i % 7) as f32 / 16.0 - 0.125).collect();
                        let a = rt.alloc_tensor_f32(&ashape).unwrap();
                        let b = rt.alloc_tensor_f32(&bshape).unwrap();
                        let bank = rt.alloc_tensor_f32(&[m * n + 32]).unwrap();
                        a.buffer.write_f32(&av);
                        b.buffer.write_f32(&bv);
                        bank.buffer.write_f32(&vec![2.0; m * n + 32]);
                        // 16 elems = 64 bytes, a multiple of the 16-byte
                        // rule every GEMM family shares.
                        let c = bank.view(&[m, n], 16);
                        let launch: Launch = match (tn, accum) {
                            (true, false) => gemm_tn_train,
                            (false, false) => gemm_nt_train,
                            (true, true) => gemm_tn_accum_train,
                            (false, true) => gemm_nt_accum_train,
                        };
                        launch(&a, &b, &c, backend).unwrap();
                        rt.synchronize().unwrap();
                        let got = bank.buffer.read_f32();
                        assert_eq!(&got[..16], &[2.0; 16]);
                        assert_eq!(&got[m * n + 16..], &[2.0; 16]);
                        for row in 0..m {
                            for col in 0..n {
                                let mut expected = if accum { 2.0 } else { 0.0 };
                                for p in 0..k {
                                    expected += av[if tn { p * m + row } else { row * k + p }]
                                        * bv[if tn { p * n + col } else { col * k + p }];
                                }
                                let x = got[16 + row * n + col];
                                assert!(
                                    x.is_finite() && (x - expected).abs() < 1e-4,
                                    "{m}x{n}x{k} {backend:?} {precision:?} TN={tn} accum={accum}: {x} vs {expected}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn casts_reject_dtype_and_shape_before_encoding() {
        let rt = GpuRuntime::new().unwrap();
        let a = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let b = rt.alloc_tensor_bf16(&[256]).unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cast_f32_to_bf16_into(&a, &b)));
        assert!(result.is_ok(), "cast Result API panicked");
        assert!(result.unwrap().is_err());
        assert!(cast_bf16_to_f32(&a).is_err());
        assert!(cast_f32_to_bf16(&b).is_err());
        assert_eq!(rt.take_dispatch_count(), 0);
    }

    #[test]
    fn rejects_bad_rank_without_panicking_or_encoding() {
        let rt = GpuRuntime::new().unwrap();
        let a = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let b = a.deep_copy().unwrap();
        let c = a.deep_copy().unwrap();
        rt.synchronize().unwrap();
        let bad = a.view(&[256], 0);
        for launch in LAUNCHES {
            rt.take_dispatch_count();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                launch(&bad, &b, &c, GemmBackend::TensorOps)
            }));
            assert!(result.is_ok(), "public Result API panicked");
            assert!(result.unwrap().is_err(), "invalid rank accepted");
            assert_eq!(rt.take_dispatch_count(), 0);
        }
    }

    #[test]
    fn rejects_output_alias_before_encoding() {
        let rt = GpuRuntime::new().unwrap();
        let a = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let b = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        for launch in LAUNCHES {
            rt.take_dispatch_count();
            assert!(launch(&a, &b, &a, GemmBackend::TensorOps).is_err());
            assert_eq!(rt.take_dispatch_count(), 0);
        }
    }

    #[test]
    fn rejects_wrong_dtype_on_transpose_paths() {
        let rt = GpuRuntime::new().unwrap();
        let mut a = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let b = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        let c = rt.alloc_tensor_f32(&[16, 16]).unwrap();
        a.dtype = DType::BF16; // backing allocation remains large enough for old buggy path
        assert!(gemm_tn_f32(&a, &b, &c, GemmBackend::TensorOps).is_err());
        assert!(gemm_nt_f32(&a, &b, &c, GemmBackend::TensorOps).is_err());
    }

    #[test]
    fn simdgroup_edges_and_offset_guards() {
        let rt = GpuRuntime::new().unwrap();
        for (m, n, k) in [(1, 1, 1), (7, 9, 3), (16, 16, 16), (17, 31, 9), (33, 65, 129)] {
            let av: Vec<f32> = (0..m * k).map(|i| (i % 13) as f32 / 16.0 - 0.25).collect();
            let bv: Vec<f32> = (0..k * n).map(|i| (i % 7) as f32 / 16.0 - 0.125).collect();
            let a = rt.alloc_tensor_f32(&[m, k]).unwrap();
            let b = rt.alloc_tensor_f32(&[k, n]).unwrap();
            let bank = rt.alloc_tensor_f32(&[m * n + 8]).unwrap();
            a.buffer.write_f32(&av);
            b.buffer.write_f32(&bv);
            let mut poisoned = vec![f32::NAN; m * n + 8];
            poisoned[..4].fill(123.0);
            poisoned[m * n + 4..].fill(123.0);
            bank.buffer.write_f32(&poisoned);
            // 4 elems = 16 bytes: the smallest offset the one GEMM
            // alignment rule accepts, for every family.
            let c = bank.view(&[m, n], 4);
            gemm(&a, &b, &c, GemmBackend::Simdgroup).unwrap();
            rt.synchronize().unwrap();
            let got = bank.buffer.read_f32();
            assert_eq!(&got[..4], &[123.0; 4]);
            assert_eq!(&got[m * n + 4..], &[123.0; 4]);
            let expected = gemm_f32_cpu(&av, &bv, m, n, k);
            for (x, y) in got[4..m * n + 4].iter().zip(expected) {
                assert!(x.is_finite() && (x - y).abs() < 1e-4, "{m}x{n}x{k}: {x} vs {y}");
            }
        }
    }
}

#[cfg(test)]
mod stress_tests {
    //! Randomized + adversarial GEMM stress: every public launch family against
    //! a CPU reference, boundary-biased shapes, poisoned guard zones around C,
    //! bitwise determinism, sampled large-shape parity, and concurrent runtimes.
    //!
    //! Fast versions run in the default suite; `cargo test -- --ignored` runs
    //! the deep fuzz. `STRESS_SEED=<u64>` reruns a failing seed.

    use super::*;
    use crate::runtime::PrecisionMode;
    use crate::tensor::{bf16_bits_to_f32, f32_to_bf16_bits};
    use crate::GpuRuntime;

    /// xorshift64* — deterministic, dependency-free.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed.max(1))
        }
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        /// Uniform in [-0.5, 0.5).
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        }
    }

    /// Tile-boundary-biased dimensions (SM/SN 32/64, simdgroup 16, ±1 edges).
    const EDGE_DIMS: &[usize] = &[
        1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 191, 192, 193,
    ];
    /// K values around BK=128, the split-K k_tile=256, and the split-K gate (2048).
    const EDGE_KS: &[usize] = &[
        1, 3, 16, 31, 63, 96, 127, 128, 129, 255, 256, 257, 383, 511, 2047, 2048, 2049,
    ];

    fn sample_dim(rng: &mut Rng) -> usize {
        if rng.below(2) == 0 {
            EDGE_DIMS[rng.below(EDGE_DIMS.len())]
        } else {
            1 + rng.below(160)
        }
    }

    fn sample_k(rng: &mut Rng) -> usize {
        if rng.below(2) == 0 {
            EDGE_KS[rng.below(EDGE_KS.len())]
        } else {
            1 + rng.below(320)
        }
    }

    fn round_bf16(v: &[f32]) -> Vec<f32> {
        v.iter().map(|&x| bf16_bits_to_f32(f32_to_bf16_bits(x))).collect()
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) enum Family {
        Nn,
        NnRawBf16,
        Tn,
        Nt,
        TnAccum,
        NtAccum,
        NnSimdgroup,
    }
    const FAMILIES: &[Family] = &[
        Family::Nn,
        Family::NnRawBf16,
        Family::Tn,
        Family::Nt,
        Family::TnAccum,
        Family::NtAccum,
        Family::NnSimdgroup,
    ];

    /// Upload `data` (or its bf16 rounding) into a fresh tensor, optionally as
    /// an offset view into a larger bank (exercises byte_offset binding).
    fn upload(rt: &std::sync::Arc<GpuRuntime>, rng: &mut Rng, shape: &[usize], data: &[f32], bf16: bool) -> Tensor {
        let numel: usize = shape.iter().product();
        // Offset in elements so the resulting byte_offset sits on the
        // GEMM_VIEW_ALIGN boundary and no further, for f32 and bf16/f16.
        let align_elems = GEMM_VIEW_ALIGN / if bf16 { 2 } else { 4 };
        let off = if rng.below(3) == 0 { align_elems } else { 0 };
        if bf16 {
            let bank = rt.alloc_tensor_bf16(&[numel + off]).unwrap();
            let mut bits = vec![0u16; numel + off];
            bits[off..].copy_from_slice(&crate::tensor::f32_slice_to_bf16(data));
            bank.buffer.write_bf16_bits(&bits);
            bank.view(shape, off)
        } else {
            let bank = rt.alloc_tensor_f32(&[numel + off]).unwrap();
            let mut host = vec![0.0f32; numel + off];
            host[off..].copy_from_slice(data);
            bank.buffer.write_f32(&host);
            bank.view(shape, off)
        }
    }

    const DEFAULT_STRESS_SEED: u64 = 0x5EED_2026_0830u64;

    /// Strict `STRESS_SEED` parser: accepts non-zero decimal or `0x`/`0X`-prefixed
    /// `u64` hex and rejects empty, zero, signed, whitespace-padded, malformed,
    /// or overflowing input.
    pub(super) fn parse_stress_seed(raw: &str) -> Result<u64, String> {
        if raw.is_empty() {
            return Err("empty seed".to_string());
        }
        let val = if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
            if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("malformed hex seed {raw:?}"));
            }
            u64::from_str_radix(hex, 16).map_err(|e| format!("hex seed {raw:?} overflowed u64: {e}"))?
        } else {
            if !raw.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("malformed decimal seed {raw:?} (prefix hex with 0x)"));
            }
            raw.parse::<u64>()
                .map_err(|e| format!("decimal seed {raw:?} overflowed u64: {e}"))?
        };
        if val == 0 {
            return Err("seed must be non-zero".to_string());
        }
        Ok(val)
    }

    fn stress_seed_from_env() -> u64 {
        match std::env::var("STRESS_SEED") {
            Ok(raw) => parse_stress_seed(&raw).unwrap_or_else(|e| panic!("invalid STRESS_SEED={raw:?}: {e}")),
            Err(std::env::VarError::NotPresent) => DEFAULT_STRESS_SEED,
            Err(e) => panic!("invalid STRESS_SEED: {e}"),
        }
    }

    /// Selectable NN kernels across `nn_coop_kernel`, `nn_f32_route`, and
    /// `dispatch_simdgroup`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum NnKernel {
        CoopWide = 0,
        CoopNarrow = 1,
        F32Single = 2,
        F32SplitK = 3,
        SimdgroupAligned = 4,
        SimdgroupEdges = 5,
    }

    impl NnKernel {
        pub(super) const ALL: [NnKernel; 6] = [
            NnKernel::CoopWide,
            NnKernel::CoopNarrow,
            NnKernel::F32Single,
            NnKernel::F32SplitK,
            NnKernel::SimdgroupAligned,
            NnKernel::SimdgroupEdges,
        ];

        pub(super) fn name(self) -> &'static str {
            match self {
                NnKernel::CoopWide => "matmul2d_tensorops_bf16_f32",
                NnKernel::CoopNarrow => "matmul2d_tensorops_bf16_f32_64x64_sg4",
                NnKernel::F32Single => "matmul2d_tensorops_f32",
                NnKernel::F32SplitK => "gemm_nn_splitk_f32",
                NnKernel::SimdgroupAligned => "matmul_simdgroup_f32",
                NnKernel::SimdgroupEdges => "matmul_simdgroup_edges_f32",
            }
        }
    }

    #[derive(Clone, Debug, Default)]
    pub(super) struct NnCoverage {
        counts: [usize; 6],
        nn_total: usize,
    }

    impl NnCoverage {
        pub(super) fn record(&mut self, kernel: NnKernel) {
            self.counts[kernel as usize] += 1;
            self.nn_total += 1;
        }

        pub(super) fn check_min_fraction(&self, min_fraction: f64) -> Result<(), String> {
            if self.nn_total == 0 {
                return Err("no NN fuzz cases were executed".to_string());
            }
            for k in NnKernel::ALL {
                let count = self.counts[k as usize];
                let frac = count as f64 / self.nn_total as f64;
                if frac < min_fraction {
                    return Err(format!(
                        "selectable NN kernel {} selected in {count}/{} NN cases ({:.2}% < {:.2}%)",
                        k.name(),
                        self.nn_total,
                        frac * 100.0,
                        min_fraction * 100.0
                    ));
                }
            }
            Ok(())
        }

        pub(super) fn summary(&self) -> String {
            NnKernel::ALL
                .iter()
                .map(|&k| {
                    let count = self.counts[k as usize];
                    let pct = if self.nn_total == 0 {
                        0.0
                    } else {
                        count as f64 * 100.0 / self.nn_total as f64
                    };
                    format!("{}={count}({pct:.1}%)", k.name())
                })
                .collect::<Vec<_>>()
                .join(", ")
        }
    }

    pub(super) fn classify_nn_kernel(family: Family, m: usize, n: usize, k: usize, bf16: bool) -> Option<NnKernel> {
        match family {
            Family::NnRawBf16 => Some(if coop_narrow(m, n, CoopElem::Bf16) {
                NnKernel::CoopNarrow
            } else {
                NnKernel::CoopWide
            }),
            Family::Nn if bf16 => Some(if coop_narrow(m, n, CoopElem::Bf16) {
                NnKernel::CoopNarrow
            } else {
                NnKernel::CoopWide
            }),
            Family::Nn => Some(match nn_f32_route(m, n, k, Route::Default) {
                NnF32Route::Single => NnKernel::F32Single,
                NnF32Route::SequentialSplit(_) | NnF32Route::SmallPar(_) => NnKernel::F32SplitK,
            }),
            Family::NnSimdgroup => Some(
                if !m.is_multiple_of(16) || !n.is_multiple_of(16) || !k.is_multiple_of(8) {
                    NnKernel::SimdgroupEdges
                } else {
                    NnKernel::SimdgroupAligned
                },
            ),
            Family::Tn | Family::Nt | Family::TnAccum | Family::NtAccum => None,
        }
    }

    /// Sample `(m, n, k, bf16)` for one fuzz case, combining boundary-biased
    /// `sample_dim`/`sample_k` with targeted regimes so every selectable NN
    /// kernel reliably exceeds the 1% coverage gate.
    fn sample_case_spec(rng: &mut Rng, family: Family) -> (usize, usize, usize, bool) {
        let bf16 = match family {
            Family::NnRawBf16 => true,
            Family::NnSimdgroup => false,
            _ => rng.below(2) == 0,
        };
        let (m, n, mut k, cap_cost) = match family {
            Family::NnRawBf16 | Family::Nn if bf16 && rng.below(5) == 0 => {
                // Wide cooperative bf16 tile (`matmul2d_tensorops_bf16_f32`):
                // requires n > 512, m >= 128, and ceil(m/128)*ceil(n/64) >= 64.
                const WIDE_MS: &[usize] = &[896, 897, 1024, 1025];
                const WIDE_NS: &[usize] = &[640, 641, 704, 768];
                let m = WIDE_MS[rng.below(WIDE_MS.len())];
                let n = WIDE_NS[rng.below(WIDE_NS.len())];
                let k = 1 + rng.below(24);
                (m, n, k, true)
            }
            Family::Nn if !bf16 && rng.below(5) < 2 => {
                // Exact-f32 sequential split-K (`gemm_nn_splitk_f32`):
                // requires m > 32, k * n >= 1 << 23, k >= 4 * k_tile.
                const SPLITK_MS: &[usize] = &[33, 34, 35, 48, 64, 65];
                const SPLITK_NK: &[(usize, usize)] = &[(1024, 8192), (1024, 8193), (2048, 4096), (2048, 4097)];
                let m = SPLITK_MS[rng.below(SPLITK_MS.len())];
                let (n, k) = SPLITK_NK[rng.below(SPLITK_NK.len())];
                (m, n, k, false)
            }
            Family::NnSimdgroup if rng.below(3) == 0 => {
                // Aligned simdgroup kernel (`matmul_simdgroup_f32`):
                // requires m % 16 == 0, n % 16 == 0, k % 8 == 0.
                let m = 16 * (1 + rng.below(10));
                let n = 16 * (1 + rng.below(10));
                let k = 8 * (1 + rng.below(32));
                (m, n, k, true)
            }
            _ => (sample_dim(rng), sample_dim(rng), sample_k(rng), true),
        };
        if cap_cost && m * n * k > 24_000_000 {
            k = (24_000_000 / (m * n)).max(1);
        }
        (m, n, k, bf16)
    }

    /// Cache-friendly ikj CPU reference for large split-K fuzz shapes.
    fn gemm_f32_cpu_ikj(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            let c_row = &mut c[i * n..(i + 1) * n];
            let a_row = &a[i * k..(i + 1) * k];
            for (p, &aip) in a_row.iter().enumerate() {
                let b_row = &b[p * n..(p + 1) * n];
                for (dst, &bpj) in c_row.iter_mut().zip(b_row.iter()) {
                    *dst += aip * bpj;
                }
            }
        }
        c
    }

    pub(super) fn simulate_nn_coverage(seed: u64, cases: usize) -> NnCoverage {
        let mut rng = Rng::new(seed);
        let mut coverage = NnCoverage::default();
        for _ in 0..cases {
            let family = FAMILIES[rng.below(FAMILIES.len())];
            let (m, n, k, bf16) = sample_case_spec(&mut rng, family);
            if let Some(kernel) = classify_nn_kernel(family, m, n, k, bf16) {
                coverage.record(kernel);
            }
        }
        coverage
    }

    /// One randomized case: run the family on GPU, compare against the CPU
    /// reference inside a NaN-poisoned guard bank. Returns observed max error
    /// and the selected NN kernel (if `family` is an NN family).
    fn run_case(
        rt: &std::sync::Arc<GpuRuntime>,
        rng: &mut Rng,
        family: Family,
        seed_note: u64,
    ) -> (f32, Option<NnKernel>) {
        let (m, n, k, bf16) = sample_case_spec(rng, family);
        let nn_kernel = classify_nn_kernel(family, m, n, k, bf16);
        rt.set_precision(if bf16 { PrecisionMode::Bf16 } else { PrecisionMode::F32 });

        let a_host: Vec<f32> = (0..m * k).map(|_| Rng::unit(rng)).collect();
        let b_host: Vec<f32> = (0..n * k).map(|_| Rng::unit(rng)).collect();
        // bf16 paths: reference on the same RNE-rounded values the GPU consumes,
        // so the only remaining divergence is f32 accumulation order.
        let (a_ref, b_ref) = if bf16 {
            (round_bf16(&a_host), round_bf16(&b_host))
        } else {
            (a_host.clone(), b_host.clone())
        };
        let accum = matches!(family, Family::TnAccum | Family::NtAccum);
        let prefill = if accum { 0.25f32 } else { 0.0 };

        let (a_shape, b_shape): (Vec<usize>, Vec<usize>) = match family {
            Family::Nn | Family::NnRawBf16 | Family::NnSimdgroup => (vec![m, k], vec![k, n]),
            Family::Tn | Family::TnAccum => (vec![k, m], vec![k, n]),
            Family::Nt | Family::NtAccum => (vec![m, k], vec![n, k]),
        };
        // Host data laid out to match the tensor shape.
        let a_data: Vec<f32> = match family {
            Family::Tn | Family::TnAccum => {
                let mut t = vec![0.0f32; k * m];
                for i in 0..m {
                    for p in 0..k {
                        t[p * m + i] = a_host[i * k + p];
                    }
                }
                t
            }
            _ => a_host.clone(),
        };
        let b_data: Vec<f32> = match family {
            Family::Nt | Family::NtAccum => {
                let mut t = vec![0.0f32; n * k];
                for j in 0..n {
                    for p in 0..k {
                        t[j * k + p] = b_host[p * n + j];
                    }
                }
                t
            }
            _ => b_host.clone(),
        };

        let raw_bf16 = matches!(family, Family::NnRawBf16);
        let a = upload(rt, rng, &a_shape, &a_data, raw_bf16);
        let b = upload(rt, rng, &b_shape, &b_data, raw_bf16);

        let bank = rt.alloc_tensor_f32(&[m * n + 32]).unwrap();
        let mut poisoned = vec![f32::NAN; m * n + 32];
        poisoned[..16].fill(777.0);
        poisoned[m * n + 16..].fill(777.0);
        if accum {
            for v in poisoned[16..m * n + 16].iter_mut() {
                *v = prefill;
            }
        }
        bank.buffer.write_f32(&poisoned);
        let c = bank.view(&[m, n], 16);

        match family {
            Family::Nn => gemm_train(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
            Family::NnRawBf16 => gemm(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
            Family::NnSimdgroup => gemm(&a, &b, &c, GemmBackend::Simdgroup).unwrap(),
            Family::Tn => gemm_tn_train(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
            Family::Nt => gemm_nt_train(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
            Family::TnAccum => gemm_tn_accum_train(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
            Family::NtAccum => gemm_nt_accum_train(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
        }
        rt.synchronize().unwrap();

        let got = bank.buffer.read_f32();
        assert!(
            got[..16] == [777.0; 16] && got[m * n + 16..] == [777.0; 16],
            "guard zone clobbered: {family:?} {m}x{n}x{k} seed={seed_note:#x}"
        );
        let expected = if m * n * k > 24_000_000 {
            gemm_f32_cpu_ikj(&a_ref, &b_ref, m, n, k)
        } else {
            gemm_f32_cpu(&a_ref, &b_ref, m, n, k)
        };
        // f32 exact tracks the suite's 1e-4 gate; bf16 rounds inputs identically
        // on both sides, so only f32 reassociation remains (grows with K).
        let atol = if bf16 { 2e-3f32 } else { 1e-4 + 1e-7 * k as f32 };
        let mut max_err = 0.0f32;
        for (i, (&x, &e)) in got[16..m * n + 16].iter().zip(expected.iter()).enumerate() {
            let want = e + prefill;
            let err = (x - want).abs();
            assert!(
                x.is_finite() && err < atol,
                "{family:?} {m}x{n}x{k} bf16={bf16} seed={seed_note:#x} idx={i}: got {x} want {want} (atol {atol})"
            );
            max_err = max_err.max(err);
        }
        (max_err, nn_kernel)
    }

    fn fuzz(cases: usize) {
        let seed = stress_seed_from_env();
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        assert!(rt.has_tensorops(), "stress fuzz requires the TensorOps metallib");
        let mut rng = Rng::new(seed);
        let mut worst = 0.0f32;
        let mut coverage = NnCoverage::default();
        for i in 0..cases {
            let family = FAMILIES[rng.below(FAMILIES.len())];
            let (err, nn_kernel) = run_case(&rt, &mut rng, family, seed);
            if let Some(kernel) = nn_kernel {
                coverage.record(kernel);
            }
            worst = worst.max(err);
            if i % 50 == 0 {
                eprintln!("fuzz case {i}/{cases} worst_err={worst:.3e}");
            }
        }
        rt.set_precision(PrecisionMode::F32);
        eprintln!(
            "gemm fuzz: {cases} cases seed={seed:#x} worst_err={worst:.3e} nn_coverage=[{}]",
            coverage.summary()
        );
        coverage
            .check_min_fraction(0.01)
            .unwrap_or_else(|e| panic!("gemm fuzz coverage gate failed (seed={seed:#x}): {e}"));
    }

    #[test]
    fn gemm_fuzz_quick() {
        fuzz(160);
    }

    /// Deep soak — `cargo test --release -- --ignored gemm_fuzz_deep`.
    #[test]
    #[ignore = "deep soak (2500 cases); run with cargo test --release -- --ignored gemm_fuzz_deep"]
    fn gemm_fuzz_deep() {
        fuzz(2500);
    }

    /// The bf16 NN kernel's ragged-edge slice path (M % 64 != 0, N % 32 != 0)
    /// had no direct coverage: awkward-K tests kept M and N tile-aligned.
    #[test]
    fn gemm_bf16_nn_ragged_mn() {
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        assert!(rt.has_tensorops(), "requires TensorOps metallib");
        for (m, n, k) in [
            (65usize, 33usize, 128usize),
            (63, 31, 129),
            (1, 1, 130),
            (130, 70, 260),
            (127, 95, 2049),
        ] {
            let a_f: Vec<f32> = (0..m * k).map(|i| ((i % 251) as f32) / 256.0 - 0.49).collect();
            let b_f: Vec<f32> = (0..k * n).map(|i| ((i % 241) as f32) / 256.0 - 0.47).collect();
            let a_r = round_bf16(&a_f);
            let b_r = round_bf16(&b_f);
            let expected = gemm_f32_cpu(&a_r, &b_r, m, n, k);
            let a = rt.alloc_tensor_bf16(&[m, k]).unwrap();
            let b = rt.alloc_tensor_bf16(&[k, n]).unwrap();
            let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
            a.buffer.write_bf16_bits(&crate::tensor::f32_slice_to_bf16(&a_f));
            b.buffer.write_bf16_bits(&crate::tensor::f32_slice_to_bf16(&b_f));
            gemm(&a, &b, &c, GemmBackend::TensorOps).unwrap();
            rt.synchronize().unwrap();
            let got = c.buffer.read_f32();
            for (i, (&x, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    x.is_finite() && (x - e).abs() < 2e-3,
                    "bf16 ragged NN {m}x{n}x{k} idx={i}: {x} vs {e}"
                );
            }
        }
    }

    /// Missing-barrier bugs show up as run-to-run nondeterminism, not as a
    /// stable wrong answer. Every family must be bitwise-identical across reps.
    #[test]
    fn gemm_determinism_soak() {
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        assert!(rt.has_tensorops(), "requires TensorOps metallib");
        let mut rng = Rng::new(0xD57E_2026u64);
        // Ragged bf16 tile shape, split-K dW shape, plain f32.
        for (family, m, n, k) in [
            (Family::NnRawBf16, 130usize, 70usize, 260usize),
            (Family::Tn, 96, 96, 4096),
            (Family::Nn, 128, 96, 384),
            (Family::NtAccum, 64, 48, 2048),
        ] {
            let mut baseline: Option<Vec<u32>> = None;
            for rep in 0..25 {
                let mut case_rng = Rng::new(0xBA5E_11E5u64); // same data every rep
                let bits = {
                    let m_ = m;
                    let n_ = n;
                    let k_ = k;
                    let a_host: Vec<f32> = (0..m_ * k_).map(|_| Rng::unit(&mut case_rng)).collect();
                    let b_host: Vec<f32> = (0..n_ * k_).map(|_| Rng::unit(&mut case_rng)).collect();
                    let bf16 = matches!(family, Family::NnRawBf16);
                    rt.set_precision(if bf16 { PrecisionMode::Bf16 } else { PrecisionMode::F32 });
                    let (a_shape, b_shape): (Vec<usize>, Vec<usize>) = match family {
                        Family::Tn => (vec![k_, m_], vec![k_, n_]),
                        Family::NtAccum => (vec![m_, k_], vec![n_, k_]),
                        _ => (vec![m_, k_], vec![k_, n_]),
                    };
                    let a = upload(&rt, &mut rng, &a_shape, &a_host, bf16);
                    let b = upload(&rt, &mut rng, &b_shape, &b_host, bf16);
                    let c = rt.alloc_tensor_f32(&[m_, n_]).unwrap();
                    c.buffer.write_f32(&vec![0.5f32; m_ * n_]);
                    match family {
                        Family::NnRawBf16 => gemm(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
                        Family::Tn => gemm_tn_train(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
                        Family::Nn => gemm_train(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
                        Family::NtAccum => gemm_nt_accum_train(&a, &b, &c, GemmBackend::TensorOps).unwrap(),
                        _ => unreachable!(),
                    }
                    rt.synchronize().unwrap();
                    c.buffer.read_f32().iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
                };
                match &baseline {
                    None => baseline = Some(bits),
                    Some(base) => assert_eq!(
                        base, &bits,
                        "{family:?} {m}x{n}x{k} diverged bitwise at rep {rep} — missing barrier?"
                    ),
                }
            }
        }
        rt.set_precision(PrecisionMode::F32);
    }

    /// Large-shape parity by sampling: full CPU reference is too slow at this
    /// size, so verify random output entries with f64 dot products and label
    /// coverage honestly (sampled, not exhaustive).
    #[test]
    fn gemm_large_sampled_parity() {
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        assert!(rt.has_tensorops(), "requires TensorOps metallib");
        let mut rng = Rng::new(0x1A26_E5A3u64);
        for (m, n, k, bf16) in [
            (1024usize, 1024usize, 1024usize, false),
            (1024, 1024, 1024, true),
            (1000, 520, 1030, true),
        ] {
            rt.set_precision(if bf16 { PrecisionMode::Bf16 } else { PrecisionMode::F32 });
            let a_host: Vec<f32> = (0..m * k).map(|_| Rng::unit(&mut rng)).collect();
            let b_host: Vec<f32> = (0..k * n).map(|_| Rng::unit(&mut rng)).collect();
            let (a_ref, b_ref) = if bf16 {
                (round_bf16(&a_host), round_bf16(&b_host))
            } else {
                (a_host.clone(), b_host.clone())
            };
            let a = upload(&rt, &mut rng, &[m, k], &a_host, bf16);
            let b = upload(&rt, &mut rng, &[k, n], &b_host, bf16);
            let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
            if bf16 {
                gemm(&a, &b, &c, GemmBackend::TensorOps).unwrap();
            } else {
                gemm_train(&a, &b, &c, GemmBackend::TensorOps).unwrap();
            }
            rt.synchronize().unwrap();
            let got = c.buffer.read_f32();
            let n_bad = got.iter().filter(|x| !x.is_finite()).count();
            assert_eq!(n_bad, 0, "nonfinite outputs at {m}x{n}x{k} bf16={bf16}");
            let samples = 1500usize;
            let mut max_err = 0.0f64;
            for _ in 0..samples {
                let i = rng.below(m);
                let j = rng.below(n);
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += a_ref[i * k + p] as f64 * b_ref[p * n + j] as f64;
                }
                let err = (got[i * n + j] as f64 - acc).abs();
                assert!(
                    err < 1e-2,
                    "{m}x{n}x{k} bf16={bf16} C[{i},{j}] = {} vs f64 {acc}",
                    got[i * n + j]
                );
                max_err = max_err.max(err);
            }
            eprintln!(
                "large sampled parity {m}x{n}x{k} bf16={bf16}: {samples} samples max_err={max_err:.3e} (sampled coverage, not exhaustive)"
            );
        }
        rt.set_precision(PrecisionMode::F32);
    }

    /// The coop NN kernels take `tile_walk`'s column panels once B (N×K)
    /// holds 2^23 elements on a grid that is not square with a power-of-two
    /// side. Cover the panel mapping (every tile written once: C starts as
    /// NaN) and its edge interaction with sampled f64 parity, past the gate
    /// and on a ragged twin. `panel_walk_matches_row_major_chunks_bit_for_bit`
    /// holds the same kernels to the row-major walk's bits.
    #[test]
    fn gemm_swizzle_grid_sampled_parity() {
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        assert!(rt.has_tensorops(), "requires TensorOps metallib");
        rt.set_precision(PrecisionMode::Bf16);
        let mut rng = Rng::new(0x5117_2026u64);
        // 4096x4096 with 128x64 tiles is 64x32 tiles (not Morton) and B is
        // 4096*2048 = 2^23 elements: panels ON. The ragged twin keeps the
        // same grid with edge tiles in play and B at 4033*2081 >= 2^23.
        for (m, n, k) in [(4096usize, 4096usize, 2048usize), (4095, 4033, 2081)] {
            assert!(n * k >= 1 << 23, "{m}x{n}x{k} is under the panel gate");
            let a_host: Vec<f32> = (0..m * k).map(|_| Rng::unit(&mut rng)).collect();
            let b_host: Vec<f32> = (0..k * n).map(|_| Rng::unit(&mut rng)).collect();
            let a_ref = round_bf16(&a_host);
            let b_ref = round_bf16(&b_host);
            let a = upload(&rt, &mut rng, &[m, k], &a_host, true);
            let b = upload(&rt, &mut rng, &[k, n], &b_host, true);
            let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
            c.buffer.write_f32(&vec![f32::NAN; m * n]);
            gemm(&a, &b, &c, GemmBackend::TensorOps).unwrap();
            rt.synchronize().unwrap();
            let got = c.buffer.read_f32();
            // Every element overwritten: a tile skipped by a broken swizzle
            // mapping would leave NaN poison behind.
            let n_bad = got.iter().filter(|x| !x.is_finite()).count();
            assert_eq!(n_bad, 0, "unwritten/nonfinite C at {m}x{n}x{k}");
            for _ in 0..1500 {
                let i = rng.below(m);
                let j = rng.below(n);
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += a_ref[i * k + p] as f64 * b_ref[p * n + j] as f64;
                }
                let err = (got[i * n + j] as f64 - acc).abs();
                assert!(err < 1e-2, "{m}x{n}x{k} C[{i},{j}] = {} vs f64 {acc}", got[i * n + j]);
            }
        }
        rt.set_precision(PrecisionMode::F32);
    }

    /// Which production kernel a [`panel_walk_matches_row_major_chunks_bit_for_bit`]
    /// case runs, with the operand element it reads.
    #[derive(Clone, Copy, Debug)]
    enum PanelLane {
        NnBf16Wide,
        NnBf16Narrow,
        NnF16Wide,
        NnRelaxedWide,
        EpiBf16Wide,
        BatchedBf16,
        NtBf16,
        TnBf16,
        NtAccumBf16,
        TnAccumBf16,
        NnF32,
        NtF32,
        TnF32,
        NtAccumF32,
        TnAccumF32,
    }

    impl PanelLane {
        /// Uploaded as bf16; every other lane uploads f32 (f16 casts it).
        fn bf16(self) -> bool {
            matches!(
                self,
                Self::NnBf16Wide
                    | Self::NnBf16Narrow
                    | Self::EpiBf16Wide
                    | Self::BatchedBf16
                    | Self::NtBf16
                    | Self::TnBf16
                    | Self::NtAccumBf16
                    | Self::TnAccumBf16
            )
        }

        fn accum(self) -> bool {
            matches!(
                self,
                Self::EpiBf16Wide | Self::NtAccumBf16 | Self::TnAccumBf16 | Self::NtAccumF32 | Self::TnAccumF32
            )
        }

        /// Matrices in one call: the batched lane runs two against one B.
        fn batch(self) -> usize {
            if matches!(self, Self::BatchedBf16) {
                2
            } else {
                1
            }
        }

        fn layout(self) -> Layout {
            match self {
                Self::NnBf16Wide
                | Self::NnBf16Narrow
                | Self::NnF16Wide
                | Self::NnRelaxedWide
                | Self::EpiBf16Wide
                | Self::BatchedBf16
                | Self::NnF32 => Layout::NN,
                Self::TnBf16 | Self::TnAccumBf16 | Self::TnF32 | Self::TnAccumF32 => Layout::TN,
                _ => Layout::NT,
            }
        }

        /// Whether `run` at this shape is the one tiled kernel, rather than a
        /// split-K route that would sum K in a different order.
        fn single_dispatch(self, m: usize, n: usize, k: usize) -> bool {
            match self {
                Self::TnBf16 => !prefer_tn_splitk(m, n, k),
                Self::NnF32 => nn_f32_route(m, n, k, Route::Default) == NnF32Route::Single,
                Self::TnF32 => tn_par_k_tile(m, n, k).is_none(),
                _ => true,
            }
        }

        fn tile(self) -> TileGeom {
            match self {
                Self::NnBf16Narrow => TILE_COOP_NARROW,
                Self::NnBf16Wide | Self::NnF16Wide | Self::NnRelaxedWide | Self::EpiBf16Wide | Self::BatchedBf16 => {
                    TILE_COOP_DEFAULT
                }
                Self::NtBf16 | Self::TnBf16 => TILE_COOP_TN_NT,
                Self::NtAccumBf16 | Self::TnAccumBf16 => TILE_COOP_ACCUM,
                _ => TILE_F32,
            }
        }

        /// `C (+)= op(A) op(B)` through the production entry point (on an
        /// explicit tile where the API takes one), or the production
        /// accumulate pipeline.
        fn run(self, rt: &std::sync::Arc<GpuRuntime>, a: &Tensor, b: &Tensor, c: &Tensor) {
            let (m, n) = (c.shape[0] / self.batch(), c.shape[1]);
            let k = match self.layout() {
                Layout::TN => a.shape[0],
                _ => a.shape[1],
            };
            let accum = |kernel: &str| {
                let p = rt.pipeline(kernel).unwrap();
                dispatch_tensorops_accum(rt, &p, a, b, c, m, n, k, self.tile()).unwrap();
            };
            let to = GemmBackend::TensorOps;
            match self {
                Self::NnBf16Wide => gemm_tiled(a, b, c, to, EpiTile::Wide).unwrap(),
                Self::NnBf16Narrow => gemm_tiled(a, b, c, to, EpiTile::Narrow).unwrap(),
                Self::NnF16Wide => {
                    let (ah, bh) = (cast_f32_to_f16(a).unwrap(), cast_f32_to_f16(b).unwrap());
                    gemm_tiled(&ah, &bh, c, to, EpiTile::Wide).unwrap();
                }
                Self::NnRelaxedWide => {
                    rt.set_relaxed_precision(true);
                    let r = gemm_tiled(a, b, c, to, EpiTile::Wide);
                    rt.set_relaxed_precision(false);
                    r.unwrap();
                }
                Self::EpiBf16Wide => {
                    let epi = Epilogue {
                        alpha: 0.5,
                        beta: 1.0,
                        activation: Activation::Silu,
                        ..Default::default()
                    };
                    gemm_epilogue_tiled(a, b, c, to, epi, EpiTile::Wide).unwrap();
                }
                Self::BatchedBf16 => {
                    let spec = BatchedGemm {
                        m,
                        n,
                        k,
                        batch: self.batch(),
                        strides: BatchStrides::shared_b(m, n, k),
                    };
                    gemm_batched(a, b, c, to, spec).unwrap();
                }
                Self::NtBf16 => gemm_nt_bf16(a, b, c).unwrap(),
                Self::TnBf16 => gemm_tn_bf16(a, b, c).unwrap(),
                Self::NtAccumBf16 => accum("matmul2d_tensorops_nt_accum_bf16_f32"),
                Self::TnAccumBf16 => accum("matmul2d_tensorops_tn_accum_bf16_f32"),
                Self::NnF32 => gemm_f32(a, b, c, GemmBackend::TensorOps).unwrap(),
                Self::NtF32 => gemm_nt_f32(a, b, c, GemmBackend::TensorOps).unwrap(),
                Self::TnF32 => gemm_tn_f32(a, b, c, GemmBackend::TensorOps).unwrap(),
                Self::NtAccumF32 => accum("matmul2d_tensorops_nt_accum_f32"),
                Self::TnAccumF32 => accum("matmul2d_tensorops_tn_accum_f32"),
            }
        }
    }

    /// The shader's gate for the column-panel walk, in elements of B; held to
    /// the source so the shapes below keep straddling it.
    const PANEL_MIN_B_ELEMS: usize = 1 << 23;

    /// The column-panel walk changes only the order threadgroups run in, so a
    /// product that takes it has the bits of the same product cut into
    /// column chunks small enough to keep the row-major walk. Every kernel
    /// that walks by B's size is run past the gate, with ragged M and N (a
    /// partial last band, tile row and tile column), and its chunks under it.
    /// The cooperative NN kernels (bf16 on both tiles, f16, relaxed f32, the
    /// epilogue and the batched form) walk by B's size too since 2026-10-11.
    /// Two more cases are square power-of-two grids past the gate, which keep
    /// Morton order. Plain kernels start from NaN, so a skipped tile shows;
    /// accumulate kernels start from the same finite C, so a skipped or
    /// doubled tile shows.
    #[test]
    fn panel_walk_matches_row_major_chunks_bit_for_bit() {
        assert!(
            include_str!("../kernels/gemm_coop.h").contains("constexpr constant ulong PANEL_MIN_B_ELEMS = 1ul << 23;"),
            "the shader's panel gate moved; update PANEL_MIN_B_ELEMS and these shapes"
        );
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        assert!(rt.has_tensorops(), "requires TensorOps metallib");
        rt.set_precision(PrecisionMode::F32);
        let mut rng = Rng::new(0x9A2E_2026u64);
        let lanes = [
            PanelLane::NnBf16Wide,
            PanelLane::NnBf16Narrow,
            PanelLane::NnF16Wide,
            PanelLane::NnRelaxedWide,
            PanelLane::EpiBf16Wide,
            PanelLane::NtBf16,
            PanelLane::TnBf16,
            PanelLane::NtAccumBf16,
            PanelLane::TnAccumBf16,
            PanelLane::NnF32,
            PanelLane::NtF32,
            PanelLane::TnF32,
            PanelLane::NtAccumF32,
            PanelLane::TnAccumF32,
        ];
        // (lane, m, n, k, chunk, morton). M = 2348 is 19 tile rows of 128
        // (bands of 4: the last holds 3), 37 of 64 (bands of 8: 5) and 74 of
        // 32 (bands of 16: 10). N leaves a partial tile column, and a last
        // chunk wide enough (48) that f32 TN keeps its tiled kernel.
        let mut cases: Vec<(PanelLane, usize, usize, usize, usize, bool)> = lanes
            .iter()
            .map(|&lane| {
                let n = if lane.bf16() || matches!(lane, PanelLane::NnF16Wide) {
                    16432
                } else {
                    8240
                };
                (lane, 2348, n, 1056, 2048, false)
            })
            .collect();
        // Batched picks its tile by the single-matrix rule, so every chunk
        // must keep 128x64 (N > 512 and at least 64 tiles): chunks of 1920
        // (30 tile columns) leave a last one of 1072. Each matrix of 652 rows
        // is 6 tile rows (bands of 4: the last holds 2).
        cases.push((PanelLane::BatchedBf16, 652, 16432, 1056, 1920, false));
        cases.push((PanelLane::NtBf16, 4096, 2048, 4096, 1024, true));
        cases.push((PanelLane::NtF32, 2048, 2048, 4096, 1024, true));
        for (lane, m, n, k, chunk, morton) in cases {
            let t = lane.tile();
            let (tiles_n, tiles_m) = (n.div_ceil(t.sn), m.div_ceil(t.sm));
            assert_eq!(
                tiles_n == tiles_m && tiles_n.is_power_of_two(),
                morton,
                "{lane:?} {m}x{n}"
            );
            assert!(n * k >= PANEL_MIN_B_ELEMS && chunk * k < PANEL_MIN_B_ELEMS);
            for w in [n, chunk, n % chunk].into_iter().filter(|&w| w > 0) {
                assert!(lane.single_dispatch(m, w, k), "{lane:?} {m}x{w}x{k} takes split-K");
                if lane.batch() > 1 {
                    let (_, geom) = nn_coop_kernel(m, w, k, CoopElem::Bf16);
                    assert_eq!(
                        (geom.sm, geom.sn),
                        (t.sm, t.sn),
                        "{lane:?} {m}x{w}: the rule changes tile"
                    );
                }
            }
            // A batched lane's A and C stack its matrices' rows.
            let m = m * lane.batch();
            let a_host: Vec<f32> = (0..m * k).map(|_| Rng::unit(&mut rng)).collect();
            let b_host: Vec<f32> = (0..k * n).map(|_| Rng::unit(&mut rng)).collect();
            // Stored layouts: A [M,K] or [K,M]; B [K,N] (NN, TN) or [N,K] (NT).
            let a_shape = match lane.layout() {
                Layout::TN => [k, m],
                _ => [m, k],
            };
            let b_rows_are_n = matches!(lane.layout(), Layout::NT);
            let b_cols = |j0: usize, w: usize| -> (Vec<f32>, [usize; 2]) {
                if b_rows_are_n {
                    (b_host[j0 * k..(j0 + w) * k].to_vec(), [w, k])
                } else {
                    let mut out = Vec::with_capacity(k * w);
                    for p in 0..k {
                        out.extend_from_slice(&b_host[p * n + j0..p * n + j0 + w]);
                    }
                    (out, [k, w])
                }
            };
            let start = |i: usize, j: usize| -> f32 {
                if lane.accum() {
                    0.25 + ((i * 31 + j * 7) % 13) as f32 * 0.125
                } else {
                    f32::NAN
                }
            };
            let a = upload(&rt, &mut rng, &a_shape, &a_host, lane.bf16());
            let (b_all, b_shape) = b_cols(0, n);
            let b = upload(&rt, &mut rng, &b_shape, &b_all, lane.bf16());
            let c = rt.alloc_tensor_f32(&[m, n]).unwrap();
            let c0: Vec<f32> = (0..m * n).map(|x| start(x / n, x % n)).collect();
            c.buffer.write_f32(&c0);
            lane.run(&rt, &a, &b, &c);
            rt.synchronize().unwrap();
            let whole = c.buffer.read_f32();
            let mut mismatches = 0usize;
            let mut first = None;
            for j0 in (0..n).step_by(chunk) {
                let w = chunk.min(n - j0);
                let (b_part, b_part_shape) = b_cols(j0, w);
                let bp = upload(&rt, &mut rng, &b_part_shape, &b_part, lane.bf16());
                let cp = rt.alloc_tensor_f32(&[m, w]).unwrap();
                let cp0: Vec<f32> = (0..m * w).map(|x| start(x / w, j0 + x % w)).collect();
                cp.buffer.write_f32(&cp0);
                lane.run(&rt, &a, &bp, &cp);
                rt.synchronize().unwrap();
                let part = cp.buffer.read_f32();
                for i in 0..m {
                    for j in 0..w {
                        let (got, want) = (whole[i * n + j0 + j], part[i * w + j]);
                        if got.to_bits() != want.to_bits() || !got.is_finite() {
                            mismatches += 1;
                            first.get_or_insert((i, j0 + j, got, want));
                        }
                    }
                }
            }
            assert_eq!(
                mismatches, 0,
                "{lane:?} {m}x{n}x{k}: {mismatches} outputs differ from the row-major chunks, first {first:?}"
            );
        }
        rt.set_precision(PrecisionMode::F32);
    }

    /// [`route_arithmetic`] marks the auto cooperative tile and the same tile
    /// forced through [`gemm_tiled`] as preserving, because both name one
    /// kernel. This is the output check on one bf16 shape. Split-K, a real
    /// tile-width change, and the dtype routes are classified changing and
    /// are not launched here.
    #[test]
    fn preserving_coop_routes_match_bit_for_bit() {
        assert_eq!(route_arithmetic(RouteDecision::Dtype), RouteArithmetic::Changing);
        assert_eq!(
            route_arithmetic(RouteDecision::PreferTnSplitk),
            RouteArithmetic::Changing
        );
        assert_eq!(
            route_arithmetic(RouteDecision::SplitKVersusOneLaunch),
            RouteArithmetic::Changing
        );
        assert_eq!(route_arithmetic(RouteDecision::EpiTileWidth), RouteArithmetic::Changing);
        assert_eq!(
            route_arithmetic(RouteDecision::AutoCoopTile),
            RouteArithmetic::Preserving
        );
        assert_eq!(
            route_arithmetic(RouteDecision::ForcedMatchingCoopTile),
            RouteArithmetic::Preserving
        );

        let (m, n, k) = (32usize, 64usize, 48usize);
        assert!(!prefer_tn_splitk(m, n, k), "sweep shape takes split-K");
        let tile = epi_tile_auto(m, n, CoopElem::Bf16);
        let (auto_name, auto_geom) = nn_coop_kernel(m, n, k, CoopElem::Bf16);
        let (forced_name, forced_geom) = nn_coop_kernel_for(CoopElem::Bf16, tile);
        assert_eq!(auto_name, forced_name, "preserving pair must name one kernel");
        assert_eq!((forced_geom.sm, forced_geom.sn), (auto_geom.sm, auto_geom.sn));
        let other = match tile {
            EpiTile::Narrow => EpiTile::Wide,
            EpiTile::Wide => EpiTile::Narrow,
        };
        assert_ne!(
            nn_coop_kernel_for(CoopElem::Bf16, other).0,
            auto_name,
            "the other tile width is a different kernel and is not launched"
        );

        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        assert!(rt.has_tensorops(), "requires TensorOps metallib");
        rt.set_precision(PrecisionMode::F32);
        let a_host: Vec<f32> = (0..m * k).map(|i| ((i % 5) as f32) - 2.0).collect();
        let b_host: Vec<f32> = (0..k * n).map(|i| ((i % 3) as f32) - 1.0).collect();
        let a = bf16_operand(&rt, &[m, k], &a_host);
        let b = bf16_operand(&rt, &[k, n], &b_host);
        assert_eq!(a.dtype, DType::BF16, "dtype routes stay out of the sweep");
        assert_eq!(b.dtype, DType::BF16, "dtype routes stay out of the sweep");
        let c_auto = rt.alloc_tensor_f32(&[m, n]).unwrap();
        let c_forced = rt.alloc_tensor_f32(&[m, n]).unwrap();
        c_auto.buffer.write_f32(&vec![f32::NAN; m * n]);
        c_forced.buffer.write_f32(&vec![f32::NAN; m * n]);
        gemm(&a, &b, &c_auto, GemmBackend::TensorOps).unwrap();
        gemm_tiled(&a, &b, &c_forced, GemmBackend::TensorOps, tile).unwrap();
        rt.synchronize().unwrap();
        let auto_out = c_auto.buffer.read_f32();
        let forced_out = c_forced.buffer.read_f32();
        assert_eq!(auto_out.len(), m * n);
        assert_eq!(forced_out.len(), m * n);
        let mut mismatches = 0usize;
        let mut first = None;
        for (i, (got, want)) in auto_out.iter().zip(&forced_out).enumerate() {
            if !got.is_finite() || !want.is_finite() || got.to_bits() != want.to_bits() {
                mismatches += 1;
                first.get_or_insert((i, *got, *want));
            }
        }
        assert_eq!(
            mismatches, 0,
            "{auto_name} {m}x{n}x{k}: {mismatches} outputs differ, first {first:?}"
        );
    }

    fn bf16_operand(rt: &std::sync::Arc<GpuRuntime>, shape: &[usize], data: &[f32]) -> Tensor {
        let t = rt.alloc_tensor_bf16(shape).expect("alloc bf16");
        t.buffer.write_bf16_bits(&crate::tensor::f32_slice_to_bf16(data));
        t
    }

    /// Separate runtimes on separate threads must not corrupt each other
    /// (buffer pools, dispatch counters, pipeline caches are per-runtime).
    #[test]
    fn gemm_concurrent_runtimes() {
        let handles: Vec<_> = (0..3u64)
            .map(|t| {
                std::thread::spawn(move || {
                    let rt = GpuRuntime::new().expect("GpuRuntime::new");
                    let mut rng = Rng::new(0xC0C0_0000u64 + t);
                    for _ in 0..12 {
                        let family = FAMILIES[rng.below(FAMILIES.len())];
                        run_case(&rt, &mut rng, family, t);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("stress thread panicked");
        }
    }
}

#[cfg(test)]
mod coop_tile_select {
    use super::*;

    const BF16_NARROW: &str = "matmul2d_tensorops_bf16_f32_64x64_sg4";
    const BF16_WIDE: &str = "matmul2d_tensorops_bf16_f32";

    /// The rule `bench/results/bf16_smallm_coop_m5pro.txt` described on the
    /// MLSystemsLab copy (imported; see bench/results/PROVENANCE.md) and
    /// bench/results/bf16_smallm_coop_reconciled_m5pro.txt
    /// re-measured here: bf16 takes 64x64 while C has fewer than 64 tiles of
    /// 128x64, on top of N <= 512 and short M.
    #[test]
    fn nn_coop_kernel_selects_the_narrow_tile_by_grid_fill() {
        // (m, n, wide tiles, narrow?) at the measured shapes.
        for (m, n, narrow) in [
            (128usize, 3072usize, true), // 48 tiles: 64x64 1.17x
            (128, 768, true),            // 12 tiles: 1.49x
            (256, 768, true),            // 24 tiles: 1.56x
            (512, 768, true),            // 48 tiles: 1.16x
            (128, 2048, true),           // 32 tiles: 1.20x, baseline drifted
            (128, 4096, false),          // 64 tiles: 0.99x
            (256, 2048, false),          // 64 tiles: baseline drifted
            (256, 3072, false),          // 96 tiles: 1.02x
            (1024, 768, false),          // 96 tiles: 0.87x
            (512, 2048, false),          // 128 tiles: 1.03x
            (512, 4096, false),          // 256 tiles: 0.89x, baseline drifted
            (1024, 4096, false),         // 512 tiles: 0.84x
        ] {
            let tiles = m.div_ceil(128) * n.div_ceil(64);
            assert_eq!(tiles < 64, narrow, "{m}x{n}: {tiles} tiles");
            let (name, tile) = nn_coop_kernel(m, n, 2048, CoopElem::Bf16);
            assert_eq!(name, if narrow { BF16_NARROW } else { BF16_WIDE }, "{m}x{n}");
            assert_eq!((tile.sm, tile.sn), if narrow { (64, 64) } else { (128, 64) });
            let epi = if narrow { EpiTile::Narrow } else { EpiTile::Wide };
            assert_eq!(
                epi_tile_auto(m, n, CoopElem::Bf16),
                epi,
                "{m}x{n}: epilogue follows the plain path"
            );
            // f16 and relaxed f32 keep the N rule.
            for elem in [CoopElem::F16, CoopElem::RelaxedF32] {
                assert_eq!(nn_coop_kernel(m, n, 2048, elem).1.sm, 128, "{elem:?} {m}x{n}");
                assert_eq!(epi_tile_auto(m, n, elem), EpiTile::Wide, "{elem:?} {m}x{n}");
            }
        }
        // The four route decisions change arithmetic. The preserving pair is
        // the auto tile and the same tile forced: one kernel name. The other
        // width is a different kernel and is not that pair. Dtype stays out.
        assert_eq!(
            route_arithmetic(RouteDecision::PreferTnSplitk),
            RouteArithmetic::Changing
        );
        assert_eq!(
            route_arithmetic(RouteDecision::SplitKVersusOneLaunch),
            RouteArithmetic::Changing
        );
        assert_eq!(route_arithmetic(RouteDecision::EpiTileWidth), RouteArithmetic::Changing);
        assert_eq!(route_arithmetic(RouteDecision::Dtype), RouteArithmetic::Changing);
        assert_eq!(
            route_arithmetic(RouteDecision::AutoCoopTile),
            RouteArithmetic::Preserving
        );
        assert_eq!(
            route_arithmetic(RouteDecision::ForcedMatchingCoopTile),
            RouteArithmetic::Preserving
        );
        let (m, n, k) = (32usize, 64usize, 48usize);
        assert!(!prefer_tn_splitk(m, n, k), "the bitwise sweep's shape takes split-K");
        let tile = epi_tile_auto(m, n, CoopElem::Bf16);
        let (auto_name, auto_geom) = nn_coop_kernel(m, n, k, CoopElem::Bf16);
        let (forced_name, forced_geom) = nn_coop_kernel_for(CoopElem::Bf16, tile);
        assert_eq!(auto_name, forced_name, "preserving pair must name one kernel");
        assert_eq!((forced_geom.sm, forced_geom.sn), (auto_geom.sm, auto_geom.sn));
        let other = match tile {
            EpiTile::Narrow => EpiTile::Wide,
            EpiTile::Wide => EpiTile::Narrow,
        };
        assert_ne!(
            nn_coop_kernel_for(CoopElem::Bf16, other).0,
            auto_name,
            "64x64 and 128x64 are different kernels"
        );
    }

    /// Short M and N <= 512, which grid fill extends rather than replaces.
    #[test]
    fn bf16_short_m_and_narrow_n_take_64x64() {
        for m in [1usize, 61, 127] {
            assert_eq!(nn_coop_kernel(m, 8224, 2048, CoopElem::Bf16).0, BF16_NARROW, "M={m}");
            assert_eq!(epi_tile_auto(m, 8224, CoopElem::Bf16), EpiTile::Narrow, "M={m}");
        }
        // M = 200 at the GDN in-projection: 2 x 129 tiles, so 128x64.
        assert_eq!(nn_coop_kernel(200, 8224, 2048, CoopElem::Bf16).0, BF16_WIDE);
        for elem in [CoopElem::Bf16, CoopElem::F16, CoopElem::RelaxedF32] {
            assert_eq!(nn_coop_kernel(4096, 512, 64, elem).1.sm, 64, "{elem:?}");
            assert_eq!(epi_tile_auto(4096, 512, elem), EpiTile::Narrow, "{elem:?}");
            assert_eq!(nn_coop_kernel(4096, 513, 64, elem).1.sm, 128, "{elem:?}");
        }
        assert_eq!(
            nn_coop_kernel(61, 8224, 2048, CoopElem::F16).0,
            "matmul2d_tensorops_f16_f32"
        );
        assert_eq!(
            nn_coop_kernel(61, 8224, 2048, CoopElem::RelaxedF32).0,
            "matmul2d_tensorops_f32_relaxed"
        );
        assert_eq!(
            nn_coop_kernel(61, 512, 64, CoopElem::F16).0,
            "matmul2d_tensorops_f16_f32_64x64_sg4"
        );
    }

    /// Every element type has both epilogue tiles, at the plain path's
    /// geometries.
    #[test]
    fn every_epilogue_tile_is_instantiated() {
        for elem in [CoopElem::Bf16, CoopElem::F16, CoopElem::RelaxedF32] {
            for (tile, sm) in [(EpiTile::Wide, 128), (EpiTile::Narrow, 64)] {
                let (name, geom) = epi_kernel(elem, tile).unwrap();
                assert_eq!((geom.sm, geom.sn, geom.simdgroups), (sm, 64, 4), "{name}");
                assert_eq!(name.ends_with("_64x64_sg4"), sm == 64, "{name}");
            }
        }
    }

    /// Ragged K and N must not move the tile: K is not an input, and N
    /// enters only through `n <= 512` and the tile count. N = 520 is past
    /// the cut and not a multiple of 64; K = 7 is not a multiple of 8.
    #[test]
    fn ragged_k_and_n_do_not_move_the_tile() {
        let (n, k) = (520usize, 7usize);
        assert!(n > 512 && n % 64 != 0 && k % 8 != 0);
        for m in [1usize, 127, 128, 4096] {
            let narrow = coop_narrow(m, n, CoopElem::Bf16);
            assert_eq!(narrow, m < 128 || m.div_ceil(128) * 9 < 64, "M={m}");
            assert_eq!(
                nn_coop_kernel(m, n, k, CoopElem::Bf16).0,
                nn_coop_kernel(m, n, k + 1, CoopElem::Bf16).0
            );
            for elem in [CoopElem::F16, CoopElem::RelaxedF32] {
                let (other, wide) = nn_coop_kernel(m, n, k, elem);
                assert_ne!(other, BF16_NARROW, "{elem:?} M={m} took the bf16 kernel");
                assert_ne!(other, BF16_WIDE, "{elem:?} M={m} took the bf16 kernel");
                assert_eq!((wide.sm, wide.sn), (128, 64), "{elem:?} M={m}");
                assert_eq!(epi_tile_auto(m, n, elem), EpiTile::Wide, "{elem:?} M={m}");
            }
        }
    }

    /// Exact-f32 cooperative NN, TN, NT and NT-bias share the N <= 512 narrow rule.
    #[test]
    fn exact_f32_coop_selects_64x64_for_narrow_n_and_128x64_otherwise() {
        assert!(exact_f32_coop_narrow(1));
        assert!(exact_f32_coop_narrow(512));
        assert!(!exact_f32_coop_narrow(513));
        assert!(!exact_f32_coop_narrow(4096));

        for (layout, narrow_name, wide_name) in [
            (
                Layout::NN,
                "matmul2d_tensorops_f32_exact_64x64_sg4",
                "matmul2d_tensorops_f32_exact",
            ),
            (
                Layout::TN,
                "matmul2d_tensorops_tn_f32_exact_64x64_sg4",
                "matmul2d_tensorops_tn_f32_exact",
            ),
            (
                Layout::NT,
                "matmul2d_tensorops_nt_f32_exact_64x64_sg4",
                "matmul2d_tensorops_nt_f32_exact",
            ),
        ] {
            let (kn, gn) = exact_f32_coop_kernel(layout, true);
            assert_eq!(kn, narrow_name);
            assert_eq!((gn.sm, gn.sn, gn.simdgroups), (64, 64, 4));
            let (kw, gw) = exact_f32_coop_kernel(layout, false);
            assert_eq!(kw, wide_name);
            assert_eq!((gw.sm, gw.sn, gw.simdgroups), (128, 64, 4));
        }

        let (bn, bgn) = exact_f32_nt_bias_kernel(true);
        assert_eq!(bn, "matmul2d_tensorops_nt_f32_exact_bias_64x64_sg4");
        assert_eq!((bgn.sm, bgn.sn, bgn.simdgroups), (64, 64, 4));
        let (bw, bgw) = exact_f32_nt_bias_kernel(false);
        assert_eq!(bw, "matmul2d_tensorops_nt_f32_exact_bias");
        assert_eq!((bgw.sm, bgw.sn, bgw.simdgroups), (128, 64, 4));
    }
}

/// What the hardware does with an operand view that starts off a 64-byte
/// boundary. Every kernel family is encoded through its raw dispatch helper —
/// below the host's alignment gate — on views at each byte offset, and the
/// output is compared bit for bit with the same kernel on 0-offset views. A
/// kernel that needs an alignment it is not given faults, writes nothing (C
/// starts as NaN), or computes from the wrong addresses; all three show as a
/// mismatch.
///
/// `alignment_probe_report` prints the table recorded in
/// `bench/results/gemm_align_probe_m5pro.txt`. `every_rule_offset_matches_the_aligned_run`
/// asserts the part of it that [`GEMM_VIEW_ALIGN`] relies on.
#[cfg(test)]
mod alignment_probe {
    use super::*;
    use crate::tensor::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
    use std::sync::Arc;

    /// Byte offsets probed. 0 is the reference run; 4 and 8 sit below the
    /// 16-byte floor and are recorded, not relied on.
    const OFFSETS: [usize; 7] = [0, 4, 8, 16, 32, 48, 64];

    /// One shape with 64-byte row strides and one with odd strides, both
    /// ragged against every tile so edge and interior tiles both run.
    const SHAPES: [(usize, usize, usize); 2] = [(144, 96, 80), (130, 97, 70)];

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Probe {
        ExactNn,
        ExactTn,
        ExactNt,
        ExactTnAccum,
        ExactNtAccum,
        Simdgroup,
        CoopNn(CoopElem, EpiTile),
        CoopTnBf16,
        CoopNtBf16,
        CoopTnAccumBf16,
        CoopNtAccumBf16,
        Epilogue(CoopElem),
        /// The exact-f32 epilogue ([`epi_exact_f32_kernel`]), 128x64.
        EpilogueExactF32,
        Batched(CoopElem),
    }

    const PROBES: &[Probe] = &[
        Probe::ExactNn,
        Probe::ExactTn,
        Probe::ExactNt,
        Probe::ExactTnAccum,
        Probe::ExactNtAccum,
        Probe::Simdgroup,
        Probe::CoopNn(CoopElem::RelaxedF32, EpiTile::Wide),
        Probe::CoopNn(CoopElem::RelaxedF32, EpiTile::Narrow),
        Probe::CoopNn(CoopElem::Bf16, EpiTile::Wide),
        Probe::CoopNn(CoopElem::Bf16, EpiTile::Narrow),
        Probe::CoopNn(CoopElem::F16, EpiTile::Wide),
        Probe::CoopNn(CoopElem::F16, EpiTile::Narrow),
        Probe::CoopTnBf16,
        Probe::CoopNtBf16,
        Probe::CoopTnAccumBf16,
        Probe::CoopNtAccumBf16,
        Probe::Epilogue(CoopElem::RelaxedF32),
        Probe::Epilogue(CoopElem::Bf16),
        Probe::Epilogue(CoopElem::F16),
        Probe::EpilogueExactF32,
        Probe::Batched(CoopElem::RelaxedF32),
        Probe::Batched(CoopElem::Bf16),
        Probe::Batched(CoopElem::F16),
    ];

    impl Probe {
        fn elem(self) -> DType {
            match self {
                Self::CoopNn(e, _) | Self::Epilogue(e) | Self::Batched(e) => match e {
                    CoopElem::RelaxedF32 => DType::F32,
                    CoopElem::Bf16 => DType::BF16,
                    CoopElem::F16 => DType::F16,
                },
                Self::CoopTnBf16 | Self::CoopNtBf16 | Self::CoopTnAccumBf16 | Self::CoopNtAccumBf16 => DType::BF16,
                _ => DType::F32,
            }
        }

        fn layout(self) -> Layout {
            match self {
                Self::ExactTn | Self::ExactTnAccum | Self::CoopTnBf16 | Self::CoopTnAccumBf16 => Layout::TN,
                Self::ExactNt | Self::ExactNtAccum | Self::CoopNtBf16 | Self::CoopNtAccumBf16 => Layout::NT,
                _ => Layout::NN,
            }
        }

        fn accumulates(self) -> bool {
            matches!(
                self,
                Self::ExactTnAccum
                    | Self::ExactNtAccum
                    | Self::CoopTnAccumBf16
                    | Self::CoopNtAccumBf16
                    | Self::Epilogue(_)
                    | Self::EpilogueExactF32
            )
        }

        fn kernel(self) -> &'static str {
            match self {
                Self::ExactNn => "matmul2d_tensorops_f32",
                Self::ExactTn => "matmul2d_tensorops_tn_f32",
                Self::ExactNt => "matmul2d_tensorops_nt_f32",
                Self::ExactTnAccum => "matmul2d_tensorops_tn_accum_f32",
                Self::ExactNtAccum => "matmul2d_tensorops_nt_accum_f32",
                Self::Simdgroup => "matmul_simdgroup_edges_f32",
                Self::CoopNn(e, t) => nn_coop_kernel_for(e, t).0,
                Self::CoopTnBf16 => "matmul2d_tensorops_tn_bf16_f32",
                Self::CoopNtBf16 => "matmul2d_tensorops_nt_bf16_f32",
                Self::CoopTnAccumBf16 => "matmul2d_tensorops_tn_accum_bf16_f32",
                Self::CoopNtAccumBf16 => "matmul2d_tensorops_nt_accum_bf16_f32",
                Self::Epilogue(CoopElem::Bf16) => "matmul2d_tensorops_bf16_f32_epi",
                Self::Epilogue(CoopElem::F16) => "matmul2d_tensorops_f16_f32_epi",
                Self::Epilogue(CoopElem::RelaxedF32) => "matmul2d_tensorops_f32_relaxed_epi",
                Self::EpilogueExactF32 => epi_exact_f32_kernel(EpiTile::Wide).0,
                Self::Batched(CoopElem::Bf16) => "matmul2d_tensorops_bf16_f32_batched",
                Self::Batched(CoopElem::F16) => "matmul2d_tensorops_f16_f32_batched",
                Self::Batched(CoopElem::RelaxedF32) => "matmul2d_tensorops_f32_relaxed_batched",
            }
        }
    }

    fn seq(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// A buffer holding `pad_elems` of zeros and then `host` in `dtype`,
    /// viewed at the start of `host`.
    fn upload(rt: &Arc<GpuRuntime>, dtype: DType, shape: &[usize], host: &[f32], pad_elems: usize) -> Tensor {
        let total = pad_elems + host.len();
        let bank = match dtype {
            DType::F32 => rt.alloc_tensor_f32(&[total]),
            DType::BF16 => rt.alloc_tensor_bf16(&[total]),
            DType::F16 => rt.alloc_tensor_f16(&[total]),
        }
        .expect("probe alloc");
        let mut full = vec![0.0f32; pad_elems];
        full.extend_from_slice(host);
        match dtype {
            DType::F32 => bank.buffer.write_f32(&full),
            DType::BF16 => bank
                .buffer
                .write_bf16_bits(&full.iter().map(|&x| f32_to_bf16_bits(x)).collect::<Vec<_>>()),
            DType::F16 => bank
                .buffer
                .write_f16_bits(&full.iter().map(|&x| f32_to_f16_bits(x)).collect::<Vec<_>>()),
        }
        bank.view(shape, pad_elems)
    }

    /// Elements between consecutive batch matrices: the matrix rounded up to
    /// 64 bytes, plus `off` bytes, so batch `i` starts `i * off` bytes off a
    /// 64-byte boundary while batch 0 stays aligned.
    fn batch_stride(matrix: usize, elem: usize, off: usize) -> usize {
        (matrix * elem).div_ceil(64) * 64 / elem + off / elem
    }

    /// `batch` matrices of `matrix` elements, `stride` apart, zeros between.
    /// Matrix `i` is the same whatever the stride, so runs at different
    /// strides compare bit for bit.
    fn batch_bank(matrix: usize, stride: usize, batch: usize, seed: u64) -> Vec<f32> {
        let mut bank = vec![0.0f32; stride * (batch - 1) + matrix];
        for i in 0..batch {
            bank[i * stride..i * stride + matrix].copy_from_slice(&seq(matrix, seed * 16 + i as u64));
        }
        bank
    }

    enum Outcome {
        /// Bit-identical to the 0-offset run.
        Match,
        /// `count` of `total` output elements differ from the 0-offset run.
        Mismatch { count: usize, total: usize },
        /// The dispatch or the read-back failed.
        Error(String),
    }

    /// Run `probe` on `(m, n, k)` with every operand view starting `off`
    /// bytes past a 64-byte boundary (for batched, every batch past the first).
    fn run(
        rt: &Arc<GpuRuntime>,
        probe: Probe,
        (m, n, k): (usize, usize, usize),
        off: usize,
    ) -> Result<Vec<f32>, String> {
        let dt = probe.elem();
        let es = dt.size_of();
        let (a_shape, b_shape) = match probe.layout() {
            Layout::NN => ([m, k], [k, n]),
            Layout::TN => ([k, m], [k, n]),
            Layout::NT => ([m, k], [n, k]),
        };
        let c0 = seq(m * n, 3);
        if let Probe::Batched(_) = probe {
            const BATCH: usize = 3;
            let strides = BatchStrides {
                a: batch_stride(m * k, es, off),
                b: batch_stride(k * n, es, off),
                c: batch_stride(m * n, 4, off),
            };
            let a_host = batch_bank(m * k, strides.a, BATCH, 1);
            let b_host = batch_bank(k * n, strides.b, BATCH, 2);
            let a = upload(rt, dt, &[a_host.len()], &a_host, 0);
            let b = upload(rt, dt, &[b_host.len()], &b_host, 0);
            let c_len = strides.c * (BATCH - 1) + m * n;
            let c = upload(rt, DType::F32, &[c_len], &vec![f32::NAN; c_len], 0);
            let p = rt.pipeline(probe.kernel())?;
            let spec = BatchedGemm {
                m,
                n,
                k,
                batch: BATCH,
                strides,
            };
            dispatch_tensorops_batched(rt, &p, &a, &b, &c, spec, TILE_COOP_DEFAULT)?;
            rt.synchronize()?;
            let all = c.read_f32()?;
            return Ok((0..BATCH)
                .flat_map(|i| all[i * strides.c..i * strides.c + m * n].to_vec())
                .collect());
        }

        let pad = off / es;
        let a = upload(rt, dt, &a_shape, &seq(m * k, 1), pad);
        let b = upload(rt, dt, &b_shape, &seq(k * n, 2), pad);
        let c_init = if probe.accumulates() { c0 } else { vec![f32::NAN; m * n] };
        let c = upload(rt, DType::F32, &[m, n], &c_init, off / 4);
        let bias = upload(rt, DType::F32, &[n], &seq(n, 4), off / 4);
        let p = rt.pipeline(probe.kernel())?;
        match probe {
            Probe::ExactNn => dispatch_tensorops_nn(rt, &p, &a, &b, &c, m, n, k, TILE_F32)?,
            Probe::ExactTn | Probe::ExactNt => dispatch_tensorops_tn_nt(rt, &p, &a, &b, &c, m, n, k, TILE_F32)?,
            Probe::ExactTnAccum | Probe::ExactNtAccum => {
                dispatch_tensorops_accum(rt, &p, &a, &b, &c, m, n, k, TILE_F32)?
            }
            Probe::Simdgroup => dispatch_simdgroup(rt, &a, &b, &c, m, n, k)?,
            Probe::CoopNn(e, t) => dispatch_tensorops_nn_coop(rt, &p, &a, &b, &c, m, n, k, nn_coop_kernel_for(e, t).1)?,
            Probe::CoopTnBf16 | Probe::CoopNtBf16 => {
                dispatch_tensorops_nn_coop(rt, &p, &a, &b, &c, m, n, k, TILE_COOP_TN_NT)?
            }
            Probe::CoopTnAccumBf16 | Probe::CoopNtAccumBf16 => {
                dispatch_tensorops_accum(rt, &p, &a, &b, &c, m, n, k, TILE_COOP_ACCUM)?
            }
            Probe::Epilogue(_) | Probe::EpilogueExactF32 => {
                let epi = Epilogue {
                    alpha: 0.5,
                    beta: 0.25,
                    bias: Some(&bias),
                    activation: Activation::None,
                };
                dispatch_tensorops_epi(rt, &p, &a, &b, &c, m, n, k, TILE_COOP_DEFAULT, epi)?
            }
            Probe::Batched(_) => unreachable!("handled above"),
        }
        rt.synchronize()?;
        c.read_f32()
    }

    /// The CPU value the 0-offset run must approximate, so a bit-identical
    /// but wrong baseline cannot pass.
    fn reference(probe: Probe, (m, n, k): (usize, usize, usize)) -> Vec<f32> {
        let round = |v: Vec<f32>| -> Vec<f32> {
            match probe.elem() {
                DType::F32 => v,
                DType::BF16 => v.into_iter().map(|x| bf16_bits_to_f32(f32_to_bf16_bits(x))).collect(),
                DType::F16 => v.into_iter().map(|x| f16_bits_to_f32(f32_to_f16_bits(x))).collect(),
            }
        };
        let product = |a: &[f32], b: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        let av = match probe.layout() {
                            Layout::TN => a[kk * m + i],
                            _ => a[i * k + kk],
                        };
                        let bv = match probe.layout() {
                            Layout::NT => b[j * k + kk],
                            _ => b[kk * n + j],
                        };
                        acc += av as f64 * bv as f64;
                    }
                    out[i * n + j] = acc as f32;
                }
            }
            out
        };
        let es = probe.elem().size_of();
        if let Probe::Batched(_) = probe {
            let sa = batch_stride(m * k, es, 0);
            let sb = batch_stride(k * n, es, 0);
            let a = round(batch_bank(m * k, sa, 3, 1));
            let b = round(batch_bank(k * n, sb, 3, 2));
            return (0..3)
                .flat_map(|i| product(&a[i * sa..i * sa + m * k], &b[i * sb..i * sb + k * n]))
                .collect();
        }
        let prod = product(&round(seq(m * k, 1)), &round(seq(k * n, 2)));
        let c0 = seq(m * n, 3);
        let bias = seq(n, 4);
        match probe {
            Probe::Epilogue(_) | Probe::EpilogueExactF32 => {
                (0..m * n).map(|e| 0.5 * prod[e] + 0.25 * c0[e] + bias[e % n]).collect()
            }
            p if p.accumulates() => prod.iter().zip(&c0).map(|(x, y)| x + y).collect(),
            _ => prod,
        }
    }

    /// One probe run: a kernel family on a shape at a byte offset.
    struct Row {
        probe: Probe,
        shape: (usize, usize, usize),
        off: usize,
        outcome: Outcome,
    }

    /// Every probe at every offset on every shape, with the 0-offset run
    /// checked against the CPU first.
    fn sweep(rt: &Arc<GpuRuntime>) -> Vec<Row> {
        let mut rows = Vec::new();
        for &probe in PROBES {
            for &shape in &SHAPES {
                let base = run(rt, probe, shape, 0).expect("0-offset probe run");
                let expect = reference(probe, shape);
                let scale = expect.iter().fold(1.0f32, |m, x| m.max(x.abs()));
                let worst = base
                    .iter()
                    .zip(&expect)
                    .map(|(g, e)| if g.is_finite() { (g - e).abs() } else { f32::INFINITY })
                    .fold(0.0f32, f32::max);
                // bf16 operands are rounded identically on both sides, so the
                // remaining gap is f32-vs-f64 accumulation (and tf32-class
                // products on the relaxed kernels).
                assert!(
                    worst <= 2e-2 * scale,
                    "{probe:?} {shape:?}: the aligned run is off the CPU reference by {worst} (scale {scale})"
                );
                for &off in &OFFSETS[1..] {
                    let outcome = match run(rt, probe, shape, off) {
                        Ok(got) => {
                            let count = got
                                .iter()
                                .zip(&base)
                                .filter(|(g, b)| g.to_bits() != b.to_bits())
                                .count();
                            if count == 0 {
                                Outcome::Match
                            } else {
                                Outcome::Mismatch {
                                    count,
                                    total: got.len(),
                                }
                            }
                        }
                        Err(e) => Outcome::Error(e),
                    };
                    rows.push(Row {
                        probe,
                        shape,
                        off,
                        outcome,
                    });
                }
            }
        }
        rows
    }

    fn tensorops_runtime() -> Option<Arc<GpuRuntime>> {
        let rt = GpuRuntime::new().expect("GpuRuntime::new");
        rt.has_tensorops().then_some(rt)
    }

    /// Every offset the documented rule accepts produces the aligned bits, for
    /// every kernel family the rule covers.
    #[test]
    fn every_rule_offset_matches_the_aligned_run() {
        let Some(rt) = tensorops_runtime() else {
            panic!("requires the TensorOps metallib");
        };
        for Row {
            probe,
            shape,
            off,
            outcome,
        } in sweep(&rt)
        {
            if off % GEMM_VIEW_ALIGN != 0 {
                continue;
            }
            match outcome {
                Outcome::Match => {}
                Outcome::Mismatch { count, total } => panic!(
                    "{probe:?} {shape:?} at a {off}-byte offset, which the {GEMM_VIEW_ALIGN}-byte rule accepts: \
                     {count}/{total} elements differ from the aligned run"
                ),
                Outcome::Error(e) => panic!("{probe:?} {shape:?} at a {off}-byte offset: {e}"),
            }
        }
    }

    /// The table in `bench/results/gemm_align_probe_m5pro.txt`:
    /// `cargo test --release --lib alignment_probe_report -- --ignored --nocapture`
    #[test]
    #[ignore = "prints the probe table; run by hand to refresh the committed result"]
    fn alignment_probe_report() {
        let Some(rt) = tensorops_runtime() else {
            panic!("requires the TensorOps metallib");
        };
        let rows = sweep(&rt);
        println!("probe\tshape(m,n,k)\toffset_bytes\toutcome");
        for Row {
            probe,
            shape,
            off,
            outcome,
        } in &rows
        {
            let text = match outcome {
                Outcome::Match => "bit-identical".to_string(),
                Outcome::Mismatch { count, total } => format!("MISMATCH {count}/{total}"),
                Outcome::Error(e) => format!("ERROR {e}"),
            };
            println!("{probe:?}\t{shape:?}\t{off}\t{text}");
        }
        let bad = rows.iter().filter(|r| !matches!(r.outcome, Outcome::Match)).count();
        println!("summary: {} runs, {} not bit-identical", rows.len(), bad);
    }
}

/// Which GEMMs take the small-M parallel split-K, asked without a device: the
/// gate and the exact-f32 route are pure functions of the shape.
#[cfg(test)]
mod small_m_select {
    use super::*;

    /// EmbeddingGemma 2's GEMMs as (name, K, N), at the row counts of a
    /// 1x16 forward (16) and the edges of the lane (1, 64), then past it.
    const FORWARD: &[(&str, usize, usize)] = &[
        ("down / o global", 2048, 512),
        ("o sliding", 1024, 512),
        ("ple_gate / ple_out", 512, 512),
        ("qkv sliding", 512, 2048),
        ("qkv global", 512, 3072),
        ("gate|up", 512, 4096),
    ];

    #[test]
    fn exact_f32_takes_the_lane_for_the_few_tile_shapes() {
        use NnF32Route::{SequentialSplit, Single, SmallPar};
        for (m, n, k, want) in [
            // 16 tiles of 32x32 for M <= 32: about 128 threadgroups.
            (16usize, 512usize, 2048usize, SmallPar(256)),
            (1, 512, 2048, SmallPar(256)),
            (32, 512, 2048, SmallPar(256)),
            (16, 512, 1024, SmallPar(128)),
            (16, 512, 512, SmallPar(128)),
            // The width comes from one tile row, so more rows keep it: the
            // same row sums K in the same order at any M inside the gate.
            (64, 512, 2048, SmallPar(256)),
            (63, 512, 2048, SmallPar(256)),
            (64, 512, 1024, SmallPar(128)),
            (64, 512, 512, SmallPar(128)),
            // 96 rows are 48 tiles, still the lane; 97 are 64.
            (96, 512, 2048, SmallPar(256)),
            // 64 tiles and up fill the GPU: qkv sliding, qkv global, gate|up.
            (16, 2048, 512, Single),
            (16, 3072, 512, Single),
            (16, 4096, 512, Single),
            (97, 512, 2048, Single),
            (128, 512, 2048, Single),
            (2048, 512, 2048, Single),
            (8192, 512, 2048, Single),
            // K inside one partition, or nothing to split.
            (16, 512, 128, Single),
            (16, 512, 511, Single),
            (16, 64, 256, Single),
            (0, 512, 2048, Single),
            (16, 0, 2048, Single),
            // N past 512 is outside the measured range and keeps one route at
            // every M.
            (16, 1024, 4096, Single),
            (25, 1024, 1024, Single),
            (16, 513, 2048, Single),
            (10, 256, 1024, SmallPar(128)),
            // The long-K lane is asked first and keeps its shapes, though
            // the first two also have few tiles.
            (40, 520, 16_200, SequentialSplit(3840)),
            (33, 768, 11_008, SequentialSplit(2560)),
            (4096, 768, 50_304, SequentialSplit(2560)),
        ] {
            assert_eq!(nn_f32_route(m, n, k, Route::SmallM), want, "{m}x{n}x{k}");
            // Without the opt-in the route is the one every caller had: the
            // lane's shapes take the single dispatch, the rest are as above.
            let default = if matches!(want, SmallPar(_)) { Single } else { want };
            assert_eq!(nn_f32_route(m, n, k, Route::Default), default, "default {m}x{n}x{k}");
        }
        // The forward's table, as the lane's gate sees it.
        for &(name, k, n) in FORWARD {
            for (m, lane) in [(16usize, n <= 512), (2048, false)] {
                let route = nn_f32_route(m, n, k, Route::SmallM);
                assert_eq!(matches!(route, SmallPar(_)), lane, "{name} at {m} rows");
                assert_eq!(
                    nn_f32_route(m, n, k, Route::Default),
                    Single,
                    "{name} at {m} rows, no opt-in"
                );
            }
        }
    }

    /// Inside the gate the width does not move with M: a row's K partitions,
    /// and so its summation order, are the same alone and in a batch (the
    /// tiny-model batch tests hold rows to that).
    #[test]
    fn the_width_inside_the_gate_does_not_depend_on_m() {
        for (n, k) in [
            (512usize, 2048usize),
            (512, 1024),
            (512, 512),
            (256, 640),
            (64, 600),
            (128, 2048),
        ] {
            let widths: Vec<(usize, usize)> = (1..=2048)
                .filter_map(|m| nn_small_par_k_tile(m, n, k).map(|w| (m, w)))
                .collect();
            let first = widths.first().expect("the shape is never in the gate").1;
            assert!(widths.iter().all(|&(_, w)| w == first), "{n}x{k}: {widths:?}");
        }
    }

    /// Whatever shape the gate accepts, the binder accepts the width it
    /// returns (it is the binder's own check), with at least two partitions
    /// on a 4-aligned width, and the scratch within its cap. Includes the
    /// shapes whose K·max(M, N) passes a `u32`, which must keep the single
    /// dispatch rather than gain an error.
    #[test]
    fn a_width_the_gate_returns_is_one_the_binder_takes() {
        let mut taken = 0usize;
        let tile = SplitKPar::NnF32.kernel().1;
        for m in [1usize, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 1000] {
            for n in [1usize, 31, 32, 33, 255, 512, 513, 1000, 1024, 4096, 1 << 20] {
                for k in [
                    1usize,
                    127,
                    128,
                    129,
                    255,
                    256,
                    257,
                    512,
                    1000,
                    1024,
                    2048,
                    2051,
                    65_536,
                    1 << 22,
                    1 << 24,
                    1 << 30,
                ] {
                    let Some(k_tile) = nn_small_par_k_tile(m, n, k) else {
                        continue;
                    };
                    taken += 1;
                    assert!(k_tile % 128 == 0 && k_tile >= 128, "{m}x{n}x{k}: width {k_tile}");
                    assert!(k.div_ceil(k_tile) >= 2, "{m}x{n}x{k}: one partition");
                    let shape = par_shape("test", (m, n, k), k_tile, tile)
                        .unwrap_or_else(|e| panic!("{m}x{n}x{k} width {k_tile}: gate took it, binder refuses: {e}"));
                    assert!(shape.scratch_len <= TN_PAR_MAX_SCRATCH, "{m}x{n}x{k}");
                }
            }
        }
        assert!(taken > 50, "the grid reached the gate only {taken} times");
        // A K whose offsets would overflow the kernels' u32 is not taken.
        assert_eq!(nn_small_par_k_tile(1, 512, 1 << 24), None);
        assert!(nn_small_par_k_tile(1, 512, 1 << 22).is_some());
    }

    /// The binder refuses a width that is not a positive multiple of 4, and
    /// one whose scratch passes the cap, with a message that names the call.
    #[test]
    fn the_binder_refuses_what_the_kernels_cannot_take() {
        for bad in [0usize, 1, 2, 3, 130] {
            let e = par_shape("call", (16, 512, 2048), bad, TILE_F32)
                .err()
                .expect("refused");
            assert!(e.starts_with("call: a K partition of"), "{bad}: {e}");
        }
        let e = par_shape("call", (4096, 4096, 4096), 4, TILE_F32)
            .err()
            .expect("refused");
        assert!(e.contains("scratch floats") || e.contains("does not fit"), "{e}");
        assert!(par_shape("call", (16, 512, 2048), 256, TILE_F32).is_ok());
    }
}

#[cfg(test)]
mod fuzz_gate_tests {
    use super::stress_tests::{classify_nn_kernel, parse_stress_seed, simulate_nn_coverage, NnCoverage, NnKernel};

    #[test]
    fn parse_stress_seed_accepts_decimal_and_hex() {
        assert_eq!(parse_stress_seed("1").unwrap(), 1);
        assert_eq!(parse_stress_seed("42").unwrap(), 42);
        assert_eq!(parse_stress_seed("0xdeadbeef").unwrap(), 0xdeadbeef);
        assert_eq!(parse_stress_seed("0XDEADBEEF").unwrap(), 0xdeadbeef);
        assert_eq!(parse_stress_seed("0xffffffffffffffff").unwrap(), u64::MAX);
        assert_eq!(parse_stress_seed("18446744073709551615").unwrap(), u64::MAX);
    }

    #[test]
    fn parse_stress_seed_rejects_zero_empty_malformed_and_overflow() {
        for bad in [
            "",
            "0",
            "0x0",
            "0X0000",
            "0x",
            "0X",
            "deadbeef",
            "-1",
            "+1",
            " 42",
            "42 ",
            "0x1_0000",
            "0x10000000000000000",
            "18446744073709551616",
            "not_a_seed",
        ] {
            assert!(parse_stress_seed(bad).is_err(), "expected {bad:?} to be rejected");
        }
    }

    #[test]
    fn nn_coverage_passes_above_one_percent_and_trips_below() {
        let mut cov = NnCoverage::default();
        assert!(cov.check_min_fraction(0.01).is_err());

        for &k in &NnKernel::ALL {
            for _ in 0..2 {
                cov.record(k);
            }
        }
        assert!(cov.check_min_fraction(0.01).is_ok());

        // Add enough non-SplitK cases so F32SplitK drops below 1% (2 / 202 < 0.01).
        for _ in 0..190 {
            cov.record(NnKernel::CoopNarrow);
        }
        let err = cov.check_min_fraction(0.01).unwrap_err();
        assert!(
            err.contains(NnKernel::F32SplitK.name()) || err.contains(NnKernel::CoopWide.name()),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn fuzz_sampler_hits_every_selectable_nn_kernel_at_least_one_percent() {
        // Default seed, documented replay seed 0xdeadbeef, and a spread of other seeds.
        let seeds = [0x5EED_2026_0830u64, 0xdeadbeef, 1, 7, 42, 999, 0xCAFEBABE];
        for &seed in &seeds {
            let quick = simulate_nn_coverage(seed, 160);
            quick
                .check_min_fraction(0.01)
                .unwrap_or_else(|e| panic!("quick (160) failed for seed={seed:#x}: {e} ({})", quick.summary()));
        }
        let deep = simulate_nn_coverage(0xdeadbeef, 2500);
        deep.check_min_fraction(0.01)
            .unwrap_or_else(|e| panic!("deep (2500) failed: {e} ({})", deep.summary()));

        // Verify classify_nn_kernel matches the wide-coop and split-K gates directly.
        assert_eq!(
            classify_nn_kernel(super::stress_tests::Family::NnRawBf16, 1024, 640, 16, true),
            Some(NnKernel::CoopWide)
        );
        assert_eq!(
            classify_nn_kernel(super::stress_tests::Family::Nn, 33, 1024, 8192, false),
            Some(NnKernel::F32SplitK)
        );
    }
}
