//! The one GEMM core: `C[m, n] = A[m, k] · B[k, n]`.
//!
//! Operands are strided views ([`Mat`]), so `x·Wᵀ`, `g·W`, `gᵀ·x` and the
//! Newton-Schulz products differ only in strides. Both operands are packed
//! once: `A` into `MR`-row panels and `B` into `NR`-column panels, each panel
//! stored `k`-major so one step of the reduction is one array. The output is
//! cut into 2D tiles (multiples of `MR` x `NR`), and the pool runs tiles. A
//! tile walks `NC` columns, then `KC` reduction steps, then `MC` rows, then
//! `NR`/`MR` register tiles. The reduction axis is never split across tasks.
//!
//! The exact kernel starts each tile from `+0.0` on the first `KC` block and
//! loads the `C` tile before each later one, adds
//! `a * b` for `k` ascending without `mul_add`, and stores it back, so every
//! output is `((0 + a0*b0) + a1*b1) + ...` in ascending `k`, whatever the
//! tiling or thread count. The fast kernel calls `fma` in the same ascending
//! order with its own blocking; its bits also do not depend on the tiling or
//! the thread count. `fma` is `f32::mul_add` (one rounding per step) only on
//! aarch64 or with `target_feature = "fma"`; on any other build it is
//! `a * b + c` (two roundings). At or above `FAST_WHOLE_CALL_MACS` the product
//! goes to Accelerate (macOS; its own order, no rounding contract here) or to
//! `ojas_simd::sgemm_tile`, which rounds once per step on every ojas-simd
//! backend. So on an x86_64 baseline build off macOS a Fast product rounds
//! twice per step below the cutoff and once per step at or above it.
//!
//! A one-row product below the whole-call cutoff whose `B` is contiguous
//! along either axis (a decode step's `x·Wᵀ` and `g·W`) skips the packing
//! and runs the same per-output chain directly ([`gemv_into`]), so its bits
//! are the packed kernel's.
//!
//! A Fast product of at least [`FAST_WHOLE_CALL_MACS`] skips the packed kernel.
//! On macOS it is one `ojas_simd::sgemm_accelerate` call over the whole
//! matrix, never split across the pool; Accelerate picks its own order and
//! threads, so those bits are only as repeatable as Accelerate is on one
//! machine and OS build. Elsewhere, or when Accelerate refuses the layout, it
//! is `ojas_simd::sgemm_tile` over the same output tiles as the packed path,
//! each with the full `k`, which keeps the bits independent of the tiling.
//! The cutoff depends only on the shape, not on the thread count.
//!
//! The pool's cancel hook runs between row panels of the packed path and
//! before each `sgemm_tile` tile. An Accelerate call cannot be interrupted:
//! the hook runs once before it and is not polled while it runs.

use std::ops::Range;
use std::sync::Arc;

use ojas_core::{BackendId, Numerics, OjasError};

use crate::pool::{guarded, scoped, Exec};
use crate::validate::{product, shape};

/// Register tile rows (A panel width).
pub(crate) const MR: usize = 6;
/// Register tile columns (B panel width). 6 x 16 keeps 24 four-lane
/// accumulators in registers on aarch64 (not measured on x86-64, whose
/// baseline has 16 vector registers).
pub(crate) const NR: usize = 16;

/// One register tile: `c_tile[i * ldc + j] += sum_{p < k} a_panel[p][i] * b_panel[p][j]`
/// for `i < m <= MR`, `j < n <= NR`, `p` ascending. Panel lanes at or past
/// `m` / `n` are zero padding and must not be written to `c_tile`.
///
/// `fresh` marks the tile's first reduction block: `c_tile` still holds the
/// `+0.0` it was allocated with, so the kernel starts its sums from `+0.0`
/// without reading it. The result is the same bits as loading it.
///
/// This is the plug-in boundary for a vendor or SIMD fast kernel.
pub(crate) type TileKernel = fn(
    m: usize,
    n: usize,
    k: usize,
    a_panel: &[[f32; MR]],
    b_panel: &[[f32; NR]],
    c_tile: &mut [f32],
    ldc: usize,
    fresh: bool,
);

#[derive(Clone, Copy)]
struct Blocking {
    kc: usize,
    mc: usize,
    nc: usize,
    kernel: TileKernel,
}

const EXACT: Blocking = Blocking {
    kc: 256,
    mc: 72,
    nc: 256,
    kernel: tile_exact,
};

const FAST: Blocking = Blocking {
    kc: 512,
    mc: 144,
    nc: 512,
    kernel: tile_fast,
};

const _: () = assert!(EXACT.mc.is_multiple_of(MR) && FAST.mc.is_multiple_of(MR));
const _: () = assert!(EXACT.nc.is_multiple_of(NR) && FAST.nc.is_multiple_of(NR));
const _: () = assert!(NR.is_multiple_of(4));

fn blocking(numerics: Numerics) -> Blocking {
    match numerics {
        Numerics::Exact => EXACT,
        Numerics::Fast => FAST,
    }
}

/// Multiply-adds per pool task (about 35 µs on one core). A product with
/// fewer than two tasks' worth stays on the calling thread.
pub(crate) const TASK_MACS: usize = 1 << 20;
/// Most tiles [`plan`] cuts per pool thread. More, smaller tiles let the
/// threads that run fast (P-cores, or cores other processes leave alone)
/// take work from the slow ones. At 512x768x768 Exact on a loaded 6P+12E
/// M5 Pro, 6 per thread beat 2 by about 6% (min of 6 interleaved runs) at
/// 6 threads and did not lose at 18.
const TILES_PER_THREAD: usize = 6;
/// Packed operands below this many floats are packed on the calling thread.
const PACK_PAR_MIN: usize = 1 << 18;
/// Multiply-adds at which a Fast product leaves the packed kernel for one
/// whole `ojas-simd` call.
///
/// On macOS (Accelerate) and on non-macOS builds with `--features cblas`
/// (OpenBLAS/BLIS/MKL), that call is vendor CBLAS.
/// `bench_packed_against_accelerate` (2026-10-01, M5 Pro, loaded) put the
/// crossover between 4K and 8K multiply-adds: the two paths tie at 16x16x32,
/// Accelerate is 1.6x faster at 24x24x24, 5x at 64x64x128 and 27-41x at
/// 1x768x768, where the packed path re-packs the whole weight for one row.
/// Without vendor BLAS the call is `sgemm_tile`, which has not been measured
/// against the packed kernel at small sizes, so the cutoff stays where the
/// packed path starts splitting tiles across threads (two `TASK_MACS`).
#[cfg(any(target_os = "macos", feature = "cblas"))]
pub const FAST_WHOLE_CALL_MACS: usize = 1 << 13;
/// See the vendor-BLAS definition.
#[cfg(not(any(target_os = "macos", feature = "cblas")))]
pub const FAST_WHOLE_CALL_MACS: usize = 2 * TASK_MACS;

/// Minimum multiply-adds per thread before [`simd_tiles_into`] hands tiles to
/// the pool's workers. It was set when the tiles ran on scoped threads (a
/// 34-70 µs spawn and a fresh packing buffer per worker, plus output tile
/// windows); the tiles now run on the persistent pool, and the floor has not
/// been re-measured there. Below it, [`simd_tiles_into`] runs one call inline
/// on the calling thread.
const SIMD_TILES_MIN_MACS_PER_THREAD: usize = 2 * TASK_MACS;

#[cfg(test)]
thread_local! {
    /// Whole calls entered on this thread: (vendor BLAS, `sgemm_tile`).
    static WHOLE_CALLS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Whole calls entered on this thread so far: (vendor BLAS, `sgemm_tile`).
#[cfg(test)]
pub(crate) fn whole_calls() -> (usize, usize) {
    WHOLE_CALLS.with(std::cell::Cell::get)
}

/// `a [m, k] · b [k, n]` under `numerics` bypasses the packed kernel.
///
/// Only a fast CPU provider (Accelerate on macOS, CBLAS when enabled off
/// macOS, or the portable tile elsewhere) takes that path. Exact selects
/// [`ojas_core::GemmProvider::CpuReference`].
pub(crate) fn whole_call(numerics: Numerics, m: usize, k: usize, n: usize) -> bool {
    let provider = ojas_core::GemmProvider::select(numerics, BackendId::Cpu);
    let fast_cpu = matches!(
        provider,
        ojas_core::GemmProvider::Accelerate
            | ojas_core::GemmProvider::Cblas
            | ojas_core::GemmProvider::PortableFast
    );
    fast_cpu && m.saturating_mul(n).saturating_mul(k) >= FAST_WHOLE_CALL_MACS
}

/// Read-only strided matrix: element `(i, j)` is `data[i * rs + j * cs]`.
///
/// It borrows its values, so a tensor's own storage
/// ([`ojas_core::Tensor::f32_slice`]) is an operand with no copy. The pool's
/// tasks are `'static`, so a pass that must read the operand on several
/// threads runs on [`crate::pool::scoped`] instead.
#[derive(Clone, Copy)]
pub(crate) struct Mat<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub cols: usize,
    pub rs: usize,
    pub cs: usize,
}

impl<'a> Mat<'a> {
    pub(crate) fn row_major(data: &'a [f32], rows: usize, cols: usize) -> Self {
        Self {
            data,
            rows,
            cols,
            rs: cols,
            cs: 1,
        }
    }

    pub(crate) fn t(&self) -> Self {
        Self {
            data: self.data,
            rows: self.cols,
            cols: self.rows,
            rs: self.cs,
            cs: self.rs,
        }
    }

    /// Every index the view can reach is inside `data`.
    fn check(&self, op: &'static str) -> Result<(), OjasError> {
        if self.rows == 0 || self.cols == 0 {
            return Ok(());
        }
        let last = (self.rows - 1).checked_mul(self.rs).and_then(|a| {
            (self.cols - 1)
                .checked_mul(self.cs)
                .and_then(|b| a.checked_add(b))
        });
        match last {
            Some(last) if last < self.data.len() => Ok(()),
            _ => Err(shape(
                op,
                format!(
                    "gemm view {}x{} strides ({}, {}) exceeds data length {}",
                    self.rows,
                    self.cols,
                    self.rs,
                    self.cs,
                    self.data.len()
                ),
            )),
        }
    }
}

/// Panels of `W` lanes, `depth` reduction steps each, stored in chunks of
/// `per_chunk` panels so separate tasks can pack separate chunks.
struct Packed<const W: usize> {
    chunks: Vec<Vec<[f32; W]>>,
    per_chunk: usize,
    depth: usize,
}

impl<const W: usize> Packed<W> {
    fn panel(&self, index: usize, start: usize, len: usize) -> &[[f32; W]] {
        let chunk = &self.chunks[index / self.per_chunk];
        let base = (index % self.per_chunk) * self.depth + start;
        &chunk[base..base + len]
    }
}

/// Floats [`gemm`] allocates besides its `m * n` output.
///
/// The packed kernel packs both operands whole (`a + b`) and adds `m * n`
/// per-tile windows when [`plan`] cuts more than one tile. A Fast whole call
/// writes directly into `c` on persistent pool workers via
/// `ojas_simd::with_sgemm_tiles` (or Accelerate on macOS), so it allocates no
/// `m * n` tile windows; each participating worker keeps its thread-local
/// packing buffer (`ojas_simd::sgemm_tile_scratch` floats for the largest
/// tile). The charge for a whole call is the larger of `a + b` (standing in
/// for Accelerate's own allocations on macOS) and one packing buffer per
/// participating thread.
pub(crate) fn scratch(
    op: &'static str,
    exec: Exec<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<usize, OjasError> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(0);
    }
    let overflow = || OjasError::OutOfRange {
        op,
        detail: "gemm scratch length overflows".to_string(),
    };
    let a = product(op, &[m.div_ceil(MR), MR, k])?;
    let b = product(op, &[n.div_ceil(NR), NR, k])?;
    let mut packing = a.checked_add(b).ok_or_else(overflow)?;
    let tiles = plan(exec, m, n, k);
    let is_whole = whole_call(exec.numerics, m, k, n);
    if is_whole {
        let threads = exec.pool.threads().clamp(1, tiles.count());
        let per_thread = ojas_simd::sgemm_tile_scratch(tiles.tm, tiles.tn, k);
        packing = packing.max(product(op, &[threads, per_thread])?);
    }
    let windows = if tiles.count() > 1 && !is_whole {
        product(op, &[m, n])?
    } else {
        0
    };
    packing.checked_add(windows).ok_or_else(overflow)
}

/// Floats (4-byte equivalents) of thread-local BF16 packing buffers needed for
/// a BF16 GEMM or Gram call of shape `(m, k, n)` under `exec`.
pub(crate) fn bf16_scratch(
    op: &'static str,
    exec: Exec<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<usize, OjasError> {
    if m == 0 || n == 0 || k == 0 || !whole_call(exec.numerics, m, k, n) {
        return Ok(0);
    }
    let tiles = plan(exec, m, n, k);
    let threads = exec.pool.threads().clamp(1, tiles.count());
    let per_thread = ojas_simd::bf16_gemm_tile_scratch(tiles.tm, tiles.tn, k);
    product(op, &[threads, per_thread])
}

/// `A · B` as a row-major `[a.rows, b.cols]` vector.
pub(crate) fn gemm(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
) -> Result<Vec<f32>, OjasError> {
    let mut c = vec![0.0f32; operands(op, a, b)?];
    gemm_out(op, exec, a, b, &mut c)?;
    Ok(c)
}

/// [`gemm`] written into `c` (row-major `[a.rows, b.cols]`), for an output
/// that already lives in its tensor's buffer. What `c` held is never read,
/// so the bits are [`gemm`]'s whatever it held.
pub(crate) fn gemm_out(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
    c: &mut [f32],
) -> Result<(), OjasError> {
    let len = operands(op, a, b)?;
    if c.len() != len {
        return Err(shape(
            op,
            format!("gemm output length {} != {len}", c.len()),
        ));
    }
    gemm_into(op, exec, a, b, c, false)
}

/// `c = A · Aᵀ`, row-major `[a.rows, a.rows]`, for the Newton-Schulz Gram
/// product. What `c` held is never read.
///
/// A Fast whole call on macOS is one `ojas_simd::ssyrk_accelerate`: about
/// half the multiply-adds of the `A · Aᵀ` [`gemm_out`], and an exactly
/// symmetric result (measured on an M5 Pro at the Muon shapes `768 × 768`
/// to `2048 × 6144`, 0.46-0.94 of the time of the two-band `cblas_sgemm`
/// split it replaced, with the same bits as one whole `cblas_sgemm`;
/// `bench/results/2026-10-08-cpu-hot-paths`). Like that call, it runs on the
/// calling thread and the cancel hook is consulted once before it. A layout
/// Accelerate refuses, Exact numerics, a product below the whole-call
/// cutoff and every other platform run [`gemm_out`] against `a.t()`.
pub(crate) fn gram_out(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    c: &mut [f32],
) -> Result<(), OjasError> {
    let at = a.t();
    let len = operands(op, a, &at)?;
    if c.len() != len {
        return Err(shape(
            op,
            format!("gram output length {} != {len}", c.len()),
        ));
    }
    #[cfg(any(target_os = "macos", feature = "cblas"))]
    if !c.is_empty() && a.cols > 0 && whole_call(exec.numerics, a.rows, a.cols, a.rows) {
        use ojas_simd::SimdError;
        exec.pool.cancel_hook()()?;
        #[cfg(target_os = "macos")]
        let res = ojas_simd::ssyrk_accelerate(a.rows, a.cols, a.data, a.rs, a.cs, c, a.rows);
        #[cfg(all(not(target_os = "macos"), feature = "cblas"))]
        let res = ojas_simd::ssyrk_cblas(a.rows, a.cols, a.data, a.rs, a.cs, c, a.rows);
        match res {
            Ok(()) => {
                #[cfg(test)]
                WHOLE_CALLS.with(|calls| calls.set((calls.get().0 + 1, calls.get().1)));
                return Ok(());
            }
            Err(SimdError::UnsupportedLayout { .. } | SimdError::DimensionTooLarge { .. }) => {}
            Err(err) => return Err(simd_error(op, err)),
        }
    }
    #[cfg(not(target_os = "macos"))]
    if !c.is_empty() && a.cols > 0 && whole_call(exec.numerics, a.rows, a.cols, a.rows) {
        return simd_syrk_tiles_into(op, exec, a, c);
    }
    gemm_into(op, exec, a, &at, c, false)
}

/// `c = bf16(A) · bf16(B)` accumulated in `f32`, using `ojas_simd`'s native
/// BF16 GEMM on persistent pool workers.
pub(crate) fn bf16_gemm_out(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
    c: &mut [f32],
) -> Result<(), OjasError> {
    let len = operands(op, a, b)?;
    if c.len() != len {
        return Err(shape(
            op,
            format!("bf16 gemm output length {} != {len}", c.len()),
        ));
    }
    let (m, k, n) = (a.rows, a.cols, b.cols);
    if c.is_empty() {
        return Ok(());
    }
    if k == 0 {
        c.fill(0.0);
        return Ok(());
    }
    let tiles = plan(exec, m, n, k);
    let cancel = exec.pool.cancel_hook();
    if tiles.count() == 1 {
        cancel()?;
        return ojas_simd::bf16_gemm_tile(
            m, n, k, a.data, a.rs, a.cs, b.data, b.rs, b.cs, c, n, false,
        )
        .map_err(|err| simd_error(op, err));
    }
    ojas_simd::with_bf16_gemm_tiles(
        m,
        n,
        k,
        a.data,
        a.rs,
        a.cs,
        b.data,
        b.rs,
        b.cs,
        c,
        n,
        false,
        tiles.tm,
        tiles.tn,
        |tile_set| {
            let cancel = Arc::clone(&cancel);
            let results = exec.pool.run(tile_set.count(), move |t| {
                cancel()?;
                tile_ran(op, t, tile_set.run(t))?;
                Ok::<(), OjasError>(())
            })?;
            for r in results {
                r?;
            }
            Ok(())
        },
    )
    .map_err(|err| simd_error(op, err))?
}

/// `c = bf16(A) · bf16(Aᵀ)` accumulated in `f32`, computing only upper-triangle
/// tiles on persistent pool workers and mirroring to the lower triangle.
pub(crate) fn bf16_gram_out(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    c: &mut [f32],
) -> Result<(), OjasError> {
    let at = a.t();
    let len = operands(op, a, &at)?;
    if c.len() != len {
        return Err(shape(
            op,
            format!("bf16 gram output length {} != {len}", c.len()),
        ));
    }
    let (n, k) = (a.rows, a.cols);
    if c.is_empty() {
        return Ok(());
    }
    if k == 0 {
        c.fill(0.0);
        return Ok(());
    }
    let tiles = plan(exec, n, n, k);
    let cancel = exec.pool.cancel_hook();
    if tiles.count() == 1 {
        cancel()?;
        return ojas_simd::bf16_syrk_tile(n, k, a.data, a.rs, a.cs, c, n)
            .map_err(|err| simd_error(op, err));
    }
    let t_dim = tiles.tm.min(tiles.tn).max(1);
    ojas_simd::with_bf16_syrk_tiles(n, k, a.data, a.rs, a.cs, c, n, t_dim, |tile_set| {
        let cancel = Arc::clone(&cancel);
        let results = exec.pool.run(tile_set.count(), move |t| {
            cancel()?;
            tile_ran(op, t, tile_set.run(t))?;
            Ok::<(), OjasError>(())
        })?;
        for r in results {
            r?;
        }
        Ok(())
    })
    .map_err(|err| simd_error(op, err))?
}

/// `c += A · B`, `c` row-major `[a.rows, b.cols]`.
///
/// Every output continues from the value in `c` with the same steps
/// [`gemm`] takes from `+0.0`, so under [`Numerics::Exact`] a reduction
/// split into consecutive pieces of `k`, accumulated in order into a zeroed
/// `c`, gives the bits of one [`gemm`] over the whole `k`. A Fast whole call
/// passes `accumulate` to `ojas-simd`. Besides [`scratch`], a product that
/// [`plan`] splits across tasks holds an `m * n` copy of `c`.
pub(crate) fn gemm_acc(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
    c: &mut [f32],
) -> Result<(), OjasError> {
    let len = operands(op, a, b)?;
    if c.len() != len {
        return Err(shape(
            op,
            format!("gemm accumulator length {} != {len}", c.len()),
        ));
    }
    gemm_into(op, exec, a, b, c, true)
}

/// Inner dimensions agree and both views stay inside their data. Returns the
/// output length.
fn operands(op: &'static str, a: &Mat, b: &Mat) -> Result<usize, OjasError> {
    if b.rows != a.cols {
        return Err(shape(
            op,
            format!(
                "gemm inner dims {}x{} · {}x{} differ",
                a.rows, a.cols, b.rows, b.cols
            ),
        ));
    }
    a.check(op)?;
    b.check(op)?;
    product(op, &[a.rows, b.cols])
}

/// `c = A · B` without reading what `c` held, or `c += A · B` with
/// `accumulate`.
fn gemm_into(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
    c: &mut [f32],
    accumulate: bool,
) -> Result<(), OjasError> {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    if c.is_empty() {
        return Ok(());
    }
    if k == 0 {
        // Each output is the empty sum, `+0.0`, as `ojas_simd::sgemm_tile`
        // gives at `k == 0`; every other path overwrites `c` too.
        if !accumulate {
            c.fill(0.0);
        }
        return Ok(());
    }
    if whole_call(exec.numerics, m, k, n) {
        #[cfg(any(target_os = "macos", feature = "cblas"))]
        {
            // Vendor BLAS cannot be interrupted, so the hook is consulted
            // once before the call and not while it runs.
            exec.pool.cancel_hook()()?;
            if vendor_blas_into(op, a, b, c, accumulate)? {
                return Ok(());
            }
        }
        return simd_tiles_into(op, exec, a, b, c, accumulate);
    }
    if m == 1 && (b.rs == 1 || b.cs == 1) {
        return gemv_into(exec, a, b, c, accumulate);
    }
    packed_into(exec, a, b, c, accumulate)
}

/// Output columns per [`gemv_into`] piece, in multiply-adds: a quarter of a
/// [`TASK_MACS`], since a one-row product streams `B` once and is bound by
/// memory, not by the multiply-adds a packed tile spends.
const GEMV_PIECE_MACS: usize = TASK_MACS / 4;
/// Columns the dot form of [`gemv_into`] carries at once.
const GEMV_COLS: usize = 8;

/// One output row (`m == 1`) without packing: [`gemm_into`] below the
/// whole-call cutoff when `B` runs contiguously along the reduction
/// (`x · Wᵀ`, `b.rs == 1`) or along the outputs (`g · W`, `b.cs == 1`).
/// The packed path would copy all of `B` into panels for one row and spend
/// five of its six panel rows on zero padding.
///
/// Each output keeps one accumulator, from `+0.0` (or its value in `c` with
/// `accumulate`), stepped for `k` ascending with the packed kernel's own
/// step: `acc + a * b` under Exact, [`fma`] under Fast. That is the packed
/// kernel's chain, so the bits are its bits. Pieces of whole columns run on
/// [`scoped`] threads and write `c` in place; the cut changes no bit.
fn gemv_into(
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
    c: &mut [f32],
    accumulate: bool,
) -> Result<(), OjasError> {
    let (k, n) = (a.cols, b.cols);
    let gathered;
    let x = if a.cs == 1 {
        &a.data[..k]
    } else {
        gathered = Vec::from_fn(k, |p| a.data[p * a.cs]);
        &gathered[..]
    };
    let fast = exec.numerics == Numerics::Fast;
    let cancel = exec.pool.cancel_hook();
    let min_cols = (GEMV_PIECE_MACS / k).max(1);
    scoped::chunks_into(exec, c, n, 1, min_cols, |cols, out| {
        cancel()?;
        if !accumulate {
            out.fill(0.0);
        }
        match (b.rs == 1, fast) {
            (true, false) => gemv_dot::<false>(x, b, cols.start, out),
            (true, true) => gemv_dot::<true>(x, b, cols.start, out),
            (false, false) => gemv_axpy::<false>(x, b, cols.start, out),
            (false, true) => gemv_axpy::<true>(x, b, cols.start, out),
        }
        Ok(())
    })?;
    Ok(())
}

/// The packed kernels' step: [`steps_fast`] or [`steps_exact`].
#[inline(always)]
fn gemv_step<const FAST: bool>(acc: f32, a: f32, b: f32) -> f32 {
    if FAST {
        fma(a, b, acc)
    } else {
        acc + a * b
    }
}

/// `out[j] += x · B[:, col0 + j]` with `B`'s columns contiguous (`b.rs ==
/// 1`). [`GEMV_COLS`] columns at a time, eight reduction steps of each
/// loaded together, so the inner step is one vector step across columns.
fn gemv_dot<const FAST: bool>(x: &[f32], b: &Mat, col0: usize, out: &mut [f32]) {
    let k = x.len();
    let column = |j: usize| &b.data[(col0 + j) * b.cs..][..k];
    let (blocks, rest) = out.as_chunks_mut::<GEMV_COLS>();
    for (blk, acc) in blocks.iter_mut().enumerate() {
        let cols: [&[f32]; GEMV_COLS] = std::array::from_fn(|l| column(blk * GEMV_COLS + l));
        let mut r = *acc;
        let (xs, x_tail) = x.as_chunks::<8>();
        for (q, xs) in xs.iter().enumerate() {
            let w: [[f32; 8]; GEMV_COLS] = std::array::from_fn(|l| {
                <[f32; 8]>::try_from(&cols[l][8 * q..8 * q + 8]).unwrap_or([0.0; 8])
            });
            for (s, &xv) in xs.iter().enumerate() {
                for l in 0..GEMV_COLS {
                    r[l] = gemv_step::<FAST>(r[l], xv, w[l][s]);
                }
            }
        }
        let tail = k - x_tail.len();
        for (s, &xv) in x_tail.iter().enumerate() {
            for l in 0..GEMV_COLS {
                r[l] = gemv_step::<FAST>(r[l], xv, cols[l][tail + s]);
            }
        }
        *acc = r;
    }
    let done = blocks.len() * GEMV_COLS;
    for (j, acc) in rest.iter_mut().enumerate() {
        let col = column(done + j);
        *acc = x
            .iter()
            .zip(col)
            .fold(*acc, |acc, (&xv, &bv)| gemv_step::<FAST>(acc, xv, bv));
    }
}

/// `out[j] += x · B[:, col0 + j]` with `B`'s rows contiguous (`b.cs == 1`):
/// for each reduction step, one row of `B` scaled into every output.
fn gemv_axpy<const FAST: bool>(x: &[f32], b: &Mat, col0: usize, out: &mut [f32]) {
    let len = out.len();
    for (p, &xv) in x.iter().enumerate() {
        let row = &b.data[p * b.rs + col0..][..len];
        for (acc, &bv) in out.iter_mut().zip(row) {
            *acc = gemv_step::<FAST>(*acc, xv, bv);
        }
    }
}

/// The packed kernel over output tiles on the pool: [`gemm_into`] below the
/// whole-call cutoff. `c` is non-empty and `k > 0`.
fn packed_into(
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
    c: &mut [f32],
    accumulate: bool,
) -> Result<(), OjasError> {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    let bl = blocking(exec.numerics);
    let pa = Arc::new(pack::<MR>(exec, a.data, m, a.rs, k, a.cs)?);
    let pb = Arc::new(pack::<NR>(exec, b.data, n, b.cs, k, b.rs)?);
    let tiles = plan(exec, m, n, k);
    let cancel = exec.pool.cancel_hook();
    if tiles.count() == 1 {
        // The one tile runs here, so a panic in it (a cancel hook can) is the
        // error the pooled tiles would have returned.
        return guarded(|| macro_tile(&pa, &pb, 0..m, 0..n, k, bl, c, cancel.as_ref(), accumulate));
    }
    let init = accumulate.then(|| Arc::new(c.to_vec()));
    let parts = exec.pool.run(tiles.count(), {
        let cancel = Arc::clone(&cancel);
        move |t| {
            let (rows, cols) = tiles.tile(t);
            let mut w = window(init.as_deref().map(Vec::as_slice), n, &rows, &cols);
            macro_tile(
                &pa,
                &pb,
                rows,
                cols,
                k,
                bl,
                &mut w,
                cancel.as_ref(),
                accumulate,
            )
            .map(|()| w)
        }
    })?;
    let parts = parts.into_iter().collect::<Result<Vec<_>, _>>()?;
    assemble(tiles, &parts, c);
    Ok(())
}

/// A tile's row-major window: zeros, or a copy of `init` (row-major, `n`
/// columns) to accumulate onto.
fn window(init: Option<&[f32]>, n: usize, rows: &Range<usize>, cols: &Range<usize>) -> Vec<f32> {
    match init {
        None => vec![0.0f32; rows.len() * cols.len()],
        Some(c) => {
            let mut w = Vec::with_capacity(rows.len() * cols.len());
            for row in rows.clone() {
                w.extend_from_slice(&c[row * n + cols.start..row * n + cols.end]);
            }
            w
        }
    }
}

/// [`vendor_blas_into`] over a fresh output. `None` when vendor BLAS refused.
#[cfg(all(test, any(target_os = "macos", feature = "cblas")))]
fn vendor_blas(
    op: &'static str,
    a: &Mat,
    b: &Mat,
    len: usize,
) -> Result<Option<Vec<f32>>, OjasError> {
    let mut c = vec![0.0f32; len];
    Ok(vendor_blas_into(op, a, b, &mut c, false)?.then_some(c))
}

/// One `cblas_sgemm` over the whole product, on the calling thread. `false`
/// (with `c` untouched) when vendor BLAS cannot address a view, so the caller
/// falls back.
#[cfg(any(target_os = "macos", feature = "cblas"))]
fn vendor_blas_into(
    op: &'static str,
    a: &Mat,
    b: &Mat,
    c: &mut [f32],
    accumulate: bool,
) -> Result<bool, OjasError> {
    use ojas_simd::SimdError;
    let (m, k, n) = (a.rows, a.cols, b.cols);
    #[cfg(target_os = "macos")]
    let res = ojas_simd::sgemm_accelerate(
        m, n, k, a.data, a.rs, a.cs, b.data, b.rs, b.cs, c, n, accumulate,
    );
    #[cfg(all(not(target_os = "macos"), feature = "cblas"))]
    let res = ojas_simd::sgemm_cblas(
        m, n, k, a.data, a.rs, a.cs, b.data, b.rs, b.cs, c, n, accumulate,
    );
    match res {
        Ok(()) => {
            #[cfg(test)]
            WHOLE_CALLS.with(|calls| calls.set((calls.get().0 + 1, calls.get().1)));
            Ok(true)
        }
        Err(SimdError::UnsupportedLayout { .. } | SimdError::DimensionTooLarge { .. }) => Ok(false),
        Err(err) => Err(simd_error(op, err)),
    }
}

/// [`simd_tiles_into`] over a fresh output.
#[cfg(test)]
fn simd_tiles(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
    len: usize,
) -> Result<Vec<f32>, OjasError> {
    let mut c = vec![0.0f32; len];
    simd_tiles_into(op, exec, a, b, &mut c, false)?;
    Ok(c)
}

/// `ojas_simd::sgemm_tile` on the [`plan`] tiles, each with the full `k`,
/// running directly on persistent [`crate::pool::Pool`] workers without
/// `std::thread::scope`, temporary tile windows, or assembly copies.
fn simd_tiles_into(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    b: &Mat,
    c: &mut [f32],
    accumulate: bool,
) -> Result<(), OjasError> {
    #[cfg(test)]
    WHOLE_CALLS.with(|calls| calls.set((calls.get().0, calls.get().1 + 1)));
    let (m, k, n) = (a.rows, a.cols, b.cols);
    let mut tiles = plan(exec, m, n, k);
    if tiles.count() == 1
        && m == 1
        && exec.pool.threads() > 1
        && n >= 64
        && n.saturating_mul(k) >= TASK_MACS
    {
        let tn = n.div_ceil(exec.pool.threads()).max(32);
        tiles = Tiles { m, n, tm: 1, tn };
    }
    let cancel = exec.pool.cancel_hook();
    let macs = m.saturating_mul(n).saturating_mul(k);
    let inline_floor = exec
        .pool
        .threads()
        .saturating_mul(SIMD_TILES_MIN_MACS_PER_THREAD);
    if tiles.count() == 1 || macs < inline_floor {
        cancel()?;
        return ojas_simd::sgemm_tile(
            m, n, k, a.data, a.rs, a.cs, b.data, b.rs, b.cs, c, n, accumulate,
        )
        .map_err(|err| simd_error(op, err));
    }
    ojas_simd::with_sgemm_tiles(
        m,
        n,
        k,
        a.data,
        a.rs,
        a.cs,
        b.data,
        b.rs,
        b.cs,
        c,
        n,
        accumulate,
        tiles.tm,
        tiles.tn,
        |tile_set| {
            let cancel = Arc::clone(&cancel);
            let results = exec.pool.run(tile_set.count(), move |t| {
                cancel()?;
                tile_ran(op, t, tile_set.run(t))?;
                Ok::<(), OjasError>(())
            })?;
            for r in results {
                r?;
            }
            Ok(())
        },
    )
    .map_err(|err| simd_error(op, err))?
}

/// Symmetric `ojas_simd::ssyrk_tile` on upper-triangle tiles over persistent
/// [`crate::pool::Pool`] workers, mirroring the upper triangle to the lower
/// triangle on completion.
#[cfg(not(target_os = "macos"))]
fn simd_syrk_tiles_into(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    c: &mut [f32],
) -> Result<(), OjasError> {
    #[cfg(test)]
    WHOLE_CALLS.with(|calls| calls.set((calls.get().0, calls.get().1 + 1)));
    let (n, k) = (a.rows, a.cols);
    let tiles = plan(exec, n, n, k);
    let cancel = exec.pool.cancel_hook();
    if tiles.count() == 1 {
        cancel()?;
        return ojas_simd::ssyrk_tile(n, k, a.data, a.rs, a.cs, c, n)
            .map_err(|err| simd_error(op, err));
    }
    let t_dim = tiles.tm.min(tiles.tn).max(1);
    ojas_simd::with_ssyrk_tiles(n, k, a.data, a.rs, a.cs, c, n, t_dim, |tile_set| {
        let cancel = Arc::clone(&cancel);
        let results = exec.pool.run(tile_set.count(), move |t| {
            cancel()?;
            tile_ran(op, t, tile_set.run(t))?;
            Ok::<(), OjasError>(())
        })?;
        for r in results {
            r?;
        }
        Ok(())
    })
    .map_err(|err| simd_error(op, err))?
}

/// A tile the pool was handed must have run: `Ok(false)` (the index already claimed, or the
/// tile set's scope closed) would leave part of the output unwritten, so it is an error, never
/// a silent skip.
fn tile_ran(
    op: &'static str,
    t: usize,
    ran: Result<bool, ojas_simd::SimdError>,
) -> Result<(), OjasError> {
    if ran.map_err(|err| simd_error(op, err))? {
        Ok(())
    } else {
        Err(OjasError::Backend {
            id: BackendId::Cpu,
            detail: format!("{op}: tile {t} did not run (already claimed, or its scope closed)"),
        })
    }
}

fn simd_error(op: &'static str, err: ojas_simd::SimdError) -> OjasError {
    OjasError::Backend {
        id: BackendId::Cpu,
        detail: format!("{op}: ojas-simd refused a validated gemm view: {err}"),
    }
}

/// Copy the per-tile row-major windows into the row-major `[m, n]` output.
fn assemble(tiles: Tiles, parts: &[Vec<f32>], c: &mut [f32]) {
    let n = tiles.n;
    for (t, part) in parts.iter().enumerate() {
        let (rows, cols) = tiles.tile(t);
        let width = cols.len();
        for (local, row) in rows.enumerate() {
            c[row * n + cols.start..row * n + cols.end]
                .copy_from_slice(&part[local * width..(local + 1) * width]);
        }
    }
}

/// Output tiles of `tm` x `tn` (multiples of `MR` x `NR`).
#[derive(Clone, Copy)]
struct Tiles {
    m: usize,
    n: usize,
    tm: usize,
    tn: usize,
}

impl Tiles {
    fn col_tiles(&self) -> usize {
        self.n.div_ceil(self.tn)
    }

    fn count(&self) -> usize {
        self.m.div_ceil(self.tm) * self.col_tiles()
    }

    fn tile(&self, t: usize) -> (Range<usize>, Range<usize>) {
        let (r, c) = (t / self.col_tiles(), t % self.col_tiles());
        (
            r * self.tm..((r + 1) * self.tm).min(self.m),
            c * self.tn..((c + 1) * self.tn).min(self.n),
        )
    }
}

/// `a [m, k] · b [k, n]` runs as one task on the calling thread.
pub(crate) fn single_task(exec: Exec<'_>, m: usize, k: usize, n: usize) -> bool {
    plan(exec, m, n, k).count() == 1
}

/// One tile on one thread or below two [`TASK_MACS`]; otherwise cache-sized
/// tiles, halved until there is one per [`TASK_MACS`], at most
/// [`TILES_PER_THREAD`] per thread. The plan never changes an
/// output's arithmetic, only which task computes it.
fn plan(exec: Exec<'_>, m: usize, n: usize, k: usize) -> Tiles {
    let one = Tiles { m, n, tm: m, tn: n };
    let threads = exec.pool.threads();
    let macs = m.saturating_mul(n).saturating_mul(k);
    let target = (macs / TASK_MACS).min(threads.saturating_mul(TILES_PER_THREAD));
    if threads <= 1 || target < 2 {
        return one;
    }
    let bl = blocking(exec.numerics);
    let mut tiles = Tiles {
        m,
        n,
        tm: bl.mc.min(round_up(m, MR)),
        tn: bl.nc.min(round_up(n, NR)),
    };
    while tiles.count() < target {
        if tiles.tm >= tiles.tn && tiles.tm > MR {
            tiles.tm = round_up(tiles.tm / 2, MR);
        } else if tiles.tn > NR {
            tiles.tn = round_up(tiles.tn / 2, NR);
        } else if tiles.tm > MR {
            tiles.tm = round_up(tiles.tm / 2, MR);
        } else {
            break;
        }
    }
    if tiles.count() <= 1 {
        one
    } else {
        tiles
    }
}

fn round_up(value: usize, unit: usize) -> usize {
    value.div_ceil(unit).max(1) * unit
}

/// `c` is the row-major `rows x cols` window of the output. Without
/// `accumulate` it holds `+0.0` and the first reduction block starts from
/// that without reading it; with `accumulate` every block loads `c`.
#[allow(clippy::too_many_arguments)]
fn macro_tile(
    pa: &Packed<MR>,
    pb: &Packed<NR>,
    rows: Range<usize>,
    cols: Range<usize>,
    k: usize,
    bl: Blocking,
    c: &mut [f32],
    cancel: &dyn Fn() -> Result<(), OjasError>,
    accumulate: bool,
) -> Result<(), OjasError> {
    let ldc = cols.len();
    let mut jc = cols.start;
    while jc < cols.end {
        let jc_end = (jc + bl.nc).min(cols.end);
        let mut pc = 0;
        while pc < k {
            let kc = bl.kc.min(k - pc);
            let mut ic = rows.start;
            while ic < rows.end {
                // Between row panels, before this panel's first reduction step.
                // Later `k` blocks of the same panel are not interrupted.
                if pc == 0 && jc == cols.start {
                    cancel()?;
                }
                let ic_end = (ic + bl.mc).min(rows.end);
                let mut jr = jc;
                while jr < jc_end {
                    let nr = NR.min(jc_end - jr);
                    let b_panel = pb.panel(jr / NR, pc, kc);
                    let mut ir = ic;
                    while ir < ic_end {
                        let mr = MR.min(ic_end - ir);
                        let a_panel = pa.panel(ir / MR, pc, kc);
                        let offset = (ir - rows.start) * ldc + (jr - cols.start);
                        let fresh = pc == 0 && !accumulate;
                        (bl.kernel)(mr, nr, kc, a_panel, b_panel, &mut c[offset..], ldc, fresh);
                        ir += MR;
                    }
                    jr += NR;
                }
                ic = ic_end;
            }
            pc += kc;
        }
        jc = jc_end;
    }
    Ok(())
}

/// Pack `groups` lanes (stride `gs`) of `depth` steps (stride `ds`) into
/// `W`-lane panels, zero-padding the last panel. A large pack splits its
/// panels across [`scoped`] threads, which read `data` where it is.
fn pack<const W: usize>(
    exec: Exec<'_>,
    data: &[f32],
    groups: usize,
    gs: usize,
    depth: usize,
    ds: usize,
) -> Result<Packed<W>, OjasError> {
    let panels = groups.div_ceil(W);
    let floats = panels.saturating_mul(W).saturating_mul(depth);
    let pieces = if floats < PACK_PAR_MIN {
        1
    } else {
        exec.split(panels, 1)
    };
    let per_chunk = panels.div_ceil(pieces).max(1);
    let chunk_count = panels.div_ceil(per_chunk);
    let chunks = if chunk_count <= 1 {
        vec![guarded(|| {
            Ok(pack_range::<W>(data, groups, gs, depth, ds, 0..panels))
        })?]
    } else {
        scoped::map(exec, chunk_count, |c| {
            let start = c * per_chunk;
            let end = (start + per_chunk).min(panels);
            Ok(pack_range::<W>(data, groups, gs, depth, ds, start..end))
        })?
    };
    Ok(Packed {
        chunks,
        per_chunk,
        depth,
    })
}

/// Panels in order, `depth` slots each. Lanes at or past `groups` are zero.
fn pack_range<const W: usize>(
    data: &[f32],
    groups: usize,
    gs: usize,
    depth: usize,
    ds: usize,
    panels: Range<usize>,
) -> Vec<[f32; W]> {
    let mut out = Vec::with_capacity(panels.len() * depth);
    for panel in panels {
        let g0 = panel * W;
        let width = W.min(groups - g0);
        if gs == 1 && width == W {
            // Fixed-size copies; a slice copy of runtime length is a memmove call.
            out.extend((0..depth).map(|p| {
                let base = g0 + p * ds;
                <[f32; W]>::try_from(&data[base..base + W]).unwrap_or([0.0f32; W])
            }));
        } else if gs == 1 {
            out.extend((0..depth).map(|p| {
                let base = g0 + p * ds;
                let mut slot = [0.0f32; W];
                slot[..width].copy_from_slice(&data[base..base + width]);
                slot
            }));
        } else if ds == 1 {
            // Each lane is `depth` contiguous values, so this is a transpose:
            // four lanes by four steps at a time, four loads and four stores.
            let start = out.len();
            out.resize(start + depth, [0.0f32; W]);
            let dst = &mut out[start..];
            let quads = width / 4 * 4;
            for lane in (0..quads).step_by(4) {
                let row = |r: usize| &data[(g0 + lane + r) * gs..][..depth];
                let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
                let blocks = dst
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(r0.as_chunks::<4>().0)
                    .zip(r1.as_chunks::<4>().0)
                    .zip(r2.as_chunks::<4>().0)
                    .zip(r3.as_chunks::<4>().0);
                for ((((d, &a0), &a1), &a2), &a3) in blocks {
                    for (i, slot) in d.iter_mut().enumerate() {
                        slot[lane..lane + 4].copy_from_slice(&[a0[i], a1[i], a2[i], a3[i]]);
                    }
                }
                let tail = depth / 4 * 4;
                for (r, run) in [r0, r1, r2, r3].into_iter().enumerate() {
                    for (slot, &value) in dst[tail..].iter_mut().zip(&run[tail..]) {
                        slot[lane + r] = value;
                    }
                }
            }
            for lane in quads..width {
                let run = &data[(g0 + lane) * gs..][..depth];
                for (slot, &value) in dst.iter_mut().zip(run) {
                    slot[lane] = value;
                }
            }
        } else {
            out.extend((0..depth).map(|p| {
                let mut slot = [0.0f32; W];
                for (lane, value) in slot.iter_mut().enumerate().take(width) {
                    *value = data[(g0 + lane) * gs + p * ds];
                }
                slot
            }));
        }
    }
    out
}

/// Four lanes; LLVM maps each to one 128-bit vector register.
type Lanes = [f32; 4];
const GROUPS: usize = NR / 4;
type Acc = [[Lanes; GROUPS]; MR];

/// The accumulator a [`TileKernel`] starts from: `+0.0` on the first
/// reduction block (what `c` holds then), the partial sums in `c` after.
#[inline(always)]
fn start_tile(m: usize, n: usize, c: &[f32], ldc: usize, fresh: bool) -> Acc {
    if fresh {
        [[[0.0f32; 4]; GROUPS]; MR]
    } else {
        load_tile(m, n, c, ldc)
    }
}

fn load_tile(m: usize, n: usize, c: &[f32], ldc: usize) -> Acc {
    let mut acc = [[[0.0f32; 4]; GROUPS]; MR];
    if n == NR {
        for (i, row) in acc.iter_mut().enumerate().take(m) {
            for (g, lanes) in row.iter_mut().enumerate() {
                let at = i * ldc + 4 * g;
                if let Ok(src) = <[f32; 4]>::try_from(&c[at..at + 4]) {
                    *lanes = src;
                }
            }
        }
        return acc;
    }
    for (i, row) in acc.iter_mut().enumerate().take(m) {
        let src = &c[i * ldc..i * ldc + n];
        for (j, &value) in src.iter().enumerate() {
            row[j / 4][j % 4] = value;
        }
    }
    acc
}

fn store_tile(acc: &Acc, m: usize, n: usize, c: &mut [f32], ldc: usize) {
    if n == NR {
        for (i, row) in acc.iter().enumerate().take(m) {
            for (g, lanes) in row.iter().enumerate() {
                let at = i * ldc + 4 * g;
                c[at..at + 4].copy_from_slice(lanes);
            }
        }
        return;
    }
    for (i, row) in acc.iter().enumerate().take(m) {
        let dst = &mut c[i * ldc..i * ldc + n];
        for (j, slot) in dst.iter_mut().enumerate() {
            *slot = row[j / 4][j % 4];
        }
    }
}

#[inline(always)]
fn lanes(b: &[f32; NR], g: usize) -> Lanes {
    [b[4 * g], b[4 * g + 1], b[4 * g + 2], b[4 * g + 3]]
}

#[allow(clippy::too_many_arguments)]
fn tile_exact(
    m: usize,
    n: usize,
    k: usize,
    a_panel: &[[f32; MR]],
    b_panel: &[[f32; NR]],
    c_tile: &mut [f32],
    ldc: usize,
    fresh: bool,
) {
    let mut acc = start_tile(m, n, c_tile, ldc, fresh);
    steps_exact(&mut acc, &a_panel[..k], &b_panel[..k]);
    store_tile(&acc, m, n, c_tile, ldc);
}

/// Kept out of line so the accumulator is only indexed by constants and
/// stays in registers. `acc + s * b`, two roundings, no fusion.
#[inline(never)]
#[allow(clippy::needless_range_loop)]
fn steps_exact(acc: &mut Acc, a: &[[f32; MR]], b: &[[f32; NR]]) {
    let mut r = *acc;
    for (av, bv) in a.iter().zip(b) {
        for i in 0..MR {
            let s = [av[i]; 4];
            for g in 0..GROUPS {
                let bl = lanes(bv, g);
                let c = r[i][g];
                r[i][g] = [
                    c[0] + s[0] * bl[0],
                    c[1] + s[1] * bl[1],
                    c[2] + s[2] * bl[2],
                    c[3] + s[3] * bl[3],
                ];
            }
        }
    }
    *acc = r;
}

#[allow(clippy::too_many_arguments)]
fn tile_fast(
    m: usize,
    n: usize,
    k: usize,
    a_panel: &[[f32; MR]],
    b_panel: &[[f32; NR]],
    c_tile: &mut [f32],
    ldc: usize,
    fresh: bool,
) {
    let mut acc = start_tile(m, n, c_tile, ldc, fresh);
    steps_fast(&mut acc, &a_panel[..k], &b_panel[..k]);
    store_tile(&acc, m, n, c_tile, ldc);
}

/// `mul_add` lowers to a vector FMA where the target has one. Without a
/// hardware FMA it would call the libm routine per lane, so that target keeps
/// a multiply and an add (still a fixed, thread-independent order).
#[inline(never)]
#[allow(clippy::needless_range_loop)]
fn steps_fast(acc: &mut Acc, a: &[[f32; MR]], b: &[[f32; NR]]) {
    let mut r = *acc;
    for (av, bv) in a.iter().zip(b) {
        for i in 0..MR {
            let s = av[i];
            for g in 0..GROUPS {
                let bl = lanes(bv, g);
                let c = r[i][g];
                r[i][g] = [
                    fma(s, bl[0], c[0]),
                    fma(s, bl[1], c[1]),
                    fma(s, bl[2], c[2]),
                    fma(s, bl[3], c[3]),
                ];
            }
        }
    }
    *acc = r;
}

#[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
#[inline(always)]
pub(crate) fn fma(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

#[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
#[inline(always)]
pub(crate) fn fma(a: f32, b: f32, c: f32) -> f32 {
    a * b + c
}

/// Read-only view of an MLX-affine quantised weight `[rows, cols]` (group size 64),
/// unpacked directly into `NR`-wide `f32` micro-panels inside the tiled GEMM core
/// without materialising a full `[rows, cols]` dense matrix.
#[derive(Clone, Copy)]
pub(crate) struct AffineWeight<'a> {
    pub packed: &'a [u32],
    pub scales: &'a [u16],
    pub biases: &'a [u16],
    pub spec: ojas_core::AffineSpec,
    /// Output features (rows of the logical `[rows, cols]` weight).
    pub rows: usize,
    /// Input features (columns of the logical `[rows, cols]` weight, multiple of 64).
    pub cols: usize,
    /// `true` for `W^T` (`[cols, rows]`, forward `X @ W^T`);
    /// `false` for `W` (`[rows, cols]`, backward-input `dY @ W`).
    pub transposed: bool,
}

impl AffineWeight<'_> {
    #[inline]
    fn b_rows(&self) -> usize {
        if self.transposed {
            self.cols
        } else {
            self.rows
        }
    }

    #[inline]
    fn b_cols(&self) -> usize {
        if self.transposed {
            self.rows
        } else {
            self.cols
        }
    }
}

/// Apple-GPU subnormal flush, matching `ojas_core::quant::dequantize_affine_bf16`.
#[inline(always)]
fn flush_subnormal(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0f32.copysign(x)
    } else {
        x
    }
}

/// Exact MLX-affine dequantisation of one code to `f32` via one BF16 rounding:
/// `bf16_to_f32(f32_to_bf16(flush(fma(scale, code, bias))))`.
/// Refuses non-finite results (from non-finite scales/biases or BF16 overflow).
#[inline(always)]
fn dequant_code(op: &'static str, scale: f32, bias: f32, code: u32) -> Result<f32, OjasError> {
    let r = flush_subnormal(scale.mul_add(code as f32, bias));
    if !r.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    let bits = ojas_core::f32_to_bf16(r);
    if bits & 0x7F80 == 0x7F80 {
        return Err(OjasError::NonFinite { op });
    }
    Ok(ojas_core::bf16_to_f32(bits))
}

/// Stream a finiteness check over an affine weight without allocating a dense matrix.
/// Used when `m == 0` so non-finite weights are still refused identically to dense paths.
fn scan_affine_finite(op: &'static str, q: &AffineWeight<'_>) -> Result<(), OjasError> {
    let per_word = q.spec.bits().codes_per_word();
    let lane_bits = q.spec.bits().bits();
    let mask = q.spec.bits().max_code();
    let wpg = q.spec.words_per_group();
    for (g, words) in q.packed.chunks_exact(wpg).enumerate() {
        let scale = flush_subnormal(ojas_core::bf16_to_f32(q.scales[g]));
        let bias = flush_subnormal(ojas_core::bf16_to_f32(q.biases[g]));
        for &word in words {
            for i in 0..per_word {
                let code = (word >> (lane_bits * i as u32)) & mask;
                let _ = dequant_code(op, scale, bias, code)?;
            }
        }
    }
    Ok(())
}

/// Floats [`gemm_q_out`] allocates besides its `m * n` output: packed `A`,
/// one `bl.kc x NR` micro-panel buffer per participating thread, and per-tile
/// output windows when [`plan`] cuts more than one tile. Never allocates `[out, in]`.
pub(crate) fn gemm_q_scratch(
    op: &'static str,
    exec: Exec<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> Result<usize, OjasError> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(0);
    }
    let overflow = || OjasError::OutOfRange {
        op,
        detail: "quantised gemm scratch length overflows".to_string(),
    };
    let a = product(op, &[m.div_ceil(MR), MR, k])?;
    let bl = blocking(exec.numerics);
    let tiles = plan(exec, m, n, k);
    let threads = exec.pool.threads().clamp(1, tiles.count());
    let b_panels = product(op, &[threads, bl.kc, NR])?;
    let windows = if tiles.count() > 1 {
        product(op, &[m, n])?
    } else {
        0
    };
    a.checked_add(b_panels)
        .and_then(|s| s.checked_add(windows))
        .ok_or_else(overflow)
}

/// `c = A · B_q`, where `B_q` is an MLX-affine quantised matrix unpacked on the
/// fly into `NR`-wide `f32` micro-panels.
///
/// Feeds the exact same `tile_exact` / `tile_fast` micro-kernels in ascending `k`
/// order, so under `Numerics::Exact` every output bit matches
/// `dequantize_affine_bf16_tensors` + `gemm_out` and is invariant across thread counts.
pub(crate) fn gemm_q_out(
    op: &'static str,
    exec: Exec<'_>,
    a: &Mat,
    q: &AffineWeight<'_>,
    c: &mut [f32],
) -> Result<(), OjasError> {
    let (m, k, n) = (a.rows, a.cols, q.b_cols());
    if q.b_rows() != k {
        return Err(shape(
            op,
            format!(
                "quantised gemm inner dims {}x{} · {}x{} differ",
                m,
                k,
                q.b_rows(),
                n
            ),
        ));
    }
    a.check(op)?;
    let len = product(op, &[m, n])?;
    if c.len() != len {
        return Err(shape(
            op,
            format!("quantised gemm output length {} != {len}", c.len()),
        ));
    }
    if c.is_empty() {
        return scan_affine_finite(op, q);
    }
    let bl = blocking(exec.numerics);
    let pa = pack::<MR>(exec, a.data, m, a.rs, k, a.cs)?;
    let tiles = plan(exec, m, n, k);
    let cancel = exec.pool.cancel_hook();
    if tiles.count() == 1 {
        return guarded(|| {
            let mut b_panel = vec![[0.0f32; NR]; bl.kc.min(k)];
            macro_tile_q(
                op,
                &pa,
                q,
                0..m,
                0..n,
                k,
                bl,
                &mut b_panel,
                c,
                cancel.as_ref(),
            )
        });
    }
    let parts = scoped::map(exec, tiles.count(), |t| {
        let (rows, cols) = tiles.tile(t);
        let mut w = vec![0.0f32; rows.len() * cols.len()];
        let mut b_panel = vec![[0.0f32; NR]; bl.kc.min(k)];
        macro_tile_q(
            op,
            &pa,
            q,
            rows,
            cols,
            k,
            bl,
            &mut b_panel,
            &mut w,
            cancel.as_ref(),
        )?;
        Ok(w)
    })?;
    assemble(tiles, &parts, c);
    Ok(())
}

/// Tiled GEMM over one output tile `rows x cols`, unpacking each `(pc, jr)` micro-panel
/// of `q` once into `b_panel` and reusing it across all `MR`-row strips of `rows`.
#[allow(clippy::too_many_arguments)]
fn macro_tile_q(
    op: &'static str,
    pa: &Packed<MR>,
    q: &AffineWeight<'_>,
    rows: Range<usize>,
    cols: Range<usize>,
    k: usize,
    bl: Blocking,
    b_panel: &mut [[f32; NR]],
    c: &mut [f32],
    cancel: &dyn Fn() -> Result<(), OjasError>,
) -> Result<(), OjasError> {
    let ldc = cols.len();
    let mut jc = cols.start;
    while jc < cols.end {
        let jc_end = (jc + bl.nc).min(cols.end);
        let mut pc = 0;
        while pc < k {
            let kc = bl.kc.min(k - pc);
            let mut jr = jc;
            while jr < jc_end {
                let nr = NR.min(jc_end - jr);
                unpack_b_panel(op, q, pc, kc, jr, nr, &mut b_panel[..kc])?;
                let mut ic = rows.start;
                while ic < rows.end {
                    if pc == 0 && jr == cols.start {
                        cancel()?;
                    }
                    let ic_end = (ic + bl.mc).min(rows.end);
                    let mut ir = ic;
                    while ir < ic_end {
                        let mr = MR.min(ic_end - ir);
                        let a_panel = pa.panel(ir / MR, pc, kc);
                        let offset = (ir - rows.start) * ldc + (jr - cols.start);
                        let fresh = pc == 0;
                        (bl.kernel)(
                            mr,
                            nr,
                            kc,
                            a_panel,
                            &b_panel[..kc],
                            &mut c[offset..],
                            ldc,
                            fresh,
                        );
                        ir += MR;
                    }
                    ic = ic_end;
                }
                jr += NR;
            }
            pc += kc;
        }
        jc = jc_end;
    }
    Ok(())
}

/// Unpack the `(pc..pc+kc) x (jr..jr+nr)` block of `q` into `b_panel[..kc]`,
/// zeroing padding lanes `nr..NR`.
#[allow(clippy::needless_range_loop)]
fn unpack_b_panel(
    op: &'static str,
    q: &AffineWeight<'_>,
    pc: usize,
    kc: usize,
    jr: usize,
    nr: usize,
    b_panel: &mut [[f32; NR]],
) -> Result<(), OjasError> {
    const GS: usize = ojas_core::AFFINE_GROUP_SIZE;
    let groups_per_row = q.cols / GS;
    let wpg = q.spec.words_per_group();
    let words_per_row = groups_per_row * wpg;

    if q.transposed {
        // B = W^T: pc..pc+kc indexes columns of W (multiple of GS=64), jr..jr+nr indexes rows of W.
        if nr < NR {
            for slot in b_panel.iter_mut() {
                slot[nr..NR].fill(0.0);
            }
        }
        let g_start = pc / GS;
        let g_count = kc / GS;
        match q.spec.bits() {
            ojas_core::AffineBits::Q4 => {
                for l in 0..nr {
                    let w_row = jr + l;
                    let s_base = w_row * groups_per_row + g_start;
                    let p_base = w_row * words_per_row + g_start * 8;
                    for g in 0..g_count {
                        let scale = flush_subnormal(ojas_core::bf16_to_f32(q.scales[s_base + g]));
                        let bias = flush_subnormal(ojas_core::bf16_to_f32(q.biases[s_base + g]));
                        let k_base = g * GS;
                        for w_idx in 0..8 {
                            let word = q.packed[p_base + g * 8 + w_idx];
                            let p0 = k_base + w_idx * 8;
                            for lane in 0..8 {
                                let code = (word >> (4 * lane as u32)) & 0xF;
                                b_panel[p0 + lane][l] = dequant_code(op, scale, bias, code)?;
                            }
                        }
                    }
                }
            }
            ojas_core::AffineBits::Q8 => {
                for l in 0..nr {
                    let w_row = jr + l;
                    let s_base = w_row * groups_per_row + g_start;
                    let p_base = w_row * words_per_row + g_start * 16;
                    for g in 0..g_count {
                        let scale = flush_subnormal(ojas_core::bf16_to_f32(q.scales[s_base + g]));
                        let bias = flush_subnormal(ojas_core::bf16_to_f32(q.biases[s_base + g]));
                        let k_base = g * GS;
                        for w_idx in 0..16 {
                            let word = q.packed[p_base + g * 16 + w_idx];
                            let p0 = k_base + w_idx * 4;
                            for lane in 0..4 {
                                let code = (word >> (8 * lane as u32)) & 0xFF;
                                b_panel[p0 + lane][l] = dequant_code(op, scale, bias, code)?;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // B = W: pc..pc+kc indexes rows of W, jr..jr+nr indexes columns of W.
        // Because jr is a multiple of NR=16 and GS=64, all nr <= 16 lanes share one group g = jr / 64.
        let g = jr / GS;
        match q.spec.bits() {
            ojas_core::AffineBits::Q4 => {
                let word_col = jr / 8;
                for (p, slot) in b_panel.iter_mut().enumerate() {
                    let w_row = pc + p;
                    let scale = flush_subnormal(ojas_core::bf16_to_f32(
                        q.scales[w_row * groups_per_row + g],
                    ));
                    let bias = flush_subnormal(ojas_core::bf16_to_f32(
                        q.biases[w_row * groups_per_row + g],
                    ));
                    let p_base = w_row * words_per_row + word_col;
                    if nr == NR {
                        let w0 = q.packed[p_base];
                        let w1 = q.packed[p_base + 1];
                        for lane in 0..8 {
                            slot[lane] =
                                dequant_code(op, scale, bias, (w0 >> (4 * lane as u32)) & 0xF)?;
                        }
                        for lane in 0..8 {
                            slot[8 + lane] =
                                dequant_code(op, scale, bias, (w1 >> (4 * lane as u32)) & 0xF)?;
                        }
                    } else {
                        for l in 0..nr {
                            let word = q.packed[p_base + l / 8];
                            let code = (word >> (4 * (l % 8) as u32)) & 0xF;
                            slot[l] = dequant_code(op, scale, bias, code)?;
                        }
                        slot[nr..NR].fill(0.0);
                    }
                }
            }
            ojas_core::AffineBits::Q8 => {
                let word_col = jr / 4;
                for (p, slot) in b_panel.iter_mut().enumerate() {
                    let w_row = pc + p;
                    let scale = flush_subnormal(ojas_core::bf16_to_f32(
                        q.scales[w_row * groups_per_row + g],
                    ));
                    let bias = flush_subnormal(ojas_core::bf16_to_f32(
                        q.biases[w_row * groups_per_row + g],
                    ));
                    let p_base = w_row * words_per_row + word_col;
                    if nr == NR {
                        for w_idx in 0..4 {
                            let word = q.packed[p_base + w_idx];
                            for lane in 0..4 {
                                slot[w_idx * 4 + lane] = dequant_code(
                                    op,
                                    scale,
                                    bias,
                                    (word >> (8 * lane as u32)) & 0xFF,
                                )?;
                            }
                        }
                    } else {
                        for l in 0..nr {
                            let word = q.packed[p_base + l / 4];
                            let code = (word >> (8 * (l % 4) as u32)) & 0xFF;
                            slot[l] = dequant_code(op, scale, bias, code)?;
                        }
                        slot[nr..NR].fill(0.0);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::Pool;

    fn naive(a: &Mat, b: &Mat) -> Vec<f32> {
        naive_from(&vec![0.0f32; a.rows * b.cols], a, b)
    }

    /// The Exact chain continued from `init`: `acc = init`, then
    /// `acc = acc + a * b` for `p` ascending, two roundings per step.
    fn naive_from(init: &[f32], a: &Mat, b: &Mat) -> Vec<f32> {
        let mut c = init.to_vec();
        for i in 0..a.rows {
            for j in 0..b.cols {
                let mut acc = c[i * b.cols + j];
                for p in 0..a.cols {
                    acc += a.data[i * a.rs + p * a.cs] * b.data[p * b.rs + j * b.cs];
                }
                c[i * b.cols + j] = acc;
            }
        }
        c
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn exact_matches_scalar_reference_on_every_stride_layout_and_thread_count() {
        let mut seed = 0x1234_5678u64;
        let mut rand = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        // Both sides of MR/NR, MC (72), NC (256) and KC (256).
        let shapes = [
            (1, 1, 1),
            (7, 9, 17),
            (71, 300, 73),
            (73, 11, 13),
            (65, 257, 63),
            (129, 255, 257),
            (64, 512, 256),
        ];
        for threads in [1usize, 2, 3, 7, 16, 18] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            for numerics in [Numerics::Exact] {
                let exec = Exec {
                    pool: &pool,
                    numerics,
                };
                for &(m, k, n) in &shapes {
                    let a_data: Vec<f32> = (0..m * k).map(|_| rand()).collect();
                    let b_data: Vec<f32> = (0..k * n).map(|_| rand()).collect();
                    let a = Mat::row_major(&a_data, m, k);
                    let b = Mat::row_major(&b_data, k, n);
                    // Row-major, transposed B, transposed A, both transposed.
                    let (at_data, bt_data) = (naive_t(&a), naive_t(&b));
                    let at = Mat::row_major(&at_data, k, m).t();
                    let bt = Mat::row_major(&bt_data, n, k).t();
                    // Neither stride is 1: the general packing path.
                    let (sa, sb) = (spread(&a), spread(&b));
                    let (as_, bs) = (sa.mat(), sb.mat());
                    let want = naive(&a, &b);
                    for (x, y) in [
                        (&a, &b),
                        (&a, &bt),
                        (&at, &b),
                        (&at, &bt),
                        (&as_, &bs),
                        (&as_, &bt),
                        (&at, &bs),
                    ] {
                        let got = gemm("test", exec, x, y).unwrap();
                        assert_eq!(bits(&got), bits(&want), "{m}x{k}x{n} threads {threads}");
                    }
                }
            }
        }
    }

    /// A one-row product takes `gemv_into` and gives the packed kernel's bits
    /// on both `B` layouts it serves, for strided and contiguous `A`, from
    /// zero and accumulated, under both numerics and any thread count.
    #[test]
    fn one_row_products_match_the_packed_kernel_bitwise() {
        let mut seed = 0x51ed_270bu64;
        let mut rand = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        // Both sides of GEMV_COLS and the eight-step blocks, and a shape
        // large enough to cut into several pieces.
        let shapes = [(1, 1), (7, 9), (8, 8), (17, 23), (300, 61), (768, 4100)];
        for threads in [1usize, 2, 4, 7] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            for numerics in [Numerics::Exact, Numerics::Fast] {
                let exec = Exec {
                    pool: &pool,
                    numerics,
                };
                for &(k, n) in &shapes {
                    if whole_call(numerics, 1, k, n) {
                        continue;
                    }
                    let a_data: Vec<f32> = (0..k).map(|_| rand()).collect();
                    let b_data: Vec<f32> = (0..k * n).map(|_| rand()).collect();
                    let init: Vec<f32> = (0..n).map(|_| rand()).collect();
                    let a = Mat::row_major(&a_data, 1, k);
                    let sa = spread(&a);
                    let a_spread = sa.mat();
                    let b = Mat::row_major(&b_data, k, n);
                    let bt_data = naive_t(&b);
                    let bt = Mat::row_major(&bt_data, n, k).t();
                    for (x, y) in [(&a, &b), (&a, &bt), (&a_spread, &b), (&a_spread, &bt)] {
                        let label = format!("1x{k}x{n} {numerics:?} threads {threads}");
                        for accumulate in [false, true] {
                            let mut want = init.clone();
                            packed_into(exec, x, y, &mut want, accumulate).unwrap();
                            let mut got = init.clone();
                            gemm_into("test", exec, x, y, &mut got, accumulate).unwrap();
                            assert_eq!(bits(&got), bits(&want), "{label} accumulate {accumulate}");
                        }
                    }
                }
            }
        }
    }

    /// One `mul_add` chain per output, `p` ascending from `+0.0`.
    fn naive_fma(a: &Mat, b: &Mat) -> Vec<f32> {
        naive_fma_from(&vec![0.0f32; a.rows * b.cols], a, b)
    }

    /// One `mul_add` chain per output, `p` ascending from `init`.
    fn naive_fma_from(init: &[f32], a: &Mat, b: &Mat) -> Vec<f32> {
        let mut c = init.to_vec();
        for i in 0..a.rows {
            for j in 0..b.cols {
                let mut acc = c[i * b.cols + j];
                for p in 0..a.cols {
                    acc = a.data[i * a.rs + p * a.cs].mul_add(b.data[p * b.rs + j * b.cs], acc);
                }
                c[i * b.cols + j] = acc;
            }
        }
        c
    }

    /// The off-macOS whole-call path: `sgemm_tile` over pool tiles gives the
    /// ascending FMA chain on every stride layout and thread count.
    #[test]
    fn simd_tiles_match_the_fma_chain_on_every_layout_and_thread_count() {
        let mut seed = 0x9e37_79b9u64;
        let mut rand = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        let shapes = [(1, 1, 1), (73, 11, 13), (129, 255, 257), (64, 512, 256)];
        for threads in [1usize, 2, 3, 7, 16, 18] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Fast,
            };
            for &(m, k, n) in &shapes {
                let a_data: Vec<f32> = (0..m * k).map(|_| rand()).collect();
                let b_data: Vec<f32> = (0..k * n).map(|_| rand()).collect();
                let a = Mat::row_major(&a_data, m, k);
                let b = Mat::row_major(&b_data, k, n);
                let (at_data, bt_data) = (naive_t(&a), naive_t(&b));
                let at = Mat::row_major(&at_data, k, m).t();
                let bt = Mat::row_major(&bt_data, n, k).t();
                let want = naive_fma(&a, &b);
                for (x, y) in [(&a, &b), (&a, &bt), (&at, &b), (&at, &bt)] {
                    let got = simd_tiles("test", exec, x, y, m * n).unwrap();
                    assert_eq!(bits(&got), bits(&want), "{m}x{k}x{n} threads {threads}");
                }
            }
        }
    }

    fn random(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// The chain a Fast product below the whole-call cutoff runs on this
    /// build: the FMA chain where [`fma`] lowers to a fused multiply-add
    /// (aarch64, or x86_64 compiled with the `fma` feature), and on any other
    /// build (a default x86_64 one) the Exact chain `acc + a * b`, because
    /// `mul_add` there would call libm per lane.
    fn fast_packed_chain(a: &Mat, b: &Mat) -> Vec<f32> {
        if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
            naive_fma(a, b)
        } else {
            naive(a, b)
        }
    }

    /// `(m, k, n)` shapes.
    type Shapes = Vec<(usize, usize, usize)>;

    /// Fast shapes `(m, k, n)` on both sides of [`FAST_WHOLE_CALL_MACS`], from
    /// whichever cutoff this target has: one row (the `gemv_into` path), small
    /// ones that cross MR, NR and the MC and KC blocks, `127x127x129` (below
    /// the off-macOS cutoff, above the macOS one), and the shapes with the
    /// fewest rows that are just below and at or above the cutoff.
    fn cutoff_shapes() -> (Shapes, Shapes) {
        let rows_at_cutoff = FAST_WHOLE_CALL_MACS.div_ceil(64 * 64);
        let shapes = [
            (1, 300, 17),
            (7, 9, 17),
            (73, 7, 13),
            (6, 40, 33),
            (128, 64, 96),
            (127, 127, 129),
            (rows_at_cutoff - 1, 64, 64),
            (rows_at_cutoff, 64, 64),
            (1, 128, FAST_WHOLE_CALL_MACS.div_ceil(128)),
        ];
        let (above, below): (Vec<_>, Vec<_>) = shapes
            .into_iter()
            .partition(|&(m, k, n)| whole_call(Numerics::Fast, m, k, n));
        assert!(below.len() >= 5 && above.len() >= 2, "{below:?} {above:?}");
        (below, above)
    }

    /// Both operand layouts a linear layer's `x · Wᵀ` and `g · W` give: `B`
    /// row-major and `B` stored transposed.
    fn with_layouts(m: usize, k: usize, n: usize, f: impl Fn(&Mat, &Mat, &str)) {
        let (ad, bd) = (random(m * k, 1), random(k * n, 2));
        let a = Mat::row_major(&ad, m, k);
        let b = Mat::row_major(&bd, k, n);
        let bt_data = naive_t(&b);
        let bt = Mat::row_major(&bt_data, n, k).t();
        f(&a, &b, &format!("{m}x{k}x{n} B row-major"));
        f(&a, &bt, &format!("{m}x{k}x{n} B transposed"));
    }

    /// Below the cutoff Fast is the packed kernel's chain, [`fast_packed_chain`]:
    /// on every target, at every thread count, for the packed kernel and
    /// `gemv_into` alike. The two chains differ on these operands, so a
    /// build that ran the other one is caught.
    #[test]
    fn fast_below_the_whole_call_cutoff_is_this_targets_packed_chain() {
        let (below, _) = cutoff_shapes();
        for threads in [1usize, 2, 3, 7, 16, 18] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Fast,
            };
            for &(m, k, n) in &below {
                with_layouts(m, k, n, |a, b, label| {
                    let got = gemm("test", exec, a, b).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&fast_packed_chain(a, b)),
                        "{label} t{threads}"
                    );
                    assert_ne!(bits(&naive_fma(a, b)), bits(&naive(a, b)), "{label}");
                });
            }
        }
    }

    /// At and above the cutoff Fast is a whole `ojas-simd` call on every
    /// target, so its arithmetic is the FMA chain whatever the build's
    /// `target_feature`s are. Off macOS that is `sgemm_tile`, bit for bit;
    /// on macOS it is Accelerate (or `sgemm_tile` where Accelerate refuses
    /// the layout), held to the bound any summation order meets.
    #[test]
    fn fast_at_the_whole_call_cutoff_is_the_ojas_simd_fma_chain() {
        let (_, above) = cutoff_shapes();
        for threads in [1usize, 2, 3, 7, 16, 18] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Fast,
            };
            for &(m, k, n) in &above {
                with_layouts(m, k, n, |a, b, label| {
                    let got = gemm("test", exec, a, b).unwrap();
                    if cfg!(any(target_os = "macos", feature = "cblas")) {
                        assert_close(
                            &got,
                            &vec![0.0; m * n],
                            a,
                            b,
                            &format!("{label} t{threads}"),
                        );
                    } else {
                        assert_eq!(bits(&got), bits(&naive_fma(a, b)), "{label} t{threads}");
                    }
                });
            }
        }
    }

    #[test]
    fn whole_call_cutoff_is_fast_only_and_shape_only() {
        #[cfg(any(target_os = "macos", feature = "cblas"))]
        assert_eq!(FAST_WHOLE_CALL_MACS, 1 << 13);
        #[cfg(not(any(target_os = "macos", feature = "cblas")))]
        assert_eq!(FAST_WHOLE_CALL_MACS, 2 * TASK_MACS);
        let c = FAST_WHOLE_CALL_MACS;
        assert!(whole_call(Numerics::Fast, c, 1, 1));
        assert!(whole_call(Numerics::Fast, 1, c, 1));
        assert!(!whole_call(Numerics::Fast, c - 1, 1, 1));
        assert!(!whole_call(Numerics::Exact, 2048, 2048, 2048));
        assert!(whole_call(Numerics::Fast, usize::MAX, usize::MAX, 2));
    }

    /// What `ojas_core::linear_forward_dims` returns for `[rows, kin]` by
    /// `[nout, kin]`.
    fn linear_dims(rows: usize, kin: usize, nout: usize) -> ojas_core::LinearDims {
        ojas_core::LinearDims {
            rows,
            in_features: kin,
            out_features: nout,
            out_shape: vec![rows, nout],
        }
    }

    /// Fast products at or above the cutoff make exactly one `ojas-simd`
    /// entry each, on the calling thread: Accelerate on macOS, `sgemm_tile`
    /// elsewhere. Smaller Fast products and every Exact product make none.
    #[test]
    fn fast_whole_products_take_one_ojas_simd_call_and_exact_never_does() {
        let budget = ojas_core::Budget::new(1 << 30);
        for threads in [1usize, 18] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            for numerics in [Numerics::Exact, Numerics::Fast] {
                let exec = Exec {
                    pool: &pool,
                    numerics,
                };
                for (rows, kin, nout) in [(7, 9, 17), (128, 64, 96), (256, 256, 256)] {
                    let x = random(rows * kin, 3);
                    let w = random(nout * kin, 4);
                    let g = random(rows * nout, 5);
                    let before = whole_calls();
                    let op = "test";
                    let dims = linear_dims(rows, kin, nout);
                    let mut y = vec![0.0f32; rows * nout];
                    crate::linalg::linear_forward(op, &budget, exec, &x, &w, &dims, &mut y)
                        .unwrap();
                    let (mut gx, mut gw) = (vec![0.0f32; rows * kin], vec![0.0f32; nout * kin]);
                    crate::linalg::linear_backward(
                        op,
                        &budget,
                        exec,
                        [&x, &w, &g],
                        &dims,
                        [&mut gx, &mut gw],
                    )
                    .unwrap();
                    let xm = Mat::row_major(&x, rows, kin);
                    gemm(op, exec, &xm, &xm.t()).unwrap();
                    let after = whole_calls();
                    let made = (after.0 - before.0, after.1 - before.1);
                    // Forward, the two backward products, then x·xᵀ.
                    let macs = [
                        rows * kin * nout,
                        rows * nout * kin,
                        nout * rows * kin,
                        rows * kin * rows,
                    ];
                    let calls = if numerics == Numerics::Fast {
                        macs.iter().filter(|&&m| m >= FAST_WHOLE_CALL_MACS).count()
                    } else {
                        0
                    };
                    let want = if cfg!(any(target_os = "macos", feature = "cblas")) {
                        (calls, 0)
                    } else {
                        (0, calls)
                    };
                    assert_eq!(
                        made, want,
                        "{numerics:?} {rows}x{kin}x{nout} threads {threads}: (vendor_blas, sgemm_tile)"
                    );
                }
            }
        }
    }

    /// `gram_out` is `A · Aᵀ` for a row-major `A` and for a transposed view
    /// (the Muon iterate's two layouts). Exact and a Fast product below the
    /// cutoff are `gemm_out`'s bits. A Fast whole call is one Accelerate
    /// call on macOS (`cblas_ssyrk`, exactly symmetric, within the f32
    /// error bound of the Exact product), and `gemm_out`'s bits elsewhere.
    #[test]
    fn gram_out_is_a_times_a_transpose_and_one_whole_call() {
        let pool = Arc::new(Pool::new(6).unwrap());
        for (r, c) in [(5usize, 7usize), (96, 160), (192, 64)] {
            let data = random(r * c, 21);
            for transposed in [false, true] {
                let a = if transposed {
                    Mat::row_major(&data, c, r).t()
                } else {
                    Mat::row_major(&data, r, c)
                };
                let exact = Exec {
                    pool: &pool,
                    numerics: Numerics::Exact,
                };
                let mut want = vec![0.0f32; r * r];
                gemm_out("test", exact, &a, &a.t(), &mut want).unwrap();
                let mut got = vec![f32::NAN; r * r];
                gram_out("test", exact, &a, &mut got).unwrap();
                assert_eq!(bits(&got), bits(&want), "Exact {r}x{c} t={transposed}");

                let fast = Exec {
                    pool: &pool,
                    numerics: Numerics::Fast,
                };
                let mut fast_gemm = vec![0.0f32; r * r];
                gemm_out("test", fast, &a, &a.t(), &mut fast_gemm).unwrap();
                let before = whole_calls();
                let mut got = vec![f32::NAN; r * r];
                gram_out("test", fast, &a, &mut got).unwrap();
                let made = (whole_calls().0 - before.0, whole_calls().1 - before.1);
                let what = format!("Fast {r}x{c} t={transposed}");
                if !whole_call(Numerics::Fast, r, c, r) {
                    assert_eq!(made, (0, 0), "{what}");
                    assert_eq!(bits(&got), bits(&fast_gemm), "{what}");
                } else if cfg!(any(target_os = "macos", feature = "cblas")) {
                    assert_eq!(made, (1, 0), "{what}");
                    for i in 0..r {
                        for j in 0..r {
                            let (g, e) = (got[i * r + j], want[i * r + j]);
                            assert_eq!(g.to_bits(), got[j * r + i].to_bits(), "{what} [{i},{j}]");
                            let mag: f32 = (0..c)
                                .map(|p| (data_at(&a, i, p) * data_at(&a, j, p)).abs())
                                .sum();
                            let tol = 2.0 * (c as f32 + 1.0) * f32::EPSILON * mag;
                            assert!((g - e).abs() <= tol, "{what} [{i},{j}] {g} vs {e}");
                        }
                    }
                } else {
                    assert_eq!(made, (0, 1), "{what}");
                    assert_eq!(bits(&got), bits(&fast_gemm), "{what}");
                }
            }
        }
        let a = Mat::row_major(&[1.0, 2.0], 1, 2);
        let err = gram_out(
            "test",
            Exec {
                pool: &pool,
                numerics: Numerics::Fast,
            },
            &a,
            &mut [0.0; 2],
        );
        assert!(matches!(err, Err(OjasError::Shape { .. })), "{err:?}");
    }

    fn data_at(a: &Mat, i: usize, j: usize) -> f32 {
        a.data[i * a.rs + j * a.cs]
    }

    /// One forward row makes `grad_w` an outer product of two contiguous
    /// vectors. A Fast product at or above the cutoff used to be a second
    /// whole call (`cblas_sgemm` on macOS), which memsets the gradient.
    /// It is the ascending `mul_add` from `+0.0` instead, so the backward
    /// makes one whole call (`grad_x`) rather than two.
    #[test]
    fn one_row_fast_weight_gradient_is_the_fma_outer_product() {
        let kin = 128usize;
        let nout = FAST_WHOLE_CALL_MACS.div_ceil(kin);
        let rows = 1usize;
        assert!(whole_call(Numerics::Fast, nout, rows, kin));
        assert!(whole_call(Numerics::Fast, rows, nout, kin));
        let budget = ojas_core::Budget::new(1 << 30);
        let dims = linear_dims(rows, kin, nout);
        let x = random(rows * kin, 11);
        let w = random(nout * kin, 12);
        let g = random(rows * nout, 13);
        let g_mat = Mat::row_major(&g, rows, nout);
        let x_mat = Mat::row_major(&x, rows, kin);
        let want_w = naive_fma(&g_mat.t(), &x_mat);
        for threads in [1usize, 6] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Fast,
            };
            let before = whole_calls();
            let (mut gx, mut gw) = (vec![0.0f32; rows * kin], vec![0.0f32; nout * kin]);
            let checked = crate::linalg::linear_backward(
                "test",
                &budget,
                exec,
                [&x, &w, &g],
                &dims,
                [&mut gx, &mut gw],
            )
            .unwrap();
            assert!(
                checked,
                "threads {threads}: grad_w was not checked as it was stored"
            );
            let after = whole_calls();
            let made = (after.0 - before.0, after.1 - before.1);
            let want_calls = if cfg!(any(target_os = "macos", feature = "cblas")) {
                (1, 0)
            } else {
                (0, 1)
            };
            assert_eq!(
                made, want_calls,
                "threads {threads}: (vendor_blas, sgemm_tile)"
            );
            assert_eq!(bits(&gw), bits(&want_w), "grad_w threads {threads}");
            assert!(gx.iter().all(|v| v.is_finite()), "grad_x threads {threads}");
        }
    }

    /// The one-row Fast path records `grad_w` finite from the store, without
    /// a second scan. An overflowing product is still [`OjasError::NonFinite`]
    /// and the outputs are not kept. The same for an overflowing `grad_x`,
    /// which is scanned after the store.
    #[test]
    fn one_row_nonfinite_products_are_refused_before_a_result_is_returned() {
        use crate::backend::CpuBackend;
        use ojas_core::{BackendModule, Tensor};
        let kin = 8usize;
        let nout = FAST_WHOLE_CALL_MACS.div_ceil(kin);
        assert!(whole_call(Numerics::Fast, nout, 1, kin));
        let budget = ojas_core::Budget::new(1 << 30);
        let cpu = CpuBackend::with_threads(budget.clone(), 6).unwrap();
        let refuse = |x: &[f32], w: &[f32], g: &[f32]| {
            let before = budget.live_bytes().unwrap();
            let xt = Tensor::from_f32(x, &[1, kin], &budget).unwrap();
            let wt = Tensor::from_f32(w, &[nout, kin], &budget).unwrap();
            let gt = Tensor::from_f32(g, &[1, nout], &budget).unwrap();
            let err = cpu.linear_backward(&xt, &wt, &gt).unwrap_err();
            assert!(
                matches!(
                    err,
                    OjasError::NonFinite {
                        op: "linear_backward"
                    }
                ),
                "{err:?}"
            );
            drop((xt, wt, gt));
            assert_eq!(budget.live_bytes().unwrap(), before);
        };
        let mut x = vec![1.0f32; kin];
        x[kin - 1] = 2.0;
        let mut g = vec![0.25f32; nout];
        g[nout - 1] = f32::MAX;
        refuse(&x, &vec![0.5f32; nout * kin], &g);
        let mut w = vec![1.0f32; nout * kin];
        let last = w.len() - 1;
        w[last] = f32::MAX;
        refuse(&vec![1.0f32; kin], &w, &vec![2.0f32; nout]);
    }

    /// A whole Fast call consults the cancel hook before it starts, so
    /// `linear_backward`'s two whole calls each see it: a hook that fails on
    /// its second call stops the backward after the first product.
    #[test]
    fn whole_calls_consult_the_cancel_hook_before_each_product() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (rows, kin, nout) = (128usize, 128usize, 128usize);
        assert!(whole_call(Numerics::Fast, rows, nout, kin));
        assert!(whole_call(Numerics::Fast, nout, rows, kin));
        let pool = Arc::new(Pool::new(3).unwrap());
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        pool.set_cancel(Arc::new(move || {
            if seen.fetch_add(1, Ordering::SeqCst) == 1 {
                Err(OjasError::Unsupported {
                    op: "test-cancel",
                    detail: "cancelled".to_string(),
                })
            } else {
                Ok(())
            }
        }));
        let exec = Exec {
            pool: &pool,
            numerics: Numerics::Fast,
        };
        let budget = ojas_core::Budget::new(1 << 30);
        let (mut gx, mut gw) = (vec![0.0f32; rows * kin], vec![0.0f32; nout * kin]);
        let err = crate::linalg::linear_backward(
            "test",
            &budget,
            exec,
            [
                &random(rows * kin, 1),
                &random(nout * kin, 2),
                &random(rows * nout, 3),
            ],
            &linear_dims(rows, kin, nout),
            [&mut gx, &mut gw],
        )
        .err();
        assert!(
            matches!(
                err,
                Some(OjasError::Unsupported {
                    op: "test-cancel",
                    ..
                })
            ),
            "{err:?}"
        );
        let made = calls.load(Ordering::SeqCst);
        if cfg!(any(target_os = "macos", feature = "cblas")) {
            assert_eq!(made, 2, "one check before each vendor BLAS call");
        } else {
            assert!(made >= 2, "{made}");
        }
    }

    /// A product of one tile runs on the caller. A panic in it (here the
    /// cancel hook, which `macro_tile` calls) is `Err(Backend)` with its text,
    /// as it is from the pooled tiles, not an unwind into the caller.
    #[test]
    fn a_panic_in_the_single_tile_product_is_a_backend_error() {
        let (m, k, n) = (4usize, 8usize, 4usize);
        let (a, b) = (random(m * k, 1), random(k * n, 2));
        for threads in [1usize, 4] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            pool.set_cancel(Arc::new(|| panic!("cancel hook exploded")));
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Exact,
            };
            let got = gemm(
                "test",
                exec,
                &Mat::row_major(&a, m, k),
                &Mat::row_major(&b, k, n),
            );
            match got {
                Err(OjasError::Backend { detail, .. }) => assert!(
                    detail.contains("cancel hook exploded"),
                    "threads {threads}: {detail}"
                ),
                other => panic!("threads {threads}: expected Backend, got {other:?}"),
            }
        }
    }

    /// Views vendor BLAS cannot address (no unit stride on either axis) fall
    /// back to `sgemm_tile`, which gives the FMA chain, for both `gemm` and
    /// `gram_out`.
    #[cfg(any(target_os = "macos", feature = "cblas"))]
    #[test]
    fn vendor_blas_refusal_falls_back_to_sgemm_tile() {
        let (m, k, n) = (128usize, 128usize, 128usize);
        assert!(whole_call(Numerics::Fast, m, k, n));
        let (ad, bd) = (random(2 * m * k, 6), random(k * n, 7));
        let a = Mat {
            data: &ad,
            rows: m,
            cols: k,
            rs: 2 * k,
            cs: 2,
        };
        let b = Mat::row_major(&bd, k, n);
        assert!(vendor_blas("test", &a, &b, m * n).unwrap().is_none());
        let pool = Arc::new(Pool::new(3).unwrap());
        let exec = Exec {
            pool: &pool,
            numerics: Numerics::Fast,
        };
        let before = whole_calls();
        let got = gemm("test", exec, &a, &b).unwrap();
        let after = whole_calls();
        assert_eq!((after.0 - before.0, after.1 - before.1), (0, 1));
        assert_eq!(bits(&got), bits(&naive_fma(&a, &b)));

        let before = whole_calls();
        let mut gram = vec![f32::NAN; m * m];
        gram_out("test", exec, &a, &mut gram).unwrap();
        let after = whole_calls();
        assert_eq!((after.0 - before.0, after.1 - before.1), (0, 1));
        assert_eq!(bits(&gram), bits(&naive_fma(&a, &a.t())));
    }

    /// A strided copy of a matrix, owned so a [`Mat`] can borrow it.
    struct Spread {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
        rs: usize,
        cs: usize,
    }

    impl Spread {
        fn mat(&self) -> Mat<'_> {
            Mat {
                data: &self.data,
                rows: self.rows,
                cols: self.cols,
                rs: self.rs,
                cs: self.cs,
            }
        }
    }

    /// The same matrix with row stride `2 * cols + 3` and column stride 2.
    /// Every slot outside the view is NaN, so reading one shows in the bits.
    fn spread(a: &Mat) -> Spread {
        let (rs, cs) = (2 * a.cols + 3, 2);
        let mut data = vec![f32::NAN; a.rows * rs];
        for i in 0..a.rows {
            for j in 0..a.cols {
                data[i * rs + j * cs] = a.data[i * a.rs + j * a.cs];
            }
        }
        Spread {
            data,
            rows: a.rows,
            cols: a.cols,
            rs,
            cs,
        }
    }

    fn naive_t(a: &Mat) -> Vec<f32> {
        let mut out = vec![0.0f32; a.rows * a.cols];
        for i in 0..a.rows {
            for j in 0..a.cols {
                out[j * a.rows + i] = a.data[i * a.rs + j * a.cs];
            }
        }
        out
    }

    #[test]
    fn shapes_past_two_task_macs_use_more_than_one_tile() {
        let pool = Arc::new(Pool::new(4).unwrap());
        let exec = Exec {
            pool: &pool,
            numerics: Numerics::Exact,
        };
        // 32 * 256 * 256 = 2 * TASK_MACS. plan(m, n, k).
        assert!(plan(exec, 32, 256, 256).count() > 1);
        // rows == 1, kin = 2048, nout = 1024.
        assert!(plan(exec, 1, 1024, 2048).count() > 1);
        // 64 * 96 * 128 = 786_432, one below the old PARALLEL_AT band and still one tile.
        assert_eq!(plan(exec, 64, 96, 128).count(), 1);
    }

    #[test]
    fn short_data_and_mismatched_inner_dims_are_shape_errors() {
        let pool = Arc::new(Pool::new(1).unwrap());
        let exec = Exec {
            pool: &pool,
            numerics: Numerics::Exact,
        };
        let (five, six) = (vec![1.0f32; 5], vec![1.0f32; 6]);
        let a = Mat::row_major(&five, 2, 3);
        let b = Mat::row_major(&six, 3, 2);
        assert!(matches!(
            gemm("t", exec, &a, &b),
            Err(OjasError::Shape { .. })
        ));
        let a = Mat::row_major(&six, 2, 3);
        let b = Mat::row_major(&six, 2, 3);
        assert!(matches!(
            gemm("t", exec, &a, &b),
            Err(OjasError::Shape { .. })
        ));
        let empty = Mat::row_major(&[], 0, 3);
        let b = Mat::row_major(&six, 3, 2);
        assert!(gemm("t", exec, &empty, &b).unwrap().is_empty());
    }

    /// Choices for the sweeps below, from the same LCG as [`random`].
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % n as u64) as usize
        }
    }

    /// An owned `rows x cols` operand: 0 row-major, 1 stored transposed,
    /// 2 strided with NaN in every slot outside the view ([`spread`]),
    /// 3 one row broadcast down (`rs == 0`), 4 one column broadcast across
    /// (`cs == 0`).
    fn layout(kind: usize, rows: usize, cols: usize, seed: u64) -> Spread {
        let base = random(rows * cols, seed);
        let own = |data, rs, cs| Spread {
            data,
            rows,
            cols,
            rs,
            cs,
        };
        match kind {
            0 => own(base, cols, 1),
            1 => own(naive_t(&Mat::row_major(&base, rows, cols)), 1, rows),
            2 => spread(&Mat::row_major(&base, rows, cols)),
            3 => own(random(cols, seed), 0, 1),
            _ => own(random(rows, seed), 1, 0),
        }
    }

    /// Bits equal at every output, except that any NaN matches any NaN.
    fn assert_same(got: &[f32], want: &[f32], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}");
        for (at, (g, w)) in got.iter().zip(want).enumerate() {
            let same = if w.is_nan() {
                g.is_nan()
            } else {
                g.to_bits() == w.to_bits()
            };
            assert!(same, "{label}: output {at} is {g:e}, want {w:e}");
        }
    }

    /// `c` is within `(k + 2) * 2^-24 * (|init| + sum_p |a * b|)` of
    /// `init + A·B` evaluated in f64: the bound for any summation order,
    /// for products that are one Accelerate call and so not a fixed chain.
    fn assert_close(c: &[f32], init: &[f32], a: &Mat, b: &Mat, label: &str) {
        let k = a.cols;
        let unit = f64::from(f32::EPSILON) / 2.0;
        for i in 0..a.rows {
            for j in 0..b.cols {
                let at = i * b.cols + j;
                let mut sum = f64::from(init[at]);
                let mut size = sum.abs();
                for p in 0..k {
                    let t = f64::from(a.data[i * a.rs + p * a.cs])
                        * f64::from(b.data[p * b.rs + j * b.cs]);
                    sum += t;
                    size += t.abs();
                }
                let tol = (k as f64 + 2.0) * unit * size;
                let err = (f64::from(c[at]) - sum).abs();
                assert!(
                    err <= tol,
                    "{label}: [{i}, {j}] = {:e}, f64 {sum:e}, tolerance {tol:e}",
                    c[at]
                );
            }
        }
    }

    /// `gemm_acc` over consecutive pieces of `k`, in order, gives the bits
    /// of the one product over the whole `k` continued from what `c` held:
    /// the Exact chain, and the Fast chain wherever no piece is one
    /// Accelerate call. Pieces cross KC (256 Exact, 512 Fast) and the
    /// larger pools split products into tiles. `fused_ce` relies on this.
    #[test]
    fn gemm_acc_over_split_k_continues_the_one_product_chain() {
        let fused = cfg!(any(target_arch = "aarch64", target_feature = "fma"));
        // (m, k, n, cuts): each cut starts a new piece of `k`.
        let cases: [(usize, usize, usize, &[usize]); 5] = [
            (7, 17, 9, &[1, 16]),
            (13, 600, 33, &[255, 256, 257, 511, 513]),
            (73, 300, 40, &[100, 256]),
            (6, 1030, 16, &[512, 1024]),
            (37, 260, 300, &[1, 2, 259]),
        ];
        for threads in [1usize, 3, 18] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            for numerics in [Numerics::Exact, Numerics::Fast] {
                let exec = Exec {
                    pool: &pool,
                    numerics,
                };
                for &(m, k, n, cuts) in &cases {
                    let (ad, bd) = (random(m * k, 21), random(k * n, 22));
                    let a = Mat::row_major(&ad, m, k);
                    let b = Mat::row_major(&bd, k, n);
                    let mut bounds = vec![0usize];
                    bounds.extend_from_slice(cuts);
                    bounds.push(k);
                    let mut signed = vec![0.0f32; m * n];
                    signed.iter_mut().step_by(3).for_each(|v| *v = -0.0);
                    for init in [vec![0.0f32; m * n], random(m * n, 23), signed] {
                        let mut c = init.clone();
                        let mut chain = true;
                        for piece in bounds.windows(2) {
                            let (p0, p1) = (piece[0], piece[1]);
                            chain &= !(cfg!(any(target_os = "macos", feature = "cblas"))
                                && whole_call(numerics, m, p1 - p0, n));
                            let ap = Mat {
                                data: &a.data[p0 * a.cs..],
                                rows: m,
                                cols: p1 - p0,
                                rs: a.rs,
                                cs: a.cs,
                            };
                            let bp = Mat {
                                data: &b.data[p0 * b.rs..],
                                rows: p1 - p0,
                                cols: n,
                                rs: b.rs,
                                cs: b.cs,
                            };
                            gemm_acc("test", exec, &ap, &bp, &mut c).unwrap();
                        }
                        let label =
                            format!("{numerics:?} {m}x{k}x{n} cuts {cuts:?} threads {threads}");
                        match numerics {
                            Numerics::Exact => {
                                assert_eq!(bits(&c), bits(&naive_from(&init, &a, &b)), "{label}")
                            }
                            Numerics::Fast if chain && fused => {
                                assert_eq!(
                                    bits(&c),
                                    bits(&naive_fma_from(&init, &a, &b)),
                                    "{label}"
                                )
                            }
                            Numerics::Fast => assert_close(&c, &init, &a, &b, &label),
                        }
                    }
                }
            }
        }
    }

    /// `gemm_out` writes every output and never reads what `c` held: NaN,
    /// infinities, `f32::MAX` or `-0.0` there leave `gemm`'s bits on every
    /// path, with `k == 0` giving the empty sum `+0.0` everywhere. A
    /// refused view or output length is an error that leaves `c` as it was.
    #[test]
    fn gemm_out_never_reads_what_the_output_held() {
        // Exact one tile, Exact tiled at 7 threads (64*300*256 is past two
        // TASK_MACS), Fast packed, Fast whole call, and k == 0. Each runs
        // row-major and through `spread`, which Accelerate refuses.
        let shapes = [
            (7usize, 17usize, 9usize),
            (64, 256, 300),
            (5, 3, 7),
            (128, 128, 128),
            (4, 0, 6),
            (1, 0, 1),
        ];
        let garbage = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -0.0];
        for threads in [1usize, 7] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            for numerics in [Numerics::Exact, Numerics::Fast] {
                let exec = Exec {
                    pool: &pool,
                    numerics,
                };
                for &(m, k, n) in &shapes {
                    let (ad, bd) = (random(m * k, 31), random(k * n, 32));
                    let a = Mat::row_major(&ad, m, k);
                    let b = Mat::row_major(&bd, k, n);
                    let (sa, sb) = (spread(&a), spread(&b));
                    for (x, y) in [(a, b), (sa.mat(), sb.mat())] {
                        let want = gemm("test", exec, &x, &y).unwrap();
                        if k == 0 {
                            assert!(want.iter().all(|v| v.to_bits() == 0), "{m}x0x{n}");
                        }
                        for fill in garbage {
                            let mut c = vec![fill; m * n];
                            gemm_out("test", exec, &x, &y, &mut c).unwrap();
                            let label = format!(
                                "{numerics:?} {m}x{k}x{n} rs {} threads {threads} held {fill:e}",
                                x.rs
                            );
                            assert_eq!(bits(&c), bits(&want), "{label}");
                        }
                    }
                }
                // Refusals: short data, an overflowing stride, a mismatched
                // inner dimension and a wrong output length.
                let six = vec![1.0f32; 6];
                let good = Mat::row_major(&six, 2, 3);
                let b = Mat::row_major(&six, 3, 2);
                let refused = [
                    (Mat::row_major(&six[..5], 2, 3), b, 4usize),
                    (
                        Mat {
                            data: &six,
                            rows: 2,
                            cols: 3,
                            rs: usize::MAX,
                            cs: 1,
                        },
                        b,
                        4,
                    ),
                    (good, Mat::row_major(&six, 2, 3), 6),
                    (good, b, 5),
                ];
                for (x, y, len) in refused {
                    let mut c = vec![f32::NAN; len];
                    let err = gemm_out("test", exec, &x, &y, &mut c).unwrap_err();
                    assert!(matches!(err, OjasError::Shape { .. }), "{err:?}");
                    assert!(
                        c.iter().all(|v| v.is_nan()),
                        "{numerics:?}: a refusal wrote c"
                    );
                }
            }
        }
    }

    /// Seeded sweep over shapes on every block edge, five operand layouts
    /// ([`layout`]), pools of 1 to 18 threads, both numerics, and
    /// `gemm_out` over a NaN-filled output or `gemm_acc` over a random one.
    /// Exact gives the two-rounding chain's bits. Fast gives the FMA
    /// chain's bits unless the product was one Accelerate call, which is
    /// held to the f64 bound. Strided operands hold NaN outside the view,
    /// so a read past it shows in the bits.
    #[test]
    fn random_views_on_every_path_match_their_reference() {
        const CASES: usize = 240;
        // Up to four TASK_MACS, so the larger pools split some products.
        const MAX_MACS: usize = 4 * TASK_MACS;
        let fused = cfg!(any(target_arch = "aarch64", target_feature = "fma"));
        let edges = [
            1usize, 2, 5, 6, 7, 15, 16, 17, 71, 72, 73, 143, 144, 145, 255, 256, 257, 511, 512, 513,
        ];
        let pools: Vec<Arc<Pool>> = [1usize, 2, 7, 18]
            .iter()
            .map(|&t| Arc::new(Pool::new(t).unwrap()))
            .collect();
        let mut rng = Lcg(0x0005_eed0_f0a5);
        // (Exact, Fast chain, Fast Accelerate) cases checked.
        let mut seen = [0usize; 3];
        for case in 0..CASES {
            let dim = |rng: &mut Lcg| {
                if rng.below(4) == 0 {
                    1 + rng.below(40)
                } else {
                    edges[rng.below(edges.len())]
                }
            };
            let (m, k, n) = loop {
                let (m, k, n) = (dim(&mut rng), dim(&mut rng), dim(&mut rng));
                if m * k * n <= MAX_MACS {
                    break (m, k, n);
                }
            };
            // Half the operands are row-major or transposed, which
            // Accelerate can address; the rest draw from all five.
            let kind = |rng: &mut Lcg| {
                if rng.below(2) == 0 {
                    rng.below(2)
                } else {
                    rng.below(5)
                }
            };
            let (ka, kb) = (kind(&mut rng), kind(&mut rng));
            let seed = 1000 + 4 * case as u64;
            let (sa, sb) = (layout(ka, m, k, seed), layout(kb, k, n, seed + 1));
            let (a, b) = (sa.mat(), sb.mat());
            let pool = &pools[rng.below(pools.len())];
            let numerics = if rng.below(2) == 0 {
                Numerics::Exact
            } else {
                Numerics::Fast
            };
            let exec = Exec { pool, numerics };
            let accumulate = rng.below(2) == 0;
            let init = if accumulate {
                random(m * n, seed + 2)
            } else {
                vec![0.0f32; m * n]
            };
            let mut c = if accumulate {
                init.clone()
            } else {
                vec![f32::NAN; m * n]
            };
            let before = whole_calls();
            if accumulate {
                gemm_acc("test", exec, &a, &b, &mut c).unwrap();
            } else {
                gemm_out("test", exec, &a, &b, &mut c).unwrap();
            }
            let accelerated = whole_calls().0 > before.0;
            let label = format!(
                "case {case}: {numerics:?} {m}x{k}x{n} A layout {ka} B layout {kb} threads {} accumulate {accumulate}",
                pool.threads()
            );
            match numerics {
                Numerics::Exact => {
                    assert!(!accelerated, "{label}");
                    assert_eq!(bits(&c), bits(&naive_from(&init, &a, &b)), "{label}");
                    seen[0] += 1;
                }
                Numerics::Fast if !accelerated && fused => {
                    assert_eq!(bits(&c), bits(&naive_fma_from(&init, &a, &b)), "{label}");
                    seen[1] += 1;
                }
                Numerics::Fast => {
                    assert_close(&c, &init, &a, &b, &label);
                    seen[2] += 1;
                }
            }
        }
        // The sweep reached each path, so a pass is not a skipped check.
        // Without a compile-time FMA feature (a default x86_64 build) the Fast
        // products are held to the f64 bound instead, so they count there.
        let fast = if fused { seen[1] } else { seen[1] + seen[2] };
        assert!(seen[0] >= 60 && fast >= 30, "{seen:?}");
        if cfg!(any(target_os = "macos", feature = "cblas")) {
            assert!(seen[2] >= 15, "{seen:?}");
        }
    }

    /// NaN, infinities, signed zeros, subnormals and products that overflow
    /// give the reference chain's bits (any NaN for a NaN) on the Exact and
    /// Fast chains, on one thread and tiled across seven, continuing from
    /// `+0.0` or from `-0.0`.
    #[test]
    fn nonfinite_and_signed_zero_operands_follow_the_reference_chain() {
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::MAX,
            -f32::MAX,
            f32::MIN_POSITIVE / 8.0,
        ];
        let sprinkle = |len: usize, seed: u64, every: usize| {
            let mut v = random(len, seed);
            for (i, x) in v
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| i.is_multiple_of(every))
            {
                *x = specials[(i / every) % specials.len()];
            }
            v
        };
        let fused = cfg!(any(target_arch = "aarch64", target_feature = "fma"));
        // One tile, then 64*256*128 = 2 * TASK_MACS, tiled across 7.
        for &(m, k, n) in &[(7usize, 17usize, 9usize), (64, 256, 128)] {
            let a_sets = [
                sprinkle(m * k, 41, 29),
                sprinkle(m * k, 42, 3),
                vec![-0.0f32; m * k],
            ];
            let b_sets = [
                sprinkle(k * n, 43, 31),
                sprinkle(k * n, 44, 5),
                vec![1.0f32; k * n],
            ];
            for threads in [1usize, 7] {
                let pool = Arc::new(Pool::new(threads).unwrap());
                for numerics in [Numerics::Exact, Numerics::Fast] {
                    let exec = Exec {
                        pool: &pool,
                        numerics,
                    };
                    for (ad, bd) in a_sets.iter().zip(&b_sets) {
                        let a = Mat::row_major(ad, m, k);
                        let b = Mat::row_major(bd, k, n);
                        for init in [vec![0.0f32; m * n], vec![-0.0f32; m * n]] {
                            let mut c = init.clone();
                            let before = whole_calls();
                            gemm_acc("test", exec, &a, &b, &mut c).unwrap();
                            if whole_calls().0 > before.0 {
                                // One Accelerate call: no fixed chain.
                                continue;
                            }
                            let label = format!(
                                "{numerics:?} {m}x{k}x{n} threads {threads} init {:e}",
                                init[0]
                            );
                            match numerics {
                                Numerics::Exact => {
                                    assert_same(&c, &naive_from(&init, &a, &b), &label)
                                }
                                Numerics::Fast if fused => {
                                    assert_same(&c, &naive_fma_from(&init, &a, &b), &label)
                                }
                                Numerics::Fast => {}
                            }
                        }
                    }
                }
            }
        }
    }

    /// Fast packed kernel against one Accelerate call, per shape, on a
    /// 6-thread pool and on one thread (the attention blocks' pool-free
    /// `Exec`). Each cell is the minimum over interleaved rounds of the mean
    /// of a batch of calls, so small shapes are not timer-bound.
    #[cfg(any(target_os = "macos", feature = "cblas"))]
    #[test]
    #[ignore = "timing sweep; run with --ignored --nocapture --test-threads=1"]
    fn bench_packed_against_accelerate() {
        use std::time::Instant;
        const ROUNDS: usize = 9;
        let shapes: &[(usize, usize, usize)] = &[
            (1, 64, 64),
            (1, 256, 256),
            (4, 32, 32),
            (16, 16, 32),
            (20, 20, 20),
            (24, 24, 24),
            (16, 32, 32),
            (28, 28, 28),
            (8, 16, 64),
            (1, 768, 768),
            (1, 768, 2048),
            (1, 2048, 768),
            (2, 768, 768),
            (8, 64, 64),
            (16, 16, 16),
            (32, 32, 32),
            (48, 48, 48),
            (64, 64, 64),
            (64, 64, 128),
            (64, 128, 64),
            (96, 96, 96),
            (128, 64, 128),
            (64, 64, 256),
            (64, 256, 64),
            (112, 112, 112),
            (128, 128, 127),
        ];
        for threads in [6usize, 1] {
            let pool = Arc::new(Pool::new(threads).unwrap());
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Fast,
            };
            for &(m, k, n) in shapes {
                let macs = m * k * n;
                let fill = |len: usize, salt: u32| -> Vec<f32> {
                    (0..len)
                        .map(|i| {
                            ((i as u32).wrapping_mul(2_654_435_761) ^ salt) as f32 / u32::MAX as f32
                                - 0.5
                        })
                        .collect()
                };
                let (ad, bd) = (fill(m * k, 7), fill(k * n, 11));
                let a = Mat::row_major(&ad, m, k);
                let b = Mat::row_major(&bd, k, n);
                let iters = ((1usize << 24) / macs).clamp(4, 4000);
                let mut c = vec![0.0f32; m * n];
                let (mut packed, mut accel) = (f64::MAX, f64::MAX);
                for _ in 0..ROUNDS {
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        c.fill(0.0);
                        packed_into(exec, &a, &b, &mut c, false).unwrap();
                    }
                    packed = packed.min(t0.elapsed().as_secs_f64() / iters as f64);
                    std::hint::black_box(&c);
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        c.fill(0.0);
                        assert!(vendor_blas_into("bench", &a, &b, &mut c, false).unwrap());
                    }
                    accel = accel.min(t0.elapsed().as_secs_f64() / iters as f64);
                    std::hint::black_box(&c);
                }
                println!(
                    "GEMM_SWEEP threads={threads} m={m} k={k} n={n} macs={macs} packed_us={:.2} accel_us={:.2} ratio={:.2}",
                    packed * 1e6,
                    accel * 1e6,
                    packed / accel
                );
            }
        }
    }

    #[test]
    fn simd_tiles_runs_on_persistent_pool_and_matches_single_thread() {
        let (m, k, n) = (128, 256, 128);
        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i * 37) % 101) as f32 * 0.01 - 0.5)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i * 53) % 97) as f32 * 0.01 - 0.5)
            .collect();
        let a = Mat::row_major(&a_data, m, k);
        let b = Mat::row_major(&b_data, k, n);

        let p1 = Arc::new(Pool::new(1).unwrap());
        let e1 = Exec {
            pool: &p1,
            numerics: Numerics::Fast,
        };
        let mut ref_out = vec![0.0f32; m * n];
        simd_tiles_into("test", e1, &a, &b, &mut ref_out, false).unwrap();

        let p4 = Arc::new(Pool::new(4).unwrap());
        let e4 = Exec {
            pool: &p4,
            numerics: Numerics::Fast,
        };
        assert!(plan(e4, m, n, k).count() > 1);

        // Dispatch a scoped tile set directly on the pool and verify every tile
        // runs on either the caller or a persistent `ojas-cpu-w*` pool worker.
        let caller = std::thread::current().id();
        let tiles = plan(e4, m, n, k);
        let mut out = vec![0.0f32; m * n];
        let tile_threads: Vec<(std::thread::ThreadId, String)> = ojas_simd::with_sgemm_tiles(
            m,
            n,
            k,
            a.data,
            a.rs,
            a.cs,
            b.data,
            b.rs,
            b.cs,
            &mut out,
            n,
            false,
            tiles.tm,
            tiles.tn,
            |tile_set| {
                Ok::<_, OjasError>(
                    p4.run(tile_set.count(), move |t| {
                        tile_set.run(t).unwrap();
                        let cur = std::thread::current();
                        (cur.id(), cur.name().unwrap_or("").to_string())
                    })
                    .unwrap(),
                )
            },
        )
        .unwrap()
        .unwrap();
        let mut saw_worker = false;
        for (tid, name) in tile_threads {
            if name.starts_with("ojas-cpu-w") {
                saw_worker = true;
            } else {
                assert_eq!(
                    tid, caller,
                    "tile ran on unexpected thread {tid:?} ({name:?}) outside persistent pool"
                );
            }
        }
        assert!(saw_worker, "expected at least one tile on a pool worker");
        for (i, (&got, &want)) in out.iter().zip(&ref_out).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "mismatch at {i}");
        }

        // Also verify `simd_tiles_into` with `accumulate = true`.
        let mut acc_ref: Vec<f32> = (0..m * n).map(|i| (i % 19) as f32 * 0.25).collect();
        let mut acc_got = acc_ref.clone();
        simd_tiles_into("test", e1, &a, &b, &mut acc_ref, true).unwrap();
        simd_tiles_into("test", e4, &a, &b, &mut acc_got, true).unwrap();
        for (i, (&got, &want)) in acc_got.iter().zip(&acc_ref).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "acc mismatch at {i}");
        }
    }

    #[test]
    fn gram_out_is_symmetric_and_bit_identical_across_threads() {
        let (n, k) = (129, 257);
        let a_data: Vec<f32> = (0..n * k)
            .map(|i| ((i * 29 + 7) % 89) as f32 * 0.02 - 0.8)
            .collect();
        let a = Mat::row_major(&a_data, n, k);
        let at = a.t();

        let p1 = Arc::new(Pool::new(1).unwrap());
        let e1 = Exec {
            pool: &p1,
            numerics: Numerics::Fast,
        };
        let mut baseline = vec![0.0f32; n * n];
        gram_out("test_gram", e1, &a, &mut baseline).unwrap();

        for i in 0..n {
            for j in 0..n {
                assert_eq!(
                    baseline[i * n + j].to_bits(),
                    baseline[j * n + i].to_bits(),
                    "not symmetric at ({i}, {j})"
                );
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            let mut gemm_ref = vec![0.0f32; n * n];
            gemm_out("test_gemm", e1, &a, &at, &mut gemm_ref).unwrap();
            for (i, (&g, &r)) in baseline.iter().zip(&gemm_ref).enumerate() {
                assert_eq!(g.to_bits(), r.to_bits(), "gram != gemm at {i}");
            }
        }
        #[cfg(target_os = "macos")]
        let _ = at;

        for threads in 2..=6 {
            let pool = Arc::new(Pool::new(threads).unwrap());
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Fast,
            };
            let mut out = vec![0.0f32; n * n];
            gram_out("test_gram", exec, &a, &mut out).unwrap();
            for (i, (&got, &want)) in out.iter().zip(&baseline).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "threads={threads} mismatch at {i}"
                );
            }
        }
    }

    #[test]
    fn bf16_gemm_and_gram_are_thread_invariant_and_accurate() {
        let (m, k, n) = (129, 257, 131);
        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i * 31 + 3) % 73) as f32 * 0.02 - 0.7)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i * 41 + 5) % 79) as f32 * 0.02 - 0.7)
            .collect();
        let a = Mat::row_major(&a_data, m, k);
        let b = Mat::row_major(&b_data, k, n);

        let p1 = Arc::new(Pool::new(1).unwrap());
        let e1 = Exec {
            pool: &p1,
            numerics: Numerics::Fast,
        };
        let mut base_gemm = vec![0.0f32; m * n];
        bf16_gemm_out("test_bf16_gemm", e1, &a, &b, &mut base_gemm).unwrap();
        let mut base_gram = vec![0.0f32; m * m];
        bf16_gram_out("test_bf16_gram", e1, &a, &mut base_gram).unwrap();

        for i in 0..m {
            for j in 0..m {
                assert_eq!(
                    base_gram[i * m + j].to_bits(),
                    base_gram[j * m + i].to_bits(),
                    "bf16 gram not symmetric at ({i}, {j})"
                );
            }
        }

        // Check against f64 reference of rounded-to-bf16 inputs.
        let rbf16 = |x: f32| f32::from_bits(u32::from(ojas_core::f32_to_bf16(x)) << 16) as f64;
        for i in (0..m).step_by(17) {
            for j in (0..n).step_by(19) {
                let mut ref_v = 0.0f64;
                for p in 0..k {
                    ref_v += rbf16(a_data[i * k + p]) * rbf16(b_data[p * n + j]);
                }
                let diff = (base_gemm[i * n + j] as f64 - ref_v).abs();
                assert!(diff < 1e-4, "bf16 gemm ({i},{j}) diff={diff}");
            }
        }

        for threads in 2..=6 {
            let pool = Arc::new(Pool::new(threads).unwrap());
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Fast,
            };
            let mut g_out = vec![0.0f32; m * n];
            bf16_gemm_out("test_bf16_gemm", exec, &a, &b, &mut g_out).unwrap();
            for (i, (&got, &want)) in g_out.iter().zip(&base_gemm).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "bf16 gemm threads={threads} mismatch at {i}"
                );
            }
            let mut s_out = vec![0.0f32; m * m];
            bf16_gram_out("test_bf16_gram", exec, &a, &mut s_out).unwrap();
            for (i, (&got, &want)) in s_out.iter().zip(&base_gram).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "bf16 gram threads={threads} mismatch at {i}"
                );
            }
        }
    }
}
