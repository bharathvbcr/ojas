//! Blocked GEMM driver, panel packing and the portable micro-kernel.
//!
//! Loop order (GotoBLAS): `jc` over `NC` columns, `pc` over `KC` depth, then
//! `ic` over `MC` rows, then the `NR`-wide and `MR`-tall register tiles. Each
//! micro-tile's accumulators are written back to `C` after a `KC` block and
//! reloaded for the next. An `f32` store and load is exact, so each element's
//! chain is the same for any `KC`, any tile position and any padding.

use std::cell::RefCell;

use crate::arch::COut;
use crate::layout::Problem;

/// Depth of one packed block.
const KC: usize = 512;
/// Target rows of a packed A block. Rounded down to a multiple of `MR`.
const MC_TARGET: usize = 128;
/// Target columns of a packed B block. Rounded down to a multiple of `NR`.
const NC_TARGET: usize = 960;
/// Largest `MR * NR` of any kernel (`12 * 32` for AVX-512F / AVX-512BF16).
pub(crate) const MAX_TILE: usize = 384;

/// A register-blocked `MR × NR` kernel over packed panels.
pub(crate) trait MicroKernel: Copy {
    const MR: usize;
    const NR: usize;

    /// For `p` in `0..kc` ascending, `acc[r*NR + c] = fma(a[p*MR + r],
    /// b[p*NR + c], acc[r*NR + c])`.
    ///
    /// Panics unless `a.len() >= kc*MR`, `b.len() >= kc*NR` and
    /// `acc.len() == MR*NR`. The driver always satisfies these.
    fn run(self, kc: usize, a: &[f32], b: &[f32], acc: &mut [f32]);
}

/// Safe 8×8 kernel built on `f32::mul_add`.
#[derive(Clone, Copy)]
pub(crate) struct Portable;

impl MicroKernel for Portable {
    const MR: usize = crate::Backend::Portable.tile().0;
    const NR: usize = crate::Backend::Portable.tile().1;

    fn run(self, kc: usize, a: &[f32], b: &[f32], acc: &mut [f32]) {
        let a = &a[..kc * 8];
        let b = &b[..kc * 8];
        let acc: &mut [f32; 64] = acc.try_into().expect("portable tile is 8x8");
        let mut t = [[0.0f32; 8]; 8];
        for (r, row) in t.iter_mut().enumerate() {
            row.copy_from_slice(&acc[r * 8..r * 8 + 8]);
        }
        for (ap, bp) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
            for (row, &ar) in t.iter_mut().zip(ap) {
                for (x, &bc) in row.iter_mut().zip(bp) {
                    *x = ar.mul_add(bc, *x);
                }
            }
        }
        for (r, row) in t.iter().enumerate() {
            acc[r * 8..r * 8 + 8].copy_from_slice(row);
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Runs `f` on this thread's packing buffer, or on a fresh one if the
/// thread-local buffer is unavailable (thread teardown).
fn with_scratch(mut f: impl FnMut(&mut Vec<f32>)) {
    let ran = SCRATCH
        .try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut v) => {
                f(&mut v);
                true
            }
            Err(_) => false,
        })
        .unwrap_or(false);
    if !ran {
        f(&mut Vec::new());
    }
}

fn round_up(x: usize, to: usize) -> usize {
    x.div_ceil(to) * to
}

/// Block sizes of one problem on an `mr × nr` kernel, and the two halves of
/// the packing buffer they need. [`gemm`] and [`crate::sgemm_tile_scratch`]
/// both take them from here.
pub(crate) struct Blocks {
    pub(crate) mc_max: usize,
    pub(crate) nc_max: usize,
    pub(crate) kc_max: usize,
    /// Floats of the packed A block.
    pub(crate) a_len: usize,
    /// Floats of the packed B block.
    pub(crate) b_len: usize,
}

impl Blocks {
    /// `m`, `n` and `k` are at least 1. Each is capped at its block before
    /// rounding up, so no length can overflow.
    pub(crate) fn new(mr: usize, nr: usize, m: usize, n: usize, k: usize) -> Blocks {
        let mc_max = (MC_TARGET / mr).max(1) * mr;
        let nc_max = (NC_TARGET / nr).max(1) * nr;
        let kc_max = KC.min(k);
        Blocks {
            mc_max,
            nc_max,
            kc_max,
            a_len: round_up(m.min(mc_max), mr) * kc_max,
            b_len: round_up(n.min(nc_max), nr) * kc_max,
        }
    }
}

/// `C = 0` over the valid region unless accumulating; used when `k == 0`.
#[cfg(any(all(feature = "accelerate", target_os = "macos"), feature = "cblas"))]
pub(crate) fn zero_unless_accumulate(p: &Problem, c: &mut [f32]) {
    if p.accumulate || p.n == 0 {
        return;
    }
    for i in 0..p.m {
        c[i * p.c_rs..i * p.c_rs + p.n].fill(0.0);
    }
}

/// `C = 0` over the output tile unless accumulating; used when `k == 0`.
fn zero_out_unless_accumulate(p: &Problem, c: &mut COut<'_>) {
    if p.accumulate || p.n == 0 {
        return;
    }
    c.zero_all();
}

/// Packs `B[pc..pc+kc, jc..jc+nc]` into `NR`-wide panels, `kc × NR` each,
/// row-major within a panel, zero-padding the last panel's columns.
#[allow(clippy::too_many_arguments)]
fn pack_b(
    b: &[f32],
    rs: usize,
    cs: usize,
    pc: usize,
    kc: usize,
    jc: usize,
    nc: usize,
    nr: usize,
    out: &mut [f32],
) {
    let panels = nc.div_ceil(nr);
    for (jp, panel) in out.chunks_exact_mut(kc * nr).take(panels).enumerate() {
        let j0 = jc + jp * nr;
        let w = nr.min(jc + nc - j0);
        if cs == 1 {
            for (p, dst) in panel.chunks_exact_mut(nr).enumerate() {
                let base = (pc + p) * rs + j0;
                dst[..w].copy_from_slice(&b[base..base + w]);
                dst[w..].fill(0.0);
            }
        } else if rs == 1 {
            for c in 0..w {
                let col = &b[j0 * cs + c * cs + pc..][..kc];
                for (p, &v) in col.iter().enumerate() {
                    panel[p * nr + c] = v;
                }
            }
            for dst in panel.chunks_exact_mut(nr) {
                dst[w..].fill(0.0);
            }
        } else {
            for (p, dst) in panel.chunks_exact_mut(nr).enumerate() {
                let base = (pc + p) * rs;
                for (c, d) in dst[..w].iter_mut().enumerate() {
                    *d = b[base + (j0 + c) * cs];
                }
                dst[w..].fill(0.0);
            }
        }
    }
}

/// Packs `A[ic..ic+mc, pc..pc+kc]` into `MR`-tall panels, `kc × MR` each
/// (`MR` values per `p`), zero-padding the last panel's rows.
#[allow(clippy::too_many_arguments)]
fn pack_a(
    a: &[f32],
    rs: usize,
    cs: usize,
    ic: usize,
    mc: usize,
    pc: usize,
    kc: usize,
    mr: usize,
    out: &mut [f32],
) {
    let panels = mc.div_ceil(mr);
    for (ip, panel) in out.chunks_exact_mut(kc * mr).take(panels).enumerate() {
        let i0 = ic + ip * mr;
        let h = mr.min(ic + mc - i0);
        if cs == 1 {
            for r in 0..h {
                let row = &a[(i0 + r) * rs + pc..][..kc];
                for (p, &v) in row.iter().enumerate() {
                    panel[p * mr + r] = v;
                }
            }
            if h < mr {
                for dst in panel.chunks_exact_mut(mr) {
                    dst[h..].fill(0.0);
                }
            }
        } else if rs == 1 {
            for (p, dst) in panel.chunks_exact_mut(mr).enumerate() {
                let base = (pc + p) * cs + i0;
                dst[..h].copy_from_slice(&a[base..base + h]);
                dst[h..].fill(0.0);
            }
        } else {
            for (p, dst) in panel.chunks_exact_mut(mr).enumerate() {
                let col = (pc + p) * cs;
                for (r, d) in dst[..h].iter_mut().enumerate() {
                    *d = a[(i0 + r) * rs + col];
                }
                dst[h..].fill(0.0);
            }
        }
    }
}

/// Runs a validated problem on kernel `K`.
pub(crate) fn gemm<K: MicroKernel>(kern: K, p: &Problem, a: &[f32], b: &[f32], c: &mut COut<'_>) {
    let (m, n, k) = (p.m, p.n, p.k);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        zero_out_unless_accumulate(p, c);
        return;
    }
    let (mr, nr) = (K::MR, K::NR);
    debug_assert!(mr * nr <= MAX_TILE);
    let Blocks {
        mc_max,
        nc_max,
        kc_max,
        a_len,
        b_len,
    } = Blocks::new(mr, nr, m, n, k);

    with_scratch(|scratch| {
        if scratch.len() < a_len + b_len {
            scratch.resize(a_len + b_len, 0.0);
        }
        let (apack, rest) = scratch.split_at_mut(a_len);
        let bpack = &mut rest[..b_len];
        let mut tile_buf = [0.0f32; MAX_TILE];
        let tile = &mut tile_buf[..mr * nr];

        for jc in (0..n).step_by(nc_max) {
            let nc = nc_max.min(n - jc);
            for pc in (0..k).step_by(kc_max) {
                let kc = kc_max.min(k - pc);
                let load_c = p.accumulate || pc > 0;
                pack_b(b, p.b_rs, p.b_cs, pc, kc, jc, nc, nr, bpack);
                for ic in (0..m).step_by(mc_max) {
                    let mc = mc_max.min(m - ic);
                    pack_a(a, p.a_rs, p.a_cs, ic, mc, pc, kc, mr, apack);
                    for jr in (0..nc).step_by(nr) {
                        let w = nr.min(nc - jr);
                        let bp = &bpack[(jr / nr) * kc * nr..][..kc * nr];
                        for ir in (0..mc).step_by(mr) {
                            let h = mr.min(mc - ir);
                            let ap = &apack[(ir / mr) * kc * mr..][..kc * mr];
                            let (row0, col0) = (ic + ir, jc + jr);
                            if !load_c || h < mr || w < nr {
                                tile.fill(0.0);
                            }
                            if load_c {
                                for r in 0..h {
                                    c.load_row(row0 + r, col0, &mut tile[r * nr..r * nr + w]);
                                }
                            }
                            kern.run(kc, ap, bp, tile);
                            for r in 0..h {
                                c.store_row(row0 + r, col0, &tile[r * nr..r * nr + w]);
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Runs the upper triangle (`j >= i`) of a validated square `C = A · Aᵀ`
/// problem on kernel `K`. Micro-tiles strictly below the diagonal
/// (`row0 >= col0 + w`) are skipped, halving multiply-adds while preserving
/// exact bit-identity with [`gemm`] on every upper-triangle element.
///
/// The caller mirrors the upper triangle to the lower triangle once all
/// upper-triangle tiles have finished.
pub(crate) fn syrk_upper<K: MicroKernel>(kern: K, p: &Problem, a: &[f32], c: &mut COut<'_>) {
    debug_assert_eq!(p.m, p.n);
    debug_assert!(!p.accumulate);
    let (n, k) = (p.n, p.k);
    if n == 0 {
        return;
    }
    if k == 0 {
        zero_out_unless_accumulate(p, c);
        return;
    }
    let (mr, nr) = (K::MR, K::NR);
    debug_assert!(mr * nr <= MAX_TILE);
    let Blocks {
        mc_max,
        nc_max,
        kc_max,
        a_len,
        b_len,
    } = Blocks::new(mr, nr, n, n, k);

    with_scratch(|scratch| {
        if scratch.len() < a_len + b_len {
            scratch.resize(a_len + b_len, 0.0);
        }
        let (apack, rest) = scratch.split_at_mut(a_len);
        let bpack = &mut rest[..b_len];
        let mut tile_buf = [0.0f32; MAX_TILE];
        let tile = &mut tile_buf[..mr * nr];

        for jc in (0..n).step_by(nc_max) {
            let nc = nc_max.min(n - jc);
            let m_upper = (jc + nc).min(n);
            for pc in (0..k).step_by(kc_max) {
                let kc = kc_max.min(k - pc);
                let load_c = pc > 0;
                // B = Aᵀ has row stride a_cs and column stride a_rs.
                pack_b(a, p.b_rs, p.b_cs, pc, kc, jc, nc, nr, bpack);
                for ic in (0..m_upper).step_by(mc_max) {
                    let mc = mc_max.min(m_upper - ic);
                    pack_a(a, p.a_rs, p.a_cs, ic, mc, pc, kc, mr, apack);
                    for jr in (0..nc).step_by(nr) {
                        let w = nr.min(nc - jr);
                        let col0 = jc + jr;
                        let bp = &bpack[(jr / nr) * kc * nr..][..kc * nr];
                        for ir in (0..mc).step_by(mr) {
                            let row0 = ic + ir;
                            if row0 >= col0 + w {
                                break;
                            }
                            let h = mr.min(mc - ir);
                            let ap = &apack[(ir / mr) * kc * mr..][..kc * mr];
                            if !load_c || h < mr || w < nr {
                                tile.fill(0.0);
                            }
                            if load_c {
                                for r in 0..h {
                                    c.load_row(row0 + r, col0, &mut tile[r * nr..r * nr + w]);
                                }
                            }
                            kern.run(kc, ap, bp, tile);
                            for r in 0..h {
                                c.store_row(row0 + r, col0, &tile[r * nr..r * nr + w]);
                            }
                        }
                    }
                }
            }
        }
    });
}

// --------------------------------------------------------------- BF16 GEMM ----

/// Round `f32` to IEEE-754 BF16 (`u16`) with round-to-nearest-even,
/// matching `ojas_core::f32_to_bf16`.
#[inline(always)]
pub(crate) fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round = 0x7FFF + ((bits >> 16) & 1);
    ((bits + round) >> 16) as u16
}

/// A register-blocked `MR × NR` BF16 micro-kernel with `f32` accumulation.
///
/// `K_STEP` is the number of `k` elements packed into one inner step:
/// `2` for x86_64 `vdpbf16ps` (and portable), `4` for aarch64 `bfmmla`.
pub(crate) trait Bf16MicroKernel: Copy {
    const MR: usize;
    const NR: usize;
    const K_STEP: usize;

    /// Accumulates `k_groups` steps (`k_groups * K_STEP` padded `k` lanes)
    /// of packed BF16 `a` and `b` into `acc` (`MR × NR`, row-major).
    fn run(self, k_groups: usize, a: &[u16], b: &[u16], acc: &mut [f32]);
}

/// Safe 8×8 BF16 kernel with `K_STEP = 2` and `f32` accumulation.
#[derive(Clone, Copy)]
pub(crate) struct PortableBf16;

impl Bf16MicroKernel for PortableBf16 {
    const MR: usize = crate::Bf16Backend::Portable.tile().0;
    const NR: usize = crate::Bf16Backend::Portable.tile().1;
    const K_STEP: usize = crate::Bf16Backend::Portable.k_step();

    fn run(self, k_groups: usize, a: &[u16], b: &[u16], acc: &mut [f32]) {
        let a = &a[..k_groups * 8 * 2];
        let b = &b[..k_groups * 8 * 2];
        let acc: &mut [f32; 64] = acc.try_into().expect("portable bf16 tile is 8x8");
        let mut t = [[0.0f32; 8]; 8];
        for (r, row) in t.iter_mut().enumerate() {
            row.copy_from_slice(&acc[r * 8..r * 8 + 8]);
        }
        for p2 in 0..k_groups {
            let ap = &a[p2 * 16..p2 * 16 + 16];
            let bp = &b[p2 * 16..p2 * 16 + 16];
            for r in 0..8 {
                let a0 = f32::from_bits(u32::from(ap[r * 2]) << 16);
                let a1 = f32::from_bits(u32::from(ap[r * 2 + 1]) << 16);
                for c in 0..8 {
                    let b0 = f32::from_bits(u32::from(bp[c * 2]) << 16);
                    let b1 = f32::from_bits(u32::from(bp[c * 2 + 1]) << 16);
                    t[r][c] = a0.mul_add(b0, t[r][c]);
                    t[r][c] = a1.mul_add(b1, t[r][c]);
                }
            }
        }
        for (r, row) in t.iter_mut().enumerate() {
            acc[r * 8..r * 8 + 8].copy_from_slice(row);
        }
    }
}

thread_local! {
    static SCRATCH_BF16: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

fn with_bf16_scratch(mut f: impl FnMut(&mut Vec<u16>)) {
    let ran = SCRATCH_BF16
        .try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut v) => {
                f(&mut v);
                true
            }
            Err(_) => false,
        })
        .unwrap_or(false);
    if !ran {
        f(&mut Vec::new());
    }
}

/// Block sizes for BF16 GEMM/SYRK packing buffers, in `u16` elements.
pub(crate) struct Bf16Blocks {
    pub(crate) mc_max: usize,
    pub(crate) nc_max: usize,
    pub(crate) kc_max: usize,
    /// `u16` elements of the packed A block.
    pub(crate) a_len: usize,
    /// `u16` elements of the packed B block.
    pub(crate) b_len: usize,
}

impl Bf16Blocks {
    pub(crate) fn new(mr: usize, nr: usize, k_step: usize, m: usize, n: usize, k: usize) -> Self {
        let mc_max = (MC_TARGET / mr).max(1) * mr;
        let nc_max = (NC_TARGET / nr).max(1) * nr;
        let kc_max = (KC / k_step).max(1) * k_step;
        let kc_cap = kc_max.min(k);
        let kc_padded = round_up(kc_cap, k_step);
        Self {
            mc_max,
            nc_max,
            kc_max: kc_cap,
            a_len: round_up(m.min(mc_max), mr) * kc_padded,
            b_len: round_up(n.min(nc_max), nr) * kc_padded,
        }
    }
}

/// Packs `A[ic..ic+mc, pc..pc+kc]` into `MR`-tall panels of `k_groups * MR * 2`
/// `u16`s (`[A[r, 2*p2], A[r, 2*p2+1]]` per row `r`), zero-padded.
#[allow(clippy::too_many_arguments)]
fn pack_a_bf16_k2(
    a: &[f32],
    rs: usize,
    cs: usize,
    ic: usize,
    mc: usize,
    pc: usize,
    kc: usize,
    mr: usize,
    out: &mut [u16],
) {
    let k_groups = kc.div_ceil(2);
    let panel_len = k_groups * mr * 2;
    let panels = mc.div_ceil(mr);
    for (ip, panel) in out.chunks_exact_mut(panel_len).take(panels).enumerate() {
        let i0 = ic + ip * mr;
        let h = mr.min(ic + mc - i0);
        for p2 in 0..k_groups {
            let p0 = pc + p2 * 2;
            let has_p1 = p2 * 2 + 1 < kc;
            let step = &mut panel[p2 * mr * 2..(p2 + 1) * mr * 2];
            for r in 0..h {
                let row_base = (i0 + r) * rs;
                step[r * 2] = f32_to_bf16(a[row_base + p0 * cs]);
                step[r * 2 + 1] = if has_p1 {
                    f32_to_bf16(a[row_base + (p0 + 1) * cs])
                } else {
                    0
                };
            }
            if h < mr {
                step[h * 2..].fill(0);
            }
        }
    }
}

/// Packs `B[pc..pc+kc, jc..jc+nc]` into `NR`-wide panels of `k_groups * NR * 2`
/// `u16`s (`[B[2*p2, c], B[2*p2+1, c]]` per col `c`), zero-padded.
#[allow(clippy::too_many_arguments)]
fn pack_b_bf16_k2(
    b: &[f32],
    rs: usize,
    cs: usize,
    pc: usize,
    kc: usize,
    jc: usize,
    nc: usize,
    nr: usize,
    out: &mut [u16],
) {
    let k_groups = kc.div_ceil(2);
    let panel_len = k_groups * nr * 2;
    let panels = nc.div_ceil(nr);
    for (jp, panel) in out.chunks_exact_mut(panel_len).take(panels).enumerate() {
        let j0 = jc + jp * nr;
        let w = nr.min(jc + nc - j0);
        for p2 in 0..k_groups {
            let p0 = pc + p2 * 2;
            let has_p1 = p2 * 2 + 1 < kc;
            let base0 = p0 * rs;
            let base1 = (p0 + 1) * rs;
            let step = &mut panel[p2 * nr * 2..(p2 + 1) * nr * 2];
            for c in 0..w {
                let col_off = (j0 + c) * cs;
                step[c * 2] = f32_to_bf16(b[base0 + col_off]);
                step[c * 2 + 1] = if has_p1 {
                    f32_to_bf16(b[base1 + col_off])
                } else {
                    0
                };
            }
            if w < nr {
                step[w * 2..].fill(0);
            }
        }
    }
}

/// Packs `A[ic..ic+mc, pc..pc+kc]` for aarch64 `bfmmla` (`K_STEP = 4`):
/// for each `p4 in 0..kc.div_ceil(4)`, `mr/2` row-pairs of 8 `u16`s
/// (`[row 2*rp cols 0..4, row 2*rp+1 cols 0..4]`).
#[allow(clippy::too_many_arguments)]
fn pack_a_bf16_k4(
    a: &[f32],
    rs: usize,
    cs: usize,
    ic: usize,
    mc: usize,
    pc: usize,
    kc: usize,
    mr: usize,
    out: &mut [u16],
) {
    debug_assert!(mr.is_multiple_of(2));
    let k_groups = kc.div_ceil(4);
    let panel_len = k_groups * mr * 4;
    let panels = mc.div_ceil(mr);
    let row_pairs = mr / 2;
    for (ip, panel) in out.chunks_exact_mut(panel_len).take(panels).enumerate() {
        let i0 = ic + ip * mr;
        let h = mr.min(ic + mc - i0);
        for p4 in 0..k_groups {
            let p0 = pc + p4 * 4;
            let kl = 4.min(kc - p4 * 4);
            let step = &mut panel[p4 * mr * 4..(p4 + 1) * mr * 4];
            for rp in 0..row_pairs {
                let dst = &mut step[rp * 8..(rp + 1) * 8];
                dst.fill(0);
                let r0 = rp * 2;
                if r0 < h {
                    let base = (i0 + r0) * rs;
                    for s in 0..kl {
                        dst[s] = f32_to_bf16(a[base + (p0 + s) * cs]);
                    }
                }
                let r1 = rp * 2 + 1;
                if r1 < h {
                    let base = (i0 + r1) * rs;
                    for s in 0..kl {
                        dst[4 + s] = f32_to_bf16(a[base + (p0 + s) * cs]);
                    }
                }
            }
        }
    }
}

/// Packs `B[pc..pc+kc, jc..jc+nc]` for aarch64 `bfmmla` (`K_STEP = 4`):
/// for each `p4 in 0..kc.div_ceil(4)`, `nr/2` col-pairs of 8 `u16`s
/// (`[col 2*cp rows 0..4, col 2*cp+1 rows 0..4]`).
#[allow(clippy::too_many_arguments)]
fn pack_b_bf16_k4(
    b: &[f32],
    rs: usize,
    cs: usize,
    pc: usize,
    kc: usize,
    jc: usize,
    nc: usize,
    nr: usize,
    out: &mut [u16],
) {
    debug_assert!(nr.is_multiple_of(2));
    let k_groups = kc.div_ceil(4);
    let panel_len = k_groups * nr * 4;
    let panels = nc.div_ceil(nr);
    let col_pairs = nr / 2;
    for (jp, panel) in out.chunks_exact_mut(panel_len).take(panels).enumerate() {
        let j0 = jc + jp * nr;
        let w = nr.min(jc + nc - j0);
        for p4 in 0..k_groups {
            let p0 = pc + p4 * 4;
            let kl = 4.min(kc - p4 * 4);
            let step = &mut panel[p4 * nr * 4..(p4 + 1) * nr * 4];
            for cp in 0..col_pairs {
                let dst = &mut step[cp * 8..(cp + 1) * 8];
                dst.fill(0);
                let c0 = cp * 2;
                if c0 < w {
                    let col_off = (j0 + c0) * cs;
                    for s in 0..kl {
                        dst[s] = f32_to_bf16(b[(p0 + s) * rs + col_off]);
                    }
                }
                let c1 = cp * 2 + 1;
                if c1 < w {
                    let col_off = (j0 + c1) * cs;
                    for s in 0..kl {
                        dst[4 + s] = f32_to_bf16(b[(p0 + s) * rs + col_off]);
                    }
                }
            }
        }
    }
}

/// Runs a validated BF16 GEMM problem on kernel `K` with `f32` accumulation.
pub(crate) fn bf16_gemm<K: Bf16MicroKernel>(
    kern: K,
    p: &Problem,
    a: &[f32],
    b: &[f32],
    c: &mut COut<'_>,
) {
    let (m, n, k) = (p.m, p.n, p.k);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        zero_out_unless_accumulate(p, c);
        return;
    }
    let (mr, nr, k_step) = (K::MR, K::NR, K::K_STEP);
    debug_assert!(mr * nr <= MAX_TILE);
    debug_assert!(k_step == 2 || k_step == 4);
    let Bf16Blocks {
        mc_max,
        nc_max,
        kc_max,
        a_len,
        b_len,
    } = Bf16Blocks::new(mr, nr, k_step, m, n, k);

    with_bf16_scratch(|scratch| {
        if scratch.len() < a_len + b_len {
            scratch.resize(a_len + b_len, 0);
        }
        let (apack, rest) = scratch.split_at_mut(a_len);
        let bpack = &mut rest[..b_len];
        let mut tile_buf = [0.0f32; MAX_TILE];
        let tile = &mut tile_buf[..mr * nr];

        for jc in (0..n).step_by(nc_max) {
            let nc = nc_max.min(n - jc);
            for pc in (0..k).step_by(kc_max) {
                let kc = kc_max.min(k - pc);
                let k_groups = kc.div_ceil(k_step);
                let load_c = p.accumulate || pc > 0;
                if k_step == 2 {
                    pack_b_bf16_k2(b, p.b_rs, p.b_cs, pc, kc, jc, nc, nr, bpack);
                } else {
                    pack_b_bf16_k4(b, p.b_rs, p.b_cs, pc, kc, jc, nc, nr, bpack);
                }
                let b_panel = k_groups * nr * k_step;
                let a_panel = k_groups * mr * k_step;
                for ic in (0..m).step_by(mc_max) {
                    let mc = mc_max.min(m - ic);
                    if k_step == 2 {
                        pack_a_bf16_k2(a, p.a_rs, p.a_cs, ic, mc, pc, kc, mr, apack);
                    } else {
                        pack_a_bf16_k4(a, p.a_rs, p.a_cs, ic, mc, pc, kc, mr, apack);
                    }
                    for jr in (0..nc).step_by(nr) {
                        let w = nr.min(nc - jr);
                        let bp = &bpack[(jr / nr) * b_panel..][..b_panel];
                        for ir in (0..mc).step_by(mr) {
                            let h = mr.min(mc - ir);
                            let ap = &apack[(ir / mr) * a_panel..][..a_panel];
                            let (row0, col0) = (ic + ir, jc + jr);
                            if !load_c || h < mr || w < nr {
                                tile.fill(0.0);
                            }
                            if load_c {
                                for r in 0..h {
                                    c.load_row(row0 + r, col0, &mut tile[r * nr..r * nr + w]);
                                }
                            }
                            kern.run(k_groups, ap, bp, tile);
                            for r in 0..h {
                                c.store_row(row0 + r, col0, &tile[r * nr..r * nr + w]);
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Runs the upper triangle (`j >= i`) of a validated square BF16 `C = A · Aᵀ`
/// problem on kernel `K` with `f32` accumulation.
pub(crate) fn bf16_syrk_upper<K: Bf16MicroKernel>(
    kern: K,
    p: &Problem,
    a: &[f32],
    c: &mut COut<'_>,
) {
    debug_assert_eq!(p.m, p.n);
    debug_assert!(!p.accumulate);
    let (n, k) = (p.n, p.k);
    if n == 0 {
        return;
    }
    if k == 0 {
        zero_out_unless_accumulate(p, c);
        return;
    }
    let (mr, nr, k_step) = (K::MR, K::NR, K::K_STEP);
    debug_assert!(mr * nr <= MAX_TILE);
    debug_assert!(k_step == 2 || k_step == 4);
    let Bf16Blocks {
        mc_max,
        nc_max,
        kc_max,
        a_len,
        b_len,
    } = Bf16Blocks::new(mr, nr, k_step, n, n, k);

    with_bf16_scratch(|scratch| {
        if scratch.len() < a_len + b_len {
            scratch.resize(a_len + b_len, 0);
        }
        let (apack, rest) = scratch.split_at_mut(a_len);
        let bpack = &mut rest[..b_len];
        let mut tile_buf = [0.0f32; MAX_TILE];
        let tile = &mut tile_buf[..mr * nr];

        for jc in (0..n).step_by(nc_max) {
            let nc = nc_max.min(n - jc);
            let m_upper = (jc + nc).min(n);
            for pc in (0..k).step_by(kc_max) {
                let kc = kc_max.min(k - pc);
                let k_groups = kc.div_ceil(k_step);
                let load_c = pc > 0;
                if k_step == 2 {
                    pack_b_bf16_k2(a, p.b_rs, p.b_cs, pc, kc, jc, nc, nr, bpack);
                } else {
                    pack_b_bf16_k4(a, p.b_rs, p.b_cs, pc, kc, jc, nc, nr, bpack);
                }
                let b_panel = k_groups * nr * k_step;
                let a_panel = k_groups * mr * k_step;
                for ic in (0..m_upper).step_by(mc_max) {
                    let mc = mc_max.min(m_upper - ic);
                    if k_step == 2 {
                        pack_a_bf16_k2(a, p.a_rs, p.a_cs, ic, mc, pc, kc, mr, apack);
                    } else {
                        pack_a_bf16_k4(a, p.a_rs, p.a_cs, ic, mc, pc, kc, mr, apack);
                    }
                    for jr in (0..nc).step_by(nr) {
                        let w = nr.min(nc - jr);
                        let col0 = jc + jr;
                        let bp = &bpack[(jr / nr) * b_panel..][..b_panel];
                        for ir in (0..mc).step_by(mr) {
                            let row0 = ic + ir;
                            if row0 >= col0 + w {
                                break;
                            }
                            let h = mr.min(mc - ir);
                            let ap = &apack[(ir / mr) * a_panel..][..a_panel];
                            if !load_c || h < mr || w < nr {
                                tile.fill(0.0);
                            }
                            if load_c {
                                for r in 0..h {
                                    c.load_row(row0 + r, col0, &mut tile[r * nr..r * nr + w]);
                                }
                            }
                            kern.run(k_groups, ap, bp, tile);
                            for r in 0..h {
                                c.store_row(row0 + r, col0, &tile[r * nr..r * nr + w]);
                            }
                        }
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::SCRATCH;

    /// On a thread that has made no call, one `sgemm_tile` grows the packing
    /// buffer to exactly `sgemm_tile_scratch` floats, at shapes below, at
    /// and past each block, and with one dimension 0.
    #[test]
    fn one_call_on_a_fresh_thread_allocates_the_reported_scratch() {
        let shapes = [
            (1, 1, 1),
            (7, 13, 5),
            (73, 80, 257),
            (73, 17, 257),
            (128, 960, 512),
            (300, 1000, 600),
            (0, 4, 4),
            (4, 0, 4),
            (4, 4, 0),
        ];
        for (m, n, k) in shapes {
            let len = std::thread::spawn(move || {
                let a = vec![1.0f32; (m * k).max(1)];
                let b = vec![1.0f32; (k * n).max(1)];
                let mut c = vec![0.0f32; (m * n).max(1)];
                crate::sgemm_tile(m, n, k, &a, k, 1, &b, n, 1, &mut c, n, false).unwrap();
                SCRATCH.with(|s| s.borrow().len())
            })
            .join()
            .unwrap();
            assert_eq!(len, crate::sgemm_tile_scratch(m, n, k), "{m}x{n}x{k}");
        }
    }
}
