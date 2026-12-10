//! Blocked BF16-input, F32-accumulate GEMM driver and portable micro-kernel.
//!
//! Operands `A` and `B` are stored as raw IEEE-754 `bfloat16` bit patterns
//! (`u16`). Accumulation and output `C` are `f32`.
//!
//! Each micro-kernel declares `(MR, NR, K_STEP)`:
//! - `Avx512Bf16`: `(8, 32, 2)` using `_mm512_dpbf16_ps`
//! - `Bfmmla`: `(8, 8, 4)` using aarch64 `bfmmla`
//! - `Portable`: `(8, 8, 2)` in safe Rust
//!
//! Packing layout for `K_STEP`:
//! - Packed `A` panel: `k_blocks = kc.div_ceil(K_STEP)` blocks; block `kb`
//!   holds `MR` rows of `K_STEP` contiguous `u16` values (`MR * K_STEP` u16s),
//!   zero-padded for out-of-range rows or `k` tail.
//! - Packed `B` panel: `k_blocks` blocks; block `kb` holds `NR` columns of
//!   `K_STEP` contiguous `u16` values (`NR * K_STEP` u16s), zero-padded for
//!   out-of-range columns or `k` tail.

use std::cell::RefCell;

use crate::gemm::{zero_unless_accumulate_c, CMatrixMut, SliceC, MAX_TILE};
use crate::layout::Problem;

/// Depth of one packed BF16 block (multiple of both 2 and 4).
const KC_BF16: usize = 512;
const MC_BF16_TARGET: usize = 128;
const NC_BF16_TARGET: usize = 512;

/// A register-blocked `MR × NR` BF16 micro-kernel with F32 accumulation.
pub(crate) trait Bf16MicroKernel: Copy {
    const MR: usize;
    const NR: usize;
    const K_STEP: usize;

    /// Accumulates `k_blocks * K_STEP` reduction steps from packed BF16 panels
    /// into `acc` (`MR * NR` f32s, row-major).
    fn run(self, k_blocks: usize, a: &[u16], b: &[u16], acc: &mut [f32]);
}

#[inline(always)]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Safe 8×8 BF16 micro-kernel (`K_STEP = 2`) with F32 accumulation.
#[derive(Clone, Copy)]
pub(crate) struct Bf16Portable;

impl Bf16MicroKernel for Bf16Portable {
    const MR: usize = crate::Bf16Backend::Portable.tile().0;
    const NR: usize = crate::Bf16Backend::Portable.tile().1;
    const K_STEP: usize = crate::Bf16Backend::Portable.tile().2;

    fn run(self, k_blocks: usize, a: &[u16], b: &[u16], acc: &mut [f32]) {
        let a = &a[..k_blocks * 8 * 2];
        let b = &b[..k_blocks * 8 * 2];
        let acc: &mut [f32; 64] = acc.try_into().expect("portable bf16 tile is 8x8");
        let mut t = [[0.0f32; 8]; 8];
        for (r, row) in t.iter_mut().enumerate() {
            row.copy_from_slice(&acc[r * 8..r * 8 + 8]);
        }
        for (ab, bb) in a
            .as_chunks::<16>()
            .0
            .iter()
            .zip(b.as_chunks::<16>().0.iter())
        {
            for (r, row) in t.iter_mut().enumerate() {
                let a0 = bf16_to_f32(ab[r * 2]);
                let a1 = bf16_to_f32(ab[r * 2 + 1]);
                for (c, x) in row.iter_mut().enumerate() {
                    let b0 = bf16_to_f32(bb[c * 2]);
                    let b1 = bf16_to_f32(bb[c * 2 + 1]);
                    *x = a0.mul_add(b0, *x);
                    *x = a1.mul_add(b1, *x);
                }
            }
        }
        for (r, row) in t.iter().enumerate() {
            acc[r * 8..r * 8 + 8].copy_from_slice(row);
        }
    }
}

thread_local! {
    static BF16_SCRATCH: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

fn with_bf16_scratch(mut f: impl FnMut(&mut Vec<u16>)) {
    let ran = BF16_SCRATCH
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

/// Block sizes for one BF16 GEMM problem.
pub(crate) struct Bf16Blocks {
    pub(crate) mc_max: usize,
    pub(crate) nc_max: usize,
    pub(crate) kc_max: usize,
    /// `u16` elements for packed `A`.
    pub(crate) a_len: usize,
    /// `u16` elements for packed `B`.
    pub(crate) b_len: usize,
}

impl Bf16Blocks {
    pub(crate) fn new(
        mr: usize,
        nr: usize,
        k_step: usize,
        m: usize,
        n: usize,
        k: usize,
    ) -> Bf16Blocks {
        let mc_max = (MC_BF16_TARGET / mr).max(1) * mr;
        let nc_max = (NC_BF16_TARGET / nr).max(1) * nr;
        let kc_max = KC_BF16.min(k);
        let kc_padded = round_up(kc_max, k_step);
        Bf16Blocks {
            mc_max,
            nc_max,
            kc_max,
            a_len: round_up(m.min(mc_max), mr) * kc_padded,
            b_len: round_up(n.min(nc_max), nr) * kc_padded,
        }
    }
}

/// Packs `A[ic..ic+mc, pc..pc+kc]` into `MR`-tall panels with `K_STEP`
/// contiguous `k` values per row inside each `k_block`.
#[allow(clippy::too_many_arguments)]
fn pack_a_bf16(
    a: &[u16],
    rs: usize,
    cs: usize,
    ic: usize,
    mc: usize,
    pc: usize,
    kc: usize,
    mr: usize,
    k_step: usize,
    out: &mut [u16],
) {
    let k_blocks = kc.div_ceil(k_step);
    let panel_stride = k_blocks * mr * k_step;
    let panels = mc.div_ceil(mr);
    for (ip, panel) in out.chunks_exact_mut(panel_stride).take(panels).enumerate() {
        let i0 = ic + ip * mr;
        let h = mr.min(ic + mc - i0);
        for kb in 0..k_blocks {
            let p0 = kb * k_step;
            let ks = k_step.min(kc - p0);
            let blk = &mut panel[kb * mr * k_step..(kb + 1) * mr * k_step];
            for r in 0..h {
                let dst = &mut blk[r * k_step..(r + 1) * k_step];
                if cs == 1 {
                    let base = (i0 + r) * rs + pc + p0;
                    dst[..ks].copy_from_slice(&a[base..base + ks]);
                } else {
                    let row_base = (i0 + r) * rs;
                    for (s, d) in dst[..ks].iter_mut().enumerate() {
                        *d = a[row_base + (pc + p0 + s) * cs];
                    }
                }
                if ks < k_step {
                    dst[ks..].fill(0);
                }
            }
            if h < mr {
                blk[h * k_step..].fill(0);
            }
        }
    }
}

/// Packs `B[pc..pc+kc, jc..jc+nc]` into `NR`-wide panels with `K_STEP`
/// contiguous `k` values per column inside each `k_block`.
#[allow(clippy::too_many_arguments)]
fn pack_b_bf16(
    b: &[u16],
    rs: usize,
    cs: usize,
    pc: usize,
    kc: usize,
    jc: usize,
    nc: usize,
    nr: usize,
    k_step: usize,
    out: &mut [u16],
) {
    let k_blocks = kc.div_ceil(k_step);
    let panel_stride = k_blocks * nr * k_step;
    let panels = nc.div_ceil(nr);
    for (jp, panel) in out.chunks_exact_mut(panel_stride).take(panels).enumerate() {
        let j0 = jc + jp * nr;
        let w = nr.min(jc + nc - j0);
        for kb in 0..k_blocks {
            let p0 = kb * k_step;
            let ks = k_step.min(kc - p0);
            let blk = &mut panel[kb * nr * k_step..(kb + 1) * nr * k_step];
            for c in 0..w {
                let dst = &mut blk[c * k_step..(c + 1) * k_step];
                if rs == 1 {
                    let base = (j0 + c) * cs + pc + p0;
                    dst[..ks].copy_from_slice(&b[base..base + ks]);
                } else {
                    let col_base = (j0 + c) * cs;
                    for (s, d) in dst[..ks].iter_mut().enumerate() {
                        *d = b[(pc + p0 + s) * rs + col_base];
                    }
                }
                if ks < k_step {
                    dst[ks..].fill(0);
                }
            }
            if w < nr {
                blk[w * k_step..].fill(0);
            }
        }
    }
}

/// Runs a validated BF16 GEMM problem on kernel `K`.
pub(crate) fn bf16_gemm<K: Bf16MicroKernel>(
    kern: K,
    p: &Problem,
    a: &[u16],
    b: &[u16],
    c: &mut [f32],
) {
    let mut dst = SliceC {
        data: c,
        c_rs: p.c_rs,
    };
    bf16_gemm_with_c(kern, p, a, b, &mut dst);
}

/// Runs a validated BF16 GEMM problem on kernel `K` into a [`CMatrixMut`] destination.
pub(crate) fn bf16_gemm_with_c<K: Bf16MicroKernel, C: CMatrixMut>(
    kern: K,
    p: &Problem,
    a: &[u16],
    b: &[u16],
    c: &mut C,
) {
    let (m, n, k) = (p.m, p.n, p.k);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        zero_unless_accumulate_c(p, c);
        return;
    }
    let (mr, nr, k_step) = (K::MR, K::NR, K::K_STEP);
    debug_assert!(mr * nr <= MAX_TILE);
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
                let k_blocks = kc.div_ceil(k_step);
                let load_c = p.accumulate || pc > 0;
                pack_b_bf16(b, p.b_rs, p.b_cs, pc, kc, jc, nc, nr, k_step, bpack);
                for ic in (0..m).step_by(mc_max) {
                    let mc = mc_max.min(m - ic);
                    pack_a_bf16(a, p.a_rs, p.a_cs, ic, mc, pc, kc, mr, k_step, apack);
                    for jr in (0..nc).step_by(nr) {
                        let w = nr.min(nc - jr);
                        let bp =
                            &bpack[(jr / nr) * k_blocks * nr * k_step..][..k_blocks * nr * k_step];
                        for ir in (0..mc).step_by(mr) {
                            let h = mr.min(mc - ir);
                            let ap = &apack[(ir / mr) * k_blocks * mr * k_step..]
                                [..k_blocks * mr * k_step];
                            let (row0, col0) = (ic + ir, jc + jr);
                            if !load_c || h < mr || w < nr {
                                tile.fill(0.0);
                            }
                            if load_c {
                                for r in 0..h {
                                    c.load_row(row0 + r, col0, &mut tile[r * nr..r * nr + w]);
                                }
                            }
                            kern.run(k_blocks, ap, bp, tile);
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
