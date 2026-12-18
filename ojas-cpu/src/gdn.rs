//! The gated delta rule (Gated DeltaNet's mixer), forward and backward, at
//! transformers' training seam `torch_chunk_gated_delta_rule(q, k, v, g,
//! beta, initial_state, use_qk_l2norm_in_kernel=True)`. Per `(b, h)`, with
//! the state `S` `[Dk, Dv]`:
//!
//! ```text
//! q^ = l2norm(q) / sqrt(Dk),  k^ = l2norm(k)       l2norm(x) = x / sqrt(|x|^2 + 1e-6)
//! S^ = exp(g_t) S
//! u  = v_t - S^^T k^
//! S  = S^ + k^ (beta_t u)^T
//! o_t = S^T q^
//! ```
//!
//! This is the arithmetic of tessl's `gdn_train` kernels and of the f64
//! reference in `ojas-oracle` (`gdn`), in the same operation order, with
//! one exception: `l2norm` sums squares and applies its scale in `f64`.
//! An `f32` sum of squares overflows for any element above about 1.8e19,
//! and `x * rsqrt(inf)` then normalizes the row to zeros, a finite and
//! wrong result (transformers' f32 path and tessl's Metal kernel both do
//! this). In `f64` no finite `f32` row overflows, so every finite input
//! normalizes correctly; within range the result differs from the `f32`
//! form only in rounding. The
//! forward saves the state every [`GDN_CHECKPOINT_TOKENS`] tokens; the
//! backward walks the chunks in reverse, recomputes each chunk's states from
//! its checkpoint, then runs the reverse-mode recurrence over it.
//!
//! One arithmetic serves both numerics contracts: every sum ascends its
//! index from `0.0` with a separate multiply and add, the decay is
//! [`exp_exact`], and tasks split whole `(b, h)` heads, so the bits do not
//! depend on [`ojas_core::Numerics`], the thread count or the platform.
//!
//! The operands' per-token layout is `[B, T, H, ...]`. When `H == 1` a
//! head's tokens are already contiguous (`row = b * T + t`), so the forward
//! writes `out` directly and does not allocate a head-major buffer. When
//! `H > 1` consecutive tokens of one head are strided by `H`. Safe Rust
//! cannot hand the parallel head tasks non-overlapping strided
//! `&mut [f32]` subslices, and this crate forbids `unsafe`, so those heads
//! still land in a head-major scratch (`[B, H, T, Dv]`, charged to the
//! budget) and are copied into the output. The forward keeps each row's
//! l2norm scale as a scalar and does not store it; the backward does. The
//! states and checkpoints are head-major already.

use std::sync::Arc;

use ojas_core::backend_contract::{sdpa_scale, GDN_CHECKPOINT_TOKENS, GDN_L2NORM_EPS};
use ojas_core::shapes::GdnDims;
use ojas_core::{exp_exact, Budget, Numerics, OjasError};

use crate::attn::fill_parts;
use crate::gemm::{self, Mat};
use crate::pool::{Exec, Pool};
use crate::validate::{product, room_for, shape};

const CKPT: usize = GDN_CHECKPOINT_TOKENS;

/// Kernel implementation for GDN training forward and backward.
///
/// [`Self::Sequential`] is retained as the token-sequential parity oracle;
/// [`Self::Chunked`] decomposes each 64-token chunk into WY matrix products
/// dispatched through [`crate::gemm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GdnKernel {
    Sequential,
    Chunked,
}

/// Production GDN kernel route for `ojas-cpu` when chunked WY is selected.
pub(crate) const GDN_PRODUCTION: GdnKernel = GdnKernel::Chunked;

/// Under [`Numerics::Fast`], sequences longer than this with head dimensions at
/// least [`CHUNKED_MIN_DIM`] use the 64-token chunked WY GEMM kernel;
/// [`Numerics::Exact`], shorter sequences (`T <= CHUNKED_MIN_TIME`), and
/// smaller head dimensions (where the `64x64` WY matrices outweigh `Dk * Dv`)
/// use [`GdnKernel::Sequential`], matching `attn.rs`'s `FLASH_MIN_TIME = 256`
/// contract.
const CHUNKED_MIN_TIME: usize = 256;
const CHUNKED_MIN_DIM: usize = 64;

/// Returns true when any gate value is strictly positive.
///
/// The WY formulation multiplies `exp(G_t)` across 64 tokens, which overflows
/// for positive `g` and can multiply zero states into `0.0 * inf = NaN`.
/// Chunks with positive `g` route to [`GdnKernel::Sequential`].
fn has_positive_gate(g: &[f32]) -> bool {
    g.iter().any(|&gv| gv > 0.0)
}

/// Selects the production kernel for `(exec, d, g)`.
fn select_kernel(exec: Exec<'_>, d: GdnDims, g: &[f32]) -> GdnKernel {
    if exec.numerics == Numerics::Fast
        && d.seq > CHUNKED_MIN_TIME
        && d.key_dim >= CHUNKED_MIN_DIM
        && d.value_dim >= CHUNKED_MIN_DIM
        && !has_positive_gate(g)
    {
        GDN_PRODUCTION
    } else {
        GdnKernel::Sequential
    }
}

/// The forward's operand values, in place: `q`, `k` `[B, T, H, Dk]`, `v`
/// `[B, T, H, Dv]`, `g`, `beta` `[B, T, H]`, `s0` `[S, H, Dk, Dv]`.
#[derive(Clone, Copy)]
pub(crate) struct Operands<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub g: &'a [f32],
    pub beta: &'a [f32],
    pub s0: Option<&'a [f32]>,
    pub cu_seqlens: Option<&'a [u32]>,
}

/// The backward's outputs: `dq`, `dk`, `dv`, `dg`, `dbeta` in the inputs'
/// layouts, and `ds0` when the forward had an initial state.
pub(crate) struct GradsOut<'a> {
    pub dq: &'a mut [f32],
    pub dk: &'a mut [f32],
    pub dv: &'a mut [f32],
    pub dg: &'a mut [f32],
    pub dbeta: &'a mut [f32],
    pub ds0: Option<&'a mut [f32]>,
}

/// Head geometry shared by both passes.
#[derive(Clone, Copy)]
struct Geom {
    t: usize,
    h: usize,
    dk: usize,
    dv: usize,
    nc: usize,
    per: usize,
    heads: usize,
    scale: f32,
}

impl Geom {
    fn new(op: &'static str, d: &GdnDims) -> Result<Self, OjasError> {
        let dk32 = u32::try_from(d.key_dim)
            .map_err(|_| shape(op, format!("gdn key dim {} does not fit u32", d.key_dim)))?;
        Ok(Self {
            t: d.seq,
            h: d.heads,
            dk: d.key_dim,
            dv: d.value_dim,
            nc: d.checkpoints,
            per: product(op, &[d.key_dim, d.value_dim])?,
            heads: product(op, &[d.batch, d.heads])?,
            scale: sdpa_scale(dk32)?,
        })
    }

    /// The operand row of token `ti` of head `head` (`b * H + h`).
    fn row(&self, head: usize, ti: usize) -> usize {
        let (bi, hi) = (head / self.h, head % self.h);
        (bi * self.t + ti) * self.h + hi
    }

    /// Multiply-adds of one token's step, for the pool's split.
    fn work(&self, passes: usize) -> usize {
        self.heads
            .saturating_mul(self.t)
            .saturating_mul(self.per)
            .saturating_mul(passes)
    }

    /// Tasks that run at once: every head when the pass is split, else one.
    fn inflight(&self, exec: Exec<'_>, work: usize) -> usize {
        if work >= 2 * crate::attn::TASK_WORK {
            self.heads.min(exec.pool.threads()).max(1)
        } else {
            1
        }
    }
}

/// `1 / sqrt(|row|^2 + eps)` in `f64`. The sum of squares ascends from
/// `0.0` with a separate multiply and add (no fused multiply-add), so the
/// scale the forward uses and the scale the backward stores cannot drift.
fn row_l2_scale(row: &[f32]) -> f64 {
    let mut ss = 0.0f64;
    for &v in row {
        let v = f64::from(v);
        ss += v * v;
    }
    1.0 / (ss + f64::from(GDN_L2NORM_EPS)).sqrt()
}

/// Normalized rows, and, when `scales` is `Some`, each row's scale. The
/// forward passes `None` and does not allocate the scale vector.
fn l2norm_apply(x: &[f32], d: usize, mut scales: Option<&mut Vec<f64>>) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(d) {
        let r = row_l2_scale(row);
        out.extend(row.iter().map(|&v| (f64::from(v) * r) as f32));
        if let Some(rs) = scales.as_mut() {
            rs.push(r);
        }
    }
    out
}

/// Each `d`-wide row through `l2norm`: the normalized rows, and each
/// row's scale. The backward keeps both. The sum of squares, the scale
/// and the product are `f64`, so no finite row overflows or loses its
/// scale to an `f32` subnormal.
fn l2norm_rows(x: &[f32], d: usize) -> (Vec<f32>, Vec<f64>) {
    let mut rs = Vec::with_capacity(x.len() / d.max(1));
    let out = l2norm_apply(x, d, Some(&mut rs));
    (out, rs)
}

/// One token on one head's state `st` `[dk, dv]`, in place: decay by `a`,
/// read the decayed state against `k`, and add `k (beta u)^T`. Leaves
/// `u = v - S^^T k` and `delta = beta u`.
fn step(st: &mut [f32], k: &[f32], v: &[f32], a: f32, beta: f32, u: &mut [f32], delta: &mut [f32]) {
    let dv = v.len();
    for s in st.iter_mut() {
        *s *= a;
    }
    read_columns(st, k, u);
    for ((uj, dj), &vj) in u.iter_mut().zip(delta.iter_mut()).zip(v) {
        *uj = vj - *uj;
        *dj = beta * *uj;
    }
    for (row, &ki) in st.chunks_exact_mut(dv).zip(k) {
        for (s, &dj) in row.iter_mut().zip(delta.iter()) {
            *s += ki * dj;
        }
    }
}

/// `out[j] = sum_i st[i, j] * x[i]`, each column summed in increasing `i`
/// from `0.0`.
fn read_columns(st: &[f32], x: &[f32], out: &mut [f32]) {
    let dv = out.len();
    out.fill(0.0);
    for (row, &xi) in st.chunks_exact(dv).zip(x) {
        for (o, &s) in out.iter_mut().zip(row) {
            *o += s * xi;
        }
    }
}

/// `dst[row(head, t)]` from head-major `src[head, t]`, `width` values each.
fn to_token_major(g: &Geom, src: &[f32], dst: &mut [f32], width: usize) {
    for head in 0..g.heads {
        for ti in 0..g.t {
            let row = g.row(head, ti);
            let from = (head * g.t + ti) * width;
            dst[row * width..(row + 1) * width].copy_from_slice(&src[from..from + width]);
        }
    }
}

/// Segment boundaries for sequential GDN passes. Unpacked calls use the
/// stack-allocated single-segment span `[0, T]` with zero heap allocation.
enum Segs<'a> {
    Single([usize; 2]),
    Packed(&'a [u32]),
}

impl<'a> Segs<'a> {
    fn new(cu: Option<&'a [u32]>, t: usize) -> Self {
        match cu {
            Some(cu) => Self::Packed(cu),
            None => Self::Single([0, t]),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Packed(cu) => cu.len() - 1,
        }
    }

    fn span(&self, seg: usize) -> (usize, usize) {
        match self {
            Self::Single(s) => (s[seg], s[seg + 1]),
            Self::Packed(cu) => (cu[seg] as usize, cu[seg + 1] as usize),
        }
    }
}

/// Per-segment checkpoint offsets for sequential GDN backward. Unpacked calls
/// use the stack-allocated `[0, nc]` pair with zero heap allocation.
enum CkptOffsets {
    Single([usize; 2]),
    Packed(Vec<usize>),
}

impl CkptOffsets {
    fn new(segs: &Segs<'_>, nc: usize) -> Self {
        match segs {
            Segs::Single(_) => Self::Single([0, nc]),
            Segs::Packed(cu) => {
                let num_segs = cu.len() - 1;
                let mut off = Vec::with_capacity(num_segs + 1);
                off.push(0usize);
                for seg in 0..num_segs {
                    let seg_len = (cu[seg + 1] - cu[seg]) as usize;
                    off.push(off[seg] + seg_len.div_ceil(CKPT));
                }
                Self::Packed(off)
            }
        }
    }

    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Single(s) => s,
            Self::Packed(v) => v,
        }
    }
}

/// Transpose packed per-head segment states `[H, S, Dk, Dv]` into `[S, H, Dk, Dv]`.
fn transpose_head_seg_state(h: usize, num_segs: usize, per: usize, src: &[f32], dst: &mut [f32]) {
    for head in 0..h {
        for seg in 0..num_segs {
            let s = (head * num_segs + seg) * per;
            let d = (seg * h + head) * per;
            dst[d..d + per].copy_from_slice(&src[s..s + per]);
        }
    }
}

/// Dispatch a per-head forward closure across `g.heads`, writing `out`
/// directly when `g.h == 1` or via a head-major scratch buffer +
/// `to_token_major` when `g.h > 1`.
fn dispatch_forward<F>(
    exec: Exec<'_>,
    g: &Geom,
    rows: usize,
    work: usize,
    num_segs: usize,
    [out, fin, ckpt]: [&mut [f32]; 3],
    f: F,
) -> Result<(), OjasError>
where
    F: Fn(usize, &mut [f32], &mut [f32], &mut [f32]) -> Result<(), OjasError> + Sync,
{
    let mut heads_out = if g.h == 1 {
        Vec::new()
    } else {
        vec![0.0f32; rows * g.dv]
    };
    let o_buf: &mut [f32] = if g.h == 1 { out } else { &mut heads_out };
    // `chunks_mut(0)` panics. T and Dv are non-zero: an empty operand
    // is refused before this function runs.
    let parts: Vec<_> = o_buf
        .chunks_mut(g.t * g.dv)
        .zip(fin.chunks_mut(num_segs * g.per))
        .zip(ckpt.chunks_mut(g.nc * g.per))
        .map(|((o, f), c)| (o, f, c))
        .collect();
    fill_parts(exec, work, parts, |i, (oh, fh, ch)| f(i, oh, fh, ch))?;
    if g.h > 1 {
        to_token_major(g, &heads_out, out, g.dv);
    }
    Ok(())
}

/// Forward into `[output, final_state, checkpoints]`, which the caller
/// charged and zeroed, selecting [`GDN_PRODUCTION`] under [`Numerics::Fast`]
/// above [`CHUNKED_MIN_TIME`] and [`GdnKernel::Sequential`] otherwise.
pub(crate) fn forward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnDims,
    x: Operands<'_>,
    outs: [&mut [f32]; 3],
) -> Result<(), OjasError> {
    forward_with(select_kernel(exec, d, x.g), op, budget, exec, d, x, outs)
}

/// Forward selecting [`GdnKernel::Sequential`] or [`GdnKernel::Chunked`].
pub(crate) fn forward_with(
    kernel: GdnKernel,
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnDims,
    x: Operands<'_>,
    outs: [&mut [f32]; 3],
) -> Result<(), OjasError> {
    match kernel {
        GdnKernel::Sequential => forward_sequential(op, budget, exec, d, x, outs),
        GdnKernel::Chunked => forward_chunked(op, budget, exec, d, x, outs),
    }
}

/// Token-sequential forward oracle.
fn forward_sequential(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnDims,
    x: Operands<'_>,
    [out, fin, ckpt]: [&mut [f32]; 3],
) -> Result<(), OjasError> {
    let g = Geom::new(op, &d)?;
    let rows = d.rows();
    let work = g.work(3);
    // Normalized q and k only. Scales are scalars inside `l2norm_apply`.
    // The head-major output is charged only when H > 1.
    let qk = product(op, &[rows, 2, g.dk])?;
    let head_major = if g.h == 1 {
        0
    } else {
        product(op, &[rows, g.dv])?
    };
    let fin_scratch = match x.cu_seqlens {
        Some(cu) if g.h > 1 => product(op, &[g.heads, cu.len() - 1, g.per])?,
        _ => 0,
    };
    let scratch = qk
        .checked_add(head_major)
        .and_then(|n| n.checked_add(fin_scratch))
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "gdn forward scratch length overflows".to_string(),
        })?;
    let per_task = product(op, &[g.inflight(exec, work), g.per + 2 * g.dv])?;
    let charged = scratch
        .checked_add(per_task)
        .ok_or_else(|| OjasError::OutOfRange {
            op,
            detail: "gdn forward scratch length overflows".to_string(),
        })?;
    let _hold = room_for(op, budget, charged)?;
    let mut qh = l2norm_apply(x.q, g.dk, None);
    for qv in qh.iter_mut() {
        *qv *= g.scale;
    }
    let kh = l2norm_apply(x.k, g.dk, None);
    let cancel = exec.pool.cancel_hook();
    let segs = Segs::new(x.cu_seqlens, g.t);
    let num_segs = segs.len();
    let head = |head: usize, oh: &mut [f32], fh: &mut [f32], ch: &mut [f32]| {
        cancel()?;
        let mut st = vec![0.0f32; g.per];
        let (mut u, mut delta) = (vec![0.0f32; g.dv], vec![0.0f32; g.dv]);
        let mut ck_cursor = 0usize;
        for seg in 0..num_segs {
            let (seg_start, seg_end) = segs.span(seg);
            match x.s0 {
                Some(s0) => {
                    let base = (seg * g.h + head) * g.per;
                    st.copy_from_slice(&s0[base..base + g.per]);
                }
                None => st.fill(0.0),
            }
            for (local_t, ti) in (seg_start..seg_end).enumerate() {
                if local_t % CKPT == 0 {
                    let c = ck_cursor * g.per;
                    ch[c..c + g.per].copy_from_slice(&st);
                    ck_cursor += 1;
                }
                let row = g.row(head, ti);
                step(
                    &mut st,
                    &kh[row * g.dk..(row + 1) * g.dk],
                    &x.v[row * g.dv..(row + 1) * g.dv],
                    exp_exact(x.g[row]),
                    x.beta[row],
                    &mut u,
                    &mut delta,
                );
                read_columns(
                    &st,
                    &qh[row * g.dk..(row + 1) * g.dk],
                    &mut oh[ti * g.dv..(ti + 1) * g.dv],
                );
            }
            fh[seg * g.per..(seg + 1) * g.per].copy_from_slice(&st);
        }
        Ok(())
    };
    let transpose_fin = x.cu_seqlens.is_some() && g.h > 1;
    let mut heads_fin = if transpose_fin {
        vec![0.0f32; g.heads * num_segs * g.per]
    } else {
        Vec::new()
    };
    let fin_buf: &mut [f32] = if transpose_fin { &mut heads_fin } else { fin };
    dispatch_forward(exec, &g, rows, work, num_segs, [out, fin_buf, ckpt], head)?;
    if transpose_fin {
        transpose_head_seg_state(g.h, num_segs, g.per, &heads_fin, fin);
    }
    Ok(())
}

/// One head's slices of the head-major gradient scratch.
struct HeadGrads<'a> {
    dq: &'a mut [f32],
    dk: &'a mut [f32],
    dv: &'a mut [f32],
    dg: &'a mut [f32],
    dbeta: &'a mut [f32],
    ds0: Option<&'a mut [f32]>,
}

/// Head-major gradient scratch buffers shared by the backward passes.
struct HeadGradBufs {
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
    dg: Vec<f32>,
    dbeta: Vec<f32>,
}

impl HeadGradBufs {
    fn new(rows: usize, g: &Geom) -> Self {
        Self {
            dq: vec![0.0f32; rows * g.dk],
            dk: vec![0.0f32; rows * g.dk],
            dv: vec![0.0f32; rows * g.dv],
            dg: vec![0.0f32; rows],
            dbeta: vec![0.0f32; rows],
        }
    }

    fn parts<'a>(
        &'a mut self,
        g: &Geom,
        ds0: Option<&'a mut [f32]>,
        ds0_stride: usize,
    ) -> Vec<HeadGrads<'a>> {
        let ds0_parts: Vec<Option<&'a mut [f32]>> = match ds0 {
            Some(buf) => buf.chunks_mut(ds0_stride).map(Some).collect(),
            None => (0..g.heads).map(|_| None).collect(),
        };
        self.dq
            .chunks_mut(g.t * g.dk)
            .zip(self.dk.chunks_mut(g.t * g.dk))
            .zip(self.dv.chunks_mut(g.t * g.dv))
            .zip(self.dg.chunks_mut(g.t))
            .zip(self.dbeta.chunks_mut(g.t))
            .zip(ds0_parts)
            .map(|(((((dq, dk), dv), dg), dbeta), ds0)| HeadGrads {
                dq,
                dk,
                dv,
                dg,
                dbeta,
                ds0,
            })
            .collect()
    }

    fn write_token_major(&self, g: &Geom, grads: &mut GradsOut<'_>) {
        to_token_major(g, &self.dq, grads.dq, g.dk);
        to_token_major(g, &self.dk, grads.dk, g.dk);
        to_token_major(g, &self.dv, grads.dv, g.dv);
        to_token_major(g, &self.dg, grads.dg, 1);
        to_token_major(g, &self.dbeta, grads.dbeta, 1);
    }
}

/// Backward into `grads` (charged and zeroed by the caller), selecting
/// [`GDN_PRODUCTION`] under [`Numerics::Fast`] above [`CHUNKED_MIN_TIME`]
/// and [`GdnKernel::Sequential`] otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnDims,
    x: Operands<'_>,
    ckpt: &[f32],
    d_o: &[f32],
    dfin: Option<&[f32]>,
    grads: GradsOut<'_>,
) -> Result<(), OjasError> {
    backward_with(
        select_kernel(exec, d, x.g),
        op,
        budget,
        exec,
        d,
        x,
        ckpt,
        d_o,
        dfin,
        grads,
    )
}

/// Backward selecting [`GdnKernel::Sequential`] or [`GdnKernel::Chunked`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_with(
    kernel: GdnKernel,
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnDims,
    x: Operands<'_>,
    ckpt: &[f32],
    d_o: &[f32],
    dfin: Option<&[f32]>,
    grads: GradsOut<'_>,
) -> Result<(), OjasError> {
    match kernel {
        GdnKernel::Sequential => {
            backward_sequential(op, budget, exec, d, x, ckpt, d_o, dfin, grads)
        }
        GdnKernel::Chunked => backward_chunked(op, budget, exec, d, x, ckpt, d_o, dfin, grads),
    }
}

/// Token-sequential backward oracle.
// The reverse-mode step indexes its vectors as the out-of-tree f64
// reference that generated the published goldens does, term for term.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn backward_sequential(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnDims,
    x: Operands<'_>,
    ckpt: &[f32],
    d_o: &[f32],
    dfin: Option<&[f32]>,
    mut grads: GradsOut<'_>,
) -> Result<(), OjasError> {
    let g = Geom::new(op, &d)?;
    let rows = d.rows();
    let work = g.work(8);
    // Normalized q and k with their norms, and the head-major gradients.
    let ds0_scratch = match (x.cu_seqlens, grads.ds0.is_some()) {
        (Some(cu), true) if g.h > 1 => product(op, &[g.heads, cu.len() - 1, g.per])?,
        _ => 0,
    };
    let scratch = product(op, &[rows, 4 * g.dk + g.dv + 4])?.saturating_add(ds0_scratch);
    // A chunk of states, the running state, its gradient, the decayed state
    // and its gradient, and the per-token vectors.
    let task = product(op, &[CKPT + 4, g.per])?
        .saturating_add(4 * g.dv)
        .saturating_add(3 * g.dk);
    let per_task = product(op, &[g.inflight(exec, work), task])?;
    let _hold = room_for(op, budget, scratch.saturating_add(per_task))?;
    let (qn, rq) = l2norm_rows(x.q, g.dk);
    let (kh, rk) = l2norm_rows(x.k, g.dk);
    let mut grad_bufs = HeadGradBufs::new(rows, &g);
    let cancel = exec.pool.cancel_hook();
    let (dk, dv, per) = (g.dk, g.dv, g.per);
    let segs = Segs::new(x.cu_seqlens, g.t);
    let num_segs = segs.len();
    let ck_off_buf = CkptOffsets::new(&segs, g.nc);
    let ck_off = ck_off_buf.as_slice();
    let transpose_ds0 = x.cu_seqlens.is_some() && grads.ds0.is_some() && g.h > 1;
    let mut heads_ds0 = if transpose_ds0 {
        vec![0.0f32; g.heads * num_segs * per]
    } else {
        Vec::new()
    };
    let ds0_buf: Option<&mut [f32]> = if transpose_ds0 {
        Some(heads_ds0.as_mut_slice())
    } else {
        grads.ds0.as_deref_mut()
    };
    let parts = grad_bufs.parts(&g, ds0_buf, num_segs * per);
    fill_parts(exec, work, parts, |head, mut out| {
        cancel()?;
        let mut ds = vec![0.0f32; per];
        let mut states = vec![0.0f32; CKPT * per];
        let mut st = vec![0.0f32; per];
        let mut sh = vec![0.0f32; per];
        let mut dsh = vec![0.0f32; per];
        let (mut u, mut delta, mut ddelta) = (vec![0.0f32; dv], vec![0.0f32; dv], vec![0.0f32; dv]);
        let (mut dqh, mut dkh) = (vec![0.0f32; dk], vec![0.0f32; dk]);
        for seg in 0..num_segs {
            let (seg_start, seg_end) = segs.span(seg);
            let seg_len = seg_end - seg_start;
            let seg_nc = ck_off[seg + 1] - ck_off[seg];
            match dfin {
                Some(df) => {
                    let base = (seg * g.h + head) * per;
                    ds.copy_from_slice(&df[base..base + per]);
                }
                None => ds.fill(0.0),
            }
            for cc in (0..seg_nc).rev() {
                let local_t0 = cc * CKPT;
                let local_t1 = seg_len.min(local_t0 + CKPT);
                let (t0, t1) = (seg_start + local_t0, seg_start + local_t1);
                // The state entering every token of the chunk, from its checkpoint.
                let c = (head * g.nc + ck_off[seg] + cc) * per;
                st.copy_from_slice(&ckpt[c..c + per]);
                for ti in t0..t1 {
                    states[(ti - t0) * per..(ti - t0 + 1) * per].copy_from_slice(&st);
                    let row = g.row(head, ti);
                    step(
                        &mut st,
                        &kh[row * dk..(row + 1) * dk],
                        &x.v[row * dv..(row + 1) * dv],
                        exp_exact(x.g[row]),
                        x.beta[row],
                        &mut u,
                        &mut delta,
                    );
                }
                for ti in (t0..t1).rev() {
                    cancel()?;
                    let row = g.row(head, ti);
                    let qr = &qn[row * dk..(row + 1) * dk];
                    let kr = &kh[row * dk..(row + 1) * dk];
                    let vr = &x.v[row * dv..(row + 1) * dv];
                    let dor = &d_o[row * dv..(row + 1) * dv];
                    let a = exp_exact(x.g[row]);
                    let beta = x.beta[row];
                    let prev = &states[(ti - t0) * per..(ti - t0 + 1) * per];
                    for (s, &p) in sh.iter_mut().zip(prev) {
                        *s = p * a;
                    }
                    // u = v - S^^T k^, delta = beta u, as the forward formed them.
                    read_columns(&sh, kr, &mut u);
                    for j in 0..dv {
                        u[j] = vr[j] - u[j];
                        delta[j] = beta * u[j];
                    }
                    // o = S^T q^ with S = S^ + k^ delta^T.
                    for i in 0..dk {
                        let srow = &sh[i * dv..(i + 1) * dv];
                        let mut acc = 0.0f32;
                        for j in 0..dv {
                            let s = srow[j] + kr[i] * delta[j];
                            acc += s * dor[j];
                        }
                        dqh[i] = acc;
                        let qi = qr[i] * g.scale;
                        for (dsv, &dj) in ds[i * dv..(i + 1) * dv].iter_mut().zip(dor) {
                            *dsv += qi * dj;
                        }
                    }
                    // S = S^ + k^ delta^T.
                    read_columns(&ds, kr, &mut ddelta);
                    for i in 0..dk {
                        let mut acc = 0.0f32;
                        for (&dsv, &dj) in ds[i * dv..(i + 1) * dv].iter().zip(delta.iter()) {
                            acc += dsv * dj;
                        }
                        dkh[i] = acc;
                    }
                    // delta = beta (v - S^^T k^).
                    let mut dbeta = 0.0f32;
                    for j in 0..dv {
                        out.dv[ti * dv + j] = beta * ddelta[j];
                        dbeta += ddelta[j] * u[j];
                    }
                    out.dbeta[ti] = dbeta;
                    // dS^ = dS - beta k^ ddelta^T;  dk^ -= beta S^ ddelta.
                    for i in 0..dk {
                        let bk = beta * kr[i];
                        let mut acc = dkh[i];
                        for j in 0..dv {
                            let ix = i * dv + j;
                            dsh[ix] = ds[ix] - bk * ddelta[j];
                            acc -= beta * sh[ix] * ddelta[j];
                        }
                        dkh[i] = acc;
                    }
                    // S^ = exp(g) S_prev: dg = <dS^, S^>, dS_prev = exp(g) dS^.
                    let mut dg = 0.0f32;
                    for (&dsv, &shv) in dsh.iter().zip(sh.iter()) {
                        dg += dsv * shv;
                    }
                    out.dg[ti] = dg;
                    for (dsv, &dshv) in ds.iter_mut().zip(dsh.iter()) {
                        *dsv = a * dshv;
                    }
                    // l2norm: y = x r  =>  dx = r (dy - y (y . dy)); q^ = scale y.
                    let (rqv, rkv) = (rq[row], rk[row]);
                    let mut yq = 0.0f32;
                    let mut yk = 0.0f32;
                    for i in 0..dk {
                        yq += qr[i] * (dqh[i] * g.scale);
                        yk += kr[i] * dkh[i];
                    }
                    for i in 0..dk {
                        out.dq[ti * dk + i] =
                            (rqv * f64::from(dqh[i] * g.scale - qr[i] * yq)) as f32;
                        out.dk[ti * dk + i] = (rkv * f64::from(dkh[i] - kr[i] * yk)) as f32;
                    }
                }
            }
            if let Some(p) = out.ds0.as_deref_mut() {
                p[seg * per..(seg + 1) * per].copy_from_slice(&ds);
            }
        }
        Ok(())
    })?;
    if transpose_ds0 {
        if let Some(ds0) = grads.ds0.as_deref_mut() {
            transpose_head_seg_state(g.h, num_segs, per, &heads_ds0, ds0);
        }
    }
    grad_bufs.write_token_major(&g, &mut grads);
    Ok(())
}

/// Build the chunk-local WY matrices for `len <= CKPT` tokens using explicit
/// per-token decay products `d[i] = exp_exact(gs[i])`:
/// - `d [len]`: per-token decay `exp_exact(gs[i])`
/// - `es [len]`: forward products `es[0] = d[0]`, `es[i] = es[i - 1] * d[i]`
/// - `ws [len]`: backward products `ws[len - 1] = 1.0`, `ws[i] = ws[i + 1] * d[i + 1]`
/// - `m_mat [len, len]`: lower-inclusive `(Q_c K_c^T) * E`
/// - `kk [len, len]`: `K_c K_c^T`
/// - `w_mat [len, len]`: unit lower-triangular `(I + A)^-1`, where strictly-lower `A_ij = beta_i E_ij KK_ij`
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn build_chunk_wy(
    op: &'static str,
    exec: Exec<'_>,
    len: usize,
    dk: usize,
    qc: &[f32],
    kc: &[f32],
    gs: &[f32],
    bs: &[f32],
    d: &mut [f32],
    es: &mut [f32],
    ws: &mut [f32],
    m_mat: &mut [f32],
    kk: &mut [f32],
    a_mat: &mut [f32],
    w_mat: &mut [f32],
) -> Result<(), OjasError> {
    let mut es_acc = 1.0f32;
    for i in 0..len {
        let di = exp_exact(gs[i]);
        d[i] = di;
        es_acc *= di;
        es[i] = es_acc;
    }
    ws[len - 1] = 1.0;
    for i in (0..len - 1).rev() {
        ws[i] = ws[i + 1] * d[i + 1];
    }

    let q_view = Mat::row_major(qc, len, dk);
    let k_view = Mat::row_major(kc, len, dk);
    let kt_view = k_view.t();
    gemm::gemm_out(op, exec, &q_view, &kt_view, &mut m_mat[..len * len])?;
    gemm::gram_out(op, exec, &k_view, &mut kk[..len * len])?;

    a_mat[..len * len].fill(0.0);
    w_mat[..len * len].fill(0.0);
    for r in 0..len {
        let br = bs[r];
        for c in (r + 1)..len {
            m_mat[r * len + c] = 0.0;
        }
        // c == r: e = 1.0; m_mat[r * len + r] already holds Q_r . K_r.
        let mut e = 1.0f32;
        for c in (0..r).rev() {
            e *= d[c + 1];
            let idx = r * len + c;
            m_mat[idx] *= e;
            a_mat[idx] = (br * e) * kk[idx];
        }
    }

    // Forward substitution for W = (I + A)^-1 (unit lower triangular).
    for i in 0..len {
        w_mat[i * len + i] = 1.0;
        for j in 0..i {
            let mut s = 0.0f32;
            for k in j..i {
                s += a_mat[i * len + k] * w_mat[k * len + j];
            }
            w_mat[i * len + j] = -s;
        }
    }
    Ok(())
}

/// 64-token chunked WY forward dispatched through [`crate::gemm`].
#[allow(clippy::needless_range_loop)]
fn forward_chunked(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnDims,
    x: Operands<'_>,
    [out, fin, ckpt]: [&mut [f32]; 3],
) -> Result<(), OjasError> {
    if has_positive_gate(x.g) {
        return forward_sequential(op, budget, exec, d, x, [out, fin, ckpt]);
    }
    let g = Geom::new(op, &d)?;
    let rows = d.rows();
    let work = g.work(3);
    let inflight = g.inflight(exec, work);
    let max_len = g.t.min(CKPT);
    let serial_pool = Arc::new(Pool::serial());
    let gemm_exec = if inflight > 1 {
        Exec {
            pool: &serial_pool,
            numerics: exec.numerics,
        }
    } else {
        exec
    };
    let gemm_scratch = [
        gemm::scratch(op, gemm_exec, max_len, g.dk, max_len)?,
        gemm::scratch(op, gemm_exec, max_len, g.dk, g.dv)?,
        gemm::scratch(op, gemm_exec, max_len, max_len, g.dv)?,
        gemm::scratch(op, gemm_exec, g.dk, max_len, g.dv)?,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);

    let overflow = || OjasError::OutOfRange {
        op,
        detail: "gdn chunked forward scratch length overflows".to_string(),
    };
    let qk = product(op, &[rows, 2, g.dk])?;
    let head_major = if g.h == 1 {
        0
    } else {
        product(op, &[rows, g.dv])?
    };
    let shared = qk.checked_add(head_major).ok_or_else(overflow)?;
    let chunk_sq = product(op, &[max_len, max_len])?;
    let chunk_dk = product(op, &[max_len, g.dk])?;
    let chunk_dv = product(op, &[max_len, g.dv])?;
    let task_bufs = g
        .per
        .checked_add(product(op, &[2, chunk_dk])?)
        .and_then(|v| v.checked_add(product(op, &[5, chunk_dv]).ok()?))
        .and_then(|v| v.checked_add(product(op, &[4, chunk_sq]).ok()?))
        .and_then(|v| v.checked_add(gemm_scratch))
        .ok_or_else(overflow)?;
    let per_task = product(op, &[inflight, task_bufs])?;
    let charged = shared.checked_add(per_task).ok_or_else(overflow)?;
    let _hold = room_for(op, budget, charged)?;

    let mut qh = l2norm_apply(x.q, g.dk, None);
    for qv in qh.iter_mut() {
        *qv *= g.scale;
    }
    let kh = l2norm_apply(x.k, g.dk, None);
    let cancel = exec.pool.cancel_hook();
    let (dk, dv, per) = (g.dk, g.dv, g.per);

    let head =
        |head: usize, oh: &mut [f32], fh: &mut [f32], ch: &mut [f32]| -> Result<(), OjasError> {
            cancel()?;
            let lexec = gemm_exec;
            let mut st = match x.s0 {
                Some(s0) => s0[head * per..(head + 1) * per].to_vec(),
                None => vec![0.0f32; per],
            };
            let mut qc = vec![0.0f32; max_len * dk];
            let mut kc = vec![0.0f32; max_len * dk];
            let mut vc = vec![0.0f32; max_len * dv];
            let mut xv = vec![0.0f32; max_len * dv];
            let mut yv = vec![0.0f32; max_len * dv];
            let mut dm = vec![0.0f32; max_len * dv];
            let mut md = vec![0.0f32; max_len * dv];
            let mut m_mat = vec![0.0f32; max_len * max_len];
            let mut kk = vec![0.0f32; max_len * max_len];
            let mut a_mat = vec![0.0f32; max_len * max_len];
            let mut w_mat = vec![0.0f32; max_len * max_len];
            let mut gs = [0.0f32; CKPT];
            let mut bs = [0.0f32; CKPT];
            let mut ds_tok = [0.0f32; CKPT];
            let mut es = [0.0f32; CKPT];
            let mut ws = [0.0f32; CKPT];

            for cc in 0..g.nc {
                cancel()?;
                let t0 = cc * CKPT;
                let t1 = g.t.min(t0 + CKPT);
                let len = t1 - t0;
                let c_off = cc * per;
                ch[c_off..c_off + per].copy_from_slice(&st);

                for ri in 0..len {
                    let row = g.row(head, t0 + ri);
                    qc[ri * dk..(ri + 1) * dk].copy_from_slice(&qh[row * dk..(row + 1) * dk]);
                    kc[ri * dk..(ri + 1) * dk].copy_from_slice(&kh[row * dk..(row + 1) * dk]);
                    vc[ri * dv..(ri + 1) * dv].copy_from_slice(&x.v[row * dv..(row + 1) * dv]);
                    gs[ri] = x.g[row];
                    bs[ri] = x.beta[row];
                }

                build_chunk_wy(
                    op,
                    lexec,
                    len,
                    dk,
                    &qc[..len * dk],
                    &kc[..len * dk],
                    &gs[..len],
                    &bs[..len],
                    &mut ds_tok[..len],
                    &mut es[..len],
                    &mut ws[..len],
                    &mut m_mat[..len * len],
                    &mut kk[..len * len],
                    &mut a_mat[..len * len],
                    &mut w_mat[..len * len],
                )?;

                let k_view = Mat::row_major(&kc[..len * dk], len, dk);
                let q_view = Mat::row_major(&qc[..len * dk], len, dk);
                let s_view = Mat::row_major(&st, dk, dv);

                // X = K_c S, Y = Q_c S
                gemm::gemm_out(op, lexec, &k_view, &s_view, &mut xv[..len * dv])?;
                gemm::gemm_out(op, lexec, &q_view, &s_view, &mut yv[..len * dv])?;

                // R = beta * (V - exp(G) * X) in place in xv
                for ri in 0..len {
                    let e = es[ri];
                    let b = bs[ri];
                    let xrow = &mut xv[ri * dv..(ri + 1) * dv];
                    let vrow = &vc[ri * dv..(ri + 1) * dv];
                    for j in 0..dv {
                        xrow[j] = b * (vrow[j] - e * xrow[j]);
                    }
                }

                // D = W R
                let w_view = Mat::row_major(&w_mat[..len * len], len, len);
                let r_view = Mat::row_major(&xv[..len * dv], len, dv);
                gemm::gemm_out(op, lexec, &w_view, &r_view, &mut dm[..len * dv])?;

                // O = exp(G) Y + M D
                let m_view = Mat::row_major(&m_mat[..len * len], len, len);
                let d_view = Mat::row_major(&dm[..len * dv], len, dv);
                gemm::gemm_out(op, lexec, &m_view, &d_view, &mut md[..len * dv])?;
                for ri in 0..len {
                    let e = es[ri];
                    let dst = &mut oh[(t0 + ri) * dv..(t0 + ri + 1) * dv];
                    let yrow = &yv[ri * dv..(ri + 1) * dv];
                    let mdrow = &md[ri * dv..(ri + 1) * dv];
                    for j in 0..dv {
                        dst[j] = e * yrow[j] + mdrow[j];
                    }
                }

                // S = exp(G_last) S + K_c^T (exp(G_last - G) D)
                let e_last = es[len - 1];
                for s in st.iter_mut() {
                    *s *= e_last;
                }
                for ri in 0..len {
                    let w = ws[ri];
                    let drow = &mut dm[ri * dv..(ri + 1) * dv];
                    for v in drow.iter_mut() {
                        *v *= w;
                    }
                }
                let kt_view = k_view.t();
                let dw_view = Mat::row_major(&dm[..len * dv], len, dv);
                gemm::gemm_acc(op, lexec, &kt_view, &dw_view, &mut st)?;
            }

            fh.copy_from_slice(&st);
            Ok(())
        };

    dispatch_forward(exec, &g, rows, work, 1, [out, fin, ckpt], head)
}

/// 64-token chunked WY backward dispatched through [`crate::gemm`].
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn backward_chunked(
    op: &'static str,
    budget: &Budget,
    exec: Exec<'_>,
    d: GdnDims,
    x: Operands<'_>,
    ckpt: &[f32],
    d_o: &[f32],
    dfin: Option<&[f32]>,
    mut grads: GradsOut<'_>,
) -> Result<(), OjasError> {
    if has_positive_gate(x.g) {
        return backward_sequential(op, budget, exec, d, x, ckpt, d_o, dfin, grads);
    }
    let g = Geom::new(op, &d)?;
    let rows = d.rows();
    let work = g.work(8);
    let inflight = g.inflight(exec, work);
    let max_len = g.t.min(CKPT);
    let serial_pool = Arc::new(Pool::serial());
    let gemm_exec = if inflight > 1 {
        Exec {
            pool: &serial_pool,
            numerics: exec.numerics,
        }
    } else {
        exec
    };
    let gemm_scratch = [
        gemm::scratch(op, gemm_exec, max_len, g.dk, max_len)?,
        gemm::scratch(op, gemm_exec, max_len, g.dk, g.dv)?,
        gemm::scratch(op, gemm_exec, max_len, max_len, g.dv)?,
        gemm::scratch(op, gemm_exec, max_len, g.dv, max_len)?,
        gemm::scratch(op, gemm_exec, max_len, g.dv, g.dk)?,
        gemm::scratch(op, gemm_exec, max_len, max_len, g.dk)?,
        gemm::scratch(op, gemm_exec, g.dk, max_len, g.dv)?,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);

    let overflow = || OjasError::OutOfRange {
        op,
        detail: "gdn chunked backward scratch length overflows".to_string(),
    };
    let shared = product(op, &[rows, 4 * g.dk + g.dv + 6])?;
    let chunk_sq = product(op, &[max_len, max_len])?;
    let chunk_dk = product(op, &[max_len, g.dk])?;
    let chunk_dv = product(op, &[max_len, g.dv])?;
    let task_bufs = g
        .per
        .checked_add(product(op, &[5, chunk_dk])?)
        .and_then(|v| v.checked_add(product(op, &[9, chunk_dv]).ok()?))
        .and_then(|v| v.checked_add(product(op, &[10, chunk_sq]).ok()?))
        .and_then(|v| v.checked_add(gemm_scratch))
        .ok_or_else(overflow)?;
    let per_task = product(op, &[inflight, task_bufs])?;
    let charged = shared.checked_add(per_task).ok_or_else(overflow)?;
    let _hold = room_for(op, budget, charged)?;

    let (qn, rq) = l2norm_rows(x.q, g.dk);
    let (kh, rk) = l2norm_rows(x.k, g.dk);
    let mut grad_bufs = HeadGradBufs::new(rows, &g);
    let parts = grad_bufs.parts(&g, grads.ds0.as_deref_mut(), g.per);
    let cancel = exec.pool.cancel_hook();
    let (dk, dv, per) = (g.dk, g.dv, g.per);

    fill_parts(exec, work, parts, |head, out| {
        cancel()?;
        let lexec = gemm_exec;
        let mut ds = match dfin {
            Some(df) => df[head * per..(head + 1) * per].to_vec(),
            None => vec![0.0f32; per],
        };
        let mut qc = vec![0.0f32; max_len * dk];
        let mut kc = vec![0.0f32; max_len * dk];
        let mut dqh_c = vec![0.0f32; max_len * dk];
        let mut dkh_c = vec![0.0f32; max_len * dk];
        let mut tmp_dk = vec![0.0f32; max_len * dk];
        let mut vc = vec![0.0f32; max_len * dv];
        let mut dop = vec![0.0f32; max_len * dv];
        let mut xv = vec![0.0f32; max_len * dv];
        let mut yv = vec![0.0f32; max_len * dv];
        let mut rv = vec![0.0f32; max_len * dv];
        let mut dm = vec![0.0f32; max_len * dv];
        let mut kds = vec![0.0f32; max_len * dv];
        let mut dd = vec![0.0f32; max_len * dv];
        let mut dr = vec![0.0f32; max_len * dv];
        let mut m_mat = vec![0.0f32; max_len * max_len];
        let mut kk = vec![0.0f32; max_len * max_len];
        let mut a_mat = vec![0.0f32; max_len * max_len];
        let mut w_mat = vec![0.0f32; max_len * max_len];
        let mut p_mat = vec![0.0f32; max_len * max_len];
        let mut dp_mat = vec![0.0f32; max_len * max_len];
        let mut dscore = vec![0.0f32; max_len * max_len];
        let mut das_sym = vec![0.0f32; max_len * max_len];
        let mut gtot = vec![0.0f32; max_len * max_len];
        let mut dbs = vec![0.0f32; max_len * max_len];

        let mut gs = [0.0f32; CKPT];
        let mut bs = [0.0f32; CKPT];
        let mut ds_tok = [0.0f32; CKPT];
        let mut es = [0.0f32; CKPT];
        let mut ws = [0.0f32; CKPT];
        let mut xs = [0.0f32; CKPT];
        let mut dgs = [0.0f32; CKPT];
        let mut dbrs = [0.0f32; CKPT];
        let mut dgs_tot = [0.0f32; CKPT];
        let mut db_tot = [0.0f32; CKPT];

        for cc in (0..g.nc).rev() {
            cancel()?;
            let t0 = cc * CKPT;
            let t1 = g.t.min(t0 + CKPT);
            let len = t1 - t0;
            let c_off = (head * g.nc + cc) * per;
            let s0_c = &ckpt[c_off..c_off + per];

            for ri in 0..len {
                let row = g.row(head, t0 + ri);
                let qrow = &qn[row * dk..(row + 1) * dk];
                let qdst = &mut qc[ri * dk..(ri + 1) * dk];
                for i in 0..dk {
                    qdst[i] = qrow[i] * g.scale;
                }
                kc[ri * dk..(ri + 1) * dk].copy_from_slice(&kh[row * dk..(row + 1) * dk]);
                vc[ri * dv..(ri + 1) * dv].copy_from_slice(&x.v[row * dv..(row + 1) * dv]);
                dop[ri * dv..(ri + 1) * dv].copy_from_slice(&d_o[row * dv..(row + 1) * dv]);
                gs[ri] = x.g[row];
                bs[ri] = x.beta[row];
            }

            build_chunk_wy(
                op,
                lexec,
                len,
                dk,
                &qc[..len * dk],
                &kc[..len * dk],
                &gs[..len],
                &bs[..len],
                &mut ds_tok[..len],
                &mut es[..len],
                &mut ws[..len],
                &mut m_mat[..len * len],
                &mut kk[..len * len],
                &mut a_mat[..len * len],
                &mut w_mat[..len * len],
            )?;

            let mut sdot = 0.0f32;
            for (&s0v, &dsv) in s0_c.iter().zip(ds.iter()) {
                sdot += s0v * dsv;
            }

            let k_view = Mat::row_major(&kc[..len * dk], len, dk);
            let q_view = Mat::row_major(&qc[..len * dk], len, dk);
            let s0_view = Mat::row_major(s0_c, dk, dv);
            let ds_view = Mat::row_major(&ds, dk, dv);

            // X = K S0, Y = Q S0, R = beta (V - exp(G) X), D = W R
            gemm::gemm_out(op, lexec, &k_view, &s0_view, &mut xv[..len * dv])?;
            gemm::gemm_out(op, lexec, &q_view, &s0_view, &mut yv[..len * dv])?;
            for ri in 0..len {
                let e = es[ri];
                let b = bs[ri];
                let xrow = &xv[ri * dv..(ri + 1) * dv];
                let vrow = &vc[ri * dv..(ri + 1) * dv];
                let rrow = &mut rv[ri * dv..(ri + 1) * dv];
                for j in 0..dv {
                    rrow[j] = b * (vrow[j] - e * xrow[j]);
                }
            }
            let w_view = Mat::row_major(&w_mat[..len * len], len, len);
            let r_view = Mat::row_major(&rv[..len * dv], len, dv);
            gemm::gemm_out(op, lexec, &w_view, &r_view, &mut dm[..len * dv])?;

            // K dS, dD = M^T dO + exp(G_last - G) (K dS), dR = W^T dD
            gemm::gemm_out(op, lexec, &k_view, &ds_view, &mut kds[..len * dv])?;
            let mt_view = Mat::row_major(&m_mat[..len * len], len, len).t();
            let dop_view = Mat::row_major(&dop[..len * dv], len, dv);
            gemm::gemm_out(op, lexec, &mt_view, &dop_view, &mut dd[..len * dv])?;
            for ri in 0..len {
                let w = ws[ri];
                let krow = &kds[ri * dv..(ri + 1) * dv];
                let drow = &dm[ri * dv..(ri + 1) * dv];
                let ddrow = &mut dd[ri * dv..(ri + 1) * dv];
                let mut xacc = 0.0f32;
                for j in 0..dv {
                    xacc += krow[j] * drow[j];
                    ddrow[j] += w * krow[j];
                }
                xs[ri] = w * xacc;
            }
            let wt_view = w_view.t();
            let dd_view = Mat::row_major(&dd[..len * dv], len, dv);
            gemm::gemm_out(op, lexec, &wt_view, &dd_view, &mut dr[..len * dv])?;

            // Per-row gate partials and dv
            for ri in 0..len {
                let e = es[ri];
                let b = bs[ri];
                let yrow = &yv[ri * dv..(ri + 1) * dv];
                let xrow = &xv[ri * dv..(ri + 1) * dv];
                let vrow = &vc[ri * dv..(ri + 1) * dv];
                let dorow = &dop[ri * dv..(ri + 1) * dv];
                let drrow = &dr[ri * dv..(ri + 1) * dv];
                let dvdst = &mut out.dv[(t0 + ri) * dv..(t0 + ri + 1) * dv];
                let (mut ydot, mut dbr, mut xr) = (0.0f32, 0.0f32, 0.0f32);
                for j in 0..dv {
                    ydot += yrow[j] * dorow[j];
                    let z = vrow[j] - e * xrow[j];
                    let drv = drrow[j];
                    dbr += drv * z;
                    xr += xrow[j] * drv;
                    dvdst[j] = b * drv;
                }
                let mut dg_i = e * ydot - (e * b) * xr;
                if ri + 1 == len {
                    dg_i += es[len - 1] * sdot;
                }
                dgs[ri] = dg_i;
                dbrs[ri] = dbr;
            }

            // P = dO D^T, dP = dR D^T
            let dt_view = Mat::row_major(&dm[..len * dv], len, dv).t();
            let dr_view = Mat::row_major(&dr[..len * dv], len, dv);
            gemm::gemm_out(op, lexec, &dop_view, &dt_view, &mut p_mat[..len * len])?;
            gemm::gemm_out(op, lexec, &dr_view, &dt_view, &mut dp_mat[..len * len])?;

            dscore[..len * len].fill(0.0);
            das_sym[..len * len].fill(0.0);
            gtot[..len * len].fill(0.0);
            dbs[..len * len].fill(0.0);
            for t in 0..len {
                let bt = bs[t];
                let mut e = 1.0f32;
                for ii in (0..=t).rev() {
                    if ii < t {
                        e *= ds_tok[ii + 1];
                    }
                    let idx = t * len + ii;
                    let p = p_mat[idx];
                    dscore[idx] = e * p;
                    if ii < t {
                        let gm = m_mat[idx] * p;
                        let da = -dp_mat[idx];
                        let das_v = (da * bt) * e;
                        das_sym[idx] = das_v;
                        das_sym[ii * len + t] = das_v;
                        let kkv = kk[idx];
                        gtot[idx] = gm + das_v * kkv;
                        dbs[idx] = (da * e) * kkv;
                    }
                }
            }

            // Gate reductions -> dg, dbeta
            for i in 0..len {
                let (mut rs, mut cs, mut db) = (0.0f32, 0.0f32, 0.0f32);
                for j in 0..=i {
                    rs += gtot[i * len + j];
                    db += dbs[i * len + j];
                }
                for r in i..len {
                    cs += gtot[r * len + i];
                }
                dgs_tot[i] = (rs - cs) + dgs[i];
                db_tot[i] = db + dbrs[i];
            }
            for i in 0..len {
                let (mut cum, mut pre) = (0.0f32, 0.0f32);
                for u in (i..len).rev() {
                    cum += dgs_tot[u];
                }
                for j in 0..i {
                    pre += xs[j];
                }
                out.dg[t0 + i] = cum + pre;
                out.dbeta[t0 + i] = db_tot[i];
            }

            // dqh = dscore K_c + exp(G) (dO S0^T)
            let dscore_view = Mat::row_major(&dscore[..len * len], len, len);
            let s0t_view = s0_view.t();
            let dst_view = ds_view.t();
            gemm::gemm_out(op, lexec, &dscore_view, &k_view, &mut dqh_c[..len * dk])?;
            gemm::gemm_out(op, lexec, &dop_view, &s0t_view, &mut tmp_dk[..len * dk])?;
            for ri in 0..len {
                let e = es[ri];
                let dst = &mut dqh_c[ri * dk..(ri + 1) * dk];
                let src = &tmp_dk[ri * dk..(ri + 1) * dk];
                for i in 0..dk {
                    dst[i] += e * src[i];
                }
            }

            // dkh = dscore^T Q_c + (das + das^T) K_c + exp(G_last - G) (D dS^T) - exp(G) beta (dR S0^T)
            let dscoret_view = dscore_view.t();
            let das_view = Mat::row_major(&das_sym[..len * len], len, len);
            gemm::gemm_out(op, lexec, &dscoret_view, &q_view, &mut dkh_c[..len * dk])?;
            gemm::gemm_acc(op, lexec, &das_view, &k_view, &mut dkh_c[..len * dk])?;
            let d_view = Mat::row_major(&dm[..len * dv], len, dv);
            gemm::gemm_out(op, lexec, &d_view, &dst_view, &mut tmp_dk[..len * dk])?;
            for ri in 0..len {
                let w = ws[ri];
                let dst = &mut dkh_c[ri * dk..(ri + 1) * dk];
                let src = &tmp_dk[ri * dk..(ri + 1) * dk];
                for i in 0..dk {
                    dst[i] += w * src[i];
                }
            }
            gemm::gemm_out(op, lexec, &dr_view, &s0t_view, &mut tmp_dk[..len * dk])?;
            for ri in 0..len {
                let eb = es[ri] * bs[ri];
                let dst = &mut dkh_c[ri * dk..(ri + 1) * dk];
                let src = &tmp_dk[ri * dk..(ri + 1) * dk];
                for i in 0..dk {
                    dst[i] -= eb * src[i];
                }
            }

            // l2norm backward in f64 scale: y = x r => dx = r (dy - y (y . dy)); q^ = scale y
            for ri in 0..len {
                let ti = t0 + ri;
                let row = g.row(head, ti);
                let qr = &qn[row * dk..(row + 1) * dk];
                let kr = &kh[row * dk..(row + 1) * dk];
                let dqh_r = &dqh_c[ri * dk..(ri + 1) * dk];
                let dkh_r = &dkh_c[ri * dk..(ri + 1) * dk];
                let (rqv, rkv) = (rq[row], rk[row]);
                let mut yq = 0.0f32;
                let mut yk = 0.0f32;
                for i in 0..dk {
                    yq += qr[i] * (dqh_r[i] * g.scale);
                    yk += kr[i] * dkh_r[i];
                }
                for i in 0..dk {
                    out.dq[ti * dk + i] = (rqv * f64::from(dqh_r[i] * g.scale - qr[i] * yq)) as f32;
                    out.dk[ti * dk + i] = (rkv * f64::from(dkh_r[i] - kr[i] * yk)) as f32;
                }
            }

            // dS = exp(G_last) dS + Q_c^T (exp(G) dO) - K_c^T (exp(G) beta dR)
            let e_last = es[len - 1];
            for s in ds.iter_mut() {
                *s *= e_last;
            }
            for ri in 0..len {
                let e = es[ri];
                let eb = -(e * bs[ri]);
                let dorow = &mut dop[ri * dv..(ri + 1) * dv];
                let drrow = &mut dr[ri * dv..(ri + 1) * dv];
                for j in 0..dv {
                    dorow[j] *= e;
                    drrow[j] *= eb;
                }
            }
            let qt_view = q_view.t();
            let kt_view = k_view.t();
            let dop_scaled = Mat::row_major(&dop[..len * dv], len, dv);
            let dr_scaled = Mat::row_major(&dr[..len * dv], len, dv);
            gemm::gemm_acc(op, lexec, &qt_view, &dop_scaled, &mut ds)?;
            gemm::gemm_acc(op, lexec, &kt_view, &dr_scaled, &mut ds)?;
        }

        if let Some(p) = out.ds0 {
            p.copy_from_slice(&ds);
        }
        Ok(())
    })?;

    grad_bufs.write_token_major(&g, &mut grads);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::Numerics;

    fn lcg_vec(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                lo + (hi - lo) * u
            })
            .collect()
    }

    fn rel_err(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0.0f64;
        let mut max_ref = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite());
            max_abs = max_abs.max((f64::from(x) - f64::from(y)).abs());
            max_ref = max_ref.max(f64::from(y).abs());
        }
        max_abs / max_ref.max(1e-30)
    }

    #[test]
    fn chunked_matches_sequential_and_cross_composes_checkpoints() {
        let budget = Budget::new(1 << 28);
        let pool = Arc::new(Pool::new(2).unwrap());
        for numerics in [Numerics::Exact, Numerics::Fast] {
            let exec = Exec {
                pool: &pool,
                numerics,
            };
            for &(t, h) in &[(1usize, 1usize), (63, 2), (64, 2), (65, 2), (130, 3)] {
                let d = GdnDims {
                    batch: 2,
                    seq: t,
                    heads: h,
                    key_dim: 16,
                    value_dim: 12,
                    checkpoints: t.div_ceil(CKPT),
                    segments: 1,
                };
                let rows = d.rows();
                let q = lcg_vec(rows * d.key_dim, 1 + t as u64, -1.0, 1.0);
                let k = lcg_vec(rows * d.key_dim, 2 + t as u64, -1.0, 1.0);
                let v = lcg_vec(rows * d.value_dim, 3 + t as u64, -1.0, 1.0);
                let g = lcg_vec(rows, 4 + t as u64, -0.8, -0.05);
                let beta = lcg_vec(rows, 5 + t as u64, 0.1, 0.9);
                let s0 = lcg_vec(d.batch * d.heads * d.key_dim * d.value_dim, 6, -0.5, 0.5);
                let d_o = lcg_vec(rows * d.value_dim, 7, -1.0, 1.0);
                let dfin = lcg_vec(d.batch * d.heads * d.key_dim * d.value_dim, 8, -0.5, 0.5);
                let x = Operands {
                    q: &q,
                    k: &k,
                    v: &v,
                    g: &g,
                    beta: &beta,
                    s0: Some(&s0),
                    cu_seqlens: None,
                };
                let st_len = s0.len();
                let ck_len = d.batch * d.heads * d.checkpoints * d.key_dim * d.value_dim;

                let (mut o_seq, mut fin_seq, mut ck_seq) = (
                    vec![0.0; rows * d.value_dim],
                    vec![0.0; st_len],
                    vec![0.0; ck_len],
                );
                forward_with(
                    GdnKernel::Sequential,
                    "test_fwd_seq",
                    &budget,
                    exec,
                    d,
                    x,
                    [&mut o_seq, &mut fin_seq, &mut ck_seq],
                )
                .unwrap();

                let (mut o_chk, mut fin_chk, mut ck_chk) = (
                    vec![0.0; rows * d.value_dim],
                    vec![0.0; st_len],
                    vec![0.0; ck_len],
                );
                forward_with(
                    GdnKernel::Chunked,
                    "test_fwd_chk",
                    &budget,
                    exec,
                    d,
                    x,
                    [&mut o_chk, &mut fin_chk, &mut ck_chk],
                )
                .unwrap();

                assert!(rel_err(&o_chk, &o_seq) <= 1e-4, "o mismatch at T={t}");
                assert!(rel_err(&fin_chk, &fin_seq) <= 1e-4, "fin mismatch at T={t}");
                assert!(rel_err(&ck_chk, &ck_seq) <= 1e-4, "ckpt mismatch at T={t}");

                let run_bwd = |kernel: GdnKernel, ck: &[f32]| {
                    let mut dq = vec![0.0; rows * d.key_dim];
                    let mut dk = vec![0.0; rows * d.key_dim];
                    let mut dv = vec![0.0; rows * d.value_dim];
                    let mut dg = vec![0.0; rows];
                    let mut dbeta = vec![0.0; rows];
                    let mut ds0 = vec![0.0; st_len];
                    backward_with(
                        kernel,
                        "test_bwd",
                        &budget,
                        exec,
                        d,
                        x,
                        ck,
                        &d_o,
                        Some(&dfin),
                        GradsOut {
                            dq: &mut dq,
                            dk: &mut dk,
                            dv: &mut dv,
                            dg: &mut dg,
                            dbeta: &mut dbeta,
                            ds0: Some(&mut ds0),
                        },
                    )
                    .unwrap();
                    (dq, dk, dv, dg, dbeta, ds0)
                };

                let g_seq = run_bwd(GdnKernel::Sequential, &ck_seq);
                let g_chk = run_bwd(GdnKernel::Chunked, &ck_chk);
                let g_cross1 = run_bwd(GdnKernel::Sequential, &ck_chk);
                let g_cross2 = run_bwd(GdnKernel::Chunked, &ck_seq);

                for (tag, got) in [
                    ("chk", &g_chk),
                    ("chk_fwd->seq_bwd", &g_cross1),
                    ("seq_fwd->chk_bwd", &g_cross2),
                ] {
                    assert!(rel_err(&got.0, &g_seq.0) <= 1e-4, "{tag} dq T={t}");
                    assert!(rel_err(&got.1, &g_seq.1) <= 1e-4, "{tag} dk T={t}");
                    assert!(rel_err(&got.2, &g_seq.2) <= 1e-4, "{tag} dv T={t}");
                    assert!(rel_err(&got.3, &g_seq.3) <= 1e-4, "{tag} dg T={t}");
                    assert!(rel_err(&got.4, &g_seq.4) <= 1e-4, "{tag} dbeta T={t}");
                    assert!(rel_err(&got.5, &g_seq.5) <= 1e-4, "{tag} ds0 T={t}");
                }
            }
        }
    }

    #[test]
    fn chunked_exact_is_thread_count_independent() {
        let budget = Budget::new(1 << 28);
        let d = GdnDims {
            batch: 2,
            seq: 130,
            heads: 4,
            key_dim: 16,
            value_dim: 16,
            checkpoints: 130usize.div_ceil(CKPT),
            segments: 1,
        };
        let rows = d.rows();
        let q = lcg_vec(rows * d.key_dim, 11, -1.0, 1.0);
        let k = lcg_vec(rows * d.key_dim, 12, -1.0, 1.0);
        let v = lcg_vec(rows * d.value_dim, 13, -1.0, 1.0);
        let g = lcg_vec(rows, 14, -0.7, -0.05);
        let beta = lcg_vec(rows, 15, 0.1, 0.9);
        let s0 = lcg_vec(d.batch * d.heads * d.key_dim * d.value_dim, 16, -0.5, 0.5);
        let d_o = lcg_vec(rows * d.value_dim, 17, -1.0, 1.0);
        let dfin = lcg_vec(s0.len(), 18, -0.5, 0.5);
        let x = Operands {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            s0: Some(&s0),
            cu_seqlens: None,
        };
        let ck_len = d.batch * d.heads * d.checkpoints * d.key_dim * d.value_dim;

        let run = |threads: usize| {
            let pool = Arc::new(Pool::new(threads).unwrap());
            let exec = Exec {
                pool: &pool,
                numerics: Numerics::Exact,
            };
            let (mut o, mut fin, mut ck) = (
                vec![0.0; rows * d.value_dim],
                vec![0.0; s0.len()],
                vec![0.0; ck_len],
            );
            forward_with(
                GdnKernel::Chunked,
                "exact_fwd",
                &budget,
                exec,
                d,
                x,
                [&mut o, &mut fin, &mut ck],
            )
            .unwrap();
            let mut dq = vec![0.0; rows * d.key_dim];
            let mut dk = vec![0.0; rows * d.key_dim];
            let mut dv = vec![0.0; rows * d.value_dim];
            let mut dg = vec![0.0; rows];
            let mut dbeta = vec![0.0; rows];
            let mut ds0 = vec![0.0; s0.len()];
            backward_with(
                GdnKernel::Chunked,
                "exact_bwd",
                &budget,
                exec,
                d,
                x,
                &ck,
                &d_o,
                Some(&dfin),
                GradsOut {
                    dq: &mut dq,
                    dk: &mut dk,
                    dv: &mut dv,
                    dg: &mut dg,
                    dbeta: &mut dbeta,
                    ds0: Some(&mut ds0),
                },
            )
            .unwrap();
            [o, fin, ck, dq, dk, dv, dg, dbeta, ds0]
        };

        let one = run(1);
        let four = run(4);
        for (idx, (a, b)) in one.iter().zip(four.iter()).enumerate() {
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "Exact bits differed between 1 and 4 threads on output {idx}"
            );
        }
    }

    #[test]
    fn select_kernel_routes_positive_gate_to_sequential_and_keeps_non_positive_chunked() {
        let pool = Arc::new(Pool::new(1).unwrap());
        let fast = Exec {
            pool: &pool,
            numerics: Numerics::Fast,
        };
        let exact = Exec {
            pool: &pool,
            numerics: Numerics::Exact,
        };
        let d = GdnDims {
            batch: 1,
            seq: 260,
            heads: 1,
            key_dim: 64,
            value_dim: 64,
            checkpoints: 260usize.div_ceil(CKPT),
            segments: 1,
        };
        let non_pos = vec![-0.1f32; d.rows()];
        assert_eq!(select_kernel(fast, d, &non_pos), GdnKernel::Chunked);
        assert_eq!(select_kernel(exact, d, &non_pos), GdnKernel::Sequential);

        let mut extreme_neg = non_pos.clone();
        extreme_neg[0] = -2e38;
        extreme_neg[1] = -1e17;
        extreme_neg[2] = -1e8;
        extreme_neg[3] = 0.0;
        assert_eq!(select_kernel(fast, d, &extreme_neg), GdnKernel::Chunked);

        let mut with_pos = non_pos;
        with_pos[200] = 1e-6;
        assert_eq!(select_kernel(fast, d, &with_pos), GdnKernel::Sequential);
    }

    #[test]
    fn chunked_handles_extreme_negative_resets_positive_gates_and_mixed_chunks() {
        let budget = Budget::new(1 << 29);
        let pool = Arc::new(Pool::new(2).unwrap());
        let exec = Exec {
            pool: &pool,
            numerics: Numerics::Fast,
        };

        let check_case = |label: &str,
                          d: GdnDims,
                          g: Vec<f32>,
                          v: Vec<f32>,
                          s0: Vec<f32>,
                          d_o: Vec<f32>,
                          dfin: Vec<f32>| {
            let rows = d.rows();
            let q = lcg_vec(rows * d.key_dim, 101, -1.0, 1.0);
            let k = lcg_vec(rows * d.key_dim, 102, -1.0, 1.0);
            let beta = lcg_vec(rows, 103, 0.1, 0.9);
            let x = Operands {
                q: &q,
                k: &k,
                v: &v,
                g: &g,
                beta: &beta,
                s0: Some(&s0),
                cu_seqlens: None,
            };
            let st_len = s0.len();
            let ck_len = d.batch * d.heads * d.checkpoints * d.key_dim * d.value_dim;

            let (mut o_seq, mut fin_seq, mut ck_seq) = (
                vec![0.0; rows * d.value_dim],
                vec![0.0; st_len],
                vec![0.0; ck_len],
            );
            forward_with(
                GdnKernel::Sequential,
                "case_fwd_seq",
                &budget,
                exec,
                d,
                x,
                [&mut o_seq, &mut fin_seq, &mut ck_seq],
            )
            .unwrap();

            let (mut o_chk, mut fin_chk, mut ck_chk) = (
                vec![0.0; rows * d.value_dim],
                vec![0.0; st_len],
                vec![0.0; ck_len],
            );
            forward(
                "case_fwd_prod",
                &budget,
                exec,
                d,
                x,
                [&mut o_chk, &mut fin_chk, &mut ck_chk],
            )
            .unwrap();

            assert!(rel_err(&o_chk, &o_seq) <= 1e-4, "{label}: o mismatch");
            assert!(rel_err(&fin_chk, &fin_seq) <= 1e-4, "{label}: fin mismatch");
            assert!(rel_err(&ck_chk, &ck_seq) <= 1e-4, "{label}: ckpt mismatch");

            let run_bwd = |prod: bool, ck: &[f32]| {
                let mut dq = vec![0.0; rows * d.key_dim];
                let mut dk = vec![0.0; rows * d.key_dim];
                let mut dv = vec![0.0; rows * d.value_dim];
                let mut dg = vec![0.0; rows];
                let mut dbeta = vec![0.0; rows];
                let mut ds0 = vec![0.0; st_len];
                let grads = GradsOut {
                    dq: &mut dq,
                    dk: &mut dk,
                    dv: &mut dv,
                    dg: &mut dg,
                    dbeta: &mut dbeta,
                    ds0: Some(&mut ds0),
                };
                if prod {
                    backward(
                        "case_bwd_prod",
                        &budget,
                        exec,
                        d,
                        x,
                        ck,
                        &d_o,
                        Some(&dfin),
                        grads,
                    )
                } else {
                    backward_with(
                        GdnKernel::Sequential,
                        "case_bwd_seq",
                        &budget,
                        exec,
                        d,
                        x,
                        ck,
                        &d_o,
                        Some(&dfin),
                        grads,
                    )
                }
                .unwrap();
                (dq, dk, dv, dg, dbeta, ds0)
            };

            let g_seq = run_bwd(false, &ck_seq);
            let g_chk = run_bwd(true, &ck_chk);
            assert!(rel_err(&g_chk.0, &g_seq.0) <= 1e-4, "{label}: dq mismatch");
            assert!(rel_err(&g_chk.1, &g_seq.1) <= 1e-4, "{label}: dk mismatch");
            assert!(rel_err(&g_chk.2, &g_seq.2) <= 1e-4, "{label}: dv mismatch");
            assert!(rel_err(&g_chk.3, &g_seq.3) <= 1e-4, "{label}: dg mismatch");
            assert!(
                rel_err(&g_chk.4, &g_seq.4) <= 1e-4,
                "{label}: dbeta mismatch"
            );
            assert!(rel_err(&g_chk.5, &g_seq.5) <= 1e-4, "{label}: ds0 mismatch");
        };

        // Production Fast shape: T = 260 (> 256), Dk = Dv = 64 (>= 64).
        let d_prod = GdnDims {
            batch: 1,
            seq: 260,
            heads: 1,
            key_dim: 64,
            value_dim: 64,
            checkpoints: 260usize.div_ceil(CKPT),
            segments: 1,
        };
        let rows = d_prod.rows();
        let st_len = d_prod.batch * d_prod.heads * d_prod.key_dim * d_prod.value_dim;
        let v_rand = lcg_vec(rows * d_prod.value_dim, 201, -1.0, 1.0);
        let s0_rand = lcg_vec(st_len, 202, -0.5, 0.5);
        let do_rand = lcg_vec(rows * d_prod.value_dim, 203, -1.0, 1.0);
        let dfin_rand = lcg_vec(st_len, 204, -0.5, 0.5);

        // 1. Positive g = +1.5 with zero state and v = 0 (previously 0.0 * inf = NaN).
        check_case(
            "pos_g_1.5_zero_state",
            d_prod,
            vec![1.5; rows],
            vec![0.0; rows * d_prod.value_dim],
            vec![0.0; st_len],
            vec![0.0; rows * d_prod.value_dim],
            vec![0.0; st_len],
        );

        // 2. Extreme negative reset g[0] = -1e8 followed by -0.1.
        let mut g_1e8 = vec![-0.1; rows];
        g_1e8[0] = -1e8;
        check_case(
            "neg_reset_1e8",
            d_prod,
            g_1e8,
            v_rand.clone(),
            s0_rand.clone(),
            do_rand.clone(),
            dfin_rand.clone(),
        );

        // 3. Extreme negative reset g[0] = -1e17 followed by -0.1.
        let mut g_1e17 = vec![-0.1; rows];
        g_1e17[0] = -1e17;
        check_case(
            "neg_reset_1e17",
            d_prod,
            g_1e17,
            v_rand.clone(),
            s0_rand.clone(),
            do_rand.clone(),
            dfin_rand.clone(),
        );

        // 4. Extreme negative reset g[0] = g[1] = -2e38 followed by -0.1 (previously -inf - (-inf) = NaN).
        let mut g_2e38 = vec![-0.1; rows];
        g_2e38[0] = -2e38;
        g_2e38[1] = -2e38;
        check_case(
            "neg_reset_2e38",
            d_prod,
            g_2e38,
            v_rand.clone(),
            s0_rand.clone(),
            do_rand.clone(),
            dfin_rand.clone(),
        );

        // 5. Mixed chunks: negative resets + positive gate chunk.
        let mut g_mixed = vec![-0.1; rows];
        g_mixed[0] = -1e17;
        g_mixed[70] = -2e38;
        g_mixed[71] = -2e38;
        g_mixed[128..192].fill(0.05);
        check_case(
            "mixed_chunks",
            d_prod,
            g_mixed,
            v_rand,
            s0_rand,
            do_rand,
            dfin_rand,
        );
    }

    fn bits(xs: &[f32]) -> Vec<u32> {
        xs.iter().map(|v| v.to_bits()).collect()
    }

    fn run_seq(
        budget: &Budget,
        exec: Exec<'_>,
        d: GdnDims,
        x: Operands<'_>,
        d_o: &[f32],
        dfin: Option<&[f32]>,
        want_ds0: bool,
    ) -> [Vec<f32>; 9] {
        let rows = d.rows();
        let per = d.key_dim * d.value_dim;
        let st_len = d.segments * d.heads * per;
        let ck_len = d.batch * d.heads * d.checkpoints * per;
        let (mut o, mut fin, mut ck) = (
            vec![0.0; rows * d.value_dim],
            vec![0.0; st_len],
            vec![0.0; ck_len],
        );
        forward_with(
            GdnKernel::Sequential,
            "test_seq_fwd",
            budget,
            exec,
            d,
            x,
            [&mut o, &mut fin, &mut ck],
        )
        .unwrap();
        let (mut dq, mut dk, mut dv, mut dg, mut dbeta, mut ds0) = (
            vec![0.0; rows * d.key_dim],
            vec![0.0; rows * d.key_dim],
            vec![0.0; rows * d.value_dim],
            vec![0.0; rows],
            vec![0.0; rows],
            vec![0.0; st_len],
        );
        backward_with(
            GdnKernel::Sequential,
            "test_seq_bwd",
            budget,
            exec,
            d,
            x,
            &ck,
            d_o,
            dfin,
            GradsOut {
                dq: &mut dq,
                dk: &mut dk,
                dv: &mut dv,
                dg: &mut dg,
                dbeta: &mut dbeta,
                ds0: want_ds0.then_some(ds0.as_mut_slice()),
            },
        )
        .unwrap();
        [o, fin, ck, dq, dk, dv, dg, dbeta, ds0]
    }

    #[test]
    fn sequential_packed_matches_independent_segments_bitwise_for_single_and_multi_head() {
        let budget = Budget::new(1 << 28);
        let pool = Arc::new(Pool::new(2).unwrap());
        let exec = Exec {
            pool: &pool,
            numerics: Numerics::Exact,
        };
        let segs = [7usize, 70, 12];
        let total: usize = segs.iter().sum();
        let cu = [0u32, 7, 77, 89];
        let total_ckpts: usize = segs.iter().map(|s| s.div_ceil(CKPT)).sum();
        let (dk, dv) = (6usize, 8usize);
        let per = dk * dv;

        for h in [1usize, 3] {
            for with_states in [false, true] {
                let d_packed = GdnDims {
                    batch: 1,
                    seq: total,
                    heads: h,
                    key_dim: dk,
                    value_dim: dv,
                    checkpoints: total_ckpts,
                    segments: segs.len(),
                };
                let rows = d_packed.rows();
                let q = lcg_vec(rows * dk, 301 + h as u64, -1.0, 1.0);
                let k = lcg_vec(rows * dk, 302 + h as u64, -1.0, 1.0);
                let v = lcg_vec(rows * dv, 303 + h as u64, -1.0, 1.0);
                let g = lcg_vec(rows, 304 + h as u64, -0.8, -0.05);
                let beta = lcg_vec(rows, 305 + h as u64, 0.1, 0.9);
                let d_o = lcg_vec(rows * dv, 306 + h as u64, -1.0, 1.0);
                let s0_all = lcg_vec(segs.len() * h * per, 307 + h as u64, -0.5, 0.5);
                let dfin_all = lcg_vec(segs.len() * h * per, 308 + h as u64, -0.5, 0.5);

                let x_packed = Operands {
                    q: &q,
                    k: &k,
                    v: &v,
                    g: &g,
                    beta: &beta,
                    s0: with_states.then_some(s0_all.as_slice()),
                    cu_seqlens: Some(&cu),
                };
                let p = run_seq(
                    &budget,
                    exec,
                    d_packed,
                    x_packed,
                    &d_o,
                    with_states.then_some(dfin_all.as_slice()),
                    with_states,
                );

                let state_stride = h * per;
                for (seg_idx, w) in cu.windows(2).enumerate() {
                    let (t0, t1) = (w[0] as usize, w[1] as usize);
                    let len = t1 - t0;
                    let d_seg = GdnDims {
                        batch: 1,
                        seq: len,
                        heads: h,
                        key_dim: dk,
                        value_dim: dv,
                        checkpoints: len.div_ceil(CKPT),
                        segments: 1,
                    };
                    let s_rng = seg_idx * state_stride..(seg_idx + 1) * state_stride;
                    let x_seg = Operands {
                        q: &q[t0 * h * dk..t1 * h * dk],
                        k: &k[t0 * h * dk..t1 * h * dk],
                        v: &v[t0 * h * dv..t1 * h * dv],
                        g: &g[t0 * h..t1 * h],
                        beta: &beta[t0 * h..t1 * h],
                        s0: with_states.then_some(&s0_all[s_rng.clone()]),
                        cu_seqlens: None,
                    };
                    let s = run_seq(
                        &budget,
                        exec,
                        d_seg,
                        x_seg,
                        &d_o[t0 * h * dv..t1 * h * dv],
                        with_states.then_some(&dfin_all[s_rng.clone()]),
                        with_states,
                    );
                    assert_eq!(bits(&p[0][t0 * h * dv..t1 * h * dv]), bits(&s[0]));
                    assert_eq!(bits(&p[1][s_rng.clone()]), bits(&s[1]));
                    assert_eq!(bits(&p[3][t0 * h * dk..t1 * h * dk]), bits(&s[3]));
                    assert_eq!(bits(&p[4][t0 * h * dk..t1 * h * dk]), bits(&s[4]));
                    assert_eq!(bits(&p[5][t0 * h * dv..t1 * h * dv]), bits(&s[5]));
                    assert_eq!(bits(&p[6][t0 * h..t1 * h]), bits(&s[6]));
                    assert_eq!(bits(&p[7][t0 * h..t1 * h]), bits(&s[7]));
                    if with_states {
                        assert_eq!(bits(&p[8][s_rng]), bits(&s[8]));
                    }
                }
            }
        }
    }

    #[test]
    fn sequential_unpacked_batch_matches_independent_batches_bitwise_with_states() {
        let budget = Budget::new(1 << 28);
        let pool = Arc::new(Pool::new(2).unwrap());
        let exec = Exec {
            pool: &pool,
            numerics: Numerics::Exact,
        };
        let (batch, t, dk, dv) = (3usize, 70usize, 6usize, 8usize);
        let nc = t.div_ceil(CKPT);
        let per = dk * dv;

        for h in [1usize, 2] {
            let d_batched = GdnDims {
                batch,
                seq: t,
                heads: h,
                key_dim: dk,
                value_dim: dv,
                checkpoints: nc,
                segments: batch,
            };
            let rows = d_batched.rows();
            let q = lcg_vec(rows * dk, 401 + h as u64, -1.0, 1.0);
            let k = lcg_vec(rows * dk, 402 + h as u64, -1.0, 1.0);
            let v = lcg_vec(rows * dv, 403 + h as u64, -1.0, 1.0);
            let g = lcg_vec(rows, 404 + h as u64, -0.8, -0.05);
            let beta = lcg_vec(rows, 405 + h as u64, 0.1, 0.9);
            let s0 = lcg_vec(batch * h * per, 406 + h as u64, -0.5, 0.5);
            let d_o = lcg_vec(rows * dv, 407 + h as u64, -1.0, 1.0);
            let dfin = lcg_vec(batch * h * per, 408 + h as u64, -0.5, 0.5);

            let x_batched = Operands {
                q: &q,
                k: &k,
                v: &v,
                g: &g,
                beta: &beta,
                s0: Some(&s0),
                cu_seqlens: None,
            };
            let b = run_seq(&budget, exec, d_batched, x_batched, &d_o, Some(&dfin), true);

            let tok_stride = t * h;
            let state_stride = h * per;
            let ck_stride = h * nc * per;
            for bi in 0..batch {
                let d_one = GdnDims {
                    batch: 1,
                    seq: t,
                    heads: h,
                    key_dim: dk,
                    value_dim: dv,
                    checkpoints: nc,
                    segments: 1,
                };
                let (t_lo, t_hi) = (bi * tok_stride, (bi + 1) * tok_stride);
                let s_rng = bi * state_stride..(bi + 1) * state_stride;
                let ck_rng = bi * ck_stride..(bi + 1) * ck_stride;
                let x_one = Operands {
                    q: &q[t_lo * dk..t_hi * dk],
                    k: &k[t_lo * dk..t_hi * dk],
                    v: &v[t_lo * dv..t_hi * dv],
                    g: &g[t_lo..t_hi],
                    beta: &beta[t_lo..t_hi],
                    s0: Some(&s0[s_rng.clone()]),
                    cu_seqlens: None,
                };
                let one = run_seq(
                    &budget,
                    exec,
                    d_one,
                    x_one,
                    &d_o[t_lo * dv..t_hi * dv],
                    Some(&dfin[s_rng.clone()]),
                    true,
                );
                assert_eq!(bits(&b[0][t_lo * dv..t_hi * dv]), bits(&one[0]));
                assert_eq!(bits(&b[1][s_rng.clone()]), bits(&one[1]));
                assert_eq!(bits(&b[2][ck_rng]), bits(&one[2]));
                assert_eq!(bits(&b[3][t_lo * dk..t_hi * dk]), bits(&one[3]));
                assert_eq!(bits(&b[4][t_lo * dk..t_hi * dk]), bits(&one[4]));
                assert_eq!(bits(&b[5][t_lo * dv..t_hi * dv]), bits(&one[5]));
                assert_eq!(bits(&b[6][t_lo..t_hi]), bits(&one[6]));
                assert_eq!(bits(&b[7][t_lo..t_hi]), bits(&one[7]));
                assert_eq!(bits(&b[8][s_rng]), bits(&one[8]));
            }
        }
    }
}
