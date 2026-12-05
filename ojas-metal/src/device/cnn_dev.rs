//! Device side of average pooling and BatchNorm2d (card ft-96023b34): the
//! commands of `backend/cnn_host.rs` encoded as dispatches of
//! `kernels/ojas_vision.metal`. Each op takes one status slot. Small operands
//! (the per-channel vectors) are scanned here with `ojas_check_finite`; the
//! kernels flag the large operand they read (`ojas_bn_apply`,
//! `ojas_bn_bwd_sums`) and every output they write, so a fault is reported at
//! the next sync point like every other op's.

use super::pool::extents;
use super::vision_dev::REDUCE_THREADS;
use super::{bind, bind_st, set_f32, set_u32, u32_of, Worker, ST_IN};
use crate::link::{metal_err, Arg, BatchNormGeom, PoolGeom, Reply, Res};

/// The element count of the `[batch, channels, spatial]` operand a geometry
/// describes, after checking the 32-bit caps the kernels index with.
fn bn_extent(op: &'static str, g: &BatchNormGeom) -> Res<usize> {
    if [g.batch, g.channels, g.spatial].contains(&0) {
        return Err(metal_err(format!("{op}: a BatchNorm extent is zero")));
    }
    let n = (g.batch as usize)
        .checked_mul(g.channels as usize)
        .and_then(|n| n.checked_mul(g.spatial as usize))
        .ok_or_else(|| metal_err(format!("{op}: extent overflows")))?;
    u32_of(n)?;
    Ok(n)
}

impl Worker {
    /// `avg_pool2d_forward`: one thread per output element. The whole input
    /// is scanned (a pixel the floor-mode remainder leaves out of every
    /// window included), as the CPU scans it.
    pub(super) fn avg_pool2d(&mut self, x: Arg, g: PoolGeom) -> Res<Reply> {
        const OP: &str = "avg_pool2d_forward";
        let xv = self.view(x)?;
        let (in_n, out_n) = extents(OP, &g)?;
        if in_n != xv.n {
            return Err(metal_err(format!(
                "{OP}: the buffer does not hold {} planes of [{}, {}]",
                g.planes, g.h, g.w
            )));
        }
        let y = self.fresh(out_n)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        let total = u32_of(out_n)?;
        self.k1("ojas_avg_pool2d_fwd", out_n, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, total, 2);
            set_u32(b, g.h, 3);
            set_u32(b, g.w, 4);
            set_u32(b, g.oh, 5);
            set_u32(b, g.ow, 6);
            set_u32(b, g.kernel[0], 7);
            set_u32(b, g.kernel[1], 8);
            set_u32(b, g.stride[0], 9);
            set_u32(b, g.stride[1], 10);
            bind_st(b, &st, 11);
        })?;
        Ok(self.keep(vec![y]))
    }

    /// `avg_pool2d_backward`: one thread per input element, a gather over the
    /// windows that cover it; no atomics. Only `dy` is scanned: the forward's
    /// input is not an operand of the kernel.
    pub(super) fn avg_pool2d_bwd(&mut self, dy: Arg, g: PoolGeom) -> Res<Reply> {
        const OP: &str = "avg_pool2d_backward";
        let dv = self.view(dy)?;
        let (in_n, out_n) = extents(OP, &g)?;
        if out_n != dv.n {
            return Err(metal_err(format!(
                "{OP}: the buffer does not hold the [{}, {}] gradient of {} planes",
                g.oh, g.ow, g.planes
            )));
        }
        let dx = self.fresh(in_n)?;
        let st = self.status(OP)?;
        self.check(&st, &dv, ST_IN)?;
        let total = u32_of(in_n)?;
        self.k1("ojas_avg_pool2d_bwd", in_n, |b| {
            bind(b, &dv, 0);
            bind(b, &dx, 1);
            set_u32(b, total, 2);
            set_u32(b, g.h, 3);
            set_u32(b, g.w, 4);
            set_u32(b, g.oh, 5);
            set_u32(b, g.ow, 6);
            set_u32(b, g.kernel[0], 7);
            set_u32(b, g.kernel[1], 8);
            set_u32(b, g.stride[0], 9);
            set_u32(b, g.stride[1], 10);
            bind_st(b, &st, 11);
        })?;
        Ok(self.keep(vec![dx]))
    }

    /// `batch_norm_forward`: `ojas_bn_stats` (one threadgroup a channel) then
    /// `ojas_bn_apply` (one thread an element). Replies `[y, mean, invstd]`
    /// and, in training mode, `[rm', rv']`. The four per-channel operands
    /// are scanned here; `ojas_bn_apply` flags a non-finite `x` and `y`.
    pub(super) fn batch_norm(
        &mut self,
        args: [Arg; 5],
        g: BatchNormGeom,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Res<Reply> {
        const OP: &str = "batch_norm_forward";
        let n = bn_extent(OP, &g)?;
        let [x, w, b, rm, rv] = args;
        let (xv, wv, bv) = (self.view(x)?, self.view(w)?, self.view(b)?);
        let (rmv, rvv) = (self.view(rm)?, self.view(rv)?);
        let channels = g.channels as usize;
        if xv.n != n
            || [wv.n, bv.n, rmv.n, rvv.n]
                .iter()
                .any(|&len| len != channels)
        {
            return Err(metal_err(format!(
                "{OP}: the buffers do not hold [{}, {}, {}] and four [{}] vectors",
                g.batch, g.channels, g.spatial, g.channels
            )));
        }
        let y = self.fresh(n)?;
        let (mean, invstd) = (self.fresh(channels)?, self.fresh(channels)?);
        let updated = if training {
            Some((self.fresh(channels)?, self.fresh(channels)?))
        } else {
            None
        };
        let st = self.status(OP)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        self.check_operand(&st, b, &bv, ST_IN)?;
        self.check_operand(&st, rm, &rmv, ST_IN)?;
        self.check_operand(&st, rv, &rvv, ST_IN)?;
        let flag = u32::from(training);
        // Eval writes neither update: the kernel is bound to a buffer it
        // never writes through, so every index has a binding.
        let (rm_out, rv_out) = match &updated {
            Some((m, v)) => (m, v),
            None => (&mean, &invstd),
        };
        self.ktg("ojas_bn_stats", channels, 1, REDUCE_THREADS, |bd| {
            bind(bd, &xv, 0);
            bind(bd, &rmv, 1);
            bind(bd, &rvv, 2);
            bind(bd, &mean, 3);
            bind(bd, &invstd, 4);
            bind(bd, rm_out, 5);
            bind(bd, rv_out, 6);
            set_u32(bd, g.batch, 7);
            set_u32(bd, g.channels, 8);
            set_u32(bd, g.spatial, 9);
            set_u32(bd, flag, 10);
            set_f32(bd, momentum, 11);
            set_f32(bd, eps, 12);
            bind_st(bd, &st, 13);
        })?;
        let total = u32_of(n)?;
        self.k1("ojas_bn_apply", n, |bd| {
            bind(bd, &xv, 0);
            bind(bd, &mean, 1);
            bind(bd, &invstd, 2);
            bind(bd, &wv, 3);
            bind(bd, &bv, 4);
            bind(bd, &y, 5);
            set_u32(bd, total, 6);
            set_u32(bd, g.channels, 7);
            set_u32(bd, g.spatial, 8);
            bind_st(bd, &st, 9);
        })?;
        let mut outs = vec![y, mean, invstd];
        if let Some((m, v)) = updated {
            outs.extend([m, v]);
        }
        Ok(self.keep(outs))
    }

    /// `batch_norm_backward`: `ojas_bn_bwd_sums` (one threadgroup a channel,
    /// `db` and `dw`) then `ojas_bn_bwd_dx` (one thread an element) reading
    /// them. Replies `[dx, dweight, dbias]`. The per-channel operands are
    /// scanned here; the sums kernel flags a non-finite `x` or `dy`.
    pub(super) fn batch_norm_bwd(
        &mut self,
        args: [Arg; 5],
        g: BatchNormGeom,
        training: bool,
    ) -> Res<Reply> {
        const OP: &str = "batch_norm_backward";
        let n = bn_extent(OP, &g)?;
        let [x, w, mean, invstd, dy] = args;
        let (xv, wv, mv) = (self.view(x)?, self.view(w)?, self.view(mean)?);
        let (iv, gv) = (self.view(invstd)?, self.view(dy)?);
        let channels = g.channels as usize;
        if xv.n != n || gv.n != n || [wv.n, mv.n, iv.n].iter().any(|&len| len != channels) {
            return Err(metal_err(format!(
                "{OP}: the buffers do not hold [{}, {}, {}] twice and three [{}] vectors",
                g.batch, g.channels, g.spatial, g.channels
            )));
        }
        let dx = self.fresh(n)?;
        let (dw, db) = (self.fresh(channels)?, self.fresh(channels)?);
        let st = self.status(OP)?;
        self.check_operand(&st, w, &wv, ST_IN)?;
        self.check_operand(&st, mean, &mv, ST_IN)?;
        self.check_operand(&st, invstd, &iv, ST_IN)?;
        self.ktg("ojas_bn_bwd_sums", channels, 1, REDUCE_THREADS, |bd| {
            bind(bd, &xv, 0);
            bind(bd, &gv, 1);
            bind(bd, &mv, 2);
            bind(bd, &iv, 3);
            bind(bd, &db, 4);
            bind(bd, &dw, 5);
            set_u32(bd, g.batch, 6);
            set_u32(bd, g.channels, 7);
            set_u32(bd, g.spatial, 8);
            bind_st(bd, &st, 9);
        })?;
        let total = u32_of(n)?;
        let count = g
            .batch
            .checked_mul(g.spatial)
            .ok_or_else(|| metal_err(format!("{OP}: N * H * W overflows")))?;
        let flag = u32::from(training);
        self.k1("ojas_bn_bwd_dx", n, |bd| {
            bind(bd, &xv, 0);
            bind(bd, &gv, 1);
            bind(bd, &wv, 2);
            bind(bd, &mv, 3);
            bind(bd, &iv, 4);
            bind(bd, &db, 5);
            bind(bd, &dw, 6);
            bind(bd, &dx, 7);
            set_u32(bd, total, 8);
            set_u32(bd, g.channels, 9);
            set_u32(bd, g.spatial, 10);
            set_u32(bd, count, 11);
            set_u32(bd, flag, 12);
            bind_st(bd, &st, 13);
        })?;
        Ok(self.keep(vec![dx, dw, db]))
    }
}
