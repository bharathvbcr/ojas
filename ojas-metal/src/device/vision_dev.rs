//! Device side of the vision-op remainder: the commands of
//! `backend/vision_host.rs` encoded as dispatches of
//! `kernels/ojas_vision.metal` and, for the weight-gradient-only backward,
//! one tessl GEMM between two scans. Each op takes one status slot; the
//! elementwise and reduction kernels flag the input they read and the output
//! they write themselves, and a fault is reported at the next sync point like
//! every other op's.

use tessl::dispatch::set_u32;

use super::{bind, bind_st, u32_of, Half, Worker, ST_IN, ST_OUT, V};
use crate::link::{metal_err, Arg, Lane, Reply, Res};

/// Threads of one `ojas_reduce_axis` threadgroup (`VISION_REDUCE_THREADS` in
/// the Metal source): a power of two, since the kernel's tree halves the
/// group each step.
pub(super) const REDUCE_THREADS: usize = 256;

impl Worker {
    /// `tanh_forward` (`gy` is `None`) or `tanh_backward` (`x` is then the
    /// forward's output): one element a thread; the kernels check what they
    /// read and write.
    pub(super) fn tanh(&mut self, x: Arg, gy: Option<Arg>) -> Res<Reply> {
        let op = if gy.is_some() {
            "tanh_backward"
        } else {
            "tanh_forward"
        };
        let xv = self.view(x)?;
        let gv = gy.map(|g| self.view(g)).transpose()?;
        if gv.as_ref().is_some_and(|g| g.n != xv.n) {
            return Err(metal_err(format!(
                "{op}: the gradient does not hold the output's {} elements",
                xv.n
            )));
        }
        let n = u32_of(xv.n)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(op)?;
        match &gv {
            None => self.k1("ojas_tanh_fwd", xv.n, |b| {
                bind(b, &xv, 0);
                bind(b, &y, 1);
                set_u32(b, n, 2);
                bind_st(b, &st, 3);
            })?,
            Some(g) => self.k1("ojas_tanh_bwd", xv.n, |b| {
                bind(b, &xv, 0);
                bind(b, g, 1);
                bind(b, &y, 2);
                set_u32(b, n, 3);
                bind_st(b, &st, 4);
            })?,
        }
        Ok(self.keep(vec![y]))
    }

    /// `reduce_sum` or `reduce_mean` over the middle axis of `x` viewed as
    /// `[outer, axis_len, inner]`: one threadgroup per output element, a tree
    /// reduction in threadgroup memory. The kernel flags a non-finite input
    /// and a non-finite output itself.
    pub(super) fn reduce_axis(
        &mut self,
        x: Arg,
        [outer, axis_len, inner]: [u32; 3],
        mean: bool,
    ) -> Res<Reply> {
        let op = if mean { "reduce_mean" } else { "reduce_sum" };
        let xv = self.view(x)?;
        let outputs = (outer as usize).checked_mul(inner as usize);
        let want = outputs.and_then(|o| o.checked_mul(axis_len as usize));
        if outer == 0 || axis_len == 0 || inner == 0 || want != Some(xv.n) {
            return Err(metal_err(format!(
                "{op}: the buffer does not hold [{outer}, {axis_len}, {inner}]"
            )));
        }
        let outputs = outputs.unwrap_or(0);
        let y = self.fresh(outputs)?;
        let st = self.status(op)?;
        let flag = u32::from(mean);
        self.ktg("ojas_reduce_axis", outputs, 1, REDUCE_THREADS, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, outer, 2);
            set_u32(b, axis_len, 3);
            set_u32(b, inner, 4);
            set_u32(b, flag, 5);
            bind_st(b, &st, 6);
        })?;
        Ok(self.keep(vec![y]))
    }

    /// `reduce_sum_backward` or `reduce_mean_backward`: `g` `[outer, inner]`
    /// spread along the axis into `[outer, axis_len, inner]`, one output
    /// element a thread.
    pub(super) fn reduce_axis_bwd(
        &mut self,
        g: Arg,
        [outer, axis_len, inner]: [u32; 3],
        mean: bool,
    ) -> Res<Reply> {
        let op = if mean {
            "reduce_mean_backward"
        } else {
            "reduce_sum_backward"
        };
        let gv = self.view(g)?;
        let lanes = (outer as usize).checked_mul(inner as usize);
        let total = lanes.and_then(|l| l.checked_mul(axis_len as usize));
        if outer == 0 || axis_len == 0 || inner == 0 || lanes != Some(gv.n) {
            return Err(metal_err(format!(
                "{op}: the buffer does not hold the gradient [{outer}, {inner}]"
            )));
        }
        let n = total
            .ok_or_else(|| metal_err(format!("{op}: [{outer}, {axis_len}, {inner}] overflows")))?;
        let n32 = u32_of(n)?;
        let dx = self.fresh(n)?;
        let st = self.status(op)?;
        let flag = u32::from(mean);
        self.k1("ojas_reduce_axis_bwd", n, |b| {
            bind(b, &gv, 0);
            bind(b, &dx, 1);
            set_u32(b, n32, 2);
            set_u32(b, axis_len, 3);
            set_u32(b, inner, 4);
            set_u32(b, flag, 5);
            bind_st(b, &st, 6);
        })?;
        Ok(self.keep(vec![dx]))
    }

    /// `linear_backward_weight`: `gw = gyᵀ @ x` alone, the second product of
    /// `linear_bwd` on the same lane and through the same `gemm_tn`, so its
    /// bits are that op's `gw`. `w` is not read by the product, but it is
    /// checked in place (`check_operand` for f32, `check_half_operand` for
    /// packed bf16) so a poisoned weight fails closed without widening scratch
    /// and a `freeze_checked` clean mark skips the scan. No input gradient is
    /// allocated or computed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn linear_bwd_weight(
        &mut self,
        x: Arg,
        w: Arg,
        w_half: bool,
        gy: Arg,
        rows: usize,
        kin: usize,
        nout: usize,
        lane: Lane,
    ) -> Res<Reply> {
        const OP: &str = "linear_backward_weight";
        enum Weight {
            F32(V),
            Half(Half),
        }
        let xv = self.view(x)?;
        let wv = if w_half {
            Weight::Half(self.half_view(w)?)
        } else {
            Weight::F32(self.view(w)?)
        };
        let gv = self.view(gy)?;
        let gw = self.fresh(nout * kin)?;
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        match &wv {
            Weight::F32(wv) => self.check_operand(&st, w, wv, ST_IN)?,
            Weight::Half(wh) => self.check_half_operand(&st, w, wh, ST_IN)?,
        }
        self.check(&st, &gv, ST_IN)?;
        self.gemm_tn(lane, &gv, &xv, &gw, nout, rows, kin)?;
        self.check(&st, &gw, ST_OUT)?;
        Ok(self.keep(vec![gw]))
    }
}

#[cfg(test)]
mod pins {
    use super::REDUCE_THREADS;

    const SOURCE: &str = include_str!("../../kernels/ojas_vision.metal");

    /// The kernel's `partial` array and tree are sized by a `#define` a Rust
    /// constant cannot reach: a change on either side fails here, not as a
    /// wrong reduction on a device. (The kernel also fails the sync itself
    /// when it is launched with another group size.)
    #[test]
    fn the_reduce_threadgroup_size_equals_the_metal_define() {
        let line = format!("#define VISION_REDUCE_THREADS {REDUCE_THREADS}u");
        assert!(
            SOURCE.contains(&line),
            "ojas_vision.metal no longer has `{line}`"
        );
        assert!(REDUCE_THREADS.is_power_of_two() && REDUCE_THREADS >= 32);
    }
}
