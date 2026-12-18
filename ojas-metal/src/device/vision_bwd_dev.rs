//! Device side of the backwards of relu, slice and bilinear resampling: the
//! commands of `backend/vision_bwd_host.rs` encoded as dispatches of
//! `kernels/ojas_vision.metal`. Each op takes one status slot; the operands
//! are scanned for NaN and infinity (by the kernel for the relu and slice
//! gradients, by `ojas_check_finite` for the bilinear operands) and a fault
//! is reported at the next sync point like every other op's.

use super::{bind, bind_st, set_u32, u32_of, Worker, ST_IN};
use crate::link::{metal_err, Arg, AxisTable, BilinearGeom, Reply, Res};

/// An axis table that does not describe `size` inputs read by `out` outputs
/// is a bug in the caller, not a user error (the validator refused those).
fn table_fits(op: &'static str, t: &AxisTable, size: u32, out: u32) -> Res<()> {
    let taps = t.taps.len();
    let ok = t.starts.len() == size as usize + 1
        && t.starts.first() == Some(&0)
        && t.starts.last().is_some_and(|&last| last as usize == taps)
        && t.starts.windows(2).all(|p| p[0] <= p[1])
        && t.weights.len() == taps
        && t.taps.iter().all(|&o| o < out);
    if ok {
        Ok(())
    } else {
        Err(metal_err(format!(
            "{op}: an axis table does not describe {size} inputs read by {out} outputs"
        )))
    }
}

impl Worker {
    /// `relu_backward`: one element a thread, `x > 0 ? dy : +0`. The kernel
    /// flags a non-finite `x` or `dy` anywhere, as the CPU refuses it.
    pub(super) fn relu_bwd(&mut self, x: Arg, gy: Arg) -> Res<Reply> {
        const OP: &str = "relu_backward";
        let (xv, gv) = (self.view(x)?, self.view(gy)?);
        if xv.n != gv.n {
            return Err(metal_err(format!(
                "{OP}: the gradient holds {} elements, the input {}",
                gv.n, xv.n
            )));
        }
        let n = u32_of(xv.n)?;
        let dx = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_relu_bwd", xv.n, |b| {
            bind(b, &xv, 0);
            bind(b, &gv, 1);
            bind(b, &dx, 2);
            set_u32(b, n, 3);
            bind_st(b, &st, 4);
        })?;
        Ok(self.keep(vec![dx]))
    }

    /// `slice_backward`: one element a thread of the input-shaped result, a
    /// gather from the gradient inside the window and +0 outside it.
    pub(super) fn slice_bwd(
        &mut self,
        g: Arg,
        [outer, inner, axis_len, start, len]: [u32; 5],
    ) -> Res<Reply> {
        const OP: &str = "slice_backward";
        let gv = self.view(g)?;
        let total = (outer as usize)
            .checked_mul(axis_len as usize)
            .and_then(|n| n.checked_mul(inner as usize))
            .ok_or_else(|| metal_err(format!("{OP}: extent overflows")))?;
        let given = (outer as usize)
            .checked_mul(len as usize)
            .and_then(|n| n.checked_mul(inner as usize));
        if [outer, inner, axis_len, len].contains(&0)
            || u64::from(start) + u64::from(len) > u64::from(axis_len)
            || given != Some(gv.n)
        {
            return Err(metal_err(format!(
                "{OP}: rows {start}..+{len} of {axis_len} do not fit {} gradient values",
                gv.n
            )));
        }
        let n = u32_of(total)?;
        let dx = self.fresh(total)?;
        let st = self.status(OP)?;
        self.k1("ojas_slice_bwd", total, |b| {
            bind(b, &gv, 0);
            bind(b, &dx, 1);
            set_u32(b, n, 2);
            set_u32(b, axis_len, 3);
            set_u32(b, inner, 4);
            set_u32(b, start, 5);
            set_u32(b, len, 6);
            bind_st(b, &st, 7);
        })?;
        Ok(self.keep(vec![dx]))
    }

    /// `interpolate_bilinear_backward`: one thread per input element, a gather
    /// through the host's axis tables; no atomics. Both operands are scanned
    /// (the input is read for its shape only, but scanned as the CPU scans it).
    pub(super) fn bilinear_bwd(
        &mut self,
        x: Arg,
        dy: Arg,
        g: BilinearGeom,
        ys: AxisTable,
        xs: AxisTable,
    ) -> Res<Reply> {
        const OP: &str = "interpolate_bilinear_backward";
        let (xv, dv) = (self.view(x)?, self.view(dy)?);
        if [g.planes, g.h, g.w, g.oh, g.ow].contains(&0) {
            return Err(metal_err(format!("{OP}: a bilinear extent is zero")));
        }
        table_fits(OP, &ys, g.h, g.oh)?;
        table_fits(OP, &xs, g.w, g.ow)?;
        let count = |planes: u32, rows: u32, cols: u32| {
            (planes as usize)
                .checked_mul(rows as usize)
                .and_then(|n| n.checked_mul(cols as usize))
                .ok_or_else(|| metal_err(format!("{OP}: extent overflows")))
        };
        let (in_n, out_n) = (count(g.planes, g.h, g.w)?, count(g.planes, g.oh, g.ow)?);
        if xv.n != in_n || dv.n != out_n {
            return Err(metal_err(format!(
                "{OP}: the buffers do not hold {} planes of [{}, {}] and their [{}, {}] gradient",
                g.planes, g.h, g.w, g.oh, g.ow
            )));
        }
        let total = u32_of(in_n)?;
        u32_of(out_n)?;
        let dx = self.fresh(in_n)?;
        let tables = [
            self.fresh_from(&ys.starts)?,
            self.fresh_from(&ys.taps)?,
            self.fresh_from(&ys.weights)?,
            self.fresh_from(&xs.starts)?,
            self.fresh_from(&xs.taps)?,
            self.fresh_from(&xs.weights)?,
        ];
        let st = self.status(OP)?;
        self.check(&st, &xv, ST_IN)?;
        self.check(&st, &dv, ST_IN)?;
        self.k1("ojas_bilinear_bwd", in_n, |b| {
            bind(b, &dv, 0);
            for (k, t) in tables.iter().enumerate() {
                bind(b, t, 1 + k);
            }
            bind(b, &dx, 7);
            set_u32(b, total, 8);
            set_u32(b, g.h, 9);
            set_u32(b, g.w, 10);
            set_u32(b, g.oh, 11);
            set_u32(b, g.ow, 12);
            bind_st(b, &st, 13);
        })?;
        Ok(self.keep(vec![dx]))
    }
}
