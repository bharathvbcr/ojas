//! Device-thread dispatch for `Numerics::Exact` fixed-order, ascending-index,
//! no-FMA `f32` Metal kernels (`kernels/ojas_exact.metal`).

use tessl::dispatch::{set_f32, set_u32};

use super::{bind, bind_st, Worker};
use crate::encoder_bwd::LnBwdGeom;
use crate::link::{
    metal_err, Arg, AttnBwdGeom, AttnExtra, AttnGeom, GroupNormGeom, Reply, Res, RmsSide, SdpaGeom,
};

const NO_IGNORE: u32 = u32::MAX;

impl Worker {
    pub(super) fn exact_reduce_axis(
        &mut self,
        x: Arg,
        [outer, axis_len, inner]: [u32; 3],
        mean: bool,
    ) -> Res<Reply> {
        let op = if mean { "reduce_mean" } else { "reduce_sum" };
        let xv = self.view(x)?;
        let outputs = (outer as usize)
            .checked_mul(inner as usize)
            .ok_or_else(|| metal_err(format!("{op}: output size overflow")))?;
        let y = self.fresh(outputs)?;
        let st = self.status(op)?;
        let flag = u32::from(mean);
        self.k1("ojas_exact_reduce_axis_f32", outputs, |b| {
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

    pub(super) fn exact_reduce_axis_bwd(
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
        let total = (outer as usize)
            .checked_mul(axis_len as usize)
            .and_then(|n| n.checked_mul(inner as usize))
            .ok_or_else(|| metal_err(format!("{op}: output size overflow")))?;
        let dx = self.fresh(total)?;
        let st = self.status(op)?;
        let flag = u32::from(mean);
        self.k1("ojas_exact_reduce_axis_bwd_f32", total, |b| {
            bind(b, &gv, 0);
            bind(b, &dx, 1);
            set_u32(b, outer, 2);
            set_u32(b, axis_len, 3);
            set_u32(b, inner, 4);
            set_u32(b, flag, 5);
            bind_st(b, &st, 6);
        })?;
        Ok(self.keep(vec![dx]))
    }

    pub(super) fn exact_softmax(&mut self, x: Arg, rows: u32, dim: u32) -> Res<Reply> {
        const OP: &str = "softmax_forward";
        let xv = self.view(x)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_exact_softmax_fwd_f32", rows as usize, |b| {
            bind(b, &xv, 0);
            bind(b, &y, 1);
            set_u32(b, rows, 2);
            set_u32(b, dim, 3);
            bind_st(b, &st, 4);
        })?;
        Ok(self.keep(vec![y]))
    }

    pub(super) fn exact_softmax_bwd(&mut self, y: Arg, gy: Arg, rows: u32, dim: u32) -> Res<Reply> {
        const OP: &str = "softmax_backward";
        let yv = self.view(y)?;
        let gv = self.view(gy)?;
        let dx = self.fresh(yv.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_exact_softmax_bwd_f32", rows as usize, |b| {
            bind(b, &yv, 0);
            bind(b, &gv, 1);
            bind(b, &dx, 2);
            set_u32(b, rows, 3);
            set_u32(b, dim, 4);
            bind_st(b, &st, 5);
        })?;
        Ok(self.keep(vec![dx]))
    }

    pub(super) fn exact_rms_sides(&mut self, sides: &[RmsSide], eps: f32) -> Res<Reply> {
        let mut outs = Vec::new();
        for side in sides {
            let xv = self.view(side.x)?;
            let wv = self.view(side.w)?;
            match side.gy {
                None => {
                    let y = self.fresh(xv.n)?;
                    let st = self.status("rms_norm_forward")?;
                    self.k1("ojas_exact_rms_norm_fwd_f32", side.rows as usize, |b| {
                        bind(b, &xv, 0);
                        bind(b, &wv, 1);
                        bind(b, &y, 2);
                        set_u32(b, side.rows, 3);
                        set_u32(b, side.dim, 4);
                        set_f32(b, eps, 5);
                        bind_st(b, &st, 6);
                    })?;
                    outs.push(y);
                }
                Some(gy) => {
                    let gv = self.view(gy)?;
                    let dx = self.fresh(xv.n)?;
                    let dw = self.fresh(wv.n)?;
                    let st = self.status("rms_norm_backward")?;
                    self.k1("ojas_exact_rms_norm_bwd_dx_f32", side.rows as usize, |b| {
                        bind(b, &xv, 0);
                        bind(b, &wv, 1);
                        bind(b, &gv, 2);
                        bind(b, &dx, 3);
                        set_u32(b, side.rows, 4);
                        set_u32(b, side.dim, 5);
                        set_f32(b, eps, 6);
                        bind_st(b, &st, 7);
                    })?;
                    self.k1("ojas_exact_rms_norm_bwd_dw_f32", side.dim as usize, |b| {
                        bind(b, &xv, 0);
                        bind(b, &gv, 1);
                        bind(b, &dw, 2);
                        set_u32(b, side.rows, 3);
                        set_u32(b, side.dim, 4);
                        set_f32(b, eps, 5);
                        bind_st(b, &st, 6);
                    })?;
                    outs.push(dx);
                    outs.push(dw);
                }
            }
        }
        Ok(self.keep(outs))
    }

    pub(super) fn exact_layer_norm(
        &mut self,
        [x, w, bias]: [Arg; 3],
        [rows, dim]: [u32; 2],
        eps: f32,
    ) -> Res<Reply> {
        const OP: &str = "layer_norm_forward";
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = self.view(bias)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_exact_layer_norm_fwd_f32", rows as usize, |b| {
            bind(b, &xv, 0);
            bind(b, &wv, 1);
            bind(b, &bv, 2);
            bind(b, &y, 3);
            set_u32(b, rows, 4);
            set_u32(b, dim, 5);
            set_f32(b, eps, 6);
            bind_st(b, &st, 7);
        })?;
        Ok(self.keep(vec![y]))
    }

    pub(super) fn exact_ln_bwd(
        &mut self,
        [x, w, bias, gy]: [Arg; 4],
        geom: LnBwdGeom,
        eps: f32,
    ) -> Res<Reply> {
        const OP: &str = "layer_norm_backward";
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = self.view(bias)?;
        let gv = self.view(gy)?;
        let dx = self.fresh(xv.n)?;
        let dw = self.fresh(wv.n)?;
        let db = self.fresh(bv.n)?;
        let st = self.status(OP)?;
        self.k1(
            "ojas_exact_layer_norm_bwd_dx_f32",
            geom.rows as usize,
            |b| {
                bind(b, &xv, 0);
                bind(b, &wv, 1);
                bind(b, &bv, 2);
                bind(b, &gv, 3);
                bind(b, &dx, 4);
                set_u32(b, geom.rows, 5);
                set_u32(b, geom.dim, 6);
                set_f32(b, eps, 7);
                bind_st(b, &st, 8);
            },
        )?;
        self.k1(
            "ojas_exact_layer_norm_bwd_dwb_f32",
            geom.dim as usize,
            |b| {
                bind(b, &xv, 0);
                bind(b, &gv, 1);
                bind(b, &dw, 2);
                bind(b, &db, 3);
                set_u32(b, geom.rows, 4);
                set_u32(b, geom.dim, 5);
                set_f32(b, eps, 6);
                bind_st(b, &st, 7);
            },
        )?;
        Ok(self.keep(vec![dx, dw, db]))
    }

    pub(super) fn exact_group_norm(
        &mut self,
        [x, w, bias]: [Arg; 3],
        geom: GroupNormGeom,
        eps: f32,
    ) -> Res<Reply> {
        const OP: &str = "group_norm_forward";
        let xv = self.view(x)?;
        let wv = self.view(w)?;
        let bv = self.view(bias)?;
        let y = self.fresh(xv.n)?;
        let st = self.status(OP)?;
        self.k1("ojas_exact_group_norm_fwd_f32", geom.rows as usize, |b| {
            bind(b, &xv, 0);
            bind(b, &wv, 1);
            bind(b, &bv, 2);
            bind(b, &y, 3);
            set_u32(b, geom.rows, 4);
            set_u32(b, geom.width, 5);
            set_u32(b, geom.spatial, 6);
            set_u32(b, geom.per_group, 7);
            set_u32(b, geom.groups, 8);
            set_f32(b, eps, 9);
            bind_st(b, &st, 10);
        })?;
        Ok(self.keep(vec![y]))
    }

    pub(super) fn exact_sdpa(&mut self, q: Arg, k: Arg, v: Arg, geom: SdpaGeom) -> Res<Reply> {
        const OP: &str = "causal_sdpa_forward";
        let qv = self.view(q)?;
        let kv = self.view(k)?;
        let vv = self.view(v)?;
        let rows = (geom.bh as usize) * (geom.t as usize);
        let out = self.fresh(qv.n)?;
        let lse = self.fresh(rows)?;
        let st = self.status(OP)?;
        let kv_heads = geom.bh / geom.rep;
        let scale = ojas_core::sdpa_scale(geom.d as usize);
        self.k1("ojas_exact_attn_fwd_f32", rows, |b| {
            bind(b, &qv, 0);
            bind(b, &kv, 1);
            bind(b, &vv, 2);
            bind(b, &qv, 3); // dummy unused bias
            bind(b, &qv, 4); // dummy unused lens
            bind(b, &out, 5);
            bind(b, &lse, 6);
            set_u32(b, 1, 7); // batch folded into bh
            set_u32(b, geom.bh, 8);
            set_u32(b, kv_heads, 9);
            set_u32(b, geom.t, 10);
            set_u32(b, geom.t, 11);
            set_u32(b, geom.d, 12);
            set_u32(b, 1, 13); // causal
            set_u32(b, geom.window, 14);
            set_u32(b, 0, 15); // has_bias
            set_u32(b, 0, 16);
            set_u32(b, 0, 17);
            set_u32(b, 0, 18); // has_lens
            set_f32(b, scale, 19);
            bind_st(b, &st, 20);
        })?;
        Ok(self.keep(vec![out, lse]))
    }

    pub(super) fn exact_sdpa_bwd(&mut self, args: [Arg; 6], geom: SdpaGeom) -> Res<Reply> {
        const OP: &str = "causal_sdpa_backward";
        let [qv, kv, vv, ov, lv, dov] = [
            self.view(args[0])?,
            self.view(args[1])?,
            self.view(args[2])?,
            self.view(args[3])?,
            self.view(args[4])?,
            self.view(args[5])?,
        ];
        let dq = self.fresh(qv.n)?;
        let dk = self.fresh(kv.n)?;
        let dv = self.fresh(vv.n)?;
        let st = self.status(OP)?;
        let kv_heads = geom.bh / geom.rep;
        let q_rows = (geom.bh as usize) * (geom.t as usize);
        let kv_rows = (kv_heads as usize) * (geom.t as usize);
        let scale = ojas_core::sdpa_scale(geom.d as usize);
        self.k1("ojas_exact_attn_bwd_dq_f32", q_rows, |b| {
            bind(b, &qv, 0);
            bind(b, &kv, 1);
            bind(b, &vv, 2);
            bind(b, &ov, 3);
            bind(b, &lv, 4);
            bind(b, &dov, 5);
            bind(b, &qv, 6);
            bind(b, &qv, 7);
            bind(b, &dq, 8);
            set_u32(b, 1, 9);
            set_u32(b, geom.bh, 10);
            set_u32(b, kv_heads, 11);
            set_u32(b, geom.t, 12);
            set_u32(b, geom.t, 13);
            set_u32(b, geom.d, 14);
            set_u32(b, 1, 15);
            set_u32(b, geom.window, 16);
            set_u32(b, 0, 17);
            set_u32(b, 0, 18);
            set_u32(b, 0, 19);
            set_u32(b, 0, 20);
            set_f32(b, scale, 21);
            bind_st(b, &st, 22);
        })?;
        self.k1("ojas_exact_attn_bwd_dkv_f32", kv_rows, |b| {
            bind(b, &qv, 0);
            bind(b, &kv, 1);
            bind(b, &vv, 2);
            bind(b, &ov, 3);
            bind(b, &lv, 4);
            bind(b, &dov, 5);
            bind(b, &qv, 6);
            bind(b, &qv, 7);
            bind(b, &dk, 8);
            bind(b, &dv, 9);
            set_u32(b, 1, 10);
            set_u32(b, geom.bh, 11);
            set_u32(b, kv_heads, 12);
            set_u32(b, geom.t, 13);
            set_u32(b, geom.t, 14);
            set_u32(b, geom.d, 15);
            set_u32(b, 1, 16);
            set_u32(b, geom.window, 17);
            set_u32(b, 0, 18);
            set_u32(b, 0, 19);
            set_u32(b, 0, 20);
            set_u32(b, 0, 21);
            set_f32(b, scale, 22);
            bind_st(b, &st, 23);
        })?;
        Ok(self.keep(vec![dq, dk, dv]))
    }

    pub(super) fn exact_attn(
        &mut self,
        op: &'static str,
        [q, k, v]: [Arg; 3],
        bias: Option<Arg>,
        lens: Option<Arg>,
        geom: AttnGeom,
        extra: AttnExtra,
    ) -> Res<Reply> {
        let qv = self.view(q)?;
        let kv = self.view(k)?;
        let vv = self.view(v)?;
        let bv = bias.map(|a| self.view(a)).transpose()?;
        let lv = lens.map(|a| self.view(a)).transpose()?;
        let batch = geom.bh / geom.heads;
        let kv_heads = geom.heads / geom.rep;
        let rows = (geom.bh as usize) * (geom.q_len as usize);
        let out = self.fresh(qv.n)?;
        let lse = self.fresh(rows)?;
        let st = self.status(op)?;
        let window = if geom.causal {
            geom.window
        } else if extra.radius > 0 {
            extra.radius + 1
        } else {
            0
        };
        let (has_bias, bias_b_stride, bias_h_stride) = match geom.bias {
            Some([bb, bh, bq]) => {
                let h_stride = if bh == 1 { 0 } else { bq * geom.kv_len };
                let b_stride = if bb == 1 { 0 } else { bh * bq * geom.kv_len };
                (1u32, b_stride, h_stride)
            }
            None => (0u32, 0u32, 0u32),
        };
        let has_lens = u32::from(geom.has_lens);
        self.k1("ojas_exact_attn_fwd_f32", rows, |b| {
            bind(b, &qv, 0);
            bind(b, &kv, 1);
            bind(b, &vv, 2);
            bind(b, bv.as_ref().unwrap_or(&qv), 3);
            bind(b, lv.as_ref().unwrap_or(&qv), 4);
            bind(b, &out, 5);
            bind(b, &lse, 6);
            set_u32(b, batch, 7);
            set_u32(b, geom.heads, 8);
            set_u32(b, kv_heads, 9);
            set_u32(b, geom.q_len, 10);
            set_u32(b, geom.kv_len, 11);
            set_u32(b, geom.d, 12);
            set_u32(b, u32::from(geom.causal), 13);
            set_u32(b, window, 14);
            set_u32(b, has_bias, 15);
            set_u32(b, bias_b_stride, 16);
            set_u32(b, bias_h_stride, 17);
            set_u32(b, has_lens, 18);
            set_f32(b, extra.scale, 19);
            bind_st(b, &st, 20);
        })?;
        Ok(self.keep(vec![out, lse]))
    }

    pub(super) fn exact_attn_bwd(
        &mut self,
        op: &'static str,
        args: [Arg; 6],
        bias: Option<Arg>,
        lens: Option<Arg>,
        geom: AttnBwdGeom,
    ) -> Res<Reply> {
        if geom.bias_grad {
            return Err(ojas_core::OjasError::Unsupported {
                op,
                detail: "MetalBackend exact attention_backward with bias_grad is not yet supported"
                    .to_string(),
            });
        }
        let [qv, kv, vv, ov, lv, dov] = [
            self.view(args[0])?,
            self.view(args[1])?,
            self.view(args[2])?,
            self.view(args[3])?,
            self.view(args[4])?,
            self.view(args[5])?,
        ];
        let bv = bias.map(|a| self.view(a)).transpose()?;
        let lenv = lens.map(|a| self.view(a)).transpose()?;
        let ag = geom.attn;
        let batch = ag.bh / ag.heads;
        let kv_heads = ag.heads / ag.rep;
        let q_rows = (ag.bh as usize) * (ag.q_len as usize);
        let kv_rows = (batch as usize) * (kv_heads as usize) * (ag.kv_len as usize);
        let dq = self.fresh(qv.n)?;
        let dk = self.fresh(kv.n)?;
        let dv = self.fresh(vv.n)?;
        let st = self.status(op)?;
        let window = if ag.causal {
            ag.window
        } else if geom.radius > 0 {
            geom.radius + 1
        } else {
            0
        };
        let (has_bias, bias_b_stride, bias_h_stride) = match ag.bias {
            Some([bb, bh, bq]) => {
                let h_stride = if bh == 1 { 0 } else { bq * ag.kv_len };
                let b_stride = if bb == 1 { 0 } else { bh * bq * ag.kv_len };
                (1u32, b_stride, h_stride)
            }
            None => (0u32, 0u32, 0u32),
        };
        let has_lens = u32::from(ag.has_lens);
        self.k1("ojas_exact_attn_bwd_dq_f32", q_rows, |b| {
            bind(b, &qv, 0);
            bind(b, &kv, 1);
            bind(b, &vv, 2);
            bind(b, &ov, 3);
            bind(b, &lv, 4);
            bind(b, &dov, 5);
            bind(b, bv.as_ref().unwrap_or(&qv), 6);
            bind(b, lenv.as_ref().unwrap_or(&qv), 7);
            bind(b, &dq, 8);
            set_u32(b, batch, 9);
            set_u32(b, ag.heads, 10);
            set_u32(b, kv_heads, 11);
            set_u32(b, ag.q_len, 12);
            set_u32(b, ag.kv_len, 13);
            set_u32(b, ag.d, 14);
            set_u32(b, u32::from(ag.causal), 15);
            set_u32(b, window, 16);
            set_u32(b, has_bias, 17);
            set_u32(b, bias_b_stride, 18);
            set_u32(b, bias_h_stride, 19);
            set_u32(b, has_lens, 20);
            set_f32(b, geom.scale, 21);
            bind_st(b, &st, 22);
        })?;
        self.k1("ojas_exact_attn_bwd_dkv_f32", kv_rows, |b| {
            bind(b, &qv, 0);
            bind(b, &kv, 1);
            bind(b, &vv, 2);
            bind(b, &ov, 3);
            bind(b, &lv, 4);
            bind(b, &dov, 5);
            bind(b, bv.as_ref().unwrap_or(&qv), 6);
            bind(b, lenv.as_ref().unwrap_or(&qv), 7);
            bind(b, &dk, 8);
            bind(b, &dv, 9);
            set_u32(b, batch, 10);
            set_u32(b, ag.heads, 11);
            set_u32(b, kv_heads, 12);
            set_u32(b, ag.q_len, 13);
            set_u32(b, ag.kv_len, 14);
            set_u32(b, ag.d, 15);
            set_u32(b, u32::from(ag.causal), 16);
            set_u32(b, window, 17);
            set_u32(b, has_bias, 18);
            set_u32(b, bias_b_stride, 19);
            set_u32(b, bias_h_stride, 20);
            set_u32(b, has_lens, 21);
            set_f32(b, geom.scale, 22);
            bind_st(b, &st, 23);
        })?;
        Ok(self.keep(vec![dq, dk, dv]))
    }

    pub(super) fn exact_ce(
        &mut self,
        logits: Arg,
        targets: Arg,
        rows: u32,
        vocab: u32,
        ignore: Option<u32>,
        valid: u32,
        grad: bool,
    ) -> Res<Reply> {
        let op = if grad {
            "cross_entropy_mean_backward"
        } else {
            "cross_entropy_mean_forward"
        };
        let lv = self.view(logits)?;
        let tv = self.view(targets)?;
        let ign = ignore.unwrap_or(NO_IGNORE);
        let st = self.status(op)?;
        if grad {
            let g = self.fresh(lv.n)?;
            self.k1("ojas_exact_ce_bwd_f32", rows as usize, |b| {
                bind(b, &lv, 0);
                bind(b, &tv, 1);
                bind(b, &g, 2);
                set_u32(b, rows, 3);
                set_u32(b, vocab, 4);
                set_u32(b, ign, 5);
                set_u32(b, valid, 6);
                bind_st(b, &st, 7);
            })?;
            Ok(self.keep(vec![g]))
        } else {
            let row_losses = self.fresh(rows as usize)?;
            let out = self.fresh(1)?;
            self.k1("ojas_exact_ce_fwd_row_f32", rows as usize, |b| {
                bind(b, &lv, 0);
                bind(b, &tv, 1);
                bind(b, &row_losses, 2);
                set_u32(b, rows, 3);
                set_u32(b, vocab, 4);
                set_u32(b, ign, 5);
                bind_st(b, &st, 6);
            })?;
            self.k1("ojas_exact_ce_fwd_mean_f32", 1, |b| {
                bind(b, &row_losses, 0);
                bind(b, &tv, 1);
                bind(b, &out, 2);
                set_u32(b, rows, 3);
                set_u32(b, ign, 4);
                set_u32(b, valid, 5);
                bind_st(b, &st, 6);
            })?;
            Ok(self.keep(vec![out]))
        }
    }
}
