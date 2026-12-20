//! Spatial normalization ops: BatchNorm2d, GroupNorm, ChannelLayerNorm.

use ojas_core::shapes::{
    batch_norm_backward_dims, batch_norm_forward_dims, channel_layer_norm_backward_dims,
    channel_layer_norm_forward_dims, group_norm_backward_dims, group_norm_forward_dims,
    BatchNormDims, ChannelNormDims, GroupNormDims,
};
use ojas_core::{AffineGrad, BatchNormOut, OjasError, RunningStats, Tensor};
use ojas_kernels::WgslModule;

use super::{
    bind, k, product, rms_width, u, Kernel, Op, WgpuBackend, BN_B, BN_F, CLN_B, CLN_F, GN_B, GN_F,
};
use crate::context::{Slot::R, Slot::W};

const BN_SUM_PARTIAL: Kernel = k(WgslModule::Norm, "bn_sum_partial", &[R(2), W(5)]);
const BN_MEAN_FINISH: Kernel = k(
    WgslModule::Norm,
    "bn_mean_finish",
    &[R(2), R(3), W(5), W(6)],
);
const BN_VAR_PARTIAL: Kernel = k(WgslModule::Norm, "bn_var_partial", &[R(2), R(3), W(5)]);
const BN_STATS_FINISH: Kernel = k(
    WgslModule::Norm,
    "bn_stats_finish",
    &[R(2), R(3), W(5), W(6)],
);
const BN_EVAL_STATS: Kernel = k(WgslModule::Norm, "bn_eval_stats", &[R(2), R(3), W(5), W(6)]);
const BN_APPLY: Kernel = k(
    WgslModule::Norm,
    "bn_apply",
    &[R(2), R(3), R(4), R(7), R(8), W(5)],
);
const BN_BWD_PARTIAL: Kernel = k(
    WgslModule::Norm,
    "bn_bwd_partial",
    &[R(2), R(3), R(4), R(7), W(5), W(6)],
);
const BN_BWD_FINISH: Kernel = k(
    WgslModule::Norm,
    "bn_bwd_finish",
    &[R(2), R(3), W(5), W(6), W(10)],
);
const BN_BWD_DX: Kernel = k(
    WgslModule::Norm,
    "bn_bwd_dx",
    &[R(2), R(3), R(4), R(7), R(8), R(9), W(5)],
);

const GN_SUM_PARTIAL: Kernel = k(WgslModule::Norm, "gn_sum_partial", &[R(2), W(5)]);
const GN_MEAN_FINISH: Kernel = k(WgslModule::Norm, "gn_mean_finish", &[R(2), W(5)]);
const GN_VAR_PARTIAL: Kernel = k(WgslModule::Norm, "gn_var_partial", &[R(2), R(3), W(5)]);
const GN_RSTD_FINISH: Kernel = k(WgslModule::Norm, "gn_rstd_finish", &[R(2), W(5)]);
const GN_APPLY: Kernel = k(
    WgslModule::Norm,
    "gn_apply",
    &[R(2), R(3), R(4), R(7), R(8), W(5)],
);
const GN_BWD_GROUP_PARTIAL: Kernel = k(
    WgslModule::Norm,
    "gn_bwd_group_partial",
    &[R(2), R(3), R(4), R(7), R(8), W(5), W(6)],
);
const GN_BWD_GROUP_FINISH: Kernel = k(WgslModule::Norm, "gn_bwd_group_finish", &[R(2), R(3), W(5)]);
const GN_BWD_DX: Kernel = k(
    WgslModule::Norm,
    "gn_bwd_dx",
    &[R(2), R(3), R(4), R(7), R(8), R(9), W(5)],
);
const GN_BWD_CHAN_PARTIAL: Kernel = k(
    WgslModule::Norm,
    "gn_bwd_chan_partial",
    &[R(2), R(3), R(4), R(7), W(5), W(6)],
);
const CHAN_PAIR_FINISH: Kernel = k(
    WgslModule::Norm,
    "chan_pair_finish",
    &[R(2), R(3), W(5), W(6)],
);

const CLN_FWD: Kernel = k(WgslModule::Norm, "cln_fwd", &[R(2), R(3), R(4), W(5)]);
const CLN_BWD_POS: Kernel = k(
    WgslModule::Norm,
    "cln_bwd_pos",
    &[R(2), R(3), R(4), W(5), W(6), W(10)],
);
const CLN_BWD_CHAN_PARTIAL: Kernel = k(
    WgslModule::Norm,
    "cln_bwd_chan_partial",
    &[R(2), R(3), R(4), R(7), W(5), W(6)],
);

fn reduction_chunks(count: usize, max_per_dim: u32) -> usize {
    count
        .div_ceil(4096)
        .min(64)
        .min((max_per_dim as usize).max(1))
        .max(1)
}

impl WgpuBackend {
    fn check_2d_grid(&self, op: Op, gx: usize, gy: usize) -> Result<(u32, u32, u32), OjasError> {
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let x = u(op, gx)?;
        let y = u(op, gy)?;
        if x > max || y > max {
            return Err(OjasError::OutOfRange {
                op: op.name(),
                detail: format!("2D reduction grid ({x}, {y}) exceeds {max} per axis"),
            });
        }
        Ok((x, y, 1))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn batch_norm_forward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        running_mean: &Tensor,
        running_var: &Tensor,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<BatchNormOut, OjasError> {
        let op = BN_F;
        let d = batch_norm_forward_dims(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        )?;
        let BatchNormDims {
            batch,
            channels,
            spatial,
        } = d;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let rmv = self.placed(op, running_mean)?;
        let rvv = self.placed(op, running_var)?;
        let count = d.count();
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let chunks = reduction_chunks(count, max);
        let part_grid = if training {
            Some(self.check_2d_grid(op, chunks, channels)?)
        } else {
            None
        };
        let apply_grid = self.lanes(xv.elems)?;
        let (output, out_b) = self.out(op, xv.shape())?;
        let (saved_mean, sm_b) = self.out(op, &[channels])?;
        let (saved_invstd, si_b) = self.out(op, &[channels])?;
        let running = if training {
            let (new_rm, nrm_b) = self.out(op, &[channels])?;
            let (new_rv, nrv_b) = self.out(op, &[channels])?;
            Some((new_rm, nrm_b, new_rv, nrv_b))
        } else {
            None
        };
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        let rmb = bind(op, &mut job, &rmv)?;
        let rvb = bind(op, &mut job, &rvv)?;
        let running_out = if let Some((new_rm, nrm_b, new_rv, nrv_b)) = running {
            let part_elems = product(op, &[channels, chunks])?;
            let var_part_elems = product(op, &[part_elems, 2])?;
            self.fits(op, var_part_elems)?;
            let part = job.scratch((var_part_elems as u64) * 4)?;
            let pgrid = part_grid.expect("training grid");
            job.dispatch(
                &BN_SUM_PARTIAL,
                &[
                    u(op, batch)?,
                    u(op, channels)?,
                    u(op, spatial)?,
                    u(op, chunks)?,
                ],
                &[&xb, &part],
                pgrid,
            )?;
            let ch_grid = self.groups(channels)?;
            job.dispatch(
                &BN_MEAN_FINISH,
                &[
                    u(op, channels)?,
                    u(op, chunks)?,
                    u(op, count)?,
                    momentum.to_bits(),
                ],
                &[&part, &rmb, &sm_b, &nrm_b],
                ch_grid,
            )?;
            job.dispatch(
                &BN_VAR_PARTIAL,
                &[
                    u(op, batch)?,
                    u(op, channels)?,
                    u(op, spatial)?,
                    u(op, chunks)?,
                ],
                &[&xb, &sm_b, &part],
                pgrid,
            )?;
            job.dispatch(
                &BN_STATS_FINISH,
                &[
                    u(op, channels)?,
                    u(op, chunks)?,
                    u(op, count)?,
                    momentum.to_bits(),
                    eps.to_bits(),
                ],
                &[&part, &rvb, &si_b, &nrv_b],
                ch_grid,
            )?;
            Some(RunningStats {
                mean: new_rm,
                var: new_rv,
            })
        } else {
            job.dispatch(
                &BN_EVAL_STATS,
                &[u(op, channels)?, eps.to_bits()],
                &[&rmb, &rvb, &sm_b, &si_b],
                self.lanes(channels)?,
            )?;
            None
        };
        job.dispatch(
            &BN_APPLY,
            &[u(op, xv.elems)?, u(op, channels)?, u(op, spatial)?],
            &[&xb, &sm_b, &si_b, &wb, &bb, &out_b],
            apply_grid,
        )?;
        job.commit()?;
        Ok(BatchNormOut {
            output,
            saved_mean,
            saved_invstd,
            running: running_out,
        })
    }

    pub(super) fn batch_norm_backward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        saved_mean: &Tensor,
        saved_invstd: &Tensor,
        grad_output: &Tensor,
        training: bool,
    ) -> Result<AffineGrad, OjasError> {
        let op = BN_B;
        let d = batch_norm_backward_dims(
            input,
            weight,
            saved_mean,
            saved_invstd,
            grad_output,
            training,
        )?;
        let BatchNormDims {
            batch,
            channels,
            spatial,
        } = d;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let smv = self.placed(op, saved_mean)?;
        let siv = self.placed(op, saved_invstd)?;
        let gv = self.placed(op, grad_output)?;
        let count = d.count();
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let chunks = reduction_chunks(count, max);
        let pgrid = self.check_2d_grid(op, chunks, channels)?;
        let ch_grid = self.groups(channels)?;
        let dx_grid = self.lanes(xv.elems)?;
        let part_elems = product(op, &[channels, chunks])?;
        self.fits(op, part_elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, &[channels])?;
        let (gb, gbb) = self.out(op, &[channels])?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let smb = bind(op, &mut job, &smv)?;
        let sib = bind(op, &mut job, &siv)?;
        let dy = bind(op, &mut job, &gv)?;
        let p_dy = job.scratch((part_elems as u64) * 4)?;
        let p_dxh = job.scratch((part_elems as u64) * 4)?;
        let packed = job.scratch((channels as u64) * 8)?;
        job.dispatch(
            &BN_BWD_PARTIAL,
            &[
                u(op, batch)?,
                u(op, channels)?,
                u(op, spatial)?,
                u(op, chunks)?,
            ],
            &[&xb, &dy, &smb, &sib, &p_dy, &p_dxh],
            pgrid,
        )?;
        job.dispatch(
            &BN_BWD_FINISH,
            &[u(op, channels)?, u(op, chunks)?],
            &[&p_dy, &p_dxh, &gbb, &gwb, &packed],
            ch_grid,
        )?;
        job.dispatch(
            &BN_BWD_DX,
            &[
                u(op, xv.elems)?,
                u(op, channels)?,
                u(op, spatial)?,
                u(op, count)?,
                u32::from(training),
            ],
            &[&xb, &dy, &wb, &smb, &sib, &packed, &gxb],
            dx_grid,
        )?;
        job.commit()?;
        Ok(AffineGrad {
            input: gx,
            weight: gw,
            bias: gb,
        })
    }

    pub(super) fn group_norm_forward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let op = GN_F;
        let GroupNormDims {
            batch,
            channels,
            spatial,
            groups,
        } = group_norm_forward_dims(input, weight, bias, groups, eps)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let ng = product(op, &[batch, groups])?;
        let gs = product(op, &[channels / groups, spatial])?;
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let chunks = reduction_chunks(gs, max);
        let pgrid = self.check_2d_grid(op, chunks, ng)?;
        let ng_grid = self.groups(ng)?;
        let apply_grid = self.lanes(xv.elems)?;
        let part_elems = product(op, &[ng, chunks])?;
        let var_part_elems = product(op, &[part_elems, 2])?;
        self.fits(op, var_part_elems)?;
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        let part = job.scratch((var_part_elems as u64) * 4)?;
        let mean_b = job.scratch((ng as u64) * 4)?;
        // gn_rstd_finish writes [3, ng]: the f32 rstd, then gn_apply's (r, m).
        let rstd_b = job.scratch((ng as u64) * 12)?;
        job.dispatch(
            &GN_SUM_PARTIAL,
            &[u(op, ng)?, u(op, gs)?, u(op, chunks)?],
            &[&xb, &part],
            pgrid,
        )?;
        job.dispatch(
            &GN_MEAN_FINISH,
            &[u(op, ng)?, u(op, chunks)?, u(op, gs)?],
            &[&part, &mean_b],
            ng_grid,
        )?;
        job.dispatch(
            &GN_VAR_PARTIAL,
            &[u(op, ng)?, u(op, gs)?, u(op, chunks)?],
            &[&xb, &mean_b, &part],
            pgrid,
        )?;
        job.dispatch(
            &GN_RSTD_FINISH,
            &[u(op, ng)?, u(op, chunks)?, u(op, gs)?, eps.to_bits()],
            &[&part, &rstd_b],
            ng_grid,
        )?;
        job.dispatch(
            &GN_APPLY,
            &[
                u(op, xv.elems)?,
                u(op, channels)?,
                u(op, spatial)?,
                u(op, gs)?,
                u(op, ng)?,
            ],
            &[&xb, &mean_b, &rstd_b, &wb, &bb, &yb],
            apply_grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn group_norm_backward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        let op = GN_B;
        let GroupNormDims {
            batch,
            channels,
            spatial,
            groups,
        } = group_norm_backward_dims(input, weight, bias, grad_output, groups, eps)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let gv = self.placed(op, grad_output)?;
        let cpg = channels / groups;
        let ng = product(op, &[batch, groups])?;
        let gs = product(op, &[cpg, spatial])?;
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let g_chunks = reduction_chunks(gs, max);
        let c_chunks = reduction_chunks(batch * spatial, max);
        let g_pgrid = self.check_2d_grid(op, g_chunks, ng)?;
        let c_pgrid = self.check_2d_grid(op, c_chunks, channels)?;
        let ng_grid = self.groups(ng)?;
        let ch_grid = self.groups(channels)?;
        let dx_grid = self.lanes(xv.elems)?;
        let g_part_elems = product(op, &[ng, g_chunks])?;
        let g_var_part_elems = product(op, &[g_part_elems, 2])?;
        let c_part_elems = product(op, &[channels, c_chunks])?;
        self.fits(op, g_var_part_elems)?;
        self.fits(op, c_part_elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, &[channels])?;
        let (gb, gbb) = self.out(op, &[channels])?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        let dy = bind(op, &mut job, &gv)?;
        self.check_finite(op, &mut job, &bb, channels)?;

        let g_part0 = job.scratch((g_var_part_elems as u64) * 4)?;
        let g_part1 = job.scratch((g_part_elems as u64) * 4)?;
        let mean_b = job.scratch((ng as u64) * 4)?;
        // gn_rstd_finish writes [3, ng]: the f32 rstd, then gn_apply's (r, m).
        let rstd_b = job.scratch((ng as u64) * 12)?;
        let packed_ab = job.scratch((ng as u64) * 8)?;

        // Recompute group mean and rstd
        job.dispatch(
            &GN_SUM_PARTIAL,
            &[u(op, ng)?, u(op, gs)?, u(op, g_chunks)?],
            &[&xb, &g_part0],
            g_pgrid,
        )?;
        job.dispatch(
            &GN_MEAN_FINISH,
            &[u(op, ng)?, u(op, g_chunks)?, u(op, gs)?],
            &[&g_part0, &mean_b],
            ng_grid,
        )?;
        job.dispatch(
            &GN_VAR_PARTIAL,
            &[u(op, ng)?, u(op, gs)?, u(op, g_chunks)?],
            &[&xb, &mean_b, &g_part0],
            g_pgrid,
        )?;
        job.dispatch(
            &GN_RSTD_FINISH,
            &[u(op, ng)?, u(op, g_chunks)?, u(op, gs)?, eps.to_bits()],
            &[&g_part0, &rstd_b],
            ng_grid,
        )?;

        // Group sums a, b and dx
        job.dispatch(
            &GN_BWD_GROUP_PARTIAL,
            &[
                u(op, ng)?,
                u(op, gs)?,
                u(op, g_chunks)?,
                u(op, channels)?,
                u(op, spatial)?,
            ],
            &[&xb, &dy, &wb, &mean_b, &rstd_b, &g_part0, &g_part1],
            g_pgrid,
        )?;
        job.dispatch(
            &GN_BWD_GROUP_FINISH,
            &[u(op, ng)?, u(op, g_chunks)?],
            &[&g_part0, &g_part1, &packed_ab],
            ng_grid,
        )?;
        job.dispatch(
            &GN_BWD_DX,
            &[
                u(op, xv.elems)?,
                u(op, channels)?,
                u(op, spatial)?,
                u(op, gs)?,
                u(op, ng)?,
            ],
            &[&xb, &dy, &wb, &mean_b, &rstd_b, &packed_ab, &gxb],
            dx_grid,
        )?;

        // Channel sums dw, db
        let c_part0 = job.scratch((c_part_elems as u64) * 4)?;
        let c_part1 = job.scratch((c_part_elems as u64) * 4)?;
        job.dispatch(
            &GN_BWD_CHAN_PARTIAL,
            &[
                u(op, batch)?,
                u(op, channels)?,
                u(op, spatial)?,
                u(op, c_chunks)?,
                u(op, cpg)?,
                u(op, groups)?,
            ],
            &[&xb, &dy, &mean_b, &rstd_b, &c_part0, &c_part1],
            c_pgrid,
        )?;
        job.dispatch(
            &CHAN_PAIR_FINISH,
            &[u(op, channels)?, u(op, c_chunks)?],
            &[&c_part0, &c_part1, &gwb, &gbb],
            ch_grid,
        )?;
        job.commit()?;
        Ok(AffineGrad {
            input: gx,
            weight: gw,
            bias: gb,
        })
    }

    pub(super) fn channel_layer_norm_forward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let op = CLN_F;
        let ChannelNormDims {
            batch,
            channels,
            spatial,
        } = channel_layer_norm_forward_dims(input, weight, bias, eps)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let rows = product(op, &[batch, spatial])?;
        let grid = self.rms_grid(rows, channels)?;
        let width = rms_width(channels) as u32;
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        job.dispatch(
            &CLN_FWD,
            &[
                u(op, rows)?,
                u(op, channels)?,
                eps.to_bits(),
                width,
                u(op, spatial)?,
            ],
            &[&xb, &wb, &bb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn channel_layer_norm_backward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        let op = CLN_B;
        let ChannelNormDims {
            batch,
            channels,
            spatial,
        } = channel_layer_norm_backward_dims(input, weight, bias, grad_output, eps)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let gv = self.placed(op, grad_output)?;
        let rows = product(op, &[batch, spatial])?;
        let pos_grid = self.rms_grid(rows, channels)?;
        let width = rms_width(channels) as u32;
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let chunks = reduction_chunks(rows, max);
        let pgrid = self.check_2d_grid(op, chunks, channels)?;
        let ch_grid = self.groups(channels)?;
        let part_elems = product(op, &[channels, chunks])?;
        self.fits(op, rows)?;
        self.fits(op, part_elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, &[channels])?;
        let (gb, gbb) = self.out(op, &[channels])?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        let dy = bind(op, &mut job, &gv)?;
        self.check_finite(op, &mut job, &bb, channels)?;
        let mean_b = job.scratch((rows as u64) * 4)?;
        let rstd_b = job.scratch((rows as u64) * 4)?;
        job.dispatch(
            &CLN_BWD_POS,
            &[
                u(op, rows)?,
                u(op, channels)?,
                eps.to_bits(),
                width,
                u(op, spatial)?,
            ],
            &[&xb, &wb, &dy, &gxb, &mean_b, &rstd_b],
            pos_grid,
        )?;
        let p_dw = job.scratch((part_elems as u64) * 4)?;
        let p_db = job.scratch((part_elems as u64) * 4)?;
        job.dispatch(
            &CLN_BWD_CHAN_PARTIAL,
            &[
                u(op, batch)?,
                u(op, channels)?,
                u(op, spatial)?,
                u(op, chunks)?,
            ],
            &[&xb, &dy, &mean_b, &rstd_b, &p_dw, &p_db],
            pgrid,
        )?;
        job.dispatch(
            &CHAN_PAIR_FINISH,
            &[u(op, channels)?, u(op, chunks)?],
            &[&p_dw, &p_db, &gwb, &gbb],
            ch_grid,
        )?;
        job.commit()?;
        Ok(AffineGrad {
            input: gx,
            weight: gw,
            bias: gb,
        })
    }
}
