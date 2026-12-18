//! General scaled dot-product attention (`attention_forward`,
//! `attention_forward_saving`, `attention_backward`).

use ojas_core::backend_contract::attention_scale;
use ojas_core::shapes::{
    attention_backward_dims, attention_forward_dims, attention_forward_saving_dims, AttentionDims,
};
use ojas_core::{AttentionGrad, AttentionOpts, OjasError, Tensor};
use ojas_kernels::{WgslModule, ATTENTION_MAX_HEAD_DIM};

use super::{bind, fp8_words, k, product, u, Kernel, Op, WgpuBackend, ATTN_B, ATTN_F, ATTN_FS};
use crate::context::{Slot::R, Slot::W};

const GEN_ATTN_FWD: Kernel = k(
    WgslModule::GeneralAttention,
    "gen_attn_fwd",
    &[R(2), R(3), R(4), R(6), R(8), W(9), W(10)],
);
const GEN_ATTN_BWD_DELTA: Kernel = k(
    WgslModule::GeneralAttention,
    "gen_attn_bwd_delta",
    &[R(2), R(3), R(4), R(8), W(9)],
);
const GEN_ATTN_BWD_DQ: Kernel = k(
    WgslModule::GeneralAttention,
    "gen_attn_bwd_dq",
    &[R(2), R(3), R(4), R(5), R(6), R(7), W(9)],
);
const GEN_ATTN_BWD_DV: Kernel = k(
    WgslModule::GeneralAttention,
    "gen_attn_bwd_dv",
    &[R(2), R(3), R(5), R(6), R(7), W(9)],
);
const GEN_ATTN_BWD_DK: Kernel = k(
    WgslModule::GeneralAttention,
    "gen_attn_bwd_dk",
    &[R(2), R(3), R(4), R(5), R(6), R(7), W(9)],
);
const GEN_ATTN_BWD_DBIAS: Kernel = k(
    WgslModule::GeneralAttention,
    "gen_attn_bwd_dbias",
    &[R(2), R(3), R(4), R(5), R(6), R(7), W(9)],
);

fn attn_words(
    op: Op,
    d: &AttentionDims,
    scale: f32,
    has_key_lens: bool,
    write_lse: bool,
    num_segs: usize,
    mask_first: u32,
) -> Result<[u32; 14], OjasError> {
    if d.head_dim > ATTENTION_MAX_HEAD_DIM as usize {
        return Err(OjasError::UnsupportedHeadDim {
            head_dim: d.head_dim.min(u32::MAX as usize) as u32,
            limit: ATTENTION_MAX_HEAD_DIM,
        });
    }
    let mut flags = 0u32;
    if d.causal {
        flags |= 1;
    }
    if d.bias.is_some() {
        flags |= 2;
    }
    if has_key_lens {
        flags |= 4;
    }
    let wr = if let Some(w) = d.window {
        flags |= 8;
        u(op, w)?
    } else if let Some(r) = d.radius {
        flags |= 16;
        u(op, r)?
    } else {
        0
    };
    if write_lse {
        flags |= 32;
    }
    if d.cu_seqlens {
        flags |= 64;
    }
    if d.allow_neg_inf_bias {
        flags |= 128;
    }
    if let Some(m) = d.mask {
        flags |= 256;
        if m.batch == 1 {
            flags |= 512;
        }
        if m.heads == 1 {
            flags |= 1024;
        }
        if m.queries == 1 {
            flags |= 2048;
        }
        flags |= (mask_first & 3) << 12;
    }
    let (bb, bh, bq) = match d.bias {
        Some(b) => (u(op, b.batch)?, u(op, b.heads)?, u(op, b.queries)?),
        None => (1, 1, 1),
    };
    let bht = product(op, &[d.batch, d.heads, d.q_len])?;
    Ok([
        u(op, d.batch)?,
        u(op, d.heads)?,
        u(op, d.kv_heads)?,
        u(op, d.q_len)?,
        u(op, d.kv_len)?,
        u(op, d.head_dim)?,
        scale.to_bits(),
        flags,
        wr,
        bb,
        bh,
        bq,
        u(op, bht)?,
        u(op, num_segs)?,
    ])
}

fn attn_is_masked(d: &AttentionDims, has_key_lens: bool) -> bool {
    d.causal
        || d.window.is_some()
        || d.radius.is_some()
        || has_key_lens
        || d.allow_neg_inf_bias
        || d.mask.is_some()
}

impl WgpuBackend {
    #[allow(clippy::too_many_arguments)]
    fn general_attention_fwd(
        &self,
        op: Op,
        d: AttentionDims,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
        save_lse: bool,
    ) -> Result<(Tensor, Option<Tensor>), OjasError> {
        let qv = self.placed(op, q)?;
        let kv = self.placed(op, k)?;
        let vv = self.placed(op, v)?;
        let bias_v = opts.bias.map(|b| self.placed(op, b)).transpose()?;
        let kl_v = opts.key_lens.map(|l| self.placed(op, l)).transpose()?;
        let mask_v = opts.mask.map(|m| self.placed(op, m)).transpose()?;
        let num_segs = opts.cu_seqlens.map_or(0, |cu| cu.len() - 1);
        let dim_u32 = u(op, d.head_dim)?;
        let scale = attention_scale(dim_u32, opts.scale)?;
        let mask_first = mask_v
            .as_ref()
            .map_or(0u32, |mv| (mv.t.byte_offset() % 4) as u32);
        let words = attn_words(
            op,
            &d,
            scale,
            kl_v.is_some(),
            save_lse,
            num_segs,
            mask_first,
        )?;
        let bht = product(op, &[d.batch, d.heads, d.q_len])?;
        let grid = self.groups(bht)?;
        let (out, out_b) = self.out(op, qv.shape())?;
        let saved = if save_lse {
            Some(self.out(op, &[d.batch, d.heads, d.q_len])?)
        } else {
            None
        };
        let mut job = self.job(op);
        let qb = self.operand(op, &mut job, &qv)?;
        let kb = self.operand(op, &mut job, &kv)?;
        let vb = self.operand(op, &mut job, &vv)?;
        let dummy_r = job.scratch(4)?;
        let bb = match &bias_v {
            Some(bv) => Some(bind(op, &mut job, bv)?),
            None => None,
        };
        let klb = match &kl_v {
            Some(lv) => Some(bind(op, &mut job, lv)?),
            None => None,
        };
        let mb = match &mask_v {
            Some(mv) => Some(fp8_words(&mut job, mv)?),
            None => None,
        };
        let cub = match opts.cu_seqlens {
            Some(cu) => Some(job.upload_u32(cu)?),
            None => None,
        };
        let u0_packed = if let Some((ref m_view, first)) = mb {
            let mv = mask_v.as_ref().expect("mask");
            let mask_words = (first as usize + mv.elems).div_ceil(4);
            let kl_words = if kl_v.is_some() { d.batch } else { 0 };
            let packed = job.scratch(((kl_words + mask_words) as u64) * 4)?;
            if let Some(ref l_view) = klb {
                job.copy_to(l_view, 0, &packed, 0, (d.batch as u64) * 4);
            }
            job.copy_to(
                m_view,
                0,
                &packed,
                (kl_words as u64) * 4,
                (mask_words as u64) * 4,
            );
            Some(packed)
        } else {
            None
        };
        if attn_is_masked(&d, kl_v.is_some()) {
            self.check_finite_f32(op, &mut job, &qv, &qb)?;
            self.check_finite_f32(op, &mut job, &kv, &kb)?;
            self.check_finite_f32(op, &mut job, &vv, &vb)?;
            if let (Some(bv), Some(bb)) = (&bias_v, &bb) {
                if d.allow_neg_inf_bias {
                    self.check_bias_neg_inf_f32(op, &mut job, bv, bb)?;
                } else {
                    self.check_finite_f32(op, &mut job, bv, bb)?;
                }
            }
        }
        let b_ref: &dyn crate::context::Binding = match &bb {
            Some(b) => b,
            None => &dummy_r,
        };
        let u0_ref: &dyn crate::context::Binding = match (&cub, &u0_packed, &klb) {
            (Some(c), _, _) => c,
            (None, Some(p), _) => p,
            (None, None, Some(l)) => l,
            (None, None, None) => &dummy_r,
        };
        let dummy_lse = if saved.is_none() {
            Some(job.scratch(4)?)
        } else {
            None
        };
        let lse_ref: &dyn crate::context::Binding = match (&saved, &dummy_lse) {
            (Some((_, lb)), _) => lb,
            (None, Some(dl)) => dl,
            _ => unreachable!(),
        };
        job.dispatch(
            &GEN_ATTN_FWD,
            &words,
            &[&qb, &kb, &vb, b_ref, u0_ref, &out_b, lse_ref],
            grid,
        )?;
        job.commit()?;
        Ok((out, saved.map(|(t, _)| t)))
    }

    pub(super) fn attention_forward_impl(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let d = attention_forward_dims(q, k, v, &opts)?;
        let (out, _) = self.general_attention_fwd(ATTN_F, d, q, k, v, opts, false)?;
        Ok(out)
    }

    pub(super) fn attention_forward_saving_impl(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let d = attention_forward_saving_dims(q, k, v, &opts)?;
        let (out, lse) = self.general_attention_fwd(ATTN_FS, d, q, k, v, opts, true)?;
        Ok((out, lse.expect("saved lse")))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_backward_impl(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        opts: AttentionOpts<'_>,
        bias_grad: bool,
    ) -> Result<AttentionGrad, OjasError> {
        let op = ATTN_B;
        let d = attention_backward_dims(q, k, v, output, lse, grad_output, &opts, bias_grad)?;
        let qv = self.placed(op, q)?;
        let kv = self.placed(op, k)?;
        let vv = self.placed(op, v)?;
        let ov = self.placed(op, output)?;
        let lsev = self.placed(op, lse)?;
        let dov = self.placed(op, grad_output)?;
        let bias_v = opts.bias.map(|b| self.placed(op, b)).transpose()?;
        let kl_v = opts.key_lens.map(|l| self.placed(op, l)).transpose()?;
        let mask_v = opts.mask.map(|m| self.placed(op, m)).transpose()?;
        let num_segs = opts.cu_seqlens.map_or(0, |cu| cu.len() - 1);
        let dim_u32 = u(op, d.head_dim)?;
        let scale = attention_scale(dim_u32, opts.scale)?;
        let mask_first = mask_v
            .as_ref()
            .map_or(0u32, |mv| (mv.t.byte_offset() % 4) as u32);
        let words = attn_words(op, &d, scale, kl_v.is_some(), false, num_segs, mask_first)?;

        let bht = product(op, &[d.batch, d.heads, d.q_len])?;
        let bhkvt = product(op, &[d.batch, d.kv_heads, d.kv_len])?;
        let mask_words = mask_v
            .as_ref()
            .map_or(0usize, |mv| (mask_first as usize + mv.elems).div_ceil(4));
        let stats_elems = bht
            .checked_mul(2)
            .and_then(|x| x.checked_add(d.batch))
            .and_then(|x| x.checked_add(mask_words))
            .ok_or_else(|| super::overflow(op, "attention stats overflow"))?;
        self.fits(op, stats_elems)?;

        let q_grid = self.groups(bht)?;
        let kv_grid = self.groups(bhkvt)?;
        let (gq, gqb) = self.out(op, qv.shape())?;
        let (gk, gkb) = self.out(op, kv.shape())?;
        let (gv, gvb) = self.out(op, vv.shape())?;
        let gbias = if bias_grad {
            let bv = bias_v.as_ref().expect("bias_grad requires bias");
            Some(self.out(op, bv.shape())?)
        } else {
            None
        };

        let mut job = self.job(op);
        let qb = self.operand(op, &mut job, &qv)?;
        let kb = self.operand(op, &mut job, &kv)?;
        let vb = self.operand(op, &mut job, &vv)?;
        let ob = bind(op, &mut job, &ov)?;
        let lseb = bind(op, &mut job, &lsev)?;
        let dob = self.operand(op, &mut job, &dov)?;
        let dummy_r = job.scratch(4)?;
        let bb = match &bias_v {
            Some(bv) => Some(bind(op, &mut job, bv)?),
            None => None,
        };
        let klb = match &kl_v {
            Some(lv) => Some(bind(op, &mut job, lv)?),
            None => None,
        };
        let mb = match &mask_v {
            Some(mv) => Some(fp8_words(&mut job, mv)?),
            None => None,
        };
        let cub = match opts.cu_seqlens {
            Some(cu) => Some(job.upload_u32(cu)?),
            None => None,
        };
        if attn_is_masked(&d, kl_v.is_some()) {
            self.check_finite_f32(op, &mut job, &qv, &qb)?;
            self.check_finite_f32(op, &mut job, &kv, &kb)?;
            self.check_finite_f32(op, &mut job, &vv, &vb)?;
            self.check_finite_f32(op, &mut job, &ov, &ob)?;
            self.check_finite_f32(op, &mut job, &lsev, &lseb)?;
            self.check_finite_f32(op, &mut job, &dov, &dob)?;
            if let (Some(bv), Some(bb)) = (&bias_v, &bb) {
                if d.allow_neg_inf_bias {
                    self.check_bias_neg_inf_f32(op, &mut job, bv, bb)?;
                } else {
                    self.check_finite_f32(op, &mut job, bv, bb)?;
                }
            }
        }
        let b_ref: &dyn crate::context::Binding = match &bb {
            Some(b) => b,
            None => &dummy_r,
        };
        let u0_ref: &dyn crate::context::Binding = match (&cub, &klb) {
            (Some(c), _) => c,
            (None, Some(l)) => l,
            (None, None) => &dummy_r,
        };
        // Backward dQ/dV/dK reuse binding 6 (x4) for `cu_seqlens` when packed so
        // every kernel stays at or below the 8-storage-buffer WebGPU limit (7 data
        // slots plus the binding 1 fault buffer). `attention_layout` in
        // `ojas-core/src/shapes.rs` forbids combining `cu_seqlens` with `bias`,
        // `key_lens`, or `radius`, so `x4` is never used as a bias buffer when
        // `d.cu_seqlens` is true.
        let x4_ref: &dyn crate::context::Binding = if d.cu_seqlens {
            cub.as_ref().expect("cu_seqlens")
        } else {
            b_ref
        };

        let stats = job.scratch((stats_elems as u64) * 4)?;
        if let Some((ref m_view, _)) = mb {
            let mask_offset = ((2 * bht + d.batch) as u64) * 4;
            job.copy_to(m_view, 0, &stats, mask_offset, (mask_words as u64) * 4);
        }
        job.dispatch(
            &GEN_ATTN_BWD_DELTA,
            &words,
            &[&ob, &dob, &lseb, u0_ref, &stats],
            q_grid,
        )?;
        job.dispatch(
            &GEN_ATTN_BWD_DQ,
            &words,
            &[&qb, &kb, &vb, &dob, x4_ref, &stats, &gqb],
            q_grid,
        )?;
        job.dispatch(
            &GEN_ATTN_BWD_DV,
            &words,
            &[&qb, &kb, &dob, x4_ref, &stats, &gvb],
            kv_grid,
        )?;
        job.dispatch(
            &GEN_ATTN_BWD_DK,
            &words,
            &[&qb, &kb, &vb, &dob, x4_ref, &stats, &gkb],
            kv_grid,
        )?;
        let bias_out = if let Some((gb_t, gb_b)) = gbias {
            let b_elems = bias_v.as_ref().expect("bias").elems;
            let b_grid = self.groups(b_elems)?;
            job.dispatch(
                &GEN_ATTN_BWD_DBIAS,
                &words,
                &[&qb, &kb, &vb, &dob, b_ref, &stats, &gb_b],
                b_grid,
            )?;
            Some(gb_t)
        } else {
            None
        };
        job.commit()?;
        Ok(AttentionGrad {
            q: gq,
            k: gk,
            v: gv,
            bias: bias_out,
        })
    }
}
