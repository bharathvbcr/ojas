//! SAM-policy core ops: activations, scale, fill, broadcast binary, linear+bias,
//! concat/slice, axis reductions, seq_mean, LayerNorm, Softmax, L2-normalize.

use std::sync::Arc;

use ojas_core::backend_contract::refuse_bf16_pointwise;
use ojas_core::shapes::{
    broadcast_add_backward_dims, broadcast_add_forward_dims, broadcast_mul_backward_dims,
    broadcast_mul_forward_dims, concat_dims, fill_dims, gelu_erf_backward_dims,
    gelu_erf_forward_dims, gelu_tanh_backward_dims, gelu_tanh_forward_dims,
    l2_normalize_backward_dims, l2_normalize_forward_dims, layer_norm_backward_dims,
    layer_norm_forward_dims, linear_bias_backward_dims, linear_bias_forward_dims,
    reduce_mean_backward_dims, reduce_mean_dims, reduce_sum_backward_dims, reduce_sum_dims,
    relu_backward_dims, relu_forward_dims, scale_forward_dims, seq_mean_backward_dims,
    seq_mean_forward_dims, slice_backward_dims, slice_dims, softmax_backward_dims,
    softmax_forward_dims, tanh_backward_dims, tanh_forward_dims, BroadcastDims, RmsDims,
};
use ojas_core::{f32_to_bf16, AffineGrad, DType, OjasError, Tensor};
use ojas_kernels::WgslModule;

use super::{
    bf16_words, bind, k, overflow, product, rms_width, u, Job, Kernel, Mm, Op, WgpuBackend,
    BCAST_ADD_B, BCAST_ADD_F, BCAST_MUL_B, BCAST_MUL_F, COL_FINISH, CONCAT_OP, FILL_OP, GELU_ERF_B,
    GELU_ERF_F, GELU_TANH_B, GELU_TANH_F, L2_NORM_B, L2_NORM_F, LAYER_NORM_BWD_ROWS_BF16,
    LAYER_NORM_FWD_BF16, LINEAR_BIAS_B, LINEAR_BIAS_F, LN_B, LN_COL_PARTIAL_BF16, LN_F,
    REDUCE_MEAN, REDUCE_MEAN_B, REDUCE_SUM, REDUCE_SUM_B, RELU_B, RELU_F, SCALE_F, SCALE_K,
    SEQ_MEAN_B, SEQ_MEAN_F, SLICE_B, SLICE_OP, SOFTMAX_B, SOFTMAX_F, TANH_B, TANH_F,
};
use crate::context::{Binding, Slot::R, Slot::W};

const RELU_FWD: Kernel = k(WgslModule::Pointwise, "relu_fwd", &[R(2), W(6)]);
const RELU_BWD: Kernel = k(WgslModule::Pointwise, "relu_bwd", &[R(2), R(3), W(6)]);
const TANH_FWD: Kernel = k(WgslModule::Pointwise, "tanh_fwd", &[R(2), W(6)]);
const TANH_BWD: Kernel = k(WgslModule::Pointwise, "tanh_bwd", &[R(2), R(3), W(6)]);
const GELU_ERF_FWD: Kernel = k(WgslModule::Pointwise, "gelu_erf_fwd", &[R(2), W(6)]);
const GELU_ERF_BWD: Kernel = k(WgslModule::Pointwise, "gelu_erf_bwd", &[R(2), R(3), W(6)]);
const GELU_TANH_FWD: Kernel = k(WgslModule::Pointwise, "gelu_tanh_fwd", &[R(2), W(6)]);
const GELU_TANH_BWD: Kernel = k(WgslModule::Pointwise, "gelu_tanh_bwd", &[R(2), R(3), W(6)]);
const BIAS_ADD_ROWS: Kernel = k(WgslModule::Pointwise, "bias_add_rows", &[R(2), R(3), W(6)]);
const BCAST_BINARY: Kernel = k(
    WgslModule::Pointwise,
    "bcast_binary",
    &[R(2), R(3), R(8), W(6)],
);

const CONCAT_PART: Kernel = k(WgslModule::Layout, "concat_part", &[R(2), W(4)]);
const SLICE_FWD: Kernel = k(WgslModule::Layout, "slice_fwd", &[R(2), W(4)]);
const SLICE_BWD: Kernel = k(WgslModule::Layout, "slice_bwd", &[R(2), W(4)]);
const FILL_WORDS: Kernel = k(WgslModule::Layout, "fill_words", &[W(4)]);

const REDUCE_AXIS_PARTIAL: Kernel = k(WgslModule::Reduce, "reduce_axis_partial", &[R(2), W(5)]);
const REDUCE_AXIS_FINISH: Kernel = k(WgslModule::Reduce, "reduce_axis_finish", &[R(2), W(5)]);
const REDUCE_AXIS_BWD: Kernel = k(WgslModule::Reduce, "reduce_axis_bwd", &[R(2), W(5)]);
const BCAST_REDUCE_PARTIAL: Kernel = k(
    WgslModule::Reduce,
    "bcast_reduce_partial",
    &[R(2), R(3), R(7), W(5)],
);
const SEQ_MEAN_FWD: Kernel = k(WgslModule::Reduce, "seq_mean_fwd", &[R(2), R(7), W(5)]);
const SEQ_MEAN_BWD: Kernel = k(WgslModule::Reduce, "seq_mean_bwd", &[R(2), R(7), W(5)]);
const LN_COL_PARTIAL: Kernel = k(
    WgslModule::Reduce,
    "ln_col_partial",
    &[R(2), R(3), R(4), W(5), W(8)],
);

const LAYER_NORM_FWD: Kernel = k(
    WgslModule::Norm,
    "layer_norm_fwd",
    &[R(2), R(3), R(4), W(5)],
);
const LAYER_NORM_BWD_ROWS: Kernel = k(
    WgslModule::Norm,
    "layer_norm_bwd_rows",
    &[R(2), R(3), R(4), W(5), W(6)],
);
const SOFTMAX_FWD: Kernel = k(WgslModule::Norm, "softmax_fwd", &[R(2), W(5)]);
const SOFTMAX_BWD: Kernel = k(WgslModule::Norm, "softmax_bwd", &[R(2), R(3), W(5)]);
const L2_NORM_FWD: Kernel = k(WgslModule::Norm, "l2_norm_fwd", &[R(2), W(5)]);
const L2_NORM_BWD: Kernel = k(WgslModule::Norm, "l2_norm_bwd", &[R(2), R(3), W(5)]);

impl WgpuBackend {
    pub(super) fn unary_elem(
        &self,
        op: Op,
        kernel: &Kernel,
        input: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let xv = self.placed(op, input)?;
        let grid = self.lanes(xv.elems)?;
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        job.dispatch(kernel, &[u(op, xv.elems)?], &[&xb, &yb], grid)?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn binary_elem(
        &self,
        op: Op,
        kernel: &Kernel,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let av = self.placed(op, a)?;
        let bv = self.placed(op, b)?;
        let grid = self.lanes(av.elems)?;
        let (y, yb) = self.out(op, av.shape())?;
        let mut job = self.job(op);
        let ab = bind(op, &mut job, &av)?;
        let bb = bind(op, &mut job, &bv)?;
        job.dispatch(kernel, &[u(op, av.elems)?], &[&ab, &bb, &yb], grid)?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn relu_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        relu_forward_dims(input)?;
        refuse_bf16_pointwise(RELU_F.name(), &[input])?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            self.unary_elem(RELU_F, &RELU_FWD, input)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(RELU_F.name(), input)?;
            self.strided_unary_impl(RELU_F, &dims, input, super::math_ops::UNARY_RELU, 0)
        }
    }

    pub(super) fn relu_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        relu_backward_dims(input, grad_output)?;
        refuse_bf16_pointwise(RELU_B.name(), &[input, grad_output])?;
        self.binary_elem(RELU_B, &RELU_BWD, input, grad_output)
    }

    pub(super) fn tanh_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        tanh_forward_dims(input)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            self.unary_elem(TANH_F, &TANH_FWD, input)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(TANH_F.name(), input)?;
            self.strided_unary_impl(TANH_F, &dims, input, super::math_ops::UNARY_TANH, 0)
        }
    }

    pub(super) fn tanh_backward_impl(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        tanh_backward_dims(output, grad_output)?;
        self.binary_elem(TANH_B, &TANH_BWD, output, grad_output)
    }

    pub(super) fn gelu_erf_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        gelu_erf_forward_dims(input)?;
        refuse_bf16_pointwise(GELU_ERF_F.name(), &[input])?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            self.unary_elem(GELU_ERF_F, &GELU_ERF_FWD, input)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(GELU_ERF_F.name(), input)?;
            self.strided_unary_impl(GELU_ERF_F, &dims, input, super::math_ops::UNARY_GELU_ERF, 0)
        }
    }

    pub(super) fn gelu_erf_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        gelu_erf_backward_dims(input, grad_output)?;
        refuse_bf16_pointwise(GELU_ERF_B.name(), &[input, grad_output])?;
        self.binary_elem(GELU_ERF_B, &GELU_ERF_BWD, input, grad_output)
    }

    pub(super) fn gelu_tanh_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        gelu_tanh_forward_dims(input)?;
        refuse_bf16_pointwise(GELU_TANH_F.name(), &[input])?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            self.unary_elem(GELU_TANH_F, &GELU_TANH_FWD, input)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(GELU_TANH_F.name(), input)?;
            self.strided_unary_impl(
                GELU_TANH_F,
                &dims,
                input,
                super::math_ops::UNARY_GELU_TANH,
                0,
            )
        }
    }

    pub(super) fn gelu_tanh_backward_impl(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        gelu_tanh_backward_dims(input, grad_output)?;
        refuse_bf16_pointwise(GELU_TANH_B.name(), &[input, grad_output])?;
        self.binary_elem(GELU_TANH_B, &GELU_TANH_BWD, input, grad_output)
    }

    pub(super) fn scale_forward_impl(
        &self,
        input: &Tensor,
        scale: f32,
    ) -> Result<Tensor, OjasError> {
        let op = SCALE_F;
        scale_forward_dims(input, scale)?;
        if input.dtype() == DType::F32 && input.is_contiguous()? {
            let xv = self.placed(op, input)?;
            let grid = self.lanes(xv.elems)?;
            let (y, yb) = self.out(op, xv.shape())?;
            let mut job = self.job(op);
            let xb = bind(op, &mut job, &xv)?;
            job.dispatch(
                &SCALE_K,
                &[u(op, xv.elems)?, scale.to_bits()],
                &[&xb, &yb],
                grid,
            )?;
            job.commit()?;
            Ok(y)
        } else {
            let dims = ojas_core::shapes::strided_unary_dims(op.name(), input)?;
            self.strided_unary_impl(
                op,
                &dims,
                input,
                super::math_ops::UNARY_SCALE,
                scale.to_bits(),
            )
        }
    }

    pub(super) fn fill_impl(
        &self,
        dims: &[usize],
        dtype: DType,
        value: f32,
    ) -> Result<Tensor, OjasError> {
        let op = FILL_OP;
        let elems = fill_dims(dims, dtype, value)?;
        let (words, word, last_word, bound) = match dtype {
            DType::F32 => {
                let w = value.to_bits();
                (elems, w, w, None)
            }
            DType::U32 => {
                let v = value as u32;
                (elems, v, v, v.checked_add(1))
            }
            DType::Bf16 => {
                let half = f32_to_bf16(value) as u32;
                let both = half | (half << 16);
                let last = if elems % 2 == 1 { half } else { both };
                (elems.div_ceil(2), both, last, None)
            }
            DType::F16 => {
                let half = ojas_core::f32_to_f16(value) as u32;
                let both = half | (half << 16);
                let last = if elems % 2 == 1 { half } else { both };
                (elems.div_ceil(2), both, last, None)
            }
            DType::I32 => {
                let w = (value as i32) as u32;
                (elems, w, w, None)
            }
            other => {
                return Err(OjasError::Dtype {
                    op: op.name(),
                    expected: DType::F32,
                    got: other,
                })
            }
        };
        let bytes = (words as u64)
            .checked_mul(4)
            .ok_or_else(|| overflow(op, "byte length overflows"))?;
        self.ctx.check_bytes(bytes, &self.budget)?;
        let grid = self.lanes(words)?;
        let charge = self.ctx.reserve(&self.budget, bytes)?;
        let mut wb = self
            .ctx
            .tensor_buffer(bytes)
            .map_err(|e| self.refused(e, bytes))?;
        if let Some(b) = bound {
            wb = wb.bounded(b);
        }
        let raw = wb.raw()?.clone();
        let out = Tensor::from_device_reserved(Arc::new(wb), dims, dtype, charge)?;
        let mut job = self.job(op);
        job.dispatch(
            &FILL_WORDS,
            &[u(op, words)?, word, last_word],
            &[&raw],
            grid,
        )?;
        job.commit()?;
        Ok(out)
    }

    fn broadcast_fwd(
        &self,
        op: Op,
        d: BroadcastDims,
        a: &Tensor,
        b: &Tensor,
        mode: u32,
    ) -> Result<Tensor, OjasError> {
        let av = self.placed(op, a)?;
        let bv = self.placed(op, b)?;
        let n = product(op, &d.out_shape)?;
        let rank = d.out_shape.len();
        let grid = self.lanes(n)?;
        let mut meta = Vec::with_capacity(3 * rank.max(1));
        for &e in &d.out_shape {
            meta.push(u(op, e)?);
        }
        for &s in &d.a_strides {
            meta.push(u(op, s)?);
        }
        for &s in &d.b_strides {
            meta.push(u(op, s)?);
        }
        if meta.is_empty() {
            meta.push(0);
        }
        let (y, yb) = self.out(op, &d.out_shape)?;
        let mut job = self.job(op);
        let ab = bind(op, &mut job, &av)?;
        let bb = bind(op, &mut job, &bv)?;
        let mb = job.upload_u32(&meta)?;
        job.dispatch(
            &BCAST_BINARY,
            &[u(op, n)?, u(op, rank)?, mode],
            &[&ab, &bb, &mb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    #[allow(clippy::too_many_arguments)]
    fn bcast_reduce_grad(
        &self,
        op: Op,
        job: &mut Job<'_>,
        out_shape: &[usize],
        target_shape: &[usize],
        target_strides: &[usize],
        other_strides: &[usize],
        dy: &dyn Binding,
        other: &dyn Binding,
        dst: &dyn Binding,
        mul_other: bool,
    ) -> Result<(), OjasError> {
        let rank = out_shape.len();
        let total_out = product(op, out_shape)?;
        let target_elems = product(op, target_shape)?;
        let red_count = total_out / target_elems;
        if red_count == 1 && !mul_other {
            // Identity copy via scale(1.0)
            let grid = self.lanes(target_elems)?;
            return job.dispatch(
                &SCALE_K,
                &[u(op, target_elems)?, 1.0f32.to_bits()],
                &[dy, dst],
                grid,
            );
        }
        // Build reduced-axis and kept-axis descriptors.
        let mut out_strides = vec![1usize; rank];
        for r in (0..rank.saturating_sub(1)).rev() {
            out_strides[r] = out_strides[r + 1] * out_shape[r + 1];
        }
        let mut kept_dims = Vec::new();
        let mut kept_out_st = Vec::new();
        let mut kept_other_st = Vec::new();
        let mut red_dims = Vec::new();
        let mut red_out_st = Vec::new();
        let mut red_other_st = Vec::new();
        for r in 0..rank {
            if target_strides[r] == 0 && out_shape[r] > 1 {
                red_dims.push(u(op, out_shape[r])?);
                red_out_st.push(u(op, out_strides[r])?);
                red_other_st.push(u(op, other_strides[r])?);
            } else if out_shape[r] > 1 {
                kept_dims.push(u(op, out_shape[r])?);
                kept_out_st.push(u(op, out_strides[r])?);
                kept_other_st.push(u(op, other_strides[r])?);
            }
        }
        let rk = kept_dims.len();
        let rr = red_dims.len();
        let mut meta = Vec::with_capacity(3 * (rk + rr) + 1);
        meta.extend_from_slice(&kept_dims);
        meta.extend_from_slice(&kept_out_st);
        meta.extend_from_slice(&kept_other_st);
        meta.extend_from_slice(&red_dims);
        meta.extend_from_slice(&red_out_st);
        meta.extend_from_slice(&red_other_st);
        if meta.is_empty() {
            meta.push(0);
        }
        let mb = job.upload_u32(&meta)?;
        let chunks = red_count.div_ceil(4096).max(1);
        let partial_elems = product(op, &[target_elems, chunks])?;
        if chunks == 1 {
            let p_grid = self.groups(target_elems)?;
            return job.dispatch(
                &BCAST_REDUCE_PARTIAL,
                &[
                    u(op, target_elems)?,
                    u(op, red_count)?,
                    1,
                    u(op, rk)?,
                    u(op, rr)?,
                    u32::from(mul_other),
                ],
                &[dy, other, &mb, dst],
                p_grid,
            );
        }
        let partial = job.scratch((partial_elems as u64) * 4)?;
        let p_grid = self.groups(partial_elems)?;
        job.dispatch(
            &BCAST_REDUCE_PARTIAL,
            &[
                u(op, target_elems)?,
                u(op, red_count)?,
                u(op, chunks)?,
                u(op, rk)?,
                u(op, rr)?,
                u32::from(mul_other),
            ],
            &[dy, other, &mb, &partial],
            p_grid,
        )?;
        let f_grid = self.groups(target_elems)?;
        job.dispatch(
            &REDUCE_AXIS_FINISH,
            &[u(op, target_elems)?, u(op, chunks)?, 0],
            &[&partial, dst],
            f_grid,
        )
    }

    pub(super) fn broadcast_add_forward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let d = broadcast_add_forward_dims(a, b)?;
        self.broadcast_fwd(BCAST_ADD_F, d, a, b, 0)
    }

    pub(super) fn broadcast_add_backward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = BCAST_ADD_B;
        self.require_exact(op.name())?;
        let d = broadcast_add_backward_dims(a, b, grad_output)?;
        let av = self.placed(op, a)?;
        let bv = self.placed(op, b)?;
        let gv = self.placed(op, grad_output)?;
        let (ga, gab) = self.out(op, av.shape())?;
        let (gb, gbb) = self.out(op, bv.shape())?;
        let mut job = self.job(op);
        let dy = bind(op, &mut job, &gv)?;
        // The operands' values are not read, but a non-finite one is refused
        // as the CPU's operand scan refuses it.
        let ab = bind(op, &mut job, &av)?;
        self.check_finite(op, &mut job, &ab, av.elems)?;
        let bb = bind(op, &mut job, &bv)?;
        self.check_finite(op, &mut job, &bb, bv.elems)?;
        self.bcast_reduce_grad(
            op,
            &mut job,
            &d.out_shape,
            av.shape(),
            &d.a_strides,
            &d.b_strides,
            &dy,
            &dy,
            &gab,
            false,
        )?;
        self.bcast_reduce_grad(
            op,
            &mut job,
            &d.out_shape,
            bv.shape(),
            &d.b_strides,
            &d.a_strides,
            &dy,
            &dy,
            &gbb,
            false,
        )?;
        job.commit()?;
        Ok((ga, gb))
    }

    pub(super) fn broadcast_mul_forward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let d = broadcast_mul_forward_dims(a, b)?;
        self.broadcast_fwd(BCAST_MUL_F, d, a, b, 1)
    }

    pub(super) fn broadcast_mul_backward_impl(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let op = BCAST_MUL_B;
        self.require_exact(op.name())?;
        let d = broadcast_mul_backward_dims(a, b, grad_output)?;
        let av = self.placed(op, a)?;
        let bv = self.placed(op, b)?;
        let gv = self.placed(op, grad_output)?;
        let (ga, gab) = self.out(op, av.shape())?;
        let (gb, gbb) = self.out(op, bv.shape())?;
        let mut job = self.job(op);
        let ab = bind(op, &mut job, &av)?;
        let bb = bind(op, &mut job, &bv)?;
        let dy = bind(op, &mut job, &gv)?;
        self.bcast_reduce_grad(
            op,
            &mut job,
            &d.out_shape,
            av.shape(),
            &d.a_strides,
            &d.b_strides,
            &dy,
            &bb,
            &gab,
            true,
        )?;
        self.bcast_reduce_grad(
            op,
            &mut job,
            &d.out_shape,
            bv.shape(),
            &d.b_strides,
            &d.a_strides,
            &dy,
            &ab,
            &gbb,
            true,
        )?;
        job.commit()?;
        Ok((ga, gb))
    }

    pub(super) fn linear_bias_forward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = LINEAR_BIAS_F;
        let d = linear_bias_forward_dims(input, weight, bias)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let (m, n, kk) = (d.rows, d.out_features, d.in_features);
        let mut out_shape = input.shape().to_vec();
        *out_shape.last_mut().expect("rank >= 2") = n;
        let out_elems = product(op, &out_shape)?;
        let grid = self.lanes(out_elems)?;
        let (y, yb) = self.out(op, &out_shape)?;
        let mut job = self.job(op);
        let xb = self.operand(op, &mut job, &xv)?;
        let wb = self.operand(op, &mut job, &wv)?;
        let bb = self.operand(op, &mut job, &bv)?;
        let mm = job.scratch((out_elems as u64) * 4)?;
        self.gemm(
            op,
            &mut job,
            Mm::Nt,
            &xb,
            &wb,
            &mm,
            (m, n, kk),
            [kk, 1, 1, kk],
        )?;
        job.dispatch(
            &BIAS_ADD_ROWS,
            &[u(op, out_elems)?, u(op, n)?],
            &[&mm, &bb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn linear_bias_backward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<AffineGrad, OjasError> {
        let op = LINEAR_BIAS_B;
        let d = linear_bias_backward_dims(input, weight, bias, grad_output)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let gv = self.placed(op, grad_output)?;
        let (m, n, kk) = (d.rows, d.out_features, d.in_features);
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let (gb, gbb) = self.out(op, bv.shape())?;
        let mut job = self.job(op);
        let xb = self.operand(op, &mut job, &xv)?;
        let wb = self.operand(op, &mut job, &wv)?;
        let bb = self.operand(op, &mut job, &bv)?;
        let dy = self.operand(op, &mut job, &gv)?;
        self.check_finite(op, &mut job, &bb, n)?;
        self.gemm(
            op,
            &mut job,
            Mm::Nn,
            &dy,
            &wb,
            &gxb,
            (m, kk, n),
            [n, 1, kk, 1],
        )?;
        self.gemm(
            op,
            &mut job,
            Mm::Tn,
            &dy,
            &xb,
            &gwb,
            (n, kk, m),
            [1, n, kk, 1],
        )?;
        self.col_sum(op, &mut job, &dy, None, m, n, &gbb)?;
        job.commit()?;
        Ok(AffineGrad {
            input: gx,
            weight: gw,
            bias: gb,
        })
    }

    pub(super) fn concat_impl(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        let op = CONCAT_OP;
        let d = concat_dims(inputs, axis)?;
        refuse_bf16_pointwise(op.name(), inputs)?;
        let mut placed = Vec::with_capacity(inputs.len());
        for t in inputs {
            placed.push(self.placed(op, t)?);
        }
        let out_axis = d.out_shape[axis];
        let (y, yb) = self.out(op, &d.out_shape)?;
        let mut job = self.job(op);
        let mut axis_off = 0usize;
        for (iv, &src_axis) in placed.iter().zip(&d.axis_lens) {
            let sb = bind(op, &mut job, iv)?;
            let grid = self.lanes(iv.elems)?;
            job.dispatch(
                &CONCAT_PART,
                &[
                    u(op, iv.elems)?,
                    u(op, src_axis)?,
                    u(op, out_axis)?,
                    u(op, axis_off)?,
                    u(op, d.inner)?,
                    u(op, d.outer)?,
                ],
                &[&sb, &yb],
                grid,
            )?;
            axis_off += src_axis;
        }
        job.commit()?;
        Ok(y)
    }

    pub(super) fn slice_impl(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        let op = SLICE_OP;
        let d = slice_dims(input, axis, start, len)?;
        refuse_bf16_pointwise(op.name(), &[input])?;
        let xv = self.placed(op, input)?;
        let out_elems = product(op, &d.out_shape)?;
        let grid = self.lanes(out_elems)?;
        let (y, yb) = self.out(op, &d.out_shape)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        if d.len < d.axis_len {
            self.check_finite_f32(op, &mut job, &xv, &xb)?;
        }
        job.dispatch(
            &SLICE_FWD,
            &[
                u(op, out_elems)?,
                u(op, d.axis_len)?,
                u(op, d.len)?,
                u(op, d.start)?,
                u(op, d.inner)?,
            ],
            &[&xb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn slice_backward_impl(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        let op = SLICE_B;
        let _d = slice_backward_dims(grad_output, in_shape, axis, start)?;
        refuse_bf16_pointwise(op.name(), &[grad_output])?;
        let gv = self.placed(op, grad_output)?;
        let in_axis = in_shape[axis];
        let slice_len = gv.shape()[axis];
        let inner = product(op, &in_shape[axis + 1..])?;
        let in_elems = product(op, in_shape)?;
        let grid = self.lanes(in_elems)?;
        let (gx, gxb) = self.out(op, in_shape)?;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        job.dispatch(
            &SLICE_BWD,
            &[
                u(op, in_elems)?,
                u(op, in_axis)?,
                u(op, slice_len)?,
                u(op, start)?,
                u(op, inner)?,
            ],
            &[&gb, &gxb],
            grid,
        )?;
        job.commit()?;
        Ok(gx)
    }

    fn reduce_axis(
        &self,
        op: Op,
        input: &Tensor,
        axis: usize,
        out_shape: &[usize],
        mean: bool,
    ) -> Result<Tensor, OjasError> {
        let xv = self.placed(op, input)?;
        let axis_len = xv.shape()[axis];
        let inner = product(op, &xv.shape()[axis + 1..])?;
        let out_elems = product(op, out_shape)?;
        let chunks = axis_len.div_ceil(4096).max(1);
        let partial_elems = product(op, &[out_elems, chunks])?;
        self.fits(op, partial_elems)?;
        let (y, yb) = self.out(op, out_shape)?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let div_bits = if mean { (axis_len as f32).to_bits() } else { 0 };
        if chunks == 1 {
            job.dispatch(
                &REDUCE_AXIS_PARTIAL,
                &[
                    u(op, out_elems)?,
                    u(op, axis_len)?,
                    u(op, inner)?,
                    1,
                    div_bits,
                ],
                &[&xb, &yb],
                self.groups(out_elems)?,
            )?;
        } else {
            let partial = job.scratch((partial_elems as u64) * 4)?;
            job.dispatch(
                &REDUCE_AXIS_PARTIAL,
                &[
                    u(op, out_elems)?,
                    u(op, axis_len)?,
                    u(op, inner)?,
                    u(op, chunks)?,
                    0,
                ],
                &[&xb, &partial],
                self.groups(partial_elems)?,
            )?;
            job.dispatch(
                &REDUCE_AXIS_FINISH,
                &[u(op, out_elems)?, u(op, chunks)?, div_bits],
                &[&partial, &yb],
                self.groups(out_elems)?,
            )?;
        }
        job.commit()?;
        Ok(y)
    }

    fn reduce_axis_bwd(
        &self,
        op: Op,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        mean: bool,
    ) -> Result<Tensor, OjasError> {
        let gv = self.placed(op, grad_output)?;
        let axis_len = in_shape[axis];
        let inner = product(op, &in_shape[axis + 1..])?;
        let in_elems = product(op, in_shape)?;
        let grid = self.lanes(in_elems)?;
        let (gx, gxb) = self.out(op, in_shape)?;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        let div_bits = if mean { (axis_len as f32).to_bits() } else { 0 };
        job.dispatch(
            &REDUCE_AXIS_BWD,
            &[u(op, in_elems)?, u(op, axis_len)?, u(op, inner)?, div_bits],
            &[&gb, &gxb],
            grid,
        )?;
        job.commit()?;
        Ok(gx)
    }

    pub(super) fn reduce_sum_impl(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        let d = reduce_sum_dims(input, axis)?;
        self.reduce_axis(REDUCE_SUM, input, axis, &d.out_shape, false)
    }

    pub(super) fn reduce_sum_backward_impl(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        reduce_sum_backward_dims(grad_output, in_shape, axis)?;
        self.reduce_axis_bwd(REDUCE_SUM_B, grad_output, in_shape, axis, false)
    }

    pub(super) fn reduce_mean_impl(
        &self,
        input: &Tensor,
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        let d = reduce_mean_dims(input, axis)?;
        self.reduce_axis(REDUCE_MEAN, input, axis, &d.out_shape, true)
    }

    pub(super) fn reduce_mean_backward_impl(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        reduce_mean_backward_dims(grad_output, in_shape, axis)?;
        self.reduce_axis_bwd(REDUCE_MEAN_B, grad_output, in_shape, axis, true)
    }

    pub(super) fn seq_mean_forward_impl(
        &self,
        x: &Tensor,
        key_lens: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = SEQ_MEAN_F;
        let d = seq_mean_forward_dims(x, key_lens)?;
        let xv = self.placed(op, x)?;
        let lv = self.placed(op, key_lens)?;
        let out_rows = product(op, &[d.batch, d.dim])?;
        let grid = self.groups(out_rows)?;
        let (y, yb) = self.out(op, &[d.batch, d.dim])?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let lb = bind(op, &mut job, &lv)?;
        self.check_finite_f32(op, &mut job, &xv, &xb)?;
        job.dispatch(
            &SEQ_MEAN_FWD,
            &[u(op, out_rows)?, u(op, d.seq)?, u(op, d.dim)?],
            &[&xb, &lb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn seq_mean_backward_impl(
        &self,
        x: &Tensor,
        key_lens: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = SEQ_MEAN_B;
        let d = seq_mean_backward_dims(x, key_lens, grad_output)?;
        let xv = self.placed(op, x)?;
        let lv = self.placed(op, key_lens)?;
        let gv = self.placed(op, grad_output)?;
        let grid = self.lanes(xv.elems)?;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let gb = bind(op, &mut job, &gv)?;
        let lb = bind(op, &mut job, &lv)?;
        job.dispatch(
            &SEQ_MEAN_BWD,
            &[u(op, xv.elems)?, u(op, d.seq)?, u(op, d.dim)?],
            &[&gb, &lb, &gxb],
            grid,
        )?;
        job.commit()?;
        Ok(gx)
    }

    pub(super) fn layer_norm_forward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let op = LN_F;
        let RmsDims { rows, dim } = layer_norm_forward_dims(input, weight, bias, eps)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let grid = self.rms_grid(rows, dim)?;
        let width = rms_width(dim) as u32;
        if input.dtype() == ojas_core::DType::Bf16 {
            let n = product(op, &[rows, dim])?;
            self.fits(op, n)?;
            let (y, yb) = self.out_bf16(op, xv.shape())?;
            let mut job = self.job(op);
            let (xb, x_off) = bf16_words(op, &mut job, &xv)?;
            let (wb, w_off) = bf16_words(op, &mut job, &wv)?;
            let (bb, b_off) = bf16_words(op, &mut job, &bv)?;
            let y_f32 = job.scratch((n as u64) * 4)?;
            job.dispatch(
                &LAYER_NORM_FWD_BF16,
                &[
                    u(op, rows)?,
                    u(op, dim)?,
                    eps.to_bits(),
                    width,
                    x_off,
                    w_off,
                    b_off,
                ],
                &[&xb, &wb, &bb, &y_f32],
                grid,
            )?;
            self.narrow_bf16_checked(op, &mut job, &y_f32, &yb, n)?;
            job.commit()?;
            return Ok(y);
        }
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        job.dispatch(
            &LAYER_NORM_FWD,
            &[u(op, rows)?, u(op, dim)?, eps.to_bits(), width],
            &[&xb, &wb, &bb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn layer_norm_backward_impl(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        let op = LN_B;
        let RmsDims { rows, dim } =
            layer_norm_backward_dims(input, weight, bias, grad_output, eps)?;
        let xv = self.placed(op, input)?;
        let wv = self.placed(op, weight)?;
        let bv = self.placed(op, bias)?;
        let gv = self.placed(op, grad_output)?;
        let grid = self.rms_grid(rows, dim)?;
        let width = rms_width(dim) as u32;
        let max = self.ctx.limits().max_compute_workgroups_per_dimension;
        let per = rows
            .div_ceil(1024)
            .max(64)
            .max(rows.div_ceil((max as usize).max(1)));
        let chunks = rows.div_ceil(per);
        let gx_col = u(op, dim.div_ceil(256))?;
        let gy_col = u(op, chunks)?;
        if gx_col > max || gy_col > max {
            return Err(OjasError::OutOfRange {
                op: op.name(),
                detail: format!("column sum grid ({gx_col}, {gy_col}) exceeds {max} per axis"),
            });
        }
        let partial_len = product(op, &[chunks, dim])?;
        let stats_len = product(op, &[rows, 2])?;
        self.fits(op, stats_len)?;
        self.fits(op, partial_len)?;
        let fin_grid = self.lanes(dim)?;
        if input.dtype() == ojas_core::DType::Bf16 {
            let n = product(op, &[rows, dim])?;
            self.fits(op, n)?;
            let (gx, gxb) = self.out_bf16(op, xv.shape())?;
            let (gw, gwb) = self.out_bf16(op, wv.shape())?;
            let (gb, gbb) = self.out_bf16(op, bv.shape())?;
            let mut job = self.job(op);
            let (xb, x_off) = bf16_words(op, &mut job, &xv)?;
            let (wb, w_off) = bf16_words(op, &mut job, &wv)?;
            let (dy, gy_off) = bf16_words(op, &mut job, &gv)?;
            self.check_finite_operand(op, &mut job, &bv)?;
            let gx_f32 = job.scratch((n as u64) * 4)?;
            let gw_f32 = job.scratch((dim as u64) * 4)?;
            let gb_f32 = job.scratch((dim as u64) * 4)?;
            let stats_buf = job.scratch((stats_len as u64) * 4)?;
            job.dispatch(
                &LAYER_NORM_BWD_ROWS_BF16,
                &[
                    u(op, rows)?,
                    u(op, dim)?,
                    eps.to_bits(),
                    width,
                    x_off,
                    w_off,
                    gy_off,
                ],
                &[&xb, &wb, &dy, &gx_f32, &stats_buf],
                grid,
            )?;
            let part_dw = job.scratch((partial_len as u64) * 4)?;
            let part_db = job.scratch((partial_len as u64) * 4)?;
            job.dispatch(
                &LN_COL_PARTIAL_BF16,
                &[u(op, rows)?, u(op, dim)?, u(op, per)?, gy_off, x_off],
                &[&dy, &xb, &stats_buf, &part_dw, &part_db],
                (gx_col, gy_col, 1),
            )?;
            job.dispatch(
                &COL_FINISH,
                &[u(op, chunks)?, u(op, dim)?],
                &[&part_dw, &gw_f32],
                fin_grid,
            )?;
            job.dispatch(
                &COL_FINISH,
                &[u(op, chunks)?, u(op, dim)?],
                &[&part_db, &gb_f32],
                fin_grid,
            )?;
            self.narrow_bf16_checked(op, &mut job, &gx_f32, &gxb, n)?;
            self.narrow_bf16_checked(op, &mut job, &gw_f32, &gwb, dim)?;
            self.narrow_bf16_checked(op, &mut job, &gb_f32, &gbb, dim)?;
            job.commit()?;
            return Ok(AffineGrad {
                input: gx,
                weight: gw,
                bias: gb,
            });
        }
        let (gx, gxb) = self.out(op, xv.shape())?;
        let (gw, gwb) = self.out(op, wv.shape())?;
        let (gb, gbb) = self.out(op, bv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let wb = bind(op, &mut job, &wv)?;
        let bb = bind(op, &mut job, &bv)?;
        let dy = bind(op, &mut job, &gv)?;
        self.check_finite(op, &mut job, &bb, dim)?;
        let stats_buf = job.scratch((stats_len as u64) * 4)?;
        job.dispatch(
            &LAYER_NORM_BWD_ROWS,
            &[u(op, rows)?, u(op, dim)?, eps.to_bits(), width],
            &[&xb, &wb, &dy, &gxb, &stats_buf],
            grid,
        )?;
        let part_dw = job.scratch((partial_len as u64) * 4)?;
        let part_db = job.scratch((partial_len as u64) * 4)?;
        job.dispatch(
            &LN_COL_PARTIAL,
            &[u(op, rows)?, u(op, dim)?, u(op, per)?],
            &[&dy, &xb, &stats_buf, &part_dw, &part_db],
            (gx_col, gy_col, 1),
        )?;
        job.dispatch(
            &COL_FINISH,
            &[u(op, chunks)?, u(op, dim)?],
            &[&part_dw, &gwb],
            fin_grid,
        )?;
        job.dispatch(
            &COL_FINISH,
            &[u(op, chunks)?, u(op, dim)?],
            &[&part_db, &gbb],
            fin_grid,
        )?;
        job.commit()?;
        Ok(AffineGrad {
            input: gx,
            weight: gw,
            bias: gb,
        })
    }

    pub(super) fn softmax_forward_impl(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let op = SOFTMAX_F;
        let RmsDims { rows, dim } = softmax_forward_dims(input)?;
        let xv = self.placed(op, input)?;
        let grid = self.rms_grid(rows, dim)?;
        let width = rms_width(dim) as u32;
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        job.dispatch(
            &SOFTMAX_FWD,
            &[u(op, rows)?, u(op, dim)?, 0, width],
            &[&xb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn softmax_backward_impl(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let op = SOFTMAX_B;
        let RmsDims { rows, dim } = softmax_backward_dims(output, grad_output)?;
        let yv = self.placed(op, output)?;
        let gv = self.placed(op, grad_output)?;
        let grid = self.rms_grid(rows, dim)?;
        let width = rms_width(dim) as u32;
        let (gx, gxb) = self.out(op, yv.shape())?;
        let mut job = self.job(op);
        let yb = bind(op, &mut job, &yv)?;
        let dy = bind(op, &mut job, &gv)?;
        job.dispatch(
            &SOFTMAX_BWD,
            &[u(op, rows)?, u(op, dim)?, 0, width],
            &[&yb, &dy, &gxb],
            grid,
        )?;
        job.commit()?;
        Ok(gx)
    }

    pub(super) fn l2_normalize_forward_impl(
        &self,
        x: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let op = L2_NORM_F;
        let RmsDims { rows, dim } = l2_normalize_forward_dims(x, eps)?;
        let xv = self.placed(op, x)?;
        let grid = self.rms_grid(rows, dim)?;
        let width = rms_width(dim) as u32;
        let (y, yb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        job.dispatch(
            &L2_NORM_FWD,
            &[u(op, rows)?, u(op, dim)?, eps.to_bits(), width],
            &[&xb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    pub(super) fn l2_normalize_backward_impl(
        &self,
        x: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let op = L2_NORM_B;
        let RmsDims { rows, dim } = l2_normalize_backward_dims(x, grad_output, eps)?;
        let xv = self.placed(op, x)?;
        let gv = self.placed(op, grad_output)?;
        let grid = self.rms_grid(rows, dim)?;
        let width = rms_width(dim) as u32;
        let (gx, gxb) = self.out(op, xv.shape())?;
        let mut job = self.job(op);
        let xb = bind(op, &mut job, &xv)?;
        let dy = bind(op, &mut job, &gv)?;
        job.dispatch(
            &L2_NORM_BWD,
            &[u(op, rows)?, u(op, dim)?, eps.to_bits(), width],
            &[&xb, &dy, &gxb],
            grid,
        )?;
        job.commit()?;
        Ok(gx)
    }
}
