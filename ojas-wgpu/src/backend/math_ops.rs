//! Strided/broadcasted F32/F16 elementwise dispatch helpers on `WgpuBackend`.

use ojas_core::shapes::{StridedBroadcastDims, StridedUnaryDims};
use ojas_core::{BackendId, DType, Numerics, OjasError, Tensor};
use ojas_kernels::WgslModule;

use super::{k, shape, u, In, Kernel, Op, View, WgpuBackend, WgpuBuffer};
use crate::context::Slot::{R, W};

const STRIDED_BINARY: Kernel = k(
    WgslModule::MathOps,
    "strided_binary",
    &[R(2), R(3), R(4), W(8)],
);
const STRIDED_UNARY: Kernel = k(WgslModule::MathOps, "strided_unary", &[R(2), R(4), W(8)]);
const EXACT_STRIDED_BINARY: Kernel = k(
    WgslModule::Exact,
    "exact_strided_binary",
    &[R(8), R(14), R(15), W(5)],
);
const EXACT_STRIDED_UNARY: Kernel = k(
    WgslModule::Exact,
    "exact_strided_unary",
    &[R(8), R(14), W(5)],
);

pub(super) const UNARY_RELU: u32 = 0;
pub(super) const UNARY_SILU: u32 = 1;
pub(super) const UNARY_SIGMOID: u32 = 2;
pub(super) const UNARY_GELU_ERF: u32 = 3;
pub(super) const UNARY_GELU_TANH: u32 = 4;
pub(super) const UNARY_TANH: u32 = 5;
pub(super) const UNARY_SCALE: u32 = 6;
pub(super) const UNARY_POW: u32 = 7;
pub(super) const UNARY_SQRT: u32 = 8;
pub(super) const UNARY_EXP: u32 = 9;
pub(super) const UNARY_LOG: u32 = 10;

pub(super) const BIN_ADD: u32 = 0;
pub(super) const BIN_MUL: u32 = 1;
pub(super) const BIN_SUB: u32 = 2;
pub(super) const BIN_DIV: u32 = 3;

impl WgpuBackend {
    /// Placement check without requiring contiguity (for zero-copy strided ops).
    pub(super) fn placed_strided_in<'t>(&self, op: Op, t: &'t Tensor) -> Result<In<'t>, OjasError> {
        let placement = |found| OjasError::Placement {
            op: op.name(),
            expected: Some(BackendId::Wgpu),
            found,
        };
        let dev = t.device_buffer().ok_or_else(|| placement(None))?;
        let buf = dev
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .ok_or_else(|| placement(Some(dev.backend())))?;
        if !self.ctx.same(buf.context()) {
            return Err(placement(Some(BackendId::Wgpu)));
        }
        let elems = t.num_elements()?;
        Ok(In { t, buf, elems })
    }

    /// Zero-copy strided + broadcasted binary elementwise dispatch over F32 or F16.
    pub(super) fn strided_binary_impl(
        &self,
        op: Op,
        dims: &StridedBroadcastDims,
        a: &Tensor,
        b: &Tensor,
        mode: u32,
    ) -> Result<Tensor, OjasError> {
        let kernel = if self.numerics == Numerics::Exact {
            if !matches!(mode, BIN_ADD | BIN_MUL) {
                self.require_exact(op.name())?;
                return Err(OjasError::Unsupported {
                    op: op.name(),
                    detail: format!(
                        "{} does not have a Numerics::Exact strided kernel on WgpuBackend",
                        op.name()
                    ),
                });
            }
            &EXACT_STRIDED_BINARY
        } else {
            &STRIDED_BINARY
        };
        let av = self.placed_strided_in(op, a)?;
        let bv = self.placed_strided_in(op, b)?;
        let n = dims.out_elems;
        let rank = dims.out_shape.len();
        let grid = self.lanes(n)?;

        let a_elem_size = a.dtype().size();
        let b_elem_size = b.dtype().size();
        if !a.byte_offset().is_multiple_of(a_elem_size)
            || !b.byte_offset().is_multiple_of(b_elem_size)
        {
            return Err(shape(op, "misaligned view byte_offset"));
        }
        let a_elem_off = a.byte_offset() / a_elem_size;
        let b_elem_off = b.byte_offset() / b_elem_size;
        let flags = u32::from(a.dtype() == DType::F16) | (u32::from(b.dtype() == DType::F16) << 1);

        let mut meta = Vec::with_capacity(3 * rank.max(1));
        for &e in &dims.out_shape {
            meta.push(u(op, e)?);
        }
        for &s in &dims.a_strides {
            meta.push(u(op, s)?);
        }
        for &s in &dims.b_strides {
            meta.push(u(op, s)?);
        }
        if meta.is_empty() {
            meta.push(0);
        }

        let (y, yb) = self.out(op, &dims.out_shape)?;
        let mut job = self.job(op);
        let ab = View::whole(av.buf.raw()?);
        let bb = View::whole(bv.buf.raw()?);
        let mb = job.upload_u32(&meta)?;
        job.dispatch(
            kernel,
            &[
                u(op, n)?,
                u(op, rank)?,
                mode,
                u(op, a_elem_off)?,
                u(op, b_elem_off)?,
                flags,
            ],
            &[&ab, &bb, &mb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    /// Zero-copy strided unary elementwise dispatch over F32 or F16.
    pub(super) fn strided_unary_impl(
        &self,
        op: Op,
        dims: &StridedUnaryDims,
        input: &Tensor,
        mode: u32,
        scalar_bits: u32,
    ) -> Result<Tensor, OjasError> {
        let kernel = if self.numerics == Numerics::Exact {
            if !matches!(mode, UNARY_RELU | UNARY_SILU | UNARY_SIGMOID | UNARY_SCALE) {
                self.require_exact(op.name())?;
                return Err(OjasError::Unsupported {
                    op: op.name(),
                    detail: format!(
                        "{} does not have a Numerics::Exact strided kernel on WgpuBackend",
                        op.name()
                    ),
                });
            }
            &EXACT_STRIDED_UNARY
        } else {
            &STRIDED_UNARY
        };
        let av = self.placed_strided_in(op, input)?;
        let n = dims.elems;
        let rank = dims.shape.len();
        let grid = self.lanes(n)?;

        let elem_size = input.dtype().size();
        if !input.byte_offset().is_multiple_of(elem_size) {
            return Err(shape(op, "misaligned view byte_offset"));
        }
        let elem_off = input.byte_offset() / elem_size;
        let is_f16 = u32::from(input.dtype() == DType::F16);

        let mut meta = Vec::with_capacity(2 * rank.max(1));
        for &e in &dims.shape {
            meta.push(u(op, e)?);
        }
        for &s in &dims.strides {
            meta.push(u(op, s)?);
        }
        if meta.is_empty() {
            meta.push(0);
        }

        let (y, yb) = self.out(op, &dims.shape)?;
        let mut job = self.job(op);
        let ab = View::whole(av.buf.raw()?);
        let mb = job.upload_u32(&meta)?;
        job.dispatch(
            kernel,
            &[
                u(op, n)?,
                u(op, rank)?,
                mode,
                u(op, elem_off)?,
                is_f16,
                scalar_bits,
            ],
            &[&ab, &mb, &yb],
            grid,
        )?;
        job.commit()?;
        Ok(y)
    }

    /// Reduce a contiguous F32 tensor `src` along axes where `target_shape` was broadcast.
    pub(super) fn reduce_to_shape(
        &self,
        op: Op,
        src: &Tensor,
        target_shape: &[usize],
    ) -> Result<Tensor, OjasError> {
        if src.shape() == target_shape {
            return Ok(src.clone());
        }
        let mut cur = src.clone();
        let src_rank = cur.shape().len();
        let tgt_rank = target_shape.len();
        if src_rank < tgt_rank {
            return Err(shape(op, "cannot reduce to higher rank"));
        }
        for _ in 0..(src_rank - tgt_rank) {
            cur = self.reduce_sum_impl(&cur, 0)?;
        }
        for (axis, &dim) in target_shape.iter().enumerate().rev() {
            if dim == 1 && cur.shape()[axis] != 1 {
                cur = self.reduce_sum_impl(&cur, axis)?;
            }
        }
        if cur.shape() != target_shape {
            cur = cur.reshape(target_shape)?;
        }
        Ok(cur)
    }
}
