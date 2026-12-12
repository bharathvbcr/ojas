//! CPU implementations of the composable primitive operator IR:
//! `cast`, `contiguous`, `unary_op`, `binary_op`, `compare_op`, `reduce_op`, `matmul`,
//! plus broadcast-aware helpers for elementwise ops and strided views.

use ojas_core::{
    bf16_to_f32, binary_op_dims, cast_dims, compare_op_dims, contiguous_dims, f16_bits_to_f32,
    f32_to_bf16, f32_to_f16_bits, f32_to_fp8_e4m3_bits, f32_to_fp8_e5m2_bits, fp8_e4m3_bits_to_f32,
    fp8_e5m2_bits_to_f32, matmul_dims, reduce_op_dims, unary_op_dims, BinaryOp, BroadcastDims,
    Budget, CompareOp, DType, OjasError, ReduceOp, Tensor, UnaryOp,
};

/// Convert any host tensor (contiguous or strided) to `Vec<f64>` in logical row-major order.
/// Checks that floating-point values are finite (`OjasError::NonFinite`).
fn read_as_f64(op: &'static str, t: &Tensor) -> Result<Vec<f64>, OjasError> {
    let vals: Vec<f64> = match t.dtype() {
        DType::F32 => t.to_f32_vec()?.into_iter().map(f64::from).collect(),
        DType::F64 => t.to_f64_vec()?,
        DType::Bf16 => t
            .to_bf16_bits_vec()?
            .into_iter()
            .map(|b| f64::from(bf16_to_f32(b)))
            .collect(),
        DType::F16 => t
            .to_f16_bits_vec()?
            .into_iter()
            .map(|b| f64::from(f16_bits_to_f32(b)))
            .collect(),
        DType::Fp8E4M3 => t
            .to_fp8_bits_vec()?
            .into_iter()
            .map(|b| f64::from(fp8_e4m3_bits_to_f32(b)))
            .collect(),
        DType::Fp8E5M2 => t
            .to_fp8_bits_vec()?
            .into_iter()
            .map(|b| f64::from(fp8_e5m2_bits_to_f32(b)))
            .collect(),
        DType::U32 => t.to_u32_vec()?.into_iter().map(f64::from).collect(),
        DType::I8 => t.to_i8_vec()?.into_iter().map(f64::from).collect(),
        DType::I16 => t.to_i16_vec()?.into_iter().map(f64::from).collect(),
        DType::I32 => t.to_i32_vec()?.into_iter().map(f64::from).collect(),
        DType::I64 => t.to_i64_vec()?.into_iter().map(|x| x as f64).collect(),
        DType::U8 => t.to_u8_vec()?.into_iter().map(f64::from).collect(),
        DType::Bool => t
            .to_bool_vec()?
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect(),
    };
    if t.dtype().is_float() && vals.iter().any(|x| !x.is_finite()) {
        return Err(OjasError::NonFinite { op });
    }
    Ok(vals)
}

/// Write `Vec<f64>` into a budgeted contiguous host tensor of `dtype`, checking finiteness
/// for float targets.
fn write_from_f64(
    op: &'static str,
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    if dtype.is_float() && vals.iter().any(|x| !x.is_finite()) {
        return Err(OjasError::NonFinite { op });
    }
    match dtype {
        DType::F32 => {
            let out: Vec<f32> = vals.iter().map(|&x| x as f32).collect();
            if out.iter().any(|x| !x.is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            Tensor::from_f32(&out, shape, budget)
        }
        DType::F64 => Tensor::from_f64(vals, shape, budget),
        DType::Bf16 => {
            let mut bits = Vec::with_capacity(vals.len());
            for &x in vals {
                let b = f32_to_bf16(x as f32);
                if !bf16_to_f32(b).is_finite() {
                    return Err(OjasError::NonFinite { op });
                }
                bits.push(b);
            }
            Tensor::from_bf16_bits(&bits, shape, budget)
        }
        DType::F16 => {
            let mut bits = Vec::with_capacity(vals.len());
            for &x in vals {
                let b = f32_to_f16_bits(x as f32);
                if !f16_bits_to_f32(b).is_finite() {
                    return Err(OjasError::NonFinite { op });
                }
                bits.push(b);
            }
            Tensor::from_f16_bits(&bits, shape, budget)
        }
        DType::Fp8E4M3 => {
            let mut bits = Vec::with_capacity(vals.len());
            for &x in vals {
                let b = f32_to_fp8_e4m3_bits(x as f32);
                if !fp8_e4m3_bits_to_f32(b).is_finite() {
                    return Err(OjasError::NonFinite { op });
                }
                bits.push(b);
            }
            Tensor::from_fp8_e4m3_bits(&bits, shape, budget)
        }
        DType::Fp8E5M2 => {
            let mut bits = Vec::with_capacity(vals.len());
            for &x in vals {
                let b = f32_to_fp8_e5m2_bits(x as f32);
                if !fp8_e5m2_bits_to_f32(b).is_finite() {
                    return Err(OjasError::NonFinite { op });
                }
                bits.push(b);
            }
            Tensor::from_fp8_e5m2_bits(&bits, shape, budget)
        }
        DType::U32 => {
            let out: Vec<u32> = vals.iter().map(|&x| x as u32).collect();
            Tensor::from_u32(&out, shape, budget)
        }
        DType::I8 => {
            let out: Vec<i8> = vals.iter().map(|&x| x as i8).collect();
            Tensor::from_i8(&out, shape, budget)
        }
        DType::I16 => {
            let out: Vec<i16> = vals.iter().map(|&x| x as i16).collect();
            Tensor::from_i16(&out, shape, budget)
        }
        DType::I32 => {
            let out: Vec<i32> = vals.iter().map(|&x| x as i32).collect();
            Tensor::from_i32(&out, shape, budget)
        }
        DType::I64 => {
            let out: Vec<i64> = vals.iter().map(|&x| x as i64).collect();
            Tensor::from_i64(&out, shape, budget)
        }
        DType::U8 => {
            let out: Vec<u8> = vals.iter().map(|&x| x as u8).collect();
            Tensor::from_u8(&out, shape, budget)
        }
        DType::Bool => {
            let out: Vec<bool> = vals.iter().map(|&x| x != 0.0).collect();
            Tensor::from_bool(&out, shape, budget)
        }
    }
}

pub(crate) fn cast(budget: &Budget, input: &Tensor, dtype: DType) -> Result<Tensor, OjasError> {
    const OP: &str = "cast";
    cast_dims(input, dtype)?;
    if input.dtype() == dtype {
        return contiguous(budget, input);
    }
    // Preserve exact i64 precision for integer-to-integer casts when source is I64.
    if input.dtype() == DType::I64 && dtype == DType::I64 {
        let v = input.to_i64_vec()?;
        return Tensor::from_i64(&v, input.shape(), budget);
    }
    let vals = read_as_f64(OP, input)?;
    write_from_f64(OP, &vals, input.shape(), dtype, budget)
}

pub(crate) fn contiguous(budget: &Budget, input: &Tensor) -> Result<Tensor, OjasError> {
    contiguous_dims(input)?;
    let shape = input.shape();
    match input.dtype() {
        DType::F32 => Tensor::from_f32(&input.to_f32_vec()?, shape, budget),
        DType::Bf16 => Tensor::from_bf16_bits(&input.to_bf16_bits_vec()?, shape, budget),
        DType::F16 => Tensor::from_f16_bits(&input.to_f16_bits_vec()?, shape, budget),
        DType::U32 => Tensor::from_u32(&input.to_u32_vec()?, shape, budget),
        DType::F64 => Tensor::from_f64(&input.to_f64_vec()?, shape, budget),
        DType::I8 => Tensor::from_i8(&input.to_i8_vec()?, shape, budget),
        DType::I16 => Tensor::from_i16(&input.to_i16_vec()?, shape, budget),
        DType::I32 => Tensor::from_i32(&input.to_i32_vec()?, shape, budget),
        DType::I64 => Tensor::from_i64(&input.to_i64_vec()?, shape, budget),
        DType::U8 => Tensor::from_u8(&input.to_u8_vec()?, shape, budget),
        DType::Bool => Tensor::from_bool(&input.to_bool_vec()?, shape, budget),
        DType::Fp8E4M3 => Tensor::from_fp8_e4m3_bits(&input.to_fp8_bits_vec()?, shape, budget),
        DType::Fp8E5M2 => Tensor::from_fp8_e5m2_bits(&input.to_fp8_bits_vec()?, shape, budget),
    }
}

pub(crate) fn unary_op(budget: &Budget, input: &Tensor, op: UnaryOp) -> Result<Tensor, OjasError> {
    const OP: &str = "unary_op";
    unary_op_dims(input, op)?;
    let vals = read_as_f64(OP, input)?;
    let mut out = Vec::with_capacity(vals.len());
    for x in vals {
        let y = match op {
            UnaryOp::Neg => -x,
            UnaryOp::Abs => x.abs(),
            UnaryOp::Exp => x.exp(),
            UnaryOp::Log => x.ln(),
            UnaryOp::Sqrt => x.sqrt(),
            UnaryOp::Rsqrt => 1.0 / x.sqrt(),
            UnaryOp::Sin => x.sin(),
            UnaryOp::Cos => x.cos(),
            UnaryOp::Tanh => x.tanh(),
            UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            UnaryOp::Relu => x.max(0.0),
            UnaryOp::Silu => x / (1.0 + (-x).exp()),
            UnaryOp::Recip => 1.0 / x,
            UnaryOp::Square => x * x,
        };
        if !y.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        out.push(y);
    }
    write_from_f64(OP, &out, input.shape(), input.dtype(), budget)
}

fn broadcast_index_loop(dims: &BroadcastDims, mut f: impl FnMut(usize, usize, usize)) {
    let n: usize = dims.out_shape.iter().product();
    if n == 0 {
        return;
    }
    let rank = dims.out_shape.len();
    let mut coords = vec![0usize; rank];
    let mut ai = 0usize;
    let mut bi = 0usize;
    for oi in 0..n {
        f(oi, ai, bi);
        if oi + 1 < n {
            for d in (0..rank).rev() {
                coords[d] += 1;
                ai += dims.a_strides[d];
                bi += dims.b_strides[d];
                if coords[d] < dims.out_shape[d] {
                    break;
                }
                ai -= coords[d] * dims.a_strides[d];
                bi -= coords[d] * dims.b_strides[d];
                coords[d] = 0;
            }
        }
    }
}

pub(crate) fn binary_op(
    budget: &Budget,
    a: &Tensor,
    b: &Tensor,
    op: BinaryOp,
) -> Result<Tensor, OjasError> {
    const OP: &str = "binary_op";
    let dims = binary_op_dims(a, b, op)?;
    let av = read_as_f64(OP, a)?;
    let bv = read_as_f64(OP, b)?;
    let n: usize = dims.out_shape.iter().product();
    let mut out = vec![0.0f64; n];
    let mut non_finite = false;
    broadcast_index_loop(&dims, |oi, ai, bi| {
        let x = av[ai];
        let y = bv[bi];
        let r = match op {
            BinaryOp::Add => x + y,
            BinaryOp::Sub => x - y,
            BinaryOp::Mul => x * y,
            BinaryOp::Div => x / y,
            BinaryOp::Max => x.max(y),
            BinaryOp::Min => x.min(y),
            BinaryOp::Pow => x.powf(y),
        };
        if !r.is_finite() {
            non_finite = true;
        }
        out[oi] = r;
    });
    if non_finite {
        return Err(OjasError::NonFinite { op: OP });
    }
    write_from_f64(OP, &out, &dims.out_shape, a.dtype(), budget)
}

pub(crate) fn compare_op(
    budget: &Budget,
    a: &Tensor,
    b: &Tensor,
    op: CompareOp,
) -> Result<Tensor, OjasError> {
    const OP: &str = "compare_op";
    let dims = compare_op_dims(a, b, op)?;
    let n: usize = dims.out_shape.iter().product();
    let mut out = vec![false; n];
    if a.dtype() == DType::I64 {
        let av = a.to_i64_vec()?;
        let bv = b.to_i64_vec()?;
        broadcast_index_loop(&dims, |oi, ai, bi| {
            out[oi] = match op {
                CompareOp::Eq => av[ai] == bv[bi],
                CompareOp::Ne => av[ai] != bv[bi],
                CompareOp::Lt => av[ai] < bv[bi],
                CompareOp::Le => av[ai] <= bv[bi],
                CompareOp::Gt => av[ai] > bv[bi],
                CompareOp::Ge => av[ai] >= bv[bi],
            };
        });
    } else {
        let av = read_as_f64(OP, a)?;
        let bv = read_as_f64(OP, b)?;
        broadcast_index_loop(&dims, |oi, ai, bi| {
            out[oi] = match op {
                CompareOp::Eq => av[ai] == bv[bi],
                CompareOp::Ne => av[ai] != bv[bi],
                CompareOp::Lt => av[ai] < bv[bi],
                CompareOp::Le => av[ai] <= bv[bi],
                CompareOp::Gt => av[ai] > bv[bi],
                CompareOp::Ge => av[ai] >= bv[bi],
            };
        });
    }
    Tensor::from_bool(&out, &dims.out_shape, budget)
}

pub(crate) fn reduce_op(
    budget: &Budget,
    input: &Tensor,
    axes: &[usize],
    op: ReduceOp,
    keepdim: bool,
) -> Result<Tensor, OjasError> {
    const OP: &str = "reduce_op";
    let dims = reduce_op_dims(input, axes, op, keepdim)?;
    let vals = read_as_f64(OP, input)?;
    let in_shape = input.shape();
    let rank = in_shape.len();
    let mut is_reduced = vec![false; rank];
    for &ax in &dims.axes {
        is_reduced[ax] = true;
    }

    let out_n: usize = dims.out_shape.iter().product();
    let mut acc = match op {
        ReduceOp::Sum | ReduceOp::Mean => vec![0.0f64; out_n],
        ReduceOp::Max => vec![f64::NEG_INFINITY; out_n],
    };

    // Map each input axis to its output stride (0 if reduced).
    let mut out_strides = vec![0usize; rank];
    let mut kept_strides = vec![0usize; dims.out_shape.len()];
    let mut run = 1usize;
    for d in (0..dims.out_shape.len()).rev() {
        kept_strides[d] = run;
        run *= dims.out_shape[d];
    }
    if keepdim {
        for ax in 0..rank {
            out_strides[ax] = if is_reduced[ax] { 0 } else { kept_strides[ax] };
        }
    } else {
        let mut out_ax = 0usize;
        for ax in 0..rank {
            if !is_reduced[ax] {
                out_strides[ax] = kept_strides[out_ax];
                out_ax += 1;
            }
        }
    }

    let in_n = vals.len();
    let mut coords = vec![0usize; rank];
    let mut out_idx = 0usize;
    for (in_idx, &v) in vals.iter().enumerate() {
        match op {
            ReduceOp::Sum | ReduceOp::Mean => acc[out_idx] += v,
            ReduceOp::Max => {
                if v > acc[out_idx] {
                    acc[out_idx] = v;
                }
            }
        }
        if in_idx + 1 < in_n {
            for d in (0..rank).rev() {
                coords[d] += 1;
                out_idx += out_strides[d];
                if coords[d] < in_shape[d] {
                    break;
                }
                out_idx -= coords[d] * out_strides[d];
                coords[d] = 0;
            }
        }
    }
    if op == ReduceOp::Mean {
        let denom = dims.reduce_count as f64;
        for x in &mut acc {
            *x /= denom;
        }
    }
    write_from_f64(OP, &acc, &dims.out_shape, input.dtype(), budget)
}

pub(crate) fn matmul(budget: &Budget, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
    const OP: &str = "matmul";
    let dims = matmul_dims(a, b)?;
    let av = read_as_f64(OP, a)?;
    let bv = read_as_f64(OP, b)?;
    let m = dims.m;
    let k = dims.k;
    let n = dims.n;
    let batch_count: usize = dims.batch_shape.iter().product::<usize>().max(1);
    let mut out = vec![0.0f64; batch_count * m * n];
    let batch_rank = dims.batch_shape.len();
    let mut coords = vec![0usize; batch_rank];
    let mut a_batch = 0usize;
    let mut b_batch = 0usize;

    for bi in 0..batch_count {
        let a_base = a_batch * m * k;
        let b_base = b_batch * k * n;
        let c_base = bi * m * n;
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += av[a_base + i * k + p] * bv[b_base + p * n + j];
                }
                if !sum.is_finite() {
                    return Err(OjasError::NonFinite { op: OP });
                }
                out[c_base + i * n + j] = sum;
            }
        }
        if bi + 1 < batch_count {
            for d in (0..batch_rank).rev() {
                coords[d] += 1;
                a_batch += dims.a_batch_strides[d];
                b_batch += dims.b_batch_strides[d];
                if coords[d] < dims.batch_shape[d] {
                    break;
                }
                a_batch -= coords[d] * dims.a_batch_strides[d];
                b_batch -= coords[d] * dims.b_batch_strides[d];
                coords[d] = 0;
            }
        }
    }
    write_from_f64(OP, &out, &dims.out_shape, a.dtype(), budget)
}

/// Broadcasted `sub_backward`: `da = unbroadcast(grad_output)`, `db = unbroadcast(-grad_output)`.
pub(crate) fn broadcast_sub_backward_f32(
    op: &'static str,
    budget: &Budget,
    dims: &BroadcastDims,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let _ = read_as_f64(op, a)?;
    let _ = read_as_f64(op, b)?;
    let gv = read_as_f64(op, grad_output)?;
    let na: usize = a.shape().iter().product();
    let nb: usize = b.shape().iter().product();
    let mut ga = vec![0.0f64; na];
    let mut gb = vec![0.0f64; nb];
    broadcast_index_loop(dims, |oi, ai, bi| {
        let g = gv[oi];
        ga[ai] += g;
        gb[bi] -= g;
    });
    let ta = write_from_f64(op, &ga, a.shape(), DType::F32, budget)?;
    let tb = write_from_f64(op, &gb, b.shape(), DType::F32, budget)?;
    Ok((ta, tb))
}

/// Broadcasted `div_backward`: `da = unbroadcast(g / b)`, `db = unbroadcast(-g * a / (b * b))`.
pub(crate) fn broadcast_div_backward_f32(
    op: &'static str,
    budget: &Budget,
    dims: &BroadcastDims,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let av = read_as_f64(op, a)?;
    let bv = read_as_f64(op, b)?;
    let gv = read_as_f64(op, grad_output)?;
    let na: usize = a.shape().iter().product();
    let nb: usize = b.shape().iter().product();
    let mut ga = vec![0.0f64; na];
    let mut gb = vec![0.0f64; nb];
    let mut non_finite = false;
    broadcast_index_loop(dims, |oi, ai, bi| {
        let x = av[ai];
        let y = bv[bi];
        let g = gv[oi];
        let da = g / y;
        let db = -g * x / (y * y);
        if !da.is_finite() || !db.is_finite() {
            non_finite = true;
        }
        ga[ai] += da;
        gb[bi] += db;
    });
    if non_finite {
        return Err(OjasError::NonFinite { op });
    }
    let ta = write_from_f64(op, &ga, a.shape(), DType::F32, budget)?;
    let tb = write_from_f64(op, &gb, b.shape(), DType::F32, budget)?;
    Ok((ta, tb))
}

/// Broadcasted `add_backward`: `da = unbroadcast(g)`, `db = unbroadcast(g)`.
pub(crate) fn broadcast_add_backward_f32(
    op: &'static str,
    budget: &Budget,
    dims: &BroadcastDims,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let _ = read_as_f64(op, a)?;
    let _ = read_as_f64(op, b)?;
    let gv = read_as_f64(op, grad_output)?;
    let na: usize = a.shape().iter().product();
    let nb: usize = b.shape().iter().product();
    let mut ga = vec![0.0f64; na];
    let mut gb = vec![0.0f64; nb];
    broadcast_index_loop(dims, |oi, ai, bi| {
        let g = gv[oi];
        ga[ai] += g;
        gb[bi] += g;
    });
    let ta = write_from_f64(op, &ga, a.shape(), DType::F32, budget)?;
    let tb = write_from_f64(op, &gb, b.shape(), DType::F32, budget)?;
    Ok((ta, tb))
}

/// Broadcasted `mul_backward`: `da = unbroadcast(g * b)`, `db = unbroadcast(g * a)`.
pub(crate) fn broadcast_mul_backward_f32(
    op: &'static str,
    budget: &Budget,
    dims: &BroadcastDims,
    a: &Tensor,
    b: &Tensor,
    grad_output: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let av = read_as_f64(op, a)?;
    let bv = read_as_f64(op, b)?;
    let gv = read_as_f64(op, grad_output)?;
    let na: usize = a.shape().iter().product();
    let nb: usize = b.shape().iter().product();
    let mut ga = vec![0.0f64; na];
    let mut gb = vec![0.0f64; nb];
    let mut non_finite = false;
    broadcast_index_loop(dims, |oi, ai, bi| {
        let da = gv[oi] * bv[bi];
        let db = gv[oi] * av[ai];
        if !da.is_finite() || !db.is_finite() {
            non_finite = true;
        }
        ga[ai] += da;
        gb[bi] += db;
    });
    if non_finite {
        return Err(OjasError::NonFinite { op });
    }
    let ta = write_from_f64(op, &ga, a.shape(), DType::F32, budget)?;
    let tb = write_from_f64(op, &gb, b.shape(), DType::F32, budget)?;
    Ok((ta, tb))
}
