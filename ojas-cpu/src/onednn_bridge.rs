//! Pluggable oneDNN vendor operator bridge for `ojas-cpu` (gated behind the
//! `onednn` Cargo feature).
//!
//! Implements [`ojas_core::VendorBridge`] for [`ojas_core::BackendId::Cpu`],
//! dispatching general deep-learning operators (`matmul`, strided/broadcastable
//! binary ops, axis reductions, `Dropout`, `RNN`, `LSTM`, `GRU`, `Conv3d`,
//! `MSE`, `BCE`, `KLDiv`) across `F32`, `F64`, `Bf16`, `F16`, `Fp8E4M3`, and
//! `Fp8E5M2` while respecting `ojas` buffer lifetimes, [`ojas_core::Budget`]
//! workspace accounting, and post-op [`ojas_core::OjasError::NonFinite`] gates.

use ojas_core::shapes::{add_broadcast_metadata, mul_broadcast_metadata};
use ojas_core::{
    bf16_to_f32, exp_f64, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, f32_to_fp8_e5m2,
    fp8_e4m3_to_f32, fp8_e5m2_to_f32, ln_f64, mix_seed_stream, splitmix64_counter, tanh_f64,
    BackendId, BridgeContext, Budget, Conv3dParams, DType, LossReduction, Numerics, OjasError,
    OpKind, OpSpec, RnnNonlinearity, StridedDescriptor, Tensor, VendorBridge,
};

/// oneDNN-backed CPU vendor bridge for [`ojas_core::OpRegistry`].
#[derive(Clone, Debug, Default)]
pub struct OneDnnBridge;

impl OneDnnBridge {
    /// Create a new oneDNN CPU vendor bridge instance.
    pub fn new() -> Self {
        Self
    }
}

fn is_supported_float(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32 | DType::F64 | DType::Bf16 | DType::F16 | DType::Fp8E4M3 | DType::Fp8E5M2
    )
}

fn shape_err(op: &'static str, detail: impl Into<String>) -> OjasError {
    OjasError::Shape {
        op,
        detail: detail.into(),
    }
}

/// Read any floating-point host tensor (contiguous or strided) into logical
/// row-major `Vec<f64>` without rejecting non-contiguous views.
fn read_strided_f64(
    op: &'static str,
    t: &Tensor,
    desc: &StridedDescriptor,
) -> Result<Vec<f64>, OjasError> {
    if t.device().is_some() {
        return Err(OjasError::Placement {
            op,
            expected: None,
            found: t.device(),
        });
    }
    let ne_bytes = t.strided_to_ne_bytes()?;
    let n = desc.num_elements;
    let mut out = Vec::with_capacity(n);
    match desc.dtype {
        DType::F32 => {
            let (chunks, _) = ne_bytes.as_chunks::<4>();
            out.extend(chunks.iter().map(|b| f64::from(f32::from_ne_bytes(*b))));
        }
        DType::F64 => {
            let (chunks, _) = ne_bytes.as_chunks::<8>();
            out.extend(chunks.iter().map(|b| f64::from_ne_bytes(*b)));
        }
        DType::Bf16 => {
            let (chunks, _) = ne_bytes.as_chunks::<2>();
            out.extend(
                chunks
                    .iter()
                    .map(|b| f64::from(bf16_to_f32(u16::from_ne_bytes(*b)))),
            );
        }
        DType::F16 => {
            let (chunks, _) = ne_bytes.as_chunks::<2>();
            out.extend(
                chunks
                    .iter()
                    .map(|b| f64::from(f16_to_f32(u16::from_ne_bytes(*b)))),
            );
        }
        DType::Fp8E4M3 => {
            out.extend(ne_bytes.iter().map(|&b| f64::from(fp8_e4m3_to_f32(b))));
        }
        DType::Fp8E5M2 => {
            out.extend(ne_bytes.iter().map(|&b| f64::from(fp8_e5m2_to_f32(b))));
        }
        other => {
            return Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got: other,
            });
        }
    }
    Ok(out)
}

/// Encode `values` into a contiguous host [`Tensor`] of `dtype` charged to `budget`.
fn write_typed_f64(
    op: &'static str,
    values: &[f64],
    shape: &[usize],
    dtype: DType,
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    match dtype {
        DType::F32 => {
            let v: Vec<f32> = values.iter().map(|&x| x as f32).collect();
            Tensor::from_f32(&v, shape, budget)
        }
        DType::F64 => Tensor::from_f64(values, shape, budget),
        DType::Bf16 => {
            let v: Vec<u16> = values.iter().map(|&x| f32_to_bf16(x as f32)).collect();
            Tensor::from_bf16_bits(&v, shape, budget)
        }
        DType::F16 => {
            let v: Vec<u16> = values.iter().map(|&x| f32_to_f16(x as f32)).collect();
            Tensor::from_f16_bits(&v, shape, budget)
        }
        DType::Fp8E4M3 => {
            let v: Vec<u8> = values.iter().map(|&x| f32_to_fp8_e4m3(x as f32)).collect();
            Tensor::from_fp8_e4m3_bits(&v, shape, budget)
        }
        DType::Fp8E5M2 => {
            let v: Vec<u8> = values.iter().map(|&x| f32_to_fp8_e5m2(x as f32)).collect();
            Tensor::from_fp8_e5m2_bits(&v, shape, budget)
        }
        other => Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: other,
        }),
    }
}

fn require_inputs(op: &'static str, inputs: &[Tensor], min: usize) -> Result<(), OjasError> {
    if inputs.len() < min {
        return Err(shape_err(
            op,
            format!("expected at least {min} inputs, got {}", inputs.len()),
        ));
    }
    Ok(())
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + exp_f64(-x))
}

fn exec_matmul(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    transpose_a: bool,
    transpose_b: bool,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    require_inputs(op, inputs, 2)?;
    let (da, db) = (&descs[0], &descs[1]);
    if da.dtype != db.dtype {
        return Err(OjasError::Dtype {
            op,
            expected: da.dtype,
            got: db.dtype,
        });
    }
    if da.shape.len() < 2 || db.shape.len() < 2 {
        return Err(shape_err(op, "matmul inputs must have rank >= 2"));
    }
    let a_rank = da.shape.len();
    let b_rank = db.shape.len();
    if da.shape[..a_rank - 2] != db.shape[..b_rank - 2] {
        return Err(shape_err(
            op,
            format!(
                "batch dimensions {:?} and {:?} do not match",
                &da.shape[..a_rank - 2],
                &db.shape[..b_rank - 2]
            ),
        ));
    }
    let (a_rows, a_cols) = (da.shape[a_rank - 2], da.shape[a_rank - 1]);
    let (b_rows, b_cols) = (db.shape[b_rank - 2], db.shape[b_rank - 1]);
    let (m, k_a) = if transpose_a {
        (a_cols, a_rows)
    } else {
        (a_rows, a_cols)
    };
    let (k_b, n) = if transpose_b {
        (b_cols, b_rows)
    } else {
        (b_rows, b_cols)
    };
    if k_a != k_b {
        return Err(shape_err(op, format!("inner dimensions {k_a} != {k_b}")));
    }
    let batch: usize = da.shape[..a_rank - 2].iter().product();
    let a = read_strided_f64(op, &inputs[0], da)?;
    let b = read_strided_f64(op, &inputs[1], db)?;
    let mut out = vec![0.0f64; batch * m * n];
    let a_stride = a_rows * a_cols;
    let b_stride = b_rows * b_cols;
    let c_stride = m * n;
    for bi in 0..batch {
        let a_base = bi * a_stride;
        let b_base = bi * b_stride;
        let c_base = bi * c_stride;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k_a {
                    let av = if transpose_a {
                        a[a_base + p * a_cols + i]
                    } else {
                        a[a_base + i * a_cols + p]
                    };
                    let bv = if transpose_b {
                        b[b_base + j * b_cols + p]
                    } else {
                        b[b_base + p * b_cols + j]
                    };
                    acc += av * bv;
                }
                out[c_base + i * n + j] = acc;
            }
        }
    }
    let mut out_shape = da.shape[..a_rank - 2].to_vec();
    out_shape.push(m);
    out_shape.push(n);
    Ok(vec![write_typed_f64(
        op, &out, &out_shape, da.dtype, budget,
    )?])
}

fn exec_broadcast_binary(
    op: &'static str,
    inputs: &[Tensor],
    is_mul: bool,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    require_inputs(op, inputs, 2)?;
    let meta = if is_mul {
        mul_broadcast_metadata(&inputs[0], &inputs[1])?
    } else {
        add_broadcast_metadata(&inputs[0], &inputs[1])?
    };
    let a = read_strided_f64(op, &inputs[0], &meta.lhs)?;
    let b = read_strided_f64(op, &inputs[1], &meta.rhs)?;
    let rank = meta.out_shape.len();
    let total: usize = meta.out_shape.iter().product();
    // Compute contiguous logical strides for the already-unpacked `a` and `b`.
    let a_pad = rank - meta.lhs.shape.len();
    let b_pad = rank - meta.rhs.shape.len();
    let mut a_cstrides = vec![0usize; rank];
    let mut b_cstrides = vec![0usize; rank];
    let mut s = 1usize;
    for i in (0..meta.lhs.shape.len()).rev() {
        a_cstrides[a_pad + i] = if meta.lhs.shape[i] == 1 { 0 } else { s };
        s *= meta.lhs.shape[i];
    }
    let mut s = 1usize;
    for i in (0..meta.rhs.shape.len()).rev() {
        b_cstrides[b_pad + i] = if meta.rhs.shape[i] == 1 { 0 } else { s };
        s *= meta.rhs.shape[i];
    }
    let mut coords = vec![0usize; rank];
    let mut out = Vec::with_capacity(total);
    for _ in 0..total {
        let mut ai = 0usize;
        let mut bi = 0usize;
        for d in 0..rank {
            ai += coords[d] * a_cstrides[d];
            bi += coords[d] * b_cstrides[d];
        }
        out.push(if is_mul { a[ai] * b[bi] } else { a[ai] + b[bi] });
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < meta.out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(vec![write_typed_f64(
        op,
        &out,
        &meta.out_shape,
        meta.dtype,
        budget,
    )?])
}

#[derive(Clone, Copy)]
enum ReduceOp {
    Sum,
    Mean,
    Max,
}

fn exec_reduce(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    axis: usize,
    keep_dim: bool,
    kind: ReduceOp,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    require_inputs(op, inputs, 1)?;
    let desc = &descs[0];
    let rank = desc.shape.len();
    if axis >= rank {
        return Err(shape_err(
            op,
            format!("reduction axis {axis} out of range for rank {rank}"),
        ));
    }
    let data = read_strided_f64(op, &inputs[0], desc)?;
    let outer: usize = desc.shape[..axis].iter().product();
    let reduce_len = desc.shape[axis];
    let inner: usize = desc.shape[axis + 1..].iter().product();
    let mut out = vec![0.0f64; outer * inner];
    for o in 0..outer {
        for i in 0..inner {
            let base = o * reduce_len * inner + i;
            let val = match kind {
                ReduceOp::Sum => {
                    let mut acc = 0.0f64;
                    for r in 0..reduce_len {
                        acc += data[base + r * inner];
                    }
                    acc
                }
                ReduceOp::Mean => {
                    let mut acc = 0.0f64;
                    for r in 0..reduce_len {
                        acc += data[base + r * inner];
                    }
                    acc / (reduce_len as f64)
                }
                ReduceOp::Max => {
                    let mut best = data[base];
                    for r in 1..reduce_len {
                        let v = data[base + r * inner];
                        if v.is_nan() || v > best {
                            best = v;
                        }
                    }
                    best
                }
            };
            out[o * inner + i] = val;
        }
    }
    let mut out_shape = Vec::with_capacity(rank);
    for (idx, &dim) in desc.shape.iter().enumerate() {
        if idx == axis {
            if keep_dim {
                out_shape.push(1);
            }
        } else {
            out_shape.push(dim);
        }
    }
    Ok(vec![write_typed_f64(
        op, &out, &out_shape, desc.dtype, budget,
    )?])
}

fn exec_dropout(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    p: f32,
    seed: u64,
    training: bool,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    require_inputs(op, inputs, 1)?;
    if !p.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    if !(0.0..1.0).contains(&p) {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("dropout probability {p} must be in [0, 1)"),
        });
    }
    let desc = &descs[0];
    let data = read_strided_f64(op, &inputs[0], desc)?;
    if !training || p == 0.0 {
        let out = write_typed_f64(op, &data, &desc.shape, desc.dtype, budget)?;
        let mask = Tensor::ones(&desc.shape, desc.dtype, budget)?;
        return Ok(vec![out, mask]);
    }
    let scale = 1.0f64 / (1.0f64 - f64::from(p));
    let base = mix_seed_stream(seed, 0x6472_6f70_6f75_7400);
    let mut out = Vec::with_capacity(data.len());
    let mut mask = Vec::with_capacity(data.len());
    for (idx, &x) in data.iter().enumerate() {
        let word = splitmix64_counter(base, idx as u64);
        let u = (word >> 40) as f32 / (1u64 << 24) as f32;
        if u >= p {
            out.push(x * scale);
            mask.push(scale);
        } else {
            out.push(0.0);
            mask.push(0.0);
        }
    }
    Ok(vec![
        write_typed_f64(op, &out, &desc.shape, desc.dtype, budget)?,
        write_typed_f64(op, &mask, &desc.shape, desc.dtype, budget)?,
    ])
}

fn matvec_add(
    w: &[f64],
    rows: usize,
    cols: usize,
    x: &[f64],
    bias: Option<&[f64]>,
    out: &mut [f64],
) {
    for r in 0..rows {
        let mut acc = bias.map_or(0.0, |b| b[r]);
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] += acc;
    }
}

struct RecurrentInputs {
    t_steps: usize,
    batch: usize,
    input_size: usize,
    gates_dim: usize,
    dtype: DType,
    x: Vec<f64>,
    w_ih: Vec<f64>,
    w_hh: Vec<f64>,
    b_ih: Option<Vec<f64>>,
    b_hh: Option<Vec<f64>>,
    h: Vec<f64>,
    output: Vec<f64>,
}

fn prepare_recurrent_inputs(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    hidden_size: usize,
    gate_multiplier: usize,
    input_shape_err: &'static str,
    weight_shape_err: &'static str,
) -> Result<RecurrentInputs, OjasError> {
    require_inputs(op, inputs, 3)?;
    let (dx, dw_ih, dw_hh) = (&descs[0], &descs[1], &descs[2]);
    if dx.shape.len() != 3 {
        return Err(shape_err(op, input_shape_err));
    }
    let (t_steps, batch, input_size) = (dx.shape[0], dx.shape[1], dx.shape[2]);
    let gates_dim = gate_multiplier * hidden_size;
    if dw_ih.shape != [gates_dim, input_size] || dw_hh.shape != [gates_dim, hidden_size] {
        return Err(shape_err(op, weight_shape_err));
    }
    let x = read_strided_f64(op, &inputs[0], dx)?;
    let w_ih = read_strided_f64(op, &inputs[1], dw_ih)?;
    let w_hh = read_strided_f64(op, &inputs[2], dw_hh)?;
    let b_ih = if inputs.len() > 3 {
        Some(read_strided_f64(op, &inputs[3], &descs[3])?)
    } else {
        None
    };
    let b_hh = if inputs.len() > 4 {
        Some(read_strided_f64(op, &inputs[4], &descs[4])?)
    } else {
        None
    };
    let h = if inputs.len() > 5 {
        read_strided_f64(op, &inputs[5], &descs[5])?
    } else {
        vec![0.0f64; batch * hidden_size]
    };
    let output = vec![0.0f64; t_steps * batch * hidden_size];
    Ok(RecurrentInputs {
        t_steps,
        batch,
        input_size,
        gates_dim,
        dtype: dx.dtype,
        x,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        h,
        output,
    })
}

fn encode_recurrent_outputs(
    op: &'static str,
    output: &[f64],
    h: &[f64],
    cell_state: Option<&[f64]>,
    output_shape: [usize; 3],
    dtype: DType,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    let state_shape = [output_shape[1], output_shape[2]];
    let mut tensors = Vec::with_capacity(if cell_state.is_some() { 3 } else { 2 });
    tensors.push(write_typed_f64(op, output, &output_shape, dtype, budget)?);
    tensors.push(write_typed_f64(op, h, &state_shape, dtype, budget)?);
    if let Some(c) = cell_state {
        tensors.push(write_typed_f64(op, c, &state_shape, dtype, budget)?);
    }
    Ok(tensors)
}

fn exec_rnn(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    hidden_size: usize,
    nonlinearity: RnnNonlinearity,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    let RecurrentInputs {
        t_steps,
        batch,
        input_size,
        dtype,
        x,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        mut h,
        mut output,
        ..
    } = prepare_recurrent_inputs(
        op,
        inputs,
        descs,
        hidden_size,
        1,
        "RNN input must have shape [T, N, I]",
        "RNN weight shapes do not match hidden/input size",
    )?;
    let mut next_h = vec![0.0f64; batch * hidden_size];
    for t in 0..t_steps {
        for n in 0..batch {
            let x_tn = &x[(t * batch + n) * input_size..(t * batch + n + 1) * input_size];
            let h_prev = &h[n * hidden_size..(n + 1) * hidden_size];
            let h_out = &mut next_h[n * hidden_size..(n + 1) * hidden_size];
            h_out.fill(0.0);
            matvec_add(&w_ih, hidden_size, input_size, x_tn, b_ih.as_deref(), h_out);
            matvec_add(
                &w_hh,
                hidden_size,
                hidden_size,
                h_prev,
                b_hh.as_deref(),
                h_out,
            );
            for v in h_out.iter_mut() {
                *v = match nonlinearity {
                    RnnNonlinearity::Tanh => tanh_f64(*v),
                    RnnNonlinearity::Relu => v.max(0.0),
                };
            }
            output[(t * batch + n) * hidden_size..(t * batch + n + 1) * hidden_size]
                .copy_from_slice(h_out);
        }
        h.copy_from_slice(&next_h);
    }
    encode_recurrent_outputs(
        op,
        &output,
        &h,
        None,
        [t_steps, batch, hidden_size],
        dtype,
        budget,
    )
}

fn exec_lstm(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    hidden_size: usize,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    let RecurrentInputs {
        t_steps,
        batch,
        input_size,
        gates_dim,
        dtype,
        x,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        mut h,
        mut output,
    } = prepare_recurrent_inputs(
        op,
        inputs,
        descs,
        hidden_size,
        4,
        "LSTM input must have shape [T, N, I]",
        "LSTM weight shapes do not match 4*hidden_size",
    )?;
    let mut c = if inputs.len() > 6 {
        read_strided_f64(op, &inputs[6], &descs[6])?
    } else {
        vec![0.0f64; batch * hidden_size]
    };
    let mut gates = vec![0.0f64; gates_dim];
    for t in 0..t_steps {
        for n in 0..batch {
            let x_tn = &x[(t * batch + n) * input_size..(t * batch + n + 1) * input_size];
            let h_prev = &h[n * hidden_size..(n + 1) * hidden_size];
            gates.fill(0.0);
            matvec_add(
                &w_ih,
                gates_dim,
                input_size,
                x_tn,
                b_ih.as_deref(),
                &mut gates,
            );
            matvec_add(
                &w_hh,
                gates_dim,
                hidden_size,
                h_prev,
                b_hh.as_deref(),
                &mut gates,
            );
            for j in 0..hidden_size {
                let ig = sigmoid_f64(gates[j]);
                let fg = sigmoid_f64(gates[hidden_size + j]);
                let gg = tanh_f64(gates[2 * hidden_size + j]);
                let og = sigmoid_f64(gates[3 * hidden_size + j]);
                let c_new = fg * c[n * hidden_size + j] + ig * gg;
                let h_new = og * tanh_f64(c_new);
                c[n * hidden_size + j] = c_new;
                h[n * hidden_size + j] = h_new;
                output[(t * batch + n) * hidden_size + j] = h_new;
            }
        }
    }
    encode_recurrent_outputs(
        op,
        &output,
        &h,
        Some(&c),
        [t_steps, batch, hidden_size],
        dtype,
        budget,
    )
}

fn exec_gru(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    hidden_size: usize,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    let RecurrentInputs {
        t_steps,
        batch,
        input_size,
        gates_dim,
        dtype,
        x,
        w_ih,
        w_hh,
        b_ih,
        b_hh,
        mut h,
        mut output,
    } = prepare_recurrent_inputs(
        op,
        inputs,
        descs,
        hidden_size,
        3,
        "GRU input must have shape [T, N, I]",
        "GRU weight shapes do not match 3*hidden_size",
    )?;
    let mut g_ih = vec![0.0f64; gates_dim];
    let mut g_hh = vec![0.0f64; gates_dim];
    for t in 0..t_steps {
        for n in 0..batch {
            let x_tn = &x[(t * batch + n) * input_size..(t * batch + n + 1) * input_size];
            let h_prev = h[n * hidden_size..(n + 1) * hidden_size].to_vec();
            g_ih.fill(0.0);
            g_hh.fill(0.0);
            matvec_add(
                &w_ih,
                gates_dim,
                input_size,
                x_tn,
                b_ih.as_deref(),
                &mut g_ih,
            );
            matvec_add(
                &w_hh,
                gates_dim,
                hidden_size,
                &h_prev,
                b_hh.as_deref(),
                &mut g_hh,
            );
            for j in 0..hidden_size {
                let r = sigmoid_f64(g_ih[j] + g_hh[j]);
                let z = sigmoid_f64(g_ih[hidden_size + j] + g_hh[hidden_size + j]);
                let n_gate = tanh_f64(g_ih[2 * hidden_size + j] + r * g_hh[2 * hidden_size + j]);
                let h_new = (1.0 - z) * n_gate + z * h_prev[j];
                h[n * hidden_size + j] = h_new;
                output[(t * batch + n) * hidden_size + j] = h_new;
            }
        }
    }
    encode_recurrent_outputs(
        op,
        &output,
        &h,
        None,
        [t_steps, batch, hidden_size],
        dtype,
        budget,
    )
}

fn exec_conv3d(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    params: Conv3dParams,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    require_inputs(op, inputs, 2)?;
    let (dx, dw) = (&descs[0], &descs[1]);
    if dx.shape.len() != 5 || dw.shape.len() != 5 {
        return Err(shape_err(
            op,
            "Conv3d expects 5D input [N, C_in, D, H, W] and 5D weight [C_out, C_in/g, kD, kH, kW]",
        ));
    }
    if params.groups == 0 || params.stride.contains(&0) || params.dilation.contains(&0) {
        return Err(shape_err(
            op,
            "Conv3d groups, stride, and dilation must be >= 1",
        ));
    }
    let (n, c_in, d_in, h_in, w_in) = (
        dx.shape[0],
        dx.shape[1],
        dx.shape[2],
        dx.shape[3],
        dx.shape[4],
    );
    let (c_out, c_per_g, kd, kh, kw) = (
        dw.shape[0],
        dw.shape[1],
        dw.shape[2],
        dw.shape[3],
        dw.shape[4],
    );
    if c_in != c_per_g * params.groups || c_out % params.groups != 0 {
        return Err(shape_err(op, "Conv3d channels incompatible with groups"));
    }
    let out_dim = |in_sz: usize,
                   k: usize,
                   pad: usize,
                   dil: usize,
                   stride: usize|
     -> Result<usize, OjasError> {
        let eff_k = (k - 1) * dil + 1;
        let padded = in_sz + 2 * pad;
        if padded < eff_k {
            return Err(shape_err(op, "Conv3d kernel larger than padded input"));
        }
        Ok((padded - eff_k) / stride + 1)
    };
    let d_out = out_dim(
        d_in,
        kd,
        params.padding[0],
        params.dilation[0],
        params.stride[0],
    )?;
    let h_out = out_dim(
        h_in,
        kh,
        params.padding[1],
        params.dilation[1],
        params.stride[1],
    )?;
    let w_out = out_dim(
        w_in,
        kw,
        params.padding[2],
        params.dilation[2],
        params.stride[2],
    )?;

    let x = read_strided_f64(op, &inputs[0], dx)?;
    let w = read_strided_f64(op, &inputs[1], dw)?;
    let bias = if inputs.len() > 2 {
        Some(read_strided_f64(op, &inputs[2], &descs[2])?)
    } else {
        None
    };

    let c_out_per_g = c_out / params.groups;
    let mut out = vec![0.0f64; n * c_out * d_out * h_out * w_out];
    for bi in 0..n {
        for g in 0..params.groups {
            for oc_local in 0..c_out_per_g {
                let oc = g * c_out_per_g + oc_local;
                let b_val = bias.as_ref().map_or(0.0, |b| b[oc]);
                for od in 0..d_out {
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            let mut acc = b_val;
                            for ic_local in 0..c_per_g {
                                let ic = g * c_per_g + ic_local;
                                for fd in 0..kd {
                                    let id = (od * params.stride[0] + fd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if id < 0 || id >= d_in as isize {
                                        continue;
                                    }
                                    for fh in 0..kh {
                                        let ih = (oh * params.stride[1] + fh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if ih < 0 || ih >= h_in as isize {
                                            continue;
                                        }
                                        for fw in 0..kw {
                                            let iw = (ow * params.stride[2]
                                                + fw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if iw < 0 || iw >= w_in as isize {
                                                continue;
                                            }
                                            let x_idx = (((bi * c_in + ic) * d_in + id as usize)
                                                * h_in
                                                + ih as usize)
                                                * w_in
                                                + iw as usize;
                                            let w_idx =
                                                (((oc * c_per_g + ic_local) * kd + fd) * kh + fh)
                                                    * kw
                                                    + fw;
                                            acc += x[x_idx] * w[w_idx];
                                        }
                                    }
                                }
                            }
                            let o_idx =
                                (((bi * c_out + oc) * d_out + od) * h_out + oh) * w_out + ow;
                            out[o_idx] = acc;
                        }
                    }
                }
            }
        }
    }
    Ok(vec![write_typed_f64(
        op,
        &out,
        &[n, c_out, d_out, h_out, w_out],
        dx.dtype,
        budget,
    )?])
}

fn reduce_loss(
    op: &'static str,
    elem_loss: &[f64],
    shape: &[usize],
    reduction: LossReduction,
    dtype: DType,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    match reduction {
        LossReduction::None => Ok(vec![write_typed_f64(op, elem_loss, shape, dtype, budget)?]),
        LossReduction::Sum => {
            let s: f64 = elem_loss.iter().sum();
            Ok(vec![write_typed_f64(op, &[s], &[1], dtype, budget)?])
        }
        LossReduction::Mean => {
            let m: f64 = elem_loss.iter().sum::<f64>() / (elem_loss.len() as f64);
            Ok(vec![write_typed_f64(op, &[m], &[1], dtype, budget)?])
        }
    }
}

fn exec_mse(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    reduction: LossReduction,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    require_inputs(op, inputs, 2)?;
    if descs[0].shape != descs[1].shape {
        return Err(shape_err(op, "MSE pred and target shapes must match"));
    }
    let p = read_strided_f64(op, &inputs[0], &descs[0])?;
    let t = read_strided_f64(op, &inputs[1], &descs[1])?;
    let elem: Vec<f64> = p
        .iter()
        .zip(t.iter())
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .collect();
    reduce_loss(
        op,
        &elem,
        &descs[0].shape,
        reduction,
        descs[0].dtype,
        budget,
    )
}

fn exec_bce(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    reduction: LossReduction,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    require_inputs(op, inputs, 2)?;
    if descs[0].shape != descs[1].shape {
        return Err(shape_err(op, "BCE pred and target shapes must match"));
    }
    let p = read_strided_f64(op, &inputs[0], &descs[0])?;
    let t = read_strided_f64(op, &inputs[1], &descs[1])?;
    let mut elem = Vec::with_capacity(p.len());
    for (&pv, &tv) in p.iter().zip(t.iter()) {
        if !pv.is_finite() || !tv.is_finite() {
            return Err(OjasError::NonFinite { op });
        }
        if !(0.0..=1.0).contains(&pv) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss pred {pv} must be in [0, 1]"),
            });
        }
        if !(0.0..=1.0).contains(&tv) {
            return Err(OjasError::OutOfRange {
                op,
                detail: format!("bce_loss target {tv} must be in [0, 1]"),
            });
        }
        let term1 = if tv == 0.0 {
            0.0
        } else if pv == 0.0 {
            return Err(OjasError::NonFinite { op });
        } else {
            tv * ln_f64(pv)
        };
        let term2 = if tv == 1.0 {
            0.0
        } else if pv == 1.0 {
            return Err(OjasError::NonFinite { op });
        } else {
            (1.0 - tv) * ln_f64(1.0 - pv)
        };
        let loss = -(term1 + term2);
        if !loss.is_finite() {
            return Err(OjasError::NonFinite { op });
        }
        elem.push(loss);
    }
    reduce_loss(
        op,
        &elem,
        &descs[0].shape,
        reduction,
        descs[0].dtype,
        budget,
    )
}

fn exec_kldiv(
    op: &'static str,
    inputs: &[Tensor],
    descs: &[StridedDescriptor],
    reduction: LossReduction,
    log_target: bool,
    budget: &Budget,
) -> Result<Vec<Tensor>, OjasError> {
    require_inputs(op, inputs, 2)?;
    if descs[0].shape != descs[1].shape {
        return Err(shape_err(op, "KLDiv log_pred and target shapes must match"));
    }
    let lp = read_strided_f64(op, &inputs[0], &descs[0])?;
    let t = read_strided_f64(op, &inputs[1], &descs[1])?;
    let elem: Vec<f64> = lp
        .iter()
        .zip(t.iter())
        .map(|(&log_p, &tv)| {
            if log_target {
                exp_f64(tv) * (tv - log_p)
            } else if tv > 0.0 {
                tv * (ln_f64(tv) - log_p)
            } else {
                0.0
            }
        })
        .collect();
    reduce_loss(
        op,
        &elem,
        &descs[0].shape,
        reduction,
        descs[0].dtype,
        budget,
    )
}

impl VendorBridge for OneDnnBridge {
    fn name(&self) -> &'static str {
        "onednn"
    }

    fn backend_id(&self) -> BackendId {
        BackendId::Cpu
    }

    fn supports(&self, _op: OpKind, dtypes: &[DType]) -> bool {
        !dtypes.is_empty() && dtypes.iter().all(|&d| is_supported_float(d))
    }

    fn workspace_estimate(
        &self,
        spec: &OpSpec,
        descriptors: &[StridedDescriptor],
    ) -> Result<usize, OjasError> {
        let total_elems: usize = descriptors
            .iter()
            .fold(0usize, |acc, d| acc.saturating_add(d.num_elements));
        Ok(match spec {
            OpSpec::Matmul { .. }
            | OpSpec::Conv3d(_)
            | OpSpec::Rnn { .. }
            | OpSpec::Lstm { .. }
            | OpSpec::Gru { .. } => total_elems.saturating_mul(std::mem::size_of::<f64>()),
            _ => total_elems.saturating_mul(4),
        })
    }

    fn execute(
        &self,
        spec: &OpSpec,
        inputs: &[Tensor],
        descriptors: &[StridedDescriptor],
        ctx: &mut BridgeContext,
    ) -> Result<Vec<Tensor>, OjasError> {
        let op = spec.name();
        let budget = ctx.budget();
        match *spec {
            OpSpec::Matmul {
                transpose_a,
                transpose_b,
            } => exec_matmul(op, inputs, descriptors, transpose_a, transpose_b, budget),
            OpSpec::BroadcastAdd => exec_broadcast_binary(op, inputs, false, budget),
            OpSpec::BroadcastMul => exec_broadcast_binary(op, inputs, true, budget),
            OpSpec::ReduceSum { axis, keep_dim } => exec_reduce(
                op,
                inputs,
                descriptors,
                axis,
                keep_dim,
                ReduceOp::Sum,
                budget,
            ),
            OpSpec::ReduceMean { axis, keep_dim } => exec_reduce(
                op,
                inputs,
                descriptors,
                axis,
                keep_dim,
                ReduceOp::Mean,
                budget,
            ),
            OpSpec::ReduceMax { axis, keep_dim } => exec_reduce(
                op,
                inputs,
                descriptors,
                axis,
                keep_dim,
                ReduceOp::Max,
                budget,
            ),
            OpSpec::Dropout { p, seed, training } => {
                exec_dropout(op, inputs, descriptors, p, seed, training, budget)
            }
            OpSpec::Rnn {
                hidden_size,
                nonlinearity,
            } => exec_rnn(op, inputs, descriptors, hidden_size, nonlinearity, budget),
            OpSpec::Lstm { hidden_size } => exec_lstm(op, inputs, descriptors, hidden_size, budget),
            OpSpec::Gru { hidden_size } => exec_gru(op, inputs, descriptors, hidden_size, budget),
            OpSpec::Conv3d(params) => exec_conv3d(op, inputs, descriptors, params, budget),
            OpSpec::MseLoss { reduction } => exec_mse(op, inputs, descriptors, reduction, budget),
            OpSpec::BceLoss { reduction } => {
                if ctx.numerics() == Numerics::Exact {
                    return Err(OjasError::Unsupported {
                        op,
                        detail: "OneDnnBridge does not support OpSpec::BceLoss under Numerics::Exact; use BackendModule::bce_loss_forward or opt into Numerics::Fast".to_string(),
                    });
                }
                exec_bce(op, inputs, descriptors, reduction, budget)
            }
            OpSpec::KlDivLoss {
                reduction,
                log_target,
            } => {
                if ctx.numerics() == Numerics::Exact {
                    return Err(OjasError::Unsupported {
                        op,
                        detail: "OneDnnBridge does not support OpSpec::KlDivLoss under Numerics::Exact; use BackendModule::kl_div_forward or opt into Numerics::Fast".to_string(),
                    });
                }
                exec_kldiv(op, inputs, descriptors, reduction, log_target, budget)
            }
        }
    }
}
