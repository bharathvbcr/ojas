//! Gauge-projected attention backward, full-range target-excluded cross-entropy,
//! symmetric per-channel `INT8` linear kernels with `i32` accumulator overflow guards
//! ($K \le 131,071$), and Wanda `2:4` structured-sparse slow-weight compression.

use ojas_core::{
    exp_exact, ln_exact, log1p_exact, log1p_f64, BackendId, Budget, DType, OjasError, Tensor,
};

/// Maximum safe inner dimension $K$ for symmetric `i8 x i8 -> i32` GEMM accumulation
/// without saturation: $\lfloor (2^{31} - 1) / 127^2 \rfloor = 133,128 \implies K_{\max} = 131,071 = 2^{17} - 1$.
pub const I8_ACCUMULATOR_MAX_K: usize = 131_071;

fn shape_err(op: &'static str, detail: impl Into<String>) -> OjasError {
    OjasError::Shape {
        op,
        detail: detail.into(),
    }
}

fn nonfinite_err(op: &'static str) -> OjasError {
    OjasError::NonFinite { op }
}

/// Validates that `k_in <= I8_ACCUMULATOR_MAX_K` so `i8 x i8 -> i32` accumulation
/// can never wrap or saturate `i32::MAX`.
pub fn check_i8_accumulator_bound(op: &'static str, k_in: usize) -> Result<(), OjasError> {
    if k_in > I8_ACCUMULATOR_MAX_K {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!(
                "inner dimension K={k_in} exceeds safe i32 accumulator bound I8_ACCUMULATOR_MAX_K={I8_ACCUMULATOR_MAX_K}"
            ),
        });
    }
    Ok(())
}

/// Full-range target-excluded cross-entropy mean forward + backward (`other_sum` activated
/// whenever `picked == max` across all margins $m \in (0, \infty)$).
///
/// Eliminates the `1.0f32` mantissa absorption window ($m \in [6.0, 20.78]$) where standard
/// `1.0 / sum - 1.0` loses up to 20 bits of precision before `sum == 1.0` collapses.
pub fn cross_entropy_mean_backward_exact_margin(
    logits: &Tensor,
    targets: &Tensor,
    ignore_index: Option<u32>,
    budget: &Budget,
) -> Result<(f32, Tensor), OjasError> {
    const OP: &str = "cross_entropy_mean_backward_exact_margin";
    if logits.dtype() != DType::F32 {
        return Err(OjasError::Dtype {
            op: OP,
            expected: DType::F32,
            got: logits.dtype(),
        });
    }
    if targets.dtype() != DType::U32 {
        return Err(OjasError::Dtype {
            op: OP,
            expected: DType::U32,
            got: targets.dtype(),
        });
    }
    let l_shape = logits.shape();
    if l_shape.len() != 2 {
        return Err(shape_err(OP, "logits must have rank 2 [rows, vocab]"));
    }
    let (rows, vocab) = (l_shape[0], l_shape[1]);
    if targets.shape() != [rows] || vocab == 0 {
        return Err(shape_err(
            OP,
            "targets shape must match [rows] and vocab > 0",
        ));
    }
    let logit_vals = logits.to_f32_vec()?;
    let target_vals = targets.to_u32_vec()?;

    let mut valid_count = 0usize;
    for (r, &t) in target_vals.iter().enumerate() {
        if ignore_index == Some(t) {
            continue;
        }
        if (t as usize) >= vocab {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("target {t} at row {r} exceeds vocab {vocab}"),
            });
        }
        valid_count += 1;
    }
    if valid_count == 0 {
        return Err(nonfinite_err(OP));
    }

    let denom = valid_count as f32;
    let mut grad = vec![0.0f32; rows * vocab];
    let mut total_loss = 0.0f32;

    for r in 0..rows {
        let row = &logit_vals[r * vocab..(r + 1) * vocab];
        if !row.iter().all(|v| v.is_finite()) {
            return Err(nonfinite_err(OP));
        }
        let t = target_vals[r];
        if ignore_index == Some(t) {
            continue;
        }
        let target_col = t as usize;
        let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let picked = row[target_col];
        let g_row = &mut grad[r * vocab..(r + 1) * vocab];

        if picked == max_val && vocab > 1 {
            // Target-excluded summation from 0.0f32: avoids 1.0f32 mantissa absorption across all margins m > 0.
            let mut s_other = 0.0f32;
            for (c, &z) in row.iter().enumerate() {
                if c != target_col {
                    let e = exp_exact(z - max_val);
                    g_row[c] = e;
                    s_other += e;
                }
            }
            if !s_other.is_finite() {
                return Err(nonfinite_err(OP));
            }
            let d = 1.0f32 + s_other;
            for (c, slot) in g_row.iter_mut().enumerate() {
                if c != target_col {
                    *slot = (*slot / d) / denom;
                }
            }
            g_row[target_col] = -(s_other / d) / denom;
            total_loss += if s_other <= 1.0 {
                log1p_exact(s_other)
            } else {
                log1p_f64(f64::from(s_other)) as f32
            };
        } else {
            let mut sum = 0.0f32;
            for (c, &z) in row.iter().enumerate() {
                let e = exp_exact(z - max_val);
                g_row[c] = e;
                sum += e;
            }
            if !(sum.is_finite() && sum > 0.0) {
                return Err(nonfinite_err(OP));
            }
            for slot in g_row.iter_mut() {
                *slot = (*slot / sum) / denom;
            }
            g_row[target_col] -= 1.0 / denom;
            total_loss += max_val + ln_exact(sum) - picked;
        }
    }

    let mean_loss = total_loss / denom;
    if !mean_loss.is_finite() {
        return Err(nonfinite_err(OP));
    }
    let grad_tensor = Tensor::from_f32(&grad, l_shape, budget)?;
    Ok((mean_loss, grad_tensor))
}

/// Gauge-projected causal SDPA backward across all sequence lengths ($T \le 256$ and $T > 256$).
///
/// Computes $\delta_i = \sum_{j \in \text{keys}(i)} P_{ij} dP_{ij}$ directly from the backward's
/// recomputed $P_{ij}$ and $dP_{ij}$ instead of $\langle dO_i, O_i \rangle$, guaranteeing
/// $\sum_j dS_{ij} = 0$ and key-shift gauge invariance $K \leftarrow K + \mathbf{1} c^\top$
/// even when the forward output tensor `O` was rounded to `bf16` or discarded.
pub fn causal_sdpa_backward_gauge_projected(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    lse: &Tensor,
    grad_output: &Tensor,
    window: Option<usize>,
    budget: &Budget,
) -> Result<(Tensor, Tensor, Tensor), OjasError> {
    const OP: &str = "causal_sdpa_backward_gauge_projected";
    let q_shape = q.shape();
    let k_shape = k.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4
        || k_shape.len() != 4
        || v_shape != k_shape
        || grad_output.shape() != q_shape
    {
        return Err(shape_err(OP, "invalid SDPA tensor shapes"));
    }
    let (batch, heads, time, dim) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let kv_heads = k_shape[1];
    if k_shape[0] != batch
        || k_shape[2] != time
        || k_shape[3] != dim
        || kv_heads == 0
        || heads % kv_heads != 0
    {
        return Err(shape_err(
            OP,
            "incompatible GQA head or sequence dimensions",
        ));
    }
    if lse.shape() != [batch, heads, time] {
        return Err(shape_err(OP, "lse shape must be [B, H, T]"));
    }
    if window == Some(0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "window cannot be 0".to_string(),
        });
    }

    let q_vals = q.to_f32_vec()?;
    let k_vals = k.to_f32_vec()?;
    let v_vals = v.to_f32_vec()?;
    let lse_vals = lse.to_f32_vec()?;
    let gy_vals = grad_output.to_f32_vec()?;

    let scale = 1.0f32 / (dim as f32).sqrt();
    let rep = heads / kv_heads;
    let head_stride = time * dim;

    let mut grad_q = vec![0.0f32; q_vals.len()];
    let mut grad_k = vec![0.0f32; k_vals.len()];
    let mut grad_v = vec![0.0f32; v_vals.len()];
    let mut probs = vec![0.0f32; time];
    let mut dprobs = vec![0.0f32; time];

    for b in 0..batch {
        for h in 0..heads {
            let kv_h = h / rep;
            let q_plane = (b * heads + h) * head_stride;
            let kv_plane = (b * kv_heads + kv_h) * head_stride;
            let lse_plane = (b * heads + h) * time;

            for t in 0..time {
                let q_row = &q_vals[q_plane + t * dim..q_plane + (t + 1) * dim];
                let gy_row = &gy_vals[q_plane + t * dim..q_plane + (t + 1) * dim];
                let row_lse = lse_vals[lse_plane + t];
                if !row_lse.is_finite() {
                    return Err(nonfinite_err(OP));
                }
                let start_j = match window {
                    Some(w) => (t + 1).saturating_sub(w),
                    None => 0,
                };
                let keys = start_j..=t;

                // Gauge-projected row baseline: delta = sum_j P_{tj} * dP_{tj}
                let mut delta = 0.0f32;
                for j in keys.clone() {
                    let k_row = &k_vals[kv_plane + j * dim..kv_plane + (j + 1) * dim];
                    let v_row = &v_vals[kv_plane + j * dim..kv_plane + (j + 1) * dim];
                    let score: f32 =
                        q_row.iter().zip(k_row).map(|(&x, &y)| x * y).sum::<f32>() * scale;
                    let p = exp_exact(score - row_lse);
                    let dp: f32 = gy_row.iter().zip(v_row).map(|(&g, &vv)| g * vv).sum();
                    if !(p.is_finite() && dp.is_finite()) {
                        return Err(nonfinite_err(OP));
                    }
                    probs[j] = p;
                    dprobs[j] = dp;
                    delta += p * dp;
                }

                for j in keys {
                    let p = probs[j];
                    let ds = scale * p * (dprobs[j] - delta);
                    let k_row = &k_vals[kv_plane + j * dim..kv_plane + (j + 1) * dim];
                    let gq_row = &mut grad_q[q_plane + t * dim..q_plane + (t + 1) * dim];
                    let gk_row = &mut grad_k[kv_plane + j * dim..kv_plane + (j + 1) * dim];
                    let gv_row = &mut grad_v[kv_plane + j * dim..kv_plane + (j + 1) * dim];
                    for d_idx in 0..dim {
                        gq_row[d_idx] += ds * k_row[d_idx];
                        gk_row[d_idx] += ds * q_row[d_idx];
                        gv_row[d_idx] += p * gy_row[d_idx];
                    }
                }
            }
        }
    }

    Ok((
        Tensor::from_f32(&grad_q, q_shape, budget)?,
        Tensor::from_f32(&grad_k, k_shape, budget)?,
        Tensor::from_f32(&grad_v, v_shape, budget)?,
    ))
}

/// Symmetric per-output-channel `INT8` (`[-127, 127]`) quantized linear weight matrix.
#[derive(Clone, Debug)]
pub struct QuantizedWeightI8 {
    /// N out (`n_out`).
    pub n_out: usize,
    /// K in (`k_in`).
    pub k_in: usize,
    /// Weights i8 (`weights_i8`).
    pub weights_i8: Vec<i8>,
    /// Scales (`scales`).
    pub scales: Vec<f32>,
}

impl QuantizedWeightI8 {
    /// Quantizes a 2D `F32` weight tensor `[n_out, k_in]` into symmetric per-channel `INT8`
    /// after verifying the safe `i32` accumulator bound $K \le 131,071$.
    pub fn quantize(weight: &Tensor, _budget: &Budget) -> Result<Self, OjasError> {
        const OP: &str = "QuantizedWeightI8::quantize";
        if weight.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: weight.dtype(),
            });
        }
        let shape = weight.shape();
        if shape.len() != 2 {
            return Err(shape_err(OP, "weight must have rank 2 [n_out, k_in]"));
        }
        let (n_out, k_in) = (shape[0], shape[1]);
        check_i8_accumulator_bound(OP, k_in)?;
        let vals = weight.to_f32_vec()?;
        if !vals.iter().all(|v| v.is_finite()) {
            return Err(nonfinite_err(OP));
        }

        let mut weights_i8 = Vec::with_capacity(vals.len());
        let mut scales = Vec::with_capacity(n_out);
        for row in vals.chunks_exact(k_in) {
            let abs_max = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if abs_max > 0.0 { abs_max / 127.0 } else { 1.0 };
            scales.push(scale);
            let inv = if abs_max > 0.0 { 127.0 / abs_max } else { 0.0 };
            for &v in row {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                weights_i8.push(q);
            }
        }
        Ok(Self {
            n_out,
            k_in,
            weights_i8,
            scales,
        })
    }

    /// Reconstructs the dequantized `f32` weight matrix `[n_out, k_in]`.
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_out * self.k_in);
        for (r, &scale) in self.scales.iter().enumerate() {
            let row = &self.weights_i8[r * self.k_in..(r + 1) * self.k_in];
            for &q in row {
                out.push((q as f32) * scale);
            }
        }
        out
    }

    /// Executes dynamic per-row `INT8` input quantization + `i8 x i8 -> i32` GEMM accumulation
    /// + `f32` rescaling, enforcing `k_in <= I8_ACCUMULATOR_MAX_K`.
    pub fn linear_i8_forward(&self, input: &Tensor, budget: &Budget) -> Result<Tensor, OjasError> {
        const OP: &str = "QuantizedWeightI8::linear_i8_forward";
        check_i8_accumulator_bound(OP, self.k_in)?;
        let in_shape = input.shape();
        if in_shape.is_empty() || *in_shape.last().unwrap() != self.k_in {
            return Err(shape_err(OP, "input last dimension does not match k_in"));
        }
        let x_vals = input.to_f32_vec()?;
        if !x_vals.iter().all(|v| v.is_finite()) {
            return Err(nonfinite_err(OP));
        }
        let rows = x_vals.len() / self.k_in;
        let mut out = vec![0.0f32; rows * self.n_out];
        let mut x_q = vec![0i8; self.k_in];

        for (r, x_row) in x_vals.chunks_exact(self.k_in).enumerate() {
            let abs_max = x_row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let x_scale = if abs_max > 0.0 { abs_max / 127.0 } else { 0.0 };
            let x_inv = if abs_max > 0.0 { 127.0 / abs_max } else { 0.0 };
            for (dst, &v) in x_q.iter_mut().zip(x_row) {
                *dst = (v * x_inv).round().clamp(-127.0, 127.0) as i8;
            }
            let out_row = &mut out[r * self.n_out..(r + 1) * self.n_out];
            for (o_idx, &w_scale) in self.scales.iter().enumerate() {
                let w_row = &self.weights_i8[o_idx * self.k_in..(o_idx + 1) * self.k_in];
                let mut acc_i32: i32 = 0;
                for (&xq, &wq) in x_q.iter().zip(w_row) {
                    acc_i32 = acc_i32
                        .checked_add((xq as i32) * (wq as i32))
                        .ok_or_else(|| OjasError::Backend {
                            id: BackendId::Cpu,
                            detail: format!("{OP}: i32 accumulator overflow"),
                        })?;
                }
                out_row[o_idx] = (acc_i32 as f32) * (x_scale * w_scale);
            }
        }

        let mut out_shape = in_shape[..in_shape.len() - 1].to_vec();
        out_shape.push(self.n_out);
        Tensor::from_f32(&out, &out_shape, budget)
    }
}

/// Wanda-style activation-weighted `2:4` semi-structured sparse weight matrix (`[n_out, k_in]`).
/// Every 4-element group along `k_in` retains at most 2 non-zero entries.
#[derive(Clone, Debug)]
pub struct Sparse24Weight {
    /// N out (`n_out`).
    pub n_out: usize,
    /// K in (`k_in`).
    pub k_in: usize,
    /// Pruned f32 (`pruned_f32`).
    pub pruned_f32: Vec<f32>,
    /// Mask bits (`mask_bits`).
    pub mask_bits: Vec<u8>,
}

impl Sparse24Weight {
    /// Applies `2:4` structured pruning along `k_in` (requiring `k_in % 4 == 0`),
    /// ranking each 4-tuple by Wanda importance $S_{ij} = |W_{ij}| \cdot \|X_{\cdot, j}\|_2$.
    pub fn prune_24_wanda(weight: &Tensor, act_norms: Option<&[f32]>) -> Result<Self, OjasError> {
        const OP: &str = "Sparse24Weight::prune_24_wanda";
        let shape = weight.shape();
        if shape.len() != 2 {
            return Err(shape_err(OP, "weight must have rank 2 [n_out, k_in]"));
        }
        let (n_out, k_in) = (shape[0], shape[1]);
        if k_in == 0 || k_in % 4 != 0 {
            return Err(shape_err(
                OP,
                "k_in must be a positive multiple of 4 for 2:4 sparsity",
            ));
        }
        if let Some(norms) = act_norms {
            if norms.len() != k_in {
                return Err(shape_err(OP, "act_norms length must equal k_in"));
            }
        }
        let vals = weight.to_f32_vec()?;
        if !vals.iter().all(|v| v.is_finite()) {
            return Err(nonfinite_err(OP));
        }

        let mut pruned_f32 = vec![0.0f32; vals.len()];
        let groups_per_row = k_in / 4;
        let mut mask_bits = vec![0u8; n_out * groups_per_row];

        for r in 0..n_out {
            let row = &vals[r * k_in..(r + 1) * k_in];
            let dst_row = &mut pruned_f32[r * k_in..(r + 1) * k_in];
            for g in 0..groups_per_row {
                let base = g * 4;
                let mut scores: [(f32, usize); 4] = std::array::from_fn(|lane| {
                    let act = act_norms.map_or(1.0, |n| n[base + lane].abs().max(1e-6));
                    (row[base + lane].abs() * act, lane)
                });
                // Sort descending by Wanda score; tie-break deterministically by lower lane index.
                scores.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                });
                let keep0 = scores[0].1;
                let keep1 = scores[1].1;
                dst_row[base + keep0] = row[base + keep0];
                dst_row[base + keep1] = row[base + keep1];
                mask_bits[r * groups_per_row + g] = (1u8 << keep0) | (1u8 << keep1);
            }
        }

        Ok(Self {
            n_out,
            k_in,
            pruned_f32,
            mask_bits,
        })
    }

    /// Verifies that every 4-element block has at most 2 non-zero entries and returns the zero fraction.
    pub fn verify_24_invariant(&self) -> bool {
        // The remainder of a length that is not a multiple of 4 is ignored, as
        // `chunks_exact` ignored it.
        let (blocks, _remainder) = self.pruned_f32.as_chunks::<4>();
        blocks
            .iter()
            .all(|block| block.iter().filter(|&&v| v != 0.0).count() <= 2)
    }

    /// Executes `2:4` semi-structured linear forward (`input @ pruned_f32^T`).
    pub fn linear_24_forward(&self, input: &Tensor, budget: &Budget) -> Result<Tensor, OjasError> {
        let w_tensor = Tensor::from_f32(&self.pruned_f32, &[self.n_out, self.k_in], budget)?;
        let cpu = crate::CpuBackend::new(budget.clone());
        ojas_core::BackendModule::linear_forward(&cpu, input, &w_tensor)
    }

    /// Quantizes the `2:4`-pruned slow weights into symmetric per-channel `INT8`
    /// (`prune-then-quantize` pipeline for sleep consolidation).
    pub fn quantize_i8(&self, budget: &Budget) -> Result<QuantizedWeightI8, OjasError> {
        let w_tensor = Tensor::from_f32(&self.pruned_f32, &[self.n_out, self.k_in], budget)?;
        QuantizedWeightI8::quantize(&w_tensor, budget)
    }
}

/// Fused quantized linear forward on CPU (`y = input @ dequant(weight)^T`) across any
/// [`ojas_core::QuantScheme`] (`Affine`, `GgufQ4K`, `GgufQ6K`, `Int8PerChannel`).
///
/// Dequantizes one output row at a time into a `[cols]` tile buffer, never materializing a full
/// `[rows, cols]` weight matrix. Deterministic (`Numerics::Exact`): inner dot products accumulate
/// strictly in ascending column order `0..cols` in `f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_quant_forward_cpu(
    op: &'static str,
    budget: &Budget,
    input: &Tensor,
    packed: &Tensor,
    scales: Option<&Tensor>,
    biases: Option<&Tensor>,
    scheme: ojas_core::QuantScheme,
    rows: usize,
    cols: usize,
) -> Result<Tensor, OjasError> {
    let dims = ojas_core::shapes::linear_quant_forward_dims(
        input, packed, scales, biases, scheme, rows, cols,
    )?;
    let in_rows = dims.linear.rows;
    let out_shape = dims.linear.out_shape;

    // Read input into f32 rows (checking finiteness before allocating output).
    let in_f32: Vec<f32> = match input.dtype() {
        DType::F32 => {
            let s = input.f32_slice()?;
            if !s.iter().all(|v| v.is_finite()) {
                return Err(nonfinite_err(op));
            }
            s.to_vec()
        }
        DType::Bf16 => {
            let s = input.bf16_slice()?;
            let mut v = Vec::with_capacity(s.len());
            for &b in s {
                let f = ojas_core::bf16_to_f32(b);
                if !f.is_finite() {
                    return Err(nonfinite_err(op));
                }
                v.push(f);
            }
            v
        }
        got => {
            return Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got,
            })
        }
    };
    let packed_slice = packed.u32_slice()?;

    let mut out = Tensor::zeros(&out_shape, DType::F32, budget)?;
    let out_slice = out.f32_slice_mut()?;
    let mut w_row = vec![0.0f32; cols];
    for o in 0..rows {
        ojas_core::dequantize_scheme_row_f32(
            op,
            scheme,
            cols,
            packed_slice,
            scales,
            biases,
            o,
            &mut w_row,
        )?;
        for m in 0..in_rows {
            let x_row = &in_f32[m * cols..(m + 1) * cols];
            let mut acc = 0.0f32;
            for k in 0..cols {
                acc += x_row[k] * w_row[k];
            }
            if !acc.is_finite() {
                return Err(nonfinite_err(op));
            }
            out_slice[m * rows + o] = acc;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weight(pruned_f32: Vec<f32>) -> Sparse24Weight {
        Sparse24Weight {
            n_out: 1,
            k_in: pruned_f32.len(),
            pruned_f32,
            mask_bits: Vec::new(),
        }
    }

    #[test]
    fn verify_24_invariant_checks_each_block_of_four_and_ignores_a_short_tail() {
        assert!(weight(vec![1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]).verify_24_invariant());
        assert!(!weight(vec![1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0]).verify_24_invariant());
        // Three non-zeros in the tail of 3 values form no block: not checked.
        assert!(weight(vec![1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 3.0]).verify_24_invariant());
        assert!(weight(Vec::new()).verify_24_invariant());
    }

    #[test]
    fn exact_margin_cross_entropy_uses_ojas_core_exact_math() {
        let budget = Budget::new(1 << 20);
        // Row 0: picked == max_val with s_other <= 1.0 (exercises exp_exact + log1p_exact).
        // Row 1: picked == max_val with tied logits and s_other == 2.0 > 1.0 (exercises exp_exact + log1p_f64).
        // Row 2: picked < max_val (exercises exp_exact + ln_exact).
        let logits_vals = [
            12.0f32, 0.0, -3.5, // row 0: target = 0
            0.0, 0.0, 0.0, // row 1: target = 1 (s_other = 2.0)
            -1.0, 2.5, 0.5, // row 2: target = 2
        ];
        let targets_vals = [0u32, 1, 2];
        let logits = Tensor::from_f32(&logits_vals, &[3, 3], &budget).unwrap();
        let targets = Tensor::from_u32(&targets_vals, &[3], &budget).unwrap();

        let (loss, grad) =
            cross_entropy_mean_backward_exact_margin(&logits, &targets, None, &budget).unwrap();

        let s0 = exp_exact(0.0 - 12.0) + exp_exact(-3.5 - 12.0);
        let l0 = log1p_exact(s0);
        let s1 = exp_exact(0.0) + exp_exact(0.0);
        let l1 = log1p_f64(f64::from(s1)) as f32;
        let sum2 = exp_exact(-1.0 - 2.5) + exp_exact(0.0) + exp_exact(0.5 - 2.5);
        let l2 = 2.5 + ln_exact(sum2) - 0.5;
        let expected_loss = ((l0 + l1) + l2) / 3.0;
        assert_eq!(loss.to_bits(), expected_loss.to_bits());

        let g = grad.to_f32_vec().unwrap();
        let d0 = 1.0f32 + s0;
        assert_eq!(g[0].to_bits(), (-(s0 / d0) / 3.0).to_bits());
        assert_eq!(g[1].to_bits(), ((exp_exact(-12.0) / d0) / 3.0).to_bits());
        assert_eq!(g[2].to_bits(), ((exp_exact(-15.5) / d0) / 3.0).to_bits());
    }

    #[test]
    fn causal_sdpa_backward_gauge_projected_uses_exp_exact() {
        let budget = Budget::new(1 << 20);
        let q = Tensor::from_f32(&[0.5, -0.25, 1.0, 0.75], &[1, 1, 2, 2], &budget).unwrap();
        let k = Tensor::from_f32(&[-0.5, 0.25, 0.75, -1.0], &[1, 1, 2, 2], &budget).unwrap();
        let v = Tensor::from_f32(&[1.0, 0.5, -0.5, 1.5], &[1, 1, 2, 2], &budget).unwrap();
        let gy = Tensor::from_f32(&[0.25, -0.75, 0.5, 0.25], &[1, 1, 2, 2], &budget).unwrap();

        let scale = 1.0f32 / 2.0f32.sqrt();
        let s00 = (0.5 * -0.5 + (-0.25) * 0.25) * scale;
        let s10 = (1.0 * -0.5 + 0.75 * 0.25) * scale;
        let s11 = (1.0 * 0.75 - 0.75) * scale;
        let m1 = s10.max(s11);
        let lse0 = s00;
        let lse1 = m1 + ln_exact(exp_exact(s10 - m1) + exp_exact(s11 - m1));
        let lse = Tensor::from_f32(&[lse0, lse1], &[1, 1, 2], &budget).unwrap();

        let (_gq, _gk, gv) =
            causal_sdpa_backward_gauge_projected(&q, &k, &v, &lse, &gy, None, &budget).unwrap();
        let gv_vals = gv.to_f32_vec().unwrap();

        let p00 = exp_exact(s00 - lse0);
        let p10 = exp_exact(s10 - lse1);
        let p11 = exp_exact(s11 - lse1);
        let want_gv0_0 = p00 * 0.25 + p10 * 0.5;
        let want_gv0_1 = p00 * (-0.75) + p10 * 0.25;
        let want_gv1_0 = p11 * 0.5;
        let want_gv1_1 = p11 * 0.25;
        assert_eq!(gv_vals[0].to_bits(), want_gv0_0.to_bits());
        assert_eq!(gv_vals[1].to_bits(), want_gv0_1.to_bits());
        assert_eq!(gv_vals[2].to_bits(), want_gv1_0.to_bits());
        assert_eq!(gv_vals[3].to_bits(), want_gv1_1.to_bits());
    }
}
