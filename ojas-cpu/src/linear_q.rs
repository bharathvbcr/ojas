//! Fused affine-quantised linear forward and backward-input on the CPU.
//!
//! Dequantises one `group_size = 64` K-block at a time into an L1-resident
//! stack buffer (`[f32; 64]`, 256 bytes) during the dot product instead of
//! materialising a full `[out, in]` bf16 weight matrix.
//!
//! Each dequantised weight reproduces [`ojas_core::dequantize_affine_bf16_tensors`]
//! bit for bit: `bf16(flush(fma(flush(scale), code, flush(bias))))` widened back
//! to `f32`, refusing any non-finite scale, bias, or overflowing affine map with
//! [`OjasError::NonFinite`].
//!
//! Reductions walk strictly ascending (`k = 0..in_features` for forward,
//! `n = 0..out_features` for backward-input) without splitting a reduction axis
//! across threads:
//! - Under [`Numerics::Exact`], accumulation is `acc + a * b` (no FMA), so every
//!   output is bit-identical to `dequant_affine_bf16` followed by
//!   `linear_forward` / `linear_backward_input` at any thread count.
//! - Under [`Numerics::Fast`], accumulation uses `mul_add` where the target has
//!   hardware FMA (`aarch64` or `target_feature = "fma"`) and `acc + a * b`
//!   elsewhere, matching `gemm.rs` and remaining independent of thread count.

use ojas_core::shapes::LinearQDims;
use ojas_core::{
    bf16_to_f32, f32_to_bf16, AffineBits, AffineSpec, Numerics, OjasError, AFFINE_GROUP_SIZE,
};

use crate::pool::{scoped, Exec};

/// Apple-GPU subnormal flush matching `ojas-core/src/quant.rs`.
#[inline]
fn flush_subnormal(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0f32.copysign(x)
    } else {
        x
    }
}

#[inline]
fn bf16_is_finite(bits: u16) -> bool {
    bits & 0x7F80 != 0x7F80
}

/// One multiply-accumulate step: exact (`acc + a * b`) or fast (hardware FMA
/// when present, else `acc + a * b`, matching `gemm.rs`).
#[inline]
fn mac_step<const FAST: bool>(acc: f32, a: f32, b: f32) -> f32 {
    if FAST {
        #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
        {
            a.mul_add(b, acc)
        }
        #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
        {
            acc + a * b
        }
    } else {
        acc + a * b
    }
}

/// Dequantise one `AFFINE_GROUP_SIZE` (64) weight group into `dst`, widening
/// each bf16 value to f32. Any non-finite scale, bias, or affine overflow
/// returns `Err(OjasError::NonFinite { op })`.
#[inline]
fn dequant_group(
    op: &'static str,
    bits: AffineBits,
    words: &[u32],
    scale_bits: u16,
    bias_bits: u16,
    dst: &mut [f32; AFFINE_GROUP_SIZE],
) -> Result<(), OjasError> {
    let scale = flush_subnormal(bf16_to_f32(scale_bits));
    let bias = flush_subnormal(bf16_to_f32(bias_bits));
    if !scale.is_finite() || !bias.is_finite() {
        return Err(OjasError::NonFinite { op });
    }
    match bits {
        AffineBits::Q4 => {
            for (w_idx, &word) in words.iter().enumerate() {
                let base = w_idx * 8;
                for lane in 0..8usize {
                    let code = ((word >> (4 * lane as u32)) & 0xFu32) as f32;
                    let r = flush_subnormal(scale.mul_add(code, bias));
                    if !r.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                    let bf = f32_to_bf16(r);
                    if !bf16_is_finite(bf) {
                        return Err(OjasError::NonFinite { op });
                    }
                    dst[base + lane] = bf16_to_f32(bf);
                }
            }
        }
        AffineBits::Q8 => {
            for (w_idx, &word) in words.iter().enumerate() {
                let base = w_idx * 4;
                for lane in 0..4usize {
                    let code = ((word >> (8 * lane as u32)) & 0xFFu32) as f32;
                    let r = flush_subnormal(scale.mul_add(code, bias));
                    if !r.is_finite() {
                        return Err(OjasError::NonFinite { op });
                    }
                    let bf = f32_to_bf16(r);
                    if !bf16_is_finite(bf) {
                        return Err(OjasError::NonFinite { op });
                    }
                    dst[base + lane] = bf16_to_f32(bf);
                }
            }
        }
    }
    Ok(())
}

/// Fused `y [rows, out] = x [rows, in] @ dequant(packed, scales, biases)^T`.
///
/// Allocates no `[out, in]` buffer; dequantises 64-element groups on the stack.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q_forward(
    op: &'static str,
    exec: Exec<'_>,
    x: &[f32],
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    spec: AffineSpec,
    dims: &LinearQDims,
    y: &mut [f32],
) -> Result<(), OjasError> {
    match exec.numerics {
        Numerics::Exact => {
            linear_q_forward_impl::<false>(op, exec, x, packed, scales, biases, spec, dims, y)
        }
        Numerics::Fast => {
            linear_q_forward_impl::<true>(op, exec, x, packed, scales, biases, spec, dims, y)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_q_forward_impl<const FAST: bool>(
    op: &'static str,
    exec: Exec<'_>,
    x: &[f32],
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    spec: AffineSpec,
    dims: &LinearQDims,
    y: &mut [f32],
) -> Result<(), OjasError> {
    let rows = dims.linear.rows;
    let kin = dims.linear.in_features;
    let nout = dims.linear.out_features;
    let groups = dims.affine.groups;
    let words_per_row = dims.affine.words;
    let wpg = spec.words_per_group();
    let bits = spec.bits();

    if rows == 1 {
        // Single-row GEMV: split output channels across workers, never splitting K.
        let n_block = nout.div_ceil(exec.pool.threads().max(1)).max(16);
        scoped::fill(exec, y, n_block, |blk, y_slice| {
            let n0 = blk * n_block;
            let mut w_tile = [0.0f32; AFFINE_GROUP_SIZE];
            for (dn, dst) in y_slice.iter_mut().enumerate() {
                let n = n0 + dn;
                let w_row = &packed[n * words_per_row..(n + 1) * words_per_row];
                let s_row = &scales[n * groups..(n + 1) * groups];
                let b_row = &biases[n * groups..(n + 1) * groups];
                let mut acc = 0.0f32;
                for g in 0..groups {
                    dequant_group(
                        op,
                        bits,
                        &w_row[g * wpg..(g + 1) * wpg],
                        s_row[g],
                        b_row[g],
                        &mut w_tile,
                    )?;
                    let x_grp = &x[g * AFFINE_GROUP_SIZE..(g + 1) * AFFINE_GROUP_SIZE];
                    for j in 0..AFFINE_GROUP_SIZE {
                        acc = mac_step::<FAST>(acc, x_grp[j], w_tile[j]);
                    }
                }
                *dst = acc;
            }
            Ok(())
        })?;
        return Ok(());
    }

    // Multi-row: split whole output rows across workers; within each worker,
    // dequantise each (n, g) block once and reuse across up to MR rows.
    const MR: usize = 4;
    scoped::rows_into(exec, y, rows, nout, |row_range, y_chunk| {
        let m_count = row_range.len();
        let mut w_tile = [0.0f32; AFFINE_GROUP_SIZE];
        let mut m0 = 0usize;
        while m0 < m_count {
            let m_len = (m_count - m0).min(MR);
            let x_base = (row_range.start + m0) * kin;
            let y_base = m0 * nout;
            for n in 0..nout {
                let w_row = &packed[n * words_per_row..(n + 1) * words_per_row];
                let s_row = &scales[n * groups..(n + 1) * groups];
                let b_row = &biases[n * groups..(n + 1) * groups];
                let mut acc = [0.0f32; MR];
                for g in 0..groups {
                    dequant_group(
                        op,
                        bits,
                        &w_row[g * wpg..(g + 1) * wpg],
                        s_row[g],
                        b_row[g],
                        &mut w_tile,
                    )?;
                    let k0 = g * AFFINE_GROUP_SIZE;
                    for dm in 0..m_len {
                        let x_grp = &x[x_base + dm * kin + k0..][..AFFINE_GROUP_SIZE];
                        let mut a = acc[dm];
                        for j in 0..AFFINE_GROUP_SIZE {
                            a = mac_step::<FAST>(a, x_grp[j], w_tile[j]);
                        }
                        acc[dm] = a;
                    }
                }
                for (dm, &val) in acc[..m_len].iter().enumerate() {
                    y_chunk[y_base + dm * nout + n] = val;
                }
            }
            m0 += m_len;
        }
        Ok(())
    })?;
    Ok(())
}

/// Fused `dx [rows, in] = grad_output [rows, out] @ dequant(packed, scales, biases)`.
///
/// Walks `n = 0..out` in strictly ascending order per 64-element K-group,
/// dequantising one 64-element block at a time on the stack.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q_backward_input(
    op: &'static str,
    exec: Exec<'_>,
    grad_output: &[f32],
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    spec: AffineSpec,
    dims: &LinearQDims,
    grad_x: &mut [f32],
) -> Result<(), OjasError> {
    match exec.numerics {
        Numerics::Exact => linear_q_backward_input_impl::<false>(
            op,
            exec,
            grad_output,
            packed,
            scales,
            biases,
            spec,
            dims,
            grad_x,
        ),
        Numerics::Fast => linear_q_backward_input_impl::<true>(
            op,
            exec,
            grad_output,
            packed,
            scales,
            biases,
            spec,
            dims,
            grad_x,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_q_backward_input_impl<const FAST: bool>(
    op: &'static str,
    exec: Exec<'_>,
    grad_output: &[f32],
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    spec: AffineSpec,
    dims: &LinearQDims,
    grad_x: &mut [f32],
) -> Result<(), OjasError> {
    let rows = dims.linear.rows;
    let kin = dims.linear.in_features;
    let nout = dims.linear.out_features;
    let groups = dims.affine.groups;
    let words_per_row = dims.affine.words;
    let wpg = spec.words_per_group();
    let bits = spec.bits();

    if rows == 1 {
        // Single-row: split K-groups across workers, never splitting N.
        let g_per_blk = groups.div_ceil(exec.pool.threads().max(1)).max(1);
        let elems_per_blk = g_per_blk * AFFINE_GROUP_SIZE;
        scoped::fill(exec, grad_x, elems_per_blk, |blk, dx_slice| {
            let g0 = blk * g_per_blk;
            let g_count = dx_slice.len() / AFFINE_GROUP_SIZE;
            let mut w_tile = [0.0f32; AFFINE_GROUP_SIZE];
            for dg in 0..g_count {
                let g = g0 + dg;
                let dst = &mut dx_slice[dg * AFFINE_GROUP_SIZE..(dg + 1) * AFFINE_GROUP_SIZE];
                dst.fill(0.0);
                for (n, &gy_n) in grad_output.iter().enumerate() {
                    let w_off = n * words_per_row + g * wpg;
                    let s_idx = n * groups + g;
                    dequant_group(
                        op,
                        bits,
                        &packed[w_off..w_off + wpg],
                        scales[s_idx],
                        biases[s_idx],
                        &mut w_tile,
                    )?;
                    for j in 0..AFFINE_GROUP_SIZE {
                        dst[j] = mac_step::<FAST>(dst[j], gy_n, w_tile[j]);
                    }
                }
            }
            Ok(())
        })?;
        return Ok(());
    }

    // Multi-row: split whole output rows across workers; within each worker,
    // process one K-group at a time and walk n = 0..nout ascending, reusing
    // each dequantised 64-element weight block across all rows in the chunk.
    scoped::rows_into(exec, grad_x, rows, kin, |row_range, dx_chunk| {
        dx_chunk.fill(0.0);
        let m_count = row_range.len();
        let mut w_tile = [0.0f32; AFFINE_GROUP_SIZE];
        for g in 0..groups {
            let k0 = g * AFFINE_GROUP_SIZE;
            for n in 0..nout {
                let w_off = n * words_per_row + g * wpg;
                let s_idx = n * groups + g;
                dequant_group(
                    op,
                    bits,
                    &packed[w_off..w_off + wpg],
                    scales[s_idx],
                    biases[s_idx],
                    &mut w_tile,
                )?;
                for dm in 0..m_count {
                    let gy_mn = grad_output[(row_range.start + dm) * nout + n];
                    let dst = &mut dx_chunk[dm * kin + k0..][..AFFINE_GROUP_SIZE];
                    for j in 0..AFFINE_GROUP_SIZE {
                        dst[j] = mac_step::<FAST>(dst[j], gy_mn, w_tile[j]);
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use ojas_core::{
        f32_to_bf16, quantize_affine, AffineSpec, BackendModule, Budget, Numerics, OjasError,
        Tensor,
    };

    use crate::CpuBackend;

    fn seeded(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    #[test]
    fn exact_matches_unfused_bitwise_for_q4_and_q8_single_and_multi_row() {
        for spec in [AffineSpec::q4(), AffineSpec::q8()] {
            for (rows, kin, nout) in [(1, 64, 17), (5, 128, 33), (9, 192, 64)] {
                let cpu = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
                let b = cpu.budget();
                let w_bf: Vec<u16> = seeded(42, nout * kin, 1.5)
                    .into_iter()
                    .map(f32_to_bf16)
                    .collect();
                let w_t = Tensor::from_bf16_bits(&w_bf, &[nout, kin], b).unwrap();
                let q = quantize_affine(&w_t, spec, b).unwrap();

                let x = Tensor::from_f32(&seeded(7, rows * kin, 1.0), &[rows, kin], b).unwrap();
                let gy = Tensor::from_f32(&seeded(13, rows * nout, 1.0), &[rows, nout], b).unwrap();

                let w_dense = cpu
                    .dequant_affine_bf16(q.packed(), q.scales(), q.biases(), spec)
                    .unwrap();
                let y_ref = cpu.linear_forward(&x, &w_dense).unwrap();
                let dx_ref = cpu.linear_backward_input(&x, &w_dense, &gy).unwrap();

                let y_fused = cpu
                    .linear_q_forward(&x, q.packed(), q.scales(), q.biases(), spec)
                    .unwrap();
                let dx_fused = cpu
                    .linear_q_backward_input(&x, q.packed(), q.scales(), q.biases(), spec, &gy)
                    .unwrap();

                assert_eq!(
                    bits(&y_fused),
                    bits(&y_ref),
                    "fwd {spec:?} ({rows},{kin},{nout})"
                );
                assert_eq!(
                    bits(&dx_fused),
                    bits(&dx_ref),
                    "bwd {spec:?} ({rows},{kin},{nout})"
                );
            }
        }
    }

    #[test]
    fn thread_count_does_not_change_a_bit_in_exact_or_fast() {
        for numerics in [Numerics::Exact, Numerics::Fast] {
            for spec in [AffineSpec::q4(), AffineSpec::q8()] {
                let b = Budget::new(1 << 26);
                let (rows, kin, nout) = (7, 192, 96);
                let w_bf: Vec<u16> = seeded(99, nout * kin, 1.2)
                    .into_iter()
                    .map(f32_to_bf16)
                    .collect();
                let w_t = Tensor::from_bf16_bits(&w_bf, &[nout, kin], &b).unwrap();
                let q = quantize_affine(&w_t, spec, &b).unwrap();
                let x = Tensor::from_f32(&seeded(101, rows * kin, 1.0), &[rows, kin], &b).unwrap();
                let gy =
                    Tensor::from_f32(&seeded(102, rows * nout, 1.0), &[rows, nout], &b).unwrap();

                let c1 = CpuBackend::with_threads(b.clone(), 1)
                    .unwrap()
                    .with_numerics(numerics);
                let c4 = CpuBackend::with_threads(b.clone(), 4)
                    .unwrap()
                    .with_numerics(numerics);

                let y1 = c1
                    .linear_q_forward(&x, q.packed(), q.scales(), q.biases(), spec)
                    .unwrap();
                let y4 = c4
                    .linear_q_forward(&x, q.packed(), q.scales(), q.biases(), spec)
                    .unwrap();
                assert_eq!(bits(&y1), bits(&y4), "fwd {numerics:?} {spec:?}");

                let dx1 = c1
                    .linear_q_backward_input(&x, q.packed(), q.scales(), q.biases(), spec, &gy)
                    .unwrap();
                let dx4 = c4
                    .linear_q_backward_input(&x, q.packed(), q.scales(), q.biases(), spec, &gy)
                    .unwrap();
                assert_eq!(bits(&dx1), bits(&dx4), "bwd {numerics:?} {spec:?}");
            }
        }
    }

    #[test]
    fn tight_budget_proves_no_full_bf16_weight_allocation() {
        let spec = AffineSpec::q4();
        let (rows, kin, nout) = (2, 256, 512);
        // Full bf16 weight would be 512 * 256 * 2 = 262_144 bytes.
        // Forward output is 2 * 512 * 4 = 4_096 bytes; backward output is 2 * 256 * 4 = 2_048 bytes.
        let setup_budget = Budget::new(1 << 24);
        let w_bf: Vec<u16> = seeded(55, nout * kin, 1.0)
            .into_iter()
            .map(f32_to_bf16)
            .collect();
        let w_t = Tensor::from_bf16_bits(&w_bf, &[nout, kin], &setup_budget).unwrap();
        let q = quantize_affine(&w_t, spec, &setup_budget).unwrap();
        let x =
            Tensor::from_f32(&seeded(56, rows * kin, 1.0), &[rows, kin], &setup_budget).unwrap();
        let gy =
            Tensor::from_f32(&seeded(57, rows * nout, 1.0), &[rows, nout], &setup_budget).unwrap();

        // Tight budget: enough for the output tensor (16 KiB), far below the 256 KiB BF16 weight.
        let tight = CpuBackend::new(Budget::new(16 * 1024));
        assert!(
            matches!(
                tight.dequant_affine_bf16(q.packed(), q.scales(), q.biases(), spec),
                Err(OjasError::CapacityExceeded { .. })
            ),
            "unfused dequant must exceed the tight budget"
        );
        let y = tight
            .linear_q_forward(&x, q.packed(), q.scales(), q.biases(), spec)
            .expect("fused forward must fit without allocating [out, in] bf16");
        assert_eq!(y.shape(), &[rows, nout]);
        drop(y);

        let dx = tight
            .linear_q_backward_input(&x, q.packed(), q.scales(), q.biases(), spec, &gy)
            .expect("fused backward must fit without allocating [out, in] bf16");
        assert_eq!(dx.shape(), &[rows, kin]);
    }

    #[test]
    fn non_finite_scale_bias_or_overflow_is_reported_immediately() {
        let cpu = CpuBackend::new(Budget::new(1 << 22));
        let b = cpu.budget();
        let spec = AffineSpec::q8();
        let x = Tensor::from_f32(&[0.0f32; 2 * 64], &[2, 64], b).unwrap();
        let gy = Tensor::from_f32(&[0.0f32; 2], &[2, 1], b).unwrap();
        let packed = Tensor::from_u32(&[0x0302_0100u32; 16], &[1, 16], b).unwrap();

        // Case 1: NaN scale (even with all-zero x and gy).
        let nan_s = Tensor::from_bf16_bits(&[0x7FC0], &[1, 1], b).unwrap();
        let zero_b = Tensor::from_bf16_bits(&[0x0000], &[1, 1], b).unwrap();
        assert!(matches!(
            cpu.linear_q_forward(&x, &packed, &nan_s, &zero_b, spec),
            Err(OjasError::NonFinite {
                op: "linear_q_forward"
            })
        ));
        assert!(matches!(
            cpu.linear_q_backward_input(&x, &packed, &nan_s, &zero_b, spec, &gy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));

        // Case 2: Infinite bias.
        let one_s = Tensor::from_bf16_bits(&[0x3F80], &[1, 1], b).unwrap();
        let inf_b = Tensor::from_bf16_bits(&[0x7F80], &[1, 1], b).unwrap();
        assert!(matches!(
            cpu.linear_q_forward(&x, &packed, &one_s, &inf_b, spec),
            Err(OjasError::NonFinite {
                op: "linear_q_forward"
            })
        ));
        assert!(matches!(
            cpu.linear_q_backward_input(&x, &packed, &one_s, &inf_b, spec, &gy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));

        // Case 3: Finite scale and bias whose affine map overflows bf16.
        let max_s = Tensor::from_bf16_bits(&[0x7F7F], &[1, 1], b).unwrap();
        let max_b = Tensor::from_bf16_bits(&[0x7F7F], &[1, 1], b).unwrap();
        assert!(matches!(
            cpu.linear_q_forward(&x, &packed, &max_s, &max_b, spec),
            Err(OjasError::NonFinite {
                op: "linear_q_forward"
            })
        ));
        assert!(matches!(
            cpu.linear_q_backward_input(&x, &packed, &max_s, &max_b, spec, &gy),
            Err(OjasError::NonFinite {
                op: "linear_q_backward_input"
            })
        ));
    }
}
