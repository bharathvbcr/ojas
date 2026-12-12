//! Integration and finite-difference gradcheck tests for:
//! 1. Extended `DType` / `HostData` (`F64`, `I32`, `I64`, `U8`, `Bool`, `F16` accessors)
//! 2. `F16` compute on `CpuBackend` (`fill`, `linear_*`, `matmul_*`, non-finite & budget checks)
//! 3. `Tensor::contiguous` materialization & non-contiguous views in ops
//! 4. Broadcastable binary ops (`mul_*`, `residual_add_*`, `Tape::mul`, `Tape::add`)
//! 5. New `BackendFloat`/`BackendModule` ops (`matmul`, `conv3d`, `bce_loss`, `kl_div_loss`,
//!    plus `sum`/`mean`/`dropout`/`mse_loss`) and `RnnCell`, `LstmCell`, `GruCell`
//! 6. `Tape::backward_with_grad` + `CustomOp` / `Tape::custom_fn` VJP hooks.

use ojas_autograd::{central_diff, gradients_match, CustomOp, GruCell, LstmCell, RnnCell, Tape};
use ojas_core::{
    f16_to_f32, f32_to_f16, Backend, BackendFloat, BackendModule, Budget, Conv3dParams, DType,
    Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;

fn cpu(bytes: u64) -> CpuBackend {
    CpuBackend::new(Budget::new(bytes)).with_numerics(Numerics::Exact)
}

#[test]
fn dtype_and_host_data_cover_all_nine_types_and_preserve_v1_tags() -> Result<(), OjasError> {
    assert_eq!(DType::F32.tag(), 0);
    assert_eq!(DType::Bf16.tag(), 1);
    assert_eq!(DType::F16.tag(), 2);
    assert_eq!(DType::U32.tag(), 3);
    for dt in [
        DType::F32,
        DType::Bf16,
        DType::F16,
        DType::U32,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::Bool,
    ] {
        assert_eq!(DType::from_tag(dt.tag())?, dt);
    }

    let b = Budget::new(1 << 20);
    let tf64 = Tensor::from_f64(&[1.25, -2.5], &[2], &b)?;
    assert_eq!(tf64.dtype(), DType::F64);
    assert_eq!(tf64.f64_slice()?, &[1.25, -2.5]);

    let ti32 = Tensor::from_i32(&[-7, 0, 42], &[3], &b)?;
    assert_eq!(ti32.i32_slice()?, &[-7, 0, 42]);

    let ti64 = Tensor::from_i64(&[-1_000_000_000_000, 99], &[2], &b)?;
    assert_eq!(ti64.i64_slice()?, &[-1_000_000_000_000, 99]);

    let tu8 = Tensor::from_u8(&[0, 128, 255], &[3], &b)?;
    assert_eq!(tu8.u8_slice()?, &[0, 128, 255]);

    let tbool = Tensor::from_bool(&[false, true, false], &[3], &b)?;
    assert_eq!(tbool.bool_slice()?, &[false, true, false]);

    let bits = [f32_to_f16(1.5), f32_to_f16(-0.25)];
    let tf16 = Tensor::from_f16_bits(&bits, &[2], &b)?;
    assert_eq!(tf16.f16_slice()?, &bits);
    assert_eq!(f16_to_f32(bits[0]), 1.5);
    assert_eq!(f16_to_f32(bits[1]), -0.25);

    // Tensor::ones for all new dtypes
    assert_eq!(
        Tensor::ones(&[2], DType::F64, &b)?.f64_slice()?,
        &[1.0, 1.0]
    );
    assert_eq!(Tensor::ones(&[2], DType::I32, &b)?.i32_slice()?, &[1, 1]);
    assert_eq!(Tensor::ones(&[2], DType::I64, &b)?.i64_slice()?, &[1, 1]);
    assert_eq!(Tensor::ones(&[2], DType::U8, &b)?.u8_slice()?, &[1, 1]);
    assert_eq!(
        Tensor::ones(&[2], DType::Bool, &b)?.bool_slice()?,
        &[true, true]
    );
    Ok(())
}

#[test]
fn contiguous_materializes_strided_views_and_charges_budget() -> Result<(), OjasError> {
    let b = Budget::new(1 << 20);
    let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &b)?;
    // Transpose via view: shape [3, 2], strides [1, 3]
    let t_view = base.view(&[3, 2], &[1, 3], 0)?;
    assert!(!t_view.is_contiguous()?);
    assert!(t_view.f32_slice().is_err());

    let before = b.live_bytes()?;
    let packed = t_view.contiguous(&b)?;
    assert!(packed.is_contiguous()?);
    assert_eq!(packed.shape(), &[3, 2]);
    assert_eq!(packed.f32_slice()?, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    assert_eq!(b.live_bytes()? - before, (6 * 4) as u64);

    // Tight budget refuses materialization cleanly.
    let tiny = Budget::new(16);
    assert!(matches!(
        t_view.contiguous(&tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));

    // Existing binary ops still refuse strided views until materialized via `.contiguous()`,
    // while `matmul_forward` materializes strided host views directly.
    let be = cpu(1 << 20);
    assert!(matches!(
        be.residual_add_forward(&t_view, &packed),
        Err(OjasError::Shape { .. })
    ));
    let t_contig = t_view.contiguous(be.budget())?;
    let y = be.residual_add_forward(&t_contig, &packed)?;
    assert_eq!(y.to_f32_vec()?, vec![2.0, 8.0, 4.0, 10.0, 6.0, 12.0]);

    let rhs = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], be.budget())?;
    let mm = be.matmul_forward(&t_view, &rhs)?;
    assert_eq!(mm.to_f32_vec()?, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    Ok(())
}

#[test]
fn f16_compute_on_cpu_matches_widened_f32_and_checks_budget_and_finiteness() -> Result<(), OjasError>
{
    let be = cpu(1 << 20);
    let filled = be.fill(&[2, 3], DType::F16, 1.5)?;
    assert_eq!(filled.dtype(), DType::F16);
    assert_eq!(filled.f16_slice()?, &[f32_to_f16(1.5); 6]);

    let a_vals = [1.0f32, -0.5, 2.0, 0.25, 0.75, -1.5];
    let b_vals = [0.5f32, 1.0, -2.0, 0.5, 1.5, -0.25];
    let a_bits: Vec<u16> = a_vals.iter().copied().map(f32_to_f16).collect();
    let b_bits: Vec<u16> = b_vals.iter().copied().map(f32_to_f16).collect();
    let a16 = Tensor::from_f16_bits(&a_bits, &[2, 3], be.budget())?;
    let b16 = Tensor::from_f16_bits(&b_bits, &[3, 2], be.budget())?;
    let a32 = Tensor::from_f32(&a_vals, &[2, 3], be.budget())?;
    let b32 = Tensor::from_f32(&b_vals, &[3, 2], be.budget())?;

    let y16 = be.matmul_forward(&a16, &b16)?;
    let y32 = be.matmul_forward(&a32, &b32)?;
    assert_eq!(y16.to_f32_vec()?, y32.to_f32_vec()?);

    // Non-finite F16 operand is refused.
    let nan16 = Tensor::from_f16_bits(&[0x7e00u16, 0, 0, 0, 0, 0], &[2, 3], be.budget())?;
    assert!(matches!(
        be.matmul_forward(&nan16, &b16),
        Err(OjasError::NonFinite { .. })
    ));

    // Tiny budget refuses F16-to-F32 scratch widening.
    let tiny_be = cpu(16);
    assert!(matches!(
        tiny_be.matmul_forward(&a16, &b16),
        Err(OjasError::CapacityExceeded { .. })
    ));
    Ok(())
}

#[test]
fn broadcast_add_and_mul_through_tape_pass_gradcheck() -> Result<(), OjasError> {
    let a_data = vec![0.3, -0.7, 1.2, 0.5, -0.4, 0.9];
    let b_data = vec![-0.2, 0.8, 1.1];
    let eval = |a_v: &[f64], b_v: &[f64]| -> Result<f64, OjasError> {
        let mut s = 0.0f64;
        for r in 0..2 {
            for c in 0..3 {
                let x = a_v[r * 3 + c];
                let y = b_v[c];
                let v = (x + y) * y;
                s += v * v;
            }
        }
        Ok(s)
    };

    let be = cpu(1 << 20);
    let mut tape = Tape::new(be);
    let a = tape.leaf(Tensor::from_f32(
        &a_data.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        &[2, 3],
        tape.backend().budget(),
    )?)?;
    let b = tape.leaf(Tensor::from_f32(
        &b_data.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        &[1, 3],
        tape.backend().budget(),
    )?)?;
    let sum = tape.add(a, b)?;
    let prod = tape.mul(sum, b)?;
    let sq = tape.mul(prod, prod)?;
    let s1 = tape.sum(sq, 1)?;
    let loss = tape.sum(s1, 0)?;
    tape.backward(loss)?;

    let ga = tape.grad(a)?.present().unwrap().to_f32_vec()?;
    let gb = tape.grad(b)?.present().unwrap().to_f32_vec()?;
    let num_a = central_diff(&a_data, 1e-5, |p| eval(p, &b_data))?;
    let num_b = central_diff(&b_data, 1e-5, |p| eval(&a_data, p))?;
    gradients_match(&ga, &num_a, 1e-4, 1e-4).unwrap();
    gradients_match(&gb, &num_b, 1e-4, 1e-4).unwrap();
    Ok(())
}

#[test]
fn matmul_batched_broadcast_passes_gradcheck() -> Result<(), OjasError> {
    // a: [2, 1, 2, 3], b: [1, 2, 3, 2] -> out: [2, 2, 2, 2]
    let a_data: Vec<f64> = (0..12).map(|i| (i as f64 - 5.5) * 0.2).collect();
    let b_data: Vec<f64> = (0..12).map(|i| (i as f64) * 0.17 - 0.8).collect();

    let eval = |av: &[f64], bv: &[f64]| -> Result<f64, OjasError> {
        let mut total = 0.0;
        for b0 in 0..2 {
            for b1 in 0..2 {
                for i in 0..2 {
                    for j in 0..2 {
                        let mut acc = 0.0;
                        for k in 0..3 {
                            acc += av[b0 * 6 + i * 3 + k] * bv[b1 * 6 + k * 2 + j];
                        }
                        total += acc * acc;
                    }
                }
            }
        }
        Ok(total)
    };

    let mut tape = Tape::new(cpu(1 << 20));
    let a = tape.leaf(Tensor::from_f32(
        &a_data.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        &[2, 1, 2, 3],
        tape.backend().budget(),
    )?)?;
    let b = tape.leaf(Tensor::from_f32(
        &b_data.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        &[1, 2, 3, 2],
        tape.backend().budget(),
    )?)?;
    let y = tape.matmul(a, b)?;
    assert_eq!(tape.value(y)?.shape(), &[2, 2, 2, 2]);
    let sq = tape.mul(y, y)?;
    let r = tape.reshape(sq, &[16])?;
    let loss = tape.sum(r, 0)?;
    tape.backward(loss)?;

    let ga = tape.grad(a)?.present().unwrap().to_f32_vec()?;
    let gb = tape.grad(b)?.present().unwrap().to_f32_vec()?;
    let num_a = central_diff(&a_data, 1e-5, |p| eval(p, &b_data))?;
    let num_b = central_diff(&b_data, 1e-5, |p| eval(&a_data, p))?;
    gradients_match(&ga, &num_a, 1e-4, 1e-4).unwrap();
    gradients_match(&gb, &num_b, 1e-4, 1e-4).unwrap();
    Ok(())
}

#[test]
fn conv3d_with_groups_padding_stride_dilation_and_bias_passes_gradcheck() -> Result<(), OjasError> {
    // input: [1, 2, 3, 4, 4], weight: [2, 1, 2, 2, 2], groups = 2, stride = [1, 1, 1], padding = [1, 0, 1], dilation = [1, 2, 1]
    let params = Conv3dParams {
        stride: [1, 1, 1],
        padding: [1, 0, 1],
        dilation: [1, 2, 1],
        groups: 2,
    };
    let x_data: Vec<f64> = (0..(2 * 3 * 4 * 4))
        .map(|i| ((i as f64) * 0.13).sin() * 0.5)
        .collect();
    let w_data: Vec<f64> = (0..(2 * 2 * 2 * 2))
        .map(|i| ((i as f64) * 0.29).cos() * 0.4)
        .collect();
    let b_data = vec![0.15, -0.25];

    let eval_tape = |xv: &[f64], wv: &[f64], bv: &[f64]| -> Result<f64, OjasError> {
        let mut tape = Tape::new(cpu(1 << 20));
        let x = tape.leaf(Tensor::from_f32(
            &xv.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[1, 2, 3, 4, 4],
            tape.backend().budget(),
        )?)?;
        let w = tape.leaf(Tensor::from_f32(
            &wv.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[2, 1, 2, 2, 2],
            tape.backend().budget(),
        )?)?;
        let b = tape.leaf(Tensor::from_f32(
            &bv.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[2],
            tape.backend().budget(),
        )?)?;
        let y = tape.conv3d(x, w, Some(b), params)?;
        let sq = tape.mul(y, y)?;
        let n = tape.value(sq)?.num_elements()?;
        let flat = tape.reshape(sq, &[n])?;
        let loss = tape.mean(flat, 0)?;
        Ok(f64::from(tape.value(loss)?.to_f32_vec()?[0]))
    };

    let mut tape = Tape::new(cpu(1 << 20));
    let x = tape.leaf(Tensor::from_f32(
        &x_data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        &[1, 2, 3, 4, 4],
        tape.backend().budget(),
    )?)?;
    let w = tape.leaf(Tensor::from_f32(
        &w_data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        &[2, 1, 2, 2, 2],
        tape.backend().budget(),
    )?)?;
    let b = tape.leaf(Tensor::from_f32(
        &b_data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        &[2],
        tape.backend().budget(),
    )?)?;
    let y = tape.conv3d(x, w, Some(b), params)?;
    let sq = tape.mul(y, y)?;
    let n = tape.value(sq)?.num_elements()?;
    let flat = tape.reshape(sq, &[n])?;
    let loss = tape.mean(flat, 0)?;
    tape.backward(loss)?;

    let gx = tape.grad(x)?.present().unwrap().to_f32_vec()?;
    let gw = tape.grad(w)?.present().unwrap().to_f32_vec()?;
    let gb = tape.grad(b)?.present().unwrap().to_f32_vec()?;

    let num_x = central_diff(&x_data, 1e-3, |p| eval_tape(p, &w_data, &b_data))?;
    let num_w = central_diff(&w_data, 1e-3, |p| eval_tape(&x_data, p, &b_data))?;
    let num_b = central_diff(&b_data, 1e-3, |p| eval_tape(&x_data, &w_data, p))?;
    gradients_match(&gx, &num_x, 1e-3, 1e-3).unwrap();
    gradients_match(&gw, &num_w, 1e-3, 1e-3).unwrap();
    gradients_match(&gb, &num_b, 1e-3, 1e-3).unwrap();
    Ok(())
}

#[test]
fn bce_loss_and_kl_div_loss_pass_gradcheck_and_domain_checks() -> Result<(), OjasError> {
    // BCE loss
    let p_data = vec![0.15, 0.4, 0.72, 0.88];
    let t_data = vec![0.0, 1.0, 0.25, 1.0];
    let eval_bce = |pv: &[f64]| -> Result<f64, OjasError> {
        let s: f64 = pv
            .iter()
            .zip(&t_data)
            .map(|(&p, &t)| -(t * p.ln() + (1.0 - t) * (1.0 - p).ln()))
            .sum();
        Ok(s / pv.len() as f64)
    };
    let mut tape = Tape::new(cpu(1 << 20));
    let pred = tape.leaf(Tensor::from_f32(
        &p_data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        &[2, 2],
        tape.backend().budget(),
    )?)?;
    let target = tape.frozen_leaf(Tensor::from_f32(
        &t_data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        &[2, 2],
        tape.backend().budget(),
    )?)?;
    let loss = tape.bce_loss(pred, target)?;
    tape.backward(loss)?;
    let gp = tape.grad(pred)?.present().unwrap().to_f32_vec()?;
    let num_p = central_diff(&p_data, 1e-5, eval_bce)?;
    gradients_match(&gp, &num_p, 1e-4, 1e-4).unwrap();

    // Out-of-domain BCE rejected
    let be = cpu(1 << 20);
    let bad_p = Tensor::from_f32(&[0.0, 0.5], &[2], be.budget())?;
    let ok_t = Tensor::from_f32(&[0.0, 1.0], &[2], be.budget())?;
    assert!(matches!(
        be.bce_loss_forward(&bad_p, &ok_t),
        Err(OjasError::NonFinite { .. })
    ));

    // KL div loss (including target == 0)
    let lp_data = vec![-1.2, -0.5, -2.0, -0.3];
    let q_data: Vec<f64> = vec![0.25, 0.5, 0.0, 0.25];
    let eval_kl = |lpv: &[f64]| -> Result<f64, OjasError> {
        let s: f64 = lpv
            .iter()
            .zip(&q_data)
            .map(|(&lp, &t)| if t > 0.0 { t * (t.ln() - lp) } else { 0.0 })
            .sum();
        Ok(s / lpv.len() as f64)
    };
    let mut tape = Tape::new(cpu(1 << 20));
    let log_pred = tape.leaf(Tensor::from_f32(
        &lp_data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        &[4],
        tape.backend().budget(),
    )?)?;
    let kl_target = tape.frozen_leaf(Tensor::from_f32(
        &q_data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        &[4],
        tape.backend().budget(),
    )?)?;
    let kl = tape.kl_div_loss(log_pred, kl_target)?;
    tape.backward(kl)?;
    let glp = tape.grad(log_pred)?.present().unwrap().to_f32_vec()?;
    let num_lp = central_diff(&lp_data, 1e-5, eval_kl)?;
    gradients_match(&glp, &num_lp, 1e-4, 1e-4).unwrap();

    // Negative target in KL div rejected
    let neg_t = Tensor::from_f32(&[-0.1, 0.5], &[2], be.budget())?;
    let ok_lp = Tensor::from_f32(&[-1.0, -0.5], &[2], be.budget())?;
    assert!(matches!(
        be.kl_div_loss_forward(&ok_lp, &neg_t),
        Err(OjasError::NonFinite { .. })
    ));
    Ok(())
}

#[test]
fn rnn_lstm_and_gru_cells_pass_unrolled_gradcheck() -> Result<(), OjasError> {
    let (batch, input_dim, hidden) = (2, 3, 2);

    // 1. RnnCell (2 steps)
    {
        let x0: Vec<f64> = (0..batch * input_dim)
            .map(|i| 0.1 * (i as f64) - 0.2)
            .collect();
        let h0: Vec<f64> = (0..batch * hidden)
            .map(|i| -0.15 * (i as f64) + 0.1)
            .collect();
        let w_ih: Vec<f64> = (0..hidden * input_dim)
            .map(|i| ((i as f64) * 0.3).sin() * 0.4)
            .collect();
        let w_hh: Vec<f64> = (0..hidden * hidden)
            .map(|i| ((i as f64) * 0.5).cos() * 0.4)
            .collect();
        let b_ih = [0.1f64, -0.2];
        let b_hh = [-0.05f64, 0.15];

        let run = |w_ih_v: &[f64]| -> Result<f64, OjasError> {
            let mut tape = Tape::new(cpu(1 << 20));
            let b = tape.backend().budget().clone();
            let xv = tape.leaf(Tensor::from_f32(
                &x0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[batch, input_dim],
                &b,
            )?)?;
            let hv = tape.leaf(Tensor::from_f32(
                &h0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[batch, hidden],
                &b,
            )?)?;
            let wih = tape.leaf(Tensor::from_f32(
                &w_ih_v.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[hidden, input_dim],
                &b,
            )?)?;
            let whh = tape.leaf(Tensor::from_f32(
                &w_hh.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[hidden, hidden],
                &b,
            )?)?;
            let bih = tape.leaf(Tensor::from_f32(
                &b_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[hidden],
                &b,
            )?)?;
            let bhh = tape.leaf(Tensor::from_f32(
                &b_hh.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[hidden],
                &b,
            )?)?;
            let cell = RnnCell::new(wih, whh, Some(bih), Some(bhh));
            let h1 = cell.step(&mut tape, xv, hv)?;
            let h2 = cell.step(&mut tape, xv, h1)?;
            let sq = tape.mul(h2, h2)?;
            let flat = tape.reshape(sq, &[batch * hidden])?;
            let loss = tape.sum(flat, 0)?;
            Ok(f64::from(tape.value(loss)?.to_f32_vec()?[0]))
        };

        let mut tape = Tape::new(cpu(1 << 20));
        let b = tape.backend().budget().clone();
        let xv = tape.leaf(Tensor::from_f32(
            &x0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[batch, input_dim],
            &b,
        )?)?;
        let hv = tape.leaf(Tensor::from_f32(
            &h0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[batch, hidden],
            &b,
        )?)?;
        let wih = tape.leaf(Tensor::from_f32(
            &w_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[hidden, input_dim],
            &b,
        )?)?;
        let whh = tape.leaf(Tensor::from_f32(
            &w_hh.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[hidden, hidden],
            &b,
        )?)?;
        let bih = tape.leaf(Tensor::from_f32(
            &b_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[hidden],
            &b,
        )?)?;
        let bhh = tape.leaf(Tensor::from_f32(
            &b_hh.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[hidden],
            &b,
        )?)?;
        let cell = RnnCell::new(wih, whh, Some(bih), Some(bhh));
        let h1 = cell.step(&mut tape, xv, hv)?;
        let h2 = cell.step(&mut tape, xv, h1)?;
        let sq = tape.mul(h2, h2)?;
        let flat = tape.reshape(sq, &[batch * hidden])?;
        let loss = tape.sum(flat, 0)?;
        tape.backward(loss)?;
        let g_wih = tape.grad(wih)?.present().unwrap().to_f32_vec()?;
        let num = central_diff(&w_ih, 1e-3, run)?;
        gradients_match(&g_wih, &num, 1e-3, 1e-3).unwrap();
    }

    // 2. LstmCell (2 steps)
    {
        let x0: Vec<f64> = (0..batch * input_dim)
            .map(|i| 0.1 * (i as f64) - 0.2)
            .collect();
        let h0: Vec<f64> = (0..batch * hidden)
            .map(|i| -0.1 * (i as f64) + 0.1)
            .collect();
        let c0: Vec<f64> = (0..batch * hidden)
            .map(|i| 0.2 * (i as f64) - 0.3)
            .collect();
        let w_ih: Vec<f64> = (0..4 * hidden * input_dim)
            .map(|i| ((i as f64) * 0.23).sin() * 0.3)
            .collect();
        let w_hh: Vec<f64> = (0..4 * hidden * hidden)
            .map(|i| ((i as f64) * 0.41).cos() * 0.3)
            .collect();
        let b_ih: Vec<f64> = (0..4 * hidden).map(|i| 0.05 * (i as f64) - 0.2).collect();

        let run = |w_ih_v: &[f64]| -> Result<f64, OjasError> {
            let mut tape = Tape::new(cpu(1 << 20));
            let b = tape.backend().budget().clone();
            let xv = tape.leaf(Tensor::from_f32(
                &x0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[batch, input_dim],
                &b,
            )?)?;
            let hv = tape.leaf(Tensor::from_f32(
                &h0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[batch, hidden],
                &b,
            )?)?;
            let cv = tape.leaf(Tensor::from_f32(
                &c0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[batch, hidden],
                &b,
            )?)?;
            let wih = tape.leaf(Tensor::from_f32(
                &w_ih_v.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[4 * hidden, input_dim],
                &b,
            )?)?;
            let whh = tape.leaf(Tensor::from_f32(
                &w_hh.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[4 * hidden, hidden],
                &b,
            )?)?;
            let bih = tape.leaf(Tensor::from_f32(
                &b_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[4 * hidden],
                &b,
            )?)?;
            let cell = LstmCell::new(wih, whh, Some(bih), None, hidden);
            let (h1, c1) = cell.step(&mut tape, xv, hv, cv)?;
            let (h2, _c2) = cell.step(&mut tape, xv, h1, c1)?;
            let sq = tape.mul(h2, h2)?;
            let flat = tape.reshape(sq, &[batch * hidden])?;
            let loss = tape.sum(flat, 0)?;
            Ok(f64::from(tape.value(loss)?.to_f32_vec()?[0]))
        };

        let mut tape = Tape::new(cpu(1 << 20));
        let b = tape.backend().budget().clone();
        let xv = tape.leaf(Tensor::from_f32(
            &x0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[batch, input_dim],
            &b,
        )?)?;
        let hv = tape.leaf(Tensor::from_f32(
            &h0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[batch, hidden],
            &b,
        )?)?;
        let cv = tape.leaf(Tensor::from_f32(
            &c0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[batch, hidden],
            &b,
        )?)?;
        let wih = tape.leaf(Tensor::from_f32(
            &w_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[4 * hidden, input_dim],
            &b,
        )?)?;
        let whh = tape.leaf(Tensor::from_f32(
            &w_hh.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[4 * hidden, hidden],
            &b,
        )?)?;
        let bih = tape.leaf(Tensor::from_f32(
            &b_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[4 * hidden],
            &b,
        )?)?;
        let cell = LstmCell::new(wih, whh, Some(bih), None, hidden);
        let (h1, c1) = cell.step(&mut tape, xv, hv, cv)?;
        let (h2, _c2) = cell.step(&mut tape, xv, h1, c1)?;
        let sq = tape.mul(h2, h2)?;
        let flat = tape.reshape(sq, &[batch * hidden])?;
        let loss = tape.sum(flat, 0)?;
        tape.backward(loss)?;
        let g_wih = tape.grad(wih)?.present().unwrap().to_f32_vec()?;
        let num = central_diff(&w_ih, 1e-3, run)?;
        gradients_match(&g_wih, &num, 1e-3, 1e-3).unwrap();
    }

    // 3. GruCell (2 steps)
    {
        let x0: Vec<f64> = (0..batch * input_dim)
            .map(|i| 0.1 * (i as f64) - 0.2)
            .collect();
        let h0: Vec<f64> = (0..batch * hidden)
            .map(|i| -0.1 * (i as f64) + 0.1)
            .collect();
        let w_ih: Vec<f64> = (0..3 * hidden * input_dim)
            .map(|i| ((i as f64) * 0.27).sin() * 0.3)
            .collect();
        let w_hh: Vec<f64> = (0..3 * hidden * hidden)
            .map(|i| ((i as f64) * 0.37).cos() * 0.3)
            .collect();
        let b_ih: Vec<f64> = (0..3 * hidden).map(|i| 0.05 * (i as f64) - 0.15).collect();

        let run = |w_ih_v: &[f64]| -> Result<f64, OjasError> {
            let mut tape = Tape::new(cpu(1 << 20));
            let b = tape.backend().budget().clone();
            let xv = tape.leaf(Tensor::from_f32(
                &x0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[batch, input_dim],
                &b,
            )?)?;
            let hv = tape.leaf(Tensor::from_f32(
                &h0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[batch, hidden],
                &b,
            )?)?;
            let wih = tape.leaf(Tensor::from_f32(
                &w_ih_v.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[3 * hidden, input_dim],
                &b,
            )?)?;
            let whh = tape.leaf(Tensor::from_f32(
                &w_hh.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[3 * hidden, hidden],
                &b,
            )?)?;
            let bih = tape.leaf(Tensor::from_f32(
                &b_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[3 * hidden],
                &b,
            )?)?;
            let cell = GruCell::new(wih, whh, Some(bih), None, hidden);
            let h1 = cell.step(&mut tape, xv, hv)?;
            let h2 = cell.step(&mut tape, xv, h1)?;
            let sq = tape.mul(h2, h2)?;
            let flat = tape.reshape(sq, &[batch * hidden])?;
            let loss = tape.sum(flat, 0)?;
            Ok(f64::from(tape.value(loss)?.to_f32_vec()?[0]))
        };

        let mut tape = Tape::new(cpu(1 << 20));
        let b = tape.backend().budget().clone();
        let xv = tape.leaf(Tensor::from_f32(
            &x0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[batch, input_dim],
            &b,
        )?)?;
        let hv = tape.leaf(Tensor::from_f32(
            &h0.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[batch, hidden],
            &b,
        )?)?;
        let wih = tape.leaf(Tensor::from_f32(
            &w_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[3 * hidden, input_dim],
            &b,
        )?)?;
        let whh = tape.leaf(Tensor::from_f32(
            &w_hh.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[3 * hidden, hidden],
            &b,
        )?)?;
        let bih = tape.leaf(Tensor::from_f32(
            &b_ih.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            &[3 * hidden],
            &b,
        )?)?;
        let cell = GruCell::new(wih, whh, Some(bih), None, hidden);
        let h1 = cell.step(&mut tape, xv, hv)?;
        let h2 = cell.step(&mut tape, xv, h1)?;
        let sq = tape.mul(h2, h2)?;
        let flat = tape.reshape(sq, &[batch * hidden])?;
        let loss = tape.sum(flat, 0)?;
        tape.backward(loss)?;
        let g_wih = tape.grad(wih)?.present().unwrap().to_f32_vec()?;
        let num = central_diff(&w_ih, 1e-3, run)?;
        gradients_match(&g_wih, &num, 1e-3, 1e-3).unwrap();
    }
    Ok(())
}

/// Custom op: `y = a * x^3` with custom VJP `dx = 3 * a * x^2 * dy`, `da = x^3 * dy`.
struct ScaledCube;

impl<B: Backend> CustomOp<B> for ScaledCube {
    fn forward(&self, backend: &B, inputs: &[&Tensor]) -> Result<(Tensor, Vec<Tensor>), OjasError> {
        let (x, a) = (inputs[0], inputs[1]);
        let x2 = backend.mul_forward(x, x)?;
        let x3 = backend.mul_forward(&x2, x)?;
        let y = backend.mul_forward(a, &x3)?;
        Ok((y, vec![x2, x3, a.clone()]))
    }

    fn backward(
        &self,
        backend: &B,
        saved: &[Tensor],
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        let (x2, x3, a) = (&saved[0], &saved[1], &saved[2]);
        let three_x2 = backend.scale_forward(x2, 3.0)?;
        let three_a_x2 = backend.mul_forward(&three_x2, a)?;
        let dx = backend.mul_forward(&three_a_x2, grad_output)?;
        let da = backend.mul_forward(x3, grad_output)?;
        Ok(vec![Some(dx), Some(da)])
    }
}

#[test]
fn custom_op_and_backward_with_grad_vjp_work_including_checkpoints() -> Result<(), OjasError> {
    let mut tape = Tape::new(cpu(1 << 20));
    let b = tape.backend().budget().clone();
    let x = tape.leaf(Tensor::from_f32(&[2.0, -3.0], &[2], &b)?)?;
    let a = tape.leaf(Tensor::from_f32(&[0.5, 1.5], &[2], &b)?)?;

    // Test CustomOp struct inside a checkpointed segment!
    let y = tape.checkpoint(|t| {
        let out = t.custom_op(&[x, a], ScaledCube)?;
        Ok(vec![out])
    })?[0];
    assert_eq!(tape.value(y)?.to_f32_vec()?, vec![4.0, -40.5]);

    // Test closure-backed custom_fn: z = 2 * y
    let z = tape.custom_fn(
        &[y],
        |be, ins| Ok((be.scale_forward(ins[0], 2.0)?, vec![])),
        |be, _saved, dy| Ok(vec![Some(be.scale_forward(dy, 2.0)?)]),
    )?;
    assert_eq!(tape.value(z)?.to_f32_vec()?, vec![8.0, -81.0]);

    // Non-scalar VJP via backward_with_grad: seed = [1.0, -2.0]
    let seed = Tensor::from_f32(&[1.0, -2.0], &[2], &b)?;
    tape.backward_with_grad(z, seed)?;

    // dz/dy = 2 => dy = [2.0, -4.0]
    // dx = 3 * a * x^2 * dy = [3 * 0.5 * 4 * 2, 3 * 1.5 * 9 * (-4)] = [12.0, -162.0]
    // da = x^3 * dy = [8 * 2, (-27) * (-4)] = [16.0, 108.0]
    assert_eq!(
        tape.grad(x)?.present().unwrap().to_f32_vec()?,
        vec![12.0, -162.0]
    );
    assert_eq!(
        tape.grad(a)?.present().unwrap().to_f32_vec()?,
        vec![16.0, 108.0]
    );
    Ok(())
}
