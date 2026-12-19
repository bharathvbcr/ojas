//! End-to-end tests for [`CustomFunction`] and [`Tape::custom_op`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ojas_autograd::{
    central_diff, gradients_match, CustomForwardOutput, CustomFunction, Grad, Tape,
};
use ojas_core::{Backend, Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;

/// `y = alpha * x^3 + beta * z`, saving `x` for backward (`dy/dx = 3 * alpha * x^2`, `dy/dz = beta`).
struct ScaledCubic {
    alpha: f32,
    beta: f32,
    forward_calls: AtomicUsize,
    backward_calls: AtomicUsize,
}

impl ScaledCubic {
    fn new(alpha: f32, beta: f32) -> Arc<Self> {
        Arc::new(Self {
            alpha,
            beta,
            forward_calls: AtomicUsize::new(0),
            backward_calls: AtomicUsize::new(0),
        })
    }
}

impl CustomFunction for ScaledCubic {
    fn name(&self) -> &'static str {
        "scaled_cubic"
    }

    fn saved_tensor_count(&self) -> Option<usize> {
        Some(1)
    }

    fn forward(
        &self,
        backend: &dyn Backend,
        inputs: &[Tensor],
    ) -> Result<CustomForwardOutput, OjasError> {
        self.forward_calls.fetch_add(1, Ordering::Relaxed);
        let [x, z] = inputs else {
            return Err(OjasError::Shape {
                op: self.name(),
                detail: format!("expected 2 inputs, got {}", inputs.len()),
            });
        };
        let x2 = backend.mul_forward(x, x)?;
        let x3 = backend.mul_forward(&x2, x)?;
        let ax3 = backend.scale_forward(&x3, self.alpha)?;
        let bz = backend.scale_forward(z, self.beta)?;
        let output = backend.residual_add_forward(&ax3, &bz)?;
        Ok(CustomForwardOutput {
            output,
            saved: vec![x.clone()],
        })
    }

    fn backward(
        &self,
        backend: &dyn Backend,
        saved: &[Tensor],
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        self.backward_calls.fetch_add(1, Ordering::Relaxed);
        let [x] = saved else {
            return Err(OjasError::Shape {
                op: self.name(),
                detail: format!("expected 1 saved tensor, got {}", saved.len()),
            });
        };
        let x2 = backend.mul_forward(x, x)?;
        let d_ax3 = backend.scale_forward(&x2, 3.0 * self.alpha)?;
        let gx = backend.mul_forward(grad_output, &d_ax3)?;
        let gz = backend.scale_forward(grad_output, self.beta)?;
        Ok(vec![Some(gx), Some(gz)])
    }
}

#[test]
fn custom_op_forward_backward_matches_central_diff() -> Result<(), OjasError> {
    let budget = Budget::new(1 << 20);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x_vals = [-1.25f32, 0.5, 1.5, -0.75];
    let z_vals = [0.25f32, -2.0, 0.75, 1.25];
    let alpha = 0.75f32;
    let beta = -1.5f32;

    let x = tape.leaf(Tensor::from_f32(&x_vals, &[4], &budget)?)?;
    let z = tape.leaf(Tensor::from_f32(&z_vals, &[4], &budget)?)?;
    let op = ScaledCubic::new(alpha, beta);
    let y = tape.custom_op(op.clone(), &[x, z])?;
    let loss = tape.reduce_sum(y, 0)?;
    tape.backward(loss)?;

    assert_eq!(op.forward_calls.load(Ordering::Relaxed), 1);
    assert_eq!(op.backward_calls.load(Ordering::Relaxed), 1);

    let gx = tape.grad(x)?.present().expect("gx present").to_f32_vec()?;
    let gz = tape.grad(z)?.present().expect("gz present").to_f32_vec()?;

    let point: Vec<f64> = x_vals
        .iter()
        .chain(z_vals.iter())
        .map(|&v| f64::from(v))
        .collect();
    let numeric = central_diff(&point, 1e-5, |p| {
        let mut s = 0.0f64;
        for i in 0..4 {
            let xi = p[i];
            let zi = p[4 + i];
            s += f64::from(alpha) * xi * xi * xi + f64::from(beta) * zi;
        }
        Ok(s)
    })?;

    gradients_match(&gx, &numeric[..4], 1e-4, 1e-4).expect("gx matches central_diff");
    gradients_match(&gz, &numeric[4..], 1e-4, 1e-4).expect("gz matches central_diff");
    Ok(())
}

#[test]
fn custom_op_checkpoint_recomputes_forward_and_matches_direct_bits() -> Result<(), OjasError> {
    let budget = Budget::new(1 << 20);
    let x_vals = [0.5f32, -1.0, 1.25, 0.25];
    let z_vals = [-0.5f32, 0.75, -0.25, 2.0];

    // Direct pass.
    let mut direct = Tape::new(CpuBackend::new(budget.clone()));
    let dx = direct.leaf(Tensor::from_f32(&x_vals, &[4], &budget)?)?;
    let dz = direct.leaf(Tensor::from_f32(&z_vals, &[4], &budget)?)?;
    let dy = direct.custom_op(ScaledCubic::new(0.5, -2.0), &[dx, dz])?;
    let dloss = direct.reduce_sum(dy, 0)?;
    direct.backward(dloss)?;
    let direct_gx = direct.grad(dx)?.present().unwrap().to_f32_vec()?;
    let direct_gz = direct.grad(dz)?.present().unwrap().to_f32_vec()?;

    // Checkpointed pass.
    let mut ckpt = Tape::new(CpuBackend::new(budget.clone()));
    let cx = ckpt.leaf(Tensor::from_f32(&x_vals, &[4], &budget)?)?;
    let cz = ckpt.leaf(Tensor::from_f32(&z_vals, &[4], &budget)?)?;
    let op = ScaledCubic::new(0.5, -2.0);
    let op_for_ckpt = op.clone();
    let outs = ckpt.checkpoint(|t| {
        let y = t.custom_op(op_for_ckpt, &[cx, cz])?;
        Ok(vec![y])
    })?;
    assert_eq!(op.forward_calls.load(Ordering::Relaxed), 1);
    let closs = ckpt.reduce_sum(outs[0], 0)?;
    ckpt.backward(closs)?;

    // Forward ran once during recording and once during checkpoint replay.
    assert_eq!(op.forward_calls.load(Ordering::Relaxed), 2);
    assert_eq!(op.backward_calls.load(Ordering::Relaxed), 1);

    let ckpt_gx = ckpt.grad(cx)?.present().unwrap().to_f32_vec()?;
    let ckpt_gz = ckpt.grad(cz)?.present().unwrap().to_f32_vec()?;
    assert_eq!(ckpt_gx, direct_gx);
    assert_eq!(ckpt_gz, direct_gz);
    Ok(())
}

#[test]
fn custom_op_respects_grad_states_and_frozen_inputs() -> Result<(), OjasError> {
    let budget = Budget::new(1 << 20);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(Tensor::from_f32(&[1.0, 2.0], &[2], &budget)?)?;
    let z = tape.frozen_leaf(Tensor::from_f32(&[3.0, 4.0], &[2], &budget)?)?;

    assert!(matches!(tape.grad(x)?, Grad::NotComputed));
    assert!(matches!(tape.grad(z)?, Grad::Frozen));

    let y = tape.custom_op(ScaledCubic::new(1.0, 2.0), &[x, z])?;
    let loss = tape.reduce_sum(y, 0)?;
    tape.backward(loss)?;

    assert!(matches!(tape.grad(z)?, Grad::Frozen));
    let gx = tape
        .take_grad(x)?
        .present()
        .expect("gx taken")
        .to_f32_vec()?;
    assert_eq!(gx, vec![3.0, 12.0]);
    assert!(matches!(tape.grad(x)?, Grad::Taken));
    Ok(())
}

#[test]
fn custom_op_respects_budget_and_fails_closed() -> Result<(), OjasError> {
    // Tight budget: enough for the two 4-element leaves (32 bytes total),
    // too small for the forward intermediates of ScaledCubic.
    let budget = Budget::new(48);
    {
        let mut tape = Tape::new(CpuBackend::new(budget.clone()));
        let x = tape.leaf(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &budget)?)?;
        let z = tape.leaf(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &budget)?)?;
        let err = tape
            .custom_op(ScaledCubic::new(1.0, 1.0), &[x, z])
            .expect_err("tight budget must refuse custom op");
        assert!(
            matches!(err, OjasError::CapacityExceeded { .. }),
            "got {err:?}"
        );
    }
    assert_eq!(
        budget.live_bytes()?,
        0,
        "budget must return to zero on drop"
    );
    Ok(())
}

struct BadGradCount;

impl CustomFunction for BadGradCount {
    fn name(&self) -> &'static str {
        "bad_grad_count"
    }

    fn forward(
        &self,
        _backend: &dyn Backend,
        inputs: &[Tensor],
    ) -> Result<CustomForwardOutput, OjasError> {
        Ok(CustomForwardOutput {
            output: inputs[0].clone(),
            saved: Vec::new(),
        })
    }

    fn backward(
        &self,
        _backend: &dyn Backend,
        _saved: &[Tensor],
        _grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        // Returns 0 grads for 1 input.
        Ok(Vec::new())
    }
}

struct BadSavedCount;

impl CustomFunction for BadSavedCount {
    fn name(&self) -> &'static str {
        "bad_saved_count"
    }

    fn saved_tensor_count(&self) -> Option<usize> {
        Some(2)
    }

    fn forward(
        &self,
        _backend: &dyn Backend,
        inputs: &[Tensor],
    ) -> Result<CustomForwardOutput, OjasError> {
        Ok(CustomForwardOutput {
            output: inputs[0].clone(),
            saved: vec![inputs[0].clone()],
        })
    }

    fn backward(
        &self,
        _backend: &dyn Backend,
        _saved: &[Tensor],
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        Ok(vec![Some(grad_output.clone())])
    }
}

#[test]
fn custom_op_contract_violations_fail_closed() -> Result<(), OjasError> {
    let budget = Budget::new(1 << 20);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape.leaf(Tensor::from_f32(&[1.0, 2.0], &[2], &budget)?)?;

    let err = tape
        .custom_op(Arc::new(BadSavedCount), &[x])
        .expect_err("wrong saved tensor count must fail");
    assert!(matches!(err, OjasError::Backend { .. }), "got {err:?}");

    let y = tape.custom_op(Arc::new(BadGradCount), &[x])?;
    let loss = tape.reduce_sum(y, 0)?;
    let err = tape
        .backward(loss)
        .expect_err("wrong backward grad count must fail");
    assert!(matches!(err, OjasError::Backend { .. }), "got {err:?}");
    Ok(())
}
