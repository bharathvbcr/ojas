//! End-to-end custom imperative training loops directly on `Tape` + stateful
//! `AdamW` without `StepProvider`:
//!
//! - Regression MLP trained with `Tensor::randn_seeded`, `Tape::mse_loss`,
//!   `Tape::backward_and_take_grads`, and `AdamW::step`.
//! - Multi-class classifier MLP with 300 classes (>256) trained with
//!   `Tape::cross_entropy`, `Tape::backward_and_take_grads`, and `AdamW::step`.
//! - All-or-nothing non-finite gradient checks in `AdamW::step` leaving all
//!   parameters, moments, and step counts bit-for-bit unchanged.
//! - Shared-ownership safety: `backward_and_take_grads` clears the tape so
//!   `AdamW::step` never hits `Arc` shared-ownership refusal.

use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ojas_autograd::{AdamW, Tape};
use ojas_core::{
    AdamWBatchEntry, AdamWConfig, AffineGrad, BackendCore, BackendFloat, BackendId, BackendInt,
    BackendModule, BackendOptim, Budget, DType, DeviceBuffer, MuonNs5Config, Numerics, OjasError,
    PerHeadGateGrad, Tensor, ValueResidualGrad,
};
use ojas_cpu::CpuBackend;

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

struct TwoLayerMlp {
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
}

impl TwoLayerMlp {
    fn new(in_dim: usize, hidden: usize, out_dim: usize, seed: u64, budget: &Budget) -> Self {
        let scale1 = (2.0 / in_dim as f32).sqrt();
        let scale2 = (2.0 / hidden as f32).sqrt();
        let w1_raw = Tensor::randn_seeded(&[hidden, in_dim], seed, 0, budget).unwrap();
        let w2_raw = Tensor::randn_seeded(&[out_dim, hidden], seed + 1, 0, budget).unwrap();
        let w1_vals: Vec<f32> = w1_raw
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(|v| v * scale1)
            .collect();
        let w2_vals: Vec<f32> = w2_raw
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(|v| v * scale2)
            .collect();
        Self {
            w1: Tensor::from_f32(&w1_vals, &[hidden, in_dim], budget).unwrap(),
            b1: Tensor::zeros(&[hidden], DType::F32, budget).unwrap(),
            w2: Tensor::from_f32(&w2_vals, &[out_dim, hidden], budget).unwrap(),
            b2: Tensor::zeros(&[out_dim], DType::F32, budget).unwrap(),
        }
    }
}

#[test]
fn trains_regression_mlp_with_mse_loss_and_adamw() {
    let budget = Budget::new(1 << 24);
    let backend = CpuBackend::with_threads(budget.clone(), 2)
        .unwrap()
        .with_numerics(Numerics::Exact);

    // Synthetic regression dataset: y = sin(x0) + 0.5 * x1 - 0.25 * x2
    let batch = 16;
    let in_dim = 4;
    let x = Tensor::randn_seeded(&[batch, in_dim], 10, 0, &budget).unwrap();
    let xv = x.to_f32_vec().unwrap();
    let y_vals: Vec<f32> = xv
        .chunks_exact(in_dim)
        .map(|row| row[0].sin() + 0.5 * row[1] - 0.25 * row[2] + 0.1 * row[3] * row[3])
        .collect();
    let y = Tensor::from_f32(&y_vals, &[batch, 1], &budget).unwrap();

    let mut model = TwoLayerMlp::new(in_dim, 16, 1, 100, &budget);
    let mut tape = Tape::new(backend.clone());
    let mut optim = AdamW::new(backend, AdamWConfig::nanolab(2e-2, 1e-4));

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..80 {
        let vx = tape.frozen_leaf(x.clone()).unwrap();
        let vy = tape.frozen_leaf(y.clone()).unwrap();
        let vw1 = tape.leaf(model.w1.clone()).unwrap();
        let vb1 = tape.leaf(model.b1.clone()).unwrap();
        let vw2 = tape.leaf(model.w2.clone()).unwrap();
        let vb2 = tape.leaf(model.b2.clone()).unwrap();

        let h = tape.linear_bias(vx, vw1, vb1).unwrap();
        let h = tape.tanh(h).unwrap();
        let pred = tape.linear_bias(h, vw2, vb2).unwrap();
        let loss = tape.mse_loss(pred, vy).unwrap();

        let loss_val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
        if step == 0 {
            first_loss = loss_val;
        }
        last_loss = loss_val;

        let grads = tape
            .backward_and_take_grads(loss, &[vw1, vb1, vw2, vb2])
            .unwrap();
        optim
            .step(
                &mut [&mut model.w1, &mut model.b1, &mut model.w2, &mut model.b2],
                &grads,
            )
            .unwrap();
    }

    assert!(
        last_loss < first_loss * 0.1,
        "regression MLP did not converge: first_loss={first_loss}, last_loss={last_loss}"
    );
    assert_eq!(optim.step_count(0), Some(80));
}

#[test]
fn trains_multiclass_classifier_with_over_256_classes() {
    let budget = Budget::new(1 << 26);
    let backend = CpuBackend::with_threads(budget.clone(), 2)
        .unwrap()
        .with_numerics(Numerics::Exact);

    let batch = 12;
    let in_dim = 8;
    let hidden = 32;
    let num_classes = 300; // Strictly > 256 classes.

    let x = Tensor::randn_seeded(&[batch, in_dim], 20, 0, &budget).unwrap();
    // Spread target classes across the full 0..300 range including >= 256.
    let targets_vec: Vec<u32> = (0..batch as u32)
        .map(|i| (i * 27 + 13) % num_classes as u32)
        .collect();
    assert!(targets_vec.iter().any(|&c| c >= 256));
    let targets = Tensor::from_u32(&targets_vec, &[batch], &budget).unwrap();

    let mut model = TwoLayerMlp::new(in_dim, hidden, num_classes, 200, &budget);
    let mut tape = Tape::new(backend.clone());
    let mut optim = AdamW::new(backend, AdamWConfig::nanolab(3e-2, 0.0));

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..40 {
        let vx = tape.frozen_leaf(x.clone()).unwrap();
        let vw1 = tape.leaf(model.w1.clone()).unwrap();
        let vb1 = tape.leaf(model.b1.clone()).unwrap();
        let vw2 = tape.leaf(model.w2.clone()).unwrap();
        let vb2 = tape.leaf(model.b2.clone()).unwrap();

        let h = tape.linear_bias(vx, vw1, vb1).unwrap();
        let h = tape.relu(h).unwrap();
        let logits = tape.linear_bias(h, vw2, vb2).unwrap();
        let loss = tape.cross_entropy(logits, targets.clone(), None).unwrap();

        let loss_val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
        if step == 0 {
            first_loss = loss_val;
        }
        last_loss = loss_val;

        let grads = tape
            .backward_and_take_grads(loss, &[vw1, vb1, vw2, vb2])
            .unwrap();
        optim
            .step(
                &mut [&mut model.w1, &mut model.b1, &mut model.w2, &mut model.b2],
                &grads,
            )
            .unwrap();
    }

    assert!(
        last_loss < first_loss * 0.25,
        "300-class classifier did not converge: first_loss={first_loss}, last_loss={last_loss}"
    );
}

#[test]
fn adamw_all_or_nothing_refuses_non_finite_grads_without_mutating_state() {
    let budget = Budget::new(1 << 20);
    let backend = CpuBackend::with_threads(budget.clone(), 1)
        .unwrap()
        .with_numerics(Numerics::Exact);

    let mut p0 = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0], &[2, 2], &budget).unwrap();
    let mut p1 = Tensor::from_f32(&[-0.5, 1.5, -1.0, 2.0], &[2, 2], &budget).unwrap();
    let g0 = Tensor::from_f32(&[0.1, -0.2, 0.3, -0.4], &[2, 2], &budget).unwrap();
    let g1 = Tensor::from_f32(&[-0.3, 0.2, -0.1, 0.5], &[2, 2], &budget).unwrap();

    let mut optim = AdamW::new(backend, AdamWConfig::nanolab(1e-2, 1e-2));
    // Take two valid steps so moments and step counts are non-zero.
    optim.step(&mut [&mut p0, &mut p1], &[&g0, &g1]).unwrap();
    optim.step(&mut [&mut p0, &mut p1], &[&g0, &g1]).unwrap();

    let snap_p0 = bits(&p0);
    let snap_p1 = bits(&p1);
    let snap_m1_0 = bits(optim.moment1(0).unwrap());
    let snap_m2_0 = bits(optim.moment2(0).unwrap());
    let snap_m1_1 = bits(optim.moment1(1).unwrap());
    let snap_m2_1 = bits(optim.moment2(1).unwrap());

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e20f32] {
        let bad_g1 = Tensor::from_f32(&[0.1, bad_val, 0.2, 0.3], &[2, 2], &budget).unwrap();
        let err = optim.step(&mut [&mut p0, &mut p1], &[&g0, &bad_g1]);
        assert!(
            matches!(err, Err(OjasError::NonFinite { .. })),
            "expected NonFinite for bad_val={bad_val}, got {err:?}"
        );
        // Nothing was mutated: not p0, not p1, not moments, not step counts.
        assert_eq!(bits(&p0), snap_p0, "p0 mutated on bad_val={bad_val}");
        assert_eq!(bits(&p1), snap_p1, "p1 mutated on bad_val={bad_val}");
        assert_eq!(bits(optim.moment1(0).unwrap()), snap_m1_0);
        assert_eq!(bits(optim.moment2(0).unwrap()), snap_m2_0);
        assert_eq!(bits(optim.moment1(1).unwrap()), snap_m1_1);
        assert_eq!(bits(optim.moment2(1).unwrap()), snap_m2_1);
        assert_eq!(optim.step_count(0), Some(2));
        assert_eq!(optim.step_count(1), Some(2));
    }
}

#[test]
fn adamw_refuses_when_budget_cannot_fit_moments_and_leaves_params_unchanged() {
    // Parameter (16 bytes) + grad (16 bytes) = 32 bytes; moments need 32 more bytes.
    // Cap at 48 bytes so moment2 fails with CapacityExceeded.
    let budget = Budget::new(48);
    let backend = CpuBackend::with_threads(budget.clone(), 1)
        .unwrap()
        .with_numerics(Numerics::Exact);

    let mut p0 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &budget).unwrap();
    let g0 = Tensor::from_f32(&[0.1, 0.1, 0.1, 0.1], &[4], &budget).unwrap();
    let snap = bits(&p0);

    let mut optim = AdamW::new(backend, AdamWConfig::nanolab(1e-2, 0.0));
    let err = optim.step(&mut [&mut p0], &[&g0]);
    assert!(
        matches!(err, Err(OjasError::CapacityExceeded { .. })),
        "expected CapacityExceeded, got {err:?}"
    );
    assert_eq!(bits(&p0), snap);
    assert_eq!(optim.step_count(0), None);
    assert!(optim.moment1(0).is_none());
}

#[test]
fn backward_and_take_grads_avoids_shared_ownership_refusal() {
    let budget = Budget::new(1 << 20);
    let backend = CpuBackend::with_threads(budget.clone(), 1).unwrap();
    let mut w = Tensor::randn_seeded(&[2, 2], 7, 0, &budget).unwrap();
    let target = Tensor::zeros(&[2, 2], DType::F32, &budget).unwrap();

    // Without clearing the tape, w is still shared with Tape and AdamW refuses.
    let mut tape = Tape::new(backend.clone());
    let vw = tape.leaf(w.clone()).unwrap();
    let vt = tape.frozen_leaf(target.clone()).unwrap();
    let loss = tape.mse_loss(vw, vt).unwrap();
    tape.backward(loss).unwrap();
    let grad = tape.take_grad(vw).unwrap().present().unwrap();
    let mut optim = AdamW::new(backend.clone(), AdamWConfig::nanolab(1e-2, 0.0));
    assert!(
        optim.step(&mut [&mut w], &[&grad]).is_err(),
        "expected shared-ownership refusal while tape still holds leaf Arc"
    );
    tape.clear();

    // With backward_and_take_grads, the tape is cleared atomically and AdamW succeeds.
    let vw = tape.leaf(w.clone()).unwrap();
    let vt = tape.frozen_leaf(target).unwrap();
    let loss = tape.mse_loss(vw, vt).unwrap();
    let grads = tape.backward_and_take_grads(loss, &[vw]).unwrap();
    optim.step(&mut [&mut w], &grads).unwrap();
    assert_eq!(optim.step_count(0), Some(1));
    // Verify backend budget is still healthy.
    assert!(backend.budget().live_bytes().unwrap() > 0);
}

#[derive(Debug)]
struct MockGpuBuffer {
    id: BackendId,
    bytes: Vec<u8>,
}

impl DeviceBuffer for MockGpuBuffer {
    fn backend(&self) -> BackendId {
        self.id
    }
    fn byte_len(&self) -> usize {
        self.bytes.len()
    }
    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        Ok(self.bytes[offset..offset + len].to_vec())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Default, Debug)]
struct MockGpuCounters {
    download_calls: AtomicUsize,
    check_grads_finite_calls: AtomicUsize,
    clip_grad_norm_calls: AtomicUsize,
    adamw_step_batch_calls: AtomicUsize,
    sync_calls: AtomicUsize,
}

#[derive(Clone, Debug)]
struct MockGpuBackend {
    cpu: CpuBackend,
    id: BackendId,
    counters: Arc<MockGpuCounters>,
}

impl MockGpuBackend {
    fn new(budget: Budget) -> Self {
        Self {
            cpu: CpuBackend::with_threads(budget, 1)
                .unwrap()
                .with_numerics(Numerics::Exact),
            id: BackendId::Wgpu,
            counters: Arc::new(MockGpuCounters::default()),
        }
    }

    fn counters(&self) -> &MockGpuCounters {
        &self.counters
    }

    fn host_of(&self, op: &'static str, t: &Tensor) -> Result<Tensor, OjasError> {
        let placement = OjasError::Placement {
            op,
            expected: Some(self.id),
            found: t.device(),
        };
        if t.device() != Some(self.id) {
            return Err(placement);
        }
        let buf = t
            .device_buffer()
            .and_then(|b| b.as_any().downcast_ref::<MockGpuBuffer>())
            .ok_or(placement)?;
        if !t.is_contiguous()? {
            return Err(OjasError::Shape {
                op,
                detail: "non-contiguous".to_string(),
            });
        }
        let start = t.byte_offset();
        let window = &buf.bytes[start..start + t.num_elements()? * 4];
        let words = window.as_chunks::<4>().0.iter().copied();
        match t.dtype() {
            DType::F32 => {
                let data: Vec<f32> = words.map(f32::from_ne_bytes).collect();
                Tensor::from_f32(&data, t.shape(), self.cpu.budget())
            }
            DType::U32 => {
                let data: Vec<u32> = words.map(u32::from_ne_bytes).collect();
                Tensor::from_u32(&data, t.shape(), self.cpu.budget())
            }
            other => Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got: other,
            }),
        }
    }

    fn dev(&self, host: Tensor) -> Result<Tensor, OjasError> {
        let bytes = host.to_ne_bytes()?;
        Tensor::from_device(
            Arc::new(MockGpuBuffer { id: self.id, bytes }),
            host.shape(),
            host.dtype(),
            self.cpu.budget(),
        )
    }

    fn write_back(
        &self,
        op: &'static str,
        dst: &mut Tensor,
        host: Tensor,
    ) -> Result<(), OjasError> {
        if dst.device() != Some(self.id) {
            return Err(OjasError::Placement {
                op,
                expected: Some(self.id),
                found: dst.device(),
            });
        }
        let _ = dst.device_buffer_mut()?;
        *dst = self.dev(host)?;
        Ok(())
    }
}

impl BackendCore for MockGpuBackend {
    fn id(&self) -> BackendId {
        self.id
    }
    fn budget(&self) -> &Budget {
        self.cpu.budget()
    }
    fn sync(&self) -> Result<(), OjasError> {
        self.counters.sync_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        match tensor.device() {
            None => self.dev(tensor.clone()),
            Some(found) if found == self.id => Ok(tensor.clone()),
            found => Err(OjasError::Placement {
                op: "MockGpuBackend::upload",
                expected: Some(self.id),
                found,
            }),
        }
    }
    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.counters.download_calls.fetch_add(1, Ordering::SeqCst);
        tensor.to_host(self.cpu.budget())
    }
}

impl BackendFloat for MockGpuBackend {
    fn scale_forward(&self, x: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        let y = self
            .cpu
            .scale_forward(&self.host_of("scale_forward", x)?, scale)?;
        self.dev(y)
    }
    fn silu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        let y = self.cpu.silu_forward(&self.host_of("silu_forward", x)?)?;
        self.dev(y)
    }
    fn silu_backward(&self, x: &Tensor, grad: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        let g = self
            .cpu
            .silu_backward(&self.host_of(OP, x)?, &self.host_of(OP, grad)?)?;
        self.dev(g)
    }
    fn tanh_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        let y = self.cpu.tanh_forward(&self.host_of("tanh_forward", x)?)?;
        self.dev(y)
    }
    fn tanh_backward(&self, x: &Tensor, grad: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "tanh_backward";
        let g = self
            .cpu
            .tanh_backward(&self.host_of(OP, x)?, &self.host_of(OP, grad)?)?;
        self.dev(g)
    }
    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let y = self
            .cpu
            .mul_forward(&self.host_of(OP, a)?, &self.host_of(OP, b)?)?;
        self.dev(y)
    }
    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let (ga, gb) = self.cpu.mul_backward(
            &self.host_of(OP, a)?,
            &self.host_of(OP, b)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok((self.dev(ga)?, self.dev(gb)?))
    }
    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let z = self
            .cpu
            .residual_add_forward(&self.host_of(OP, x)?, &self.host_of(OP, y)?)?;
        self.dev(z)
    }
    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let (gx, gy) = self.cpu.residual_add_backward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, y)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok((self.dev(gx)?, self.dev(gy)?))
    }
    fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "broadcast_add_forward";
        let z = self
            .cpu
            .broadcast_add_forward(&self.host_of(OP, a)?, &self.host_of(OP, b)?)?;
        self.dev(z)
    }
    fn broadcast_add_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "broadcast_add_backward";
        let (ga, gb) = self.cpu.broadcast_add_backward(
            &self.host_of(OP, a)?,
            &self.host_of(OP, b)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok((self.dev(ga)?, self.dev(gb)?))
    }
}

impl BackendInt for MockGpuBackend {}

impl BackendModule for MockGpuBackend {
    fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mse_loss_forward";
        let y = self
            .cpu
            .mse_loss_forward(&self.host_of(OP, pred)?, &self.host_of(OP, target)?)?;
        self.dev(y)
    }
    fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mse_loss_backward";
        let g = self
            .cpu
            .mse_loss_backward(&self.host_of(OP, pred)?, &self.host_of(OP, target)?)?;
        self.dev(g)
    }
    fn embedding_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn embedding_backward(&self, _: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn linear_forward(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let y = self
            .cpu
            .linear_forward(&self.host_of(OP, x)?, &self.host_of(OP, w)?)?;
        self.dev(y)
    }
    fn linear_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        grad: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "linear_backward";
        let (gx, gw) = self.cpu.linear_backward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, w)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok((self.dev(gx)?, self.dev(gw)?))
    }
    fn linear_bias_forward(&self, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_bias_forward";
        let y = self.cpu.linear_bias_forward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, w)?,
            &self.host_of(OP, b)?,
        )?;
        self.dev(y)
    }
    fn linear_bias_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        grad: &Tensor,
    ) -> Result<AffineGrad, OjasError> {
        const OP: &str = "linear_bias_backward";
        let g = self.cpu.linear_bias_backward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, w)?,
            &self.host_of(OP, b)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok(AffineGrad {
            input: self.dev(g.input)?,
            weight: self.dev(g.weight)?,
            bias: self.dev(g.bias)?,
        })
    }
    fn rms_norm_forward(&self, _: &Tensor, _: &Tensor, _: f32) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn rms_norm_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        unreachable!()
    }
    fn rope_half_split_forward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn rope_half_split_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn rms_qk_norm_forward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        unreachable!()
    }
    fn rms_qk_norm_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        unreachable!()
    }
    fn causal_sdpa_forward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        unreachable!()
    }
    fn causal_sdpa_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        unreachable!()
    }
    fn per_head_sigmoid_gate_forward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn per_head_sigmoid_gate_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        unreachable!()
    }
    fn value_residual_blend_forward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn value_residual_blend_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        unreachable!()
    }
    fn cross_entropy_mean_forward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn cross_entropy_mean_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        unreachable!()
    }
}

impl BackendOptim for MockGpuBackend {
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        const OP: &str = "clip_grad_norm";
        self.counters
            .clip_grad_norm_calls
            .fetch_add(1, Ordering::SeqCst);
        let mut host_grads = Vec::with_capacity(grads.len());
        for g in grads.iter() {
            host_grads.push(self.host_of(OP, g)?);
        }
        let norm = self.cpu.clip_grad_norm(&mut host_grads, max_norm)?;
        let scale = ojas_core::backend_contract::clip_scale(max_norm, norm)?;
        if scale < 1.0 {
            for (dst, host) in grads.iter_mut().zip(host_grads) {
                self.write_back(OP, dst, host)?;
            }
        }
        Ok(norm)
    }
    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError> {
        const OP: &str = "adamw_step";
        let mut p_h = self.host_of(OP, param)?;
        let g_h = self.host_of(OP, grad)?;
        let mut m1_h = self.host_of(OP, moment1)?;
        let mut m2_h = self.host_of(OP, moment2)?;
        self.cpu
            .adamw_step(&mut p_h, &g_h, &mut m1_h, &mut m2_h, step, config)?;
        self.write_back(OP, param, p_h)?;
        self.write_back(OP, moment1, m1_h)?;
        self.write_back(OP, moment2, m2_h)?;
        Ok(())
    }
    fn adamw_step_batch(
        &self,
        entries: &mut [AdamWBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.counters
            .adamw_step_batch_calls
            .fetch_add(1, Ordering::SeqCst);
        ojas_core::backend_contract::adamw_step_batch_via_scale_grad(
            self, entries, step, grad_scale,
        )
    }
    fn check_grads_finite(&self, grads: &[&Tensor], max_abs: Option<f32>) -> Result<(), OjasError> {
        self.counters
            .check_grads_finite_calls
            .fetch_add(1, Ordering::SeqCst);
        let host_grads: Vec<Tensor> = grads
            .iter()
            .map(|g| self.host_of("check_grads_finite", g))
            .collect::<Result<_, _>>()?;
        let refs: Vec<&Tensor> = host_grads.iter().collect();
        self.cpu.check_grads_finite(&refs, max_abs)
    }
    fn muon_ns5_step(
        &self,
        _: &mut Tensor,
        _: &Tensor,
        _: &mut Tensor,
        _: MuonNs5Config,
    ) -> Result<(), OjasError> {
        unreachable!()
    }
}

#[test]
fn mock_gpu_adamw_trains_with_batch_step_and_zero_grad_downloads() {
    let budget = Budget::new(1 << 24);
    let gpu = MockGpuBackend::new(budget.clone());

    let x = Tensor::randn_seeded(&[8, 4], 10, 0, &budget).unwrap();
    let y = Tensor::randn_seeded(&[8, 1], 10, 1, &budget).unwrap();

    let host_model = TwoLayerMlp::new(4, 8, 1, 100, &budget);
    let mut w1 = gpu.upload(&host_model.w1).unwrap();
    let mut b1 = gpu.upload(&host_model.b1).unwrap();
    let mut w2 = gpu.upload(&host_model.w2).unwrap();
    let mut b2 = gpu.upload(&host_model.b2).unwrap();

    let mut tape = Tape::new(gpu.clone());
    let mut optim = AdamW::new(gpu.clone(), AdamWConfig::nanolab(2e-2, 1e-4));

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..10 {
        let vx = tape.frozen_leaf(x.clone()).unwrap();
        let vy = tape.frozen_leaf(y.clone()).unwrap();
        let vw1 = tape.leaf(w1.clone()).unwrap();
        let vb1 = tape.leaf(b1.clone()).unwrap();
        let vw2 = tape.leaf(w2.clone()).unwrap();
        let vb2 = tape.leaf(b2.clone()).unwrap();

        let h = tape.linear_bias(vx, vw1, vb1).unwrap();
        let h = tape.tanh(h).unwrap();
        let pred = tape.linear_bias(h, vw2, vb2).unwrap();
        let loss = tape.mse_loss(pred, vy).unwrap();

        let loss_val = gpu
            .download(tape.value(loss).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        if step == 0 {
            first_loss = loss_val;
        }
        last_loss = loss_val;

        let grads = tape
            .backward_and_take_grads(loss, &[vw1, vb1, vw2, vb2])
            .unwrap();

        let readbacks_before = budget.device_readbacks();
        let downloads_before = gpu.counters().download_calls.load(Ordering::SeqCst);
        let batch_before = gpu.counters().adamw_step_batch_calls.load(Ordering::SeqCst);
        let finite_before = gpu
            .counters()
            .check_grads_finite_calls
            .load(Ordering::SeqCst);
        let syncs_before = gpu.counters().sync_calls.load(Ordering::SeqCst);

        optim
            .step(&mut [&mut w1, &mut b1, &mut w2, &mut b2], &grads)
            .unwrap();

        assert_eq!(
            budget.device_readbacks(),
            readbacks_before,
            "AdamW::step must perform zero full-gradient host readbacks"
        );
        assert_eq!(
            gpu.counters().download_calls.load(Ordering::SeqCst),
            downloads_before
        );
        assert_eq!(
            gpu.counters().adamw_step_batch_calls.load(Ordering::SeqCst),
            batch_before + 1,
            "AdamW::step must dispatch via adamw_step_batch"
        );
        assert_eq!(
            gpu.counters()
                .check_grads_finite_calls
                .load(Ordering::SeqCst),
            finite_before + 1,
            "AdamW::step must check finiteness via check_grads_finite"
        );
        assert_eq!(
            gpu.counters().sync_calls.load(Ordering::SeqCst),
            syncs_before,
            "AdamW::step must not perform redundant syncs"
        );
    }

    assert!(last_loss < first_loss);
    assert_eq!(optim.step_count(0), Some(10));
}

#[test]
fn mock_gpu_adamw_non_finite_grads_leave_state_untouched() {
    let budget = Budget::new(1 << 20);
    let gpu = MockGpuBackend::new(budget.clone());

    let mut p0 = gpu
        .upload(&Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0], &[2, 2], &budget).unwrap())
        .unwrap();
    let mut p1 = gpu
        .upload(&Tensor::from_f32(&[-0.5, 1.5, -1.0, 2.0], &[2, 2], &budget).unwrap())
        .unwrap();
    let g0 = gpu
        .upload(&Tensor::from_f32(&[0.1, -0.2, 0.3, -0.4], &[2, 2], &budget).unwrap())
        .unwrap();
    let g1 = gpu
        .upload(&Tensor::from_f32(&[-0.3, 0.2, -0.1, 0.5], &[2, 2], &budget).unwrap())
        .unwrap();

    let mut optim = AdamW::new(gpu.clone(), AdamWConfig::nanolab(1e-2, 1e-2));
    optim.step(&mut [&mut p0, &mut p1], &[&g0, &g1]).unwrap();

    let snap_p0 = bits(&gpu.download(&p0).unwrap());
    let snap_p1 = bits(&gpu.download(&p1).unwrap());
    let snap_m1_0 = bits(&gpu.download(optim.moment1(0).unwrap()).unwrap());
    let snap_m2_0 = bits(&gpu.download(optim.moment2(0).unwrap()).unwrap());
    let snap_m1_1 = bits(&gpu.download(optim.moment1(1).unwrap()).unwrap());
    let snap_m2_1 = bits(&gpu.download(optim.moment2(1).unwrap()).unwrap());

    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e20f32] {
        let bad_g1 = gpu
            .upload(&Tensor::from_f32(&[0.1, bad_val, 0.2, 0.3], &[2, 2], &budget).unwrap())
            .unwrap();
        let err = optim.step(&mut [&mut p0, &mut p1], &[&g0, &bad_g1]);
        assert!(
            matches!(err, Err(OjasError::NonFinite { .. })),
            "expected NonFinite for bad_val={bad_val}, got {err:?}"
        );
        assert_eq!(bits(&gpu.download(&p0).unwrap()), snap_p0);
        assert_eq!(bits(&gpu.download(&p1).unwrap()), snap_p1);
        assert_eq!(
            bits(&gpu.download(optim.moment1(0).unwrap()).unwrap()),
            snap_m1_0
        );
        assert_eq!(
            bits(&gpu.download(optim.moment2(0).unwrap()).unwrap()),
            snap_m2_0
        );
        assert_eq!(
            bits(&gpu.download(optim.moment1(1).unwrap()).unwrap()),
            snap_m1_1
        );
        assert_eq!(
            bits(&gpu.download(optim.moment2(1).unwrap()).unwrap()),
            snap_m2_1
        );
        assert_eq!(optim.step_count(0), Some(1));
        assert_eq!(optim.step_count(1), Some(1));
    }
}
