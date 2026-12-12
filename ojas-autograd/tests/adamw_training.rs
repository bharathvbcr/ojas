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

use ojas_autograd::{AdamW, Tape};
use ojas_core::{AdamWConfig, Budget, DType, Numerics, OjasError, Tensor};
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
struct MockDevBuf {
    host: Tensor,
    reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl ojas_core::DeviceBuffer for MockDevBuf {
    fn backend(&self) -> ojas_core::BackendId {
        ojas_core::BackendId::Wgpu
    }
    fn byte_len(&self) -> usize {
        self.host.to_ne_bytes().unwrap().len()
    }
    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        self.reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let bytes = self.host.to_ne_bytes()?;
        Ok(bytes[offset..offset + len].to_vec())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[derive(Clone)]
struct MockDeviceBackend {
    cpu: CpuBackend,
    budget: Budget,
    reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    downloads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    syncs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    finite_checks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    adamw_batches: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl MockDeviceBackend {
    fn new(budget: Budget) -> Self {
        Self {
            cpu: CpuBackend::with_threads(budget.clone(), 1).unwrap(),
            budget,
            reads: Default::default(),
            downloads: Default::default(),
            syncs: Default::default(),
            finite_checks: Default::default(),
            adamw_batches: Default::default(),
        }
    }

    fn require_dev(&self, op: &'static str, t: &Tensor) -> Result<Tensor, OjasError> {
        let Some(buf) = t.device_buffer() else {
            return Err(OjasError::Placement {
                op,
                expected: Some(ojas_core::BackendId::Wgpu),
                found: t.device(),
            });
        };
        let Some(mb) = buf.as_any().downcast_ref::<MockDevBuf>() else {
            return Err(OjasError::Placement {
                op,
                expected: Some(ojas_core::BackendId::Wgpu),
                found: Some(buf.backend()),
            });
        };
        if mb.host.dtype() == DType::F32 {
            Tensor::from_f32(&mb.host.to_f32_vec()?, mb.host.shape(), &self.budget)
        } else {
            Ok(mb.host.clone())
        }
    }

    fn wrap(&self, host: Tensor) -> Result<Tensor, OjasError> {
        let shape = host.shape().to_vec();
        let dtype = host.dtype();
        Tensor::from_device(
            std::sync::Arc::new(MockDevBuf {
                host,
                reads: std::sync::Arc::clone(&self.reads),
            }),
            &shape,
            dtype,
            &self.budget,
        )
    }
}

impl ojas_core::BackendCore for MockDeviceBackend {
    fn id(&self) -> ojas_core::BackendId {
        ojas_core::BackendId::Wgpu
    }
    fn budget(&self) -> &Budget {
        &self.budget
    }
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        if tensor.device() == Some(ojas_core::BackendId::Wgpu) {
            return Ok(tensor.clone());
        }
        self.wrap(tensor.clone())
    }
    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.downloads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.require_dev("download", tensor)
    }
    fn sync(&self) -> Result<(), OjasError> {
        self.syncs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

impl ojas_core::BackendFloat for MockDeviceBackend {
    fn silu_forward(&self, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn silu_backward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn mul_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn mul_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        unreachable!()
    }
    fn residual_add_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn residual_add_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        unreachable!()
    }
    fn clip_grad_norm(&self, _: &mut [Tensor], _: f32) -> Result<f32, OjasError> {
        unreachable!()
    }
}
impl ojas_core::BackendInt for MockDeviceBackend {}

impl ojas_core::BackendModule for MockDeviceBackend {
    fn embedding_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn embedding_backward(&self, _: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn linear_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn linear_backward(
        &self,
        _: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        unreachable!()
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
    ) -> Result<ojas_core::PerHeadGateGrad, OjasError> {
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
    ) -> Result<ojas_core::ValueResidualGrad, OjasError> {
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
    fn muon_ns5_step(
        &self,
        _: &mut Tensor,
        _: &Tensor,
        _: &mut Tensor,
        _: ojas_core::MuonNs5Config,
    ) -> Result<(), OjasError> {
        unreachable!()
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
        let mut p = self.require_dev("adamw_step", param)?;
        let g = self.require_dev("adamw_step", grad)?;
        let mut m1 = self.require_dev("adamw_step", moment1)?;
        let mut m2 = self.require_dev("adamw_step", moment2)?;
        self.cpu
            .adamw_step(&mut p, &g, &mut m1, &mut m2, step, config)?;
        *param = self.wrap(p)?;
        *moment1 = self.wrap(m1)?;
        *moment2 = self.wrap(m2)?;
        Ok(())
    }

    fn adamw_step_batch(
        &self,
        entries: &mut [ojas_core::AdamWBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.adamw_batches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut ps = Vec::with_capacity(entries.len());
        let mut gs = Vec::with_capacity(entries.len());
        let mut m1s = Vec::with_capacity(entries.len());
        let mut m2s = Vec::with_capacity(entries.len());
        let mut cfgs = Vec::with_capacity(entries.len());
        for e in entries.iter() {
            ps.push(self.require_dev("adamw_step_batch", e.param)?);
            gs.push(self.require_dev("adamw_step_batch", e.grad)?);
            m1s.push(self.require_dev("adamw_step_batch", e.moment1)?);
            m2s.push(self.require_dev("adamw_step_batch", e.moment2)?);
            cfgs.push(e.config);
        }
        {
            let mut cpu_entries: Vec<ojas_core::AdamWBatchEntry<'_>> = ps
                .iter_mut()
                .zip(m1s.iter_mut())
                .zip(m2s.iter_mut())
                .zip(gs.iter())
                .zip(cfgs.iter())
                .map(|((((p, m1), m2), g), &config)| ojas_core::AdamWBatchEntry {
                    param: p,
                    grad: g,
                    moment1: m1,
                    moment2: m2,
                    config,
                })
                .collect();
            self.cpu
                .adamw_step_batch(&mut cpu_entries, step, grad_scale)?;
        }
        for (((e, p), m1), m2) in entries.iter_mut().zip(ps).zip(m1s).zip(m2s) {
            *e.param = self.wrap(p)?;
            *e.moment1 = self.wrap(m1)?;
            *e.moment2 = self.wrap(m2)?;
        }
        Ok(())
    }

    fn check_grads_finite(&self, grads: &[&Tensor], max_abs: Option<f32>) -> Result<(), OjasError> {
        self.finite_checks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let host_grads: Vec<Tensor> = grads
            .iter()
            .map(|g| self.require_dev("check_grads_finite", g))
            .collect::<Result<_, _>>()?;
        let refs: Vec<&Tensor> = host_grads.iter().collect();
        self.cpu.check_grads_finite(&refs, max_abs)
    }
}

#[test]
fn autograd_adamw_uses_device_finite_check_and_batched_step_with_zero_downloads() {
    use ojas_core::BackendCore;
    use std::sync::atomic::Ordering::Relaxed;

    let budget = Budget::new(1 << 22);
    let backend = MockDeviceBackend::new(budget.clone());

    let mut p0 = backend
        .upload(&Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0], &[2, 2], &budget).unwrap())
        .unwrap();
    let mut p1 = backend
        .upload(&Tensor::from_f32(&[-0.5, 1.5], &[2], &budget).unwrap())
        .unwrap();
    let g0 = backend
        .upload(&Tensor::from_f32(&[0.1, -0.2, 0.3, -0.4], &[2, 2], &budget).unwrap())
        .unwrap();
    let g1 = backend
        .upload(&Tensor::from_f32(&[-0.3, 0.2], &[2], &budget).unwrap())
        .unwrap();

    let mut optim = AdamW::new(backend.clone(), AdamWConfig::nanolab(1e-2, 1e-2));
    optim.step(&mut [&mut p0, &mut p1], &[&g0, &g1]).unwrap();

    assert_eq!(backend.downloads.load(Relaxed), 0);
    assert_eq!(backend.reads.load(Relaxed), 0);
    assert_eq!(backend.syncs.load(Relaxed), 0);
    assert_eq!(backend.finite_checks.load(Relaxed), 1);
    assert_eq!(backend.adamw_batches.load(Relaxed), 1);
    assert_eq!(optim.step_count(0), Some(1));
    assert_eq!(optim.step_count(1), Some(1));

    // Non-finite / > GRAD_ABS_LIMIT leaves params untouched on device.
    let snap0 = bits(&backend.download(&p0).unwrap());
    let snap1 = bits(&backend.download(&p1).unwrap());
    let bad_g1 = backend
        .upload(&Tensor::from_f32(&[0.1, 1e20], &[2], &budget).unwrap())
        .unwrap();
    let err = optim.step(&mut [&mut p0, &mut p1], &[&g0, &bad_g1]);
    assert!(matches!(err, Err(OjasError::NonFinite { .. })));
    assert_eq!(bits(&backend.download(&p0).unwrap()), snap0);
    assert_eq!(bits(&backend.download(&p1).unwrap()), snap1);
    assert_eq!(optim.step_count(0), Some(1));
    assert_eq!(optim.step_count(1), Some(1));
}
