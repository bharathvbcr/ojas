use std::sync::Arc;

use crate::decision::{self, DECISION_STEP_RESULT_BYTES, RISK_COVERAGE_POINT_BYTES};
use crate::engine::ALLOCATING_OPS;
use crate::load::{DEVICE_CPU, DEVICE_CUDA};
use crate::profile::{profile_request, Field, FLAG_DEVICE_CUDA, PROFILE_VERSION};
use crate::session;
use crate::tests::{call, guard};
use crate::wire::{tag, Writer};
use crate::{
    OP_CALIBRATE_FIT, OP_CALIBRATE_REPORT, OP_CALIBRATE_SCORE, OP_DECISION_NEW, OP_DECISION_RESUME,
    OP_DECISION_SAVE, OP_DECISION_SCORE, OP_DECISION_TRAIN_OPEN, OP_DECISION_TRAIN_STEP, OP_FREE,
    OP_THRESHOLD_EVAL, OP_THRESHOLD_SOLVE,
};

fn never() -> crate::gate::Check {
    Box::new(|| Ok(()))
}

fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn read_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_f32(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_f64(bytes: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn decision_new_payload(
    device: u32,
    budget: u64,
    input_dim: u32,
    hidden: &[u32],
    seed: u64,
) -> Vec<u8> {
    let mut w = Writer::default()
        .u32(tag::DEVICE, device)
        .u64(tag::BUDGET, budget)
        .u32(tag::INPUT_DIM, input_dim)
        .u64(tag::SEED, seed)
        .u32(tag::ACTIVATION, 1) // GELU
        .u32(tag::USE_LAYER_NORM, 1)
        .u32(tag::USE_BIAS, 1);
    if !hidden.is_empty() {
        w = w.u32s(tag::HIDDEN_DIMS, hidden);
    }
    w.finish()
}

fn linear_separable_batch() -> (u32, Vec<f32>, Vec<f32>) {
    let features = vec![
        2.0, 1.5, 1.0, 0.5, 1.8, 1.2, 0.8, 0.4, 1.5, 1.0, 1.2, 0.6, 2.2, 0.9, 1.1, 0.7, -2.0, -1.5,
        -1.0, -0.5, -1.8, -1.2, -0.8, -0.4, -1.5, -1.0, -1.2, -0.6, -2.2, -0.9, -1.1, -0.7,
    ];
    let labels = vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    (8, features, labels)
}

#[test]
fn decision_bce_train_score_save_resume_and_calibrate_on_cpu() {
    let _g = guard();
    session::clear_sessions();
    let dir = std::env::temp_dir().join(format!("ojas-capi-decision-cpu-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    session::set_model_root(dir.to_str().unwrap()).unwrap();

    // 1. Create a 2-layer binary decision MLP on CPU.
    let req = decision_new_payload(DEVICE_CPU, 32 << 20, 4, &[8], 42);
    let resp = call(OP_DECISION_NEW, &req).unwrap();
    assert_eq!(resp.len(), 20);
    let id = read_u64(&resp, 0);
    let tensors = read_u32(&resp, 8);
    assert!(id > 0);
    assert!(tensors >= 4);

    // 2. Open trainer (AdamW + pos_weight).
    let open_req = Writer::default()
        .u32(tag::OPTIMIZER, 0) // AdamW
        .f64(tag::LR, 0.05)
        .f64(tag::WEIGHT_DECAY, 0.01)
        .f32(tag::POS_WEIGHT, 1.5)
        .f32(tag::GRAD_CLIP, 1.0)
        .finish_after(&id.to_le_bytes());
    let open_resp = call(OP_DECISION_TRAIN_OPEN, &open_req).unwrap();
    assert!(open_resp.is_empty());

    // 3. Run 40 BCE training steps and verify loss decreases cleanly.
    let (samples, features, labels) = linear_separable_batch();
    let mut first_loss = None;
    let mut last_loss = 0.0f32;
    for step_idx in 1..=40u64 {
        let step_req = Writer::default()
            .u32(tag::SAMPLES, samples)
            .f32s(tag::FEATURES, &features)
            .f32s(tag::LABELS, &labels)
            .finish_after(&id.to_le_bytes());
        let step_resp = call(OP_DECISION_TRAIN_STEP, &step_req).unwrap();
        assert_eq!(step_resp.len(), DECISION_STEP_RESULT_BYTES);
        let loss = read_f32(&step_resp, 0);
        let grad_norm = read_f32(&step_resp, 4);
        let lr = read_f64(&step_resp, 8);
        let step = read_u64(&step_resp, 16);
        let n_samples = read_u64(&step_resp, 24);
        assert_eq!(step, step_idx);
        assert_eq!(n_samples, u64::from(samples));
        assert!(loss.is_finite(), "loss must be finite: {loss}");
        assert!(
            grad_norm.is_finite(),
            "grad_norm must be finite: {grad_norm}"
        );
        assert!((lr - 0.05).abs() < 1e-12);
        if first_loss.is_none() {
            first_loss = Some(loss);
        }
        last_loss = loss;
    }
    assert!(
        last_loss < first_loss.unwrap() * 0.2,
        "expected BCE loss to drop significantly: first={} last={}",
        first_loss.unwrap(),
        last_loss
    );

    // 4. Score the batch and verify positive samples > 0 logit, negative < 0 logit.
    let score_req = Writer::default()
        .u32(tag::SAMPLES, samples)
        .f32s(tag::FEATURES, &features)
        .finish_after(&id.to_le_bytes());
    let score_resp = call(OP_DECISION_SCORE, &score_req).unwrap();
    let logits = read_f32s(&score_resp);
    assert_eq!(logits.len(), samples as usize);
    for (i, &logit) in logits.iter().enumerate().take(4) {
        assert!(logit > 0.0, "pos logit[{i}]={logit}");
    }
    for (i, &logit) in logits.iter().enumerate().take(8).skip(4) {
        assert!(logit < 0.0, "neg logit[{i}]={logit}");
    }

    // 5. Fit temperature calibrator attached to the session.
    let cal_fit_req = Writer::default()
        .u32(tag::CAL_METHOD, 0) // Temperature
        .f32s(tag::LOGITS, &logits)
        .f32s(tag::LABELS, &labels)
        .u64(tag::SESSION_ID, id)
        .finish();
    let cal_fit_resp = call(OP_CALIBRATE_FIT, &cal_fit_req).unwrap();
    assert_eq!(read_u32(&cal_fit_resp, 0), 0); // Temperature method
    let nll_before = read_f32(&cal_fit_resp, 4);
    let nll_after = read_f32(&cal_fit_resp, 8);
    assert!(nll_before.is_finite() && nll_after.is_finite());
    let param_count_cal = read_u32(&cal_fit_resp, 24) as usize;
    assert_eq!(param_count_cal, 1);
    let cal_params = read_f32s(&cal_fit_resp[28..28 + param_count_cal * 4]);
    assert!(cal_params[0].is_finite() && cal_params[0] > 0.0);

    // 6. Score with attached calibrator via OP_CALIBRATE_SCORE.
    let cal_score_req = Writer::default()
        .u64(tag::SESSION_ID, id)
        .f32s(tag::LOGITS, &logits)
        .finish();
    let cal_score_resp = call(OP_CALIBRATE_SCORE, &cal_score_req).unwrap();
    let cal_probs = read_f32s(&cal_score_resp);
    assert_eq!(cal_probs.len(), logits.len());
    for &p in &cal_probs {
        assert!((0.0..=1.0).contains(&p));
    }

    // 7. Save checkpoint and resume into a brand new session; verify bit-for-bit logits + attached calibrator.
    let mut save_req = id.to_le_bytes().to_vec();
    save_req.extend_from_slice(b"ckpt");
    call(OP_DECISION_SAVE, &save_req).unwrap();

    call(OP_FREE, &id.to_le_bytes()).unwrap();

    let resume_req = Writer::default()
        .u32(tag::DEVICE, DEVICE_CPU)
        .u64(tag::BUDGET, 32 << 20)
        .str(tag::PATH, "ckpt")
        .finish();
    let resume_resp = call(OP_DECISION_RESUME, &resume_req).unwrap();
    assert_eq!(resume_resp.len(), 20);
    let id2 = read_u64(&resume_resp, 0);
    assert!(id2 > 0);

    let score_req2 = Writer::default()
        .u32(tag::SAMPLES, samples)
        .f32s(tag::FEATURES, &features)
        .finish_after(&id2.to_le_bytes());
    let score_resp2 = call(OP_DECISION_SCORE, &score_req2).unwrap();
    let logits2 = read_f32s(&score_resp2);
    assert_eq!(logits, logits2, "resumed logits must match saved model");

    // Verify the attached calibrator was persisted and restored.
    let cal_score_req2 = Writer::default()
        .u64(tag::SESSION_ID, id2)
        .f32s(tag::LOGITS, &logits2)
        .finish();
    let cal_score_resp2 = call(OP_CALIBRATE_SCORE, &cal_score_req2).unwrap();
    let cal_probs2 = read_f32s(&cal_score_resp2);
    assert_eq!(
        cal_probs, cal_probs2,
        "resumed calibrator must match saved calibrator"
    );

    call(OP_FREE, &id2.to_le_bytes()).unwrap();
    assert_eq!(session::session_count(), 0);
    assert_eq!(crate::memory_ceiling().unwrap().1, 0, "leaked budget bytes");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn calibrate_all_methods_report_and_dual_threshold_solver_and_eval() {
    let _g = guard();
    let logits: Vec<f32> = vec![-3.0, -2.1, -1.2, -0.4, 0.3, 1.1, 2.0, 3.2];
    let labels: Vec<f32> = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    // Fit + score for Temperature (0), Platt (1), and Isotonic (2).
    for method in [0u32, 1, 2] {
        let fit_req = Writer::default()
            .u32(tag::CAL_METHOD, method)
            .f32s(tag::LOGITS, &logits)
            .f32s(tag::LABELS, &labels)
            .finish();
        let fit_resp = call(OP_CALIBRATE_FIT, &fit_req).unwrap();
        assert_eq!(read_u32(&fit_resp, 0), method);
        let n_params = read_u32(&fit_resp, 24) as usize;
        assert!(n_params >= 1);
        let params = read_f32s(&fit_resp[28..28 + n_params * 4]);

        let score_req = Writer::default()
            .u32(tag::CAL_METHOD, method)
            .f32s(tag::CAL_PARAMS, &params)
            .f32s(tag::LOGITS, &logits)
            .finish();
        let score_resp = call(OP_CALIBRATE_SCORE, &score_req).unwrap();
        let probs = read_f32s(&score_resp);
        assert_eq!(probs.len(), logits.len());
        // Monotonicity: higher logits yield non-decreasing calibrated probabilities.
        for pair in probs.windows(2) {
            assert!(
                pair[0] <= pair[1] + 1e-6,
                "method {method}: non-monotonic probs: {probs:?}"
            );
        }
    }

    // Calibration report (FixedWidth = 0 and EqualMass = 1).
    let probs = vec![0.05, 0.12, 0.25, 0.42, 0.58, 0.78, 0.89, 0.96];
    for strategy in [0u32, 1] {
        let rep_req = Writer::default()
            .f32s(tag::PROBS, &probs)
            .f32s(tag::LABELS, &labels)
            .u32(tag::CAL_NUM_BINS, 4)
            .u32(tag::CAL_BIN_STRATEGY, strategy)
            .finish();
        let rep_resp = call(OP_CALIBRATE_REPORT, &rep_req).unwrap();
        assert!(rep_resp.len() >= 44);
        let sample_count = read_u64(&rep_resp, 0);
        let ece = read_f64(&rep_resp, 8);
        let mce = read_f64(&rep_resp, 16);
        let brier = read_f64(&rep_resp, 24);
        let nll = read_f64(&rep_resp, 32);
        let n_bins = read_u32(&rep_resp, 40) as usize;
        assert_eq!(sample_count, probs.len() as u64);
        assert!(ece.is_finite() && (0.0..=1.0).contains(&ece));
        assert!(mce.is_finite() && mce >= ece - 1e-9);
        assert!(brier.is_finite() && brier >= 0.0);
        assert!(nll.is_finite() && nll >= 0.0);
        assert_eq!(n_bins, 4);
        assert_eq!(rep_resp.len(), 44 + n_bins * 48);
    }

    // Dual-threshold solve + eval.
    let solve_req = Writer::default()
        .f32s(tag::PROBS, &probs)
        .f32s(tag::LABELS, &labels)
        .f32(tag::FP_COST, 2.0)
        .f32(tag::FN_COST, 2.0)
        .f32(tag::ABSTAIN_COST, 0.25)
        .f32(tag::MIN_COVERAGE, 0.5)
        .f32(tag::MAX_SELECTIVE_RISK, 0.25)
        .u32(tag::MAX_CANDIDATES, 64)
        .finish();
    let solve_resp = call(OP_THRESHOLD_SOLVE, &solve_req).unwrap();
    assert!(solve_resp.len() >= RISK_COVERAGE_POINT_BYTES + 4);
    let t_low = read_f64(&solve_resp, 0);
    let t_high = read_f64(&solve_resp, 8);
    assert!((0.0..=1.0).contains(&t_low));
    assert!((0.0..=1.0).contains(&t_high));
    assert!(t_low <= t_high);
    let frontier_len = read_u32(&solve_resp, RISK_COVERAGE_POINT_BYTES) as usize;
    assert_eq!(
        solve_resp.len(),
        RISK_COVERAGE_POINT_BYTES + 4 + frontier_len * RISK_COVERAGE_POINT_BYTES
    );

    let eval_req = Writer::default()
        .f32s(tag::PROBS, &probs)
        .f32s(tag::LABELS, &labels)
        .f32(tag::T_LOW, t_low as f32)
        .f32(tag::T_HIGH, t_high as f32)
        .f32(tag::FP_COST, 2.0)
        .f32(tag::FN_COST, 2.0)
        .f32(tag::ABSTAIN_COST, 0.25)
        .finish();
    let eval_resp = call(OP_THRESHOLD_EVAL, &eval_req).unwrap();
    assert_eq!(eval_resp[0], 1);
    let coverage = read_f64(&eval_resp, 1 + 16);
    assert!((0.5 - 1e-6..=1.0).contains(&coverage));
    let n_outcomes = read_u32(&eval_resp, 1 + RISK_COVERAGE_POINT_BYTES) as usize;
    assert_eq!(n_outcomes, probs.len());
    assert_eq!(
        eval_resp.len(),
        1 + RISK_COVERAGE_POINT_BYTES + 4 + n_outcomes
    );
}

#[test]
fn device_cuda_profile_and_decision_fail_closed_without_provider_and_work_with_provider() {
    use ojas_core::{Backend, Budget};
    use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryReport};

    struct MockCudaProvider;
    impl crate::ExternalDeviceProvider for MockCudaProvider {
        fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
            Ok(Arc::new(ojas_cpu::CpuBackend::new(budget)))
        }
        fn memory_probe(
            &self,
            _backend: &(dyn Backend + Send + Sync),
        ) -> Option<crate::ExternalMemory> {
            Some(crate::ExternalMemory {
                kind: Device::Cuda,
                memory_bytes: MemoryReport::Known(12u64 << 30),
                resident_bytes: MemoryReport::Known(256u64 << 20),
                pool_cache_bytes: MemoryReport::Known(64u64 << 20),
                architecture: MemoryArchitecture::Discrete,
            })
        }
    }

    struct UnregisterGuard(u32);
    impl Drop for UnregisterGuard {
        fn drop(&mut self) {
            let _ = crate::unregister_external_device_provider(self.0);
        }
    }

    let _g = guard();
    session::clear_sessions();

    // Without a CUDA provider/plugin, both OP_DECISION_NEW and OP_SYSTEM_PROFILE(FLAG_DEVICE_CUDA) fail closed.
    let cuda_req = decision_new_payload(DEVICE_CUDA, 32 << 20, 4, &[], 7);
    let err = call(OP_DECISION_NEW, &cuda_req).unwrap_err();
    assert_eq!(err, crate::cuda_refused());

    let mut prof_req = (1u64 << 30).to_le_bytes().to_vec();
    prof_req.extend_from_slice(&FLAG_DEVICE_CUDA.to_le_bytes());
    let prof_err = profile_request(&prof_req, never()).unwrap_err();
    assert_eq!(prof_err, crate::cuda_refused());

    // Register mock CUDA provider: both profile and decision session succeed.
    crate::register_external_device_provider(DEVICE_CUDA, Arc::new(MockCudaProvider)).unwrap();
    let _unreg = UnregisterGuard(DEVICE_CUDA);

    let resp = profile_request(&prof_req, never()).unwrap();
    assert_eq!(read_u32(&resp, 0), PROFILE_VERSION);
    let count = read_u32(&resp, 4) as usize;
    let mut vals = Vec::with_capacity(count);
    for i in 0..count {
        let off = 8 + i * 9;
        let known = resp[off] != 0;
        let v = read_u64(&resp, off + 1);
        vals.push(known.then_some(v));
    }
    assert_eq!(vals[Field::DeviceMemoryBytes as usize], Some(12u64 << 30));
    assert_eq!(
        vals[Field::DevicePoolCacheBytes as usize],
        Some(64u64 << 20)
    );
    assert_eq!(vals[Field::DeviceSharesHost as usize], Some(0));

    let created = call(OP_DECISION_NEW, &cuda_req).unwrap();
    let id = read_u64(&created, 0);
    assert!(id > 0);
    call(OP_FREE, &id.to_le_bytes()).unwrap();
    assert_eq!(session::session_count(), 0);
}

#[test]
fn decision_save_is_exempt_from_allocating_ops_and_cancel_aborts_without_mutating() {
    let _g = guard();

    // Critical-pressure admission invariant: OP_DECISION_SAVE must NOT be in ALLOCATING_OPS,
    // while allocating decision/calibration ops MUST be in ALLOCATING_OPS.
    assert!(!ALLOCATING_OPS.contains(&OP_DECISION_SAVE));
    assert!(!ALLOCATING_OPS.contains(&OP_FREE));
    assert!(ALLOCATING_OPS.contains(&OP_DECISION_NEW));
    assert!(ALLOCATING_OPS.contains(&OP_DECISION_TRAIN_STEP));
    assert!(ALLOCATING_OPS.contains(&OP_DECISION_SCORE));
    assert!(ALLOCATING_OPS.contains(&OP_DECISION_RESUME));
    assert!(ALLOCATING_OPS.contains(&OP_CALIBRATE_FIT));

    // Cancellation mid-step must abort without mutating weights.
    let req = decision_new_payload(DEVICE_CPU, 32 << 20, 4, &[], 11);
    let resp = call(OP_DECISION_NEW, &req).unwrap();
    let id = read_u64(&resp, 0);

    let open_req = Writer::default()
        .u32(tag::OPTIMIZER, 0)
        .f64(tag::LR, 0.1)
        .finish_after(&id.to_le_bytes());
    call(OP_DECISION_TRAIN_OPEN, &open_req).unwrap();

    let (samples, features, labels) = linear_separable_batch();
    let score_req = Writer::default()
        .u32(tag::SAMPLES, samples)
        .f32s(tag::FEATURES, &features)
        .finish_after(&id.to_le_bytes());
    let before = call(OP_DECISION_SCORE, &score_req).unwrap();

    let step_req = Writer::default()
        .u32(tag::SAMPLES, samples)
        .f32s(tag::FEATURES, &features)
        .f32s(tag::LABELS, &labels)
        .finish_after(&id.to_le_bytes());
    let err = decision::train_step_request(
        &step_req,
        Box::new(|| Err("cancelled: test cancel".to_string())),
    )
    .unwrap_err();
    assert!(
        err.contains("cancelled") || err.contains("canceled") || err.contains("E_CANCEL"),
        "unexpected cancel error: {err}"
    );

    let after = call(OP_DECISION_SCORE, &score_req).unwrap();
    assert_eq!(before, after, "cancelled step must not mutate weights");

    call(OP_FREE, &id.to_le_bytes()).unwrap();
}
