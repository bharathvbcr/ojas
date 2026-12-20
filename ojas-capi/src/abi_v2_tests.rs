//! Unit and integration tests for ABI v2 opcodes (`23..=33`), `FLAG_DEVICE_CUDA`,
//! and CUDA plugin VRAM aggregation in [`crate::device_memory_stats`].

use std::path::Path;
use std::sync::Arc;

use gusset::JobOutput;
use ojas_core::{Backend, Budget};
use ojas_device::{Device, DeviceError, MemoryArchitecture, MemoryReport};

use crate::control::{
    CONTROL_CLEAR_CUDA_PLUGIN, CONTROL_SET_CUDA_PLUGIN, CONTROL_SET_MODEL_ROOT,
    CONTROL_SET_PLUGIN_ROOT,
};
use crate::engine::{
    context_for, dispatch, OPCODES, OP_CALIBRATE_APPLY, OP_CALIBRATE_FIT, OP_CALIBRATE_REPORT,
    OP_CONTROL, OP_DECISION_BCE_STEP, OP_DECISION_NEW, OP_DECISION_SCORE, OP_DPO_OPEN, OP_DPO_STEP,
    OP_FREE, OP_NEW, OP_SYSTEM_PROFILE, OP_THRESHOLD_EVAL, OP_THRESHOLD_SOLVE,
};
use crate::external::{
    register_external_device_provider, unregister_external_device_provider, ExternalDeviceProvider,
    ExternalMemory,
};
use crate::load::DEVICE_CUDA;
use crate::plugin::{
    clear_cuda_plugin, make_plugin_info, plugin_abi_field_layout, register_plugin_loader,
    set_cuda_plugin, set_plugin_root, PluginAbiFields, PluginCallError, PluginInfo, PluginLibrary,
    PluginLoader, PluginMemory,
};
use crate::profile::{FLAG_DEVICE_CUDA, PROFILE_VERSION};
use crate::wire::{tag, Reader, Writer};
use crate::{clear_sessions, device_memory_stats, OJAS_ABI_VERSION};

fn run_op(opcode: u32, payload: &[u8]) -> Result<Vec<u8>, String> {
    let ctx = context_for(opcode, false);
    let out = dispatch(&ctx, payload)?;
    Ok(match out {
        JobOutput::Bytes(b) => b,
        JobOutput::Allocated(a) => a.to_vec(),
        _ => unreachable!("unexpected JobOutput variant"),
    })
}

fn decode_session_id(bytes: &[u8]) -> u64 {
    assert_eq!(bytes.len(), 20);
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_f64(r: &mut Reader<'_>) -> f64 {
    f64::from_bits(r.u64().unwrap())
}

#[test]
fn abi_v2_version_and_opcode_table() {
    assert_eq!(OJAS_ABI_VERSION, 2);
    assert!(!OPCODES.contains(&2), "retired opcode 2 must not be reused");
    assert!(!OPCODES.contains(&5), "retired opcode 5 must not be reused");
    for op in [
        OP_CONTROL,
        OP_DECISION_NEW,
        OP_DECISION_SCORE,
        OP_DECISION_BCE_STEP,
        OP_CALIBRATE_FIT,
        OP_CALIBRATE_APPLY,
        OP_CALIBRATE_REPORT,
        OP_THRESHOLD_SOLVE,
        OP_THRESHOLD_EVAL,
        OP_DPO_OPEN,
        OP_DPO_STEP,
    ] {
        assert!(OPCODES.contains(&op), "opcode {op} missing from OPCODES");
    }
}

#[test]
fn control_opcode_routes_root_and_plugin_mutations() {
    let _g = crate::tests::guard();
    let tmp = std::env::temp_dir();
    let tmp_str = tmp.to_str().unwrap();

    // SET_MODEL_ROOT
    let mut payload = CONTROL_SET_MODEL_ROOT.to_le_bytes().to_vec();
    payload.extend_from_slice(&Writer::default().str(tag::PATH, tmp_str).finish());
    let out = run_op(OP_CONTROL, &payload).unwrap();
    assert!(out.is_empty());

    // SET_PLUGIN_ROOT
    let mut payload = CONTROL_SET_PLUGIN_ROOT.to_le_bytes().to_vec();
    payload.extend_from_slice(&Writer::default().str(tag::PATH, tmp_str).finish());
    let out = run_op(OP_CONTROL, &payload).unwrap();
    assert!(out.is_empty());

    // SET_CUDA_PLUGIN with non-existent path fails cleanly
    let mut payload = CONTROL_SET_CUDA_PLUGIN.to_le_bytes().to_vec();
    payload.extend_from_slice(
        &Writer::default()
            .str(tag::PATH, "definitely-missing-plugin.so")
            .finish(),
    );
    assert!(run_op(OP_CONTROL, &payload).is_err());

    // CLEAR_CUDA_PLUGIN succeeds
    let out = run_op(OP_CONTROL, &CONTROL_CLEAR_CUDA_PLUGIN.to_le_bytes()).unwrap();
    assert!(out.is_empty());

    // Unknown subcommand is refused
    assert!(run_op(OP_CONTROL, &999u32.to_le_bytes()).is_err());
}

#[test]
fn decision_new_score_and_bce_step_reduce_loss_on_cpu() {
    let _g = crate::tests::guard();
    clear_sessions();

    let new_payload = Writer::default()
        .u32(tag::IN_FEATURES, 2)
        .u32(tag::USE_BIAS, 1)
        .f64(tag::LR, 0.25)
        .f64(tag::WEIGHT_DECAY, 0.0)
        .u64(tag::SEED, 42)
        .finish();
    let id = decode_session_id(&run_op(OP_DECISION_NEW, &new_payload).unwrap());

    // Linearly separable 2D dataset: x0 > 0 => 1, x0 < 0 => 0.
    let features = vec![2.0f32, 0.5, 1.5, -0.5, -2.0, 0.5, -1.5, -0.5];
    let labels = vec![1.0f32, 1.0, 0.0, 0.0];

    let mut step_payload = id.to_le_bytes().to_vec();
    step_payload.extend_from_slice(
        &Writer::default()
            .u32(tag::BATCH, 4)
            .f32s(tag::FEATURES, &features)
            .f32s(tag::LABELS_F32, &labels)
            .finish(),
    );

    let first = run_op(OP_DECISION_BCE_STEP, &step_payload).unwrap();
    assert_eq!(first.len(), 16);
    let first_loss = f32::from_le_bytes(first[0..4].try_into().unwrap());
    let first_step = u64::from_le_bytes(first[8..16].try_into().unwrap());
    assert_eq!(first_step, 1);
    assert!(first_loss.is_finite());

    let mut last_loss = first_loss;
    for expected_step in 2..=15u64 {
        let out = run_op(OP_DECISION_BCE_STEP, &step_payload).unwrap();
        last_loss = f32::from_le_bytes(out[0..4].try_into().unwrap());
        let step = u64::from_le_bytes(out[8..16].try_into().unwrap());
        assert_eq!(step, expected_step);
    }
    assert!(
        last_loss < first_loss,
        "BCE loss should decrease: first={first_loss}, last={last_loss}"
    );

    // Weighted BCE step with pos_weight + sample_weights also succeeds.
    let mut weighted_payload = id.to_le_bytes().to_vec();
    weighted_payload.extend_from_slice(
        &Writer::default()
            .u32(tag::BATCH, 4)
            .f32s(tag::FEATURES, &features)
            .f32s(tag::LABELS_F32, &labels)
            .f32s(tag::SAMPLE_WEIGHTS, &[1.0, 1.5, 1.0, 0.5])
            .f32(tag::POS_WEIGHT, 1.2)
            .finish(),
    );
    let weighted_out = run_op(OP_DECISION_BCE_STEP, &weighted_payload).unwrap();
    let weighted_loss = f32::from_le_bytes(weighted_out[0..4].try_into().unwrap());
    assert!(weighted_loss.is_finite());

    // Score in eval mode: positive samples should have higher logits than negative samples.
    let mut score_payload = id.to_le_bytes().to_vec();
    score_payload.extend_from_slice(
        &Writer::default()
            .u32(tag::BATCH, 4)
            .f32s(tag::FEATURES, &features)
            .finish(),
    );
    let logits = decode_f32s(&run_op(OP_DECISION_SCORE, &score_payload).unwrap());
    assert_eq!(logits.len(), 4);
    assert!(logits[0] > logits[2], "logits={logits:?}");
    assert!(logits[1] > logits[3], "logits={logits:?}");

    // Freeing releases the decision session.
    run_op(OP_FREE, &id.to_le_bytes()).unwrap();
    assert!(run_op(OP_DECISION_SCORE, &score_payload).is_err());
}

#[test]
fn calibrate_fit_apply_report_and_dual_threshold_round_trip() {
    let logits = vec![-3.0f32, -2.0, -1.0, -0.2, 0.3, 1.2, 2.1, 3.4];
    let labels = vec![0u32, 0, 0, 0, 1, 1, 1, 1];

    // All three calibrator kinds: 0=temperature, 1=platt, 2=isotonic.
    let mut last_probs = Vec::new();
    for kind in [0u32, 1, 2] {
        let fit_payload = Writer::default()
            .u32(tag::CALIBRATOR_KIND, kind)
            .f32s(tag::LOGITS, &logits)
            .u32s(tag::LABELS_U32, &labels)
            .finish();
        let json_bytes = run_op(OP_CALIBRATE_FIT, &fit_payload).unwrap();
        let json_str = std::str::from_utf8(&json_bytes).unwrap();
        assert!(json_str.starts_with('{'), "expected JSON, got {json_str}");

        let apply_payload = Writer::default()
            .str(tag::CALIBRATOR_JSON, json_str)
            .f32s(tag::LOGITS, &logits)
            .finish();
        let probs = decode_f32s(&run_op(OP_CALIBRATE_APPLY, &apply_payload).unwrap());
        assert_eq!(probs.len(), logits.len());
        for &p in &probs {
            assert!((0.0..=1.0).contains(&p), "prob out of [0,1]: {p}");
        }
        assert!(probs.last().unwrap() > probs.first().unwrap());
        last_probs = probs;
    }

    // Calibration report.
    let report_payload = Writer::default()
        .f32s(tag::PROBS, &last_probs)
        .u32s(tag::LABELS_U32, &labels)
        .u32(tag::NUM_BINS, 4)
        .u32(tag::BINNING, 0)
        .finish();
    let report_bytes = run_op(OP_CALIBRATE_REPORT, &report_payload).unwrap();
    let mut r = Reader::new(&report_bytes);
    let total = r.u64().unwrap();
    let ece = read_f64(&mut r);
    let mce = read_f64(&mut r);
    let brier = read_f64(&mut r);
    let log_loss = read_f64(&mut r);
    let n_bins = r.u32().unwrap();
    assert!(ece.is_finite() && ece >= 0.0);
    assert!(mce.is_finite() && mce >= 0.0);
    assert!(brier.is_finite() && brier >= 0.0);
    assert!(log_loss.is_finite() && log_loss >= 0.0);
    assert_eq!(total, labels.len() as u64);
    assert_eq!(n_bins, 4);

    // Dual-threshold solve & eval.
    let solve_payload = Writer::default()
        .f32s(tag::PROBS, &last_probs)
        .u32s(tag::LABELS_U32, &labels)
        .f64(tag::MAX_SELECTIVE_RISK, 0.25)
        .f64(tag::MIN_COVERAGE, 0.5)
        .finish();
    let solve_bytes = run_op(OP_THRESHOLD_SOLVE, &solve_payload).unwrap();
    let mut sr = Reader::new(&solve_bytes);
    let t_low = read_f64(&mut sr);
    let t_high = read_f64(&mut sr);
    let _pt_t_low = read_f64(&mut sr);
    let _pt_t_high = read_f64(&mut sr);
    let coverage = read_f64(&mut sr);
    let _abstain_rate = read_f64(&mut sr);
    let selective_risk = read_f64(&mut sr);
    let expected_cost = read_f64(&mut sr);
    let _accepted = sr.u64().unwrap();
    let _abstained = sr.u64().unwrap();
    let _fp = sr.u64().unwrap();
    let _fn_ = sr.u64().unwrap();
    let frontier_len = sr.u32().unwrap();
    assert!(frontier_len >= 1);
    assert!((0.0..=1.0).contains(&t_low));
    assert!((t_low..=1.0).contains(&t_high));
    assert!((0.0..=1.0).contains(&coverage));
    assert!(selective_risk.is_finite() && expected_cost.is_finite());

    let eval_payload = Writer::default()
        .f32s(tag::PROBS, &last_probs)
        .u32s(tag::LABELS_U32, &labels)
        .f64(tag::T_LOW, t_low)
        .f64(tag::T_HIGH, t_high)
        .finish();
    let eval_bytes = run_op(OP_THRESHOLD_EVAL, &eval_payload).unwrap();
    assert_eq!(eval_bytes[0], 1);
    let mut er = Reader::new(&eval_bytes[1..]);
    let _er_t_low = read_f64(&mut er);
    let _er_t_high = read_f64(&mut er);
    let eval_cov = read_f64(&mut er);
    let _eval_abstain = read_f64(&mut er);
    let _eval_risk = read_f64(&mut er);
    let _eval_cost = read_f64(&mut er);
    let accepted = er.u64().unwrap();
    let abstained = er.u64().unwrap();
    let _eval_fp = er.u64().unwrap();
    let _eval_fn = er.u64().unwrap();
    let outcome_len = er.u32().unwrap();
    assert!((eval_cov - coverage).abs() < 1e-9);
    assert_eq!(accepted + abstained, labels.len() as u64);
    assert_eq!(outcome_len, labels.len() as u32);
}

#[test]
fn dpo_open_and_step_work_with_lora_enabled_and_disabled() {
    let _g = crate::tests::guard();
    clear_sessions();

    for lora_enabled in [true, false] {
        let new_payload = Writer::default()
            .u32(tag::VOCAB, 32)
            .u32(tag::N_LAYER, 1)
            .u32(tag::N_HEAD, 2)
            .u32(tag::N_KV_HEAD, 2)
            .u32(tag::HEAD_DIM, 8)
            .u32(tag::N_EMBD, 16)
            .u32(tag::HIDDEN, 32)
            .u32(tag::MAX_SEQ, 16)
            .f64(tag::ROPE_BASE, 10_000.0)
            .f64(tag::RMS_EPS, 1e-5)
            .u64(tag::SEED, 7)
            .finish();
        let id = decode_session_id(&run_op(OP_NEW, &new_payload).unwrap());

        let mut open_payload = id.to_le_bytes().to_vec();
        open_payload.extend_from_slice(
            &Writer::default()
                .u32(tag::LORA_ENABLED, u32::from(lora_enabled))
                .u32(tag::LORA_RANK, 2)
                .f32(tag::LORA_ALPHA, 4.0)
                .u32(tag::LORA_TARGETS, 0)
                .f64(tag::DPO_BETA, 0.1)
                .f64(tag::LR, 1e-2)
                .u64(tag::SEED, 11)
                .finish(),
        );
        run_op(OP_DPO_OPEN, &open_payload).unwrap();

        let mut step_payload = id.to_le_bytes().to_vec();
        step_payload.extend_from_slice(
            &Writer::default()
                .u32s(tag::CHOSEN, &[1, 2, 3, 4, 5])
                .u32s(tag::REJECTED, &[1, 2, 6, 7, 8])
                .u32(tag::PROMPT_LEN, 2)
                .finish(),
        );
        let out = run_op(OP_DPO_STEP, &step_payload).unwrap();
        assert_eq!(out.len(), crate::dpo::DPO_STEP_OUT_BYTES);
        let mut r = Reader::new(&out);
        let step = r.u64().unwrap();
        let loss = read_f64(&mut r);
        let margin = read_f64(&mut r);
        let reward_chosen = read_f64(&mut r);
        let reward_rejected = read_f64(&mut r);
        let reward_accuracy = read_f64(&mut r);
        let grad_norm = read_f64(&mut r);
        let ref_passes = r.u64().unwrap();
        r.finish().unwrap();

        assert_eq!(step, 1);
        assert!(loss.is_finite() && loss > 0.0);
        assert!(margin.is_finite());
        assert!(reward_chosen.is_finite() && reward_rejected.is_finite());
        assert!((0.0..=1.0).contains(&reward_accuracy));
        assert!(grad_norm.is_finite() && grad_norm >= 0.0);
        assert_eq!(ref_passes, 2);

        run_op(OP_FREE, &id.to_le_bytes()).unwrap();
    }
}

struct MockCudaProvider;

impl ExternalDeviceProvider for MockCudaProvider {
    fn open(&self, budget: Budget) -> Result<Arc<dyn Backend + Send + Sync>, DeviceError> {
        Ok(Arc::new(ojas_cpu::CpuBackend::new(budget)))
    }

    fn memory_probe(&self, _backend: &(dyn Backend + Send + Sync)) -> Option<ExternalMemory> {
        Some(ExternalMemory {
            kind: Device::Cuda,
            memory_bytes: MemoryReport::Known(8 << 30),
            resident_bytes: MemoryReport::Known(1 << 30),
            pool_cache_bytes: MemoryReport::Known(0),
            architecture: MemoryArchitecture::Discrete,
        })
    }
}

#[test]
fn system_profile_flag_device_cuda_fails_closed_and_probes_mock_provider() {
    let _g = crate::tests::guard();
    let _ = unregister_external_device_provider(DEVICE_CUDA);
    clear_cuda_plugin();

    let mut payload = Vec::with_capacity(12);
    payload.extend_from_slice(&(512u64 << 20).to_le_bytes());
    payload.extend_from_slice(&FLAG_DEVICE_CUDA.to_le_bytes());

    // Without CUDA provider/plugin, must fail closed with device_unavailable.
    let err = run_op(OP_SYSTEM_PROFILE, &payload).unwrap_err();
    assert!(
        err.contains("device_unavailable") && err.contains("cuda"),
        "unexpected error: {err}"
    );

    // With mock CUDA ExternalDeviceProvider, must succeed and report device room.
    register_external_device_provider(DEVICE_CUDA, Arc::new(MockCudaProvider)).unwrap();
    let res = run_op(OP_SYSTEM_PROFILE, &payload);
    let _ = unregister_external_device_provider(DEVICE_CUDA);

    let bytes = res.unwrap();
    let mut r = Reader::new(&bytes);
    assert_eq!(r.u32().unwrap(), PROFILE_VERSION);
    let _arch = r.u32().unwrap();
    let _cores = r.u32().unwrap();
    let _simd = r.u32().unwrap();
    let _physical_cores = r.u32().unwrap();
    assert!(
        bytes.len() > 20,
        "profile record should include device fields"
    );
}

struct MockStatsPluginLib {
    info: PluginInfo,
    fields: PluginAbiFields,
}

impl PluginLibrary for MockStatsPluginLib {
    fn info(&self) -> Result<PluginInfo, PluginCallError> {
        Ok(self.info)
    }
    fn abi_fields(&self) -> Result<PluginAbiFields, PluginCallError> {
        Ok(self.fields.clone())
    }
    fn open(&self, _budget_bytes: u64) -> Result<u64, PluginCallError> {
        Ok(1)
    }
    fn rebudget(&self, handle: u64, _budget_bytes: u64) -> Result<u64, PluginCallError> {
        Ok(handle)
    }
    fn close(&self, _handle: u64) {}
    fn memory_probe(&self, _handle: u64) -> Result<PluginMemory, PluginCallError> {
        Ok(PluginMemory {
            struct_size: size_of::<PluginMemory>() as u32,
            struct_align: align_of::<PluginMemory>() as u32,
            device_kind: 4,  // CUDA
            architecture: 0, // Discrete
            known_mask: 0b111,
            reserved: 0,
            memory_bytes: 8 << 30,
            resident_bytes: 32 << 20,
            pool_cache_bytes: 10 << 20,
            host_live_bytes: 0,
        })
    }
    fn tensor_upload(
        &self,
        _handle: u64,
        _dtype: u32,
        _shape: &[usize],
        _bytes: &[u8],
    ) -> Result<u64, PluginCallError> {
        Ok(1)
    }
    fn tensor_download(
        &self,
        _handle: u64,
        _tensor_id: u64,
        _offset: usize,
        _len: usize,
    ) -> Result<Vec<u8>, PluginCallError> {
        Ok(Vec::new())
    }
    fn tensor_free(&self, _handle: u64, _tensor_id: u64) {}
    fn dispatch(&self, _handle: u64, _op: u32, _req: &[u8]) -> Result<Vec<u8>, PluginCallError> {
        Ok(Vec::new())
    }
}

struct MockStatsLoader;

impl PluginLoader for MockStatsLoader {
    fn load(
        &self,
        _fd_path: &Path,
        _canonical_path: &Path,
    ) -> Result<Arc<dyn PluginLibrary>, String> {
        Ok(Arc::new(MockStatsPluginLib {
            info: make_plugin_info(DEVICE_CUDA, 0, "mock-cuda", "0.1.0"),
            fields: plugin_abi_field_layout(),
        }))
    }
}

#[test]
fn device_memory_stats_aggregates_active_cuda_plugin_vram() {
    let _g = crate::tests::guard();
    clear_cuda_plugin();
    let _ = unregister_external_device_provider(DEVICE_CUDA);

    let tmp_dir =
        std::env::temp_dir().join(format!("ojas-abi-v2-plugin-stats-{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let fake_so = tmp_dir.join("libojas_cuda_mock.so");
    std::fs::write(&fake_so, b"mock").unwrap();

    register_plugin_loader(Arc::new(MockStatsLoader));
    set_plugin_root(tmp_dir.to_str().unwrap()).unwrap();
    set_cuda_plugin("libojas_cuda_mock.so").unwrap();

    let stats = device_memory_stats();
    assert!(
        stats.device_live_bytes >= (32 << 20),
        "expected CUDA plugin VRAM >= 32 MiB, got {:?}",
        stats
    );
    assert_eq!(stats.unified_device_bytes, 0);

    clear_cuda_plugin();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
