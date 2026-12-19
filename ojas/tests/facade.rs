#![deny(unused_imports)]

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

fn write_temp_tokens(count: usize, vocab: u16) -> (PathBuf, ojas::prelude::TokenBin) {
    let mut path = std::env::temp_dir();
    let unique = format!(
        "ojas_facade_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    path.push(unique);
    let mut file = File::create(&path).unwrap();
    let mut bytes = Vec::with_capacity(count * 2);
    for i in 0..count {
        let tok = (i as u16) % vocab;
        bytes.extend_from_slice(&tok.to_le_bytes());
    }
    file.write_all(&bytes).unwrap();
    file.sync_all().unwrap();
    let bin = ojas::prelude::TokenBin::open_headerless(&path).unwrap();
    (path, bin)
}

#[test]
fn handbook_hello_tensor_compiles_and_runs_with_facade_prelude() {
    use ojas::prelude::*;

    let cpu = CpuBackend::new(Budget::new(1 << 20));
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], cpu.budget()).unwrap();
    let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[2, 3], cpu.budget()).unwrap();
    let y = cpu.linear_forward(&x, &w).unwrap();
    assert_eq!(y.shape(), &[2, 2]);
    assert_eq!(y.to_f32_vec().unwrap(), vec![1.0, 2.0, 4.0, 5.0]);
}

#[test]
fn handbook_first_training_step_compiles_and_runs_with_facade_prelude() {
    use ojas::prelude::*;

    let schedule = GptLrSchedule::cosine(2, 40).unwrap();
    let cfg = GptTrainConfig::nanolab(2, 32, 2, 1337, schedule);
    let params = init_params(&ModelSpec::tiny(), 7, &Budget::new(1 << 30)).unwrap();
    let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
    let (path, bin) = write_temp_tokens(20_000, 256);
    let mut t = Trainer::new(backend, ModelSpec::tiny(), &params, bin, cfg).unwrap();
    let report = t.step().unwrap();
    let _ = std::fs::remove_file(path);
    assert!(report.loss.is_finite());
}

#[test]
fn semantic_aliases_coexist_without_renames() {
    use ojas::prelude::*;

    let gpt_sched: GptLrSchedule = GptLrSchedule::cosine(1, 10).unwrap();
    let step_sched: StepLoopLrSchedule =
        StepLoopLrSchedule::with_decay(1e-3, 100, 10, 1e-4, Decay::Linear).unwrap();
    let gpt_cfg: GptTrainConfig = GptTrainConfig::nanolab(2, 32, 1, 7, gpt_sched);
    let step_cfg: Option<StepLoopTrainConfig> = None;
    let _st: Option<SafeTensors<'static>> = None;

    assert_eq!(gpt_cfg.batch, 2);
    assert!(step_cfg.is_none());
    assert!(step_sched.lr_at(10).unwrap() > 0.0);

    let adamw_cfg = AdamWConfig::nanolab(1e-3, 0.1);
    let step_cfg = AdamWConfig::new(1e-3, 0.9, 0.999, 1e-8).with_grad_scale(1.0);
    assert_eq!(adamw_cfg.lr, 1e-3);
    assert!(step_cfg.validate().is_ok());
}

#[test]
fn schedule_module_exposes_both_families_backend_neutrally() {
    use ojas::schedule::{
        scaled_lr, CosineSchedule, Decay, GptLrSchedule, StepLoopLrSchedule, WsdSchedule,
    };

    let cosine = GptLrSchedule::cosine(2, 20).unwrap();
    let mult = cosine.multiplier(1).unwrap();
    assert!((mult - 1.0).abs() < 1e-12);
    assert!((scaled_lr(1e-3, mult).unwrap() - 1e-3).abs() < 1e-12);
    assert!((CosineSchedule::new(2, 20).unwrap().multiplier(1).unwrap() - 1.0).abs() < 1e-12);

    let wsd = GptLrSchedule::wsd(2, 20, 0.2).unwrap();
    assert!((wsd.multiplier(5).unwrap() - 1.0).abs() < 1e-12);
    assert!((WsdSchedule::new(2, 20, 0.2).unwrap().multiplier(5).unwrap() - 1.0).abs() < 1e-12);

    let step_sched = StepLoopLrSchedule::with_decay(1e-3, 100, 10, 1e-4, Decay::Cosine).unwrap();
    assert!((step_sched.lr_at(10).unwrap() - 1e-3).abs() < 1e-12);
}

#[test]
fn device_probing_and_resource_planning_work_through_facade() {
    use ojas::device::{
        probe, probe_system, Device, MemoryProbe, MemoryReport, ResourcePlan, ResourcePolicy,
    };

    struct NoGpu;
    impl MemoryProbe for NoGpu {
        fn kind(&self) -> Device {
            Device::Cpu
        }
        fn memory_bytes(&self) -> MemoryReport {
            MemoryReport::Unknown
        }
    }

    let found = probe();
    assert!(!found.is_empty());
    assert_eq!(found[0].backend, Device::Cpu);

    let profile = probe_system();
    let plan = ResourcePlan::derive(&ResourcePolicy::new(1 << 30), &profile, &[] as &[NoGpu]);
    assert!(plan.budget_bytes <= (1 << 30));

    // Also accessible via ojas::prelude.
    {
        use ojas::prelude::*;
        let _p: SystemProfile = probe_system();
        let _policy = ResourcePolicy::new(1 << 24);
    }
}

#[test]
fn inference_exports_compile_and_generate_through_facade() {
    use ojas::infer::{
        argmax_token, sample_token, CpuGpt, DeviceDecoder, GenerateConfig, KvCache, Qwen35Decoder,
        SamplingConfig, SplitMix64,
    };
    use ojas::prelude::*;

    let budget = Budget::new(1 << 28);
    let spec = ModelSpec::tiny();
    let params = init_params(&spec, 7, &budget).unwrap();
    let mut eval = Eval::new(CpuBackend::new(budget.clone()));
    let weights = ojas::model::bind(&mut eval, &spec, &params).unwrap();
    let model = CpuGpt::new(&spec, &weights).unwrap();
    let mut cache = KvCache::for_model(&model, spec.max_seq, &budget).unwrap();
    let prompt = [1u32, 2, 3, 4];
    let cfg = GenerateConfig {
        sampling: SamplingConfig::greedy(),
        seed: 77,
        max_new_tokens: 4,
        stop_tokens: Vec::new(),
    };
    let tokens = model.generate(&prompt, &mut cache, &cfg).unwrap();
    assert_eq!(tokens.len(), 4);

    let mut rng = SplitMix64::new(7);
    let logits = [0.1f32, 2.5, -0.3];
    assert_eq!(argmax_token(&logits).unwrap(), 1);
    assert_eq!(
        sample_token(&logits, &SamplingConfig::greedy(), &mut rng).unwrap(),
        1
    );

    let _: Option<DeviceDecoder<CpuBackend>> = None;
    let _: Option<Qwen35Decoder<CpuBackend>> = None;
}

#[test]
#[allow(deprecated)]
fn deprecated_aliases_and_lappi_module_remain_backwards_compatible() {
    let _: Option<ojas::NanolabTrainConfig> = None::<ojas::GptTrainConfig>;
    let _: Option<ojas::LappiTrainConfig> = None::<ojas::StepLoopTrainConfig>;
    let _: Option<ojas::NanolabLrSchedule> = None::<ojas::GptLrSchedule>;
    let _: Option<ojas::LappiLrSchedule> = None::<ojas::StepLoopLrSchedule>;

    let a: ojas::train::lappi::schedule::Decay = ojas::train::step_loop::schedule::Decay::Cosine;
    assert_eq!(a, ojas::schedule::Decay::Cosine);
}

#[test]
fn all_per_crate_preludes_compile_and_work() {
    {
        use ojas_core::prelude::*;

        let budget = Budget::new(1 << 20);
        let t = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
        assert_eq!(t.dtype(), DType::F32);
        let _mode = AutocastMode::Off;
        let _num = Numerics::Exact;
        let _adamw = AdamWConfig::nanolab(1e-3, 0.1);
        let _muon = MuonNs5Config::nanolab_default();
        let _: fn(&dyn BackendCore) = |_| {};
        let _: fn(&dyn BackendFloat) = |_| {};
        let _: fn(&dyn BackendInt) = |_| {};
        let _: fn(&dyn BackendModule) = |_| {};
        let _: fn(&dyn BackendOptim) = |_| {};
        let _: fn(&dyn Backend) = |_| {};
        let _: Option<OjasError> = None;
        let _: Option<Autocast<ojas_cpu::CpuBackend>> = None;
    }

    {
        use ojas_autograd::prelude::*;

        let grad = central_diff(&[3.0], 1e-5, |x| Ok(x[0] * x[0])).unwrap();
        gradients_match(&[6.0], &grad, 1e-4, 1e-4).unwrap();
        let _: Option<Var> = None;
        let _: Option<Tape<ojas_cpu::CpuBackend>> = None;
    }

    {
        use ojas_cpu::prelude::*;

        let _cpu = CpuBackend::new(ojas_core::Budget::new(1 << 16));
        let _sched = LrSchedule::cosine(1, 10).unwrap();
    }

    {
        use ojas_data::prelude::*;

        let mut rng = CounterRng::new(42);
        let _ = rng.next_u64();
        let _: Option<TokenBin> = None;
    }

    {
        use ojas_io::prelude::*;

        let v = parse_json(r#"{"ok": true}"#).unwrap();
        assert!(matches!(v, JsonValue::Object(_)));
        let _: Option<SafeTensors<'static>> = None;
    }

    {
        use ojas_model::prelude::*;

        let spec = ModelSpec::tiny();
        let _ = init_params(&spec, 1, &ojas_core::Budget::new(1 << 24)).unwrap();
        let _: Option<TrainConfig> = None;
    }

    {
        use ojas_train::prelude::*;

        let digest = sha256::sha256(b"ojas");
        assert_eq!(digest.len(), 32);
        let _: Option<LappiTrainConfig> = None;
        let _: Option<LrSchedule> = None;
        let _: Option<AdamWConfig> = None;
    }
}

#[test]
fn facade_submodules_are_accessible() {
    let _ = ojas::core::Budget::new(1 << 16);
    let _ = ojas::cpu::CpuBackend::new(ojas::core::Budget::new(1 << 16));
    let _ = ojas::device::probe();
    let _ = ojas::infer::SamplingConfig::greedy();
    let _ = ojas::model::ModelSpec::tiny();
    let _ = ojas::nn::ParamStore::new();
    let _ = ojas::io::parse_json("123").unwrap();
    let _ = ojas::data::CounterRng::new(7);
    let _ = ojas::schedule::CosineSchedule::new(1, 10).unwrap();
    let _ = ojas::data::DataLoaderConfig::new(4);
    let _ = ojas::train::sha256::sha256(b"facade");
    let _ = ojas::train::step_loop::schedule::Decay::Cosine;
    let _ = ojas::calibrate::TemperatureScaler::new(1.0).unwrap();
    ojas::autograd::gradients_match(&[1.0], &[1.0], 1e-6, 1e-6).unwrap();
}

#[test]
fn calibrate_module_works_through_facade() {
    use ojas::calibrate::{
        BinningStrategy, CalibrationReport, DualThresholdObjective, DualThresholdPolicy,
        DualThresholdSolver, TemperatureConfig, TemperatureScaler,
    };
    use ojas::core::Budget;

    let budget = Budget::new(1 << 20);
    let logits = [-3.0, -1.5, -0.5, 0.5, 1.5, 3.0];
    let labels = [false, false, false, true, true, true];
    let scaler =
        TemperatureScaler::fit_binary(&logits, &labels, &TemperatureConfig::default(), &budget)
            .unwrap();
    let probs = scaler.calibrate_binary(&logits, &budget).unwrap();
    let report =
        CalibrationReport::binary(&probs, &labels, 3, BinningStrategy::FixedWidth, &budget)
            .unwrap();
    assert!(report.ece.is_finite());

    let sol =
        DualThresholdSolver::solve(&probs, &labels, &DualThresholdObjective::default(), &budget)
            .unwrap();
    let encoded = sol.policy.to_json();
    let decoded = DualThresholdPolicy::from_json(&encoded).unwrap();
    assert_eq!(sol.policy, decoded);
}

#[test]
fn unified_decision_boundary_metrics_accessible_via_calibrate_and_train() {
    use ojas::calibrate::{
        adjust_prior_probs, f_beta, pr_auc, roc_auc, DualThresholdObjective, DualThresholdSolver,
        PriorShiftReport,
    };
    use ojas::core::Budget;
    use ojas::train::metrics as train_metrics;

    let budget = Budget::new(1 << 20);
    let probs = [0.05, 0.15, 0.35, 0.65, 0.85, 0.95];
    let labels = [false, false, false, true, true, true];

    // Bit-identical ROC-AUC and PR-AUC between ojas::calibrate and ojas::train::metrics.
    assert_eq!(
        roc_auc(&probs, &labels, &budget).unwrap().to_bits(),
        train_metrics::roc_auc(&probs, &labels).unwrap().to_bits()
    );
    assert_eq!(
        pr_auc(&probs, &labels, &budget).unwrap().to_bits(),
        train_metrics::pr_auc(&probs, &labels).unwrap().to_bits()
    );
    assert_eq!(f_beta(&probs, &labels, 0.5, 1.0).unwrap(), 1.0);

    let sol = DualThresholdSolver::solve(
        &probs,
        &labels,
        &DualThresholdObjective::precision_at_coverage(0.5),
        &budget,
    )
    .unwrap();
    assert_eq!(sol.selected.selective_precision(), 1.0);
    assert_eq!(
        sol.selected.true_positives
            + sol.selected.true_negatives
            + sol.selected.false_positives
            + sol.selected.false_negatives,
        sol.selected.accepted_count
    );

    let shifted = adjust_prior_probs(&probs, 0.5, 0.2, &budget).unwrap();
    assert_eq!(shifted.len(), probs.len());
    let shift_report =
        PriorShiftReport::evaluate(&probs, &labels, 0.5, 0.2, &sol.policy, &budget).unwrap();
    assert!(shift_report.shifted_coverage >= 0.0 && shift_report.shifted_coverage <= 1.0);
    assert_eq!(budget.live_bytes().unwrap(), 0);
}

#[test]
fn nn_module_works_alongside_facade_prelude() {
    use ojas::nn::Module;
    use ojas::prelude::*;

    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::new(budget.clone());
    let mut store = ojas::nn::ParamStore::new();
    let layer = ojas::nn::Linear::new("fc1", 3, 2, true, 7, &budget, &mut store).unwrap();
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &budget).unwrap();
    let mut eval = ojas::nn::Eval::new(cpu);
    let y = layer.forward(&mut eval, x).unwrap();
    assert_eq!(y.shape(), &[2, 2]);
    assert_eq!(store.trainable().len(), 2);
}

#[test]
fn facade_prelude_dataloader_workflow() {
    use ojas::prelude::*;

    let budget = Budget::new(1 << 20);
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], &budget).unwrap();
    let y = Tensor::from_u32(&[0, 1, 2], &[3], &budget).unwrap();
    let ds = TensorDataset::from_pair(x, y).unwrap();
    let mut loader = DataLoader::new(
        &ds,
        DataLoaderConfig::new(2).with_shuffle(true).with_seed(11),
        budget,
    )
    .unwrap();
    let (bx, by) = loader.next_batch().unwrap().unwrap();
    assert_eq!(bx.shape(), &[2, 2]);
    assert_eq!(by.shape(), &[2]);
}

/// The crates.io name `ojas` is held by an unrelated crate, so this package publishes as
/// `ojas-ml`; its library keeps the name `ojas` (the `[lib] name` in `ojas/Cargo.toml`),
/// which is why this test file reaches it as `ojas::`.
#[test]
fn the_umbrella_publishes_as_ojas_ml_with_library_name_ojas() {
    assert_eq!(env!("CARGO_PKG_NAME"), "ojas-ml");
    let _ = std::any::type_name::<ojas::GptTrainConfig>();
}
