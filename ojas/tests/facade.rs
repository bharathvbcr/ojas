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

    let schedule = MultiplierLrSchedule::Cosine(CosineSchedule::new(2, 40).unwrap());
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
fn device_probing_and_planning_runs_with_facade_prelude() {
    use ojas::prelude::*;

    struct NoGpu;
    impl MemoryProbe for NoGpu {
        fn kind(&self) -> Device {
            Device::Cpu
        }
        fn memory_bytes(&self) -> MemoryReport {
            MemoryReport::Unknown
        }
    }

    let profile = probe_system();
    let plan = ResourcePlan::derive(&ResourcePolicy::new(1 << 30), &profile, &[] as &[NoGpu]);
    assert!(plan.budget_bytes <= (1 << 30));

    let err = DeviceError::NotCompiled { kind: Device::Cuda };
    assert!(err.to_string().contains("Cuda"));
}

#[test]
fn inference_runs_with_facade_prelude() {
    use ojas::prelude::*;

    let budget = Budget::new(1 << 28);
    let spec = ModelSpec::tiny();
    let flat = init_params(&spec, 7, &budget).unwrap();
    let weights = ModelParams::from_flat(&spec, flat).unwrap();
    let model = CpuGpt::new(&spec, &weights).unwrap();
    let mut cache = KvCache::for_model(&model, spec.max_seq, &budget).unwrap();
    let prompt = [1u32, 2, 3, 4];
    let cfg = GenerateConfig {
        sampling: SamplingConfig::greedy(),
        seed: 77,
        max_new_tokens: 4,
        stop_tokens: Vec::new(),
    };
    let generated = model.generate(&prompt, &mut cache, &cfg).unwrap();
    assert_eq!(generated.len(), 4);

    let mut rng = ojas::infer::SplitMix64::new(42);
    let sampled = sample_token(&[0.1, 2.5, -0.3], &SamplingConfig::greedy(), &mut rng).unwrap();
    assert_eq!(sampled, 1);

    let _: Option<DeviceDecoder<CpuBackend>> = None;
    let _: Option<Qwen35Decoder<CpuBackend>> = None;
}

#[test]
fn step_provider_training_runs_with_facade_prelude() {
    use ojas::prelude::*;
    use std::path::Path;

    struct MinimalProvider {
        params: Vec<ParamSpec>,
        weights: Vec<f32>,
        grad: Vec<f32>,
        steps: u64,
    }

    impl StepProvider for MinimalProvider {
        fn parameters(&self) -> &[ParamSpec] {
            &self.params
        }
        fn hidden_size(&self) -> usize {
            4
        }
        fn vocab_size(&self) -> usize {
            16
        }
        fn accumulate(
            &mut self,
            job: &SequenceJob<'_>,
            mode: BankMode,
            _external: Option<&mut HiddenGrad<'_>>,
        ) -> Result<f64, StepError> {
            if matches!(mode, BankMode::Overwrite) {
                self.grad.fill(0.0);
            }
            let scale = job.rows.scale;
            for g in &mut self.grad {
                *g += 0.25 * scale;
            }
            Ok(1.5)
        }
        fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
            Ok(self.grad.iter().map(|&g| (g as f64) * (g as f64)).sum())
        }
        fn supports_lr_scale(&self) -> bool {
            true
        }
        fn adamw_step(
            &mut self,
            hyper: &StepAdamWHyper,
            step: u64,
            lr_scale: &[f64],
            _weight_decay: &[f64],
        ) -> Result<(), StepError> {
            let eff_lr = (hyper.lr * lr_scale[0]) as f32;
            for (w, g) in self.weights.iter_mut().zip(self.grad.iter()) {
                *w -= eff_lr * (*g);
            }
            self.steps = step;
            Ok(())
        }
        fn step_count(&self) -> u64 {
            self.steps
        }
        fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
            Ok(vec![self.weights.clone()])
        }
        fn describe(&self) -> String {
            "minimal-facade-provider".to_string()
        }
        fn save_state(&mut self, _dir: &Path) -> Result<Vec<PathBuf>, StepError> {
            Ok(Vec::new())
        }
        fn load_state(&mut self, _dir: &Path) -> Result<(), StepError> {
            Ok(())
        }
    }

    let mut provider = MinimalProvider {
        params: vec![ParamSpec {
            name: "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
            shape: vec![2, 2],
            trainable: true,
            storage: StorageDtype::F32,
        }],
        weights: vec![1.0; 4],
        grad: vec![0.0; 4],
        steps: 0,
    };

    let schedule = AbsoluteLrSchedule::new(1e-3, 4, 1, 1e-4).unwrap();
    let cfg = StepLoopConfig {
        schedule,
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: 1,
        optimizer: OptimizerRecipe {
            lr: 1e-3,
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 7,
        checkpoint: None,
        eta: None,
    };
    let batches = [
        WindowBatch::shifted(0, &[1, 2, 3, 4]).unwrap(),
        WindowBatch::shifted(1, &[2, 3, 4, 5]).unwrap(),
    ];
    let result = train(
        &mut provider,
        &mut NextToken::new(1).unwrap(),
        batches.into_iter().map(Ok::<_, TrainError>),
        &cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(result.optimizer_steps, 2);
}

#[test]
fn disambiguated_semantic_types_coexist_without_renames() {
    use ojas::prelude::*;

    let _mult_sched: MultiplierLrSchedule =
        MultiplierLrSchedule::Cosine(CosineSchedule::new(1, 10).unwrap());
    let _abs_sched: AbsoluteLrSchedule = AbsoluteLrSchedule::new(1e-3, 10, 1, 1e-4).unwrap();
    let _gpt_cfg: Option<GptTrainConfig> = None;
    let _step_cfg: Option<StepLoopConfig> = None;
    let _st: Option<SafeTensors<'static>> = None;
    let _group: OptimGroup = optim_group(2, false);
    assert_eq!(_group, OptimGroup::MuonMatrix);

    let adamw_cfg = AdamWConfig::nanolab(1e-3, 0.1);
    let step_hyper = StepAdamWHyper {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        grad_scale: 1.0,
    };
    assert_eq!(adamw_cfg.lr, 1e-3);
    assert!(step_hyper.validate().is_ok());
}

#[test]
#[allow(deprecated)]
fn deprecated_compatibility_aliases_remain_available() {
    let _nanolab_sched: ojas::NanolabLrSchedule =
        ojas::NanolabLrSchedule::Cosine(ojas::schedule::CosineSchedule::new(1, 10).unwrap());
    let _lappi_sched: Option<ojas::LappiLrSchedule> = None;
    let _nanolab_cfg: Option<ojas::NanolabTrainConfig> = None;
    let _lappi_cfg: Option<ojas::LappiTrainConfig> = None;
    let _lappi_mod_sched =
        ojas::train::lappi::schedule::LrSchedule::new(1e-3, 10, 1, 1e-4).unwrap();
    let _cpu_sched = ojas_cpu::LrSchedule::Cosine(ojas_cpu::CosineSchedule::new(1, 10).unwrap());
    assert_eq!(
        ojas_cpu::optim_group(2, false),
        ojas_train::OptimGroup::MuonMatrix
    );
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
        let _sched = LrSchedule::Cosine(CosineSchedule::new(1, 10).unwrap());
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
        let _: Option<TrainConfig> = None;
        let _: Option<LrSchedule> = None;
        let _: Option<AdamWHyper> = None;
    }
}

#[test]
fn facade_submodules_are_accessible() {
    let _ = ojas::core::Budget::new(1 << 16);
    let _ = ojas::cpu::CpuBackend::new(ojas::core::Budget::new(1 << 16));
    let _ = ojas::model::ModelSpec::tiny();
    let _ = ojas::io::parse_json("123").unwrap();
    let _ = ojas::data::CounterRng::new(7);
    let _ = ojas::device::probe_system();
    let _ = ojas::infer::SamplingConfig::greedy();
    let _ = ojas::schedule::CosineSchedule::new(1, 10).unwrap();
    let _ = ojas::schedule::AbsoluteLrSchedule::new(1e-3, 10, 1, 1e-4).unwrap();
    let _ = ojas::schedule::optim_group(2, false);
    let _ = ojas::train::sha256::sha256(b"facade");
    let _: Option<ojas::train::recipe::OptimizerRecipe> = None;
    let _: Option<ojas::train::step_loop::StepLoopConfig> = None;
    let _: Option<ojas::train::step::ParamSpec> = None;
    ojas::autograd::gradients_match(&[1.0], &[1.0], 1e-6, 1e-6).unwrap();
}
