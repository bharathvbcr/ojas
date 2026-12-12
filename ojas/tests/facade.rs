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

    let schedule = NanolabLrSchedule::Cosine(CosineSchedule::new(2, 40).unwrap());
    let cfg = NanolabTrainConfig::nanolab(2, 32, 2, 1337, schedule);
    let params = init_params(&ModelSpec::tiny(), 7, &Budget::new(1 << 30)).unwrap();
    let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
    let (path, bin) = write_temp_tokens(20_000, 256);
    let mut t = Trainer::new(backend, ModelSpec::tiny(), &params, bin, cfg).unwrap();
    let report = t.step().unwrap();
    let _ = std::fs::remove_file(path);
    assert!(report.loss.is_finite());
}

#[test]
fn disambiguated_aliases_coexist_without_renames() {
    use ojas::prelude::*;

    let _nanolab_sched: NanolabLrSchedule =
        NanolabLrSchedule::Cosine(CosineSchedule::new(1, 10).unwrap());
    let _lappi_sched: Option<LappiLrSchedule> = None;
    let _nanolab_cfg: Option<NanolabTrainConfig> = None;
    let _lappi_cfg: Option<LappiTrainConfig> = None;
    let _st: Option<SafeTensors<'static>> = None;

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
    let _ = ojas::data::DataLoaderConfig::new(4);
    let _ = ojas::train::sha256::sha256(b"facade");
    ojas::autograd::gradients_match(&[1.0], &[1.0], 1e-6, 1e-6).unwrap();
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
