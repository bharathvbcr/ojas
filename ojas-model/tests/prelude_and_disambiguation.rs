//! Acceptance tests for crate preludes, namespaced validators/constants,
//! and disambiguated public types across the workspace.

mod core_prelude_only {
    use ojas_core::prelude::*;

    pub fn run_training_step(backend: &impl Backend) -> Result<(), OjasError> {
        let b = backend.budget();
        let mut param = backend.upload(&Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], b)?)?;
        let mut grads =
            [backend.upload(&Tensor::from_f32(&[0.5, -0.5, 0.25, -0.25], &[2, 2], b)?)?];
        let mut m = backend.upload(&Tensor::from_f32(&[0.0; 4], &[2, 2], b)?)?;
        let mut v = backend.upload(&Tensor::from_f32(&[0.0; 4], &[2, 2], b)?)?;

        let norm = backend.clip_grad_norm(&mut grads, 1.0)?;
        assert!(norm.is_finite());

        let adam_cfg = AdamWConfig::nanolab(1e-3, 0.01);
        backend.adamw_step(&mut param, &grads[0], &mut m, &mut v, 1, adam_cfg)?;

        let mut muon_param =
            backend.upload(&Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], b)?)?;
        let muon_grad = backend.upload(&Tensor::from_f32(&[0.1, -0.2, 0.3, -0.1], &[2, 2], b)?)?;
        let mut mom_buf = backend.upload(&Tensor::from_f32(&[0.0; 4], &[2, 2], b)?)?;
        let muon_cfg = MuonNs5Config::nanolab_default();
        backend.muon_ns5_step(&mut muon_param, &muon_grad, &mut mom_buf, muon_cfg)?;

        backend.sync()?;
        Ok(())
    }
}

#[test]
fn training_step_runs_with_only_core_prelude() {
    let backend = ojas_cpu::CpuBackend::new(ojas_core::Budget::new(1 << 20));
    core_prelude_only::run_training_step(&backend).unwrap();
}

#[test]
fn disambiguated_types_import_together_without_aliasing() {
    use ojas_cpu::LrSchedule;
    use ojas_io::SafeTensors;
    use ojas_model::TrainConfig;
    use ojas_oracle::safetensors::FixtureSafeTensors;
    use ojas_train::lappi::schedule::LappiLrSchedule;
    use ojas_train::lappi::trainer::LappiTrainConfig;

    let _ = (
        std::any::type_name::<TrainConfig>(),
        std::any::type_name::<LappiTrainConfig>(),
        std::any::type_name::<LrSchedule>(),
        std::any::type_name::<LappiLrSchedule>(),
        std::any::type_name::<SafeTensors<'_>>(),
        std::any::type_name::<FixtureSafeTensors<'_>>(),
    );
}

#[test]
fn all_workspace_preludes_import_together_without_collision() {
    use ojas_autograd::prelude::*;
    use ojas_core::prelude::*;
    use ojas_cpu::prelude::*;
    use ojas_data::prelude::*;
    use ojas_io::prelude::*;
    use ojas_model::prelude::*;
    use ojas_train::prelude::*;

    let cpu = CpuBackend::new(Budget::new(1 << 20));
    let _spec = ModelSpec::tiny();
    let _schedule = LrSchedule::Cosine(CosineSchedule::new(2, 40).unwrap());
    let _lappi_sched = LappiLrSchedule::with_decay(1e-3, 40, 2, 1e-4, Decay::Cosine).unwrap();
    let _rng = CounterRng::new(7);
    let _grad = central_diff(&[1.0], 1e-4, |x| Ok(x[0])).unwrap();
    let bytes = encode_safetensors(
        &[TensorOut {
            name: "w",
            dtype: StDtype::F32,
            shape: &[1],
            data: &1.0f32.to_le_bytes(),
        }],
        &[],
    )
    .unwrap();
    let st = SafeTensors::parse(&bytes).unwrap();
    assert_eq!(st.names().count(), 1);
    assert!(cpu.budget().cap_bytes() > 0);
}

#[test]
fn namespaced_validators_and_backend_contract_are_accessible() {
    let budget = ojas_core::Budget::new(1 << 20);
    let x = ojas_core::Tensor::from_f32(&[1.0; 6], &[2, 3], &budget).unwrap();
    let w = ojas_core::Tensor::from_f32(&[1.0; 6], &[2, 3], &budget).unwrap();
    let dims = ojas_core::shapes::linear_forward_dims(&x, &w).unwrap();
    assert_eq!(dims.out_features, 2);

    let img = ojas_core::Tensor::from_f32(&[0.0; 16], &[1, 1, 4, 4], &budget).unwrap();
    let kernel = ojas_core::Tensor::from_f32(&[0.0; 9], &[1, 1, 3, 3], &budget).unwrap();
    let cdims = ojas_core::spatial::conv2d_forward_dims(
        &img,
        &kernel,
        None,
        ojas_core::Conv2dParams::new(),
    )
    .unwrap();
    assert_eq!(cdims.out_height, 2);

    const { assert!(ojas_core::backend_contract::RMS_NORM_EPS > 0.0) };
    const { assert!(ojas_core::backend_contract::METAL_MAX_HEAD_DIM > 0) };
}
