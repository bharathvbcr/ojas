#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use ojas_autograd::Tape;
use ojas_core::{
    bf16_to_f32, f32_to_bf16, AdamWConfig, Autocast, AutocastMode, BackendCore, BackendFloat,
    BackendId, BackendModule, Budget, Conv2dParams, ConvTranspose2dParams, DType, MuonNs5Config,
    OjasError, PerHeadGateGrad, Tensor, ValueResidualGrad,
};
use ojas_cpu::CpuBackend;
use ojas_io::{
    encode_f32_as, f16_to_f32, f32_to_f16, write_safetensors, SafeTensors, StDtype, TensorOut,
    TensorSource, MODEL_FILE, OPTIM_FILE, STATE_FILE,
};
use ojas_nn::{
    AdamW, BatchNorm2d, Conv2d, Dropout, Embedding, Eval, Executor, Flatten, Gelu, GroupNorm,
    LayerNorm, Linear, LrSchedule, Module, Muon, Optimizer, ParamStore, Relu, RmsNorm, Sequential,
    Sgd, SgdConfig, Sigmoid, Silu, Tanh, Trainer, TrainerConfig, GRAD_ABS_LIMIT,
};

fn exact_cpu(bytes: u64) -> (Budget, CpuBackend) {
    let budget = Budget::new(bytes);
    let backend = CpuBackend::with_threads(budget.clone(), 2).unwrap();
    (budget, backend)
}

#[test]
fn all_builtin_modules_tape_and_eval_bit_equal() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();

    // 1. Embedding + LayerNorm + RmsNorm + Linear + activations
    let emb = Embedding::new("emb", 16, 8, 1, &budget, &mut store).unwrap();
    let seq = Sequential::<CpuBackend>::new()
        .push(LayerNorm::new("ln", 8, 1e-5, &budget, &mut store).unwrap())
        .push(Linear::new("fc1", 8, 8, true, 2, &budget, &mut store).unwrap())
        .push(Gelu)
        .push(RmsNorm::new("rms", 8, 1e-5, &budget, &mut store).unwrap())
        .push(Silu)
        .push(Sigmoid)
        .push(Tanh)
        .push(Relu)
        .push(Linear::new("fc2", 8, 4, false, 3, &budget, &mut store).unwrap());

    let ids = Tensor::from_u32(&[0, 3, 7, 15], &[4], &budget).unwrap();
    let mut tape = Tape::new(backend.clone());
    let h_tape = emb.forward_ids(&mut tape, &ids).unwrap();
    let out_tape_var = seq.forward_tape(&mut tape, h_tape).unwrap();
    let out_tape = tape.value(out_tape_var).unwrap().to_f32_vec().unwrap();

    let mut eval = Eval::new(backend.clone());
    let h_eval = emb.forward_ids(&mut eval, &ids).unwrap();
    let out_eval = seq
        .forward_eval(&mut eval, h_eval)
        .unwrap()
        .to_f32_vec()
        .unwrap();

    assert_eq!(out_tape.len(), 16);
    assert_eq!(
        out_tape.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out_eval.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "Tape and Eval outputs must be bit-identical under Numerics::Exact"
    );

    // 2. Conv2d + BatchNorm2d + GroupNorm + Flatten + Dropout (p=0 identity)
    let conv_params = Conv2dParams {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let mut cnn_store = ParamStore::new();
    let cnn = Sequential::<CpuBackend>::new()
        .push(
            Conv2d::new(
                "conv",
                2,
                4,
                [3, 3],
                conv_params,
                true,
                4,
                &budget,
                &mut cnn_store,
            )
            .unwrap(),
        )
        .push(BatchNorm2d::new("bn", 4, 0.1, 1e-5, &budget, &mut cnn_store).unwrap())
        .push(GroupNorm::new("gn", 2, 4, 1e-5, &budget, &mut cnn_store).unwrap())
        .push(Dropout::new(0.0, 99, 0).unwrap())
        .push(Flatten { start_dim: 1 })
        .push(Linear::new("head", 4 * 4 * 4, 5, true, 5, &budget, &mut cnn_store).unwrap());

    let img = Tensor::randn_seeded(&[2, 2, 4, 4], 7, 0, &budget).unwrap();
    let mut tape = Tape::new(backend.clone());
    let x_var = tape.frozen_leaf(img.clone()).unwrap();
    let y_var = cnn.forward_tape(&mut tape, x_var).unwrap();
    assert_eq!(tape.value(y_var).unwrap().shape(), &[2, 5]);

    let mut eval = Eval::new(backend.clone());
    let y_eval = cnn.forward_eval(&mut eval, img).unwrap();
    assert_eq!(y_eval.shape(), &[2, 5]);
    assert!(y_eval.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn adamw_sgd_muon_step_without_shared_ownership_refusal() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);

    // 1. AdamW over multiple steps with Tape::step
    {
        let mut store = ParamStore::new();
        let l1 = Linear::new("l1", 4, 4, true, 1, &budget, &mut store).unwrap();
        let l2 = Linear::new("l2", 4, 2, true, 2, &budget, &mut store).unwrap();
        let mut opt = AdamW::new(
            &backend,
            store.trainable(),
            AdamWConfig::nanolab(1e-2, 0.0),
            &budget,
        )
        .unwrap();
        let x = Tensor::randn_seeded(&[3, 4], 10, 0, &budget).unwrap();
        let y = Tensor::randn_seeded(&[3, 2], 10, 1, &budget).unwrap();
        let mut tape = Tape::new(backend.clone());

        let before = l1.weight.tensor().to_f32_vec().unwrap();
        for _ in 0..3 {
            let xv = tape.frozen_leaf(x.clone()).unwrap();
            let yv = tape.frozen_leaf(y.clone()).unwrap();
            let h = l1.forward(&mut tape, xv).unwrap();
            let pred = l2.forward(&mut tape, h).unwrap();
            let loss = tape.mse_loss(pred, yv).unwrap();
            tape.backward(loss).unwrap();
            opt.step(&mut tape).unwrap();
        }
        let after = l1.weight.tensor().to_f32_vec().unwrap();
        assert_ne!(before, after);
        assert_eq!(opt.step_count(), 3);
    }

    // 2. Sgd (plain, momentum, nesterov + weight decay)
    for cfg in [
        SgdConfig::new(1e-2),
        SgdConfig {
            lr: 1e-2,
            momentum: 0.9,
            weight_decay: 1e-3,
            nesterov: false,
        },
        SgdConfig {
            lr: 1e-2,
            momentum: 0.9,
            weight_decay: 1e-3,
            nesterov: true,
        },
    ] {
        let mut store = ParamStore::new();
        let l = Linear::new("l", 4, 2, true, 3, &budget, &mut store).unwrap();
        let mut opt = Sgd::new(&backend, store.trainable(), cfg, &budget).unwrap();
        let x = Tensor::randn_seeded(&[2, 4], 11, 0, &budget).unwrap();
        let y = Tensor::randn_seeded(&[2, 2], 11, 1, &budget).unwrap();
        let mut tape = Tape::new(backend.clone());
        let before = l.weight.tensor().to_f32_vec().unwrap();
        for _ in 0..2 {
            let xv = tape.frozen_leaf(x.clone()).unwrap();
            let yv = tape.frozen_leaf(y.clone()).unwrap();
            let pred = l.forward(&mut tape, xv).unwrap();
            let loss = tape.huber_loss(pred, yv, 1.0).unwrap();
            tape.backward(loss).unwrap();
            opt.step(&mut tape).unwrap();
        }
        let after = l.weight.tensor().to_f32_vec().unwrap();
        assert_ne!(before, after);
        assert_eq!(opt.step_count(), 2);
    }

    // 3. Muon (2D weights only)
    {
        let mut store = ParamStore::new();
        let l = Linear::new("l", 4, 4, false, 4, &budget, &mut store).unwrap();
        let mut muon_cfg = MuonNs5Config::nanolab_default();
        muon_cfg.lr = 1e-2;
        let mut opt = Muon::new(&backend, store.trainable(), muon_cfg, &budget).unwrap();
        let x = Tensor::randn_seeded(&[2, 4], 12, 0, &budget).unwrap();
        let y = Tensor::randn_seeded(&[2, 4], 12, 1, &budget).unwrap();
        let mut tape = Tape::new(backend.clone());
        let before = l.weight.tensor().to_f32_vec().unwrap();
        for _ in 0..2 {
            let xv = tape.frozen_leaf(x.clone()).unwrap();
            let yv = tape.frozen_leaf(y.clone()).unwrap();
            let pred = l.forward(&mut tape, xv).unwrap();
            let loss = tape.l1_loss(pred, yv).unwrap();
            tape.backward(loss).unwrap();
            opt.step(&mut tape).unwrap();
        }
        let after = l.weight.tensor().to_f32_vec().unwrap();
        assert_ne!(before, after);
        assert_eq!(opt.step_count(), 2);
    }
}

#[test]
fn non_finite_gradient_leaves_all_params_untouched() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let mut store = ParamStore::new();
    let l1 = Linear::new("l1", 4, 4, true, 1, &budget, &mut store).unwrap();
    let l2 = Linear::new("l2", 4, 2, true, 2, &budget, &mut store).unwrap();
    let params = store.trainable();

    let mut adamw = AdamW::new(
        &backend,
        params.clone(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut sgd = Sgd::new(&backend, params.clone(), SgdConfig::new(1e-2), &budget).unwrap();

    let snapshot: Vec<Vec<u32>> = params
        .iter()
        .map(|p| {
            p.tensor()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        })
        .collect();

    // Valid gradient for first 3 params, poison on the last param (l2.bias)
    for poison in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        GRAD_ABS_LIMIT * 2.0,
    ] {
        let mut grads: Vec<Option<Tensor>> = params
            .iter()
            .map(|p| Some(Tensor::ones(&p.shape(), DType::F32, &budget).unwrap()))
            .collect();
        let last_shape = params.last().unwrap().shape();
        grads[params.len() - 1] =
            Some(Tensor::from_f32(&vec![poison; last_shape[0]], &last_shape, &budget).unwrap());

        let err = adamw.step_with_grads(&backend, &grads).unwrap_err();
        assert!(
            matches!(err, OjasError::NonFinite { .. }),
            "expected NonFinite for poison={poison}, got {err:?}"
        );
        assert_eq!(adamw.step_count(), 0);

        if !poison.is_finite() {
            let err_sgd = sgd.step_with_grads(&backend, &grads).unwrap_err();
            assert!(matches!(err_sgd, OjasError::NonFinite { .. }));
            assert_eq!(sgd.step_count(), 0);
        }

        // Verify every single parameter is bit-for-bit untouched.
        for (p, expected_bits) in params.iter().zip(&snapshot) {
            let cur_bits: Vec<u32> = p
                .tensor()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(&cur_bits, expected_bits);
        }
    }
    let _ = (l1, l2);
}

#[test]
fn budget_overflow_refuses_cleanly() {
    let tiny = Budget::new(64);
    let mut store = ParamStore::new();
    let err = Linear::new("big", 64, 64, true, 1, &tiny, &mut store).unwrap_err();
    assert!(matches!(err, OjasError::CapacityExceeded { .. }));

    // Enough budget for params, too little for AdamW moments
    let param_budget = Budget::new(1024);
    let mut store2 = ParamStore::new();
    let _l = Linear::new("small", 8, 8, false, 1, &param_budget, &mut store2).unwrap();
    let opt_budget = Budget::new(128);
    let backend = CpuBackend::new(opt_budget.clone());
    match AdamW::new(
        &backend,
        store2.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &opt_budget,
    ) {
        Err(OjasError::CapacityExceeded { .. }) => {}
        Err(other) => panic!("expected CapacityExceeded, got {other:?}"),
        Ok(_) => panic!("expected CapacityExceeded, got Ok"),
    }
}

#[test]
fn safetensors_param_store_and_adamw_roundtrip() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let mut store = ParamStore::new();
    let l = Linear::new("fc", 4, 3, true, 7, &budget, &mut store).unwrap();
    let mut opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();

    // Run 1 step so moments and step count are non-zero.
    let x = Tensor::randn_seeded(&[2, 4], 99, 0, &budget).unwrap();
    let y = Tensor::randn_seeded(&[2, 3], 99, 1, &budget).unwrap();
    let mut tape = Tape::new(backend.clone());
    let xv = tape.frozen_leaf(x).unwrap();
    let yv = tape.frozen_leaf(y).unwrap();
    let pred = l.forward(&mut tape, xv).unwrap();
    let loss = tape.mse_loss(pred, yv).unwrap();
    tape.backward(loss).unwrap();
    opt.step(&mut tape).unwrap();

    let dir = std::env::temp_dir().join(format!("ojas_nn_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p_path = dir.join("params.safetensors");
    let o_path = dir.join("optim.safetensors");

    let mut meta = BTreeMap::new();
    meta.insert("test".to_string(), "roundtrip".to_string());
    store.save_safetensors(&backend, &p_path, &meta).unwrap();
    opt.save_state(&backend, &o_path).unwrap();

    // Fresh store & optimizer with different seed -> load must restore exact values.
    let mut store2 = ParamStore::new();
    let l2 = Linear::new("fc", 4, 3, true, 999, &budget, &mut store2).unwrap();
    store2.load_safetensors(&backend, &p_path, &budget).unwrap();
    assert_eq!(
        l.weight.tensor().to_f32_vec().unwrap(),
        l2.weight.tensor().to_f32_vec().unwrap()
    );
    assert_eq!(
        l.bias.as_ref().unwrap().tensor().to_f32_vec().unwrap(),
        l2.bias.as_ref().unwrap().tensor().to_f32_vec().unwrap()
    );

    let mut opt2 = AdamW::new(
        &backend,
        store2.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    opt2.load_state(&backend, &o_path, &budget).unwrap();
    assert_eq!(opt2.step_count(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn trainer_grad_accum_clip_lr_schedule_and_checkpoint() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let mut store = ParamStore::new();
    let model = Sequential::<CpuBackend>::new()
        .push(Linear::new("fc1", 4, 8, true, 1, &budget, &mut store).unwrap())
        .push(Relu)
        .push(Linear::new("fc2", 8, 2, true, 2, &budget, &mut store).unwrap());

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(2e-2, 0.0),
        &budget,
    )
    .unwrap();
    let cfg = TrainerConfig {
        grad_accum_steps: 2,
        max_grad_norm: Some(1.0),
        lr_schedule: LrSchedule::StepDecay {
            base_lr: 2e-2,
            gamma: 0.5,
            step_size: 2,
        },
        autocast: AutocastMode::Off,
    };
    let mut trainer = Trainer::new(backend, opt, cfg).unwrap();

    let b0 = (
        Tensor::randn_seeded(&[2, 4], 1, 0, &budget).unwrap(),
        Tensor::randn_seeded(&[2, 2], 1, 1, &budget).unwrap(),
    );
    let b1 = (
        Tensor::randn_seeded(&[2, 4], 2, 0, &budget).unwrap(),
        Tensor::randn_seeded(&[2, 2], 2, 1, &budget).unwrap(),
    );

    let mut reports = Vec::new();
    for _ in 0..3 {
        let r = trainer
            .step(&[&b0, &b1], |tape, (x, y)| {
                let xv = tape.frozen_leaf(x.clone())?;
                let yv = tape.frozen_leaf(y.clone())?;
                let pred = model.forward_tape(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();
        reports.push(r);
    }

    assert_eq!(reports[0].step, 1);
    assert!((reports[0].lr - 2e-2).abs() < 1e-7);
    assert!((reports[2].lr - 1e-2).abs() < 1e-7);
    assert!(reports[0].grad_norm.unwrap() > 0.0);

    let ckpt = std::env::temp_dir().join(format!(
        "ojas_nn_trainer_{}.safetensors",
        std::process::id()
    ));
    trainer.save_checkpoint(&store, &ckpt).unwrap();
    assert!(ckpt.exists());
    let _ = std::fs::remove_file(&ckpt);
}

#[derive(Clone, Debug)]
struct StubBackend(Budget);

impl BackendCore for StubBackend {
    fn id(&self) -> BackendId {
        BackendId::Cpu
    }
    fn budget(&self) -> &Budget {
        &self.0
    }
}

impl BackendFloat for StubBackend {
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

impl BackendModule for StubBackend {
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
    fn adamw_step(
        &self,
        _: &mut Tensor,
        _: &Tensor,
        _: &mut Tensor,
        _: &mut Tensor,
        _: u64,
        _: AdamWConfig,
    ) -> Result<(), OjasError> {
        unreachable!()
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
fn unimplemented_backend_returns_unsupported_for_all_new_ops() {
    let budget = Budget::new(1024 * 1024);
    let a = Tensor::ones(&[2, 3], DType::F32, &budget).unwrap();
    let b = Tensor::ones(&[2, 3], DType::F32, &budget).unwrap();
    let g = Tensor::ones(&[2, 3], DType::F32, &budget).unwrap();
    let stub = StubBackend(budget.clone());

    let results: [Result<(), OjasError>; 20] = [
        stub.sub_forward(&a, &b).map(|_| ()),
        stub.sub_backward(&a, &b, &g).map(|_| ()),
        stub.div_forward(&a, &b).map(|_| ()),
        stub.div_backward(&a, &b, &g).map(|_| ()),
        stub.pow_forward(&a, 2.0).map(|_| ()),
        stub.pow_backward(&a, &g, 2.0).map(|_| ()),
        stub.sqrt_forward(&a).map(|_| ()),
        stub.sqrt_backward(&a, &g).map(|_| ()),
        stub.exp_forward(&a).map(|_| ()),
        stub.exp_backward(&a, &g).map(|_| ()),
        stub.log_forward(&a).map(|_| ()),
        stub.log_backward(&a, &g).map(|_| ()),
        stub.dropout_forward(&a, 0.2, 1, 2).map(|_| ()),
        stub.dropout_backward(&a, &g).map(|_| ()),
        stub.mse_loss_forward(&a, &b).map(|_| ()),
        stub.mse_loss_backward(&a, &b).map(|_| ()),
        stub.l1_loss_forward(&a, &b).map(|_| ()),
        stub.l1_loss_backward(&a, &b).map(|_| ()),
        stub.huber_loss_forward(&a, &b, 1.0).map(|_| ()),
        stub.huber_loss_backward(&a, &b, 1.0).map(|_| ()),
    ];

    for (idx, res) in results.into_iter().enumerate() {
        assert!(
            matches!(res, Err(OjasError::Unsupported { .. })),
            "op index {idx} did not return OjasError::Unsupported: {res:?}"
        );
    }
}

#[test]
fn seeded_host_constructors_deterministic_and_stream_independent() {
    let budget = Budget::new(1024 * 1024);

    let o = Tensor::ones(&[2, 3], DType::F32, &budget).unwrap();
    assert_eq!(o.to_f32_vec().unwrap(), vec![1.0; 6]);

    let u1 = Tensor::rand_seeded(&[128], 42, 0, &budget).unwrap();
    let u2 = Tensor::rand_seeded(&[128], 42, 0, &budget).unwrap();
    let u3 = Tensor::rand_seeded(&[128], 42, 1, &budget).unwrap();
    assert_eq!(u1.to_f32_vec().unwrap(), u2.to_f32_vec().unwrap());
    assert_ne!(u1.to_f32_vec().unwrap(), u3.to_f32_vec().unwrap());
    assert!(u1
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|&v| (0.0..1.0).contains(&v)));

    let n1 = Tensor::randn_seeded(&[128], 42, 0, &budget).unwrap();
    let n2 = Tensor::randn_seeded(&[128], 42, 0, &budget).unwrap();
    let n3 = Tensor::randn_seeded(&[128], 42, 1, &budget).unwrap();
    assert_eq!(n1.to_f32_vec().unwrap(), n2.to_f32_vec().unwrap());
    assert_ne!(n1.to_f32_vec().unwrap(), n3.to_f32_vec().unwrap());
    assert!(n1.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));

    let tiny = Budget::new(16);
    assert!(matches!(
        Tensor::randn_seeded(&[64], 1, 0, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
}

fn bits_of(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn assert_finite_nonzero_grad(tape: &mut Tape<CpuBackend>, var: ojas_autograd::Var, name: &str) {
    let g = match tape.take_grad(var).unwrap() {
        ojas_autograd::Grad::Present(t) => t,
        other => panic!("{name}: expected Present gradient, got {other:?}"),
    };
    let vals = g.to_f32_vec().unwrap();
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "{name}: non-finite gradient"
    );
    assert!(
        vals.iter().any(|&v| v != 0.0),
        "{name}: expected non-zero gradient"
    );
}

#[test]
fn all_16_new_executor_ops_tape_eval_parity_and_gradients() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);

    // Helper: run an op on both Tape and Eval, check bit-exact forward parity and non-zero finite grad.
    // 1. rope
    {
        let x = Tensor::randn_seeded(&[1, 3, 2, 4], 1, 0, &budget).unwrap();
        let cos = Tensor::ones(&[3, 4], DType::F32, &budget).unwrap();
        let sin = Tensor::from_f32(
            &[0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 0.3, 0.4, 0.5, 0.6],
            &[3, 4],
            &budget,
        )
        .unwrap();
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(x.clone()).unwrap();
        let yv = Executor::rope(&mut tape, &xv, &cos, &sin).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let loss = tape.reduce_sum(yv, 3).unwrap();
        let loss = tape.reduce_sum(loss, 2).unwrap();
        let loss = tape.reduce_sum(loss, 1).unwrap();
        let loss = tape.reduce_sum(loss, 0).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "rope");

        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::rope(&mut eval, &x, &cos, &sin).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));
    }

    // 2. causal_sdpa
    {
        let q = Tensor::randn_seeded(&[1, 2, 4, 4], 2, 0, &budget).unwrap();
        let k = Tensor::randn_seeded(&[1, 2, 4, 4], 2, 1, &budget).unwrap();
        let v = Tensor::randn_seeded(&[1, 2, 4, 4], 2, 2, &budget).unwrap();
        let mut tape = Tape::new(backend.clone());
        let qv = tape.leaf(q.clone()).unwrap();
        let kv = tape.leaf(k.clone()).unwrap();
        let vv = tape.leaf(v.clone()).unwrap();
        let yv = Executor::causal_sdpa(&mut tape, &qv, &kv, &vv, None).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let target = Tensor::zeros(&[1, 2, 4, 4], DType::F32, &budget).unwrap();
        let tv = tape.frozen_leaf(target).unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, qv, "causal_sdpa.q");
        assert_finite_nonzero_grad(&mut tape, kv, "causal_sdpa.k");
        assert_finite_nonzero_grad(&mut tape, vv, "causal_sdpa.v");

        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::causal_sdpa(&mut eval, &q, &k, &v, None).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));
    }

    // 3. attention (bidirectional with bias and key_lens)
    {
        let q = Tensor::randn_seeded(&[1, 2, 3, 4], 3, 0, &budget).unwrap();
        let k = Tensor::randn_seeded(&[1, 2, 4, 4], 3, 1, &budget).unwrap();
        let v = Tensor::randn_seeded(&[1, 2, 4, 4], 3, 2, &budget).unwrap();
        let bias = Tensor::randn_seeded(&[1, 2, 3, 4], 3, 3, &budget).unwrap();
        let key_lens = Tensor::from_u32(&[3], &[1], &budget).unwrap();
        let mut tape = Tape::new(backend.clone());
        let qv = tape.leaf(q.clone()).unwrap();
        let kv = tape.leaf(k.clone()).unwrap();
        let vv = tape.leaf(v.clone()).unwrap();
        let bv = tape.leaf(bias.clone()).unwrap();
        let yv = Executor::attention(
            &mut tape,
            &qv,
            &kv,
            &vv,
            Some(&bv),
            Some(&key_lens),
            false,
            None,
        )
        .unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[1, 2, 3, 4], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, qv, "attention.q");
        assert_finite_nonzero_grad(&mut tape, bv, "attention.bias");

        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::attention(
            &mut eval,
            &q,
            &k,
            &v,
            Some(&bias),
            Some(&key_lens),
            false,
            None,
        )
        .unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));
    }

    // 4. softmax
    {
        let x = Tensor::randn_seeded(&[2, 5], 4, 0, &budget).unwrap();
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(x.clone()).unwrap();
        let yv = Executor::softmax(&mut tape, &xv).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::randn_seeded(&[2, 5], 4, 1, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "softmax");

        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::softmax(&mut eval, &x).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));
    }

    // 5. conv_transpose2d
    {
        let x = Tensor::randn_seeded(&[1, 2, 3, 3], 5, 0, &budget).unwrap();
        let w = Tensor::randn_seeded(&[2, 3, 2, 2], 5, 1, &budget).unwrap();
        let b = Tensor::randn_seeded(&[3], 5, 2, &budget).unwrap();
        let params = ConvTranspose2dParams {
            stride: [2, 2],
            padding: [0, 0],
            output_padding: [0, 0],
        };
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(x.clone()).unwrap();
        let wv = tape.leaf(w.clone()).unwrap();
        let bv = tape.leaf(b.clone()).unwrap();
        let yv = Executor::conv_transpose2d(&mut tape, &xv, &wv, Some(&bv), params).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(y_tape.shape(), DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "conv_transpose2d.x");
        assert_finite_nonzero_grad(&mut tape, wv, "conv_transpose2d.w");
        assert_finite_nonzero_grad(&mut tape, bv, "conv_transpose2d.b");

        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::conv_transpose2d(&mut eval, &x, &w, Some(&b), params).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));
    }

    // 6. max_pool2d & 7. avg_pool2d & 8. interpolate_bilinear
    {
        let x = Tensor::randn_seeded(&[1, 2, 4, 4], 6, 0, &budget).unwrap();

        // max_pool2d
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(x.clone()).unwrap();
        let yv = Executor::max_pool2d(&mut tape, &xv, [2, 2], [2, 2]).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(y_tape.shape(), DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "max_pool2d");
        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::max_pool2d(&mut eval, &x, [2, 2], [2, 2]).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));

        // avg_pool2d
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(x.clone()).unwrap();
        let yv = Executor::avg_pool2d(&mut tape, &xv, [2, 2], [2, 2]).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(y_tape.shape(), DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "avg_pool2d");
        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::avg_pool2d(&mut eval, &x, [2, 2], [2, 2]).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));

        // interpolate_bilinear
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(x.clone()).unwrap();
        let yv = Executor::interpolate_bilinear(&mut tape, &xv, [6, 6], false).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(y_tape.shape(), DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "interpolate_bilinear");
        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::interpolate_bilinear(&mut eval, &x, [6, 6], false).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));
    }

    // 9. concat & 10. slice & 11. reduce_sum & 12. reduce_mean
    {
        let a = Tensor::randn_seeded(&[2, 3], 7, 0, &budget).unwrap();
        let b = Tensor::randn_seeded(&[2, 2], 7, 1, &budget).unwrap();

        // concat
        let mut tape = Tape::new(backend.clone());
        let av = tape.leaf(a.clone()).unwrap();
        let bv = tape.leaf(b.clone()).unwrap();
        let cv = Executor::concat(&mut tape, &[&av, &bv], 1).unwrap();
        let c_tape = tape.value(cv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[2, 5], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(cv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, av, "concat.a");
        assert_finite_nonzero_grad(&mut tape, bv, "concat.b");
        let mut eval = Eval::new(backend.clone());
        let c_eval = Executor::concat(&mut eval, &[&a, &b], 1).unwrap();
        assert_eq!(bits_of(&c_tape), bits_of(&c_eval));

        // slice
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(c_tape.clone()).unwrap();
        let sv = Executor::slice(&mut tape, &xv, 1, 1, 3).unwrap();
        let s_tape = tape.value(sv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[2, 3], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(sv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "slice");
        let mut eval = Eval::new(backend.clone());
        let s_eval = Executor::slice(&mut eval, &c_eval, 1, 1, 3).unwrap();
        assert_eq!(bits_of(&s_tape), bits_of(&s_eval));

        // reduce_sum
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(a.clone()).unwrap();
        let rv = Executor::reduce_sum(&mut tape, &xv, 1).unwrap();
        let r_tape = tape.value(rv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[2], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(rv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "reduce_sum");
        let mut eval = Eval::new(backend.clone());
        let r_eval = Executor::reduce_sum(&mut eval, &a, 1).unwrap();
        assert_eq!(bits_of(&r_tape), bits_of(&r_eval));

        // reduce_mean
        let mut tape = Tape::new(backend.clone());
        let xv = tape.leaf(a.clone()).unwrap();
        let rv = Executor::reduce_mean(&mut tape, &xv, 1).unwrap();
        let r_tape = tape.value(rv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[2], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(rv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, xv, "reduce_mean");
        let mut eval = Eval::new(backend.clone());
        let r_eval = Executor::reduce_mean(&mut eval, &a, 1).unwrap();
        assert_eq!(bits_of(&r_tape), bits_of(&r_eval));
    }

    // 13. broadcast_add & 14. broadcast_mul & 15. scale & 16. permute
    {
        let a = Tensor::randn_seeded(&[2, 3, 4], 8, 0, &budget).unwrap();
        let b = Tensor::randn_seeded(&[1, 3, 1], 8, 1, &budget).unwrap();

        // broadcast_add
        let mut tape = Tape::new(backend.clone());
        let av = tape.leaf(a.clone()).unwrap();
        let bv = tape.leaf(b.clone()).unwrap();
        let yv = Executor::broadcast_add(&mut tape, &av, &bv).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[2, 3, 4], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, av, "broadcast_add.a");
        assert_finite_nonzero_grad(&mut tape, bv, "broadcast_add.b");
        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::broadcast_add(&mut eval, &a, &b).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));

        // broadcast_mul
        let mut tape = Tape::new(backend.clone());
        let av = tape.leaf(a.clone()).unwrap();
        let bv = tape.leaf(b.clone()).unwrap();
        let yv = Executor::broadcast_mul(&mut tape, &av, &bv).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[2, 3, 4], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, av, "broadcast_mul.a");
        assert_finite_nonzero_grad(&mut tape, bv, "broadcast_mul.b");
        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::broadcast_mul(&mut eval, &a, &b).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));

        // scale
        let mut tape = Tape::new(backend.clone());
        let av = tape.leaf(a.clone()).unwrap();
        let yv = Executor::scale(&mut tape, &av, 0.25).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[2, 3, 4], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, av, "scale");
        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::scale(&mut eval, &a, 0.25).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));

        // permute
        let mut tape = Tape::new(backend.clone());
        let av = tape.leaf(a.clone()).unwrap();
        let yv = Executor::permute(&mut tape, &av, &[0, 2, 1]).unwrap();
        let y_tape = tape.value(yv).unwrap().clone();
        let tv = tape
            .frozen_leaf(Tensor::zeros(&[2, 4, 3], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(yv, tv).unwrap();
        tape.backward(loss).unwrap();
        assert_finite_nonzero_grad(&mut tape, av, "permute");
        let mut eval = Eval::new(backend.clone());
        let y_eval = Executor::permute(&mut eval, &a, &[0, 2, 1]).unwrap();
        assert_eq!(bits_of(&y_tape), bits_of(&y_eval));
    }
}

#[test]
fn embedding_module_in_sequential_trains_and_rejects_non_integer() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let mut store = ParamStore::new();
    let emb = Embedding::new("emb", 12, 8, 1, &budget, &mut store).unwrap();
    let model = Sequential::<CpuBackend>::new()
        .push(emb.clone())
        .push(LayerNorm::new("ln", 8, 1e-5, &budget, &mut store).unwrap())
        .push(Linear::new("fc1", 8, 16, true, 2, &budget, &mut store).unwrap())
        .push(Gelu)
        .push(Linear::new("head", 16, 12, true, 3, &budget, &mut store).unwrap());

    // Reject non-integer inputs (F32 and BF16) on both Tape and Eval.
    let float_ids = Tensor::from_f32(&[0.0, 1.0, 2.0], &[3], &budget).unwrap();
    let bf16_ids =
        Tensor::from_bf16_bits(&[f32_to_bf16(0.0), f32_to_bf16(1.0)], &[2], &budget).unwrap();
    let mut tape = Tape::new(backend.clone());
    let fvar = tape.frozen_leaf(float_ids.clone()).unwrap();
    assert!(matches!(
        emb.forward(&mut tape, fvar),
        Err(OjasError::Dtype {
            expected: DType::U32,
            got: DType::F32,
            ..
        })
    ));
    let bvar = tape.frozen_leaf(bf16_ids.clone()).unwrap();
    assert!(matches!(
        emb.forward(&mut tape, bvar),
        Err(OjasError::Dtype {
            expected: DType::U32,
            got: DType::Bf16,
            ..
        })
    ));
    let mut eval = Eval::new(backend.clone());
    assert!(matches!(
        emb.forward(&mut eval, float_ids),
        Err(OjasError::Dtype {
            expected: DType::U32,
            got: DType::F32,
            ..
        })
    ));
    assert!(matches!(
        emb.forward(&mut eval, bf16_ids),
        Err(OjasError::Dtype {
            expected: DType::U32,
            got: DType::Bf16,
            ..
        })
    ));

    // Train Sequential starting with Embedding via Trainer::step.
    let ids = Tensor::from_u32(&[0, 1, 2, 3, 4, 5], &[6], &budget).unwrap();
    let targets = Tensor::from_u32(&[1, 2, 3, 4, 5, 0], &[6], &budget).unwrap();
    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(5e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend.clone(), opt, TrainerConfig::new(5e-2)).unwrap();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..20 {
        let report = trainer
            .step(&[(&ids, &targets)], |tape, (x, y)| {
                let xv = tape.frozen_leaf((*x).clone())?;
                let logits = model.forward_tape(tape, xv)?;
                tape.cross_entropy(logits, (*y).clone(), None)
            })
            .unwrap();
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }
    assert!(
        last_loss < first_loss * 0.5,
        "expected Sequential+Embedding loss to drop: {first_loss} -> {last_loss}"
    );

    // Tape vs Eval parity through Sequential starting with Embedding.
    let mut tape = Tape::new(backend.clone());
    let xv = tape.frozen_leaf(ids.clone()).unwrap();
    let yv = model.forward_tape(&mut tape, xv).unwrap();
    let y_tape = tape.value(yv).unwrap().clone();
    let mut eval = Eval::new(backend);
    let y_eval = model.forward_eval(&mut eval, ids).unwrap();
    assert_eq!(bits_of(&y_tape), bits_of(&y_eval));
}

#[test]
fn param_store_bf16_f16_widened_and_partial_loading() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let dir = std::env::temp_dir().join(format!("ojas_nn_param_dtype_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Built-in layer DType::Bf16 constructors + ParamStore BF16 save/load.
    let mut bf16_store = ParamStore::new();
    let l_bf16 =
        Linear::new_with_dtype("lin", 4, 3, true, DType::Bf16, 1, &budget, &mut bf16_store)
            .unwrap();
    let e_bf16 =
        Embedding::new_with_dtype("emb", 8, 4, DType::Bf16, 2, &budget, &mut bf16_store).unwrap();
    let ln_bf16 =
        LayerNorm::new_with_dtype("ln", 4, 1e-5, DType::Bf16, &budget, &mut bf16_store).unwrap();
    let rms_bf16 =
        RmsNorm::new_with_dtype("rms", 4, 1e-5, DType::Bf16, &budget, &mut bf16_store).unwrap();
    let cp = Conv2dParams {
        stride: [1, 1],
        padding: [0, 0],
        dilation: [1, 1],
        groups: 1,
    };
    let conv_bf16 = Conv2d::new_with_dtype(
        "conv",
        2,
        4,
        [3, 3],
        cp,
        true,
        DType::Bf16,
        3,
        &budget,
        &mut bf16_store,
    )
    .unwrap();
    let bn_bf16 =
        BatchNorm2d::new_with_dtype("bn", 4, 0.1, 1e-5, DType::Bf16, &budget, &mut bf16_store)
            .unwrap();
    let gn_bf16 =
        GroupNorm::new_with_dtype("gn", 2, 4, 1e-5, DType::Bf16, &budget, &mut bf16_store).unwrap();

    assert_eq!(l_bf16.weight.dtype(), DType::Bf16);
    assert_eq!(e_bf16.weight.dtype(), DType::Bf16);
    assert_eq!(ln_bf16.weight.dtype(), DType::Bf16);
    assert_eq!(rms_bf16.weight.dtype(), DType::Bf16);
    assert_eq!(conv_bf16.weight.dtype(), DType::Bf16);
    assert_eq!(bn_bf16.weight.dtype(), DType::Bf16);
    assert_eq!(bn_bf16.running_mean.dtype(), DType::F32);
    assert_eq!(bn_bf16.running_var.dtype(), DType::F32);
    assert_eq!(gn_bf16.weight.dtype(), DType::Bf16);

    // Reject non-float dtype on layer constructor.
    assert!(matches!(
        Linear::new_with_dtype("bad", 4, 3, false, DType::U32, 1, &budget, &mut bf16_store),
        Err(OjasError::Dtype { .. })
    ));

    // Save F32 store as BF16 safetensors and verify file dtype is BF16.
    let mut f32_store = ParamStore::new();
    let l1 = Linear::new("a", 4, 2, true, 10, &budget, &mut f32_store).unwrap();
    let _l2 = Linear::new("b", 2, 2, false, 11, &budget, &mut f32_store).unwrap();
    let bf16_path = dir.join("weights_bf16.safetensors");
    f32_store
        .save_safetensors_with_dtype(&backend, &bf16_path, &BTreeMap::new(), StDtype::BF16)
        .unwrap();
    let st = SafeTensors::open(&bf16_path).unwrap();
    assert_eq!(st.tensor_info("a.weight").unwrap().dtype, StDtype::BF16);

    // Load BF16 safetensors into an F32 store (widened via read_f32_widened).
    let mut loaded_f32 = ParamStore::new();
    let l1_loaded = Linear::new("a", 4, 2, true, 99, &budget, &mut loaded_f32).unwrap();
    let _l2_loaded = Linear::new("b", 2, 2, false, 99, &budget, &mut loaded_f32).unwrap();
    loaded_f32
        .load_safetensors(&backend, &bf16_path, &budget)
        .unwrap();
    let expected_widened: Vec<f32> = l1
        .weight
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|v| bf16_to_f32(f32_to_bf16(v)))
        .collect();
    assert_eq!(
        l1_loaded.weight.tensor().to_f32_vec().unwrap(),
        expected_widened
    );

    // 2. F16 widened loading.
    let f16_path = dir.join("weights_f16.safetensors");
    let src_vals = [0.5f32, -1.25, 2.0, 0.125];
    let f16_bytes = encode_f32_as(StDtype::F16, &src_vals).unwrap();
    write_safetensors(
        &f16_path,
        &[TensorOut {
            name: "w",
            dtype: StDtype::F16,
            shape: &[2, 2],
            data: &f16_bytes,
        }],
        &[],
    )
    .unwrap();
    let mut f16_store = ParamStore::new();
    let pw = f16_store
        .register("w", Tensor::zeros(&[2, 2], DType::F32, &budget).unwrap())
        .unwrap();
    f16_store
        .load_safetensors(&backend, &f16_path, &budget)
        .unwrap();
    let expected_f16: Vec<f32> = src_vals
        .iter()
        .map(|&v| f16_to_f32(f32_to_f16(v)))
        .collect();
    assert_eq!(pw.tensor().to_f32_vec().unwrap(), expected_f16);

    // 3. Non-strict partial loading.
    let mut partial_store = ParamStore::new();
    let pa = partial_store
        .register(
            "a.weight",
            Tensor::zeros(&[2, 4], DType::F32, &budget).unwrap(),
        )
        .unwrap();
    let pb = partial_store
        .register(
            "only_in_model",
            Tensor::ones(&[2], DType::F32, &budget).unwrap(),
        )
        .unwrap();
    // Strict mode refuses missing key.
    assert!(partial_store
        .load_safetensors(&backend, &bf16_path, &budget)
        .is_err());
    // Non-strict mode loads matching keys and reports missing & unexpected.
    let report = partial_store
        .load_safetensors_partial(&backend, &bf16_path, &budget, false)
        .unwrap();
    assert_eq!(report.loaded, vec!["a.weight".to_string()]);
    assert_eq!(report.missing, vec!["only_in_model".to_string()]);
    assert!(report.unexpected.contains(&"a.bias".to_string()));
    assert!(report.unexpected.contains(&"b.weight".to_string()));
    assert_eq!(pa.tensor().to_f32_vec().unwrap(), expected_widened);
    assert_eq!(pb.tensor().to_f32_vec().unwrap(), vec![1.0, 1.0]);

    let _ = std::fs::remove_dir_all(&dir);
}

/// Minimal Transformer block exercising the new Executor ops (rope, causal_sdpa,
/// permute, scale, silu, mul, add) so it runs under both Tape (with Autocast) and Eval.
struct MiniTransformerBlock {
    norm1: RmsNorm,
    qkv: Linear,
    out_proj: Linear,
    norm2: RmsNorm,
    w1: Linear,
    w2: Linear,
    num_heads: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
}

impl MiniTransformerBlock {
    fn new(
        prefix: &str,
        dim: usize,
        num_heads: usize,
        seq_len: usize,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Self {
        let head_dim = dim / num_heads;
        let mut cos_vals = Vec::with_capacity(seq_len * head_dim);
        let mut sin_vals = Vec::with_capacity(seq_len * head_dim);
        for t in 0..seq_len {
            for i in 0..head_dim {
                let half_i = i % (head_dim / 2);
                let angle = (t as f32) / (10000.0f32).powf((2 * half_i) as f32 / head_dim as f32);
                cos_vals.push(angle.cos());
                sin_vals.push(angle.sin());
            }
        }
        Self {
            norm1: RmsNorm::new(&format!("{prefix}.n1"), dim, 1e-5, budget, store).unwrap(),
            qkv: Linear::new(
                &format!("{prefix}.qkv"),
                dim,
                3 * dim,
                false,
                seed,
                budget,
                store,
            )
            .unwrap(),
            out_proj: Linear::new(
                &format!("{prefix}.out"),
                dim,
                dim,
                false,
                seed + 1,
                budget,
                store,
            )
            .unwrap(),
            norm2: RmsNorm::new(&format!("{prefix}.n2"), dim, 1e-5, budget, store).unwrap(),
            w1: Linear::new(
                &format!("{prefix}.w1"),
                dim,
                2 * dim,
                false,
                seed + 2,
                budget,
                store,
            )
            .unwrap(),
            w2: Linear::new(
                &format!("{prefix}.w2"),
                2 * dim,
                dim,
                false,
                seed + 3,
                budget,
                store,
            )
            .unwrap(),
            num_heads,
            head_dim,
            cos: Tensor::from_f32(&cos_vals, &[seq_len, head_dim], budget).unwrap(),
            sin: Tensor::from_f32(&sin_vals, &[seq_len, head_dim], budget).unwrap(),
        }
    }
}

impl Module for MiniTransformerBlock {
    fn forward<E: Executor>(&self, exec: &mut E, x: E::Value) -> Result<E::Value, OjasError> {
        let shape = exec.shape_of(&x)?;
        let (b, t, d) = (shape[0], shape[1], shape[2]);
        let h = self.norm1.forward(exec, x.clone())?;
        let qkv = self.qkv.forward(exec, h)?;
        let q = exec.slice(&qkv, 2, 0, d)?;
        let k = exec.slice(&qkv, 2, d, d)?;
        let v = exec.slice(&qkv, 2, 2 * d, d)?;

        let q = exec.reshape(&q, &[b, t, self.num_heads, self.head_dim])?;
        let k = exec.reshape(&k, &[b, t, self.num_heads, self.head_dim])?;
        let v = exec.reshape(&v, &[b, t, self.num_heads, self.head_dim])?;

        let q = exec.rope(&q, &self.cos, &self.sin)?;
        let k = exec.rope(&k, &self.cos, &self.sin)?;

        let q = exec.permute(&q, &[0, 2, 1, 3])?;
        let k = exec.permute(&k, &[0, 2, 1, 3])?;
        let v = exec.permute(&v, &[0, 2, 1, 3])?;

        let attn = exec.causal_sdpa(&q, &k, &v, None)?;
        let attn = exec.permute(&attn, &[0, 2, 1, 3])?;
        let attn = exec.reshape(&attn, &[b, t, d])?;
        let attn_out = self.out_proj.forward(exec, attn)?;
        let x = exec.add(&x, &attn_out)?;

        let h2 = self.norm2.forward(exec, x.clone())?;
        let ff = self.w1.forward(exec, h2)?;
        let ff = exec.silu(&ff)?;
        let ff = self.w2.forward(exec, ff)?;
        exec.add(&x, &ff)
    }
}

#[test]
fn mixed_precision_transformer_autocast_and_atomic_checkpoint_resume() {
    let (budget, cpu) = exact_cpu(128 * 1024 * 1024);
    let autocast_backend = Autocast::new(cpu.clone());
    let dir = std::env::temp_dir().join(format!("ojas_nn_ckpt_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 0. Non-Autocast backend refuses AutocastMode::Bf16 at Trainer::new.
    {
        let mut s = ParamStore::new();
        let _l = Linear::new("l", 4, 4, false, 1, &budget, &mut s).unwrap();
        let opt = AdamW::new(
            &cpu,
            s.trainable(),
            AdamWConfig::nanolab(1e-2, 0.0),
            &budget,
        )
        .unwrap();
        let res = Trainer::new(
            cpu.clone(),
            opt,
            TrainerConfig::new(1e-2).with_autocast(AutocastMode::Bf16),
        );
        assert!(matches!(res, Err(OjasError::Unsupported { .. })));
    }

    // 1. Mixed-precision BF16 Autocast Transformer in Sequential with Embedding + AdamW.
    const VOCAB: usize = 16;
    const DIM: usize = 8;
    const SEQ_LEN: usize = 4;
    const BATCH: usize = 2;
    let ids = Tensor::from_u32(&[0, 1, 2, 3, 4, 5, 6, 7], &[BATCH, SEQ_LEN], &budget).unwrap();
    let targets = Tensor::from_u32(&[1, 2, 3, 4, 5, 6, 7, 0], &[BATCH * SEQ_LEN], &budget).unwrap();

    let build_transformer = |seed: u64, store: &mut ParamStore| {
        Sequential::<Autocast<CpuBackend>>::new()
            .push(Embedding::new("emb", VOCAB, DIM, seed, &budget, store).unwrap())
            .push(MiniTransformerBlock::new(
                "blk",
                DIM,
                2,
                SEQ_LEN,
                seed + 10,
                &budget,
                store,
            ))
            .push(RmsNorm::new("norm_f", DIM, 1e-5, &budget, store).unwrap())
            .push(Linear::new("lm_head", DIM, VOCAB, false, seed + 20, &budget, store).unwrap())
    };

    let mut store = ParamStore::new();
    let model = build_transformer(42, &mut store);
    let opt = AdamW::new(
        &autocast_backend,
        store.trainable(),
        AdamWConfig::nanolab(3e-2, 0.0),
        &budget,
    )
    .unwrap();
    let cfg = TrainerConfig::new(3e-2).with_autocast(AutocastMode::Bf16);
    let mut trainer = Trainer::new(autocast_backend.clone(), opt, cfg).unwrap();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..12 {
        let r = trainer
            .step(&[(&ids, &targets)], |tape, (x, y)| {
                let xv = tape.frozen_leaf((*x).clone())?;
                let logits = model.forward_tape(tape, xv)?;
                let flat = tape.reshape(logits, &[BATCH * SEQ_LEN, VOCAB])?;
                tape.cross_entropy(flat, (*y).clone(), None)
            })
            .unwrap();
        if step == 0 {
            first_loss = r.loss;
        }
        last_loss = r.loss;
    }
    assert!(
        last_loss < first_loss * 0.5,
        "BF16 Autocast Transformer did not converge: {first_loss} -> {last_loss}"
    );
    // Master weights must remain F32 under BF16 Autocast.
    for p in store.all() {
        assert_eq!(
            p.dtype(),
            DType::F32,
            "master weight {} must stay F32",
            p.name()
        );
    }

    // Save atomic 3-file checkpoint directory for AdamW under Autocast and verify exact resume.
    let adam_dir = dir.join("adamw_ckpt");
    trainer.save_checkpoint_dir(&store, &adam_dir).unwrap();
    assert!(adam_dir.join(MODEL_FILE).is_file());
    assert!(adam_dir.join(OPTIM_FILE).is_file());
    assert!(adam_dir.join(STATE_FILE).is_file());

    // Continue reference trainer for 2 more steps.
    let mut ref_losses = Vec::new();
    for _ in 0..2 {
        let r = trainer
            .step(&[(&ids, &targets)], |tape, (x, y)| {
                let xv = tape.frozen_leaf((*x).clone())?;
                let logits = model.forward_tape(tape, xv)?;
                let flat = tape.reshape(logits, &[BATCH * SEQ_LEN, VOCAB])?;
                tape.cross_entropy(flat, (*y).clone(), None)
            })
            .unwrap();
        ref_losses.push(r.loss.to_bits());
    }

    // Resume into a brand-new model/store/optimizer/trainer with a different seed.
    let mut store2 = ParamStore::new();
    let model2 = build_transformer(999, &mut store2);
    let opt2 = AdamW::new(
        &autocast_backend,
        store2.trainable(),
        AdamWConfig::nanolab(3e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer2 = Trainer::new(autocast_backend.clone(), opt2, cfg).unwrap();
    let resumed_step = trainer2
        .resume_from_dir(&store2, &adam_dir, &budget)
        .unwrap();
    assert_eq!(resumed_step, 12);
    assert_eq!(trainer2.optimizer().step_count(), 12);

    let mut resumed_losses = Vec::new();
    for _ in 0..2 {
        let r = trainer2
            .step(&[(&ids, &targets)], |tape, (x, y)| {
                let xv = tape.frozen_leaf((*x).clone())?;
                let logits = model2.forward_tape(tape, xv)?;
                let flat = tape.reshape(logits, &[BATCH * SEQ_LEN, VOCAB])?;
                tape.cross_entropy(flat, (*y).clone(), None)
            })
            .unwrap();
        resumed_losses.push(r.loss.to_bits());
    }
    assert_eq!(ref_losses, resumed_losses);
    for (p1, p2) in store.all().iter().zip(store2.all().iter()) {
        assert_eq!(
            bits_of(&p1.tensor()),
            bits_of(&p2.tensor()),
            "AdamW resumed weight mismatch for {}",
            p1.name()
        );
    }

    // 2. Exact atomic checkpoint resume for Sgd (with momentum + nesterov + weight_decay).
    {
        let sgd_dir = dir.join("sgd_ckpt");
        let sgd_cfg = SgdConfig {
            lr: 2e-2,
            momentum: 0.9,
            weight_decay: 1e-3,
            nesterov: true,
        };
        let x = Tensor::randn_seeded(&[3, 4], 55, 0, &budget).unwrap();
        let y = Tensor::randn_seeded(&[3, 2], 55, 1, &budget).unwrap();

        let mut s1 = ParamStore::new();
        let m1 = Linear::new("fc", 4, 2, true, 1, &budget, &mut s1).unwrap();
        let mut t1 = Trainer::new(
            cpu.clone(),
            Sgd::new(&cpu, s1.trainable(), sgd_cfg, &budget).unwrap(),
            TrainerConfig::new(2e-2),
        )
        .unwrap();
        for _ in 0..2 {
            t1.step(&[(&x, &y)], |tape, (bx, by)| {
                let xv = tape.frozen_leaf((*bx).clone())?;
                let yv = tape.frozen_leaf((*by).clone())?;
                let pred = m1.forward(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();
        }
        t1.save_checkpoint_dir(&s1, &sgd_dir).unwrap();

        let r_ref = t1
            .step(&[(&x, &y)], |tape, (bx, by)| {
                let xv = tape.frozen_leaf((*bx).clone())?;
                let yv = tape.frozen_leaf((*by).clone())?;
                let pred = m1.forward(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();

        let mut s2 = ParamStore::new();
        let m2 = Linear::new("fc", 4, 2, true, 777, &budget, &mut s2).unwrap();
        let mut t2 = Trainer::new(
            cpu.clone(),
            Sgd::new(&cpu, s2.trainable(), sgd_cfg, &budget).unwrap(),
            TrainerConfig::new(2e-2),
        )
        .unwrap();
        assert_eq!(t2.resume_from_dir(&s2, &sgd_dir, &budget).unwrap(), 2);
        let r_res = t2
            .step(&[(&x, &y)], |tape, (bx, by)| {
                let xv = tape.frozen_leaf((*bx).clone())?;
                let yv = tape.frozen_leaf((*by).clone())?;
                let pred = m2.forward(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();
        assert_eq!(r_ref.loss.to_bits(), r_res.loss.to_bits());
        assert_eq!(bits_of(&m1.weight.tensor()), bits_of(&m2.weight.tensor()));

        // Also verify Sgd with momentum == 0.0 (no velocity buffers).
        let sgd0_dir = dir.join("sgd0_ckpt");
        let sgd0_cfg = SgdConfig {
            lr: 2e-2,
            momentum: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        };
        let mut s0_a = ParamStore::new();
        let m0_a = Linear::new("fc", 4, 2, true, 1, &budget, &mut s0_a).unwrap();
        let mut t0_a = Trainer::new(
            cpu.clone(),
            Sgd::new(&cpu, s0_a.trainable(), sgd0_cfg, &budget).unwrap(),
            TrainerConfig::new(2e-2),
        )
        .unwrap();
        t0_a.step(&[(&x, &y)], |tape, (bx, by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let yv = tape.frozen_leaf((*by).clone())?;
            let pred = m0_a.forward(tape, xv)?;
            tape.mse_loss(pred, yv)
        })
        .unwrap();
        t0_a.save_checkpoint_dir(&s0_a, &sgd0_dir).unwrap();

        let mut s0_b = ParamStore::new();
        let m0_b = Linear::new("fc", 4, 2, true, 999, &budget, &mut s0_b).unwrap();
        let mut t0_b = Trainer::new(
            cpu.clone(),
            Sgd::new(&cpu, s0_b.trainable(), sgd0_cfg, &budget).unwrap(),
            TrainerConfig::new(2e-2),
        )
        .unwrap();
        assert_eq!(t0_b.resume_from_dir(&s0_b, &sgd0_dir, &budget).unwrap(), 1);
        assert_eq!(
            bits_of(&m0_a.weight.tensor()),
            bits_of(&m0_b.weight.tensor())
        );
    }

    // 3. Exact atomic checkpoint resume for Muon (2D matrix weights).
    {
        let muon_dir = dir.join("muon_ckpt");
        let mut muon_cfg = MuonNs5Config::nanolab_default();
        muon_cfg.lr = 1e-2;
        let x = Tensor::randn_seeded(&[3, 4], 66, 0, &budget).unwrap();
        let y = Tensor::randn_seeded(&[3, 4], 66, 1, &budget).unwrap();

        let mut s1 = ParamStore::new();
        let m1 = Linear::new("fc", 4, 4, false, 1, &budget, &mut s1).unwrap();
        let mut t1 = Trainer::new(
            cpu.clone(),
            Muon::new(&cpu, s1.trainable(), muon_cfg, &budget).unwrap(),
            TrainerConfig::new(1e-2),
        )
        .unwrap();
        for _ in 0..2 {
            t1.step(&[(&x, &y)], |tape, (bx, by)| {
                let xv = tape.frozen_leaf((*bx).clone())?;
                let yv = tape.frozen_leaf((*by).clone())?;
                let pred = m1.forward(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();
        }
        t1.save_checkpoint_dir(&s1, &muon_dir).unwrap();

        let r_ref = t1
            .step(&[(&x, &y)], |tape, (bx, by)| {
                let xv = tape.frozen_leaf((*bx).clone())?;
                let yv = tape.frozen_leaf((*by).clone())?;
                let pred = m1.forward(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();

        let mut s2 = ParamStore::new();
        let m2 = Linear::new("fc", 4, 4, false, 888, &budget, &mut s2).unwrap();
        let mut t2 = Trainer::new(
            cpu.clone(),
            Muon::new(&cpu, s2.trainable(), muon_cfg, &budget).unwrap(),
            TrainerConfig::new(1e-2),
        )
        .unwrap();
        assert_eq!(t2.resume_from_dir(&s2, &muon_dir, &budget).unwrap(), 2);
        let r_res = t2
            .step(&[(&x, &y)], |tape, (bx, by)| {
                let xv = tape.frozen_leaf((*bx).clone())?;
                let yv = tape.frozen_leaf((*by).clone())?;
                let pred = m2.forward(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();
        assert_eq!(r_ref.loss.to_bits(), r_res.loss.to_bits());
        assert_eq!(bits_of(&m1.weight.tensor()), bits_of(&m2.weight.tensor()));
    }

    // 4. Target-directory guard refuses overwriting a non-checkpoint directory.
    {
        let foreign_dir = dir.join("not_a_ckpt");
        std::fs::create_dir_all(&foreign_dir).unwrap();
        let sentinel = foreign_dir.join("notes.txt");
        std::fs::write(&sentinel, b"keep me").unwrap();
        let err = trainer
            .save_checkpoint_dir(&store, &foreign_dir)
            .unwrap_err();
        assert!(matches!(err, OjasError::OutOfRange { .. }));
        assert_eq!(std::fs::read(&sentinel).unwrap(), b"keep me");
    }

    // 5. BF16 model.safetensors inside atomic 3-file checkpoint dir + resume.
    {
        let bf16_ckpt = dir.join("bf16_ckpt");
        trainer
            .save_checkpoint_dir_with_dtype(&store, &bf16_ckpt, StDtype::BF16)
            .unwrap();
        let st = SafeTensors::open(&bf16_ckpt.join(MODEL_FILE)).unwrap();
        assert_eq!(st.tensor_info("emb.weight").unwrap().dtype, StDtype::BF16);
        let mut s_bf = ParamStore::new();
        let _m_bf = build_transformer(1234, &mut s_bf);
        let opt_bf = AdamW::new(
            &autocast_backend,
            s_bf.trainable(),
            AdamWConfig::nanolab(3e-2, 0.0),
            &budget,
        )
        .unwrap();
        let mut t_bf = Trainer::new(autocast_backend.clone(), opt_bf, cfg).unwrap();
        assert_eq!(
            t_bf.resume_from_dir(&s_bf, &bf16_ckpt, &budget).unwrap(),
            14
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
