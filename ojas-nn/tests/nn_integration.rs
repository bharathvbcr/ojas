#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use ojas_autograd::Tape;
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendId, BackendModule, Budget, Conv2dParams, DType,
    MuonNs5Config, OjasError, PerHeadGateGrad, Tensor, ValueResidualGrad,
};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    extract_grads, AdamW, BatchNorm2d, Conv2d, Dropout, Embedding, Eval, Executor, Flatten, Gelu,
    GroupNorm, LayerNorm, Linear, LrSchedule, Module, MultiOptimizer, Muon, Optimizer, ParamGroup,
    ParamStore, Parameter, Relu, RmsNorm, Sequential, Sgd, SgdConfig, Sigmoid, Silu, Tanh, Trainer,
    TrainerConfig, GRAD_ABS_LIMIT,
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

#[test]
fn tape_and_var_id_generation_accessors() {
    let (budget, backend) = exact_cpu(8 * 1024 * 1024);
    let mut tape_a = Tape::new(backend.clone());
    let tape_b = Tape::new(backend);
    assert_ne!(tape_a.id(), tape_b.id());
    assert_eq!(tape_a.generation(), 0);

    let t = Tensor::ones(&[2], DType::F32, &budget).unwrap();
    let v0 = tape_a.leaf(t.clone()).unwrap();
    assert_eq!(v0.tape_id(), tape_a.id());
    assert_eq!(v0.generation(), 0);

    tape_a.clear();
    assert_eq!(tape_a.generation(), 1);
    let v1 = tape_a.leaf(t).unwrap();
    assert_eq!(v1.tape_id(), tape_a.id());
    assert_eq!(v1.generation(), 1);
    assert_eq!(v0.generation(), 0);
}

#[test]
fn untracked_param_generation_pruning_and_extract_grads() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let mut store = ParamStore::new();
    let p = store
        .register("w", Tensor::ones(&[2, 2], DType::F32, &budget).unwrap())
        .unwrap();
    let mut tape = Tape::new(backend);

    // 100 forward-and-clear cycles without an optimizer must never accumulate stale Var handles.
    for _ in 0..100 {
        let _v = tape.param(&p).unwrap();
        assert_eq!(
            p.bound_var_count(),
            1,
            "stale Var handles from prior generations must be pruned on record"
        );
        tape.clear();
    }
    // After the final clear, p still has at most 1 stale handle until next record or clear_bound_vars.
    assert_eq!(p.bound_var_count(), 1);

    // extract_grads on the cleared tape skips stale handles without error and does not clear tape.
    let gen_before = tape.generation();
    let stale_grads = extract_grads(&mut tape, std::slice::from_ref(&p)).unwrap();
    assert!(stale_grads[0].is_none());
    assert_eq!(tape.generation(), gen_before);
    assert_eq!(p.bound_var_count(), 0);

    // Tied weights within the same generation keep both handles and accumulate gradients.
    let v1 = tape.param(&p).unwrap();
    let v2 = tape.param(&p).unwrap();
    assert_eq!(p.bound_var_count(), 2);
    let sum = tape.add(v1, v2).unwrap();
    let target = tape
        .frozen_leaf(Tensor::zeros(&[2, 2], DType::F32, &budget).unwrap())
        .unwrap();
    let loss = tape.mse_loss(sum, target).unwrap();
    tape.backward(loss).unwrap();

    let gen_before_extract = tape.generation();
    let grads = extract_grads(&mut tape, std::slice::from_ref(&p)).unwrap();
    assert_eq!(
        tape.generation(),
        gen_before_extract,
        "extract_grads must not clear the tape"
    );
    let g_vals = grads[0].as_ref().unwrap().to_f32_vec().unwrap();
    // loss = mean((2*w)^2) = mean(4*w^2), d/dw = 8*w / 4 = 2*w = 2.0 at w=1.0
    for &v in &g_vals {
        assert!((v - 2.0).abs() < 1e-5, "expected grad 2.0, got {v}");
    }
    tape.clear();

    // Explicit clear_bound_vars on Parameter and ParamStore.
    let _ = tape.param(&p).unwrap();
    assert_eq!(p.bound_var_count(), 1);
    p.clear_bound_vars();
    assert_eq!(p.bound_var_count(), 0);

    let _ = tape.param(&p).unwrap();
    assert_eq!(p.bound_var_count(), 1);
    store.clear_bound_vars();
    assert_eq!(p.bound_var_count(), 0);
}

#[test]
fn trainer_step_recovers_from_all_error_paths() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let mut store = ParamStore::new();
    let l1 = Linear::new("l1", 4, 2, true, 1, &budget, &mut store).unwrap();
    let params = store.trainable();
    let opt = AdamW::new(
        &backend,
        params.clone(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(1e-2)).unwrap();

    let x = Tensor::randn_seeded(&[2, 4], 5, 0, &budget).unwrap();
    let y = Tensor::randn_seeded(&[2, 2], 5, 1, &budget).unwrap();

    let snapshot_bits = |ps: &[Parameter]| -> Vec<Vec<u32>> {
        ps.iter()
            .map(|p| {
                p.tensor()
                    .to_f32_vec()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect()
            })
            .collect()
    };

    let run_valid_step = |trainer: &mut Trainer<CpuBackend, AdamW<CpuBackend>>,
                          expected_step: u64| {
        let before = snapshot_bits(&params);
        let report = trainer
            .step(&[(&x, &y)], |tape, (bx, by)| {
                let xv = tape.frozen_leaf((*bx).clone())?;
                let yv = tape.frozen_leaf((*by).clone())?;
                let pred = l1.forward(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();
        assert_eq!(report.step, expected_step);
        assert!(report.loss.is_finite());
        assert_ne!(snapshot_bits(&params), before);
    };

    // 1. loss_fn returns an error after binding parameters on the tape.
    let before = snapshot_bits(&params);
    let err = trainer
        .step(&[(&x, &y)], |tape, (bx, _)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let _pred = l1.forward(tape, xv)?;
            Err(OjasError::OutOfRange {
                op: "user_loss_fn",
                detail: "synthetic batch error".to_string(),
            })
        })
        .unwrap_err();
    assert!(matches!(err, OjasError::OutOfRange { .. }));
    assert_eq!(trainer.optimizer().step_count(), 0);
    assert_eq!(snapshot_bits(&params), before);
    run_valid_step(&mut trainer, 1);

    // 2. Non-scalar loss returns OjasError::Shape and recovers cleanly.
    let before = snapshot_bits(&params);
    let err = trainer
        .step(&[(&x, &y)], |tape, (bx, _)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            l1.forward(tape, xv)
        })
        .unwrap_err();
    assert!(
        matches!(err, OjasError::Shape { .. }),
        "expected OjasError::Shape for non-scalar loss, got {err:?}"
    );
    assert_eq!(trainer.optimizer().step_count(), 1);
    assert_eq!(snapshot_bits(&params), before);
    run_valid_step(&mut trainer, 2);

    // 3. Non-finite scalar loss returns OjasError::NonFinite and recovers cleanly.
    let before = snapshot_bits(&params);
    let nan_scalar = Tensor::from_f32(&[f32::NAN], &[1], &budget).unwrap();
    let err = trainer
        .step(&[(&x, &y)], |tape, (bx, _)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let _pred = l1.forward(tape, xv)?;
            tape.frozen_leaf(nan_scalar.clone())
        })
        .unwrap_err();
    assert!(
        matches!(err, OjasError::NonFinite { .. }),
        "expected OjasError::NonFinite for NaN loss, got {err:?}"
    );
    assert_eq!(trainer.optimizer().step_count(), 2);
    assert_eq!(snapshot_bits(&params), before);
    run_valid_step(&mut trainer, 3);

    // 4. backward_seeded fails (sqrt(0.0) has finite forward 0.0 and non-finite backward 1/(2*0)).
    let before = snapshot_bits(&params);
    let zero_scalar = Tensor::zeros(&[1], DType::F32, &budget).unwrap();
    let err = trainer
        .step(&[(&x, &y)], |tape, (bx, _)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let _pred = l1.forward(tape, xv)?;
            let z = tape.leaf(zero_scalar.clone())?;
            tape.sqrt(z)
        })
        .unwrap_err();
    assert!(
        matches!(err, OjasError::NonFinite { .. }),
        "expected backward_seeded NonFinite error, got {err:?}"
    );
    assert_eq!(trainer.optimizer().step_count(), 3);
    assert_eq!(snapshot_bits(&params), before);
    run_valid_step(&mut trainer, 4);
}

#[test]
fn param_group_validation_rejects_duplicates_and_bad_lr_scale() {
    let (budget, backend) = exact_cpu(16 * 1024 * 1024);
    let mut store = ParamStore::new();
    let w1 = store
        .register("w1", Tensor::ones(&[2, 2], DType::F32, &budget).unwrap())
        .unwrap();
    let w2 = store
        .register("w2", Tensor::ones(&[2, 2], DType::F32, &budget).unwrap())
        .unwrap();

    // Duplicate across groups
    let err = AdamW::from_groups(
        &backend,
        vec![
            ParamGroup::new(vec![w1.clone()], AdamWConfig::nanolab(1e-2, 0.01)),
            ParamGroup::new(
                vec![w1.clone(), w2.clone()],
                AdamWConfig::nanolab(1e-2, 0.0),
            ),
        ],
        &budget,
    )
    .err()
    .unwrap();
    assert!(matches!(err, OjasError::OutOfRange { .. }));

    // Duplicate within a group
    let err = Sgd::from_groups(
        &backend,
        vec![ParamGroup::new(
            vec![w1.clone(), w1.clone()],
            SgdConfig::new(1e-2),
        )],
        &budget,
    )
    .err()
    .unwrap();
    assert!(matches!(err, OjasError::OutOfRange { .. }));

    // Negative lr_scale
    let err = Muon::from_groups(
        &backend,
        vec![
            ParamGroup::new(vec![w1.clone()], MuonNs5Config::nanolab_default()).with_lr_scale(-0.5),
        ],
        &budget,
    )
    .err()
    .unwrap();
    assert!(matches!(err, OjasError::OutOfRange { .. }));

    // Non-finite lr_scale
    for bad_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = AdamW::from_groups(
            &backend,
            vec![
                ParamGroup::new(vec![w1.clone()], AdamWConfig::nanolab(1e-2, 0.0))
                    .with_lr_scale(bad_scale),
            ],
            &budget,
        )
        .err()
        .unwrap();
        assert!(matches!(err, OjasError::NonFinite { .. }));
    }

    // Duplicate across child optimizers in MultiOptimizer
    let opt_a = AdamW::new(
        &backend,
        vec![w1.clone()],
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let opt_b = Sgd::new(&backend, vec![w1], SgdConfig::new(1e-2), &budget).unwrap();
    let err = MultiOptimizer::new(vec![Box::new(opt_a), Box::new(opt_b)])
        .err()
        .unwrap();
    assert!(matches!(err, OjasError::OutOfRange { .. }));
}

#[test]
fn adamw_param_groups_weight_decay_lr_scale_and_checkpoint_roundtrip() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);

    // Multi-group AdamW
    let mut store_mg = ParamStore::new();
    let l_mg = Linear::new("fc", 4, 3, true, 42, &budget, &mut store_mg).unwrap();
    let mut opt_mg = AdamW::from_groups(
        &backend,
        vec![
            ParamGroup::new(vec![l_mg.weight.clone()], AdamWConfig::nanolab(1e-2, 0.05))
                .with_lr_scale(1.0),
            ParamGroup::new(
                vec![l_mg.bias.as_ref().unwrap().clone()],
                AdamWConfig::nanolab(1e-2, 0.0),
            )
            .with_lr_scale(0.25),
        ],
        &budget,
    )
    .unwrap();

    // Two separate single-group reference AdamWs initialized with identical seed
    let mut store_ref = ParamStore::new();
    let l_ref = Linear::new("fc", 4, 3, true, 42, &budget, &mut store_ref).unwrap();
    let mut opt_w_ref = AdamW::new(
        &backend,
        vec![l_ref.weight.clone()],
        AdamWConfig::nanolab(1e-2, 0.05),
        &budget,
    )
    .unwrap();
    let mut opt_b_ref = AdamW::new(
        &backend,
        vec![l_ref.bias.as_ref().unwrap().clone()],
        AdamWConfig::nanolab(2.5e-3, 0.0),
        &budget,
    )
    .unwrap();

    // set_lr scales each group by lr_scale
    opt_mg.set_lr(2e-2);
    opt_w_ref.set_lr(2e-2);
    opt_b_ref.set_lr(5e-3);
    assert!((opt_mg.lr() - 2e-2).abs() < 1e-7);

    let gw = Tensor::randn_seeded(&[3, 4], 101, 0, &budget).unwrap();
    let gb = Tensor::randn_seeded(&[3], 101, 1, &budget).unwrap();

    for _ in 0..3 {
        opt_mg
            .step_with_grads(&backend, &[Some(gw.clone()), Some(gb.clone())])
            .unwrap();
        opt_w_ref
            .step_with_grads(&backend, &[Some(gw.clone())])
            .unwrap();
        opt_b_ref
            .step_with_grads(&backend, &[Some(gb.clone())])
            .unwrap();
    }

    assert_eq!(
        l_mg.weight
            .tensor()
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        l_ref
            .weight
            .tensor()
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "multi-group weight update must be bit-identical to reference AdamW"
    );
    assert_eq!(
        l_mg.bias
            .as_ref()
            .unwrap()
            .tensor()
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        l_ref
            .bias
            .as_ref()
            .unwrap()
            .tensor()
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "multi-group bias update must be bit-identical to reference AdamW"
    );

    // Save and reload multi-group AdamW state (even with groups in reversed order)
    let dir = std::env::temp_dir().join(format!("ojas_nn_mg_adamw_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let o_path = dir.join("adamw_mg.safetensors");
    let p_path = dir.join("params_mg.safetensors");
    store_mg
        .save_safetensors(&backend, &p_path, &BTreeMap::new())
        .unwrap();
    opt_mg.save_state(&backend, &o_path).unwrap();

    let mut store_reloaded = ParamStore::new();
    let l_reloaded = Linear::new("fc", 4, 3, true, 999, &budget, &mut store_reloaded).unwrap();
    store_reloaded
        .load_safetensors(&backend, &p_path, &budget)
        .unwrap();
    let mut opt_reloaded = AdamW::from_groups(
        &backend,
        vec![
            ParamGroup::new(
                vec![l_reloaded.bias.as_ref().unwrap().clone()],
                AdamWConfig::nanolab(5e-3, 0.0),
            )
            .with_lr_scale(0.25),
            ParamGroup::new(
                vec![l_reloaded.weight.clone()],
                AdamWConfig::nanolab(2e-2, 0.05),
            )
            .with_lr_scale(1.0),
        ],
        &budget,
    )
    .unwrap();
    opt_reloaded.load_state(&backend, &o_path, &budget).unwrap();
    opt_reloaded.set_lr(2e-2);
    assert_eq!(opt_reloaded.step_count(), 3);

    // Next step on both must remain bit-identical.
    opt_mg
        .step_with_grads(&backend, &[Some(gw.clone()), Some(gb.clone())])
        .unwrap();
    opt_reloaded
        .step_with_grads(&backend, &[Some(gb), Some(gw)])
        .unwrap();
    assert_eq!(
        l_mg.weight.tensor().to_f32_vec().unwrap(),
        l_reloaded.weight.tensor().to_f32_vec().unwrap()
    );
    assert_eq!(
        l_mg.bias.as_ref().unwrap().tensor().to_f32_vec().unwrap(),
        l_reloaded
            .bias
            .as_ref()
            .unwrap()
            .tensor()
            .to_f32_vec()
            .unwrap()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sgd_and_muon_param_groups_match_independent_optimizers() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);

    // 1. Sgd::from_groups with mixed momentum, weight_decay, and lr_scale
    {
        let mut s_mg = ParamStore::new();
        let l_mg = Linear::new("fc", 4, 2, true, 17, &budget, &mut s_mg).unwrap();
        let cfg0 = SgdConfig {
            lr: 1e-2,
            momentum: 0.9,
            weight_decay: 0.02,
            nesterov: true,
        };
        let cfg1 = SgdConfig {
            lr: 1e-2,
            momentum: 0.0,
            weight_decay: 0.0,
            nesterov: false,
        };
        let mut opt_mg = Sgd::from_groups(
            &backend,
            vec![
                ParamGroup::new(vec![l_mg.weight.clone()], cfg0).with_lr_scale(1.0),
                ParamGroup::new(vec![l_mg.bias.as_ref().unwrap().clone()], cfg1).with_lr_scale(0.5),
            ],
            &budget,
        )
        .unwrap();

        let mut s_ref = ParamStore::new();
        let l_ref = Linear::new("fc", 4, 2, true, 17, &budget, &mut s_ref).unwrap();
        let mut opt_w = Sgd::new(&backend, vec![l_ref.weight.clone()], cfg0, &budget).unwrap();
        let mut opt_b = Sgd::new(
            &backend,
            vec![l_ref.bias.as_ref().unwrap().clone()],
            cfg1,
            &budget,
        )
        .unwrap();

        opt_mg.set_lr(2e-2);
        opt_w.set_lr(2e-2);
        opt_b.set_lr(1e-2);

        let gw = Tensor::randn_seeded(&[2, 4], 201, 0, &budget).unwrap();
        let gb = Tensor::randn_seeded(&[2], 201, 1, &budget).unwrap();
        for _ in 0..3 {
            opt_mg
                .step_with_grads(&backend, &[Some(gw.clone()), Some(gb.clone())])
                .unwrap();
            opt_w
                .step_with_grads(&backend, &[Some(gw.clone())])
                .unwrap();
            opt_b
                .step_with_grads(&backend, &[Some(gb.clone())])
                .unwrap();
        }
        assert_eq!(
            l_mg.weight.tensor().to_f32_vec().unwrap(),
            l_ref.weight.tensor().to_f32_vec().unwrap()
        );
        assert_eq!(
            l_mg.bias.as_ref().unwrap().tensor().to_f32_vec().unwrap(),
            l_ref.bias.as_ref().unwrap().tensor().to_f32_vec().unwrap()
        );
    }

    // 2. Muon::from_groups with distinct weight_decay and lr_scale
    {
        let mut s_mg = ParamStore::new();
        let l1_mg = Linear::new("l1", 4, 4, false, 21, &budget, &mut s_mg).unwrap();
        let l2_mg = Linear::new("l2", 4, 4, false, 22, &budget, &mut s_mg).unwrap();
        let mut m0 = MuonNs5Config::nanolab_default();
        m0.weight_decay = 0.1;
        let mut m1 = MuonNs5Config::nanolab_default();
        m1.weight_decay = 0.0;
        let mut opt_mg = Muon::from_groups(
            &backend,
            vec![
                ParamGroup::new(vec![l1_mg.weight.clone()], m0).with_lr_scale(1.0),
                ParamGroup::new(vec![l2_mg.weight.clone()], m1).with_lr_scale(0.5),
            ],
            &budget,
        )
        .unwrap();

        let mut s_ref = ParamStore::new();
        let l1_ref = Linear::new("l1", 4, 4, false, 21, &budget, &mut s_ref).unwrap();
        let l2_ref = Linear::new("l2", 4, 4, false, 22, &budget, &mut s_ref).unwrap();
        let mut opt_1 = Muon::new(&backend, vec![l1_ref.weight.clone()], m0, &budget).unwrap();
        let mut opt_2 = Muon::new(&backend, vec![l2_ref.weight.clone()], m1, &budget).unwrap();

        opt_mg.set_lr(1e-2);
        opt_1.set_lr(1e-2);
        opt_2.set_lr(5e-3);

        let g1 = Tensor::randn_seeded(&[4, 4], 301, 0, &budget).unwrap();
        let g2 = Tensor::randn_seeded(&[4, 4], 301, 1, &budget).unwrap();
        for _ in 0..2 {
            opt_mg
                .step_with_grads(&backend, &[Some(g1.clone()), Some(g2.clone())])
                .unwrap();
            opt_1
                .step_with_grads(&backend, &[Some(g1.clone())])
                .unwrap();
            opt_2
                .step_with_grads(&backend, &[Some(g2.clone())])
                .unwrap();
        }
        assert_eq!(
            l1_mg.weight.tensor().to_f32_vec().unwrap(),
            l1_ref.weight.tensor().to_f32_vec().unwrap()
        );
        assert_eq!(
            l2_mg.weight.tensor().to_f32_vec().unwrap(),
            l2_ref.weight.tensor().to_f32_vec().unwrap()
        );
    }
}

#[test]
fn multi_optimizer_muon_and_adamw_in_trainer_with_clip_and_rollback() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let model = Sequential::<CpuBackend>::new()
        .push(LayerNorm::new("ln", 4, 1e-5, &budget, &mut store).unwrap())
        .push(Linear::new("fc1", 4, 4, true, 1, &budget, &mut store).unwrap())
        .push(Relu)
        .push(Linear::new("fc2", 4, 2, true, 2, &budget, &mut store).unwrap());

    let mut params_2d = Vec::new();
    let mut params_1d = Vec::new();
    for p in store.trainable() {
        if p.shape().len() == 2 {
            params_2d.push(p);
        } else {
            params_1d.push(p);
        }
    }
    assert_eq!(params_2d.len(), 2);
    assert_eq!(params_1d.len(), 4);

    let muon = Muon::from_groups(
        &backend,
        vec![
            ParamGroup::new(params_2d.clone(), MuonNs5Config::nanolab_default()).with_lr_scale(2.0),
        ],
        &budget,
    )
    .unwrap();
    let adamw = AdamW::from_groups(
        &backend,
        vec![
            ParamGroup::new(params_1d.clone(), AdamWConfig::nanolab(1e-2, 0.0)).with_lr_scale(0.5),
        ],
        &budget,
    )
    .unwrap();
    let multi = MultiOptimizer::new(vec![Box::new(muon), Box::new(adamw)]).unwrap();
    assert_eq!(multi.params().len(), 6);

    let cfg = TrainerConfig {
        grad_accum_steps: 2,
        max_grad_norm: Some(0.5),
        lr_schedule: LrSchedule::StepDecay {
            base_lr: 1e-2,
            gamma: 0.5,
            step_size: 2,
        },
    };
    let mut trainer = Trainer::new(backend.clone(), multi, cfg).unwrap();

    let b0 = (
        Tensor::randn_seeded(&[2, 4], 50, 0, &budget).unwrap(),
        Tensor::randn_seeded(&[2, 2], 50, 1, &budget).unwrap(),
    );
    let b1 = (
        Tensor::randn_seeded(&[2, 4], 51, 0, &budget).unwrap(),
        Tensor::randn_seeded(&[2, 2], 51, 1, &budget).unwrap(),
    );

    let before_2d: Vec<Vec<f32>> = params_2d
        .iter()
        .map(|p| p.tensor().to_f32_vec().unwrap())
        .collect();
    let before_1d: Vec<Vec<f32>> = params_1d
        .iter()
        .map(|p| p.tensor().to_f32_vec().unwrap())
        .collect();

    for expected_step in 1..=3 {
        let report = trainer
            .step(&[&b0, &b1], |tape, (x, y)| {
                let xv = tape.frozen_leaf(x.clone())?;
                let yv = tape.frozen_leaf(y.clone())?;
                let pred = model.forward_tape(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();
        assert_eq!(report.step, expected_step);
        assert!(report.grad_norm.unwrap() > 0.0);
    }

    // Both Muon (2D) and AdamW (1D) parameters must have updated.
    for (p, old) in params_2d.iter().zip(&before_2d) {
        assert_ne!(&p.tensor().to_f32_vec().unwrap(), old);
    }
    for (p, old) in params_1d.iter().zip(&before_1d) {
        assert_ne!(&p.tensor().to_f32_vec().unwrap(), old);
    }
    assert_eq!(trainer.optimizer().optimizers()[0].step_count(), 3);
    assert_eq!(trainer.optimizer().optimizers()[1].step_count(), 3);

    // Direct MultiOptimizer::step on a shared Tape clears once and steps both children.
    let mut tape = Tape::new(backend.clone());
    let xv = tape.frozen_leaf(b0.0.clone()).unwrap();
    let yv = tape.frozen_leaf(b0.1.clone()).unwrap();
    let pred = model.forward_tape(&mut tape, xv).unwrap();
    let loss = tape.mse_loss(pred, yv).unwrap();
    tape.backward(loss).unwrap();
    let gen_before = tape.generation();
    trainer.optimizer_mut().step(&mut tape).unwrap();
    assert_eq!(tape.generation(), gen_before + 1);
    assert_eq!(trainer.optimizer().step_count(), 4);

    // All-or-nothing non-finite rollback: poison the last AdamW grad (NaN and > GRAD_ABS_LIMIT)
    // and verify that Muon's 2D weights AND AdamW's 1D params remain bit-for-bit untouched.
    let all_params = trainer.optimizer().params().to_vec();
    let snapshot: Vec<Vec<u32>> = all_params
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

    for poison in [f32::NAN, f32::INFINITY, GRAD_ABS_LIMIT * 2.0] {
        let mut grads: Vec<Option<Tensor>> = all_params
            .iter()
            .map(|p| Some(Tensor::ones(&p.shape(), DType::F32, &budget).unwrap()))
            .collect();
        let last_shape = all_params.last().unwrap().shape();
        grads[all_params.len() - 1] =
            Some(Tensor::from_f32(&vec![poison; last_shape[0]], &last_shape, &budget).unwrap());

        let err = trainer
            .optimizer_mut()
            .step_with_grads(&backend, &grads)
            .unwrap_err();
        assert!(
            matches!(err, OjasError::NonFinite { .. }),
            "expected NonFinite for poison={poison}, got {err:?}"
        );
        assert_eq!(trainer.optimizer().step_count(), 4);
        assert_eq!(trainer.optimizer().optimizers()[0].step_count(), 4);
        assert_eq!(trainer.optimizer().optimizers()[1].step_count(), 4);

        for (p, expected_bits) in all_params.iter().zip(&snapshot) {
            let cur_bits: Vec<u32> = p
                .tensor()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                &cur_bits,
                expected_bits,
                "parameter '{}' mutated despite NonFinite rollback",
                p.name()
            );
        }
    }
}
