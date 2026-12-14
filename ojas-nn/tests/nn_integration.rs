#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use ojas_autograd::Tape;
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendId, BackendModule, Budget, Conv2dParams, DType,
    MuonNs5Config, OjasError, PerHeadGateGrad, Tensor, ValueResidualGrad,
};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    AdamW, BatchNorm2d, Conv2d, Dropout, Embedding, Eval, Flatten, Gelu, GroupNorm, LayerNorm,
    Linear, LrSchedule, Module, Muon, Optimizer, ParamStore, Relu, RmsNorm, Sequential, Sgd,
    SgdConfig, Sigmoid, Silu, Tanh, Trainer, TrainerConfig, GRAD_ABS_LIMIT,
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

fn f32_bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn per_module_train_eval_mode_controls_dropout_and_batchnorm() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();

    // Custom module without overriding set_training must continue to compile unchanged.
    struct ScaleTwo;
    impl Module for ScaleTwo {
        fn forward<E: ojas_nn::Executor>(
            &self,
            exec: &mut E,
            input: E::Value,
        ) -> Result<E::Value, OjasError> {
            exec.add(&input, &input)
        }
    }

    let bn = BatchNorm2d::new("bn", 4, 0.2, 1e-5, &budget, &mut store).unwrap();
    let rm_param = bn.running_mean.clone();
    let rv_param = bn.running_var.clone();
    let drop_layer = Dropout::new(0.5, 42, 0).unwrap();
    assert!(bn.is_training());
    assert!(drop_layer.is_training());

    let model = Sequential::<CpuBackend>::new()
        .push(bn)
        .push(drop_layer)
        .push(ScaleTwo);

    let x = Tensor::randn_seeded(&[4, 4, 3, 3], 77, 0, &budget).unwrap();
    let rm_initial = f32_bits(&rm_param.tensor());
    let rv_initial = f32_bits(&rv_param.tensor());

    // In eval mode on Tape: dropout is identity and BatchNorm running stats do not change,
    // and output matches Eval bit-for-bit.
    model.eval();
    let mut tape = Tape::new(backend.clone());
    let xv = tape.frozen_leaf(x.clone()).unwrap();
    let y_tape_eval = model.forward_tape(&mut tape, xv).unwrap();
    let y_tape_eval_bits = f32_bits(tape.value(y_tape_eval).unwrap());
    assert_eq!(f32_bits(&rm_param.tensor()), rm_initial);
    assert_eq!(f32_bits(&rv_param.tensor()), rv_initial);

    let mut eval = Eval::new(backend.clone());
    let y_eval_bits = f32_bits(&model.forward_eval(&mut eval, x.clone()).unwrap());
    assert_eq!(y_tape_eval_bits, y_eval_bits);

    // Switch back to train mode: Eval STILL forces eval mode (bit-identical, stats untouched).
    model.train();
    let y_eval_while_train_bits = f32_bits(&model.forward_eval(&mut eval, x.clone()).unwrap());
    assert_eq!(y_eval_while_train_bits, y_eval_bits);
    assert_eq!(f32_bits(&rm_param.tensor()), rm_initial);
    assert_eq!(f32_bits(&rv_param.tensor()), rv_initial);

    // On Tape in train mode: dropout masks values and BatchNorm updates running stats.
    tape.clear();
    let xv = tape.frozen_leaf(x.clone()).unwrap();
    let y_tape_train = model.forward_tape(&mut tape, xv).unwrap();
    let y_tape_train_bits = f32_bits(tape.value(y_tape_train).unwrap());
    assert_ne!(y_tape_train_bits, y_eval_bits);
    assert_ne!(f32_bits(&rm_param.tensor()), rm_initial);
    assert_ne!(f32_bits(&rv_param.tensor()), rv_initial);

    // Fine-tuning scenario: frozen backbone in eval mode + trainable head in train mode.
    let mut ft_store = ParamStore::new();
    let bb_bn = BatchNorm2d::new("bb.bn", 2, 0.2, 1e-5, &budget, &mut ft_store).unwrap();
    let bb_rm = bb_bn.running_mean.clone();
    let bb_rv = bb_bn.running_var.clone();
    let bb_w = bb_bn.weight.clone();
    let bb_b = bb_bn.bias.clone();
    bb_w.set_requires_grad(false);
    bb_b.set_requires_grad(false);
    let backbone = Sequential::<CpuBackend>::new()
        .push(bb_bn)
        .push(Dropout::new(0.5, 99, 0).unwrap())
        .push(Flatten { start_dim: 1 });
    backbone.eval();

    let head = Linear::new("head", 2 * 2 * 2, 3, true, 12, &budget, &mut ft_store).unwrap();
    let head_w_before = f32_bits(&head.weight.tensor());
    let bb_rm_before = f32_bits(&bb_rm.tensor());
    let bb_rv_before = f32_bits(&bb_rv.tensor());
    let bb_w_before = f32_bits(&bb_w.tensor());

    let opt = AdamW::new(
        &backend,
        ft_store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(1e-2)).unwrap();
    let bx = Tensor::randn_seeded(&[4, 2, 2, 2], 5, 0, &budget).unwrap();
    let by = Tensor::from_u32(&[0, 1, 2, 0], &[4], &budget).unwrap();

    trainer
        .step(&[(&bx, &by)], |t, (ix, iy)| {
            let xv = t.frozen_leaf((*ix).clone())?;
            let feat = backbone.forward_tape(t, xv)?;
            let logits = head.forward(t, feat)?;
            t.cross_entropy(logits, (*iy).clone(), None)
        })
        .unwrap();

    assert_eq!(f32_bits(&bb_rm.tensor()), bb_rm_before);
    assert_eq!(f32_bits(&bb_rv.tensor()), bb_rv_before);
    assert_eq!(f32_bits(&bb_w.tensor()), bb_w_before);
    assert_ne!(f32_bits(&head.weight.tensor()), head_w_before);
}

#[test]
fn transactional_batchnorm_rolls_back_on_non_finite_and_commits_on_success() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);

    // Case 1 & 2: Non-finite loss (both single batch and grad_accum_steps = 2 where
    // micro-batch 1 succeeds and micro-batch 2 produces NaN loss).
    for accum in [1usize, 2usize] {
        let mut store = ParamStore::new();
        let bn = BatchNorm2d::new("bn", 2, 0.25, 1e-5, &budget, &mut store).unwrap();
        let head = Linear::new("head", 2 * 2 * 2, 2, true, 7, &budget, &mut store).unwrap();
        let rm = bn.running_mean.clone();
        let rv = bn.running_var.clone();
        let model = Sequential::<CpuBackend>::new()
            .push(bn)
            .push(Flatten { start_dim: 1 })
            .push(head);

        let opt = AdamW::new(
            &backend,
            store.trainable(),
            AdamWConfig::nanolab(1e-2, 0.0),
            &budget,
        )
        .unwrap();
        let mut cfg = TrainerConfig::new(1e-2);
        cfg.grad_accum_steps = accum;
        let mut trainer = Trainer::new(backend.clone(), opt, cfg).unwrap();

        let rm_before = f32_bits(&rm.tensor());
        let rv_before = f32_bits(&rv.tensor());

        let x1 = Tensor::randn_seeded(&[2, 2, 2, 2], 1, 0, &budget).unwrap();
        let y_good = Tensor::randn_seeded(&[2, 2], 2, 0, &budget).unwrap();
        let nan_loss_scale = Tensor::from_f32(&[f32::NAN], &[1], &budget).unwrap();

        let batches: Vec<(Tensor, bool)> = if accum == 1 {
            vec![(x1.clone(), true)]
        } else {
            vec![(x1.clone(), false), (x1.clone(), true)]
        };

        let err = trainer
            .step(&batches, |t, (bx, poison)| {
                let xv = t.frozen_leaf(bx.clone())?;
                let yv = t.frozen_leaf(y_good.clone())?;
                let pred = model.forward_tape(t, xv)?;
                let loss = t.mse_loss(pred, yv)?;
                if *poison {
                    let nan_v = t.frozen_leaf(nan_loss_scale.clone())?;
                    t.add(loss, nan_v)
                } else {
                    Ok(loss)
                }
            })
            .unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { .. }));
        assert_eq!(f32_bits(&rm.tensor()), rm_before);
        assert_eq!(f32_bits(&rv.tensor()), rv_before);

        // Recovery: a subsequent valid step must succeed (no stale Var handles).
        let good_batches: Vec<(Tensor, bool)> = (0..accum).map(|_| (x1.clone(), false)).collect();
        trainer
            .step(&good_batches, |t, (bx, _)| {
                let xv = t.frozen_leaf(bx.clone())?;
                let yv = t.frozen_leaf(y_good.clone())?;
                let pred = model.forward_tape(t, xv)?;
                t.mse_loss(pred, yv)
            })
            .unwrap();
        assert_ne!(f32_bits(&rm.tensor()), rm_before);
        assert_ne!(f32_bits(&rv.tensor()), rv_before);
    }

    // Case 3: Optimizer check_grads_finite rejects huge gradient -> BN stats rolled back.
    {
        let mut store = ParamStore::new();
        let bn = BatchNorm2d::new("bn", 2, 0.25, 1e-5, &budget, &mut store).unwrap();
        let rm = bn.running_mean.clone();
        let rv = bn.running_var.clone();
        let opt = AdamW::new(
            &backend,
            store.trainable(),
            AdamWConfig::nanolab(1e-2, 0.0),
            &budget,
        )
        .unwrap();
        let mut trainer = Trainer::new(backend.clone(), opt, TrainerConfig::new(1e-2)).unwrap();

        let rm_before = f32_bits(&rm.tensor());
        let rv_before = f32_bits(&rv.tensor());
        let x = Tensor::randn_seeded(&[2, 2, 2, 2], 3, 0, &budget).unwrap();
        let huge_target = Tensor::from_f32(&[1e22; 16], &[2, 2, 2, 2], &budget).unwrap();

        let err = trainer
            .step(&[(&x, &huge_target)], |t, (bx, by)| {
                let xv = t.frozen_leaf((*bx).clone())?;
                let yv = t.frozen_leaf((*by).clone())?;
                let h = bn.forward(t, xv)?;
                // Scale by 1e20 so loss is finite (via L1) or huge gradient exceeds GRAD_ABS_LIMIT.
                let scaled = t.scale(h, 1e20)?;
                t.l1_loss(scaled, yv)
            })
            .unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { .. }));
        assert_eq!(f32_bits(&rm.tensor()), rm_before);
        assert_eq!(f32_bits(&rv.tensor()), rv_before);
    }

    // Case 4: grad_accum_steps = 2 reads latest staged stats across micro-batches and
    // commits final stats bit-identically to two sequential BN forwards.
    {
        let mut store_tx = ParamStore::new();
        let bn_tx = BatchNorm2d::new("bn", 2, 0.25, 1e-5, &budget, &mut store_tx).unwrap();
        let rm_tx = bn_tx.running_mean.clone();
        let rv_tx = bn_tx.running_var.clone();

        let mut store_ref = ParamStore::new();
        let bn_ref = BatchNorm2d::new("bn", 2, 0.25, 1e-5, &budget, &mut store_ref).unwrap();

        let x1 = Tensor::randn_seeded(&[2, 2, 2, 2], 21, 0, &budget).unwrap();
        let x2 = Tensor::randn_seeded(&[2, 2, 2, 2], 22, 0, &budget).unwrap();
        let target = Tensor::zeros(&[2, 2, 2, 2], DType::F32, &budget).unwrap();

        // Reference: two sequential standalone Tape forwards.
        let mut ref_tape = Tape::new(backend.clone());
        let v1 = ref_tape.frozen_leaf(x1.clone()).unwrap();
        let _ = bn_ref.forward(&mut ref_tape, v1).unwrap();
        ref_tape.clear();
        let v2 = ref_tape.frozen_leaf(x2.clone()).unwrap();
        let _ = bn_ref.forward(&mut ref_tape, v2).unwrap();
        ref_tape.clear();

        let opt = AdamW::new(
            &backend,
            store_tx.trainable(),
            AdamWConfig::nanolab(1e-2, 0.0),
            &budget,
        )
        .unwrap();
        let mut cfg = TrainerConfig::new(1e-2);
        cfg.grad_accum_steps = 2;
        let mut trainer = Trainer::new(backend.clone(), opt, cfg).unwrap();

        for _ in 0..2 {
            trainer
                .step(&[&x1, &x2], |t, bx| {
                    let xv = t.frozen_leaf((*bx).clone())?;
                    let yv = t.frozen_leaf(target.clone())?;
                    let h = bn_tx.forward(t, xv)?;
                    t.mse_loss(h, yv)
                })
                .unwrap();
            // After first step, stats match two sequential forwards bit-for-bit.
            if trainer.optimizer().step_count() == 1 {
                assert_eq!(
                    f32_bits(&rm_tx.tensor()),
                    f32_bits(&bn_ref.running_mean.tensor())
                );
                assert_eq!(
                    f32_bits(&rv_tx.tensor()),
                    f32_bits(&bn_ref.running_var.tensor())
                );
            }
        }
        assert_eq!(trainer.optimizer().step_count(), 2);
    }
}

#[test]
fn executor_detach_stops_grad_on_tape_and_matches_eval() {
    use ojas_nn::Executor;

    struct StopGradBranch;
    impl Module for StopGradBranch {
        fn forward<E: Executor>(
            &self,
            exec: &mut E,
            input: E::Value,
        ) -> Result<E::Value, OjasError> {
            let d = exec.detach(&input)?;
            let two_d = exec.add(&d, &d)?;
            exec.add(&input, &two_d)
        }
    }

    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let x = Tensor::randn_seeded(&[3, 4], 33, 0, &budget).unwrap();
    let m = StopGradBranch;

    let mut tape = Tape::new(backend.clone());
    let xv = tape.leaf(x.clone()).unwrap();
    let yv = m.forward(&mut tape, xv).unwrap();
    let tape_out = f32_bits(tape.value(yv).unwrap());
    let seed = Tensor::ones(&[3, 4], DType::F32, &budget).unwrap();
    tape.backward_with_grad(yv, seed).unwrap();
    let gx = tape
        .grad(xv)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    // Forward is 3 * x, but backward only flows through the live `input` branch (grad = 1.0).
    assert!(gx.iter().all(|&g| g.to_bits() == 1.0f32.to_bits()));

    let mut eval = Eval::new(backend);
    let eval_out = f32_bits(&m.forward(&mut eval, x).unwrap());
    assert_eq!(tape_out, eval_out);
}

#[test]
fn eval_loss_and_prediction_ops_match_tape_under_exact() {
    use ojas_nn::Executor;

    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let logits = Tensor::randn_seeded(&[4, 6], 41, 0, &budget).unwrap();
    let targets = Tensor::from_u32(&[0, 1, 5, 3], &[4], &budget).unwrap();
    let pred = Tensor::randn_seeded(&[4, 6], 42, 0, &budget).unwrap();
    let target = Tensor::randn_seeded(&[4, 6], 43, 0, &budget).unwrap();

    let mut tape = Tape::new(backend.clone());
    let lv = tape.frozen_leaf(logits.clone()).unwrap();
    let pv = tape.frozen_leaf(pred.clone()).unwrap();
    let tv = tape.frozen_leaf(target.clone()).unwrap();

    let ce_t = Executor::cross_entropy(&mut tape, &lv, &targets, None).unwrap();
    let ce_ign_t = Executor::cross_entropy(&mut tape, &lv, &targets, Some(1)).unwrap();
    let mse_t = Executor::mse_loss(&mut tape, &pv, &tv).unwrap();
    let l1_t = Executor::l1_loss(&mut tape, &pv, &tv).unwrap();
    let huber_t = Executor::huber_loss(&mut tape, &pv, &tv, 0.5).unwrap();
    let sm_t = Executor::softmax(&mut tape, &lv).unwrap();
    let am_t = Executor::argmax(&tape, &lv).unwrap();

    let mut eval = Eval::new(backend);
    let ce_e = eval.cross_entropy(&logits, &targets, None).unwrap();
    let ce_ign_e = eval.cross_entropy(&logits, &targets, Some(1)).unwrap();
    let mse_e = eval.mse_loss(&pred, &target).unwrap();
    let l1_e = eval.l1_loss(&pred, &target).unwrap();
    let huber_e = eval.huber_loss(&pred, &target, 0.5).unwrap();
    let sm_e = eval.softmax(&logits).unwrap();
    let am_e = eval.argmax(&logits).unwrap();

    assert_eq!(f32_bits(tape.value(ce_t).unwrap()), f32_bits(&ce_e));
    assert_eq!(f32_bits(tape.value(ce_ign_t).unwrap()), f32_bits(&ce_ign_e));
    assert_eq!(f32_bits(tape.value(mse_t).unwrap()), f32_bits(&mse_e));
    assert_eq!(f32_bits(tape.value(l1_t).unwrap()), f32_bits(&l1_e));
    assert_eq!(f32_bits(tape.value(huber_t).unwrap()), f32_bits(&huber_e));
    assert_eq!(f32_bits(tape.value(sm_t).unwrap()), f32_bits(&sm_e));
    assert_eq!(am_t.to_u32_vec().unwrap(), am_e.to_u32_vec().unwrap());
}

#[test]
fn trainer_eval_into_backend_and_wgpu_clone_compile() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let mut store = ParamStore::new();
    let model = Sequential::<CpuBackend>::new()
        .push(Linear::new("fc1", 4, 8, true, 1, &budget, &mut store).unwrap())
        .push(Relu)
        .push(Linear::new("fc2", 8, 3, true, 2, &budget, &mut store).unwrap());
    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let trainer = Trainer::new(backend, opt, TrainerConfig::new(1e-2)).unwrap();

    let x = Tensor::randn_seeded(&[4, 4], 9, 0, &budget).unwrap();
    let targets = Tensor::from_u32(&[0, 1, 2, 1], &[4], &budget).unwrap();

    let (val_loss_ref, preds_ref) = trainer
        .eval(|eval| {
            let logits = model.forward_eval(eval, x.clone())?;
            let loss = eval.cross_entropy(&logits, &targets, None)?;
            let preds = eval.argmax(&logits)?;
            Ok((loss, preds))
        })
        .unwrap();

    let mut owned_eval = Eval::new(trainer.backend().clone());
    let logits_owned = model.forward_eval(&mut owned_eval, x).unwrap();
    let val_loss_owned = owned_eval
        .cross_entropy(&logits_owned, &targets, None)
        .unwrap();
    let preds_owned = owned_eval.argmax(&logits_owned).unwrap();

    assert_eq!(f32_bits(&val_loss_ref), f32_bits(&val_loss_owned));
    assert_eq!(
        preds_ref.to_u32_vec().unwrap(),
        preds_owned.to_u32_vec().unwrap()
    );

    let _recovered_backend: CpuBackend = trainer.into_backend();

    // Compile-time verification for WgpuBackend: Clone + trainer.eval + Eval::new(backend.clone()).
    fn assert_clone<T: Clone>() {}
    assert_clone::<ojas_wgpu::WgpuBackend>();

    #[allow(dead_code)]
    fn _wgpu_eval_typecheck(
        trainer: Trainer<ojas_wgpu::WgpuBackend, AdamW<ojas_wgpu::WgpuBackend>>,
        model: &Sequential<ojas_wgpu::WgpuBackend>,
        x: Tensor,
        targets: Tensor,
    ) -> Result<ojas_wgpu::WgpuBackend, OjasError> {
        trainer.eval(|eval| {
            let logits = model.forward_eval(eval, x.clone())?;
            let _loss = eval.cross_entropy(&logits, &targets, None)?;
            let _probs = eval.softmax(&logits)?;
            let _preds = eval.argmax(&logits)?;
            Ok(())
        })?;
        let mut owned = Eval::new(trainer.backend().clone());
        let _ = model.forward_eval(&mut owned, x)?;
        Ok(trainer.into_backend())
    }
}
