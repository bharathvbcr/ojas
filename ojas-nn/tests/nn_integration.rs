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

#[derive(Debug)]
struct MockDevBuf {
    host: Tensor,
    reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl ojas_core::DeviceBuffer for MockDevBuf {
    fn backend(&self) -> BackendId {
        BackendId::Wgpu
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
struct PlacementEnforcingBackend {
    cpu: CpuBackend,
    budget: Budget,
    reads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    downloads: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    syncs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    finite_checks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    adamw_batches: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl PlacementEnforcingBackend {
    fn new(budget: Budget) -> Self {
        let cpu = CpuBackend::with_threads(budget.clone(), 1).unwrap();
        Self {
            cpu,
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
                expected: Some(BackendId::Wgpu),
                found: t.device(),
            });
        };
        let Some(mb) = buf.as_any().downcast_ref::<MockDevBuf>() else {
            return Err(OjasError::Placement {
                op,
                expected: Some(BackendId::Wgpu),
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

    fn reset_counts(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        self.reads.store(0, Relaxed);
        self.downloads.store(0, Relaxed);
        self.syncs.store(0, Relaxed);
        self.finite_checks.store(0, Relaxed);
        self.adamw_batches.store(0, Relaxed);
    }
}

impl BackendCore for PlacementEnforcingBackend {
    fn id(&self) -> BackendId {
        BackendId::Wgpu
    }
    fn budget(&self) -> &Budget {
        &self.budget
    }
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        if tensor.device() == Some(BackendId::Wgpu) {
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

impl BackendFloat for PlacementEnforcingBackend {
    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.mul_forward(
            &self.require_dev("mul_forward", a)?,
            &self.require_dev("mul_forward", b)?,
        )?)
    }
    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        g: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let (da, db) = self.cpu.mul_backward(
            &self.require_dev("mul_backward", a)?,
            &self.require_dev("mul_backward", b)?,
            &self.require_dev("mul_backward", g)?,
        )?;
        Ok((self.wrap(da)?, self.wrap(db)?))
    }
    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.residual_add_forward(
            &self.require_dev("residual_add_forward", x)?,
            &self.require_dev("residual_add_forward", y)?,
        )?)
    }
    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        g: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let (dx, dy) = self.cpu.residual_add_backward(
            &self.require_dev("residual_add_backward", x)?,
            &self.require_dev("residual_add_backward", y)?,
            &self.require_dev("residual_add_backward", g)?,
        )?;
        Ok((self.wrap(dx)?, self.wrap(dy)?))
    }
    fn relu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(
            self.cpu
                .relu_forward(&self.require_dev("relu_forward", x)?)?,
        )
    }
    fn relu_backward(&self, x: &Tensor, g: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.relu_backward(
            &self.require_dev("relu_backward", x)?,
            &self.require_dev("relu_backward", g)?,
        )?)
    }
    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.fill(shape, dtype, value)?)
    }
    fn scale_forward(&self, x: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        self.wrap(
            self.cpu
                .scale_forward(&self.require_dev("scale_forward", x)?, scale)?,
        )
    }
    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        let mut a = self.require_dev("accumulate_grad", acc)?;
        let g = self.require_dev("accumulate_grad", grad)?;
        self.cpu.accumulate_grad(&mut a, &g)?;
        *acc = self.wrap(a)?;
        Ok(())
    }
    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        let mut g = self.require_dev("scale_grad", grad)?;
        self.cpu.scale_grad(&mut g, scale)?;
        *grad = self.wrap(g)?;
        Ok(())
    }
    fn sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.sub_forward(
            &self.require_dev("sub_forward", a)?,
            &self.require_dev("sub_forward", b)?,
        )?)
    }
    fn sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        g: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let (da, db) = self.cpu.sub_backward(
            &self.require_dev("sub_backward", a)?,
            &self.require_dev("sub_backward", b)?,
            &self.require_dev("sub_backward", g)?,
        )?;
        Ok((self.wrap(da)?, self.wrap(db)?))
    }
    fn broadcast_add_forward(&self, x: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.broadcast_add_forward(
            &self.require_dev("broadcast_add_forward", x)?,
            &self.require_dev("broadcast_add_forward", b)?,
        )?)
    }
    fn broadcast_add_backward(
        &self,
        x: &Tensor,
        b: &Tensor,
        g: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let (dx, db) = self.cpu.broadcast_add_backward(
            &self.require_dev("broadcast_add_backward", x)?,
            &self.require_dev("broadcast_add_backward", b)?,
            &self.require_dev("broadcast_add_backward", g)?,
        )?;
        Ok((self.wrap(dx)?, self.wrap(db)?))
    }
    fn silu_forward(&self, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn silu_backward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn clip_grad_norm(&self, _: &mut [Tensor], _: f32) -> Result<f32, OjasError> {
        unreachable!()
    }
}

impl ojas_core::BackendInt for PlacementEnforcingBackend {}

impl BackendModule for PlacementEnforcingBackend {
    fn linear_forward(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.linear_forward(
            &self.require_dev("linear_forward", x)?,
            &self.require_dev("linear_forward", w)?,
        )?)
    }
    fn linear_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        g: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let (dx, dw) = self.cpu.linear_backward(
            &self.require_dev("linear_backward", x)?,
            &self.require_dev("linear_backward", w)?,
            &self.require_dev("linear_backward", g)?,
        )?;
        Ok((self.wrap(dx)?, self.wrap(dw)?))
    }
    fn linear_bias_forward(&self, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.linear_bias_forward(
            &self.require_dev("linear_bias_forward", x)?,
            &self.require_dev("linear_bias_forward", w)?,
            &self.require_dev("linear_bias_forward", b)?,
        )?)
    }
    fn linear_bias_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        g: &Tensor,
    ) -> Result<ojas_core::AffineGrad, OjasError> {
        let ag = self.cpu.linear_bias_backward(
            &self.require_dev("linear_bias_backward", x)?,
            &self.require_dev("linear_bias_backward", w)?,
            &self.require_dev("linear_bias_backward", b)?,
            &self.require_dev("linear_bias_backward", g)?,
        )?;
        Ok(ojas_core::AffineGrad {
            input: self.wrap(ag.input)?,
            weight: self.wrap(ag.weight)?,
            bias: self.wrap(ag.bias)?,
        })
    }
    fn embedding_forward(&self, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
        unreachable!()
    }
    fn embedding_backward(&self, _: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor, OjasError> {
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
    fn mse_loss_forward(&self, p: &Tensor, t: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.mse_loss_forward(
            &self.require_dev("mse_loss_forward", p)?,
            &self.require_dev("mse_loss_forward", t)?,
        )?)
    }
    fn mse_loss_backward(&self, p: &Tensor, t: &Tensor) -> Result<Tensor, OjasError> {
        self.wrap(self.cpu.mse_loss_backward(
            &self.require_dev("mse_loss_backward", p)?,
            &self.require_dev("mse_loss_backward", t)?,
        )?)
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
    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        let mut p = self.require_dev("muon_ns5_step", param)?;
        let g = self.require_dev("muon_ns5_step", grad)?;
        let mut m = self.require_dev("muon_ns5_step", momentum)?;
        self.cpu.muon_ns5_step(&mut p, &g, &mut m, config)?;
        *param = self.wrap(p)?;
        *momentum = self.wrap(m)?;
        Ok(())
    }
}

#[test]
fn non_cpu_auto_placement_eval_and_zero_download_optimizers() {
    use std::sync::atomic::Ordering::Relaxed;

    let budget = Budget::new(64 * 1024 * 1024);
    let backend = PlacementEnforcingBackend::new(budget.clone());

    // 1. AdamW training WITHOUT ParamStore::to_device: zero Placement errors,
    //    zero gradient downloads, one check_grads_finite, one adamw_step_batch, zero extra syncs.
    let mut store = ParamStore::new();
    let seq = Sequential::<PlacementEnforcingBackend>::new()
        .push(Linear::new("l1", 4, 4, true, 1, &budget, &mut store).unwrap())
        .push(Relu)
        .push(Linear::new("l2", 4, 2, true, 2, &budget, &mut store).unwrap());

    // Host parameters before AdamW::new
    assert!(store
        .trainable()
        .iter()
        .all(|p| p.tensor().device().is_none()));
    let mut adamw = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    // Auto-placed onto BackendId::Wgpu
    assert!(store
        .trainable()
        .iter()
        .all(|p| p.tensor().device() == Some(BackendId::Wgpu)));

    let x_host = Tensor::randn_seeded(&[3, 4], 10, 0, &budget).unwrap();
    let y_host = Tensor::randn_seeded(&[3, 2], 10, 1, &budget).unwrap();
    let x_dev = backend.upload(&x_host).unwrap();
    let y_dev = backend.upload(&y_host).unwrap();

    let mut tape = Tape::new(backend.clone());
    let xv = tape.frozen_leaf(x_dev).unwrap();
    let yv = tape.frozen_leaf(y_dev).unwrap();
    let pred = seq.forward_tape(&mut tape, xv).unwrap();
    let loss = tape.mse_loss(pred, yv).unwrap();
    tape.backward(loss).unwrap();

    backend.reset_counts();
    adamw.step(&mut tape).unwrap();
    assert_eq!(
        backend.downloads.load(Relaxed),
        0,
        "no backend.download in AdamW::step"
    );
    assert_eq!(
        backend.reads.load(Relaxed),
        0,
        "no host grad readback in AdamW::step"
    );
    assert_eq!(
        backend.syncs.load(Relaxed),
        0,
        "no trailing backend.sync in AdamW::step"
    );
    assert_eq!(
        backend.finite_checks.load(Relaxed),
        1,
        "one device check_grads_finite"
    );
    assert_eq!(
        backend.adamw_batches.load(Relaxed),
        1,
        "one batched adamw_step_batch"
    );
    assert_eq!(adamw.step_count(), 1);

    // 2. Eval inference on host input WITHOUT manual upload: zero Placement errors.
    let mut eval = Eval::new(backend.clone());
    let out = seq.forward_eval(&mut eval, x_host.clone()).unwrap();
    assert_eq!(out.device(), Some(BackendId::Wgpu));
    assert_eq!(out.shape(), &[3, 2]);

    // 3. Sgd & Muon auto-place host params and perform zero gradient downloads.
    {
        let mut sgd_store = ParamStore::new();
        let l = Linear::new("sgd_l", 4, 2, true, 3, &budget, &mut sgd_store).unwrap();
        let mut sgd = Sgd::new(
            &backend,
            sgd_store.trainable(),
            SgdConfig::new(1e-2),
            &budget,
        )
        .unwrap();
        assert!(sgd_store
            .trainable()
            .iter()
            .all(|p| p.tensor().device() == Some(BackendId::Wgpu)));
        let mut t = Tape::new(backend.clone());
        let xv = t.frozen_leaf(backend.upload(&x_host).unwrap()).unwrap();
        let yv = t.frozen_leaf(backend.upload(&y_host).unwrap()).unwrap();
        let pred = l.forward(&mut t, xv).unwrap();
        let loss = t.mse_loss(pred, yv).unwrap();
        t.backward(loss).unwrap();
        backend.reset_counts();
        sgd.step(&mut t).unwrap();
        assert_eq!(backend.downloads.load(Relaxed), 0);
        assert_eq!(backend.reads.load(Relaxed), 0);
        assert_eq!(backend.syncs.load(Relaxed), 0);
        assert_eq!(backend.finite_checks.load(Relaxed), 1);
    }

    {
        let mut muon_store = ParamStore::new();
        let l = Linear::new("muon_l", 4, 4, false, 4, &budget, &mut muon_store).unwrap();
        let mut cfg = MuonNs5Config::nanolab_default();
        cfg.lr = 1e-2;
        let mut muon = Muon::new(&backend, muon_store.trainable(), cfg, &budget).unwrap();
        assert!(muon_store
            .trainable()
            .iter()
            .all(|p| p.tensor().device() == Some(BackendId::Wgpu)));
        let mut t = Tape::new(backend.clone());
        let xv = t.frozen_leaf(backend.upload(&x_host).unwrap()).unwrap();
        let yv = t.frozen_leaf(backend.upload(&x_host).unwrap()).unwrap();
        let pred = l.forward(&mut t, xv).unwrap();
        let loss = t.mse_loss(pred, yv).unwrap();
        t.backward(loss).unwrap();
        backend.reset_counts();
        muon.step(&mut t).unwrap();
        assert_eq!(backend.downloads.load(Relaxed), 0);
        assert_eq!(backend.reads.load(Relaxed), 0);
        assert_eq!(backend.syncs.load(Relaxed), 0);
        assert_eq!(backend.finite_checks.load(Relaxed), 1);
    }

    // 4. Non-finite / > GRAD_ABS_LIMIT rollback on non-CPU backend leaves all params untouched.
    let params = store.trainable();
    let snap: Vec<Vec<u32>> = params
        .iter()
        .map(|p| {
            backend
                .download(&p.tensor())
                .unwrap()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        })
        .collect();
    for poison in [f32::NAN, f32::INFINITY, GRAD_ABS_LIMIT * 2.0] {
        let mut grads: Vec<Option<Tensor>> = params
            .iter()
            .map(|p| {
                let g = Tensor::ones(&p.shape(), DType::F32, &budget).unwrap();
                Some(backend.upload(&g).unwrap())
            })
            .collect();
        let last_shape = params.last().unwrap().shape();
        let bad = Tensor::from_f32(&vec![poison; last_shape[0]], &last_shape, &budget).unwrap();
        grads[params.len() - 1] = Some(backend.upload(&bad).unwrap());
        let err = adamw.step_with_grads(&backend, &grads).unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { .. }));
        for (p, want) in params.iter().zip(&snap) {
            let got: Vec<u32> = backend
                .download(&p.tensor())
                .unwrap()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(&got, want);
        }
    }
}
