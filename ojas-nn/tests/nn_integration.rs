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

mod mock_gpu {
    use std::any::Any;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use ojas_core::{
        adamw_step_batch_dims, AdamWBatchEntry, AdamWConfig, AffineGrad, BackendCore, BackendFloat,
        BackendId, BackendInt, BackendModule, BatchNormOut, Budget, Conv2dParams, ConvGrad, DType,
        DeviceBuffer, MuonNs5Config, Numerics, OjasError, PerHeadGateGrad, RunningStats, Tensor,
        ValueResidualGrad,
    };
    use ojas_cpu::CpuBackend;

    #[derive(Debug)]
    struct MockBuf {
        id: BackendId,
        bytes: Vec<u8>,
    }

    impl DeviceBuffer for MockBuf {
        fn backend(&self) -> BackendId {
            self.id
        }
        fn byte_len(&self) -> usize {
            self.bytes.len()
        }
        fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            Ok(self.bytes[offset..offset + len].to_vec())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[derive(Default, Debug)]
    struct Counters {
        uploads: AtomicUsize,
        upload_bytes: AtomicUsize,
        downloads: AtomicUsize,
        clip_grad_norm_calls: AtomicUsize,
        adamw_step_batch_calls: AtomicUsize,
        adamw_step_calls: AtomicUsize,
    }

    /// Placement-enforcing non-CPU mock GPU backend (`BackendId::Wgpu`).
    /// Every op rejects host tensors with `OjasError::Placement` and tracks
    /// upload, download, `clip_grad_norm`, and `adamw_step_batch` call counts.
    #[derive(Clone)]
    pub struct MockGpuBackend {
        cpu: CpuBackend,
        id: BackendId,
        counters: Arc<Counters>,
    }

    impl MockGpuBackend {
        pub fn new(budget: Budget) -> Self {
            let cpu = CpuBackend::with_threads(budget, 2)
                .unwrap()
                .with_numerics(Numerics::Exact);
            Self {
                cpu,
                id: BackendId::Wgpu,
                counters: Arc::new(Counters::default()),
            }
        }

        pub fn uploads(&self) -> usize {
            self.counters.uploads.load(Ordering::SeqCst)
        }

        pub fn upload_bytes(&self) -> usize {
            self.counters.upload_bytes.load(Ordering::SeqCst)
        }

        pub fn downloads(&self) -> usize {
            self.counters.downloads.load(Ordering::SeqCst)
        }

        pub fn clip_grad_norm_calls(&self) -> usize {
            self.counters.clip_grad_norm_calls.load(Ordering::SeqCst)
        }

        pub fn adamw_step_batch_calls(&self) -> usize {
            self.counters.adamw_step_batch_calls.load(Ordering::SeqCst)
        }

        pub fn adamw_step_calls(&self) -> usize {
            self.counters.adamw_step_calls.load(Ordering::SeqCst)
        }

        fn dev(&self, host: Tensor) -> Result<Tensor, OjasError> {
            let bytes = host.to_ne_bytes()?;
            Tensor::from_device(
                Arc::new(MockBuf { id: self.id, bytes }),
                host.shape(),
                host.dtype(),
                self.cpu.budget(),
            )
        }

        fn host_of(&self, op: &'static str, t: &Tensor) -> Result<Tensor, OjasError> {
            let placement = OjasError::Placement {
                op,
                expected: Some(self.id),
                found: t.device(),
            };
            if t.device() != Some(self.id) {
                return Err(placement);
            }
            let buf = t
                .device_buffer()
                .and_then(|b| b.as_any().downcast_ref::<MockBuf>())
                .ok_or(placement)?;
            if !t.is_contiguous()? {
                return Err(OjasError::Shape {
                    op,
                    detail: "non-contiguous".to_string(),
                });
            }
            let start = t.byte_offset();
            let window = &buf.bytes[start..start + t.num_elements()? * 4];
            let words = window.as_chunks::<4>().0.iter().copied();
            match t.dtype() {
                DType::F32 => {
                    let data: Vec<f32> = words.map(f32::from_ne_bytes).collect();
                    Tensor::from_f32(&data, t.shape(), self.cpu.budget())
                }
                DType::U32 => {
                    let data: Vec<u32> = words.map(u32::from_ne_bytes).collect();
                    Tensor::from_u32(&data, t.shape(), self.cpu.budget())
                }
                other => Err(OjasError::Dtype {
                    op,
                    expected: DType::F32,
                    got: other,
                }),
            }
        }
    }

    impl BackendCore for MockGpuBackend {
        fn id(&self) -> BackendId {
            self.id
        }
        fn budget(&self) -> &Budget {
            self.cpu.budget()
        }
        fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.counters.uploads.fetch_add(1, Ordering::SeqCst);
            let bytes = tensor.num_elements()? * 4;
            self.counters
                .upload_bytes
                .fetch_add(bytes, Ordering::SeqCst);
            match tensor.device() {
                None => self.dev(tensor.clone()),
                Some(found) if found == self.id => Ok(tensor.clone()),
                found => Err(OjasError::Placement {
                    op: "MockGpuBackend::upload",
                    expected: Some(self.id),
                    found,
                }),
            }
        }
        fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.counters.downloads.fetch_add(1, Ordering::SeqCst);
            self.host_of("MockGpuBackend::download", tensor)
        }
    }

    impl BackendFloat for MockGpuBackend {
        fn scale_forward(&self, x: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
            let y = self
                .cpu
                .scale_forward(&self.host_of("scale_forward", x)?, scale)?;
            self.dev(y)
        }
        fn relu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.relu_forward(&self.host_of("relu_forward", x)?)?;
            self.dev(y)
        }
        fn relu_backward(&self, x: &Tensor, g: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.relu_backward(
                &self.host_of("relu_backward", x)?,
                &self.host_of("relu_backward", g)?,
            )?;
            self.dev(y)
        }
        fn gelu_erf_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
            let y = self
                .cpu
                .gelu_erf_forward(&self.host_of("gelu_erf_forward", x)?)?;
            self.dev(y)
        }
        fn gelu_erf_backward(&self, x: &Tensor, g: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.gelu_erf_backward(
                &self.host_of("gelu_erf_backward", x)?,
                &self.host_of("gelu_erf_backward", g)?,
            )?;
            self.dev(y)
        }
        fn silu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.silu_forward(&self.host_of("silu_forward", x)?)?;
            self.dev(y)
        }
        fn silu_backward(&self, x: &Tensor, g: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.silu_backward(
                &self.host_of("silu_backward", x)?,
                &self.host_of("silu_backward", g)?,
            )?;
            self.dev(y)
        }
        fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.mul_forward(
                &self.host_of("mul_forward", a)?,
                &self.host_of("mul_forward", b)?,
            )?;
            self.dev(y)
        }
        fn mul_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            g: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            let (ga, gb) = self.cpu.mul_backward(
                &self.host_of("mul_backward", a)?,
                &self.host_of("mul_backward", b)?,
                &self.host_of("mul_backward", g)?,
            )?;
            Ok((self.dev(ga)?, self.dev(gb)?))
        }
        fn residual_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.residual_add_forward(
                &self.host_of("residual_add_forward", a)?,
                &self.host_of("residual_add_forward", b)?,
            )?;
            self.dev(y)
        }
        fn residual_add_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            g: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            let (ga, gb) = self.cpu.residual_add_backward(
                &self.host_of("residual_add_backward", a)?,
                &self.host_of("residual_add_backward", b)?,
                &self.host_of("residual_add_backward", g)?,
            )?;
            Ok((self.dev(ga)?, self.dev(gb)?))
        }
        fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.broadcast_add_forward(
                &self.host_of("broadcast_add_forward", a)?,
                &self.host_of("broadcast_add_forward", b)?,
            )?;
            self.dev(y)
        }
        fn broadcast_add_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            g: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            let (ga, gb) = self.cpu.broadcast_add_backward(
                &self.host_of("broadcast_add_backward", a)?,
                &self.host_of("broadcast_add_backward", b)?,
                &self.host_of("broadcast_add_backward", g)?,
            )?;
            Ok((self.dev(ga)?, self.dev(gb)?))
        }
        fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
            self.counters
                .clip_grad_norm_calls
                .fetch_add(1, Ordering::SeqCst);
            let mut host_grads = Vec::with_capacity(grads.len());
            for g in grads.iter() {
                host_grads.push(self.host_of("clip_grad_norm", g)?);
            }
            let norm = self.cpu.clip_grad_norm(&mut host_grads, max_norm)?;
            if max_norm.is_finite() {
                for (dst, src) in grads.iter_mut().zip(host_grads) {
                    *dst = self.dev(src)?;
                }
            }
            Ok(norm)
        }
        fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
            acc.device_buffer_mut()?;
            let mut ha = self.host_of("accumulate_grad", acc)?;
            let hg = self.host_of("accumulate_grad", grad)?;
            self.cpu.accumulate_grad(&mut ha, &hg)?;
            *acc = self.dev(ha)?;
            Ok(())
        }
        fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
            grad.device_buffer_mut()?;
            let mut hg = self.host_of("scale_grad", grad)?;
            self.cpu.scale_grad(&mut hg, scale)?;
            *grad = self.dev(hg)?;
            Ok(())
        }
    }

    impl BackendInt for MockGpuBackend {}

    impl BackendModule for MockGpuBackend {
        fn embedding_forward(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.embedding_forward(
                &self.host_of("embedding_forward", table)?,
                &self.host_of("embedding_forward", ids)?,
            )?;
            self.dev(y)
        }
        fn embedding_backward(
            &self,
            table: &Tensor,
            ids: &Tensor,
            g: &Tensor,
        ) -> Result<Tensor, OjasError> {
            let y = self.cpu.embedding_backward(
                &self.host_of("embedding_backward", table)?,
                &self.host_of("embedding_backward", ids)?,
                &self.host_of("embedding_backward", g)?,
            )?;
            self.dev(y)
        }
        fn linear_forward(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.linear_forward(
                &self.host_of("linear_forward", x)?,
                &self.host_of("linear_forward", w)?,
            )?;
            self.dev(y)
        }
        fn linear_backward(
            &self,
            x: &Tensor,
            w: &Tensor,
            g: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            let (gx, gw) = self.cpu.linear_backward(
                &self.host_of("linear_backward", x)?,
                &self.host_of("linear_backward", w)?,
                &self.host_of("linear_backward", g)?,
            )?;
            Ok((self.dev(gx)?, self.dev(gw)?))
        }
        fn linear_bias_forward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: &Tensor,
        ) -> Result<Tensor, OjasError> {
            let y = self.cpu.linear_bias_forward(
                &self.host_of("linear_bias_forward", x)?,
                &self.host_of("linear_bias_forward", w)?,
                &self.host_of("linear_bias_forward", b)?,
            )?;
            self.dev(y)
        }
        fn linear_bias_backward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: &Tensor,
            g: &Tensor,
        ) -> Result<AffineGrad, OjasError> {
            let out = self.cpu.linear_bias_backward(
                &self.host_of("linear_bias_backward", x)?,
                &self.host_of("linear_bias_backward", w)?,
                &self.host_of("linear_bias_backward", b)?,
                &self.host_of("linear_bias_backward", g)?,
            )?;
            Ok(AffineGrad {
                input: self.dev(out.input)?,
                weight: self.dev(out.weight)?,
                bias: self.dev(out.bias)?,
            })
        }
        fn conv2d_forward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: Option<&Tensor>,
            p: Conv2dParams,
        ) -> Result<Tensor, OjasError> {
            let hb = b.map(|t| self.host_of("conv2d_forward", t)).transpose()?;
            let y = self.cpu.conv2d_forward(
                &self.host_of("conv2d_forward", x)?,
                &self.host_of("conv2d_forward", w)?,
                hb.as_ref(),
                p,
            )?;
            self.dev(y)
        }
        fn conv2d_backward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: Option<&Tensor>,
            g: &Tensor,
            p: Conv2dParams,
        ) -> Result<ConvGrad, OjasError> {
            let hb = b.map(|t| self.host_of("conv2d_backward", t)).transpose()?;
            let out = self.cpu.conv2d_backward(
                &self.host_of("conv2d_backward", x)?,
                &self.host_of("conv2d_backward", w)?,
                hb.as_ref(),
                &self.host_of("conv2d_backward", g)?,
                p,
            )?;
            Ok(ConvGrad {
                input: self.dev(out.input)?,
                weight: self.dev(out.weight)?,
                bias: out.bias.map(|t| self.dev(t)).transpose()?,
            })
        }
        fn layer_norm_forward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: &Tensor,
            eps: f32,
        ) -> Result<Tensor, OjasError> {
            let y = self.cpu.layer_norm_forward(
                &self.host_of("layer_norm_forward", x)?,
                &self.host_of("layer_norm_forward", w)?,
                &self.host_of("layer_norm_forward", b)?,
                eps,
            )?;
            self.dev(y)
        }
        fn layer_norm_backward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: &Tensor,
            g: &Tensor,
            eps: f32,
        ) -> Result<AffineGrad, OjasError> {
            let out = self.cpu.layer_norm_backward(
                &self.host_of("layer_norm_backward", x)?,
                &self.host_of("layer_norm_backward", w)?,
                &self.host_of("layer_norm_backward", b)?,
                &self.host_of("layer_norm_backward", g)?,
                eps,
            )?;
            Ok(AffineGrad {
                input: self.dev(out.input)?,
                weight: self.dev(out.weight)?,
                bias: self.dev(out.bias)?,
            })
        }
        fn rms_norm_forward(&self, x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
            let y = self.cpu.rms_norm_forward(
                &self.host_of("rms_norm_forward", x)?,
                &self.host_of("rms_norm_forward", w)?,
                eps,
            )?;
            self.dev(y)
        }
        fn rms_norm_backward(
            &self,
            x: &Tensor,
            w: &Tensor,
            g: &Tensor,
            eps: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            let (gx, gw) = self.cpu.rms_norm_backward(
                &self.host_of("rms_norm_backward", x)?,
                &self.host_of("rms_norm_backward", w)?,
                &self.host_of("rms_norm_backward", g)?,
                eps,
            )?;
            Ok((self.dev(gx)?, self.dev(gw)?))
        }
        fn group_norm_forward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: &Tensor,
            groups: usize,
            eps: f32,
        ) -> Result<Tensor, OjasError> {
            let y = self.cpu.group_norm_forward(
                &self.host_of("group_norm_forward", x)?,
                &self.host_of("group_norm_forward", w)?,
                &self.host_of("group_norm_forward", b)?,
                groups,
                eps,
            )?;
            self.dev(y)
        }
        fn group_norm_backward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: &Tensor,
            g: &Tensor,
            groups: usize,
            eps: f32,
        ) -> Result<AffineGrad, OjasError> {
            let out = self.cpu.group_norm_backward(
                &self.host_of("group_norm_backward", x)?,
                &self.host_of("group_norm_backward", w)?,
                &self.host_of("group_norm_backward", b)?,
                &self.host_of("group_norm_backward", g)?,
                groups,
                eps,
            )?;
            Ok(AffineGrad {
                input: self.dev(out.input)?,
                weight: self.dev(out.weight)?,
                bias: self.dev(out.bias)?,
            })
        }
        fn batch_norm_forward(
            &self,
            x: &Tensor,
            w: &Tensor,
            b: &Tensor,
            rm: &Tensor,
            rv: &Tensor,
            training: bool,
            momentum: f32,
            eps: f32,
        ) -> Result<BatchNormOut, OjasError> {
            let out = self.cpu.batch_norm_forward(
                &self.host_of("batch_norm_forward", x)?,
                &self.host_of("batch_norm_forward", w)?,
                &self.host_of("batch_norm_forward", b)?,
                &self.host_of("batch_norm_forward", rm)?,
                &self.host_of("batch_norm_forward", rv)?,
                training,
                momentum,
                eps,
            )?;
            let running = match out.running {
                Some(r) => Some(RunningStats {
                    mean: self.dev(r.mean)?,
                    var: self.dev(r.var)?,
                }),
                None => None,
            };
            Ok(BatchNormOut {
                output: self.dev(out.output)?,
                saved_mean: self.dev(out.saved_mean)?,
                saved_invstd: self.dev(out.saved_invstd)?,
                running,
            })
        }
        fn batch_norm_backward(
            &self,
            x: &Tensor,
            w: &Tensor,
            mean: &Tensor,
            inv_std: &Tensor,
            g: &Tensor,
            training: bool,
        ) -> Result<AffineGrad, OjasError> {
            let out = self.cpu.batch_norm_backward(
                &self.host_of("batch_norm_backward", x)?,
                &self.host_of("batch_norm_backward", w)?,
                &self.host_of("batch_norm_backward", mean)?,
                &self.host_of("batch_norm_backward", inv_std)?,
                &self.host_of("batch_norm_backward", g)?,
                training,
            )?;
            Ok(AffineGrad {
                input: self.dev(out.input)?,
                weight: self.dev(out.weight)?,
                bias: self.dev(out.bias)?,
            })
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
        fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.mse_loss_forward(
                &self.host_of("mse_loss_forward", pred)?,
                &self.host_of("mse_loss_forward", target)?,
            )?;
            self.dev(y)
        }
        fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
            let y = self.cpu.mse_loss_backward(
                &self.host_of("mse_loss_backward", pred)?,
                &self.host_of("mse_loss_backward", target)?,
            )?;
            self.dev(y)
        }
        fn cross_entropy_mean_forward(
            &self,
            logits: &Tensor,
            targets: &Tensor,
            ignore: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            let y = self.cpu.cross_entropy_mean_forward(
                &self.host_of("cross_entropy_mean_forward", logits)?,
                &self.host_of("cross_entropy_mean_forward", targets)?,
                ignore,
            )?;
            self.dev(y)
        }
        fn cross_entropy_mean_backward(
            &self,
            logits: &Tensor,
            targets: &Tensor,
            ignore: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            let y = self.cpu.cross_entropy_mean_backward(
                &self.host_of("cross_entropy_mean_backward", logits)?,
                &self.host_of("cross_entropy_mean_backward", targets)?,
                ignore,
            )?;
            self.dev(y)
        }
        fn adamw_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            m1: &mut Tensor,
            m2: &mut Tensor,
            step: u64,
            config: AdamWConfig,
        ) -> Result<(), OjasError> {
            self.counters
                .adamw_step_calls
                .fetch_add(1, Ordering::SeqCst);
            param.device_buffer_mut()?;
            m1.device_buffer_mut()?;
            m2.device_buffer_mut()?;
            let mut hp = self.host_of("adamw_step", param)?;
            let hg = self.host_of("adamw_step", grad)?;
            let mut hm1 = self.host_of("adamw_step", m1)?;
            let mut hm2 = self.host_of("adamw_step", m2)?;
            self.cpu
                .adamw_step(&mut hp, &hg, &mut hm1, &mut hm2, step, config)?;
            *param = self.dev(hp)?;
            *m1 = self.dev(hm1)?;
            *m2 = self.dev(hm2)?;
            Ok(())
        }
        fn adamw_step_batch(
            &self,
            entries: &mut [AdamWBatchEntry<'_>],
            step: u64,
            grad_scale: f32,
        ) -> Result<(), OjasError> {
            self.counters
                .adamw_step_batch_calls
                .fetch_add(1, Ordering::SeqCst);
            adamw_step_batch_dims(entries, grad_scale)?;
            for e in entries.iter_mut() {
                e.param.device_buffer_mut()?;
                e.moment1.device_buffer_mut()?;
                e.moment2.device_buffer_mut()?;
                let mut hp = self.host_of("adamw_step_batch", e.param)?;
                let hg = self.host_of("adamw_step_batch", e.grad)?;
                let mut hm1 = self.host_of("adamw_step_batch", e.moment1)?;
                let mut hm2 = self.host_of("adamw_step_batch", e.moment2)?;
                self.cpu.adamw_step_scaled(
                    &mut hp, &hg, &mut hm1, &mut hm2, step, e.config, grad_scale,
                )?;
                *e.param = self.dev(hp)?;
                *e.moment1 = self.dev(hm1)?;
                *e.moment2 = self.dev(hm2)?;
            }
            Ok(())
        }
        fn muon_ns5_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            momentum: &mut Tensor,
            config: MuonNs5Config,
        ) -> Result<(), OjasError> {
            param.device_buffer_mut()?;
            momentum.device_buffer_mut()?;
            let mut hp = self.host_of("muon_ns5_step", param)?;
            let hg = self.host_of("muon_ns5_step", grad)?;
            let mut hm = self.host_of("muon_ns5_step", momentum)?;
            self.cpu.muon_ns5_step(&mut hp, &hg, &mut hm, config)?;
            *param = self.dev(hp)?;
            *momentum = self.dev(hm)?;
            Ok(())
        }
    }
}

use mock_gpu::MockGpuBackend;

#[test]
fn mock_gpu_optimizer_constructors_refuse_host_params_immediately() {
    let budget = Budget::new(32 * 1024 * 1024);
    let gpu = MockGpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let _l = Linear::new("fc", 4, 4, false, 1, &budget, &mut store).unwrap();

    // Passing host parameters to AdamW::new, Sgd::new, and Muon::new must fail
    // immediately with OjasError::Placement before allocating or uploading moments.
    let err = AdamW::new(
        &gpu,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .err()
    .expect("AdamW::new must refuse host params");
    assert!(
        matches!(
            err,
            OjasError::Placement {
                op: "AdamW::new",
                expected: Some(BackendId::Wgpu),
                found: None,
            }
        ),
        "unexpected error: {err:?}"
    );

    let err = Sgd::new(&gpu, store.trainable(), SgdConfig::new(1e-2), &budget)
        .err()
        .expect("Sgd::new must refuse host params");
    assert!(
        matches!(
            err,
            OjasError::Placement {
                op: "Sgd::new",
                expected: Some(BackendId::Wgpu),
                found: None,
            }
        ),
        "unexpected error: {err:?}"
    );

    let err = Muon::new(
        &gpu,
        store.trainable(),
        MuonNs5Config::nanolab_default(),
        &budget,
    )
    .err()
    .expect("Muon::new must refuse host params");
    assert!(
        matches!(
            err,
            OjasError::Placement {
                op: "Muon::new",
                expected: Some(BackendId::Wgpu),
                found: None,
            }
        ),
        "unexpected error: {err:?}"
    );

    assert_eq!(
        gpu.uploads(),
        0,
        "refused constructors must not upload moment buffers"
    );
}

#[test]
fn mock_gpu_eval_and_tape_refuse_host_tensors_without_hidden_uploads() {
    let budget = Budget::new(32 * 1024 * 1024);
    let gpu = MockGpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let l = Linear::new("fc", 4, 2, true, 1, &budget, &mut store).unwrap();

    let x_host = Tensor::randn_seeded(&[2, 4], 10, 0, &budget).unwrap();
    let x_dev = gpu.upload(&x_host).unwrap();
    let uploads_after_input = gpu.uploads();

    // Eval with host params + device input must fail with Placement and zero uploads.
    let mut eval = Eval::new(gpu.clone());
    let err = l.forward(&mut eval, x_dev.clone()).unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::Placement {
                expected: Some(BackendId::Wgpu),
                found: None,
                ..
            }
        ),
        "expected Placement for host param in Eval, got {err:?}"
    );
    assert_eq!(gpu.uploads(), uploads_after_input);

    // Tape with host params must fail with Placement and zero uploads.
    let mut tape = Tape::new(gpu.clone());
    let x_var = tape.frozen_leaf(x_dev.clone()).unwrap();
    let err = l.forward(&mut tape, x_var).unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::Placement {
                expected: Some(BackendId::Wgpu),
                found: None,
                ..
            }
        ),
        "expected Placement for host param in Tape, got {err:?}"
    );
    assert_eq!(gpu.uploads(), uploads_after_input);

    // Move params to device, then verify host input is rejected in both Eval and Tape.
    store.to_device(&gpu).unwrap();
    store.verify_on_device(&gpu).unwrap();
    let uploads_after_params = gpu.uploads();

    let err = l.forward(&mut eval, x_host.clone()).unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::Placement {
                expected: Some(BackendId::Wgpu),
                found: None,
                ..
            }
        ),
        "expected Placement for host input in Eval, got {err:?}"
    );
    assert_eq!(gpu.uploads(), uploads_after_params);

    let err = tape.frozen_leaf(x_host).unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::Placement {
                op: "Tape::frozen_leaf",
                expected: Some(BackendId::Wgpu),
                found: None,
            }
        ),
        "expected Placement for host input in Tape::frozen_leaf, got {err:?}"
    );
    assert_eq!(gpu.uploads(), uploads_after_params);
}

#[test]
fn mock_gpu_regression_mlp_and_cnn_classifier_zero_hidden_uploads_and_zero_grad_downloads() {
    let budget = Budget::new(128 * 1024 * 1024);

    // 1. Regression MLP (mirrors examples/regression_mlp.rs)
    {
        let gpu = MockGpuBackend::new(budget.clone());
        let mut store = ParamStore::new();
        let model = Sequential::<MockGpuBackend>::new()
            .push(Linear::new("fc1", 6, 16, true, 10, &budget, &mut store).unwrap())
            .push(LayerNorm::new("ln1", 16, 1e-5, &budget, &mut store).unwrap())
            .push(Gelu)
            .push(Linear::new("fc2", 16, 8, true, 11, &budget, &mut store).unwrap())
            .push(RmsNorm::new("rms2", 8, 1e-5, &budget, &mut store).unwrap())
            .push(Silu)
            .push(Linear::new("out", 8, 2, true, 12, &budget, &mut store).unwrap());
        store.to_device(&gpu).unwrap();
        // Calling to_device a second time must be a no-op (zero extra uploads).
        let uploads_once = gpu.uploads();
        store.to_device(&gpu).unwrap();
        assert_eq!(gpu.uploads(), uploads_once);

        let x_host = Tensor::randn_seeded(&[16, 6], 123, 0, &budget).unwrap();
        let x_vals = x_host.to_f32_vec().unwrap();
        let mut y_vals = Vec::with_capacity(32);
        for row in x_vals.as_chunks::<6>().0 {
            y_vals.push(0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] * row[2]);
            y_vals.push(-0.4 * row[3] + 0.6 * row[4] - 0.1 * row[5]);
        }
        let y_host = Tensor::from_f32(&y_vals, &[16, 2], &budget).unwrap();
        let x = gpu.upload(&x_host).unwrap();
        let y = gpu.upload(&y_host).unwrap();

        let opt = AdamW::new(
            &gpu,
            store.trainable(),
            AdamWConfig::nanolab(5e-2, 1e-4),
            &budget,
        )
        .unwrap();
        let cfg = TrainerConfig {
            grad_accum_steps: 1,
            max_grad_norm: Some(5.0),
            lr_schedule: LrSchedule::Constant(5e-2),
        };
        let mut trainer = Trainer::new(gpu.clone(), opt, cfg).unwrap();

        let uploads_before = gpu.uploads();
        let upload_bytes_before = gpu.upload_bytes();
        let downloads_before = gpu.downloads();
        let batch_calls_before = gpu.adamw_step_batch_calls();

        let steps = 15;
        let (mut first_loss, mut last_loss) = (0.0f32, 0.0f32);
        for step in 0..steps {
            let report = trainer
                .step(&[(&x, &y)], |tape, (bx, by)| {
                    let xv = tape.frozen_leaf((*bx).clone())?;
                    let yv = tape.frozen_leaf((*by).clone())?;
                    let pred = model.forward_tape(tape, xv)?;
                    tape.mse_loss(pred, yv)
                })
                .unwrap();
            if step == 0 {
                first_loss = report.loss;
            }
            last_loss = report.loss;
        }

        assert!(
            last_loss < first_loss * 0.5,
            "MLP did not converge on MockGpuBackend: {first_loss} -> {last_loss}"
        );
        // Only the 4-byte scalar [1.0f32] backward seed is uploaded per step; zero parameter uploads.
        assert_eq!(
            gpu.uploads() - uploads_before,
            steps,
            "expected only 1 scalar backward-seed upload per step"
        );
        assert_eq!(
            gpu.upload_bytes() - upload_bytes_before,
            steps * 4,
            "training performed hidden parameter/tensor uploads"
        );
        assert_eq!(
            gpu.downloads() - downloads_before,
            steps,
            "expected only 1 scalar loss download per step and zero full-gradient downloads"
        );
        assert_eq!(
            gpu.adamw_step_batch_calls() - batch_calls_before,
            steps,
            "AdamW must dispatch via adamw_step_batch"
        );
        assert_eq!(gpu.adamw_step_calls(), 0);

        // Eval inference: zero uploads, zero downloads, device-resident output.
        let uploads_eval = gpu.uploads();
        let downloads_eval = gpu.downloads();
        let mut eval = Eval::new(gpu.clone());
        let preds = model.forward_eval(&mut eval, x).unwrap();
        assert_eq!(preds.shape(), &[16, 2]);
        assert_eq!(preds.device(), Some(BackendId::Wgpu));
        assert_eq!(gpu.uploads(), uploads_eval);
        assert_eq!(gpu.downloads(), downloads_eval);
    }

    // 2. CNN image classifier with BatchNorm2d buffers (mirrors examples/image_classifier.rs)
    {
        let gpu = MockGpuBackend::new(budget.clone());
        let mut store = ParamStore::new();
        let cp = Conv2dParams {
            stride: [2, 2],
            padding: [1, 1],
            dilation: [1, 1],
            groups: 1,
        };
        let model = Sequential::<MockGpuBackend>::new()
            .push(Conv2d::new("conv1", 3, 4, [3, 3], cp, true, 1, &budget, &mut store).unwrap())
            .push(BatchNorm2d::new("bn1", 4, 0.1, 1e-5, &budget, &mut store).unwrap())
            .push(Relu)
            .push(Conv2d::new("conv2", 4, 8, [3, 3], cp, true, 2, &budget, &mut store).unwrap())
            .push(GroupNorm::new("gn2", 2, 8, 1e-5, &budget, &mut store).unwrap())
            .push(Relu)
            .push(Flatten { start_dim: 1 })
            .push(Linear::new("head", 8 * 2 * 2, 12, true, 3, &budget, &mut store).unwrap());
        // Moves both trainable params and BatchNorm2d running_mean/running_var buffers.
        store.to_device(&gpu).unwrap();
        store.verify_on_device(&gpu).unwrap();

        let images = gpu
            .upload(&Tensor::randn_seeded(&[4, 3, 8, 8], 42, 0, &budget).unwrap())
            .unwrap();
        let targets = gpu
            .upload(&Tensor::from_u32(&[0, 3, 7, 11], &[4], &budget).unwrap())
            .unwrap();

        let opt = AdamW::new(
            &gpu,
            store.trainable(),
            AdamWConfig::nanolab(5e-2, 0.0),
            &budget,
        )
        .unwrap();
        let cfg = TrainerConfig {
            grad_accum_steps: 1,
            max_grad_norm: Some(5.0),
            lr_schedule: LrSchedule::Constant(5e-2),
        };
        let mut trainer = Trainer::new(gpu.clone(), opt, cfg).unwrap();

        let uploads_before = gpu.uploads();
        let upload_bytes_before = gpu.upload_bytes();
        let downloads_before = gpu.downloads();
        let steps = 8;
        let (mut first_loss, mut last_loss) = (0.0f32, 0.0f32);
        for step in 0..steps {
            let report = trainer
                .step(&[(&images, &targets)], |tape, (x, y)| {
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
            last_loss < first_loss,
            "CNN did not decrease loss on MockGpuBackend: {first_loss} -> {last_loss}"
        );
        // Only the 4-byte scalar [1.0f32] backward seed is uploaded per step; zero parameter uploads.
        assert_eq!(gpu.uploads() - uploads_before, steps);
        assert_eq!(gpu.upload_bytes() - upload_bytes_before, steps * 4);
        assert_eq!(gpu.downloads() - downloads_before, steps);

        // Eval uses BatchNorm2d running stats on device with zero uploads/downloads.
        let uploads_eval = gpu.uploads();
        let downloads_eval = gpu.downloads();
        let mut eval = Eval::new(gpu.clone());
        let logits = model.forward_eval(&mut eval, images).unwrap();
        assert_eq!(logits.shape(), &[4, 12]);
        assert_eq!(logits.device(), Some(BackendId::Wgpu));
        assert_eq!(gpu.uploads(), uploads_eval);
        assert_eq!(gpu.downloads(), downloads_eval);
    }

    // 3. ParamStore::register_on / register_buffer_on + Sgd & Muon zero-download steps
    {
        let gpu = MockGpuBackend::new(budget.clone());
        let mut store = ParamStore::new();
        let w = store
            .register_on(
                &gpu,
                "w",
                Tensor::randn_seeded(&[4, 4], 1, 0, &budget).unwrap(),
            )
            .unwrap();
        let buf = store
            .register_buffer_on(
                &gpu,
                "running",
                Tensor::zeros(&[4], DType::F32, &budget).unwrap(),
            )
            .unwrap();
        assert_eq!(w.device(), Some(BackendId::Wgpu));
        assert_eq!(buf.device(), Some(BackendId::Wgpu));
        assert!(!buf.requires_grad());

        let uploads_after_reg = gpu.uploads();
        store.to_device(&gpu).unwrap();
        assert_eq!(gpu.uploads(), uploads_after_reg);

        let mut sgd = Sgd::new(&gpu, store.trainable(), SgdConfig::new(1e-2), &budget).unwrap();
        let mut muon = Muon::new(
            &gpu,
            store.trainable(),
            MuonNs5Config::nanolab_default(),
            &budget,
        )
        .unwrap();
        let g = gpu
            .upload(&Tensor::ones(&[4, 4], DType::F32, &budget).unwrap())
            .unwrap();
        let downloads_before = gpu.downloads();
        sgd.step_with_grads(&gpu, &[Some(g.clone())]).unwrap();
        muon.step_with_grads(&gpu, &[Some(g)]).unwrap();
        assert_eq!(
            gpu.downloads(),
            downloads_before,
            "Sgd and Muon must not download gradients during step"
        );
    }
}

#[test]
fn mock_gpu_non_finite_grads_rejected_all_or_nothing_with_zero_downloads() {
    let budget = Budget::new(32 * 1024 * 1024);
    let gpu = MockGpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let _l1 = Linear::new("l1", 4, 4, true, 1, &budget, &mut store).unwrap();
    let _l2 = Linear::new("l2", 4, 2, true, 2, &budget, &mut store).unwrap();
    store.to_device(&gpu).unwrap();
    let params = store.trainable();

    let mut adamw = AdamW::new(
        &gpu,
        params.clone(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();

    let snapshot: Vec<Vec<u32>> = params
        .iter()
        .map(|p| {
            gpu.download(&p.tensor())
                .unwrap()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        })
        .collect();

    for poison in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        GRAD_ABS_LIMIT * 2.0,
    ] {
        let mut grads: Vec<Option<Tensor>> = params
            .iter()
            .map(|p| {
                Some(
                    gpu.upload(&Tensor::ones(&p.shape(), DType::F32, &budget).unwrap())
                        .unwrap(),
                )
            })
            .collect();
        let last_shape = params.last().unwrap().shape();
        grads[params.len() - 1] = Some(
            gpu.upload(
                &Tensor::from_f32(&vec![poison; last_shape[0]], &last_shape, &budget).unwrap(),
            )
            .unwrap(),
        );

        let downloads_before = gpu.downloads();
        let clip_before = gpu.clip_grad_norm_calls();
        let batch_before = gpu.adamw_step_batch_calls();

        let err = adamw.step_with_grads(&gpu, &grads).unwrap_err();
        assert!(
            matches!(err, OjasError::NonFinite { .. }),
            "expected NonFinite for poison={poison}, got {err:?}"
        );
        assert_eq!(
            gpu.downloads(),
            downloads_before,
            "must not download gradients"
        );
        assert_eq!(gpu.clip_grad_norm_calls(), clip_before + 1);
        assert_eq!(gpu.adamw_step_batch_calls(), batch_before);
        assert_eq!(adamw.step_count(), 0);

        for (p, expected_bits) in params.iter().zip(&snapshot) {
            let cur_bits: Vec<u32> = gpu
                .download(&p.tensor())
                .unwrap()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(&cur_bits, expected_bits);
        }
    }
}
