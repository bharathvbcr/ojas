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

#[test]
fn optimizers_use_scan_f32_grads_without_download() {
    use ojas_core::GradScanSummary;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingBackend {
        inner: CpuBackend,
        downloads: AtomicUsize,
        scans: AtomicUsize,
        scan_norm_false: AtomicUsize,
    }

    impl CountingBackend {
        fn new(budget: Budget) -> Self {
            Self {
                inner: CpuBackend::new(budget),
                downloads: AtomicUsize::new(0),
                scans: AtomicUsize::new(0),
                scan_norm_false: AtomicUsize::new(0),
            }
        }
    }

    impl BackendCore for CountingBackend {
        fn id(&self) -> BackendId {
            self.inner.id()
        }
        fn budget(&self) -> &Budget {
            self.inner.budget()
        }
        fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.downloads.fetch_add(1, Ordering::Relaxed);
            self.inner.download(tensor)
        }
        fn scan_f32_grads(
            &self,
            tensors: &[&Tensor],
            norm: bool,
        ) -> Result<Vec<GradScanSummary>, OjasError> {
            self.scans.fetch_add(1, Ordering::Relaxed);
            if !norm {
                self.scan_norm_false.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.scan_f32_grads(tensors, norm)
        }
    }

    impl BackendFloat for CountingBackend {
        fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            self.inner.silu_forward(input)
        }
        fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
            self.inner.silu_backward(input, grad_output)
        }
        fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            self.inner.mul_forward(a, b)
        }
        fn mul_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.inner.mul_backward(a, b, grad_output)
        }
        fn residual_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            self.inner.residual_add_forward(a, b)
        }
        fn residual_add_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.inner.residual_add_backward(a, b, grad_output)
        }
        fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
            self.inner.scale_forward(input, scale)
        }
        fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
            self.inner.clip_grad_norm(grads, max_norm)
        }
        fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
            self.inner.accumulate_grad(acc, grad)
        }
    }

    impl ojas_core::BackendInt for CountingBackend {}

    impl BackendModule for CountingBackend {
        fn embedding_forward(
            &self,
            table: &Tensor,
            token_ids: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.inner.embedding_forward(table, token_ids)
        }
        fn embedding_backward(
            &self,
            table: &Tensor,
            token_ids: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.inner.embedding_backward(table, token_ids, grad_output)
        }
        fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
            self.inner.linear_forward(input, weight)
        }
        fn linear_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.inner.linear_backward(input, weight, grad_output)
        }
        fn rms_norm_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            eps: f32,
        ) -> Result<Tensor, OjasError> {
            self.inner.rms_norm_forward(input, weight, eps)
        }
        fn rms_norm_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            grad_output: &Tensor,
            eps: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.inner
                .rms_norm_backward(input, weight, grad_output, eps)
        }
        fn rope_half_split_forward(
            &self,
            input: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.inner.rope_half_split_forward(input, cos, sin)
        }
        fn rope_half_split_backward(
            &self,
            grad_output: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.inner.rope_half_split_backward(grad_output, cos, sin)
        }
        fn rms_qk_norm_forward(
            &self,
            q: &Tensor,
            k: &Tensor,
            q_weight: &Tensor,
            k_weight: &Tensor,
            eps: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.inner
                .rms_qk_norm_forward(q, k, q_weight, k_weight, eps)
        }
        fn rms_qk_norm_backward(
            &self,
            q: &Tensor,
            k: &Tensor,
            q_weight: &Tensor,
            k_weight: &Tensor,
            grad_q: &Tensor,
            grad_k: &Tensor,
            eps: f32,
        ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
            self.inner
                .rms_qk_norm_backward(q, k, q_weight, k_weight, grad_q, grad_k, eps)
        }
        fn causal_sdpa_forward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            window: Option<usize>,
        ) -> Result<(Tensor, Tensor), OjasError> {
            self.inner.causal_sdpa_forward(q, k, v, window)
        }
        fn causal_sdpa_backward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            output: &Tensor,
            lse: &Tensor,
            grad_output: &Tensor,
            window: Option<usize>,
        ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
            self.inner
                .causal_sdpa_backward(q, k, v, output, lse, grad_output, window)
        }
        fn per_head_sigmoid_gate_forward(
            &self,
            value: &Tensor,
            gate: &Tensor,
            proj: &Tensor,
            bias: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.inner
                .per_head_sigmoid_gate_forward(value, gate, proj, bias)
        }
        fn per_head_sigmoid_gate_backward(
            &self,
            value: &Tensor,
            gate: &Tensor,
            proj: &Tensor,
            bias: &Tensor,
            grad_output: &Tensor,
        ) -> Result<PerHeadGateGrad, OjasError> {
            self.inner
                .per_head_sigmoid_gate_backward(value, gate, proj, bias, grad_output)
        }
        fn value_residual_blend_forward(
            &self,
            v: &Tensor,
            v0: &Tensor,
            gate: &Tensor,
        ) -> Result<Tensor, OjasError> {
            self.inner.value_residual_blend_forward(v, v0, gate)
        }
        fn value_residual_blend_backward(
            &self,
            v: &Tensor,
            v0: &Tensor,
            gate: &Tensor,
            grad_output: &Tensor,
        ) -> Result<ValueResidualGrad, OjasError> {
            self.inner
                .value_residual_blend_backward(v, v0, gate, grad_output)
        }
        fn cross_entropy_mean_forward(
            &self,
            logits: &Tensor,
            targets: &Tensor,
            ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            self.inner
                .cross_entropy_mean_forward(logits, targets, ignore_index)
        }
        fn cross_entropy_mean_backward(
            &self,
            logits: &Tensor,
            targets: &Tensor,
            ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            self.inner
                .cross_entropy_mean_backward(logits, targets, ignore_index)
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
            self.inner
                .adamw_step(param, grad, moment1, moment2, step, config)
        }
        fn muon_ns5_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            momentum: &mut Tensor,
            config: MuonNs5Config,
        ) -> Result<(), OjasError> {
            self.inner.muon_ns5_step(param, grad, momentum, config)
        }
    }

    let budget = Budget::new(16 * 1024 * 1024);
    let backend = CountingBackend::new(budget.clone());

    let p_adam = ojas_nn::Parameter::new(
        "w_adam",
        Tensor::ones(&[4, 4], DType::F32, &budget).unwrap(),
    );
    let p_sgd =
        ojas_nn::Parameter::new("w_sgd", Tensor::ones(&[4, 4], DType::F32, &budget).unwrap());
    let p_muon = ojas_nn::Parameter::new(
        "w_muon",
        Tensor::ones(&[4, 4], DType::F32, &budget).unwrap(),
    );

    let mut adamw = AdamW::new(
        &backend,
        vec![p_adam],
        AdamWConfig::nanolab(1e-3, 0.01),
        &budget,
    )
    .unwrap();
    let mut sgd = Sgd::new(&backend, vec![p_sgd], SgdConfig::new(1e-2), &budget).unwrap();
    let mut muon = Muon::new(
        &backend,
        vec![p_muon],
        MuonNs5Config::nanolab_default(),
        &budget,
    )
    .unwrap();

    let g_ok = Tensor::from_f32(&[0.25; 16], &[4, 4], &budget).unwrap();
    adamw
        .step_with_grads(&backend, &[Some(g_ok.clone())])
        .unwrap();
    sgd.step_with_grads(&backend, &[Some(g_ok.clone())])
        .unwrap();
    muon.step_with_grads(&backend, &[Some(g_ok)]).unwrap();

    assert_eq!(backend.downloads.load(Ordering::Relaxed), 0);
    assert_eq!(backend.scans.load(Ordering::Relaxed), 3);
    assert_eq!(backend.scan_norm_false.load(Ordering::Relaxed), 3);

    // Non-finite and over-limit gradients are refused via scan_f32_grads with zero downloads.
    let g_huge = Tensor::from_f32(&[1.0e20; 16], &[4, 4], &budget).unwrap();
    assert!(matches!(
        adamw.step_with_grads(&backend, &[Some(g_huge)]),
        Err(OjasError::NonFinite { op: "AdamW::step" })
    ));
    let g_nan = Tensor::from_f32(&[f32::NAN; 16], &[4, 4], &budget).unwrap();
    assert!(matches!(
        sgd.step_with_grads(&backend, &[Some(g_nan.clone())]),
        Err(OjasError::NonFinite { op: "Sgd::step" })
    ));
    assert!(matches!(
        muon.step_with_grads(&backend, &[Some(g_nan)]),
        Err(OjasError::NonFinite { op: "Muon::step" })
    ));
    assert_eq!(backend.downloads.load(Ordering::Relaxed), 0);
    assert_eq!(backend.scans.load(Ordering::Relaxed), 6);
}
