#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ojas_autograd::Tape;
use ojas_core::{
    AdamWBatchEntry, AdamWConfig, AffineGrad, BackendCore, BackendFloat, BackendId, BackendInt,
    BackendModule, Budget, Conv2dParams, DType, DeviceBuffer, MuonNs5Config, Numerics, OjasError,
    PerHeadGateGrad, Tensor, ValueResidualGrad,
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
struct MockGpuBuffer {
    id: BackendId,
    bytes: Vec<u8>,
}

impl DeviceBuffer for MockGpuBuffer {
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
struct MockGpuCounters {
    upload_calls: AtomicUsize,
    download_calls: AtomicUsize,
    clip_grad_norm_calls: AtomicUsize,
    adamw_step_batch_calls: AtomicUsize,
    sync_calls: AtomicUsize,
}

#[derive(Clone, Debug)]
struct MockGpuBackend {
    cpu: CpuBackend,
    id: BackendId,
    counters: Arc<MockGpuCounters>,
}

impl MockGpuBackend {
    fn new(budget: Budget) -> Self {
        Self {
            cpu: CpuBackend::with_threads(budget, 1)
                .unwrap()
                .with_numerics(Numerics::Exact),
            id: BackendId::Wgpu,
            counters: Arc::new(MockGpuCounters::default()),
        }
    }

    fn counters(&self) -> &MockGpuCounters {
        &self.counters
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
            .and_then(|b| b.as_any().downcast_ref::<MockGpuBuffer>())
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

    fn dev(&self, host: Tensor) -> Result<Tensor, OjasError> {
        let bytes = host.to_ne_bytes()?;
        Tensor::from_device(
            Arc::new(MockGpuBuffer { id: self.id, bytes }),
            host.shape(),
            host.dtype(),
            self.cpu.budget(),
        )
    }

    fn write_back(
        &self,
        op: &'static str,
        dst: &mut Tensor,
        host: Tensor,
    ) -> Result<(), OjasError> {
        if dst.device() != Some(self.id) {
            return Err(OjasError::Placement {
                op,
                expected: Some(self.id),
                found: dst.device(),
            });
        }
        let _ = dst.device_buffer_mut()?;
        *dst = self.dev(host)?;
        Ok(())
    }
}

impl BackendCore for MockGpuBackend {
    fn id(&self) -> BackendId {
        self.id
    }
    fn budget(&self) -> &Budget {
        self.cpu.budget()
    }
    fn sync(&self) -> Result<(), OjasError> {
        self.counters.sync_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.counters.upload_calls.fetch_add(1, Ordering::SeqCst);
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
        self.counters.download_calls.fetch_add(1, Ordering::SeqCst);
        tensor.to_host(self.cpu.budget())
    }
}

impl BackendFloat for MockGpuBackend {
    fn scale_forward(&self, x: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        let y = self
            .cpu
            .scale_forward(&self.host_of("scale_forward", x)?, scale)?;
        self.dev(y)
    }
    fn silu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        let y = self.cpu.silu_forward(&self.host_of("silu_forward", x)?)?;
        self.dev(y)
    }
    fn silu_backward(&self, x: &Tensor, grad: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "silu_backward";
        let g = self
            .cpu
            .silu_backward(&self.host_of(OP, x)?, &self.host_of(OP, grad)?)?;
        self.dev(g)
    }
    fn relu_forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        let y = self.cpu.relu_forward(&self.host_of("relu_forward", x)?)?;
        self.dev(y)
    }
    fn relu_backward(&self, x: &Tensor, grad: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "relu_backward";
        let g = self
            .cpu
            .relu_backward(&self.host_of(OP, x)?, &self.host_of(OP, grad)?)?;
        self.dev(g)
    }
    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mul_forward";
        let y = self
            .cpu
            .mul_forward(&self.host_of(OP, a)?, &self.host_of(OP, b)?)?;
        self.dev(y)
    }
    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "mul_backward";
        let (ga, gb) = self.cpu.mul_backward(
            &self.host_of(OP, a)?,
            &self.host_of(OP, b)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok((self.dev(ga)?, self.dev(gb)?))
    }
    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "residual_add_forward";
        let z = self
            .cpu
            .residual_add_forward(&self.host_of(OP, x)?, &self.host_of(OP, y)?)?;
        self.dev(z)
    }
    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "residual_add_backward";
        let (gx, gy) = self.cpu.residual_add_backward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, y)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok((self.dev(gx)?, self.dev(gy)?))
    }
    fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "broadcast_add_forward";
        let z = self
            .cpu
            .broadcast_add_forward(&self.host_of(OP, a)?, &self.host_of(OP, b)?)?;
        self.dev(z)
    }
    fn broadcast_add_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "broadcast_add_backward";
        let (ga, gb) = self.cpu.broadcast_add_backward(
            &self.host_of(OP, a)?,
            &self.host_of(OP, b)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok((self.dev(ga)?, self.dev(gb)?))
    }
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        const OP: &str = "clip_grad_norm";
        self.counters
            .clip_grad_norm_calls
            .fetch_add(1, Ordering::SeqCst);
        let mut host_grads = Vec::with_capacity(grads.len());
        for g in grads.iter() {
            host_grads.push(self.host_of(OP, g)?);
        }
        let norm = self.cpu.clip_grad_norm(&mut host_grads, max_norm)?;
        let scale = ojas_core::clip_scale(max_norm, norm)?;
        if scale < 1.0 {
            for (dst, host) in grads.iter_mut().zip(host_grads) {
                self.write_back(OP, dst, host)?;
            }
        }
        Ok(norm)
    }
    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        const OP: &str = "accumulate_grad";
        let mut acc_h = self.host_of(OP, acc)?;
        let grad_h = self.host_of(OP, grad)?;
        self.cpu.accumulate_grad(&mut acc_h, &grad_h)?;
        self.write_back(OP, acc, acc_h)
    }
    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        const OP: &str = "scale_grad";
        let mut grad_h = self.host_of(OP, grad)?;
        self.cpu.scale_grad(&mut grad_h, scale)?;
        self.write_back(OP, grad, grad_h)
    }
}

impl BackendInt for MockGpuBackend {}

impl BackendModule for MockGpuBackend {
    fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mse_loss_forward";
        let y = self
            .cpu
            .mse_loss_forward(&self.host_of(OP, pred)?, &self.host_of(OP, target)?)?;
        self.dev(y)
    }
    fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "mse_loss_backward";
        let g = self
            .cpu
            .mse_loss_backward(&self.host_of(OP, pred)?, &self.host_of(OP, target)?)?;
        self.dev(g)
    }
    fn embedding_forward(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_forward";
        let y = self
            .cpu
            .embedding_forward(&self.host_of(OP, table)?, &self.host_of(OP, ids)?)?;
        self.dev(y)
    }
    fn embedding_backward(
        &self,
        table: &Tensor,
        ids: &Tensor,
        grad: &Tensor,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "embedding_backward";
        let g = self.cpu.embedding_backward(
            &self.host_of(OP, table)?,
            &self.host_of(OP, ids)?,
            &self.host_of(OP, grad)?,
        )?;
        self.dev(g)
    }
    fn linear_forward(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_forward";
        let y = self
            .cpu
            .linear_forward(&self.host_of(OP, x)?, &self.host_of(OP, w)?)?;
        self.dev(y)
    }
    fn linear_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        grad: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "linear_backward";
        let (gx, gw) = self.cpu.linear_backward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, w)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok((self.dev(gx)?, self.dev(gw)?))
    }
    fn linear_bias_forward(&self, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "linear_bias_forward";
        let y = self.cpu.linear_bias_forward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, w)?,
            &self.host_of(OP, b)?,
        )?;
        self.dev(y)
    }
    fn linear_bias_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        grad: &Tensor,
    ) -> Result<AffineGrad, OjasError> {
        const OP: &str = "linear_bias_backward";
        let g = self.cpu.linear_bias_backward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, w)?,
            &self.host_of(OP, b)?,
            &self.host_of(OP, grad)?,
        )?;
        Ok(AffineGrad {
            input: self.dev(g.input)?,
            weight: self.dev(g.weight)?,
            bias: self.dev(g.bias)?,
        })
    }
    fn layer_norm_forward(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "layer_norm_forward";
        let y = self.cpu.layer_norm_forward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, w)?,
            &self.host_of(OP, b)?,
            eps,
        )?;
        self.dev(y)
    }
    fn rms_norm_forward(&self, x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        const OP: &str = "rms_norm_forward";
        let y = self
            .cpu
            .rms_norm_forward(&self.host_of(OP, x)?, &self.host_of(OP, w)?, eps)?;
        self.dev(y)
    }
    fn rms_norm_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        grad: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        const OP: &str = "rms_norm_backward";
        let (gx, gw) = self.cpu.rms_norm_backward(
            &self.host_of(OP, x)?,
            &self.host_of(OP, w)?,
            &self.host_of(OP, grad)?,
            eps,
        )?;
        Ok((self.dev(gx)?, self.dev(gw)?))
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
        logits: &Tensor,
        targets: &Tensor,
        ignore: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "cross_entropy_mean_forward";
        let y = self.cpu.cross_entropy_mean_forward(
            &self.host_of(OP, logits)?,
            &self.host_of(OP, targets)?,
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
        const OP: &str = "cross_entropy_mean_backward";
        let g = self.cpu.cross_entropy_mean_backward(
            &self.host_of(OP, logits)?,
            &self.host_of(OP, targets)?,
            ignore,
        )?;
        self.dev(g)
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
        const OP: &str = "adamw_step";
        let mut p_h = self.host_of(OP, param)?;
        let g_h = self.host_of(OP, grad)?;
        let mut m1_h = self.host_of(OP, moment1)?;
        let mut m2_h = self.host_of(OP, moment2)?;
        self.cpu
            .adamw_step(&mut p_h, &g_h, &mut m1_h, &mut m2_h, step, config)?;
        self.write_back(OP, param, p_h)?;
        self.write_back(OP, moment1, m1_h)?;
        self.write_back(OP, moment2, m2_h)?;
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
        ojas_core::adamw_step_batch_via_scale_grad(self, entries, step, grad_scale)
    }
    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        const OP: &str = "muon_ns5_step";
        let mut p_h = self.host_of(OP, param)?;
        let g_h = self.host_of(OP, grad)?;
        let mut m_h = self.host_of(OP, momentum)?;
        self.cpu.muon_ns5_step(&mut p_h, &g_h, &mut m_h, config)?;
        self.write_back(OP, param, p_h)?;
        self.write_back(OP, momentum, m_h)?;
        Ok(())
    }
}

#[test]
fn mock_gpu_adamw_sgd_muon_auto_place_and_zero_grad_readbacks() {
    let budget = Budget::new(64 * 1024 * 1024);
    let gpu = MockGpuBackend::new(budget.clone());
    let x = Tensor::randn_seeded(&[3, 4], 10, 0, &budget).unwrap();
    let y = Tensor::randn_seeded(&[3, 2], 10, 1, &budget).unwrap();

    // 1. AdamW without manual ParamStore::to_device
    {
        let mut store = ParamStore::new();
        let l1 = Linear::new("l1", 4, 4, true, 1, &budget, &mut store).unwrap();
        let l2 = Linear::new("l2", 4, 2, true, 2, &budget, &mut store).unwrap();
        assert!(store.all().iter().all(|p| p.tensor().device().is_none()));

        let mut opt = AdamW::new(
            &gpu,
            store.trainable(),
            AdamWConfig::nanolab(1e-2, 0.0),
            &budget,
        )
        .unwrap();
        // Auto-placed onto MockGpuBackend before allocating moments.
        assert!(store
            .trainable()
            .iter()
            .all(|p| p.with_tensor(|t| t.device() == Some(BackendId::Wgpu))));

        let mut tape = Tape::new(gpu.clone());
        let readbacks_before = budget.device_readbacks();
        let downloads_before = gpu.counters().download_calls.load(Ordering::SeqCst);
        let batch_before = gpu.counters().adamw_step_batch_calls.load(Ordering::SeqCst);
        let syncs_before = gpu.counters().sync_calls.load(Ordering::SeqCst);

        for _ in 0..2 {
            let xv = tape.frozen_leaf(x.clone()).unwrap();
            let yv = tape.frozen_leaf(y.clone()).unwrap();
            let h = l1.forward(&mut tape, xv).unwrap();
            let pred = l2.forward(&mut tape, h).unwrap();
            let loss = tape.mse_loss(pred, yv).unwrap();
            tape.backward(loss).unwrap();
            opt.step(&mut tape).unwrap();
        }

        assert_eq!(opt.step_count(), 2);
        assert_eq!(
            budget.device_readbacks(),
            readbacks_before,
            "AdamW steps must perform zero full-gradient host readbacks"
        );
        assert_eq!(
            gpu.counters().download_calls.load(Ordering::SeqCst),
            downloads_before
        );
        assert_eq!(
            gpu.counters().adamw_step_batch_calls.load(Ordering::SeqCst),
            batch_before + 2,
            "AdamW must dispatch updates through adamw_step_batch"
        );
        assert_eq!(
            gpu.counters().sync_calls.load(Ordering::SeqCst),
            syncs_before + 2,
            "AdamW must not perform redundant pre-step syncs"
        );

        // ParamStore::to_device on already-resident params must not re-upload.
        let uploads_before = gpu.counters().upload_calls.load(Ordering::SeqCst);
        store.to_device(&gpu).unwrap();
        assert_eq!(
            gpu.counters().upload_calls.load(Ordering::SeqCst),
            uploads_before,
            "ParamStore::to_device must skip already-resident tensors"
        );
    }

    // 2. Calling ParamStore::to_device before AdamW::new must not double-upload
    //    or break unique tensor ownership.
    {
        let mut store = ParamStore::new();
        let l = Linear::new("l", 4, 2, true, 5, &budget, &mut store).unwrap();
        store.to_device(&gpu).unwrap();
        let uploads_after_store = gpu.counters().upload_calls.load(Ordering::SeqCst);
        let mut opt = AdamW::new(
            &gpu,
            store.trainable(),
            AdamWConfig::nanolab(1e-2, 0.0),
            &budget,
        )
        .unwrap();
        // Only the 2*2=4 moment tensors should be uploaded, not the 2 parameters.
        assert_eq!(
            gpu.counters().upload_calls.load(Ordering::SeqCst),
            uploads_after_store + 4
        );
        let mut tape = Tape::new(gpu.clone());
        let xv = tape.frozen_leaf(x.clone()).unwrap();
        let yv = tape.frozen_leaf(y.clone()).unwrap();
        let pred = l.forward(&mut tape, xv).unwrap();
        let loss = tape.mse_loss(pred, yv).unwrap();
        tape.backward(loss).unwrap();
        opt.step(&mut tape).unwrap();
        assert_eq!(opt.step_count(), 1);
    }

    // 3. Sgd without manual ParamStore::to_device
    {
        let mut store = ParamStore::new();
        let l = Linear::new("sgd_l", 4, 2, true, 3, &budget, &mut store).unwrap();
        let cfg = SgdConfig {
            lr: 1e-2,
            momentum: 0.9,
            weight_decay: 1e-3,
            nesterov: true,
        };
        let mut opt = Sgd::new(&gpu, store.trainable(), cfg, &budget).unwrap();
        let mut tape = Tape::new(gpu.clone());
        let readbacks_before = budget.device_readbacks();
        for _ in 0..2 {
            let xv = tape.frozen_leaf(x.clone()).unwrap();
            let yv = tape.frozen_leaf(y.clone()).unwrap();
            let pred = l.forward(&mut tape, xv).unwrap();
            let loss = tape.mse_loss(pred, yv).unwrap();
            tape.backward(loss).unwrap();
            opt.step(&mut tape).unwrap();
        }
        assert_eq!(opt.step_count(), 2);
        assert_eq!(budget.device_readbacks(), readbacks_before);
    }

    // 4. Muon without manual ParamStore::to_device
    {
        let mut store = ParamStore::new();
        let l = Linear::new("muon_l", 4, 4, false, 4, &budget, &mut store).unwrap();
        let mut muon_cfg = MuonNs5Config::nanolab_default();
        muon_cfg.lr = 1e-2;
        let mut opt = Muon::new(&gpu, store.trainable(), muon_cfg, &budget).unwrap();
        let y4 = Tensor::randn_seeded(&[3, 4], 10, 2, &budget).unwrap();
        let mut tape = Tape::new(gpu.clone());
        let readbacks_before = budget.device_readbacks();
        for _ in 0..2 {
            let xv = tape.frozen_leaf(x.clone()).unwrap();
            let yv = tape.frozen_leaf(y4.clone()).unwrap();
            let pred = l.forward(&mut tape, xv).unwrap();
            let loss = tape.mse_loss(pred, yv).unwrap();
            tape.backward(loss).unwrap();
            opt.step(&mut tape).unwrap();
        }
        assert_eq!(opt.step_count(), 2);
        assert_eq!(budget.device_readbacks(), readbacks_before);
    }
}

#[test]
fn mock_gpu_eval_auto_places_host_inputs() {
    let budget = Budget::new(32 * 1024 * 1024);
    let cpu = CpuBackend::with_threads(budget.clone(), 1)
        .unwrap()
        .with_numerics(Numerics::Exact);
    let gpu = MockGpuBackend::new(budget.clone());

    let mut store_cpu = ParamStore::new();
    let seq_cpu = Sequential::<CpuBackend>::new()
        .push(Linear::new("fc1", 4, 6, true, 1, &budget, &mut store_cpu).unwrap())
        .push(Relu)
        .push(LayerNorm::new("ln", 6, 1e-5, &budget, &mut store_cpu).unwrap())
        .push(Linear::new("fc2", 6, 2, true, 2, &budget, &mut store_cpu).unwrap());

    let mut store_gpu = ParamStore::new();
    let seq_gpu = Sequential::<MockGpuBackend>::new()
        .push(Linear::new("fc1", 4, 6, true, 1, &budget, &mut store_gpu).unwrap())
        .push(Relu)
        .push(LayerNorm::new("ln", 6, 1e-5, &budget, &mut store_gpu).unwrap())
        .push(Linear::new("fc2", 6, 2, true, 2, &budget, &mut store_gpu).unwrap());

    let host_x = Tensor::randn_seeded(&[3, 4], 77, 0, &budget).unwrap();
    assert!(host_x.device().is_none());

    let mut eval_cpu = Eval::new(cpu);
    let out_cpu = seq_cpu.forward_eval(&mut eval_cpu, host_x.clone()).unwrap();

    let mut eval_gpu = Eval::new(gpu.clone());
    let out_gpu = seq_gpu.forward_eval(&mut eval_gpu, host_x.clone()).unwrap();
    assert_eq!(out_gpu.device(), Some(BackendId::Wgpu));
    assert_eq!(
        gpu.download(&out_gpu).unwrap().to_f32_vec().unwrap(),
        out_cpu.to_f32_vec().unwrap()
    );

    // Direct single-module Eval entry point with host input also succeeds.
    let mut single_store = ParamStore::new();
    let single_lin = Linear::new("single", 4, 2, true, 9, &budget, &mut single_store).unwrap();
    let direct_out = single_lin.forward(&mut eval_gpu, host_x).unwrap();
    assert_eq!(direct_out.device(), Some(BackendId::Wgpu));
}

#[test]
fn mock_gpu_trainer_skips_duplicate_finiteness_pass_and_zero_grad_downloads() {
    let budget = Budget::new(32 * 1024 * 1024);
    let gpu = MockGpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let model = Sequential::<MockGpuBackend>::new()
        .push(Linear::new("fc1", 4, 6, true, 1, &budget, &mut store).unwrap())
        .push(Relu)
        .push(Linear::new("fc2", 6, 2, true, 2, &budget, &mut store).unwrap());

    let opt = AdamW::new(
        &gpu,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(1.0),
        lr_schedule: LrSchedule::Constant(1e-2),
    };
    let mut trainer = Trainer::new(gpu.clone(), opt, cfg).unwrap();

    let x = Tensor::randn_seeded(&[2, 4], 1, 0, &budget).unwrap();
    let y = Tensor::randn_seeded(&[2, 2], 1, 1, &budget).unwrap();

    let clips_before = gpu.counters().clip_grad_norm_calls.load(Ordering::SeqCst);
    let batch_before = gpu.counters().adamw_step_batch_calls.load(Ordering::SeqCst);
    let readbacks_before = budget.device_readbacks();

    let report = trainer
        .step(&[(&x, &y)], |tape, (bx, by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let yv = tape.frozen_leaf((*by).clone())?;
            let pred = model.forward_tape(tape, xv)?;
            tape.mse_loss(pred, yv)
        })
        .unwrap();

    assert_eq!(report.step, 1);
    assert!(report.grad_norm.unwrap() > 0.0);
    assert_eq!(
        gpu.counters().clip_grad_norm_calls.load(Ordering::SeqCst),
        clips_before + 1,
        "Trainer::step with max_grad_norm <= GRAD_ABS_LIMIT must not run duplicate clip_grad_norm"
    );
    assert_eq!(
        gpu.counters().adamw_step_batch_calls.load(Ordering::SeqCst),
        batch_before + 1
    );
    // Only the 4-byte scalar loss readback should have occurred.
    assert_eq!(
        budget.device_readbacks(),
        (readbacks_before.0 + 1, readbacks_before.1 + 4)
    );
}

#[test]
fn mock_gpu_non_finite_gradient_leaves_all_params_untouched() {
    let budget = Budget::new(32 * 1024 * 1024);
    let gpu = MockGpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let _l1 = Linear::new("l1", 4, 4, true, 1, &budget, &mut store).unwrap();
    let _l2 = Linear::new("l2", 4, 2, true, 2, &budget, &mut store).unwrap();
    let params = store.trainable();

    let mut adamw = AdamW::new(
        &gpu,
        params.clone(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut sgd = Sgd::new(&gpu, params.clone(), SgdConfig::new(1e-2), &budget).unwrap();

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
                let g_host = Tensor::ones(&p.shape(), DType::F32, &budget).unwrap();
                Some(gpu.upload(&g_host).unwrap())
            })
            .collect();
        let last_shape = params.last().unwrap().shape();
        let bad_host =
            Tensor::from_f32(&vec![poison; last_shape[0]], &last_shape, &budget).unwrap();
        grads[params.len() - 1] = Some(gpu.upload(&bad_host).unwrap());

        let err = adamw.step_with_grads(&gpu, &grads).unwrap_err();
        assert!(
            matches!(err, OjasError::NonFinite { .. }),
            "expected NonFinite for poison={poison}, got {err:?}"
        );
        assert_eq!(adamw.step_count(), 0);

        if !poison.is_finite() {
            let err_sgd = sgd.step_with_grads(&gpu, &grads).unwrap_err();
            assert!(matches!(err_sgd, OjasError::NonFinite { .. }));
            assert_eq!(sgd.step_count(), 0);
        }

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
