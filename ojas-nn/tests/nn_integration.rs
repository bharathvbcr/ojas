#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use ojas_autograd::{Grad, Tape};
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendId, BackendModule, Budget, Conv2dParams,
    ConvTranspose2dParams, DType, MuonNs5Config, OjasError, PerHeadGateGrad, Tensor,
    ValueResidualGrad,
};
use ojas_cpu::CpuBackend;
use ojas_io::{encode_f32_as, write_safetensors, StDtype, TensorOut};
use ojas_nn::{
    AdamW, AttentionOps, BatchNorm2d, Conv2d, Dropout, Embedding, Eval, Flatten, Gelu, GroupNorm,
    LayerNorm, Linear, LrSchedule, Module, Muon, Optimizer, ParamStore, Relu, RmsNorm, Sequential,
    Sgd, SgdConfig, Sigmoid, Silu, Tanh, TensorOps, Trainer, TrainerConfig, VisionOps,
    GRAD_ABS_LIMIT,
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

fn bits_of(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_attention_ops_helper<E: AttentionOps>(
    ex: &mut E,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    bias: &Tensor,
    key_lens: &Tensor,
) -> Result<[E::Value; 4], OjasError> {
    let qv = ex.constant(q.clone())?;
    let kv = ex.constant(k.clone())?;
    let vv = ex.constant(v.clone())?;
    let bv = ex.constant(bias.clone())?;

    let q_rot = ex.rope(&qv, cos, sin)?;
    let k_rot = ex.rope(&kv, cos, sin)?;
    let sdpa_out = ex.causal_sdpa(&q_rot, &k_rot, &vv, Some(2))?;
    let attn_out = ex.attention(&q_rot, &k_rot, &vv, Some(&bv), Some(key_lens), false, None)?;
    let sm_out = ex.softmax(&sdpa_out)?;
    Ok([q_rot, sdpa_out, attn_out, sm_out])
}

fn run_vision_ops_helper<E: VisionOps>(
    ex: &mut E,
    x: &Tensor,
    deconv_w: &Tensor,
    deconv_b: &Tensor,
) -> Result<[E::Value; 4], OjasError> {
    let xv = ex.constant(x.clone())?;
    let wv = ex.constant(deconv_w.clone())?;
    let bv = ex.constant(deconv_b.clone())?;

    let params = ConvTranspose2dParams {
        stride: [2, 2],
        padding: [0, 0],
        output_padding: [0, 0],
    };
    let deconv = ex.conv_transpose2d(&xv, &wv, Some(&bv), params)?;
    let maxp = ex.max_pool2d(&deconv, [2, 2], [2, 2])?;
    let avgp = ex.avg_pool2d(&deconv, [2, 2], [2, 2])?;
    let interp = ex.interpolate_bilinear(&maxp, [5, 5], false)?;
    Ok([deconv, maxp, avgp, interp])
}

fn run_tensor_ops_helper<E: TensorOps>(
    ex: &mut E,
    a: &Tensor,
    b: &Tensor,
    bias_row: &Tensor,
    scale_row: &Tensor,
) -> Result<[E::Value; 8], OjasError> {
    let av = ex.constant(a.clone())?;
    let bv = ex.constant(b.clone())?;
    let bias_v = ex.constant(bias_row.clone())?;
    let scale_v = ex.constant(scale_row.clone())?;

    let cat = ex.concat(&[&av, &bv], 1)?;
    let sl = ex.slice(&cat, 1, 1, 3)?;
    let rsum = ex.reduce_sum(&sl, 2)?;
    let rmean = ex.reduce_mean(&sl, 2)?;
    let badd = ex.broadcast_add(&sl, &bias_v)?;
    let bmul = ex.broadcast_mul(&badd, &scale_v)?;
    let sc = ex.scale(&bmul, 0.25)?;
    let perm = ex.permute(&sc, &[0, 2, 1])?;
    Ok([cat, sl, rsum, rmean, badd, bmul, sc, perm])
}

#[test]
fn extension_traits_all_16_ops_tape_vs_eval_bit_equal() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);

    // 1. AttentionOps (4 ops: rope, causal_sdpa, attention, softmax)
    {
        // q, k, v: [B=1, H=2, T=4, D=4]
        let q = Tensor::randn_seeded(&[1, 2, 4, 4], 101, 0, &budget).unwrap();
        let k = Tensor::randn_seeded(&[1, 2, 4, 4], 101, 1, &budget).unwrap();
        let v = Tensor::randn_seeded(&[1, 2, 4, 4], 101, 2, &budget).unwrap();
        // cos, sin: [B=1, H=2, T=4, D=4] matching q/k
        let cos = Tensor::randn_seeded(&[1, 2, 4, 4], 101, 3, &budget).unwrap();
        let sin = Tensor::randn_seeded(&[1, 2, 4, 4], 101, 4, &budget).unwrap();
        let bias = Tensor::randn_seeded(&[1, 2, 4, 4], 101, 5, &budget).unwrap();
        let key_lens = Tensor::from_u32(&[3], &[1], &budget).unwrap();

        let mut tape = Tape::new(backend.clone());
        let [tq, tsdpa, tattn, tsm] =
            run_attention_ops_helper(&mut tape, &q, &k, &v, &cos, &sin, &bias, &key_lens).unwrap();
        let mut eval = Eval::new(backend.clone());
        let [eq, esdpa, eattn, esm] =
            run_attention_ops_helper(&mut eval, &q, &k, &v, &cos, &sin, &bias, &key_lens).unwrap();

        for (name, tv, et) in [
            ("rope", tq, eq),
            ("causal_sdpa", tsdpa, esdpa),
            ("attention", tattn, eattn),
            ("softmax", tsm, esm),
        ] {
            assert_eq!(
                bits_of(tape.value(tv).unwrap()),
                bits_of(&et),
                "{name} Tape vs Eval mismatch"
            );
        }

        // Verify backward flows through AttentionOps on Tape.
        let mut tape = Tape::new(backend.clone());
        let q_leaf = tape.leaf(q.clone()).unwrap();
        let k_leaf = tape.leaf(k.clone()).unwrap();
        let v_leaf = tape.leaf(v.clone()).unwrap();
        let qr = AttentionOps::rope(&mut tape, &q_leaf, &cos, &sin).unwrap();
        let out = AttentionOps::causal_sdpa(&mut tape, &qr, &k_leaf, &v_leaf, None).unwrap();
        let sm = AttentionOps::softmax(&mut tape, &out).unwrap();
        let target = tape
            .frozen_leaf(Tensor::zeros(&[1, 2, 4, 4], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(sm, target).unwrap();
        tape.backward(loss).unwrap();
        assert!(matches!(tape.grad(q_leaf).unwrap(), Grad::Present(_)));
    }

    // 2. VisionOps (4 ops: conv_transpose2d, max_pool2d, avg_pool2d, interpolate_bilinear)
    {
        let x = Tensor::randn_seeded(&[1, 2, 3, 3], 202, 0, &budget).unwrap();
        let w = Tensor::randn_seeded(&[2, 3, 2, 2], 202, 1, &budget).unwrap();
        let b = Tensor::randn_seeded(&[3], 202, 2, &budget).unwrap();

        let mut tape = Tape::new(backend.clone());
        let [tdeconv, tmax, tavg, tinterp] = run_vision_ops_helper(&mut tape, &x, &w, &b).unwrap();
        let mut eval = Eval::new(backend.clone());
        let [edeconv, emax, eavg, einterp] = run_vision_ops_helper(&mut eval, &x, &w, &b).unwrap();

        for (name, tv, et) in [
            ("conv_transpose2d", tdeconv, edeconv),
            ("max_pool2d", tmax, emax),
            ("avg_pool2d", tavg, eavg),
            ("interpolate_bilinear", tinterp, einterp),
        ] {
            assert_eq!(
                bits_of(tape.value(tv).unwrap()),
                bits_of(&et),
                "{name} Tape vs Eval mismatch"
            );
        }

        // Verify backward flows through VisionOps on Tape.
        let mut tape = Tape::new(backend.clone());
        let x_leaf = tape.leaf(x.clone()).unwrap();
        let w_leaf = tape.leaf(w.clone()).unwrap();
        let params = ConvTranspose2dParams {
            stride: [2, 2],
            padding: [0, 0],
            output_padding: [0, 0],
        };
        let d = VisionOps::conv_transpose2d(&mut tape, &x_leaf, &w_leaf, None, params).unwrap();
        let p = VisionOps::avg_pool2d(&mut tape, &d, [2, 2], [2, 2]).unwrap();
        let u = VisionOps::interpolate_bilinear(&mut tape, &p, [4, 4], true).unwrap();
        let target = tape
            .frozen_leaf(Tensor::zeros(&[1, 3, 4, 4], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(u, target).unwrap();
        tape.backward(loss).unwrap();
        assert!(matches!(tape.grad(w_leaf).unwrap(), Grad::Present(_)));
    }

    // 3. TensorOps (8 ops: concat, slice, reduce_sum, reduce_mean, broadcast_add, broadcast_mul, scale, permute)
    {
        let a = Tensor::randn_seeded(&[2, 2, 4], 303, 0, &budget).unwrap();
        let b = Tensor::randn_seeded(&[2, 3, 4], 303, 1, &budget).unwrap();
        let bias_row = Tensor::randn_seeded(&[1, 1, 4], 303, 2, &budget).unwrap();
        let scale_row = Tensor::randn_seeded(&[1, 3, 1], 303, 3, &budget).unwrap();

        let mut tape = Tape::new(backend.clone());
        let [tcat, tsl, trsum, trmean, tbadd, tbmul, tsc, tperm] =
            run_tensor_ops_helper(&mut tape, &a, &b, &bias_row, &scale_row).unwrap();
        let mut eval = Eval::new(backend.clone());
        let [ecat, esl, ersum, ermean, ebadd, ebmul, esc, eperm] =
            run_tensor_ops_helper(&mut eval, &a, &b, &bias_row, &scale_row).unwrap();

        for (name, tv, et) in [
            ("concat", tcat, ecat),
            ("slice", tsl, esl),
            ("reduce_sum", trsum, ersum),
            ("reduce_mean", trmean, ermean),
            ("broadcast_add", tbadd, ebadd),
            ("broadcast_mul", tbmul, ebmul),
            ("scale", tsc, esc),
            ("permute", tperm, eperm),
        ] {
            assert_eq!(
                bits_of(tape.value(tv).unwrap()),
                bits_of(&et),
                "{name} Tape vs Eval mismatch"
            );
        }

        // Verify backward flows through TensorOps on Tape.
        let mut tape = Tape::new(backend.clone());
        let a_leaf = tape.leaf(a.clone()).unwrap();
        let b_leaf = tape.leaf(b.clone()).unwrap();
        let cat = TensorOps::concat(&mut tape, &[&a_leaf, &b_leaf], 1).unwrap();
        let sl = TensorOps::slice(&mut tape, &cat, 1, 0, 3).unwrap();
        let sc = TensorOps::scale(&mut tape, &sl, 0.5).unwrap();
        let pm = TensorOps::permute(&mut tape, &sc, &[0, 2, 1]).unwrap();
        let rm = TensorOps::reduce_mean(&mut tape, &pm, 2).unwrap();
        let target = tape
            .frozen_leaf(Tensor::zeros(&[2, 4], DType::F32, &budget).unwrap())
            .unwrap();
        let loss = tape.mse_loss(rm, target).unwrap();
        tape.backward(loss).unwrap();
        assert!(matches!(tape.grad(a_leaf).unwrap(), Grad::Present(_)));
        assert!(matches!(tape.grad(b_leaf).unwrap(), Grad::Present(_)));
    }
}

fn verify_trainer_checkpoint_dir_roundtrip<O, F>(label: &str, make_opt: F)
where
    O: Optimizer<CpuBackend>,
    F: Fn(&CpuBackend, Vec<ojas_nn::Parameter>, &Budget) -> O,
{
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store_a = ParamStore::new();
    let model_a = Linear::new("fc", 4, 4, false, 7, &budget, &mut store_a).unwrap();
    let opt_a = make_opt(&backend, store_a.trainable(), &budget);
    let cfg = TrainerConfig::new(1e-2);
    let mut trainer_a = Trainer::new(backend.clone(), opt_a, cfg).unwrap();

    let batch1 = (
        Tensor::randn_seeded(&[2, 4], 41, 0, &budget).unwrap(),
        Tensor::randn_seeded(&[2, 4], 41, 1, &budget).unwrap(),
    );
    let batch2 = (
        Tensor::randn_seeded(&[2, 4], 42, 0, &budget).unwrap(),
        Tensor::randn_seeded(&[2, 4], 42, 1, &budget).unwrap(),
    );
    let batch3 = (
        Tensor::randn_seeded(&[2, 4], 43, 0, &budget).unwrap(),
        Tensor::randn_seeded(&[2, 4], 43, 1, &budget).unwrap(),
    );

    for batch in [&batch1, &batch2] {
        trainer_a
            .step(&[batch], |tape, (x, y)| {
                let xv = tape.frozen_leaf(x.clone())?;
                let yv = tape.frozen_leaf(y.clone())?;
                let pred = model_a.forward(tape, xv)?;
                tape.mse_loss(pred, yv)
            })
            .unwrap();
    }
    assert_eq!(trainer_a.optimizer().step_count(), 2);
    let step2_bits = bits_of(&model_a.weight.tensor());

    let dir =
        std::env::temp_dir().join(format!("ojas_nn_ckpt_dir_{}_{}", label, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    trainer_a.save_checkpoint_dir(&store_a, &dir).unwrap();
    assert!(dir.join("model.safetensors").exists());
    assert!(dir.join("optim.safetensors").exists());

    // Continue trainer_a for step 3 as ground truth.
    let rep_a3 = trainer_a
        .step(&[&batch3], |tape, (x, y)| {
            let xv = tape.frozen_leaf(x.clone())?;
            let yv = tape.frozen_leaf(y.clone())?;
            let pred = model_a.forward(tape, xv)?;
            tape.mse_loss(pred, yv)
        })
        .unwrap();
    let step3_bits_a = bits_of(&model_a.weight.tensor());

    // Restore into a fresh model + optimizer initialized with a different seed.
    let mut store_b = ParamStore::new();
    let model_b = Linear::new("fc", 4, 4, false, 999, &budget, &mut store_b).unwrap();
    let opt_b = make_opt(&backend, store_b.trainable(), &budget);
    let mut trainer_b = Trainer::new(backend.clone(), opt_b, cfg).unwrap();

    let restored_step = trainer_b
        .load_checkpoint_dir(&store_b, &dir, &budget)
        .unwrap();
    assert_eq!(restored_step, 2, "{label}: restored step mismatch");
    assert_eq!(trainer_b.optimizer().step_count(), 2);
    assert_eq!(
        bits_of(&model_b.weight.tensor()),
        step2_bits,
        "{label}: restored weights mismatch"
    );

    // Step 3 on resumed trainer must match uninterrupted trainer bit-for-bit
    // (proving optimizer moments/velocities were restored accurately).
    let rep_b3 = trainer_b
        .step(&[&batch3], |tape, (x, y)| {
            let xv = tape.frozen_leaf(x.clone())?;
            let yv = tape.frozen_leaf(y.clone())?;
            let pred = model_b.forward(tape, xv)?;
            tape.mse_loss(pred, yv)
        })
        .unwrap();
    assert_eq!(rep_a3.step, rep_b3.step);
    assert_eq!(rep_a3.loss.to_bits(), rep_b3.loss.to_bits());
    assert_eq!(
        bits_of(&model_b.weight.tensor()),
        step3_bits_a,
        "{label}: post-resume step 3 weights diverged from uninterrupted run"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn trainer_checkpoint_dir_roundtrip_for_adamw_sgd_and_muon() {
    verify_trainer_checkpoint_dir_roundtrip("adamw", |be, params, budget| {
        AdamW::new(be, params, AdamWConfig::nanolab(1e-2, 1e-2), budget).unwrap()
    });
    verify_trainer_checkpoint_dir_roundtrip("sgd_momentum", |be, params, budget| {
        Sgd::new(
            be,
            params,
            SgdConfig {
                lr: 1e-2,
                momentum: 0.9,
                weight_decay: 1e-3,
                nesterov: true,
            },
            budget,
        )
        .unwrap()
    });
    verify_trainer_checkpoint_dir_roundtrip("sgd_plain", |be, params, budget| {
        Sgd::new(be, params, SgdConfig::new(1e-2), budget).unwrap()
    });
    verify_trainer_checkpoint_dir_roundtrip("muon", |be, params, budget| {
        let mut cfg = MuonNs5Config::nanolab_default();
        cfg.lr = 1e-2;
        Muon::new(be, params, cfg, budget).unwrap()
    });
}

#[test]
fn trainer_load_checkpoint_dir_step_mismatch_leaves_state_untouched() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let mut store_src = ParamStore::new();
    let model_src = Linear::new("fc", 4, 4, true, 11, &budget, &mut store_src).unwrap();
    let opt_src = AdamW::new(
        &backend,
        store_src.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer_src = Trainer::new(backend.clone(), opt_src, TrainerConfig::new(1e-2)).unwrap();

    let batch = (
        Tensor::randn_seeded(&[2, 4], 55, 0, &budget).unwrap(),
        Tensor::randn_seeded(&[2, 4], 55, 1, &budget).unwrap(),
    );

    let dir = std::env::temp_dir().join(format!("ojas_nn_step_mismatch_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Step 1: save optim.safetensors at step 1.
    trainer_src
        .step(&[&batch], |tape, (x, y)| {
            let xv = tape.frozen_leaf(x.clone())?;
            let yv = tape.frozen_leaf(y.clone())?;
            let pred = model_src.forward(tape, xv)?;
            tape.mse_loss(pred, yv)
        })
        .unwrap();
    trainer_src
        .optimizer()
        .save_state(&backend, &dir.join("optim.safetensors"))
        .unwrap();

    // Step 2: save model.safetensors at step 2 -> mismatch (model=2, optim=1).
    trainer_src
        .step(&[&batch], |tape, (x, y)| {
            let xv = tape.frozen_leaf(x.clone())?;
            let yv = tape.frozen_leaf(y.clone())?;
            let pred = model_src.forward(tape, xv)?;
            tape.mse_loss(pred, yv)
        })
        .unwrap();
    trainer_src
        .save_checkpoint(&store_src, &dir.join("model.safetensors"))
        .unwrap();

    // Target trainer at step 0 with distinct weights.
    let mut store_dst = ParamStore::new();
    let _model_dst = Linear::new("fc", 4, 4, true, 777, &budget, &mut store_dst).unwrap();
    let snapshot: Vec<Vec<u32>> = store_dst
        .all()
        .iter()
        .map(|p| bits_of(&p.tensor()))
        .collect();
    let opt_dst = AdamW::new(
        &backend,
        store_dst.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer_dst = Trainer::new(backend.clone(), opt_dst, TrainerConfig::new(1e-2)).unwrap();

    let err = trainer_dst
        .load_checkpoint_dir(&store_dst, &dir, &budget)
        .unwrap_err();
    assert!(
        matches!(err, OjasError::OutOfRange { .. }),
        "expected OutOfRange on step mismatch, got {err:?}"
    );
    assert_eq!(trainer_dst.optimizer().step_count(), 0);
    for (p, expected) in store_dst.all().iter().zip(&snapshot) {
        assert_eq!(&bits_of(&p.tensor()), expected);
    }

    // Also verify mismatched optimizer type at matching step leaves store untouched.
    let sgd_same_step = Sgd::new(
        &backend,
        store_src.trainable(),
        SgdConfig::new(1e-2),
        &budget,
    )
    .unwrap();
    // Save model at step 0 and sgd optim at step 0, then try loading into AdamW trainer.
    let dir2 = std::env::temp_dir().join(format!("ojas_nn_opt_mismatch_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir2);
    std::fs::create_dir_all(&dir2).unwrap();
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "ojas-nn".to_string());
    meta.insert("step".to_string(), "0".to_string());
    store_src
        .save_safetensors(&backend, &dir2.join("model.safetensors"), &meta)
        .unwrap();
    sgd_same_step
        .save_state(&backend, &dir2.join("optim.safetensors"))
        .unwrap();

    let err2 = trainer_dst
        .load_checkpoint_dir(&store_dst, &dir2, &budget)
        .unwrap_err();
    assert!(
        matches!(err2, OjasError::OutOfRange { .. }),
        "expected OutOfRange on optimizer mismatch, got {err2:?}"
    );
    for (p, expected) in store_dst.all().iter().zip(&snapshot) {
        assert_eq!(&bits_of(&p.tensor()), expected);
    }

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn param_store_loads_bf16_f16_and_partial_keys() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let dir = std::env::temp_dir().join(format!("ojas_nn_widened_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let w_vals = vec![0.5f32, -1.25, 2.0, 0.25, -0.5, 1.5];
    let b_vals = vec![0.125f32, -0.75];

    // 1. Strict load of BF16 and F16 files.
    for (tag, dtype) in [("bf16", StDtype::BF16), ("f16", StDtype::F16)] {
        let path = dir.join(format!("weights_{tag}.safetensors"));
        let w_bytes = encode_f32_as(dtype, &w_vals).unwrap();
        let b_bytes = encode_f32_as(dtype, &b_vals).unwrap();
        let entries = [
            TensorOut {
                name: "backbone.weight",
                dtype,
                shape: &[2, 3],
                data: &w_bytes,
            },
            TensorOut {
                name: "backbone.bias",
                dtype,
                shape: &[2],
                data: &b_bytes,
            },
        ];
        write_safetensors(&path, &entries, &[]).unwrap();

        let mut store = ParamStore::new();
        let layer = Linear::new("backbone", 3, 2, true, 1, &budget, &mut store).unwrap();
        store.load_safetensors(&backend, &path, &budget).unwrap();
        assert_eq!(layer.weight.tensor().to_f32_vec().unwrap(), w_vals);
        assert_eq!(
            layer.bias.as_ref().unwrap().tensor().to_f32_vec().unwrap(),
            b_vals
        );
    }

    // 2. Non-strict partial load from BF16 backbone checkpoint (head keys missing).
    let bf16_path = dir.join("weights_bf16.safetensors");
    let mut store = ParamStore::new();
    let backbone = Linear::new("backbone", 3, 2, true, 10, &budget, &mut store).unwrap();
    let head = Linear::new("head", 2, 4, true, 20, &budget, &mut store).unwrap();
    let head_w_before = bits_of(&head.weight.tensor());
    let head_b_before = bits_of(&head.bias.as_ref().unwrap().tensor());

    let skipped = store
        .load_safetensors_partial(&backend, &bf16_path, &budget)
        .unwrap();
    assert_eq!(
        skipped,
        vec!["head.weight".to_string(), "head.bias".to_string()]
    );
    assert_eq!(backbone.weight.tensor().to_f32_vec().unwrap(), w_vals);
    assert_eq!(
        backbone
            .bias
            .as_ref()
            .unwrap()
            .tensor()
            .to_f32_vec()
            .unwrap(),
        b_vals
    );
    assert_eq!(bits_of(&head.weight.tensor()), head_w_before);
    assert_eq!(
        bits_of(&head.bias.as_ref().unwrap().tensor()),
        head_b_before
    );

    // 3. Partial load refuses non-finite values without mutating earlier valid keys.
    let nan_path = dir.join("nan.safetensors");
    let valid_w_bytes = encode_f32_as(StDtype::F32, &[9.0; 6]).unwrap();
    let nan_b_bytes = encode_f32_as(StDtype::F32, &[0.0, f32::NAN]).unwrap();
    write_safetensors(
        &nan_path,
        &[
            TensorOut {
                name: "backbone.weight",
                dtype: StDtype::F32,
                shape: &[2, 3],
                data: &valid_w_bytes,
            },
            TensorOut {
                name: "backbone.bias",
                dtype: StDtype::F32,
                shape: &[2],
                data: &nan_b_bytes,
            },
        ],
        &[],
    )
    .unwrap();
    let err = store
        .load_safetensors_partial(&backend, &nan_path, &budget)
        .unwrap_err();
    assert!(matches!(err, OjasError::NonFinite { .. }));
    // backbone.weight must remain untouched (still w_vals, NOT 9.0).
    assert_eq!(backbone.weight.tensor().to_f32_vec().unwrap(), w_vals);

    // 4. Partial load refuses shape mismatch without mutating earlier valid keys.
    let bad_shape_path = dir.join("bad_shape.safetensors");
    let bad_b_bytes = encode_f32_as(StDtype::F32, &[1.0, 2.0, 3.0]).unwrap();
    write_safetensors(
        &bad_shape_path,
        &[
            TensorOut {
                name: "backbone.weight",
                dtype: StDtype::F32,
                shape: &[2, 3],
                data: &valid_w_bytes,
            },
            TensorOut {
                name: "backbone.bias",
                dtype: StDtype::F32,
                shape: &[3],
                data: &bad_b_bytes,
            },
        ],
        &[],
    )
    .unwrap();
    let err = store
        .load_safetensors_partial(&backend, &bad_shape_path, &budget)
        .unwrap_err();
    assert!(matches!(err, OjasError::Shape { .. }));
    assert_eq!(backbone.weight.tensor().to_f32_vec().unwrap(), w_vals);

    // 5. Budget overflow refuses cleanly without mutating parameters.
    let tiny = Budget::new(8);
    let err = store
        .load_safetensors_partial(&backend, &bf16_path, &tiny)
        .unwrap_err();
    assert!(matches!(err, OjasError::CapacityExceeded { .. }));
    assert_eq!(backbone.weight.tensor().to_f32_vec().unwrap(), w_vals);

    let _ = std::fs::remove_dir_all(&dir);
}
