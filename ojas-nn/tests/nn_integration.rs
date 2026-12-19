#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use ojas_autograd::{Grad, Tape};
use ojas_core::{
    AdamWBatchEntry, AdamWConfig, AffineGrad, BackendCore, BackendFloat, BackendId, BackendInt,
    BackendModule, BackendOptim, Budget, CheckpointV1, Conv2dParams, ConvTranspose2dParams, DType,
    DataCursor, DeviceBuffer, MuonNs5Config, Numerics, OjasError, OptimizerCheckpoint,
    PerHeadGateGrad, Tensor, ValueResidualGrad,
};
use ojas_cpu::CpuBackend;
use ojas_io::{encode_f32_as, write_checkpoint, write_safetensors, StDtype, TensorOut};
use ojas_nn::{
    extract_grads, extract_grads_and_clear, AdamW, BatchNorm2d, Conv2d, Dropout, Embedding, Eval,
    Executor, Flatten, Gelu, GroupNorm, LayerNorm, Linear, LoadReport, LrSchedule, Module,
    MultiOptimizer, Muon, Optimizer, ParamGroup, ParamStore, Parameter, Relu, RmsNorm, Sequential,
    Sgd, SgdConfig, Sigmoid, Silu, Tanh, Trainer, TrainerConfig, GRAD_ABS_LIMIT, MODEL_FILE,
    OPTIM_FILE, STATE_FILE,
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
}

impl BackendOptim for StubBackend {
    fn clip_grad_norm(&self, _: &mut [Tensor], _: f32) -> Result<f32, OjasError> {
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

    let targets = Tensor::from_u32(&[0, 1], &[2], &budget).unwrap();
    let new_results: [Result<(), OjasError>; 26] = [
        stub.broadcast_sub_forward(&a, &b).map(|_| ()),
        stub.broadcast_sub_backward(&a, &b, &g).map(|_| ()),
        stub.broadcast_div_forward(&a, &b).map(|_| ()),
        stub.broadcast_div_backward(&a, &b, &g).map(|_| ()),
        stub.abs_forward(&a).map(|_| ()),
        stub.abs_backward(&a, &g).map(|_| ()),
        stub.neg_forward(&a).map(|_| ()),
        stub.neg_backward(&g).map(|_| ()),
        stub.clamp_forward(&a, -1.0, 1.0).map(|_| ()),
        stub.clamp_backward(&a, &g, -1.0, 1.0).map(|_| ()),
        stub.reduce_max(&a, 1).map(|_| ()),
        stub.reduce_max_backward(&a, &g, 1).map(|_| ()),
        stub.reduce_min(&a, 1).map(|_| ()),
        stub.reduce_min_backward(&a, &g, 1).map(|_| ()),
        stub.log_softmax_forward(&a).map(|_| ()),
        stub.log_softmax_backward(&a, &g).map(|_| ()),
        stub.matmul_forward(&a, &b).map(|_| ()),
        stub.matmul_backward(&a, &b, &g).map(|_| ()),
        stub.bce_loss_forward(&a, &b).map(|_| ()),
        stub.bce_loss_backward(&a, &b).map(|_| ()),
        stub.bce_with_logits_forward(&a, &b).map(|_| ()),
        stub.bce_with_logits_backward(&a, &b).map(|_| ()),
        stub.kl_div_forward(&a, &b).map(|_| ()),
        stub.kl_div_backward(&a, &b).map(|_| ()),
        stub.nll_loss_forward(&a, &targets, None).map(|_| ()),
        stub.nll_loss_backward(&a, &targets, None).map(|_| ()),
    ];

    for (idx, res) in new_results.into_iter().enumerate() {
        assert!(
            matches!(res, Err(OjasError::Unsupported { .. })),
            "new op index {idx} did not return OjasError::Unsupported: {res:?}"
        );
    }
}

#[test]
fn executor_tape_and_eval_match_bit_for_bit_on_new_ops() {
    use ojas_core::Numerics;
    use ojas_nn::Executor;

    let budget = Budget::new(16 << 20);
    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);

    let a = Tensor::from_f32(&[0.2, 0.7, -0.4, 0.8, 0.3, -0.6], &[2, 3], &budget).unwrap();
    let b = Tensor::from_f32(&[1.2, 0.5, 2.0], &[3], &budget).unwrap();
    let m2 = Tensor::from_f32(&[0.5, -0.3, 0.8, 0.2, -0.6, 0.4], &[3, 2], &budget).unwrap();
    let prob_p = Tensor::from_f32(&[0.2, 0.7, 0.4, 0.8, 0.3, 0.6], &[2, 3], &budget).unwrap();
    let prob_t = Tensor::from_f32(&[0.1, 0.9, 0.5, 0.8, 0.2, 0.6], &[2, 3], &budget).unwrap();
    let targets = Tensor::from_u32(&[2, 0], &[2], &budget).unwrap();

    fn run<E: Executor>(
        ex: &mut E,
        a: &Tensor,
        b: &Tensor,
        m2: &Tensor,
        prob_p: &Tensor,
        prob_t: &Tensor,
        targets: &Tensor,
    ) -> Vec<E::Value> {
        let va = ex.constant(a.clone()).unwrap();
        let vb = ex.constant(b.clone()).unwrap();
        let vm2 = ex.constant(m2.clone()).unwrap();
        let vp = ex.constant(prob_p.clone()).unwrap();
        let vt = ex.constant(prob_t.clone()).unwrap();
        let lsm = ex.log_softmax(&va).unwrap();
        vec![
            ex.broadcast_sub(&va, &vb).unwrap(),
            ex.broadcast_div(&va, &vb).unwrap(),
            ex.abs(&va).unwrap(),
            ex.neg(&va).unwrap(),
            ex.clamp(&va, -0.5, 0.5).unwrap(),
            ex.reduce_max(&va, 1).unwrap(),
            ex.reduce_min(&va, 1).unwrap(),
            lsm.clone(),
            ex.matmul(&va, &vm2).unwrap(),
            ex.bce_loss(&vp, &vt).unwrap(),
            ex.bce_with_logits(&va, &vt).unwrap(),
            ex.kl_div(&lsm, &vt).unwrap(),
            ex.nll_loss(&lsm, targets, None).unwrap(),
        ]
    }

    let mut tape = Tape::new(backend.clone());
    let tape_vars = run(&mut tape, &a, &b, &m2, &prob_p, &prob_t, &targets);
    let mut eval = Eval::new(backend);
    let eval_tensors = run(&mut eval, &a, &b, &m2, &prob_p, &prob_t, &targets);

    for (idx, (tv, et)) in tape_vars.iter().zip(&eval_tensors).enumerate() {
        let tb: Vec<u32> = tape
            .value(*tv)
            .unwrap()
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let eb: Vec<u32> = et
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(tb, eb, "Executor Tape vs Eval mismatch at op index {idx}");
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
fn mixed_mode_eval_scope_freezes_bn_and_disables_dropout_while_outer_trains() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();

    let backbone_bn = BatchNorm2d::new("backbone.bn", 4, 0.2, 1e-5, &budget, &mut store).unwrap();
    let backbone_drop = Dropout::new(0.5, 77, 0).unwrap();
    let backbone = Sequential::<CpuBackend>::new()
        .push(backbone_bn.clone())
        .push(backbone_drop);

    let head_bn = BatchNorm2d::new("head.bn", 4, 0.2, 1e-5, &budget, &mut store).unwrap();
    let head_fc = Linear::new("head.fc", 4 * 4 * 4, 3, true, 9, &budget, &mut store).unwrap();
    let head = Sequential::<CpuBackend>::new()
        .push(head_bn.clone())
        .push(Flatten { start_dim: 1 })
        .push(head_fc);

    let x = Tensor::randn_seeded(&[2, 4, 4, 4], 55, 0, &budget).unwrap();
    let targets = Tensor::from_u32(&[0, 2], &[2], &budget).unwrap();

    // Expected backbone output in eval mode (dropout disabled, running stats used).
    let mut eval = Eval::new(backend.clone());
    let expected_backbone = backbone
        .forward_eval(&mut eval, x.clone())
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let bb_mean_before: Vec<u32> = backbone_bn
        .running_mean
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let bb_var_before: Vec<u32> = backbone_bn
        .running_var
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let head_mean_before = head_bn.running_mean.tensor().to_f32_vec().unwrap();

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(1e-2)).unwrap();

    let mut observed_backbone = Vec::new();
    trainer
        .step(&[(&x, &targets)], |tape, (bx, by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let feats = tape.with_eval_mode(|t| backbone.forward_tape(t, xv))?;
            assert!(tape.is_training());
            observed_backbone = tape.value(feats)?.to_f32_vec()?;
            let logits = head.forward_tape(tape, feats)?;
            tape.cross_entropy(logits, (*by).clone(), None)
        })
        .unwrap();

    assert_eq!(
        observed_backbone
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected_backbone
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "backbone inside with_eval_mode must disable dropout and match Eval bit-for-bit"
    );

    let bb_mean_after: Vec<u32> = backbone_bn
        .running_mean
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let bb_var_after: Vec<u32> = backbone_bn
        .running_var
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    assert_eq!(bb_mean_after, bb_mean_before);
    assert_eq!(bb_var_after, bb_var_before);

    let head_mean_after = head_bn.running_mean.tensor().to_f32_vec().unwrap();
    assert_ne!(
        head_mean_after, head_mean_before,
        "outer BatchNorm2d must update running stats on accepted training step"
    );
}

#[test]
fn rejected_trainer_step_leaves_batchnorm_running_stats_unchanged() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let bn = BatchNorm2d::new("bn", 4, 0.25, 1e-5, &budget, &mut store).unwrap();
    let fc = Linear::new("fc", 4 * 4 * 4, 3, true, 12, &budget, &mut store).unwrap();
    let model = Sequential::<CpuBackend>::new()
        .push(bn.clone())
        .push(Flatten { start_dim: 1 })
        .push(fc);

    let x = Tensor::randn_seeded(&[2, 4, 4, 4], 88, 0, &budget).unwrap();
    let targets = Tensor::from_u32(&[0, 1], &[2], &budget).unwrap();

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(1e-2)).unwrap();

    let snapshot = || -> (Vec<u32>, Vec<u32>) {
        (
            bn.running_mean
                .tensor()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect(),
            bn.running_var
                .tensor()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect(),
        )
    };
    let initial = snapshot();

    // 1. Rejected due to non-finite loss.
    let err = trainer
        .step(&[(&x, &targets)], |tape, (bx, _by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let _logits = model.forward_tape(tape, xv)?;
            tape.frozen_leaf(Tensor::from_f32(&[f32::NAN], &[1], &budget)?)
        })
        .unwrap_err();
    assert!(matches!(err, OjasError::NonFinite { .. }));
    assert_eq!(snapshot(), initial);

    // 2. Rejected due to non-finite / overflowing gradient in AdamW::step_with_grads
    //    (loss itself is finite, but scaling by 1e25 pushes gradients past GRAD_ABS_LIMIT).
    let err = trainer
        .step(&[(&x, &targets)], |tape, (bx, by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let logits = model.forward_tape(tape, xv)?;
            let loss = tape.cross_entropy(logits, (*by).clone(), None)?;
            tape.scale(loss, 1e25)
        })
        .unwrap_err();
    assert!(matches!(err, OjasError::NonFinite { .. }));
    assert_eq!(snapshot(), initial);

    // 3. Subsequent valid step succeeds and commits the updated running stats.
    trainer
        .step(&[(&x, &targets)], |tape, (bx, by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let logits = model.forward_tape(tape, xv)?;
            tape.cross_entropy(logits, (*by).clone(), None)
        })
        .unwrap();
    assert_ne!(snapshot(), initial);
}

#[test]
fn executor_detach_softmax_and_argmax_work_in_custom_module() {
    struct StopGradHead {
        fc: Linear,
    }

    impl Module for StopGradHead {
        fn forward<E: Executor>(
            &self,
            exec: &mut E,
            input: E::Value,
        ) -> Result<E::Value, OjasError> {
            let detached = exec.detach(&input)?;
            let logits = self.fc.forward(exec, detached)?;
            exec.softmax(&logits)
        }
    }

    let (budget, backend) = exact_cpu(16 * 1024 * 1024);
    let mut store = ParamStore::new();
    let head = StopGradHead {
        fc: Linear::new("fc", 4, 3, true, 21, &budget, &mut store).unwrap(),
    };

    let x = Tensor::randn_seeded(&[2, 4], 33, 0, &budget).unwrap();
    let mut tape = Tape::new(backend.clone());
    let xv = tape.leaf(x.clone()).unwrap();
    let probs_v = head.forward(&mut tape, xv).unwrap();
    let preds_v = Executor::argmax(&mut tape, &probs_v).unwrap();
    let tape_probs = tape.value(probs_v).unwrap().to_f32_vec().unwrap();
    let tape_preds = tape.value(preds_v).unwrap().to_u32_vec().unwrap();

    // Backward through probs stops at detach, so x gets no gradient while fc.weight does.
    let s1 = tape.reduce_sum(probs_v, 1).unwrap();
    let loss = tape.reduce_sum(s1, 0).unwrap();
    tape.backward(loss).unwrap();
    assert!(matches!(
        tape.grad(xv).unwrap(),
        ojas_autograd::Grad::NotComputed
    ));

    let mut eval = Eval::new(backend);
    let eval_probs = head.forward(&mut eval, x).unwrap();
    let eval_preds = Executor::argmax(&mut eval, &eval_probs).unwrap();
    assert_eq!(
        tape_probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        eval_probs
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(tape_preds, eval_preds.to_u32_vec().unwrap());
}

#[test]
fn trainer_eval_runs_without_mutating_bn_and_matches_eval_executor() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let bn = BatchNorm2d::new("bn", 4, 0.2, 1e-5, &budget, &mut store).unwrap();
    let model = Sequential::<CpuBackend>::new()
        .push(bn.clone())
        .push(Dropout::new(0.5, 42, 0).unwrap())
        .push(Flatten { start_dim: 1 })
        .push(Linear::new("fc", 4 * 4 * 4, 5, true, 15, &budget, &mut store).unwrap());

    let x = Tensor::randn_seeded(&[3, 4, 4, 4], 91, 0, &budget).unwrap();
    let y = Tensor::from_u32(&[0, 2, 4], &[3], &budget).unwrap();

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend.clone(), opt, TrainerConfig::new(1e-2)).unwrap();

    // Run one training step first.
    trainer
        .step(&[(&x, &y)], |tape, (bx, by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let logits = model.forward_tape(tape, xv)?;
            tape.cross_entropy(logits, (*by).clone(), None)
        })
        .unwrap();

    let mean_before: Vec<u32> = bn
        .running_mean
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let var_before: Vec<u32> = bn
        .running_var
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();

    let (val_loss, val_logits, val_preds) = trainer
        .eval(|tape| {
            assert!(!tape.is_training());
            assert!(!tape.is_grad_enabled());
            let xv = tape.frozen_leaf(x.clone())?;
            let logits = model.forward_tape(tape, xv)?;
            let loss = tape.cross_entropy(logits, y.clone(), None)?;
            let probs = tape.softmax(logits)?;
            let preds = tape.argmax(probs)?;
            assert!(matches!(tape.grad(loss)?, ojas_autograd::Grad::Frozen));
            Ok((
                tape.value(loss)?.to_f32_vec()?[0],
                tape.value(logits)?.to_f32_vec()?,
                tape.value(preds)?.to_u32_vec()?,
            ))
        })
        .unwrap();

    assert!(val_loss.is_finite());
    assert_eq!(val_preds.len(), 3);

    // BatchNorm stats untouched by trainer.eval.
    let mean_after: Vec<u32> = bn
        .running_mean
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let var_after: Vec<u32> = bn
        .running_var
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    assert_eq!(mean_after, mean_before);
    assert_eq!(var_after, var_before);

    // Matches standalone Eval executor bit-for-bit.
    let mut eval = Eval::new(backend);
    let eval_logits = model
        .forward_eval(&mut eval, x.clone())
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(
        val_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        eval_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Next training step succeeds cleanly (tape was cleared, no stale bound_vars).
    trainer
        .step(&[(&x, &y)], |tape, (bx, by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let logits = model.forward_tape(tape, xv)?;
            tape.cross_entropy(logits, (*by).clone(), None)
        })
        .unwrap();
}

#[test]
fn trainer_eval_wgpu_without_cloning_backend() {
    use ojas_test_support::skip::{open_or_skip, Gpu};
    use ojas_wgpu::WgpuBackend;

    let budget = Budget::new(128 * 1024 * 1024);
    let Some(backend) = open_or_skip(
        Gpu::Wgpu,
        "trainer_eval_wgpu_without_cloning_backend",
        WgpuBackend::open(budget.clone()),
    ) else {
        return;
    };

    let mut store = ParamStore::new();
    let conv_params = Conv2dParams {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let bn = BatchNorm2d::new("bn", 4, 0.1, 1e-5, &budget, &mut store).unwrap();
    let eval_dropout = Dropout::new(0.5, 19, 0).unwrap();
    let model = Sequential::<WgpuBackend>::new()
        .push(
            Conv2d::new(
                "conv",
                2,
                4,
                [3, 3],
                conv_params,
                true,
                1,
                &budget,
                &mut store,
            )
            .unwrap(),
        )
        .push(bn.clone())
        .push(Relu)
        .push(Flatten { start_dim: 1 })
        .push(Linear::new("head", 4 * 4 * 4, 6, true, 2, &budget, &mut store).unwrap());

    store.to_device(&backend).unwrap();

    let x = Tensor::randn_seeded(&[2, 2, 4, 4], 7, 0, &budget).unwrap();
    let y = Tensor::from_u32(&[1, 4], &[2], &budget).unwrap();

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(1e-2)).unwrap();

    // Run a training step on WgpuBackend.
    let report = trainer
        .step(&[(&x, &y)], |tape, (bx, by)| {
            let xv = tape.frozen_leaf((*bx).clone())?;
            let logits = model.forward_tape(tape, xv)?;
            tape.cross_entropy(logits, (*by).clone(), None)
        })
        .unwrap();
    assert!(report.loss.is_finite());

    let mean_before: Vec<u32> = trainer
        .backend()
        .download(&bn.running_mean.tensor())
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let var_before: Vec<u32> = trainer
        .backend()
        .download(&bn.running_var.tensor())
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();

    // Run validation directly on Trainer<WgpuBackend, _> without cloning WgpuBackend.
    let (val_loss, preds) = trainer
        .eval(|tape| {
            let xv = tape.frozen_leaf(x.clone())?;
            let logits = model.forward_tape(tape, xv)?;
            let logits = eval_dropout.forward(tape, logits)?;
            let loss = tape.cross_entropy(logits, y.clone(), None)?;
            let probs = tape.softmax(logits)?;
            let preds = tape.argmax(probs)?;
            assert!(matches!(tape.grad(loss)?, ojas_autograd::Grad::Frozen));
            let loss_val = tape.backend().download(tape.value(loss)?)?.to_f32_vec()?[0];
            let pred_vals = tape.backend().download(tape.value(preds)?)?.to_u32_vec()?;
            Ok((loss_val, pred_vals))
        })
        .unwrap();

    assert!(val_loss.is_finite());
    assert_eq!(preds.len(), 2);
    assert!(preds.iter().all(|&p| p < 6));

    let mean_after: Vec<u32> = trainer
        .backend()
        .download(&bn.running_mean.tensor())
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let var_after: Vec<u32> = trainer
        .backend()
        .download(&bn.running_var.tensor())
        .unwrap()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect();
    assert_eq!(mean_after, mean_before);
    assert_eq!(var_after, var_before);
}

fn unique_temp_dir(label: &str) -> std::path::PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("ojas_nn_{label}_{}_{}", std::process::id(), n))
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
    let am_t = Executor::argmax(&mut tape, &lv).unwrap();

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
    assert_eq!(
        tape.value(am_t).unwrap().to_u32_vec().unwrap(),
        am_e.to_u32_vec().unwrap()
    );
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
        .with_eval(|eval| {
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

    // Compile-time verification for WgpuBackend: Clone + trainer.with_eval + Eval::new(backend.clone()).
    fn assert_clone<T: Clone>() {}
    assert_clone::<ojas_wgpu::WgpuBackend>();

    #[allow(dead_code)]
    fn _wgpu_eval_typecheck(
        trainer: Trainer<ojas_wgpu::WgpuBackend, AdamW<ojas_wgpu::WgpuBackend>>,
        model: &Sequential<ojas_wgpu::WgpuBackend>,
        x: Tensor,
        targets: Tensor,
    ) -> Result<ojas_wgpu::WgpuBackend, OjasError> {
        trainer.with_eval(|eval| {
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

fn assert_grad_nonzero(tape: &Tape<CpuBackend>, var: ojas_autograd::Var, name: &str) {
    match tape.grad(var).unwrap() {
        Grad::Present(g) => {
            let vals = g.to_f32_vec().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "{name}: non-finite gradient"
            );
            assert!(
                vals.iter().any(|&v| v.abs() > 0.0),
                "{name}: gradient is all zeros"
            );
        }
        other => panic!("{name}: expected Grad::Present, got {other:?}"),
    }
}

/// Helper that executes a closure against both `Tape` and `Eval`, checks
/// bit-identical forward output under `Numerics::Exact`, and runs backward on
/// `Tape` with a non-uniform weight tensor so every op produces non-zero grads.
fn verify_op_parity_and_grad(
    name: &str,
    backend: &CpuBackend,
    budget: &Budget,
    inputs: &[Tensor],
    run_tape: impl FnOnce(
        &mut Tape<CpuBackend>,
        &[ojas_autograd::Var],
    ) -> Result<ojas_autograd::Var, OjasError>,
    run_eval: impl FnOnce(&mut Eval<CpuBackend>, &[Tensor]) -> Result<Tensor, OjasError>,
) {
    let mut tape = Tape::new(backend.clone());
    let vars: Vec<_> = inputs
        .iter()
        .map(|t| tape.leaf(t.clone()).unwrap())
        .collect();
    let out_var = run_tape(&mut tape, &vars).unwrap();
    let out_tape = tape.value(out_var).unwrap().clone();

    let mut eval = Eval::new(backend.clone());
    let out_eval = run_eval(&mut eval, inputs).unwrap();

    assert_eq!(out_tape.shape(), out_eval.shape(), "{name}: shape mismatch");
    assert_eq!(
        f32_bits(&out_tape),
        f32_bits(&out_eval),
        "{name}: Tape and Eval forward outputs are not bit-identical"
    );

    // Weighted sum loss so ops like softmax (whose sum is constant 1) have
    // non-zero gradients with respect to every input.
    let n: usize = out_tape.shape().iter().product();
    let w_data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 + 1.0) * 0.25).collect();
    let w_t = Tensor::from_f32(&w_data, out_tape.shape(), budget).unwrap();
    let w_v = tape.frozen_leaf(w_t).unwrap();
    let prod = tape.mul(out_var, w_v).unwrap();
    let flat = tape.reshape(prod, &[n]).unwrap();
    let loss = tape.reduce_sum(flat, 0).unwrap();
    tape.backward(loss).unwrap();

    for (idx, &v) in vars.iter().enumerate() {
        assert_grad_nonzero(&tape, v, &format!("{name}[input {idx}]"));
    }
}

#[test]
fn all_16_new_executor_ops_parity_and_nonzero_gradients() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);

    // 1. rope: x [B=1, T=4, H=2, D=4], cos/sin [T=4, D=4]
    {
        let x = Tensor::randn_seeded(&[1, 4, 2, 4], 101, 0, &budget).unwrap();
        let cos = Tensor::from_f32(
            &[
                1.0, 0.5, 1.0, 0.5, 0.8, 0.2, 0.8, 0.2, 0.6, 0.9, 0.6, 0.9, 0.3, 0.7, 0.3, 0.7,
            ],
            &[4, 4],
            &budget,
        )
        .unwrap();
        let sin = Tensor::from_f32(
            &[
                0.0, 0.86, 0.0, 0.86, 0.6, 0.98, 0.6, 0.98, 0.8, 0.43, 0.8, 0.43, 0.95, 0.71, 0.95,
                0.71,
            ],
            &[4, 4],
            &budget,
        )
        .unwrap();
        verify_op_parity_and_grad(
            "rope",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::rope(t, &v[0], &cos, &sin),
            |e, t| Executor::rope(e, &t[0], &cos, &sin),
        );
    }

    // 2. causal_sdpa: q, k, v [B=1, H=2, T=4, D=4]
    {
        let q = Tensor::randn_seeded(&[1, 2, 4, 4], 102, 0, &budget).unwrap();
        let k = Tensor::randn_seeded(&[1, 2, 4, 4], 102, 1, &budget).unwrap();
        let v = Tensor::randn_seeded(&[1, 2, 4, 4], 102, 2, &budget).unwrap();
        verify_op_parity_and_grad(
            "causal_sdpa",
            &backend,
            &budget,
            &[q, k, v],
            |t, vs| Executor::causal_sdpa(t, &vs[0], &vs[1], &vs[2], None),
            |e, ts| Executor::causal_sdpa(e, &ts[0], &ts[1], &ts[2], None),
        );
    }

    // 3. attention: bidirectional with additive bias and key_lens
    {
        let q = Tensor::randn_seeded(&[1, 2, 3, 4], 103, 0, &budget).unwrap();
        let k = Tensor::randn_seeded(&[1, 2, 4, 4], 103, 1, &budget).unwrap();
        let v = Tensor::randn_seeded(&[1, 2, 4, 4], 103, 2, &budget).unwrap();
        let bias = Tensor::randn_seeded(&[1, 2, 3, 4], 103, 3, &budget).unwrap();
        let key_lens = Tensor::from_u32(&[4], &[1], &budget).unwrap();
        verify_op_parity_and_grad(
            "attention",
            &backend,
            &budget,
            &[q, k, v, bias],
            |t, vs| {
                Executor::attention(
                    t,
                    &vs[0],
                    &vs[1],
                    &vs[2],
                    Some(&vs[3]),
                    Some(&key_lens),
                    false,
                    None,
                )
            },
            |e, ts| {
                Executor::attention(
                    e,
                    &ts[0],
                    &ts[1],
                    &ts[2],
                    Some(&ts[3]),
                    Some(&key_lens),
                    false,
                    None,
                )
            },
        );
    }

    // 4. softmax
    {
        let x = Tensor::randn_seeded(&[2, 5], 104, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "softmax",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::softmax(t, &v[0]),
            |e, t| Executor::softmax(e, &t[0]),
        );
    }

    // 5. conv_transpose2d
    {
        let x = Tensor::randn_seeded(&[1, 2, 3, 3], 105, 0, &budget).unwrap();
        let w = Tensor::randn_seeded(&[2, 3, 2, 2], 105, 1, &budget).unwrap();
        let b = Tensor::randn_seeded(&[3], 105, 2, &budget).unwrap();
        let params = ConvTranspose2dParams {
            stride: [2, 2],
            padding: [0, 0],
            output_padding: [0, 0],
        };
        verify_op_parity_and_grad(
            "conv_transpose2d",
            &backend,
            &budget,
            &[x, w, b],
            |t, vs| Executor::conv_transpose2d(t, &vs[0], &vs[1], Some(&vs[2]), params),
            |e, ts| Executor::conv_transpose2d(e, &ts[0], &ts[1], Some(&ts[2]), params),
        );
    }

    // 6. max_pool2d
    {
        let x = Tensor::randn_seeded(&[1, 2, 4, 4], 106, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "max_pool2d",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::max_pool2d(t, &v[0], [2, 2], [2, 2]),
            |e, t| Executor::max_pool2d(e, &t[0], [2, 2], [2, 2]),
        );
    }

    // 7. avg_pool2d
    {
        let x = Tensor::randn_seeded(&[1, 2, 4, 4], 107, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "avg_pool2d",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::avg_pool2d(t, &v[0], [2, 2], [2, 2]),
            |e, t| Executor::avg_pool2d(e, &t[0], [2, 2], [2, 2]),
        );
    }

    // 8. interpolate_bilinear
    {
        let x = Tensor::randn_seeded(&[1, 2, 2, 2], 108, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "interpolate_bilinear",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::interpolate_bilinear(t, &v[0], [4, 4], false),
            |e, t| Executor::interpolate_bilinear(e, &t[0], [4, 4], false),
        );
    }

    // 9. concat
    {
        let a = Tensor::randn_seeded(&[2, 3], 109, 0, &budget).unwrap();
        let b = Tensor::randn_seeded(&[2, 4], 109, 1, &budget).unwrap();
        verify_op_parity_and_grad(
            "concat",
            &backend,
            &budget,
            &[a, b],
            |t, vs| Executor::concat(t, &[&vs[0], &vs[1]], 1),
            |e, ts| Executor::concat(e, &[&ts[0], &ts[1]], 1),
        );
    }

    // 10. slice
    {
        let x = Tensor::randn_seeded(&[2, 6], 110, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "slice",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::slice(t, &v[0], 1, 1, 3),
            |e, t| Executor::slice(e, &t[0], 1, 1, 3),
        );
    }

    // 11. reduce_sum
    {
        let x = Tensor::randn_seeded(&[2, 3, 4], 111, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "reduce_sum",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::reduce_sum(t, &v[0], 1),
            |e, t| Executor::reduce_sum(e, &t[0], 1),
        );
    }

    // 12. reduce_mean
    {
        let x = Tensor::randn_seeded(&[2, 3, 4], 112, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "reduce_mean",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::reduce_mean(t, &v[0], 2),
            |e, t| Executor::reduce_mean(e, &t[0], 2),
        );
    }

    // 13. broadcast_add
    {
        let a = Tensor::randn_seeded(&[2, 3, 4], 113, 0, &budget).unwrap();
        let b = Tensor::randn_seeded(&[1, 3, 1], 113, 1, &budget).unwrap();
        verify_op_parity_and_grad(
            "broadcast_add",
            &backend,
            &budget,
            &[a, b],
            |t, vs| Executor::broadcast_add(t, &vs[0], &vs[1]),
            |e, ts| Executor::broadcast_add(e, &ts[0], &ts[1]),
        );
    }

    // 14. broadcast_mul
    {
        let a = Tensor::randn_seeded(&[2, 3, 4], 114, 0, &budget).unwrap();
        let b = Tensor::randn_seeded(&[1, 3, 1], 114, 1, &budget).unwrap();
        verify_op_parity_and_grad(
            "broadcast_mul",
            &backend,
            &budget,
            &[a, b],
            |t, vs| Executor::broadcast_mul(t, &vs[0], &vs[1]),
            |e, ts| Executor::broadcast_mul(e, &ts[0], &ts[1]),
        );
    }

    // 15. scale
    {
        let x = Tensor::randn_seeded(&[2, 4], 115, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "scale",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::scale(t, &v[0], 1.75),
            |e, t| Executor::scale(e, &t[0], 1.75),
        );
    }

    // 16. permute
    {
        let x = Tensor::randn_seeded(&[2, 3, 4], 116, 0, &budget).unwrap();
        verify_op_parity_and_grad(
            "permute",
            &backend,
            &budget,
            &[x],
            |t, v| Executor::permute(t, &v[0], &[0, 2, 1]),
            |e, t| Executor::permute(e, &t[0], &[0, 2, 1]),
        );
    }
}

struct TransformerBlock {
    norm1: RmsNorm,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    norm2: RmsNorm,
    w_up: Linear,
    w_down: Linear,
    heads: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
}

impl Module for TransformerBlock {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let shape = exec.shape_of(&input)?;
        let (b, t, d) = (shape[0], shape[1], shape[2]);
        let h = self.norm1.forward(exec, input.clone())?;
        let q = self.wq.forward(exec, h.clone())?;
        let k = self.wk.forward(exec, h.clone())?;
        let v = self.wv.forward(exec, h)?;

        // [B, T, D] -> [B, T, H, Dh] -> RoPE -> [B, H, T, Dh]
        let q = exec.reshape(&q, &[b, t, self.heads, self.head_dim])?;
        let k = exec.reshape(&k, &[b, t, self.heads, self.head_dim])?;
        let v = exec.reshape(&v, &[b, t, self.heads, self.head_dim])?;
        let q = exec.rope(&q, &self.cos, &self.sin)?;
        let k = exec.rope(&k, &self.cos, &self.sin)?;
        let q = exec.permute(&q, &[0, 2, 1, 3])?;
        let k = exec.permute(&k, &[0, 2, 1, 3])?;
        let v = exec.permute(&v, &[0, 2, 1, 3])?;

        let attn = exec.causal_sdpa(&q, &k, &v, None)?;
        let attn = exec.permute(&attn, &[0, 2, 1, 3])?;
        let attn = exec.reshape(&attn, &[b, t, d])?;
        let attn = self.wo.forward(exec, attn)?;
        let x = exec.add(&input, &attn)?;

        let h2 = self.norm2.forward(exec, x.clone())?;
        let mlp = self.w_up.forward(exec, h2)?;
        let mlp = exec.silu(&mlp)?;
        let mlp = self.w_down.forward(exec, mlp)?;
        let mlp = exec.scale(&mlp, 0.5)?;
        exec.add(&x, &mlp)
    }
}

#[test]
fn transformer_block_parity_and_trainer_step() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let (d, heads, head_dim, seq_len) = (8, 2, 4, 4);

    let mut cos_vals = Vec::with_capacity(seq_len * head_dim);
    let mut sin_vals = Vec::with_capacity(seq_len * head_dim);
    for pos in 0..seq_len {
        for half in 0..2 {
            let _ = half;
            for i in 0..(head_dim / 2) {
                let theta = (pos as f32) / 10000f32.powf((2 * i) as f32 / head_dim as f32);
                cos_vals.push(theta.cos());
                sin_vals.push(theta.sin());
            }
        }
    }
    let cos = Tensor::from_f32(&cos_vals, &[seq_len, head_dim], &budget).unwrap();
    let sin = Tensor::from_f32(&sin_vals, &[seq_len, head_dim], &budget).unwrap();

    let block = TransformerBlock {
        norm1: RmsNorm::new("norm1", d, 1e-5, &budget, &mut store).unwrap(),
        wq: Linear::new("wq", d, d, false, 1, &budget, &mut store).unwrap(),
        wk: Linear::new("wk", d, d, false, 2, &budget, &mut store).unwrap(),
        wv: Linear::new("wv", d, d, false, 3, &budget, &mut store).unwrap(),
        wo: Linear::new("wo", d, d, false, 4, &budget, &mut store).unwrap(),
        norm2: RmsNorm::new("norm2", d, 1e-5, &budget, &mut store).unwrap(),
        w_up: Linear::new("w_up", d, d * 2, true, 5, &budget, &mut store).unwrap(),
        w_down: Linear::new("w_down", d * 2, d, true, 6, &budget, &mut store).unwrap(),
        heads,
        head_dim,
        cos,
        sin,
    };

    let x = Tensor::randn_seeded(&[2, seq_len, d], 201, 0, &budget).unwrap();
    let target = Tensor::randn_seeded(&[2, seq_len, d], 201, 1, &budget).unwrap();

    // Parity between Tape and Eval
    let mut tape = Tape::new(backend.clone());
    let xv = tape.frozen_leaf(x.clone()).unwrap();
    let out_tape = block.forward(&mut tape, xv).unwrap();
    let out_tape_bits = f32_bits(tape.value(out_tape).unwrap());
    let _ = extract_grads_and_clear(&mut tape, &store.trainable()).unwrap();

    let mut eval = Eval::new(backend.clone());
    let out_eval = block.forward(&mut eval, x.clone()).unwrap();
    assert_eq!(out_tape_bits, f32_bits(&out_eval));

    // Train through Trainer::step
    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(1e-2)).unwrap();
    let wq_before = f32_bits(&block.wq.weight.tensor());
    let report = trainer
        .step(&[(&x, &target)], |t, (inp, tgt)| {
            let iv = t.frozen_leaf((*inp).clone())?;
            let tv = t.frozen_leaf((*tgt).clone())?;
            let pred = block.forward(t, iv)?;
            t.mse_loss(pred, tv)
        })
        .unwrap();
    assert_eq!(report.step, 1);
    assert!(report.loss.is_finite());
    assert_ne!(wq_before, f32_bits(&block.wq.weight.tensor()));
}

struct MiniUNet {
    enc: Conv2d,
    up_weight: Parameter,
    up_bias: Parameter,
    dec: Conv2d,
    channel_scale: Parameter,
}

impl Module for MiniUNet {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let e1 = self.enc.forward(exec, input)?;
        let e1 = exec.relu(&e1)?;
        // Downsample with max_pool2d and avg_pool2d, then concat along channels
        let p_max = exec.max_pool2d(&e1, [2, 2], [2, 2])?;
        let p_avg = exec.avg_pool2d(&e1, [2, 2], [2, 2])?;
        let bottleneck = exec.concat(&[&p_max, &p_avg], 1)?;

        // Upsample via conv_transpose2d and bilinear interpolation
        let up_w = exec.param(&self.up_weight)?;
        let up_b = exec.param(&self.up_bias)?;
        let up_conv = exec.conv_transpose2d(
            &bottleneck,
            &up_w,
            Some(&up_b),
            ConvTranspose2dParams {
                stride: [2, 2],
                padding: [0, 0],
                output_padding: [0, 0],
            },
        )?;
        let up_bilin = exec.interpolate_bilinear(&p_avg, [4, 4], false)?;
        let skip = exec.concat(&[&up_conv, &up_bilin, &e1], 1)?;
        let out = self.dec.forward(exec, skip)?;
        let scale = exec.param(&self.channel_scale)?;
        exec.broadcast_mul(&out, &scale)
    }
}

#[test]
fn unet_pooling_upsampling_parity_and_trainer_step() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let same_conv = Conv2dParams {
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let enc = Conv2d::new(
        "enc",
        2,
        4,
        [3, 3],
        same_conv,
        true,
        10,
        &budget,
        &mut store,
    )
    .unwrap();
    // bottleneck has 4 + 4 = 8 channels -> conv_transpose2d to 4 channels
    let up_weight = store
        .register(
            "up.weight",
            Tensor::randn_seeded(&[8, 4, 2, 2], 11, 0, &budget).unwrap(),
        )
        .unwrap();
    let up_bias = store
        .register("up.bias", Tensor::zeros(&[4], DType::F32, &budget).unwrap())
        .unwrap();
    // skip has 4 (up_conv) + 4 (up_bilin) + 4 (e1) = 12 channels -> 2 channels
    let dec = Conv2d::new(
        "dec",
        12,
        2,
        [3, 3],
        same_conv,
        true,
        12,
        &budget,
        &mut store,
    )
    .unwrap();
    let channel_scale = store
        .register(
            "channel_scale",
            Tensor::ones(&[1, 2, 1, 1], DType::F32, &budget).unwrap(),
        )
        .unwrap();

    let unet = MiniUNet {
        enc,
        up_weight,
        up_bias,
        dec,
        channel_scale,
    };

    let img = Tensor::randn_seeded(&[2, 2, 4, 4], 202, 0, &budget).unwrap();
    let target = Tensor::randn_seeded(&[2, 2, 4, 4], 202, 1, &budget).unwrap();

    // Parity between Tape and Eval
    let mut tape = Tape::new(backend.clone());
    let iv = tape.frozen_leaf(img.clone()).unwrap();
    let out_tape = unet.forward(&mut tape, iv).unwrap();
    let out_tape_bits = f32_bits(tape.value(out_tape).unwrap());
    let _ = extract_grads_and_clear(&mut tape, &store.trainable()).unwrap();

    let mut eval = Eval::new(backend.clone());
    let out_eval = unet.forward(&mut eval, img.clone()).unwrap();
    assert_eq!(out_tape_bits, f32_bits(&out_eval));

    // Train through Trainer::step
    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(1e-2)).unwrap();
    let enc_before = f32_bits(&unet.enc.weight.tensor());
    let report = trainer
        .step(&[(&img, &target)], |t, (x, y)| {
            let xv = t.frozen_leaf((*x).clone())?;
            let yv = t.frozen_leaf((*y).clone())?;
            let pred = unet.forward(t, xv)?;
            t.mse_loss(pred, yv)
        })
        .unwrap();
    assert_eq!(report.step, 1);
    assert!(report.loss.is_finite());
    assert_ne!(enc_before, f32_bits(&unet.enc.weight.tensor()));
}

#[test]
fn atomic_checkpoint_dir_roundtrip_all_optimizers() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let x1 = Tensor::randn_seeded(&[3, 4], 301, 0, &budget).unwrap();
    let y1 = Tensor::randn_seeded(&[3, 4], 301, 1, &budget).unwrap();
    let x2 = Tensor::randn_seeded(&[3, 4], 302, 0, &budget).unwrap();
    let y2 = Tensor::randn_seeded(&[3, 4], 302, 1, &budget).unwrap();

    let schedule = LrSchedule::LinearWarmupCosine {
        base_lr: 2e-2,
        min_lr: 1e-3,
        warmup_steps: 2,
        total_steps: 10,
    };
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(1.0),
        lr_schedule: schedule,
    };

    // Helper to test any optimizer end-to-end: train 3 steps, save dir, overwrite
    // dir after 1 more step, resume into fresh trainer, verify identical next step.
    fn check_optimizer_roundtrip<O: Optimizer<CpuBackend>>(
        label: &str,
        backend: &CpuBackend,
        budget: &Budget,
        cfg: TrainerConfig,
        b1: (&Tensor, &Tensor),
        b2: (&Tensor, &Tensor),
        make_opt: impl Fn(&ParamStore) -> O,
    ) {
        let mut store1 = ParamStore::new();
        let l1 = Linear::new("fc", 4, 4, false, 11, budget, &mut store1).unwrap();
        let mut trainer1 = Trainer::new(backend.clone(), make_opt(&store1), cfg).unwrap();

        for _ in 0..3 {
            trainer1
                .step(&[b1], |t, (x, y)| {
                    let xv = t.frozen_leaf((*x).clone())?;
                    let yv = t.frozen_leaf((*y).clone())?;
                    let pred = l1.forward(t, xv)?;
                    t.mse_loss(pred, yv)
                })
                .unwrap();
        }

        let dir = unique_temp_dir(label);
        trainer1.save_checkpoint_dir(&store1, &dir).unwrap();
        assert!(dir.join(MODEL_FILE).is_file());
        assert!(dir.join(OPTIM_FILE).is_file());
        assert!(dir.join(STATE_FILE).is_file());

        // Step once more and overwrite the existing ojas-nn checkpoint dir.
        trainer1
            .step(&[b1], |t, (x, y)| {
                let xv = t.frozen_leaf((*x).clone())?;
                let yv = t.frozen_leaf((*y).clone())?;
                let pred = l1.forward(t, xv)?;
                t.mse_loss(pred, yv)
            })
            .unwrap();
        trainer1.save_checkpoint_dir(&store1, &dir).unwrap();
        assert_eq!(trainer1.optimizer().step_count(), 4);

        // Fresh store + optimizer + trainer with different seed.
        let mut store2 = ParamStore::new();
        let l2 = Linear::new("fc", 4, 4, false, 999, budget, &mut store2).unwrap();
        let mut trainer2 = Trainer::new(backend.clone(), make_opt(&store2), cfg).unwrap();
        trainer2
            .resume_checkpoint_dir(&store2, &dir, budget)
            .unwrap();

        assert_eq!(
            trainer2.optimizer().step_count(),
            4,
            "{label}: step mismatch"
        );
        assert_eq!(
            f32_bits(&l1.weight.tensor()),
            f32_bits(&l2.weight.tensor()),
            "{label}: resumed weights differ"
        );
        assert_eq!(
            trainer2.optimizer().lr().to_bits(),
            cfg.lr_schedule.lr_at(4).to_bits(),
            "{label}: resumed next-step lr mismatch"
        );

        // Run one more step on both trainers and verify bit-identical report and weights.
        let r1 = trainer1
            .step(&[b2], |t, (x, y)| {
                let xv = t.frozen_leaf((*x).clone())?;
                let yv = t.frozen_leaf((*y).clone())?;
                let pred = l1.forward(t, xv)?;
                t.mse_loss(pred, yv)
            })
            .unwrap();
        let r2 = trainer2
            .step(&[b2], |t, (x, y)| {
                let xv = t.frozen_leaf((*x).clone())?;
                let yv = t.frozen_leaf((*y).clone())?;
                let pred = l2.forward(t, xv)?;
                t.mse_loss(pred, yv)
            })
            .unwrap();

        assert_eq!(r1.step, r2.step, "{label}: post-resume step");
        assert_eq!(r1.lr.to_bits(), r2.lr.to_bits(), "{label}: post-resume lr");
        assert_eq!(
            r1.loss.to_bits(),
            r2.loss.to_bits(),
            "{label}: post-resume loss"
        );
        assert_eq!(
            f32_bits(&l1.weight.tensor()),
            f32_bits(&l2.weight.tensor()),
            "{label}: post-resume weights diverge (optimizer state mismatch)"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    check_optimizer_roundtrip(
        "ckpt_adamw",
        &backend,
        &budget,
        cfg,
        (&x1, &y1),
        (&x2, &y2),
        |store| {
            AdamW::new(
                &backend,
                store.trainable(),
                AdamWConfig::nanolab(2e-2, 1e-2),
                &budget,
            )
            .unwrap()
        },
    );

    check_optimizer_roundtrip(
        "ckpt_sgd_plain",
        &backend,
        &budget,
        cfg,
        (&x1, &y1),
        (&x2, &y2),
        |store| Sgd::new(&backend, store.trainable(), SgdConfig::new(2e-2), &budget).unwrap(),
    );

    check_optimizer_roundtrip(
        "ckpt_sgd_momentum",
        &backend,
        &budget,
        cfg,
        (&x1, &y1),
        (&x2, &y2),
        |store| {
            Sgd::new(
                &backend,
                store.trainable(),
                SgdConfig {
                    lr: 2e-2,
                    momentum: 0.9,
                    weight_decay: 1e-3,
                    nesterov: true,
                },
                &budget,
            )
            .unwrap()
        },
    );

    check_optimizer_roundtrip(
        "ckpt_muon",
        &backend,
        &budget,
        cfg,
        (&x1, &y1),
        (&x2, &y2),
        |store| {
            let mut mcfg = MuonNs5Config::nanolab_default();
            mcfg.lr = 2e-2;
            Muon::new(&backend, store.trainable(), mcfg, &budget).unwrap()
        },
    );
}

#[test]
fn checkpoint_crash_recovery_corruption_and_dir_guard() {
    let (budget, backend) = exact_cpu(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let l = Linear::new("fc", 4, 3, true, 7, &budget, &mut store).unwrap();
    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let cfg = TrainerConfig::new(1e-2);
    let mut trainer = Trainer::new(backend.clone(), opt, cfg).unwrap();

    let x = Tensor::randn_seeded(&[2, 4], 401, 0, &budget).unwrap();
    let y = Tensor::randn_seeded(&[2, 3], 401, 1, &budget).unwrap();
    trainer
        .step(&[(&x, &y)], |t, (inp, tgt)| {
            let iv = t.frozen_leaf((*inp).clone())?;
            let tv = t.frozen_leaf((*tgt).clone())?;
            let pred = l.forward(t, iv)?;
            t.mse_loss(pred, tv)
        })
        .unwrap();

    let dir = unique_temp_dir("crash_recovery");
    trainer.save_checkpoint_dir(&store, &dir).unwrap();

    // 1. Simulate interrupted directory swap: move target to a backup name
    //    `.{name}.{pid}.{seq}.old` and verify resume_checkpoint_dir recovers it.
    let parent = dir.parent().unwrap();
    let name = dir.file_name().unwrap().to_str().unwrap();
    let backup = parent.join(format!(".{name}.99999.1.old"));
    std::fs::rename(&dir, &backup).unwrap();
    assert!(!dir.exists());

    let mut store_rec = ParamStore::new();
    let l_rec = Linear::new("fc", 4, 3, true, 55, &budget, &mut store_rec).unwrap();
    let opt_rec = AdamW::new(
        &backend,
        store_rec.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer_rec = Trainer::new(backend.clone(), opt_rec, cfg).unwrap();
    trainer_rec
        .resume_checkpoint_dir(&store_rec, &dir, &budget)
        .unwrap();
    assert!(dir.exists());
    assert!(!backup.exists());
    assert_eq!(trainer_rec.optimizer().step_count(), 1);
    assert_eq!(
        f32_bits(&l.weight.tensor()),
        f32_bits(&l_rec.weight.tensor())
    );

    // 2. Corrupt optim.safetensors (wrong optimizer kind) while model.safetensors
    //    is valid: resume must fail and leave BOTH store and optimizer untouched.
    let mut store_keep = ParamStore::new();
    let l_keep = Linear::new("fc", 4, 3, true, 777, &budget, &mut store_keep).unwrap();
    let opt_keep = AdamW::new(
        &backend,
        store_keep.trainable(),
        AdamWConfig::nanolab(1e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer_keep = Trainer::new(backend.clone(), opt_keep, cfg).unwrap();
    let w_before = f32_bits(&l_keep.weight.tensor());
    let b_before = f32_bits(&l_keep.bias.as_ref().unwrap().tensor());

    let bad_dir = unique_temp_dir("corrupt_optim");
    trainer.save_checkpoint_dir(&store, &bad_dir).unwrap();
    write_safetensors(
        &bad_dir.join(OPTIM_FILE),
        &[],
        &[
            ("optimizer", "sgd"),
            ("step", "1"),
            ("has_momentum", "false"),
        ],
    )
    .unwrap();
    let err = trainer_keep
        .resume_checkpoint_dir(&store_keep, &bad_dir, &budget)
        .unwrap_err();
    assert!(matches!(err, OjasError::OutOfRange { .. }));
    assert_eq!(trainer_keep.optimizer().step_count(), 0);
    assert_eq!(w_before, f32_bits(&l_keep.weight.tensor()));
    assert_eq!(b_before, f32_bits(&l_keep.bias.as_ref().unwrap().tensor()));

    // 3. Corrupt optim.safetensors with NaN moment: must fail with NonFinite
    //    and leave parameters & optimizer untouched.
    let nan_bytes: Vec<u8> = vec![f32::NAN; 12]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let ok_bias_bytes: Vec<u8> = vec![0.0f32; 3]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    write_safetensors(
        &bad_dir.join(OPTIM_FILE),
        &[
            TensorOut {
                name: "fc.weight.adam_m",
                dtype: StDtype::F32,
                shape: &[3, 4],
                data: &nan_bytes,
            },
            TensorOut {
                name: "fc.weight.adam_v",
                dtype: StDtype::F32,
                shape: &[3, 4],
                data: &nan_bytes,
            },
            TensorOut {
                name: "fc.bias.adam_m",
                dtype: StDtype::F32,
                shape: &[3],
                data: &ok_bias_bytes,
            },
            TensorOut {
                name: "fc.bias.adam_v",
                dtype: StDtype::F32,
                shape: &[3],
                data: &ok_bias_bytes,
            },
        ],
        &[("optimizer", "adamw"), ("step", "1")],
    )
    .unwrap();
    let err_nan = trainer_keep
        .resume_checkpoint_dir(&store_keep, &bad_dir, &budget)
        .unwrap_err();
    assert!(matches!(err_nan, OjasError::NonFinite { .. }));
    assert_eq!(trainer_keep.optimizer().step_count(), 0);
    assert_eq!(w_before, f32_bits(&l_keep.weight.tensor()));
    assert_eq!(b_before, f32_bits(&l_keep.bias.as_ref().unwrap().tensor()));

    // 4. Refuse to overwrite non-empty unrelated directory and leave it intact.
    let unrelated = unique_temp_dir("unrelated_dir");
    std::fs::create_dir_all(&unrelated).unwrap();
    let note = unrelated.join("notes.txt");
    std::fs::write(&note, b"do not delete me").unwrap();
    let err_guard = trainer.save_checkpoint_dir(&store, &unrelated).unwrap_err();
    assert!(matches!(err_guard, OjasError::OutOfRange { .. }));
    assert_eq!(std::fs::read(&note).unwrap(), b"do not delete me");

    // 5. Refuse to overwrite a directory with a non-ojas-nn state.ojck (e.g. ojas-train-v1).
    let foreign = unique_temp_dir("foreign_ckpt");
    std::fs::create_dir_all(&foreign).unwrap();
    let foreign_state = CheckpointV1 {
        config: br#"{"format":"ojas-train-v1"}"#.to_vec(),
        tokenizer_hash: [0; 32],
        git_sha: [0; 20],
        weights: Vec::new(),
        optimizer: OptimizerCheckpoint::default(),
        step: 1,
        rng_state: Vec::new(),
        data_cursor: DataCursor::default(),
        shard_digest: None,
    };
    write_checkpoint(&foreign.join(STATE_FILE), &foreign_state).unwrap();
    let err_foreign = trainer.save_checkpoint_dir(&store, &foreign).unwrap_err();
    assert!(matches!(err_foreign, OjasError::OutOfRange { .. }));
    assert!(foreign.join(STATE_FILE).is_file());

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&bad_dir);
    let _ = std::fs::remove_dir_all(&unrelated);
    let _ = std::fs::remove_dir_all(&foreign);
}

#[test]
fn param_store_bf16_f16_and_non_strict_loading() {
    let (budget, backend) = exact_cpu(32 * 1024 * 1024);
    let dir = unique_temp_dir("bf16_f16_non_strict");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("pretrained.safetensors");

    let bf16_src = vec![1.0f32, -2.5, 0.25, 3.5, -0.5, 4.0];
    let f16_src = vec![0.5f32, -1.25];
    let extra_src = vec![9.0f32, 8.0];
    let bf16_bytes = encode_f32_as(StDtype::BF16, &bf16_src).unwrap();
    let f16_bytes = encode_f32_as(StDtype::F16, &f16_src).unwrap();
    let extra_bytes = encode_f32_as(StDtype::F32, &extra_src).unwrap();

    write_safetensors(
        &path,
        &[
            TensorOut {
                name: "backbone.weight",
                dtype: StDtype::BF16,
                shape: &[2, 3],
                data: &bf16_bytes,
            },
            TensorOut {
                name: "backbone.bias",
                dtype: StDtype::F16,
                shape: &[2],
                data: &f16_bytes,
            },
            TensorOut {
                name: "unused.extra",
                dtype: StDtype::F32,
                shape: &[2],
                data: &extra_bytes,
            },
        ],
        &[],
    )
    .unwrap();

    // 1. Strict load succeeds when all registered keys exist (even with BF16/F16 dtypes).
    let mut strict_store = ParamStore::new();
    let bw = Linear::new("backbone", 3, 2, true, 1, &budget, &mut strict_store).unwrap();
    strict_store
        .load_safetensors(&backend, &path, &budget)
        .unwrap();
    assert_eq!(bw.weight.tensor().to_f32_vec().unwrap(), bf16_src);
    assert_eq!(
        bw.bias.as_ref().unwrap().tensor().to_f32_vec().unwrap(),
        f16_src
    );

    // 2. Non-strict load populates matching keys, keeps newly initialized head,
    //    and reports missing and unexpected keys.
    let mut partial_store = ParamStore::new();
    let backbone = Linear::new("backbone", 3, 2, true, 2, &budget, &mut partial_store).unwrap();
    let head = Linear::new("head", 2, 4, false, 3, &budget, &mut partial_store).unwrap();
    let head_before = f32_bits(&head.weight.tensor());

    let report = partial_store
        .load_safetensors_non_strict(&backend, &path, &budget)
        .unwrap();
    assert_eq!(
        report,
        LoadReport {
            missing_keys: vec!["head.weight".to_string()],
            unexpected_keys: vec!["unused.extra".to_string()],
        }
    );
    assert_eq!(backbone.weight.tensor().to_f32_vec().unwrap(), bf16_src);
    assert_eq!(
        backbone
            .bias
            .as_ref()
            .unwrap()
            .tensor()
            .to_f32_vec()
            .unwrap(),
        f16_src
    );
    assert_eq!(head_before, f32_bits(&head.weight.tensor()));

    // 3. All-or-nothing refusal on shape mismatch in non-strict mode leaves
    //    earlier matching keys untouched.
    let mut bad_store = ParamStore::new();
    let ok_w = bad_store
        .register(
            "backbone.weight",
            Tensor::zeros(&[2, 3], DType::F32, &budget).unwrap(),
        )
        .unwrap();
    let _bad_b = bad_store
        .register(
            "backbone.bias",
            Tensor::zeros(&[5], DType::F32, &budget).unwrap(),
        )
        .unwrap();
    let ok_before = f32_bits(&ok_w.tensor());
    let err = bad_store
        .load_safetensors_non_strict(&backend, &path, &budget)
        .unwrap_err();
    assert!(matches!(err, OjasError::Shape { .. }));
    assert_eq!(ok_before, f32_bits(&ok_w.tensor()));

    // 4. Budget exhaustion during BF16 widening refuses with CapacityExceeded
    //    and leaves parameters untouched.
    let tiny_budget = Budget::new(16);
    let mut tight_store = ParamStore::new();
    let tw = tight_store
        .register(
            "backbone.weight",
            Tensor::zeros(&[2, 3], DType::F32, &budget).unwrap(),
        )
        .unwrap();
    let tw_before = f32_bits(&tw.tensor());
    let err_cap = tight_store
        .load_safetensors_non_strict(&backend, &path, &tiny_budget)
        .unwrap_err();
    assert!(matches!(err_cap, OjasError::CapacityExceeded { .. }));
    assert_eq!(tw_before, f32_bits(&tw.tensor()));

    let _ = std::fs::remove_dir_all(&dir);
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
    check_grads_finite_calls: AtomicUsize,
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
}

impl BackendOptim for MockGpuBackend {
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
        let scale = ojas_core::backend_contract::clip_scale(max_norm, norm)?;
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
        ojas_core::backend_contract::adamw_step_batch_via_scale_grad(
            self, entries, step, grad_scale,
        )
    }
    fn check_grads_finite(&self, grads: &[&Tensor], max_abs: Option<f32>) -> Result<(), OjasError> {
        self.counters
            .check_grads_finite_calls
            .fetch_add(1, Ordering::SeqCst);
        let host_grads: Vec<Tensor> = grads
            .iter()
            .map(|g| self.host_of("check_grads_finite", g))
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
        let finite_before = gpu
            .counters()
            .check_grads_finite_calls
            .load(Ordering::SeqCst);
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
            gpu.counters()
                .check_grads_finite_calls
                .load(Ordering::SeqCst),
            finite_before + 2,
            "AdamW must validate finiteness via check_grads_finite"
        );
        assert_eq!(
            gpu.counters().adamw_step_batch_calls.load(Ordering::SeqCst),
            batch_before + 2,
            "AdamW must dispatch updates through adamw_step_batch"
        );
        assert_eq!(
            gpu.counters().sync_calls.load(Ordering::SeqCst),
            syncs_before,
            "AdamW must not perform redundant syncs"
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
    let finite_before = gpu
        .counters()
        .check_grads_finite_calls
        .load(Ordering::SeqCst);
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
        gpu.counters()
            .check_grads_finite_calls
            .load(Ordering::SeqCst),
        finite_before,
        "Trainer::step with max_grad_norm <= GRAD_ABS_LIMIT must skip duplicate check_grads_finite"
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
