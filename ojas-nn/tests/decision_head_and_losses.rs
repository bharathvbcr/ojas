#![forbid(unsafe_code)]

use ojas_autograd::{central_diff, gradients_match, Tape};
use ojas_core::{AdamWConfig, Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    binary_focal_loss_with_logits, binary_margin_loss, extract_grads, AdamW, BinaryDecisionHead,
    Eval, FocalLossConfig, LrSchedule, MarginLossConfig, Module, ParamStore, Trainer,
    TrainerConfig,
};

fn exact_cpu(bytes: u64) -> (Budget, CpuBackend) {
    let budget = Budget::new(bytes);
    let backend = CpuBackend::with_threads(budget.clone(), 2).unwrap();
    (budget, backend)
}

#[test]
fn binary_decision_head_tape_and_eval_bit_equal_and_param_store() {
    let (budget, backend) = exact_cpu(16 * 1024 * 1024);
    let mut store = ParamStore::new();

    let head =
        BinaryDecisionHead::new("readout", 6, true, Some(0.25), 17, &budget, &mut store).unwrap();
    assert_eq!(head.in_features(), 6);
    assert!(head.is_training());
    assert_eq!(store.len(), 2);
    assert!(store.get("readout.weight").is_some());
    assert!(store.get("readout.bias").is_some());
    assert_eq!(store.get("readout.weight").unwrap().shape(), &[1, 6]);
    assert_eq!(store.get("readout.bias").unwrap().shape(), &[1]);

    // Switch head to eval mode so Tape and Eval produce bit-identical logits.
    head.eval();
    assert!(!head.is_training());

    let x = Tensor::randn_seeded(&[4, 6], 99, 0, &budget).unwrap();
    let mut eval = Eval::new(backend.clone());
    let eval_logits = head.forward(&mut eval, x.clone()).unwrap();
    assert_eq!(eval_logits.shape(), &[4, 1]);

    let mut tape = Tape::new(backend.clone());
    let x_var = tape.frozen_leaf(x.clone()).unwrap();
    let tape_var = head.forward(&mut tape, x_var).unwrap();
    let tape_logits = tape.value(tape_var).unwrap().to_f32_vec().unwrap();
    let eval_vec = eval_logits.to_f32_vec().unwrap();

    assert_eq!(
        tape_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        eval_vec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "BinaryDecisionHead Tape and Eval outputs must be bit-identical"
    );

    // Without bias, only the weight parameter is registered.
    let mut store_no_bias = ParamStore::new();
    let head_no_bias =
        BinaryDecisionHead::new("nobias", 6, false, None, 23, &budget, &mut store_no_bias).unwrap();
    assert_eq!(store_no_bias.len(), 1);
    assert!(store_no_bias.get("nobias.bias").is_none());

    let mut eval2 = Eval::new(backend.clone());
    let out_eval = head_no_bias.forward(&mut eval2, x.clone()).unwrap();
    let mut tape2 = Tape::new(backend);
    let xv = tape2.frozen_leaf(x).unwrap();
    let tv = head_no_bias.forward(&mut tape2, xv).unwrap();
    assert_eq!(
        tape2
            .value(tv)
            .unwrap()
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        out_eval
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn binary_decision_head_enforces_budget_and_validates_args() {
    // 16 bytes is too small for a [1, 8] f32 weight (32 bytes).
    let tiny_budget = Budget::new(16);
    let mut store = ParamStore::new();
    let err =
        BinaryDecisionHead::new("tight", 8, false, None, 1, &tiny_budget, &mut store).unwrap_err();
    assert!(matches!(err, OjasError::CapacityExceeded { .. }));

    let budget = Budget::new(1024 * 1024);
    let mut store2 = ParamStore::new();
    assert!(matches!(
        BinaryDecisionHead::new("zero", 0, true, None, 1, &budget, &mut store2),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        BinaryDecisionHead::new("bad_drop", 4, true, Some(1.0), 1, &budget, &mut store2),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        BinaryDecisionHead::new("nan_drop", 4, true, Some(f32::NAN), 1, &budget, &mut store2),
        Err(OjasError::NonFinite { .. })
    ));
}

#[test]
fn binary_decision_head_trains_with_trainer_and_focal_loss() {
    let (budget, backend) = exact_cpu(16 * 1024 * 1024);
    let mut store = ParamStore::new();
    let head = BinaryDecisionHead::new("clf", 4, true, Some(0.1), 7, &budget, &mut store).unwrap();

    let x = Tensor::from_f32(
        &[
            1.2, 0.8, -0.5, 0.3, //
            -1.0, -0.7, 0.6, -0.2, //
            0.9, 1.1, -0.3, 0.4, //
            -0.8, -1.2, 0.4, -0.5,
        ],
        &[4, 4],
        &budget,
    )
    .unwrap();
    let y = Tensor::from_f32(&[1.0, 0.0, 1.0, 0.0], &[4, 1], &budget).unwrap();

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(5e-2, 0.0),
        &budget,
    )
    .unwrap();
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(1.0),
        lr_schedule: LrSchedule::Constant(5e-2),
    };
    let mut trainer = Trainer::new(backend, opt, cfg).unwrap();
    let focal_cfg = FocalLossConfig::new(Some(0.25), 2.0).unwrap();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..8 {
        let report = trainer
            .step(&[(&x, &y)], |tape, (bx, by)| {
                let x_var = tape.frozen_leaf((*bx).clone())?;
                let y_var = tape.frozen_leaf((*by).clone())?;
                let logits = head.forward(tape, x_var)?;
                binary_focal_loss_with_logits(tape, &logits, &y_var, focal_cfg)
            })
            .unwrap();
        assert!(report.loss.is_finite());
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }
    assert!(
        last_loss < first_loss,
        "focal loss should decrease during training: first={first_loss}, last={last_loss}"
    );
}

#[test]
fn focal_and_margin_losses_tape_eval_parity_and_analytical_checks() {
    let (budget, backend) = exact_cpu(16 * 1024 * 1024);
    let logits_data = [0.8f32, -0.4, 1.5, -1.2];
    let targets_data = [1.0f32, 0.0, 0.0, 1.0];
    let logits = Tensor::from_f32(&logits_data, &[4, 1], &budget).unwrap();
    let targets = Tensor::from_f32(&targets_data, &[4, 1], &budget).unwrap();

    // 1. Focal loss with gamma=0, alpha=None equals bce_with_logits.
    let mut eval = Eval::new(backend.clone());
    let focal_bce = binary_focal_loss_with_logits(
        &mut eval,
        &logits,
        &targets,
        FocalLossConfig::new(None, 0.0).unwrap(),
    )
    .unwrap()
    .to_f32_vec()
    .unwrap();
    let mut tape = Tape::new(backend.clone());
    let lv = tape.frozen_leaf(logits.clone()).unwrap();
    let tv = tape.frozen_leaf(targets.clone()).unwrap();
    let bce_var = tape.bce_with_logits(lv, tv).unwrap();
    let bce_val = tape.value(bce_var).unwrap().to_f32_vec().unwrap();
    assert_eq!(focal_bce[0].to_bits(), bce_val[0].to_bits());

    // 2. Focal loss with alpha=0.25, gamma=2.0 matches Tape, Eval, and analytical f64 formula.
    let focal_cfg = FocalLossConfig::new(Some(0.25), 2.0).unwrap();
    let focal_eval = binary_focal_loss_with_logits(&mut eval, &logits, &targets, focal_cfg)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let focal_var = binary_focal_loss_with_logits(&mut tape, &lv, &tv, focal_cfg).unwrap();
    let focal_tape = tape.value(focal_var).unwrap().to_f32_vec().unwrap();
    assert_eq!(focal_eval[0].to_bits(), focal_tape[0].to_bits());

    let expected_focal: f64 = logits_data
        .iter()
        .zip(targets_data.iter())
        .map(|(&z, &y)| {
            let p = 1.0 / (1.0 + (-f64::from(z)).exp());
            let pt = if y > 0.5 { p } else { 1.0 - p };
            let alpha_t = if y > 0.5 { 0.25 } else { 0.75 };
            alpha_t * (1.0 - pt).powf(2.0) * (-pt.ln())
        })
        .sum::<f64>()
        / logits_data.len() as f64;
    assert!(
        (f64::from(focal_eval[0]) - expected_focal).abs() < 1e-6,
        "focal got {} expected {}",
        focal_eval[0],
        expected_focal
    );

    // 3. Linear and squared margin loss match Tape, Eval, and analytical f64 formula.
    for squared in [false, true] {
        let m_cfg = MarginLossConfig::new(1.0, squared).unwrap();
        let m_eval = binary_margin_loss(&mut eval, &logits, &targets, m_cfg)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let m_var = binary_margin_loss(&mut tape, &lv, &tv, m_cfg).unwrap();
        let m_tape = tape.value(m_var).unwrap().to_f32_vec().unwrap();
        assert_eq!(m_eval[0].to_bits(), m_tape[0].to_bits());

        let expected_margin: f64 = logits_data
            .iter()
            .zip(targets_data.iter())
            .map(|(&z, &y)| {
                let t = 2.0 * f64::from(y) - 1.0;
                let h = (1.0 - t * f64::from(z)).max(0.0);
                if squared {
                    h * h
                } else {
                    h
                }
            })
            .sum::<f64>()
            / logits_data.len() as f64;
        assert!(
            (f64::from(m_eval[0]) - expected_margin).abs() < 1e-6,
            "margin(squared={squared}) got {} expected {}",
            m_eval[0],
            expected_margin
        );
    }
}

#[test]
fn binary_decision_head_and_focal_loss_gradcheck() {
    let (budget, backend) = exact_cpu(16 * 1024 * 1024);
    let x_data = [
        0.5f32, -0.3, 0.8, //
        -0.4, 0.9, -0.2, //
        0.7, 0.1, -0.6,
    ];
    let y_data = [1.0f32, 0.0, 1.0];
    let x = Tensor::from_f32(&x_data, &[3, 3], &budget).unwrap();
    let y = Tensor::from_f32(&y_data, &[3, 1], &budget).unwrap();
    let focal_cfg = FocalLossConfig::new(Some(0.3), 1.5).unwrap();

    let mut store = ParamStore::new();
    let head = BinaryDecisionHead::new("gc_focal", 3, true, None, 11, &budget, &mut store).unwrap();

    let mut tape = Tape::new(backend.clone());
    let x_var = tape.frozen_leaf(x.clone()).unwrap();
    let y_var = tape.frozen_leaf(y.clone()).unwrap();
    let logits = head.forward(&mut tape, x_var).unwrap();
    let loss = binary_focal_loss_with_logits(&mut tape, &logits, &y_var, focal_cfg).unwrap();
    tape.backward(loss).unwrap();

    let grads = extract_grads(
        &mut tape,
        &[
            head.projection.weight.clone(),
            head.projection.bias.clone().unwrap(),
        ],
    )
    .unwrap();
    let dw = grads[0].as_ref().unwrap().to_f32_vec().unwrap();
    let db = grads[1].as_ref().unwrap().to_f32_vec().unwrap();

    let w0: Vec<f64> = head
        .projection
        .weight
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();
    let b0: Vec<f64> = head
        .projection
        .bias
        .as_ref()
        .unwrap()
        .tensor()
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();

    let eval_f64 = |w: &[f64], b: f64| -> f64 {
        let mut sum = 0.0;
        for row in 0..3 {
            let z = b
                + f64::from(x_data[row * 3]) * w[0]
                + f64::from(x_data[row * 3 + 1]) * w[1]
                + f64::from(x_data[row * 3 + 2]) * w[2];
            let p = 1.0 / (1.0 + (-z).exp());
            let target = f64::from(y_data[row]);
            let pt = target * p + (1.0 - target) * (1.0 - p);
            let alpha_t = target * 0.3 + (1.0 - target) * 0.7;
            sum += alpha_t * (1.0 - pt).powf(1.5) * (-pt.ln());
        }
        sum / 3.0
    };

    let num_dw = central_diff(&w0, 1e-6, |w| Ok(eval_f64(w, b0[0]))).unwrap();
    let num_db = central_diff(&b0, 1e-6, |b| Ok(eval_f64(&w0, b[0]))).unwrap();

    gradients_match(&dw, &num_dw, 1e-4, 1e-4).unwrap();
    gradients_match(&db, &num_db, 1e-4, 1e-4).unwrap();
}

#[test]
fn binary_decision_head_and_margin_loss_gradcheck() {
    let (budget, backend) = exact_cpu(16 * 1024 * 1024);
    let x_data = [
        0.4f32, -0.2, 0.3, //
        -0.3, 0.5, -0.1, //
        0.2, 0.3, -0.4,
    ];
    let y_data = [1.0f32, 0.0, 1.0];
    let x = Tensor::from_f32(&x_data, &[3, 3], &budget).unwrap();
    let y = Tensor::from_f32(&y_data, &[3, 1], &budget).unwrap();

    for squared in [false, true] {
        let margin_cfg = MarginLossConfig::new(1.5, squared).unwrap();
        let mut store = ParamStore::new();
        let head =
            BinaryDecisionHead::new("gc_margin", 3, true, None, 29, &budget, &mut store).unwrap();

        let mut tape = Tape::new(backend.clone());
        let x_var = tape.frozen_leaf(x.clone()).unwrap();
        let y_var = tape.frozen_leaf(y.clone()).unwrap();
        let logits = head.forward(&mut tape, x_var).unwrap();
        let loss = binary_margin_loss(&mut tape, &logits, &y_var, margin_cfg).unwrap();
        tape.backward(loss).unwrap();

        let grads = extract_grads(
            &mut tape,
            &[
                head.projection.weight.clone(),
                head.projection.bias.clone().unwrap(),
            ],
        )
        .unwrap();
        let dw = grads[0].as_ref().unwrap().to_f32_vec().unwrap();
        let db = grads[1].as_ref().unwrap().to_f32_vec().unwrap();

        let w0: Vec<f64> = head
            .projection
            .weight
            .tensor()
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let b0: Vec<f64> = head
            .projection
            .bias
            .as_ref()
            .unwrap()
            .tensor()
            .to_f32_vec()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();

        let eval_f64 = |w: &[f64], b: f64| -> f64 {
            let mut sum = 0.0;
            for row in 0..3 {
                let z = b
                    + f64::from(x_data[row * 3]) * w[0]
                    + f64::from(x_data[row * 3 + 1]) * w[1]
                    + f64::from(x_data[row * 3 + 2]) * w[2];
                let t = 2.0 * f64::from(y_data[row]) - 1.0;
                let h = (1.5 - t * z).max(0.0);
                sum += if squared { h * h } else { h };
            }
            sum / 3.0
        };

        let num_dw = central_diff(&w0, 1e-6, |w| Ok(eval_f64(w, b0[0]))).unwrap();
        let num_db = central_diff(&b0, 1e-6, |b| Ok(eval_f64(&w0, b[0]))).unwrap();

        gradients_match(&dw, &num_dw, 1e-4, 1e-4).unwrap();
        gradients_match(&db, &num_db, 1e-4, 1e-4).unwrap();
    }
}

#[test]
fn loss_builders_reject_invalid_hyperparameters_and_inputs() {
    let (budget, backend) = exact_cpu(8 * 1024 * 1024);
    let mut eval = Eval::new(backend);

    // Invalid FocalLossConfig values.
    assert!(matches!(
        FocalLossConfig::new(Some(0.5), -0.1),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        FocalLossConfig::new(Some(0.5), f32::NAN),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        FocalLossConfig::new(Some(-0.1), 2.0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        FocalLossConfig::new(Some(1.1), 2.0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        FocalLossConfig::new(Some(f32::INFINITY), 2.0),
        Err(OjasError::NonFinite { .. })
    ));

    // Invalid MarginLossConfig values.
    assert!(matches!(
        MarginLossConfig::new(0.0, false),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        MarginLossConfig::new(-1.0, true),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        MarginLossConfig::new(f32::NAN, false),
        Err(OjasError::NonFinite { .. })
    ));

    // Mismatched shapes.
    let logits_a = Tensor::from_f32(&[0.5, -0.5], &[2, 1], &budget).unwrap();
    let targets_b = Tensor::from_f32(&[1.0, 0.0, 1.0], &[3, 1], &budget).unwrap();
    assert!(matches!(
        binary_focal_loss_with_logits(&mut eval, &logits_a, &targets_b, FocalLossConfig::default()),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        binary_margin_loss(
            &mut eval,
            &logits_a,
            &targets_b,
            MarginLossConfig::default()
        ),
        Err(OjasError::Shape { .. })
    ));

    // Non-finite logits.
    let nan_logits = Tensor::from_f32(&[f32::NAN, 0.5], &[2, 1], &budget).unwrap();
    let inf_logits = Tensor::from_f32(&[f32::INFINITY, 0.5], &[2, 1], &budget).unwrap();
    let targets_ok = Tensor::from_f32(&[1.0, 0.0], &[2, 1], &budget).unwrap();
    assert!(matches!(
        binary_focal_loss_with_logits(
            &mut eval,
            &nan_logits,
            &targets_ok,
            FocalLossConfig::default()
        ),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        binary_margin_loss(
            &mut eval,
            &inf_logits,
            &targets_ok,
            MarginLossConfig::default()
        ),
        Err(OjasError::NonFinite { .. })
    ));
}
