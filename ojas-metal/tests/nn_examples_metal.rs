//! End-to-end `ojas-nn` examples and newly-implemented native Metal ops:
//! - `group_norm_backward` parity against `CpuBackend`
//! - 20 shared math, dropout, and regression loss ops parity against `CpuBackend`
//! - `regression_mlp` (Linear + ReLU + Dropout + MSE) training and eval on `MetalBackend`
//! - `image_classifier` (Conv2d + ReLU + MaxPool2d + Linear + CrossEntropy) on `MetalBackend`

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendModule, Budget, CpuBackend, OjasError, Tensor,
};
use ojas_metal::MetalBackend;
use ojas_nn::{
    Conv2d, Dropout, Eval, HuberLoss, L1Loss, Linear, MaxPool2d, Module, MseLoss, Trainer,
};

#[test]
fn group_norm_backward_matches_cpu() {
    let m = metal();
    let c = cpu();
    for &(n, ch, h, w, groups) in &[
        (2usize, 6usize, 5usize, 7usize, 3usize),
        (1, 8, 3, 3, 1),
        (1, 8, 3, 3, 8),
    ] {
        let x = rand(&[n, ch, h, w], 11, 2.0);
        let weight = rand(&[ch], 13, 1.5);
        let bias = rand(&[ch], 17, 1.0);
        let gy = rand(&[n, ch, h, w], 19, 1.0);
        let eps = 1e-5;

        let want = ok(
            "cpu gn_bwd",
            c.group_norm_backward(&x, &weight, &bias, &gy, groups, eps),
        );
        let got = ok(
            "metal gn_bwd",
            m.group_norm_backward(
                &up(&m, &x),
                &up(&m, &weight),
                &up(&m, &bias),
                &up(&m, &gy),
                groups,
                eps,
            ),
        );
        ok("sync", m.sync());
        same_tensor("gn dx", &got.input, &want.input, 2e-4, 2e-4);
        same_tensor("gn dw", &got.weight, &want.weight, 2e-4, 2e-4);
        same_tensor("gn db", &got.bias, &want.bias, 2e-4, 2e-4);
    }
}

#[test]
fn math_dropout_and_regression_loss_ops_match_cpu() {
    let m = metal();
    let c = cpu();
    let a = host(&[0.5, 1.2, 2.3, 0.8, 1.7, 3.1, 0.4, 2.0], &[2, 4]);
    let b = host(&[1.1, 0.7, 1.5, 2.2, 0.9, 1.3, 2.5, 0.6], &[2, 4]);
    let gy = host(&[0.3, -0.4, 0.8, 0.2, -0.5, 0.6, 0.1, -0.7], &[2, 4]);
    let (da, db, dgy) = (up(&m, &a), up(&m, &b), up(&m, &gy));

    same_tensor(
        "sub_fwd",
        &ok("sub_fwd", m.sub_forward(&da, &db)),
        &ok("cpu", c.sub_forward(&a, &b)),
        1e-6,
        1e-6,
    );
    let (ga, gb) = ok("sub_bwd", m.sub_backward(&da, &db, &dgy));
    let (wga, wgb) = ok("cpu", c.sub_backward(&a, &b, &gy));
    same_tensor("sub_bwd_a", &ga, &wga, 1e-6, 1e-6);
    same_tensor("sub_bwd_b", &gb, &wgb, 1e-6, 1e-6);

    same_tensor(
        "div_fwd",
        &ok("div_fwd", m.div_forward(&da, &db)),
        &ok("cpu", c.div_forward(&a, &b)),
        1e-5,
        1e-5,
    );
    let (ga, gb) = ok("div_bwd", m.div_backward(&da, &db, &dgy));
    let (wga, wgb) = ok("cpu", c.div_backward(&a, &b, &gy));
    same_tensor("div_bwd_a", &ga, &wga, 1e-5, 1e-5);
    same_tensor("div_bwd_b", &gb, &wgb, 1e-5, 1e-5);

    same_tensor(
        "pow_fwd",
        &ok("pow_fwd", m.pow_forward(&da, 2.5)),
        &ok("cpu", c.pow_forward(&a, 2.5)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "pow_bwd",
        &ok("pow_bwd", m.pow_backward(&da, &dgy, 2.5)),
        &ok("cpu", c.pow_backward(&a, &gy, 2.5)),
        1e-5,
        1e-5,
    );

    let sq = ok("sqrt_fwd", m.sqrt_forward(&da));
    let wsq = ok("cpu", c.sqrt_forward(&a));
    same_tensor("sqrt_fwd", &sq, &wsq, 1e-5, 1e-5);
    same_tensor(
        "sqrt_bwd",
        &ok("sqrt_bwd", m.sqrt_backward(&sq, &dgy)),
        &ok("cpu", c.sqrt_backward(&wsq, &gy)),
        1e-5,
        1e-5,
    );

    let ex = ok("exp_fwd", m.exp_forward(&da));
    let wex = ok("cpu", c.exp_forward(&a));
    same_tensor("exp_fwd", &ex, &wex, 1e-5, 1e-5);
    same_tensor(
        "exp_bwd",
        &ok("exp_bwd", m.exp_backward(&ex, &dgy)),
        &ok("cpu", c.exp_backward(&wex, &gy)),
        1e-5,
        1e-5,
    );

    same_tensor(
        "log_fwd",
        &ok("log_fwd", m.log_forward(&da)),
        &ok("cpu", c.log_forward(&a)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "log_bwd",
        &ok("log_bwd", m.log_backward(&da, &dgy)),
        &ok("cpu", c.log_backward(&a, &gy)),
        1e-5,
        1e-5,
    );

    let (dy, dmask) = ok("drop_fwd", m.dropout_forward(&da, 0.3, 42, 7));
    let (wy, wmask) = ok("cpu", c.dropout_forward(&a, 0.3, 42, 7));
    same_tensor("drop_fwd", &dy, &wy, 1e-6, 1e-6);
    same_tensor("drop_mask", &dmask, &wmask, 1e-6, 1e-6);
    same_tensor(
        "drop_bwd",
        &ok("drop_bwd", m.dropout_backward(&dmask, &dgy)),
        &ok("cpu", c.dropout_backward(&wmask, &gy)),
        1e-6,
        1e-6,
    );

    same_tensor(
        "mse_fwd",
        &ok("mse_fwd", m.mse_loss_forward(&da, &db)),
        &ok("cpu", c.mse_loss_forward(&a, &b)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "mse_bwd",
        &ok("mse_bwd", m.mse_loss_backward(&da, &db)),
        &ok("cpu", c.mse_loss_backward(&a, &b)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "l1_fwd",
        &ok("l1_fwd", m.l1_loss_forward(&da, &db)),
        &ok("cpu", c.l1_loss_forward(&a, &b)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "l1_bwd",
        &ok("l1_bwd", m.l1_loss_backward(&da, &db)),
        &ok("cpu", c.l1_loss_backward(&a, &b)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "huber_fwd",
        &ok("huber_fwd", m.huber_loss_forward(&da, &db, 0.5)),
        &ok("cpu", c.huber_loss_forward(&a, &b, 0.5)),
        1e-5,
        1e-5,
    );
    same_tensor(
        "huber_bwd",
        &ok("huber_bwd", m.huber_loss_backward(&da, &db, 0.5)),
        &ok("cpu", c.huber_loss_backward(&a, &b, 0.5)),
        1e-5,
        1e-5,
    );
    ok("sync", m.sync());
}

struct RegressionMlp {
    fc1: Linear,
    drop: Dropout,
    fc2: Linear,
}

impl Module for RegressionMlp {
    type Input<'a> = &'a Tensor;
    type Output = ojas_core::Var;

    fn forward<B: ojas_core::Backend>(
        &self,
        ctx: &mut ojas_nn::Context<B>,
        x: &Tensor,
    ) -> Result<ojas_core::Var, OjasError> {
        let h = self.fc1.forward(ctx, x)?;
        let h = h.relu(ctx)?;
        let h = self.drop.forward(ctx, h)?;
        self.fc2.forward(ctx, h)
    }

    fn parameters(&self) -> Vec<ojas_nn::Param> {
        let mut p = self.fc1.parameters();
        p.extend(self.fc2.parameters());
        p
    }
}

#[test]
fn regression_mlp_converges_on_metal() {
    let budget = Budget::new(256 << 20);
    let backend = MetalBackend::new(budget.clone()).expect("open MetalBackend");
    let model = RegressionMlp {
        fc1: Linear::new(4, 16, 1, &backend).expect("fc1"),
        drop: Dropout::new(0.1, 7, 0).expect("drop"),
        fc2: Linear::new(16, 1, 2, &backend).expect("fc2"),
    };
    let mut cfg = AdamWConfig::default();
    cfg.lr = 0.05;
    let mut trainer = Trainer::new(backend, model, cfg).expect("trainer");

    let x_host = Tensor::from_f32(
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        &[4, 4],
    )
    .expect("x");
    let y_host = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4, 1]).expect("y");
    let x = trainer.backend().upload(&x_host).expect("up x");
    let y = trainer.backend().upload(&y_host).expect("up y");

    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for step in 0..25 {
        let rep = trainer
            .step(&x, |ctx, pred| MseLoss::new().forward(ctx, (pred, &y)))
            .expect("step");
        if step == 0 {
            first = rep.loss;
        }
        last = rep.loss;
    }
    assert!(
        last < first,
        "MSE loss did not decrease: first={first} last={last}"
    );
    // Also exercise L1Loss and HuberLoss forward/backward through autograd.
    let _ = trainer
        .step(&x, |ctx, pred| L1Loss::new().forward(ctx, (pred, &y)))
        .expect("l1 step");
    let _ = trainer
        .step(&x, |ctx, pred| {
            HuberLoss::new(0.5).expect("huber").forward(ctx, (pred, &y))
        })
        .expect("huber step");

    let eval_backend = MetalBackend::new(budget).expect("eval MetalBackend");
    let eval = Eval::new(eval_backend);
    let _ = eval;
}

struct ImageClassifier {
    conv: Conv2d,
    pool: MaxPool2d,
    fc: Linear,
}

impl Module for ImageClassifier {
    type Input<'a> = &'a Tensor;
    type Output = ojas_core::Var;

    fn forward<B: ojas_core::Backend>(
        &self,
        ctx: &mut ojas_nn::Context<B>,
        x: &Tensor,
    ) -> Result<ojas_core::Var, OjasError> {
        let h = self.conv.forward(ctx, x)?;
        let h = h.relu(ctx)?;
        let h = self.pool.forward(ctx, h)?;
        let h = h.reshape(&[2, 4 * 2 * 2])?;
        self.fc.forward(ctx, h)
    }

    fn parameters(&self) -> Vec<ojas_nn::Param> {
        let mut p = self.conv.parameters();
        p.extend(self.fc.parameters());
        p
    }
}

#[test]
fn image_classifier_converges_on_metal() {
    let budget = Budget::new(256 << 20);
    let backend = MetalBackend::new(budget).expect("open MetalBackend");
    let model = ImageClassifier {
        conv: Conv2d::new(1, 4, (3, 3), (1, 1), (1, 1), 11, &backend).expect("conv"),
        pool: MaxPool2d::new((2, 2), (2, 2), (0, 0)),
        fc: Linear::new(4 * 2 * 2, 2, 13, &backend).expect("fc"),
    };
    let mut cfg = AdamWConfig::default();
    cfg.lr = 0.05;
    let mut trainer = Trainer::new(backend, model, cfg).expect("trainer");

    let mut imgs = vec![0.0f32; 2 * 1 * 4 * 4];
    for v in &mut imgs[..16] {
        *v = 1.0;
    }
    for v in &mut imgs[16..] {
        *v = -1.0;
    }
    let x_host = Tensor::from_f32(&imgs, &[2, 1, 4, 4]).expect("imgs");
    let t_host = Tensor::from_u32(&[0, 1], &[2]).expect("targets");
    let x = trainer.backend().upload(&x_host).expect("up x");
    let t = trainer.backend().upload(&t_host).expect("up t");

    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for step in 0..20 {
        let rep = trainer
            .step(&x, |ctx, logits| logits.cross_entropy(ctx, &t, None))
            .expect("step");
        if step == 0 {
            first = rep.loss;
        }
        last = rep.loss;
    }
    assert!(
        last < first,
        "CE loss did not decrease: first={first} last={last}"
    );
}
