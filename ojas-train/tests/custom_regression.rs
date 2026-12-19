//! End-to-end test of a custom regression model built with `ModelStep`,
//! `ParamRegistry`, and `TapeModelAdapter`, trained and resumed bit-identically
//! through `ojas_train::train` using `mse_loss` (plus `huber_loss` and `dropout`).

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_autograd::{Tape, Var};
use ojas_core::{Backend, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_train::lappi::recipe::OptimizerRecipe;
use ojas_train::lappi::run_control::{ConsumedPrefix, MonotonicClock, WallClockCap};
use ojas_train::lappi::schedule::LrSchedule;
use ojas_train::lappi::step::BatchStepProvider;
use ojas_train::lappi::trainer::{
    CheckpointPolicy, ConsumedBatch, Hooks, LappiTrainConfig, NonFinitePolicy, ResumeState,
    TrainError,
};
use ojas_train::{parameters_digest, train, ModelStep, ParamRegistry, TapeModelAdapter};

static DIRS: AtomicU64 = AtomicU64::new(0);

struct Tmp(PathBuf);

impl Tmp {
    fn new() -> Self {
        let n = DIRS.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ojas-custom-reg-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone)]
struct RegressionBatch {
    index: u64,
    x: Tensor,
    y: Tensor,
}

impl ConsumedBatch for RegressionBatch {
    fn index(&self) -> u64 {
        self.index
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        let x_bytes: Vec<u8> = self
            .x
            .f32_slice()
            .map_err(|e| TrainError::Refused(e.to_string()))?
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let y_bytes: Vec<u8> = self
            .y
            .f32_slice()
            .map_err(|e| TrainError::Refused(e.to_string()))?
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        prefix.fold(&[&self.index.to_be_bytes(), &x_bytes, &y_bytes]);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum RegLoss {
    Mse,
    Huber(f32),
}

struct MlpRegressor {
    loss: RegLoss,
    dropout_p: f32,
}

impl ModelStep<RegressionBatch> for MlpRegressor {
    fn forward<B: Backend>(
        &mut self,
        tape: &mut Tape<&B>,
        params: &[Var],
        batch: &RegressionBatch,
    ) -> Result<Var, OjasError> {
        let x = tape.frozen_leaf(batch.x.clone())?;
        let y = tape.frozen_leaf(batch.y.clone())?;
        let h = tape.linear_bias(x, params[0], params[1])?;
        let h = tape.relu(h)?;
        let h = if self.dropout_p > 0.0 {
            tape.dropout(h, self.dropout_p, batch.index + 17, 0)?
        } else {
            h
        };
        let pred = tape.linear_bias(h, params[2], params[3])?;
        match self.loss {
            RegLoss::Mse => tape.mse_loss(pred, y),
            RegLoss::Huber(delta) => tape.huber_loss(pred, y, delta),
        }
    }

    fn checkpoint_metadata(&self) -> Vec<(String, String)> {
        vec![("model".into(), "mlp-regressor".into())]
    }
}

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(64 * 1024 * 1024)).with_numerics(Numerics::Exact)
}

fn make_adapter(
    seed: u64,
    loss: RegLoss,
    dropout_p: f32,
) -> TapeModelAdapter<CpuBackend, MlpRegressor> {
    let b = cpu();
    let mut reg = ParamRegistry::new();
    reg.add(
        "fc1.weight",
        Tensor::randn_seeded(&[16, 4], seed, 0, b.budget()).unwrap(),
    )
    .unwrap();
    reg.add(
        "fc1.bias",
        Tensor::zeros(&[16], ojas_core::DType::F32, b.budget()).unwrap(),
    )
    .unwrap();
    reg.add(
        "fc2.weight",
        Tensor::randn_seeded(&[2, 16], seed + 1, 0, b.budget()).unwrap(),
    )
    .unwrap();
    reg.add(
        "fc2.bias",
        Tensor::zeros(&[2], ojas_core::DType::F32, b.budget()).unwrap(),
    )
    .unwrap();
    TapeModelAdapter::new(b, MlpRegressor { loss, dropout_p }, reg).unwrap()
}

fn make_batches(count: u64, budget: &Budget) -> Vec<Result<RegressionBatch, TrainError>> {
    // Ground-truth linear target y = [2*x0 - x1 + 0.5, -x2 + 3*x3 - 0.25]
    (0..count)
        .map(|idx| {
            let x = Tensor::randn_seeded(&[8, 4], 1000 + (idx % 2), 0, budget).unwrap();
            let xs = x.f32_slice().unwrap();
            let mut ys = Vec::with_capacity(16);
            for row in xs.as_chunks::<4>().0 {
                ys.push(2.0 * row[0] - row[1] + 0.5);
                ys.push(-row[2] + 3.0 * row[3] - 0.25);
            }
            let y = Tensor::from_f32(&ys, &[8, 2], budget).unwrap();
            Ok(RegressionBatch { index: idx, x, y })
        })
        .collect()
}

fn train_cfg(total_steps: u64, checkpoint: Option<CheckpointPolicy>) -> LappiTrainConfig {
    LappiTrainConfig {
        schedule: LrSchedule::new(1e-2, total_steps, 1, 1e-3).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: 2,
        optimizer: OptimizerRecipe {
            lr: 1e-2,
            beta2: 0.999,
            lower_layers: None,
            matrix_lr: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 42,
        checkpoint,
        eta: None,
        on_nonfinite: NonFinitePolicy::Abort,
        tokenizer_hash: [0; 32],
        git_sha: [0; 20],
    }
}

#[test]
fn custom_regression_model_trains_and_resumes_bit_identically_with_mse_loss() {
    let data_budget = Budget::new(1 << 24);
    let total_steps = 8u64;
    let total_batches = total_steps * 2; // grad_accum = 2

    // Uninterrupted 8-step run.
    let mut straight = make_adapter(7, RegLoss::Mse, 0.0);
    let whole = train(
        &mut straight,
        make_batches(total_batches, &data_budget),
        &train_cfg(total_steps, None),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(whole.optimizer_steps, total_steps);
    assert!(
        whole.steps.last().unwrap().loss < whole.steps.first().unwrap().loss,
        "MSE loss should decrease: first={} last={}",
        whole.steps.first().unwrap().loss,
        whole.steps.last().unwrap().loss
    );

    // Split run: 4 steps -> checkpoint -> fresh adapter -> 4 more steps.
    let tmp = Tmp::new();
    let policy = CheckpointPolicy {
        dir: tmp.0.join("ckpts"),
        every: 0,
    };
    let mut first = make_adapter(7, RegLoss::Mse, 0.0);
    let head = train(
        &mut first,
        make_batches(8, &data_budget),
        &train_cfg(total_steps, Some(policy)),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(head.optimizer_steps, 4);
    let ckpt = head.final_checkpoint.expect("checkpoint at step 4");

    let mut resumed = make_adapter(999, RegLoss::Mse, 0.0);
    let tail = train(
        &mut resumed,
        make_batches(total_batches, &data_budget),
        &train_cfg(total_steps, None),
        &MonotonicClock::new(),
        Some(ResumeState::read(&ckpt).unwrap()),
        &mut Hooks::default(),
    )
    .unwrap();

    assert_eq!(tail.optimizer_steps, total_steps);
    assert_eq!(resumed.step_count(), total_steps);
    let whole_losses: Vec<u64> = whole.steps.iter().map(|s| s.loss.to_bits()).collect();
    let tail_losses: Vec<u64> = tail.steps.iter().map(|s| s.loss.to_bits()).collect();
    assert_eq!(whole_losses, tail_losses);
    assert_eq!(whole.consumed_digest, tail.consumed_digest);
    assert_eq!(
        parameters_digest(&mut straight).unwrap(),
        parameters_digest(&mut resumed).unwrap()
    );
}

#[test]
fn custom_regression_model_supports_huber_loss_and_seeded_dropout() {
    let data_budget = Budget::new(1 << 24);
    let mut m1 = make_adapter(13, RegLoss::Huber(1.0), 0.2);
    let mut m2 = make_adapter(13, RegLoss::Huber(1.0), 0.2);

    let r1 = train(
        &mut m1,
        make_batches(8, &data_budget),
        &train_cfg(4, None),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    let r2 = train(
        &mut m2,
        make_batches(8, &data_budget),
        &train_cfg(4, None),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    assert_eq!(r1.optimizer_steps, 4);
    assert_eq!(r2.optimizer_steps, 4);
    assert_eq!(
        parameters_digest(&mut m1).unwrap(),
        parameters_digest(&mut m2).unwrap()
    );
}
