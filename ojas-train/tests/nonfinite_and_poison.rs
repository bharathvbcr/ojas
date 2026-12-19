//! The non-finite policy and the poison state, through every path of the one loop:
//! [`NonFinitePolicy::SkipBatch`] drops the accumulation group a non-finite loss fell in (on the
//! single micro-batch path and on the coalesced-group path alike), [`NonFinitePolicy::Abort`]
//! stops before any moment moves, and a provider step that fails while applying poisons a
//! [`Trainer`] so later calls are refused.

use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use ojas_train::lm::{NextToken, WindowBatch};
use ojas_train::mock::ToyProvider;
use ojas_train::recipe::OptimizerRecipe;
use ojas_train::run_control::{MonotonicClock, WallClockCap};
use ojas_train::schedule::LrSchedule;
use ojas_train::step::{
    AdamWConfig, BankMode, HiddenGrad, ParamSpec, SequenceJob, StepError, StepProvider,
};
use ojas_train::trainer::{
    self, Hooks, HostParams, MicroBatchPlan, MicroLoss, NonFinitePolicy, Objective, TrainConfig,
    TrainError, TrainResult, TrainState, Trainer, MAX_CONSECUTIVE_SKIPS,
};

const STEPS: u64 = 4;

fn config(grad_accum: u32, policy: NonFinitePolicy) -> TrainConfig {
    let mut cfg = TrainConfig::new(
        LrSchedule::new(1e-2, STEPS, 1, 1e-3).expect("schedule"),
        OptimizerRecipe::adamw(1e-2),
        WallClockCap::new(3600.0).expect("cap"),
    );
    cfg.grad_accum = grad_accum;
    cfg.seed = 3;
    cfg.on_nonfinite = policy;
    cfg
}

fn batch(i: u64) -> Result<WindowBatch, TrainError> {
    let ids: Vec<u32> = (0..5).map(|k| ((i * 3 + k * 2) % 8) as u32).collect();
    WindowBatch::full(i, &ids)
}

fn batches(indices: impl IntoIterator<Item = u64>) -> Vec<Result<WindowBatch, TrainError>> {
    indices.into_iter().map(batch).collect()
}

/// [`NextToken`], except that the micro-batches at `nan` report a NaN loss. Plans and closes
/// pair up in order (the coalesced path plans a whole group before it closes any), so the
/// queue names the batch each `close` belongs to.
struct NanAt {
    inner: NextToken,
    nan: BTreeSet<u64>,
    planned: VecDeque<u64>,
}

impl NanAt {
    fn new(accum: u32, nan: impl IntoIterator<Item = u64>) -> Self {
        Self {
            inner: NextToken::new(accum).expect("objective"),
            nan: nan.into_iter().collect(),
            planned: VecDeque::new(),
        }
    }
}

impl Objective for NanAt {
    type Batch = WindowBatch;

    fn run_kind(&self) -> &'static str {
        self.inner.run_kind()
    }

    fn plan(&mut self, batch: &WindowBatch) -> Result<MicroBatchPlan, TrainError> {
        self.planned.push_back(batch.index);
        self.inner.plan(batch)
    }

    fn plan_owned(&mut self, batch: WindowBatch) -> Result<MicroBatchPlan, TrainError> {
        self.planned.push_back(batch.index);
        self.inner.plan_owned(batch)
    }

    fn shard_digest(&self) -> Option<&str> {
        self.inner.shard_digest()
    }

    fn hidden_grad(
        &mut self,
        seq: usize,
        positions: &[u32],
        hidden: &[f32],
        width: usize,
    ) -> Result<Vec<f32>, TrainError> {
        self.inner.hidden_grad(seq, positions, hidden, width)
    }

    fn close(&mut self, row_loss_sums: &[f64]) -> Result<MicroLoss, TrainError> {
        let index = self
            .planned
            .pop_front()
            .ok_or_else(|| TrainError::Refused("close before plan".into()))?;
        let mut loss = self.inner.close(row_loss_sums)?;
        if self.nan.contains(&index) {
            loss.total = f64::NAN;
        }
        Ok(loss)
    }

    fn host(&mut self) -> Option<&mut dyn HostParams> {
        None
    }

    fn host_ref(&self) -> Option<&dyn HostParams> {
        None
    }
}

fn run(
    cfg: &TrainConfig,
    objective: &mut NanAt,
    data: Vec<Result<WindowBatch, TrainError>>,
) -> (Result<TrainResult, TrainError>, ToyProvider) {
    let mut p = ToyProvider::new(8, 4, 2, 42).expect("toy provider");
    let r = trainer::train(
        &mut p,
        objective,
        data,
        cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    );
    (r, p)
}

fn assert_skip_equals_the_run_without_the_group(accum: u32, nan_at: u64, group: [u64; 2]) {
    let per_step = u64::from(accum);
    let all: Vec<u64> = (0..(STEPS + 1) * per_step).collect();
    let kept: Vec<u64> = all
        .iter()
        .copied()
        .filter(|i| !group[..accum as usize].contains(i))
        .collect();

    let (skipped, mut p_skip) = run(
        &config(accum, NonFinitePolicy::SkipBatch),
        &mut NanAt::new(accum, [nan_at]),
        batches(all.clone()),
    );
    let skipped = skipped.expect("SkipBatch trains past the bad group");
    let (clean, mut p_clean) = run(
        &config(accum, NonFinitePolicy::Abort),
        &mut NanAt::new(accum, []),
        batches(kept),
    );
    let clean = clean.expect("the run without the bad group");
    assert_eq!(skipped.optimizer_steps, STEPS);
    assert_eq!(skipped.loss_log.points(), clean.loss_log.points());
    assert_eq!(skipped.steps, clean.steps);
    assert_eq!(
        p_skip.read_parameters().unwrap(),
        p_clean.read_parameters().unwrap(),
        "the dropped group left nothing in the bank or the moments"
    );

    let (aborted, p_abort) = run(
        &config(accum, NonFinitePolicy::Abort),
        &mut NanAt::new(accum, [nan_at]),
        batches(all),
    );
    assert!(
        matches!(aborted, Err(TrainError::NonFinite(ref m)) if m.contains("non-finite loss")),
        "{aborted:?}"
    );
    assert_eq!(
        p_abort.step_count(),
        nan_at / per_step,
        "no step past the bad group"
    );
}

#[test]
fn skip_batch_drops_a_single_micro_batch() {
    assert_skip_equals_the_run_without_the_group(1, 2, [2, 2]);
}

#[test]
fn skip_batch_drops_the_whole_coalesced_group() {
    assert_skip_equals_the_run_without_the_group(2, 3, [2, 3]);
}

#[test]
fn too_many_consecutive_skips_fail_the_run() {
    let n = u64::from(MAX_CONSECUTIVE_SKIPS) + 1;
    let (r, p) = run(
        &config(1, NonFinitePolicy::SkipBatch),
        &mut NanAt::new(1, 1..=n),
        batches(0..n + STEPS),
    );
    assert!(
        matches!(r, Err(TrainError::NonFinite(ref m)) if m.contains("consecutive non-finite skips")),
        "{r:?}"
    );
    assert_eq!(p.step_count(), 1);
}

/// [`ToyProvider`] whose `adamw_step` at `fail_at` applies the update and then reports an
/// error, as a device step that fails after it has written does.
struct FailsMidUpdate {
    inner: ToyProvider,
    fail_at: u64,
}

impl StepProvider for FailsMidUpdate {
    fn parameters(&self) -> &[ParamSpec] {
        self.inner.parameters()
    }

    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        self.inner.accumulate(job, mode, external)
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        self.inner.grad_sq_norm()
    }

    fn supports_lr_scale(&self) -> bool {
        self.inner.supports_lr_scale()
    }

    fn adamw_step(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError> {
        self.inner.adamw_step(hyper, step, lr_scale, weight_decay)?;
        if step == self.fail_at {
            return Err(StepError::Contract(format!(
                "step {step} failed after it was applied"
            )));
        }
        Ok(())
    }

    fn step_count(&self) -> u64 {
        self.inner.step_count()
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        self.inner.read_parameters()
    }

    fn describe(&self) -> String {
        format!("fails mid-update at step {}", self.fail_at)
    }

    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        self.inner.save_state(dir)
    }

    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        self.inner.load_state(dir)
    }
}

#[test]
fn a_failure_while_applying_poisons_the_trainer_and_refuses_later_calls() {
    let provider = FailsMidUpdate {
        inner: ToyProvider::new(8, 4, 2, 42).expect("toy provider"),
        fail_at: 2,
    };
    let mut t = Trainer::new(provider, config(1, NonFinitePolicy::Abort));
    let r = t.train(
        &mut NanAt::new(1, []),
        batches(0..STEPS),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    );
    assert!(matches!(r, Err(TrainError::Step(_))), "{r:?}");
    assert_eq!(t.state(), TrainState::Poisoned);
    assert!(t
        .poison_cause()
        .is_some_and(|c| c.contains("failed after it was applied")));
    let moved = t.step_count();
    let again = t.train(
        &mut NanAt::new(1, []),
        batches(0..STEPS),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    );
    assert!(
        matches!(again, Err(TrainError::Poisoned(ref m)) if m.contains("failed after it was applied")),
        "{again:?}"
    );
    assert_eq!(t.step_count(), moved, "a poisoned trainer takes no step");
}

#[test]
fn a_refusal_before_the_update_does_not_poison() {
    let mut cfg = config(1, NonFinitePolicy::Abort);
    cfg.grad_accum = 0;
    let mut t = Trainer::new(ToyProvider::new(8, 4, 2, 42).expect("toy provider"), cfg);
    let r = t.train(
        &mut NanAt::new(1, []),
        batches(0..STEPS),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    );
    assert!(matches!(r, Err(TrainError::Refused(_))), "{r:?}");
    assert_eq!(t.state(), TrainState::Ready);
    t.config_mut().grad_accum = 1;
    let r = t
        .train(
            &mut NanAt::new(1, []),
            batches(0..STEPS),
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .expect("the same trainer runs once the config is fixed");
    assert_eq!(r.optimizer_steps, STEPS);
}

#[test]
fn mark_poisoned_refuses_every_entry_point() {
    let mut t = Trainer::new(
        ToyProvider::new(8, 4, 2, 42).expect("toy provider"),
        config(1, NonFinitePolicy::Abort),
    );
    t.mark_poisoned("held by the test");
    let r = t.train_epochs(
        &mut NanAt::new(1, []),
        |_| {
            Ok(trainer::EpochSource {
                batches: batches(0..STEPS),
                count: STEPS,
            })
        },
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    );
    assert!(
        matches!(r, Err(TrainError::Poisoned(ref m)) if m == "held by the test"),
        "{r:?}"
    );
    assert_eq!(t.step_count(), 0);
}
