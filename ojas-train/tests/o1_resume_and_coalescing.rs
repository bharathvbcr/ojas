//! Tests for O(1) checkpoint resume, shard-digest/seed verification, zero-clone
//! `NextToken::plan_owned`, and cross-accumulation multi-row coalescing.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use ojas_train::lm::{NextToken, WindowBatch};
use ojas_train::mock::ToyProvider;
use ojas_train::recipe::OptimizerRecipe;
use ojas_train::run_control::{cursor_digest, MonotonicClock, WallClockCap};
use ojas_train::schedule::LrSchedule;
use ojas_train::step::{
    AdamWConfig, BankMode, HiddenGrad, ParamSpec, SequenceJob, StepError, StepProvider,
};
use ojas_train::trainer::{
    Hooks, NonFinitePolicy, Objective, ResumeState, TrainConfig, TrainError, Trainer,
};

struct CountingBatches {
    cursor: u64,
    total: u64,
    next_calls: Rc<RefCell<u64>>,
    nth_calls: Rc<RefCell<u64>>,
}

impl CountingBatches {
    fn batch_at(i: u64) -> Result<WindowBatch, TrainError> {
        let ids: Vec<u32> = (0..6).map(|k| ((i * 3 + k * 5) % 8) as u32).collect();
        WindowBatch::full(i, &ids)
    }
}

impl Iterator for CountingBatches {
    type Item = Result<WindowBatch, TrainError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.total {
            return None;
        }
        *self.next_calls.borrow_mut() += 1;
        let i = self.cursor;
        self.cursor += 1;
        Some(Self::batch_at(i))
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        *self.nth_calls.borrow_mut() += 1;
        self.cursor = self.cursor.saturating_add(n as u64);
        self.next()
    }
}

fn make_config(total_steps: u64, grad_accum: u32, seed: u64) -> TrainConfig {
    TrainConfig {
        schedule: LrSchedule::new(1e-2, total_steps, 1, 1e-3).expect("schedule"),
        cap: WallClockCap::new(3600.0).expect("cap"),
        grad_accum,
        optimizer: OptimizerRecipe::adamw(1e-2),
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed,
        checkpoint: None,
        eta: None,
        on_nonfinite: NonFinitePolicy::Abort,
        tokenizer_hash: [0u8; 32],
        git_sha: [0u8; 20],
    }
}

#[test]
fn o1_resume_seeks_past_500_steps_without_replaying_prior_batches() {
    use ojas_train::trainer::CheckpointPolicy;

    let base = std::env::temp_dir().join(format!(
        "ojas_o1_resume_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    let ckpt_dir = base.join("ckpt");
    let total_steps = 502u64;
    let resume_step = 500u64;
    let grad_accum = 2u32;
    let seed = 42u64;
    let shard_digest = "a".repeat(64);

    // Run 500 steps with a tiny ToyProvider and save a real checkpoint at step 500.
    let mut provider = ToyProvider::new(8, 4, 2, 17).expect("toy");
    let mut cfg = make_config(total_steps, grad_accum, seed);
    cfg.checkpoint = Some(CheckpointPolicy {
        dir: ckpt_dir,
        every: resume_step,
    });
    let mut obj = NextToken::new(grad_accum)
        .expect("next_token")
        .with_shard_digest(shard_digest.clone());
    let first_batches: Vec<_> = (0..(resume_step * u64::from(grad_accum)))
        .map(CountingBatches::batch_at)
        .collect();
    let first = Trainer::new(&mut provider, cfg)
        .train(
            &mut obj,
            first_batches,
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .expect("first 500 steps");
    assert_eq!(first.optimizer_steps, resume_step);
    let step_dir = first
        .final_checkpoint
        .expect("checkpoint written at step 500");

    // Read the checkpoint back from disk.
    let state = ResumeState::read(&step_dir).expect("read checkpoint");
    assert_eq!(state.optimizer_step, resume_step);
    assert_eq!(state.shard_digest.as_deref(), Some(shard_digest.as_str()));
    assert_eq!(
        state.consumed_digest,
        cursor_digest(
            None,
            Some(&shard_digest),
            seed,
            0,
            resume_step * u64::from(grad_accum)
        )
    );

    let resume_cfg = make_config(total_steps, grad_accum, seed);

    // Resume for the final 2 steps (4 micro-batches) and verify O(1) seek via `nth`.
    let next_calls = Rc::new(RefCell::new(0u64));
    let nth_calls = Rc::new(RefCell::new(0u64));
    let source = CountingBatches {
        cursor: 0,
        total: total_steps * u64::from(grad_accum),
        next_calls: Rc::clone(&next_calls),
        nth_calls: Rc::clone(&nth_calls),
    };
    let mut resume_provider = ToyProvider::new(8, 4, 2, 17).expect("toy");
    let mut obj = NextToken::new(grad_accum)
        .expect("next_token")
        .with_shard_digest(shard_digest.clone());
    let res = Trainer::new(&mut resume_provider, resume_cfg.clone())
        .train(
            &mut obj,
            source,
            &MonotonicClock::new(),
            Some(state.clone()),
            &mut Hooks::default(),
        )
        .expect("resume from step 500");

    assert_eq!(res.optimizer_steps, total_steps);
    assert_eq!(res.next_index, total_steps * u64::from(grad_accum));
    assert_eq!(*nth_calls.borrow(), 1, "must seek once with O(1) nth");
    assert_eq!(
        *next_calls.borrow(),
        5,
        "must only peek batch 0 and materialize the 4 remaining micro-batches, not replay 1000"
    );

    // Also verify a pre-positioned batch stream starting directly at `state.next_index`
    // (such as a background prefetcher spawned at `start_index`) needs zero `nth` skips.
    let pre_next = Rc::new(RefCell::new(0u64));
    let pre_nth = Rc::new(RefCell::new(0u64));
    let pre_source = CountingBatches {
        cursor: state.next_index,
        total: total_steps * u64::from(grad_accum),
        next_calls: Rc::clone(&pre_next),
        nth_calls: Rc::clone(&pre_nth),
    };
    let mut pre_provider = ToyProvider::new(8, 4, 2, 17).expect("toy");
    let mut pre_obj = NextToken::new(grad_accum)
        .expect("next_token")
        .with_shard_digest(shard_digest.clone());
    let pre_res = Trainer::new(&mut pre_provider, resume_cfg.clone())
        .train(
            &mut pre_obj,
            pre_source,
            &MonotonicClock::new(),
            Some(state.clone()),
            &mut Hooks::default(),
        )
        .expect("resume from pre-positioned stream");
    assert_eq!(pre_res.optimizer_steps, total_steps);
    assert_eq!(
        *pre_nth.borrow(),
        0,
        "pre-positioned stream needs no nth skip"
    );
    assert_eq!(
        *pre_next.borrow(),
        4,
        "pre-positioned stream reads only the 4 remaining batches"
    );
    assert_eq!(
        resume_provider.read_parameters().expect("params"),
        pre_provider.read_parameters().expect("pre params"),
        "0-based seek and pre-positioned stream must produce identical weights"
    );

    // Mismatched shard_digest must be refused.
    let mut bad_obj = NextToken::new(grad_accum)
        .expect("next_token")
        .with_shard_digest("b".repeat(64));
    let err = Trainer::new(&mut resume_provider, resume_cfg.clone())
        .train(
            &mut bad_obj,
            CountingBatches {
                cursor: 0,
                total: total_steps * u64::from(grad_accum),
                next_calls: Rc::new(RefCell::new(0)),
                nth_calls: Rc::new(RefCell::new(0)),
            },
            &MonotonicClock::new(),
            Some(state.clone()),
            &mut Hooks::default(),
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("shard_digest"),
        "expected shard_digest mismatch error, got: {err}"
    );

    // Mismatched seed must be refused.
    let bad_seed_cfg = make_config(total_steps, grad_accum, seed + 1);
    let mut ok_obj = NextToken::new(grad_accum)
        .expect("next_token")
        .with_shard_digest(shard_digest);
    let err = Trainer::new(&mut resume_provider, bad_seed_cfg)
        .train(
            &mut ok_obj,
            CountingBatches {
                cursor: 0,
                total: total_steps * u64::from(grad_accum),
                next_calls: Rc::new(RefCell::new(0)),
                nth_calls: Rc::new(RefCell::new(0)),
            },
            &MonotonicClock::new(),
            Some(state),
            &mut Hooks::default(),
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("seed"),
        "expected seed mismatch error, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&base);
}

struct RecordingProvider {
    inner: ToyProvider,
    max_rows: usize,
    batch_sizes: Rc<RefCell<Vec<usize>>>,
}

impl StepProvider for RecordingProvider {
    fn parameters(&self) -> &[ParamSpec] {
        self.inner.parameters()
    }
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn batch_rows(&mut self, _width: usize, want: usize) -> Result<usize, StepError> {
        Ok(self.max_rows.min(want))
    }
    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        self.batch_sizes.borrow_mut().push(1);
        self.inner.accumulate(job, mode, external)
    }
    fn accumulate_batch(
        &mut self,
        jobs: &[SequenceJob<'_>],
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<Vec<f64>, StepError> {
        self.batch_sizes.borrow_mut().push(jobs.len());
        self.inner.accumulate_batch(jobs, mode, external)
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
        self.inner.adamw_step(hyper, step, lr_scale, weight_decay)
    }
    fn step_count(&self) -> u64 {
        self.inner.step_count()
    }
    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        self.inner.read_parameters()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        self.inner.save_state(dir)
    }
    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        self.inner.load_state(dir)
    }
}

#[test]
fn cross_accumulation_coalesces_single_sequence_windows_into_multi_row_passes() {
    let steps = 2u64;
    let grad_accum = 4u32;
    let make_batches = || {
        (0..(steps * u64::from(grad_accum)))
            .map(CountingBatches::batch_at)
            .collect::<Vec<_>>()
    };
    let cfg = make_config(steps, grad_accum, 9);

    // Per-row baseline (batch_rows = 1).
    let off_sizes = Rc::new(RefCell::new(Vec::new()));
    let mut off_provider = RecordingProvider {
        inner: ToyProvider::new(8, 4, 2, 11).expect("toy"),
        max_rows: 1,
        batch_sizes: Rc::clone(&off_sizes),
    };
    let off_res = Trainer::new(&mut off_provider, cfg.clone())
        .train(
            &mut NextToken::new(grad_accum).expect("next_token"),
            make_batches(),
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .expect("off train");
    let off_params = off_provider.read_parameters().expect("off params");

    // Multi-row coalesced (batch_rows = 4).
    let auto_sizes = Rc::new(RefCell::new(Vec::new()));
    let mut auto_provider = RecordingProvider {
        inner: ToyProvider::new(8, 4, 2, 11).expect("toy"),
        max_rows: 4,
        batch_sizes: Rc::clone(&auto_sizes),
    };
    let auto_res = Trainer::new(&mut auto_provider, cfg)
        .train(
            &mut NextToken::new(grad_accum).expect("next_token"),
            make_batches(),
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .expect("auto train");
    let auto_params = auto_provider.read_parameters().expect("auto params");

    assert_eq!(*off_sizes.borrow(), vec![1, 1, 1, 1, 1, 1, 1, 1]);
    assert_eq!(
        *auto_sizes.borrow(),
        vec![4, 4],
        "grad_accum=4 single-window micro-batches must coalesce into one 4-row pass per step"
    );
    assert_eq!(off_res.optimizer_steps, auto_res.optimizer_steps);
    assert_eq!(off_res.consumed_digest, auto_res.consumed_digest);
    assert_eq!(off_params, auto_params);
}

#[test]
fn next_token_plan_owned_matches_plan() {
    let mut obj = NextToken::new(1).expect("next_token");
    let batch = WindowBatch::full(0, &[1, 2, 3, 4, 5]).expect("window");
    let borrowed = obj.plan(&batch).expect("plan");
    let owned = obj.plan_owned(batch).expect("plan_owned");
    assert_eq!(borrowed.sequences.len(), owned.sequences.len());
    assert_eq!(borrowed.sequences[0].tokens, owned.sequences[0].tokens);
    assert_eq!(
        borrowed.sequences[0].positions,
        owned.sequences[0].positions
    );
    assert_eq!(borrowed.sequences[0].targets, owned.sequences[0].targets);
    assert_eq!(
        borrowed.sequences[0].hidden_at,
        owned.sequences[0].hidden_at
    );
    assert_eq!(borrowed.row_scale.to_bits(), owned.row_scale.to_bits());
}
