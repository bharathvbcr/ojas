//! Tests for streaming `ConsumedPrefix::fold_stream`, zero-clone `NextToken::plan_owned`,
//! `BatchedNextToken` -> `StepProvider::accumulate_batch`, and O(1) cursor-verified resume.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use ojas_core::DataCursor;
use ojas_train::lappi::lm::{BatchedNextToken, BatchedWindowBatch, NextToken, WindowBatch};
use ojas_train::lappi::mock::ToyProvider;
use ojas_train::lappi::recipe::OptimizerRecipe;
use ojas_train::lappi::run_control::{ConsumedPrefix, FoldPart, MonotonicClock, WallClockCap};
use ojas_train::lappi::schedule::LrSchedule;
use ojas_train::lappi::step::{
    AdamWHyper, BankMode, CheckpointContext, HiddenGrad, ParamSpec, SequenceJob, StepError,
    StepProvider,
};
use ojas_train::lappi::trainer::{
    CheckpointPolicy, ConsumedBatch, CursorSource, Hooks, HostParams, MicroBatchPlan, MicroLoss,
    Objective, ResumeState, TableRule, TrainConfig, TrainError, train,
    train_with_after_step_and_cursor,
};
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "ojas-train-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn fold_stream_matches_fold_bit_for_bit() {
    let mut a = ConsumedPrefix::new();
    let mut b = ConsumedPrefix::new();

    for len in [0usize, 1, 7, 256, 257, 1025] {
        let tokens: Vec<u32> = (0..len)
            .map(|i| (i as u32).wrapping_mul(2654435761))
            .collect();
        let targets: Vec<u32> = tokens.iter().map(|t| t.wrapping_add(1)).collect();
        let index = len as u64;

        let idx_le = index.to_le_bytes();
        let mut tok_bytes = Vec::with_capacity(4 * len);
        for &id in &tokens {
            tok_bytes.extend_from_slice(&id.to_le_bytes());
        }
        let mut tgt_bytes = Vec::with_capacity(4 * len);
        for &id in &targets {
            tgt_bytes.extend_from_slice(&id.to_le_bytes());
        }
        a.fold(&[&idx_le, &tok_bytes, &tgt_bytes]);

        b.fold_stream(&[
            FoldPart::Bytes(&idx_le),
            FoldPart::U32Le(&tokens),
            FoldPart::U32Le(&targets),
        ]);
        assert_eq!(a.hexdigest(), b.hexdigest(), "mismatch at len={len}");
        assert_eq!(a.n_folded(), b.n_folded());
    }
}

#[test]
fn next_token_plan_owned_matches_plan_without_cloning() {
    let mut obj_ref = NextToken::new(2).unwrap();
    let mut obj_own = NextToken::new(2).unwrap();
    let batch = WindowBatch::from_vecs(7, vec![1, 2, 3, 4], vec![2, 3, 4, 5]).unwrap();
    let p_ref = obj_ref.plan(&batch).unwrap();
    let p_own = obj_own.plan_owned(batch).unwrap();
    assert_eq!(p_ref.sequences.len(), p_own.sequences.len());
    assert_eq!(p_ref.sequences[0].tokens, p_own.sequences[0].tokens);
    assert_eq!(p_ref.sequences[0].positions, p_own.sequences[0].positions);
    assert_eq!(p_ref.sequences[0].targets, p_own.sequences[0].targets);
    assert_eq!(p_ref.row_scale, p_own.row_scale);
}

struct CountingBatchProvider {
    inner: ToyProvider,
    batch_calls: AtomicUsize,
    single_calls: AtomicUsize,
}

impl StepProvider for CountingBatchProvider {
    fn parameters(&self) -> &[ParamSpec] {
        self.inner.parameters()
    }
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn supports_lr_scale(&self) -> bool {
        self.inner.supports_lr_scale()
    }
    fn step_count(&self) -> u64 {
        self.inner.step_count()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        self.single_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.accumulate(job, mode, external)
    }
    fn batch_rows(&mut self, width: usize, want: usize) -> Result<usize, StepError> {
        let _ = width;
        Ok(want)
    }
    fn accumulate_batch(
        &mut self,
        jobs: &[SequenceJob<'_>],
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<Vec<f64>, StepError> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.accumulate_batch(jobs, mode, external)
    }
    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        self.inner.grad_sq_norm()
    }
    fn adamw_step(
        &mut self,
        hyper: &AdamWHyper,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError> {
        self.inner.adamw_step(hyper, step, lr_scale, weight_decay)
    }
    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        self.inner.save_state(dir)
    }
    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        self.inner.load_state(dir)
    }
    fn save_state_with(
        &mut self,
        dir: &Path,
        ctx: &CheckpointContext,
    ) -> Result<Vec<PathBuf>, StepError> {
        self.inner.save_state_with(dir, ctx)
    }
    fn load_state_with(&mut self, dir: &Path, ctx: &CheckpointContext) -> Result<(), StepError> {
        self.inner.load_state_with(dir, ctx)
    }
    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        self.inner.read_parameters()
    }
}

#[test]
fn batched_next_token_dispatches_accumulate_batch_and_matches_sequential() {
    let steps = 4u64;
    let seq_cfg = TrainConfig {
        schedule: LrSchedule::new(1e-2, steps, 1, 1e-3).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: 2,
        optimizer: OptimizerRecipe {
            lr: 1e-2,
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 7,
        checkpoint: None,
        eta: None,
    };
    let batch_cfg = TrainConfig {
        grad_accum: 1,
        ..seq_cfg.clone()
    };

    let raw_windows: Vec<(Vec<u32>, Vec<u32>)> = (0..steps * 2)
        .map(|i| {
            let ids: Vec<u32> = (0..5).map(|k| ((i * 3 + k * 2) % 8) as u32).collect();
            (ids[..4].to_vec(), ids[1..].to_vec())
        })
        .collect();

    let seq_batches: Vec<Result<WindowBatch, TrainError>> = raw_windows
        .iter()
        .enumerate()
        .map(|(i, (t, y))| WindowBatch::from_vecs(i as u64, t.clone(), y.clone()))
        .collect();

    let batched_batches: Vec<Result<BatchedWindowBatch, TrainError>> = raw_windows
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .map(|(i, pair)| {
            let w0 = WindowBatch::from_vecs(0, pair[0].0.clone(), pair[0].1.clone())?;
            let w1 = WindowBatch::from_vecs(1, pair[1].0.clone(), pair[1].1.clone())?;
            Ok(BatchedWindowBatch {
                index: i as u64,
                windows: vec![w0, w1],
                cursor: None,
            })
        })
        .collect();

    let mut p_seq = ToyProvider::new(8, 4, 2, 42).unwrap();
    let r_seq = train(
        &mut p_seq,
        &mut NextToken::new(2).unwrap(),
        seq_batches,
        &seq_cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    let mut p_bat = CountingBatchProvider {
        inner: ToyProvider::new(8, 4, 2, 42).unwrap(),
        batch_calls: AtomicUsize::new(0),
        single_calls: AtomicUsize::new(0),
    };
    let r_bat = train(
        &mut p_bat,
        &mut BatchedNextToken::new(1).unwrap(),
        batched_batches,
        &batch_cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    assert_eq!(p_bat.batch_calls.load(Ordering::Relaxed), steps as usize);
    assert_eq!(p_bat.single_calls.load(Ordering::Relaxed), 0);
    assert_eq!(r_seq.steps, r_bat.steps);
    assert_eq!(
        p_seq.read_parameters().unwrap(),
        p_bat.read_parameters().unwrap()
    );
}

#[derive(Clone)]
struct CursorWindowBatch {
    inner: WindowBatch,
    cursor: DataCursor,
}

impl ConsumedBatch for CursorWindowBatch {
    fn index(&self) -> u64 {
        self.inner.index()
    }
    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        self.inner.fold_into(prefix)
    }
    fn data_cursor(&self) -> Option<DataCursor> {
        Some(self.cursor)
    }
}

struct CursorNextToken(NextToken);

impl Objective for CursorNextToken {
    type Batch = CursorWindowBatch;

    fn run_kind(&self) -> &'static str {
        self.0.run_kind()
    }
    fn plan(&mut self, batch: &Self::Batch) -> Result<MicroBatchPlan, TrainError> {
        self.0.plan(&batch.inner)
    }
    fn plan_owned(&mut self, batch: Self::Batch) -> Result<MicroBatchPlan, TrainError> {
        self.0.plan_owned(batch.inner)
    }
    fn hidden_grad(
        &mut self,
        seq: usize,
        positions: &[u32],
        hidden: &[f32],
        width: usize,
    ) -> Result<Vec<f32>, TrainError> {
        self.0.hidden_grad(seq, positions, hidden, width)
    }
    fn close(&mut self, row_loss_sums: &[f64]) -> Result<MicroLoss, TrainError> {
        self.0.close(row_loss_sums)
    }
    fn host(&mut self) -> Option<&mut dyn HostParams> {
        self.0.host()
    }
    fn host_ref(&self) -> Option<&dyn HostParams> {
        self.0.host_ref()
    }
}

#[test]
fn cursor_verified_resume_is_o1_and_refuses_mismatched_source() {
    let steps = 4u64;
    let grad_accum = 2u32;
    let total_batches = steps * u64::from(grad_accum);

    let all_batches: Vec<CursorWindowBatch> = (0..total_batches)
        .map(|i| {
            let ids: Vec<u32> = (0..5).map(|k| ((i * 3 + k * 2) % 8) as u32).collect();
            CursorWindowBatch {
                inner: WindowBatch::full(i, &ids).unwrap(),
                cursor: DataCursor {
                    shard: 0,
                    token_index: i + 1,
                },
            }
        })
        .collect();

    let source = CursorSource {
        shard_sha256: "a".repeat(64),
        rng_state: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    };

    // Uninterrupted reference run.
    let mut p_full = ToyProvider::new(8, 4, 2, 42).unwrap();
    let cfg_full = TrainConfig {
        schedule: LrSchedule::new(1e-2, steps, 1, 1e-3).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum,
        optimizer: OptimizerRecipe {
            lr: 1e-2,
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 11,
        checkpoint: None,
        eta: None,
    };
    let r_full = train_with_after_step_and_cursor(
        &mut p_full,
        &mut CursorNextToken(NextToken::new(grad_accum).unwrap()),
        all_batches.iter().cloned().map(Ok),
        &cfg_full,
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
        None,
        &source,
    )
    .unwrap();

    // First half: run 2 steps, write checkpoint at step 2.
    let tmp = TempDir::new("cursor-resume");
    let mut cfg_ckpt = cfg_full.clone();
    cfg_ckpt.checkpoint = Some(CheckpointPolicy {
        dir: tmp.path().to_path_buf(),
        every: 2,
    });
    let mut p_part = ToyProvider::new(8, 4, 2, 42).unwrap();
    let r_part = train_with_after_step_and_cursor(
        &mut p_part,
        &mut CursorNextToken(NextToken::new(grad_accum).unwrap()),
        all_batches[..4].iter().cloned().map(Ok),
        &cfg_ckpt,
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
        None,
        &source,
    )
    .unwrap();

    let ckpt_dir = r_part.final_checkpoint.expect("final_checkpoint");
    let resume = ResumeState::read(&ckpt_dir).unwrap();
    let cc = resume
        .cursor_checkpoint
        .as_ref()
        .expect("cursor_resume persisted");
    assert_eq!(cc.shard_sha256, source.shard_sha256);
    assert_eq!(cc.rng_state, source.rng_state);
    assert_eq!(
        cc.cursor,
        DataCursor {
            shard: 0,
            token_index: 4
        }
    );
    assert_eq!(resume.next_index, 4);

    // Mismatched shard_sha256 is refused.
    let bad_shard = CursorSource {
        shard_sha256: "b".repeat(64),
        rng_state: source.rng_state,
    };
    let mut p_bad = ToyProvider::new(8, 4, 2, 42).unwrap();
    let err = train_with_after_step_and_cursor(
        &mut p_bad,
        &mut CursorNextToken(NextToken::new(grad_accum).unwrap()),
        all_batches[4..].iter().cloned().map(Ok),
        &cfg_ckpt,
        TableRule::Full,
        &MonotonicClock::new(),
        Some(resume.clone()),
        &mut Hooks::default(),
        None,
        &bad_shard,
    )
    .unwrap_err();
    assert!(matches!(err, TrainError::Refused(_)), "got {err:?}");

    // Mismatched rng_state is refused.
    let bad_rng = CursorSource {
        shard_sha256: source.shard_sha256.clone(),
        rng_state: [0; 16],
    };
    let mut p_bad2 = ToyProvider::new(8, 4, 2, 42).unwrap();
    let err = train_with_after_step_and_cursor(
        &mut p_bad2,
        &mut CursorNextToken(NextToken::new(grad_accum).unwrap()),
        all_batches[4..].iter().cloned().map(Ok),
        &cfg_ckpt,
        TableRule::Full,
        &MonotonicClock::new(),
        Some(resume.clone()),
        &mut Hooks::default(),
        None,
        &bad_rng,
    )
    .unwrap_err();
    assert!(matches!(err, TrainError::Refused(_)), "got {err:?}");

    // Valid O(1) resume: pass ONLY batches starting at index 4 (0 skipped batches!).
    let mut expected_prefix = ConsumedPrefix::continuing(&resume.consumed_digest, 4);
    for b in &all_batches[4..] {
        b.fold_into(&mut expected_prefix).unwrap();
    }
    let mut p_resumed = ToyProvider::new(8, 4, 2, 42).unwrap();
    let r_resumed = train_with_after_step_and_cursor(
        &mut p_resumed,
        &mut CursorNextToken(NextToken::new(grad_accum).unwrap()),
        all_batches[4..].iter().cloned().map(Ok),
        &cfg_ckpt,
        TableRule::Full,
        &MonotonicClock::new(),
        Some(resume),
        &mut Hooks::default(),
        None,
        &source,
    )
    .unwrap();

    assert_eq!(r_resumed.steps, r_full.steps);
    assert_eq!(r_resumed.consumed_digest, expected_prefix.hexdigest());
    assert_eq!(r_resumed.consumed_n, r_full.consumed_n);
    assert_eq!(
        r_resumed.loss_log_digest().unwrap(),
        r_full.loss_log_digest().unwrap()
    );
    assert_eq!(
        p_resumed.read_parameters().unwrap(),
        p_full.read_parameters().unwrap()
    );
}
