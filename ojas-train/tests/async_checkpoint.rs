//! Tests for the single-slot background checkpoint worker, streaming provider
//! SHA-256 digests, Budget accounting, error propagation, and bit-identical
//! sync-vs-async resume.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use ojas_core::Budget;
use ojas_io::HashingWriter;
use ojas_train::lappi::mock::ToyProvider;
use ojas_train::lappi::recipe::OptimizerRecipe;
use ojas_train::lappi::run_control::{ConsumedPrefix, MonotonicClock, WallClockCap};
use ojas_train::lappi::schedule::LrSchedule;
use ojas_train::lappi::step::{
    AdamWHyper, BankMode, CheckpointContext, HiddenGrad, ParamSpec, ProviderSnapshot,
    SavedProviderFile, SequenceJob, StepError, StepProvider,
};
use ojas_train::lappi::trainer::{
    BatchCounts, CheckpointPolicy, ConsumedBatch, EpochSource, Hooks, HostParams, MicroBatchPlan,
    MicroLoss, Objective, Progress, ResumeState, SequenceWork, TrainConfig, TrainError, train,
    train_epochs,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ojas-train-async-ckpt-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Batch(u64);

impl ConsumedBatch for Batch {
    fn index(&self) -> u64 {
        self.0
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        prefix.fold(&[&self.0.to_be_bytes()]);
        Ok(())
    }
}

struct Obj {
    values: Vec<Vec<f32>>,
    grads: Vec<Option<Vec<f32>>>,
}

impl Obj {
    fn new(values: Vec<Vec<f32>>) -> Self {
        let grads = vec![None; values.len()];
        Self { values, grads }
    }
}

impl HostParams for Obj {
    fn entries(&self) -> Vec<ParamSpec> {
        self.values
            .iter()
            .enumerate()
            .map(|(i, v)| ParamSpec::new(format!("host.{i}"), &[v.len()]))
            .collect()
    }

    fn zero_grads(&mut self) {
        self.grads.iter_mut().for_each(|g| *g = None);
    }

    fn grads(&self) -> Vec<Option<&[f32]>> {
        self.grads.iter().map(|g| g.as_deref()).collect()
    }

    fn values(&self) -> Vec<&[f32]> {
        self.values.iter().map(Vec::as_slice).collect()
    }

    fn values_and_grads(&mut self) -> Vec<(&mut [f32], Option<&[f32]>)> {
        self.values
            .iter_mut()
            .zip(self.grads.iter())
            .map(|(v, g)| (v.as_mut_slice(), g.as_deref()))
            .collect()
    }
}

impl Objective for Obj {
    type Batch = Batch;

    fn run_kind(&self) -> &'static str {
        "ft"
    }

    fn plan(&mut self, batch: &Self::Batch) -> Result<MicroBatchPlan, TrainError> {
        let tokens: Vec<u32> = (0..5).map(|k| ((batch.0 * 3 + k * 2) % 8) as u32).collect();
        Ok(MicroBatchPlan {
            sequences: vec![SequenceWork {
                positions: (0..4).collect(),
                targets: tokens[1..].to_vec(),
                tokens,
                hidden_at: Vec::new(),
            }],
            row_scale: 0.25,
            counts: BatchCounts::default(),
        })
    }

    fn hidden_grad(
        &mut self,
        _seq: usize,
        _positions: &[u32],
        _hidden: &[f32],
        _width: usize,
    ) -> Result<Vec<f32>, TrainError> {
        Err(TrainError::Refused("no outside loss".into()))
    }

    fn close(&mut self, row_sums: &[f64]) -> Result<MicroLoss, TrainError> {
        for (v, g) in self.values.iter().zip(self.grads.iter_mut()) {
            *g = Some(vec![0.05; v.len()]);
        }
        Ok(MicroLoss {
            total: row_sums.iter().sum::<f64>() * 0.25,
            channels: Vec::new(),
        })
    }

    fn host(&mut self) -> Option<&mut dyn HostParams> {
        Some(self)
    }

    fn host_ref(&self) -> Option<&dyn HostParams> {
        Some(self)
    }
}

/// Gate shared between the training thread and the background checkpoint worker
/// to prove deterministic overlap without timing-sensitive sleeps.
#[derive(Default)]
struct Gate {
    state: Mutex<(bool, bool)>, // (worker_entered, allow_finish)
    cv: Condvar,
}

impl Gate {
    fn worker_enter_and_wait(&self) {
        let mut s = self.state.lock().unwrap();
        s.0 = true;
        self.cv.notify_all();
        while !s.1 {
            let (guard, timeout) = self.cv.wait_timeout(s, Duration::from_secs(5)).unwrap();
            s = guard;
            assert!(
                !timeout.timed_out(),
                "timed out waiting for training thread to overlap with background checkpoint"
            );
        }
    }

    fn wait_for_worker_then_release(&self) -> bool {
        let mut s = self.state.lock().unwrap();
        while !s.0 {
            let (guard, timeout) = self.cv.wait_timeout(s, Duration::from_secs(5)).unwrap();
            s = guard;
            if timeout.timed_out() {
                return false;
            }
        }
        s.1 = true;
        self.cv.notify_all();
        true
    }
}

struct AsyncToySnapshot {
    payload: Vec<u8>,
    file_name: String,
    fail_io: bool,
    gate: Option<Arc<Gate>>,
}

impl ProviderSnapshot for AsyncToySnapshot {
    fn write_to_dir(self: Box<Self>, dir: &Path) -> Result<Vec<SavedProviderFile>, StepError> {
        if let Some(gate) = &self.gate {
            gate.worker_enter_and_wait();
        }
        if self.fail_io {
            return Err(StepError::Io("simulated worker disk full".into()));
        }
        let path = dir.join(&self.file_name);
        let file = std::fs::File::options()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| StepError::Io(e.to_string()))?;
        let mut w = HashingWriter::buffered(file);
        w.write_all(&self.payload)
            .map_err(|e| StepError::Io(e.to_string()))?;
        let (_, sha256, _) = w.finish_hex().map_err(|e| StepError::Io(e.to_string()))?;
        Ok(vec![SavedProviderFile {
            path,
            sha256: Some(sha256),
        }])
    }
}

/// Wraps [`ToyProvider`] to test async snapshot persistence, streaming SHA-256
/// digests, optional worker failure injection, and `Budget` accounting.
struct AsyncToyProvider {
    inner: ToyProvider,
    budget: Option<Budget>,
    fail_on_step: Option<u64>,
    gate_on_step: Option<(u64, Arc<Gate>)>,
}

impl AsyncToyProvider {
    fn new(inner: ToyProvider) -> Self {
        Self {
            inner,
            budget: None,
            fail_on_step: None,
            gate_on_step: None,
        }
    }
}

impl StepProvider for AsyncToyProvider {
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
        hyper: &AdamWHyper,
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
    fn budget(&self) -> Option<&Budget> {
        self.budget.as_ref()
    }
    fn snapshot_state_with(
        &mut self,
        context: &CheckpointContext,
    ) -> Result<Option<Box<dyn ProviderSnapshot>>, StepError> {
        let scratch = TempDir::new("snap");
        let files = self.inner.save_state_with(&scratch.0, context)?;
        assert_eq!(files.len(), 1);
        let file_name = files[0].file_name().unwrap().to_string_lossy().into_owned();
        let payload = std::fs::read(&files[0]).map_err(|e| StepError::Io(e.to_string()))?;
        let gate = self
            .gate_on_step
            .as_ref()
            .filter(|(s, _)| *s == context.optimizer_step)
            .map(|(_, g)| Arc::clone(g));
        Ok(Some(Box::new(AsyncToySnapshot {
            payload,
            file_name,
            fail_io: self.fail_on_step == Some(context.optimizer_step),
            gate,
        })))
    }
}

fn cfg(total_steps: u64, ckpt_dir: &Path, every: u64, epochs: u64) -> TrainConfig {
    let schedule = LrSchedule::new(1e-2, total_steps, 1, 1e-3).unwrap();
    TrainConfig {
        epoch: 0,
        epochs,
        seed: 7,
        schedule,
        grad_accum: 1,
        optimizer: OptimizerRecipe {
            lr: schedule.peak_lr(),
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        cap: WallClockCap::new(60.0).unwrap(),
        checkpoint: Some(CheckpointPolicy {
            dir: ckpt_dir.to_path_buf(),
            every,
        }),
        eta: None,
    }
}

fn batches(n: u64) -> Vec<Result<Batch, TrainError>> {
    (0..n).map(|i| Ok(Batch(i))).collect()
}

#[test]
fn async_checkpoint_overlaps_with_next_training_step() {
    let dir = TempDir::new("overlap");
    let gate = Arc::new(Gate::default());
    let mut provider = AsyncToyProvider::new(ToyProvider::new(8, 4, 2, 42).unwrap());
    provider.gate_on_step = Some((2, Arc::clone(&gate)));
    let mut obj = Obj::new(vec![vec![0.1, 0.2, 0.3, 0.4]]);

    let mut step3_overlapped = false;
    let mut on_progress = |progress: &Progress| {
        // Step 2 (progress.record.optimizer_step == 1) submits the background checkpoint.
        // On step 3 (progress.record.optimizer_step == 2), the background worker for step 2
        // must already be running in parallel.
        if progress.record.optimizer_step == 2 {
            step3_overlapped = gate.wait_for_worker_then_release();
        }
    };
    let res = train(
        &mut provider,
        &mut obj,
        batches(4),
        &cfg(4, &dir.0, 2, 1),
        &MonotonicClock::new(),
        None,
        &mut Hooks {
            on_progress: Some(&mut on_progress),
        },
    )
    .unwrap();

    assert!(
        step3_overlapped,
        "step 3 must run while step 2's background checkpoint worker is active"
    );
    let ckpt = res.final_checkpoint.expect("final checkpoint written");
    let resumed = ResumeState::read(&ckpt).unwrap();
    assert_eq!(resumed.optimizer_step, 4);
}

#[test]
fn async_and_sync_checkpoints_are_byte_identical_and_resume_bit_identical() {
    let sync_dir = TempDir::new("sync");
    let async_dir = TempDir::new("async");

    let mut sync_p = ToyProvider::new(8, 4, 2, 42).unwrap();
    let mut sync_obj = Obj::new(vec![vec![0.5, -0.25, 0.125, 0.75]]);
    let sync_res = train(
        &mut sync_p,
        &mut sync_obj,
        batches(6),
        &cfg(6, &sync_dir.0, 2, 1),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    let mut async_p = AsyncToyProvider::new(ToyProvider::new(8, 4, 2, 42).unwrap());
    let mut async_obj = Obj::new(vec![vec![0.5, -0.25, 0.125, 0.75]]);
    let async_res = train(
        &mut async_p,
        &mut async_obj,
        batches(6),
        &cfg(6, &async_dir.0, 2, 1),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    let sync_ckpt = sync_res.final_checkpoint.as_ref().unwrap();
    let async_ckpt = async_res.final_checkpoint.as_ref().unwrap();
    assert_eq!(
        std::fs::read(sync_ckpt.join("trainer.json")).unwrap(),
        std::fs::read(async_ckpt.join("trainer.json")).unwrap(),
        "trainer.json must be byte-for-byte identical between sync and async checkpoints"
    );
    assert_eq!(
        std::fs::read(sync_ckpt.join("host.f32")).unwrap(),
        std::fs::read(async_ckpt.join("host.f32")).unwrap(),
        "host.f32 must be byte-for-byte identical"
    );

    // Cut at step 3 asynchronously, resume, and compare bit-for-bit against the 6-step run.
    let split_dir = TempDir::new("split");
    let mut p1 = AsyncToyProvider::new(ToyProvider::new(8, 4, 2, 42).unwrap());
    let mut o1 = Obj::new(vec![vec![0.5, -0.25, 0.125, 0.75]]);
    let part1 = train(
        &mut p1,
        &mut o1,
        batches(3),
        &cfg(6, &split_dir.0, 2, 1),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    let resume = ResumeState::read(part1.final_checkpoint.as_ref().unwrap()).unwrap();
    let mut p2 = AsyncToyProvider::new(ToyProvider::new(8, 4, 2, 42).unwrap());
    let mut o2 = Obj::new(vec![vec![0.0; 4]]);
    let part2 = train(
        &mut p2,
        &mut o2,
        batches(6),
        &cfg(6, &split_dir.0, 2, 1),
        &MonotonicClock::new(),
        Some(resume),
        &mut Hooks::default(),
    )
    .unwrap();

    assert_eq!(part2.loss_log, sync_res.loss_log);
    assert_eq!(part2.steps, sync_res.steps);
    assert_eq!(
        p2.read_parameters().unwrap(),
        sync_p.read_parameters().unwrap()
    );
    assert_eq!(o2.values, sync_obj.values);
}

#[test]
fn async_worker_io_failure_surfaces_at_next_checkpoint_without_corrupting_previous() {
    let dir = TempDir::new("fail-boundary");
    let mut provider = AsyncToyProvider::new(ToyProvider::new(8, 4, 2, 42).unwrap());
    provider.fail_on_step = Some(4);
    let mut obj = Obj::new(vec![vec![0.25, 0.5, 0.75, 1.0]]);

    let err = train(
        &mut provider,
        &mut obj,
        batches(6),
        &cfg(6, &dir.0, 2, 1),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Step(StepError::Io(msg)) if msg.contains("simulated worker disk full")),
        "expected worker IO error, got {err:?}"
    );

    // Step 2's completed checkpoint must remain intact and readable.
    let prev = dir.0.join("ckpt-00000002");
    assert!(prev.is_dir(), "previous checkpoint must not be removed");
    let state = ResumeState::read(&prev).unwrap();
    assert_eq!(state.optimizer_step, 2);
}

#[test]
fn async_worker_io_failure_surfaces_at_train_core_exit_without_corrupting_previous() {
    let dir = TempDir::new("fail-exit");
    let mut provider = AsyncToyProvider::new(ToyProvider::new(8, 4, 2, 42).unwrap());
    provider.fail_on_step = Some(4);
    let mut obj = Obj::new(vec![vec![0.25, 0.5, 0.75, 1.0]]);

    // 5 steps: step 2 succeeds, step 4 fails in the background, step 5 finishes,
    // and train_core drains the worker before exiting.
    let err = train(
        &mut provider,
        &mut obj,
        batches(5),
        &cfg(5, &dir.0, 2, 1),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err, TrainError::Step(StepError::Io(msg)) if msg.contains("simulated worker disk full")),
        "expected worker IO error at exit, got {err:?}"
    );

    let prev = dir.0.join("ckpt-00000002");
    assert!(prev.is_dir(), "previous checkpoint must remain intact");
    let state = ResumeState::read(&prev).unwrap();
    assert_eq!(state.optimizer_step, 2);
}

#[test]
fn async_checkpoint_charges_host_snapshot_to_budget_and_releases_on_completion() {
    let dir = TempDir::new("budget");
    let budget = Budget::new(1 << 20);
    let gate = Arc::new(Gate::default());
    let mut provider = AsyncToyProvider::new(ToyProvider::new(8, 4, 2, 42).unwrap());
    provider.budget = Some(budget.clone());
    provider.gate_on_step = Some((2, Arc::clone(&gate)));
    let mut obj = Obj::new(vec![vec![0.1; 128]]);

    let mut live_during_worker = 0u64;
    let mut on_progress = |progress: &Progress| {
        if progress.record.optimizer_step == 2 {
            // Wait until worker is running, inspect live budget, then release worker.
            let mut s = gate.state.lock().unwrap();
            while !s.0 {
                let (guard, timeout) = gate.cv.wait_timeout(s, Duration::from_secs(5)).unwrap();
                s = guard;
                assert!(!timeout.timed_out());
            }
            live_during_worker = budget.live_bytes().unwrap();
            s.1 = true;
            gate.cv.notify_all();
        }
    };
    train(
        &mut provider,
        &mut obj,
        batches(3),
        &cfg(3, &dir.0, 2, 1),
        &MonotonicClock::new(),
        None,
        &mut Hooks {
            on_progress: Some(&mut on_progress),
        },
    )
    .unwrap();

    // 128 f32 values + 128 m + 128 v = 384 * 4 = 1536 bytes.
    assert_eq!(live_during_worker, 128 * 3 * 4);
    assert_eq!(
        budget.live_bytes().unwrap(),
        0,
        "budget reservation must be released once worker drops snapshot"
    );
}

#[test]
fn async_checkpoint_drains_cleanly_across_multiple_epochs() {
    let sync_dir = TempDir::new("epochs-sync");
    let async_dir = TempDir::new("epochs-async");

    let mut sync_p = ToyProvider::new(8, 4, 2, 42).unwrap();
    let mut sync_obj = Obj::new(vec![vec![0.1, 0.2, 0.3, 0.4]]);
    let sync_res = train_epochs(
        &mut sync_p,
        &mut sync_obj,
        |_| {
            Ok(EpochSource {
                batches: batches(3),
                count: 3,
            })
        },
        &cfg(6, &sync_dir.0, 2, 2),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    let mut async_p = AsyncToyProvider::new(ToyProvider::new(8, 4, 2, 42).unwrap());
    let mut async_obj = Obj::new(vec![vec![0.1, 0.2, 0.3, 0.4]]);
    let async_res = train_epochs(
        &mut async_p,
        &mut async_obj,
        |_| {
            Ok(EpochSource {
                batches: batches(3),
                count: 3,
            })
        },
        &cfg(6, &async_dir.0, 2, 2),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    assert_eq!(async_res.loss_log, sync_res.loss_log);
    assert_eq!(async_res.steps, sync_res.steps);
    assert_eq!(
        async_p.read_parameters().unwrap(),
        sync_p.read_parameters().unwrap()
    );
    assert_eq!(async_obj.values, sync_obj.values);
}
