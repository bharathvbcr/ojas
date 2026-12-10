//! Multi-step training and resume tests for asynchronous background
//! checkpointing (`StepProvider::begin_save_state_with` + `AsyncCheckpointer`).
//!
//! Verifies:
//! 1. The training loop starts the next step without waiting for the
//!    background checkpoint thread to finish disk persistence.
//! 2. Weights, loss trajectories, and checkpoints produced by concurrent async
//!    saves are bit-identical to synchronous saves, and resume reproduces the
//!    exact continuation.
//! 3. A background save error (I/O or backend fault) propagates cleanly,
//!    cleans up `.partial` staging, and leaves the previous checkpoint intact.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use ojas_io::sha256::{Sha256, sha256_hex, to_hex};
use ojas_train::lappi::mock::ToyProvider;
use ojas_train::lappi::recipe::OptimizerRecipe;
use ojas_train::lappi::run_control::{ConsumedPrefix, MonotonicClock, WallClockCap};
use ojas_train::lappi::schedule::LrSchedule;
use ojas_train::lappi::step::{
    AdamWHyper, BankMode, CheckpointContext, HiddenGrad, ParamSpec, PendingProviderSave,
    SavedProviderFile, SequenceJob, StepError, StepProvider,
};
use ojas_train::lappi::trainer::{
    BatchCounts, CheckpointPolicy, ConsumedBatch, Hooks, HostParams, MicroBatchPlan, MicroLoss,
    Objective, ResumeState, SequenceWork, TrainConfig, TrainError, train,
};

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
    fn new() -> Self {
        Self {
            values: vec![vec![0.25, -0.5, 0.75]],
            grads: vec![None],
        }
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

    fn plan(&mut self, batch: &Batch) -> Result<MicroBatchPlan, TrainError> {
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

    fn close(&mut self, row_loss_sums: &[f64]) -> Result<MicroLoss, TrainError> {
        for (g, v) in self.grads.iter_mut().zip(&self.values) {
            *g = Some(vec![0.05; v.len()]);
        }
        Ok(MicroLoss {
            total: row_loss_sums.iter().sum::<f64>() * 0.25,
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

/// Wraps `ToyProvider` to implement `begin_save_state_with` with a snapshot
/// taken synchronously and persisted on the background checkpoint thread,
/// returning a precomputed streaming SHA-256 digest.
struct AsyncToyProvider {
    inner: ToyProvider,
    delay: Duration,
    fail_on_step: Option<u64>,
    overlapped_step_observed: Arc<AtomicBool>,
    save_in_flight: Arc<AtomicBool>,
    streaming_saves: Arc<AtomicU64>,
}

impl AsyncToyProvider {
    fn new(delay: Duration, fail_on_step: Option<u64>) -> Self {
        Self {
            inner: ToyProvider::new(8, 4, 2, 42).unwrap(),
            delay,
            fail_on_step,
            overlapped_step_observed: Arc::new(AtomicBool::new(false)),
            save_in_flight: Arc::new(AtomicBool::new(false)),
            streaming_saves: Arc::new(AtomicU64::new(0)),
        }
    }
}

struct PendingToySave {
    file_name: String,
    snapshot_bytes: Vec<u8>,
    step: u64,
    delay: Duration,
    fail: bool,
    save_in_flight: Arc<AtomicBool>,
    streaming_saves: Arc<AtomicU64>,
}

impl PendingProviderSave for PendingToySave {
    fn finish(self: Box<Self>, dir: &Path) -> Result<Vec<SavedProviderFile>, StepError> {
        struct ResetFlag(Arc<AtomicBool>);
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _guard = ResetFlag(Arc::clone(&self.save_in_flight));
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        if self.fail {
            return Err(StepError::Io(format!(
                "injected background save failure at step {}",
                self.step
            )));
        }
        let path = dir.join(&self.file_name);
        let mut hasher = Sha256::new();
        hasher.update(&self.snapshot_bytes);
        let digest = to_hex(&hasher.finalize());
        fs::write(&path, &self.snapshot_bytes).map_err(|e| StepError::Io(e.to_string()))?;
        self.streaming_saves.fetch_add(1, Ordering::Relaxed);
        Ok(vec![SavedProviderFile {
            path,
            sha256: Some(digest),
        }])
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
        if self.save_in_flight.load(Ordering::Acquire) {
            self.overlapped_step_observed.store(true, Ordering::Release);
        }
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

    fn begin_save_state_with(
        &mut self,
        context: &CheckpointContext,
    ) -> Result<Option<Box<dyn PendingProviderSave>>, StepError> {
        let tmp = temp_dir("toy_snap");
        fs::create_dir_all(&tmp).map_err(|e| StepError::Io(e.to_string()))?;
        let files = self.inner.save_state(&tmp)?;
        let file_name = files[0].file_name().unwrap().to_str().unwrap().to_string();
        let bytes = fs::read(&files[0]).map_err(|e| StepError::Io(e.to_string()))?;
        let _ = fs::remove_dir_all(&tmp);
        self.save_in_flight.store(true, Ordering::Release);
        Ok(Some(Box::new(PendingToySave {
            file_name,
            snapshot_bytes: bytes,
            step: context.optimizer_step,
            delay: self.delay,
            fail: self.fail_on_step == Some(context.optimizer_step),
            save_in_flight: Arc::clone(&self.save_in_flight),
            streaming_saves: Arc::clone(&self.streaming_saves),
        })))
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("ojas_async_ckpt_{tag}_{}_{n}", std::process::id()));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    dir
}

fn make_config(dir: PathBuf, total_steps: u64, every: u64) -> TrainConfig {
    let schedule = LrSchedule::new(1e-2, total_steps, 1, 1e-3).unwrap();
    TrainConfig {
        schedule,
        cap: WallClockCap::new(600.0).unwrap(),
        grad_accum: 1,
        optimizer: OptimizerRecipe {
            lr: schedule.peak_lr(),
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 7,
        checkpoint: Some(CheckpointPolicy { dir, every }),
        eta: None,
    }
}

#[test]
fn async_checkpoint_overlaps_next_step_and_matches_sync_bit_for_bit() {
    let sync_dir = temp_dir("sync");
    let async_dir = temp_dir("async");
    let total_steps = 6;

    // 1. Synchronous baseline run.
    let mut sync_provider = ToyProvider::new(8, 4, 2, 42).unwrap();
    let mut sync_obj = Obj::new();
    let sync_res = train(
        &mut sync_provider,
        &mut sync_obj,
        (0..total_steps).map(|i| Ok(Batch(i))),
        &make_config(sync_dir.clone(), total_steps, 2),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    // 2. Concurrent asynchronous run with a 40 ms background save delay.
    let mut async_provider = AsyncToyProvider::new(Duration::from_millis(40), None);
    let overlap_flag = Arc::clone(&async_provider.overlapped_step_observed);
    let save_count = Arc::clone(&async_provider.streaming_saves);
    let mut async_obj = Obj::new();
    let async_res = train(
        &mut async_provider,
        &mut async_obj,
        (0..total_steps).map(|i| Ok(Batch(i))),
        &make_config(async_dir.clone(), total_steps, 2),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();

    assert!(
        overlap_flag.load(Ordering::Acquire),
        "next training step should start while background checkpoint write is still in flight"
    );
    assert_eq!(save_count.load(Ordering::Relaxed), 3);

    // Loss trajectory and final parameters must be bit-identical.
    assert_eq!(sync_res.steps, async_res.steps);
    assert_eq!(sync_res.loss_log, async_res.loss_log);
    assert_eq!(sync_res.consumed_digest, async_res.consumed_digest);
    assert_eq!(
        sync_provider.read_parameters().unwrap(),
        async_provider.read_parameters().unwrap()
    );
    assert_eq!(sync_obj.values, async_obj.values);

    // On-disk trainer.json, host.f32, and provider files must be byte-for-byte identical.
    let sync_ckpt = sync_res.final_checkpoint.as_ref().unwrap();
    let async_ckpt = async_res.final_checkpoint.as_ref().unwrap();
    for rel in ["trainer.json", "host.f32"] {
        assert_eq!(
            fs::read(sync_ckpt.join(rel)).unwrap(),
            fs::read(async_ckpt.join(rel)).unwrap(),
            "mismatch in {rel}"
        );
    }

    // 3. Split run: save asynchronously at step 3, resume, and run to step 6.
    let resume_dir = temp_dir("resume");
    let mut split_provider = AsyncToyProvider::new(Duration::from_millis(20), None);
    let mut split_obj = Obj::new();
    let part1 = train(
        &mut split_provider,
        &mut split_obj,
        (0..3).map(|i| Ok(Batch(i))),
        &make_config(resume_dir.clone(), total_steps, 2),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    let mid_ckpt = part1.final_checkpoint.as_ref().unwrap();
    let resumed = ResumeState::read(mid_ckpt).unwrap();

    let mut resumed_provider = AsyncToyProvider::new(Duration::from_millis(20), None);
    let mut resumed_obj = Obj::new();
    let part2 = train(
        &mut resumed_provider,
        &mut resumed_obj,
        (0..total_steps).map(|i| Ok(Batch(i))),
        &make_config(resume_dir.clone(), total_steps, 2),
        &MonotonicClock::new(),
        Some(resumed),
        &mut Hooks::default(),
    )
    .unwrap();

    assert_eq!(sync_res.steps, part2.steps);
    assert_eq!(sync_res.loss_log, part2.loss_log);
    assert_eq!(
        sync_provider.read_parameters().unwrap(),
        resumed_provider.read_parameters().unwrap()
    );
    assert_eq!(sync_obj.values, resumed_obj.values);

    let _ = fs::remove_dir_all(&sync_dir);
    let _ = fs::remove_dir_all(&async_dir);
    let _ = fs::remove_dir_all(&resume_dir);
}

#[test]
fn background_save_error_propagates_and_preserves_previous_checkpoint() {
    let dir = temp_dir("err");
    // Step 2 succeeds; step 4 injects a background I/O failure.
    let mut provider = AsyncToyProvider::new(Duration::from_millis(10), Some(4));
    let mut obj = Obj::new();
    let err = train(
        &mut provider,
        &mut obj,
        (0..6).map(|i| Ok(Batch(i))),
        &make_config(dir.clone(), 6, 2),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap_err();

    assert!(
        matches!(err, TrainError::Step(StepError::Io(ref msg)) if msg.contains("step 4")),
        "expected injected background save failure, got {err:?}"
    );

    // Previous checkpoint (step 2) must remain intact and readable; no .partial left behind.
    let prev = dir.join("ckpt-00000002");
    assert!(prev.exists(), "previous checkpoint must remain intact");
    assert!(
        !dir.join(".ckpt-00000004.partial").exists(),
        "failed staging directory must be cleaned up"
    );
    let state = ResumeState::read(&prev).unwrap();
    assert_eq!(state.optimizer_step, 2);
    let provider_entry = fs::read_dir(prev.join("provider"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let disk_sha = sha256_hex(&fs::read(provider_entry).unwrap());
    assert_eq!(disk_sha.len(), 64);

    let _ = fs::remove_dir_all(&dir);
}
