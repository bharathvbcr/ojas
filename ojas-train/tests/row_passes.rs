//! The loop's passes (`trainer::row_passes`, contract item 8 of `ojas_core::step`): a provider
//! that answers one sequence per pass for every width (the default) is driven exactly as the
//! per-row loop drove it, call for call and bit for bit; one that answers more gets the
//! micro-batch's sequences grouped by width, the outside loss handed back per row with each row's
//! own positions, and the row sums returned in plan order.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use ojas_train::lm::WindowBatch;
use ojas_train::mock::ToyProvider;
use ojas_train::recipe::OptimizerRecipe;
use ojas_train::run_control::{MonotonicClock, WallClockCap};
use ojas_train::schedule::LrSchedule;
use ojas_train::step::{
    AdamWConfig, BankMode, HiddenGrad, ParamSpec, SequenceJob, StepError, StepProvider,
};
use ojas_train::trainer::{
    BatchCounts, Hooks, HostParams, MicroBatchPlan, MicroLoss, NonFinitePolicy, Objective,
    SequenceWork, TrainConfig, TrainError, TrainResult, Trainer,
};

const STEPS: u64 = 3;
/// The widths of a micro-batch's five sequences: two widths, interleaved.
const WIDTHS: [usize; 5] = [4, 6, 4, 6, 4];

/// What the objective saw: each `hidden_grad` call (sequence, positions) and each `close`.
#[derive(Debug, Default)]
struct Seen {
    outside: Vec<(usize, Vec<u32>)>,
    closes: Vec<Vec<f64>>,
}

/// Five sequences per window, of [`WIDTHS`]; even sequences read an outside loss at position 0
/// and their last position, odd ones read none.
struct Split {
    seen: Rc<RefCell<Seen>>,
}

impl Objective for Split {
    type Batch = WindowBatch;

    fn run_kind(&self) -> &'static str {
        "ft"
    }

    fn shard_digest(&self) -> Option<&str> {
        None
    }

    fn plan(&mut self, batch: &WindowBatch) -> Result<MicroBatchPlan, TrainError> {
        let sequences = WIDTHS
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let tokens: Vec<u32> = (0..w)
                    .map(|k| batch.tokens[(k + i) % batch.tokens.len()])
                    .collect();
                SequenceWork {
                    positions: vec![(w - 2) as u32],
                    targets: vec![tokens[w - 1]],
                    hidden_at: if i % 2 == 0 {
                        vec![0, (w - 1) as u32]
                    } else {
                        Vec::new()
                    },
                    tokens,
                }
            })
            .collect();
        Ok(MicroBatchPlan {
            sequences,
            row_scale: 1.0 / WIDTHS.len() as f32,
            counts: BatchCounts::default(),
        })
    }

    fn hidden_grad(
        &mut self,
        seq: usize,
        positions: &[u32],
        hidden: &[f32],
        width: usize,
    ) -> Result<Vec<f32>, TrainError> {
        assert_eq!(hidden.len(), positions.len() * width);
        self.seen
            .borrow_mut()
            .outside
            .push((seq, positions.to_vec()));
        Ok(hidden.iter().map(|x| 0.1 * x).collect())
    }

    fn close(&mut self, row_loss_sums: &[f64]) -> Result<MicroLoss, TrainError> {
        self.seen.borrow_mut().closes.push(row_loss_sums.to_vec());
        Ok(MicroLoss {
            total: row_loss_sums.iter().sum::<f64>() / WIDTHS.len() as f64,
            channels: Vec::new(),
        })
    }

    fn host(&mut self) -> Option<&mut dyn HostParams> {
        None
    }

    fn host_ref(&self) -> Option<&dyn HostParams> {
        None
    }
}

/// How the wrapper answers and behaves.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The trait's own `batch_rows` (1).
    Default,
    /// `batch_rows` answers this many (capped at the count), and the pass runs through the trait's
    /// default `accumulate_batch` on the toy (one row at a time).
    Rows(usize),
    /// Answers more than it was asked for.
    TooMany,
    /// Answers 2 and calls the outside loss with row 1's position before row 0's.
    OutOfOrder,
}

/// `(widths of the jobs, is it a pass of several)` per call, in order.
type CallLog = Rc<RefCell<Vec<(Vec<usize>, bool)>>>;

/// A [`ToyProvider`] that records every `accumulate` and every pass.
struct Passes {
    inner: ToyProvider,
    mode: Mode,
    /// `(widths of the jobs, is it a pass of several)` per call, in order.
    calls: CallLog,
}

impl StepProvider for Passes {
    fn parameters(&self) -> &[ParamSpec] {
        self.inner.parameters()
    }
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn batch_rows(&mut self, width: usize, want: usize) -> Result<usize, StepError> {
        match self.mode {
            Mode::Default => self.inner.batch_rows(width, want),
            Mode::Rows(n) => Ok(n.min(want)),
            Mode::TooMany => Ok(want + 1),
            Mode::OutOfOrder => Ok(2.min(want)),
        }
    }
    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        self.calls
            .borrow_mut()
            .push((vec![job.tokens.len()], false));
        self.inner.accumulate(job, mode, external)
    }
    fn accumulate_batch(
        &mut self,
        jobs: &[SequenceJob<'_>],
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<Vec<f64>, StepError> {
        self.calls
            .borrow_mut()
            .push((jobs.iter().map(|j| j.tokens.len()).collect(), true));
        if self.mode == Mode::OutOfOrder {
            let t = jobs[0].tokens.len() as u32;
            let width = self.inner.hidden_size();
            let cb = external.expect("a callback");
            cb(&[t, 0], &vec![0.0; 2 * width])?;
            return Ok(vec![0.0; jobs.len()]);
        }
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
        format!("passes over {}", self.inner.describe())
    }
    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        self.inner.save_state(dir)
    }
    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        self.inner.load_state(dir)
    }
}

fn toy() -> ToyProvider {
    ToyProvider::new(8, 4, 2, 42).expect("toy provider")
}

fn config() -> TrainConfig {
    TrainConfig {
        schedule: LrSchedule::new(1e-2, STEPS, 1, 1e-3).expect("schedule"),
        cap: WallClockCap::new(3600.0).expect("cap"),
        grad_accum: 1,
        optimizer: OptimizerRecipe {
            lr: 1e-2,
            beta2: 0.999,
            lower_layers: None,
            matrix_lr: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 3,
        checkpoint: None,
        eta: None,
        on_nonfinite: NonFinitePolicy::Abort,
        tokenizer_hash: [0u8; 32],
        git_sha: [0u8; 20],
    }
}

fn batches() -> Vec<Result<WindowBatch, TrainError>> {
    (0..STEPS)
        .map(|i| {
            let ids: Vec<u32> = (0..8).map(|k| ((i * 3 + k * 5) % 8) as u32).collect();
            WindowBatch::full(i, &ids)
        })
        .collect()
}

type Calls = Vec<(Vec<usize>, bool)>;

fn run(mode: Mode) -> (Result<TrainResult, TrainError>, Calls, Seen, Vec<Vec<f32>>) {
    let seen = Rc::new(RefCell::new(Seen::default()));
    let calls = Rc::new(RefCell::new(Vec::new()));
    let p = Passes {
        inner: toy(),
        mode,
        calls: Rc::clone(&calls),
    };
    let mut trainer = Trainer::new(p, config());
    let result = trainer.train(
        &mut Split {
            seen: Rc::clone(&seen),
        },
        batches(),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    );
    let params = trainer.provider().inner.values().to_vec();
    drop(trainer);
    let calls = Rc::try_unwrap(calls).expect("one owner").into_inner();
    let seen = Rc::try_unwrap(seen).expect("one owner").into_inner();
    (result, calls, seen, params)
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter()
        .map(|x| x.iter().map(|f| f.to_bits()).collect())
        .collect()
}

#[test]
fn a_provider_answering_one_row_is_driven_row_by_row_in_plan_order() {
    let (plain, calls, seen, params) = run(Mode::Default);
    let plain = plain.expect("train");
    // Every call is a single accumulate, in the plan's order, every micro-batch.
    let want: Calls = (0..STEPS)
        .flat_map(|_| WIDTHS.iter().map(|&w| (vec![w], false)))
        .collect();
    assert_eq!(calls, want);
    let order: Vec<usize> = seen.outside.iter().map(|(s, _)| *s).collect();
    assert_eq!(order, [0, 2, 4].repeat(STEPS as usize));

    // The bare toy, through the loop, is the same run bit for bit: the wrapper and the default
    // `batch_rows` change nothing.
    let mut bare = Trainer::new(toy(), config());
    let seen_bare = Rc::new(RefCell::new(Seen::default()));
    let direct = bare
        .train(
            &mut Split {
                seen: Rc::clone(&seen_bare),
            },
            batches(),
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .expect("train");
    let losses =
        |r: &TrainResult| -> Vec<u64> { r.steps.iter().map(|s| s.loss.to_bits()).collect() };
    assert_eq!(losses(&plain), losses(&direct));
    assert_eq!(bits(&params), bits(bare.provider().values()));
}

#[test]
fn passes_of_several_rows_group_by_width_and_return_rows_in_plan_order() {
    let (per_row, _, seen_rows, _) = run(Mode::Default);
    let per_row = per_row.expect("train");
    let (batched, calls, seen, params) = run(Mode::Rows(2));
    let batched = batched.expect("train");
    // Width 4 first (it appears first): rows 0 and 2, then row 4; then width 6: rows 1 and 3.
    let want: Calls = (0..STEPS)
        .flat_map(|_| [(vec![4, 4], true), (vec![4], false), (vec![6, 6], true)])
        .collect();
    assert_eq!(calls, want);
    // The outside loss: each row with its own positions, rows of a pass in order.
    let first: Vec<(usize, Vec<u32>)> = seen.outside.iter().take(3).cloned().collect();
    assert_eq!(
        first,
        vec![(0, vec![0, 3]), (2, vec![0, 3]), (4, vec![0, 3])]
    );
    // The first micro-batch runs on the same parameters either way, so its row sums are the
    // per-row loop's, in plan order.
    assert_eq!(seen.closes[0], seen_rows.closes[0]);
    assert_eq!(batched.steps.len(), per_row.steps.len());
    assert!(params.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn a_provider_answering_more_rows_than_asked_is_refused() {
    let (r, calls, _, _) = run(Mode::TooMany);
    match r {
        Err(TrainError::Refused(m)) => assert!(m.contains("sequences per pass"), "{m}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert!(calls.is_empty(), "refused before any sequence ran");
}

#[test]
fn an_outside_loss_out_of_row_order_is_refused() {
    let (r, _, seen, _) = run(Mode::OutOfOrder);
    assert!(r.is_err(), "the out-of-order callback must fail the step");
    assert!(
        seen.outside.len() <= 1,
        "at most row 1's call ran before the order was refused"
    );
    assert!(seen.closes.is_empty(), "no micro-batch closed");
}
