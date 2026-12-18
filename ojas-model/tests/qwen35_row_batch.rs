//! Several sequences in one pass (`TapeStepProvider::accumulate_batch` under a `RowBatch` other
//! than `Off`, `ojas_core::step` item 8), CPU, on the widened tiny fixture (`qwen35_tiny`, rank
//! 4 / alpha 8 adapters from `qwen35_tiny_lora`):
//!
//! - one sequence, and every sequence under `Off`, is the per-row path bit for bit;
//! - a pass of three gives each row's value and the bank's gradient within rounding of the
//!   per-row path, repeats bit for bit, and hands the outside loss every row's positions in one
//!   call at flat indices;
//! - the pass size is measured: `Auto` keeps the most rows a dry run fits under the pre-flight's
//!   cap, `Rows(n)` refuses a count that does not fit, and a pass the measure did not admit is
//!   refused whole, never run with fewer.

mod common;
mod qwen35_common;

use std::num::NonZeroUsize;
use std::sync::OnceLock;

use ojas_core::{
    forward_backend_methods, BackendCore, BackendFloat, BackendId, BackendInt, BackendModule,
    BackendOptim, Budget, DType, Numerics, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_io::sha256::open_sha256_hex;
use ojas_model::preflight::{Calibration, Point};
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{DeviceHooks, LoraInit, OpenConfig, RowFit, TapeStepProvider};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::step::{
    BankMode, RowBatch, RowTargets, SequenceJob, StepError, StepProvider,
};
use qwen35_common::lora::*;
use qwen35_common::*;

const BASE_FILE: &str = "model.safetensors";
const WIDEST: usize = 16;
const W: usize = 12;
/// A pass's values and gradients differ from the per-row path's only by the order the weight
/// gradients are summed in: on the CPU's exact numerics that is rounding, far under this.
const ROUNDING: f64 = 1e-5;

fn base_identity() -> BaseIdentity {
    static SHA: OnceLock<String> = OnceLock::new();
    let sha = SHA
        .get_or_init(|| open_sha256_hex(&dir().join(BASE_FILE)).unwrap().1)
        .clone();
    BaseIdentity {
        file_name: BASE_FILE.to_string(),
        sha256: sha,
        quantizer: None,
        shards: Vec::new(),
    }
}

fn open_config() -> OpenConfig {
    OpenConfig {
        spec: spec(),
        prefix: PREFIX.to_string(),
        base_path: dir().join(BASE_FILE),
        base_file: None,
        base_id: base_identity(),
        linears: DType::F32,
        table: DType::F32,
        widest: WIDEST,
        chunk: DEFAULT_CE_CHUNK,
        activations: ActivationCheckpoint::Off,
    }
}

fn lora_init() -> LoraInit {
    LoraInit {
        config: config(),
        targets: targets(),
        adapters: fixture_sites(&lora_file(), true),
    }
}

fn open() -> TapeStepProvider<CpuBackend> {
    TapeStepProvider::open_lora(cpu(), DeviceHooks::default(), open_config(), lora_init()).unwrap()
}

/// An owned sequence job.
struct Job {
    tokens: Vec<u32>,
    positions: Vec<u32>,
    targets: Vec<u32>,
    hidden: Vec<u32>,
    scale: f32,
}

impl Job {
    fn view(&self) -> SequenceJob<'_> {
        SequenceJob {
            tokens: &self.tokens,
            rows: RowTargets {
                positions: &self.positions,
                targets: &self.targets,
                scale: self.scale,
            },
            hidden_at: &self.hidden,
        }
    }
}

/// `t` tokens, rows at the second half, next-token targets, and (optionally) the outside loss
/// reading the first and last position.
fn job(t: usize, salt: usize, scale: f32, with_hidden: bool) -> Job {
    let tokens: Vec<u32> = (0..t)
        .map(|i| ((i * 37 + salt * 101 + 11) % 8320) as u32)
        .collect();
    let positions: Vec<u32> = (t / 2..t).map(|p| p as u32).collect();
    let targets = positions
        .iter()
        .map(|&p| tokens[(p as usize + 1) % t])
        .collect();
    Job {
        tokens,
        positions,
        targets,
        hidden: if with_hidden {
            vec![0, (t - 1) as u32]
        } else {
            Vec::new()
        },
        scale,
    }
}

/// Three rows of width [`W`]: an outside loss on the first and last, a smaller scale on the
/// second, scale 0 (value only) on none.
fn three() -> Vec<Job> {
    vec![
        job(W, 1, 1.0, true),
        job(W, 2, 0.5, false),
        job(W, 3, 1.0, true),
    ]
}

fn outside(_: &[u32], hidden: &[f32]) -> Result<Vec<f32>, StepError> {
    Ok(hidden.iter().map(|x| 0.01 * x).collect())
}

fn bits(v: &[Vec<f32>]) -> Vec<Vec<u32>> {
    v.iter()
        .map(|x| x.iter().map(|f| f.to_bits()).collect())
        .collect()
}

fn max_rel(got: &[Vec<f32>], want: &[Vec<f32>]) -> f64 {
    assert_eq!(got.len(), want.len());
    let peak = want
        .iter()
        .flatten()
        .fold(0.0f64, |p, x| p.max(f64::from(x.abs())));
    assert!(peak > 0.0, "an all-zero reference checks nothing");
    let diff = got
        .iter()
        .flatten()
        .zip(want.iter().flatten())
        .fold(0.0f64, |d, (a, b)| d.max(f64::from((a - b).abs())));
    diff / peak
}

/// The per-row path: each job its own `accumulate`, the first overwriting.
fn per_row<B: ojas_core::Backend>(p: &mut TapeStepProvider<B>, jobs: &[Job]) -> Vec<f64> {
    jobs.iter()
        .enumerate()
        .map(|(r, j)| {
            let mode = if r == 0 {
                BankMode::Overwrite
            } else {
                BankMode::Add
            };
            let mut ext = outside;
            let cb: Option<&mut ojas_train::lappi::step::HiddenGrad<'_>> = if j.hidden.is_empty() {
                None
            } else {
                Some(&mut ext)
            };
            p.accumulate(&j.view(), mode, cb).unwrap()
        })
        .collect()
}

/// `jobs` through `accumulate_batch` under `mode`, recording each outside-loss call.
fn as_pass<B: ojas_core::Backend>(
    p: &mut TapeStepProvider<B>,
    jobs: &[Job],
    calls: &mut Vec<Vec<u32>>,
) -> Result<Vec<f64>, StepError> {
    let views: Vec<SequenceJob<'_>> = jobs.iter().map(Job::view).collect();
    let mut ext = |flat: &[u32], hidden: &[f32]| {
        calls.push(flat.to_vec());
        outside(flat, hidden)
    };
    p.accumulate_batch(&views, BankMode::Overwrite, Some(&mut ext))
}

#[test]
fn one_sequence_and_every_sequence_under_off_are_the_per_row_path_bit_for_bit() {
    let jobs = three();
    let mut rows = open();
    let want_values = per_row(&mut rows, &jobs);
    let want = rows.read_gradients().unwrap();

    let mut off = open();
    assert_eq!(off.row_batch(), RowBatch::Auto, "Auto is the default");
    off.set_row_batch(RowBatch::Off);
    assert_eq!(off.batch_rows(W, 3), Ok(1));
    let mut calls = Vec::new();
    let got_values = as_pass(&mut off, &jobs, &mut calls).unwrap();
    assert_eq!(
        got_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(bits(&off.read_gradients().unwrap()), bits(&want));
    assert_eq!(
        calls,
        vec![vec![0, 11], vec![24, 35]],
        "row by row: the outside loss once per row, at flat indices"
    );

    // One sequence through a pass under Auto is accumulate exactly.
    let mut one = open();
    one.set_row_batch(RowBatch::Auto);
    let mut calls = Vec::new();
    let v = as_pass(&mut one, &jobs[..1], &mut calls).unwrap();
    let mut single = open();
    let w = per_row(&mut single, &jobs[..1]);
    assert_eq!(v[0].to_bits(), w[0].to_bits());
    assert_eq!(
        bits(&one.read_gradients().unwrap()),
        bits(&single.read_gradients().unwrap())
    );
}

#[test]
fn a_pass_of_three_is_the_per_row_path_to_rounding_and_repeats_bit_for_bit() {
    let jobs = three();
    let mut rows = open();
    let want_values = per_row(&mut rows, &jobs);
    let want = rows.read_gradients().unwrap();

    let run = || {
        let mut p = open();
        p.set_row_batch(RowBatch::Auto);
        assert_eq!(
            p.batch_rows(W, 3),
            Ok(3),
            "a CPU provider with no pre-flight takes them all"
        );
        let mut calls = Vec::new();
        let values = as_pass(&mut p, &jobs, &mut calls).unwrap();
        (values, p.read_gradients().unwrap(), calls)
    };
    let (values, grads, calls) = run();
    let mut counted = open();
    counted.set_row_batch(RowBatch::Auto);
    assert_eq!(counted.multi_row_passes(), 0);
    as_pass(&mut counted, &jobs, &mut Vec::new()).unwrap();
    assert_eq!(
        counted.multi_row_passes(),
        1,
        "a pass of three is counted once"
    );
    assert_eq!(
        calls,
        vec![vec![0, 11, 24, 35]],
        "one outside-loss call for the pass, rows ascending at flat indices"
    );
    for (r, (got, want)) in values.iter().zip(&want_values).enumerate() {
        let rel = (got - want).abs() / want.abs().max(f64::MIN_POSITIVE);
        assert!(
            rel <= ROUNDING,
            "row {r}: value {got} vs {want} ({rel:.3e})"
        );
    }
    let rel = max_rel(&grads, &want);
    assert!(
        rel <= ROUNDING,
        "gradients {rel:.3e} of peak from the per-row path"
    );

    let (again_values, again, _) = run();
    assert_eq!(
        again_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(bits(&again), bits(&grads), "a pass repeats bit for bit");
}

#[test]
fn a_pass_is_one_width_inside_the_tables_and_a_bad_one_touches_nothing() {
    let mut p = open();
    p.set_row_batch(RowBatch::Auto);
    assert!(
        p.batch_rows(WIDEST + 1, 2).is_err(),
        "wider than the tables"
    );
    assert!(p.batch_rows(W, 0).is_err());
    let mixed = vec![job(W, 1, 1.0, false), job(W - 2, 2, 1.0, false)];
    let mut calls = Vec::new();
    let err = as_pass(&mut p, &mixed, &mut calls).unwrap_err();
    assert!(err.to_string().contains("one width"), "{err}");
    assert!(calls.is_empty());
    let mut no_cb = open();
    no_cb.set_row_batch(RowBatch::Auto);
    let jobs = three();
    let views: Vec<SequenceJob<'_>> = jobs.iter().map(Job::view).collect();
    assert!(no_cb
        .accumulate_batch(&views, BankMode::Overwrite, None)
        .is_err());
}

// ---- the measure, on a backend that is not the CPU ---------------------------------------

/// The CPU backend behind a device's id, so the provider needs (and measures with) a pre-flight.
struct DeviceLike(CpuBackend);

macro_rules! all_but_id {
    (id, { $($item:tt)* }) => {};
    ($name:ident, { $($item:tt)* }) => {
        $($item)*
    };
}

impl BackendCore for DeviceLike {
    ojas_core::with_backend_methods!(forward_backend_methods, { self, self.0, none, all_but_id, core});

    fn id(&self) -> BackendId {
        BackendId::Metal
    }
}

impl BackendFloat for DeviceLike {
    ojas_core::with_backend_methods!(forward_backend_methods, { self, self.0, none, all_but_id, float});
}

impl BackendInt for DeviceLike {
    ojas_core::with_backend_methods!(forward_backend_methods, { self, self.0, none, all_but_id, int});
}

impl BackendModule for DeviceLike {
    ojas_core::with_backend_methods!(forward_backend_methods, { self, self.0, none, all_but_id, module});
}

impl BackendOptim for DeviceLike {
    ojas_core::with_backend_methods!(forward_backend_methods, { self, self.0, none, all_but_id, optim});
}

fn device() -> TapeStepProvider<DeviceLike> {
    let hooks = DeviceHooks {
        freeze: Some(Box::new(
            |_: &DeviceLike, _: &Tensor| -> Result<(), ojas_core::OjasError> { Ok(()) },
        )),
        rebind: Some(Box::new(|_: &DeviceLike, budget: Budget| {
            DeviceLike(CpuBackend::new(budget).with_numerics(Numerics::Exact))
        })),
    };
    let be = DeviceLike(CpuBackend::new(Budget::new(4 << 30)).with_numerics(Numerics::Exact));
    TapeStepProvider::open_lora(be, hooks, open_config(), lora_init()).unwrap()
}

fn calibration() -> Calibration {
    Calibration::from_points(
        "tiny",
        1,
        &[
            Point {
                tokens: 8,
                peak_bytes: 1 << 20,
            },
            Point {
                tokens: 16,
                peak_bytes: 2 << 20,
            },
        ],
    )
    .unwrap()
}

fn preflight(p: &mut TapeStepProvider<DeviceLike>, cap: u64) {
    p.preflight(&calibration(), WIDEST, &[WIDEST as u64], cap, 0)
        .unwrap();
}

fn rows(n: usize) -> RowBatch {
    RowBatch::Rows(NonZeroUsize::new(n).unwrap())
}

#[test]
fn a_device_provider_measures_a_pass_only_after_its_preflight() {
    let mut p = device();
    p.set_row_batch(RowBatch::Auto);
    let err = p.batch_rows(W, 2).unwrap_err();
    assert!(err.to_string().contains("pre-flight"), "{err}");
    preflight(&mut p, 1 << 30);
    assert_eq!(p.batch_rows(W, 3), Ok(3), "three fit a GiB");
    assert_eq!(p.row_fits().len(), 1, "one dry run, at the count asked for");
    assert!(p.row_fits()[0].fits && p.row_fits()[0].peak_bytes > 0);
    assert_eq!(p.batch_rows(W, 2), Ok(2), "a smaller count is known to fit");
    assert_eq!(p.row_fits().len(), 1, "and is not measured again");
    // A new activation choice closes the gate and forgets the measure.
    p.set_activations(ActivationCheckpoint::Blocks);
    assert!(p.batch_rows(W, 2).is_err());
}

#[test]
fn auto_keeps_the_most_rows_that_fit_and_rows_n_refuses_a_count_that_does_not() {
    // The peaks of passes of 2 and 3 rows, measured under a GiB.
    let mut wide = device();
    preflight(&mut wide, 1 << 30);
    let live = wide.backend().budget().live_bytes().unwrap();
    wide.set_row_batch(rows(2));
    assert_eq!(wide.batch_rows(W, 2), Ok(2));
    wide.set_row_batch(rows(3));
    assert_eq!(wide.batch_rows(W, 3), Ok(3));
    let peak = |n: usize| -> u64 {
        wide.row_fits()
            .iter()
            .find(|f| f.rows == n)
            .map(|f| f.peak_bytes)
            .unwrap()
    };
    let (p2, p3) = (peak(2), peak(3));
    assert!(p2 < p3, "a third row costs memory ({p2} then {p3})");

    // A cap between them: two rows fit, three do not.
    let cap = live + (p2 + p3) / 2;
    let mut p = device();
    preflight(&mut p, cap);
    p.set_row_batch(RowBatch::Auto);
    assert_eq!(p.batch_rows(W, 8), Ok(2));
    let tried: Vec<(usize, bool)> = p
        .row_fits()
        .iter()
        .map(|f: &RowFit| (f.rows, f.fits))
        .collect();
    assert_eq!(
        tried,
        vec![(8, false), (4, false), (2, true), (3, false)],
        "the count asked for, then a bisection"
    );
    // A pass of three is refused whole, and an Overwrite that refuses empties the bank.
    let jobs = three();
    per_row(&mut p, &jobs[..1]);
    let mut calls = Vec::new();
    let err = as_pass(&mut p, &jobs, &mut calls).unwrap_err();
    assert!(err.to_string().contains("never run with fewer"), "{err}");
    assert!(calls.is_empty(), "nothing ran");
    assert!(
        !p.bank().is_complete(),
        "the refused Overwrite cleared the bank"
    );

    // Rows(3) refuses; Rows(2) answers 2.
    p.set_row_batch(rows(3));
    let err = p.batch_rows(W, 3).unwrap_err();
    assert!(err.to_string().contains("does not fit"), "{err}");
    p.set_row_batch(rows(2));
    assert_eq!(p.batch_rows(W, 5), Ok(2));
    let mut calls = Vec::new();
    assert_eq!(as_pass(&mut p, &jobs[..2], &mut calls).unwrap().len(), 2);
    assert_eq!(calls.len(), 1, "one outside-loss call for the pass");
}
