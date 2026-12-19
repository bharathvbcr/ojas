//! Lappi (`qd-train`) and other downstream code import the training modules through
//! `ojas_train::lappi::*`, name the config `LappiTrainConfig`, and call the borrowing free
//! functions. This file compiles only while every one of those paths and signatures still exists,
//! and checks that each free function runs the same loop as the [`Trainer`] method it mirrors.

use ojas_train::lappi::adamw::{adamw_entry_check, EntryState};
use ojas_train::lappi::lm::{NextToken, WindowBatch};
use ojas_train::lappi::mock::ToyProvider;
use ojas_train::lappi::pyjson::{dumps, CANONICAL_ASCII};
use ojas_train::lappi::recipe::{
    draw_position, lora_adapter_layout, lora_param_groups, LoraHostNames, OptimizerRecipe,
    DEFAULT_BETA2, LORA_TARGET_SUFFIXES,
};
use ojas_train::lappi::run_control::{
    sidecar_digest, tensor_ref_digest, Clock, MonotonicClock, RunControlError, WallClockCap,
    DEFAULT_CAP_S,
};
use ojas_train::lappi::schedule::LrSchedule;
use ojas_train::lappi::step::{AdamWConfig, ParamSpec, StepProvider};
use ojas_train::lappi::trainer::{
    self, CheckpointPolicy, EpochSource, EtaRule, Hooks, HostParams, LappiTrainConfig,
    NonFinitePolicy, Objective, Progress, ResumeState, TableRule, Termination, TrainConfig,
    TrainError, TrainResult, Trainer, CHECKPOINT_FORMAT,
};

const STEPS: u64 = 4;

type Batches = Vec<Result<WindowBatch, TrainError>>;

fn provider() -> ToyProvider {
    ToyProvider::new(8, 4, 2, 42).expect("toy provider")
}

fn config() -> LappiTrainConfig {
    LappiTrainConfig {
        schedule: LrSchedule::new(1e-2, STEPS, 1, 1e-3).expect("schedule"),
        cap: WallClockCap::new(3600.0).expect("cap"),
        grad_accum: 2,
        optimizer: OptimizerRecipe {
            lr: 1e-2,
            beta2: DEFAULT_BETA2,
            lower_layers: None,
            matrix_lr: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 3,
        checkpoint: None::<CheckpointPolicy>,
        eta: None::<EtaRule>,
        on_nonfinite: NonFinitePolicy::Abort,
        tokenizer_hash: [0u8; 32],
        git_sha: [0u8; 20],
    }
}

fn batches() -> Batches {
    (0..STEPS * 2)
        .map(|i| {
            let ids: Vec<u32> = (0..5).map(|k| ((i * 3 + k * 2) % 8) as u32).collect();
            WindowBatch::full(i, &ids)
        })
        .collect()
}

fn objective() -> NextToken {
    NextToken::new(2).expect("objective")
}

/// The run's identity: the loss log, the consumed digest and the trained parameters.
fn fingerprint(r: &TrainResult, p: &mut ToyProvider) -> (String, String, Vec<Vec<f32>>) {
    (
        r.loss_log_digest().expect("loss digest"),
        r.consumed_digest.clone(),
        p.read_parameters().expect("parameters"),
    )
}

fn reference() -> (String, String, Vec<Vec<f32>>) {
    let mut t = Trainer::new(provider(), config());
    let r = t
        .train(
            &mut objective(),
            batches(),
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .expect("Trainer::train");
    assert_eq!(r.termination, Termination::StepsExhausted);
    assert_eq!(r.optimizer_steps, STEPS);
    fingerprint(&r, t.provider_mut())
}

#[test]
fn the_free_functions_keep_their_signatures() {
    type TrainFn = fn(
        &mut ToyProvider,
        &mut NextToken,
        Batches,
        &LappiTrainConfig,
        &dyn Clock,
        Option<ResumeState>,
        &mut Hooks<'_>,
    ) -> Result<TrainResult, TrainError>;
    type TableFn = fn(
        &mut ToyProvider,
        &mut NextToken,
        Batches,
        &LappiTrainConfig,
        TableRule<'_>,
        &dyn Clock,
        Option<ResumeState>,
        &mut Hooks<'_>,
    ) -> Result<TrainResult, TrainError>;
    type EpochsFn = fn(
        &mut ToyProvider,
        &mut NextToken,
        fn(u64) -> Result<EpochSource<Batches>, TrainError>,
        &LappiTrainConfig,
        &dyn Clock,
        Option<ResumeState>,
        &mut Hooks<'_>,
    ) -> Result<TrainResult, TrainError>;
    type EpochsTableFn = fn(
        &mut ToyProvider,
        &mut NextToken,
        fn(u64) -> Result<EpochSource<Batches>, TrainError>,
        &LappiTrainConfig,
        TableRule<'_>,
        &dyn Clock,
        Option<ResumeState>,
        &mut Hooks<'_>,
    ) -> Result<TrainResult, TrainError>;
    let _: TrainFn = trainer::train::<ToyProvider, NextToken, Batches>;
    let _: TrainFn = ojas_train::prelude::train::<ToyProvider, NextToken, Batches>;
    let _: TableFn = trainer::train_with_table::<ToyProvider, NextToken, Batches>;
    let _: EpochsFn = trainer::train_epochs::<ToyProvider, NextToken, Batches, _>;
    let _: EpochsTableFn = trainer::train_epochs_with_table::<ToyProvider, NextToken, Batches, _>;
    // `LappiTrainConfig` is the one config type, not a copy of it.
    let _: TrainConfig = config();
}

#[test]
fn the_old_module_items_are_reachable() {
    assert_eq!(CHECKPOINT_FORMAT, "qd-train-checkpoint-v2");
    assert_eq!(DEFAULT_CAP_S, 1_800.0);
    assert_eq!(LORA_TARGET_SUFFIXES.len(), 10);
    assert!(draw_position("model.layers.3.mlp.up_proj").is_ok());
    let _: fn(&[ParamSpec]) -> _ = lora_adapter_layout;
    let _ = lora_param_groups;
    let _: Option<LoraHostNames<'_>> = None;
    let _: Option<RunControlError> = None;
    let _ = sidecar_digest;
    assert!(tensor_ref_digest("F32", &[1], 4, &[0, 0, 0, 0]).is_ok());
    let _ = adamw_entry_check;
    let _: Option<EntryState> = None;
    let _: Option<AdamWConfig> = None;
    let _: Option<&dyn HostParams> = None;
    let _: Option<Progress> = None;
    fn takes_objective<O: Objective>(_: &O) {}
    takes_objective(&objective());
    assert!(dumps(&ojas_io::json::JsonValue::from(1u64), CANONICAL_ASCII).is_ok());
}

#[test]
fn each_free_function_runs_the_trainer_loop() {
    let want = reference();

    let mut p = provider();
    let r = trainer::train(
        &mut p,
        &mut objective(),
        batches(),
        &config(),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .expect("train");
    assert_eq!(fingerprint(&r, &mut p), want, "train");

    let mut p = provider();
    let r = trainer::train_with_table(
        &mut p,
        &mut objective(),
        batches(),
        &config(),
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .expect("train_with_table");
    assert_eq!(fingerprint(&r, &mut p), want, "train_with_table");

    let mut p = provider();
    let mut calls = 0u64;
    let r = trainer::train_with_after_step(
        &mut p,
        &mut objective(),
        batches(),
        &config(),
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
        &mut |_: &mut ToyProvider, _: &Progress| {
            calls += 1;
            Ok(())
        },
    )
    .expect("train_with_after_step");
    assert_eq!(calls, STEPS);
    assert_eq!(fingerprint(&r, &mut p), want, "train_with_after_step");

    let count = STEPS * 2;
    let mut p = provider();
    let r = trainer::train_epochs(
        &mut p,
        &mut objective(),
        |_| {
            Ok(EpochSource {
                batches: batches(),
                count,
            })
        },
        &config(),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .expect("train_epochs");
    assert_eq!(fingerprint(&r, &mut p), want, "train_epochs");

    let mut p = provider();
    let r = trainer::train_epochs_with_table(
        &mut p,
        &mut objective(),
        |_| {
            Ok(EpochSource {
                batches: batches(),
                count,
            })
        },
        &config(),
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .expect("train_epochs_with_table");
    assert_eq!(fingerprint(&r, &mut p), want, "train_epochs_with_table");
}

#[test]
fn the_free_functions_refuse_a_matrix_rate_outside_the_hybrid_table() {
    let mut cfg = config();
    cfg.optimizer.matrix_lr = Some(0.02);
    let mut p = provider();
    let r = trainer::train_with_table(
        &mut p,
        &mut objective(),
        batches(),
        &cfg,
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    );
    assert!(
        matches!(r, Err(TrainError::Refused(ref m)) if m.contains("TableRule::Hybrid")),
        "{r:?}"
    );
    assert_eq!(p.step_count(), 0);
}
