//! `train_with_after_step`: the provider is handed to a callback after every optimizer step, at the
//! point where it holds the post-step weights, and the hook changes nothing about the run.

use ojas_train::lappi::lm::{NextToken, WindowBatch};
use ojas_train::lappi::mock::ToyProvider;
use ojas_train::lappi::recipe::OptimizerRecipe;
use ojas_train::lappi::run_control::{MonotonicClock, WallClockCap};
use ojas_train::lappi::schedule::LappiLrSchedule;
use ojas_train::lappi::step::StepProvider;
use ojas_train::lappi::trainer::{
    Hooks, LappiTrainConfig, TableRule, TrainError, TrainResult, train, train_with_after_step,
};

const STEPS: u64 = 6;

fn provider() -> ToyProvider {
    ToyProvider::new(8, 4, 2, 42).expect("toy provider")
}

fn config() -> LappiTrainConfig {
    LappiTrainConfig {
        schedule: LappiLrSchedule::new(1e-2, STEPS, 1, 1e-3).expect("schedule"),
        cap: WallClockCap::new(3600.0).expect("cap"),
        grad_accum: 2,
        optimizer: OptimizerRecipe {
            lr: 1e-2,
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 3,
        checkpoint: None,
        eta: None,
    }
}

fn batches() -> Vec<Result<WindowBatch, TrainError>> {
    (0..STEPS * 2)
        .map(|i| {
            let ids: Vec<u32> = (0..5).map(|k| ((i * 3 + k * 2) % 8) as u32).collect();
            WindowBatch::full(i, &ids)
        })
        .collect()
}

#[test]
fn the_hook_sees_each_post_step_provider_and_the_run_is_unchanged() {
    let mut plain = provider();
    let base: TrainResult = train(
        &mut plain,
        &mut NextToken::new(2).unwrap(),
        batches(),
        &config(),
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .expect("train");

    let mut hooked = provider();
    let mut seen: Vec<(u64, u64, Vec<f32>)> = Vec::new();
    let r = train_with_after_step(
        &mut hooked,
        &mut NextToken::new(2).unwrap(),
        batches(),
        &config(),
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
        &mut |p: &mut ToyProvider, progress| {
            seen.push((
                progress.record.optimizer_step,
                p.step_count(),
                p.read_parameters()?[0].clone(),
            ));
            Ok(())
        },
    )
    .expect("train with a hook");

    assert_eq!(seen.len(), STEPS as usize, "once per optimizer step");
    for (i, (step, count, _)) in seen.iter().enumerate() {
        assert_eq!(*step, i as u64);
        assert_eq!(*count, i as u64 + 1, "the provider has taken the step");
    }
    assert_ne!(seen[0].2, seen[STEPS as usize - 1].2, "the weights moved");
    assert_eq!(r.steps, base.steps);
    assert_eq!(
        r.loss_log_digest().unwrap(),
        base.loss_log_digest().unwrap()
    );
    assert_eq!(r.consumed_digest, base.consumed_digest);
    assert_eq!(
        plain.read_parameters().unwrap(),
        hooked.read_parameters().unwrap()
    );
}

#[test]
fn a_hook_error_stops_the_run_after_the_step_it_follows() {
    let mut p = provider();
    let mut calls = 0u64;
    let r = train_with_after_step(
        &mut p,
        &mut NextToken::new(2).unwrap(),
        batches(),
        &config(),
        TableRule::Full,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
        &mut |_: &mut ToyProvider, _| {
            calls += 1;
            if calls == 3 {
                Err(TrainError::Refused("evaluation refused".into()))
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(r, Err(TrainError::Refused(ref m)) if m == "evaluation refused"));
    assert_eq!(calls, 3);
    assert_eq!(p.step_count(), 3, "no step past the failing hook");
}
