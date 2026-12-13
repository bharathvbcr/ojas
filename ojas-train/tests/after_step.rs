//! `train_with_after_step`: the provider is handed to a callback after every optimizer step, at the
//! point where it holds the post-step weights, and the hook changes nothing about the run.

use ojas_train::lm::{NextToken, WindowBatch};
use ojas_train::mock::ToyProvider;
use ojas_train::recipe::OptimizerRecipe;
use ojas_train::run_control::{MonotonicClock, WallClockCap};
use ojas_train::schedule::LrSchedule;
use ojas_train::step::StepProvider;
use ojas_train::trainer::{
    Hooks, NonFinitePolicy, TableRule, TrainConfig, TrainError, TrainResult, Trainer,
};

const STEPS: u64 = 6;

fn provider() -> ToyProvider {
    ToyProvider::new(8, 4, 2, 42).expect("toy provider")
}

fn config() -> TrainConfig {
    TrainConfig {
        schedule: LrSchedule::new(1e-2, STEPS, 1, 1e-3).expect("schedule"),
        cap: WallClockCap::new(3600.0).expect("cap"),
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
        seed: 3,
        checkpoint: None,
        eta: None,
        on_nonfinite: NonFinitePolicy::Abort,
        tokenizer_hash: [0u8; 32],
        git_sha: [0u8; 20],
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
    let mut plain = Trainer::new(provider(), config());
    let base: TrainResult = plain
        .train(
            &mut NextToken::new(2).unwrap(),
            batches(),
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .expect("train");

    let mut hooked = Trainer::new(provider(), config());
    let mut seen: Vec<(u64, u64, Vec<f32>)> = Vec::new();
    let r = hooked
        .train_with_after_step(
            &mut NextToken::new(2).unwrap(),
            batches(),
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
        plain.provider_mut().read_parameters().unwrap(),
        hooked.provider_mut().read_parameters().unwrap()
    );
}

#[test]
fn a_hook_error_stops_the_run_after_the_step_it_follows() {
    let mut t = Trainer::new(provider(), config());
    let mut calls = 0u64;
    let r = t.train_with_after_step(
        &mut NextToken::new(2).unwrap(),
        batches(),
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
    assert_eq!(t.step_count(), 3, "no step past the failing hook");
}
