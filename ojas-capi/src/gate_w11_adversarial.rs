//! Adversarial tests for card ft-fe7dcee6 (`Gated` generated from the one
//! method list). Leads: per-op admission pinned independently of
//! `gate.rs`; the commit contract under real cancels mid-step; wrapper
//! stacks.
//!
//! The expectation tables below are written from the pre-change
//! `gate.rs` at 040e1ed (every `enter(op, true)` polled, the four
//! `enter(op, false)` did not), not from `NEVER_POLL`, so a drift in the
//! new constant is caught rather than echoed.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ojas_core::{
    forward_backend_keep, forward_backend_methods, Autocast, AutocastMode, Backend, BackendCore,
    BackendFloat, BackendInt, BackendModule, Budget, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_data::TokenBin;
use ojas_model::{
    gpt_train_config, gpt_trainer, init_params, GptProviderConfig, GptStepProvider, GptTrainerExt,
    ModelSpec, MomentsRef, TrainConfig, TrainState, Trainer,
};
use ojas_train::schedule::LrSchedule;

use crate::gate::{CancelSlot, Gated};

#[path = "../../ojas-model/tests/reach/mod.rs"]
mod reach;
use reach::{call, op_names, Reach};

/// The optimizer commit ops that never poll and latch the commit phase.
const COMMIT_ONLY: [&str; 2] = ["adamw_step", "muon_ns5_step"];

/// The ops that never poll once the trainer commit phase is latched (optimizer
/// steps plus the closing `sync`, `lend_host`, and `download`).
const OLD_NEVER_POLLED: [&str; 5] = [
    "download",
    "lend_host",
    "adamw_step",
    "muon_ns5_step",
    "sync",
];

const CANCEL: &str = "cancelled: Explicit";

fn cancelling(polls: &Arc<AtomicUsize>) -> crate::gate::Check {
    let polls = Arc::clone(polls);
    Box::new(move || {
        polls.fetch_add(1, Ordering::SeqCst);
        Err(CANCEL.to_string())
    })
}

fn counting_ok(polls: &Arc<AtomicUsize>) -> crate::gate::Check {
    let polls = Arc::clone(polls);
    Box::new(move || {
        polls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    })
}

// ------------------------------------------------------------ lead 1

/// The table covers exactly the trait's ops, so a new op fails here until
/// its admission is pinned.
#[test]
fn the_call_table_covers_every_op() {
    let ops = op_names();
    let reach = Reach::new();
    for name in &ops {
        assert!(call(&reach, name).is_some(), "no call-table arm for {name}");
    }
    let listed: Vec<&str> = ojas_core::BACKEND_METHODS.to_vec();
    for name in &ops {
        assert!(listed.contains(name));
    }
    // 83 since conv2d_backward, conv_transpose2d_backward and
    // max_pool2d_backward, 90 since the seven encoder backwards
    // (layer_norm, channel_layer_norm, gelu_erf, linear_bias, broadcast_add,
    // broadcast_mul, softmax): polled ops, admitted like every other compute
    // op; 96 since the six EmbeddingGemma 2 and SAM-training ops
    // (gelu_tanh_forward, gelu_tanh_backward, group_norm_backward,
    // interpolate_bilinear_backward, seq_mean_forward, l2_normalize_forward);
    // 98 since the two vision backwards (relu_backward, slice_backward),
    // polled like the rest; 101 since `seq_mean_backward` and
    // `l2_normalize_backward` (6baaf85) -- compute ops, named nowhere in this
    // file, so they fall to the default polled path, and the `refused` count
    // below rising by exactly two is what checks that rather than assumes it.
    // (That commit's message also claims an `rms_qkv_norm` backward; no such
    // method is on the Backend surface, so only two ops arrived.) 102 since
    // `dequant_affine_bf16` (qv2 W2): a compute op named nowhere in this file,
    // so it is polled, and `refused` below rises by one. 109 since the seven
    // vision ops (tanh_forward, tanh_backward, reduce_sum,
    // reduce_sum_backward, reduce_mean, reduce_mean_backward,
    // linear_backward_weight): compute ops named nowhere in this file, so
    // they are polled and `refused` below rises by seven. 113 since the four
    // CNN ops (avg_pool2d_forward, avg_pool2d_backward, batch_norm_forward,
    // batch_norm_backward): compute ops named nowhere in this file, polled
    // the same way, so `refused` rises by four. 114 since `lend_host`
    // (`ojas_core::lend`): in `NEVER_POLL` alongside `download`, since
    // `Trainer::step` now finishes with `sync` and `ojas_core::lend`
    // (`read_loss`), falling back to `download` on copying backends. 115 since
    // `upload_from` (`ojas_core::upload_from`):
    // polled, as `upload` is. It makes a tensor and never finishes the
    // trainer, so `refused` rises by one. 116 since `linear_accumulate`: a
    // compute op named nowhere in this file, so it is polled and `refused`
    // rises by one. 118 with `scan_f32_grads` and `adamw_step_scaled`
    // (polled, refused before any write). 141 since `linear_q_forward`,
    // `linear_q_backward_input`, `adamw_step_batch` (polled once before
    // any entry moves, so a cancel refuses the whole batch) and the 20 core
    // elementwise math and regression loss ops (`sub`, `div`, `pow`,
    // `sqrt`, `exp`, `log`, `dropout`, `mse_loss`, `l1_loss`,
    // `huber_loss`, forward and backward; #55 and #67 both add these twenty,
    // one set of trait methods): compute ops named nowhere in this file, so
    // they are polled and `refused` rises by 25 in all. 167 since the 26
    // native math, reduction, matmul, and loss ops (`broadcast_sub`,
    // `broadcast_div`, `abs`, `neg`, `clamp`, `reduce_max`, `reduce_min`,
    // `log_softmax`, `matmul`, `bce_loss`, `bce_with_logits`, `kl_div`,
    // `nll_loss`, forward and backward): compute ops named nowhere in this
    // file, so they are polled and `refused` rises by 26. 168 with
    // `check_grads_finite` (polled read-only validation op, refused before
    // any device scan, so `refused` rises by one). 170 since `cast_f16`
    // and `to_f16`: compute/conversion ops named nowhere in this file, so they
    // are polled and `refused` rises by two. 172 since
    // `causal_conv1d_silu_packed_forward` and
    // `causal_conv1d_silu_packed_backward`: compute ops named nowhere in this
    // file, so they are polled like `causal_conv1d_silu_{forward,backward}`
    // and `refused` below rises by two. 175 since `sgd_step`, `adam_step`,
    // and `rmsprop_step` (polled, refused before any write). 178 since
    // `dequant_fp8_bf16`, `paged_kv_cache_write`, `paged_attention_forward`.
    // 179 since `execute_ir`: a compute op named nowhere in this file, so it
    // is polled and `refused` rises by one. 188 since #227's nine ops, each
    // polled (none joins `NEVER_POLL`, so `refused` rises by nine): the
    // four FP8 conversions `cast_fp8_e4m3`, `cast_fp8_e5m2`, `to_fp8_e4m3`,
    // `to_fp8_e5m2` are polled as `cast_f16`/`to_f16` are; `adagrad_step`
    // as `adam_step`/`rmsprop_step` are (refused before any write);
    // `adam_step_batch`, `rmsprop_step_batch`, `adagrad_step_batch` as
    // `adamw_step_batch` is (polled once before any entry moves, so a cancel
    // refuses the whole batch); `grad_scaler_unscale_check` as
    // `check_grads_finite` is (refused before any grad is scaled). None is
    // called by `Trainer::step` (only `ojas-nn`'s optimizers call them), so
    // none is a commit op that must run after a cancel. 189 since
    // `cached_attention_forward_with_bias`: a compute op named nowhere in
    // this file, so it is polled like `cached_attention_forward` and
    // `refused` rises by one. `paged_kv_copy_blocks` (polled, refused
    // before any write) likewise. 194 since #287's four BCE-with-options ops
    // (`bce_loss_with_opts_{forward,backward}`,
    // `bce_with_logits_with_opts_{forward,backward}`): compute ops named
    // nowhere in this file, polled like `bce_loss_forward`, so `refused`
    // rises by four. 195 since `cached_attention_masked_forward`: a compute
    // op named nowhere in this file, polled like `cached_attention_forward`,
    // so `refused` rises by one. 197 since `log_sigmoid_{forward,backward}`
    // (#298): compute ops named nowhere in this file, so `refused` rises by two.
    // 199 since `swiglu_{forward,backward}` (#293): compute ops named nowhere
    // in this file, so `refused` rises by two. 203 since `softplus_{forward,backward}`
    // and `sequence_log_probs_{forward,backward}` (#284): compute ops named
    // nowhere in this file, so `refused` rises by four. 206 since `paged_kv_write`,
    // `paged_kv_attention_forward` and `linear_quant_forward` (#229): compute
    // ops, all polled, so `refused` rises by three. 207 since
    // `to_fp8_e4m3_scaled`: a polled FP8 conversion op like `to_fp8_e4m3`, so
    // `refused` rises by one.
    assert_eq!(
        ops.len(),
        207,
        "op count changed: pin the new op's admission"
    );
}

/// For each op, in three gate states (no check armed, an armed check that
/// passes, an armed check that cancels): is the inner backend reached, how
/// many times is the check polled, and what is the refusal. The expectation
/// is the old hand-written forward's behaviour.
#[test]
fn per_op_admission_matches_the_pre_change_gate() {
    for name in op_names() {
        let never = COMMIT_ONLY.contains(&name);

        // No check armed: every op reaches the inner backend once.
        let slot = Arc::new(CancelSlot::default());
        let g = Gated::new(Reach::new(), Arc::clone(&slot));
        let err = call(&g, name).unwrap().unwrap_err();
        assert!(
            err.to_string().contains(&format!("reached:{name}")),
            "{name} unarmed: {err}"
        );
        assert_eq!(g.inner().count(name), 1, "{name} unarmed");

        // An armed check that passes: one poll for a polling op, none for
        // the four commit ops; the inner backend is reached either way.
        let polls = Arc::new(AtomicUsize::new(0));
        let armed = slot.arm(counting_ok(&polls));
        let err = call(&g, name).unwrap().unwrap_err();
        assert!(
            err.to_string().contains(&format!("reached:{name}")),
            "{name} armed-ok: {err}"
        );
        assert_eq!(g.inner().count(name), 2, "{name} armed-ok");
        assert_eq!(
            polls.load(Ordering::SeqCst),
            usize::from(!never),
            "{name}: polls under a passing check"
        );
        assert_eq!(armed.tripped(), None, "{name}");
        drop(armed);

        // An armed check that cancels.
        let polls = Arc::new(AtomicUsize::new(0));
        let armed = slot.arm(cancelling(&polls));
        let err = call(&g, name).unwrap().unwrap_err();
        let text = err.to_string();
        if never {
            assert!(
                text.contains(&format!("reached:{name}")),
                "{name} must still run: {text}"
            );
            assert_eq!(g.inner().count(name), 3, "{name} cancelled");
            assert_eq!(polls.load(Ordering::SeqCst), 0, "{name} must not poll");
            assert_eq!(armed.tripped(), None, "{name} must not trip the slot");
        } else {
            assert!(
                matches!(err, OjasError::Backend { .. })
                    && text.contains(&format!("{name}: refused after the call was cancelled")),
                "{name} must be refused: {text}"
            );
            assert_eq!(
                g.inner().count(name),
                2,
                "{name} reached the inner backend after cancel"
            );
            assert_eq!(polls.load(Ordering::SeqCst), 1, "{name}");
            assert_eq!(armed.tripped().as_deref(), Some(CANCEL), "{name}");
        }
    }
}

/// Once a poll failed the call stays cancelled: later polling ops are refused
/// without running the check again, the commit ops still run, and the
/// accessors answer. Run over every op in a fixed order.
#[test]
fn a_tripped_gate_refuses_polling_ops_without_repolling_and_keeps_commit_ops_open() {
    let slot = Arc::new(CancelSlot::default());
    let g = Gated::new(Reach::new(), Arc::clone(&slot));
    let polls = Arc::new(AtomicUsize::new(0));
    let armed = slot.arm(cancelling(&polls));
    let mut refused = 0;
    let mut in_commit = false;
    for name in op_names() {
        if COMMIT_ONLY.contains(&name) {
            in_commit = true;
        }
        let r = call(&g, name).unwrap().unwrap_err();
        let was_refused = r.to_string().contains("refused after");
        let uninterruptible = if in_commit {
            OLD_NEVER_POLLED.contains(&name)
        } else {
            COMMIT_ONLY.contains(&name)
        };
        assert_eq!(was_refused, !uninterruptible, "{name}: {r}");
        refused += usize::from(was_refused);
    }
    // 204 ops (including `execute_ir` from #230, the nine ops from #227,
    // `cached_attention_forward_with_bias`, `paged_kv_copy_blocks`, #287's
    // four BCE-with-options ops, `cached_attention_masked_forward`, #298's two
    // `log_sigmoid` ops, and #284's four `softplus`/`sequence_log_probs` ops):
    // outside commit phase `download` and `lend_host` poll before `adamw_step`
    // latches commit phase, while `sync` runs after `adamw_step` so it stays
    // uninterruptible; with #287's four BCE-with-options ops and
    // `cached_attention_masked_forward`, #298's two `log_sigmoid` ops, and
    // #293's two `swiglu` ops, and #284's four `softplus`/`sequence_log_probs`
    // ops, and #229's `paged_kv_write`, `paged_kv_attention_forward` and
    // `linear_quant_forward`, and `to_fp8_e4m3_scaled`, that is 207 - 3 = 204
    // refused in this sweep order.
    assert_eq!(refused, 204);
    assert_eq!(
        polls.load(Ordering::SeqCst),
        1,
        "the check ran after it had failed"
    );
    // Accessors (`pure`) never poll and never refuse.
    let _ = (g.id(), g.numerics(), g.bf16_operands());
    assert!(g.budget().live_bytes().is_ok());
    assert_eq!(
        g.optimizer_scratch_bytes(ojas_core::OptimizerKind::AdamW, 2, 2)
            .unwrap(),
        None
    );
    assert_eq!(g.autocast_mode().unwrap(), AutocastMode::Off);
    assert_eq!(polls.load(Ordering::SeqCst), 1, "an accessor polled");
    assert_eq!(armed.tripped().as_deref(), Some(CANCEL));
    drop(armed);
    // A later call sees nothing of the earlier one.
    let _armed = slot.arm(counting_ok(&Arc::new(AtomicUsize::new(0))));
    let r = call(&g, "linear_forward").unwrap().unwrap_err();
    assert!(r.to_string().contains("reached:linear_forward"));
}

fn injected_marker() -> OjasError {
    OjasError::Backend {
        id: ojas_core::BackendId::Cpu,
        detail: "injected".into(),
    }
}

/// A test fault keyed by op name fires on exactly that op, once, before the
/// inner backend is touched, even for the four ops that never poll and
/// even with a passing check armed.
#[test]
fn an_injected_fault_fires_on_its_own_op_only() {
    for name in op_names() {
        let slot = Arc::new(CancelSlot::default());
        let g = Gated::new(Reach::new(), Arc::clone(&slot));
        slot.inject(
            Box::leak(name.to_string().into_boxed_str()),
            injected_marker,
        );
        let err = call(&g, name).unwrap().unwrap_err();
        assert!(err.to_string().contains("injected"), "{name}: {err}");
        assert_eq!(
            g.inner().total(),
            0,
            "{name}: the inner backend ran under a fault"
        );
        let err = call(&g, name).unwrap().unwrap_err();
        assert!(
            err.to_string().contains(&format!("reached:{name}")),
            "{name} second call: {err}"
        );
    }
}

/// The two renames the card documents: the saving/saved gate ops used to
/// answer to the key of the plain forward/backward. Pin the new behaviour
/// both ways so the rename cannot silently revert or leak.
#[test]
fn the_saving_ops_answer_to_their_own_fault_key_only() {
    let pairs = [
        (
            "per_head_sigmoid_gate_forward",
            "per_head_sigmoid_gate_forward_saving",
        ),
        (
            "per_head_sigmoid_gate_backward",
            "per_head_sigmoid_gate_backward_saved",
        ),
    ];
    for (plain, saving) in pairs {
        let slot = Arc::new(CancelSlot::default());
        let g = Gated::new(Reach::new(), Arc::clone(&slot));
        // The old key no longer fires on the saving op.
        slot.inject(plain, injected_marker);
        let err = call(&g, saving).unwrap().unwrap_err();
        assert!(
            err.to_string().contains(&format!("reached:{saving}")),
            "{saving}: {err}"
        );
        // It still fires on the plain op.
        let err = call(&g, plain).unwrap().unwrap_err();
        assert!(err.to_string().contains("injected"), "{plain}: {err}");
        // The new key fires on the saving op.
        slot.inject(saving, injected_marker);
        let err = call(&g, saving).unwrap().unwrap_err();
        assert!(err.to_string().contains("injected"), "{saving}: {err}");
    }
}

// ------------------------------------------------------------ lead 3

/// Every op reaches a `Reach` backend exactly once through every wrapper
/// order, and not through a trait default (which would reach nothing, or
/// something else). `Autocast` is hand-written by ruling: this asks it too.
#[test]
fn every_op_reaches_the_inner_backend_once_through_every_stack() {
    /// `Autocast` owns regions itself and never forwards `autocast_region`
    /// to its inner backend: by design, so it is the one expected
    /// exception for a stack that contains one.
    fn sweep<W: Backend>(label: &str, stack: &W, reach: &Reach, problems: &mut Vec<String>) {
        let has_autocast = label.contains("Autocast");
        for name in op_names() {
            let before = (reach.count(name), reach.total());
            let result = call(stack, name).unwrap();
            let after = (reach.count(name), reach.total());
            if has_autocast && name == "autocast_region" {
                continue;
            }
            match result {
                Ok(()) => {
                    problems.push(format!("{label}/{name}: returned Ok without the inner op"))
                }
                Err(err) => {
                    if !err.to_string().contains(&format!("reached:{name}")) {
                        problems.push(format!("{label}/{name}: wrong error: {err}"));
                    }
                    if after != (before.0 + 1, before.1 + 1) {
                        problems.push(format!(
                            "{label}/{name}: inner calls {before:?} -> {after:?} (default composed other ops?)"
                        ));
                    }
                }
            }
        }
    }
    let mut problems = Vec::new();
    let reach = Arc::new(Reach::new());
    let slot = || Arc::new(CancelSlot::default());
    sweep("&Arc<R>", &&reach, &reach, &mut problems);
    sweep(
        "Gated<&Arc<R>>",
        &Gated::new(&reach, slot()),
        &reach,
        &mut problems,
    );
    sweep(
        "Gated<Gated<&Arc<R>>>",
        &Gated::new(Gated::new(&reach, slot()), slot()),
        &reach,
        &mut problems,
    );
    sweep(
        "Gated<Autocast<&Arc<R>>>",
        &Gated::new(Autocast::new(&reach), slot()),
        &reach,
        &mut problems,
    );
    sweep(
        "Autocast<Gated<&Arc<R>>>",
        &Autocast::new(Gated::new(&reach, slot())),
        &reach,
        &mut problems,
    );
    sweep(
        "Autocast<Gated<Autocast<&Arc<R>>>>",
        &Autocast::new(Gated::new(Autocast::new(&reach), slot())),
        &reach,
        &mut problems,
    );
    let dynamic: Arc<dyn Backend> = reach.clone();
    sweep(
        "Gated<Arc<dyn Backend>>",
        &Gated::new(dynamic, slot()),
        &reach,
        &mut problems,
    );
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.join("\n")
    );
}

/// Under a cancelled gate, in either order, a polling op is refused before
/// the inner backend, and a commit op is not.
#[test]
fn a_cancel_under_either_order_refuses_exactly_the_polling_ops() {
    fn sweep<W: Backend>(
        label: &str,
        stack: &W,
        reach: &Reach,
        slot: &Arc<CancelSlot>,
        problems: &mut Vec<String>,
    ) {
        let _armed = slot.arm(cancelling(&Arc::new(AtomicUsize::new(0))));
        let mut in_commit = false;
        for name in op_names() {
            if COMMIT_ONLY.contains(&name) {
                in_commit = true;
            }
            let before = reach.count(name);
            let result = call(stack, name).unwrap();
            let reached = reach.count(name) - before;
            let never = if in_commit {
                OLD_NEVER_POLLED.contains(&name)
            } else {
                COMMIT_ONLY.contains(&name)
            };
            if reached != usize::from(never) || (result.is_ok() && name != "autocast_region") {
                problems.push(format!(
                    "{label}/{name}: reached={reached} never_polls={never} ok={}",
                    result.is_ok()
                ));
            }
        }
    }
    let mut problems = Vec::new();
    let reach = Arc::new(Reach::new());
    let slot = Arc::new(CancelSlot::default());
    sweep(
        "Gated<Autocast>",
        &Gated::new(Autocast::new(&reach), Arc::clone(&slot)),
        &reach,
        &slot,
        &mut problems,
    );
    sweep(
        "Autocast<Gated>",
        &Autocast::new(Gated::new(&reach, Arc::clone(&slot))),
        &reach,
        &slot,
        &mut problems,
    );
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.join("\n")
    );
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// A bf16 region's rounding applies through `Gated` in both orders and
/// gives the bits `Autocast<Cpu>` gives, and the test is not vacuous: the
/// unrounded CPU answer differs.
#[test]
fn autocast_rounding_survives_the_gate_in_both_orders() {
    let cpu = Arc::new(CpuBackend::new(Budget::new(1 << 24)).with_numerics(Numerics::Exact));
    let b = Budget::new(1 << 20);
    let x = Tensor::from_f32(
        &[1.0009, 2.0031, -3.0077, 0.1237, 1.3331, 7.0001],
        &[2, 3],
        &b,
    )
    .unwrap();
    let w = Tensor::from_f32(
        &[0.3331, 1.0017, -2.0049, 0.0713, 5.1111, 0.9999],
        &[2, 3],
        &b,
    )
    .unwrap();
    let plain = bits(&cpu.linear_forward(&x, &w).unwrap());

    let direct = Autocast::new(&cpu);
    let _r = direct.autocast_region(AutocastMode::Bf16).unwrap();
    let rounded = bits(&direct.linear_forward(&x, &w).unwrap());
    drop(_r);
    assert_ne!(
        rounded, plain,
        "operands were bf16-exact: the test proves nothing"
    );

    let slot = Arc::new(CancelSlot::default());
    let _armed = slot.arm(counting_ok(&Arc::new(AtomicUsize::new(0))));

    let outer_gate = Gated::new(Autocast::new(&cpu), Arc::clone(&slot));
    let region = outer_gate.autocast_region(AutocastMode::Bf16).unwrap();
    assert_eq!(
        bits(&outer_gate.linear_forward(&x, &w).unwrap()),
        rounded,
        "Gated<Autocast>"
    );
    assert!(outer_gate.inner().autocast_enabled().unwrap());
    drop(region);
    assert!(!outer_gate.inner().autocast_enabled().unwrap());
    assert_eq!(
        bits(&outer_gate.linear_forward(&x, &w).unwrap()),
        plain,
        "region closed"
    );

    let inner_gate = Autocast::new(Gated::new(&cpu, Arc::clone(&slot)));
    let region = inner_gate.autocast_region(AutocastMode::Bf16).unwrap();
    assert_eq!(
        bits(&inner_gate.linear_forward(&x, &w).unwrap()),
        rounded,
        "Autocast<Gated>"
    );
    drop(region);
}

/// A cancel refuses opening a region, leaves no region behind, and closing a
/// region that was already open is not gated.
#[test]
fn a_cancelled_gate_leaks_no_autocast_region() {
    let cpu = Arc::new(CpuBackend::new(Budget::new(1 << 20)));
    let slot = Arc::new(CancelSlot::default());
    let g = Gated::new(Autocast::new(&cpu), Arc::clone(&slot));
    let ok = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&ok);
    let armed = slot.arm(Box::new(move || {
        if flag.load(Ordering::SeqCst) {
            Err(CANCEL.to_string())
        } else {
            Ok(())
        }
    }));
    let region = g.autocast_region(AutocastMode::Bf16).unwrap();
    assert!(g.inner().autocast_enabled().unwrap());
    ok.store(true, Ordering::SeqCst);
    assert!(
        g.autocast_region(AutocastMode::Bf16).is_err(),
        "a nested region opened under a cancel"
    );
    drop(region);
    assert!(
        !g.inner().autocast_enabled().unwrap(),
        "the open region was not closed"
    );
    assert!(g.autocast_region(AutocastMode::Off).is_err());
    assert_eq!(armed.tripped().as_deref(), Some(CANCEL));
}

// ------------------------------------------------------------ lead 2

/// Backend layer that raises `cancel` the moment the trainer's first
/// optimizer/finish op reaches it (the cancel is armed between two ops of
/// the step), and counts commit ops.
struct Tripper<B> {
    inner: B,
    cancel: Arc<AtomicBool>,
    commit_ops: Arc<AtomicUsize>,
    trip_at: usize,
}

impl<B: Backend> Tripper<B> {
    fn admit(&self, op: &'static str) -> Result<(), OjasError> {
        if OLD_NEVER_POLLED.contains(&op) {
            let n = self.commit_ops.fetch_add(1, Ordering::SeqCst);
            if n >= self.trip_at {
                self.cancel.store(true, Ordering::SeqCst);
            }
        }
        Ok(())
    }
}

impl<B: Backend> BackendCore for Tripper<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, core}
    );
}

impl<B: Backend> BackendFloat for Tripper<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, float}
    );
}

impl<B: Backend> BackendInt for Tripper<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, int}
    );
}

impl<B: Backend> BackendModule for Tripper<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, module}
    );
}

impl<B: Backend> ojas_core::BackendOptim for Tripper<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, optim}
    );
}

struct TempBin(std::path::PathBuf);
impl Drop for TempBin {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

static BIN: AtomicUsize = AtomicUsize::new(0);

fn token_bin() -> (TempBin, TokenBin) {
    let mut bytes = Vec::new();
    let mut x = 1u32;
    for i in 0..20_000usize {
        x = if i % 97 == 0 {
            (i as u32 / 97 * 31 + 7) % 256
        } else {
            (5 * x + 3) % 256
        };
        bytes.extend_from_slice(&(x as u16).to_le_bytes());
    }
    let n = BIN.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!("ojas-w11adv-{}-{n}.bin", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let bin = TokenBin::open_headerless(&path).unwrap();
    (TempBin(path), bin)
}

fn config(autocast: AutocastMode) -> (GptProviderConfig, TrainConfig) {
    let schedule = LrSchedule::cosine(2, 40).unwrap();
    let mut pcfg = GptProviderConfig::new(2, 32);
    pcfg.autocast = autocast;
    (pcfg, gpt_train_config(2, 1337, schedule))
}

fn trainer<B: Backend>(
    backend: B,
    autocast: AutocastMode,
) -> (TempBin, Trainer<GptStepProvider<B>>) {
    let (tmp, bin) = token_bin();
    let spec = ModelSpec::tiny();
    let params = init_params(&spec, 5, &Budget::new(1 << 30)).unwrap();
    let (pcfg, cfg) = config(autocast);
    let t = gpt_trainer(backend, spec, &params, bin, pcfg, cfg).unwrap();
    (tmp, t)
}

#[derive(Debug, PartialEq)]
struct Snap {
    params: Vec<Vec<u32>>,
    moments: Vec<Vec<Vec<u32>>>,
    step: u64,
    cursor: ojas_core::DataCursor,
}

fn snap<B: Backend>(t: &Trainer<GptStepProvider<B>>) -> Snap {
    let mut params = Vec::new();
    let mut moments = Vec::new();
    for (info, v) in t.provider().params() {
        params.push(bits(v));
        moments.push(match t.moments(&info.name).unwrap() {
            MomentsRef::Muon { momentum } => vec![bits(momentum)],
            MomentsRef::AdamW { m, v } => vec![bits(m), bits(v)],
            MomentsRef::Frozen => vec![],
        });
    }
    Snap {
        params,
        moments,
        step: t.step_count(),
        cursor: t.cursor(),
    }
}

fn live_bytes<B: Backend>(t: &Trainer<GptStepProvider<B>>) -> u64 {
    t.backend().budget().live_bytes().unwrap()
}

fn exact() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact)
}

/// The reference: one uncancelled step, its snapshot, how many polls it
/// makes, how long it takes, and how many commit ops it runs.
fn reference(autocast: AutocastMode) -> (Snap, usize, Duration, usize) {
    let slot = Arc::new(CancelSlot::default());
    let commits = Arc::new(AtomicUsize::new(0));
    let tripper = Tripper {
        inner: Gated::new(exact(), Arc::clone(&slot)),
        cancel: Arc::new(AtomicBool::new(false)),
        commit_ops: Arc::clone(&commits),
        trip_at: usize::MAX,
    };
    let (_tmp, mut t) = trainer(Autocast::new(tripper), autocast);
    commits.store(0, Ordering::SeqCst);
    let polls = Arc::new(AtomicUsize::new(0));
    let armed = slot.arm(counting_ok(&polls));
    let start = Instant::now();
    t.step_sampled().unwrap();
    let took = start.elapsed();
    drop(armed);
    (
        snap(&t),
        polls.load(Ordering::SeqCst),
        took,
        count_commit(&t),
    )
}

fn count_commit<W: Backend>(t: &Trainer<GptStepProvider<Autocast<Tripper<W>>>>) -> usize {
    // `Autocast` has no accessor for its inner; the commit count is the
    // optimizer ops of one step plus sync and download, measured here from
    // the parameter table: every trainable slot is one optimizer op.
    t.provider()
        .params()
        .filter(|(info, _)| !matches!(t.moments(&info.name), Some(MomentsRef::Frozen)))
        .count()
        + 2
}

/// Cancel armed before the Nth commit op of a step (every optimizer op,
/// `sync`, `download`): the step must complete and commit, never be
/// refused or poisoned.
#[test]
fn a_cancel_armed_between_commit_ops_never_refuses_one() {
    for autocast in [AutocastMode::Off, AutocastMode::Bf16] {
        let (want, polls, _, commits) = reference(autocast);
        assert!(polls > 10 && commits > 3, "polls={polls} commits={commits}");
        // The first, a middle, the last optimizer op, sync, download.
        for trip_at in [0, 1, commits / 2, commits - 3, commits - 2, commits - 1] {
            let slot = Arc::new(CancelSlot::default());
            let cancel = Arc::new(AtomicBool::new(false));
            let commits = Arc::new(AtomicUsize::new(0));
            let tripper = Tripper {
                inner: Gated::new(exact(), Arc::clone(&slot)),
                cancel: Arc::clone(&cancel),
                commit_ops: Arc::clone(&commits),
                trip_at,
            };
            let (_tmp, mut t) = trainer(Autocast::new(tripper), autocast);
            commits.store(0, Ordering::SeqCst);
            let flag = Arc::clone(&cancel);
            let armed = slot.arm(Box::new(move || {
                if flag.load(Ordering::SeqCst) {
                    Err(CANCEL.to_string())
                } else {
                    Ok(())
                }
            }));
            let report = t.step_sampled();
            assert!(report.is_ok(), "{autocast:?} trip_at={trip_at}: {report:?}");
            assert_eq!(
                t.state(),
                TrainState::Ready,
                "{autocast:?} trip_at={trip_at}"
            );
            assert!(cancel.load(Ordering::SeqCst), "the cancel was never raised");
            assert_eq!(
                armed.tripped(),
                None,
                "a commit op polled and tripped (trip_at={trip_at})"
            );
            drop(armed);
            assert_eq!(
                snap(&t),
                want,
                "{autocast:?} trip_at={trip_at}: committed state differs"
            );
        }
    }
}

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// A cancel at the poll with index K (swept, seeded) makes the step fail with
/// the cancel and change nothing; the trainer is not poisoned, nothing
/// stays charged, and the next uncancelled step is bit-identical to a
/// trainer that never saw a cancel.
#[test]
fn a_cancel_at_any_poll_changes_nothing_and_the_retry_is_exact() {
    for autocast in [AutocastMode::Off, AutocastMode::Bf16] {
        let (want_after_one, polls, _, _) = reference(autocast);
        let slot = Arc::new(CancelSlot::default());
        let (_tmp, mut t) = trainer(
            Autocast::new(Gated::new(exact(), Arc::clone(&slot))),
            autocast,
        );
        let start = snap(&t);
        let live = live_bytes(&t);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut picks = vec![0, 1, polls / 2, polls - 1];
        picks.extend((0..6).map(|_| (xorshift(&mut seed) as usize) % polls));
        for k in picks {
            let count = Arc::new(AtomicUsize::new(0));
            let c = Arc::clone(&count);
            let armed = slot.arm(Box::new(move || {
                if c.fetch_add(1, Ordering::SeqCst) == k {
                    Err(CANCEL.to_string())
                } else {
                    Ok(())
                }
            }));
            let err = t
                .step_sampled()
                .expect_err(&format!("{autocast:?} k={k}: the cancel was swallowed"));
            assert_eq!(armed.tripped().as_deref(), Some(CANCEL), "k={k}: {err}");
            drop(armed);
            assert_eq!(
                t.state(),
                TrainState::Ready,
                "{autocast:?} k={k}: poisoned by a cancel"
            );
            assert_eq!(
                snap(&t),
                start,
                "{autocast:?} k={k}: state changed by a refused step"
            );
            assert_eq!(
                live_bytes(&t),
                live,
                "{autocast:?} k={k}: bytes left charged"
            );
        }
        t.step_sampled().unwrap();
        assert_eq!(
            snap(&t),
            want_after_one,
            "{autocast:?}: retry differs from a clean step"
        );
    }
}

/// The same, with a real second thread raising the cancel at a seeded
/// delay (a fraction of one measured step), 10 iterations. Either the
/// step finished and committed everything, or it failed with the cancel
/// and nothing moved; never a poisoned trainer or a partial commit.
#[test]
fn a_cancel_raised_by_another_thread_is_all_or_nothing() {
    let (want_after_one, _, took, _) = reference(AutocastMode::Off);
    let mut seed = 0x1234_5678_9abc_def1u64;
    let (mut ok, mut cancelled) = (0, 0);
    for i in 0..10 {
        let slot = Arc::new(CancelSlot::default());
        let (_tmp, mut t) = trainer(
            Autocast::new(Gated::new(exact(), Arc::clone(&slot))),
            AutocastMode::Off,
        );
        let start = snap(&t);
        let live = live_bytes(&t);
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let armed = slot.arm(Box::new(move || {
            if flag.load(Ordering::SeqCst) {
                Err(CANCEL.to_string())
            } else {
                Ok(())
            }
        }));
        let frac = (xorshift(&mut seed) % 1300) as f64 / 1000.0;
        let delay = took.mul_f64(frac);
        let raiser = {
            let cancel = Arc::clone(&cancel);
            std::thread::spawn(move || {
                std::thread::sleep(delay);
                cancel.store(true, Ordering::SeqCst);
            })
        };
        let result = t.step_sampled();
        raiser.join().unwrap();
        let tripped = armed.tripped();
        drop(armed);
        match result {
            Ok(_) => {
                ok += 1;
                assert_eq!(
                    tripped, None,
                    "iteration {i}: a successful step recorded a cancel"
                );
                assert_eq!(
                    snap(&t),
                    want_after_one,
                    "iteration {i}: partial or wrong commit"
                );
            }
            Err(err) => {
                cancelled += 1;
                assert_eq!(tripped.as_deref(), Some(CANCEL), "iteration {i}: {err}");
                assert_eq!(t.state(), TrainState::Ready, "iteration {i}: poisoned");
                assert_eq!(
                    snap(&t),
                    start,
                    "iteration {i}: a failed step changed state"
                );
                assert_eq!(live_bytes(&t), live, "iteration {i}: leak");
                t.step_sampled().unwrap();
                assert_eq!(snap(&t), want_after_one, "iteration {i}: retry differs");
            }
        }
    }
    eprintln!(
        "threaded cancel: {ok} steps finished, {cancelled} cancelled (delay up to 1.3 x {took:?})"
    );
}
