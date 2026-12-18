//! Cancellation inside a model op.
//!
//! `ojas_model::Trainer::step` and `ojas_infer::DeviceDecoder::generate` take
//! no cancel hook. Each session's backend is wrapped in [`Gated`], which polls
//! the call's cancel check before every op that can fail without changing
//! what the trainer owns, and refuses the op once the check fails.
//!
//! Which ops poll is the phase-aware commit contract. `Trainer::step`
//! (`ojas-model/src/trainer.rs`, `run`) computes gradients and clips them
//! (phases 2-4) before it touches a parameter; an error there leaves
//! parameters, moments, step and cursor unchanged. Its optimizer phase
//! (`muon_ns5_step`, `adamw_step`) and its finish (`sync`, then one
//! `lend_host` or `download` fallback) mark the trainer poisoned on any error.
//!
//! - [`COMMIT_OPS`] (`adamw_step`, `muon_ns5_step`) never poll and latch
//!   `in_commit_phase = true` for the remainder of the armed call.
//! - [`COMMIT_FINISH_OPS`] (`sync`, `download`, `lend_host`) poll and abort
//!   when `!in_commit_phase` (e.g., during sampling, uploads, or gradient
//!   phases), and stay uninterruptible once `in_commit_phase` is latched.
//! - Every other op polls.
//!
//! The check is armed for one C-ABI call by [`CancelSlot::arm`] and disarmed
//! when the returned [`Armed`] drops, so a later call never sees an earlier
//! call's context. A failed poll is recorded in the slot; the call reports
//! that recorded cancel ([`Armed::tripped`]), never a reading of error text.

use std::sync::{Arc, Mutex};

use ojas_core::{
    forward_backend_keep, forward_backend_methods, Backend, BackendCore, BackendFloat, BackendInt,
    BackendModule, OjasError,
};

/// The per-call cancel check: `Err` carries the cancel's own message
/// (`"cancelled: Explicit"`, which gusset maps to `context.Canceled`).
pub type Check = Box<dyn FnMut() -> Result<(), String> + Send>;

/// Backend-level cancellation hooks propagated by [`CancelSlot`] so GPU
/// backends can poll cancellation between command chunks and abort waits
/// outside the trainer commit phase.
pub(crate) type BackendCancelPoll = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;

pub(crate) struct BackendCancelHooks {
    pub(crate) set_cancel_poll: Box<dyn Fn(Option<BackendCancelPoll>) + Send + Sync>,
    pub(crate) set_commit_phase: Box<dyn Fn(bool) + Send + Sync>,
    pub(crate) discard_pending: Box<dyn Fn() + Send + Sync>,
}

/// A test fault: the op it fires on and the error it returns.
#[cfg(test)]
type Fault = (&'static str, fn() -> OjasError);

#[derive(Default)]
struct SlotState {
    check: Option<Check>,
    tripped: Option<String>,
    in_commit_phase: bool,
    #[cfg(test)]
    fault: Option<Fault>,
}

/// One per session, shared by every clone of its [`Gated`] backend.
#[derive(Default)]
pub struct CancelSlot {
    state: Mutex<SlotState>,
    hooks: Mutex<Option<Arc<BackendCancelHooks>>>,
}

impl CancelSlot {
    fn lock(&self) -> std::sync::MutexGuard<'_, SlotState> {
        // The check is caller code; a panic in it unwinds out of the job and
        // gusset poisons the handle. The slot's own fields stay consistent.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn hooks(&self) -> Option<Arc<BackendCancelHooks>> {
        self.hooks.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Attach backend-specific cancellation hooks for this session.
    pub(crate) fn attach_backend_hooks(&self, hooks: BackendCancelHooks) {
        *self.hooks.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(hooks));
    }

    /// Install `check` for one call. The call ends when the guard drops.
    pub fn arm(self: &Arc<Self>, check: Check) -> Armed {
        {
            let mut state = self.lock();
            state.check = Some(check);
            state.tripped = None;
            state.in_commit_phase = false;
        }
        if let Some(hooks) = self.hooks() {
            (hooks.set_commit_phase)(false);
            let weak = Arc::downgrade(self);
            let poll: BackendCancelPoll = Arc::new(move || match weak.upgrade() {
                Some(slot) => slot.poll_message(),
                None => Ok(()),
            });
            (hooks.set_cancel_poll)(Some(poll));
        }
        Armed {
            slot: Arc::clone(self),
        }
    }

    /// Latch the trainer commit phase for the remainder of the armed call so
    /// subsequent `sync` and `download` ops stay uninterruptible.
    fn enter_commit_phase(&self) {
        let changed = {
            let mut state = self.lock();
            let prev = state.in_commit_phase;
            state.in_commit_phase = true;
            !prev
        };
        if changed {
            if let Some(hooks) = self.hooks() {
                (hooks.set_commit_phase)(true);
            }
        }
    }

    fn in_commit_phase(&self) -> bool {
        self.lock().in_commit_phase
    }

    /// Run `f` with the commit phase temporarily enabled (e.g. settling a
    /// previous step's held timeout), then restore the previous state.
    pub(crate) fn with_commit_phase<T>(&self, f: impl FnOnce() -> T) -> T {
        let prev = {
            let mut state = self.lock();
            let prev = state.in_commit_phase;
            state.in_commit_phase = true;
            prev
        };
        if !prev {
            if let Some(hooks) = self.hooks() {
                (hooks.set_commit_phase)(true);
            }
        }
        let out = f();
        if !prev {
            {
                let mut state = self.lock();
                state.in_commit_phase = false;
            }
            if let Some(hooks) = self.hooks() {
                (hooks.set_commit_phase)(false);
            }
        }
        out
    }

    /// Run a closing `sync` after a call was cancelled: bypasses `Gated`'s
    /// immediate `sync` refusal and gives the GPU backend a single bounded
    /// chunk-wait window to drain any already-recorded deferred fault so it
    /// never leaks into the next call, without hanging on slow GPU work.
    pub(crate) fn with_bounded_drain<T>(&self, f: impl FnOnce() -> T) -> T {
        let prev_commit = {
            let mut state = self.lock();
            let prev = state.in_commit_phase;
            state.in_commit_phase = true;
            prev
        };
        let hooks = self.hooks();
        if let Some(ref h) = hooks {
            let deadline = std::time::Instant::now() + ojas_wgpu::DEFAULT_CHUNK_WAIT;
            (h.set_commit_phase)(false);
            (h.set_cancel_poll)(Some(Arc::new(move || {
                if std::time::Instant::now() >= deadline {
                    Err("cancelled: drain budget elapsed".to_string())
                } else {
                    Ok(())
                }
            })));
        }
        let out = f();
        {
            let mut state = self.lock();
            state.in_commit_phase = prev_commit;
        }
        if let Some(ref h) = hooks {
            (h.set_commit_phase)(prev_commit);
        }
        out
    }

    /// Run the armed check, returning the cancel message on failure.
    fn poll_message(&self) -> Result<(), String> {
        let mut state = self.lock();
        if let Some(msg) = state.tripped.clone() {
            return Err(msg);
        }
        let Some(check) = state.check.as_mut() else {
            return Ok(());
        };
        match check() {
            Ok(()) => Ok(()),
            Err(msg) => {
                state.tripped = Some(msg.clone());
                Err(msg)
            }
        }
    }

    /// Run the armed check. A failure is recorded and stays failed for the
    /// rest of the call.
    fn poll(&self) -> Result<(), ()> {
        self.poll_message().map_err(|_| ())
    }

    /// A test fault: the next call of `op` fails with `make()`, once.
    #[cfg(test)]
    pub fn inject(&self, op: &'static str, make: fn() -> OjasError) {
        self.lock().fault = Some((op, make));
    }

    #[cfg(test)]
    fn injected(&self, op: &'static str) -> Result<(), OjasError> {
        let mut state = self.lock();
        match state.fault {
            Some((at, make)) if at == op => {
                state.fault = None;
                Err(make())
            }
            _ => Ok(()),
        }
    }
}

/// An armed slot. Dropping it disarms the check and forgets the cancel.
pub struct Armed {
    slot: Arc<CancelSlot>,
}

impl Armed {
    /// The cancel message, when a poll in this call failed.
    pub fn tripped(&self) -> Option<String> {
        self.slot.lock().tripped.clone()
    }

    /// Discard any uncommitted pending GPU commands on the attached backend
    /// after a cancellation outside the commit phase.
    pub(crate) fn discard_pending(&self) {
        if let Some(hooks) = self.slot.hooks() {
            (hooks.discard_pending)();
        }
    }

    /// Run `f` with a bounded drain window on a cancelled call so deferred
    /// faults are reported on this call without hanging.
    pub(crate) fn with_bounded_drain<T>(&self, f: impl FnOnce() -> T) -> T {
        self.slot.with_bounded_drain(f)
    }

    /// Run `f` uninterruptibly while settling a previous step's held timeout.
    pub(crate) fn with_commit_phase<T>(&self, f: impl FnOnce() -> T) -> T {
        self.slot.with_commit_phase(f)
    }

    /// `err` as the call reports it: the recorded cancel when one tripped
    /// (the refused op's error is the gate's own), otherwise `err` with its
    /// kind ([`crate::ojas_error`]).
    pub fn report(&self, context: &str, err: &OjasError) -> String {
        match self.tripped() {
            Some(msg) => msg,
            None => crate::ojas_error(context, err),
        }
    }
}

impl Drop for Armed {
    fn drop(&mut self) {
        {
            let mut state = self.slot.lock();
            state.check = None;
            state.tripped = None;
            state.in_commit_phase = false;
        }
        if let Some(hooks) = self.slot.hooks() {
            (hooks.set_cancel_poll)(None);
            (hooks.set_commit_phase)(false);
        }
    }
}

/// `B` with a cancel poll before every op that may fail without a commit.
#[derive(Clone)]
pub struct Gated<B> {
    inner: B,
    slot: Arc<CancelSlot>,
}

impl<B: Backend> Gated<B> {
    pub fn new(inner: B, slot: Arc<CancelSlot>) -> Self {
        Self { inner, slot }
    }

    pub fn inner(&self) -> &B {
        &self.inner
    }

    /// `op` may be refused: by a test fault, then, when `cancellable`, by
    /// the armed cancel check.
    fn enter(&self, op: &'static str, cancellable: bool) -> Result<(), OjasError> {
        #[cfg(test)]
        self.slot.injected(op)?;
        if cancellable && self.slot.poll().is_err() {
            return Err(OjasError::Backend {
                id: self.inner.id(),
                detail: format!("{op}: refused after the call was cancelled"),
            });
        }
        Ok(())
    }
}

/// The optimizer commit ops that never poll and latch `in_commit_phase = true`
/// so the trainer's closing `sync`, `lend_host`, and `download` stay
/// uninterruptible.
const COMMIT_OPS: [&str; 6] = [
    "adamw_step",
    "muon_ns5_step",
    "adam_step",
    "sgd_step",
    "adamw_step_batch",
    "adam_step_batch",
];

/// Ops that poll outside the commit phase (sampling, uploads, gradient
/// computation) and stay uninterruptible once a commit op has started.
const COMMIT_FINISH_OPS: [&str; 3] = ["sync", "download", "lend_host"];

impl<B: Backend> Gated<B> {
    /// Admission for one `op` method: a test fault, then the phase-aware
    /// cancel poll. Run by the generated forwarding before the inner backend
    /// is touched.
    fn admit(&self, op: &'static str) -> Result<(), OjasError> {
        if COMMIT_OPS.contains(&op) {
            self.slot.enter_commit_phase();
            return self.enter(op, false);
        }
        if COMMIT_FINISH_OPS.contains(&op) {
            return self.enter(op, !self.slot.in_commit_phase());
        }
        self.enter(op, true)
    }
}

/// Every method is generated from `ojas_core::with_backend_methods!`: each
/// `op` runs [`Gated::admit`] then the inner backend's own method, so a
/// provided method the inner backend overrides is never replaced by the
/// trait default, and a method added to the trait is gated without an edit
/// here. A size query or accessor (`pure`) is not gated.
impl<B: Backend> BackendCore for Gated<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, core}
    );
}

impl<B: Backend> BackendFloat for Gated<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, float}
    );
}

impl<B: Backend> BackendInt for Gated<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, int}
    );
}

impl<B: Backend> BackendModule for Gated<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, module}
    );
}

impl<B: Backend> ojas_core::BackendOptim for Gated<B> {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, admit, forward_backend_keep, optim}
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::{AdamWConfig, BackendId, BackendOptim, Budget, GdnInputs, Tensor};
    use ojas_cpu::CpuBackend;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn gated(slot: &Arc<CancelSlot>) -> Gated<CpuBackend> {
        Gated::new(CpuBackend::new(Budget::new(1 << 20)), Arc::clone(slot))
    }

    #[test]
    fn a_cancel_refuses_polling_ops_and_never_the_commit_ops() {
        let slot = Arc::new(CancelSlot::default());
        let g = gated(&slot);
        let budget = Budget::new(1 << 20);
        let x = Tensor::from_f32(&[1.0, 2.0], &[1, 2], &budget).unwrap();
        let armed = slot.arm(Box::new(|| Err("cancelled: Explicit".to_string())));
        let err = g.linear_forward(&x, &x).unwrap_err();
        assert!(matches!(err, OjasError::Backend { .. }), "{err}");
        assert_eq!(armed.tripped().as_deref(), Some("cancelled: Explicit"));
        assert_eq!(armed.report("op", &err), "cancelled: Explicit");
        struct NoopFold;
        impl ojas_core::HostFold for NoopFold {
            fn fold(&mut self, _: usize, _: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
                Ok(())
            }
        }
        // Outside the commit phase, sync, download, and lend_host poll and abort.
        assert!(g.sync().is_err());
        assert!(g.download(&x).is_err());
        assert!(ojas_core::lend(&g, &[&x], NoopFold).is_err());
        // Entering an optimizer commit op latches the commit phase: the
        // optimizer op and the closing sync/download/lend_host run uninterruptibly.
        let mut p = Tensor::from_f32(&[0.5], &[1], &budget).unwrap();
        let grad = Tensor::from_f32(&[0.1], &[1], &budget).unwrap();
        let mut m = Tensor::from_f32(&[0.0], &[1], &budget).unwrap();
        let mut v = Tensor::from_f32(&[0.0], &[1], &budget).unwrap();
        g.adamw_step(
            &mut p,
            &grad,
            &mut m,
            &mut v,
            0,
            AdamWConfig::nanolab(1e-3, 0.0),
        )
        .unwrap();
        g.sync().unwrap();
        g.download(&x).unwrap();
        ojas_core::lend(&g, &[&x], NoopFold).unwrap();
        drop(armed);
        // Disarmed: the next call's ops run and nothing is remembered.
        g.linear_forward(&x, &x).unwrap();
        let armed = slot.arm(Box::new(|| Ok(())));
        assert_eq!(armed.tripped(), None);
        g.linear_forward(&x, &x).unwrap();
    }

    /// The gated delta rule goes through the gate to the inner backend
    /// (not the trait default's refusal), and a cancel refuses it, as it
    /// does every polling op.
    #[test]
    fn the_gated_delta_rule_reaches_the_inner_backend_and_polls() {
        let slot = Arc::new(CancelSlot::default());
        let g = gated(&slot);
        let b = Budget::new(1 << 20);
        let f = |shape: &[usize], v: f32| {
            Tensor::from_f32(&vec![v; shape.iter().product()], shape, &b).unwrap()
        };
        let (q, v, gate, beta) = (
            f(&[1, 3, 1, 2], 0.5),
            f(&[1, 3, 1, 2], 0.25),
            f(&[1, 3, 1], -0.5),
            f(&[1, 3, 1], 0.5),
        );
        let x = GdnInputs {
            q: &q,
            k: &q,
            v: &v,
            g: &gate,
            beta: &beta,
            initial_state: None,
            cu_seqlens: None,
        };
        let fwd = g.chunked_gdn_forward(x).unwrap();
        let want = g.inner.chunked_gdn_forward(x).unwrap();
        assert_eq!(
            fwd.output.to_f32_vec().unwrap(),
            want.output.to_f32_vec().unwrap()
        );
        let grad = g
            .chunked_gdn_backward(x, &fwd.checkpoints, &f(&[1, 3, 1, 2], 1.0), None)
            .unwrap();
        assert!(grad.initial_state.is_none());
        let armed = slot.arm(Box::new(|| Err("cancelled: Explicit".to_string())));
        assert!(g.chunked_gdn_forward(x).is_err());
        assert!(g
            .chunked_gdn_backward(x, &fwd.checkpoints, &f(&[1, 3, 1, 2], 1.0), None)
            .is_err());
        assert_eq!(armed.tripped().as_deref(), Some("cancelled: Explicit"));
    }

    /// `scale_grad` reaches the inner backend: the CPU scales a uniquely
    /// owned gradient in place with no charge, where the trait default
    /// would build and charge a broadcast operand and a new product. A
    /// cancel refuses it, as it does every polling op.
    #[test]
    fn scale_grad_reaches_the_inner_backend_in_place_and_polls() {
        let slot = Arc::new(CancelSlot::default());
        let g = gated(&slot);
        let mut grad = Tensor::from_f32(&[1.0, -2.0, 4.0, 0.5], &[2, 2], g.budget()).unwrap();
        let live = g.budget().live_bytes().unwrap();
        g.budget().reset_peak();
        g.scale_grad(&mut grad, 0.25).unwrap();
        assert_eq!(grad.to_f32_vec().unwrap(), vec![0.25, -0.5, 1.0, 0.125]);
        assert_eq!(g.budget().peak_bytes(), live, "scaled in place, no charge");
        let armed = slot.arm(Box::new(|| Err("cancelled: Explicit".to_string())));
        assert!(g.scale_grad(&mut grad, 0.5).is_err());
        assert_eq!(armed.tripped().as_deref(), Some("cancelled: Explicit"));
        assert_eq!(grad.to_f32_vec().unwrap(), vec![0.25, -0.5, 1.0, 0.125]);
    }

    /// Forwards every method to `inner` except
    /// `causal_sdpa_backward_recompute`, which `Spy` overrides.
    macro_rules! all_but_recompute {
        (causal_sdpa_backward_recompute, { $($item:tt)* }) => {};
        ($name:ident, { $($item:tt)* }) => {
            $($item)*
        };
    }

    /// A backend whose `causal_sdpa_backward_recompute` is an override
    /// (the trait default would compose the forward and the backward): it
    /// counts the call and answers with its own marker error.
    struct Spy {
        inner: CpuBackend,
        recomputes: AtomicUsize,
    }

    impl Spy {
        fn new() -> Self {
            Self {
                inner: CpuBackend::new(Budget::new(1 << 20)),
                recomputes: AtomicUsize::new(0),
            }
        }
    }

    impl BackendCore for Spy {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_recompute, core}
        );
    }

    impl BackendFloat for Spy {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_recompute, float}
        );
    }

    impl BackendInt for Spy {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_recompute, int}
        );
    }

    impl BackendModule for Spy {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_recompute, module}
        );
        fn causal_sdpa_backward_recompute(
            &self,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: Option<usize>,
        ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
            self.recomputes.fetch_add(1, Ordering::SeqCst);
            Err(OjasError::Backend {
                id: BackendId::Cpu,
                detail: "spy:recompute".into(),
            })
        }
    }

    impl ojas_core::BackendOptim for Spy {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_recompute, optim}
        );
    }

    /// A backend's own `causal_sdpa_backward_recompute` is what a gated
    /// call runs (not the trait default's forward and backward), and a
    /// cancel refuses it before it runs.
    #[test]
    fn the_gated_recompute_override_is_reached_and_polls() {
        let slot = Arc::new(CancelSlot::default());
        let g = Gated::new(Spy::new(), Arc::clone(&slot));
        let b = Budget::new(1 << 10);
        let t = Tensor::from_f32(&[1.0], &[1], &b).unwrap();
        let err = g
            .causal_sdpa_backward_recompute(&t, &t, &t, &t, None)
            .unwrap_err();
        assert!(err.to_string().contains("spy:recompute"), "{err}");
        assert_eq!(g.inner().recomputes.load(Ordering::SeqCst), 1);
        let armed = slot.arm(Box::new(|| Err("cancelled: Explicit".to_string())));
        let err = g
            .causal_sdpa_backward_recompute(&t, &t, &t, &t, None)
            .unwrap_err();
        assert!(err.to_string().contains("refused after"), "{err}");
        assert_eq!(armed.tripped().as_deref(), Some("cancelled: Explicit"));
        assert_eq!(g.inner().recomputes.load(Ordering::SeqCst), 1);
    }

    /// `(kind, name)` of every method in `with_backend_methods!`.
    const METHODS: &[(&str, &str)] = {
        macro_rules! kinds {
            ({} $($kind:ident fn $name:ident(&self $(, $arg:ident : $ty:ty)*) -> $ret:ty;)*) => {
                &[$((stringify!($kind), stringify!($name))),*]
            };
        }
        ojas_core::with_backend_methods!(kinds, {})
    };

    /// The phase-aware commit contract: outside the commit phase only
    /// `COMMIT_OPS` skip polling (`sync`, `download`, and `lend_host` abort);
    /// once a commit op runs, `COMMIT_FINISH_OPS` also stay uninterruptible.
    #[test]
    fn only_the_commit_ops_skip_the_cancel_poll() {
        let slot = Arc::new(CancelSlot::default());
        let g = gated(&slot);
        // Outside commit phase: test each op with a fresh armed guard so
        // commit ops do not latch commit phase for subsequent iterations.
        for &(_, name) in METHODS.iter().filter(|(kind, _)| *kind == "op") {
            let _armed = slot.arm(Box::new(|| Err("cancelled: Explicit".to_string())));
            assert_eq!(
                g.admit(name).is_err(),
                !COMMIT_OPS.contains(&name),
                "{name}: wrong polling outside commit phase"
            );
        }
        // Inside commit phase: both COMMIT_OPS and COMMIT_FINISH_OPS skip polling.
        let _armed = slot.arm(Box::new(|| Err("cancelled: Explicit".to_string())));
        g.admit("adamw_step").unwrap();
        for &(_, name) in METHODS.iter().filter(|(kind, _)| *kind == "op") {
            let uninterruptible = COMMIT_OPS.contains(&name) || COMMIT_FINISH_OPS.contains(&name);
            assert_eq!(
                g.admit(name).is_err(),
                !uninterruptible,
                "{name}: wrong polling inside commit phase"
            );
        }
        for name in COMMIT_OPS.into_iter().chain(COMMIT_FINISH_OPS) {
            assert!(
                METHODS.contains(&("op", name)),
                "{name} is not an op method"
            );
        }
    }

    /// Per-call cost of the gate (admission, then the inner call) on ops that
    /// do almost no work, so the wrapper dominates: `sync` (never polls) and a
    /// four-element add (polls, then adds). Prints ns per call.
    #[test]
    #[ignore = "benchmark; run with --release --ignored --nocapture"]
    fn gate_overhead_bench() {
        const CALLS: usize = 1_000_000;
        let slot = Arc::new(CancelSlot::default());
        let g = gated(&slot);
        let b = Budget::new(1 << 20);
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &b).unwrap();
        let per_call = |f: &mut dyn FnMut()| {
            let start = std::time::Instant::now();
            for _ in 0..CALLS {
                f();
            }
            start.elapsed().as_nanos() as f64 / CALLS as f64
        };
        let sync = per_call(&mut || g.sync().unwrap());
        let add = per_call(&mut || {
            std::hint::black_box(g.residual_add_forward(&x, &x).unwrap());
        });
        println!("GATE-BENCH sync_ns={sync:.3} add_ns={add:.3}");
    }

    #[test]
    fn an_error_with_no_cancel_keeps_its_kind() {
        let slot = Arc::new(CancelSlot::default());
        let armed = slot.arm(Box::new(|| Ok(())));
        let err = OjasError::NonFinite { op: "x" };
        assert!(armed.report("ctx", &err).starts_with("ojas:E_NONFINITE:"));
    }
}
