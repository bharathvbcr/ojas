//! ft-7304e7f9 K4: the Budget trim callback must not wait behind a busy Metal worker.
//!
//! The "worker" here is a channel nobody serves, standing in for a worker stuck in a long `Fit`.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ojas_core::{Budget, BudgetTrimHandler, OjasError, Scratch};

use super::{MetalWorkerInner, MetalWorkerTrimHandler, WorkerCmd, TRIM_HANDLER_WAIT};

/// A worker whose command queue is never served.
fn stuck_worker() -> (Arc<MetalWorkerInner>, mpsc::Receiver<WorkerCmd>) {
    let (tx, rx) = mpsc::channel::<WorkerCmd>();
    let inner = Arc::new(MetalWorkerInner {
        tx: Mutex::new(Some(tx)),
        join: Mutex::new(None),
    });
    (inner, rx)
}

/// Run `f` on its own thread and fail the test, instead of hanging it, if it is still running
/// after `limit`.
fn within<T: Send + 'static>(
    limit: Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> (T, Duration) {
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let t0 = Instant::now();
        let out = f();
        let _ = done_tx.send((out, t0.elapsed()));
    });
    done_rx
        .recv_timeout(limit)
        .unwrap_or_else(|_| panic!("call still blocked after {limit:?}"))
}

#[test]
fn trim_handler_returns_promptly_while_the_worker_is_busy() {
    let (inner, rx) = stuck_worker();
    let handler = MetalWorkerTrimHandler {
        worker: Arc::downgrade(&inner),
    };
    let (freed, took) = within(TRIM_HANDLER_WAIT * 10, move || handler.trim_memory(1 << 20));
    assert_eq!(freed, 0);
    assert!(
        took < TRIM_HANDLER_WAIT * 5,
        "handler took {took:?}, bound is {TRIM_HANDLER_WAIT:?}"
    );
    drop(rx);
    drop(inner);
}

#[test]
fn over_budget_caller_is_refused_while_the_worker_is_busy() {
    let (inner, rx) = stuck_worker();
    let budget = Budget::new(1 << 20);
    budget.add_trim_handler(Arc::new(MetalWorkerTrimHandler {
        worker: Arc::downgrade(&inner),
    }));
    let held = Scratch::<u8>::try_alloc(600 << 10, &budget).expect("held");

    let b = budget.clone();
    let (res, took) = within(TRIM_HANDLER_WAIT * 10, move || {
        b.try_reserve(600 << 10).map(|_| ())
    });
    assert!(
        matches!(res, Err(OjasError::CapacityExceeded { .. })),
        "got {res:?}"
    );
    assert!(
        took < TRIM_HANDLER_WAIT * 5,
        "refusal took {took:?}, bound is {TRIM_HANDLER_WAIT:?}"
    );
    drop(held);
    drop(rx);
    drop(inner);
}
