//! ft-7304e7f9 K3: transient gathers, label vectors and closing centroids are charged to the
//! Budget before they are allocated, so a counting allocator's heap peak stays within the Budget's
//! high-water mark plus a small constant (the same method as ojas-device/src/bandwidth.rs).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ojas_cluster::{assign_cpu_f32, lloyd_fit, CpuMath, CpuPool, CpuSession, LloydConfig};
use ojas_core::{Budget, OjasError, Tensor};

struct Counting;

static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn add(bytes: usize) {
    let now = CUR.fetch_add(bytes, Ordering::SeqCst) + bytes;
    PEAK.fetch_max(now, Ordering::SeqCst);
}

// SAFETY: every method forwards to `System` unchanged and only adjusts counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            add(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            add(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CUR.fetch_sub(layout.size(), Ordering::SeqCst);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                add(new_size - layout.size());
            } else {
                CUR.fetch_sub(layout.size() - new_size, Ordering::SeqCst);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Small constant for what is count-sized, not data-sized, and so not charged: `CpuPool::run` keeps
/// one `Option<T>` slot and one output entry per task (`T` is at most 48 B), the closures and
/// `Arc`s are a few hundred bytes, and thread bookkeeping is small. The largest task count here is
/// 256 assignment tiles (400_000 rows in 16_384-row chunks): 256 x (48 + 48) B = 24 KiB, plus the
/// 64 gather tasks of the session workload (64 x 96 B = 6 KiB). 128 KiB is about 4x that.
const SLACK: usize = 128 << 10;

static SERIAL: Mutex<()> = Mutex::new(());

/// Run `f` and return (heap peak above the starting heap, Budget peak above its starting live bytes).
fn measure<R>(budget: &Budget, f: impl FnOnce() -> R) -> (R, usize, usize) {
    let base = CUR.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    let live0 = budget.live_bytes().expect("live") as usize;
    budget.reset_peak();
    let out = f();
    let heap = PEAK.load(Ordering::SeqCst).saturating_sub(base);
    let charged = (budget.peak_bytes() as usize).saturating_sub(live0);
    (out, heap, charged)
}

fn assert_within(what: &str, heap: usize, charged: usize) {
    assert!(
        heap <= charged + SLACK,
        "{what}: heap peak {heap} B exceeds Budget high-water {charged} B + {SLACK} B slack \
         ({} B uncharged)",
        heap - charged
    );
}

fn rows(n: usize, d: usize) -> Vec<f32> {
    (0..n * d)
        .map(|i| (((i * 2_654_435_761) >> 7) % 2001) as f32 / 1000.0 - 1.0)
        .collect()
}

fn session_workload(budget: &Budget) -> (usize, usize, usize) {
    let (k, d, m) = (1024_usize, 128_usize, 512_usize);
    let pool = CpuPool::new(Some(2)).expect("pool");
    let init = rows(k, d);
    let x = rows(m, d);
    let mut sess =
        CpuSession::new(k, d, false, 0.1, 1e-4, 1.0, 42, &init, budget).expect("session");
    sess.reset_pass_accumulators(true);
    let (_, heap_acc, charged_acc) = measure(budget, || {
        sess.accumulate_f32_chunk(&pool, &x, m, CpuMath::Exact, None, budget)
            .expect("accumulate");
    });
    assert_within("final-epoch parallel gather", heap_acc, charged_acc);
    let (out, heap_fin, charged_fin) = measure(budget, || {
        sess.finalize_closing_centroids().expect("closing")
    });
    assert_eq!(out.len(), k * d);
    assert_within("finalize_closing_centroids", heap_fin, charged_fin);
    (k, d, charged_acc)
}

#[test]
fn heap_peak_stays_within_budget_high_water() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let budget = Budget::new(256 << 20);
    session_workload(&budget);

    // Label vectors returned by the standalone entry points.
    let (n, d, k) = (400_000_usize, 2_usize, 4_usize);
    let x = rows(n, d);
    let cents = x[..k * d].to_vec();
    let pool = CpuPool::new(Some(2)).expect("pool");
    let (res, heap, charged) = measure(&budget, || {
        assign_cpu_f32(
            &pool,
            &x,
            n,
            d,
            &cents,
            k,
            16_384,
            CpuMath::Exact,
            false,
            &budget,
        )
        .expect("assign")
    });
    assert_eq!(res.0.len(), n);
    assert_within("assign_cpu_f32 labels", heap, charged);

    let xt = Tensor::from_f32(&x, &[n, d], &budget).expect("tensor");
    let mut cfg = LloydConfig::new(k);
    cfg.max_iters = 2;
    cfg.threads = Some(2);
    cfg.math = CpuMath::Exact;
    let (fit, heap, charged) = measure(&budget, || {
        lloyd_fit(&xt, None, &cfg, &budget).expect("lloyd")
    });
    assert_eq!(fit.labels.len(), n);
    assert_within("lloyd_fit labels", heap, charged);
}

/// Run the session workload on pre-built inputs, so the heap measured around it holds only what
/// the engine allocated.
fn run_workload(
    pool: &CpuPool,
    init: &[f32],
    x: &[f32],
    (k, d, m): (usize, usize, usize),
    budget: &Budget,
) -> Result<(), OjasError> {
    let mut s = CpuSession::new(k, d, false, 0.1, 1e-4, 1.0, 42, init, budget)?;
    s.reset_pass_accumulators(true);
    s.accumulate_f32_chunk(pool, x, m, CpuMath::Exact, None, budget)?;
    s.finalize_closing_centroids().map(|_| ())
}

/// A cap `SLACK` below the counting allocator's measured heap peak must refuse. If any data-sized
/// allocation were uncharged, the Budget's own peak would sit more than `SLACK` under the heap
/// peak and this cap would not refuse.
#[test]
fn cap_below_the_measured_heap_peak_refuses() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let dims = (1024_usize, 128_usize, 512_usize);
    let pool = CpuPool::new(Some(2)).expect("pool");
    let init = rows(dims.0, dims.1);
    let x = rows(dims.2, dims.1);

    let probe = Budget::new(256 << 20);
    let (res, heap, _) = measure(&probe, || run_workload(&pool, &init, &x, dims, &probe));
    res.expect("uncapped run");
    assert!(
        heap > 2 * SLACK,
        "workload too small to test: heap peak {heap} B"
    );

    let capped = Budget::new((heap - SLACK) as u64);
    let res = run_workload(&pool, &init, &x, dims, &capped);
    assert!(
        matches!(res, Err(OjasError::CapacityExceeded { .. })),
        "a cap {SLACK} B below the measured heap peak ({heap} B) must refuse, got {res:?}"
    );
}
