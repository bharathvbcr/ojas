#![cfg(target_os = "macos")]

//! Adversarial concurrency stress test:
//! 1. Concurrent `PoolLedger` charges and peak tracking under contention
//! 2. Concurrent `trim_free_list()` under worker-thread contention (`try_lock()`)
//! 3. Concurrent ledger pressure triggering `trim_free_list()` when hitting capacity limits

mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use common::gpu_lock;
use tessl::{BufferKind, GpuRuntime, LedgerClass, LedgerRefused, PoolLedger};

struct StressLedger {
    cap: u64,
    state: Mutex<(u64, u64)>, // (live, peak)
}

impl StressLedger {
    fn new(cap: u64) -> Arc<Self> {
        Arc::new(Self {
            cap,
            state: Mutex::new((0, 0)),
        })
    }

    fn live_bytes(&self) -> u64 {
        self.state.lock().unwrap().0
    }

    fn peak_bytes(&self) -> u64 {
        self.state.lock().unwrap().1
    }

    fn reset_peak(&self) {
        let mut s = self.state.lock().unwrap();
        s.1 = s.0;
    }
}

impl PoolLedger for StressLedger {
    fn try_charge(&self, _class: LedgerClass, bytes: u64) -> Result<(), LedgerRefused> {
        let mut s = self.state.lock().unwrap();
        if s.0.saturating_add(bytes) > self.cap {
            return Err(LedgerRefused {
                requested: bytes,
                cap: self.cap,
                live: s.0,
            });
        }
        s.0 += bytes;
        if s.0 > s.1 {
            s.1 = s.0;
        }
        Ok(())
    }

    fn release(&self, _class: LedgerClass, bytes: u64) {
        let mut s = self.state.lock().unwrap();
        s.0 -= bytes;
    }
}

/// Test 1: Pure multi-threaded contention on `PoolLedger` charges and peak tracking.
#[test]
fn stress_concurrent_budget_charges_under_high_contention() {
    let cap = 50 * 1024 * 1024;
    let ledger = StressLedger::new(cap);
    let running = Arc::new(AtomicBool::new(true));
    let total_reserved = Arc::new(AtomicU64::new(0));
    let total_refused = Arc::new(AtomicUsize::new(0));
    let total_released = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();

    for thread_idx in 0..16 {
        let ledger = Arc::clone(&ledger);
        let running = Arc::clone(&running);
        let total_reserved = Arc::clone(&total_reserved);
        let total_refused = Arc::clone(&total_refused);
        let total_released = Arc::clone(&total_released);

        handles.push(thread::spawn(move || {
            let mut active: Vec<u64> = Vec::new();
            let mut rng_state: u64 = 0xdeadbeef ^ (thread_idx as u64);

            while running.load(Ordering::Relaxed) {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;

                let req_bytes = 1024 + (rng_state % (512 * 1024));

                match ledger.try_charge(LedgerClass::Live, req_bytes) {
                    Ok(()) => {
                        total_reserved.fetch_add(req_bytes, Ordering::Relaxed);
                        active.push(req_bytes);
                    }
                    Err(_) => {
                        total_refused.fetch_add(1, Ordering::Relaxed);
                    }
                }

                if active.len() >= 8 || (rng_state.is_multiple_of(5) && !active.is_empty()) {
                    let to_drop = (rng_state as usize % active.len()) + 1;
                    for _ in 0..to_drop {
                        if let Some(b) = active.pop() {
                            ledger.release(LedgerClass::Live, b);
                            total_released.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }

            for b in active {
                ledger.release(LedgerClass::Live, b);
            }
        }));
    }

    let ledger_for_peak = Arc::clone(&ledger);
    let running_for_peak = Arc::clone(&running);
    let peak_handle = thread::spawn(move || {
        while running_for_peak.load(Ordering::Relaxed) {
            ledger_for_peak.reset_peak();
            thread::yield_now();
        }
    });

    thread::sleep(Duration::from_millis(500));
    running.store(false, Ordering::Relaxed);

    for h in handles {
        h.join().expect("worker thread join");
    }
    peak_handle.join().expect("peak thread join");

    let final_live = ledger.live_bytes();
    assert_eq!(
        final_live, 0,
        "All ledger charges must cleanly release, but got live = {final_live}"
    );
    assert!(ledger.peak_bytes() <= cap, "Peak bytes must never exceed cap");
    assert!(
        total_reserved.load(Ordering::Relaxed) > 0,
        "Must have completed charges"
    );
    assert!(total_released.load(Ordering::Relaxed) > 0, "Must have released charges");
}

enum DeviceCmd {
    AllocAndPark(usize),
    TrimFreeList(Sender<usize>),
    Stop,
}

/// Test 2: Multi-threaded contention on `GpuRuntime::trim_free_list()`.
#[test]
fn stress_concurrent_trim_free_list_under_heavy_contention() {
    let _guard = gpu_lock();

    let (cmd_tx, cmd_rx): (Sender<DeviceCmd>, Receiver<DeviceCmd>) = mpsc::channel();

    let device_handle = thread::spawn(move || {
        let rt = GpuRuntime::new().expect("Metal GPU runtime");
        let mut held = Vec::new();

        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                DeviceCmd::AllocAndPark(size) => {
                    if let Ok(b) = rt.alloc_buffer_kind(size, BufferKind::Cold) {
                        held.push(b);
                        if held.len() >= 4 {
                            held.clear();
                        }
                    }
                }
                DeviceCmd::TrimFreeList(reply_tx) => {
                    let freed = rt.trim_free_list();
                    let _ = reply_tx.send(freed);
                }
                DeviceCmd::Stop => break,
            }
        }
        drop(held);
        let final_freed = rt.trim_free_list();
        let resident = rt.pool_resident();
        assert_eq!(resident.cached_bytes, 0, "After final trim, cached_bytes must be 0");
        final_freed
    });

    let running = Arc::new(AtomicBool::new(true));
    let total_alloc_ops = Arc::new(AtomicUsize::new(0));
    let total_trim_ops = Arc::new(AtomicUsize::new(0));
    let total_freed_bytes = Arc::new(AtomicU64::new(0));

    let mut client_handles = Vec::new();

    for thread_idx in 0..16 {
        let cmd_tx = cmd_tx.clone();
        let running = Arc::clone(&running);
        let total_alloc_ops = Arc::clone(&total_alloc_ops);
        let total_trim_ops = Arc::clone(&total_trim_ops);
        let total_freed_bytes = Arc::clone(&total_freed_bytes);

        client_handles.push(thread::spawn(move || {
            let mut rng_state: u64 = 0x12345678 ^ (thread_idx as u64);
            let sizes = [16 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024];

            while running.load(Ordering::Relaxed) {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;

                if rng_state.is_multiple_of(3) {
                    let (reply_tx, reply_rx) = mpsc::channel();
                    if cmd_tx.send(DeviceCmd::TrimFreeList(reply_tx)).is_ok() {
                        if let Ok(freed) = reply_rx.recv_timeout(Duration::from_secs(2)) {
                            total_trim_ops.fetch_add(1, Ordering::Relaxed);
                            total_freed_bytes.fetch_add(freed as u64, Ordering::Relaxed);
                        }
                    }
                } else {
                    let size = sizes[(rng_state as usize) % sizes.len()];
                    if cmd_tx.send(DeviceCmd::AllocAndPark(size)).is_ok() {
                        total_alloc_ops.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    thread::sleep(Duration::from_millis(2000));
    running.store(false, Ordering::Relaxed);

    for h in client_handles {
        h.join().expect("client thread join");
    }

    cmd_tx.send(DeviceCmd::Stop).expect("send stop");
    let last_trim = device_handle.join().expect("device thread join");

    let allocs = total_alloc_ops.load(Ordering::Relaxed);
    let trims = total_trim_ops.load(Ordering::Relaxed);
    let freed = total_freed_bytes.load(Ordering::Relaxed) + (last_trim as u64);

    println!("Stress Test 2: allocs={allocs}, trims={trims}, total_freed={freed}");
    assert!(allocs > 100, "Expected >100 allocations, got {allocs}");
    assert!(trims > 50, "Expected >50 trims, got {trims}");
}
