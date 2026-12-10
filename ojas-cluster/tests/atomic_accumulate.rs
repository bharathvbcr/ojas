//! ft-7304e7f9 K1: `EmeansSession::accumulate` is all-or-nothing across assignment windows.
//!
//! Inputs: k = 1, d = 1, init centroid 2^63, `assignment_chunk_size = 1`. A chunk whose second
//! row is -2^63 passes the finite pre-check (row norm 2^126), but its exact squared distance to the
//! centroid is 2^128 and does not fit f32, so window 2 refuses with `NonFinite` after window 1 has
//! been assigned and gathered.

use std::sync::Arc;

use ojas_cluster::{
    ClusterDevice, CpuMath, EmeansConfig, EmeansEngine, EmeansFit, EmeansSession, MetalPrecision,
};
use ojas_core::{
    BackendId, Budget, DType, DeviceBuffer, FenceError, HostLease, HostLeaseMut, MappedBuffer,
    OjasError, Tensor, Timeline,
};

const BIG: f32 = 9.223_372e18; // 2^63, exact in f32 and bf16

/// Open a `ClusterDevice::Metal` engine, asserting `OjasError::Unsupported` when compiled
/// without Metal support, skipping cleanly only when `OJAS_ALLOW_NO_GPU=1`, and failing otherwise.
fn open_metal_engine(precision: MetalPrecision, budget: &Budget) -> Option<EmeansEngine> {
    let res = EmeansEngine::new(ClusterDevice::Metal { precision }, budget);
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    {
        match res {
            Err(OjasError::Unsupported { op: "emeans", .. }) => None,
            other => panic!("expected Unsupported without macOS+metal, got {other:?}"),
        }
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        ojas_test_support::skip::open_or_skip(
            ojas_test_support::skip::Gpu::Metal,
            "Metal engine",
            res,
        )
    }
}

#[derive(Debug)]
struct MockTimeline;
impl Timeline for MockTimeline {
    fn submitted(&self) -> Result<u64, FenceError> {
        Ok(1)
    }
    fn completed(&self) -> Result<u64, FenceError> {
        Ok(1)
    }
    fn wait(&self, _value: u64) -> Result<(), FenceError> {
        Ok(())
    }
}

struct MockLease {
    bytes: Vec<u8>,
}

impl HostLease for MockLease {
    fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
    fn as_f32(&self) -> Result<&[f32], OjasError> {
        Err(OjasError::Unsupported {
            op: "MockLease::as_f32",
            detail: "bf16 only".to_string(),
        })
    }
}

#[derive(Debug)]
struct MockMappedBuffer {
    bytes: Vec<u8>,
    timeline: MockTimeline,
}

impl DeviceBuffer for MockMappedBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Metal
    }
    fn byte_len(&self) -> usize {
        self.bytes.len()
    }
    fn read_bytes(&self, _offset: usize, _len: usize) -> Result<Vec<u8>, OjasError> {
        panic!("MappedBuffer must use host_view_window()");
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl MappedBuffer for MockMappedBuffer {
    fn host_ptr(&self) -> *mut u8 {
        std::ptr::null_mut()
    }
    fn gpu_address(&self) -> u64 {
        0
    }
    fn timeline(&self) -> &dyn Timeline {
        &self.timeline
    }
    fn host_read(&self) -> Result<Box<dyn HostLease>, FenceError> {
        Ok(Box::new(MockLease {
            bytes: self.bytes.clone(),
        }))
    }
    fn host_write(&self) -> Result<Box<dyn HostLeaseMut>, FenceError> {
        Err(FenceError::Poisoned)
    }
}

#[derive(Clone, Copy, Debug)]
enum Arm {
    F32,
    Bf16,
    MappedBf16,
}

fn bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    assert_eq!(bits & 0xffff, 0, "{v} is not exactly representable in bf16");
    (bits >> 16) as u16
}

fn chunk(arm: Arm, vals: &[f32], budget: &Budget) -> Tensor {
    let shape = [vals.len(), 1];
    match arm {
        Arm::F32 => Tensor::from_f32(vals, &shape, budget).expect("f32 chunk"),
        Arm::Bf16 => {
            let bits: Vec<u16> = vals.iter().map(|&v| bf16_bits(v)).collect();
            Tensor::from_bf16_bits(&bits, &shape, budget).expect("bf16 chunk")
        }
        Arm::MappedBf16 => {
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| bf16_bits(v).to_ne_bytes())
                .collect();
            Tensor::from_mapped(
                Arc::new(MockMappedBuffer {
                    bytes,
                    timeline: MockTimeline,
                }),
                &shape,
                DType::Bf16,
                budget,
            )
            .expect("mapped bf16 chunk")
        }
    }
}

fn config() -> EmeansConfig {
    let mut cfg = EmeansConfig::new(1);
    cfg.nepochs = 1.0;
    cfg.batch_size = Some(2);
    cfg.assignment_chunk_size = 1;
    cfg
}

fn run_clean(engine: &EmeansEngine, init: &Tensor, arm: Arm, io: &Budget) -> EmeansFit {
    let mut s = EmeansSession::begin(engine, 2, init, &config()).expect("clean begin");
    s.accumulate(&chunk(arm, &[0.0, 1.0], io))
        .expect("clean chunk");
    s.update().expect("clean update");
    s.end_epoch().expect("clean end_epoch");
    s.finalize().expect("clean finalize")
}

fn assert_fits_bit_equal(got: &EmeansFit, want: &EmeansFit, what: &str) {
    assert_eq!(got.labels, want.labels, "{what}: labels");
    assert_eq!(
        got.cluster_counts, want.cluster_counts,
        "{what}: cluster_counts"
    );
    let bits = |f: &EmeansFit| -> Vec<u32> {
        f.centroids
            .f32_slice()
            .expect("centroids")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    assert_eq!(bits(got), bits(want), "{what}: centroid bits");
    let ubits = |f: &EmeansFit| -> Vec<u32> { f.usage.iter().map(|v| v.to_bits()).collect() };
    assert_eq!(ubits(got), ubits(want), "{what}: usage bits");
    assert_eq!(
        got.epoch_stats[0].mean_objective.to_bits(),
        want.epoch_stats[0].mean_objective.to_bits(),
        "{what}: epoch objective bits"
    );
}

fn check_failed_window_leaves_no_trace(engine: &EmeansEngine, arm: Arm, io: &Budget) {
    let init = Tensor::from_f32(&[BIG], &[1, 1], io).expect("init");
    let want = run_clean(engine, &init, arm, io);

    let mut s = EmeansSession::begin(engine, 2, &init, &config()).expect("begin");
    let err = s
        .accumulate(&chunk(arm, &[0.0, -BIG], io))
        .expect_err("window 2 must refuse");
    assert!(
        matches!(err, OjasError::NonFinite { op: "emeans" }),
        "{arm:?}: expected NonFinite, got {err:?}"
    );
    assert_eq!(s.remaining_in_batch(), 2, "{arm:?}: progress must not move");
    assert_eq!(s.remaining_in_epoch(), 2, "{arm:?}: progress must not move");

    // Feeding the rows again must give exactly an uninterrupted session's bits.
    s.accumulate(&chunk(arm, &[0.0, 1.0], io))
        .expect("retry chunk");
    s.update().expect("update");
    s.end_epoch().expect("end_epoch");
    let got = s.finalize().expect("finalize");
    assert_fits_bit_equal(&got, &want, &format!("{arm:?}"));
}

fn cpu_engine(budget: &Budget) -> EmeansEngine {
    EmeansEngine::new(
        ClusterDevice::Cpu {
            threads: Some(2),
            math: CpuMath::Exact,
        },
        budget,
    )
    .expect("cpu engine")
}

#[test]
fn cpu_f32_failed_second_window_leaves_session_untouched() {
    let io = Budget::new(1 << 20);
    let budget = Budget::new(8 << 20);
    check_failed_window_leaves_no_trace(&cpu_engine(&budget), Arm::F32, &io);
}

#[test]
fn cpu_bf16_failed_second_window_leaves_session_untouched() {
    let io = Budget::new(1 << 20);
    let budget = Budget::new(8 << 20);
    check_failed_window_leaves_no_trace(&cpu_engine(&budget), Arm::Bf16, &io);
}

#[test]
fn cpu_mapped_bf16_failed_second_window_leaves_session_untouched() {
    let io = Budget::new(1 << 20);
    let budget = Budget::new(8 << 20);
    check_failed_window_leaves_no_trace(&cpu_engine(&budget), Arm::MappedBf16, &io);
}

/// ft-7304e7f9 criterion 7: the Metal session against the same two-window shape.
///
/// Metal is fail-closed, not all-or-nothing. The -2^63 row passes the host checks, the GPU distance
/// overflows, and tessl latches the fault (`ensure_not_faulted`), so the chunk's first window stays
/// in the GPU accumulators and every later `accumulate` is refused. The latch clears only in
/// `reset_pass_accumulators`, which the session calls from `begin` and from
/// `end_epoch(Some(_))`; after the failed chunk neither `update` nor `end_epoch` is reachable
/// (no rows were counted), so the session cannot be reset and must be dropped.
#[test]
fn metal_f32_failed_second_window_fails_closed() {
    let io = Budget::new(1 << 20);
    let budget = Budget::new(64 << 20);
    let Some(engine) = open_metal_engine(MetalPrecision::F32, &budget) else {
        return;
    };
    let init = Tensor::from_f32(&[BIG], &[1, 1], &io).expect("init");
    let mut s = EmeansSession::begin(&engine, 2, &init, &config()).expect("begin");

    s.accumulate(&chunk(Arm::F32, &[0.0, -BIG], &io))
        .expect_err("the overflowing second window must error");
    assert_eq!(s.remaining_in_batch(), 2, "the failed chunk is not counted");

    s.accumulate(&chunk(Arm::F32, &[0.0, 1.0], &io))
        .expect_err("a latched fault must refuse further accumulates");
    assert_eq!(s.remaining_in_batch(), 2);
    assert!(
        matches!(s.update(), Err(OjasError::OutOfRange { .. })),
        "update must refuse: no full batch was counted"
    );
    assert!(
        matches!(s.end_epoch(), Err(OjasError::OutOfRange { .. })),
        "end_epoch must refuse: no committed rows, so the latch cannot be reset"
    );
}
