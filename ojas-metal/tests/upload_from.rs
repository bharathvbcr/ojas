//! `MetalBackend::upload_from` through `ojas_core::upload_from`: a new
//! tensor written once by a caller's source straight into a device buffer's
//! mapping on the device thread, with no host tensor and no copy
//! (the lend-host design plan (kept outside this repository), Phase 4).
//!
//! - The bits are what the source wrote, for f32, bf16 and f16, at one
//!   element and over 1 MiB: route `Direct`, one `sourced` upload of exactly
//!   the tensor's bytes, nothing copied and nothing read back.
//! - The tensor is charged once: a budget of the tensor's own bytes admits
//!   it, where the staging route (host scratch, then `upload`) needs twice
//!   that and is refused.
//! - A short or long write, the source's own error and its panic each keep
//!   nothing (no charge, no buffer, no count) and leave the backend working;
//!   a source that calls the backend is refused.
//! - Behind recorded work the upload waits once (`Wait::Upload`), as a
//!   mapped-write upload does, and the recorded work is unharmed.

#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use std::panic::{catch_unwind, AssertUnwindSafe};

use common::*;
use ojas_core::{
    upload_by_staging, upload_from, BackendCore, BackendFloat, Budget, DType, HostSink, HostSlice,
    HostSource, OjasError, SourceRoute, Tensor,
};
use ojas_metal::MetalBackend;

/// Writes `values` (as bits for the half dtypes), `short` fewer or `extra`
/// more than the sink holds.
#[derive(Clone, Default)]
struct Values {
    f32s: Vec<f32>,
    halves: Vec<u16>,
    short: usize,
    extra: usize,
}

impl HostSource for Values {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        let n = sink.capacity() + self.extra - self.short;
        match sink {
            HostSink::F32(s) => s.extend(self.f32s.iter().cycle().take(n)),
            HostSink::Bf16(s) | HostSink::F16(s) => s.extend(self.halves.iter().cycle().take(n)),
        }
        Ok(())
    }
}

/// Edge values: NaN payloads, infinities, -0.0, a subnormal, the largest
/// finite, then ordinary ones.
fn edge_f32(n: usize) -> Vec<f32> {
    let edges = [
        f32::from_bits(0x7fc0_1234),
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        f32::from_bits(1),
        f32::MAX,
    ];
    (0..n)
        .map(|i| edges.get(i).copied().unwrap_or(i as f32 * 0.25 - 3.0))
        .collect()
}

fn edge_halves(n: usize) -> Vec<u16> {
    let edges = [0x7fc1u16, 0x7f80, 0xff80, 0x8000, 0x0001, 0x7f7f];
    (0..n)
        .map(|i| {
            edges
                .get(i)
                .copied()
                .unwrap_or((i as u16).wrapping_mul(2654))
        })
        .collect()
}

/// The bits `download` returns for `t`.
fn downloaded(m: &MetalBackend, t: &Tensor) -> Vec<u32> {
    let h = ok("download", m.download(t));
    match ok("host slice", h.host_slice()) {
        HostSlice::F32(v) => v.iter().map(|x| x.to_bits()).collect(),
        HostSlice::U32(v) => v.to_vec(),
        HostSlice::Bf16(v) | HostSlice::F16(v) => v.iter().map(|&h| u32::from(h)).collect(),
        other => panic!("unexpected dtype {:?}", other.dtype()),
    }
}

#[test]
fn the_source_writes_the_device_buffer_once_bit_for_bit() {
    let m = metal();
    // One element, and over 1 MiB (more than one readback piece).
    for n in [1usize, (1 << 20) / 4 + 3] {
        let f32s = edge_f32(n);
        let halves = edge_halves(n);
        for dtype in [DType::F32, DType::Bf16, DType::F16] {
            let before = m.upload_counts();
            let reads = m.budget().device_readbacks().0;
            let src = Values {
                f32s: f32s.clone(),
                halves: halves.clone(),
                ..Values::default()
            };
            let (t, route) = ok("upload_from", upload_from(&m, &[n], dtype, src));
            assert_eq!(route, SourceRoute::Direct);
            assert_eq!(t.dtype(), dtype);
            assert_eq!(t.shape(), &[n]);
            assert!(t.device().is_some(), "the tensor is on the device");
            let since = m.upload_counts().since(&before);
            let bytes = (n * dtype.size()) as u64;
            assert_eq!(since.sourced, (1, bytes), "{dtype:?} x {n}");
            assert_eq!(since.copied(), (0, 0), "{dtype:?} x {n}: nothing copied");
            assert_eq!(since.adopted, (0, 0));
            assert_eq!(m.budget().device_readbacks().0, reads, "nothing read back");
            let want: Vec<u32> = match dtype {
                DType::F32 => f32s.iter().map(|x| x.to_bits()).collect(),
                _ => halves.iter().map(|&h| u32::from(h)).collect(),
            };
            assert_eq!(downloaded(&m, &t), want, "{dtype:?} x {n}");
        }
    }
}

/// The failing-first gate for the charge: the tensor's own bytes admit the
/// source route, and refuse the staging route, which holds a host scratch
/// and the device copy at once.
#[test]
fn a_budget_of_the_tensors_bytes_admits_the_source_and_refuses_staging() {
    let n = 1 << 16;
    let bytes = (n * 4) as u64;
    let src = Values {
        f32s: (0..n).map(|i| i as f32).collect(),
        ..Values::default()
    };
    let staged = MetalBackend::new(Budget::new(bytes)).expect("Metal");
    match upload_by_staging(&staged, &[n], DType::F32, Box::new(src.clone())) {
        Err(OjasError::CapacityExceeded { .. }) => {}
        other => panic!("staging held two copies under a one-copy cap: {other:?}"),
    }
    assert_eq!(staged.budget().live_bytes().unwrap(), 0);

    let direct = MetalBackend::new(Budget::new(bytes)).expect("Metal");
    let (t, route) = ok("upload_from", upload_from(&direct, &[n], DType::F32, src));
    assert_eq!(route, SourceRoute::Direct);
    assert_eq!(direct.budget().live_bytes().unwrap(), bytes, "charged once");
    drop(t);
    ok("sync", direct.sync());
    assert_eq!(direct.budget().live_bytes().unwrap(), 0);
}

/// The backend still uploads and computes after a refused source upload.
fn still_works(m: &MetalBackend) {
    let x = up(m, &host(&[1.0, -2.0, 3.0], &[3]));
    let y = ok("scale", m.scale_forward(&x, 2.0));
    assert_eq!(down(&ok("download", m.download(&y))), vec![2.0, -4.0, 6.0]);
}

#[test]
fn a_short_or_long_write_keeps_nothing() {
    let m = metal();
    for (short, extra, says) in [(1, 0, "wrote 7 of 8"), (0, 1, "offered more")] {
        let live = m.budget().live_bytes().unwrap();
        let before = m.upload_counts();
        let src = Values {
            f32s: vec![1.5],
            halves: vec![0x3fc0],
            short,
            extra,
        };
        for dtype in [DType::F32, DType::Bf16] {
            match upload_from(&m, &[8], dtype, src.clone()) {
                Err(OjasError::Shape { op, detail }) => {
                    assert_eq!(op, "upload_from");
                    assert!(detail.contains(says), "{detail}");
                }
                other => panic!("{says}: {other:?}"),
            }
        }
        assert_eq!(
            m.budget().live_bytes().unwrap(),
            live,
            "{says}: charge kept"
        );
        assert_eq!(
            m.upload_counts().since(&before).sourced,
            (0, 0),
            "{says}: an unfilled buffer was counted"
        );
    }
    still_works(&m);
}

/// Fails after writing one value.
struct FailsAfterOne;
impl HostSource for FailsAfterOne {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        if let HostSink::F32(s) = sink {
            s.extend([9.0f32]);
        }
        Err(OjasError::Unsupported {
            op: "source under test",
            detail: "the checkpoint went away".to_string(),
        })
    }
}

struct Panics;
impl HostSource for Panics {
    fn write(&mut self, _: &mut HostSink<'_>) -> Result<(), OjasError> {
        panic!("source panicked on purpose")
    }
}

/// Fills its sink correctly, then panics when dropped.
struct PanicsOnDrop;
impl HostSource for PanicsOnDrop {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        match sink {
            HostSink::F32(s) => s.extend(std::iter::repeat_n(2.5f32, s.capacity())),
            HostSink::Bf16(s) | HostSink::F16(s) => {
                s.extend(std::iter::repeat_n(0x4020u16, s.capacity()))
            }
        }
        Ok(())
    }
}
impl Drop for PanicsOnDrop {
    fn drop(&mut self) {
        panic!("source drop panicked on purpose")
    }
}

/// A source whose `Drop` panics after a full write: the panic resumes on the
/// caller, and nothing is adopted, counted or charged. A device that adopted
/// and counted the buffer first would lose its id with the reply, and the
/// buffer would stay on the device for the backend's life.
#[test]
fn a_source_that_panics_on_drop_after_filling_leaves_no_buffer_behind() {
    let m = metal();
    let live = m.budget().live_bytes().unwrap();
    for _ in 0..3 {
        let before = m.upload_counts();
        let caught = catch_unwind(AssertUnwindSafe(|| {
            upload_from(&m, &[1 << 16], DType::F32, PanicsOnDrop)
        }));
        let payload = caught.expect_err("the drop's panic resumes on the caller");
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("source drop panicked on purpose")
        );
        assert_eq!(
            m.upload_counts().since(&before).sourced,
            (0, 0),
            "a buffer whose source panicked on drop was adopted"
        );
        assert_eq!(m.budget().live_bytes().unwrap(), live);
    }
    still_works(&m);
}

/// On a poisoned backend the device thread refuses the command and drops it
/// unrun. The source's `Drop` is the caller's code: its panic there is
/// discarded, and the device thread lives on to answer the next call.
/// Dropped outside any `catch_unwind`, the command's panic would end the
/// device thread, and every later call would find the channel gone.
#[test]
fn a_source_that_panics_on_drop_cannot_end_a_poisoned_backends_device_thread() {
    let m = metal();
    assert!(
        m.with_runtime(|_| panic!("poisoned on purpose by the test"))
            .is_err(),
        "a panicking closure is refused"
    );
    assert!(matches!(m.sync(), Err(OjasError::Poisoned)));
    let live = m.budget().live_bytes().unwrap();
    match upload_from(&m, &[4], DType::F32, PanicsOnDrop) {
        Err(OjasError::Poisoned) => {}
        other => panic!("expected the poisoned refusal, got {other:?}"),
    }
    assert_eq!(
        m.budget().live_bytes().unwrap(),
        live,
        "the charge came back"
    );
    ok("the device thread still answers", m.memory());
    assert!(matches!(m.sync(), Err(OjasError::Poisoned)));
}

/// Calls the backend from the device thread.
struct ReEnter(MetalBackend);
impl HostSource for ReEnter {
    fn write(&mut self, _: &mut HostSink<'_>) -> Result<(), OjasError> {
        self.0.sync()
    }
}

#[test]
fn the_sources_error_panic_and_reentry_keep_nothing_and_do_not_poison() {
    let m = metal();
    let live = m.budget().live_bytes().unwrap();
    match upload_from(&m, &[4], DType::F32, FailsAfterOne) {
        Err(OjasError::Unsupported { op, .. }) => assert_eq!(op, "source under test"),
        other => panic!("{other:?}"),
    }
    assert_eq!(m.budget().live_bytes().unwrap(), live);
    still_works(&m);

    let caught = catch_unwind(AssertUnwindSafe(|| {
        upload_from(&m, &[4], DType::F32, Panics)
    }));
    let payload = caught.expect_err("the panic resumes on the caller");
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("source panicked on purpose")
    );
    assert_eq!(m.budget().live_bytes().unwrap(), live);
    still_works(&m);

    assert!(
        upload_from(&m, &[4], DType::F32, ReEnter(m.clone())).is_err(),
        "a source that calls the backend from the device thread is refused"
    );
    assert_eq!(m.budget().live_bytes().unwrap(), live);
    still_works(&m);
}

#[test]
fn behind_recorded_work_it_waits_once_and_the_work_is_unharmed() {
    let m = metal();
    let x = up(&m, &host(&[1.0, 2.0, 3.0, 4.0], &[4]));
    ok("sync", m.sync());
    let y = ok("scale records", m.scale_forward(&x, 3.0));
    let waits = m.wait_counts();
    let src = Values {
        f32s: vec![0.5, 1.5],
        ..Values::default()
    };
    let (t, _) = ok("upload_from", upload_from(&m, &[6], DType::F32, src));
    let since = m.wait_counts().since(&waits);
    assert_eq!(since.upload, 1, "one upload wait for the recorded scale");
    assert_eq!(since.total(), 1, "{since:?}");
    assert_eq!(
        down(&ok("download", m.download(&t))),
        vec![0.5, 1.5, 0.5, 1.5, 0.5, 1.5]
    );
    assert_eq!(
        down(&ok("download", m.download(&y))),
        vec![3.0, 6.0, 9.0, 12.0]
    );
}
