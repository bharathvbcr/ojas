//! `MetalBackend::lend_host` through `ojas_core::lend`: device results lent
//! to host code in place on the device thread, with nothing copied
//! (the lend-host design plan (kept outside this repository), P2).
//!
//! - One lend of N resident tensors is one command: one `Wait::Lend` at most,
//!   no read or sync wait, no readback, and N windows counted in
//!   `Budget::host_lends`. Before `lend_host`, reading N tensors was N
//!   downloads: N reads and N syncs, and N copies charged and counted.
//! - What the fold sees is bit for bit what `download` returns, NaN payloads,
//!   infinities, -0.0, subnormals and the largest finite included, at a
//!   one-element, a multi-piece (over 1 MiB) and an offset window, for f32,
//!   u32 and bf16.
//! - A pending fault is reported before the fold sees a byte, once; a fold's
//!   error comes back unchanged; a fold that calls the backend is refused; a
//!   fold's panic resumes on the caller and does not poison the backend.
//! - A call with any tensor the device cannot map in place (a host tensor,
//!   another device's buffer) is downloaded whole: route `Copied`, counted as
//!   readbacks. A strided view is refused.

#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use std::panic::{catch_unwind, AssertUnwindSafe};

use common::*;
use ojas_core::{
    lend, BackendCore, BackendFloat, Budget, DType, HostFold, HostSlice, LendRoute, OjasError,
    Tensor,
};
use ojas_metal::MetalBackend;

/// Every window's raw bits, as lent.
#[derive(Debug, Default)]
struct Bits {
    got: Vec<(DType, Vec<u32>)>,
}

impl HostFold for Bits {
    fn fold(&mut self, index: usize, w: HostSlice<'_>) -> Result<(), OjasError> {
        assert_eq!(index, self.got.len(), "windows out of order");
        let bits = match w {
            HostSlice::F32(v) => v.iter().map(|x| x.to_bits()).collect(),
            HostSlice::U32(v) => v.to_vec(),
            HostSlice::Bf16(v) | HostSlice::F16(v) => v.iter().map(|&h| u32::from(h)).collect(),
        };
        self.got.push((w.dtype(), bits));
        Ok(())
    }
}

/// The bits `download` returns for `t`.
fn downloaded(m: &MetalBackend, t: &Tensor) -> (DType, Vec<u32>) {
    let h = ok("download", m.download(t));
    let bits = match t.dtype() {
        DType::F32 => ok("f32", h.to_f32_vec())
            .into_iter()
            .map(f32::to_bits)
            .collect(),
        DType::U32 => ok("u32", h.to_u32_vec()),
        _ => {
            let lease = ok("host_view", h.host_view_window());
            lease
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u32::from(u16::from_ne_bytes(*c)))
                .collect()
        }
    };
    (t.dtype(), bits)
}

/// f32 values a gradient check must keep exact: NaN payloads of both signs,
/// infinities, signed zero, the smallest subnormal, the largest finite, and
/// the gradient limit's neighbourhood (1e30 and the next f32 above it).
fn adversarial(n: usize) -> Vec<f32> {
    let special = [
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_1234),
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        f32::from_bits(1),
        f32::MAX,
        1e30,
        f32::from_bits(1e30f32.to_bits() + 1),
        1.5,
    ];
    (0..n).map(|i| special[i % special.len()]).collect()
}

fn bf16_up(m: &MetalBackend, bits: &[u16]) -> Tensor {
    let t = ok(
        "bf16 host",
        Tensor::from_bf16_bits(bits, &[bits.len()], &Budget::new(GIB)),
    );
    up(m, &t)
}

#[test]
fn one_lend_of_resident_tensors_is_one_command_with_no_readback() {
    let m = metal();
    let x = up(&m, &rand(&[1000], 1, 1.0));
    let ids = up(&m, &host_u32(&[3, 1, 4, 1, 5], &[5]));
    let half = bf16_up(&m, &[0x7fc1, 0xff80, 0x8000, 0x0001, 0x7f7f]);
    // Recorded work, so the lend has something to wait for.
    let y = ok("silu", m.silu_forward(&x));
    let want: Vec<(DType, Vec<u32>)> = [&y, &ids, &half]
        .iter()
        .map(|t| downloaded(&m, t))
        .collect();
    let y = ok("silu again", m.silu_forward(&x));
    let waits = m.wait_counts();
    let readbacks = m.budget().device_readbacks();
    let lends = m.budget().host_lends();
    let (bits, route) = ok("lend", lend(&m, &[&y, &ids, &half], Bits::default()));
    let waited = m.wait_counts().since(&waits);
    assert_eq!(route, LendRoute::InPlace);
    assert_eq!(
        bits.got, want,
        "the lent bits are not what download returns"
    );
    assert_eq!(waited.lend, 1, "{waited:?}");
    assert_eq!((waited.read, waited.sync), (0, 0), "{waited:?}");
    assert_eq!(m.budget().device_readbacks(), readbacks, "a lend read back");
    let after = m.budget().host_lends();
    assert_eq!(
        (after.0 - lends.0, after.1 - lends.1),
        (3, 1000 * 4 + 5 * 4 + 5 * 2)
    );
}

#[test]
fn lent_bits_equal_download_at_every_window_shape() {
    let m = metal();
    // One element, several 1 MiB read pieces, and an offset window.
    let one = up(&m, &host(&[f32::from_bits(0x7fc0_0001)], &[1]));
    let big_values = adversarial((3 << 20) / 4 + 7);
    let big = up(&m, &host(&big_values, &[big_values.len()]));
    let small = host(&adversarial(37), &[37]);
    let offset = offset_view(&m, &small, 3, 9);
    // bf16 and u32 at a byte offset that is not a multiple of 4 (bf16) or of
    // 16, and a one-element bf16 window: the 2-byte arm indexes the mapping
    // by element, with no 4-byte base.
    let halves: Vec<u16> = (0..41u16)
        .map(|i| [0x7fc1, 0xff80, 0x8000, 0x0001, 0x7f7f, 0x3f81][usize::from(i) % 6])
        .collect();
    let half_all = bf16_up(&m, &halves);
    let half_odd = ok("narrow bf16", half_all.narrow(3 * 2, &[17], &[1]));
    let half_one = ok("narrow bf16", half_all.narrow(5 * 2, &[1], &[1]));
    let ids_all = up(&m, &host_u32(&(0..29).collect::<Vec<u32>>(), &[29]));
    let ids_off = ok("narrow u32", ids_all.narrow(5 * 4, &[11], &[1]));
    for t in [&one, &big, &offset, &half_odd, &half_one, &ids_off] {
        let want = downloaded(&m, t);
        let (bits, route) = ok("lend", lend(&m, &[t], Bits::default()));
        assert_eq!(route, LendRoute::InPlace);
        assert_eq!(
            bits.got,
            [want],
            "{:?} {:?} at byte {}",
            t.dtype(),
            t.shape(),
            t.byte_offset()
        );
    }
}

/// Counts its calls where the test can see them after a failed lend, which
/// does not hand the fold back.
#[derive(Debug)]
struct Calls(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl HostFold for Calls {
    fn fold(&mut self, _: usize, _: HostSlice<'_>) -> Result<(), OjasError> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn a_pending_fault_is_reported_before_the_fold_runs_and_only_once() {
    let m = metal();
    let x = up(&m, &host(&[1.0, f32::NAN, 2.0], &[3]));
    let y = ok("silu records", m.silu_forward(&x));
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    match lend(&m, &[&y], Calls(std::sync::Arc::clone(&calls))) {
        Err(OjasError::NonFinite { op }) => assert_eq!(op, "silu_forward"),
        other => panic!("expected the pending fault, got {other:?}"),
    }
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the fold saw a window before the fault was reported"
    );
    // Reported once: the same lend now runs, and lends the faulted bits as
    // written, as a raw read would.
    let (bits, _) = ok("lend after the report", lend(&m, &[&y], Bits::default()));
    let lent = f32::from_bits(bits.got[0].1[1]);
    assert!(lent.is_nan(), "{lent}");
    ok("sync", m.sync());
}

/// Fails at one index with an error of its own.
#[derive(Debug)]
struct FailAt(usize);

impl HostFold for FailAt {
    fn fold(&mut self, index: usize, _: HostSlice<'_>) -> Result<(), OjasError> {
        if index == self.0 {
            return Err(OjasError::OutOfRange {
                op: "fold under test",
                detail: format!("index {index}"),
            });
        }
        Ok(())
    }
}

#[test]
fn a_fold_error_comes_back_unchanged_and_the_device_stays_usable() {
    let m = metal();
    let a = up(&m, &rand(&[16], 2, 1.0));
    let b = up(&m, &rand(&[16], 3, 1.0));
    let lends = m.budget().host_lends();
    match lend(&m, &[&a, &b], FailAt(1)) {
        Err(OjasError::OutOfRange { op, detail }) => {
            assert_eq!((op, detail.as_str()), ("fold under test", "index 1"))
        }
        other => panic!("expected the fold's own error, got {other:?}"),
    }
    assert_eq!(m.budget().host_lends(), lends, "a failed lend was counted");
    let y = ok("an op after", m.silu_forward(&a));
    assert_eq!(downloaded(&m, &y).1.len(), 16);
}

/// Calls the backend from inside the fold.
struct ReEnter(MetalBackend);

impl HostFold for ReEnter {
    fn fold(&mut self, _: usize, _: HostSlice<'_>) -> Result<(), OjasError> {
        self.0.sync()
    }
}

#[test]
fn a_fold_that_calls_the_backend_is_refused_not_deadlocked() {
    let m = metal();
    let a = up(&m, &rand(&[8], 4, 1.0));
    let err = bounded("re-entrant lend", {
        let m = m.clone();
        move || {
            let fold = ReEnter(m.clone());
            lend(&m, &[&a], fold).map(drop)
        }
    })
    .expect_err("a fold that calls the backend must be refused");
    assert!(
        format!("{err:?}").contains("device thread"),
        "refusal names the device thread: {err:?}"
    );
    ok("sync after", m.sync());
}

#[derive(Debug)]
struct Panics;

impl HostFold for Panics {
    fn fold(&mut self, _: usize, _: HostSlice<'_>) -> Result<(), OjasError> {
        panic!("fold under test panicked");
    }
}

#[test]
fn a_fold_panic_resumes_on_the_caller_and_does_not_poison() {
    let m = metal();
    let a = up(&m, &rand(&[8], 5, 1.0));
    let caught = catch_unwind(AssertUnwindSafe(|| lend(&m, &[&a], Panics)));
    let payload = caught.expect_err("the fold's panic reaches the caller");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"fold under test panicked")
    );
    ok("sync after a fold panic", m.sync());
    let (bits, route) = ok("lend after", lend(&m, &[&a], Bits::default()));
    assert_eq!((bits.got.len(), route), (1, LendRoute::InPlace));
}

#[test]
fn a_call_the_device_cannot_map_is_downloaded_whole_and_a_strided_view_refused() {
    let m = metal();
    let other = metal();
    let dev = up(&m, &rand(&[8], 6, 1.0));
    let on_host = rand(&[4], 7, 1.0);
    let foreign = up(&other, &rand(&[4], 8, 1.0));
    // Each tensor read is counted once: a device tensor downloaded is a
    // readback, a host tensor (handed back as it is) a lend.
    for (what, extra, want_readbacks, want_lends) in [
        ("host", &on_host, 1, (1, 16)),
        ("another device", &foreign, 2, (0, 0)),
    ] {
        let (r0, l0) = (m.budget().device_readbacks(), m.budget().host_lends());
        let (bits, route) = ok(what, lend(&m, &[&dev, extra], Bits::default()));
        let (r1, l1) = (m.budget().device_readbacks(), m.budget().host_lends());
        assert_eq!(route, LendRoute::Copied, "{what}");
        assert_eq!(r1.0 - r0.0, want_readbacks, "{what}: readbacks");
        assert_eq!((l1.0 - l0.0, l1.1 - l0.1), want_lends, "{what}: lends");
        assert_eq!(bits.got.len(), 2, "{what}");
        assert_eq!(bits.got[0], downloaded(&m, &dev), "{what}");
    }
    // A fault pending when the copy route runs is reported by its download.
    let faulty = up(&m, &host(&[1.0, f32::NAN], &[2]));
    let _y = ok("silu records", m.silu_forward(&faulty));
    match lend(&m, &[&dev, &on_host], Bits::default()) {
        Err(OjasError::NonFinite { op }) => assert_eq!(op, "silu_forward"),
        other => panic!("expected the pending fault through the copy route, got {other:?}"),
    }
    let square = up(&m, &rand(&[4, 4], 9, 1.0));
    let column = ok("narrow", square.narrow(0, &[4], &[4]));
    match lend(&m, &[&column], Bits::default()) {
        Err(OjasError::Shape {
            op: "lend_host",
            detail,
        }) => {
            assert!(detail.contains("strided"), "{detail}")
        }
        other => panic!("expected a strided-view refusal, got {other:?}"),
    }
}
