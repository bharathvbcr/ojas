#![allow(dead_code)]

use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use ojas_core::{BackendCore, BackendModule, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_metal::MetalBackend;
use ojas_test_support::close::{assert_ce_gradient_close, assert_close};

pub const GIB: u64 = 1 << 30;

/// How long a call that may hang gets before the test fails. A healthy call
/// takes milliseconds; the old deadlock never returned.
pub const BOUND: Duration = Duration::from_secs(30);

/// Run `f` on a helper thread and fail the test if it has not returned in
/// [`BOUND`], so a deadlock is a failure and not a stuck run. A hung helper
/// is left behind; the process exit reaps it.
pub fn bounded<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    bounded_within(what, BOUND, f)
}

/// [`bounded`] with the bound the caller picks.
pub fn bounded_within<T: Send + 'static>(
    what: &str,
    bound: Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(bound) {
        Ok(v) => v,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: no result in {bound:?}; it hung"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{what}: the helper thread panicked"),
    }
}

pub const CAP: u64 = 16 << 20;

pub fn metal() -> MetalBackend {
    match MetalBackend::new(Budget::new(8 * GIB)) {
        Ok(m) => m,
        Err(e) => panic!("Metal device unavailable: {e:?}"),
    }
}

/// A Metal backend with `budget`, or `None` (one counted `OJAS-SKIP:` line) when there
/// is no device and `OJAS_ALLOW_NO_GPU=1`. The rule lives in `ojas_test_support::skip`.
pub fn metal_or_skip(budget: Budget) -> Option<MetalBackend> {
    ojas_test_support::skip::open_or_skip(
        ojas_test_support::skip::Gpu::Metal,
        "Metal device",
        MetalBackend::new(budget),
    )
}

/// The CPU reference under its reference contract. `CpuBackend::new`
/// defaults to `Numerics::Fast`; parity is judged against `Exact`.
pub fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(8 * GIB)).with_numerics(Numerics::Exact)
}

/// Deterministic values in `[-scale, scale)`.
pub fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            (2.0 * u - 1.0) * scale
        })
        .collect()
}

pub fn ids(n: usize, seed: u64, limit: u32) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x2545_F491_4F6C_DD1D).wrapping_add(7);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % u64::from(limit)) as u32
        })
        .collect()
}

pub fn host(data: &[f32], shape: &[usize]) -> Tensor {
    match Tensor::from_f32(data, shape, &Budget::new(8 * GIB)) {
        Ok(t) => t,
        Err(e) => panic!("host tensor: {e:?}"),
    }
}

pub fn host_u32(data: &[u32], shape: &[usize]) -> Tensor {
    match Tensor::from_u32(data, shape, &Budget::new(8 * GIB)) {
        Ok(t) => t,
        Err(e) => panic!("host tensor: {e:?}"),
    }
}

pub fn rand(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    host(&values(shape.iter().product(), seed, scale), shape)
}

pub fn up(m: &MetalBackend, t: &Tensor) -> Tensor {
    match m.upload(t) {
        Ok(d) => d,
        Err(e) => panic!("upload: {e:?}"),
    }
}

pub fn down(t: &Tensor) -> Vec<f32> {
    let h = match t.to_host(&Budget::new(8 * GIB)) {
        Ok(h) => h,
        Err(e) => panic!("download: {e:?}"),
    };
    match h.to_f32_vec() {
        Ok(v) => v,
        Err(e) => panic!("decode: {e:?}"),
    }
}

pub fn ok<T>(what: &str, r: Result<T, OjasError>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{what}: {e:?}"),
    }
}

/// Elementwise `|a - b| <= atol + rtol * |b|`, with the worst index in the
/// failure message. A non-finite value on either side, an empty input or a
/// length mismatch is refused.
pub fn close(what: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    ojas_test_support::close::assert_close(what, got, want, f64::from(atol), f64::from(rtol));
}

/// Run the same op on CPU (host tensors) and Metal (uploaded copies) and
/// compare every f32 output.
pub fn same_tensor(what: &str, got: &Tensor, want: &Tensor, atol: f32, rtol: f32) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    assert_eq!(
        got.device(),
        Some(ojas_core::BackendId::Metal),
        "{what}: residency"
    );
    let (got, want) = (down(got), ok(what, want.to_f32_vec()));
    // The worst gap, for a report run with `--nocapture`.
    let worst = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max);
    eprintln!("MAXERR {what}: {worst:e}");
    close(what, &got, &want, atol, rtol);
}

/// The bit patterns of `v`, for exact comparisons.
pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// [`same_tensor`] with no tolerance: every output bit equals the
/// reference's (a `-0.0` is not a `0.0`, a NaN payload must match). For the
/// ops whose kernels form each value with the CPU's operations in the CPU's
/// order.
pub fn same_bits(what: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    assert_eq!(
        got.device(),
        Some(ojas_core::BackendId::Metal),
        "{what}: residency"
    );
    let (got, want) = (down(got), ok(what, want.to_f32_vec()));
    assert_eq!(bits(&got), bits(&want), "{what}: not bit-identical");
    eprintln!("MAXERR {what}: 0e0 (bitwise)");
}

/// A device-detected fault under the deferred-fault contract
/// (`docs/metal-deferred-faults.md` §6): the op returns `Ok`, the next
/// `sync` reports `NonFinite` naming `op`, and the sync after that is `Ok`.
/// Returns the op's value so callers can check in-place state afterwards.
pub fn deferred<T: std::fmt::Debug>(
    m: &MetalBackend,
    what: &str,
    r: Result<T, OjasError>,
    op: &str,
) -> T {
    let v = match r {
        Ok(v) => v,
        Err(e) => panic!("{what}: the op must record, not refuse: {e:?}"),
    };
    match m.sync() {
        Err(OjasError::NonFinite { op: got }) => {
            assert_eq!(got, op, "{what}: sync named another op")
        }
        other => panic!("{what}: sync must report NonFinite {{ {op} }}: {other:?}"),
    }
    let again = m.sync();
    assert!(again.is_ok(), "{what}: a fault is reported once: {again:?}");
    v
}

/// `t`'s values inside a larger device buffer, starting `lead` elements in:
/// a contiguous view whose byte offset is neither zero nor 16-aligned.
pub fn offset_view(m: &MetalBackend, t: &Tensor, lead: usize, seed: u64) -> Tensor {
    let mut padded = values(lead, seed, 1.0);
    padded.extend_from_slice(&ok("host", t.to_f32_vec()));
    padded.extend(values(5, seed + 1, 1.0));
    let big = up(m, &host(&padded, &[padded.len()]));
    let v = ok("narrow", big.narrow(lead * 4, t.shape(), t.strides()));
    assert!(!v.byte_offset().is_multiple_of(16), "offset not exercised");
    v
}

/// Loss and gradient on the CPU Exact reference.
pub fn cpu_ce(
    logits: &[f32],
    vocab: usize,
    targets: &[u32],
    ignore: Option<u32>,
) -> (f32, Vec<f32>) {
    let c = cpu();
    let rows = targets.len();
    let lt = host(logits, &[rows, vocab]);
    let tt = host_u32(targets, &[rows]);
    let loss = ok(
        "cpu forward",
        c.cross_entropy_mean_forward(&lt, &tt, ignore),
    )
    .to_f32_vec()
    .unwrap()[0];
    let grad = ok(
        "cpu backward",
        c.cross_entropy_mean_backward(&lt, &tt, ignore),
    )
    .to_f32_vec()
    .unwrap();
    (loss, grad)
}

/// The device's cross-entropy loss and gradient against CPU Exact on the same logits, in the
/// same run. This is the device-independent fact the recorded digests do not give on another
/// adapter. The loss bound is that of `cross_entropy.rs::matches_cpu_at_the_bench_vocabulary`
/// (atol 1e-5 rtol 1e-5), fixed before it was measured on the ordinary batches; the gradient
/// bound is derived (`ojas_test_support::close::ce_gradient_atol`). Both refuse NaN and infinity.
pub fn assert_ce_matches_cpu(
    what: &str,
    (loss, grad): (f32, &[f32]),
    (logits, vocab, targets, ignore): (&[f32], usize, &[u32], Option<u32>),
) {
    let (cpu_loss, cpu_grad) = cpu_ce(logits, vocab, targets, ignore);
    assert_close(
        &format!("{what}: loss vs CPU Exact"),
        &[loss],
        &[cpu_loss],
        1e-5,
        1e-5,
    );
    let kept_rows = targets.iter().filter(|&&t| ignore != Some(t)).count();
    assert_ce_gradient_close(
        &format!("{what}: gradient vs CPU Exact"),
        grad,
        &cpu_grad,
        vocab,
        kept_rows,
    );
}
