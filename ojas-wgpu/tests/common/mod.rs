//! Shared by the wgpu integration tests.
#![allow(dead_code)]

use std::sync::OnceLock;

use ojas_core::{Backend, BackendCore, BackendId, Budget, DType, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_wgpu::{WgpuBackend, WgpuContext};

/// Relative to the largest reference magnitude in the tensor.
pub const TOL: f64 = 1.0e-4;

pub fn gpu() -> &'static WgpuBackend {
    static GPU: OnceLock<WgpuBackend> = OnceLock::new();
    GPU.get_or_init(|| {
        WgpuBackend::open(Budget::new(8 << 30)).expect("wgpu adapter; a missing GPU fails the test")
    })
}

/// A backend of its own, for tests that inject faults: the fault word is
/// shared by every caller of one backend.
pub fn fresh() -> WgpuBackend {
    WgpuBackend::open(Budget::new(1 << 30)).expect("wgpu adapter")
}

/// A backend on the shared device with a budget of its own. Readbacks are
/// counted per budget tree (`Budget::device_readbacks`), so a "no readback"
/// assertion on this backend cannot see another test's downloads, and a
/// download made through it on any thread is still counted.
pub fn own() -> WgpuBackend {
    WgpuBackend::with_context(gpu().context().clone(), Budget::new(8 << 30))
}

/// `(calls, bytes)` of device-to-host copies charged to `g`'s budget.
pub fn readbacks(g: &WgpuBackend) -> (u64, u64) {
    g.budget().device_readbacks()
}

/// Parity reference. CpuBackend defaults to `Numerics::Fast`; the references
/// here are the exact path.
pub fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(8 << 30)).with_numerics(Numerics::Exact)
}

pub fn host_budget() -> &'static Budget {
    static B: OnceLock<Budget> = OnceLock::new();
    B.get_or_init(|| Budget::new(8 << 30))
}

pub fn data(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

pub fn host(seed: u64, shape: &[usize]) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_f32(&data(seed, n), shape, host_budget()).unwrap()
}

pub fn host_u32(values: &[u32], shape: &[usize]) -> Tensor {
    Tensor::from_u32(values, shape, host_budget()).unwrap()
}

pub fn up(t: &Tensor) -> Tensor {
    let d = gpu().upload(t).unwrap();
    assert_eq!(d.device(), Some(BackendId::Wgpu));
    d
}

pub fn down(t: &Tensor) -> Vec<f32> {
    assert_eq!(
        t.device(),
        Some(BackendId::Wgpu),
        "op returned a host tensor"
    );
    gpu().download(t).unwrap().to_f32_vec().unwrap()
}

pub fn close(name: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{name}: shape");
    let got = down(got);
    let want = want.to_f32_vec().unwrap();
    close_vec(name, &got, &want);
}

pub fn close_vec(name: &str, got: &[f32], want: &[f32]) {
    ojas_test_support::close::assert_normwise(name, got, want, TOL);
}

/// [`close`] for an output that is zero BY CONSTRUCTION (the caller names why
/// at the call site). See [`close_vec_zero_reference`].
pub fn close_zero_reference(name: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{name}: shape");
    close_vec_zero_reference(name, &down(got), &want.to_f32_vec().unwrap());
}

/// [`close_vec`] for a reference that is zero by construction, where a
/// relative error has no scale. NaN, infinity, a length mismatch and empty
/// input are still refused; the check is the absolute error against `TOL`,
/// which is the acceptance these degenerate cases had before the comparator
/// refused an all-zero reference. Never use it where the reference is merely
/// small.
pub fn close_vec_zero_reference(name: &str, got: &[f32], want: &[f32]) {
    let c = match ojas_test_support::close::compare_zero_reference(got, want) {
        Ok(c) => c,
        Err(refusal) => panic!("{name}: {refusal}"),
    };
    assert!(
        c.ref_peak == 0.0,
        "{name}: declared zero by construction, but the reference peaks at {:e}; the branch is on the wrong shape",
        c.ref_peak
    );
    assert!(
        c.max_abs_err <= TOL,
        "{name}: zero-by-construction output off by {:e} at {} (got {} want {}) > {TOL:e}",
        c.max_abs_err,
        c.worst_index,
        got[c.worst_index],
        want[c.worst_index]
    );
}

/// Ulps of f32 rounding allowed per cancelling term in [`close_vec_rms_width_one_dx`].
/// The observed GPU-vs-CPU gap at width 1 was about 1 ulp of the term
/// (5.4e-8 against a term of about 0.45); 4 keeps a 4x margin and no more.
pub const RMS_WIDTH_ONE_ULPS: f64 = 4.0;

/// [`close_vec`] for RMSNorm's input gradient at width 1, checked per element.
///
/// At width 1 `xhat = x / sqrt(x^2 + eps)`, so the true gradient is
/// `dx = g * w * rstd * eps / (x^2 + eps)`: small, but not zero. Both backends
/// compute `(g * w - xhat * mean) * rstd`, which cancels two terms of size
/// `|g * w| * rstd` (the CPU's formula, `ojas-cpu/src/norm.rs`), so their
/// disagreement is f32 rounding of that cancellation, not of `dx`. The bound is
/// `|got - want| <= max(TOL * |want|, RMS_WIDTH_ONE_ULPS * f32::EPSILON * |g * w| * rstd)`
/// at each row, with `rstd = 1 / sqrt(x^2 + eps)` in f64. It catches a wrong
/// `dx` and an all-zero `dx` wherever `|want|` exceeds that rounding term.
/// NaN or infinity anywhere (outputs, `x`, `w`, `gy`), or a length mismatch, is
/// refused, and the comparison fails on anything that is not `<=`.
pub fn close_vec_rms_width_one_dx(
    name: &str,
    got: &[f32],
    want: &[f32],
    (x, w, gy): (&[f32], &[f32], &[f32]),
    eps: f32,
) {
    if let Err(refusal) = ojas_test_support::close::compare_zero_reference(got, want) {
        panic!("{name}: {refusal}");
    }
    assert_eq!(
        (w.len(), x.len(), gy.len()),
        (1, got.len(), got.len()),
        "{name}: width-1 operands"
    );
    assert!(
        x.iter().chain(w).chain(gy).all(|v| v.is_finite()),
        "{name}: a non-finite operand"
    );
    let eps = f64::from(eps);
    for (i, ((&got, &want), (&x, &g))) in got.iter().zip(want).zip(x.iter().zip(gy)).enumerate() {
        let (got, want, x) = (f64::from(got), f64::from(want), f64::from(x));
        let term = (f64::from(g) * f64::from(w[0])).abs() / (x * x + eps).sqrt();
        // Both operands are finite here (the refusals above), so f64::max
        // cannot drop a NaN.
        let bound = (TOL * want.abs()).max(RMS_WIDTH_ONE_ULPS * f64::from(f32::EPSILON) * term);
        let err = (got - want).abs();
        assert!(
            err.partial_cmp(&bound)
                .is_some_and(std::cmp::Ordering::is_le),
            "{name}: row {i} error {err:e} (got {got} want {want}) > bound {bound:e} \
             (max of {TOL:e} * |want| and {RMS_WIDTH_ONE_ULPS} ulp of the cancelling term {term:e})"
        );
    }
}

/// [`close_vec_rms_width_one_dx`] on tensors; `got` is on the device.
pub fn close_rms_width_one_dx(
    name: &str,
    got: &Tensor,
    want: &Tensor,
    (x, w, gy): (&Tensor, &Tensor, &Tensor),
    eps: f32,
) {
    assert_eq!(got.shape(), want.shape(), "{name}: shape");
    close_vec_rms_width_one_dx(
        name,
        &down(got),
        &want.to_f32_vec().unwrap(),
        (
            &x.to_f32_vec().unwrap(),
            &w.to_f32_vec().unwrap(),
            &gy.to_f32_vec().unwrap(),
        ),
        eps,
    );
}

/// A backend whose device reports `max` workgroups per dimension, so a few
/// groups fold into a 2-D grid with spare workgroups (`fold_grid`).
pub fn capped(max: u32) -> WgpuBackend {
    let cap = wgpu::Limits {
        max_compute_workgroups_per_dimension: max,
        ..wgpu::Limits::default()
    };
    let ctx = WgpuContext::open_capped(&cap).expect("wgpu adapter");
    assert_eq!(ctx.limits().max_compute_workgroups_per_dimension, max);
    WgpuBackend::with_context(ctx, Budget::new(8 << 30))
}

/// Elements of poison after every padded input.
pub const PAD: usize = 4096;
/// What the padding of an `f32` input holds: a NaN, which any spare lane that
/// reads it carries into its result and into the op's fault word.
pub const POISON: f32 = f32::NAN;

/// `t` on the device as the leading view of a larger buffer whose tail is
/// poison (`POISON`, or id 0 for a `u32` tensor). A kernel binds the whole
/// buffer, so a spare lane that skips its tail guard reads the poison. With
/// exactly sized inputs a spare lane reads the owner's own (clamped) value,
/// and its write past the end of an output lands in allocation slack, so an
/// unguarded kernel would be indistinguishable from a guarded one.
pub fn padded(g: &impl Backend, t: &Tensor) -> Tensor {
    let n = t.num_elements().unwrap();
    let wide = match t.dtype() {
        DType::U32 => {
            let mut v = t.to_u32_vec().unwrap();
            v.resize(n + PAD, 0);
            Tensor::from_u32(&v, &[n + PAD], host_budget())
        }
        _ => {
            let mut v = t.to_f32_vec().unwrap();
            v.resize(n + PAD, POISON);
            Tensor::from_f32(&v, &[n + PAD], host_budget())
        }
    }
    .unwrap();
    let parent = g.upload(&wide).unwrap();
    let shape = t.shape().to_vec();
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    parent.view(&shape, &strides, 0).unwrap()
}
