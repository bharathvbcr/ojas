//! wgpu compiles WGSL on Metal with fast math (wgpu-hal sets no math mode),
//! so a division may go through a reciprocal that flushes to zero once the
//! divisor passes 2^126, and products and quotients may be reordered. These
//! cases pin the ops that broke that way against `CpuBackend` at the extremes
//! of the `f32` range, and pin that a result the CPU refuses as non-finite
//! still faults on the GPU.
//!
//! Comparisons are per element. The GPU divides mantissas with its own
//! (fast) `/`, which is not always correctly rounded (7 / 3 comes back one
//! ulp high), so a finite quotient may differ from the CPU's by
//! [`QUOT_ULPS`] ulps. A CPU result below the normal range must come back as
//! the zero of its sign: wgpu declares `SubnormalMode::FlushToZero`.

mod common;

use common::fresh;
use ojas_core::{BackendCore, BackendFloat, Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_wgpu::WgpuBackend;

/// Ulps a GPU quotient may differ from the correctly rounded CPU quotient.
const QUOT_ULPS: u32 = 2;

fn budget() -> Budget {
    Budget::new(1 << 24)
}

fn t(values: &[f32]) -> Tensor {
    Tensor::from_f32(values, &[values.len()], &budget()).unwrap()
}

/// `want` with a subnormal flushed to the zero of its sign.
fn ftz(want: f32) -> f32 {
    if want.is_subnormal() {
        f32::from_bits(want.to_bits() & 0x8000_0000)
    } else {
        want
    }
}

/// Distance in ulps between two finite `f32` of the same sign.
fn ulps(a: f32, b: f32) -> u32 {
    a.to_bits().abs_diff(b.to_bits())
}

fn run_ok(g: &WgpuBackend, out: Result<Tensor, OjasError>) -> Result<Vec<f32>, OjasError> {
    let out = out?;
    let v = g.download(&out)?.to_f32_vec()?;
    g.sync()?;
    Ok(v)
}

/// The CPU's quotients for `num / den` must be finite here; the GPU's must
/// agree elementwise to [`QUOT_ULPS`], with zeros (including the flushed
/// subnormals) equal in sign and bits.
fn check_div(name: &str, num: &[f32], den: &[f32]) {
    let cpu = CpuBackend::new(budget());
    let want = cpu
        .div_forward(&t(num), &t(den))
        .and_then(|x| x.to_f32_vec())
        .unwrap_or_else(|e| panic!("{name}: the CPU must accept these: {e:?}"));
    let g = fresh();
    let got = run_ok(
        &g,
        g.div_forward(&g.upload(&t(num)).unwrap(), &g.upload(&t(den)).unwrap()),
    )
    .unwrap_or_else(|e| panic!("{name}: wgpu faulted where the CPU did not: {e:?}"));
    for (i, (&gv, &cv)) in got.iter().zip(&want).enumerate() {
        let cv = ftz(cv);
        let ok = if cv == 0.0 {
            gv.to_bits() == cv.to_bits()
        } else {
            gv.is_finite() && gv.signum() == cv.signum() && ulps(gv, cv) <= QUOT_ULPS
        };
        assert!(
            ok,
            "{name}[{i}]: {} / {} gave {gv:e} ({:#010x}), CPU {cv:e} ({:#010x})",
            num[i],
            den[i],
            gv.to_bits(),
            cv.to_bits()
        );
    }
}

/// Both backends must refuse `num / den` as non-finite.
fn check_div_faults(name: &str, num: f32, den: f32) {
    let cpu = CpuBackend::new(budget());
    assert!(
        matches!(
            cpu.div_forward(&t(&[num]), &t(&[den])),
            Err(OjasError::NonFinite { .. })
        ),
        "{name}: the CPU must refuse {num:e} / {den:e}"
    );
    let g = fresh();
    let got = run_ok(
        &g,
        g.div_forward(
            &g.upload(&t(&[num])).unwrap(),
            &g.upload(&t(&[den])).unwrap(),
        ),
    );
    assert!(
        matches!(got, Err(OjasError::NonFinite { op: "div_forward" })),
        "{name}: wgpu must fault on {num:e} / {den:e}, got {got:?}"
    );
}

#[test]
fn div_forward_matches_cpu_across_the_range_and_faults_where_it_does() {
    // Divisors past 2^126, where a reciprocal flushes to zero: these came
    // back 0 before every WGSL quotient went through gen_quot.
    check_div(
        "large divisors",
        &[1e38, 3e38, f32::MAX, -1e38, 1.0, 1e30],
        &[2e38, 1.5e38, f32::MAX, 2e38, 1e38, 3e38],
    );
    // Ordinary quotients, signed zeros, tiny-over-tiny, and results below
    // the normal range (FTZ to the zero of their sign).
    check_div(
        "ordinary and underflow",
        &[7.0, -7.0, 0.0, -0.0, 0.0, 1e-37, 1e-30, -1e-30, 1.0, 6.0],
        &[3.0, 3.0, 2.0, 2.0, -3.0, 1e-37, 1e10, 1e10, 3e38, 3.0],
    );
    // Division by zero, 0/0, inf/inf, NaN operands and a true overflow still
    // fault, as on the CPU.
    for (name, num, den) in [
        ("x / +0", 1.0, 0.0),
        ("x / -0", 1.0, -0.0),
        ("-x / +0", -1.0, 0.0),
        ("0 / 0", 0.0, 0.0),
        ("inf / inf", f32::INFINITY, f32::INFINITY),
        ("inf / x", f32::INFINITY, 2.0),
        ("x / inf", 2.0, f32::INFINITY),
        ("NaN / x", f32::NAN, 1.0),
        ("x / NaN", 1.0, f32::NAN),
        ("overflow", 3e38, 0.5),
        ("overflow past a small divisor", 1e30, 1e-20),
    ] {
        check_div_faults(name, num, den);
    }
}
