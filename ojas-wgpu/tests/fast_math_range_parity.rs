//! wgpu compiles WGSL on Metal with fast math (wgpu-hal sets no math mode),
//! so a division may go through a reciprocal that flushes to zero once the
//! divisor passes 2^126, and products and quotients may be reordered. These
//! cases pin the ops that broke that way against `CpuBackend` at the extremes
//! of the `f32` range, and pin that a result the CPU refuses as non-finite
//! still faults on the GPU. The one exception is RMSNorm of a row whose f32
//! sum of squares overflows: the CPU refuses it, while wgpu keeps its
//! rescaled large-finite contract and is checked against an f64 reference.
//!
//! Comparisons are per element. The GPU divides mantissas with its own
//! (fast) `/`, which is not always correctly rounded (7 / 3 comes back one
//! ulp high), so a finite quotient may differ from the CPU's by
//! [`QUOT_ULPS`] ulps. A CPU result below the normal range must come back as
//! the zero of its sign: wgpu declares `SubnormalMode::FlushToZero`.

mod common;

use common::{close_vec, fresh};
use ojas_core::{
    BackendCore, BackendFloat, BackendModule, BackendOptim, Budget, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_wgpu::WgpuBackend;

/// Ulps a GPU quotient may differ from the correctly rounded CPU quotient.
const QUOT_ULPS: u32 = 1;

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

/// Finite rows at both ends of the range. BIG's squares overflow f32 and its
/// max |x - mean| is past 2^126, where every norm divided by that max went
/// through a reciprocal that flushed to zero (faulting the row or zeroing
/// it). Its sum, 4.5e38 over the first four, also overflows f32. TINY's
/// max |x - mean| is small enough that eps / M^2 overflows.
const BIG: [f32; 8] = [3e38, -1.5e38, 1e38, 2e38, -3e38, 0.0, 1e37, -2e38];
const TINY: [f32; 8] = [1e-20, -1e-20, 2e-20, -2e-20, 3e-20, -3e-20, 5e-21, 0.0];
const NAN_ROW: [f32; 8] = [1.0, f32::NAN, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
const INF_ROW: [f32; 8] = [1.0, f32::INFINITY, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];

fn ts(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(values, shape, &budget()).unwrap()
}

/// Runs `gpu` on a fresh backend over uploaded copies of `inputs` and `cpu`
/// over the host tensors.
fn both(
    inputs: &[Tensor],
    gpu: impl Fn(&WgpuBackend, &[Tensor]) -> Result<Tensor, OjasError>,
    cpu: impl Fn(&CpuBackend, &[Tensor]) -> Result<Tensor, OjasError>,
) -> (Result<Vec<f32>, OjasError>, Result<Vec<f32>, OjasError>) {
    let g = fresh();
    let up: Vec<Tensor> = inputs.iter().map(|x| g.upload(x).unwrap()).collect();
    let got = run_ok(&g, gpu(&g, &up));
    let c = CpuBackend::new(budget());
    let want = cpu(&c, inputs).and_then(|x| x.to_f32_vec());
    (got, want)
}

fn check_match(name: &str, got: Result<Vec<f32>, OjasError>, want: Result<Vec<f32>, OjasError>) {
    let want = want.unwrap_or_else(|e| panic!("{name}: the CPU must accept this row: {e:?}"));
    let got = got.unwrap_or_else(|e| panic!("{name}: wgpu faulted where the CPU did not: {e:?}"));
    close_vec(name, &got, &want);
}

fn check_faults(
    name: &str,
    op: &str,
    got: Result<Vec<f32>, OjasError>,
    want: Result<Vec<f32>, OjasError>,
) {
    assert!(
        matches!(want, Err(OjasError::NonFinite { .. })),
        "{name}: the CPU must refuse this row, got {want:?}"
    );
    assert!(
        matches!(&got, Err(OjasError::NonFinite { op: o }) if *o == op),
        "{name}: wgpu must fault naming {op}, got {got:?}"
    );
}

type Run = (
    &'static str,
    &'static str,
    Vec<Tensor>,
    fn(&WgpuBackend, &[Tensor]) -> Result<Tensor, OjasError>,
    fn(&CpuBackend, &[Tensor]) -> Result<Tensor, OjasError>,
);

/// LayerNorm, L2 normalize and GroupNorm (2 and 4 groups) over `row`.
fn norm_runs(row: &[f32; 8]) -> Vec<Run> {
    let ones8 = ts(&[1.0; 8], &[8]);
    let zeros8 = ts(&[0.0; 8], &[8]);
    let ones4 = ts(&[1.0; 4], &[4]);
    let zeros4 = ts(&[0.0; 4], &[4]);
    let x = ts(row, &[1, 8]);
    let xg = ts(row, &[1, 4, 1, 2]);
    vec![
        (
            "layer_norm",
            "layer_norm_forward",
            vec![x.clone(), ones8.clone(), zeros8.clone()],
            |g, v| g.layer_norm_forward(&v[0], &v[1], &v[2], 1e-5),
            |c, v| c.layer_norm_forward(&v[0], &v[1], &v[2], 1e-5),
        ),
        (
            "l2_normalize",
            "l2_normalize_forward",
            vec![x],
            |g, v| g.l2_normalize_forward(&v[0], 1e-12),
            |c, v| c.l2_normalize_forward(&v[0], 1e-12),
        ),
        (
            "group_norm/2",
            "group_norm_forward",
            vec![xg.clone(), ones4.clone(), zeros4.clone()],
            |g, v| g.group_norm_forward(&v[0], &v[1], &v[2], 2, 1e-5),
            |c, v| c.group_norm_forward(&v[0], &v[1], &v[2], 2, 1e-5),
        ),
        (
            "group_norm/4",
            "group_norm_forward",
            vec![xg, ones4, zeros4],
            |g, v| g.group_norm_forward(&v[0], &v[1], &v[2], 4, 1e-5),
            |c, v| c.group_norm_forward(&v[0], &v[1], &v[2], 4, 1e-5),
        ),
    ]
}

#[test]
fn norms_match_cpu_on_extreme_finite_rows_and_fault_on_non_finite_ones() {
    for (label, row) in [("big", &BIG), ("tiny", &TINY)] {
        for (name, _, inputs, gpu, cpu) in norm_runs(row) {
            let (got, want) = both(&inputs, gpu, cpu);
            check_match(&format!("{name} {label}"), got, want);
        }
    }
    // A row whose sum passes FLT_MAX several times over (1.17e39 over the
    // whole row and each group of 4), for the ops that take a mean.
    const SAME: [f32; 8] = [3e38, 2.9e38, 3e38, 2.8e38, 3e38, 2.9e38, 3e38, 2.8e38];
    for (name, _, inputs, gpu, cpu) in norm_runs(&SAME) {
        if name == "l2_normalize" {
            continue;
        }
        let (got, want) = both(&inputs, gpu, cpu);
        check_match(&format!("{name} same"), got, want);
    }
    for (label, row) in [("nan", &NAN_ROW), ("inf", &INF_ROW)] {
        for (name, op, inputs, gpu, cpu) in norm_runs(row) {
            let (got, want) = both(&inputs, gpu, cpu);
            check_faults(&format!("{name} {label}"), op, got, want);
        }
    }
}

/// RMSNorm keeps wgpu's large-finite contract (an f64 reference, as in
/// `norm.rs`), which a max past 2^126 broke: the CPU sums the squares in f32
/// and refuses this row, wgpu rescales it.
#[test]
fn rms_norm_of_a_row_past_2_pow_126_matches_an_f64_reference() {
    let g = fresh();
    let x = g.upload(&ts(&BIG, &[1, 8])).unwrap();
    let w = g.upload(&ts(&[1.0; 8], &[8])).unwrap();
    let got = run_ok(&g, g.rms_norm_forward(&x, &w, 1e-5)).unwrap();
    let sum_sq: f64 = BIG.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let rstd = 1.0 / (sum_sq / 8.0 + 1e-5).sqrt();
    let want: Vec<f32> = BIG.iter().map(|&v| (f64::from(v) * rstd) as f32).collect();
    close_vec("rms_norm big", &got, &want);
    for (label, row) in [("nan", &NAN_ROW), ("inf", &INF_ROW)] {
        let g = fresh();
        let x = g.upload(&ts(row, &[1, 8])).unwrap();
        let w = g.upload(&ts(&[1.0; 8], &[8])).unwrap();
        let got = run_ok(&g, g.rms_norm_forward(&x, &w, 1e-5));
        assert!(
            matches!(
                got,
                Err(OjasError::NonFinite {
                    op: "rms_norm_forward"
                })
            ),
            "rms_norm {label}: {got:?}"
        );
    }
}

/// BatchNorm on [2, 2, 1, 2]: TINY (eps / M^2 overflowed and faulted the
/// row) and a channel whose f32 sum overflows match the CPU in every output,
/// saved_invstd included; BIG's running variance overflows f32 on both
/// backends, and NaN or inf faults.
#[test]
fn batch_norm_matches_cpu_on_a_tiny_row_and_faults_where_the_cpu_does() {
    let stats = |row: &[f32; 8]| -> Result<[Vec<f32>; 4], OjasError> {
        let g = fresh();
        let up = |v: &[f32], s: &[usize]| g.upload(&ts(v, s)).unwrap();
        let out = g.batch_norm_forward(
            &up(row, &[2, 2, 1, 2]),
            &up(&[1.0; 2], &[2]),
            &up(&[0.0; 2], &[2]),
            &up(&[0.0; 2], &[2]),
            &up(&[1.0; 2], &[2]),
            true,
            0.1,
            1e-5,
        )?;
        let running = out.running.expect("training mode returns running stats");
        let tensors = [out.output, out.saved_mean, out.saved_invstd, running.var];
        let mut vals = Vec::new();
        for t in &tensors {
            vals.push(g.download(t)?.to_f32_vec()?);
        }
        g.sync()?;
        Ok([
            vals.remove(0),
            vals.remove(0),
            vals.remove(0),
            vals.remove(0),
        ])
    };
    let cpu_stats = |row: &[f32; 8]| -> Result<[Vec<f32>; 4], OjasError> {
        let c = CpuBackend::new(budget());
        let out = c.batch_norm_forward(
            &ts(row, &[2, 2, 1, 2]),
            &ts(&[1.0; 2], &[2]),
            &ts(&[0.0; 2], &[2]),
            &ts(&[0.0; 2], &[2]),
            &ts(&[1.0; 2], &[2]),
            true,
            0.1,
            1e-5,
        )?;
        let running = out.running.expect("training mode returns running stats");
        Ok([
            out.output.to_f32_vec()?,
            out.saved_mean.to_f32_vec()?,
            out.saved_invstd.to_f32_vec()?,
            running.var.to_f32_vec()?,
        ])
    };
    // Channel 0 of SUM is four 3e38s: its f32 sum overflows while its mean
    // and (zero) variance are finite.
    const SUM: [f32; 8] = [3e38, 3e38, 1.0, -2.0, 3e38, 3e38, 0.5, 4.0];
    for (label, row) in [("tiny", &TINY), ("sum", &SUM)] {
        let got = stats(row).unwrap_or_else(|e| panic!("batch_norm {label} faulted: {e:?}"));
        let want = cpu_stats(row).unwrap();
        for (i, name) in ["output", "saved_mean", "saved_invstd", "running_var"]
            .iter()
            .enumerate()
        {
            close_vec(&format!("batch_norm {label} {name}"), &got[i], &want[i]);
        }
    }
    for (label, row) in [("big", &BIG), ("nan", &NAN_ROW), ("inf", &INF_ROW)] {
        assert!(
            matches!(cpu_stats(row), Err(OjasError::NonFinite { .. })),
            "batch_norm {label}: the CPU must refuse it"
        );
        let got = stats(row);
        assert!(
            matches!(
                got,
                Err(OjasError::NonFinite {
                    op: "batch_norm_forward"
                })
            ),
            "batch_norm {label}: wgpu must fault, got {:?}",
            got.map(|_| ())
        );
    }
}

/// clip_grad_norm: a gradient whose true norm (about 5.4e38) overflows must
/// fault, as on the CPU, never report 0; a finite norm past 2^126 (2e38,
/// clipped to 1e30, so the scale 5e-9 is normal), one spread over a chunk
/// past 2^126 and one below it, and a tiny one match the CPU's norm and
/// clipped gradients.
#[test]
fn clip_grad_norm_faults_on_an_overflowing_norm_and_matches_past_2_pow_126() {
    let run = |grads: &[f32], max_norm: f32| {
        let g = fresh();
        let mut gg = vec![g.upload(&t(grads)).unwrap()];
        let gn = g.clip_grad_norm(&mut gg, max_norm).and_then(|n| {
            let v = g.download(&gg[0])?.to_f32_vec()?;
            g.sync()?;
            Ok((n, v))
        });
        let c = CpuBackend::new(budget());
        let mut cg = vec![t(grads)];
        let cn = c
            .clip_grad_norm(&mut cg, max_norm)
            .and_then(|n| Ok((n, cg[0].to_f32_vec()?)));
        (gn, cn)
    };
    // Two 4096-element chunks: the first's max is past 2^126 (scale 2^126),
    // the second's is 3e37 (its own max as the scale), so the finish
    // rescales a scale below 2^126 to 2^126.
    let mut two_chunks = vec![0.0f32; 8192];
    two_chunks[0] = 2e38;
    two_chunks[4096] = 3e37;
    two_chunks[5000] = -1e37;
    for (label, grads, max_norm) in [
        ("past 2^126", &[2e38f32][..], 1e30f32),
        ("two past 2^126", &[1.5e38, -1e38, 0.0, 1e30][..], 1e30),
        ("chunks either side of 2^126", &two_chunks[..], 1e30),
        ("tiny", &TINY[..], 1.0),
    ] {
        let (gn, cn) = run(grads, max_norm);
        let (gnorm, gv) = gn.unwrap_or_else(|e| panic!("clip {label}: wgpu faulted: {e:?}"));
        let (cnorm, cv) = cn.unwrap_or_else(|e| panic!("clip {label}: CPU faulted: {e:?}"));
        close_vec(&format!("clip {label} norm"), &[gnorm], &[cnorm]);
        close_vec(&format!("clip {label} grads"), &gv, &cv);
    }
    for (label, grads) in [
        ("big", &BIG[..]),
        ("nan", &NAN_ROW[..]),
        ("inf", &INF_ROW[..]),
        ("all nan", &[f32::NAN; 8][..]),
    ] {
        let (gn, cn) = run(grads, 1.0);
        assert!(
            matches!(cn, Err(OjasError::NonFinite { .. })),
            "clip {label}: the CPU must refuse it"
        );
        assert!(
            matches!(
                gn,
                Err(OjasError::NonFinite {
                    op: "clip_grad_norm"
                })
            ),
            "clip {label}: wgpu must fault, never report a norm, got {gn:?}"
        );
    }
}

/// GroupNorm over one group of 64 * 65 = 4160 values, which the forward pass
/// reduces in two chunks of 2080. In "chunk" the first chunk's own f32 sum
/// overflows; in "total" each chunk's sum is finite (about 2.1e38) and only
/// the group's sum overflows. Both keep |x - mean| finite and match the CPU;
/// an infinity in the second chunk still faults.
#[test]
fn multi_chunk_group_norm_keeps_a_mean_whose_sum_overflows() {
    let gs = 64 * 65;
    let chunk: Vec<f32> = (0..gs)
        .map(|i| match (i < gs / 2, i % 2 == 0) {
            (true, _) => 3e38,
            (false, true) => 1e38,
            (false, false) => 2e38,
        })
        .collect();
    let total: Vec<f32> = (0..gs)
        .map(|i| if i % 2 == 0 { 0.5e35 } else { 1.5e35 })
        .collect();
    let mut inf = total.clone();
    inf[3000] = f32::INFINITY;
    let run = |x: &[f32]| {
        both(
            &[ts(x, &[1, 1, 64, 65]), ts(&[1.0], &[1]), ts(&[0.0], &[1])],
            |g, v| g.group_norm_forward(&v[0], &v[1], &v[2], 1, 1e-5),
            |c, v| c.group_norm_forward(&v[0], &v[1], &v[2], 1, 1e-5),
        )
    };
    for (label, x) in [("chunk", &chunk), ("total", &total)] {
        let (got, want) = run(x);
        check_match(&format!("group_norm multi-chunk {label}"), got, want);
    }
    let (got, want) = run(&inf);
    check_faults(
        "group_norm multi-chunk inf",
        "group_norm_forward",
        got,
        want,
    );
}

type Grads = Result<Vec<Vec<f32>>, OjasError>;
type BwdRun = (
    &'static str,
    Vec<Tensor>,
    fn(&WgpuBackend, &[Tensor]) -> Result<Vec<Tensor>, OjasError>,
    fn(&CpuBackend, &[Tensor]) -> Result<Vec<Tensor>, OjasError>,
);

fn affine(g: ojas_core::AffineGrad) -> Vec<Tensor> {
    vec![g.input, g.weight, g.bias]
}

/// The backward passes of LayerNorm, L2 normalize and GroupNorm (2 and 4
/// groups) over `row` with upstream gradient `dy`.
fn backward_runs(row: &[f32; 8], dy: &[f32; 8]) -> Vec<BwdRun> {
    let w8 = ts(&[1.5, 0.5, 1.0, 2.0, 0.75, 1.25, 1.0, 0.5], &[8]);
    let b8 = ts(&[0.0; 8], &[8]);
    let w4 = ts(&[1.5, 0.5, 2.0, 0.75], &[4]);
    let b4 = ts(&[0.0; 4], &[4]);
    let (x, d) = (ts(row, &[1, 8]), ts(dy, &[1, 8]));
    let (xg, dg) = (ts(row, &[1, 4, 1, 2]), ts(dy, &[1, 4, 1, 2]));
    vec![
        (
            "layer_norm",
            vec![x.clone(), w8, b8, d.clone()],
            |g, v| {
                g.layer_norm_backward(&v[0], &v[1], &v[2], &v[3], 1e-5)
                    .map(affine)
            },
            |c, v| {
                c.layer_norm_backward(&v[0], &v[1], &v[2], &v[3], 1e-5)
                    .map(affine)
            },
        ),
        (
            "l2_normalize",
            vec![x, d],
            |g, v| {
                g.l2_normalize_backward(&v[0], &v[1], 1e-12)
                    .map(|t| vec![t])
            },
            |c, v| {
                c.l2_normalize_backward(&v[0], &v[1], 1e-12)
                    .map(|t| vec![t])
            },
        ),
        (
            "group_norm/2",
            vec![xg.clone(), w4.clone(), b4.clone(), dg.clone()],
            |g, v| {
                g.group_norm_backward(&v[0], &v[1], &v[2], &v[3], 2, 1e-5)
                    .map(affine)
            },
            |c, v| {
                c.group_norm_backward(&v[0], &v[1], &v[2], &v[3], 2, 1e-5)
                    .map(affine)
            },
        ),
        (
            "group_norm/4",
            vec![xg, w4, b4, dg],
            |g, v| {
                g.group_norm_backward(&v[0], &v[1], &v[2], &v[3], 4, 1e-5)
                    .map(affine)
            },
            |c, v| {
                c.group_norm_backward(&v[0], &v[1], &v[2], &v[3], 4, 1e-5)
                    .map(affine)
            },
        ),
    ]
}

/// The backward kernels share the forward's rescaled rstd. SPIKE's squares
/// overflow and its max |x - mean| (about 1.3e38 for LayerNorm, 1.1e38 for
/// GroupNorm over 2 groups) is past 2^126, so the divisions by that max went
/// through the flushing reciprocal; its rstd (about 2e-38) is still a normal
/// f32, which the saved per-row rstd the backward passes share needs. Its
/// upstream gradient is scaled by 1e10 so the input gradient stays normal
/// too. RMSNorm's tiny row is checked here as well.
#[test]
fn norm_backwards_match_cpu_on_extreme_finite_rows() {
    const SPIKE: [f32; 8] = [1.5e38, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let dy = [0.5, -0.25, 1.0, -0.75, 0.3, 0.6, -1.0, 0.2];
    let dy_big = dy.map(|v| v * 1e10);
    for (label, row, dy) in [("spike", &SPIKE, &dy_big), ("tiny", &TINY, &dy)] {
        for (name, inputs, gpu, cpu) in backward_runs(row, dy) {
            let g = fresh();
            let up: Vec<Tensor> = inputs.iter().map(|x| g.upload(x).unwrap()).collect();
            let got: Grads = gpu(&g, &up).and_then(|outs| {
                let mut out = Vec::new();
                for t in &outs {
                    out.push(g.download(t)?.to_f32_vec()?);
                }
                g.sync()?;
                Ok(out)
            });
            let c = CpuBackend::new(budget());
            let want: Grads =
                cpu(&c, &inputs).and_then(|outs| outs.iter().map(Tensor::to_f32_vec).collect());
            let got = got.unwrap_or_else(|e| panic!("{name} bwd {label}: wgpu faulted: {e:?}"));
            let want = want.unwrap_or_else(|e| panic!("{name} bwd {label}: CPU faulted: {e:?}"));
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                close_vec(&format!("{name} bwd {label} grad {i}"), got, want);
            }
        }
    }
    let g = fresh();
    let (x, w, d) = (ts(&TINY, &[1, 8]), ts(&[1.0; 8], &[8]), ts(&dy, &[1, 8]));
    let (gx, gw) = g
        .rms_norm_backward(
            &g.upload(&x).unwrap(),
            &g.upload(&w).unwrap(),
            &g.upload(&d).unwrap(),
            1e-5,
        )
        .unwrap();
    let got = [run_ok(&g, Ok(gx)).unwrap(), run_ok(&g, Ok(gw)).unwrap()];
    let (cx, cw) = CpuBackend::new(budget())
        .rms_norm_backward(&x, &w, &d, 1e-5)
        .unwrap();
    close_vec("rms_norm bwd tiny dx", &got[0], &cx.to_f32_vec().unwrap());
    close_vec("rms_norm bwd tiny dw", &got[1], &cw.to_f32_vec().unwrap());
}
