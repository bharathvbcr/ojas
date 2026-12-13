//! Sigmoid and the Qwen3.5 gated delta rule's log decay on wgpu, each forward
//! and backward: parity against the CPU backend and an f64 reference, the
//! deferred non-finite fault naming the op, and the tail guard of a folded
//! grid. Shape-first refusals of these four ops are rows of `shape_first.rs`.
//!
//! Tolerances. CPU parity is `BOUND`, the peak-relative bound the Metal
//! hybrid tests use (`ojas-metal/tests/hybrid.rs`, `BOUND = 1e-5`): max
//! |wgpu - cpu| over max |cpu| per tensor. Bit identity with the CPU is not
//! claimed: WGSL has no correctly rounded `exp` (the CPU uses `exp_exact`),
//! and the column sums behind `da_log` and `ddt_bias` run chunked where the
//! CPU's ascend. The f64 references are held to a looser bound
//! (`F64_ELEMENTWISE`, `F64_REDUCED`, the suite's `TOL`) as an independent
//! check that does not share the CPU's `exp_exact`. The 1e-5 CPU bound held on the one adapter the stage-1 verify ran on (this
//! Mac's, through the Metal HAL); Vulkan and DX12 are unmeasured. A device-less
//! machine fails these tests, as it does the rest of this suite
//! (`common::gpu`).

mod common;

use common::*;
use ojas_core::{
    mrope_text_tables, BackendCore, BackendFloat, BackendModule, Budget, MropeSection, OjasError,
    Tensor,
};
use ojas_test_support::close::{assert_close, assert_normwise};
use ojas_wgpu::WgpuBackend;

/// Peak-relative CPU parity, as Metal's hybrid tests.
const BOUND: f64 = 1.0e-5;
const F64_ELEMENTWISE: f64 = 5.0e-5;
const F64_REDUCED: f64 = TOL;

fn ht(v: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_f32(v, shape, host_budget()).unwrap()
}

/// `data` (in [-1, 1)) as `scale * v + shift`.
fn spread(seed: u64, n: usize, scale: f32, shift: f32) -> Vec<f32> {
    data(seed, n).iter().map(|v| v * scale + shift).collect()
}

fn dl(g: &WgpuBackend, t: &Tensor) -> Vec<f32> {
    g.download(t).unwrap().to_f32_vec().unwrap()
}

fn tight(what: &str, got: &[f32], want: &Tensor, tol: f64) {
    assert_normwise(what, got, &want.to_f32_vec().unwrap(), tol);
}

fn sig(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// The decay's forward and backward in f64, with the CPU's ascending row sums.
struct Decay {
    g: Vec<f64>,
    da: Vec<f64>,
    dlog: Vec<f64>,
    ddt: Vec<f64>,
}

fn decay64(a: &[f32], l: &[f32], dt: &[f32], gy: &[f32]) -> Decay {
    let heads = l.len();
    let mut out = Decay {
        g: vec![0.0; a.len()],
        da: vec![0.0; a.len()],
        dlog: vec![0.0; heads],
        ddt: vec![0.0; heads],
    };
    for (i, (&ai, &gi)) in a.iter().zip(gy).enumerate() {
        let h = i % heads;
        let rate = -f64::from(l[h]).exp();
        let x = f64::from(ai) + f64::from(dt[h]);
        out.g[i] = rate * softplus(x);
        let slope = if x > 20.0 { 1.0 } else { sig(x) };
        out.da[i] = f64::from(gi) * rate * slope;
        out.dlog[h] += f64::from(gi) * out.g[i];
        out.ddt[h] += out.da[i];
    }
    out
}

/// `a` in [-20, 30): above the softplus threshold once `dt_bias` is added for
/// some, far below for others; `a_log` in [-1, 1), `dt_bias` in [-7, -2)
/// (Qwen's range). Returns host tensors `[a, a_log, dt_bias, grad_output]`.
fn decay_operands(rows: usize, heads: usize, seed: u64) -> [Tensor; 4] {
    [
        ht(&spread(seed, rows * heads, 25.0, 5.0), &[rows, heads]),
        ht(&data(seed + 1, heads), &[heads]),
        ht(&spread(seed + 2, heads, 2.5, -4.5), &[heads]),
        ht(&data(seed + 3, rows * heads), &[rows, heads]),
    ]
}

fn vals(t: &Tensor) -> Vec<f32> {
    t.to_f32_vec().unwrap()
}

#[test]
fn sigmoid_matches_cpu_and_f64_forward_and_backward() {
    let (g, c) = (gpu(), cpu());
    for (i, shape) in [vec![1usize], vec![3, 7], vec![2, 300, 64]]
        .iter()
        .enumerate()
    {
        let n: usize = shape.iter().product();
        let x = ht(&spread(40 + i as u64, n, 30.0, 0.0), shape);
        let gy = ht(&data(50 + i as u64, n), shape);
        let (xd, gd) = (up(&x), up(&gy));
        let y = g.sigmoid_forward(&xd).unwrap();
        let dx = g.sigmoid_backward(&xd, &gd).unwrap();
        assert_eq!(y.shape(), shape.as_slice());
        assert_eq!(dx.shape(), shape.as_slice());
        let (yv, dxv) = (down(&y), down(&dx));
        tight(
            &format!("{shape:?} y vs cpu"),
            &yv,
            &c.sigmoid_forward(&x).unwrap(),
            BOUND,
        );
        tight(
            &format!("{shape:?} dx vs cpu"),
            &dxv,
            &c.sigmoid_backward(&x, &gy).unwrap(),
            BOUND,
        );
        let (xs, gs) = (vals(&x), vals(&gy));
        let y64: Vec<f64> = xs.iter().map(|&v| sig(f64::from(v))).collect();
        let dx64: Vec<f64> = xs
            .iter()
            .zip(&gs)
            .map(|(&v, &g)| f64::from(g) * sig(f64::from(v)) * sig(-f64::from(v)))
            .collect();
        assert_close(&format!("{shape:?} y vs f64"), &yv, &y64, 5.0e-6, 5.0e-5);
        assert_close(
            &format!("{shape:?} dx vs f64"),
            &dxv,
            &dx64,
            1.0e-12,
            1.0e-4,
        );
    }
}

/// Where `sigmoid(x)` rounds to 1 in f32 (x above about 17) the slope
/// `s(x) s(-x)` is still `exp(-x)`; the form `s (1 - s)` gives 0 there.
#[test]
fn sigmoid_backward_keeps_the_slope_where_s_rounds_to_one() {
    let xs = [17.0f32, 20.0, 25.0, 30.0, 40.0, -17.0, -25.0, -40.0, 0.0];
    let ones = [1.0f32; 9];
    let got = down(
        &gpu()
            .sigmoid_backward(&up(&ht(&xs, &[9])), &up(&ht(&ones, &[9])))
            .unwrap(),
    );
    let want: Vec<f64> = xs
        .iter()
        .map(|&v| sig(f64::from(v)) * sig(-f64::from(v)))
        .collect();
    assert_close("slope", &got, &want, 0.0, 1.0e-4);
    assert!(got[4] > 0.0, "the slope at x = 40 vanished: {}", got[4]);
}

#[test]
fn gdn_log_decay_matches_cpu_and_f64_forward_and_backward() {
    let (g, c) = (gpu(), cpu());
    // One row; the 2B's 16 heads; more rows than a 4096-token sequence, so
    // the column sums run several chunks.
    for (i, &(rows, heads)) in [(1, 1), (300, 16), (4100, 16)].iter().enumerate() {
        let what = format!("[{rows}, {heads}]");
        let ops = decay_operands(rows, heads, 60 + 10 * i as u64);
        let [a, l, dt, gy] = &ops;
        let [ad, ld, dtd, gd] = [a, l, dt, gy].map(up);
        let y = g.gdn_log_decay_forward(&ad, &ld, &dtd).unwrap();
        let grad = g.gdn_log_decay_backward(&ad, &ld, &dtd, &gd).unwrap();
        assert_eq!(y.shape(), [rows, heads]);
        assert_eq!(grad.input.shape(), [rows, heads]);
        assert_eq!(grad.a_log.shape(), [heads]);
        assert_eq!(grad.dt_bias.shape(), [heads]);
        let got = [y, grad.input, grad.a_log, grad.dt_bias].map(|t| down(&t));

        let want_y = c.gdn_log_decay_forward(a, l, dt).unwrap();
        let want = c.gdn_log_decay_backward(a, l, dt, gy).unwrap();
        tight(&format!("{what} g vs cpu"), &got[0], &want_y, BOUND);
        tight(&format!("{what} da vs cpu"), &got[1], &want.input, BOUND);
        tight(
            &format!("{what} da_log vs cpu"),
            &got[2],
            &want.a_log,
            BOUND,
        );
        tight(
            &format!("{what} ddt_bias vs cpu"),
            &got[3],
            &want.dt_bias,
            BOUND,
        );

        let r = decay64(&vals(a), &vals(l), &vals(dt), &vals(gy));
        assert_normwise(&format!("{what} g vs f64"), &got[0], &r.g, F64_ELEMENTWISE);
        assert_normwise(
            &format!("{what} da vs f64"),
            &got[1],
            &r.da,
            F64_ELEMENTWISE,
        );
        assert_normwise(
            &format!("{what} da_log vs f64"),
            &got[2],
            &r.dlog,
            F64_REDUCED,
        );
        assert_normwise(
            &format!("{what} ddt_bias vs f64"),
            &got[3],
            &r.ddt,
            F64_REDUCED,
        );
    }
}

/// `a + dt_bias` in [-17, -6]: `softplus` is `e^x` to 1e-3 and its values run
/// from 4e-8 up. A `log(1 + e^x)` in f32 loses all of the smallest and about
/// a fifth of the middle, which a peak-relative bound cannot see, so every
/// element is held to a relative bound here.
#[test]
fn gdn_log_decay_is_accurate_per_element_where_softplus_is_small() {
    let (rows, heads) = (64, 16);
    let a = ht(&spread(70, rows * heads, 3.0, -7.0), &[rows, heads]);
    let l = ht(&data(71, heads), &[heads]);
    let dt = ht(&spread(72, heads, 2.5, -4.5), &[heads]);
    let gy = ht(&data(73, rows * heads), &[rows, heads]);
    let g = gpu();
    let [ad, ld, dtd, gd] = [&a, &l, &dt, &gy].map(up);
    let y = down(&g.gdn_log_decay_forward(&ad, &ld, &dtd).unwrap());
    let grad = g.gdn_log_decay_backward(&ad, &ld, &dtd, &gd).unwrap();
    let r = decay64(&vals(&a), &vals(&l), &vals(&dt), &vals(&gy));
    assert_close("g per element", &y, &r.g, 0.0, 5.0e-5);
    assert_close("da per element", &down(&grad.input), &r.da, 0.0, 5.0e-5);
    assert_normwise("da_log", &down(&grad.a_log), &r.dlog, F64_REDUCED);
    assert_normwise("ddt_bias", &down(&grad.dt_bias), &r.ddt, F64_REDUCED);
}

/// Spare workgroups: `capped(2)` allows two workgroups per dimension, so up
/// to 1,024 lanes fold into a 2-D grid of at most four groups, and each size
/// sits on a group boundary where the grid has spare workgroups. Operands are
/// padded with poison (`common::padded`), so a lane that skips its guard
/// faults. The decay's column sums run one or two chunks (the cap).
#[test]
fn a_folded_grid_gives_the_cpu_values_and_spare_workgroups_stay_inert() {
    let g = capped(2);
    let c = cpu();
    for n in [1usize, 255, 256, 257, 511, 512, 513, 767, 768, 769, 1024] {
        let x = ht(&spread(80, n, 10.0, 0.0), &[n]);
        let gy = ht(&data(81, n), &[n]);
        let (xd, gd) = (padded(&g, &x), padded(&g, &gy));
        let y = dl(&g, &g.sigmoid_forward(&xd).unwrap());
        let dx = dl(&g, &g.sigmoid_backward(&xd, &gd).unwrap());
        let what = format!("sigmoid {n}");
        tight(&what, &y, &c.sigmoid_forward(&x).unwrap(), BOUND);
        let want = c.sigmoid_backward(&x, &gy).unwrap();
        tight(&format!("{what} bwd"), &dx, &want, BOUND);
    }
    // 4 heads: 4 * rows elements, from 252 to 1,024.
    for rows in [63usize, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256] {
        let what = format!("decay [{rows}, 4]");
        let ops = decay_operands(rows, 4, 90 + rows as u64);
        let [a, l, dt, gr] = &ops;
        let [ad, ld, dtd, grd] = [a, l, dt, gr].map(|t| padded(&g, t));
        let y = dl(&g, &g.gdn_log_decay_forward(&ad, &ld, &dtd).unwrap());
        let grad = g.gdn_log_decay_backward(&ad, &ld, &dtd, &grd).unwrap();
        let want = c.gdn_log_decay_backward(a, l, dt, gr).unwrap();
        let want_y = c.gdn_log_decay_forward(a, l, dt).unwrap();
        tight(&format!("{what} g"), &y, &want_y, BOUND);
        tight(
            &format!("{what} da"),
            &dl(&g, &grad.input),
            &want.input,
            BOUND,
        );
        tight(
            &format!("{what} da_log"),
            &dl(&g, &grad.a_log),
            &want.a_log,
            BOUND,
        );
        tight(
            &format!("{what} ddt_bias"),
            &dl(&g, &grad.dt_bias),
            &want.dt_bias,
            BOUND,
        );
    }
}

/// Every operand is the leading view of a buffer whose tail is NaN, so a
/// lane past the element count that skips its guard reads poison and raises
/// the fault. Results equal the exactly sized run, bit for bit, and nothing
/// faults.
#[test]
fn spare_lanes_read_nothing_past_the_operands() {
    let g = fresh();
    g.sync().unwrap();
    let ops = decay_operands(37, 16, 100);
    let [a, l, dt, gy] = &ops;
    let exact = [a, l, dt, gy].map(|t| g.upload(t).unwrap());
    let padded_ops = [a, l, dt, gy].map(|t| padded(&g, t));
    let run = |[a, l, dt, gy]: &[Tensor; 4]| {
        let y = g.gdn_log_decay_forward(a, l, dt).unwrap();
        let grad = g.gdn_log_decay_backward(a, l, dt, gy).unwrap();
        let s = g.sigmoid_forward(a).unwrap();
        let sg = g.sigmoid_backward(a, gy).unwrap();
        [y, grad.input, grad.a_log, grad.dt_bias, s, sg]
            .map(|t| dl(&g, &t).iter().map(|v| v.to_bits()).collect::<Vec<u32>>())
    };
    let want = run(&exact);
    let got = run(&padded_ops);
    g.sync().expect("a spare lane read the poison");
    assert_eq!(got, want);
}

fn faults<R>(what: &str, want: &str, run: impl FnOnce(&WgpuBackend) -> Result<R, OjasError>) {
    let g = fresh();
    g.sync().unwrap();
    let kept = run(&g)
        .unwrap_or_else(|e| panic!("{what}: the op itself returns Ok (deferred), got {e:?}"));
    match g.sync() {
        Err(OjasError::NonFinite { op }) => assert_eq!(op, want, "{what}"),
        other => panic!("{what}: expected NonFinite({want}), got {other:?}"),
    }
    g.sync().expect("a fault is reported once");
    drop(kept);
}

fn poisoned(g: &WgpuBackend, shape: &[usize], seed: u64, at: usize, v: f32) -> Tensor {
    let mut d = data(seed, shape.iter().product());
    d[at] = v;
    g.upload(&ht(&d, shape)).unwrap()
}

#[test]
fn a_non_finite_operand_or_result_is_a_deferred_fault_naming_the_op() {
    let [a, l, dt, gy] = decay_operands(6, 4, 110);
    let clean = |g: &WgpuBackend| [&a, &l, &dt, &gy].map(|t| g.upload(t).unwrap());

    faults("nan sigmoid x", "sigmoid_forward", |g| {
        g.sigmoid_forward(&poisoned(g, &[6, 4], 1, 3, f32::NAN))
    });
    // A saturating sigmoid maps an infinity to a finite 1: the input is
    // refused all the same, as the CPU refuses it.
    faults("inf sigmoid x", "sigmoid_forward", |g| {
        g.sigmoid_forward(&poisoned(g, &[6, 4], 1, 3, f32::INFINITY))
    });
    faults("inf sigmoid gy", "sigmoid_backward", |g| {
        let [x, ..] = clean(g);
        g.sigmoid_backward(&x, &poisoned(g, &[6, 4], 2, 0, f32::INFINITY))
    });
    faults("nan decay a", "gdn_log_decay_forward", |g| {
        let [_, l, dt, _] = clean(g);
        g.gdn_log_decay_forward(&poisoned(g, &[6, 4], 3, 5, f32::NAN), &l, &dt)
    });
    faults("nan decay a_log", "gdn_log_decay_forward", |g| {
        let [a, _, dt, _] = clean(g);
        g.gdn_log_decay_forward(&a, &poisoned(g, &[4], 4, 1, f32::NAN), &dt)
    });
    // exp(a_log) overflows: finite inputs, a non-finite result.
    faults("decay overflow", "gdn_log_decay_forward", |g| {
        let [a, _, dt, _] = clean(g);
        g.gdn_log_decay_forward(&a, &g.upload(&ht(&[100.0; 4], &[4])).unwrap(), &dt)
    });
    faults("inf decay gy", "gdn_log_decay_backward", |g| {
        let [a, l, dt, _] = clean(g);
        g.gdn_log_decay_backward(&a, &l, &dt, &poisoned(g, &[6, 4], 5, 5, f32::INFINITY))
    });
    faults("nan sigmoid_backward input", "sigmoid_backward", |g| {
        let [_, _, _, gy] = clean(g);
        g.sigmoid_backward(&poisoned(g, &[6, 4], 7, 2, f32::NAN), &gy)
    });
    // exp(a_log) overflows in the backward too: finite operands, an infinite rate.
    faults("decay backward overflow", "gdn_log_decay_backward", |g| {
        let [a, _, dt, gy] = clean(g);
        g.gdn_log_decay_backward(&a, &g.upload(&ht(&[100.0; 4], &[4])).unwrap(), &dt, &gy)
    });
    // Finite terms whose column sums overflow: x = -0.85 gives da and gy * g
    // near 1e38 each, and eight rows add past f32::MAX, which only the column
    // sum's own check (col_finish) sees.
    faults("decay column sum overflow", "gdn_log_decay_backward", |g| {
        let put = |v: &[f32], s: &[usize]| g.upload(&ht(v, s)).unwrap();
        g.gdn_log_decay_backward(
            &put(&[0.0; 8], &[8, 1]),
            &put(&[0.0], &[1]),
            &put(&[-0.85], &[1]),
            &put(&[3.0e38; 8], &[8, 1]),
        )
    });
    faults("nan decay dt_bias", "gdn_log_decay_backward", |g| {
        let [a, l, _, gy] = clean(g);
        g.gdn_log_decay_backward(&a, &l, &poisoned(g, &[4], 6, 2, f32::NAN), &gy)
    });
}

#[test]
fn a_refused_call_records_nothing() {
    let g = fresh();
    g.sync().unwrap();
    let a = g.upload(&ht(&data(1, 6), &[2, 3])).unwrap();
    let h = g.upload(&ht(&data(2, 3), &[3])).unwrap();
    let short = g.upload(&ht(&data(3, 2), &[2])).unwrap();
    let live = g.budget().live_bytes().unwrap();
    assert!(matches!(
        g.gdn_log_decay_forward(&a, &short, &h),
        Err(OjasError::Shape {
            op: "gdn_log_decay_forward",
            ..
        })
    ));
    assert!(matches!(
        g.sigmoid_backward(&a, &h),
        Err(OjasError::Shape {
            op: "sigmoid_backward",
            ..
        })
    ));
    assert!(g.sync().is_ok());
    assert_eq!(
        g.budget().live_bytes().unwrap(),
        live,
        "a refusal charges nothing"
    );
}

/// `t` as a view at `lead` elements into a larger buffer: a byte offset that
/// is 4-byte aligned but, for `lead` of 3, not a multiple of the device's
/// storage-offset alignment (the operand is compacted), and for 64 (256 bytes)
/// one the device may bind in place. The words before and after are NaN.
fn offset_view(g: &WgpuBackend, t: &Tensor, lead: usize) -> Tensor {
    let mut v = vec![f32::NAN; lead];
    v.extend(vals(t));
    v.extend([f32::NAN; 8]);
    let parent = g.upload(&ht(&v, &[v.len()])).unwrap();
    let shape = t.shape().to_vec();
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    parent.view(&shape, &strides, 4 * lead).unwrap()
}

#[test]
fn operands_at_nonzero_byte_offsets_give_the_same_bits() {
    let g = fresh();
    g.sync().unwrap();
    let ops = decay_operands(37, 16, 120);
    let [a, l, dt, gy] = &ops;
    let dense = [a, l, dt, gy].map(|t| g.upload(t).unwrap());
    let run = |[a, l, dt, gy]: &[Tensor; 4]| {
        let y = g.gdn_log_decay_forward(a, l, dt).unwrap();
        let grad = g.gdn_log_decay_backward(a, l, dt, gy).unwrap();
        let s = g.sigmoid_forward(a).unwrap();
        let sg = g.sigmoid_backward(a, gy).unwrap();
        [y, grad.input, grad.a_log, grad.dt_bias, s, sg]
            .map(|t| dl(&g, &t).iter().map(|v| v.to_bits()).collect::<Vec<u32>>())
    };
    let want = run(&dense);
    for lead in [3usize, 64] {
        let shifted = [
            offset_view(&g, a, lead),
            offset_view(&g, l, lead + 1),
            offset_view(&g, dt, lead + 2),
            offset_view(&g, gy, lead + 3),
        ];
        assert_eq!(run(&shifted), want, "lead {lead}");
    }
    g.sync().expect("a view's neighbours were read");
}

/// `a + dt_bias` in [-6.4, 20.4): the whole range between the small regime
/// above and the threshold at 20 (both sides of it), per element.
#[test]
fn gdn_log_decay_is_accurate_per_element_across_softplus_range() {
    let (rows, heads) = (64, 16);
    let a = ht(&spread(75, rows * heads, 13.0, 9.0), &[rows, heads]);
    let l = ht(&data(76, heads), &[heads]);
    let dt = ht(&spread(77, heads, 0.4, -2.0), &[heads]);
    let gy = ht(&data(78, rows * heads), &[rows, heads]);
    let g = gpu();
    let [ad, ld, dtd, gd] = [&a, &l, &dt, &gy].map(up);
    let y = down(&g.gdn_log_decay_forward(&ad, &ld, &dtd).unwrap());
    let grad = g.gdn_log_decay_backward(&ad, &ld, &dtd, &gd).unwrap();
    let r = decay64(&vals(&a), &vals(&l), &vals(&dt), &vals(&gy));
    assert_close("g per element", &y, &r.g, 0.0, 5.0e-5);
    assert_close("da per element", &down(&grad.input), &r.da, 0.0, 5.0e-5);
}

// ---- Qwen3.5 hybrid layer, stage 2: conv1d + SiLU, gated RMSNorm, partial RoPE.

const EPS: f32 = 1.0e-6;

fn rnd(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    ht(&spread(seed, shape.iter().product(), scale, 0.0), shape)
}

fn silu64(a: f64) -> f64 {
    a * sig(a)
}

fn slope64(a: f64) -> f64 {
    let s = sig(a);
    s * (1.0 + a * (1.0 - s))
}

/// Qwen3.5's text-only MRoPE tables: interleaved sections.
fn qwen_tables(time: usize, rotary: usize) -> (Tensor, Tensor) {
    let half = rotary / 2;
    let section = MropeSection {
        section: [half - 2 * (half / 3), half / 3, half / 3],
        interleaved: true,
    };
    mrope_text_tables(5, time, section, rotary, 1e7, &Budget::new(1 << 30)).unwrap()
}

struct Conv64 {
    y: Vec<f64>,
    gx: Vec<f64>,
    gw: Vec<f64>,
}

#[allow(clippy::needless_range_loop)]
fn conv64(dims: [usize; 4], x: &[f32], w: &[f32], gy: &[f32]) -> Conv64 {
    let [batch, time, ch, k] = dims;
    let at = |b: usize, t: usize, c: usize| (b * time + t) * ch + c;
    let mut pre = vec![0.0f64; x.len()];
    for b in 0..batch {
        for t in 0..time {
            for c in 0..ch {
                for j in 0..k {
                    if t + j + 1 >= k {
                        let src = t + j + 1 - k;
                        pre[at(b, t, c)] += f64::from(w[c * k + j]) * f64::from(x[at(b, src, c)]);
                    }
                }
            }
        }
    }
    let da: Vec<f64> = pre
        .iter()
        .zip(gy)
        .map(|(&p, &g)| f64::from(g) * slope64(p))
        .collect();
    let mut out = Conv64 {
        y: pre.iter().map(|&p| silu64(p)).collect(),
        gx: vec![0.0; x.len()],
        gw: vec![0.0; ch * k],
    };
    for b in 0..batch {
        for s in 0..time {
            for c in 0..ch {
                for j in 0..k {
                    let t = s + k - 1 - j;
                    if t < time {
                        out.gx[at(b, s, c)] += f64::from(w[c * k + j]) * da[at(b, t, c)];
                    }
                    if s + j + 1 >= k {
                        let src = s + j + 1 - k;
                        out.gw[c * k + j] += da[at(b, s, c)] * f64::from(x[at(b, src, c)]);
                    }
                }
            }
        }
    }
    out
}

#[test]
fn conv1d_matches_cpu_and_f64_forward_and_backward() {
    let (g, c) = (gpu(), cpu());
    // T below, at and above the width; Qwen3.5's width 4; the widths Metal
    // refuses (1 and 9) run here; more rows than a workgroup.
    for (i, &(b, t, ch, k)) in [
        (1, 1, 3, 4),
        (1, 3, 5, 4),
        (2, 17, 5, 4),
        (2, 3, 7, 2),
        (1, 9, 4, 8),
        (1, 5, 3, 1),
        (1, 12, 3, 9),
        (2, 300, 64, 4),
    ]
    .iter()
    .enumerate()
    {
        let seed = 10 * i as u64;
        let x = rnd(&[b, t, ch], seed, 2.0);
        let w = rnd(&[ch, k], seed + 1, 1.0);
        let gy = rnd(&[b, t, ch], seed + 2, 1.0);
        let what = format!("conv [{b}, {t}, {ch}] k {k}");
        let [xd, wd, gd] = [&x, &w, &gy].map(up);
        let y = down(&g.causal_conv1d_silu_forward(&xd, &wd).unwrap());
        let (gx, gw) = g.causal_conv1d_silu_backward(&xd, &wd, &gd).unwrap();
        let (gx, gw) = (down(&gx), down(&gw));
        tight(
            &format!("{what} y vs cpu"),
            &y,
            &c.causal_conv1d_silu_forward(&x, &w).unwrap(),
            BOUND,
        );
        let (wx, ww) = c.causal_conv1d_silu_backward(&x, &w, &gy).unwrap();
        tight(&format!("{what} dx vs cpu"), &gx, &wx, BOUND);
        tight(&format!("{what} dw vs cpu"), &gw, &ww, BOUND);
        let r = conv64([b, t, ch, k], &vals(&x), &vals(&w), &vals(&gy));
        assert_normwise(&format!("{what} y vs f64"), &y, &r.y, F64_ELEMENTWISE);
        assert_normwise(&format!("{what} dx vs f64"), &gx, &r.gx, F64_ELEMENTWISE);
        assert_normwise(&format!("{what} dw vs f64"), &gw, &r.gw, F64_REDUCED);
    }
}

struct Gated64 {
    y: Vec<f64>,
    dx: Vec<f64>,
    dz: Vec<f64>,
    dw: Vec<f64>,
}

#[allow(clippy::needless_range_loop)]
fn gated64(dim: usize, x: &[f32], z: &[f32], w: &[f32], gy: &[f32]) -> Gated64 {
    let mut out = Gated64 {
        y: vec![0.0; x.len()],
        dx: vec![0.0; x.len()],
        dz: vec![0.0; x.len()],
        dw: vec![0.0; dim],
    };
    for row in 0..x.len() / dim {
        let span = row * dim..(row + 1) * dim;
        let xs = &x[span.clone()];
        let mean_sq: f64 =
            xs.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64;
        let r = 1.0 / (mean_sq + f64::from(EPS)).sqrt();
        let mut dot = 0.0;
        for c in 0..dim {
            let (xv, zv, wv, gv) = (
                f64::from(xs[c]),
                f64::from(z[row * dim + c]),
                f64::from(w[c]),
                f64::from(gy[row * dim + c]),
            );
            out.y[row * dim + c] = wv * (xv * r) * silu64(zv);
            dot += gv * wv * silu64(zv) * (xv * r);
        }
        let mean = dot / dim as f64;
        for c in 0..dim {
            let (xv, zv, wv, gv) = (
                f64::from(xs[c]),
                f64::from(z[row * dim + c]),
                f64::from(w[c]),
                f64::from(gy[row * dim + c]),
            );
            let n = xv * r;
            out.dx[row * dim + c] = r * (gv * wv * silu64(zv) - n * mean);
            out.dz[row * dim + c] = gv * wv * n * slope64(zv);
            out.dw[c] += gv * n * silu64(zv);
        }
    }
    out
}

#[test]
fn gated_rms_norm_matches_cpu_and_f64_forward_and_backward() {
    let (g, c) = (gpu(), cpu());
    // Qwen3.5's head of 128, an odd row, a leading-axis stack, more rows than
    // one column-sum chunk (64), rows wider than one 256-lane pass (513, 700)
    // and one row of width 1.
    for (i, shape) in [
        vec![3, 128],
        vec![4, 7],
        vec![2, 5, 4, 64],
        vec![70, 128],
        vec![2, 512],
        vec![2, 513],
        vec![3, 700],
        vec![5, 1],
    ]
    .iter()
    .enumerate()
    {
        let seed = 100 + 10 * i as u64;
        let dim = shape[shape.len() - 1];
        // At width 1, n = x * rstd is about sign(x) and dx = rstd * dn * (1 - n^2)
        // cancels with condition number about x^2 / eps; no f32 evaluation (the
        // CPU's included, 230x off its own f64 check) meets a relative bound
        // for x of order 1. x of order sqrt(eps) = 1e-3 makes x^2 / eps O(1),
        // so the row keeps its width and every bound stays as it is.
        let x_scale = if dim == 1 { 2.0e-3 } else { 2.0 };
        let x = rnd(shape, seed, x_scale);
        let z = rnd(shape, seed + 1, 2.0);
        let w = ht(&spread(seed + 2, dim, 0.5, 1.0), &[dim]);
        let gy = rnd(shape, seed + 3, 1.0);
        let what = format!("gated {shape:?}");
        let [xd, zd, wd, gd] = [&x, &z, &w, &gy].map(up);
        let y = down(&g.gated_rms_norm_forward(&xd, &zd, &wd, EPS).unwrap());
        let grad = g.gated_rms_norm_backward(&xd, &zd, &wd, &gd, EPS).unwrap();
        let (dx, dz, dw) = (down(&grad.input), down(&grad.gate), down(&grad.weight));
        let want_y = c.gated_rms_norm_forward(&x, &z, &w, EPS).unwrap();
        tight(&format!("{what} y vs cpu"), &y, &want_y, BOUND);
        let want = c.gated_rms_norm_backward(&x, &z, &w, &gy, EPS).unwrap();
        tight(&format!("{what} dx vs cpu"), &dx, &want.input, BOUND);
        tight(&format!("{what} dz vs cpu"), &dz, &want.gate, BOUND);
        tight(&format!("{what} dw vs cpu"), &dw, &want.weight, BOUND);
        let r = gated64(dim, &vals(&x), &vals(&z), &vals(&w), &vals(&gy));
        assert_normwise(&format!("{what} y vs f64"), &y, &r.y, F64_ELEMENTWISE);
        assert_normwise(&format!("{what} dx vs f64"), &dx, &r.dx, F64_ELEMENTWISE);
        assert_normwise(&format!("{what} dz vs f64"), &dz, &r.dz, F64_ELEMENTWISE);
        assert_normwise(&format!("{what} dw vs f64"), &dw, &r.dw, F64_REDUCED);
    }
}

#[test]
fn rope_partial_matches_cpu_both_ways_and_copies_the_tail() {
    let (g, c) = (gpu(), cpu());
    // Qwen3.5's 64 of 256, a two-value turn, and the whole head.
    for (i, &(b, t, h, d, r)) in [(2, 5, 3, 256, 64), (1, 4, 2, 6, 2), (2, 3, 2, 8, 8)]
        .iter()
        .enumerate()
    {
        let x = rnd(&[b, t, h, d], 200 + 10 * i as u64, 2.0);
        let (cos, sin) = qwen_tables(t, r);
        let what = format!("rope [{b}, {t}, {h}, {d}] r {r}");
        let [xd, cd, sd] = [&x, &cos, &sin].map(up);
        let y = down(&g.rope_partial_forward(&xd, &cd, &sd).unwrap());
        let yb = down(&g.rope_partial_backward(&xd, &cd, &sd).unwrap());
        tight(
            &format!("{what} fwd"),
            &y,
            &c.rope_partial_forward(&x, &cos, &sin).unwrap(),
            1.0e-6,
        );
        tight(
            &format!("{what} bwd"),
            &yb,
            &c.rope_partial_backward(&x, &cos, &sin).unwrap(),
            1.0e-6,
        );
        // The copied tail is the input's bits, both ways.
        let xv = vals(&x);
        for out in [&y, &yb] {
            for row in 0..b * t * h {
                let tail = row * d + r..(row + 1) * d;
                assert!(
                    out[tail.clone()]
                        .iter()
                        .zip(&xv[tail])
                        .all(|(a, e)| a.to_bits() == e.to_bits()),
                    "{what}: row {row} tail is not the input"
                );
            }
        }
    }
}

/// Over the whole head the op is the backend's half-split RoPE.
#[test]
fn rope_partial_over_the_whole_head_is_rope_half_split() {
    let g = gpu();
    let (b, t, h, d) = (2, 5, 3, 16);
    let x = up(&rnd(&[b, t, h, d], 7, 2.0));
    let (cos, sin) = qwen_tables(t, d);
    let (cos, sin) = (up(&cos), up(&sin));
    let a = down(&g.rope_partial_forward(&x, &cos, &sin).unwrap());
    let e = g.rope_half_split_forward(&x, &cos, &sin).unwrap();
    let ab = down(&g.rope_partial_backward(&x, &cos, &sin).unwrap());
    let eb = g.rope_half_split_backward(&x, &cos, &sin).unwrap();
    assert_normwise("forward", &a, &down(&e), 1.0e-6);
    assert_normwise("backward", &ab, &down(&eb), 1.0e-6);
}

#[test]
fn conv1d_gated_rms_and_rope_faults_are_deferred_and_name_the_op() {
    let ok_x =
        |g: &WgpuBackend, shape: &[usize], seed: u64| g.upload(&rnd(shape, seed, 1.0)).unwrap();
    faults("conv nan x", "causal_conv1d_silu_forward", |g| {
        g.causal_conv1d_silu_forward(
            &poisoned(g, &[1, 5, 3], 1, 4, f32::NAN),
            &ok_x(g, &[3, 4], 2),
        )
    });
    faults("conv inf weight", "causal_conv1d_silu_forward", |g| {
        g.causal_conv1d_silu_forward(
            &ok_x(g, &[1, 5, 3], 3),
            &poisoned(g, &[3, 4], 4, 5, f32::INFINITY),
        )
    });
    // Finite operands, a non-finite pre-activation.
    faults("conv overflow", "causal_conv1d_silu_forward", |g| {
        let big = |shape: &[usize]| {
            g.upload(&ht(&vec![3.0e38; shape.iter().product()], shape))
                .unwrap()
        };
        g.causal_conv1d_silu_forward(&big(&[1, 4, 2]), &big(&[2, 3]))
    });
    faults("conv backward nan gy", "causal_conv1d_silu_backward", |g| {
        g.causal_conv1d_silu_backward(
            &ok_x(g, &[1, 5, 3], 5),
            &ok_x(g, &[3, 4], 6),
            &poisoned(g, &[1, 5, 3], 7, 2, f32::NAN),
        )
    });
    faults("gated nan x", "gated_rms_norm_forward", |g| {
        g.gated_rms_norm_forward(
            &poisoned(g, &[3, 8], 8, 9, f32::NAN),
            &ok_x(g, &[3, 8], 9),
            &ok_x(g, &[8], 10),
            EPS,
        )
    });
    faults("gated inf gate", "gated_rms_norm_forward", |g| {
        g.gated_rms_norm_forward(
            &ok_x(g, &[3, 8], 11),
            &poisoned(g, &[3, 8], 12, 0, f32::INFINITY),
            &ok_x(g, &[8], 13),
            EPS,
        )
    });
    // A negative eps larger than the mean square: the denominator is not
    // positive, which the CPU refuses.
    faults("gated denominator", "gated_rms_norm_forward", |g| {
        g.gated_rms_norm_forward(
            &ok_x(g, &[3, 8], 14),
            &ok_x(g, &[3, 8], 15),
            &ok_x(g, &[8], 16),
            -10.0,
        )
    });
    faults("gated backward nan gy", "gated_rms_norm_backward", |g| {
        g.gated_rms_norm_backward(
            &ok_x(g, &[3, 8], 17),
            &ok_x(g, &[3, 8], 18),
            &ok_x(g, &[8], 19),
            &poisoned(g, &[3, 8], 20, 5, f32::NAN),
            EPS,
        )
    });
    let tables = |g: &WgpuBackend| {
        let (cos, sin) = qwen_tables(3, 4);
        [g.upload(&cos).unwrap(), g.upload(&sin).unwrap()]
    };
    faults("rope nan x", "rope_partial_forward", |g| {
        let [cos, sin] = tables(g);
        g.rope_partial_forward(&poisoned(g, &[1, 3, 2, 8], 21, 40, f32::NAN), &cos, &sin)
    });
    faults("rope nan table", "rope_partial_forward", |g| {
        let [_, sin] = tables(g);
        g.rope_partial_forward(
            &ok_x(g, &[1, 3, 2, 8], 22),
            &poisoned(g, &[3, 4], 23, 7, f32::NAN),
            &sin,
        )
    });
    faults("rope backward inf gy", "rope_partial_backward", |g| {
        let [cos, sin] = tables(g);
        g.rope_partial_backward(
            &poisoned(g, &[1, 3, 2, 8], 24, 3, f32::INFINITY),
            &cos,
            &sin,
        )
    });
}

/// Spare workgroups for the stage-2 ops under `capped(2)`: operands padded
/// with poison, sizes on group boundaries, values held to the CPU.
#[test]
fn hybrid_layer_ops_leave_spare_workgroups_inert() {
    let g = capped(2);
    let c = cpu();
    // conv: B * T * C = 4 * t lanes, 252 to 516 around the 256 and 512 edges.
    for t in [63usize, 64, 65, 127, 128, 129] {
        let (x, w, gy) = (
            rnd(&[1, t, 4], 300, 2.0),
            rnd(&[4, 3], 301, 1.0),
            rnd(&[1, t, 4], 302, 1.0),
        );
        let [xd, wd, gd] = [&x, &w, &gy].map(|v| padded(&g, v));
        let what = format!("conv t {t}");
        tight(
            &format!("{what} y"),
            &dl(&g, &g.causal_conv1d_silu_forward(&xd, &wd).unwrap()),
            &c.causal_conv1d_silu_forward(&x, &w).unwrap(),
            BOUND,
        );
        let (gx, gw) = g.causal_conv1d_silu_backward(&xd, &wd, &gd).unwrap();
        let (wx, ww) = c.causal_conv1d_silu_backward(&x, &w, &gy).unwrap();
        tight(&format!("{what} dx"), &dl(&g, &gx), &wx, BOUND);
        tight(&format!("{what} dw"), &dl(&g, &gw), &ww, BOUND);
    }
    // gated: one workgroup a row, up to four rows under the cap.
    for (rows, dim) in [(1usize, 5usize), (2, 5), (3, 300), (4, 5)] {
        let shape = [rows, dim];
        let (x, z, gy) = (
            rnd(&shape, 310, 2.0),
            rnd(&shape, 311, 2.0),
            rnd(&shape, 312, 1.0),
        );
        let w = ht(&spread(313, dim, 0.5, 1.0), &[dim]);
        let [xd, zd, gd] = [&x, &z, &gy].map(|v| padded(&g, v));
        let wd = padded(&g, &w);
        let what = format!("gated {shape:?}");
        tight(
            &format!("{what} y"),
            &dl(&g, &g.gated_rms_norm_forward(&xd, &zd, &wd, EPS).unwrap()),
            &c.gated_rms_norm_forward(&x, &z, &w, EPS).unwrap(),
            BOUND,
        );
        let got = g.gated_rms_norm_backward(&xd, &zd, &wd, &gd, EPS).unwrap();
        let want = c.gated_rms_norm_backward(&x, &z, &w, &gy, EPS).unwrap();
        tight(
            &format!("{what} dx"),
            &dl(&g, &got.input),
            &want.input,
            BOUND,
        );
        tight(&format!("{what} dz"), &dl(&g, &got.gate), &want.gate, BOUND);
        tight(
            &format!("{what} dw"),
            &dl(&g, &got.weight),
            &want.weight,
            BOUND,
        );
    }
    // rope: 32 * t lanes (dim 8, 4 heads), rotary 4, so a tail is copied.
    for t in [7usize, 8, 9, 15, 16, 17, 31, 32] {
        let x = rnd(&[1, t, 4, 8], 320, 2.0);
        let (cos, sin) = qwen_tables(t, 4);
        let [xd, cd, sd] = [&x, &cos, &sin].map(|v| padded(&g, v));
        tight(
            &format!("rope t {t} fwd"),
            &dl(&g, &g.rope_partial_forward(&xd, &cd, &sd).unwrap()),
            &c.rope_partial_forward(&x, &cos, &sin).unwrap(),
            1.0e-6,
        );
        tight(
            &format!("rope t {t} bwd"),
            &dl(&g, &g.rope_partial_backward(&xd, &cd, &sd).unwrap()),
            &c.rope_partial_backward(&x, &cos, &sin).unwrap(),
            1.0e-6,
        );
    }
}

/// The stage-2 ops on views at non-zero byte offsets (3 elements: compacted;
/// 64: bound in place) give the dense run's bits.
#[test]
fn hybrid_layer_operands_at_nonzero_byte_offsets_give_the_same_bits() {
    let g = fresh();
    g.sync().unwrap();
    let (x, w, gy) = (
        rnd(&[2, 9, 6], 400, 2.0),
        rnd(&[6, 4], 401, 1.0),
        rnd(&[2, 9, 6], 402, 1.0),
    );
    let (gx_, gz, gv, gwt) = (
        rnd(&[5, 6], 403, 2.0),
        rnd(&[5, 6], 404, 2.0),
        rnd(&[5, 6], 405, 1.0),
        ht(&spread(406, 6, 0.5, 1.0), &[6]),
    );
    let rx = rnd(&[1, 3, 2, 8], 407, 2.0);
    let (cos, sin) = qwen_tables(3, 4);
    let run = |[x, w, gy, a, b, c, d, rx, cos, sin]: &[Tensor; 10]| {
        let y = g.causal_conv1d_silu_forward(x, w).unwrap();
        let (cx, cw) = g.causal_conv1d_silu_backward(x, w, gy).unwrap();
        let n = g.gated_rms_norm_forward(a, b, d, EPS).unwrap();
        let gr = g.gated_rms_norm_backward(a, b, d, c, EPS).unwrap();
        let rf = g.rope_partial_forward(rx, cos, sin).unwrap();
        let rb = g.rope_partial_backward(rx, cos, sin).unwrap();
        [y, cx, cw, n, gr.input, gr.gate, gr.weight, rf, rb]
            .map(|t| dl(&g, &t).iter().map(|v| v.to_bits()).collect::<Vec<u32>>())
    };
    let host_ops = [&x, &w, &gy, &gx_, &gz, &gv, &gwt, &rx, &cos, &sin];
    let dense = host_ops.map(|t| g.upload(t).unwrap());
    let want = run(&dense);
    for lead in [3usize, 64] {
        let shifted = host_ops.map(|t| offset_view(&g, t, lead));
        assert_eq!(run(&shifted), want, "lead {lead}");
    }
    g.sync().expect("a view's neighbours were read");
}

/// Opus's worked example. One row, x = [2, .1, .1, .1], gy = [0, 1e38, 0, 0],
/// z = 5, w = 0.01: the CPU forms (gy * n) * silu(z) = 4.95e37 and every
/// output is finite, but gy * silu(z) alone is 4.97e38, past f32::MAX. The
/// weight gradient must be the CPU's term, so the call is Ok and matches.
#[test]
fn gated_rms_backward_does_not_fault_on_an_intermediate_the_cpu_never_forms() {
    let g = fresh();
    g.sync().unwrap();
    let c = cpu();
    let x = ht(&[2.0, 0.1, 0.1, 0.1], &[1, 4]);
    let z = ht(&[5.0; 4], &[1, 4]);
    let w = ht(&[0.01; 4], &[4]);
    let gy = ht(&[0.0, 1.0e38, 0.0, 0.0], &[1, 4]);
    let want = c.gated_rms_norm_backward(&x, &z, &w, &gy, EPS).unwrap();
    let [xd, zd, wd, gd] = [&x, &z, &w, &gy].map(|t| g.upload(t).unwrap());
    let got = g.gated_rms_norm_backward(&xd, &zd, &wd, &gd, EPS).unwrap();
    tight("dx", &dl(&g, &got.input), &want.input, BOUND);
    tight("dz", &dl(&g, &got.gate), &want.gate, BOUND);
    tight("dw", &dl(&g, &got.weight), &want.weight, BOUND);
    g.sync().expect("no fault: every CPU output is finite");
}

/// Both table halves independent (mrope_text_tables makes them equal), so a
/// swapped cos or sin read between the halves changes the result.
#[test]
fn rope_partial_matches_cpu_with_tables_whose_halves_differ() {
    let (g, c) = (gpu(), cpu());
    for (i, &(b, t, h, d, r)) in [(2, 5, 3, 16, 8), (1, 4, 2, 6, 6), (1, 3, 2, 10, 4)]
        .iter()
        .enumerate()
    {
        let seed = 500 + 10 * i as u64;
        let x = rnd(&[b, t, h, d], seed, 2.0);
        let (cos, sin) = (rnd(&[t, r], seed + 1, 1.0), rnd(&[t, r], seed + 2, 1.0));
        let [xd, cd, sd] = [&x, &cos, &sin].map(up);
        let what = format!("rope random tables [{b}, {t}, {h}, {d}] r {r}");
        tight(
            &format!("{what} fwd"),
            &down(&g.rope_partial_forward(&xd, &cd, &sd).unwrap()),
            &c.rope_partial_forward(&x, &cos, &sin).unwrap(),
            1.0e-6,
        );
        tight(
            &format!("{what} bwd"),
            &down(&g.rope_partial_backward(&xd, &cd, &sd).unwrap()),
            &c.rope_partial_backward(&x, &cos, &sin).unwrap(),
            1.0e-6,
        );
    }
}

/// Fault paths the kernels report: sums that overflow with finite terms, a sum
/// of squares that overflows, a NaN weight, and table entries one lane reads.
#[test]
fn conv1d_gated_rms_and_rope_sum_overflow_and_table_faults() {
    // dw: da = 5e18 (w = 0 so pre = 0, slope 1/2), x = 3e19, terms 1.5e38,
    // eight of them past f32::MAX; gx = 0 * da stays finite.
    faults("conv dw sum overflow", "causal_conv1d_silu_backward", |g| {
        let put = |v: &[f32], s: &[usize]| g.upload(&ht(v, s)).unwrap();
        g.causal_conv1d_silu_backward(
            &put(&[3.0e19; 8], &[1, 8, 1]),
            &put(&[0.0], &[1, 1]),
            &put(&[1.0e19; 8], &[1, 8, 1]),
        )
    });
    // dweight: n = 1, silu(10) about 10, gy = 1e37: eight 1e38 terms sum past
    // f32::MAX; dx and dz stay finite.
    faults(
        "gated dweight sum overflow",
        "gated_rms_norm_backward",
        |g| {
            let put = |v: &[f32], s: &[usize]| g.upload(&ht(v, s)).unwrap();
            g.gated_rms_norm_backward(
                &put(&[1.0; 8], &[8, 1]),
                &put(&[10.0; 8], &[8, 1]),
                &put(&[1.0], &[1]),
                &put(&[1.0e37; 8], &[8, 1]),
                EPS,
            )
        },
    );
    // x of 1e20: the sum of squares is infinite, which the CPU refuses.
    faults(
        "gated sum of squares overflow",
        "gated_rms_norm_forward",
        |g| {
            let put = |v: &[f32], s: &[usize]| g.upload(&ht(v, s)).unwrap();
            g.gated_rms_norm_forward(
                &put(&[1.0e20; 8], &[2, 4]),
                &put(&[1.0; 8], &[2, 4]),
                &put(&[1.0; 4], &[4]),
                EPS,
            )
        },
    );
    faults("gated nan weight", "gated_rms_norm_forward", |g| {
        let put = |v: &[f32], s: &[usize]| g.upload(&ht(v, s)).unwrap();
        g.gated_rms_norm_forward(
            &put(&[0.5; 8], &[2, 4]),
            &put(&[1.0; 8], &[2, 4]),
            &poisoned(g, &[4], 30, 2, f32::NAN),
            EPS,
        )
    });
    let tables = |g: &WgpuBackend| {
        let (cos, sin) = qwen_tables(3, 4);
        [g.upload(&cos).unwrap(), g.upload(&sin).unwrap()]
    };
    let x = |g: &WgpuBackend| g.upload(&rnd(&[1, 3, 2, 8], 31, 1.0)).unwrap();
    faults("rope nan sin entry", "rope_partial_backward", |g| {
        let [cos, _] = tables(g);
        g.rope_partial_backward(&x(g), &cos, &poisoned(g, &[3, 4], 32, 5, f32::NAN))
    });
    // cos[0, 0] is read by the lower-half lane of every row at t = 0 only.
    faults("rope nan cos entry", "rope_partial_forward", |g| {
        let [_, sin] = tables(g);
        g.rope_partial_forward(&x(g), &poisoned(g, &[3, 4], 33, 0, f32::NAN), &sin)
    });
}

/// Partial RoPE in f64: the leading `rotary` of each head turn as the
/// half-split rotation (pairs `p`, `p + rotary / 2`), the rest copy. `dims`
/// is [B, T, H, D]; the tables are [T, rotary].
fn rope64(
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    dims: [usize; 4],
    rotary: usize,
    back: bool,
) -> Vec<f64> {
    let [_, t, heads, d] = dims;
    let half = rotary / 2;
    let mut out: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    for row in 0..x.len() / d {
        let at = ((row / heads) % t) * rotary;
        for col in 0..half {
            let (a, b) = (
                f64::from(x[row * d + col]),
                f64::from(x[row * d + col + half]),
            );
            let (c1, s1) = (f64::from(cos[at + col]), f64::from(sin[at + col]));
            let (c2, s2) = (
                f64::from(cos[at + col + half]),
                f64::from(sin[at + col + half]),
            );
            if back {
                out[row * d + col] = a * c1 + b * s2;
                out[row * d + col + half] = -a * s1 + b * c2;
            } else {
                out[row * d + col] = a * c1 - b * s1;
                out[row * d + col + half] = b * c2 + a * s2;
            }
        }
    }
    out
}

/// Both directions against the f64 closed form, with independent random
/// tables (so a swapped half or a wrong sign cannot pass) and Qwen's 64 of 256.
#[test]
fn rope_partial_matches_f64_both_ways() {
    let g = gpu();
    for (i, &(b, t, h, d, r)) in [
        (2, 5, 3, 16, 8),
        (1, 4, 2, 6, 6),
        (1, 3, 2, 10, 4),
        (2, 5, 3, 256, 64),
    ]
    .iter()
    .enumerate()
    {
        let seed = 600 + 10 * i as u64;
        let x = rnd(&[b, t, h, d], seed, 2.0);
        let (cos, sin) = (rnd(&[t, r], seed + 1, 1.0), rnd(&[t, r], seed + 2, 1.0));
        let [xd, cd, sd] = [&x, &cos, &sin].map(up);
        let what = format!("rope f64 [{b}, {t}, {h}, {d}] r {r}");
        for back in [false, true] {
            let got = if back {
                g.rope_partial_backward(&xd, &cd, &sd)
            } else {
                g.rope_partial_forward(&xd, &cd, &sd)
            };
            let want = rope64(&vals(&x), &vals(&cos), &vals(&sin), [b, t, h, d], r, back);
            assert_normwise(
                &format!("{what} back {back}"),
                &down(&got.unwrap()),
                &want,
                1.0e-6,
            );
        }
    }
}

#[test]
fn stateful_conv1d_matches_uncached_and_cpu_across_prefill_and_decode() {
    let (g, c) = (gpu(), cpu());
    for (i, &(b, t, ch, k)) in [(1, 9, 5, 4), (2, 7, 16, 4), (1, 6, 8, 2)]
        .iter()
        .enumerate()
    {
        let seed = 700 + 10 * i as u64;
        let x = rnd(&[b, t, ch], seed, 2.0);
        let w = rnd(&[ch, k], seed + 1, 1.0);
        let x_vals = vals(&x);
        let want_uncached = c.causal_conv1d_silu_forward(&x, &w).unwrap();
        let wd = up(&w);
        let mut st_g = up(&ht(&vec![0.0; b * (k - 1) * ch], &[b, k - 1, ch]));
        let mut st_c = ht(&vec![0.0; b * (k - 1) * ch], &[b, k - 1, ch]);

        let splits = [3usize, 1, 1, t - 5];
        let mut out_g = vec![0.0f32; b * t * ch];
        let mut offset = 0usize;
        for &len in &splits {
            let mut chunk = vec![0.0f32; b * len * ch];
            for bi in 0..b {
                for ti in 0..len {
                    let s = (bi * t + offset + ti) * ch;
                    let d = (bi * len + ti) * ch;
                    chunk[d..d + ch].copy_from_slice(&x_vals[s..s + ch]);
                }
            }
            let ct = ht(&chunk, &[b, len, ch]);
            let cd = up(&ct);
            let yc = c
                .causal_conv1d_silu_stateful_forward(&ct, &w, &mut st_c)
                .unwrap();
            let yg = g
                .causal_conv1d_silu_stateful_forward(&cd, &wd, &mut st_g)
                .unwrap();
            let yg_vals = down(&yg);
            tight(
                &format!("stateful conv [{b},{t},{ch}] k={k} len={len}"),
                &yg_vals,
                &yc,
                BOUND,
            );
            for bi in 0..b {
                for ti in 0..len {
                    let s = (bi * len + ti) * ch;
                    let d = (bi * t + offset + ti) * ch;
                    out_g[d..d + ch].copy_from_slice(&yg_vals[s..s + ch]);
                }
            }
            offset += len;
        }
        tight(
            &format!("stateful conv full [{b},{t},{ch}] k={k}"),
            &out_g,
            &want_uncached,
            BOUND,
        );
        tight(
            &format!("stateful conv state [{b},{t},{ch}] k={k}"),
            &down(&st_g),
            &st_c,
            BOUND,
        );
    }
}

#[test]
fn stateful_conv1d_refuses_bad_shapes_and_shared_state() {
    let g = gpu();
    let x = up(&rnd(&[1, 3, 4], 750, 1.0));
    let w = up(&rnd(&[4, 4], 751, 1.0));
    let mut bad_st = up(&rnd(&[1, 4, 4], 752, 1.0));
    assert!(matches!(
        g.causal_conv1d_silu_stateful_forward(&x, &w, &mut bad_st),
        Err(OjasError::Shape {
            op: "causal_conv1d_silu_stateful_forward",
            ..
        })
    ));
    let mut st = up(&rnd(&[1, 3, 4], 753, 1.0));
    let alias = st.clone();
    assert!(g
        .causal_conv1d_silu_stateful_forward(&x, &w, &mut st)
        .is_err());
    drop(alias);
    g.sync().unwrap();
}
