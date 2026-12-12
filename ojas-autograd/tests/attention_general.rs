//! `Tape::attention`: general attention (bidirectional, cross, grouped,
//! biased, key-length masked) against f64 central differences, with the
//! bias a differentiable input; a frozen bias takes no gradient; and a
//! checkpointed segment replays it bit for bit.

use ojas_autograd::{central_diff, gradients_match, Tape, Var};
use ojas_core::{Backend, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_test_support::vals::vals_f64 as vals;

const H: f64 = 1e-3;
const ATOL: f64 = 2e-3;
const RTOL: f64 = 2e-2;

fn cpu(numerics: Numerics) -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 24)).with_numerics(numerics)
}

fn f32t(budget: &Budget, data: &[f64], shape: &[usize]) -> Tensor {
    let f: Vec<f32> = data.iter().map(|&v| v as f32).collect();
    Tensor::from_f32(&f, shape, budget).unwrap()
}

#[derive(Clone, Copy)]
struct Shape {
    b: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    d: usize,
    /// `[Bb, Hb, Tqb]`.
    bias: [usize; 3],
    causal: bool,
    window: Option<usize>,
    /// `AttentionOpts::scale`; `None` is `1 / sqrt(D)`.
    scale: Option<f32>,
    /// `AttentionOpts::radius`: key `j` is visible to query `i` when
    /// `|i - j| <= radius`.
    radius: Option<usize>,
}

const CASES: [Shape; 5] = [
    // Cross-attention, grouped heads, a bias broadcast over the batch.
    Shape {
        b: 2,
        h: 2,
        hkv: 1,
        tq: 3,
        tk: 4,
        d: 2,
        bias: [1, 2, 3],
        causal: false,
        window: None,
        scale: None,
        radius: None,
    },
    // Bidirectional, a bias that broadcasts over heads and queries.
    Shape {
        b: 2,
        h: 2,
        hkv: 2,
        tq: 3,
        tk: 3,
        d: 2,
        bias: [2, 1, 1],
        causal: false,
        window: None,
        scale: None,
        radius: None,
    },
    // Causal prefill with a window.
    Shape {
        b: 1,
        h: 2,
        hkv: 2,
        tq: 3,
        tk: 5,
        d: 2,
        bias: [1, 1, 3],
        causal: true,
        window: Some(2),
        scale: None,
        radius: None,
    },
    // An EmbeddingGemma-like encoder call: scale 1, a symmetric band, grouped
    // heads and a ragged batch (batch row 0 has padding queries 2.., row 1
    // has query 4).
    Shape {
        b: 2,
        h: 2,
        hkv: 1,
        tq: 5,
        tk: 5,
        d: 2,
        bias: [1, 1, 5],
        causal: false,
        window: None,
        scale: Some(1.0),
        radius: Some(1),
    },
    // A scale alone, cross-attention.
    Shape {
        b: 1,
        h: 2,
        hkv: 2,
        tq: 3,
        tk: 4,
        d: 2,
        bias: [1, 2, 1],
        causal: false,
        window: None,
        scale: Some(0.5),
        radius: None,
    },
];

const LENS: [u32; 2] = [2, 4];

fn lens_for(s: &Shape) -> Vec<u32> {
    // Key lengths, kept inside Tk, and never empty for a causal case.
    LENS.iter().take(s.b).map(|&l| l.min(s.tk as u32)).collect()
}

fn visible(s: &Shape, lens: &[u32], b: usize, i: usize, j: usize) -> bool {
    let len = (lens[b] as usize).min(s.tk);
    // With `Tq == Tk` a query at or past the key length is a padding row.
    if s.tq == s.tk && i >= len {
        return false;
    }
    if j >= len {
        return false;
    }
    if s.radius.is_some_and(|r| i.abs_diff(j) > r) {
        return false;
    }
    if s.causal {
        let pos = (i + s.tk) as isize - s.tq as isize;
        if j as isize > pos || s.window.is_some_and(|w| (j + w) as isize <= pos) {
            return false;
        }
    }
    true
}

/// `sum(out * w)` of the f64 forward.
#[allow(clippy::too_many_arguments)]
fn loss(s: &Shape, lens: &[u32], q: &[f64], k: &[f64], v: &[f64], bias: &[f64], w: &[f64]) -> f64 {
    let rep = s.h / s.hkv;
    let scale = s.scale.map_or(1.0 / (s.d as f64).sqrt(), f64::from);
    let mut sum = 0.0;
    for b in 0..s.b {
        for h in 0..s.h {
            let plane = b * s.h + h;
            let kvp = b * s.hkv + h / rep;
            for i in 0..s.tq {
                let keys: Vec<usize> = (0..s.tk).filter(|&j| visible(s, lens, b, i, j)).collect();
                if keys.is_empty() {
                    continue;
                }
                let pick = |extent: usize, at: usize| if extent == 1 { 0 } else { at };
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|&j| {
                        let dot: f64 = (0..s.d)
                            .map(|c| {
                                q[(plane * s.tq + i) * s.d + c] * k[(kvp * s.tk + j) * s.d + c]
                            })
                            .sum();
                        let at = ((pick(s.bias[0], b) * s.bias[1] + pick(s.bias[1], h))
                            * s.bias[2]
                            + pick(s.bias[2], i))
                            * s.tk
                            + j;
                        dot * scale + bias[at]
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = scores.iter().map(|x| (x - max).exp()).sum();
                for c in 0..s.d {
                    let out: f64 = keys
                        .iter()
                        .zip(&scores)
                        .map(|(&j, x)| (x - max).exp() / z * v[(kvp * s.tk + j) * s.d + c])
                        .sum();
                    sum += out * w[(plane * s.tq + i) * s.d + c];
                }
            }
        }
    }
    sum
}

struct Parts {
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    bias: Vec<f64>,
    w: Vec<f64>,
}

fn parts(s: &Shape, seed: u64) -> Parts {
    let q_n = s.b * s.h * s.tq * s.d;
    let kv_n = s.b * s.hkv * s.tk * s.d;
    Parts {
        q: vals(seed, q_n, 0.8),
        k: vals(seed + 1, kv_n, 0.8),
        v: vals(seed + 2, kv_n, 0.8),
        bias: vals(seed + 3, s.bias.iter().product::<usize>() * s.tk, 1.0),
        w: vals(seed + 4, q_n, 1.0),
    }
}

/// Tape variables of a case, in order `q, k, v, bias, w`.
fn record<B: Backend>(
    t: &mut Tape<B>,
    s: &Shape,
    p: &Parts,
    frozen_bias: bool,
) -> Result<([Var; 5], Var), OjasError> {
    let budget = t.backend().budget().clone();
    let q = t.leaf(f32t(&budget, &p.q, &[s.b, s.h, s.tq, s.d]))?;
    let k = t.leaf(f32t(&budget, &p.k, &[s.b, s.hkv, s.tk, s.d]))?;
    let v = t.leaf(f32t(&budget, &p.v, &[s.b, s.hkv, s.tk, s.d]))?;
    let bias_t = f32t(&budget, &p.bias, &[s.bias[0], s.bias[1], s.bias[2], s.tk]);
    let bias = if frozen_bias {
        t.frozen_leaf(bias_t)?
    } else {
        t.leaf(bias_t)?
    };
    let w = t.frozen_leaf(f32t(&budget, &p.w, &[s.b, s.h, s.tq, s.d]))?;
    let lens = Tensor::from_u32(&lens_for(s), &[s.b], &budget)?;
    let y = t.attention_with(
        q,
        k,
        v,
        Some(bias),
        Some(lens),
        s.causal,
        s.window,
        s.scale,
        s.radius,
    )?;
    let z = t.mul(y, w)?;
    Ok(([q, k, v, bias, w], z))
}

fn check(analytic: &[f32], numeric: &[f64], what: &str) {
    gradients_match(analytic, numeric, ATOL, RTOL).unwrap_or_else(|e| panic!("{what}: {e:?}"));
}

#[test]
fn gradcheck_attention_q_k_v_and_bias() {
    for (n, s) in CASES.iter().enumerate() {
        let p = parts(s, 10 + n as u64);
        let lens = lens_for(s);
        let mut tape = Tape::new(cpu(Numerics::Exact));
        let ([q, k, v, bias, _], z) = record(&mut tape, s, &p, false).unwrap();
        let zv = tape.value(z).unwrap();
        let ones = Tensor::from_f32(
            &vec![1.0; zv.num_elements().unwrap()],
            zv.shape(),
            tape.backend().budget(),
        )
        .unwrap();
        tape.backward_with_grad(z, ones).unwrap();
        let l = |q: &[f64], k: &[f64], v: &[f64], b: &[f64]| loss(s, &lens, q, k, v, b, &p.w);
        check(
            &tape
                .grad(q)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            &central_diff(&p.q, H, |x| Ok(l(x, &p.k, &p.v, &p.bias))).unwrap(),
            &format!("case {n} q"),
        );
        check(
            &tape
                .grad(k)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            &central_diff(&p.k, H, |x| Ok(l(&p.q, x, &p.v, &p.bias))).unwrap(),
            &format!("case {n} k"),
        );
        check(
            &tape
                .grad(v)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            &central_diff(&p.v, H, |x| Ok(l(&p.q, &p.k, x, &p.bias))).unwrap(),
            &format!("case {n} v"),
        );
        check(
            &tape
                .grad(bias)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            &central_diff(&p.bias, H, |x| Ok(l(&p.q, &p.k, &p.v, x))).unwrap(),
            &format!("case {n} bias"),
        );
    }
}

#[test]
fn a_frozen_bias_takes_no_gradient_and_the_others_are_unchanged() {
    for (n, s) in CASES.iter().enumerate() {
        let p = parts(s, 20 + n as u64);
        let mut live = Tape::new(cpu(Numerics::Exact));
        let (vars, z) = record(&mut live, s, &p, false).unwrap();
        let zv = live.value(z).unwrap();
        let ones = Tensor::from_f32(
            &vec![1.0; zv.num_elements().unwrap()],
            zv.shape(),
            live.backend().budget(),
        )
        .unwrap();
        live.backward_with_grad(z, ones).unwrap();
        let mut frozen = Tape::new(cpu(Numerics::Exact));
        let (fvars, fz) = record(&mut frozen, s, &p, true).unwrap();
        let fzv = frozen.value(fz).unwrap();
        let fones = Tensor::from_f32(
            &vec![1.0; fzv.num_elements().unwrap()],
            fzv.shape(),
            frozen.backend().budget(),
        )
        .unwrap();
        frozen.backward_with_grad(fz, fones).unwrap();
        assert!(
            matches!(frozen.grad(fvars[3]), Ok(ojas_autograd::Grad::Frozen)),
            "case {n}: frozen bias grad"
        );
        for (i, name) in ["q", "k", "v"].iter().enumerate() {
            let a = live
                .grad(vars[i])
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap();
            let b = frozen
                .grad(fvars[i])
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap();
            assert_eq!(a, b, "case {n}: {name}");
        }
    }
}

#[test]
fn a_checkpointed_segment_replays_attention_bit_for_bit() {
    let s = CASES[0];
    let p = parts(&s, 30);
    for numerics in [Numerics::Exact, Numerics::Fast] {
        let run = |checkpoint: bool| {
            let mut t = Tape::new(cpu(numerics));
            let budget = t.backend().budget().clone();
            let q = t.leaf(f32t(&budget, &p.q, &[s.b, s.h, s.tq, s.d])).unwrap();
            let k = t
                .leaf(f32t(&budget, &p.k, &[s.b, s.hkv, s.tk, s.d]))
                .unwrap();
            let v = t
                .leaf(f32t(&budget, &p.v, &[s.b, s.hkv, s.tk, s.d]))
                .unwrap();
            let bias = t
                .leaf(f32t(
                    &budget,
                    &p.bias,
                    &[s.bias[0], s.bias[1], s.bias[2], s.tk],
                ))
                .unwrap();
            let lens = Tensor::from_u32(&lens_for(&s), &[s.b], &budget).unwrap();
            let body = |t: &mut Tape| -> Result<Vec<Var>, OjasError> {
                let y = t.attention(q, k, v, Some(bias), Some(lens.clone()), false, None)?;
                Ok(vec![y])
            };
            let out = if checkpoint {
                t.checkpoint(body).unwrap()
            } else {
                body(&mut t).unwrap()
            };
            let root = t.mul(out[0], out[0]).unwrap();
            let rv = t.value(root).unwrap();
            let ones =
                Tensor::from_f32(&vec![1.0; rv.num_elements().unwrap()], rv.shape(), &budget)
                    .unwrap();
            t.backward_with_grad(root, ones).unwrap();
            [q, k, v, bias].map(|x| t.grad(x).unwrap().present().unwrap().to_f32_vec().unwrap())
        };
        assert_eq!(run(true), run(false), "{numerics:?}");
    }
}

/// The same tape on a real Metal device: `Tape::attention` records the
/// general forward and replays `attention_backward` on the tiled kernels.
#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use ojas_core::{BackendCore, BackendFloat, DType};
    use ojas_metal::MetalBackend;
    use ojas_test_support::skip::{allow_no_gpu, open_or_skip, skip, Gpu, ALLOW_NO_GPU};

    /// The Metal backend, or `None` when `OJAS_ALLOW_NO_GPU=1` says to skip
    /// a machine with no device or no TensorOps (the backward is
    /// matrix-unit code only and refuses there). Without that variable a
    /// missing device fails.
    fn open() -> Option<MetalBackend> {
        open_with(1 << 28)
    }

    /// [`open`] with a budget of `cap` bytes.
    fn open_with(cap: u64) -> Option<MetalBackend> {
        let gpu = open_or_skip(
            Gpu::Metal,
            "MetalBackend::new",
            MetalBackend::new(Budget::new(cap)),
        )?;
        if gpu.has_tensorops() {
            Some(gpu)
        } else if allow_no_gpu() {
            skip(
                Some(Gpu::Metal),
                "attention_general",
                "this device has no TensorOps",
            );
            None
        } else {
            panic!(
                "this device has no TensorOps, which Metal's attention backward needs; set \
                 {ALLOW_NO_GPU}=1 to skip it explicitly"
            )
        }
    }

    fn host_vals(t: &Tape<MetalBackend>, v: Var) -> Vec<f32> {
        t.grad(v)
            .unwrap()
            .present()
            .unwrap()
            .to_host(&Budget::new(1 << 24))
            .unwrap()
            .to_f32_vec()
            .unwrap()
    }

    /// A ones seed for `v`, charged to the backend's budget; a budget with
    /// no room for it refuses, as the seed `Tape::backward` filled did.
    fn ones_for(t: &Tape<MetalBackend>, v: Var) -> Result<Tensor, OjasError> {
        let val = t.value(v)?;
        Tensor::from_f32(
            &vec![1.0; val.num_elements()?],
            val.shape(),
            t.backend().budget(),
        )
    }

    /// Gradients of q, k, v and the bias on Metal against f64 central
    /// differences, at the tolerance the CPU tape is held to.
    #[test]
    fn gradcheck_attention_q_k_v_and_bias_on_metal() {
        for (n, s) in CASES.iter().enumerate() {
            let Some(gpu) = open() else {
                return;
            };
            let p = parts(s, 10 + n as u64);
            let lens = lens_for(s);
            let mut tape = Tape::new(gpu);
            let ([q, k, v, bias, _], z) = record(&mut tape, s, &p, false).unwrap();
            let ones = ones_for(&tape, z).unwrap();
            tape.backward_with_grad(z, ones).unwrap();
            let l = |q: &[f64], k: &[f64], v: &[f64], b: &[f64]| loss(s, &lens, q, k, v, b, &p.w);
            check(
                &host_vals(&tape, q),
                &central_diff(&p.q, H, |x| Ok(l(x, &p.k, &p.v, &p.bias))).unwrap(),
                &format!("metal case {n} q"),
            );
            check(
                &host_vals(&tape, k),
                &central_diff(&p.k, H, |x| Ok(l(&p.q, x, &p.v, &p.bias))).unwrap(),
                &format!("metal case {n} k"),
            );
            check(
                &host_vals(&tape, v),
                &central_diff(&p.v, H, |x| Ok(l(&p.q, &p.k, x, &p.bias))).unwrap(),
                &format!("metal case {n} v"),
            );
            check(
                &host_vals(&tape, bias),
                &central_diff(&p.bias, H, |x| Ok(l(&p.q, &p.k, &p.v, x))).unwrap(),
                &format!("metal case {n} bias"),
            );
        }
    }

    /// A checkpointed attention replays the saving form in the backward. Under
    /// a budget with room for the replay's outputs and the backward but not for
    /// split-K's partials, the replay must fail with `CapacityExceeded`: it
    /// used to finish on the scalar kernel, whose rounding differs from the
    /// forward's split-K, so the gradients came out on other bits than a
    /// roomy run's. Sweeping the headroom left after the forward from nothing
    /// to ample, every run either refuses or equals the roomy run bit for bit.
    /// Q, K and V at `[1, 1, 256 | 4096, 32]` plan 64 split-K ranges (557056
    /// partial values, 2.1 MiB), more than the backward itself needs, so some
    /// headroom in the sweep fits the backward and not the partials.
    #[test]
    fn a_metal_checkpoint_replay_under_a_tight_budget_refuses_rather_than_change_kernel() {
        const CAP: u64 = 64 << 20;
        const STEP: u64 = 512 << 10;
        let (tq, tk, d) = (256usize, 4096usize, 32usize);
        let (q, k, v) = (
            vals(70, tq * d, 0.8),
            vals(71, tk * d, 0.8),
            vals(72, tk * d, 0.8),
        );
        // The gradients of one checkpointed run, with `headroom` bytes of the
        // budget left free after the forward (all of it when `None`); the
        // outer `None` is a machine with no usable device.
        let run = |headroom: Option<u64>| -> Option<Result<[Vec<f32>; 3], OjasError>> {
            let mut t = Tape::new(open_with(CAP)?);
            let budget = t.backend().budget().clone();
            let qv = t.leaf(f32t(&budget, &q, &[1, 1, tq, d])).unwrap();
            let kv = t.leaf(f32t(&budget, &k, &[1, 1, tk, d])).unwrap();
            let vv = t.leaf(f32t(&budget, &v, &[1, 1, tk, d])).unwrap();
            let out = t
                .checkpoint(|t| Ok(vec![t.attention(qv, kv, vv, None, None, false, None)?]))
                .unwrap();
            let root = t.mul(out[0], out[0]).unwrap();
            let _held = headroom.map(|h| {
                let live = t.backend().budget().live_bytes().unwrap();
                let words = usize::try_from((CAP - live - h) / 4).unwrap();
                t.backend().fill(&[words], DType::F32, 0.0).unwrap()
            });
            Some(
                ones_for(&t, root)
                    .and_then(|ones| t.backward_with_grad(root, ones))
                    .map(|()| [qv, kv, vv].map(|x| host_vals(&t, x))),
            )
        };
        let Some(roomy) = run(None) else {
            return;
        };
        let want = roomy.expect("the roomy run");
        let (mut refused, mut finished) = (0, 0);
        for step in 0..=48u64 {
            let headroom = step * STEP;
            match run(Some(headroom)).expect("a device opened once opens again") {
                Ok(got) => {
                    finished += 1;
                    assert_eq!(
                        got, want,
                        "headroom {headroom}: the replay finished on other bits than the roomy run"
                    );
                }
                Err(OjasError::CapacityExceeded { .. }) => refused += 1,
                Err(e) => panic!("headroom {headroom}: {e:?}"),
            }
        }
        assert!(refused > 0, "no headroom in the sweep refused the replay");
        assert!(
            finished > 0,
            "no headroom in the sweep let the replay finish"
        );
    }

    /// A frozen bias asks the backward for no bias gradient, and q, k and v
    /// get the same bits either way.
    #[test]
    fn a_frozen_bias_takes_no_gradient_on_metal() {
        for (n, s) in CASES.iter().enumerate() {
            let (Some(live_gpu), Some(frozen_gpu)) = (open(), open()) else {
                return;
            };
            let p = parts(s, 20 + n as u64);
            let mut live = Tape::new(live_gpu);
            let (vars, z) = record(&mut live, s, &p, false).unwrap();
            let ones = ones_for(&live, z).unwrap();
            live.backward_with_grad(z, ones).unwrap();
            let mut frozen = Tape::new(frozen_gpu);
            let (fvars, fz) = record(&mut frozen, s, &p, true).unwrap();
            let fones = ones_for(&frozen, fz).unwrap();
            frozen.backward_with_grad(fz, fones).unwrap();
            assert!(
                matches!(frozen.grad(fvars[3]), Ok(ojas_autograd::Grad::Frozen)),
                "case {n}: frozen bias grad"
            );
            for (i, name) in ["q", "k", "v"].iter().enumerate() {
                assert_eq!(
                    host_vals(&live, vars[i]),
                    host_vals(&frozen, fvars[i]),
                    "case {n}: {name}"
                );
            }
        }
    }
}
