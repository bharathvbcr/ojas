//! Exact linear under a bf16 region is round(linear(round(x), round(w))),
//! and every other op that rounds its operands accepts them from the CPU.
//! The region rounds in `F32` storage; the CPU takes `Bf16` storage only
//! for the matmul-class ops, and only from a caller that holds it.

use ojas_core::{
    round_f32_to_bf16, Autocast, AutocastMode, BackendCore, BackendModule, Budget, CeChunk,
    CeGrads, Numerics, Tensor,
};
use ojas_cpu::CpuBackend;

fn f32s(bits: &[u32], shape: &[usize], budget: &Budget) -> Tensor {
    let values: Vec<f32> = bits.iter().copied().map(f32::from_bits).collect();
    Tensor::from_f32(&values, shape, budget).unwrap()
}

fn rounded(t: &Tensor, budget: &Budget) -> Tensor {
    let values: Vec<f32> = t
        .f32_slice()
        .unwrap()
        .iter()
        .copied()
        .map(round_f32_to_bf16)
        .collect();
    Tensor::from_f32(&values, t.shape(), budget).unwrap()
}

#[test]
fn bf16_region_linear_is_the_round_of_the_rounded_product() {
    let budget = Budget::new(1 << 20);
    let x_bits = [0x3f80_0001, 0x3f81_8000, 0xbf00_0001, 0x0000_0001];
    let w_bits = [
        0x3f80_8000,
        0x4000_0001,
        0x3f00_0000,
        0x0080_0001,
        0x3f80_0000,
        0xbf80_0000,
        0x0080_0000,
        0x8000_0000,
    ];
    let x = f32s(&x_bits, &[1, 4], &budget);
    let w = f32s(&w_bits, &[2, 4], &budget);
    let exact = CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact);
    let raw = exact.linear_forward(&x, &w).unwrap();
    let wrapped =
        Autocast::new(CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact));
    let off = wrapped.linear_forward(&x, &w).unwrap();
    assert_eq!(
        off.f32_slice().unwrap(),
        raw.f32_slice().unwrap(),
        "an empty region leaves the exact product alone"
    );
    let region = wrapped.autocast_region(AutocastMode::Bf16).unwrap();
    let y = wrapped.linear_forward(&x, &w).unwrap();
    drop(region);
    let mid = exact
        .linear_forward(&rounded(&x, &budget), &rounded(&w, &budget))
        .unwrap();
    let want: Vec<u32> = mid
        .f32_slice()
        .unwrap()
        .iter()
        .map(|v| round_f32_to_bf16(*v).to_bits())
        .collect();
    let got: Vec<u32> = y.f32_slice().unwrap().iter().map(|v| v.to_bits()).collect();
    assert_eq!(got, want);
}

/// `n` values with low mantissa bits set, so rounding to bf16 moves them.
fn dirty(n: usize, seed: u32, budget: &Budget, shape: &[usize]) -> Tensor {
    let values: Vec<f32> = (0..n as u32)
        .map(|i| {
            let x = ((i.wrapping_mul(2_654_435_761) ^ seed) % 2001) as f32 / 1000.0 - 1.0;
            f32::from_bits(x.to_bits() | 0x1234)
        })
        .collect();
    Tensor::from_f32(&values, shape, budget).unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// Every non-matmul op that rounds its operands in a region (the per-head
/// gate's four entry points, the fused linear cross-entropy and cached
/// attention) accepts raw `F32` operands on the CPU, whose
/// `bf16_operands()` covers only linear and causal SDPA. Each result has
/// the bits of the same call on operands rounded beforehand
/// (`cast_bf16`), which pass through as they are.
#[test]
fn bf16_region_rounds_non_matmul_operands_in_f32_storage() {
    let budget = Budget::new(1 << 24);
    let ac = Autocast::new(CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact));
    let _region = ac.autocast_region(AutocastMode::Bf16).unwrap();
    let r = |t: &Tensor| ac.cast_bf16(t).unwrap();
    let (n, dm, heads, hd) = (3usize, 8usize, 2usize, 4usize);
    let input = dirty(n * dm, 1, &budget, &[n, dm]);
    let weight = dirty(heads * dm, 2, &budget, &[heads, dm]);
    let bias = dirty(heads, 3, &budget, &[heads]);
    let attn = dirty(n * heads * hd, 4, &budget, &[n, heads, hd]);
    let gy = dirty(n * heads * hd, 5, &budget, &[n, heads, hd]);
    let (ri, rw, ra, rg) = (r(&input), r(&weight), r(&attn), r(&gy));

    let got = ac.per_head_sigmoid_gate_forward(&input, &weight, &bias, &attn);
    let want = ac
        .per_head_sigmoid_gate_forward(&ri, &rw, &bias, &ra)
        .unwrap();
    assert_eq!(bits(&got.expect("gate forward")), bits(&want));

    let got = ac.per_head_sigmoid_gate_backward(&input, &weight, &bias, &attn, &gy);
    let raw = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let want = raw
        .per_head_sigmoid_gate_backward(&ri, &rw, &bias, &ra, &rg)
        .unwrap();
    let got = got.expect("gate backward");
    assert_eq!(
        bits(&got.input),
        bits(&rounded(&want.input, &budget)),
        "gate grad input"
    );
    assert_eq!(bits(&got.weight), bits(&want.weight), "gate grad weight");
    assert_eq!(bits(&got.bias), bits(&want.bias), "gate grad bias");
    assert_eq!(
        bits(&got.attn_out),
        bits(&rounded(&want.attn_out, &budget)),
        "gate grad attn"
    );

    let got = ac.per_head_sigmoid_gate_forward_saving(&input, &weight, &bias, &attn);
    let (y, scales) = got.expect("gate forward saving");
    let (wy, _) = ac
        .per_head_sigmoid_gate_forward_saving(&ri, &rw, &bias, &ra)
        .unwrap();
    assert_eq!(bits(&y), bits(&wy), "gate saving output");
    // Exact keeps no scale (ojas-cpu backend.rs, `per_head_sigmoid_gate_forward_saving`),
    // so the saved backward is not reachable here. The Fast test below runs it.
    assert!(
        scales.is_none(),
        "Exact kept a scale: the saved backward needs a test here"
    );

    let (rows, d, vocab) = (4usize, 8usize, 16usize);
    let x = dirty(rows * d, 6, &budget, &[rows, d]);
    let table = dirty(vocab * d, 7, &budget, &[vocab, d]);
    let targets = Tensor::from_u32(&[1, 5, 9, 15], &[rows], &budget).unwrap();
    let chunk = CeChunk { rows: 2, cols: 8 };
    let got = ac.linear_cross_entropy_mean(&x, &table, &targets, None, chunk, CeGrads::BOTH);
    let want = ac
        .linear_cross_entropy_mean(&r(&x), &r(&table), &targets, None, chunk, CeGrads::BOTH)
        .unwrap();
    let got = got.expect("linear cross-entropy");
    assert_eq!(bits(&got.loss), bits(&want.loss), "ce loss");
    let pair = |a: &Option<Tensor>, b: &Option<Tensor>| {
        assert_eq!(bits(a.as_ref().unwrap()), bits(b.as_ref().unwrap()));
    };
    pair(&got.grad_input, &want.grad_input);
    pair(&got.grad_weight, &want.grad_weight);

    let (b, tq, h, hkv, dh, cap) = (1usize, 1usize, 2usize, 1usize, 4usize, 3usize);
    let q = dirty(b * tq * h * dh, 8, &budget, &[b, tq, h, dh]);
    let kc = dirty(b * cap * hkv * dh, 9, &budget, &[b, cap, hkv, dh]);
    let vc = dirty(b * cap * hkv * dh, 10, &budget, &[b, cap, hkv, dh]);
    let got = ac.cached_attention_forward(&q, &kc, &vc, 2, None);
    let want = ac
        .cached_attention_forward(&r(&q), &r(&kc), &r(&vc), 2, None)
        .unwrap();
    assert_eq!(bits(&got.expect("cached attention")), bits(&want));
}

/// Fast keeps the per-head scale, so `per_head_sigmoid_gate_backward_saved` runs:
/// under a bf16 region it rounds the input, weight, attention output and output
/// gradient it is given, as the unsaved backward does. Each gradient has the
/// bits of the same call on operands rounded beforehand.
#[test]
fn bf16_region_rounds_saved_gate_backward_operands_in_f32_storage() {
    let budget = Budget::new(1 << 24);
    let ac = Autocast::new(CpuBackend::new(Budget::new(1 << 26)));
    let _region = ac.autocast_region(AutocastMode::Bf16).unwrap();
    let r = |t: &Tensor| ac.cast_bf16(t).unwrap();
    let (n, dm, heads, hd) = (3usize, 8usize, 2usize, 4usize);
    let input = dirty(n * dm, 1, &budget, &[n, dm]);
    let weight = dirty(heads * dm, 2, &budget, &[heads, dm]);
    let bias = dirty(heads, 3, &budget, &[heads]);
    let attn = dirty(n * heads * hd, 4, &budget, &[n, heads, hd]);
    let gy = dirty(n * heads * hd, 5, &budget, &[n, heads, hd]);
    let (ri, rw, ra, rg) = (r(&input), r(&weight), r(&attn), r(&gy));

    let (y, scales) = ac
        .per_head_sigmoid_gate_forward_saving(&input, &weight, &bias, &attn)
        .expect("gate forward saving");
    let (wy, _) = ac
        .per_head_sigmoid_gate_forward_saving(&ri, &rw, &bias, &ra)
        .unwrap();
    assert_eq!(bits(&y), bits(&wy), "gate saving output");
    let scales = scales.expect("Fast keeps the per-head scale for the saved backward");

    let got = ac
        .per_head_sigmoid_gate_backward_saved(&input, &weight, &bias, &attn, &gy, &scales)
        .expect("gate backward saved");
    let raw = CpuBackend::new(Budget::new(1 << 26));
    let want = raw
        .per_head_sigmoid_gate_backward_saved(&ri, &rw, &bias, &ra, &rg, &scales)
        .unwrap();
    assert_eq!(
        bits(&got.input),
        bits(&rounded(&want.input, &budget)),
        "saved grad input"
    );
    assert_eq!(bits(&got.weight), bits(&want.weight), "saved grad weight");
    assert_eq!(bits(&got.bias), bits(&want.bias), "saved grad bias");
    assert_eq!(
        bits(&got.attn_out),
        bits(&rounded(&want.attn_out, &budget)),
        "saved grad attn"
    );
}

/// Under a bf16 region, `Numerics::Exact` (which recomputes scales in backward)
/// and `Numerics::Fast` (which reuses the scales saved by forward) must both
/// compute with the same bf16-rounded weight, so their gate backward gradients
/// agree tightly.
#[test]
fn bf16_region_gate_backward_exact_matches_fast() {
    let budget = Budget::new(1 << 24);
    let exact = Autocast::new(CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact));
    let fast = Autocast::new(CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Fast));
    let _exact_region = exact.autocast_region(AutocastMode::Bf16).unwrap();
    let _fast_region = fast.autocast_region(AutocastMode::Bf16).unwrap();

    let (n, dm, heads, hd) = (3usize, 8usize, 2usize, 4usize);
    let input = dirty(n * dm, 11, &budget, &[n, dm]);
    let weight = dirty(heads * dm, 12, &budget, &[heads, dm]);
    let bias = dirty(heads, 13, &budget, &[heads]);
    let attn = dirty(n * heads * hd, 14, &budget, &[n, heads, hd]);
    let gy = dirty(n * heads * hd, 15, &budget, &[n, heads, hd]);

    let (ey, exact_scales) = exact
        .per_head_sigmoid_gate_forward_saving(&input, &weight, &bias, &attn)
        .unwrap();
    assert!(exact_scales.is_none());
    let (fy, fast_scales) = fast
        .per_head_sigmoid_gate_forward_saving(&input, &weight, &bias, &attn)
        .unwrap();
    let fast_scales = fast_scales.expect("Fast saves scales");

    let exact_grad = exact
        .per_head_sigmoid_gate_backward(&input, &weight, &bias, &attn, &gy)
        .unwrap();
    let fast_grad = fast
        .per_head_sigmoid_gate_backward_saved(&input, &weight, &bias, &attn, &gy, &fast_scales)
        .unwrap();
    let exact_saved_grad = exact
        .per_head_sigmoid_gate_backward_saved(&input, &weight, &bias, &attn, &gy, &fast_scales)
        .unwrap();

    assert_eq!(bits(&ey), bits(&fy), "forward output");
    assert_eq!(
        bits(&exact_grad.input),
        bits(&exact_saved_grad.input),
        "exact unsaved vs saved grad input"
    );
    assert_eq!(
        bits(&exact_grad.weight),
        bits(&exact_saved_grad.weight),
        "exact unsaved vs saved grad weight"
    );
    assert_eq!(
        bits(&exact_grad.bias),
        bits(&exact_saved_grad.bias),
        "exact unsaved vs saved grad bias"
    );
    assert_eq!(
        bits(&exact_grad.attn_out),
        bits(&exact_saved_grad.attn_out),
        "exact unsaved vs saved grad attn"
    );

    for (name, e, f, tol) in [
        ("grad_input", &exact_grad.input, &fast_grad.input, 1e-5f32),
        (
            "grad_weight",
            &exact_grad.weight,
            &fast_grad.weight,
            1e-5f32,
        ),
        ("grad_bias", &exact_grad.bias, &fast_grad.bias, 1e-5f32),
        (
            "grad_attn_out",
            &exact_grad.attn_out,
            &fast_grad.attn_out,
            1e-5f32,
        ),
    ] {
        let ev = e.f32_slice().unwrap();
        let fv = f.f32_slice().unwrap();
        assert_eq!(ev.len(), fv.len(), "{name} length");
        for (i, (a, b)) in ev.iter().zip(fv.iter()).enumerate() {
            let diff = (a - b).abs();
            assert!(
                diff <= tol,
                "{name}[{i}]: Exact {a} vs Fast {b} (diff {diff} > {tol})"
            );
        }
    }
}

/// Under a bf16 region `causal_sdpa_backward_recompute` is the forward then
/// the backward the region would run: operands rounded once on the way in,
/// gradients emitted bf16 on the way out. The two paths may differ only by
/// the bf16 rounding of the intermediate output and log-sum-exp.
#[test]
fn bf16_region_sdpa_recompute_matches_forward_then_backward() {
    let budget = Budget::new(1 << 20);
    let (b, h, t, d) = (1usize, 2usize, 3usize, 4usize);
    let n = b * h * t * d;
    let make = |seed: f32| -> Tensor {
        let v: Vec<f32> = (0..n)
            .map(|i| ((i as f32 + seed) * 0.37).sin() * 1.3)
            .collect();
        Tensor::from_f32(&v, &[b, h, t, d], &budget).unwrap()
    };
    let (q, k, v, g) = (make(0.0), make(1.0), make(2.0), make(3.0));
    let wrapped = Autocast::new(CpuBackend::new(Budget::new(1 << 20)));
    let _region = wrapped.autocast_region(AutocastMode::Bf16).unwrap();
    let (out, lse) = wrapped.causal_sdpa_forward(&q, &k, &v, None).unwrap();
    let (rq, rk, rv) = wrapped
        .causal_sdpa_backward(&q, &k, &v, &out, &lse, &g, None)
        .unwrap();
    let (cq, ck, cv) = wrapped
        .causal_sdpa_backward_recompute(&q, &k, &v, &g, None)
        .unwrap();
    for (name, want, got) in [("dq", &rq, &cq), ("dk", &rk, &ck), ("dv", &rv, &cv)] {
        assert_eq!(got.shape(), want.shape(), "{name}");
        let scale = want
            .f32_slice()
            .unwrap()
            .iter()
            .fold(1.0f32, |m, x| m.max(x.abs()));
        for (i, (a, e)) in got
            .f32_slice()
            .unwrap()
            .iter()
            .zip(want.f32_slice().unwrap())
            .enumerate()
        {
            assert_eq!(
                round_f32_to_bf16(*a).to_bits(),
                a.to_bits(),
                "{name}[{i}] is emitted as bf16"
            );
            assert!(
                (a - e).abs() <= scale * 2.0f32.powi(-6),
                "{name}[{i}]: recompute {a} vs forward+backward {e}"
            );
        }
    }
}

#[test]
fn native_cpu_autocast_emits_two_byte_activations_and_reduces_peak_budget() {
    use ojas_core::{round_f32_to_f16, DType};

    let layers = 16usize;
    let x = dirty(64 * 128, 11, &Budget::new(1 << 24), &[64, 128]);
    let w_vals: Vec<f32> = dirty(128 * 128, 12, &Budget::new(1 << 24), &[128, 128])
        .to_f32_vec()
        .unwrap()
        .into_iter()
        .map(|v| f32::from_bits((v * 0.08).to_bits() | 0x0123))
        .collect();
    let w = Tensor::from_f32(&w_vals, &[128, 128], &Budget::new(1 << 24)).unwrap();

    // Baseline F32 peak memory across a chain of retained activations (as saved for backward).
    let f32_budget = Budget::new(1 << 24);
    let f32_cpu = CpuBackend::new(f32_budget.clone()).with_numerics(Numerics::Exact);
    let mut f32_acts = Vec::with_capacity(layers);
    let mut cur = x.clone();
    for _ in 0..layers {
        cur = f32_cpu.linear_forward(&cur, &w).unwrap();
        assert_eq!(cur.dtype(), DType::F32);
        f32_acts.push(cur.clone());
    }
    let f32_live = f32_budget.live_bytes().unwrap();
    let f32_peak = f32_budget.peak_bytes();
    assert_eq!(f32_live, (layers as u64) * 64 * 128 * 4);

    for (mode, expected_dtype, round_fn) in [
        (
            AutocastMode::Bf16,
            DType::Bf16,
            round_f32_to_bf16 as fn(f32) -> f32,
        ),
        (
            AutocastMode::F16,
            DType::F16,
            round_f32_to_f16 as fn(f32) -> f32,
        ),
    ] {
        let low_budget = Budget::new(1 << 24);
        let cpu = CpuBackend::new(low_budget.clone()).with_numerics(Numerics::Exact);
        let _region = cpu.autocast_region(mode).unwrap();
        let mut acts = Vec::with_capacity(layers);
        let mut cur = x.clone();
        for _ in 0..layers {
            cur = cpu.linear_forward(&cur, &w).unwrap();
            assert_eq!(cur.dtype(), expected_dtype, "dtype for {mode:?}");
            acts.push(cur.clone());
        }
        assert_eq!(
            acts[0].num_elements().unwrap() * acts[0].dtype().size(),
            64 * 128 * 2,
            "2-byte activation storage for {mode:?}"
        );
        // Live activation footprint is strictly half of F32, and peak budget decreases.
        assert_eq!(low_budget.live_bytes().unwrap(), f32_live / 2);
        assert!(
            low_budget.peak_bytes() < f32_peak,
            "peak {} should be strictly below f32 peak {} for {mode:?}",
            low_budget.peak_bytes(),
            f32_peak
        );

        // Downstream F32 op (rms_norm) widens 2-byte activation and stays F32.
        let gamma = Tensor::from_f32(&vec![1.0; 128], &[128], &Budget::new(1 << 20)).unwrap();
        let normed = cpu
            .rms_norm_forward(acts.last().unwrap(), &gamma, 1e-5)
            .unwrap();
        assert_eq!(normed.dtype(), DType::F32);

        // Numerical parity with rounded F32 inputs + rounded output.
        let round_t = |t: &Tensor| -> Tensor {
            let v: Vec<f32> = t.to_f32_vec().unwrap().into_iter().map(round_fn).collect();
            Tensor::from_f32(&v, t.shape(), &Budget::new(1 << 24)).unwrap()
        };
        let want_y1 = round_t(&f32_cpu.linear_forward(&round_t(&x), &round_t(&w)).unwrap());
        let got_y1 = cpu.to_f32(&acts[0]).unwrap();
        assert_eq!(
            bits(&got_y1),
            bits(&want_y1),
            "exact rounding parity for {mode:?}"
        );
    }
}

#[test]
fn native_cpu_autocast_out_of_order_drop_does_not_poison() {
    use ojas_core::DType;

    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let x = dirty(16, 21, &budget, &[2, 8]);
    let w = dirty(32, 22, &budget, &[4, 8]);

    let outer = cpu.autocast_region(AutocastMode::Bf16).unwrap();
    let inner = cpu.autocast_region(AutocastMode::F16).unwrap();
    assert_eq!(cpu.linear_forward(&x, &w).unwrap().dtype(), DType::F16);
    // Drop outer before inner: inner F16 remains active, no poisoning.
    drop(outer);
    assert_eq!(cpu.linear_forward(&x, &w).unwrap().dtype(), DType::F16);
    drop(inner);
    assert_eq!(cpu.linear_forward(&x, &w).unwrap().dtype(), DType::F32);
}
