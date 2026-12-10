//! Integration tests for `BackendFloat::scale_grad_tensor`, `BackendCore::autocast_mode`,
//! per-op autocast recording on `Tape` / `Segment`, and attention backward recomputation
//! when backward runs in `AutocastMode::Off`.

use std::sync::atomic::{AtomicUsize, Ordering};

use ojas_autograd::Tape;
use ojas_core::{
    forward_backend_methods, with_backend_methods, AttentionOpts, Autocast, AutocastMode, Backend,
    BackendCore, BackendFloat, BackendInt, BackendModule, Budget, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::WgpuBackend;

fn budget() -> Budget {
    Budget::new(1 << 28)
}

fn cpu() -> CpuBackend {
    CpuBackend::with_threads(budget(), 1)
        .unwrap()
        .with_numerics(Numerics::Exact)
}

fn values(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
        })
        .collect()
}

fn tensor(shape: &[usize], seed: u64, amp: f32, b: &Budget) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_f32(&values(n, seed, amp), shape, b).unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn scale_grad_tensor_cpu_parity_shared_ownership_and_nonfinite() {
    let be = cpu();
    let b = be.budget();

    // Parity with scale_grad across shapes and 1-element scale ranks.
    let raw = tensor(&[4, 7], 11, 2.0, b);
    let s_val = 0.371_234_57_f32;
    for scale_shape in [&[][..], &[1][..], &[1, 1][..]] {
        let mut g_tensor = raw.clone();
        let mut g_scalar = raw.clone();
        let scale = Tensor::from_f32(&[s_val], scale_shape, b).unwrap();
        be.scale_grad_tensor(&mut g_tensor, &scale).unwrap();
        be.scale_grad(&mut g_scalar, s_val).unwrap();
        assert_eq!(bits(&g_tensor), bits(&g_scalar));
    }

    // Unique ownership writes in place with zero budget increase.
    let mut unique = Tensor::from_f32(&values(64, 12, 1.5), &[8, 8], b).unwrap();
    let scale = Tensor::from_f32(&[0.25], &[1], b).unwrap();
    let live_before = b.live_bytes().unwrap();
    be.scale_grad_tensor(&mut unique, &scale).unwrap();
    assert_eq!(b.live_bytes().unwrap(), live_before);

    // Shared ownership replaces `grad` and leaves the other handle untouched.
    let orig = Tensor::from_f32(&[1.0, -2.0, 3.5, 4.0], &[2, 2], b).unwrap();
    let mut shared = orig.clone();
    let scale = Tensor::from_f32(&[2.5], &[1], b).unwrap();
    be.scale_grad_tensor(&mut shared, &scale).unwrap();
    assert_eq!(orig.to_f32_vec().unwrap(), vec![1.0, -2.0, 3.5, 4.0]);
    assert_eq!(shared.to_f32_vec().unwrap(), vec![2.5, -5.0, 8.75, 10.0]);

    // Shape & dtype validation.
    let mut g = Tensor::from_f32(&[1.0, 2.0], &[2], b).unwrap();
    let bad_shape = Tensor::from_f32(&[1.0, 2.0], &[2], b).unwrap();
    assert!(matches!(
        be.scale_grad_tensor(&mut g, &bad_shape),
        Err(OjasError::Shape {
            op: "scale_grad_tensor",
            ..
        })
    ));
    let bad_dtype = Tensor::from_u32(&[1], &[1], b).unwrap();
    assert!(matches!(
        be.scale_grad_tensor(&mut g, &bad_dtype),
        Err(OjasError::Dtype {
            op: "scale_grad_tensor",
            ..
        })
    ));

    // Non-finite scale, non-finite grad, and overflow.
    let nan_scale = Tensor::from_f32(&[f32::NAN], &[1], b).unwrap();
    assert!(matches!(
        be.scale_grad_tensor(&mut g, &nan_scale),
        Err(OjasError::NonFinite {
            op: "scale_grad_tensor"
        })
    ));
    let inf_scale = Tensor::from_f32(&[f32::INFINITY], &[1], b).unwrap();
    assert!(matches!(
        be.scale_grad_tensor(&mut g, &inf_scale),
        Err(OjasError::NonFinite {
            op: "scale_grad_tensor"
        })
    ));
    let mut huge = Tensor::from_f32(&[f32::MAX], &[1], b).unwrap();
    let two = Tensor::from_f32(&[2.0], &[1], b).unwrap();
    assert!(matches!(
        be.scale_grad_tensor(&mut huge, &two),
        Err(OjasError::NonFinite {
            op: "scale_grad_tensor"
        })
    ));
}

#[test]
fn autocast_scale_grad_tensor_stays_f32_and_clears_bf16_tag() {
    let raw = cpu();
    let ac = Autocast::new(raw);
    let b = ac.budget();
    let _guard = ac.autocast_region(AutocastMode::Bf16).unwrap();

    let g0 = ac.cast_bf16(&tensor(&[4, 5], 21, 2.0, b)).unwrap();
    let s0 = ac.cast_bf16(&tensor(&[1], 22, 1.5, b)).unwrap();
    assert!(g0.bf16_exact());
    assert!(s0.bf16_exact());

    let mut got = g0.clone();
    ac.scale_grad_tensor(&mut got, &s0).unwrap();
    assert!(
        !got.bf16_exact(),
        "scale_grad_tensor must tag output COMPUTE_F32"
    );

    let mut want = g0;
    cpu().scale_grad_tensor(&mut want, &s0).unwrap();
    assert_eq!(bits(&got), bits(&want));
}

#[test]
fn autocast_mode_tracks_nested_regions_and_poison() {
    let plain = cpu();
    assert_eq!(plain.autocast_mode().unwrap(), AutocastMode::Off);

    let ac = Autocast::new(plain);
    assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Off);
    {
        let _outer = ac.autocast_region(AutocastMode::Bf16).unwrap();
        assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Bf16);
        {
            let _inner = ac.autocast_region(AutocastMode::Off).unwrap();
            assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Off);
        }
        assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Bf16);
    }
    assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Off);

    // Out-of-order drop poisons the wrapper and autocast_mode fails closed.
    let first = ac.autocast_region(AutocastMode::Bf16).unwrap();
    let second = ac.autocast_region(AutocastMode::Off).unwrap();
    drop(first);
    drop(second);
    assert!(matches!(ac.autocast_mode(), Err(OjasError::Poisoned)));
}

/// Counting wrapper that verifies `Tape::scale_loss_grad` calls `scale_grad_tensor`
/// and never calls `linear_forward` or `download` during backward.
struct CountingBackend<B: Backend> {
    inner: B,
    scale_grad_tensor_calls: AtomicUsize,
    linear_forward_calls: AtomicUsize,
    download_calls: AtomicUsize,
}

impl<B: Backend> CountingBackend<B> {
    fn new(inner: B) -> Self {
        Self {
            inner,
            scale_grad_tensor_calls: AtomicUsize::new(0),
            linear_forward_calls: AtomicUsize::new(0),
            download_calls: AtomicUsize::new(0),
        }
    }
}

macro_rules! skip_counted {
    (download, { $($item:tt)* }) => {};
    (scale_grad_tensor, { $($item:tt)* }) => {};
    (linear_forward, { $($item:tt)* }) => {};
    ($name:ident, { $($item:tt)* }) => { $($item)* };
}

impl<B: Backend> BackendCore for CountingBackend<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, skip_counted, core }
    );

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.download_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.download(tensor)
    }
}

impl<B: Backend> BackendFloat for CountingBackend<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, skip_counted, float }
    );

    fn scale_grad_tensor(&self, grad: &mut Tensor, scale: &Tensor) -> Result<(), OjasError> {
        self.scale_grad_tensor_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.scale_grad_tensor(grad, scale)
    }
}

impl<B: Backend> BackendInt for CountingBackend<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, skip_counted, int }
    );
}

impl<B: Backend> BackendModule for CountingBackend<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, skip_counted, module }
    );

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        self.linear_forward_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.linear_forward(input, weight)
    }
}

#[test]
fn tape_scale_loss_grad_calls_scale_grad_tensor_without_linear_forward_or_readbacks() {
    let spy = CountingBackend::new(Autocast::new(cpu()));
    let b = spy.budget().clone();
    let mut tape = Tape::new(spy);

    let x_val = tensor(&[3, 4], 31, 0.8, &b);
    let w_val = tensor(&[5, 4], 32, 0.5, &b);
    let targets = Tensor::from_u32(&[1, 3, 0], &[3], &b).unwrap();

    let (x, w, loss) = {
        let _g = tape.backend().autocast_region(AutocastMode::Bf16).unwrap();
        let x = tape.leaf(x_val).unwrap();
        let w = tape.leaf(w_val).unwrap();
        let logits = tape.linear(x, w).unwrap();
        let ce = tape.cross_entropy(logits, targets, None).unwrap();
        // Make `ce` a non-root loss by multiplying by a scalar leaf before backward.
        let scale_leaf = tape
            .leaf(Tensor::from_f32(&[0.371_234_57], &[], &b).unwrap())
            .unwrap();
        let weighted = tape.mul(ce, scale_leaf).unwrap();
        (x, w, weighted)
    };

    let linear_fwd_after_forward = tape.backend().linear_forward_calls.load(Ordering::Relaxed);
    assert_eq!(linear_fwd_after_forward, 1);

    tape.backward(loss).unwrap();

    assert_eq!(
        tape.backend()
            .scale_grad_tensor_calls
            .load(Ordering::Relaxed),
        1,
        "non-root loss must scale via scale_grad_tensor"
    );
    assert_eq!(
        tape.backend().linear_forward_calls.load(Ordering::Relaxed),
        linear_fwd_after_forward,
        "scale_loss_grad must not call linear_forward (broadcast_scalar)"
    );
    assert_eq!(
        tape.backend().download_calls.load(Ordering::Relaxed),
        0,
        "scale_loss_grad must not read back to host"
    );
    assert!(tape.grad(x).is_some());
    assert!(tape.grad(w).is_some());
}

#[test]
fn checkpointed_nested_autocast_toggles_match_uncheckpointed_regardless_of_backward_mode() {
    let b = budget();
    let x_val = tensor(&[2, 6], 41, 0.9, &b);
    let w1_val = tensor(&[6, 6], 42, 0.4, &b);
    let w2_val = tensor(&[6, 6], 43, 0.4, &b);
    let w3_val = tensor(&[6, 6], 44, 0.4, &b);
    let q_val = tensor(&[1, 2, 3, 4], 45, 0.7, &b);
    let k_val = tensor(&[1, 2, 3, 4], 46, 0.7, &b);
    let v_val = tensor(&[1, 2, 3, 4], 47, 0.7, &b);

    let run = |use_checkpoint: bool, backward_mode: AutocastMode| -> Vec<Vec<u32>> {
        let mut tape = Tape::new(Autocast::new(cpu()));
        let x = tape.leaf(x_val.clone()).unwrap();
        let w1 = tape.leaf(w1_val.clone()).unwrap();
        let w2 = tape.leaf(w2_val.clone()).unwrap();
        let w3 = tape.leaf(w3_val.clone()).unwrap();
        let q = tape.leaf(q_val.clone()).unwrap();
        let k = tape.leaf(k_val.clone()).unwrap();
        let v = tape.leaf(v_val.clone()).unwrap();

        let build = |t: &mut Tape<Autocast<CpuBackend>>| -> Result<Vec<_>, OjasError> {
            // Segment toggles Bf16 -> Off -> Bf16 -> Off mid-closure, exercising
            // Linear, Rec::Add, and causal_sdpa across region transitions.
            let _outer = t.backend().autocast_region(AutocastMode::Bf16)?;
            let h1 = t.linear(x, w1)?;
            let h2 = {
                let _off = t.backend().autocast_region(AutocastMode::Off)?;
                let mid = t.linear(h1, w2)?;
                t.add(mid, h1)?
            };
            let h3 = t.linear(h2, w3)?;
            let sum_h = t.add(h3, h1)?;
            let attn = t.causal_sdpa(q, k, v, None)?;
            let attn_flat = t.reshape(attn, &[2, 12])?;
            let h_proj = t.concat(&[sum_h, sum_h], 1)?;
            let combined = t.add(attn_flat, h_proj)?;
            Ok(vec![combined])
        };

        let out = if use_checkpoint {
            tape.checkpoint(build).unwrap()[0]
        } else {
            build(&mut tape).unwrap()[0]
        };

        let _bwd_guard = tape.backend().autocast_region(backward_mode).unwrap();
        tape.backward(out).unwrap();
        drop(_bwd_guard);

        [x, w1, w2, w3, q, k, v]
            .into_iter()
            .map(|leaf| bits(tape.grad(leaf).unwrap()))
            .collect()
    };

    let unckpt_off = run(false, AutocastMode::Off);
    let ckpt_off = run(true, AutocastMode::Off);
    let unckpt_bf16 = run(false, AutocastMode::Bf16);
    let ckpt_bf16 = run(true, AutocastMode::Bf16);

    assert_eq!(
        ckpt_off, unckpt_off,
        "checkpointed vs uncheckpointed mismatch when backward runs in Off"
    );
    assert_eq!(
        ckpt_bf16, unckpt_bf16,
        "checkpointed vs uncheckpointed mismatch when backward runs in Bf16"
    );
    assert_eq!(
        ckpt_off, ckpt_bf16,
        "gradients must not drift with the backward thread's autocast mode"
    );

    // Sanity check: pure-f32 run differs from mixed-precision run so autocast had visible effect.
    let pure_f32: Vec<Vec<u32>> = {
        let mut tape = Tape::new(cpu());
        let x = tape.leaf(x_val).unwrap();
        let w1 = tape.leaf(w1_val).unwrap();
        let w2 = tape.leaf(w2_val).unwrap();
        let w3 = tape.leaf(w3_val).unwrap();
        let q = tape.leaf(q_val).unwrap();
        let k = tape.leaf(k_val).unwrap();
        let v = tape.leaf(v_val).unwrap();
        let h1 = tape.linear(x, w1).unwrap();
        let mid = tape.linear(h1, w2).unwrap();
        let h2 = tape.add(mid, h1).unwrap();
        let h3 = tape.linear(h2, w3).unwrap();
        let sum_h = tape.add(h3, h1).unwrap();
        let attn = tape.causal_sdpa(q, k, v, None).unwrap();
        let attn_flat = tape.reshape(attn, &[2, 12]).unwrap();
        let h_proj = tape.concat(&[sum_h, sum_h], 1).unwrap();
        let combined = tape.add(attn_flat, h_proj).unwrap();
        tape.backward(combined).unwrap();
        [x, w1, w2, w3, q, k, v]
            .into_iter()
            .map(|leaf| bits(tape.grad(leaf).unwrap()))
            .collect()
    };
    assert_ne!(
        ckpt_off, pure_f32,
        "mixed-precision autocast toggles must produce distinct bits from pure f32"
    );
}

#[test]
fn direct_autocast_attention_backward_matches_bf16_reference_when_backward_is_off() {
    let ac = Autocast::new(cpu());
    let b = ac.budget();
    let q = tensor(&[1, 2, 4, 8], 61, 1.0, b);
    let k = tensor(&[1, 2, 4, 8], 62, 1.0, b);
    let v = tensor(&[1, 2, 4, 8], 63, 1.0, b);
    let bias = tensor(&[1, 1, 4, 4], 64, 0.5, b);
    let gy = tensor(&[1, 2, 4, 8], 65, 1.0, b);
    let opts = AttentionOpts {
        causal: false,
        window: None,
        bias: Some(&bias),
        key_lens: None,
        ..Default::default()
    };

    // Causal SDPA: forward in Bf16, compare backward in Bf16 vs backward in Off.
    let (sdpa_out, sdpa_lse, sdpa_ref) = {
        let _g = ac.autocast_region(AutocastMode::Bf16).unwrap();
        let (out, lse) = ac.causal_sdpa_forward(&q, &k, &v, None).unwrap();
        let ref_grads = ac
            .causal_sdpa_backward(&q, &k, &v, &out, &lse, &gy, None)
            .unwrap();
        (out, lse, ref_grads)
    };
    assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Off);
    let sdpa_off = ac
        .causal_sdpa_backward(&q, &k, &v, &sdpa_out, &sdpa_lse, &gy, None)
        .unwrap();
    assert_eq!(bits(&sdpa_off.0), bits(&sdpa_ref.0), "causal_sdpa grad_q");
    assert_eq!(bits(&sdpa_off.1), bits(&sdpa_ref.1), "causal_sdpa grad_k");
    assert_eq!(bits(&sdpa_off.2), bits(&sdpa_ref.2), "causal_sdpa grad_v");

    // General Attention: forward in Bf16, compare backward in Bf16 vs backward in Off.
    let (attn_out, attn_lse, attn_ref) = {
        let _g = ac.autocast_region(AutocastMode::Bf16).unwrap();
        let (out, lse) = ac.attention_forward_saving(&q, &k, &v, opts).unwrap();
        let ref_grads = ac
            .attention_backward(&q, &k, &v, &out, &lse, &gy, opts, true)
            .unwrap();
        (out, lse, ref_grads)
    };
    assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Off);
    let attn_off = ac
        .attention_backward(&q, &k, &v, &attn_out, &attn_lse, &gy, opts, true)
        .unwrap();
    assert_eq!(bits(&attn_off.q), bits(&attn_ref.q), "attention grad_q");
    assert_eq!(bits(&attn_off.k), bits(&attn_ref.k), "attention grad_k");
    assert_eq!(bits(&attn_off.v), bits(&attn_ref.v), "attention grad_v");
    assert_eq!(
        bits(attn_off.bias.as_ref().unwrap()),
        bits(attn_ref.bias.as_ref().unwrap()),
        "attention grad_bias"
    );
}

#[test]
fn wgpu_tape_scale_loss_grad_matches_cpu_in_bf16_autocast() {
    let Some(wgpu) = open_or_skip(
        Gpu::Wgpu,
        "WgpuBackend::open",
        WgpuBackend::open(Budget::new(1 << 26)),
    ) else {
        return;
    };
    let cpu_be = cpu();

    let x_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.17 - 0.8).collect();
    let w_data: Vec<f32> = (0..20).map(|i| (i as f32) * 0.11 - 0.9).collect();
    let t_data: Vec<u32> = vec![1, 3, 0];
    let weight = 0.371_234_57_f32;

    // CPU reference.
    let (cpu_gx, cpu_gw) = {
        let mut tape = Tape::new(Autocast::new(cpu_be));
        let b = tape.backend().budget().clone();
        let x = tape
            .leaf(Tensor::from_f32(&x_data, &[3, 4], &b).unwrap())
            .unwrap();
        let w = tape
            .leaf(Tensor::from_f32(&w_data, &[5, 4], &b).unwrap())
            .unwrap();
        let targets = Tensor::from_u32(&t_data, &[3], &b).unwrap();
        let loss = {
            let _g = tape.backend().autocast_region(AutocastMode::Bf16).unwrap();
            let logits = tape.linear(x, w).unwrap();
            let ce = tape.cross_entropy(logits, targets, None).unwrap();
            let mul_w = tape
                .leaf(Tensor::from_f32(&[weight], &[], &b).unwrap())
                .unwrap();
            tape.mul(ce, mul_w).unwrap()
        };
        tape.backward(loss).unwrap();
        (bits(tape.grad(x).unwrap()), bits(tape.grad(w).unwrap()))
    };

    // wgpu run: zero device readbacks during backward, closely matching CPU.
    let (gpu_gx, gpu_gw) = {
        let mut tape = Tape::new(Autocast::new(wgpu));
        let b = tape.backend().budget().clone();
        let x = tape
            .leaf(Tensor::from_f32(&x_data, &[3, 4], &b).unwrap())
            .unwrap();
        let w = tape
            .leaf(Tensor::from_f32(&w_data, &[5, 4], &b).unwrap())
            .unwrap();
        let targets = Tensor::from_u32(&t_data, &[3], &b).unwrap();
        let loss = {
            let _g = tape.backend().autocast_region(AutocastMode::Bf16).unwrap();
            let logits = tape.linear(x, w).unwrap();
            let ce = tape.cross_entropy(logits, targets, None).unwrap();
            let mul_w = tape
                .leaf(Tensor::from_f32(&[weight], &[], &b).unwrap())
                .unwrap();
            tape.mul(ce, mul_w).unwrap()
        };
        let readbacks_before = b.device_readbacks();
        tape.backward(loss).unwrap();
        assert_eq!(
            b.device_readbacks(),
            readbacks_before,
            "Tape::backward must not read back to host"
        );
        let gx = tape.backend().download(tape.grad(x).unwrap()).unwrap();
        let gw = tape.backend().download(tape.grad(w).unwrap()).unwrap();
        tape.backend().sync().unwrap();
        (gx.to_f32_vec().unwrap(), gw.to_f32_vec().unwrap())
    };

    let cpu_gx_f: Vec<f32> = cpu_gx.into_iter().map(f32::from_bits).collect();
    let cpu_gw_f: Vec<f32> = cpu_gw.into_iter().map(f32::from_bits).collect();
    for (i, (&g, &c)) in gpu_gx.iter().zip(&cpu_gx_f).enumerate() {
        assert!((g - c).abs() <= 1e-4, "grad_x[{i}]: gpu={g} cpu={c}");
    }
    for (i, (&g, &c)) in gpu_gw.iter().zip(&cpu_gw_f).enumerate() {
        assert!((g - c).abs() <= 1e-4, "grad_w[{i}]: gpu={g} cpu={c}");
    }
}
