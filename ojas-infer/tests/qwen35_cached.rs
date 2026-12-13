//! Parity, lifecycle, O(1) host-traffic, zero-checkpoint-allocation, and
//! benchmark tests for incremental cached [`Qwen35Decoder`].

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use ojas_core::{
    forward_backend_keep, forward_backend_methods, with_backend_methods, Backend, BackendCore,
    BackendFloat, BackendInt, BackendModule, Budget, DType, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_infer::{argmax_token, GenerateConfig, Qwen35Decoder, SamplingConfig, SplitMix64};
use ojas_io::{encode_f32_as, write_safetensors, CheckpointView, StDtype, TensorOut};
use ojas_model::qwen35::{
    forward_hidden, hf_tensors, load_hf, Qwen35Mixer, Qwen35Params, Qwen35Spec, Qwen35Tables,
};
use ojas_model::{ActivationCheckpoint, Eval};
use ojas_test_support::skip::{open_or_skip, Gpu};

fn hybrid_spec(max_positions: usize) -> Qwen35Spec {
    Qwen35Spec {
        vocab: 64,
        hidden: 24,
        intermediate: 48,
        layers: vec![
            Qwen35Mixer::GatedDeltaNet,
            Qwen35Mixer::GatedDeltaNet,
            Qwen35Mixer::Attention,
        ],
        q_heads: 2,
        kv_heads: 1,
        head_dim: 8,
        rotary_dim: 4,
        rope_theta: 10_000.0,
        gdn_heads: 2,
        gdn_key_dim: 8,
        gdn_value_dim: 8,
        conv_width: 4,
        eps: 1e-6,
        max_positions: Some(max_positions),
        reserved_token_ids: Vec::new(),
    }
}

fn make_weights(spec: &Qwen35Spec, seed: u64, budget: &Budget) -> Qwen35Params<Tensor> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "ojas-infer-qwen35-cached-{}-{id}.safetensors",
        std::process::id()
    ));

    let prefix = "model.";
    let mut rng = SplitMix64::new(seed);
    let tensors: Vec<(String, Vec<u64>, StDtype, Vec<u8>)> = hf_tensors(spec, prefix)
        .into_iter()
        .map(|info| {
            let n: usize = info.shape.iter().product();
            let vals: Vec<f32> = if info.name.ends_with(".A_log") {
                (0..n)
                    .map(|_| (-0.5 + 0.5 * rng.next_f64()) as f32)
                    .collect()
            } else if info.name.ends_with(".dt_bias") {
                (0..n)
                    .map(|_| (-2.0 + 1.0 * rng.next_f64()) as f32)
                    .collect()
            } else if info.name.ends_with("norm.weight") {
                (0..n)
                    .map(|_| (-0.1 + 0.2 * rng.next_f64()) as f32)
                    .collect()
            } else {
                let fan_in = info.shape.last().copied().unwrap_or(1).max(1);
                let scale = (1.0f64 / fan_in as f64).sqrt();
                (0..n)
                    .map(|_| ((rng.next_f64() * 2.0 - 1.0) * scale) as f32)
                    .collect()
            };
            let data = encode_f32_as(StDtype::F32, &vals).unwrap();
            let shape = info.shape.iter().map(|&d| d as u64).collect();
            (info.name, shape, StDtype::F32, data)
        })
        .collect();
    let outs: Vec<TensorOut<'_>> = tensors
        .iter()
        .map(|(name, shape, dtype, data)| TensorOut {
            name,
            dtype: *dtype,
            shape,
            data,
        })
        .collect();
    write_safetensors(&path, &outs, &[]).unwrap();
    let view = CheckpointView::open(&path).unwrap();
    let params = load_hf(spec, &view, prefix, DType::F32, DType::F32, budget).unwrap();
    let _ = std::fs::remove_file(&path);
    params
}

/// Uncached full-prefix logits for the last position using `forward_hidden`.
fn uncached_last_logits(
    be: &CpuBackend,
    spec: &Qwen35Spec,
    w: &Qwen35Params<Tensor>,
    tables: &Qwen35Tables,
    prefix: &[u32],
) -> Vec<f32> {
    let ids = Tensor::from_u32(prefix, &[1, prefix.len()], be.budget()).unwrap();
    let mut eval = Eval::new(be.clone());
    let hidden =
        forward_hidden(&mut eval, spec, w, &ids, tables, ActivationCheckpoint::Off).unwrap();
    let last = be
        .slice(&hidden, 1, prefix.len() - 1, 1)
        .unwrap()
        .reshape(&[1, spec.hidden])
        .unwrap();
    let logits = be.linear_forward(&last, &w.embed).unwrap();
    logits.to_f32_vec().unwrap()
}

/// Uncached full-prefix greedy decode reference.
fn uncached_greedy(
    be: &CpuBackend,
    spec: &Qwen35Spec,
    w: &Qwen35Params<Tensor>,
    tables: &Qwen35Tables,
    prompt: &[u32],
    max_new: usize,
) -> Vec<u32> {
    let mut prefix = prompt.to_vec();
    let mut out = Vec::with_capacity(max_new);
    for _ in 0..max_new {
        let logits = uncached_last_logits(be, spec, w, tables, &prefix);
        let next = argmax_token(&logits).unwrap();
        out.push(next);
        prefix.push(next);
    }
    out
}

/// Uncached full-prefix sampled decode reference using the same sampler rules.
fn uncached_sample(
    be: &CpuBackend,
    spec: &Qwen35Spec,
    w: &Qwen35Params<Tensor>,
    tables: &Qwen35Tables,
    prompt: &[u32],
    cfg: &GenerateConfig,
) -> Vec<u32> {
    let mut rng = SplitMix64::new(cfg.seed);
    let mut prefix = prompt.to_vec();
    let mut out = Vec::with_capacity(cfg.max_new_tokens);
    for _ in 0..cfg.max_new_tokens {
        let logits = uncached_last_logits(be, spec, w, tables, &prefix);
        let next = ojas_infer::sample_token(&logits, &cfg.sampling, &mut rng).unwrap();
        out.push(next);
        if cfg.stop_tokens.contains(&next) {
            break;
        }
        prefix.push(next);
    }
    out
}

fn max_rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1.0f64, |m, &v| m.max(f64::from(v.abs())));
    got.iter()
        .zip(want)
        .map(|(&g, &w)| (f64::from(g) - f64::from(w)).abs())
        .fold(0.0f64, f64::max)
        / scale
}

#[test]
fn qwen35_cached_forward_greedy_and_sampled_match_uncached_cpu() {
    let spec = hybrid_spec(48);
    let budget = Budget::new(1 << 26);
    let cpu_ref = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let w = make_weights(&spec, 0x935_0001, &budget);
    let tables = Qwen35Tables::new(&spec, 48, cpu_ref.budget()).unwrap();

    // 1. Multi-step forward(): prefill + single-token steps + warm multi-token chunk.
    let ids: Vec<u32> = (0..18u32)
        .map(|i| (i * 13 + 5) % spec.vocab as u32)
        .collect();
    let mut dec = Qwen35Decoder::new(
        CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact),
        &spec,
        &w,
        48,
    )
    .unwrap();
    let chunks: [&[u32]; 6] = [
        &ids[0..5],
        &ids[5..6],
        &ids[6..7],
        &ids[7..8],
        &ids[8..11],
        &ids[11..18],
    ];
    let mut end = 0usize;
    for (i, chunk) in chunks.iter().enumerate() {
        end += chunk.len();
        let got = dec.forward(chunk).unwrap();
        let want = uncached_last_logits(&cpu_ref, &spec, &w, &tables, &ids[..end]);
        let err = max_rel_err(&got, &want);
        assert!(err <= 1e-5, "chunk {i} (end={end}): rel err {err:e}");
    }
    assert_eq!(dec.len(), ids.len());

    // 2. Greedy decode parity.
    let prompt = &ids[..6];
    dec.reset();
    let got_greedy = dec.greedy_decode(prompt, 12, &[]).unwrap();
    let want_greedy = uncached_greedy(&cpu_ref, &spec, &w, &tables, prompt, 12);
    assert_eq!(got_greedy, want_greedy, "greedy_decode mismatch");

    // 3. Sampled decode parity across temperature=0, top_k=1, top_k=5, and full-row sampling.
    let configs = [
        GenerateConfig {
            max_new_tokens: 10,
            stop_tokens: vec![],
            sampling: SamplingConfig {
                temperature: 0.0,
                top_k: None,
                top_p: None,
            },
            seed: 7,
        },
        GenerateConfig {
            max_new_tokens: 10,
            stop_tokens: vec![],
            sampling: SamplingConfig {
                temperature: 0.8,
                top_k: Some(1),
                top_p: None,
            },
            seed: 11,
        },
        GenerateConfig {
            max_new_tokens: 10,
            stop_tokens: vec![],
            sampling: SamplingConfig {
                temperature: 0.9,
                top_k: Some(5),
                top_p: Some(0.95),
            },
            seed: 19,
        },
        GenerateConfig {
            max_new_tokens: 10,
            stop_tokens: vec![],
            sampling: SamplingConfig {
                temperature: 1.0,
                top_k: None,
                top_p: Some(0.9),
            },
            seed: 23,
        },
    ];
    for (idx, cfg) in configs.iter().enumerate() {
        dec.reset();
        let got = dec.generate(prompt, cfg).unwrap();
        let want = uncached_sample(&cpu_ref, &spec, &w, &tables, prompt, cfg);
        assert_eq!(got, want, "generate config {idx} mismatch");
    }
}

#[test]
fn qwen35_cached_wgpu_matches_uncached_cpu() {
    let Some(wgpu) = open_or_skip(
        Gpu::Wgpu,
        "qwen35_cached_wgpu_matches_uncached_cpu",
        ojas_wgpu::WgpuBackend::open(Budget::new(1 << 28)),
    ) else {
        return;
    };
    let spec = hybrid_spec(32);
    let budget = Budget::new(1 << 26);
    let cpu_ref = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let w = make_weights(&spec, 0x935_0002, &budget);
    let tables = Qwen35Tables::new(&spec, 32, cpu_ref.budget()).unwrap();
    let prompt = [3u32, 11, 27, 4, 19];

    let mut dec = Qwen35Decoder::new(wgpu, &spec, &w, 32).unwrap();
    let got_logits = dec.forward(&prompt).unwrap();
    let want_logits = uncached_last_logits(&cpu_ref, &spec, &w, &tables, &prompt);
    let err = max_rel_err(&got_logits, &want_logits);
    assert!(err <= 2e-4, "wgpu prefill logits rel err {err:e}");

    dec.reset();
    let t0 = dec.traffic();
    let got_greedy = dec.greedy_decode(&prompt, 8, &[]).unwrap();
    let t1 = dec.traffic();
    let want_greedy = uncached_greedy(&cpu_ref, &spec, &w, &tables, &prompt, 8);
    assert_eq!(got_greedy, want_greedy, "wgpu greedy mismatch");
    // On a device backend, greedy decode uploads only the prompt and reads back
    // 4 bytes per generated token (O(1) independent of vocab).
    assert_eq!(t1.uploads - t0.uploads, 1);
    assert_eq!(t1.upload_bytes - t0.upload_bytes, 4 * prompt.len() as u64);
    assert_eq!(t1.readbacks - t0.readbacks, 8);
    assert_eq!(t1.readback_bytes - t0.readback_bytes, 4 * 8);

    // top_k = 1 sampling reads back 8 bytes (value + id) per token and uploads only the prompt.
    dec.reset();
    let t2 = dec.traffic();
    let top1_cfg = GenerateConfig {
        max_new_tokens: 6,
        stop_tokens: vec![],
        sampling: SamplingConfig {
            temperature: 0.8,
            top_k: Some(1),
            top_p: None,
        },
        seed: 42,
    };
    let got_top1 = dec.generate(&prompt, &top1_cfg).unwrap();
    let t3 = dec.traffic();
    assert_eq!(got_top1.len(), 6);
    assert_eq!(t3.uploads - t2.uploads, 1);
    assert_eq!(t3.upload_bytes - t2.upload_bytes, 4 * prompt.len() as u64);
    assert_eq!(t3.readbacks - t2.readbacks, 2 * 6);
    assert_eq!(t3.readback_bytes - t2.readback_bytes, 8 * 6);
}

#[test]
fn qwen35_cached_lifecycle_reset_and_all_or_nothing_errors() {
    let spec = hybrid_spec(10);
    let budget = Budget::new(1 << 26);
    let w = make_weights(&spec, 0x935_0003, &budget);
    let mut dec = Qwen35Decoder::new(
        CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact),
        &spec,
        &w,
        10,
    )
    .unwrap();

    assert_eq!(dec.len(), 0);
    assert!(dec.is_empty());
    assert_eq!(dec.remaining(), 10);

    // Empty input refused, state unchanged.
    assert!(matches!(
        dec.forward(&[]),
        Err(OjasError::Shape {
            op: "Qwen35Decoder::forward",
            ..
        })
    ));
    assert_eq!(dec.len(), 0);

    // Valid prefill of 4 tokens.
    let prompt = [1u32, 2, 3, 4];
    let first = dec.forward(&prompt).unwrap();
    assert_eq!(dec.len(), 4);
    assert!(!dec.is_empty());
    assert_eq!(dec.remaining(), 6);

    // Out-of-range token id refused, len unchanged.
    assert!(matches!(
        dec.forward(&[spec.vocab as u32]),
        Err(OjasError::OutOfRange {
            op: "Qwen35Decoder::forward",
            ..
        })
    ));
    assert_eq!(dec.len(), 4);

    // Overflowing max_seq refused, len unchanged.
    assert!(matches!(
        dec.forward(&[0, 1, 2, 3, 4, 5, 6]),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert_eq!(dec.len(), 4);

    // Subsequent valid step still produces exact uncached logits.
    let next_got = dec.forward(&[5]).unwrap();
    let cpu_ref = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let tables = Qwen35Tables::new(&spec, 10, cpu_ref.budget()).unwrap();
    let next_want = uncached_last_logits(&cpu_ref, &spec, &w, &tables, &[1, 2, 3, 4, 5]);
    assert!(max_rel_err(&next_got, &next_want) <= 1e-5);
    assert_eq!(dec.len(), 5);

    // reset() restores exact initial behavior.
    dec.reset();
    assert_eq!(dec.len(), 0);
    assert!(dec.is_empty());
    assert_eq!(dec.remaining(), 10);
    let after_reset = dec.forward(&prompt).unwrap();
    assert_eq!(
        first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        after_reset.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "reset must reproduce bit-identical logits"
    );
}

/// Delegating backend wrapper that counts every `op` invocation by name.
struct CountingBackend<B> {
    inner: B,
    counts: Arc<Mutex<BTreeMap<&'static str, usize>>>,
}

impl<B> CountingBackend<B> {
    fn new(inner: B) -> (Self, Arc<Mutex<BTreeMap<&'static str, usize>>>) {
        let counts = Arc::new(Mutex::new(BTreeMap::new()));
        (
            Self {
                inner,
                counts: Arc::clone(&counts),
            },
            counts,
        )
    }

    fn record(&self, op: &'static str) -> Result<(), OjasError> {
        *self.counts.lock().unwrap().entry(op).or_insert(0) += 1;
        Ok(())
    }
}

impl<B: Backend> BackendCore for CountingBackend<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, record, forward_backend_keep, core }
    );
}

impl<B: Backend> BackendFloat for CountingBackend<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, record, forward_backend_keep, float }
    );
}

impl<B: Backend> BackendInt for CountingBackend<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, record, forward_backend_keep, int }
    );
}

impl<B: Backend> BackendModule for CountingBackend<B> {
    with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, record, forward_backend_keep, module }
    );
}

#[test]
fn qwen35_cached_decode_has_o1_host_traffic_and_zero_gdn_checkpoints() {
    let spec = hybrid_spec(64);
    let n_gdn_layers = spec
        .layers
        .iter()
        .filter(|m| matches!(m, Qwen35Mixer::GatedDeltaNet))
        .count();
    let budget = Budget::new(1 << 26);
    let w = make_weights(&spec, 0x935_0004, &budget);
    let (counting, counts) =
        CountingBackend::new(CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact));
    let mut dec = Qwen35Decoder::new(counting, &spec, &w, 64).unwrap();

    // Clear init-time op counts (e.g. norm precomputation).
    counts.lock().unwrap().clear();

    let prompt = [2u32, 7, 13, 21, 5, 9, 17, 31];
    let n = 16usize;
    let t0 = dec.traffic();
    let out = dec.greedy_decode(&prompt, n, &[]).unwrap();
    let t1 = dec.traffic();
    assert_eq!(out.len(), n);

    // 1. O(1) HostTraffic for greedy decode:
    //    - Only 1 upload (the prompt ids); 0 uploads per generated token.
    //    - On CPU (host tensors), 0 device readbacks; argmax_rows is called once per token.
    assert_eq!(t1.uploads - t0.uploads, 1, "only the prompt is uploaded");
    assert_eq!(
        t1.upload_bytes - t0.upload_bytes,
        4 * prompt.len() as u64,
        "upload bytes equal prompt ids only"
    );
    assert_eq!(
        t1.readbacks - t0.readbacks,
        0,
        "CPU host tensors require zero device readbacks"
    );
    assert_eq!(
        t1.readback_bytes - t0.readback_bytes,
        0,
        "CPU host tensors require zero device readback bytes"
    );

    // 2. Zero GDN checkpoint allocations, zero uncached conv1d, zero concat!
    {
        let map = counts.lock().unwrap();
        assert_eq!(
            map.get("chunked_gdn_forward").copied().unwrap_or(0),
            0,
            "chunked_gdn_forward (which allocates checkpoints) must never be called during decode"
        );
        assert_eq!(
            map.get("causal_conv1d_silu_forward").copied().unwrap_or(0),
            0,
            "uncached causal_conv1d_silu_forward must never be called during decode"
        );
        assert_eq!(
            map.get("concat").copied().unwrap_or(0),
            0,
            "concat must never be called during cached decode"
        );
        assert_eq!(
            map.get("gdn_step_forward").copied().unwrap_or(0),
            n_gdn_layers * n,
            "gdn_step_forward called once per GDN layer per step"
        );
        assert_eq!(
            map.get("causal_conv1d_silu_stateful_forward")
                .copied()
                .unwrap_or(0),
            3 * n_gdn_layers * n,
            "causal_conv1d_silu_stateful_forward called 3 times (q, k, v) per GDN layer per step"
        );
    }

    // 3. O(1) HostTraffic for top_k = 1 sampling:
    //    - 1 upload (prompt), 0 device readbacks on CPU.
    dec.reset();
    let t2 = dec.traffic();
    let cfg = GenerateConfig {
        max_new_tokens: n,
        stop_tokens: vec![],
        sampling: SamplingConfig {
            temperature: 0.8,
            top_k: Some(1),
            top_p: None,
        },
        seed: 99,
    };
    let out_top1 = dec.generate(&prompt, &cfg).unwrap();
    let t3 = dec.traffic();
    assert_eq!(out_top1.len(), n);
    assert_eq!(t3.uploads - t2.uploads, 1);
    assert_eq!(t3.upload_bytes - t2.upload_bytes, 4 * prompt.len() as u64);
    assert_eq!(t3.readbacks - t2.readbacks, 0);
    assert_eq!(t3.readback_bytes - t2.readback_bytes, 0);
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture to measure 256+256 Qwen3.5 decode latency and traffic"]
fn bench_qwen35_256_prompt_256_decode() {
    let prompt_len = 256usize;
    let gen_len = 256usize;
    let max_seq = prompt_len + gen_len;
    let spec = Qwen35Spec {
        vocab: 1024,
        hidden: 64,
        intermediate: 128,
        layers: vec![
            Qwen35Mixer::GatedDeltaNet,
            Qwen35Mixer::GatedDeltaNet,
            Qwen35Mixer::GatedDeltaNet,
            Qwen35Mixer::Attention,
        ],
        q_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        rotary_dim: 8,
        rope_theta: 10_000.0,
        gdn_heads: 4,
        gdn_key_dim: 16,
        gdn_value_dim: 16,
        conv_width: 4,
        eps: 1e-6,
        max_positions: Some(max_seq),
        reserved_token_ids: Vec::new(),
    };

    let budget = Budget::new(1 << 28);
    let w = make_weights(&spec, 0x256_0256, &budget);
    let prompt: Vec<u32> = (0..prompt_len as u32)
        .map(|i| (i * 37 + 11) % spec.vocab as u32)
        .collect();

    // Before: uncached full-prefix recomputation (PrefixStep baseline)
    let cpu_before = CpuBackend::new(Budget::new(1 << 28));
    let tables = Qwen35Tables::new(&spec, max_seq, cpu_before.budget()).unwrap();
    let t_before = Instant::now();
    let before_tokens = uncached_greedy(&cpu_before, &spec, &w, &tables, &prompt, gen_len);
    let before_ms = t_before.elapsed().as_secs_f64() * 1000.0;
    let before_token_evals: usize = (0..gen_len).map(|i| prompt_len + i).sum();
    let before_readback_bytes = (gen_len * spec.vocab * 4) as u64;
    let before_upload_bytes: u64 = (0..gen_len).map(|i| ((prompt_len + i) * 4) as u64).sum();

    // After: incremental cached Qwen35Decoder with stateful conv1d + GDN step + device argmax
    let mut dec =
        Qwen35Decoder::new(CpuBackend::new(Budget::new(1 << 28)), &spec, &w, max_seq).unwrap();
    let traffic_before = dec.traffic();
    let t_after = Instant::now();
    let after_tokens = dec.greedy_decode(&prompt, gen_len, &[]).unwrap();
    let after_ms = t_after.elapsed().as_secs_f64() * 1000.0;
    let traffic_after = dec.traffic();

    assert_eq!(
        after_tokens, before_tokens,
        "cached and uncached 256+256 greedy tokens must match"
    );

    let after_token_evals = prompt_len + gen_len - 1;
    let after_upload_bytes = traffic_after.upload_bytes - traffic_before.upload_bytes;
    let after_readback_bytes = traffic_after.readback_bytes - traffic_before.readback_bytes;
    let speedup = before_ms / after_ms;

    eprintln!(
        "\n=== Qwen3.5 256-prompt + 256-decode benchmark (CPU, 4 layers: 3 GDN + 1 Attn, V={}) ===",
        spec.vocab
    );
    eprintln!(
        "BEFORE (uncached prefix recompute): {:8.2} ms | token evals: {:6} | uploads: {:7} B | logit readbacks: {:7} B",
        before_ms, before_token_evals, before_upload_bytes, before_readback_bytes
    );
    eprintln!(
        "AFTER  (cached stateful decode):    {:8.2} ms | token evals: {:6} | uploads: {:7} B | argmax readbacks: {:6} B",
        after_ms, after_token_evals, after_upload_bytes, after_readback_bytes
    );
    eprintln!(
        "IMPROVEMENT: {:.2}x faster | {:.1}x fewer token evals | {:.1}x less upload | {:.1}x less readback",
        speedup,
        before_token_evals as f64 / after_token_evals as f64,
        before_upload_bytes as f64 / after_upload_bytes as f64,
        before_readback_bytes as f64 / after_readback_bytes as f64,
    );
}
