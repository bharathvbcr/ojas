//! Parity, lifecycle, error-handling, and `HostTraffic` regression tests for
//! incremental hybrid-cached [`Qwen35Decoder`].

use ojas_core::{Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_infer::{
    argmax_token, sample_token, GenerateConfig, Qwen35Decoder, SamplingConfig, SplitMix64,
};
use ojas_model::qwen35::{
    bind, forward_hidden, pinned_2b::qwen3_5_2b_spec, AttnParams, GdnParams, LayerParams,
    MixerParams, Qwen35Mixer, Qwen35Params, Qwen35Spec, Qwen35Tables,
};
use ojas_model::{ActivationCheckpoint, Eval, Graph};
use ojas_test_support::skip::{open_or_skip, Gpu};

const CPU_TOL: f64 = 1e-5;
const GPU_TOL: f64 = 1e-4;

fn tiny_spec(conv_width: usize) -> Qwen35Spec {
    Qwen35Spec {
        vocab: 32,
        hidden: 16,
        intermediate: 32,
        layers: vec![
            Qwen35Mixer::GatedDeltaNet,
            Qwen35Mixer::Attention,
            Qwen35Mixer::GatedDeltaNet,
            Qwen35Mixer::Attention,
        ],
        q_heads: 4,
        kv_heads: 2,
        head_dim: 8,
        rotary_dim: 4,
        rope_theta: 10_000.0,
        gdn_heads: 2,
        gdn_key_dim: 4,
        gdn_value_dim: 4,
        conv_width,
        eps: 1e-6,
        max_positions: Some(128),
        reserved_token_ids: Vec::new(),
        attn_output_gate: true,
        tie_word_embeddings: true,
        zero_centered_rmsnorm: true,
    }
}

fn fill_tensor(rng: &mut SplitMix64, shape: &[usize], scale: f32, budget: &Budget) -> Tensor {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n)
        .map(|_| ((rng.next_f64() * 2.0 - 1.0) as f32) * scale)
        .collect();
    Tensor::from_f32(&vals, shape, budget).unwrap()
}

fn make_params(spec: &Qwen35Spec, seed: u64, budget: &Budget) -> Qwen35Params<Tensor> {
    let mut rng = SplitMix64::new(seed);
    let d = spec.hidden;
    let inter = spec.intermediate;
    let embed = fill_tensor(&mut rng, &[spec.vocab, d], 0.08, budget);
    let norm = fill_tensor(&mut rng, &[d], 0.05, budget);
    let mut layers = Vec::with_capacity(spec.layers.len());
    for mixer_kind in &spec.layers {
        let mixer = match mixer_kind {
            Qwen35Mixer::GatedDeltaNet => {
                let ck = spec.gdn_heads * spec.gdn_key_dim;
                let cv = spec.gdn_heads * spec.gdn_value_dim;
                MixerParams::GatedDeltaNet(GdnParams {
                    wq: fill_tensor(&mut rng, &[ck, d], 0.08, budget),
                    wk: fill_tensor(&mut rng, &[ck, d], 0.08, budget),
                    wv: fill_tensor(&mut rng, &[cv, d], 0.08, budget),
                    wz: fill_tensor(&mut rng, &[cv, d], 0.08, budget),
                    wb: fill_tensor(&mut rng, &[spec.gdn_heads, d], 0.08, budget),
                    wa: fill_tensor(&mut rng, &[spec.gdn_heads, d], 0.08, budget),
                    conv_q: fill_tensor(&mut rng, &[ck, spec.conv_width], 0.1, budget),
                    conv_k: fill_tensor(&mut rng, &[ck, spec.conv_width], 0.1, budget),
                    conv_v: fill_tensor(&mut rng, &[cv, spec.conv_width], 0.1, budget),
                    a_log: fill_tensor(&mut rng, &[spec.gdn_heads], 0.05, budget),
                    dt_bias: fill_tensor(&mut rng, &[spec.gdn_heads], 0.05, budget),
                    norm: fill_tensor(&mut rng, &[spec.gdn_value_dim], 0.05, budget),
                    out: fill_tensor(&mut rng, &[d, cv], 0.08, budget),
                })
            }
            Qwen35Mixer::Attention => {
                let qd = spec.q_heads * spec.head_dim;
                let kvd = spec.kv_heads * spec.head_dim;
                MixerParams::Attention(AttnParams {
                    wq: fill_tensor(&mut rng, &[qd, d], 0.08, budget),
                    wgate: spec
                        .attn_output_gate
                        .then(|| fill_tensor(&mut rng, &[qd, d], 0.08, budget)),
                    wk: fill_tensor(&mut rng, &[kvd, d], 0.08, budget),
                    wv: fill_tensor(&mut rng, &[kvd, d], 0.08, budget),
                    wo: fill_tensor(&mut rng, &[d, qd], 0.08, budget),
                    q_norm: fill_tensor(&mut rng, &[spec.head_dim], 0.05, budget),
                    k_norm: fill_tensor(&mut rng, &[spec.head_dim], 0.05, budget),
                })
            }
        };
        layers.push(LayerParams {
            input_norm: fill_tensor(&mut rng, &[d], 0.05, budget),
            mixer,
            post_norm: fill_tensor(&mut rng, &[d], 0.05, budget),
            gate: fill_tensor(&mut rng, &[inter, d], 0.08, budget),
            up: fill_tensor(&mut rng, &[inter, d], 0.08, budget),
            down: fill_tensor(&mut rng, &[d, inter], 0.08, budget),
        });
    }
    Qwen35Params {
        embed,
        lm_head: (!spec.tie_word_embeddings)
            .then(|| fill_tensor(&mut rng, &[spec.vocab, d], 0.08, budget)),
        layers,
        norm,
    }
}

/// Uncached full-prefix reference logits using `ojas_model::qwen35::forward_hidden`
/// on `CpuBackend` (`Numerics::Exact`).
fn uncached_logits(
    spec: &Qwen35Spec,
    params: &Qwen35Params<Tensor>,
    prefix: &[u32],
    max_seq: usize,
) -> Vec<f32> {
    let cpu = CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact);
    let mut eval = Eval::new(cpu);
    let bound = bind(&mut eval, params).unwrap();
    let tables = Qwen35Tables::new(spec, max_seq, eval.backend().budget()).unwrap();
    let ids = Tensor::from_u32(prefix, &[1, prefix.len()], eval.backend().budget()).unwrap();
    let h = forward_hidden(
        &mut eval,
        spec,
        &bound,
        &ids,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let d = spec.hidden;
    let row_bytes = d * h.dtype().size();
    let last = h
        .narrow((prefix.len() - 1) * row_bytes, &[1, d], &[d, 1])
        .unwrap();
    let logits = eval.linear(&last, &bound.embed).unwrap();
    logits.to_f32_vec().unwrap()
}

fn uncached_greedy(
    spec: &Qwen35Spec,
    params: &Qwen35Params<Tensor>,
    prompt: &[u32],
    max_new_tokens: usize,
    stop_tokens: &[u32],
    max_seq: usize,
) -> Vec<u32> {
    let mut prefix = prompt.to_vec();
    let mut out = Vec::with_capacity(max_new_tokens);
    for _ in 0..max_new_tokens {
        let logits = uncached_logits(spec, params, &prefix, max_seq);
        let id = argmax_token(&logits).unwrap();
        out.push(id);
        if stop_tokens.contains(&id) {
            break;
        }
        prefix.push(id);
    }
    out
}

fn uncached_generate(
    spec: &Qwen35Spec,
    params: &Qwen35Params<Tensor>,
    prompt: &[u32],
    cfg: &GenerateConfig,
    max_seq: usize,
) -> Vec<u32> {
    let mut rng = SplitMix64::new(cfg.seed);
    let mut prefix = prompt.to_vec();
    let mut out = Vec::with_capacity(cfg.max_new_tokens);
    for _ in 0..cfg.max_new_tokens {
        let logits = uncached_logits(spec, params, &prefix, max_seq);
        let id = sample_token(&logits, &cfg.sampling, &mut rng).unwrap();
        out.push(id);
        if cfg.stop_tokens.contains(&id) {
            break;
        }
        prefix.push(id);
    }
    out
}

fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    if got.iter().chain(want).any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let scale = want.iter().fold(1.0f64, |m, v| m.max(f64::from(v.abs())));
    got.iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - f64::from(*w)).abs())
        .fold(0.0, f64::max)
        / scale
}

#[test]
fn qwen35_cached_forward_matches_uncached_across_conv_widths_and_chunks() {
    let host = Budget::new(1 << 26);
    for conv_width in [1usize, 4] {
        let spec = tiny_spec(conv_width);
        let params = make_params(&spec, 0xA000 + conv_width as u64, &host);
        let max_seq = 24;
        let tokens: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % spec.vocab as u32).collect();

        // Three chunking schedules:
        // 1) single-token-at-a-time from pos 0
        // 2) short prefill (< conv_width - 1) + decode + warm chunk
        // 3) long prefill (>= conv_width - 1) + decode + warm chunk
        let schedules: Vec<Vec<&[u32]>> = vec![
            tokens.chunks(1).collect(),
            vec![
                &tokens[0..2],
                &tokens[2..3],
                &tokens[3..4],
                &tokens[4..7],
                &tokens[7..12],
            ],
            vec![
                &tokens[0..5],
                &tokens[5..6],
                &tokens[6..7],
                &tokens[7..10],
                &tokens[10..12],
            ],
        ];

        for (sched_idx, chunks) in schedules.iter().enumerate() {
            let cpu = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
            let mut dec = Qwen35Decoder::new(cpu, &spec, &params, max_seq).unwrap();
            let mut seen = Vec::new();
            for (step_idx, chunk) in chunks.iter().enumerate() {
                let got = dec.forward(chunk).unwrap();
                seen.extend_from_slice(chunk);
                assert_eq!(dec.len(), seen.len());
                assert_eq!(dec.remaining(), max_seq - seen.len());
                let want = uncached_logits(&spec, &params, &seen, max_seq);
                let err = rel_err(&got, &want);
                assert!(
                    err <= CPU_TOL,
                    "conv_width={conv_width} sched={sched_idx} step={step_idx}: rel_err={err:e}"
                );
            }
        }
    }
}

#[test]
fn qwen35_cached_greedy_and_generate_match_uncached() {
    let host = Budget::new(1 << 26);
    let spec = tiny_spec(4);
    let params = make_params(&spec, 0xB001, &host);
    let max_seq = 32;
    let prompt = [1u32, 8, 15, 22, 4];

    let cpu = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new(cpu, &spec, &params, max_seq).unwrap();

    // Greedy decode without stop tokens.
    let want_greedy = uncached_greedy(&spec, &params, &prompt, 10, &[], max_seq);
    let got_greedy = dec.greedy_decode(&prompt, 10, &[]).unwrap();
    assert_eq!(got_greedy, want_greedy);
    assert_eq!(dec.len(), prompt.len() + 9);

    // Greedy decode with early stop token.
    let stop = [want_greedy[3]];
    dec.reset();
    let want_stop = uncached_greedy(&spec, &params, &prompt, 10, &stop, max_seq);
    let got_stop = dec.greedy_decode(&prompt, 10, &stop).unwrap();
    assert_eq!(got_stop, want_stop);
    assert_eq!(got_stop.last(), Some(&stop[0]));
    assert!(got_stop.len() <= 4);

    // Sampled generate across temperature=0, top_k=1, top_k>1, and full-row sampling.
    let configs = [
        GenerateConfig {
            max_new_tokens: 8,
            stop_tokens: vec![],
            sampling: SamplingConfig {
                temperature: 0.0,
                top_k: None,
                top_p: None,
                repetition_penalty: None,
                frequency_penalty: None,
                presence_penalty: None,
            },
            seed: 7,
        },
        GenerateConfig {
            max_new_tokens: 8,
            stop_tokens: vec![],
            sampling: SamplingConfig {
                temperature: 0.9,
                top_k: Some(1),
                top_p: None,
                repetition_penalty: None,
                frequency_penalty: None,
                presence_penalty: None,
            },
            seed: 13,
        },
        GenerateConfig {
            max_new_tokens: 8,
            stop_tokens: vec![],
            sampling: SamplingConfig {
                temperature: 0.8,
                top_k: Some(5),
                top_p: Some(0.9),
                repetition_penalty: None,
                frequency_penalty: None,
                presence_penalty: None,
            },
            seed: 42,
        },
        GenerateConfig {
            max_new_tokens: 8,
            stop_tokens: vec![],
            sampling: SamplingConfig {
                temperature: 1.0,
                top_k: None,
                top_p: Some(0.95),
                repetition_penalty: None,
                frequency_penalty: None,
                presence_penalty: None,
            },
            seed: 99,
        },
    ];
    for cfg in &configs {
        dec.reset();
        let want = uncached_generate(&spec, &params, &prompt, cfg, max_seq);
        let got = dec.generate(&prompt, cfg).unwrap();
        assert_eq!(got, want, "generate mismatch for {cfg:?}");
    }
}

#[test]
fn qwen35_2b_topology_cached_matches_uncached() {
    let base = qwen3_5_2b_spec();
    assert_eq!(base.layers.len(), 24);
    assert_eq!(base.conv_width, 4);
    // Keep Qwen3.5 2B's exact 24-layer hybrid schedule (18 GDN + 6 Attention),
    // 4:1 GQA ratio, 25% partial RoPE ratio, and conv_width = 4, with compact
    // dims so the test completes quickly on CPU.
    let spec = Qwen35Spec {
        vocab: 48,
        hidden: 16,
        intermediate: 32,
        layers: base.layers,
        q_heads: 4,
        kv_heads: 1,
        head_dim: 8,
        rotary_dim: 2,
        rope_theta: base.rope_theta,
        gdn_heads: 2,
        gdn_key_dim: 4,
        gdn_value_dim: 4,
        conv_width: base.conv_width,
        eps: base.eps,
        max_positions: Some(64),
        reserved_token_ids: Vec::new(),
        attn_output_gate: base.attn_output_gate,
        tie_word_embeddings: base.tie_word_embeddings,
        zero_centered_rmsnorm: base.zero_centered_rmsnorm,
    };
    let host = Budget::new(1 << 27);
    let params = make_params(&spec, 0x2B2B, &host);
    let max_seq = 24;
    let prompt = [3u32, 11, 27, 4, 19, 0];

    let cpu = CpuBackend::new(Budget::new(1 << 27)).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new(cpu, &spec, &params, max_seq).unwrap();

    let want_logits = uncached_logits(&spec, &params, &prompt, max_seq);
    let got_logits = dec.forward(&prompt).unwrap();
    assert!(rel_err(&got_logits, &want_logits) <= CPU_TOL);

    dec.reset();
    let want_tokens = uncached_greedy(&spec, &params, &prompt, 6, &[], max_seq);
    let got_tokens = dec.greedy_decode(&prompt, 6, &[]).unwrap();
    assert_eq!(got_tokens, want_tokens);
}

#[test]
fn qwen35_decoder_reset_reuses_weights_and_tables_cleanly() {
    let host = Budget::new(1 << 26);
    let spec = tiny_spec(4);
    let params = make_params(&spec, 0xC003, &host);
    let max_seq = 24;

    let cpu = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new(cpu, &spec, &params, max_seq).unwrap();
    assert!(dec.is_empty());
    assert_eq!(dec.len(), 0);
    assert_eq!(dec.remaining(), max_seq);

    let prompt_a = [2u32, 7, 13, 19];
    let prompt_b = [5u32, 1, 29, 8, 12];

    let out_a1 = dec.greedy_decode(&prompt_a, 6, &[]).unwrap();
    assert_eq!(dec.len(), prompt_a.len() + 5);

    dec.reset();
    assert!(dec.is_empty());
    assert_eq!(dec.len(), 0);
    assert_eq!(dec.remaining(), max_seq);

    let _out_b = dec.greedy_decode(&prompt_b, 5, &[]).unwrap();
    assert_eq!(dec.len(), prompt_b.len() + 4);

    dec.reset();
    let out_a2 = dec.greedy_decode(&prompt_a, 6, &[]).unwrap();
    assert_eq!(out_a1, out_a2);
}

#[test]
fn qwen35_decoder_error_handling_preserves_cache_position_and_state() {
    let host = Budget::new(1 << 26);
    let spec = tiny_spec(4);
    let params = make_params(&spec, 0xD004, &host);
    let max_seq = 8;

    let cpu = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new(cpu, &spec, &params, max_seq).unwrap();

    let prefix = [2u32, 5, 9];
    dec.forward(&prefix).unwrap();
    assert_eq!(dec.len(), 3);
    assert_eq!(dec.remaining(), 5);

    // Empty input -> Shape, cache unchanged.
    assert!(matches!(dec.forward(&[]), Err(OjasError::Shape { .. })));
    assert_eq!(dec.len(), 3);

    // Out-of-range token -> OutOfRange, cache unchanged.
    assert!(matches!(
        dec.forward(&[spec.vocab as u32]),
        Err(OjasError::OutOfRange { .. })
    ));
    assert_eq!(dec.len(), 3);

    // Capacity exceeded on forward -> CapacityExceeded, cache unchanged.
    assert!(matches!(
        dec.forward(&[1, 2, 3, 4, 5, 6]),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert_eq!(dec.len(), 3);

    // Capacity exceeded on greedy_decode -> CapacityExceeded, cache unchanged.
    assert!(matches!(
        dec.greedy_decode(&[1, 2, 3], 4, &[]),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert_eq!(dec.len(), 3);

    // Capacity exceeded on generate -> CapacityExceeded, cache unchanged.
    let cfg = GenerateConfig {
        max_new_tokens: 4,
        stop_tokens: vec![],
        sampling: SamplingConfig::greedy(),
        seed: 1,
    };
    assert!(matches!(
        dec.generate(&[1, 2, 3], &cfg),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert_eq!(dec.len(), 3);

    // Subsequent valid step matches uncached full prefix.
    let next = [11u32, 14];
    let got = dec.forward(&next).unwrap();
    assert_eq!(dec.len(), 5);
    let full: Vec<u32> = prefix.iter().chain(&next).copied().collect();
    let want = uncached_logits(&spec, &params, &full, max_seq);
    assert!(rel_err(&got, &want) <= CPU_TOL);
}

#[test]
fn qwen35_decoder_host_traffic_is_o1_per_token_cpu() {
    let host = Budget::new(1 << 26);
    let spec = tiny_spec(4);
    let params = make_params(&spec, 0xE005, &host);
    let max_seq = 32;
    let prompt = [3u32, 7, 11, 15, 19];
    let n = 16usize;

    let cpu = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new(cpu, &spec, &params, max_seq).unwrap();

    // Greedy decode: only the prompt is uploaded (pending device token reused).
    let t0 = dec.traffic();
    let out = dec.greedy_decode(&prompt, n, &[]).unwrap();
    let t1 = dec.traffic();
    assert_eq!(out.len(), n);
    assert_eq!(t1.uploads - t0.uploads, 1);
    assert_eq!(t1.upload_bytes - t0.upload_bytes, 4 * prompt.len() as u64);
    assert_eq!(t1.readbacks - t0.readbacks, 0);
    assert_eq!(t1.readback_bytes - t0.readback_bytes, 0);

    // Sampled decode with temperature = 0 (top_k = 1 path): 1 upload.
    dec.reset();
    let t0 = dec.traffic();
    let cfg_t0 = GenerateConfig {
        max_new_tokens: n,
        stop_tokens: vec![],
        sampling: SamplingConfig {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
        },
        seed: 1,
    };
    dec.generate(&prompt, &cfg_t0).unwrap();
    let t1 = dec.traffic();
    assert_eq!(t1.uploads - t0.uploads, 1);
    assert_eq!(t1.upload_bytes - t0.upload_bytes, 4 * prompt.len() as u64);

    // Sampled decode with top_k = 1: 1 upload.
    dec.reset();
    let t0 = dec.traffic();
    let cfg_k1 = GenerateConfig {
        max_new_tokens: n,
        stop_tokens: vec![],
        sampling: SamplingConfig {
            temperature: 0.8,
            top_k: Some(1),
            top_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
        },
        seed: 2,
    };
    dec.generate(&prompt, &cfg_k1).unwrap();
    let t1 = dec.traffic();
    assert_eq!(t1.uploads - t0.uploads, 1);
    assert_eq!(t1.upload_bytes - t0.upload_bytes, 4 * prompt.len() as u64);

    // Sampled decode with top_k > 1: host picks token, so 1 upload per step.
    dec.reset();
    let t0 = dec.traffic();
    let cfg_k5 = GenerateConfig {
        max_new_tokens: n,
        stop_tokens: vec![],
        sampling: SamplingConfig {
            temperature: 0.8,
            top_k: Some(5),
            top_p: Some(0.9),
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
        },
        seed: 3,
    };
    dec.generate(&prompt, &cfg_k5).unwrap();
    let t1 = dec.traffic();
    assert_eq!(t1.uploads - t0.uploads, n as u64);
}

#[test]
fn wgpu_qwen35_decoder_parity_and_host_traffic() {
    let opened = ojas_wgpu::WgpuBackend::open(Budget::new(1 << 30));
    let Some(backend) = open_or_skip(Gpu::Wgpu, "WgpuBackend::open", opened) else {
        return;
    };

    let host = Budget::new(1 << 26);
    let spec = tiny_spec(4);
    let params = make_params(&spec, 0xF006, &host);
    let max_seq = 24;
    let prompt = [2u32, 6, 10, 14, 18];
    let n = 8usize;

    let mut dec = Qwen35Decoder::new(backend, &spec, &params, max_seq).unwrap();

    // 1) Incremental forward parity vs CPU Exact uncached forward_hidden.
    let got_prefill = dec.forward(&prompt).unwrap();
    let want_prefill = uncached_logits(&spec, &params, &prompt, max_seq);
    assert!(
        rel_err(&got_prefill, &want_prefill) <= GPU_TOL,
        "wgpu prefill rel_err={:e}",
        rel_err(&got_prefill, &want_prefill)
    );
    let next_tok = [9u32];
    let got_step = dec.forward(&next_tok).unwrap();
    let full: Vec<u32> = prompt.iter().chain(&next_tok).copied().collect();
    let want_step = uncached_logits(&spec, &params, &full, max_seq);
    assert!(
        rel_err(&got_step, &want_step) <= GPU_TOL,
        "wgpu step rel_err={:e}",
        rel_err(&got_step, &want_step)
    );

    // 2) Greedy decode: 4 bytes readback per step, 1 upload total.
    dec.reset();
    let want_greedy = uncached_greedy(&spec, &params, &prompt, n, &[], max_seq);
    let t0 = dec.traffic();
    let got_greedy = dec.greedy_decode(&prompt, n, &[]).unwrap();
    let t1 = dec.traffic();
    assert_eq!(got_greedy, want_greedy);
    assert_eq!(t1.uploads - t0.uploads, 1);
    assert_eq!(t1.upload_bytes - t0.upload_bytes, 4 * prompt.len() as u64);
    assert_eq!(t1.readbacks - t0.readbacks, n as u64);
    assert_eq!(t1.readback_bytes - t0.readback_bytes, 4 * n as u64);

    // 3) Top-1 decode (temperature = 0): 8 bytes readback per step, 1 upload total.
    dec.reset();
    let cfg_t0 = GenerateConfig {
        max_new_tokens: n,
        stop_tokens: vec![],
        sampling: SamplingConfig {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
        },
        seed: 1,
    };
    let want_t0 = uncached_generate(&spec, &params, &prompt, &cfg_t0, max_seq);
    let t0 = dec.traffic();
    let got_t0 = dec.generate(&prompt, &cfg_t0).unwrap();
    let t1 = dec.traffic();
    assert_eq!(got_t0, want_t0);
    assert_eq!(t1.uploads - t0.uploads, 1);
    assert_eq!(t1.upload_bytes - t0.upload_bytes, 4 * prompt.len() as u64);
    assert_eq!(t1.readback_bytes - t0.readback_bytes, 8 * n as u64);
}

fn log_softmax_token(logits: &[f32], token: u32) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits.iter().map(|&x| f64::from((x - max).exp())).sum();
    (logits[token as usize] - max) - (sum_exp.ln() as f32)
}

fn uncached_all_logits(
    spec: &Qwen35Spec,
    params: &Qwen35Params<Tensor>,
    tokens: &[u32],
    max_seq: usize,
) -> Vec<Vec<f32>> {
    let cpu = CpuBackend::new(Budget::new(1 << 28)).with_numerics(Numerics::Exact);
    let mut eval = Eval::new(cpu);
    let bound = bind(&mut eval, params).unwrap();
    let tables = Qwen35Tables::new(spec, max_seq, eval.backend().budget()).unwrap();
    let ids = Tensor::from_u32(tokens, &[1, tokens.len()], eval.backend().budget()).unwrap();
    let h = forward_hidden(
        &mut eval,
        spec,
        &bound,
        &ids,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let d = spec.hidden;
    let h_2d = h.narrow(0, &[tokens.len(), d], &[d, 1]).unwrap();
    let logits = eval.linear(&h_2d, &bound.embed).unwrap();
    let flat = logits.to_f32_vec().unwrap();
    let v = spec.vocab;
    (0..tokens.len())
        .map(|i| flat[i * v..(i + 1) * v].to_vec())
        .collect()
}

#[test]
fn qwen35_snapshot_fork_and_candidate_scoring_match_exact_cpu() {
    let host = Budget::new(1 << 26);
    let spec = tiny_spec(4);
    let params = make_params(&spec, 0xA11CE, &host);
    let max_seq = 24;
    let prefix = [3u32, 7, 11, 15, 19];
    let cand_a = [2u32, 5, 8];
    let cand_b = [13u32, 17, 21, 25, 29];

    let backend = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new(backend, &spec, &params, max_seq).unwrap();

    // Prefill once and take a reusable snapshot (both GDN recurrent/conv state and attention KV).
    let (snap, prefix_last_logits) = dec.prefill_for_scoring(&prefix).unwrap();
    assert_eq!(snap.len(), prefix.len());
    assert_eq!(dec.len(), prefix.len());

    // Score candidate A and candidate B from the same snapshot without re-running the prefix.
    let score_a = dec
        .score_candidate_from_snapshot(&snap, &prefix_last_logits, &cand_a)
        .unwrap();
    let score_b = dec
        .score_candidate_from_snapshot(&snap, &prefix_last_logits, &cand_b)
        .unwrap();

    // Verify snapshot was not mutated by scoring A or B: scoring A again yields bit-identical output.
    let score_a_again = dec
        .score_candidate_from_snapshot(&snap, &prefix_last_logits, &cand_a)
        .unwrap();
    assert_eq!(score_a, score_a_again);

    // Compare each candidate's per-token logprobs against independent full-sequence uncached forwards.
    for (cand, got) in [(&cand_a[..], &score_a), (&cand_b[..], &score_b)] {
        let mut full = prefix.to_vec();
        full.extend_from_slice(cand);
        let all_ref = uncached_all_logits(&spec, &params, &full, max_seq);
        assert_eq!(got.len(), cand.len());
        for (i, &tok) in cand.iter().enumerate() {
            let want = log_softmax_token(&all_ref[prefix.len() + i - 1], tok);
            assert!(
                (got[i] - want).abs() <= 1e-5,
                "qwen35 candidate token {i} (id={tok}) got={} want={want}",
                got[i]
            );
        }
    }

    // Verify restore produces the exact same continuation as uncached forward.
    dec.restore(&snap).unwrap();
    assert_eq!(dec.len(), prefix.len());
    let next_a = dec.forward(&cand_a).unwrap();
    let mut full_a = prefix.to_vec();
    full_a.extend_from_slice(&cand_a);
    let want_a = uncached_logits(&spec, &params, &full_a, max_seq);
    assert!(rel_err(&next_a, &want_a) <= CPU_TOL);
}

#[test]
fn qwen35_snapshot_refuses_capacity_exceeded_without_mutating_cache() {
    let host = Budget::new(1 << 26);
    let spec = tiny_spec(4);
    let params = make_params(&spec, 0xB0D9, &host);
    let max_seq = 16;
    let prefix = [1u32, 4, 9, 12];

    let budget = Budget::new(1 << 24);
    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut dec = Qwen35Decoder::new(backend, &spec, &params, max_seq).unwrap();
    let _ = dec.forward(&prefix).unwrap();
    assert_eq!(dec.len(), prefix.len());

    // Exhaust almost all remaining budget so snapshot allocation must be refused upfront.
    let remaining = budget
        .cap_bytes()
        .saturating_sub(budget.live_bytes().unwrap());
    let filler_elems = (remaining / 4).saturating_sub(1) as usize;
    let _pin = if filler_elems > 0 {
        Some(Tensor::zeros(&[filler_elems], ojas_core::DType::F32, &budget).unwrap())
    } else {
        None
    };

    let err = match dec.snapshot() {
        Ok(_) => panic!("expected CapacityExceeded"),
        Err(e) => e,
    };
    assert!(
        matches!(err, OjasError::CapacityExceeded { .. }),
        "expected CapacityExceeded, got {err:?}"
    );
    // Live cache length and subsequent forward remain intact.
    assert_eq!(dec.len(), prefix.len());
    drop(_pin);
    let cont = dec.forward(&[6u32]).unwrap();
    let mut full = prefix.to_vec();
    full.push(6);
    let want = uncached_logits(&spec, &params, &full, max_seq);
    assert!(rel_err(&cont, &want) <= CPU_TOL);
}
