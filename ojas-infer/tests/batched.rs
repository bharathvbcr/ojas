//! Batched static KV-cache (`B >= 1`) parity across `CpuGpt` and
//! `DeviceDecoder` (CPU, wgpu, and Metal on macOS) for MHA, GQA, sliding-window
//! rings, per-sequence finish masks, and sampling penalties.

use ojas_core::{Backend, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_infer::{
    CpuGpt, DeviceDecoder, GenerateConfig, GptConfig, GptWeights, KvCache, SamplingConfig,
    SplitMix64,
};
use ojas_model::{param_table, Init, ModelParams};

const TOL: f64 = 1e-4;

fn spec(n_kv_head: usize, window: Option<usize>) -> GptConfig {
    GptConfig {
        vocab: 32,
        n_embd: 32,
        n_layer: 2,
        n_head: 4,
        n_kv_head,
        head_dim: 8,
        hidden: 64,
        max_seq: 32,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: true,
        window,
        ..GptConfig::tiny()
    }
}

fn weights(spec: &GptConfig, seed: u64, budget: &Budget) -> GptWeights {
    let mut r = SplitMix64::new(seed);
    let flat = param_table(spec)
        .unwrap()
        .iter()
        .map(|info| {
            let n = info.numel();
            let v: Vec<f32> = match (info.init, info.shape.as_slice()) {
                (Init::Ones, _) => (0..n).map(|_| (0.75 + 0.5 * r.next_f64()) as f32).collect(),
                (_, &[_, fan_in]) => {
                    let half =
                        info.name.ends_with("o_proj.weight") || info.name.ends_with("down.weight");
                    let scale = if half { 0.5 } else { 1.0 };
                    let a = scale * (3.0 / fan_in as f64).sqrt();
                    (0..n)
                        .map(|_| ((r.next_f64() * 2.0 - 1.0) * a) as f32)
                        .collect()
                }
                _ => (0..n).map(|_| (r.next_f64() - 0.5) as f32).collect(),
            };
            Tensor::from_f32(&v, &info.shape, budget).unwrap()
        })
        .collect();
    ModelParams::from_flat(spec, flat).unwrap()
}

fn prompts_for(batch: usize, len: usize, vocab: usize) -> Vec<Vec<u32>> {
    (0..batch)
        .map(|b| {
            (0..len)
                .map(|t| ((b * 7 + t * 5 + 1) % vocab) as u32)
                .collect()
        })
        .collect()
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

fn check_batched_parity<B: Backend>(name: &str, open: impl Fn() -> B) {
    let host = Budget::new(1 << 26);
    for (n_kv_head, window) in [(4, None), (2, None), (2, Some(6))] {
        let cfg = spec(n_kv_head, window);
        let w = weights(&cfg, 0xB47C + n_kv_head as u64, &host);
        let model = CpuGpt::new(&cfg, &w)
            .unwrap()
            .with_numerics(Numerics::Exact);

        for batch in [1usize, 4, 8] {
            let prompts = prompts_for(batch, 5, cfg.vocab);
            let prompt_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
            let steps = 6;

            // Ground truth: B independent single-sequence CpuGpt runs.
            let mut want_logits = Vec::with_capacity(batch);
            let mut want_greedy = Vec::with_capacity(batch);
            for p in &prompts {
                let mut c1 = KvCache::for_model(&model, cfg.max_seq, &host).unwrap();
                let l = model.forward_tokens(p, &mut c1).unwrap();
                want_logits.push(l);

                let mut c2 = KvCache::for_model(&model, cfg.max_seq, &host).unwrap();
                want_greedy.push(model.greedy_decode(p, &mut c2, steps).unwrap());
            }

            // Batched CpuGpt forward_batch + greedy_decode_batch.
            let mut bcache = KvCache::for_model_batched(&model, batch, cfg.max_seq, &host).unwrap();
            assert_eq!(bcache.batch_size(), batch);
            let blogits = model.forward_batch(&prompt_refs, &mut bcache).unwrap();
            assert_eq!(blogits.len(), batch);
            for (b, want) in want_logits.iter().enumerate() {
                let err = rel_err(&blogits[b], want);
                assert!(
                    err <= TOL,
                    "{name} CpuGpt forward_batch B={batch} kv={n_kv_head} win={window:?} seq={b}: {err:e}"
                );
            }
            bcache.reset();
            let cpu_greedy = model
                .greedy_decode_batch(&prompt_refs, &mut bcache, steps)
                .unwrap();
            assert_eq!(
                cpu_greedy, want_greedy,
                "{name} CpuGpt greedy_decode_batch B={batch} kv={n_kv_head} win={window:?}"
            );

            // Batched DeviceDecoder forward_batch + greedy_decode_batch.
            let mut dec = DeviceDecoder::new_batched(open(), &cfg, &w, batch, cfg.max_seq).unwrap();
            assert_eq!(dec.batch_size(), batch);
            let dlogits = dec.forward_batch(&prompt_refs).unwrap();
            assert_eq!(dlogits.len(), batch);
            for (b, want) in want_logits.iter().enumerate() {
                let err = rel_err(&dlogits[b], want);
                assert!(
                    err <= TOL,
                    "{name} DeviceDecoder forward_batch B={batch} kv={n_kv_head} win={window:?} seq={b}: {err:e}"
                );
            }
            dec.reset();
            let dev_greedy = dec.greedy_decode_batch(&prompt_refs, steps).unwrap();
            assert_eq!(
                dev_greedy, want_greedy,
                "{name} DeviceDecoder greedy_decode_batch B={batch} kv={n_kv_head} win={window:?}"
            );
        }
    }
}

#[test]
fn batched_kv_parity_on_cpu_backend() {
    check_batched_parity("cpu", || {
        CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact)
    });
}

#[test]
fn batched_kv_parity_on_wgpu_backend() {
    let probe = ojas_wgpu::WgpuBackend::open(Budget::new(1 << 24));
    if probe.is_err() {
        return;
    }
    drop(probe);
    check_batched_parity("wgpu", || {
        ojas_wgpu::WgpuBackend::open(Budget::new(1 << 27)).unwrap()
    });
}

#[cfg(target_os = "macos")]
#[test]
fn batched_kv_parity_on_metal_backend() {
    check_batched_parity("metal", || {
        ojas_metal::MetalBackend::new(Budget::new(1 << 27)).unwrap()
    });
}

#[test]
fn batched_generate_per_sequence_finish_masks_and_penalties() {
    let host = Budget::new(1 << 26);
    let cfg = spec(2, None);
    let w = weights(&cfg, 0xF1A5, &host);
    let model = CpuGpt::new(&cfg, &w)
        .unwrap()
        .with_numerics(Numerics::Exact);

    let batch = 4;
    let prompts = prompts_for(batch, 4, cfg.vocab);
    let prompt_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();

    // Run once without stop tokens to discover an early emitted token for seq 1.
    let mut cache = KvCache::for_model_batched(&model, batch, cfg.max_seq, &host).unwrap();
    let full = model
        .greedy_decode_batch(&prompt_refs, &mut cache, 6)
        .unwrap();
    let stop_tok = full[1][1];

    let g = GenerateConfig {
        sampling: SamplingConfig {
            temperature: 0.0,
            top_k: None,
            top_p: None,
            repetition_penalty: Some(1.2),
            frequency_penalty: Some(0.1),
            presence_penalty: Some(0.05),
        },
        seed: 77,
        max_new_tokens: 6,
        stop_tokens: vec![stop_tok],
    };

    cache.reset();
    let cpu_out = model.generate_batch(&prompt_refs, &mut cache, &g).unwrap();
    assert!(
        cache.finished()[1],
        "sequence 1 should be marked finished after emitting stop token {stop_tok}"
    );
    assert!(
        cpu_out[1].len() <= 6,
        "finished sequence should stop emitting"
    );
    if let Some(&last) = cpu_out[1].last() {
        assert_eq!(last, stop_tok);
    }

    // DeviceDecoder matches CpuGpt bit-for-bit on batched generation with finish masks and penalties.
    let cpu = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
    let mut dec = DeviceDecoder::new_batched(cpu, &cfg, &w, batch, cfg.max_seq).unwrap();
    let dev_out = dec.generate_batch(&prompt_refs, &g).unwrap();
    assert_eq!(dev_out, cpu_out);
    assert_eq!(dec.finished(), cache.finished());

    // reset() clears finish masks.
    cache.reset();
    dec.reset();
    assert!(cache.finished().iter().all(|&f| !f));
    assert!(dec.finished().iter().all(|&f| !f));
}

#[test]
fn batched_refusals() {
    let host = Budget::new(1 << 26);
    let cfg = spec(2, None);
    let w = weights(&cfg, 0xBAD, &host);
    let model = CpuGpt::new(&cfg, &w).unwrap();

    // batch_size == 0 is refused.
    assert!(matches!(
        KvCache::for_model_batched(&model, 0, cfg.max_seq, &host),
        Err(OjasError::Shape { .. })
    ));
    let cpu = CpuBackend::new(Budget::new(1 << 26));
    assert!(matches!(
        DeviceDecoder::new_batched(cpu, &cfg, &w, 0, cfg.max_seq),
        Err(OjasError::Shape { .. })
    ));

    // Single-sequence forward refuses a batched cache, and forward_batch refuses mismatched batch count.
    let mut cache = KvCache::for_model_batched(&model, 2, cfg.max_seq, &host).unwrap();
    assert!(matches!(
        model.forward_tokens(&[1, 2], &mut cache),
        Err(OjasError::Shape { .. })
    ));
    assert!(matches!(
        model.forward_batch(&[&[1, 2]], &mut cache),
        Err(OjasError::Shape { .. })
    ));
    // Jagged prompt lengths are refused.
    assert!(matches!(
        model.forward_batch(&[&[1, 2], &[3]], &mut cache),
        Err(OjasError::Shape { .. })
    ));
}
