//! Starter example: KV-cached generation and greedy decoding with `CpuGpt`.

#![forbid(unsafe_code)]

fn main() {
    // snippet:start using_ojas_inference_generate
    use ojas_core::Budget;
    use ojas_infer::{CpuGpt, GenerateConfig, KvCache, SamplingConfig};
    use ojas_model::{init_params, ModelParams, ModelSpec};

    let budget = Budget::new(1 << 26);
    let spec = ModelSpec::tiny();
    let weights = ModelParams::from_flat(&spec, init_params(&spec, 7, &budget).unwrap()).unwrap();
    let model = CpuGpt::new(&spec, &weights).unwrap();
    let prompt = [3u32, 9, 14];

    let mut cache = KvCache::for_model(&model, spec.max_seq, &budget).unwrap();
    let sampled = model
        .generate(
            &prompt,
            &mut cache,
            &GenerateConfig {
                sampling: SamplingConfig {
                    temperature: 1.5,
                    top_k: None,
                    top_p: None,
                },
                seed: 77,
                max_new_tokens: 12,
                stop_tokens: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(sampled.len(), 12);

    // Temperature 0 is greedy and matches greedy_decode token for token.
    cache.reset();
    let greedy = model
        .generate(
            &prompt,
            &mut cache,
            &GenerateConfig {
                sampling: SamplingConfig {
                    temperature: 0.0,
                    top_k: None,
                    top_p: None,
                },
                seed: 1,
                max_new_tokens: 12,
                stop_tokens: Vec::new(),
            },
        )
        .unwrap();
    cache.reset();
    assert_eq!(
        greedy,
        model.greedy_decode(&prompt, &mut cache, 12).unwrap()
    );
    // snippet:end using_ojas_inference_generate
    println!("inference ok: greedy={greedy:?}");
}
