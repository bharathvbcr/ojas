//! Integration tests for PagedKvPool, ContinuousBatchScheduler, and
//! low-precision (BF16 / FP8 E4M3FN) KV-cache inference.

use ojas_core::{Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_infer::{
    ContinuousBatchScheduler, DeviceDecoder, KvCacheDType, ModelParams, ModelSpec, PagedKvConfig,
    PagedKvPool, SchedulerConfig, SequenceRequest,
};
use ojas_model::param_table;

fn test_spec() -> ModelSpec {
    ModelSpec {
        vocab: 64,
        max_seq: 64,
        n_layer: 2,
        n_head: 4,
        n_kv_head: 2,
        n_embd: 32,
        head_dim: 8,
        hidden: 64,
        tie_embeddings: true,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        window: None,
        ..ModelSpec::tiny()
    }
}

fn make_model(spec: &ModelSpec, budget: &Budget) -> ModelParams<Tensor> {
    let table = param_table(spec).expect("param_table");
    let mut flat = Vec::with_capacity(table.len());
    for (idx, info) in table.iter().enumerate() {
        let n: usize = info.shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let is_norm = info.name.contains("norm");
                if is_norm {
                    1.0 + (((idx * 31 + i * 17) % 11) as f32 - 5.0) * 0.01
                } else {
                    (((idx * 131 + i * 37 + 7) % 97) as f32 - 48.0) * 0.005
                }
            })
            .collect();
        flat.push(Tensor::from_f32(&vals, &info.shape, budget).expect("param tensor"));
    }
    ModelParams::from_flat(spec, flat).expect("from_flat")
}

#[test]
fn continuous_batching_10_variable_length_sequences_matches_single_sequence_greedy() {
    let budget = Budget::new(128 << 20);
    let spec = test_spec();
    let params = make_model(&spec, &budget);

    // 10 variable-length prompts with different generation lengths.
    let prompts: Vec<(Vec<u32>, usize)> = vec![
        (vec![1, 5, 9], 6),
        (vec![2, 10, 20, 30, 40, 50, 60], 4),
        (vec![3], 8),
        (vec![4, 8, 12, 16, 20], 5),
        (vec![7, 14, 21, 28, 35, 42, 49, 56, 63], 3),
        (vec![11, 22], 7),
        (vec![13, 26, 39, 52], 6),
        (vec![15, 30, 45, 60, 1, 2, 3, 4], 5),
        (vec![19, 38, 57, 12, 24, 36], 4),
        (vec![25, 50, 10, 20], 7),
    ];
    assert!(prompts.len() >= 8);

    // Reference: single-sequence greedy outputs from DeviceDecoder.
    let mut expected: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
    for (prompt, max_new) in &prompts {
        let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
        let mut dec = DeviceDecoder::new(backend, &spec, &params, spec.max_seq).unwrap();
        let mut gen = Vec::with_capacity(*max_new);
        let mut tok = dec.forward_greedy(prompt).unwrap();
        gen.push(tok);
        for _ in 1..*max_new {
            tok = dec.forward_greedy(&[tok]).unwrap();
            gen.push(tok);
        }
        expected.push(gen);
    }

    // Continuous-batching scheduler with small block_size=4 and max_batch_tokens=12
    // so prefill chunks and 1-token decodes are mixed across iterations, and finished
    // sequences must release blocks for later ones.
    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let sched_cfg = SchedulerConfig::new(PagedKvConfig::new(4, 24), 12, 6);
    let mut sched = ContinuousBatchScheduler::new(backend, &spec, &params, sched_cfg).unwrap();

    for (prompt, max_new) in &prompts {
        sched
            .submit(SequenceRequest::greedy(prompt.clone(), *max_new))
            .unwrap();
    }

    let mut saw_mixed_step = false;
    let mut all_completed = Vec::new();
    while sched.active_count() > 0 || sched.waiting_count() > 0 {
        let report = sched.step().unwrap();
        if report.prefill_tokens > 0 && report.decode_tokens > 0 {
            saw_mixed_step = true;
        }
        all_completed.extend(report.completed);
    }
    assert!(
        saw_mixed_step,
        "scheduler must mix prefill chunks and decode steps in at least one iteration"
    );

    // Every physical KV block must be reclaimed after all sequences finish.
    assert_eq!(sched.pool().used_blocks(), 0);
    assert_eq!(sched.pool().free_blocks(), sched.pool().num_blocks());

    // Match single-sequence greedy outputs token-for-token.
    all_completed.sort_by_key(|o| o.id);
    assert_eq!(all_completed.len(), expected.len());
    for (i, (got, want)) in all_completed.iter().zip(&expected).enumerate() {
        assert!(got.finished);
        assert_eq!(
            &got.generated, want,
            "sequence {i} greedy tokens diverged from single-sequence reference"
        );
    }
}

#[test]
fn paged_kv_pool_refuses_overflow_with_capacity_exceeded() {
    let budget = Budget::new(32 << 20);
    let spec = test_spec();
    let backend = CpuBackend::new(budget.clone());
    let mut pool = PagedKvPool::new(&backend, &spec, PagedKvConfig::new(4, 3)).unwrap();
    assert_eq!(pool.free_blocks(), 3);

    let mut t1 = ojas_infer::BlockTable::default();
    let (slots, new_blks) = pool.reserve_slots(&mut t1, 6).unwrap();
    assert_eq!(slots.len(), 6);
    assert_eq!(new_blks, 2);
    pool.commit(&mut t1, 6);
    assert_eq!(pool.free_blocks(), 1);

    // Asking for 5 more tokens on a second sequence requires 2 blocks, but only 1 is free.
    let mut t2 = ojas_infer::BlockTable::default();
    let err = pool.reserve_slots(&mut t2, 5).unwrap_err();
    assert!(
        matches!(err, OjasError::CapacityExceeded { .. }),
        "expected CapacityExceeded, got {err:?}"
    );
    // Refusal must not leak or mutate state.
    assert_eq!(pool.free_blocks(), 1);
    assert!(t2.is_empty());

    // Freeing t1 reclaims both blocks.
    pool.free_sequence(&mut t1);
    assert_eq!(pool.free_blocks(), 3);
    assert!(t1.is_empty());
}

#[test]
fn low_precision_kv_cache_reduces_memory_and_stays_within_logit_tolerance() {
    let budget = Budget::new(128 << 20);
    let spec = test_spec();
    let params = make_model(&spec, &budget);
    let prompt = vec![3u32, 7, 15, 31, 42, 19, 8, 2];

    let run = |kv_dtype: KvCacheDType| -> (usize, Vec<f32>, Vec<u32>) {
        let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
        let mut dec =
            DeviceDecoder::new_with_kv_dtype(backend, &spec, &params, 32, kv_dtype).unwrap();
        let kv_bytes = dec.kv_bytes();
        let logits = dec.forward(&prompt).unwrap();
        let mut toks = Vec::new();
        let first = ojas_infer::argmax_token(&logits).unwrap();
        toks.push(first);
        let mut cur = first;
        for _ in 0..4 {
            cur = dec.forward_greedy(&[cur]).unwrap();
            toks.push(cur);
        }
        (kv_bytes, logits, toks)
    };

    let (bytes_f32, logits_f32, _toks_f32) = run(KvCacheDType::F32);
    let (bytes_bf16, logits_bf16, _toks_bf16) = run(KvCacheDType::Bf16);
    let (bytes_fp8, logits_fp8, _toks_fp8) = run(KvCacheDType::Fp8E4m3);

    assert_eq!(bytes_bf16 * 2, bytes_f32, "BF16 KV must halve KV footprint");
    assert_eq!(bytes_fp8 * 4, bytes_f32, "FP8 KV must quarter KV footprint");

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let bf16_err = max_diff(&logits_f32, &logits_bf16);
    let fp8_err = max_diff(&logits_f32, &logits_fp8);
    assert!(
        bf16_err < 5e-2,
        "BF16 KV logit max abs error {bf16_err} exceeded tolerance 5e-2"
    );
    assert!(
        fp8_err < 2e-1,
        "FP8 KV logit max abs error {fp8_err} exceeded tolerance 2e-1"
    );

    // Also verify ContinuousBatchScheduler works end-to-end with BF16 and FP8 paged pools.
    for kv_dtype in [KvCacheDType::Bf16, KvCacheDType::Fp8E4m3] {
        let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
        let cfg = SchedulerConfig::new(PagedKvConfig::new(4, 16).with_kv_dtype(kv_dtype), 8, 4);
        let mut sched = ContinuousBatchScheduler::new(backend, &spec, &params, cfg).unwrap();
        sched
            .submit(SequenceRequest::greedy(prompt.clone(), 4))
            .unwrap();
        let outs = sched.run_to_completion().unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].generated.len(), 4);
        assert_eq!(sched.pool().used_blocks(), 0);
    }
}

#[test]
fn gguf_and_onnx_decoder_fixtures_run_and_match_reference_logits() {
    use ojas_core::HostSlice;
    use ojas_io::{
        encode_gguf, encode_onnx_model, GgufDtype, GgufFile, GgufTensorOut, GgufValue, OnnxDtype,
        OnnxModel, OnnxTensorOut,
    };

    let budget = Budget::new(256 * 1024 * 1024);
    let spec = test_spec();
    let params = make_model(&spec, &budget);
    let table = param_table(&spec).unwrap();
    let prompt = vec![1u32, 3, 5, 7, 9];

    // Reference forward pass.
    let ref_backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut ref_dec = DeviceDecoder::new(ref_backend, &spec, &params, 32).unwrap();
    let ref_logits = ref_dec.forward(&prompt).unwrap();

    // Serialize all named tensors in param_table order.
    let named: Vec<(String, Vec<usize>, Vec<u8>)> = table
        .iter()
        .zip(params.into_flat())
        .map(|(info, t)| {
            let vals = match t.host_slice().unwrap() {
                HostSlice::F32(s) => s,
                other => panic!("expected F32 param {}, got {other:?}", info.name),
            };
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            (info.name.clone(), t.shape().to_vec(), raw)
        })
        .collect();

    // 1. GGUF v3 fixture -> parse -> reconstruct ModelParams -> run DeviceDecoder.
    let gguf_outs: Vec<GgufTensorOut<'_>> = named
        .iter()
        .map(|(name, shape, raw)| GgufTensorOut {
            name,
            shape,
            dtype: GgufDtype::F32,
            data: raw,
        })
        .collect();
    let gguf_meta = [
        ("general.architecture", GgufValue::String("gpt".into())),
        ("gpt.block_count", GgufValue::U32(spec.n_layer as u32)),
    ];
    let gguf_bytes = encode_gguf(3, &gguf_meta, &gguf_outs).unwrap();
    let gguf = GgufFile::parse(gguf_bytes).unwrap();
    let mut gguf_map = gguf.read_all_f32(&budget).unwrap();
    let gguf_flat: Vec<Tensor> = table
        .iter()
        .map(|info| gguf_map.remove(&info.name).unwrap())
        .collect();
    let gguf_params = ModelParams::from_flat(&spec, gguf_flat).unwrap();
    let gguf_backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut gguf_dec = DeviceDecoder::new(gguf_backend, &spec, &gguf_params, 32).unwrap();
    let gguf_logits = gguf_dec.forward(&prompt).unwrap();
    assert_eq!(
        gguf_logits, ref_logits,
        "GGUF-imported decoder logits must match reference"
    );

    // 2. ONNX fixture -> parse -> reconstruct ModelParams -> run DeviceDecoder.
    let onnx_outs: Vec<OnnxTensorOut<'_>> = named
        .iter()
        .map(|(name, shape, raw)| OnnxTensorOut {
            name,
            shape,
            dtype: OnnxDtype::F32,
            data: raw,
        })
        .collect();
    let onnx_bytes = encode_onnx_model(9, "ojas-test", "tiny-decoder", 19, &onnx_outs).unwrap();
    let onnx = OnnxModel::parse(&onnx_bytes).unwrap();
    let mut onnx_map = onnx.read_all_f32(&budget).unwrap();
    let onnx_flat: Vec<Tensor> = table
        .iter()
        .map(|info| onnx_map.remove(&info.name).unwrap())
        .collect();
    let onnx_params = ModelParams::from_flat(&spec, onnx_flat).unwrap();
    let onnx_backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut onnx_dec = DeviceDecoder::new(onnx_backend, &spec, &onnx_params, 32).unwrap();
    let onnx_logits = onnx_dec.forward(&prompt).unwrap();
    assert_eq!(
        onnx_logits, ref_logits,
        "ONNX-imported decoder logits must match reference"
    );
}
