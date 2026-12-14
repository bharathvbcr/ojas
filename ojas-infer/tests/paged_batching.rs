//! Integration tests for [`BatchScheduler`]: concurrent variable-length
//! chunked-prefill + batched-decode serving on CPU and Wgpu (`F32`, `Bf16`, `Q8`),
//! parity with single-sequence [`DeviceDecoder`], concurrency caps, deadline
//! eviction without sibling corruption, and zero leaked `Budget` bytes.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use ojas_core::{Budget, KvPageDType, Numerics, OjasError};
use ojas_cpu::CpuBackend;
use ojas_infer::{
    BatchScheduler, BatchSchedulerConfig, CancelReason, DeviceDecoder, GenerateConfig, ModelParams,
    ModelSpec, SamplingConfig, SequenceRequest, StepEvent,
};

fn tiny_spec() -> ModelSpec {
    ModelSpec {
        vocab: 64,
        n_embd: 32,
        n_head: 4,
        n_kv_head: 2,
        head_dim: 8,
        hidden: 64,
        n_layer: 2,
        max_seq: 64,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
        window: None,
    }
}

fn tiny_weights(spec: &ModelSpec, budget: &Budget) -> ModelParams<ojas_core::Tensor> {
    let mut seed = 42u64;
    let flat = ojas_model::param_table(spec)
        .unwrap()
        .into_iter()
        .map(|info| {
            let n: usize = info.shape.iter().product();
            let vals: Vec<f32> = if info.name.contains("norm") {
                vec![1.0; n]
            } else {
                (0..n)
                    .map(|_| {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
                        (u - 0.5) * 0.2
                    })
                    .collect()
            };
            ojas_core::Tensor::from_f32(&vals, &info.shape, budget).unwrap()
        })
        .collect();
    ModelParams::from_flat(spec, flat).unwrap()
}

fn greedy_cfg(max_new_tokens: usize) -> GenerateConfig {
    GenerateConfig {
        max_new_tokens,
        sampling: SamplingConfig {
            temperature: 0.0,
            top_k: None,
            top_p: None,
        },
        seed: 7,
        stop_tokens: Vec::new(),
    }
}

#[test]
fn continuous_batching_f32_matches_single_sequence_decoder_across_variable_lengths() {
    let budget = Budget::new(128 << 20);
    let spec = tiny_spec();
    let weights = tiny_weights(&spec, &budget);

    let prompts: [&[u32]; 3] = [
        &[1, 5, 12],
        &[2, 9, 17, 23, 31, 40, 44],
        &[3, 8, 15, 22, 29],
    ];
    let new_tokens = [6usize, 4, 5];

    // Single-sequence reference outputs via DeviceDecoder.
    let mut expected = Vec::new();
    for (prompt, &n) in prompts.iter().zip(new_tokens.iter()) {
        let cpu = CpuBackend::new(Budget::new(64 << 20)).with_numerics(Numerics::Exact);
        let mut dec = DeviceDecoder::new(cpu, &spec, &weights, 32).unwrap();
        let out = dec.greedy_decode(prompt, n).unwrap();
        expected.push(out);
    }

    // Concurrent BatchScheduler with chunked prefill (chunk_size = 3) and variable lengths.
    let sched_budget = Budget::new(128 << 20);
    let cpu = CpuBackend::new(sched_budget.clone()).with_numerics(Numerics::Exact);
    let cfg = BatchSchedulerConfig {
        num_blocks: 32,
        block_size: 4,
        page_dtype: KvPageDType::F32,
        max_concurrent_requests: 4,
        prefill_chunk_size: 3,
        max_seq_len: 32,
    };
    let mut sched = BatchScheduler::new(cpu, &spec, &weights, cfg).unwrap();
    let baseline_live = sched_budget.live_bytes().unwrap();
    let total_blocks = sched.pool_stats().total_blocks;

    let mut ids = Vec::new();
    for (prompt, &n) in prompts.iter().zip(new_tokens.iter()) {
        let id = sched
            .submit(SequenceRequest {
                prompt: prompt.to_vec(),
                config: greedy_cfg(n),
                deadline: None,
            })
            .unwrap();
        ids.push(id);
    }

    let mut outputs = HashMap::new();
    while sched.has_active() {
        for ev in sched.step().unwrap() {
            if let StepEvent::Finished { id, tokens, .. } = ev {
                outputs.insert(id, tokens);
            }
        }
    }

    for (idx, id) in ids.iter().enumerate() {
        assert_eq!(
            outputs.get(id).unwrap(),
            &expected[idx],
            "sequence {idx} diverged from single-sequence DeviceDecoder"
        );
    }
    assert_eq!(sched.pool_stats().free_blocks, total_blocks);
    assert_eq!(sched.pool_stats().allocated_blocks, 0);
    assert_eq!(
        sched_budget.live_bytes().unwrap(),
        baseline_live,
        "KV/scratch memory leaked after draining scheduler"
    );
}

#[test]
fn scheduler_enforces_concurrency_cap_and_deadline_cancellation_safely() {
    let budget = Budget::new(128 << 20);
    let spec = tiny_spec();
    let weights = tiny_weights(&spec, &budget);

    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let cfg = BatchSchedulerConfig {
        num_blocks: 24,
        block_size: 4,
        page_dtype: KvPageDType::Q8,
        max_concurrent_requests: 2,
        prefill_chunk_size: 4,
        max_seq_len: 32,
    };
    let mut sched = BatchScheduler::new(cpu, &spec, &weights, cfg).unwrap();

    // Reference for healthy sibling sequence under Q8.
    let ref_cpu = CpuBackend::new(Budget::new(64 << 20)).with_numerics(Numerics::Exact);
    let mut ref_sched = BatchScheduler::new(ref_cpu, &spec, &weights, cfg).unwrap();
    let ref_id = ref_sched
        .submit(SequenceRequest {
            prompt: vec![4, 11, 18, 25, 32],
            config: greedy_cfg(5),
            deadline: None,
        })
        .unwrap();
    let mut ref_out = Vec::new();
    while ref_sched.has_active() {
        for ev in ref_sched.step().unwrap() {
            if let StepEvent::Finished { id, tokens, .. } = ev {
                assert_eq!(id, ref_id);
                ref_out = tokens;
            }
        }
    }

    // Submit 1 healthy sequence + 1 expired sequence.
    let healthy_id = sched
        .submit(SequenceRequest {
            prompt: vec![4, 11, 18, 25, 32],
            config: greedy_cfg(5),
            deadline: None,
        })
        .unwrap();
    let expired_id = sched
        .submit(SequenceRequest {
            prompt: vec![1, 2, 3, 4, 5, 6],
            config: greedy_cfg(5),
            deadline: Some(Instant::now() - Duration::from_millis(1)),
        })
        .unwrap();

    // 3rd submission must fail closed with CapacityExceeded (cap = 2).
    let err = sched
        .submit(SequenceRequest {
            prompt: vec![7, 8],
            config: greedy_cfg(2),
            deadline: None,
        })
        .unwrap_err();
    assert!(
        matches!(err, OjasError::CapacityExceeded { .. }),
        "expected CapacityExceeded, got {err:?}"
    );

    let mut cancelled = false;
    let mut healthy_out = Vec::new();
    while sched.has_active() {
        for ev in sched.step().unwrap() {
            match ev {
                StepEvent::Cancelled { id, reason } => {
                    assert_eq!(id, expired_id);
                    assert_eq!(reason, CancelReason::DeadlineExceeded);
                    cancelled = true;
                }
                StepEvent::Finished { id, tokens, .. } => {
                    assert_eq!(id, healthy_id);
                    healthy_out = tokens;
                }
                StepEvent::Token { .. } => {}
            }
        }
    }
    assert!(cancelled, "expired request must be evicted");
    assert_eq!(
        healthy_out, ref_out,
        "expired sibling corrupted healthy sequence"
    );
    assert_eq!(sched.pool_stats().free_blocks, cfg.num_blocks);
}

#[test]
fn continuous_batching_wgpu_matches_cpu_across_f32_bf16_q8() {
    let Ok(wgpu_probe) = ojas_wgpu::WgpuBackend::open(Budget::new(64 << 20)) else {
        return;
    };
    drop(wgpu_probe);

    let spec = tiny_spec();
    let hb = Budget::new(64 << 20);
    let weights = tiny_weights(&spec, &hb);

    for page_dtype in [KvPageDType::F32, KvPageDType::Bf16, KvPageDType::Q8] {
        let cfg = BatchSchedulerConfig {
            num_blocks: 24,
            block_size: 4,
            page_dtype,
            max_concurrent_requests: 3,
            prefill_chunk_size: 3,
            max_seq_len: 32,
        };
        let cpu = CpuBackend::new(Budget::new(64 << 20)).with_numerics(Numerics::Exact);
        let gpu = ojas_wgpu::WgpuBackend::open(Budget::new(128 << 20)).unwrap();

        let mut c_sched = BatchScheduler::new(cpu, &spec, &weights, cfg).unwrap();
        let mut g_sched = BatchScheduler::new(gpu, &spec, &weights, cfg).unwrap();

        let prompts = [vec![1u32, 4, 9, 16], vec![2u32, 6, 12, 18, 24, 30]];
        let mut c_ids = Vec::new();
        let mut g_ids = Vec::new();
        for p in &prompts {
            c_ids.push(
                c_sched
                    .submit(SequenceRequest {
                        prompt: p.clone(),
                        config: greedy_cfg(4),
                        deadline: None,
                    })
                    .unwrap(),
            );
            g_ids.push(
                g_sched
                    .submit(SequenceRequest {
                        prompt: p.clone(),
                        config: greedy_cfg(4),
                        deadline: None,
                    })
                    .unwrap(),
            );
        }

        let mut c_out = HashMap::new();
        while c_sched.has_active() {
            for ev in c_sched.step().unwrap() {
                if let StepEvent::Finished { id, tokens, .. } = ev {
                    c_out.insert(id, tokens);
                }
            }
        }
        let mut g_out = HashMap::new();
        while g_sched.has_active() {
            for ev in g_sched.step().unwrap() {
                if let StepEvent::Finished { id, tokens, .. } = ev {
                    g_out.insert(id, tokens);
                }
            }
        }

        for i in 0..prompts.len() {
            assert_eq!(
                g_out.get(&g_ids[i]).unwrap(),
                c_out.get(&c_ids[i]).unwrap(),
                "wgpu vs cpu token mismatch for page_dtype={page_dtype:?} seq={i}"
            );
        }
        assert_eq!(g_sched.pool_stats().free_blocks, cfg.num_blocks);
    }
}
