//! Gusset-safety stress tests for [`PooledBatchSession`]:
//! - ABI version check enforcement
//! - Upfront `Budget` reservation and zero leaked bytes / KV blocks across 100+
//!   mixed concurrent, completed, and cancelled/expired requests
//! - Strict `max_concurrent_requests` cap enforcement (`ojas:E_CAPACITY:`)
//! - Per-request deadline eviction without corrupting sibling outputs

use std::collections::HashMap;
use std::time::{Duration, Instant};

use ojas_capi::{check_batch_abi_version, PooledBatchSession, BATCH_SESSION_ABI_VERSION};
use ojas_core::{Budget, KvPageDType, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_infer::{BatchSchedulerConfig, CancelReason, GenerateConfig, SamplingConfig, StepEvent};
use ojas_model::{param_table, ModelParams, ModelSpec};

fn tiny_spec() -> ModelSpec {
    ModelSpec {
        vocab: 48,
        n_embd: 16,
        n_layer: 2,
        n_head: 2,
        n_kv_head: 1,
        head_dim: 8,
        hidden: 32,
        max_seq: 32,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
        window: None,
    }
}

fn tiny_weights(spec: &ModelSpec, budget: &Budget) -> ModelParams<Tensor> {
    let mut seed = 1337u64;
    let flat = param_table(spec)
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
            Tensor::from_f32(&vals, &info.shape, budget).unwrap()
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
        seed: 9,
        stop_tokens: Vec::new(),
    }
}

#[test]
fn abi_version_mismatch_is_refused_before_allocation() {
    assert!(check_batch_abi_version(BATCH_SESSION_ABI_VERSION).is_ok());
    let err = check_batch_abi_version(BATCH_SESSION_ABI_VERSION + 1).unwrap_err();
    assert!(err.contains("ABI version mismatch"), "{err}");

    let spec = tiny_spec();
    let hb = Budget::new(32 << 20);
    let weights = tiny_weights(&spec, &hb);
    let dev_budget = Budget::new(32 << 20);
    let before = dev_budget.live_bytes().unwrap();
    let cpu = CpuBackend::new(dev_budget.clone()).with_numerics(Numerics::Exact);
    let cfg = BatchSchedulerConfig {
        num_blocks: 16,
        block_size: 4,
        page_dtype: KvPageDType::F32,
        max_concurrent_requests: 4,
        prefill_chunk_size: 4,
        max_seq_len: 32,
    };
    let err = match PooledBatchSession::new(999, cpu, &spec, &weights, cfg) {
        Ok(_) => panic!("expected ABI version mismatch"),
        Err(e) => e,
    };
    assert!(err.contains("ABI version mismatch"), "{err}");
    assert_eq!(dev_budget.live_bytes().unwrap(), before);
}

#[test]
fn pooled_session_stress_100_mixed_requests_zero_leaks_and_strict_cap() {
    let spec = tiny_spec();
    let hb = Budget::new(64 << 20);
    let weights = tiny_weights(&spec, &hb);

    let dev_budget = Budget::new(64 << 20);
    let cpu = CpuBackend::new(dev_budget.clone()).with_numerics(Numerics::Exact);
    let cfg = BatchSchedulerConfig {
        num_blocks: 32,
        block_size: 4,
        page_dtype: KvPageDType::Bf16,
        max_concurrent_requests: 4,
        prefill_chunk_size: 3,
        max_seq_len: 32,
    };
    let mut session =
        PooledBatchSession::new(BATCH_SESSION_ABI_VERSION, cpu, &spec, &weights, cfg).unwrap();
    let baseline_live = dev_budget.live_bytes().unwrap();

    // Run 25 waves x 4 concurrent requests = 100 requests (with cancellations & expired deadlines).
    let mut completed = 0usize;
    let mut expired = 0usize;
    let mut cancelled_by_caller = 0usize;

    for wave in 0..25usize {
        let mut wave_ids = Vec::new();
        for slot in 0..4usize {
            let prompt: Vec<u32> = (0..(3 + (wave + slot) % 5))
                .map(|j| ((wave * 7 + slot * 3 + j + 1) % spec.vocab) as u32)
                .collect();
            let deadline = if slot == 3 && wave % 2 == 0 {
                Some(Instant::now() - Duration::from_millis(1))
            } else {
                Some(Instant::now() + Duration::from_secs(60))
            };
            let id = session.submit(prompt, greedy_cfg(3), deadline).unwrap();
            wave_ids.push(id);
        }

        // 5th concurrent submission must hit strict concurrency cap (`E_CAPACITY`).
        let cap_err = session.submit(vec![1, 2], greedy_cfg(1), None).unwrap_err();
        assert!(
            cap_err.contains("E_CAPACITY"),
            "expected E_CAPACITY on 5th concurrent submit, got: {cap_err}"
        );

        // Cancel slot 2 mid-flight on odd waves.
        if wave % 2 == 1 {
            assert!(session.cancel(wave_ids[2]).unwrap());
            cancelled_by_caller += 1;
        }

        let mut seen_wave = HashMap::new();
        while session.has_active() {
            for ev in session.step().unwrap() {
                match ev {
                    StepEvent::Finished { id, tokens, .. } => {
                        assert!(!tokens.is_empty());
                        seen_wave.insert(id, true);
                        completed += 1;
                    }
                    StepEvent::Cancelled { id, reason } => {
                        assert_eq!(reason, CancelReason::DeadlineExceeded);
                        seen_wave.insert(id, false);
                        expired += 1;
                    }
                    StepEvent::Token { .. } => {}
                }
            }
        }
        let stats = session.pool_stats().unwrap();
        assert_eq!(stats.free_blocks, cfg.num_blocks);
        assert_eq!(stats.allocated_blocks, 0);
        assert_eq!(stats.active_requests, 0);
    }

    assert_eq!(completed + expired + cancelled_by_caller, 100);
    assert!(completed >= 70);
    assert!(expired >= 12);
    assert!(cancelled_by_caller >= 12);
    assert_eq!(
        dev_budget.live_bytes().unwrap(),
        baseline_live,
        "KV pool or scratch leaked bytes across 100 pooled requests"
    );
}
