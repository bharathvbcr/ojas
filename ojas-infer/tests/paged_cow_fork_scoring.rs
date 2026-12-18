//! Unit, failure-injection, capability, and bit-exact parity tests for
//! reference-counted copy-on-write paged KV forking and all-token candidate
//! scoring.

use ojas_core::{
    BackendCapabilities, BackendCore, BackendFloat, BackendId, BackendInt, BackendModule,
    BackendOptim, Budget, DType, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_infer::{
    token_logprob, BlockTable, ContinuousBatchScheduler, DeviceDecoder, ModelParams, ModelSpec,
    PagedKvConfig, PagedKvPool, SchedulerConfig, SequenceRequest,
};
use ojas_model::{bind, forward_logits, param_table, Eval, Rope};
use ojas_test_support::skip::{open_or_skip, Gpu};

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

/// Independent full-sequence Exact CPU reference logprobs for `candidate`
/// following `prefix`.
fn reference_candidate_logprobs(
    spec: &ModelSpec,
    params: &ModelParams<Tensor>,
    prefix: &[u32],
    candidate: &[u32],
) -> Vec<f32> {
    let budget = Budget::new(128 << 20);
    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut eval = Eval::new(backend);
    let bound = bind(&mut eval, spec, &params.clone().into_flat()).unwrap();
    let mut full = Vec::with_capacity(prefix.len() + candidate.len());
    full.extend_from_slice(prefix);
    full.extend_from_slice(candidate);
    let rope = Rope::new(spec, full.len(), eval.backend().budget()).unwrap();
    let ids = Tensor::from_u32(&full, &[1, full.len()], eval.backend().budget()).unwrap();
    let logits = forward_logits(&mut eval, spec, &bound, &ids, &rope).unwrap();
    let flat = logits.to_f32_vec().unwrap();
    let vocab = spec.vocab;
    let mut out = Vec::with_capacity(candidate.len());
    for (k, &tok) in candidate.iter().enumerate() {
        let pos = prefix.len() + k - 1;
        let row = &flat[pos * vocab..(pos + 1) * vocab];
        out.push(token_logprob(row, tok).unwrap());
    }
    out
}

/// Wrapper around `CpuBackend` that omits a native `paged_kv_copy_blocks`
/// implementation (so it inherits the fail-closed `OjasError::Unsupported`
/// default) or injects a mid-step error in `paged_attention_forward`.
struct FaultyBackend {
    inner: CpuBackend,
    fail_copy_blocks: bool,
    fail_paged_attn: bool,
}

impl BackendCore for FaultyBackend {
    fn id(&self) -> BackendId {
        self.inner.id()
    }
    fn budget(&self) -> &Budget {
        self.inner.budget()
    }
    fn numerics(&self) -> Numerics {
        self.inner.numerics()
    }
    fn capabilities(&self) -> BackendCapabilities {
        self.inner.capabilities()
    }
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.upload(tensor)
    }
    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.download(tensor)
    }
    fn sync(&self) -> Result<(), OjasError> {
        self.inner.sync()
    }
}

impl BackendFloat for FaultyBackend {
    fn silu_forward(&self, a: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.silu_forward(a)
    }
    fn silu_backward(&self, x: &Tensor, dy: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.silu_backward(x, dy)
    }
    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.mul_forward(a, b)
    }
    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        dy: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.mul_backward(a, b, dy)
    }
    fn residual_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.residual_add_forward(a, b)
    }
    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        dy: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.residual_add_backward(x, y, dy)
    }
}

impl BackendInt for FaultyBackend {}

impl BackendModule for FaultyBackend {
    fn embedding_forward(&self, weight: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.embedding_forward(weight, ids)
    }
    fn embedding_backward(
        &self,
        weight: &Tensor,
        ids: &Tensor,
        dy: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.embedding_backward(weight, ids, dy)
    }
    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.linear_forward(input, weight)
    }
    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        dy: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.linear_backward(input, weight, dy)
    }
    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.inner.rms_norm_forward(input, weight, eps)
    }
    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        dy: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.rms_norm_backward(input, weight, dy, eps)
    }
    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.rope_half_split_forward(x, cos, sin)
    }
    fn rope_half_split_backward(
        &self,
        dy: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.rope_half_split_backward(dy, cos, sin)
    }
    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner
            .rms_qk_norm_forward(q, k, q_weight, k_weight, eps)
    }
    fn rms_qk_norm_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        dq_out: &Tensor,
        dk_out: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        self.inner
            .rms_qk_norm_backward(q, k, q_weight, k_weight, dq_out, dk_out, eps)
    }
    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.causal_sdpa_forward(q, k, v, window)
    }
    fn causal_sdpa_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        o: &Tensor,
        lse: &Tensor,
        do_out: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.inner
            .causal_sdpa_backward(q, k, v, o, lse, do_out, window)
    }
    fn per_head_sigmoid_gate_forward(
        &self,
        attn: &Tensor,
        gate_in: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner
            .per_head_sigmoid_gate_forward(attn, gate_in, weight, bias)
    }
    fn per_head_sigmoid_gate_backward(
        &self,
        attn: &Tensor,
        gate_in: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        dy: &Tensor,
    ) -> Result<ojas_core::PerHeadGateGrad, OjasError> {
        self.inner
            .per_head_sigmoid_gate_backward(attn, gate_in, weight, bias, dy)
    }
    fn value_residual_blend_forward(
        &self,
        v: &Tensor,
        v0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.value_residual_blend_forward(v, v0, lambda)
    }
    fn value_residual_blend_backward(
        &self,
        v: &Tensor,
        v0: &Tensor,
        lambda: &Tensor,
        dy: &Tensor,
    ) -> Result<ojas_core::ValueResidualGrad, OjasError> {
        self.inner.value_residual_blend_backward(v, v0, lambda, dy)
    }
    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.inner
            .cross_entropy_mean_forward(logits, targets, ignore_index)
    }
    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.inner
            .cross_entropy_mean_backward(logits, targets, ignore_index)
    }
    fn paged_kv_cache_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        self.inner
            .paged_kv_cache_write(cache_pool, src, slot_mapping)
    }
    fn paged_kv_copy_blocks(
        &self,
        cache_pool: &mut Tensor,
        block_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        if self.fail_copy_blocks {
            return Err(OjasError::Unsupported {
                op: "paged_kv_copy_blocks",
                detail: "backend does not natively implement paged_kv_copy_blocks".into(),
            });
        }
        self.inner.paged_kv_copy_blocks(cache_pool, block_mapping)
    }
    fn paged_attention_forward(
        &self,
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        query_offsets: &Tensor,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        if self.fail_paged_attn {
            return Err(OjasError::Unsupported {
                op: "paged_attention_forward",
                detail: "injected mid-step paged_attention_forward failure".into(),
            });
        }
        self.inner.paged_attention_forward(
            q,
            k_pool,
            v_pool,
            block_tables,
            context_lens,
            query_offsets,
            window,
        )
    }
}

impl BackendOptim for FaultyBackend {
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        self.inner.clip_grad_norm(grads, max_norm)
    }
    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        m: &mut Tensor,
        v: &mut Tensor,
        step: u64,
        cfg: ojas_core::AdamWConfig,
    ) -> Result<(), OjasError> {
        self.inner.adamw_step(param, grad, m, v, step, cfg)
    }
    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        cfg: ojas_core::MuonNs5Config,
    ) -> Result<(), OjasError> {
        self.inner.muon_ns5_step(param, grad, momentum, cfg)
    }
}

#[test]
fn paged_kv_pool_ref_counting_fork_cow_and_free() {
    let budget = Budget::new(32 << 20);
    let spec = test_spec();
    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut pool = PagedKvPool::new(&backend, &spec, PagedKvConfig::new(4, 6)).unwrap();

    // Allocate 5 tokens (1 full block [0], 1 partial tail block [1] with 1 token).
    let mut parent = BlockTable::default();
    let (slots, new_blks) = pool.reserve_slots(&mut parent, 5).unwrap();
    assert_eq!(slots.len(), 5);
    assert_eq!(new_blks, 2);
    assert_eq!(parent.pending_cow(), None);
    pool.commit(&mut parent, 5);
    assert_eq!(parent.blocks(), &[0, 1]);
    assert_eq!(pool.ref_count(0), 1);
    assert_eq!(pool.ref_count(1), 1);
    assert_eq!(pool.free_blocks(), 4);

    // Fork two children: zero new blocks allocated, ref counts rise to 3.
    let mut child_a = pool.fork_sequence(&parent);
    let mut child_b = pool.fork_sequence(&parent);
    assert_eq!(child_a.blocks(), &[0, 1]);
    assert_eq!(child_b.blocks(), &[0, 1]);
    assert_eq!(pool.ref_count(0), 3);
    assert_eq!(pool.ref_count(1), 3);
    assert_eq!(pool.free_blocks(), 4);

    // Appending 2 tokens to child_a triggers CoW on shared partial tail block 1.
    assert!(pool.needs_cow(&child_a, 2));
    assert_eq!(pool.blocks_needed_for(&child_a, 2), 1);
    let (slots_a, new_a) = pool
        .reserve_slots_with_cow(&backend, &mut child_a, 2)
        .unwrap();
    assert_eq!(new_a, 1);
    assert_eq!(child_a.pending_cow(), Some((1, 2)));
    assert_eq!(child_a.blocks(), &[0, 2]);
    assert_eq!(slots_a, vec![2 * 4 + 1, 2 * 4 + 2]);
    assert_eq!(pool.ref_count(0), 3);
    assert_eq!(pool.ref_count(1), 2);
    assert_eq!(pool.ref_count(2), 1);
    assert_eq!(pool.free_blocks(), 3);
    pool.commit(&mut child_a, 2);
    assert_eq!(child_a.pending_cow(), None);

    // Appending 1 more token to child_a (now privately owning block 2) does NOT trigger CoW.
    assert!(!pool.needs_cow(&child_a, 1));
    assert_eq!(pool.blocks_needed_for(&child_a, 1), 0);
    let (slots_a2, new_a2) = pool.reserve_slots(&mut child_a, 1).unwrap();
    assert_eq!(new_a2, 0);
    assert_eq!(child_a.pending_cow(), None);
    assert_eq!(slots_a2, vec![2 * 4 + 3]);
    pool.commit(&mut child_a, 1);

    // Freeing parent decrements ref counts on 0 and 1, but neither reaches 0 yet.
    pool.free_sequence(&mut parent);
    assert_eq!(pool.ref_count(0), 2);
    assert_eq!(pool.ref_count(1), 1);
    assert_eq!(pool.free_blocks(), 3);

    // Freeing child_a releases block 2 (count -> 0), keeps block 0 (count -> 1).
    pool.free_sequence(&mut child_a);
    assert_eq!(pool.ref_count(0), 1);
    assert_eq!(pool.ref_count(1), 1);
    assert_eq!(pool.ref_count(2), 0);
    assert_eq!(pool.free_blocks(), 4);

    // Freeing child_b releases blocks 0 and 1 (both count -> 0).
    pool.free_sequence(&mut child_b);
    assert_eq!(pool.ref_count(0), 0);
    assert_eq!(pool.ref_count(1), 0);
    assert_eq!(pool.free_blocks(), 6);
    assert_eq!(pool.used_blocks(), 0);
}

#[test]
fn paged_kv_pool_failure_injection_leaves_state_unchanged() {
    let budget = Budget::new(32 << 20);
    let spec = test_spec();
    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let mut pool = PagedKvPool::new(&backend, &spec, PagedKvConfig::new(4, 2)).unwrap();

    // Fill 5 tokens -> uses both blocks [0, 1], 0 free blocks remain.
    let mut parent = BlockTable::default();
    let (_, n) = pool.reserve_slots(&mut parent, 5).unwrap();
    assert_eq!(n, 2);
    pool.commit(&mut parent, 5);
    let mut child = pool.fork_sequence(&parent);
    assert_eq!(pool.free_blocks(), 0);
    assert_eq!(pool.ref_count(0), 2);
    assert_eq!(pool.ref_count(1), 2);

    // 1. Pool exhaustion during CoW reservation must fail with CapacityExceeded
    //    and leave BlockTable, ref_counts, and free_blocks unchanged.
    let err = pool.reserve_slots(&mut child, 1).unwrap_err();
    assert!(matches!(err, OjasError::CapacityExceeded { .. }));
    assert_eq!(child.blocks(), &[0, 1]);
    assert_eq!(child.len(), 5);
    assert_eq!(child.pending_cow(), None);
    assert_eq!(pool.ref_count(0), 2);
    assert_eq!(pool.ref_count(1), 2);
    assert_eq!(pool.free_blocks(), 0);

    // 2. Tight backend budget refusal during reserve_slots_with_cow must also
    //    leave BlockTable, ref_counts, and free_blocks unchanged.
    let mut pool2 = PagedKvPool::new(&backend, &spec, PagedKvConfig::new(4, 4)).unwrap();
    let mut p2 = BlockTable::default();
    let _ = pool2.reserve_slots(&mut p2, 5).unwrap();
    pool2.commit(&mut p2, 5);
    let mut c2 = pool2.fork_sequence(&p2);
    let tiny_budget = Budget::new(4); // smaller than 8-byte [1, 2] U32 mapping tensor
    let tight_backend = CpuBackend::new(tiny_budget).with_numerics(Numerics::Exact);
    let err = pool2
        .reserve_slots_with_cow(&tight_backend, &mut c2, 2)
        .unwrap_err();
    assert!(matches!(err, OjasError::CapacityExceeded { .. }));
    assert_eq!(c2.blocks(), &[0, 1]);
    assert_eq!(c2.pending_cow(), None);
    assert_eq!(pool2.ref_count(0), 2);
    assert_eq!(pool2.ref_count(1), 2);
    assert_eq!(pool2.ref_count(2), 0);
    assert_eq!(pool2.free_blocks(), 2);

    // 3. Backend without native paged_kv_copy_blocks returns Unsupported and
    //    rolls back all state cleanly.
    let unsupported_backend = FaultyBackend {
        inner: CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact),
        fail_copy_blocks: true,
        fail_paged_attn: false,
    };
    let err = pool2
        .reserve_slots_with_cow(&unsupported_backend, &mut c2, 5)
        .unwrap_err();
    assert!(matches!(
        err,
        OjasError::Unsupported {
            op: "paged_kv_copy_blocks",
            ..
        }
    ));
    assert_eq!(c2.blocks(), &[0, 1]);
    assert_eq!(c2.pending_cow(), None);
    assert_eq!(pool2.ref_count(0), 2);
    assert_eq!(pool2.ref_count(1), 2);
    assert_eq!(pool2.ref_count(2), 0);
    assert_eq!(pool2.ref_count(3), 0);
    assert_eq!(pool2.free_blocks(), 2);

    // 4. Mid-step backend failure inside ContinuousBatchScheduler rolls back
    //    CoW swaps, growth blocks, ref_counts, and free_blocks cleanly.
    let params = make_model(&spec, &budget);
    let sched_cfg = SchedulerConfig::new(PagedKvConfig::new(4, 16), 32, 8);
    let mut sched = ContinuousBatchScheduler::new(
        FaultyBackend {
            inner: CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact),
            fail_copy_blocks: false,
            fail_paged_attn: false,
        },
        &spec,
        &params,
        sched_cfg,
    )
    .unwrap();
    let prefix_id = sched.retain_prefix(vec![1, 2, 3, 4, 5]).unwrap();
    let prefix_blks = sched.retained_prefix_blocks(prefix_id).unwrap().to_vec();
    assert_eq!(prefix_blks.len(), 2);
    let free_before = sched.pool().free_blocks();

    // Now test scheduler with fail_copy_blocks = true:
    let mut sched_fail = ContinuousBatchScheduler::new(
        FaultyBackend {
            inner: CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact),
            fail_copy_blocks: true,
            fail_paged_attn: false,
        },
        &spec,
        &params,
        sched_cfg,
    )
    .unwrap();
    // Retain a partial-block prefix (length 5, block_size 4): no CoW needed yet.
    let pid = sched_fail.retain_prefix(vec![1, 2, 3, 4, 5]).unwrap();
    let _cid = sched_fail.fork_for_scoring(pid, vec![6, 7, 8]).unwrap();
    let blks_before: Vec<u32> = sched_fail.retained_prefix_blocks(pid).unwrap().to_vec();
    let free_after_fork = sched_fail.pool().free_blocks();
    assert_eq!(free_after_fork, free_before);
    assert_eq!(sched_fail.pool().ref_count(blks_before[0]), 2);
    assert_eq!(sched_fail.pool().ref_count(blks_before[1]), 2);

    // Stepping triggers CoW -> Unsupported -> full rollback!
    let err = sched_fail.step().unwrap_err();
    assert!(matches!(
        err,
        OjasError::Unsupported {
            op: "paged_kv_copy_blocks",
            ..
        }
    ));
    assert_eq!(sched_fail.pool().free_blocks(), free_after_fork);
    assert_eq!(sched_fail.pool().ref_count(blks_before[0]), 2);
    assert_eq!(sched_fail.pool().ref_count(blks_before[1]), 2);
}

#[test]
fn scheduler_fork_scoring_partial_and_aligned_prefix_matches_exact_cpu_bit_for_bit() {
    let budget = Budget::new(128 << 20);
    let spec = test_spec();
    let params = make_model(&spec, &budget);

    // Test both partial-tail prefix (len 5, block_size 4 -> triggers CoW!)
    // and block-aligned prefix (len 8, block_size 4 -> zero CoW!).
    for prefix in [
        vec![3u32, 7, 11, 15, 19],
        vec![2u32, 4, 6, 8, 10, 12, 14, 16],
    ] {
        let candidates = vec![
            vec![5u32, 9, 13],
            vec![21u32, 22, 23, 24, 25, 26],
            vec![31u32],
            vec![40u32, 41, 42, 43],
        ];
        let total_cand_tokens: usize = candidates.iter().map(Vec::len).sum();

        let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
        let sched_cfg = SchedulerConfig::new(PagedKvConfig::new(4, 32), 64, 8);
        let mut sched = ContinuousBatchScheduler::new(backend, &spec, &params, sched_cfg).unwrap();

        let prefix_id = sched.retain_prefix(prefix.clone()).unwrap();
        let prefix_blks = sched.retained_prefix_blocks(prefix_id).unwrap().to_vec();
        let expected_prefix_blks = prefix.len().div_ceil(4);
        assert_eq!(prefix_blks.len(), expected_prefix_blks);

        // Fork all 4 heterogeneous-length candidates from the shared prefix.
        let mut cand_ids = Vec::new();
        for cand in &candidates {
            cand_ids.push(sched.fork_for_scoring(prefix_id, cand.clone()).unwrap());
        }
        // All 4 candidates + retained prefix share the exact same physical prefix blocks!
        for &blk in &prefix_blks {
            assert_eq!(sched.pool().ref_count(blk), 1 + candidates.len());
        }

        // Score ALL candidates in ONE ragged batched forward pass with ZERO duplicate prompt prefill tokens!
        let report = sched.step().unwrap();
        assert_eq!(report.prefill_tokens, total_cand_tokens);
        assert_eq!(report.decode_tokens, 0);
        assert_eq!(report.scored.len(), candidates.len());
        assert_eq!(sched.active_count(), 0);

        // Compare every candidate's per-token logprobs BIT-FOR-BIT against independent full-sequence Exact CPU forward.
        for (i, (score, cand)) in report.scored.iter().zip(&candidates).enumerate() {
            assert_eq!(score.id, cand_ids[i]);
            let want = reference_candidate_logprobs(&spec, &params, &prefix, cand);
            assert_eq!(score.token_logprobs.len(), want.len());
            for (k, (&g, &w)) in score.token_logprobs.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "prefix_len={}, cand {i}, tok {k}: got {g} ({:#x}) != want {w} ({:#x})",
                    prefix.len(),
                    g.to_bits(),
                    w.to_bits()
                );
            }
            let want_total = want.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
            assert_eq!(score.total_logprob.to_bits(), want_total.to_bits());
        }

        // Shared prefix is still intact and can be scored again via score_candidates!
        let again = sched.score_candidates(prefix_id, &candidates[..2]).unwrap();
        for (a, b) in again.iter().zip(&report.scored[..2]) {
            assert_eq!(a.token_logprobs, b.token_logprobs);
        }

        // Releasing the retained prefix reclaims every physical block.
        sched.release_prefix(prefix_id).unwrap();
        assert_eq!(sched.pool().used_blocks(), 0);
        assert_eq!(sched.pool().free_blocks(), sched.pool().num_blocks());
    }
}

#[test]
fn scheduler_fork_sequence_generation_matches_single_sequence_decoder() {
    let budget = Budget::new(128 << 20);
    let spec = test_spec();
    let params = make_model(&spec, &budget);
    let prefix = vec![4u32, 8, 12, 16, 20]; // partial tail block (len 5, block_size 4)
    let cont_a = vec![1u32, 2];
    let cont_b = vec![30u32, 31, 32];

    let mut expected = Vec::new();
    for cont in [&cont_a, &cont_b] {
        let mut full = prefix.clone();
        full.extend_from_slice(cont);
        let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
        let mut dec = DeviceDecoder::new(backend, &spec, &params, spec.max_seq).unwrap();
        let mut gen = Vec::new();
        let mut tok = dec.forward_greedy(&full).unwrap();
        gen.push(tok);
        for _ in 1..4 {
            tok = dec.forward_greedy(&[tok]).unwrap();
            gen.push(tok);
        }
        expected.push(gen);
    }

    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let sched_cfg = SchedulerConfig::new(PagedKvConfig::new(4, 24), 32, 8);
    let mut sched = ContinuousBatchScheduler::new(backend, &spec, &params, sched_cfg).unwrap();
    let pid = sched.retain_prefix(prefix).unwrap();
    let id_a = sched
        .fork_sequence(pid, SequenceRequest::greedy(cont_a, 4))
        .unwrap();
    let id_b = sched
        .fork_sequence(pid, SequenceRequest::greedy(cont_b, 4))
        .unwrap();
    let outputs = sched.run_to_completion().unwrap();
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].id, id_a);
    assert_eq!(outputs[1].id, id_b);
    assert_eq!(outputs[0].generated, expected[0]);
    assert_eq!(outputs[1].generated, expected[1]);

    sched.release_prefix(pid).unwrap();
    assert_eq!(sched.pool().used_blocks(), 0);
}

#[test]
fn paged_kv_copy_blocks_cpu_dtypes_and_validation() {
    let budget = Budget::new(16 << 20);
    let cpu = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);

    // F32, Bf16, and Fp8E4M3 whole-block copies with shared source -> two distinct destinations.
    for dtype in [DType::F32, DType::Bf16, DType::Fp8E4M3] {
        let mut pool = Tensor::zeros(&[4, 2, 2, 4], dtype, &budget).unwrap();
        let src_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let src = Tensor::from_f32(&src_vals, &[2, 2, 4], &budget).unwrap();
        let slots = Tensor::from_u32(&[0, 1], &[2], &budget).unwrap();
        cpu.paged_kv_cache_write(&mut pool, &src, &slots).unwrap();

        let mapping = Tensor::from_u32(&[0, 2, 0, 3], &[2, 2], &budget).unwrap();
        cpu.paged_kv_copy_blocks(&mut pool, &mapping).unwrap();

        // Check block 2 and block 3 equal block 0 bit-for-bit.
        let bytes = pool.to_ne_bytes().unwrap();
        let blk_bytes = 2 * 2 * 4 * dtype.size();
        assert_eq!(&bytes[0..blk_bytes], &bytes[2 * blk_bytes..3 * blk_bytes]);
        assert_eq!(&bytes[0..blk_bytes], &bytes[3 * blk_bytes..4 * blk_bytes]);
    }

    // Duplicate dst refused.
    let mut pool = Tensor::zeros(&[4, 2, 2, 4], DType::F32, &budget).unwrap();
    let dup_dst = Tensor::from_u32(&[0, 2, 1, 2], &[2, 2], &budget).unwrap();
    assert!(matches!(
        cpu.paged_kv_copy_blocks(&mut pool, &dup_dst),
        Err(OjasError::Shape {
            op: "paged_kv_copy_blocks",
            ..
        })
    ));

    // dst appearing in src refused.
    let hazard = Tensor::from_u32(&[0, 1, 1, 2], &[2, 2], &budget).unwrap();
    assert!(matches!(
        cpu.paged_kv_copy_blocks(&mut pool, &hazard),
        Err(OjasError::Shape {
            op: "paged_kv_copy_blocks",
            ..
        })
    ));

    // Out-of-range block refused.
    let oob = Tensor::from_u32(&[0, 4], &[1, 2], &budget).unwrap();
    assert!(matches!(
        cpu.paged_kv_copy_blocks(&mut pool, &oob),
        Err(OjasError::OutOfRange {
            op: "paged_kv_copy_blocks",
            ..
        })
    ));
}

#[test]
fn wgpu_fork_scoring_matches_cpu_within_tolerance() {
    let budget = Budget::new(128 << 20);
    let opened = ojas_wgpu::WgpuBackend::open(budget.clone());
    let Some(wgpu) = open_or_skip(Gpu::Wgpu, "WgpuBackend::open", opened) else {
        return;
    };
    let spec = test_spec();
    let params = make_model(&spec, &budget);
    let prefix = vec![3u32, 7, 11, 15, 19];
    let candidates = vec![vec![5u32, 9, 13], vec![21u32, 22, 23, 24, 25]];

    let sched_cfg = SchedulerConfig::new(PagedKvConfig::new(4, 24), 32, 8);
    let mut sched = ContinuousBatchScheduler::new(wgpu, &spec, &params, sched_cfg).unwrap();
    let pid = sched.retain_prefix(prefix.clone()).unwrap();
    let scores = sched.score_candidates(pid, &candidates).unwrap();
    for (score, cand) in scores.iter().zip(&candidates) {
        let want = reference_candidate_logprobs(&spec, &params, &prefix, cand);
        for (&g, &w) in score.token_logprobs.iter().zip(&want) {
            assert!(
                (g - w).abs() < 1e-3,
                "wgpu forked logprob {g} diverged from Exact CPU {w}"
            );
        }
    }
    sched.release_prefix(pid).unwrap();
    assert_eq!(sched.pool().used_blocks(), 0);
}
