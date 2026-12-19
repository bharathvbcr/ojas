//! Unit tests for ABI v2 opcodes: scoring, 4D branched masks, decoder KV prefix
//! reuse, LoRA lifecycle, weighted/masked BCE, single-model LoRA-toggled DPO,
//! pressure admission (`ALLOCATING_OPS`), control-plane opcodes, and cancel
//! rollback before optimizer commit.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ojas_device::MemoryPressure;
use ojas_model::ModelSpec;

use crate::engine::{admit, bytes_of, context_for, dispatch};
use crate::wire::{tag, Writer};
use crate::{
    DECODER_STEP_LOGITS, DECODER_STEP_LOG_PROBS, DECODER_STEP_POOLED, DECODER_STEP_PREFILL,
    LORA_TARGET_ATTN, OBJ_BCE_LOGITS, OBJ_DPO, OJAS_ABI_VERSION, OP_CLEAR_CUDA_PLUGIN,
    OP_DECODER_CLOSE, OP_DECODER_OPEN, OP_DECODER_STEP, OP_FREE, OP_LORA_ATTACH, OP_LORA_DETACH,
    OP_LORA_SAVE, OP_LORA_TOGGLE, OP_NEW, OP_SCORE, OP_SET_CUDA_PLUGIN, OP_SET_MODEL_ROOT,
    OP_SET_PLUGIN_ROOT, OP_TRAIN_OPEN, OP_TRAIN_STEP, POOL_LAST, POOL_MEAN, SCORE_LOGITS,
    SCORE_LOG_PROBS, SCORE_POOLED, STEP_BCE, STEP_DPO,
};

fn call(op: u32, payload: &[u8]) -> Result<Vec<u8>, String> {
    dispatch(&context_for(op, false), payload).map(bytes_of)
}

fn tiny_spec() -> ModelSpec {
    ModelSpec {
        vocab: 32,
        n_embd: 16,
        n_layer: 2,
        n_head: 2,
        n_kv_head: 2,
        head_dim: 8,
        hidden: 32,
        max_seq: 32,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
        window: None,
        ..ModelSpec::tiny()
    }
}

fn new_exact_session(spec: ModelSpec, seed: u64) -> u64 {
    let payload = Writer::default()
        .u32(tag::VOCAB, spec.vocab as u32)
        .u32(tag::N_EMBD, spec.n_embd as u32)
        .u32(tag::N_LAYER, spec.n_layer as u32)
        .u32(tag::N_HEAD, spec.n_head as u32)
        .u32(tag::N_KV_HEAD, spec.n_kv_head as u32)
        .u32(tag::HEAD_DIM, spec.head_dim as u32)
        .u32(tag::HIDDEN, spec.hidden as u32)
        .u32(tag::MAX_SEQ, spec.max_seq as u32)
        .f64(tag::ROPE_BASE, spec.rope_base)
        .f64(tag::RMS_EPS, spec.rms_eps)
        .u64(tag::SEED, seed)
        .u32(tag::DEVICE, 0)
        .u32(tag::NUMERICS, 1) // Numerics::Exact
        .u64(tag::BUDGET, 64 << 20)
        .finish();
    let out = call(OP_NEW, &payload).expect("OP_NEW");
    u64::from_le_bytes(out[0..8].try_into().unwrap())
}

fn free_session(id: u64) {
    let _ = call(OP_FREE, &id.to_le_bytes());
}

fn decode_score_out(out: &[u8]) -> (u32, u32, Vec<f32>) {
    let count = u32::from_le_bytes(out[0..4].try_into().unwrap()) as usize;
    let rows = u32::from_le_bytes(out[4..8].try_into().unwrap());
    let cols = u32::from_le_bytes(out[8..12].try_into().unwrap());
    assert_eq!(out.len(), 12 + count * 4);
    let vals = out[12..]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    (rows, cols, vals)
}

fn decode_decoder_score_out(out: &[u8]) -> (u32, u32, u32, Vec<f32>) {
    let kv_len = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let (rows, cols, vals) = decode_score_out(&out[4..]);
    (kv_len, rows, cols, vals)
}

fn score_logits(
    id: u64,
    prompt: &[u32],
    cands: Option<&[u32]>,
    mask: Option<(&[f32], &[u32])>,
) -> (u32, u32, Vec<f32>) {
    let mut prefix = Vec::new();
    prefix.extend_from_slice(&id.to_le_bytes());
    prefix.extend_from_slice(&SCORE_LOGITS.to_le_bytes());
    let mut w = Writer::default().u32s(tag::PROMPT, prompt);
    if let Some(c) = cands {
        w = w.u32s(tag::CANDIDATE_TOKENS, c);
    }
    if let Some((m, s)) = mask {
        w = w.f32s(tag::ATTN_MASK, m).u32s(tag::MASK_SHAPE, s);
    }
    let payload = w.finish_after(&prefix);
    decode_score_out(&call(OP_SCORE, &payload).expect("OP_SCORE"))
}

#[test]
fn abi_version_is_v2_and_allocating_ops_admit_under_pressure() {
    assert_eq!(OJAS_ABI_VERSION, 2);
    for op in [OP_SCORE, OP_LORA_ATTACH] {
        let err = admit(op, MemoryPressure::Critical).expect_err("allocating op must be refused");
        assert!(err.starts_with("ojas:E_PRESSURE:"), "{err}");
    }
    for op in [
        OP_LORA_TOGGLE,
        OP_LORA_SAVE,
        OP_LORA_DETACH,
        OP_SET_MODEL_ROOT,
        OP_SET_PLUGIN_ROOT,
        OP_SET_CUDA_PLUGIN,
        OP_CLEAR_CUDA_PLUGIN,
    ] {
        assert!(admit(op, MemoryPressure::Critical).is_ok());
    }
}

#[test]
fn scoring_and_decoder_scoring_match_bit_exact_with_prefix_reuse_and_4d_masks() {
    crate::reset_sessions();
    let id = new_exact_session(tiny_spec(), 42);

    let full = [1u32, 2, 3, 4, 5];
    let cands = [0u32, 7, 15, 31];
    let (rows1, cols1, logits1) = score_logits(id, &full, Some(&cands), None);
    let (rows2, cols2, logits2) = score_logits(id, &full, Some(&cands), None);
    assert_eq!((rows1, cols1), (5, 4));
    assert_eq!((rows2, cols2), (5, 4));
    assert_eq!(logits1, logits2, "Numerics::Exact must be bit-exact");

    // Log-probs for targets and pooled scores.
    let mut lp_prefix = Vec::new();
    lp_prefix.extend_from_slice(&id.to_le_bytes());
    lp_prefix.extend_from_slice(&SCORE_LOG_PROBS.to_le_bytes());
    let lp_payload = Writer::default()
        .u32s(tag::PROMPT, &full)
        .u32s(tag::TARGETS, &[2, 3, 4, 5, 6])
        .finish_after(&lp_prefix);
    let (lp_rows, lp_cols, lp_vals) = decode_score_out(&call(OP_SCORE, &lp_payload).unwrap());
    assert_eq!((lp_rows, lp_cols), (5, 1));
    assert!(lp_vals.iter().all(|&v| v <= 0.0 && v.is_finite()));

    let mut pool_prefix = Vec::new();
    pool_prefix.extend_from_slice(&id.to_le_bytes());
    pool_prefix.extend_from_slice(&SCORE_POOLED.to_le_bytes());
    let pool_payload = Writer::default()
        .u32s(tag::PROMPT, &full)
        .u32s(tag::TARGETS, &[2, 3, 4, 5, 6])
        .u32(tag::POOL_MODE, POOL_MEAN)
        .finish_after(&pool_prefix);
    let (p_rows, p_cols, p_vals) = decode_score_out(&call(OP_SCORE, &pool_payload).unwrap());
    assert_eq!((p_rows, p_cols), (1, 1));
    let expected_mean = lp_vals.iter().sum::<f32>() / lp_vals.len() as f32;
    assert!((p_vals[0] - expected_mean).abs() < 1e-6);

    // Branched 4D attention mask: 2 candidate tokens [4, 5] after prefix [1, 2, 3]
    // that attend to the prefix and themselves, but NOT to each other.
    let neg = -1e9f32;
    let mask_full = [
        // q=0..2 (causal prefix)
        0.0, neg, neg, neg, neg, 0.0, 0.0, neg, neg, neg, 0.0, 0.0, 0.0, neg, neg,
        // q=3 (branch A: attends 0,1,2,3; blocks 4)
        0.0, 0.0, 0.0, 0.0, neg, // q=4 (branch B: attends 0,1,2,4; blocks 3)
        0.0, 0.0, 0.0, neg, 0.0,
    ];
    let (_, _, masked_full) =
        score_logits(id, &full, Some(&cands), Some((&mask_full, &[1, 1, 5, 5])));

    // Open persistent decoder, prefill prefix [1, 2, 3], then score suffix [4, 5]
    // with keep_kv=0 and the matching [1, 1, 2, 5] branched mask.
    let open_payload = Writer::default()
        .u32(tag::CAPACITY, 16)
        .finish_after(&id.to_le_bytes());
    call(OP_DECODER_OPEN, &open_payload).unwrap();

    let mut prefill_pre = Vec::new();
    prefill_pre.extend_from_slice(&id.to_le_bytes());
    prefill_pre.extend_from_slice(&DECODER_STEP_PREFILL.to_le_bytes());
    let prefill_payload = Writer::default()
        .u32s(tag::PROMPT, &[1, 2, 3])
        .finish_after(&prefill_pre);
    call(OP_DECODER_STEP, &prefill_payload).unwrap();

    let suffix_mask = [
        0.0, 0.0, 0.0, 0.0, neg, // q=3
        0.0, 0.0, 0.0, neg, 0.0, // q=4
    ];
    let mut dec_pre = Vec::new();
    dec_pre.extend_from_slice(&id.to_le_bytes());
    dec_pre.extend_from_slice(&DECODER_STEP_LOGITS.to_le_bytes());
    let dec_payload = Writer::default()
        .u32s(tag::PROMPT, &[4, 5])
        .u32s(tag::CANDIDATE_TOKENS, &cands)
        .f32s(tag::ATTN_MASK, &suffix_mask)
        .u32s(tag::MASK_SHAPE, &[1, 1, 2, 5])
        .u32(tag::KEEP_KV, 0)
        .finish_after(&dec_pre);
    let (kv_len, d_rows, d_cols, d_vals) =
        decode_decoder_score_out(&call(OP_DECODER_STEP, &dec_payload).unwrap());
    assert_eq!(kv_len, 3, "keep_kv=0 must preserve prefix KV length");
    assert_eq!((d_rows, d_cols), (2, 4));
    for (a, b) in d_vals.iter().zip(masked_full[3 * 4..5 * 4].iter()) {
        assert!(
            (a - b).abs() < 1e-5,
            "decoder branched mask mismatch: {a} vs {b}"
        );
    }

    // Also test DECODER_STEP_LOG_PROBS and DECODER_STEP_POOLED with keep_kv=1.
    let mut dec_lp_pre = Vec::new();
    dec_lp_pre.extend_from_slice(&id.to_le_bytes());
    dec_lp_pre.extend_from_slice(&DECODER_STEP_LOG_PROBS.to_le_bytes());
    let dec_lp_payload = Writer::default()
        .u32s(tag::PROMPT, &[4, 5])
        .u32s(tag::TARGETS, &[5, 6])
        .u32(tag::KEEP_KV, 0)
        .finish_after(&dec_lp_pre);
    let (kv_len_lp, r_lp, c_lp, _) =
        decode_decoder_score_out(&call(OP_DECODER_STEP, &dec_lp_payload).unwrap());
    assert_eq!((kv_len_lp, r_lp, c_lp), (3, 2, 1));

    let mut dec_pool_pre = Vec::new();
    dec_pool_pre.extend_from_slice(&id.to_le_bytes());
    dec_pool_pre.extend_from_slice(&DECODER_STEP_POOLED.to_le_bytes());
    let dec_pool_payload = Writer::default()
        .u32s(tag::PROMPT, &[4, 5])
        .u32s(tag::CANDIDATE_TOKENS, &cands)
        .u32(tag::POOL_MODE, POOL_LAST)
        .u32(tag::KEEP_KV, 1)
        .finish_after(&dec_pool_pre);
    let (kv_len_p, r_p, c_p, _) =
        decode_decoder_score_out(&call(OP_DECODER_STEP, &dec_pool_payload).unwrap());
    assert_eq!((kv_len_p, r_p, c_p), (5, 1, 4));

    call(OP_DECODER_CLOSE, &id.to_le_bytes()).unwrap();
    free_session(id);
}

#[test]
fn lora_bce_dpo_and_cancel_rollback_before_commit() {
    crate::reset_sessions();
    let dir = std::env::temp_dir().join(format!("ojas-abi-v2-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    call(OP_SET_MODEL_ROOT, dir.to_str().unwrap().as_bytes()).unwrap();

    let id = new_exact_session(tiny_spec(), 7);
    let prompt = [1u32, 2, 3, 4];
    let cands = [5u32, 6];
    let (_, _, base_logits) = score_logits(id, &prompt, Some(&cands), None);

    // Attach LoRA.
    let attach_payload = Writer::default()
        .u32(tag::LORA_RANK, 4)
        .f32(tag::LORA_ALPHA, 8.0)
        .u32(tag::LORA_TARGETS, LORA_TARGET_ATTN)
        .u64(tag::SEED, 99)
        .finish_after(&id.to_le_bytes());
    let attach_out = call(OP_LORA_ATTACH, &attach_payload).unwrap();
    let n_tensors = u32::from_le_bytes(attach_out.try_into().unwrap());
    assert_eq!(n_tensors, 2 * 4 * 2); // 2 layers * 4 attn projections * (A, B)

    // At init B=0 so logits match base exactly.
    let (_, _, init_logits) = score_logits(id, &prompt, Some(&cands), None);
    assert_eq!(base_logits, init_logits);

    // Open DPO trainer with LoRA ref toggle enabled.
    let open_dpo = Writer::default()
        .u32(tag::BATCH, 1)
        .u32(tag::SEQ, 4)
        .u32(tag::ACCUM, 1)
        .u64(tag::DATA_SEED, 1)
        .u32(tag::SCHEDULE, 0)
        .u64(tag::WARMUP, 0)
        .u64(tag::TOTAL, 10)
        .f64(tag::MATRIX_LR, 1e-2)
        .f64(tag::ADAM_LR, 5e-2)
        .f32(tag::GRAD_CLIP, 1.0)
        .u32(tag::ON_NONFINITE, 0)
        .u32(tag::OBJECTIVE, OBJ_DPO)
        .f32(tag::DPO_BETA, 0.2)
        .u32(tag::DPO_LORA_REF_TOGGLE, 1)
        .finish_after(&id.to_le_bytes());
    call(OP_TRAIN_OPEN, &open_dpo).unwrap();

    // Run 3 DPO steps and verify loss drops and LoRA changes logits while base stays frozen.
    let mut dpo_pre = Vec::new();
    dpo_pre.extend_from_slice(&id.to_le_bytes());
    dpo_pre.extend_from_slice(&STEP_DPO.to_le_bytes());
    let dpo_payload = Writer::default()
        .u32s(tag::CHOSEN_IDS, &[1, 2, 5, 7])
        .u32s(tag::REJECTED_IDS, &[1, 2, 6, 8])
        .u32(tag::PROMPT_LEN, 2)
        .finish_after(&dpo_pre);

    let mut losses = Vec::new();
    for step_idx in 1..=3u64 {
        let out = call(OP_TRAIN_STEP, &dpo_payload).unwrap();
        let loss = f32::from_le_bytes(out[0..4].try_into().unwrap());
        let step = u64::from_le_bytes(out[24..32].try_into().unwrap());
        assert_eq!(step, step_idx);
        assert!(loss.is_finite());
        losses.push(loss);
    }
    assert!(
        losses[2] < losses[0],
        "DPO loss should decrease: {losses:?}"
    );

    // Enabled LoRA logits now differ from base; toggling LoRA off restores exact base logits.
    let (_, _, adapted_logits) = score_logits(id, &prompt, Some(&cands), None);
    assert_ne!(adapted_logits, base_logits);

    let mut toggle_off = id.to_le_bytes().to_vec();
    toggle_off.push(0);
    assert_eq!(call(OP_LORA_TOGGLE, &toggle_off).unwrap(), vec![0]);
    let (_, _, ref_logits) = score_logits(id, &prompt, Some(&cands), None);
    assert_eq!(ref_logits, base_logits, "base weights must remain frozen");

    let mut toggle_on = id.to_le_bytes().to_vec();
    toggle_on.push(1);
    assert_eq!(call(OP_LORA_TOGGLE, &toggle_on).unwrap(), vec![1]);

    // Cancel mid-DPO step before optimizer commit: logits and step counter must not change.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cl = Arc::clone(&calls);
    let cancel_check: crate::gate::Check = Box::new(move || {
        if calls_cl.fetch_add(1, Ordering::Relaxed) >= 5 {
            Err("cancelled: Explicit".to_string())
        } else {
            Ok(())
        }
    });
    let err = crate::train::step_request(&dpo_payload, cancel_check)
        .expect_err("mid-step cancel must abort");
    assert!(err.contains("cancelled"), "{err}");
    let (_, _, after_cancel_logits) = score_logits(id, &prompt, Some(&cands), None);
    assert_eq!(
        after_cancel_logits, adapted_logits,
        "cancelled DPO step must commit nothing"
    );

    // Save LoRA adapter to safetensors and verify file exists & parses.
    let mut save_payload = id.to_le_bytes().to_vec();
    save_payload.extend_from_slice(b"adapter.safetensors");
    call(OP_LORA_SAVE, &save_payload).unwrap();
    let saved_path = dir.join("adapter.safetensors");
    assert!(saved_path.is_file());
    let file = std::fs::File::open(&saved_path).unwrap();
    let st = ojas_io::SafeTensors::from_file(file).unwrap();
    assert_eq!(st.names().count(), n_tensors as usize);

    // Detach LoRA.
    call(OP_LORA_DETACH, &id.to_le_bytes()).unwrap();
    free_session(id);

    // Weighted/masked BCE session.
    let bce_id = new_exact_session(tiny_spec(), 11);
    let open_bce = Writer::default()
        .u32(tag::BATCH, 1)
        .u32(tag::SEQ, 4)
        .u32(tag::ACCUM, 1)
        .u64(tag::DATA_SEED, 1)
        .u32(tag::SCHEDULE, 0)
        .u64(tag::WARMUP, 0)
        .u64(tag::TOTAL, 10)
        .f64(tag::MATRIX_LR, 1e-2)
        .f64(tag::ADAM_LR, 5e-2)
        .f32(tag::GRAD_CLIP, 1.0)
        .u32(tag::ON_NONFINITE, 0)
        .u32(tag::OBJECTIVE, OBJ_BCE_LOGITS)
        .f32(tag::BCE_POS_WEIGHT, 2.0)
        .finish_after(&bce_id.to_le_bytes());
    call(OP_TRAIN_OPEN, &open_bce).unwrap();

    let mut bce_pre = Vec::new();
    bce_pre.extend_from_slice(&bce_id.to_le_bytes());
    bce_pre.extend_from_slice(&STEP_BCE.to_le_bytes());
    let bce_payload = Writer::default()
        .u32s(tag::PROMPT, &[1, 2, 3, 4])
        .u32s(tag::CANDIDATE_TOKENS, &[5, 6, 7])
        .f32s(tag::BCE_TARGETS, &[1.0, 0.0, 1.0])
        .f32s(tag::BCE_WEIGHTS, &[2.0, 1.0, 1.0])
        .f32s(tag::BCE_MASK, &[1.0, 1.0, 0.0])
        .finish_after(&bce_pre);

    let out1 = call(OP_TRAIN_STEP, &bce_payload).unwrap();
    let out2 = call(OP_TRAIN_STEP, &bce_payload).unwrap();
    let l1 = f32::from_le_bytes(out1[0..4].try_into().unwrap());
    let l2 = f32::from_le_bytes(out2[0..4].try_into().unwrap());
    assert!(l2 < l1, "BCE loss should decrease: {l1} -> {l2}");
    free_session(bce_id);

    // Control-plane opcodes honor pre-cancelled JobContext.
    for op in [
        OP_SET_MODEL_ROOT,
        OP_SET_PLUGIN_ROOT,
        OP_SET_CUDA_PLUGIN,
        OP_CLEAR_CUDA_PLUGIN,
    ] {
        let err = dispatch(&context_for(op, true), b"").expect_err("cancelled ctx must refuse");
        assert!(err.contains("cancelled"), "{err}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
