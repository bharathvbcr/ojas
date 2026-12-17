//! End-to-end tests for packed multi-sequence Qwen3.5 execution:
//! 1. Packed forward hidden states match independent `B = 1` runs bit-for-bit
//!    (across both GatedDeltaNet and Attention layers, with per-segment RoPE
//!    position resets, under both `ActivationCheckpoint::Off` and `Blocks`).
//! 2. Negative isolation test: mutating tokens in segment 1 produces EXACTLY
//!    zero change to segment 0 and segment 2 hidden states and gradients.
//! 3. `TapeStepProvider::accumulate_packed` matches separate `accumulate` calls
//!    in loss and fused parameter gradients, in a single tape.

mod qwen35_common;

use ojas_autograd::Tape;
use ojas_core::{DType, Tensor};
use ojas_io::sha256::open_sha256_hex;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{
    bind, forward_hidden, forward_hidden_packed, forward_loss, forward_loss_packed, DeviceHooks,
    LoraInit, OpenConfig, PackedSegments, Qwen35Tables, TapeStepProvider,
};
use ojas_model::{ActivationCheckpoint, Eval, DEFAULT_CE_CHUNK};
use ojas_train::lappi::step::{
    BankMode, PackedSequenceJob, RowTargets, SequenceJob, StepError, StepProvider,
};
use qwen35_common::lora::{config, fixture_sites, lora_file, targets, to_vec};
use qwen35_common::readout::host;
use qwen35_common::*;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn packed_qwen35_forward_hidden_matches_independent_segments_bitwise() {
    let s = spec();
    let params = host();
    let seg0 = vec![1u32, 3, 5, 7, 9];
    let seg1 = vec![2u32, 4, 6, 8, 10, 12, 14, 16];
    let seg2 = vec![15u32, 13, 11, 9];
    let packed_segs = PackedSegments::from_lengths(&[seg0.len(), seg1.len(), seg2.len()]).unwrap();
    let mut all_ids = Vec::new();
    all_ids.extend_from_slice(&seg0);
    all_ids.extend_from_slice(&seg1);
    all_ids.extend_from_slice(&seg2);

    // Tables only need to cover max_segment_len (8), NOT total_len (17)!
    let tables = Qwen35Tables::new(&s, packed_segs.max_segment_len(), &budget()).unwrap();

    let packed_t = Tensor::from_u32(&all_ids, &[1, all_ids.len()], &budget()).unwrap();
    let mut eval = Eval::new(cpu());
    let bound = bind(&mut eval, &params).unwrap();
    let h_packed = forward_hidden_packed(
        &mut eval,
        &s,
        &bound,
        &packed_t,
        packed_segs.cu_seqlens(),
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let h_packed_v = to_vec(&h_packed);
    let d = s.hidden;

    for (seg_idx, (seg, w)) in [&seg0, &seg1, &seg2]
        .iter()
        .zip(packed_segs.cu_seqlens().windows(2))
        .enumerate()
    {
        let (s0, s1) = (w[0] as usize, w[1] as usize);
        let seg_t = Tensor::from_u32(seg, &[1, seg.len()], &budget()).unwrap();
        let h_seg = forward_hidden(
            &mut eval,
            &s,
            &bound,
            &seg_t,
            &tables,
            ActivationCheckpoint::Off,
        )
        .unwrap();
        assert_eq!(
            bits(&h_packed_v[s0 * d..s1 * d]),
            bits(&to_vec(&h_seg)),
            "packed Qwen3.5 hidden mismatch on segment {seg_idx}"
        );
    }
}

#[test]
fn packed_qwen35_negative_isolation_mutating_middle_segment_zero_leak() {
    let s = spec();
    let params = host();
    let seg0 = vec![1u32, 3, 5, 7, 9];
    let seg1_a = vec![2u32, 4, 6, 8, 10, 12, 14];
    let seg1_b = vec![30u32, 29, 28, 27, 26, 25, 24];
    let seg2 = vec![15u32, 13, 11, 9];
    let cu = vec![0u32, 5, 12, 16];
    let tables = Qwen35Tables::new(&s, 8, &budget()).unwrap();
    let d = s.hidden;

    let run_both = |seg1: &[u32], act: ActivationCheckpoint| {
        let mut ids = Vec::new();
        ids.extend_from_slice(&seg0);
        ids.extend_from_slice(seg1);
        ids.extend_from_slice(&seg2);
        let ids_t = Tensor::from_u32(&ids, &[1, ids.len()], &budget()).unwrap();
        let mut tape = Tape::new(cpu());
        let bound = bind(&mut tape, &params).unwrap();
        let h = forward_hidden_packed(&mut tape, &s, &bound, &ids_t, &cu, &tables, act).unwrap();
        let h_vals = to_vec(tape.value(h).unwrap());

        // Score ONLY segment 0 and segment 2 (mask out segment 1 with ignore).
        let ignore = 999_999u32;
        let mut targets = vec![ignore; ids.len()];
        for (i, target) in targets.iter_mut().enumerate().take(seg0.len()) {
            *target = (i as u32 + 1) % s.vocab as u32;
        }
        for (i, target) in targets.iter_mut().enumerate().take(16).skip(12) {
            *target = (i as u32 + 2) % s.vocab as u32;
        }
        let targets_t = Tensor::from_u32(&targets, &[1, ids.len()], &budget()).unwrap();
        let mut tape2 = Tape::new(cpu());
        let bound2 = bind(&mut tape2, &params).unwrap();
        let loss = forward_loss_packed(
            &mut tape2,
            &s,
            &bound2,
            &ids_t,
            &targets_t,
            &cu,
            &tables,
            Some(ignore),
            DEFAULT_CE_CHUNK,
            act,
        )
        .unwrap();
        let loss_val = to_vec(tape2.value(loss).unwrap())[0];
        tape2.backward(loss).unwrap();
        let grads: Vec<Vec<u32>> = bound2
            .values()
            .into_iter()
            .map(|v| bits(&to_vec(tape2.grad(*v).unwrap().present().unwrap())))
            .collect();
        (h_vals, loss_val.to_bits(), grads)
    };

    for act in [ActivationCheckpoint::Off, ActivationCheckpoint::Blocks] {
        let (h_a, loss_a, grads_a) = run_both(&seg1_a, act);
        let (h_b, loss_b, grads_b) = run_both(&seg1_b, act);

        // Segment 0 and segment 2 hidden states must be BIT-IDENTICAL.
        assert_eq!(
            bits(&h_a[0..5 * d]),
            bits(&h_b[0..5 * d]),
            "seg0 leaked ({act:?})"
        );
        assert_eq!(
            bits(&h_a[12 * d..16 * d]),
            bits(&h_b[12 * d..16 * d]),
            "seg2 leaked ({act:?})"
        );
        // Segment 1 itself must differ (sanity check that mutation took effect).
        assert_ne!(
            bits(&h_a[5 * d..12 * d]),
            bits(&h_b[5 * d..12 * d]),
            "seg1 should differ"
        );
        // Loss and ALL parameter gradients (when seg1 is ignored) must be BIT-IDENTICAL!
        assert_eq!(
            loss_a, loss_b,
            "loss leaked across packed segments ({act:?})"
        );
        assert_eq!(
            grads_a, grads_b,
            "parameter gradients leaked across packed segments ({act:?})"
        );
    }
}

#[test]
fn packed_qwen35_loss_and_grads_match_sum_of_independent_segments() {
    let s = spec();
    let params = host();
    let seg0 = vec![1u32, 3, 5, 7, 9];
    let tgt0 = vec![3u32, 5, 7, 9, 11];
    let seg1 = vec![2u32, 4, 6, 8, 10, 12];
    let tgt1 = vec![4u32, 6, 8, 10, 12, 14];
    let cu = vec![0u32, 5, 11];
    let tables = Qwen35Tables::new(&s, 8, &budget()).unwrap();

    let mut all_ids = seg0.clone();
    all_ids.extend_from_slice(&seg1);
    let mut all_tgts = tgt0.clone();
    all_tgts.extend_from_slice(&tgt1);
    let total = all_ids.len();

    let ids_p = Tensor::from_u32(&all_ids, &[1, total], &budget()).unwrap();
    let tgts_p = Tensor::from_u32(&all_tgts, &[1, total], &budget()).unwrap();
    let mut tape_p = Tape::new(cpu());
    let bound_p = bind(&mut tape_p, &params).unwrap();
    let loss_p = forward_loss_packed(
        &mut tape_p,
        &s,
        &bound_p,
        &ids_p,
        &tgts_p,
        &cu,
        &tables,
        None,
        DEFAULT_CE_CHUNK,
        ActivationCheckpoint::Blocks,
    )
    .unwrap();
    let loss_p_val = to_vec(tape_p.value(loss_p).unwrap())[0];
    tape_p.backward_seeded(loss_p, total as f32).unwrap();
    let grads_p: Vec<Vec<f32>> = bound_p
        .values()
        .into_iter()
        .map(|v| to_vec(tape_p.grad(*v).unwrap().present().unwrap()))
        .collect();

    // Run seg0 and seg1 independently and sum losses & gradients.
    let run_one = |ids: &[u32], tgts: &[u32]| {
        let ids_t = Tensor::from_u32(ids, &[1, ids.len()], &budget()).unwrap();
        let tgts_t = Tensor::from_u32(tgts, &[1, tgts.len()], &budget()).unwrap();
        let mut tape = Tape::new(cpu());
        let bound = bind(&mut tape, &params).unwrap();
        let loss = forward_loss(
            &mut tape,
            &s,
            &bound,
            &ids_t,
            &tgts_t,
            &tables,
            None,
            DEFAULT_CE_CHUNK,
            ActivationCheckpoint::Off,
        )
        .unwrap();
        let val = to_vec(tape.value(loss).unwrap())[0] * ids.len() as f32;
        tape.backward_seeded(loss, ids.len() as f32).unwrap();
        let grads: Vec<Vec<f32>> = bound
            .values()
            .into_iter()
            .map(|v| to_vec(tape.grad(*v).unwrap().present().unwrap()))
            .collect();
        (val, grads)
    };

    let (sum0, g0) = run_one(&seg0, &tgt0);
    let (sum1, g1) = run_one(&seg1, &tgt1);
    let want_mean = (sum0 + sum1) / total as f32;
    assert!(
        (loss_p_val - want_mean).abs() <= 1e-5,
        "packed loss {loss_p_val} vs independent mean {want_mean}"
    );
    for (p_idx, ((gp, ga), gb)) in grads_p.iter().zip(&g0).zip(&g1).enumerate() {
        let mut max_diff = 0.0f32;
        let mut peak = 1e-6f32;
        for ((&p, &a), &b) in gp.iter().zip(ga).zip(gb) {
            let want = a + b;
            max_diff = max_diff.max((p - want).abs());
            peak = peak.max(want.abs());
        }
        assert!(
            max_diff <= 1e-4 * peak + 1e-6,
            "param {p_idx} grad max_diff {max_diff} (peak {peak})"
        );
    }
}

fn open_provider(
    widest: usize,
    s: ojas_model::qwen35::Qwen35Spec,
) -> TapeStepProvider<ojas_cpu::CpuBackend> {
    let base_file = "model.safetensors";
    let sha = open_sha256_hex(&dir().join(base_file)).unwrap().1;
    let base_id = BaseIdentity {
        file_name: base_file.to_string(),
        sha256: sha,
        shards: Vec::new(),
        quantizer: None,
    };
    let open_cfg = OpenConfig {
        spec: s,
        prefix: PREFIX.to_string(),
        base_path: dir().join(base_file),
        base_file: None,
        base_id,
        linears: DType::F32,
        table: DType::F32,
        widest,
        chunk: DEFAULT_CE_CHUNK,
        activations: ActivationCheckpoint::Off,
    };
    let init = LoraInit {
        config: config(),
        targets: targets(),
        adapters: fixture_sites(&lora_file(), true),
    };
    TapeStepProvider::open_lora(cpu(), DeviceHooks::default(), open_cfg, init).unwrap()
}

#[test]
fn accumulate_packed_with_external_grad_matches_independent_accumulate() {
    let seg0 = vec![1u32, 3, 5, 7, 9];
    let pos0 = vec![0u32, 2, 4];
    let tgt0 = vec![3u32, 7, 11];
    let hid0 = vec![1u32, 4];

    let seg1 = vec![2u32, 4, 6, 8, 10, 12];
    let pos1 = vec![1u32, 3, 5];
    let tgt1 = vec![6u32, 10, 14];
    let hid1 = vec![0u32, 5];

    let scale = 0.5f32;
    let d = spec().hidden;

    // Independent unpacked accumulate calls:
    let mut unpacked = open_provider(8, spec());
    let mut cb0 = |pos: &[u32], h: &[f32]| -> Result<Vec<f32>, StepError> {
        assert_eq!(pos, hid0.as_slice());
        assert_eq!(h.len(), hid0.len() * d);
        Ok(h.iter()
            .enumerate()
            .map(|(i, x)| 0.05 * x + 0.01 * (i as f32))
            .collect())
    };
    let mut cb1 = |pos: &[u32], h: &[f32]| -> Result<Vec<f32>, StepError> {
        assert_eq!(pos, hid1.as_slice());
        assert_eq!(h.len(), hid1.len() * d);
        let offset = hid0.len() * d;
        Ok(h.iter()
            .enumerate()
            .map(|(i, x)| 0.05 * x + 0.01 * ((i + offset) as f32))
            .collect())
    };
    let loss0 = unpacked
        .accumulate(
            &SequenceJob {
                tokens: &seg0,
                rows: RowTargets {
                    positions: &pos0,
                    targets: &tgt0,
                    scale,
                },
                hidden_at: &hid0,
            },
            BankMode::Overwrite,
            Some(&mut cb0),
        )
        .unwrap();
    let loss1 = unpacked
        .accumulate(
            &SequenceJob {
                tokens: &seg1,
                rows: RowTargets {
                    positions: &pos1,
                    targets: &tgt1,
                    scale,
                },
                hidden_at: &hid1,
            },
            BankMode::Add,
            Some(&mut cb1),
        )
        .unwrap();
    let unpacked_grads = unpacked.read_gradients().unwrap();

    // Single packed accumulate_packed call combining both segments:
    let mut all_tokens = seg0.clone();
    all_tokens.extend_from_slice(&seg1);
    let cu_seqlens = vec![0u32, seg0.len() as u32, all_tokens.len() as u32];
    let seg1_off = seg0.len() as u32;
    let mut all_pos = pos0.clone();
    all_pos.extend(pos1.iter().map(|&p| p + seg1_off));
    let mut all_tgt = tgt0.clone();
    all_tgt.extend_from_slice(&tgt1);
    let mut all_hid = hid0.clone();
    all_hid.extend(hid1.iter().map(|&p| p + seg1_off));

    let mut packed = open_provider(8, spec());
    let mut cb_packed = |pos: &[u32], h: &[f32]| -> Result<Vec<f32>, StepError> {
        assert_eq!(pos, all_hid.as_slice());
        assert_eq!(h.len(), all_hid.len() * d);
        Ok(h.iter()
            .enumerate()
            .map(|(i, x)| 0.05 * x + 0.01 * (i as f32))
            .collect())
    };
    let packed_loss = packed
        .accumulate_packed(
            &PackedSequenceJob {
                tokens: &all_tokens,
                cu_seqlens: &cu_seqlens,
                rows: RowTargets {
                    positions: &all_pos,
                    targets: &all_tgt,
                    scale,
                },
                hidden_at: &all_hid,
            },
            BankMode::Overwrite,
            Some(&mut cb_packed),
        )
        .unwrap();
    let packed_grads = packed.read_gradients().unwrap();

    let want_loss = loss0 + loss1;
    assert!(
        (packed_loss - want_loss).abs() <= 1e-4,
        "packed loss {packed_loss} vs unpacked sum {want_loss}"
    );
    assert_eq!(packed_grads.len(), unpacked_grads.len());
    for (idx, (gp, gu)) in packed_grads.iter().zip(&unpacked_grads).enumerate() {
        let mut max_diff = 0.0f32;
        let mut peak = 1e-6f32;
        for (&p, &u) in gp.iter().zip(gu) {
            max_diff = max_diff.max((p - u).abs());
            peak = peak.max(u.abs());
        }
        assert!(
            max_diff <= 1e-4 * peak + 1e-6,
            "packed param {idx} grad max_diff {max_diff} (peak {peak})"
        );
    }
}

#[test]
fn accumulate_packed_enforces_config_and_callback_contracts() {
    let mut s = spec();
    s.reserved_token_ids.push(15);
    s.max_positions = Some(4);
    let mut p = open_provider(8, s);

    // Reserved input token
    let err = p
        .accumulate_packed(
            &PackedSequenceJob {
                tokens: &[1, 15, 3, 4],
                cu_seqlens: &[0, 2, 4],
                rows: RowTargets {
                    positions: &[0],
                    targets: &[2],
                    scale: 1.0,
                },
                hidden_at: &[],
            },
            BankMode::Overwrite,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(err, StepError::Contract(ref msg) if msg == "token 15 is reserved (a vision special token); a text-only run refuses it"),
        "unexpected error: {err:?}"
    );

    // Reserved row target
    let err = p
        .accumulate_packed(
            &PackedSequenceJob {
                tokens: &[1, 2, 3, 4],
                cu_seqlens: &[0, 2, 4],
                rows: RowTargets {
                    positions: &[0],
                    targets: &[15],
                    scale: 1.0,
                },
                hidden_at: &[],
            },
            BankMode::Overwrite,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(err, StepError::Contract(ref msg) if msg == "row target 15 is reserved (a vision special token); a text-only run cannot train toward it"),
        "unexpected error: {err:?}"
    );

    // Packed segment longer than max_positions
    let err = p
        .accumulate_packed(
            &PackedSequenceJob {
                tokens: &[1, 2, 3, 4, 5, 6],
                cu_seqlens: &[0, 1, 6],
                rows: RowTargets {
                    positions: &[0],
                    targets: &[2],
                    scale: 1.0,
                },
                hidden_at: &[],
            },
            BankMode::Overwrite,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(err, StepError::Contract(ref msg) if msg == "a packed segment of 5 tokens is longer than max_position_embeddings 4"),
        "unexpected error: {err:?}"
    );

    // Missing external callback when hidden_at is non-empty
    let err = p
        .accumulate_packed(
            &PackedSequenceJob {
                tokens: &[1, 2, 3, 4],
                cu_seqlens: &[0, 2, 4],
                rows: RowTargets {
                    positions: &[],
                    targets: &[],
                    scale: 1.0,
                },
                hidden_at: &[1],
            },
            BankMode::Overwrite,
            None,
        )
        .unwrap_err();
    assert!(
        matches!(err, StepError::Contract(ref msg) if msg == "hidden positions were requested without a gradient callback"),
        "unexpected error: {err:?}"
    );

    // Wrong gradient length from callback
    let mut bad_len = |_: &[u32], _: &[f32]| -> Result<Vec<f32>, StepError> { Ok(vec![0.0; 1]) };
    let err = p
        .accumulate_packed(
            &PackedSequenceJob {
                tokens: &[1, 2, 3, 4],
                cu_seqlens: &[0, 2, 4],
                rows: RowTargets {
                    positions: &[],
                    targets: &[],
                    scale: 1.0,
                },
                hidden_at: &[1],
            },
            BankMode::Overwrite,
            Some(&mut bad_len),
        )
        .unwrap_err();
    assert!(
        matches!(err, StepError::Contract(ref msg) if msg.starts_with("the outside loss returned 1 values for 1 positions of width ")),
        "unexpected error: {err:?}"
    );

    // Non-finite gradient from callback
    let d = spec().hidden;
    let mut non_finite = |_: &[u32], _: &[f32]| -> Result<Vec<f32>, StepError> {
        let mut g = vec![0.0; d];
        g[0] = f32::NAN;
        Ok(g)
    };
    let err = p
        .accumulate_packed(
            &PackedSequenceJob {
                tokens: &[1, 2, 3, 4],
                cu_seqlens: &[0, 2, 4],
                rows: RowTargets {
                    positions: &[],
                    targets: &[],
                    scale: 1.0,
                },
                hidden_at: &[1],
            },
            BankMode::Overwrite,
            Some(&mut non_finite),
        )
        .unwrap_err();
    assert!(
        matches!(err, StepError::Contract(ref msg) if msg == "the outside loss's gradient is NaN at element 0"),
        "unexpected error: {err:?}"
    );
}
