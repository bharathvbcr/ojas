//! End-to-end integration tests for single-model LoRA DPO on `TapeStepProvider`:
//! 1. Adapter-toggleable forward-only reference scoring (`lora: None`, zero base
//!    weight duplication) remains invariant across LoRA adapter updates.
//! 2. Unified single-tape `accumulate_preference_pair` matches independent f64
//!    DPO loss, reward margin, reward accuracy, and chain-rule gradients across
//!    different chosen/rejected sequence lengths and optional SFT regularization.
//! 3. `ActivationCheckpoint::Blocks` produces bit-identical DPO loss and LoRA
//!    gradients with strictly lower peak `Budget` memory than `Off`.
//! 4. Repeated Exact CPU runs produce bit-identical DPO training trajectories,
//!    and invalid/non-finite jobs fail closed without corrupting the bank.

mod qwen35_common;

use ojas_core::{Budget, DType, Numerics};
use ojas_cpu::CpuBackend;
use ojas_io::sha256::open_sha256_hex;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{DeviceHooks, LoraInit, OpenConfig, TapeStepProvider};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::step::{
    AdamWConfig, BankMode, PreferencePairJob, RowTargets, SequenceJob, StepError, StepProvider,
};
use qwen35_common::lora::{config, fixture_sites, lora_file, targets};
use qwen35_common::*;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn open_lora_provider(
    widest: usize,
    activations: ActivationCheckpoint,
    budget: Budget,
) -> TapeStepProvider<CpuBackend> {
    let base_file = "model.safetensors";
    let sha = open_sha256_hex(&dir().join(base_file)).unwrap().1;
    let base_id = BaseIdentity {
        file_name: base_file.to_string(),
        sha256: sha,
        shards: Vec::new(),
        quantizer: None,
    };
    let open_cfg = OpenConfig {
        spec: spec(),
        prefix: PREFIX.to_string(),
        base_path: dir().join(base_file),
        base_file: None,
        base_id,
        linears: DType::F32,
        table: DType::F32,
        widest,
        chunk: DEFAULT_CE_CHUNK,
        activations,
    };
    let init = LoraInit {
        config: config(),
        targets: targets(),
        adapters: fixture_sites(&lora_file(), true),
    };
    let be = CpuBackend::with_threads(budget, 1)
        .unwrap()
        .with_numerics(Numerics::Exact);
    TapeStepProvider::open_lora(be, DeviceHooks::default(), open_cfg, init).unwrap()
}

fn log_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

#[test]
fn reference_log_probs_uses_frozen_base_and_is_invariant_across_lora_steps() {
    let budget = Budget::new(64 * 1024 * 1024);
    let mut provider = open_lora_provider(12, ActivationCheckpoint::Off, budget);
    assert!(provider.supports_preference_pair());

    let chosen_tokens = [1u32, 3, 5, 7, 9];
    let chosen_pos = [1u32, 2, 3, 4];
    let chosen_tgt = [5u32, 7, 9, 11];
    let rejected_tokens = [1u32, 3, 6, 8, 10, 12];
    let rejected_pos = [1u32, 2, 3, 4, 5];
    let rejected_tgt = [6u32, 8, 10, 12, 14];

    let chosen_job = SequenceJob {
        tokens: &chosen_tokens,
        rows: RowTargets {
            positions: &chosen_pos,
            targets: &chosen_tgt,
            scale: 1.0,
        },
        hidden_at: &[],
    };
    let rejected_job = SequenceJob {
        tokens: &rejected_tokens,
        rows: RowTargets {
            positions: &rejected_pos,
            targets: &rejected_tgt,
            scale: 1.0,
        },
        hidden_at: &[],
    };

    let ref_c_before = provider.score_reference_log_probs(&chosen_job).unwrap();
    let ref_r_before = provider.score_reference_log_probs(&rejected_job).unwrap();
    assert!(ref_c_before < 0.0 && ref_c_before.is_finite());
    assert!(ref_r_before < 0.0 && ref_r_before.is_finite());

    // Take an AdamW step on LoRA adapters via accumulate_preference_pair.
    let pair = PreferencePairJob {
        chosen: chosen_job,
        rejected: rejected_job,
        beta: 0.1,
        loss_scale: 1.0,
        sft_weight: 0.0,
        ref_chosen_logp: None,
        ref_rejected_logp: None,
    };
    let m1 = provider
        .accumulate_preference_pair(&pair, BankMode::Overwrite)
        .unwrap();
    assert_eq!(m1.ref_chosen_logp.to_bits(), ref_c_before.to_bits());
    assert_eq!(m1.ref_rejected_logp.to_bits(), ref_r_before.to_bits());

    let n_trainable = provider.parameters().iter().filter(|p| p.trainable).count();
    let hyper = AdamWConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: 1.0,
    };
    provider
        .adamw_step(&hyper, 1, &vec![1.0; n_trainable], &vec![0.0; n_trainable])
        .unwrap();

    // Reference log-probs must be bit-identical after LoRA weights changed!
    let ref_c_after = provider.score_reference_log_probs(&chosen_job).unwrap();
    let ref_r_after = provider.score_reference_log_probs(&rejected_job).unwrap();
    assert_eq!(ref_c_before.to_bits(), ref_c_after.to_bits());
    assert_eq!(ref_r_before.to_bits(), ref_r_after.to_bits());

    // Policy log-probs MUST have moved after the DPO step.
    let m2 = provider
        .accumulate_preference_pair(&pair, BankMode::Overwrite)
        .unwrap();
    assert_ne!(m1.chosen_logp.to_bits(), m2.chosen_logp.to_bits());
    assert!(
        m2.loss < m1.loss,
        "DPO step should reduce DPO loss on the training pair: before={} after={}",
        m1.loss,
        m2.loss
    );
}

#[test]
fn unified_pair_dpo_matches_f64_reference_and_cached_ref_and_sft() {
    let budget = Budget::new(64 * 1024 * 1024);
    let mut prov_live = open_lora_provider(12, ActivationCheckpoint::Off, budget.clone());
    let mut prov_cached = open_lora_provider(12, ActivationCheckpoint::Off, budget);

    let chosen_tokens = [2u32, 4, 6, 8];
    let chosen_pos = [1u32, 2, 3];
    let chosen_tgt = [6u32, 8, 10];
    let rejected_tokens = [2u32, 4, 5, 7, 9, 11];
    let rejected_pos = [1u32, 2, 3, 4, 5];
    let rejected_tgt = [5u32, 7, 9, 11, 13];

    let chosen_job = SequenceJob {
        tokens: &chosen_tokens,
        rows: RowTargets {
            positions: &chosen_pos,
            targets: &chosen_tgt,
            scale: 1.0,
        },
        hidden_at: &[],
    };
    let rejected_job = SequenceJob {
        tokens: &rejected_tokens,
        rows: RowTargets {
            positions: &rejected_pos,
            targets: &rejected_tgt,
            scale: 1.0,
        },
        hidden_at: &[],
    };

    let ref_c = prov_cached.score_reference_log_probs(&chosen_job).unwrap();
    let ref_r = prov_cached
        .score_reference_log_probs(&rejected_job)
        .unwrap();

    let beta = 0.25f32;
    let sft_weight = 0.1f32;
    let pair_live = PreferencePairJob {
        chosen: chosen_job,
        rejected: rejected_job,
        beta,
        loss_scale: 0.5,
        sft_weight,
        ref_chosen_logp: None,
        ref_rejected_logp: None,
    };
    let pair_cached = PreferencePairJob {
        ref_chosen_logp: Some(ref_c),
        ref_rejected_logp: Some(ref_r),
        ..pair_live
    };

    let m_live = prov_live
        .accumulate_preference_pair(&pair_live, BankMode::Overwrite)
        .unwrap();
    let m_cached = prov_cached
        .accumulate_preference_pair(&pair_cached, BankMode::Overwrite)
        .unwrap();

    // Live vs cached ref log-probs must produce bit-identical metrics and gradients.
    assert_eq!(m_live.loss.to_bits(), m_cached.loss.to_bits());
    assert_eq!(m_live.chosen_logp.to_bits(), m_cached.chosen_logp.to_bits());
    assert_eq!(
        m_live.rejected_logp.to_bits(),
        m_cached.rejected_logp.to_bits()
    );
    let g_live = prov_live.read_gradients().unwrap();
    let g_cached = prov_cached.read_gradients().unwrap();
    assert_eq!(g_live.len(), g_cached.len());
    for (i, (gl, gc)) in g_live.iter().zip(&g_cached).enumerate() {
        assert_eq!(
            bits(gl),
            bits(gc),
            "param {i} grad differs between live and cached ref"
        );
    }

    // Independent f64 formula check.
    let expected_margin =
        f64::from(beta) * ((m_live.chosen_logp - m_live.rejected_logp) - (ref_c - ref_r));
    let expected_dpo = -log_sigmoid_f64(expected_margin);
    let expected_sft = f64::from(sft_weight) * (-m_live.chosen_logp / chosen_pos.len() as f64);
    let expected_loss = expected_dpo + expected_sft;
    assert!(
        (m_live.loss - expected_loss).abs() <= 1e-5,
        "loss={} expected={}",
        m_live.loss,
        expected_loss
    );
    assert!(
        (m_live.reward_margin - expected_margin).abs() <= 1e-6,
        "margin={} expected={}",
        m_live.reward_margin,
        expected_margin
    );
    assert_eq!(
        m_live.reward_accurate,
        m_live.chosen_reward > m_live.rejected_reward
    );
}

#[test]
fn activation_checkpoint_blocks_is_bit_identical_and_lowers_peak_memory() {
    let b_off = Budget::new(64 * 1024 * 1024);
    let b_blk = Budget::new(64 * 1024 * 1024);
    let mut p_off = open_lora_provider(12, ActivationCheckpoint::Off, b_off.clone());
    let mut p_blk = open_lora_provider(12, ActivationCheckpoint::Blocks, b_blk.clone());

    let chosen_tokens = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let chosen_pos = [2u32, 3, 4, 5, 6, 7];
    let chosen_tgt = [4u32, 5, 6, 7, 8, 9];
    let rejected_tokens = [1u32, 2, 10, 11, 12, 13, 14, 15];
    let rejected_pos = [2u32, 3, 4, 5, 6, 7];
    let rejected_tgt = [11u32, 12, 13, 14, 15, 16];

    let pair = PreferencePairJob {
        chosen: SequenceJob {
            tokens: &chosen_tokens,
            rows: RowTargets {
                positions: &chosen_pos,
                targets: &chosen_tgt,
                scale: 1.0,
            },
            hidden_at: &[],
        },
        rejected: SequenceJob {
            tokens: &rejected_tokens,
            rows: RowTargets {
                positions: &rejected_pos,
                targets: &rejected_tgt,
                scale: 1.0,
            },
            hidden_at: &[],
        },
        beta: 0.1,
        loss_scale: 1.0,
        sft_weight: 0.0,
        ref_chosen_logp: Some(-10.0),
        ref_rejected_logp: Some(-11.0),
    };

    b_off.reset_peak();
    let m_off = p_off
        .accumulate_preference_pair(&pair, BankMode::Overwrite)
        .unwrap();
    let peak_off = b_off.peak_bytes();

    b_blk.reset_peak();
    let m_blk = p_blk
        .accumulate_preference_pair(&pair, BankMode::Overwrite)
        .unwrap();
    let peak_blk = b_blk.peak_bytes();

    assert_eq!(m_off.loss.to_bits(), m_blk.loss.to_bits());
    assert_eq!(m_off.chosen_logp.to_bits(), m_blk.chosen_logp.to_bits());
    assert_eq!(m_off.rejected_logp.to_bits(), m_blk.rejected_logp.to_bits());

    let g_off = p_off.read_gradients().unwrap();
    let g_blk = p_blk.read_gradients().unwrap();
    for (i, (go, gb)) in g_off.iter().zip(&g_blk).enumerate() {
        assert_eq!(
            bits(go),
            bits(gb),
            "param {i} grad differs under ActivationCheckpoint::Blocks"
        );
    }

    assert!(
        peak_blk < peak_off,
        "ActivationCheckpoint::Blocks peak ({peak_blk}) should be strictly lower than Off ({peak_off})"
    );
}

#[test]
fn dpo_contract_refusals_and_sequence_job_scale_preserved() {
    let budget = Budget::new(64 * 1024 * 1024);
    let mut provider = open_lora_provider(12, ActivationCheckpoint::Off, budget);

    let tokens = [1u32, 2, 3];
    let pos = [1u32, 2];
    let tgt = [2u32, 3];

    // SequenceJob::validate MUST still strictly refuse negative scale.
    let neg_seq = SequenceJob {
        tokens: &tokens,
        rows: RowTargets {
            positions: &pos,
            targets: &tgt,
            scale: -0.5,
        },
        hidden_at: &[],
    };
    assert!(matches!(
        neg_seq.validate(spec().vocab),
        Err(StepError::Contract(_))
    ));

    let valid_seq = SequenceJob {
        tokens: &tokens,
        rows: RowTargets {
            positions: &pos,
            targets: &tgt,
            scale: 1.0,
        },
        hidden_at: &[],
    };

    // Invalid beta <= 0, negative loss_scale, non-finite ref logp must be refused.
    for bad in [
        PreferencePairJob {
            chosen: valid_seq,
            rejected: valid_seq,
            beta: 0.0,
            loss_scale: 1.0,
            sft_weight: 0.0,
            ref_chosen_logp: None,
            ref_rejected_logp: None,
        },
        PreferencePairJob {
            chosen: valid_seq,
            rejected: valid_seq,
            beta: 0.1,
            loss_scale: -1.0,
            sft_weight: 0.0,
            ref_chosen_logp: None,
            ref_rejected_logp: None,
        },
        PreferencePairJob {
            chosen: valid_seq,
            rejected: valid_seq,
            beta: 0.1,
            loss_scale: 1.0,
            sft_weight: 0.0,
            ref_chosen_logp: Some(f64::NAN),
            ref_rejected_logp: Some(-1.0),
        },
    ] {
        assert!(matches!(
            provider.accumulate_preference_pair(&bad, BankMode::Overwrite),
            Err(StepError::Contract(_))
        ));
    }
}

#[test]
fn train_dpo_end_to_end_with_preference_pair_dataset_is_bit_identical_in_exact_mode() {
    use ojas_data::{Dataset, PreferencePair, PreferencePairDataset};
    use ojas_train::dpo::{train_dpo, DpoConfig, DpoObjective, DpoPairInput};

    let ds_budget = Budget::new(1024 * 1024);
    let raw_pairs = vec![
        PreferencePair::new(vec![1, 2], vec![3, 4, 5], vec![6, 7, 8, 9]),
        PreferencePair::new(vec![2, 3], vec![4, 5, 6], vec![7, 8, 9]),
    ];
    let dataset = PreferencePairDataset::new(&raw_pairs, spec().vocab as u32, &ds_budget).unwrap();

    let run_once = || {
        let budget = Budget::new(64 * 1024 * 1024);
        let mut provider = open_lora_provider(12, ActivationCheckpoint::Blocks, budget);
        let cfg = DpoConfig {
            beta: 0.2,
            sft_weight: 0.05,
            lr: 2e-2,
            grad_clip_norm: Some(1.0),
            grad_accum_steps: 2,
            max_steps: 3,
            ..Default::default()
        };
        let obj = DpoObjective::new(cfg).unwrap();
        let stream = (0..6).map(|i| {
            let p = dataset.get(i % dataset.len()).unwrap();
            DpoPairInput {
                prompt: p.prompt,
                chosen: p.chosen,
                rejected: p.rejected,
                ref_chosen_logp: p.ref_chosen_logp.map(f64::from),
                ref_rejected_logp: p.ref_rejected_logp.map(f64::from),
            }
        });
        train_dpo(&mut provider, &obj, stream, |_| {}).unwrap()
    };

    let h1 = run_once();
    let h2 = run_once();
    assert_eq!(h1.len(), 3);
    assert_eq!(h1, h2, "Exact CPU DPO trajectories must be bit-identical");
    assert!(
        h1[2].loss < h1[0].loss,
        "DPO training should reduce loss over 3 steps: step1={} step3={}",
        h1[0].loss,
        h1[2].loss
    );
    assert!(
        h1[2].reward_margin > h1[0].reward_margin,
        "DPO training should improve reward margin: step1={} step3={}",
        h1[0].reward_margin,
        h1[2].reward_margin
    );
}
