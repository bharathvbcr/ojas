//! The Qwen3.5-2B-Base shape a pinned fine-tune run accepts, and the reader of a Hugging Face
//! `config.json` into a [`Qwen35Spec`] (text tower only). A run compares the two, so a snapshot
//! whose config reads as anything else is refused before any weight is loaded.
//!
//! `ojas-qwen35`'s `tape_spec` builds the same spec on macOS; this reader exists so hosts where
//! that crate does not build read the same fields the same way.

use super::spec::{parse_hf_qwen_config, Qwen35Mixer, Qwen35Spec};
use crate::preflight::{Calibration, Point, PreflightError};
use crate::ActivationCheckpoint;

/// config.json of Qwen/Qwen3.5-2B-Base at revision b1485b2f..., as a spec.
pub fn qwen3_5_2b_spec() -> Qwen35Spec {
    let layers = (0..24)
        .map(|i| {
            if i % 4 == 3 {
                Qwen35Mixer::Attention
            } else {
                Qwen35Mixer::GatedDeltaNet
            }
        })
        .collect();
    Qwen35Spec {
        vocab: 248_320,
        hidden: 2048,
        intermediate: 6144,
        layers,
        q_heads: 8,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1e7,
        gdn_heads: 16,
        gdn_key_dim: 128,
        gdn_value_dim: 128,
        conv_width: 4,
        eps: 1e-6,
        max_positions: Some(262_144),
        reserved_token_ids: vec![248_056, 248_057, 248_053, 248_054],
        attn_output_gate: true,
        tie_word_embeddings: true,
        zero_centered_rmsnorm: true,
    }
}

/// config.json of Qwen/Qwen3-8B (pure dense causal LM), as a spec.
pub fn qwen3_8b_spec() -> Qwen35Spec {
    Qwen35Spec {
        vocab: 151_936,
        hidden: 4096,
        intermediate: 12_288,
        layers: vec![Qwen35Mixer::Attention; 36],
        q_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        rotary_dim: 128,
        rope_theta: 1e6,
        gdn_heads: 0,
        gdn_key_dim: 0,
        gdn_value_dim: 0,
        conv_width: 0,
        eps: 1e-6,
        max_positions: Some(40_960),
        reserved_token_ids: Vec::new(),
        attn_output_gate: false,
        tie_word_embeddings: false,
        zero_centered_rmsnorm: false,
    }
}

/// The spec a Hugging Face `config.json` says, field by field. Supports both
/// Qwen 3.5 hybrid (`qwen3_5` / `qwen3_5_text`) and Qwen 3 pure dense (`qwen3`).
/// Enforces the shared fail-closed allowlist: sparse MoE keys (`num_experts`,
/// `moe_intermediate_size`, `decoder_sparse_step`) and any unknown key are
/// refused by name.
pub fn spec_from_hf_config(text: &str) -> Result<Qwen35Spec, String> {
    parse_hf_qwen_config(text, false).map(|parsed| parsed.spec)
}

/// Step memory of the pinned 2B under `TapeStepProvider` on a GPU path above the bytes the run holds once the
/// base is open (weights in their stored dtype, tables, adapters, the backend's workspace): `(at 0
/// tokens, per token)` for one micro-batch at rank 16. Each figure below is the budget's dry-run peak
/// minus the resident bytes.
///
/// Both lines were calibrated on an out-of-tree GPU path: they sit above every peak it measured,
/// and the measurements live with that code. The test below keeps the measured points the lines
/// must cover.
///
/// Blocks: 256 MiB + 1 MiB per token. Off: 256 MiB + 11 MiB per token.
pub fn step_line(act: ActivationCheckpoint) -> (u64, u64) {
    match act {
        ActivationCheckpoint::Blocks => (256 << 20, 1 << 20),
        ActivationCheckpoint::Off => (256 << 20, 11 << 20),
    }
}

/// Extra step memory for an attention engine that materializes full `T x T` f32 score matrices
/// (two buffers in backward) for one `(batch, KV head)` pair (`2 * group * tokens * tokens * 4`)
/// when a single pair exceeds `scratch_limit_bytes`; returns `0` when one pair fits the limit and
/// `None` on `u64` overflow.
pub fn attn_score_extra_bytes(
    group: usize,
    tokens: usize,
    scratch_limit_bytes: u64,
) -> Option<u64> {
    let pair = u64::try_from(group)
        .ok()?
        .checked_mul(u64::try_from(tokens).ok()?)?
        .checked_mul(u64::try_from(tokens).ok()?)?
        .checked_mul(8)?;
    Some(if pair > scratch_limit_bytes { pair } else { 0 })
}

/// The pre-flight's analytic calibration for a run of the pinned 2B at `tokens` whose open left
/// `resident_bytes` live in its budget: the peak is `resident_bytes` plus [`step_line`]. The
/// calibration contains the run's own resident bytes, so the pre-flight's `external_live_bytes` is what
/// someone else holds (0 for a budget only this run charges), never `resident_bytes` again. The dry run
/// under the budget stays the gate; this only refuses before it what cannot fit.
pub fn step_calibration(
    tokens: usize,
    act: ActivationCheckpoint,
    resident_bytes: u64,
) -> Result<Calibration, PreflightError> {
    step_calibration_with_extra(tokens, act, resident_bytes, 0)
}

/// Like [`step_calibration`], adding `extra_bytes` of attention-engine or backend scratch memory
/// at `tokens` (for example, quadratic score buffers from [`attn_score_extra_bytes`] that exceed
/// the linear `O(T)` step model).
pub fn step_calibration_with_extra(
    tokens: usize,
    act: ActivationCheckpoint,
    resident_bytes: u64,
    extra_bytes: u64,
) -> Result<Calibration, PreflightError> {
    let (at_zero, per_token) = step_line(act);
    let hi = (tokens as u64).max(2);
    let at = |t: u64| Point {
        tokens: t,
        peak_bytes: resident_bytes
            .saturating_add(at_zero)
            .saturating_add(extra_bytes)
            .saturating_add(t.saturating_mul(per_token)),
    };
    Calibration::from_points(
        "qwen3.5-2b-base step above resident",
        resident_bytes,
        &[at(hi / 2), at(hi)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(layers: &str, factor: &str) -> String {
        format!(
            r#"{{"image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054,
"text_config":{{"vocab_size":248320,"hidden_size":2048,"intermediate_size":6144,"layer_types":[{layers}],
"num_attention_heads":8,"num_key_value_heads":2,"head_dim":256,
"rope_parameters":{{"partial_rotary_factor":{factor},"rope_theta":10000000.0}},
"linear_num_key_heads":16,"linear_key_head_dim":128,"linear_value_head_dim":128,
"linear_conv_kernel_dim":4,"rms_norm_eps":1e-06,"max_position_embeddings":262144}}}}"#
        )
    }

    fn layer_types() -> String {
        (0..24)
            .map(|i| {
                if i % 4 == 3 {
                    "\"full_attention\""
                } else {
                    "\"linear_attention\""
                }
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    fn the_2b_config_reads_as_the_pinned_spec() {
        let got = spec_from_hf_config(&config(&layer_types(), "0.25")).unwrap();
        assert_eq!(got, qwen3_5_2b_spec());
    }

    #[test]
    fn a_fractional_rotary_width_or_an_unknown_layer_is_refused() {
        assert!(spec_from_hf_config(&config(&layer_types(), "0.3")).is_err());
        assert!(spec_from_hf_config(&config("\"conv\"", "0.25")).is_err());
        assert!(spec_from_hf_config("{}").is_err());
    }

    #[test]
    fn a_changed_shape_does_not_equal_the_pin() {
        let changed = config(&layer_types(), "0.25").replace("6144", "6145");
        assert_ne!(spec_from_hf_config(&changed).unwrap(), qwen3_5_2b_spec());
    }
    // A regression case from a GPU path outside this repository: the old nominal calibration (8 GiB
    // resident, the resident bytes passed again as live) refused this 7 GiB cap for a bf16 base
    // before the dry run ran.
    #[test]
    fn a_bf16_base_step_at_512_is_admitted_under_7_gib() {
        use crate::preflight::plan;
        let cal = step_calibration(512, ActivationCheckpoint::Blocks, 3_986_137_348).unwrap();
        let p = plan(&cal, 512, &[512], 7 << 30, 0).expect("admitted");
        assert!(p.estimated_bytes < 7 << 30, "{p:?}");
    }

    #[test]
    fn each_line_covers_every_measured_peak_within_half_again() {
        use ActivationCheckpoint::{Blocks, Off};
        for (act, tokens, resident, peak) in [
            // F32 base
            (Blocks, 512u64, 7_748_690_180u64, 8_302_924_088u64),
            (Blocks, 1024, 7_748_952_324, 8_727_732_536),
            (Blocks, 2048, 7_749_476_612, 9_577_349_432),
            // Bf16 base
            (Blocks, 512, 3_986_137_348, 4_678_512_952),
            (Blocks, 1024, 3_986_399_492, 5_191_926_072),
            (Blocks, 2048, 3_986_923_780, 6_218_752_312),
            (Off, 128, 3_985_940_740, 5_526_242_616),
            (Off, 256, 3_986_006_276, 6_887_385_400),
        ] {
            let cal = step_calibration(tokens as usize, act, resident).unwrap();
            let est = cal.peak_bytes(tokens).unwrap();
            assert!(
                est >= peak,
                "{tokens}: estimate {est} below the measured {peak}"
            );
            let (above_est, above_meas) = (est - resident, peak - resident);
            assert!(
                2 * above_est <= 3 * above_meas,
                "{tokens}: {above_est} vs {above_meas}"
            );
        }
    }

    #[test]
    fn step_line_covers_tiled_gemm_peak_at_4096_and_8192_tokens() {
        use ActivationCheckpoint::{Blocks, Off};
        // Tiled GEMM attention caps score scratch at 256 MiB (ATTN_GEMM_SCRATCH_BYTES), matching
        // step_line's intercept so linear per-token activation growth plus bounded attention
        // scratch stays covered at 4096 and 8192 tokens for both Blocks and Off.
        const TILED_GEMM_SCRATCH_CAP: u64 = 256 << 20;
        let bf16_resident: u64 = 3_986_923_780;
        for (act, per_token_model) in [(Blocks, 1u64 << 20), (Off, 11u64 << 20)] {
            let (at_zero, per_token) = step_line(act);
            assert_eq!(at_zero, TILED_GEMM_SCRATCH_CAP);
            assert_eq!(per_token, per_token_model);
            for tokens in [4096u64, 8192u64] {
                let cal = step_calibration(tokens as usize, act, bf16_resident).unwrap();
                let est = cal.peak_bytes(tokens).unwrap();
                // Linear activation peak + bounded 256 MiB tiled GEMM scratch.
                let tiled_gemm_peak =
                    bf16_resident + tokens * per_token_model + TILED_GEMM_SCRATCH_CAP;
                assert!(
                    est >= tiled_gemm_peak,
                    "{act:?} at {tokens}: estimate {est} below tiled GEMM peak {tiled_gemm_peak}"
                );
            }
        }
    }

    #[test]
    fn the_resident_bytes_are_the_runs_own_and_not_a_constant() {
        use crate::preflight::{plan, PreflightError, RefusalReason};
        let f32_resident = 7_748_952_324;
        let cal = step_calibration(1024, ActivationCheckpoint::Blocks, f32_resident).unwrap();
        assert_eq!(cal.resident_bytes(), f32_resident);
        assert!(plan(&cal, 1024, &[1024], 10 << 30, 0).is_ok());
        match plan(&cal, 1024, &[1024], 7 << 30, 0) {
            Err(PreflightError::Refused(r)) => {
                assert_eq!(r.reason, RefusalReason::ResidentExceedsCap)
            }
            other => panic!("an f32 base under 7 GiB must refuse on the weights: {other:?}"),
        }
    }

    #[test]
    fn off_keeps_more_per_token_than_blocks() {
        assert!(step_line(ActivationCheckpoint::Off).1 > step_line(ActivationCheckpoint::Blocks).1);
        assert!(step_calibration(1, ActivationCheckpoint::Off, 0).is_ok());
    }

    fn qwen3_8b_config_json() -> &'static str {
        r#"{
          "architectures": ["Qwen3ForCausalLM"],
          "attention_bias": false,
          "attention_dropout": 0.0,
          "bos_token_id": 151643,
          "eos_token_id": 151645,
          "head_dim": 128,
          "hidden_act": "silu",
          "hidden_size": 4096,
          "initializer_range": 0.02,
          "intermediate_size": 12288,
          "max_position_embeddings": 40960,
          "model_type": "qwen3",
          "num_attention_heads": 32,
          "num_hidden_layers": 36,
          "num_key_value_heads": 8,
          "rms_norm_eps": 1e-06,
          "rope_scaling": null,
          "rope_theta": 1000000,
          "tie_word_embeddings": false,
          "torch_dtype": "bfloat16",
          "transformers_version": "4.51.0",
          "use_cache": true,
          "vocab_size": 151936
        }"#
    }

    #[test]
    fn qwen3_8b_config_parses_to_canonical_dense_spec_and_layout() {
        use crate::qwen35::{hf_tensors, parse_hf_qwen_config};

        let parsed = parse_hf_qwen_config(qwen3_8b_config_json(), true).unwrap();
        assert_eq!(parsed.model_type, "qwen3");
        assert_eq!(parsed.tower_prefix, "model.");
        assert_eq!(parsed.spec, qwen3_8b_spec());
        assert!(parsed.spec.is_pure_dense());
        assert!(!parsed.spec.has_gdn());
        assert!(!parsed.spec.attn_output_gate);
        assert!(!parsed.spec.tie_word_embeddings);
        assert!(!parsed.spec.zero_centered_rmsnorm);

        let via_pinned = spec_from_hf_config(qwen3_8b_config_json()).unwrap();
        assert_eq!(via_pinned, qwen3_8b_spec());

        let tensors = hf_tensors(&parsed.spec, &parsed.tower_prefix);
        assert!(tensors
            .iter()
            .any(|t| t.name == "lm_head.weight" && t.shape == vec![151_936, 4096]));
        assert!(tensors
            .iter()
            .any(|t| t.name == "model.layers.0.self_attn.q_proj.weight"
                && t.shape == vec![4096, 4096]));
        assert!(!tensors.iter().any(|t| t.name.contains("linear_attn")));
    }

    #[test]
    fn sparse_moe_and_unknown_keys_are_refused() {
        let base_q3 = qwen3_8b_config_json();
        let base_q35 = config(&layer_types(), "0.25");
        for moe_key in [
            "\"num_experts\": 128",
            "\"moe_intermediate_size\": 768",
            "\"decoder_sparse_step\": 1",
            "\"num_experts_per_tok\": 8",
            "\"unknown_experimental_flag\": true",
        ] {
            let bad_q3 = base_q3.replace(
                "\"vocab_size\": 151936",
                &format!("{moe_key}, \"vocab_size\": 151936"),
            );
            assert_ne!(bad_q3, base_q3);
            let err_q3 = spec_from_hf_config(&bad_q3).unwrap_err();
            let key_name = moe_key.split('"').nth(1).unwrap();
            assert!(err_q3.contains(key_name), "qwen3 err={err_q3}");

            let bad_q35 = base_q35.replace(
                "\"vocab_size\":248320",
                &format!("{moe_key},\"vocab_size\":248320"),
            );
            assert_ne!(bad_q35, base_q35);
            let err_q35 = spec_from_hf_config(&bad_q35).unwrap_err();
            assert!(err_q35.contains(key_name), "qwen3.5 err={err_q35}");
        }
    }

    #[test]
    fn gemm_admission_accounts_for_512_mib_at_4096_and_2_gib_at_8192_for_2b() {
        use crate::preflight::{plan, PreflightError, RefusalReason};

        let spec = qwen3_5_2b_spec();
        let group = spec.q_heads / spec.kv_heads;
        assert_eq!(group, 4);
        let scratch_limit = 256u64 << 20;

        // At T = 2048: 2 * 4 * 2048^2 * 4 = 128 MiB <= 256 MiB scratch limit -> 0 extra bytes.
        assert_eq!(attn_score_extra_bytes(group, 2048, scratch_limit), Some(0));

        // At T = 4096: 2 * 4 * 4096^2 * 4 = 512 MiB > 256 MiB.
        let extra_4096 = attn_score_extra_bytes(group, 4096, scratch_limit).unwrap();
        assert_eq!(extra_4096, 512 << 20);

        // At T = 8192: 2 * 4 * 8192^2 * 4 = 2 GiB > 256 MiB.
        let extra_8192 = attn_score_extra_bytes(group, 8192, scratch_limit).unwrap();
        assert_eq!(extra_8192, 2 << 30);

        let resident = 4u64 << 30;
        for (tokens, expected_extra) in [(4096usize, 512u64 << 20), (8192, 2u64 << 30)] {
            let linear = step_calibration(tokens, ActivationCheckpoint::Blocks, resident).unwrap();
            let gemm = step_calibration_with_extra(
                tokens,
                ActivationCheckpoint::Blocks,
                resident,
                expected_extra,
            )
            .unwrap();
            let linear_peak = linear.peak_bytes(tokens as u64).unwrap();
            let gemm_peak = gemm.peak_bytes(tokens as u64).unwrap();
            assert_eq!(gemm_peak - linear_peak, expected_extra);

            // A cap that fits the linear O(T) estimate refuses once GEMM score bytes are included.
            assert!(plan(&linear, tokens as i64, &[tokens as u64], linear_peak, 0).is_ok());
            let err = plan(&gemm, tokens as i64, &[tokens as u64], linear_peak, 0).unwrap_err();
            assert!(
                matches!(
                    err,
                    PreflightError::Refused(ref r)
                        if r.reason == RefusalReason::Estimate && r.estimated_bytes == gemm_peak
                ),
                "expected Estimate refusal at {tokens} tokens, got {err:?}"
            );
            assert!(plan(&gemm, tokens as i64, &[tokens as u64], gemm_peak, 0).is_ok());
        }
    }
}
