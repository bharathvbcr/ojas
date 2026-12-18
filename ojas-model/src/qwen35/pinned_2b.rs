//! The Qwen3.5-2B-Base shape a pinned fine-tune run accepts, and the reader of a Hugging Face
//! `config.json` into a [`Qwen35Spec`] (text tower only). A run compares the two, so a snapshot
//! whose config reads as anything else is refused before any weight is loaded.
//!
//! `ojas-qwen35`'s `tape_spec` builds the same spec on macOS; this reader exists so hosts where
//! that crate does not build read the same fields the same way.

use ojas_io::{parse_json, IoError, JsonValue};

use super::spec::{Qwen35Mixer, Qwen35Spec};
use crate::preflight::{Calibration, Point, PreflightError};
use crate::ActivationCheckpoint;

/// Root keys accepted in a Qwen3.5 conditional-generation `config.json`
/// (matching `ojas-qwen35/src/config.rs`'s `ROOT_READ` + `ROOT_INERT`).
const ROOT_ALLOWED: &[&str] = &[
    "architectures",
    "dtype",
    "image_token_id",
    "model_type",
    "text_config",
    "tie_word_embeddings",
    "torch_dtype",
    "transformers_version",
    "video_token_id",
    "vision_config",
    "vision_end_token_id",
    "vision_start_token_id",
];

/// `text_config` keys accepted in a Qwen3.5 `config.json`
/// (matching `ojas-qwen35/src/config.rs`'s `TEXT_READ` + `TEXT_INERT`).
const TEXT_ALLOWED: &[&str] = &[
    "architectures",
    "attention_bias",
    "attention_dropout",
    "attn_output_gate",
    "bos_token_id",
    "dtype",
    "eos_token_id",
    "full_attention_interval",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "layer_types",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "mamba_ssm_dtype",
    "max_position_embeddings",
    "mlp_only_layers",
    "model_type",
    "mtp_num_hidden_layers",
    "mtp_use_dedicated_embeddings",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "pad_token_id",
    "partial_rotary_factor",
    "rms_norm_eps",
    "rope_parameters",
    "rope_scaling",
    "rope_theta",
    "rope_type",
    "tie_word_embeddings",
    "torch_dtype",
    "transformers_version",
    "use_cache",
    "vocab_size",
];

/// `rope_parameters` keys accepted in a Qwen3.5 `config.json`.
const ROPE_ALLOWED: &[&str] = &[
    "mrope_interleaved",
    "mrope_section",
    "partial_rotary_factor",
    "rope_theta",
    "rope_type",
];

fn e(what: &'static str) -> impl FnOnce(IoError) -> String {
    move |err| format!("{what}: {err:?}")
}

/// Fail-closed key allowlist check matching `ojas-qwen35/src/config.rs::refuse_unknown_keys`.
fn refuse_unknown_keys(obj: &JsonValue, allowed: &[&str], where_: &str) -> Result<(), String> {
    if obj.as_object().is_err() {
        return Err(format!("{where_} is not an object"));
    }
    obj.deny_unknown_keys_at(where_, allowed)
        .map_err(|err| format!("{}; refusing rather than ignoring it", err.detail()))
}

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
    }
}

/// The spec a Hugging Face `config.json` says, field by field. Text-only: the vision tower is not
/// read. A fractional rotary width, an unknown layer type or a field outside its integer type is
/// refused.
pub fn spec_from_hf_config(text: &str) -> Result<Qwen35Spec, String> {
    let root = parse_json(text).map_err(e("config.json"))?;
    refuse_unknown_keys(&root, ROOT_ALLOWED, "config")?;
    let tc = root.field("text_config").map_err(e("text_config"))?;
    refuse_unknown_keys(tc, TEXT_ALLOWED, "text_config")?;
    let u = |k: &str| -> Result<usize, String> {
        let v = tc.get_u64(k).map_err(e("text_config field"))?;
        usize::try_from(v).map_err(|_| format!("{k} = {v} exceeds usize"))
    };
    let layers = tc
        .get_array("layer_types")
        .map_err(e("layer_types"))?
        .iter()
        .map(|v| match v.as_str() {
            Ok("linear_attention") => Ok(Qwen35Mixer::GatedDeltaNet),
            Ok("full_attention") => Ok(Qwen35Mixer::Attention),
            other => Err(format!("layer_types entry {other:?}")),
        })
        .collect::<Result<Vec<_>, String>>()?;
    let rope = tc.field("rope_parameters").map_err(e("rope_parameters"))?;
    refuse_unknown_keys(rope, ROPE_ALLOWED, "text_config.rope_parameters")?;
    let head_dim = u("head_dim")?;
    let factor = rope
        .get_f64("partial_rotary_factor")
        .map_err(e("partial_rotary_factor"))?;
    let rotary = factor * head_dim as f64;
    if rotary.fract() != 0.0 {
        return Err(format!(
            "partial_rotary_factor {factor} gives a fractional rotary width"
        ));
    }
    let mut reserved = Vec::new();
    for k in [
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ] {
        if let Some(v) = root.get(k) {
            let id = v.as_u64().map_err(e("reserved token id"))?;
            reserved.push(u32::try_from(id).map_err(|_| format!("{k} = {id} exceeds u32"))?);
        }
    }
    Ok(Qwen35Spec {
        vocab: u("vocab_size")?,
        hidden: u("hidden_size")?,
        intermediate: u("intermediate_size")?,
        layers,
        q_heads: u("num_attention_heads")?,
        kv_heads: u("num_key_value_heads")?,
        head_dim,
        rotary_dim: rotary as usize,
        rope_theta: rope.get_f64("rope_theta").map_err(e("rope_theta"))?,
        gdn_heads: u("linear_num_key_heads")?,
        gdn_key_dim: u("linear_key_head_dim")?,
        gdn_value_dim: u("linear_value_head_dim")?,
        conv_width: u("linear_conv_kernel_dim")?,
        eps: tc.get_f64("rms_norm_eps").map_err(e("rms_norm_eps"))? as f32,
        max_positions: Some(u("max_position_embeddings")?),
        reserved_token_ids: reserved,
    })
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
    let (at_zero, per_token) = step_line(act);
    let hi = (tokens as u64).max(2);
    let at = |t: u64| Point {
        tokens: t,
        peak_bytes: resident_bytes
            .saturating_add(at_zero)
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

    #[test]
    fn moe_and_unknown_keys_are_refused_fail_closed() {
        let base = config(&layer_types(), "0.25");
        for (key, value) in [
            ("num_experts", "128"),
            ("moe_intermediate_size", "1408"),
            ("decoder_sparse_step", "1"),
            ("unknown_future_knob", "true"),
        ] {
            // Injected at top level
            let top = base.replacen('{', &format!(r#"{{"{key}":{value},"#), 1);
            let err = spec_from_hf_config(&top).expect_err(&format!("top-level {key} must fail"));
            assert!(
                err.contains(key),
                "top-level refusal should name {key}, got: {err}"
            );

            // Injected inside text_config
            let nested = base.replacen(
                r#""text_config":{"#,
                &format!(r#""text_config":{{"{key}":{value},"#),
                1,
            );
            let err =
                spec_from_hf_config(&nested).expect_err(&format!("text_config.{key} must fail"));
            assert!(
                err.contains(key),
                "text_config refusal should name {key}, got: {err}"
            );
        }
    }
}
