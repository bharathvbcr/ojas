//! The whole EmbeddingGemma 2 audio tower and embedder
//! (`EmbedGemma2Audio::load` + `encode_audio`) on tiny random checkpoints,
//! against an f64 host forward written the way transformers writes it
//! (`tests/common/embedgemma2_audio.rs`). It runs everywhere `cargo test`
//! reaches a GPU, with no checkpoint: the real one is
//! `tests/embedgemma2_audio_model.rs`.
//!
//! Two configurations. `tiny` (hidden 64, head dim 16, chunk 4, window of 4
//! past frames) gives several blocks to a short clip; `wide` has the
//! checkpoint's attention geometry (chunk 12, context left 13, head dim 128)
//! at a small hidden size. Both have finite clip bounds, a gradient clip and a
//! logit cap that bite (checked: the reference with each relaxed disagrees with
//! the real one by far more than the bound), mel bins equal to the first conv's
//! channels, and a mask with every way to be padded: a clip all valid, one with
//! masked trailing frames, one with a hole in the middle (so invalid rows feed
//! later valid ones through the causal conv), a one-frame clip and a clip with
//! no valid frame.
//!
//! The checkpoint is built in memory as safetensors bytes (bf16 weights, scalar
//! bounds) and opened with `SafeTensors::from_bytes`.
//!
//! Bounds, fixed before any run (the same as the real-checkpoint test): the
//! subsample output, each layer's residual stream and the tower output within
//! `1e-4` of their largest magnitude; the soft tokens within `1e-4` max abs
//! (they are RMS-normalized then projected: unit scale); a clip alone and
//! inside the batch bit for bit equal.
//!
//! `GemmOperands::Bf16` runs the same checkpoints and clips against the same f64
//! forward within the looser bounds of [`BF16`] (measured, then set at twice the
//! worst), with the same batch-independence and poisoned-activation checks, and
//! `bf16_mode_is_not_the_exact_forward` shows the mode is not the exact forward
//! under another name.

#![cfg(target_os = "macos")]

mod common;

use common::embedgemma2_audio::{audio_forward, AudioRef, Weights};
use common::embedgemma2_mm::{audio_weights as random_weights, TowerWeight as Weight};
use common::{with_gpu, SplitMix};
use tessl::embedgemma2_audio::{
    sub_rows, AudioConfig, AudioInput, AudioOutput, EmbedGemma2Audio, MAX_CALL_CLIPS, MAX_CALL_FRAMES, MAX_CLIPS,
    MAX_FRAMES_PER_FORWARD,
};
use tessl::gemm::GemmOperands;
use tessl::safetensors::SafeTensors;
use tessl::tensor::f32_slice_to_bf16;

const LAYER_REL: f64 = 1e-4;
const SOFT_ABS: f64 = 1e-4;

const TINY: &str = r#"{"text_config":{"hidden_size":40},"audio_config":{
"attention_chunk_size":4,"attention_context_left":5,"attention_context_right":0,
"attention_invalid_logits_value":-1000000000.0,"attention_logit_cap":4.0,"conv_kernel_size":5,
"gradient_clipping":2.5,"hidden_act":"silu","hidden_size":64,"model_type":"gemma4_audio",
"num_attention_heads":4,"num_hidden_layers":2,"output_proj_dims":48,"residual_weight":0.5,
"rms_norm_eps":1e-05,"subsampling_conv_channels":[32,8],"use_clipped_linears":true}}"#;

const WIDE: &str = r#"{"text_config":{"hidden_size":24},"audio_config":{
"attention_chunk_size":12,"attention_context_left":13,"attention_context_right":0,
"attention_invalid_logits_value":-1000000000.0,"attention_logit_cap":4.0,"conv_kernel_size":5,
"gradient_clipping":3.0,"hidden_act":"silu","hidden_size":256,"model_type":"gemma4_audio",
"num_attention_heads":2,"num_hidden_layers":1,"output_proj_dims":48,"residual_weight":0.5,
"rms_norm_eps":1e-06,"subsampling_conv_channels":[32,32],"use_clipped_linears":true}}"#;

fn reference_weights(w: &[Weight]) -> Weights {
    w.iter().map(|t| (t.name.clone(), t.data.clone())).collect()
}

/// safetensors bytes of every weight (bf16), plus `extra` tensors (f32 zeros).
fn safetensors_bytes(w: &[Weight], extra: &[(&str, &[usize])]) -> Vec<u8> {
    safetensors_bytes_with_f32(w, extra, &[])
}

/// [`safetensors_bytes`] with the tensors named in `f32_names` stored as F32
/// (the same values, already bf16-representable).
fn safetensors_bytes_with_f32(w: &[Weight], extra: &[(&str, &[usize])], f32_names: &[&str]) -> Vec<u8> {
    let mut entries: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    for t in w {
        if f32_names.contains(&t.name.as_str()) {
            let bytes = t.data.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect();
            entries.push((t.name.clone(), "F32", t.shape.clone(), bytes));
            continue;
        }
        let bits = f32_slice_to_bf16(&t.data.iter().map(|&v| v as f32).collect::<Vec<_>>());
        let bytes = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        entries.push((t.name.clone(), "BF16", t.shape.clone(), bytes));
    }
    for &(name, shape) in extra {
        let n: usize = shape.iter().product();
        entries.push((name.to_string(), "F32", shape.to_vec(), vec![0u8; n * 4]));
    }
    let mut header = String::from("{");
    let mut data = Vec::new();
    for (i, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
        let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
        if i > 0 {
            header.push(',');
        }
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            shape.join(","),
            data.len(),
            data.len() + bytes.len()
        ));
        data.extend_from_slice(bytes);
    }
    header.push('}');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    out
}

fn open(tag: &str, bytes: Vec<u8>) -> SafeTensors<'static> {
    SafeTensors::from_bytes_named(tag, bytes).unwrap()
}

/// A clip of `frames` frames with `valid(frame)` as its mask.
fn clip(cfg: &AudioConfig, frames: usize, seed: u64, valid: impl Fn(usize) -> bool) -> AudioInput {
    let mut r = SplitMix::new(seed);
    AudioInput {
        input_features: (0..frames * cfg.mel_bins() as usize).map(|_| 2.0 * r.unit()).collect(),
        mask: (0..frames).map(valid).collect(),
    }
}

/// The clips of the main test; `scale` sets the lengths so the `wide`
/// configuration (blocks of 12) spans several blocks too.
fn clips(cfg: &AudioConfig, scale: usize) -> Vec<AudioInput> {
    vec![
        clip(cfg, 41 * scale, 1, |_| true),
        clip(cfg, 58 * scale, 2, |f| f < 45 * scale),
        clip(cfg, 30 * scale, 3, |f| !(8 * scale..16 * scale).contains(&f)),
        clip(cfg, 1, 4, |_| true),
        clip(cfg, 3, 5, |_| false),
    ]
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

fn max_abs(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - y).abs())
        .fold(0.0, f64::max)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every stage of clip `i`, bit for bit, in two outputs.
fn assert_bit_equal(what: &str, a: &AudioOutput, ia: usize, b: &AudioOutput, ib: usize) {
    assert_eq!(a.out_masks[ia], b.out_masks[ib], "{what}: out mask");
    assert_eq!(
        bits(&a.soft_tokens[ia]),
        bits(&b.soft_tokens[ib]),
        "{what}: soft tokens"
    );
    if !a.trace.is_empty() && !b.trace.is_empty() {
        let (ta, tb) = (&a.trace[ia], &b.trace[ib]);
        assert_eq!(bits(&ta.subsample), bits(&tb.subsample), "{what}: subsample");
        for (l, (x, y)) in ta.layers.iter().zip(&tb.layers).enumerate() {
            assert_eq!(bits(x), bits(y), "{what}: layer {l}");
        }
        assert_eq!(bits(&ta.tower_out), bits(&tb.tower_out), "{what}: tower out");
    }
}

/// How close a run must be to the f64 forward: each stage within `layer_rel` of
/// its largest magnitude, the soft tokens within `soft_abs`.
#[derive(Clone, Copy)]
struct Tol {
    layer_rel: f64,
    soft_abs: f64,
}

/// What `ExactF32` is held to (the bounds above, fixed before any run).
const EXACT: Tol = Tol {
    layer_rel: LAYER_REL,
    soft_abs: SOFT_ABS,
};

fn check_against_reference(name: &str, cfg: &AudioConfig, w: &[Weight], scale: usize) {
    check_with(name, cfg, w, scale, GemmOperands::ExactF32, EXACT);
}

/// [`check_against_reference`] at `operands`, within `tol`. Every property of
/// the exact run (a clip alone is bit for bit the clip in a batch, reordering
/// and repeating clips, tracing, poisoned activations) holds for `Bf16` too.
fn check_with(name: &str, cfg: &AudioConfig, w: &[Weight], scale: usize, operands: GemmOperands, tol: Tol) {
    let st = open(name, safetensors_bytes(w, &[("vision_tower.unused.weight", &[3])]));
    let rw = reference_weights(w);
    let batch = clips(cfg, scale);
    let refs: Vec<AudioRef> = batch
        .iter()
        .map(|c| audio_forward(cfg, &rw, &to_f64(&c.input_features), &c.mask))
        .collect();
    // The mask patterns must really exercise padding.
    assert!(
        refs[1].out_mask.iter().any(|&m| !m) && refs[1].out_mask[0],
        "test bug: trailing mask"
    );
    let hole = &refs[2].out_mask;
    assert!(
        hole.iter()
            .position(|&m| !m)
            .is_some_and(|f| hole[f..].iter().any(|&m| m)),
        "test bug: the hole must be followed by valid rows"
    );
    assert!(
        refs[4].soft.is_empty() && !refs[4].out_mask[0],
        "test bug: no valid frame"
    );

    with_gpu(|rt| {
        if operands == GemmOperands::Bf16 && !rt.has_tensorops() {
            return;
        }
        let model = EmbedGemma2Audio::load_with(rt, &st, "", cfg.clone(), operands).unwrap();
        let out = model.encode_audio(&batch, true).unwrap();
        assert_eq!(out.forwards, 1, "the tiny batch must share one forward");
        let (h, od, ed) = (cfg.hidden as usize, cfg.out_dims as usize, cfg.embed_dim as usize);
        for (i, (c, want)) in batch.iter().zip(&refs).enumerate() {
            let t = sub_rows(c.mask.len());
            assert_eq!(out.out_masks[i], want.out_mask, "{name} clip {i}: out mask");
            let tr = &out.trace[i];
            let mut stages: Vec<(String, &[f32], &[f64], usize)> = vec![
                ("subsample".into(), &tr.subsample, &want.subsample, h),
                ("tower_out".into(), &tr.tower_out, &want.tower, od),
            ];
            for (l, (got, w)) in tr.layers.iter().zip(&want.layers).enumerate() {
                stages.push((format!("layer {l}"), got, w, h));
            }
            for (stage, got, want_v, width) in stages {
                assert_eq!(got.len(), t * width, "{name} clip {i} {stage}: rows");
                let scale = want_v.iter().map(|v| v.abs()).fold(0.0, f64::max);
                let err = max_abs(got, want_v);
                eprintln!(
                    "{name} clip {i} ({} frames) {stage}: max abs {err:.3e} of scale {scale:.3e}",
                    c.mask.len()
                );
                assert!(
                    err <= tol.layer_rel * scale,
                    "{name} {operands:?} clip {i} {stage}: max abs {err:.3e} > {:.0e} * {scale:.3e}",
                    tol.layer_rel
                );
            }
            assert_eq!(out.soft_tokens[i].len(), want.soft.len(), "{name} clip {i}: soft rows");
            assert_eq!(want.soft.len(), want.out_mask.iter().filter(|&&m| m).count() * ed);
            let err = max_abs(&out.soft_tokens[i], &want.soft);
            eprintln!("{name} clip {i}: soft max abs {err:.3e}");
            assert!(
                err <= tol.soft_abs,
                "{name} {operands:?} clip {i}: soft tokens max abs {err:.3e} > {:.0e}",
                tol.soft_abs
            );
        }

        // Each clip alone is bit for bit what it is in the batch.
        for (i, c) in batch.iter().enumerate() {
            let alone = model.encode_audio(std::slice::from_ref(c), true).unwrap();
            assert_bit_equal(&format!("{name} clip {i} alone vs batched"), &alone, 0, &out, i);
        }
        // Reordered, and a clip repeated.
        let order = [3usize, 1, 4, 1, 0, 2];
        let shuffled: Vec<AudioInput> = order.iter().map(|&i| batch[i].clone()).collect();
        let sh = model.encode_audio(&shuffled, true).unwrap();
        for (pos, &i) in order.iter().enumerate() {
            assert_bit_equal(&format!("{name} reordered {pos}"), &sh, pos, &out, i);
        }
        // Tracing changes nothing about the soft tokens.
        let plain = model.encode_audio(&batch, false).unwrap();
        assert!(plain.trace.is_empty());
        for i in 0..batch.len() {
            assert_eq!(
                bits(&plain.soft_tokens[i]),
                bits(&out.soft_tokens[i]),
                "{name} clip {i}: trace"
            );
        }

        // Every unzeroed activation poisoned with NaN: no bit moves.
        rt.set_poison_unzeroed(true);
        let poisoned = model.encode_audio(&batch, true);
        rt.set_poison_unzeroed(false);
        let poisoned = poisoned.unwrap();
        for i in 0..batch.len() {
            assert_bit_equal(&format!("{name} poisoned clip {i}"), &poisoned, i, &out, i);
        }
        assert!(out.soft_tokens.iter().flatten().all(|v| v.is_finite()));
    });
}

#[test]
fn tiny_audio_tower_matches_the_f64_forward() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    assert_eq!(
        (cfg.head_dim(), cfg.chunk, cfg.past(), cfg.mel_bins(), cfg.proj_in()),
        (16, 4, 4, 32, 64)
    );
    check_against_reference("tiny", &cfg, &random_weights(&cfg, 2026), 1);
}

#[test]
fn wide_audio_tower_has_the_checkpoints_attention_geometry() {
    let cfg = AudioConfig::from_config_json(WIDE).unwrap();
    assert_eq!(
        (cfg.head_dim(), cfg.chunk, cfg.past(), cfg.ctx(), cfg.rel_rows()),
        (128, 12, 12, 24, 13)
    );
    check_against_reference("wide", &cfg, &random_weights(&cfg, 7), 1);
}

/// What `Bf16` operands are held to against the f64 forward. Measured on these
/// towers (`--nocapture` prints every stage): the worst stage is 1.05e-2 of its
/// largest magnitude (tiny, clip 0, layer 1), the worst soft token 1.9e-2 max
/// abs; a bf16 rounding of a GEMM operand is 3.9e-3 relative, so a stage after
/// a few of them sits at a few times that. The bounds are twice the worst
/// measured. They are 200 times the exact path's, so a `Bf16` run that was
/// exact would also pass them: `bf16_mode_is_not_the_exact_forward` is what
/// shows it is not.
const BF16: Tol = Tol {
    layer_rel: 2e-2,
    soft_abs: 4e-2,
};

/// The tiny and wide towers with `Bf16` operands against the f64 forward: the
/// split q|k|v path (random bounds), every mask pattern, a clip alone equal to
/// the clip in a batch, bit for bit, and the poisoned-activation run.
#[test]
fn bf16_tiny_audio_tower_matches_the_f64_forward() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    check_with("tiny", &cfg, &random_weights(&cfg, 2026), 1, GemmOperands::Bf16, BF16);
    let cfg = AudioConfig::from_config_json(WIDE).unwrap();
    check_with("wide", &cfg, &random_weights(&cfg, 7), 1, GemmOperands::Bf16, BF16);
}

/// Gives layer `li`'s k and v projections q's four bounds, so the model fuses
/// that layer's q, k and v into one GEMM on one clamped input.
fn share_qkv_bounds(w: &mut [Weight], li: usize) {
    for s in ["input_min", "input_max", "output_min", "output_max"] {
        let q = w
            .iter()
            .find(|t| t.name == format!("audio_tower.layers.{li}.self_attn.q_proj.{s}"))
            .expect("q bound")
            .data
            .clone();
        for n in ["k_proj", "v_proj"] {
            let name = format!("audio_tower.layers.{li}.self_attn.{n}.{s}");
            w.iter_mut().find(|t| t.name == name).expect("bound").data = q.clone();
        }
    }
}

fn fused_layers(cfg: &AudioConfig, w: &[Weight]) -> usize {
    let st = open("fused", safetensors_bytes(w, &[("vision_tower.unused.weight", &[3])]));
    with_gpu(|rt| {
        EmbedGemma2Audio::load(rt, &st, "", cfg.clone())
            .unwrap()
            .fused_qkv_layers()
    })
}

/// The real checkpoint's q, k and v share their clamps, so the model runs one
/// fused projection on one clamped input; the random towers above give each
/// its own, which takes the three-GEMM path. These hold the fused path (every
/// layer) and a mix (layer 0 fused, layer 1 not) to the same f64 forward, the
/// same bounds, and clip alone equals clip in a batch bit for bit.
#[test]
fn shared_qkv_clamps_run_as_one_fused_projection() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    let plain = random_weights(&cfg, 2026);
    assert_eq!(fused_layers(&cfg, &plain), 0, "random bounds must take the split path");

    let mut all = random_weights(&cfg, 2026);
    for li in 0..cfg.layers as usize {
        share_qkv_bounds(&mut all, li);
    }
    assert_eq!(fused_layers(&cfg, &all), cfg.layers as usize);
    check_against_reference("tiny, fused q|k|v", &cfg, &all, 1);

    let mut mixed = random_weights(&cfg, 2026);
    share_qkv_bounds(&mut mixed, 0);
    assert_eq!(fused_layers(&cfg, &mixed), 1);
    check_against_reference("tiny, one fused layer", &cfg, &mixed, 1);

    let wide = AudioConfig::from_config_json(WIDE).unwrap();
    let mut w = random_weights(&wide, 7);
    share_qkv_bounds(&mut w, 0);
    assert_eq!(fused_layers(&wide, &w), 1);
    check_against_reference("wide, fused q|k|v", &wide, &w, 1);
}

/// The fused q|k|v projection and a mix of fused and split layers, at `Bf16`:
/// the clamped attention input is one bf16 buffer for q, k and v, or three.
#[test]
fn bf16_runs_the_fused_and_the_split_qkv_projection() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    let mut all = random_weights(&cfg, 2026);
    for li in 0..cfg.layers as usize {
        share_qkv_bounds(&mut all, li);
    }
    assert_eq!(fused_layers(&cfg, &all), cfg.layers as usize);
    check_with("tiny, fused q|k|v", &cfg, &all, 1, GemmOperands::Bf16, BF16);

    let mut mixed = random_weights(&cfg, 2026);
    share_qkv_bounds(&mut mixed, 0);
    assert_eq!(fused_layers(&cfg, &mixed), 1);
    check_with("tiny, one fused layer", &cfg, &mixed, 1, GemmOperands::Bf16, BF16);

    let wide = AudioConfig::from_config_json(WIDE).unwrap();
    let mut w = random_weights(&wide, 7);
    share_qkv_bounds(&mut w, 0);
    assert_eq!(fused_layers(&wide, &w), 1);
    check_with("wide, fused q|k|v", &wide, &w, 1, GemmOperands::Bf16, BF16);
}

/// Elements of every projection the tower holds, from its config.
fn projection_elements(cfg: &AudioConfig) -> usize {
    let (h, layers) = (cfg.hidden as usize, cfg.layers as usize);
    let per_layer = 2 * (h * 4 * h + 4 * h * h) // two feed-forwards
        + 3 * h * h + h * h // q|k|v, attention output
        + 2 * h * h + h * h; // light conv: linear_start, linear_end
    cfg.proj_in() as usize * h
        + layers * per_layer
        + h * cfg.out_dims as usize
        + cfg.out_dims as usize * cfg.embed_dim as usize
}

/// `Bf16` is a different forward, not the exact one under another name: the
/// weights are bf16 on the device (2 bytes fewer per projection element than the
/// f32 widening), the soft tokens differ from the exact ones by far more than
/// the exact path's bound against the reference (and are not the reference's
/// rounded either: they are what bf16 operands give), a runtime with relaxed f32
/// GEMMs on is accepted (no GEMM of this forward is an f32 one) where the exact
/// forward refuses it, and a projection stored in f32 is refused by name rather
/// than rounded.
#[test]
fn bf16_mode_is_not_the_exact_forward() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    let w = random_weights(&cfg, 2026);
    let st = open("modes", safetensors_bytes(&w, &[("vision_tower.unused.weight", &[3])]));
    let batch = clips(&cfg, 1);
    let want = audio_forward(
        &cfg,
        &reference_weights(&w),
        &to_f64(&batch[0].input_features),
        &batch[0].mask,
    );
    with_gpu(|rt| {
        let exact = EmbedGemma2Audio::load(rt, &st, "", cfg.clone()).unwrap();
        assert_eq!(exact.operands(), GemmOperands::ExactF32);
        let e = exact.encode_audio(&batch, false).unwrap();
        if !rt.has_tensorops() {
            let err = EmbedGemma2Audio::load_with(rt, &st, "", cfg.clone(), GemmOperands::Bf16)
                .err()
                .expect("bf16 needs TensorOps");
            assert!(err.contains("TensorOps"), "{err}");
            return;
        }
        let bf = EmbedGemma2Audio::load_with(rt, &st, "", cfg.clone(), GemmOperands::Bf16).unwrap();
        assert_eq!(bf.operands(), GemmOperands::Bf16);
        let b = bf.encode_audio(&batch, false).unwrap();

        // Weights: every projection two bytes an element instead of four.
        let saved = exact.weight_bytes() - bf.weight_bytes();
        assert_eq!(
            saved,
            2 * projection_elements(&cfg),
            "bytes saved by holding the projections bf16"
        );

        // Not the exact forward: the soft tokens move by more than the exact
        // path is allowed to be off the f64 forward, and bound by the bf16 bound.
        let moved = max_abs(&b.soft_tokens[0], &to_f64(&e.soft_tokens[0]));
        let off_exact_bound = max_abs(&e.soft_tokens[0], &want.soft);
        let off_bf16 = max_abs(&b.soft_tokens[0], &want.soft);
        eprintln!(
            "bf16 vs exact soft max abs {moved:.3e}; exact vs f64 {off_exact_bound:.3e}; bf16 vs f64 {off_bf16:.3e}"
        );
        assert!(off_exact_bound <= SOFT_ABS);
        assert!(
            moved > 10.0 * SOFT_ABS,
            "bf16 soft tokens differ from the exact ones by only {moved:.3e}"
        );
        assert!(off_bf16 <= BF16.soft_abs);
        assert_ne!(bits(&b.soft_tokens[0]), bits(&e.soft_tokens[0]));

        // Relaxed f32 GEMMs: refused by the exact forward, irrelevant to bf16.
        rt.set_relaxed_precision(true);
        let refused = exact.encode_audio(&batch, false);
        let accepted = bf.encode_audio(&batch, false);
        rt.set_relaxed_precision(false);
        assert!(refused.expect_err("exact accepted relaxed").contains("exact-f32"));
        let a = accepted.unwrap();
        assert_eq!(
            bits(&a.soft_tokens[0]),
            bits(&b.soft_tokens[0]),
            "the relaxed switch changed a bf16 forward"
        );

        // A projection stored as f32: refused at load by name, not rounded.
        let name = "audio_tower.layers.1.feed_forward2.ffw_layer_1.linear.weight";
        let st32 = open(
            "f32 projection",
            safetensors_bytes_with_f32(&w, &[("vision_tower.unused.weight", &[3])], &[name]),
        );
        let err = EmbedGemma2Audio::load_with(rt, &st32, "", cfg.clone(), GemmOperands::Bf16)
            .err()
            .expect("an f32 projection accepted under bf16");
        assert!(err.contains(name), "{err}");
        // The exact load widens whatever the dtype.
        assert!(EmbedGemma2Audio::load(rt, &st32, "", cfg.clone()).is_ok());
    });
}

/// The clamps, the gradient clip and the softcap are not decoration: with each
/// relaxed in the reference its output is far from the real one.
#[test]
fn the_bounds_bite() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    let w = random_weights(&cfg, 2026);
    let c = clip(&cfg, 41, 1, |_| true);
    let (feats, mask) = (to_f64(&c.input_features), &c.mask);
    let base = audio_forward(&cfg, &reference_weights(&w), &feats, mask);
    let scale = base.tower.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let far = |other: &AudioRef| -> f64 {
        base.tower
            .iter()
            .zip(&other.tower)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
            / scale
    };

    let mut no_bounds = reference_weights(&w);
    for (k, v) in no_bounds.iter_mut() {
        if k.ends_with("_min") {
            v[0] = -1e6;
        } else if k.ends_with("_max") {
            v[0] = 1e6;
        }
    }
    let d_bounds = far(&audio_forward(&cfg, &no_bounds, &feats, mask));
    let mut loose = cfg.clone();
    loose.gradient_clip = 1e6;
    let d_clip = far(&audio_forward(&loose, &reference_weights(&w), &feats, mask));
    let mut uncapped = cfg.clone();
    uncapped.logit_cap = 1e6;
    let d_cap = far(&audio_forward(&uncapped, &reference_weights(&w), &feats, mask));
    eprintln!("relative change of the tower output without: bounds {d_bounds:.2e}, gradient clip {d_clip:.2e}, softcap {d_cap:.2e}");
    for (what, d) in [("clip bounds", d_bounds), ("gradient clip", d_clip), ("softcap", d_cap)] {
        assert!(
            d > 100.0 * LAYER_REL,
            "{what} change the output by only {d:.2e}: they do not bite"
        );
    }
}

/// More frames than one forward holds: the clips split across forwards, which
/// queue back to back and are waited for once, and each clip is bit for bit
/// what it is alone.
#[test]
fn a_batch_past_the_frame_budget_splits_into_forwards() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    let w = random_weights(&cfg, 11);
    let st = open("split", safetensors_bytes(&w, &[]));
    let half = MAX_FRAMES_PER_FORWARD / 2 + 7;
    let batch = vec![
        clip(&cfg, half, 21, |f| f % 11 != 0),
        clip(&cfg, half, 22, |_| true),
        clip(&cfg, 90, 23, |f| f < 70),
    ];
    with_gpu(|rt| {
        let model = EmbedGemma2Audio::load(rt, &st, "", cfg.clone()).unwrap();
        let all = model.encode_audio(&batch, false).unwrap();
        assert_eq!(all.forwards, 2, "{} frames cannot share a forward", 2 * half + 90);
        for (i, c) in batch.iter().enumerate() {
            let alone = model.encode_audio(std::slice::from_ref(c), false).unwrap();
            assert_bit_equal(&format!("split clip {i}"), &alone, 0, &all, i);
            assert_eq!(
                all.soft_tokens[i].len(),
                all.out_masks[i].iter().filter(|&&m| m).count() * cfg.embed_dim as usize
            );
        }
        rt.set_poison_unzeroed(true);
        let poisoned = model.encode_audio(&batch, false);
        rt.set_poison_unzeroed(false);
        let poisoned = poisoned.unwrap();
        for i in 0..batch.len() {
            assert_bit_equal(&format!("split poisoned {i}"), &poisoned, i, &all, i);
        }
    });
}

/// 300 clips (past the 256 a forward's clip table holds) in one call equal the
/// same clips in two calls of 150, bit for bit, and a few of them alone: the
/// call is two forwards behind one wait, cut by the table and not by frames.
#[test]
fn a_call_past_the_clip_table_matches_smaller_calls() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    let w = random_weights(&cfg, 17);
    let st = open("many_clips", safetensors_bytes(&w, &[]));
    const N: usize = 300;
    const _: () = assert!(N > MAX_CLIPS && N <= MAX_CALL_CLIPS && N * 40 < MAX_FRAMES_PER_FORWARD);
    // Ragged lengths and masks, a prefix mask for some, a gap for others.
    let batch: Vec<AudioInput> = (0..N)
        .map(|k| {
            let frames = 6 + k % 35;
            clip(&cfg, frames, 200 + k as u64, |f| {
                if k % 3 == 0 {
                    f % 7 != 3
                } else {
                    f + k % 4 < frames
                }
            })
        })
        .collect();
    with_gpu(|rt| {
        let model = EmbedGemma2Audio::load(rt, &st, "", cfg.clone()).unwrap();
        let first = model.encode_audio(&batch[..N / 2], false).unwrap();
        let second = model.encode_audio(&batch[N / 2..], false).unwrap();
        assert_eq!(
            (first.forwards, second.forwards),
            (1, 1),
            "test bug: 150 clips fit a forward"
        );
        rt.set_poison_unzeroed(true);
        let all = model.encode_audio(&batch, false);
        rt.set_poison_unzeroed(false);
        let all = all.unwrap();
        assert_eq!(all.forwards, 2, "{N} clips are two forwards of at most {MAX_CLIPS}");
        for i in 0..N {
            let (half, j) = if i < N / 2 { (&first, i) } else { (&second, i - N / 2) };
            assert_bit_equal(&format!("clip {i}: one call of {N} vs two"), half, j, &all, i);
        }
        for i in [0, 1, 255, 256, 299] {
            let alone = model.encode_audio(std::slice::from_ref(&batch[i]), false).unwrap();
            assert_bit_equal(&format!("clip {i} alone"), &alone, 0, &all, i);
        }
        assert_eq!(
            model.check_clips(&batch).unwrap(),
            all.out_masks
                .iter()
                .map(|m| m.iter().filter(|&&k| k).count())
                .collect::<Vec<_>>()
        );
    });
}

#[test]
fn encode_audio_refuses_what_it_cannot_run() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    let w = random_weights(&cfg, 3);
    let st = open("refuse", safetensors_bytes(&w, &[]));
    let good = clip(&cfg, 12, 1, |_| true);
    with_gpu(|rt| {
        let model = EmbedGemma2Audio::load(rt, &st, "", cfg.clone()).unwrap();
        let err = |batch: &[AudioInput]| model.encode_audio(batch, false).expect_err("accepted");
        assert!(err(&[]).contains("empty batch"));
        let mut bad = good.clone();
        bad.mask.clear();
        bad.input_features.clear();
        assert!(err(&[bad]).contains("no frames"));
        let mut bad = good.clone();
        bad.input_features.pop();
        assert!(err(&[good.clone(), bad]).contains("clip 1"));
        let mut bad = good.clone();
        bad.input_features[5] = f32::NAN;
        assert!(err(&[bad]).contains("not finite"));
        let mut bad = good.clone();
        bad.input_features[0] = f32::INFINITY;
        assert!(err(&[bad]).contains("not finite"));
        let too_long = clip(&cfg, MAX_FRAMES_PER_FORWARD + 1, 2, |_| true);
        assert!(err(&[too_long]).contains("split it"));
        // The per-call bounds, by name: clips, and frames. (Frames by
        // reference: 129 clips of a forward's worth are 129 x 8 MiB owned.)
        let many = vec![good.clone(); MAX_CALL_CLIPS + 1];
        assert!(err(&many).contains("MAX_CALL_CLIPS"));
        let long = clip(&cfg, MAX_FRAMES_PER_FORWARD, 3, |_| true);
        let full = vec![&long; MAX_CALL_FRAMES / MAX_FRAMES_PER_FORWARD];
        let over = vec![&long; MAX_CALL_FRAMES / MAX_FRAMES_PER_FORWARD + 1];
        model.check_clips(&full).expect("a call at the frame bound");
        for call in [
            model.check_clips(&over).map(|_| ()),
            model.queue_audio(&over, false).map(|_| ()),
        ] {
            let e = call.expect_err("past the frame bound");
            assert!(e.contains("MAX_CALL_FRAMES") && e.contains("split the call"), "{e}");
        }
        // A different mel width than the first conv's channels.
        let mut bad = good.clone();
        bad.input_features.extend([0.0; 7]);
        assert!(err(&[bad]).contains("mel bins"));
        // The model is still usable after refusals.
        assert!(model.encode_audio(std::slice::from_ref(&good), false).is_ok());
        // Relaxed f32 GEMMs would not be exact: refused by name.
        rt.set_relaxed_precision(true);
        let relaxed = model.encode_audio(std::slice::from_ref(&good), false);
        rt.set_relaxed_precision(false);
        if rt.has_tensorops() {
            assert!(relaxed.expect_err("relaxed accepted").contains("exact-f32"));
        }
    });
}

#[test]
fn load_refuses_a_checkpoint_that_does_not_match() {
    let cfg = AudioConfig::from_config_json(TINY).unwrap();
    let w = random_weights(&cfg, 3);
    with_gpu(|rt| {
        let load = |tag: &str, weights: &[Weight], extra: &[(&str, &[usize])]| {
            let st = open(tag, safetensors_bytes(weights, extra));
            EmbedGemma2Audio::load(rt, &st, "", cfg.clone()).err()
        };
        assert!(load("ok", &w, &[("vision_tower.x", &[2]), ("language_model.y", &[2])]).is_none());
        // A tensor the forward does not read, under either prefix.
        let e = load("extra tower", &w, &[("audio_tower.layers.0.self_attn.bias", &[4])]).expect("accepted");
        assert!(e.contains("audio_tower.layers.0.self_attn.bias"), "{e}");
        let e = load(
            "extra embed",
            &w,
            &[("embed_audio.embedding_pre_projection_norm.weight", &[4])],
        )
        .expect("accepted");
        assert!(e.contains("embed_audio."), "{e}");
        // A missing tensor, and a wrong shape.
        let missing: Vec<Weight> = w
            .iter()
            .filter(|t| t.name != "audio_tower.layers.1.lconv1d.conv_norm.weight")
            .cloned()
            .collect();
        let e = load("missing", &missing, &[]).expect("accepted");
        assert!(e.contains("lconv1d.conv_norm"), "{e}");
        let mut reshaped: Vec<Weight> = w.to_vec();
        let t = reshaped
            .iter_mut()
            .find(|t| t.name == "audio_tower.output_proj.bias")
            .unwrap();
        t.shape = vec![t.data.len() / 2, 2];
        let e = load("reshaped", &reshaped, &[]).expect("accepted");
        assert!(e.contains("output_proj.bias"), "{e}");
        // A prefix other than the tensors' is "missing".
        let st = open("prefix", safetensors_bytes(&w, &[]));
        assert!(EmbedGemma2Audio::load(rt, &st, "model.", cfg.clone()).is_err());
    });
}
