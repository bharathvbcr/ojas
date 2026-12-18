//! Success and every refusal kind of the ops added with the real model:
//! NEW, TRAIN_OPEN, TRAIN_STEP, SAVE, RESUME, TOKENIZER, TOKENIZE, SAMPLE.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ojas_core::{BackendId, OjasError};

use crate::load;
use crate::session;
use crate::tests::{
    call, fresh, load_exact, load_path, model_bytes, nano_spec, never, open_payload, sample,
    sample_payload, sampled_payload, step, step_out, tokens_payload, train_fields, train_open,
    write_bin, write_tensor, NANO_SEED, SEQ,
};
use crate::train;
use crate::wire::{tag, Writer};

fn spec_fields(w: Writer) -> Writer {
    let s = nano_spec();
    w.u32(tag::VOCAB, s.vocab as u32)
        .u32(tag::N_EMBD, s.n_embd as u32)
        .u32(tag::N_LAYER, s.n_layer as u32)
        .u32(tag::N_HEAD, s.n_head as u32)
        .u32(tag::N_KV_HEAD, s.n_kv_head as u32)
        .u32(tag::HEAD_DIM, s.head_dim as u32)
        .u32(tag::HIDDEN, s.hidden as u32)
        .u32(tag::MAX_SEQ, s.max_seq as u32)
        .f64(tag::ROPE_BASE, s.rope_base)
        .f64(tag::RMS_EPS, s.rms_eps)
}

fn new_model(seed: u64) -> Result<session::Session, String> {
    load::new_request(
        &spec_fields(Writer::default()).u64(tag::SEED, seed).finish(),
        never(),
    )
}

fn save(id: u64, dir: &str) -> Result<(), String> {
    let mut p = id.to_le_bytes().to_vec();
    p.extend_from_slice(dir.as_bytes());
    train::save_request(&p, never())
}

fn resume_fields(dir: &str, bin: &str) -> Writer {
    train_fields(Writer::default().str(tag::PATH, dir), bin).u32(tag::NUMERICS, 1)
}

fn resume(dir: &str, bin: &str) -> Result<session::Session, String> {
    train::resume_request(&resume_fields(dir, bin).finish(), never())
}

/// NEW is `init_params` of the spec and seed: it samples exactly as LOAD of
/// the fixture made from the same seed, and a different seed differs.
#[test]
fn new_is_a_fresh_init_of_the_spec_and_seed() {
    let (_g, _dir) = fresh();
    let fresh_model = new_model(NANO_SEED).unwrap();
    assert_eq!(
        fresh_model.tensors,
        ojas_model::param_count(&nano_spec()).unwrap() as u32
    );
    assert_eq!(fresh_model.path, None);
    let loaded = load_path("model.safetensors").unwrap();
    let other = new_model(NANO_SEED + 1).unwrap();
    let prompt = [3u32, 1, 4, 1, 5];
    let a = sample(fresh_model.id, &prompt, 0.9, 8, 42).unwrap();
    assert_eq!(a, sample(loaded.id, &prompt, 0.9, 8, 42).unwrap());
    assert_eq!(a.len(), 8);
    let drawn = |id| sample(id, &prompt, 1.0, 16, 42).unwrap();
    assert_eq!(drawn(fresh_model.id), drawn(loaded.id));
    assert_ne!(
        drawn(fresh_model.id),
        drawn(other.id),
        "a different init seed drew the same tokens"
    );
}

#[test]
fn new_refuses_a_bad_spec_and_an_unknown_or_missing_field() {
    let (_g, _dir) = fresh();
    let cases: [(Vec<u8>, &str); 5] = [
        (spec_fields(Writer::default()).finish(), "seed is required"),
        (
            Writer::default().u64(tag::SEED, 1).finish(),
            "vocab is required",
        ),
        (
            spec_fields(Writer::default())
                .u64(tag::SEED, 1)
                .u32(tag::TOP_K, 1)
                .finish(),
            "unknown option field 51",
        ),
        (
            spec_fields(Writer::default())
                .u64(tag::SEED, 1)
                .u32(tag::HEAD_DIM, 7)
                .finish(),
            "repeats",
        ),
        (
            spec_fields(Writer::default().u32(tag::MAX_SEQ, 0))
                .u64(tag::SEED, 1)
                .finish(),
            "repeats",
        ),
    ];
    for (payload, want) in cases {
        let err = load::new_request(&payload, never()).unwrap_err();
        assert!(err.contains(want), "{want}: {err}");
    }
    // An odd head_dim cannot be half-split for RoPE.
    let mut w = Writer::default();
    let s = nano_spec();
    for (t, v) in [
        (tag::VOCAB, s.vocab as u32),
        (tag::N_EMBD, 14),
        (tag::N_LAYER, 2),
        (tag::N_HEAD, 2),
        (tag::N_KV_HEAD, 2),
        (tag::HEAD_DIM, 7),
        (tag::HIDDEN, 64),
        (tag::MAX_SEQ, 32),
    ] {
        w = w.u32(t, v);
    }
    let bad = w
        .f64(tag::ROPE_BASE, 1e4)
        .f64(tag::RMS_EPS, 1e-6)
        .u64(tag::SEED, 1)
        .finish();
    let err = load::new_request(&bad, never()).unwrap_err();
    assert!(err.contains("head_dim"), "{err}");
    let tiny = spec_fields(Writer::default())
        .u64(tag::SEED, 1)
        .u64(tag::BUDGET, 1024)
        .finish();
    let err = load::new_request(&tiny, never()).unwrap_err();
    assert!(err.starts_with("ojas:E_CAPACITY:"), "{err}");
    assert_eq!(session::session_count(), 0);
}

#[test]
fn train_open_refuses_each_bad_setup_and_commits_nothing() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    std::fs::write(dir.join("odd.bin"), [1u8, 2, 3]).unwrap();
    // A name inside the root that points outside it.
    let outside = std::env::temp_dir().join(format!("ojas-capi-bin-out-{}", std::process::id()));
    write_bin(
        &std::env::temp_dir(),
        outside.file_name().unwrap().to_str().unwrap(),
    );
    std::os::unix::fs::symlink(&outside, dir.join("link.bin")).unwrap();
    let id = load_path("model.safetensors").unwrap().id;
    let with = |w: Writer| open_payload(id, w);
    let base = || train_fields(Writer::default(), "tokens.bin");
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (
            with(train_fields(Writer::default(), "missing.bin")),
            "missing file",
        ),
        (with(train_fields(Writer::default(), "../tokens.bin")), ".."),
        (with(train_fields(Writer::default(), "link.bin")), "escapes"),
        (
            with(train_fields(Writer::default(), "odd.bin")),
            "truncated token bin",
        ),
        (with(base().u32(tag::BATCH, 0)), "repeats"),
        (
            with(
                Writer::default()
                    .str(tag::TOKEN_BIN, "tokens.bin")
                    .u32(tag::BIN_FORMAT, 0),
            ),
            "is required",
        ),
        (
            with(base().f64(tag::DECAY_FRAC, 0.2)),
            "cosine schedule refuses",
        ),
        (with(base().u32(tag::NUMERICS, 1)), "unknown option field 5"),
        (open_payload(id + 1000, base()), "unknown model"),
    ];
    for (payload, want) in cases {
        let err = train::open_request(&payload, never()).unwrap_err();
        assert!(err.contains(want), "{want}: {err}");
    }
    // Field values the trainer refuses.
    for (t, v, want) in [
        (tag::SEQ, 64u32, "max_seq"),
        (tag::ACCUM, 0, "non-zero"),
        (tag::SCHEDULE, 9, "unknown schedule"),
        (tag::ON_NONFINITE, 4, "unknown on_nonfinite"),
        (tag::BIN_FORMAT, 7, "unknown bin_format"),
        (tag::AUTOCAST, 2, "unknown autocast"),
    ] {
        let mut w = Writer::default();
        let fields = [
            (tag::BATCH, 2u32),
            (tag::SEQ, SEQ),
            (tag::ACCUM, 2),
            (tag::SCHEDULE, train::SCHEDULE_COSINE),
            (tag::ON_NONFINITE, 0),
            (tag::BIN_FORMAT, 0),
            (tag::AUTOCAST, 0),
        ];
        for (ft, fv) in fields {
            w = w.u32(ft, if ft == t { v } else { fv });
        }
        let w = w
            .str(tag::TOKEN_BIN, "tokens.bin")
            .u64(tag::DATA_SEED, 1)
            .u64(tag::WARMUP, 2)
            .u64(tag::TOTAL, 40)
            .f64(tag::MATRIX_LR, 0.025)
            .f64(tag::ADAM_LR, 6e-4)
            .f32(tag::GRAD_CLIP, 1.0);
        let err = train::open_request(&open_payload(id, w), never()).unwrap_err();
        assert!(err.contains(want), "{want}: {err}");
    }
    // Nothing was committed: the model still samples and has no trainer.
    let err = step(id).unwrap_err();
    assert!(err.contains("no trainer"), "{err}");
    train_open(id, "tokens.bin").unwrap();
    let err = train_open(id, "tokens.bin").unwrap_err();
    assert!(err.contains("already has a trainer"), "{err}");
    // Grouped-query attention trains through the same causal SDPA.
    let s = nano_spec();
    let mut w = Writer::default();
    for (t, v) in [
        (tag::VOCAB, s.vocab as u32),
        (tag::N_EMBD, s.n_embd as u32),
        (tag::N_LAYER, s.n_layer as u32),
        (tag::N_HEAD, 2),
        (tag::N_KV_HEAD, 1),
        (tag::HEAD_DIM, s.head_dim as u32),
        (tag::HIDDEN, s.hidden as u32),
        (tag::MAX_SEQ, s.max_seq as u32),
    ] {
        w = w.u32(t, v);
    }
    let gqa = load::new_request(
        &w.f64(tag::ROPE_BASE, s.rope_base)
            .f64(tag::RMS_EPS, s.rms_eps)
            .u64(tag::SEED, 1)
            .finish(),
        never(),
    )
    .unwrap();
    sample(gqa.id, &[1, 2], 0.0, 2, 0).unwrap();
    train_open(gqa.id, "tokens.bin").unwrap();
}

#[test]
fn train_open_refuses_a_trainer_the_budget_cannot_hold() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let payload = Writer::default()
        .str(tag::PATH, "model.safetensors")
        // Twice the weights: room to sample, not for a second copy plus moments.
        .u64(tag::BUDGET, 2 * model_bytes(None).len() as u64)
        .finish();
    let s = load::load_request(&payload, never()).unwrap();
    sample(s.id, &[1, 2], 0.0, 1, 0).unwrap();
    let err = train_open(s.id, "tokens.bin").unwrap_err();
    assert!(err.starts_with("ojas:E_CAPACITY:"), "{err}");
    // The resident weights were kept.
    sample(s.id, &[1, 2], 0.0, 1, 0).unwrap();
    let err = step(s.id).unwrap_err();
    assert!(err.contains("no trainer"), "{err}");
}

/// A fault in the optimizer leaves the trainer partly updated: that step and
/// every later Step, Save and Sample is `E_POISONED` until a Resume.
#[test]
fn an_optimizer_fault_poisons_the_trainer() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_path("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();
    step(s.id).unwrap();
    save(s.id, "good").unwrap();
    s.inject("adamw_step", || OjasError::Backend {
        id: BackendId::Cpu,
        detail: "injected optimizer fault".into(),
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_POISONED:"), "{err}");
    assert!(err.contains("injected optimizer fault"), "{err}");
    for err in [
        step(s.id).unwrap_err(),
        save(s.id, "bad").unwrap_err(),
        sample(s.id, &[1], 0.0, 1, 0).unwrap_err(),
    ] {
        assert!(err.starts_with("ojas:E_POISONED:"), "{err}");
    }
    assert!(!dir.join("bad").exists());
    let resumed = resume("good", "tokens.bin").unwrap();
    assert_eq!(step(resumed.id).unwrap().step, 2);
}

/// A device lost in the forward phase is `E_DEVICE_LOST` and commits
/// nothing; one in the optimizer poisons the trainer.
#[test]
fn a_lost_device_is_its_own_kind() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_path("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();
    s.inject("linear_forward", || OjasError::DeviceLost {
        backend: BackendId::Wgpu,
        detail: "device lost (Destroyed): injected".into(),
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_DEVICE_LOST:"), "{err}");
    assert_eq!(step(s.id).unwrap().step, 1);
    s.inject("muon_ns5_step", || OjasError::DeviceLost {
        backend: BackendId::Metal,
        detail: "injected".into(),
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_DEVICE_LOST:"), "{err}");
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_POISONED:"), "{err}");
    let fresh_session = load_path("model.safetensors").unwrap();
    fresh_session.inject("embedding_forward", || OjasError::DeviceLost {
        backend: BackendId::Wgpu,
        detail: "injected".into(),
    });
    let err = sample(fresh_session.id, &[1], 0.0, 1, 0).unwrap_err();
    assert!(err.starts_with("ojas:E_DEVICE_LOST:"), "{err}");
    sample(fresh_session.id, &[1], 0.0, 1, 0).unwrap();
}

/// While another call holds a model, every op on it is `E_BUSY`; a model a
/// panicking call left behind is `E_POISONED`. Other models are untouched.
#[test]
fn a_held_model_is_busy_and_a_panicked_one_is_poisoned() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_path("model.safetensors").unwrap();
    let other = load_path("model.safetensors").unwrap();
    let (release, holder) = s.hold();
    let id = s.id;
    let mut tok = id.to_le_bytes().to_vec();
    tok.extend_from_slice(&crate::tokenize::TOKENIZE_ENCODE.to_le_bytes());
    let attempts: Vec<(&str, Result<Vec<u8>, String>)> = vec![
        (
            "train_open",
            train_open(id, "tokens.bin").map(|_| Vec::new()),
        ),
        ("step", call(crate::OP_TRAIN_STEP, &sampled_payload(id))),
        (
            "sample",
            call(crate::OP_SAMPLE, &sample_payload(id, &[1], 0.0, 1, 0)),
        ),
        ("save", save(id, "ckpt").map(|_| Vec::new())),
        ("tokenize", call(crate::OP_TOKENIZE, &tok)),
    ];
    for (name, got) in attempts {
        let err = got.unwrap_err();
        assert!(err.starts_with("ojas:E_BUSY:"), "{name}: {err}");
    }
    sample(other.id, &[1], 0.0, 1, 0).unwrap();
    release.send(()).unwrap();
    holder.join().unwrap();
    sample(id, &[1], 0.0, 1, 0).unwrap();
    s.poison_state();
    let err = sample(id, &[1], 0.0, 1, 0).unwrap_err();
    assert!(err.starts_with("ojas:E_POISONED:"), "{err}");
    session::try_free(id).unwrap();
}

/// G9 through the C ABI: 4 steps straight equal 2 steps, Save, a new
/// session from Resume, then 2 more, bit for bit, and both models then
/// sample the same tokens.
#[test]
fn save_and_resume_continue_the_run_bit_for_bit() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let straight = load_exact("model.safetensors").unwrap();
    train_open(straight.id, "tokens.bin").unwrap();
    let want: Vec<_> = (0..4).map(|_| step(straight.id).unwrap()).collect();

    let first = load_exact("model.safetensors").unwrap();
    train_open(first.id, "tokens.bin").unwrap();
    let mut got: Vec<_> = (0..2).map(|_| step(first.id).unwrap()).collect();
    std::fs::create_dir_all(dir.join("runs")).unwrap();
    save(first.id, "runs/ckpt").unwrap();
    session::try_free(first.id).unwrap();
    let resumed = resume("runs/ckpt", "tokens.bin").unwrap();
    assert_eq!(resumed.tensors, straight.tensors);
    assert_eq!(
        resumed.path.as_deref(),
        Some(dir.canonicalize().unwrap().join("runs/ckpt").as_path())
    );
    got.extend((0..2).map(|_| step(resumed.id).unwrap()));
    for (a, b) in want.iter().zip(&got) {
        assert_eq!(a.loss.to_bits(), b.loss.to_bits(), "{a:?} {b:?}");
        assert_eq!(a.grad_norm.to_bits(), b.grad_norm.to_bits(), "{a:?} {b:?}");
        assert_eq!(a.step, b.step);
        assert_eq!(a.matrix_lr.to_bits(), b.matrix_lr.to_bits());
    }
    let prompt = [9u32, 8, 7];
    assert_eq!(
        sample(straight.id, &prompt, 0.7, 6, 5).unwrap(),
        sample(resumed.id, &prompt, 0.7, 6, 5).unwrap()
    );
    // Saving again replaces the directory whole.
    save(resumed.id, "runs/ckpt").unwrap();
    let again = resume("runs/ckpt", "tokens.bin").unwrap();
    assert_eq!(step(again.id).unwrap().step, 5);
}

#[test]
fn save_and_resume_refuse_and_add_nothing() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let untrained = load_path("model.safetensors").unwrap();
    let err = save(untrained.id, "ckpt").unwrap_err();
    assert!(err.contains("no trainer"), "{err}");
    let s = load_exact("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();
    step(s.id).unwrap();
    for (raw, want) in [
        ("../ckpt", ".."),
        ("/tmp/ckpt", "relative"),
        ("model.safetensors", "not a directory"),
        ("missing/ckpt", "missing parent"),
        ("", "empty"),
    ] {
        let err = save(s.id, raw).unwrap_err();
        assert!(err.contains(want), "{raw}: {err}");
    }
    let outside = std::env::temp_dir().join(format!("ojas-capi-ckpt-out-{}", std::process::id()));
    std::fs::create_dir_all(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, dir.join("escape")).unwrap();
    let err = save(s.id, "escape/ckpt").unwrap_err();
    assert!(err.contains("escapes"), "{err}");
    save(s.id, "ckpt").unwrap();
    let before = session::session_count();

    let refusals: Vec<(Vec<u8>, &str)> = vec![
        (
            resume_fields("nowhere", "tokens.bin").finish(),
            "missing directory",
        ),
        (resume_fields("escape", "tokens.bin").finish(), "escapes"),
        (
            resume_fields("ckpt", "tokens.bin")
                .u64(tag::BUDGET, 2048)
                .finish(),
            "ojas:E_CAPACITY:",
        ),
        (
            train_fields(Writer::default().str(tag::PATH, "ckpt"), "tokens.bin")
                .raw(tag::TOKENIZER_HASH, &[7u8; 32])
                .finish(),
            "tokenizer hash",
        ),
        (
            {
                // The same fields with another data seed.
                let mut w = Writer::default().str(tag::PATH, "ckpt");
                for (t, v) in [
                    (tag::BATCH, 2u32),
                    (tag::SEQ, SEQ),
                    (tag::ACCUM, 2),
                    (tag::SCHEDULE, train::SCHEDULE_COSINE),
                    (tag::ON_NONFINITE, 0),
                    (tag::BIN_FORMAT, 0),
                ] {
                    w = w.u32(t, v);
                }
                w.str(tag::TOKEN_BIN, "tokens.bin")
                    .u64(tag::DATA_SEED, 8)
                    .u64(tag::WARMUP, 2)
                    .u64(tag::TOTAL, 40)
                    .f64(tag::MATRIX_LR, ojas_model::NANOLAB_MATRIX_LR)
                    .f64(tag::ADAM_LR, ojas_model::NANOLAB_ADAM_LR)
                    .f32(tag::GRAD_CLIP, ojas_model::NANOLAB_GRAD_CLIP)
                    .finish()
            },
            "differs",
        ),
    ];
    for (payload, want) in refusals {
        let err = train::resume_request(&payload, never()).unwrap_err();
        assert!(err.contains(want), "{want}: {err}");
    }
    // A truncated optimizer file is refused with nothing applied.
    let optim = dir.join("ckpt").join(ojas_model::OPTIM_FILE);
    let bytes = std::fs::read(&optim).unwrap();
    std::fs::write(&optim, &bytes[..bytes.len() - 4]).unwrap();
    let err = resume("ckpt", "tokens.bin").unwrap_err();
    assert!(err.contains("optim"), "{err}");
    assert_eq!(session::session_count(), before);
    let _ = std::fs::remove_dir_all(&outside);
}

/// A vocabulary of the 256 byte pieces, merges `h e` and `l l`, and
/// `<|endoftext|>` (258).
fn write_tokenizer(dir: &Path) {
    let map = ojas_data::bytes_to_unicode();
    let mut vocab = String::from("{");
    for (i, ch) in map.iter().enumerate() {
        let piece = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c => c.to_string(),
        };
        vocab.push_str(&format!("\"{piece}\":{i},"));
    }
    vocab.push_str("\"he\":256,\"ll\":257,\"<|endoftext|>\":258}");
    std::fs::write(dir.join("vocab.json"), vocab).unwrap();
    std::fs::write(dir.join("merges.txt"), "#version: 0.2\nh e\nl l\n").unwrap();
}

fn tokenizer_payload(id: u64, vocab: &str, merges: &str) -> Vec<u8> {
    open_payload(
        id,
        Writer::default()
            .str(tag::VOCAB_JSON, vocab)
            .str(tag::MERGES_TXT, merges),
    )
}

fn tokenize(id: u64, mode: u32, body: &[u8]) -> Result<Vec<u8>, String> {
    let mut p = id.to_le_bytes().to_vec();
    p.extend_from_slice(&mode.to_le_bytes());
    p.extend_from_slice(body);
    call(crate::OP_TOKENIZE, &p)
}

#[test]
fn a_tokenizer_round_trips_text_and_refuses_what_it_cannot_read() {
    let (_g, dir) = fresh();
    write_tokenizer(&dir);
    let id = load_path("model.safetensors").unwrap().id;
    let err = tokenize(id, crate::tokenize::TOKENIZE_ENCODE, b"hello").unwrap_err();
    assert!(err.contains("no tokenizer"), "{err}");
    let outside = std::env::temp_dir().join(format!("ojas-capi-vocab-out-{}", std::process::id()));
    std::fs::copy(dir.join("vocab.json"), &outside).unwrap();
    std::os::unix::fs::symlink(&outside, dir.join("link.json")).unwrap();
    for (vocab, merges, want) in [
        ("missing.json", "merges.txt", "missing file"),
        ("link.json", "merges.txt", "escapes"),
        ("../vocab.json", "merges.txt", ".."),
        ("model.safetensors", "merges.txt", "tokenizer:"),
    ] {
        let err = call(crate::OP_TOKENIZER, &tokenizer_payload(id, vocab, merges)).unwrap_err();
        assert!(err.contains(want), "{vocab}: {err}");
    }
    call(
        crate::OP_TOKENIZER,
        &tokenizer_payload(id, "vocab.json", "merges.txt"),
    )
    .unwrap();
    let ids = tokenize(
        id,
        crate::tokenize::TOKENIZE_ENCODE,
        "hello héllo".as_bytes(),
    )
    .unwrap();
    let ids: Vec<u32> = crate::tests::ids_of(&ids);
    assert_eq!(&ids[..3], &[256, 257, u32::from(b'o')], "{ids:?}");
    let body: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    let text = tokenize(id, crate::tokenize::TOKENIZE_DECODE, &body).unwrap();
    assert_eq!(text, "hello héllo".as_bytes());
    for (mode, body, want) in [
        (
            crate::tokenize::TOKENIZE_DECODE,
            &[1u8, 2, 3][..],
            "whole number",
        ),
        (
            crate::tokenize::TOKENIZE_DECODE,
            &999u32.to_le_bytes()[..],
            "outside the vocabulary",
        ),
        (
            crate::tokenize::TOKENIZE_ENCODE,
            &[0xffu8, 0xfe][..],
            "utf-8",
        ),
        (
            crate::tokenize::TOKENIZE_DECODE,
            &0xC3u32.to_le_bytes()[..],
            "utf-8",
        ),
        (
            crate::tokenize::TOKENIZE_DECODE_LOSSY,
            &[1u8, 2, 3][..],
            "whole number",
        ),
        (
            crate::tokenize::TOKENIZE_DECODE_LOSSY,
            &999u32.to_le_bytes()[..],
            "outside the vocabulary",
        ),
        (
            crate::tokenize::TOKENIZE_PIECE_ID,
            &b"hello"[..],
            "no vocabulary piece",
        ),
        (crate::tokenize::TOKENIZE_PIECE_ID, &[0xffu8][..], "utf-8"),
        (9, &[][..], "unknown mode"),
    ] {
        let err = tokenize(id, mode, body).unwrap_err();
        assert!(err.contains(want), "{want}: {err}");
    }
    // A generation cut off inside "é" (0xC3 0xA9) decodes lossily.
    let cut: Vec<u8> = [256u32, 257, u32::from(b'o'), 0xC3]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let text = tokenize(id, crate::tokenize::TOKENIZE_DECODE_LOSSY, &cut).unwrap();
    assert_eq!(text, "hello\u{FFFD}".as_bytes());
    let text = tokenize(id, crate::tokenize::TOKENIZE_DECODE_LOSSY, &body).unwrap();
    assert_eq!(text, "hello héllo".as_bytes());
    let eot = tokenize(id, crate::tokenize::TOKENIZE_PIECE_ID, b"<|endoftext|>").unwrap();
    assert_eq!(eot, 258u32.to_le_bytes());
    let special = tokenize(id, crate::tokenize::TOKENIZE_ENCODE, b"<|endoftext|>").unwrap();
    let special = crate::tests::ids_of(&special);
    assert!(special.len() > 1 && !special.contains(&258), "{special:?}");
}

#[test]
fn tokenizer_json_loads_qwen35_pipeline_and_supports_special_tokens() {
    let (_g, dir) = fresh();
    let map = ojas_data::bytes_to_unicode();
    let mut vocab = String::from("{");
    for (b, ch) in map.iter().enumerate() {
        if b > 0 {
            vocab.push(',');
        }
        match ch {
            '"' => vocab.push_str(r#""\"""#),
            '\\' => vocab.push_str(r#""\\""#),
            _ => vocab.push_str(&format!("\"{ch}\"")),
        }
        vocab.push_str(&format!(":{b}"));
    }
    let e_acute: String = "é".as_bytes().iter().map(|&b| map[b as usize]).collect();
    vocab.push_str(&format!(r#","he":256,"ll":257,"{e_acute}":258}}"#));
    let qwen_regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        .replace('\\', "\\\\");
    let tok_json = format!(
        r#"{{
            "version": "1.0",
            "normalizer": {{"type": "NFC"}},
            "pre_tokenizer": {{
                "type": "Sequence",
                "pretokenizers": [
                    {{"type": "Split", "pattern": {{"Regex": "{qwen_regex}"}}, "behavior": "Isolated", "invert": false}},
                    {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}}
                ]
            }},
            "added_tokens": [
                {{"id": 1000, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
                {{"id": 1001, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
            ],
            "model": {{
                "type": "BPE",
                "vocab": {vocab},
                "merges": [
                    ["h", "e"],
                    ["l", "l"],
                    ["{}", "{}"]
                ]
            }}
        }}"#,
        map[0xC3], map[0xA9]
    );
    std::fs::write(dir.join("qwen.json"), &tok_json).unwrap();
    std::fs::write(
        dir.join("unigram.json"),
        r#"{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"model":{"type":"Unigram","vocab":[]}}"#,
    )
    .unwrap();

    let id = load_path("model.safetensors").unwrap().id;
    let tok_payload = |path: &str| {
        let mut p = id.to_le_bytes().to_vec();
        p.extend_from_slice(&Writer::default().str(tag::TOKENIZER_JSON, path).finish());
        p
    };

    // Unsupported model.type is refused with a clear diagnostic.
    let err = call(crate::OP_TOKENIZER, &tok_payload("unigram.json")).unwrap_err();
    assert!(err.contains("Unigram"), "{err}");

    // Mixing tokenizer_json with vocab_json is refused.
    let mut mixed = id.to_le_bytes().to_vec();
    mixed.extend_from_slice(
        &Writer::default()
            .str(tag::TOKENIZER_JSON, "qwen.json")
            .str(tag::VOCAB_JSON, "vocab.json")
            .finish(),
    );
    let err = call(crate::OP_TOKENIZER, &mixed).unwrap_err();
    assert!(err.contains("cannot be combined"), "{err}");

    // Load Qwen3.5 tokenizer.json.
    call(crate::OP_TOKENIZER, &tok_payload("qwen.json")).unwrap();

    // Non-NFC input normalizes to precomposed é -> id 258.
    let nfd = tokenize(id, crate::tokenize::TOKENIZE_ENCODE, "e\u{0301}".as_bytes()).unwrap();
    assert_eq!(crate::tests::ids_of(&nfd), vec![258]);

    // Special-token-aware encode & decode vs skip-special decode.
    let prompt = "<|im_start|>hello<|im_end|>";
    let ids_bytes = tokenize(
        id,
        crate::tokenize::TOKENIZE_ENCODE_SPECIAL,
        prompt.as_bytes(),
    )
    .unwrap();
    let ids = crate::tests::ids_of(&ids_bytes);
    assert_eq!(ids, vec![1000, 256, 257, u32::from(b'o'), 1001]);

    let decoded = tokenize(id, crate::tokenize::TOKENIZE_DECODE, &ids_bytes).unwrap();
    assert_eq!(decoded, prompt.as_bytes());

    let skipped = tokenize(
        id,
        crate::tokenize::TOKENIZE_DECODE_SKIP_SPECIAL,
        &ids_bytes,
    )
    .unwrap();
    assert_eq!(skipped, b"hello");

    let im_start = tokenize(id, crate::tokenize::TOKENIZE_PIECE_ID, b"<|im_start|>").unwrap();
    assert_eq!(im_start, 1000u32.to_le_bytes());

    // Lossy skip-special decode with cut UTF-8 byte before <|im_end|>.
    let cut: Vec<u8> = [1000u32, 256, 257, u32::from(b'o'), 0xC3, 1001]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let lossy_skip = tokenize(
        id,
        crate::tokenize::TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY,
        &cut,
    )
    .unwrap();
    assert_eq!(lossy_skip, "hello\u{FFFD}".as_bytes());
}

/// Seeded sampling repeats; a stop token ends the output after it; every
/// sampling field is validated.
#[test]
fn sample_is_seeded_stops_and_refuses_bad_options() {
    let (_g, _dir) = fresh();
    let id = load_path("model.safetensors").unwrap().id;
    let prompt = [2u32, 7, 1];
    let a = sample(id, &prompt, 1.0, 12, 99).unwrap();
    assert_eq!(a, sample(id, &prompt, 1.0, 12, 99).unwrap());
    assert_eq!(a.len(), 12);
    let stop = a[3];
    let stopped = crate::tests::ids_of(
        &call(
            crate::OP_SAMPLE,
            &open_payload(
                id,
                Writer::default()
                    .f32(tag::TEMPERATURE, 1.0)
                    .u64(tag::SEED, 99)
                    .u32(tag::MAX_NEW, 12)
                    .u32s(tag::STOP, &[stop])
                    .u32s(tag::PROMPT, &prompt),
            ),
        )
        .unwrap(),
    );
    let first = a.iter().position(|&t| t == stop).unwrap();
    assert_eq!(stopped, a[..=first]);
    let topk1 = |seed| {
        crate::tests::ids_of(
            &call(
                crate::OP_SAMPLE,
                &open_payload(
                    id,
                    Writer::default()
                        .f32(tag::TEMPERATURE, 1.0)
                        .u32(tag::TOP_K, 1)
                        .u64(tag::SEED, seed)
                        .u32(tag::MAX_NEW, 5)
                        .u32s(tag::PROMPT, &prompt),
                ),
            )
            .unwrap(),
        )
    };
    assert_eq!(
        topk1(1),
        sample(id, &prompt, 0.0, 5, 0).unwrap(),
        "top_k 1 is greedy"
    );
    assert_eq!(topk1(1), topk1(2));
    let bad = |w: Writer| call(crate::OP_SAMPLE, &open_payload(id, w)).unwrap_err();
    let base = || {
        Writer::default()
            .u64(tag::SEED, 1)
            .u32(tag::MAX_NEW, 2)
            .u32s(tag::PROMPT, &prompt)
    };
    for (err, want) in [
        (bad(base().f32(tag::TEMPERATURE, -1.0)), "temperature"),
        (bad(base().f32(tag::TEMPERATURE, f32::NAN)), "temperature"),
        (
            bad(base().f32(tag::TEMPERATURE, 1.0).u32(tag::TOP_K, 0)),
            "top_k",
        ),
        (
            bad(base().f32(tag::TEMPERATURE, 1.0).f32(tag::TOP_P, 1.5)),
            "top_p",
        ),
        (bad(base()), "temperature is required"),
        (
            bad(base().f32(tag::TEMPERATURE, 1.0).u32s(tag::STOP, &[64])),
            "vocab",
        ),
        (
            bad(base().f32(tag::TEMPERATURE, 1.0).str(tag::PATH, "x")),
            "unknown option field 1",
        ),
    ] {
        assert!(err.contains(want), "{want}: {err}");
    }
    let err = sample(id + 1000, &prompt, 0.0, 1, 0).unwrap_err();
    assert!(err.contains("unknown model"), "{err}");
    let zero = sample(id, &prompt, 0.0, 0, 0).unwrap();
    assert!(zero.is_empty());
}

/// TRAIN_STEP refusals not covered by the carried-over step tests.
#[test]
fn train_step_refuses_a_free_trainer_session_and_reports_the_policy() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_path("model.safetensors").unwrap();
    // SkipBatch moves the cursor past a non-finite batch; the error stays.
    let payload = open_payload(
        s.id,
        Writer::default()
            .str(tag::TOKEN_BIN, "tokens.bin")
            .u32(tag::BIN_FORMAT, 0)
            .u32(tag::BATCH, 2)
            .u32(tag::SEQ, SEQ)
            .u32(tag::ACCUM, 2)
            .u64(tag::DATA_SEED, 7)
            .u32(tag::SCHEDULE, train::SCHEDULE_WSD)
            .u64(tag::WARMUP, 2)
            .u64(tag::TOTAL, 40)
            .f64(tag::DECAY_FRAC, 0.2)
            .f64(tag::MATRIX_LR, 0.025)
            .f64(tag::ADAM_LR, 6e-4)
            .f32(tag::GRAD_CLIP, 1.0)
            .u32(tag::ON_NONFINITE, 1),
    );
    train::open_request(&payload, never()).unwrap();
    s.inject("linear_cross_entropy_mean", || OjasError::NonFinite {
        op: "test",
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_NONFINITE:"), "{err}");
    let after = step(s.id).unwrap();
    assert_eq!(after.step, 1);
    assert_eq!(after.tokens, 2 * 2 * u64::from(SEQ));
    let x: Vec<u32> = (0..SEQ).collect();
    let err = call(
        crate::OP_TRAIN_STEP,
        &tokens_payload(s.id + 1000, SEQ, &[(1, &x, &x)]),
    )
    .unwrap_err();
    assert!(err.contains("unknown model"), "{err}");
    let out = step_out(&call(crate::OP_TRAIN_STEP, &sampled_payload(s.id)).unwrap());
    assert_eq!(out.step, 2);
    // Inspect is file-only and leaves sessions alone.
    write_tensor(&dir.join("t.safetensors"));
    assert_eq!(load::inspect("t.safetensors").unwrap(), 1);
}

/// LOAD, NEW and RESUME share one device decode, so CUDA (5) is refused by
/// name on all three and creates nothing; every other value past the known
/// devices is `unknown device` on all three, never a session.
#[test]
fn stress_cuda_and_every_unknown_device_are_refused_on_every_entry_point() {
    let (_g, _dir) = fresh();
    let before = session::session_count();
    let codes = (load::DEVICE_CUDA..=300).chain([1 << 16, u32::MAX - 1, u32::MAX]);
    for device in codes {
        let payloads = [
            (
                "load",
                Writer::default()
                    .u32(tag::DEVICE, device)
                    .str(tag::PATH, "model.safetensors")
                    .finish(),
            ),
            (
                "new",
                spec_fields(Writer::default().u32(tag::DEVICE, device))
                    .u64(tag::SEED, NANO_SEED)
                    .finish(),
            ),
            (
                "resume",
                resume_fields("ckpt", "tokens.bin")
                    .u32(tag::DEVICE, device)
                    .finish(),
            ),
        ];
        for (op, payload) in payloads {
            let err = match op {
                "load" => load::load_request(&payload, never()),
                "new" => load::new_request(&payload, never()),
                _ => train::resume_request(&payload, never()),
            }
            .map(|s| s.id)
            .expect_err("a session was created");
            if device == load::DEVICE_CUDA {
                assert_eq!(err, crate::cuda_refused(), "{op}");
            } else {
                assert_eq!(err, format!("load: unknown device {device}"), "{op}");
            }
        }
    }
    assert_eq!(session::session_count(), before);
}

/// Every file under `root` by relative path with its bytes; a directory is
/// `None`. Links are not followed.
fn tree_bytes(root: &Path) -> std::collections::BTreeMap<String, Option<Vec<u8>>> {
    fn walk(
        root: &Path,
        dir: &Path,
        out: &mut std::collections::BTreeMap<String, Option<Vec<u8>>>,
    ) {
        for e in std::fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            let p = e.path();
            let rel = p.strip_prefix(root).unwrap().to_string_lossy().into_owned();
            let kind = e.file_type().unwrap();
            if kind.is_dir() {
                out.insert(rel, None);
                walk(root, &p, out);
            } else if kind.is_symlink() {
                out.insert(rel, Some(Vec::new()));
            } else {
                out.insert(rel, Some(std::fs::read(&p).unwrap()));
            }
        }
    }
    let mut out = std::collections::BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn trained(dir: &Path) -> session::Session {
    write_bin(dir, "tokens.bin");
    let s = load_exact("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();
    step(s.id).unwrap();
    s
}

/// SAVE into an existing directory that is not an earlier checkpoint is
/// refused, and every byte under the model root is as it was: a runs
/// directory of other checkpoints, one with a stray file, a case variant of
/// state.ojck, and an in-root symlink to such a directory (which resolves to
/// the real directory).
#[test]
fn save_refuses_a_directory_that_is_not_a_checkpoint_and_deletes_nothing() {
    let (_g, dir) = fresh();
    let s = trained(&dir);
    std::fs::create_dir_all(dir.join("runs")).unwrap();
    save(s.id, "runs/a").unwrap();
    save(s.id, "runs/b").unwrap();
    std::fs::create_dir(dir.join("notes")).unwrap();
    std::fs::write(dir.join("notes/log.txt"), b"keep me").unwrap();
    std::fs::create_dir(dir.join("upper")).unwrap();
    std::fs::write(dir.join("upper/STATE.OJCK"), b"not state.ojck").unwrap();
    std::fs::create_dir(dir.join("stray")).unwrap();
    save(s.id, "stray/ok").unwrap();
    std::fs::rename(dir.join("stray/ok"), dir.join("stray2")).unwrap();
    std::fs::write(dir.join("stray2/extra.bin"), b"extra").unwrap();
    std::os::unix::fs::symlink("runs", dir.join("runs-link")).unwrap();
    let before = tree_bytes(&dir);
    for target in ["runs", "notes", "upper", "stray2", "runs-link"] {
        let err = save(s.id, target).unwrap_err();
        assert!(
            err.contains("not a checkpoint directory"),
            "{target}: {err}"
        );
        assert!(err.starts_with("ojas:E_TARGET: "), "{target}: {err}");
        assert!(
            tree_bytes(&dir) == before,
            "{target}: the refusal changed the tree"
        );
    }
    // The trainer is untouched by a refusal: it steps and saves on.
    assert_eq!(step(s.id).unwrap().step, 2);
}

/// Over an earlier checkpoint, an empty directory and an absent path, SAVE
/// writes the three files and resumes.
#[test]
fn save_over_a_checkpoint_an_empty_directory_and_an_absent_path_works() {
    let (_g, dir) = fresh();
    let s = trained(&dir);
    std::fs::create_dir(dir.join("empty")).unwrap();
    for target in ["fresh", "empty", "fresh", "empty"] {
        save(s.id, target).unwrap();
        let mut names: Vec<_> = std::fs::read_dir(dir.join(target))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(
            names,
            [
                ojas_model::MODEL_FILE,
                ojas_model::OPTIM_FILE,
                ojas_model::STATE_FILE
            ],
            "{target}"
        );
    }
    assert!(resume("fresh", "tokens.bin").unwrap().path.is_some());
}

/// A cancel during SAVE returns the cancel at the next tensor boundary, the
/// earlier checkpoint is byte-identical, no stage is left, and an absent
/// target stays absent.
#[test]
fn a_cancel_during_save_keeps_the_old_checkpoint_and_leaves_no_stage() {
    let (_g, dir) = fresh();
    let s = trained(&dir);
    save(s.id, "ckpt").unwrap();
    let polls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&polls);
    let mut p = s.id.to_le_bytes().to_vec();
    p.extend_from_slice(b"ckpt");
    train::save_request(
        &p,
        Box::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }),
    )
    .unwrap();
    let polls = polls.load(Ordering::Relaxed);
    let tensors = ojas_model::param_count(&nano_spec()).unwrap();
    assert!(
        polls > tensors,
        "SAVE polls less than once per tensor: {polls} for {tensors} parameters"
    );
    let before = tree_bytes(&dir);
    for cut in [1, 2, polls / 2, polls] {
        for target in ["ckpt", "absent"] {
            let seen = Arc::new(AtomicUsize::new(0));
            let counter = Arc::clone(&seen);
            let mut p = s.id.to_le_bytes().to_vec();
            p.extend_from_slice(target.as_bytes());
            let err = train::save_request(
                &p,
                Box::new(move || {
                    if counter.fetch_add(1, Ordering::Relaxed) + 1 >= cut {
                        Err("cancelled: Explicit".to_string())
                    } else {
                        Ok(())
                    }
                }),
            )
            .unwrap_err();
            assert_eq!(err, "cancelled: Explicit", "cut {cut} {target}");
            assert!(
                seen.load(Ordering::Relaxed) <= cut + 3,
                "cut {cut}: SAVE kept working after the cancel"
            );
            assert!(
                tree_bytes(&dir) == before,
                "cut {cut} {target}: tree changed"
            );
        }
    }
    save(s.id, "absent").unwrap();
    assert_eq!(step(s.id).unwrap().step, 2);
}

/// TOKENIZER honours a cancel that lands during the parse: nothing is
/// installed.
#[test]
fn a_cancel_during_the_tokenizer_parse_installs_nothing() {
    let (_g, dir) = fresh();
    write_tokenizer(&dir);
    let s = load_path("model.safetensors").unwrap();
    let polls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&polls);
    let payload = tokenizer_payload(s.id, "vocab.json", "merges.txt");
    crate::tokenize::load_request(
        &payload,
        Box::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }),
    )
    .unwrap();
    // Before the files are opened, once the session is held, and after the
    // parse: the third poll is the one that can see a cancel made during it.
    assert_eq!(polls.load(Ordering::Relaxed), 3);
    session::try_free(s.id).unwrap();
    let s = load_path("model.safetensors").unwrap();
    let payload = tokenizer_payload(s.id, "vocab.json", "merges.txt");
    let seen = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&seen);
    let err = crate::tokenize::load_request(
        &payload,
        Box::new(move || {
            if counter.fetch_add(1, Ordering::Relaxed) + 1 >= 3 {
                Err("cancelled: Explicit".to_string())
            } else {
                Ok(())
            }
        }),
    )
    .unwrap_err();
    assert_eq!(err, "cancelled: Explicit");
    let mut tok = s.id.to_le_bytes().to_vec();
    tok.extend_from_slice(&crate::tokenize::TOKENIZE_ENCODE.to_le_bytes());
    tok.extend_from_slice(b"hello");
    let err = call(crate::OP_TOKENIZE, &tok).unwrap_err();
    assert!(err.contains("no tokenizer is loaded"), "{err}");
}

/// A checkpoint directory holding only a weights file whose header names
/// `spec`: enough for RESUME's preflight, and for nothing after it.
fn header_only_checkpoint(dir: &Path, spec: &ojas_model::ModelSpec) {
    std::fs::create_dir(dir).unwrap();
    let json = spec.to_json().unwrap();
    let bytes =
        ojas_io::encode_safetensors(&[], &[(ojas_model::SPEC_METADATA_KEY, &json)]).unwrap();
    std::fs::write(dir.join(ojas_model::MODEL_FILE), bytes).unwrap();
}

/// RESUME reads the spec header and preflights it before the device opens
/// or the rest of the directory is read: a budget below the parameters is
/// `E_CAPACITY` named for resume, and a Metal head_dim past the kernel
/// limit is refused, both with no state file in the directory to trip over.
#[test]
fn resume_preflights_the_spec_header_before_anything_else() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    header_only_checkpoint(&dir.join("small"), &nano_spec());
    let before = session::session_count();
    let err = train::resume_request(
        &resume_fields("small", "tokens.bin")
            .u64(tag::BUDGET, 2048)
            .finish(),
        never(),
    )
    .unwrap_err();
    assert!(err.starts_with("ojas:E_CAPACITY:"), "{err}");
    assert!(err.contains("resume"), "{err}");
    let wide = ojas_model::ModelSpec {
        head_dim: ojas_core::backend_contract::METAL_MAX_GENERAL_HEAD_DIM as usize + 2,
        ..nano_spec()
    };
    header_only_checkpoint(&dir.join("wide"), &wide);
    let err = train::resume_request(
        &train_fields(
            Writer::default()
                .str(tag::PATH, "wide")
                .u32(tag::DEVICE, load::DEVICE_METAL),
            "tokens.bin",
        )
        .finish(),
        never(),
    )
    .unwrap_err();
    assert!(err.contains("unsupported head dim"), "{err}");
    assert_eq!(session::session_count(), before);
}

/// Two threads saving one target serialize, and a refused save in the middle
/// of them deletes nothing: the directory is always a whole checkpoint.
#[test]
fn concurrent_saves_to_one_target_serialize_and_a_refusal_deletes_nothing() {
    let (_g, dir) = fresh();
    let a = trained(&dir);
    let b = load_exact("model.safetensors").unwrap();
    train_open(b.id, "tokens.bin").unwrap();
    step(b.id).unwrap();
    step(b.id).unwrap();
    save(a.id, "shared").unwrap();
    std::fs::create_dir(dir.join("notes")).unwrap();
    std::fs::write(dir.join("notes/log.txt"), b"keep me").unwrap();
    let notes = tree_bytes(&dir.join("notes"));
    let ids = [a.id, b.id];
    let workers: Vec<_> = ids
        .into_iter()
        .map(|id| {
            std::thread::spawn(move || {
                for _ in 0..4 {
                    save(id, "shared").unwrap();
                    let err = save(id, "notes").unwrap_err();
                    assert!(err.contains("not a checkpoint directory"), "{err}");
                }
            })
        })
        .collect();
    for w in workers {
        w.join().unwrap();
    }
    assert!(tree_bytes(&dir.join("notes")) == notes);
    let resumed = resume("shared", "tokens.bin").unwrap();
    assert!(matches!(step(resumed.id).unwrap().step, 2 | 3));
}

/// A step whose closing sync times out after every update applied is
/// `E_TIMEOUT` and commits: the same session then saves, steps and samples,
/// as the Go `ErrTimeout` documents ("nothing is lost and the model is usable").
/// No call that reports `E_TIMEOUT` here is followed by `E_POISONED`.
#[test]
fn a_held_step_timeout_leaves_the_session_usable() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_path("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();
    assert_eq!(step(s.id).unwrap().step, 1);
    s.inject("sync", || {
        OjasError::wait_timeout(BackendId::Metal, 1, "injected wait timeout")
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_TIMEOUT:"), "{err}");
    // Settled by the next call, which writes the committed step.
    save(s.id, "held").unwrap();
    assert!(dir.join("held").exists());
    sample(s.id, &[1, 2], 0.0, 1, 0).unwrap();
    assert_eq!(step(s.id).unwrap().step, 3);
    // A timeout that the settle meets again writes nothing and poisons nothing.
    s.inject("sync", || {
        OjasError::wait_timeout(BackendId::Metal, 1, "injected wait timeout")
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_TIMEOUT:"), "{err}");
    s.inject("sync", || {
        OjasError::wait_timeout(BackendId::Metal, 1, "injected wait timeout")
    });
    let err = save(s.id, "again").unwrap_err();
    assert!(err.starts_with("ojas:E_TIMEOUT:"), "{err}");
    assert!(!dir.join("again").exists());
    assert_eq!(step(s.id).unwrap().step, 5);
}

/// A held timeout whose settle meets a fault that is not a timeout (the
/// third in a row is a lost device) poisons: parameters the step already
/// updated must not be saved or trained on as if the device had caught up.
#[test]
fn a_settle_that_meets_a_lost_device_poisons() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_path("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();
    s.inject("sync", || {
        OjasError::wait_timeout(BackendId::Metal, 1, "injected wait timeout")
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_TIMEOUT:"), "{err}");
    s.inject("sync", || OjasError::DeviceLost {
        backend: BackendId::Metal,
        detail: "injected third timeout".into(),
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_DEVICE_LOST:"), "{err}");
    assert!(err.contains("injected third timeout"), "{err}");
    for err in [
        step(s.id).unwrap_err(),
        save(s.id, "bad").unwrap_err(),
        sample(s.id, &[1], 0.0, 1, 0).unwrap_err(),
    ] {
        assert!(err.starts_with("ojas:E_POISONED:"), "{err}");
    }
    assert!(!dir.join("bad").exists());
}

/// The kind follows the trainer's state: a call that leaves it poisoned is
/// `E_POISONED` with the cause in the message, whatever failed (a timeout, a
/// non-finite value, a kindless backend error); a lost device stays
/// `E_DEVICE_LOST`. `E_TIMEOUT` is never reported by a call that poisons.
#[test]
fn a_poisoning_call_reports_e_poisoned_with_its_cause() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    for op in ["adamw_step", "muon_ns5_step"] {
        let s = load_path("model.safetensors").unwrap();
        train_open(s.id, "tokens.bin").unwrap();
        step(s.id).unwrap();
        s.inject(op, || {
            OjasError::wait_timeout(BackendId::Metal, 1, "injected optimizer timeout")
        });
        let err = step(s.id).unwrap_err();
        assert!(err.starts_with("ojas:E_POISONED:"), "{op}: {err}");
        assert!(err.contains("injected optimizer timeout"), "{op}: {err}");
        assert!(!err.contains("E_TIMEOUT"), "{op}: {err}");
        // The state-based invariant: the trainer is poisoned, so every later
        // call is E_POISONED, never E_TIMEOUT.
        for err in [
            step(s.id).unwrap_err(),
            save(s.id, "bad").unwrap_err(),
            sample(s.id, &[1], 0.0, 1, 0).unwrap_err(),
        ] {
            assert!(err.starts_with("ojas:E_POISONED:"), "{op}: {err}");
        }
        assert!(!dir.join("bad").exists());
    }
    for op in ["adamw_step", "muon_ns5_step"] {
        let s = load_path("model.safetensors").unwrap();
        train_open(s.id, "tokens.bin").unwrap();
        s.inject(op, || OjasError::NonFinite {
            op: "injected deferred",
        });
        let err = step(s.id).unwrap_err();
        assert!(err.starts_with("ojas:E_POISONED:"), "{op}: {err}");
        assert!(err.contains("non-finite"), "{op}: {err}");
        let err = save(s.id, "bad").unwrap_err();
        assert!(err.starts_with("ojas:E_POISONED:"), "{op}: {err}");
    }
}

/// A non-finite value before the optimizer commits nothing: `E_NONFINITE`,
/// and the next Save and Step are clean.
#[test]
fn a_nonfinite_before_the_optimizer_is_e_nonfinite_and_leaves_the_trainer_clean() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_path("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();
    s.inject("linear_cross_entropy_mean", || OjasError::NonFinite {
        op: "injected forward",
    });
    let err = step(s.id).unwrap_err();
    assert!(err.starts_with("ojas:E_NONFINITE:"), "{err}");
    save(s.id, "clean").unwrap();
    assert!(dir.join("clean").exists());
    assert_eq!(step(s.id).unwrap().step, 1);
}

// ------------------------------------------- attack on the held timeout (ft-a01f4f06)

/// A cancel check that passes the entry poll and trips on every later one.
fn cancel_after_entry() -> crate::gate::Check {
    let mut polls = 0usize;
    Box::new(move || {
        polls += 1;
        if polls == 1 {
            Ok(())
        } else {
            Err("cancelled: Explicit".to_string())
        }
    })
}

fn held_timeout() -> OjasError {
    OjasError::wait_timeout(BackendId::Metal, 1, "injected wait timeout")
}

/// A call that settles a held step timeout runs the sync that is never
/// polled, so a cancel meets it only afterwards, before the optimizer: the
/// cancel is reported as a cancel, nothing is committed, the held timeout is
/// settled and nothing is poisoned. Step, Save and Sample all do this.
#[test]
fn a_cancel_after_a_held_timeout_settles_it_and_poisons_nothing() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_path("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();
    assert_eq!(step(s.id).unwrap().step, 1);
    let hold = || {
        s.inject("sync", held_timeout);
        let err = step(s.id).unwrap_err();
        assert!(err.starts_with("ojas:E_TIMEOUT:"), "{err}");
    };
    hold();
    let err = train::step_request(&sampled_payload(s.id), cancel_after_entry()).unwrap_err();
    assert!(err.starts_with("cancelled"), "{err}");
    assert_eq!(step(s.id).unwrap().step, 3);

    hold();
    let mut p = s.id.to_le_bytes().to_vec();
    p.extend_from_slice(b"cancelled");
    let err = train::save_request(&p, cancel_after_entry()).unwrap_err();
    assert!(err.starts_with("cancelled"), "{err}");
    assert!(!dir.join("cancelled").exists());
    save(s.id, "settled").unwrap();
    assert!(dir.join("settled").exists());

    hold();
    let payload = sample_payload(s.id, &[1, 2], 0.0, 4, 0);
    let err = crate::generate::sample_request(&payload, cancel_after_entry()).unwrap_err();
    assert!(err.starts_with("cancelled"), "{err}");
    assert_eq!(step(s.id).unwrap().step, 6);
}

/// Whatever call meets a second timeout while a held one is pending reports
/// `E_TIMEOUT`, never `E_POISONED`, and the same call then succeeds.
#[test]
fn a_timeout_is_never_followed_by_poisoned_whichever_call_settles_it() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let x: Vec<u32> = (0..SEQ).collect();
    let y = x.clone();
    for trigger in ["step", "tokens", "save", "sample"] {
        let s = load_path("model.safetensors").unwrap();
        train_open(s.id, "tokens.bin").unwrap();
        assert_eq!(step(s.id).unwrap().step, 1, "{trigger}");
        s.inject("sync", held_timeout);
        let err = step(s.id).unwrap_err();
        assert!(err.starts_with("ojas:E_TIMEOUT:"), "{trigger}: {err}");
        let run = |name: &str| -> Result<(), String> {
            match trigger {
                "step" => step(s.id).map(|_| ()),
                "tokens" => {
                    train::step_request(&tokens_payload(s.id, SEQ, &[(1, &x[..], &y[..])]), never())
                        .map(|_| ())
                }
                "save" => save(s.id, name),
                _ => sample(s.id, &[1, 2], 0.0, 2, 0).map(|_| ()),
            }
        };
        for round in 0..2 {
            s.inject("sync", held_timeout);
            let err = run(&format!("{trigger}-{round}")).unwrap_err();
            assert!(
                err.starts_with("ojas:E_TIMEOUT:"),
                "{trigger} {round}: {err}"
            );
        }
        run(&format!("{trigger}-ok")).unwrap_or_else(|e| panic!("{trigger}: {e}"));
        let after = step(s.id).unwrap_or_else(|e| panic!("{trigger}: {e}"));
        assert!(after.step >= 3, "{trigger}: {}", after.step);
    }
}

/// A lost device met while the trainer is already poisoned stays
/// `E_DEVICE_LOST`; a kindless or capacity error from the optimizer is
/// `E_POISONED` with its cause in the message.
#[test]
fn the_kind_of_a_poisoned_call_keeps_a_lost_device_and_carries_every_other_cause() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    type Make = fn() -> OjasError;
    let faults: [(Make, &str); 2] = [
        (
            || OjasError::Backend {
                id: BackendId::Cpu,
                detail: "injected plain fault".into(),
            },
            "injected plain fault",
        ),
        (
            || OjasError::CapacityExceeded {
                requested: 1,
                cap: 0,
                live: 0,
            },
            "capacity",
        ),
    ];
    for (make, cause) in faults {
        let s = load_path("model.safetensors").unwrap();
        train_open(s.id, "tokens.bin").unwrap();
        s.inject("adamw_step", make);
        let err = step(s.id).unwrap_err();
        assert!(err.starts_with("ojas:E_POISONED:"), "{cause}: {err}");
        assert!(err.to_lowercase().contains(cause), "{cause}: {err}");
        s.inject("sync", || OjasError::DeviceLost {
            backend: BackendId::Metal,
            detail: "injected loss".into(),
        });
        let err = step(s.id).unwrap_err();
        assert!(err.starts_with("ojas:E_DEVICE_LOST:"), "{cause}: {err}");
        assert!(err.contains("injected loss"), "{cause}: {err}");
        let err = step(s.id).unwrap_err();
        assert!(err.starts_with("ojas:E_POISONED:"), "{cause}: {err}");
    }
}

/// `poisoned_message` is idempotent and rewrites only the kind prefix.
#[test]
fn poisoned_message_rewrites_the_kind_once_and_keeps_the_cause() {
    use crate::poisoned_message as f;
    for (msg, want) in [
        (
            "ojas:E_TIMEOUT: train_step: x: y",
            "ojas:E_POISONED: train_step: x: y",
        ),
        ("ojas:E_NONFINITE: step: z", "ojas:E_POISONED: step: z"),
        ("ojas:E_CAPACITY: c", "ojas:E_POISONED: c"),
        ("ojas:E_DEVICE_LOST: lost", "ojas:E_DEVICE_LOST: lost"),
        ("ojas:E_POISONED: already", "ojas:E_POISONED: already"),
        ("plain: no kind", "ojas:E_POISONED: plain: no kind"),
        (
            "cancelled: Explicit",
            "ojas:E_POISONED: cancelled: Explicit",
        ),
        ("", "ojas:E_POISONED: "),
    ] {
        assert_eq!(f(msg.to_string()), want, "{msg:?}");
        assert_eq!(f(f(msg.to_string())), want, "idempotent: {msg:?}");
    }
}

fn decoder_open(id: u64, w: Writer) -> Result<u32, String> {
    let mut p = id.to_le_bytes().to_vec();
    p.extend_from_slice(&w.finish());
    let out = call(crate::OP_DECODER_OPEN, &p)?;
    assert_eq!(out.len(), 4);
    Ok(u32::from_le_bytes(out.try_into().unwrap()))
}

fn decoder_step(id: u64, w: Writer) -> Result<(u32, bool, u32), String> {
    let mut p = id.to_le_bytes().to_vec();
    p.extend_from_slice(&crate::DECODER_STEP_SAMPLE.to_le_bytes());
    p.extend_from_slice(&w.finish());
    let out = call(crate::OP_DECODER_STEP, &p)?;
    assert_eq!(out.len(), 9);
    let tok = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let stop = out[4] != 0;
    let len = u32::from_le_bytes(out[5..9].try_into().unwrap());
    Ok((tok, stop, len))
}

fn decoder_prefill(id: u64, tokens: &[u32]) -> Result<u32, String> {
    let mut p = id.to_le_bytes().to_vec();
    p.extend_from_slice(&crate::DECODER_STEP_PREFILL.to_le_bytes());
    p.extend_from_slice(&Writer::default().u32s(tag::PROMPT, tokens).finish());
    let out = call(crate::OP_DECODER_STEP, &p)?;
    assert_eq!(out.len(), 4);
    Ok(u32::from_le_bytes(out.try_into().unwrap()))
}

fn decoder_len(id: u64) -> Result<u32, String> {
    let out = call(crate::OP_DECODER_LEN, &id.to_le_bytes())?;
    assert_eq!(out.len(), 4);
    Ok(u32::from_le_bytes(out.try_into().unwrap()))
}

fn decoder_truncate(id: u64, len: u32) -> Result<(), String> {
    let mut p = id.to_le_bytes().to_vec();
    p.extend_from_slice(&len.to_le_bytes());
    let out = call(crate::OP_DECODER_TRUNCATE, &p)?;
    assert!(out.is_empty());
    Ok(())
}

fn decoder_reset(id: u64) -> Result<(), String> {
    let out = call(crate::OP_DECODER_RESET, &id.to_le_bytes())?;
    assert!(out.is_empty());
    Ok(())
}

fn decoder_close(id: u64) -> Result<(), String> {
    let out = call(crate::OP_DECODER_CLOSE, &id.to_le_bytes())?;
    assert!(out.is_empty());
    Ok(())
}

#[test]
fn stateful_decoder_matches_sample_and_supports_truncate_reset_and_close() {
    let (_g, _dir) = fresh();
    let s = load_exact("model.safetensors").unwrap();
    let prompt = [3u32, 1, 4, 1, 5];

    // Reference sequence from OP_SAMPLE.
    let want = sample(s.id, &prompt, 0.85, 8, 42).unwrap();
    assert_eq!(want.len(), 8);

    // Open persistent decoder with explicit capacity and sampling config.
    let cap = decoder_open(
        s.id,
        Writer::default()
            .u32(tag::CAPACITY, 24)
            .f32(tag::TEMPERATURE, 0.85)
            .u64(tag::SEED, 42),
    )
    .unwrap();
    assert_eq!(cap, 24);
    assert_eq!(decoder_len(s.id).unwrap(), 0);

    // Opening a second decoder on the same model is refused.
    let err = decoder_open(s.id, Writer::default()).unwrap_err();
    assert!(err.contains("already has an open decoder"), "{err}");

    // Step through 8 tokens one at a time and verify exact parity with OP_SAMPLE.
    let mut got = Vec::with_capacity(8);
    let (tok0, stop0, len0) =
        decoder_step(s.id, Writer::default().u32s(tag::PROMPT, &prompt)).unwrap();
    assert!(!stop0);
    assert_eq!(len0, prompt.len() as u32);
    assert_eq!(decoder_len(s.id).unwrap(), prompt.len() as u32);
    got.push(tok0);
    for i in 1..8u32 {
        let (tok, stop, len) = decoder_step(s.id, Writer::default()).unwrap();
        assert!(!stop);
        assert_eq!(len, prompt.len() as u32 + i);
        got.push(tok);
    }
    assert_eq!(got, want);

    // Truncate back to prompt length and replay with a stop token at want[3].
    decoder_truncate(s.id, prompt.len() as u32).unwrap();
    assert_eq!(decoder_len(s.id).unwrap(), prompt.len() as u32);
    // Continuing with no tokens right after truncate is refused.
    let err = decoder_step(s.id, Writer::default()).unwrap_err();
    assert!(err.contains("no previous token"), "{err}");

    // Reset clears KV cache to 0 while keeping buffers; stop token is flagged.
    decoder_reset(s.id).unwrap();
    assert_eq!(decoder_len(s.id).unwrap(), 0);
    let stop_tok = want[3];
    let (t0, s0, _) = decoder_step(
        s.id,
        Writer::default()
            .u32s(tag::PROMPT, &prompt)
            .f32(tag::TEMPERATURE, 0.85)
            .u64(tag::SEED, 42)
            .u32s(tag::STOP, &[stop_tok]),
    )
    .unwrap();
    let mut stopped = vec![t0];
    let mut hit_stop = s0;
    while !hit_stop && stopped.len() < 8 {
        let (t, st, _) = decoder_step(s.id, Writer::default()).unwrap();
        stopped.push(t);
        hit_stop = st;
    }
    assert!(hit_stop);
    assert_eq!(*stopped.last().unwrap(), stop_tok);
    assert_eq!(stopped, want[..stopped.len()]);

    // Prefill advances len without sampling; failed steps leave len unchanged.
    decoder_reset(s.id).unwrap();
    assert_eq!(decoder_prefill(s.id, &[1, 2, 3]).unwrap(), 3);
    let err = decoder_step(s.id, Writer::default().u32s(tag::PROMPT, &[999])).unwrap_err();
    assert!(err.contains("vocab"), "{err}");
    assert_eq!(decoder_len(s.id).unwrap(), 3);
    let too_many = vec![1u32; 22];
    let err = decoder_step(s.id, Writer::default().u32s(tag::PROMPT, &too_many)).unwrap_err();
    assert!(err.starts_with("ojas:E_CAPACITY:"), "{err}");
    assert_eq!(decoder_len(s.id).unwrap(), 3);

    // Close releases the decoder; subsequent calls fail until reopened.
    decoder_close(s.id).unwrap();
    assert!(decoder_len(s.id).is_err());
    assert!(decoder_close(s.id).is_err());
}

#[test]
fn train_step_invalidates_open_decoder_and_free_releases_budget() {
    let (_g, dir) = fresh();
    write_bin(&dir, "tokens.bin");
    let s = load_exact("model.safetensors").unwrap();
    train_open(s.id, "tokens.bin").unwrap();

    let (_, live_before_open) = session::memory_ceiling().unwrap();
    decoder_open(s.id, Writer::default().u32(tag::CAPACITY, 32)).unwrap();
    let (_, live_with_decoder) = session::memory_ceiling().unwrap();
    assert!(
        live_with_decoder > live_before_open,
        "opening decoder must charge KV cache and RoPE to session budget"
    );

    // Closing releases the decoder's charge back to the budget.
    decoder_close(s.id).unwrap();
    let (_, live_after_close) = session::memory_ceiling().unwrap();
    assert_eq!(live_after_close, live_before_open);

    // Reopen, then run TrainStep: decoder is invalidated and its memory released.
    decoder_open(s.id, Writer::default().u32(tag::CAPACITY, 32)).unwrap();
    let _ = decoder_step(s.id, Writer::default().u32s(tag::PROMPT, &[1, 2])).unwrap();
    let _ = step(s.id).unwrap();

    let err = decoder_step(s.id, Writer::default()).unwrap_err();
    assert!(err.contains("invalidated"), "{err}");
    let err = decoder_len(s.id).unwrap_err();
    assert!(err.contains("invalidated"), "{err}");

    // Close on an invalidated decoder succeeds cleanly, and a new decoder can open.
    decoder_close(s.id).unwrap();
    decoder_open(s.id, Writer::default().u32(tag::CAPACITY, 16)).unwrap();
    let _ = decoder_step(s.id, Writer::default().u32s(tag::PROMPT, &[1, 2])).unwrap();

    // Free drops both model and open decoder, returning live bytes to 0 once
    // the local Session clone is also dropped.
    let id = s.id;
    drop(s);
    session::try_free(id).unwrap();
    let (_, live_after_free) = session::memory_ceiling().unwrap();
    assert_eq!(live_after_free, 0);
    assert!(decoder_len(id).is_err());
}

#[test]
fn decoder_open_is_refused_under_critical_pressure_and_busy_lock_returns_ebusy() {
    use crate::engine::admit;
    use ojas_device::MemoryPressure;

    let err = admit(crate::OP_DECODER_OPEN, MemoryPressure::Critical).unwrap_err();
    assert!(err.starts_with("ojas:E_PRESSURE: "), "{err}");
    for op in [
        crate::OP_DECODER_CLOSE,
        crate::OP_DECODER_LEN,
        crate::OP_DECODER_TRUNCATE,
        crate::OP_DECODER_RESET,
    ] {
        admit(op, MemoryPressure::Critical).unwrap();
    }

    let (_g, _dir) = fresh();
    let s = load_exact("model.safetensors").unwrap();
    let (release, handle) = s.hold();
    let err = decoder_open(s.id, Writer::default()).unwrap_err();
    assert!(err.starts_with("ojas:E_BUSY:"), "{err}");
    release.send(()).unwrap();
    handle.join().unwrap();
}
