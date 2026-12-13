#![cfg(feature = "hf-tokenizers")]

use std::path::Path;

use ojas_data::{
    bytes_to_unicode, check_gpt2_pre_tokenizer, load_hf_gpt2_dir, load_hf_tokenizer_json,
    load_hf_tokenizer_json_bytes, HF_TEXT_CAP,
};

/// Build a Qwen3.5-compatible `tokenizer.json` fixture:
/// - `normalizer`: `NFC`
/// - `pre_tokenizer`: `Sequence([Split(Qwen regex), ByteLevel(use_regex=false)])`
/// - `model`: `BPE` with full 256-byte alphabet + merges (`he`, `ll`, `llo`, `hello`)
/// - `added_tokens`: `<|endoftext|>` (151643), `<|im_start|>` (151644), `<|im_end|>` (151645)
/// - `decoder`: `ByteLevel`
fn qwen35_fixture_json(with_post_processor: bool) -> String {
    let mut vocab_entries = Vec::with_capacity(264);
    for (byte, ch) in bytes_to_unicode().iter().enumerate() {
        let piece = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            other => other.to_string(),
        };
        vocab_entries.push(format!("\"{piece}\":{byte}"));
    }
    vocab_entries.push("\"he\":256".to_string());
    vocab_entries.push("\"ll\":257".to_string());
    vocab_entries.push("\"llo\":258".to_string());
    vocab_entries.push("\"hello\":259".to_string());

    let post_processor = if with_post_processor {
        r#"{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|im_start|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|im_end|>","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|im_start|>":{"id":"<|im_start|>","ids":[261],"tokens":["<|im_start|>"]},"<|im_end|>":{"id":"<|im_end|>","ids":[262],"tokens":["<|im_end|>"]}}}"#
    } else {
        "null"
    };

    format!(
        r#"{{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {{"id": 260, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 261, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 262, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
  ],
  "normalizer": {{"type": "NFC"}},
  "pre_tokenizer": {{
    "type": "Sequence",
    "pretokenizers": [
      {{
        "type": "Split",
        "pattern": {{"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|\\p{{N}}| ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}},
        "behavior": "Isolated",
        "invert": false
      }},
      {{
        "type": "ByteLevel",
        "add_prefix_space": false,
        "trim_offsets": false,
        "use_regex": false
      }}
    ]
  }},
  "post_processor": {post_processor},
  "decoder": {{
    "type": "ByteLevel",
    "add_prefix_space": true,
    "trim_offsets": true,
    "use_regex": true
  }},
  "model": {{
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "continuing_subword_prefix": "",
    "end_of_word_suffix": "",
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": false,
    "vocab": {{{vocab}}},
    "merges": [["h", "e"], ["l", "l"], ["ll", "o"], ["he", "llo"]]
  }}
}}"#,
        vocab = vocab_entries.join(",")
    )
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ojas-hf-tok-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn qwen35_tokenizer_json_handles_nfc_merges_digits_and_special_tokens() {
    let dir = tmp_dir("qwen35");
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, qwen35_fixture_json(false)).unwrap();

    // Legacy GPT-2 pre-tokenizer check still refuses Qwen3.5 and directs to load_hf_tokenizer_json.
    let err = check_gpt2_pre_tokenizer(&tok_path).unwrap_err().to_string();
    assert!(err.contains("Sequence of [Split, ByteLevel]"), "{err}");
    assert!(err.contains("load_hf_tokenizer_json"), "{err}");

    let tok = load_hf_tokenizer_json(&tok_path).unwrap();
    assert_eq!(tok.piece_id("<|endoftext|>"), Some(260));
    assert_eq!(tok.piece_id("<|im_start|>"), Some(261));
    assert_eq!(tok.piece_id("<|im_end|>"), Some(262));
    assert_eq!(tok.piece_id("hello"), Some(259));

    // Chat prompt with inline special tokens + BPE merge + Qwen single-digit split.
    let prompt = "<|im_start|>hello 42<|im_end|><|endoftext|>";
    let ids = tok.encode(prompt, false).unwrap();
    assert_eq!(
        ids,
        vec![
            261,             // <|im_start|>
            259,             // "hello"
            u32::from(b' '), // " "
            u32::from(b'4'), // "4" (Qwen splits digits individually)
            u32::from(b'2'), // "2"
            262,             // <|im_end|>
            260,             // <|endoftext|>
        ]
    );
    assert_eq!(tok.decode(&ids, false).unwrap(), prompt);
    assert_eq!(tok.decode(&ids, true).unwrap(), "hello 42");

    // NFC normalization: decomposed "e\u{0301}" (NFD) matches composed "\u{00e9}" (NFC).
    let nfc_ids = tok.encode("caf\u{00e9}", false).unwrap();
    let nfd_ids = tok.encode("cafe\u{0301}", false).unwrap();
    assert_eq!(nfc_ids, nfd_ids);
    assert_eq!(tok.decode(&nfd_ids, false).unwrap(), "caf\u{00e9}");

    // Incomplete UTF-8 byte sequence (first byte of 'é' = 0xC3): strict decode refuses, lossy emits U+FFFD.
    let cut = vec![259, 0xC3];
    let err = tok.decode(&cut, false).unwrap_err().to_string();
    assert!(err.contains("utf-8"), "{err}");
    assert_eq!(tok.decode_lossy(&cut, false).unwrap(), "hello\u{FFFD}");

    // Out-of-vocabulary token ID is refused.
    let err = tok.decode(&[999_999], false).unwrap_err().to_string();
    assert!(err.contains("outside the vocabulary"), "{err}");

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn add_special_tokens_flag_applies_post_processor_template() {
    let tok = load_hf_tokenizer_json_bytes(qwen35_fixture_json(true).as_bytes()).unwrap();
    let plain = tok.encode("hello", false).unwrap();
    assert_eq!(plain, vec![259]);
    let wrapped = tok.encode("hello", true).unwrap();
    assert_eq!(wrapped, vec![261, 259, 262]);
    assert_eq!(
        tok.decode(&wrapped, false).unwrap(),
        "<|im_start|>hello<|im_end|>"
    );
    assert_eq!(tok.decode(&wrapped, true).unwrap(), "hello");
}

#[test]
fn hf_tokenizer_enforces_nofollow_and_size_cap() {
    let dir = tmp_dir("safety");
    let real = dir.join("real.json");
    std::fs::write(&real, qwen35_fixture_json(false)).unwrap();
    let link = dir.join("tokenizer.json");
    std::os::unix::fs::symlink(&real, &link).unwrap();

    // Symlink must be refused by O_NOFOLLOW.
    let err = load_hf_tokenizer_json(&link).unwrap_err().to_string();
    assert!(!err.is_empty());

    // Oversized file (> 32 MiB HF_TEXT_CAP) must be refused before reading.
    let big = dir.join("big.json");
    std::fs::File::create(&big)
        .unwrap()
        .set_len(HF_TEXT_CAP + 1)
        .unwrap();
    let err = load_hf_tokenizer_json(&big).unwrap_err().to_string();
    assert!(err.contains("exceeds"), "{err}");

    // Legacy load_hf_gpt2_dir on a directory with a non-GPT-2 tokenizer.json fails clearly.
    let qdir = dir.join("qwen_model");
    std::fs::create_dir(&qdir).unwrap();
    std::fs::write(qdir.join("tokenizer.json"), qwen35_fixture_json(false)).unwrap();
    std::fs::write(qdir.join("vocab.json"), r#"{"a":0}"#).unwrap();
    std::fs::write(qdir.join("merges.txt"), "#version: 0.2\n").unwrap();
    let err = load_hf_gpt2_dir(&qdir).unwrap_err().to_string();
    assert!(err.contains("Sequence of [Split, ByteLevel]"), "{err}");
    assert!(err.contains("load_hf_tokenizer_json"), "{err}");

    let _ = std::fs::remove_dir_all(dir);
}

/// Loads real Qwen3.5 `tokenizer.json` files from the local Hugging Face cache
/// when present and verifies NFC normalization and special token round-trips.
#[test]
#[ignore = "loads real Qwen3.5 tokenizer.json (12 MB) from local Hugging Face cache; run with --ignored"]
fn real_qwen35_tokenizer_json_loads_and_round_trips() {
    let home = std::env::var_os("HOME").expect("no HOME");
    let hub = Path::new(&home).join(".cache/huggingface/hub");
    let mut found = 0;
    for model in std::fs::read_dir(&hub).unwrap().flatten() {
        let name = model.file_name().to_string_lossy().into_owned();
        if !name.starts_with("models--Qwen--Qwen3.5") {
            continue;
        }
        let Ok(snaps) = std::fs::read_dir(model.path().join("snapshots")) else {
            continue;
        };
        for snap in snaps.flatten() {
            let file = snap.path().join("tokenizer.json");
            if !file.exists() {
                continue;
            }
            let tok = load_hf_tokenizer_json(&file).unwrap();
            let im_start = tok
                .piece_id("<|im_start|>")
                .expect("<|im_start|> token present");
            let im_end = tok
                .piece_id("<|im_end|>")
                .expect("<|im_end|> token present");
            let prompt = "<|im_start|>user\nHello café 2026<|im_end|>\n";
            let ids = tok.encode(prompt, false).unwrap();
            assert_eq!(ids.first().copied(), Some(im_start));
            assert!(ids.contains(&im_end));
            assert_eq!(tok.decode(&ids, false).unwrap(), prompt);
            // NFC normalization check.
            assert_eq!(
                tok.encode("caf\u{00e9}", false).unwrap(),
                tok.encode("cafe\u{0301}", false).unwrap()
            );
            found += 1;
        }
    }
    assert!(
        found > 0,
        "no Qwen3.5 tokenizer.json under {}",
        hub.display()
    );
}
