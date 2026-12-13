//! TOKENIZER and TOKENIZE: GPT-2 byte-level BPE or Hugging Face
//! `tokenizer.json`, held by the session.
//!
//! TOKENIZER loads either a Hugging Face `tokenizer.json` (`tag::TOKENIZER_JSON`)
//! or a legacy GPT-2 `vocab.json` and `merges.txt` pair (`tag::VOCAB_JSON` +
//! `tag::MERGES_TXT`) from under the model root (each opened with `O_NOFOLLOW`
//! and capped at [`ojas_data::HF_TEXT_CAP`]). When loading the legacy pair, if
//! a sibling `tokenizer.json` sits beside `vocab.json` under the model root,
//! it is validated with [`ojas_data::check_gpt2_pre_tokenizer_file`] so
//! non-GPT-2 models fail clearly instead of silently producing wrong IDs.
//!
//! TOKENIZE encodes text ([`TOKENIZE_ENCODE`] or [`TOKENIZE_ENCODE_SPECIAL`]),
//! decodes ids ([`TOKENIZE_DECODE`], [`TOKENIZE_DECODE_LOSSY`],
//! [`TOKENIZE_DECODE_SKIP_SPECIAL`], [`TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY`]),
//! or looks up the id of one vocabulary piece such as `<|endoftext|>` or
//! `<|im_start|>` ([`TOKENIZE_PIECE_ID`]).

use crate::gate::Check;
use crate::load::{confirm_open_identity, Verified};
use crate::model::SessionTokenizer;
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

pub const TOKENIZE_ENCODE: u32 = 1;
pub const TOKENIZE_DECODE: u32 = 2;
pub const TOKENIZE_DECODE_LOSSY: u32 = 3;
pub const TOKENIZE_PIECE_ID: u32 = 4;
pub const TOKENIZE_ENCODE_SPECIAL: u32 = 5;
pub const TOKENIZE_DECODE_SKIP_SPECIAL: u32 = 6;
pub const TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY: u32 = 7;

/// Check whether a sibling `tokenizer.json` exists beside `vocab` under the
/// model root; if present, open it with `O_NOFOLLOW`, confirm identity under
/// the root, and verify it matches GPT-2's pre-tokenizer/normalizer contract.
fn check_sibling_tokenizer_json(vocab: &Verified) -> Result<(), String> {
    let Some(parent) = vocab.path.parent() else {
        return Ok(());
    };
    let sibling = parent.join("tokenizer.json");
    match std::fs::symlink_metadata(&sibling) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            return Err(format!(
                "tokenizer: sibling tokenizer.json ({}): {e}",
                sibling.display()
            ));
        }
    }
    let root = session::root()?;
    let file = ojas_io::open_nofollow(&sibling)
        .map_err(|e| format!("tokenizer: sibling tokenizer.json: {}", e.detail()))?;
    confirm_open_identity(&file, &sibling, &root)
        .map_err(|e| format!("tokenizer: sibling tokenizer.json: {e}"))?;
    let shown = sibling.to_string_lossy();
    ojas_data::check_gpt2_pre_tokenizer_file(file, &shown)
        .map_err(|e| format!("tokenizer: {}", e.detail()))
}

/// TOKENIZER: `id: u64`, then either `{tokenizer_json}` or
/// `{vocab_json, merges_txt}`. Replaces the session's tokenizer only once the
/// new one has loaded and the call is still not cancelled. The cancel check
/// runs before the files are opened, before the parse and after it; a cancel
/// during the parse takes effect when it returns and installs nothing.
pub fn load_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let f = Fields::read(
        &mut r,
        &[
            field(tag::VOCAB_JSON, Kind::Str),
            field(tag::MERGES_TXT, Kind::Str),
            field(tag::TOKENIZER_JSON, Kind::Str),
        ],
    )?;
    r.finish()?;
    let session = session::require(id)?;

    if let Some(tok_path) = f.str(tag::TOKENIZER_JSON) {
        if f.str(tag::VOCAB_JSON).is_some() || f.str(tag::MERGES_TXT).is_some() {
            return Err(
                "tokenizer: shape: pass either tokenizer_json or vocab_json and merges_txt, not both"
                    .to_string(),
            );
        }
        #[cfg(not(feature = "hf-tokenizers"))]
        {
            let _ = tok_path;
            return Err("tokenizer: tokenizer_json requires the hf-tokenizers feature".to_string());
        }
        #[cfg(feature = "hf-tokenizers")]
        {
            let verified = Verified::open(tok_path)?;
            let shown = verified.path.to_string_lossy().into_owned();
            let mut state = session.lock_state()?;
            check()?;
            let tok = ojas_data::load_hf_tokenizer_json_file(verified.file, &shown)
                .map_err(|e| format!("tokenizer: {}", e.detail()))?;
            // A cancel that landed during the parse installs nothing and keeps
            // the session's earlier tokenizer.
            check()?;
            state.tokenizer = Some(SessionTokenizer::Hf(Box::new(tok)));
            return Ok(());
        }
    }

    let vocab = Verified::open(required(f.str(tag::VOCAB_JSON), tag::VOCAB_JSON)?)?;
    let merges = Verified::open(required(f.str(tag::MERGES_TXT), tag::MERGES_TXT)?)?;
    check_sibling_tokenizer_json(&vocab)?;
    let mut state = session.lock_state()?;
    check()?;
    let bpe = ojas_data::load_hf_gpt2(&vocab.fd_path(), &merges.fd_path())
        .map_err(|e| format!("tokenizer: {}", merges.explain(&vocab.explain(e.detail()))))?;
    // A cancel that landed during the parse installs nothing and keeps the
    // session's earlier tokenizer.
    check()?;
    state.tokenizer = Some(SessionTokenizer::Gpt2(Box::new(bpe)));
    Ok(())
}

/// TOKENIZE: `id: u64, mode: u32`, then UTF-8 text ([`TOKENIZE_ENCODE`],
/// [`TOKENIZE_ENCODE_SPECIAL`], returning `u32` ids), `u32` ids
/// ([`TOKENIZE_DECODE`], [`TOKENIZE_DECODE_LOSSY`],
/// [`TOKENIZE_DECODE_SKIP_SPECIAL`], [`TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY`],
/// returning UTF-8), or one vocabulary piece as UTF-8 ([`TOKENIZE_PIECE_ID`],
/// returning its `u32` id; a piece the vocabulary does not hold is an error).
pub fn tokenize_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let mode = r.u32()?;
    let session = session::require(id)?;
    let state = session.lock_state()?;
    let tok = state
        .tokenizer
        .as_ref()
        .ok_or_else(|| "tokenize: no tokenizer is loaded on this model".to_string())?;
    match mode {
        TOKENIZE_ENCODE | TOKENIZE_ENCODE_SPECIAL => {
            let text = r.rest_str()?;
            let add_special = mode == TOKENIZE_ENCODE_SPECIAL;
            let ids = tok.encode(text, add_special)?;
            Ok(ids.iter().flat_map(|id| id.to_le_bytes()).collect())
        }
        TOKENIZE_DECODE
        | TOKENIZE_DECODE_LOSSY
        | TOKENIZE_DECODE_SKIP_SPECIAL
        | TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY => {
            let rest = r.rest();
            if !rest.len().is_multiple_of(4) {
                return Err("tokenize: shape: ids are not a whole number of u32".to_string());
            }
            let ids: Vec<u32> = rest
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            let lossy = matches!(
                mode,
                TOKENIZE_DECODE_LOSSY | TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY
            );
            let skip_special = matches!(
                mode,
                TOKENIZE_DECODE_SKIP_SPECIAL | TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY
            );
            let text = tok.decode(&ids, lossy, skip_special)?;
            Ok(text.into_bytes())
        }
        TOKENIZE_PIECE_ID => {
            let piece = r.rest_str()?;
            let id = tok.piece_id(piece).ok_or_else(|| {
                format!(
                    "tokenize: no vocabulary piece is the {}-byte text given",
                    piece.len()
                )
            })?;
            Ok(id.to_le_bytes().to_vec())
        }
        other => Err(format!("tokenize: shape: unknown mode {other}")),
    }
}
