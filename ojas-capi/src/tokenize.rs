//! TOKENIZER and TOKENIZE: the GPT-2 byte-level BPE of `ojas_data`, held by
//! the session.
//!
//! TOKENIZER loads a Hugging Face `vocab.json` and `merges.txt` from under
//! the root (each opened with `O_NOFOLLOW` and handed to
//! [`ojas_data::load_hf_gpt2`] by descriptor; that loader refuses a file over
//! [`ojas_data::HF_TEXT_CAP`] before reading it). TOKENIZE encodes text with
//! `encode_ordinary`, decodes ids with `decode_ordinary` (non-UTF-8 output is
//! an error) or `decode_ordinary_lossy` (each invalid sequence becomes
//! U+FFFD), or looks up the id of one vocabulary piece such as
//! `<|endoftext|>`. Encode refuses input text over the same cap. Both
//! decodes refuse more decoded bytes than that cap before allocating them;
//! the lossy one's U+FFFD replacements can then make its text longer.

use crate::gate::Check;
use crate::load::Verified;
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

pub const TOKENIZE_ENCODE: u32 = 1;
pub const TOKENIZE_DECODE: u32 = 2;
pub const TOKENIZE_DECODE_LOSSY: u32 = 3;
pub const TOKENIZE_PIECE_ID: u32 = 4;
pub const TOKENIZE_ENCODE_SPECIAL: u32 = 5;
pub const TOKENIZE_DECODE_SKIP_SPECIAL: u32 = 6;
pub const TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY: u32 = 7;

/// TOKENIZER: `id: u64`, then either `{tokenizer_json}` or
/// `{vocab_json, merges_txt}`. Replaces the session's tokenizer only once the
/// new one has loaded and the call is still not cancelled. The cancel check
/// runs before the files are opened, before the parse and after it; the
/// loader reads and parses in one call with no hook, so a cancel during it
/// takes effect when it returns.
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
                "shape: tokenizer_json cannot be combined with vocab_json or merges_txt"
                    .to_string(),
            );
        }
        let tok_file = Verified::open(tok_path)?;
        let mut state = session.lock_state()?;
        check()?;
        let bpe = ojas_data::load_hf_tokenizer_json(&tok_file.fd_path())
            .map_err(|e| format!("tokenizer: {}", tok_file.explain(e.detail())))?;
        check()?;
        state.tokenizer = Some(bpe);
        Ok(())
    } else {
        let vocab = Verified::open(required(f.str(tag::VOCAB_JSON), tag::VOCAB_JSON)?)?;
        let merges = Verified::open(required(f.str(tag::MERGES_TXT), tag::MERGES_TXT)?)?;
        let mut state = session.lock_state()?;
        check()?;
        let bpe = ojas_data::load_hf_gpt2(&vocab.fd_path(), &merges.fd_path())
            .map_err(|e| format!("tokenizer: {}", merges.explain(&vocab.explain(e.detail()))))?;
        // A cancel that landed during the parse installs nothing and keeps the
        // session's earlier tokenizer.
        check()?;
        state.tokenizer = Some(bpe);
        Ok(())
    }
}

/// TOKENIZE: `id: u64, mode: u32`, then UTF-8 text ([`TOKENIZE_ENCODE`] or
/// [`TOKENIZE_ENCODE_SPECIAL`], returns `u32` ids), `u32` ids
/// ([`TOKENIZE_DECODE`], [`TOKENIZE_DECODE_LOSSY`],
/// [`TOKENIZE_DECODE_SKIP_SPECIAL`], [`TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY`],
/// return UTF-8), or one vocabulary piece as UTF-8 ([`TOKENIZE_PIECE_ID`],
/// returns its `u32` id; a piece the vocabulary does not hold is an error).
pub fn tokenize_request(bytes: &[u8], mut check: Check) -> Result<Vec<u8>, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let mode = r.u32()?;
    let session = session::require(id)?;
    let state = session.lock_state()?;
    let bpe = state
        .tokenizer
        .as_ref()
        .ok_or_else(|| "tokenize: no tokenizer is loaded on this model".to_string())?;
    let show = |e: ojas_data::DataError| format!("tokenize: {}", e.detail());
    match mode {
        TOKENIZE_ENCODE | TOKENIZE_ENCODE_SPECIAL => {
            let text = r.rest_str()?;
            let ids = if mode == TOKENIZE_ENCODE {
                bpe.encode_ordinary(text)
            } else {
                bpe.encode_with_special(text)
            }
            .map_err(show)?;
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
            let text = match mode {
                TOKENIZE_DECODE => bpe.decode_with_special(&ids, false),
                TOKENIZE_DECODE_LOSSY => bpe.decode_with_special_lossy(&ids, false),
                TOKENIZE_DECODE_SKIP_SPECIAL => bpe.decode_with_special(&ids, true),
                TOKENIZE_DECODE_SKIP_SPECIAL_LOSSY => bpe.decode_with_special_lossy(&ids, true),
                _ => unreachable!(),
            };
            Ok(text.map_err(show)?.into_bytes())
        }
        TOKENIZE_PIECE_ID => {
            let piece = r.rest_str()?;
            let id = bpe.piece_id(piece).ok_or_else(|| {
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
