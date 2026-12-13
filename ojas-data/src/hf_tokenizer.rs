//! Hugging Face `tokenizer.json` adapter backed by the pure-Rust `tokenizers`
//! crate (`fancy-regex`, no C/C++ build dependencies, no network/Hub access).
//!
//! Enabled behind the `hf-tokenizers` Cargo feature so `ojas-data` stays free
//! of third-party dependencies by default.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::bpe::{refuse_decode_len, refuse_encode_len, HF_TEXT_CAP};
use crate::error::DataError;

/// A Hugging Face tokenizer loaded from a local `tokenizer.json` file.
///
/// Supports full `tokenizer.json` pipelines: normalizers (such as NFC),
/// pre-tokenizers (such as Qwen3.5's `Sequence([Split, ByteLevel])`), BPE /
/// WordPiece / Unigram models, added/special tokens, post-processors, and
/// decoders.
#[derive(Clone, Debug)]
pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
}

/// Load a Hugging Face `tokenizer.json` from `path`.
///
/// Opens `path` with `O_NOFOLLOW` ([`ojas_io::open_nofollow`], refusing
/// symlinks and non-regular files) and enforces [`HF_TEXT_CAP`] (32 MiB)
/// before and during reading.
pub fn load_hf_tokenizer_json(path: &Path) -> Result<HfTokenizer, DataError> {
    let shown = path.display().to_string();
    let file = ojas_io::open_nofollow(path).map_err(|e| DataError::new(format!("{shown}: {e}")))?;
    load_hf_tokenizer_json_file(file, &shown)
}

/// Load a Hugging Face `tokenizer.json` from an already-opened regular `file`
/// (such as one opened with `O_NOFOLLOW` and identity-checked by `ojas-capi`),
/// enforcing [`HF_TEXT_CAP`] (32 MiB) before and during reading.
pub fn load_hf_tokenizer_json_file(file: File, shown: &str) -> Result<HfTokenizer, DataError> {
    let meta = file
        .metadata()
        .map_err(|e| DataError::new(format!("{shown}: {e}")))?;
    if !meta.is_file() {
        return Err(DataError::new(format!(
            "{shown}: tokenizer.json is not a regular file"
        )));
    }
    let len = meta.len();
    if len > HF_TEXT_CAP {
        return Err(DataError::new(format!(
            "{shown}: {len} bytes exceeds {HF_TEXT_CAP} byte cap"
        )));
    }
    let mut limited = file.take(HF_TEXT_CAP.saturating_add(1));
    let mut bytes = Vec::with_capacity(usize::try_from(len).unwrap_or(0));
    limited
        .read_to_end(&mut bytes)
        .map_err(|e| DataError::new(format!("{shown}: {e}")))?;
    if bytes.len() as u64 > HF_TEXT_CAP {
        return Err(DataError::new(format!(
            "{shown}: exceeds {HF_TEXT_CAP} byte cap"
        )));
    }
    load_hf_tokenizer_json_bytes(&bytes).map_err(|e| DataError::new(format!("{shown}: {e}")))
}

/// Parse a Hugging Face `tokenizer.json` payload from in-memory `bytes`,
/// enforcing [`HF_TEXT_CAP`] (32 MiB).
pub fn load_hf_tokenizer_json_bytes(bytes: &[u8]) -> Result<HfTokenizer, DataError> {
    if bytes.len() as u64 > HF_TEXT_CAP {
        return Err(DataError::new(format!(
            "{} bytes exceeds {HF_TEXT_CAP} byte cap",
            bytes.len()
        )));
    }
    let inner = tokenizers::Tokenizer::from_bytes(bytes)
        .map_err(|e| DataError::new(format!("invalid tokenizer.json: {e}")))?;
    Ok(HfTokenizer { inner })
}

impl HfTokenizer {
    /// Encode `text` into token IDs.
    ///
    /// Inline added/special tokens present in `text` (such as `<|im_start|>`
    /// and `<|endoftext|>`) are matched according to the tokenizer's added
    /// vocabulary. When `add_special_tokens` is `true`, the tokenizer's
    /// post-processor also adds configured template tokens (such as BOS/EOS).
    ///
    /// Refuses `text` longer than [`HF_TEXT_CAP`].
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, DataError> {
        refuse_encode_len(text)?;
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| DataError::new(format!("encode failed: {e}")))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Decode token `ids` into UTF-8 text.
    ///
    /// Every id must exist in the vocabulary. When `skip_special_tokens` is
    /// `true`, special tokens are omitted from the decoded text. Refuses
    /// outputs exceeding [`HF_TEXT_CAP`] and refuses invalid UTF-8 byte
    /// sequences (use [`Self::decode_lossy`] to replace incomplete sequences
    /// with U+FFFD).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, DataError> {
        let piece_has_replacement = self.validate_ids_and_check_replacement(ids)?;
        let decoded = self
            .inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| DataError::new(format!("decode failed: {e}")))?;
        refuse_decode_len(decoded.len())?;
        if !piece_has_replacement && decoded.contains('\u{FFFD}') {
            return Err(DataError::new(
                "decoded bytes are not valid utf-8 (use decode_lossy for incomplete sequences)",
            ));
        }
        Ok(decoded)
    }

    /// Decode token `ids` into UTF-8 text, replacing invalid UTF-8 byte
    /// sequences with U+FFFD.
    ///
    /// Every id must exist in the vocabulary. When `skip_special_tokens` is
    /// `true`, special tokens are omitted from the decoded text. Refuses
    /// outputs exceeding [`HF_TEXT_CAP`].
    pub fn decode_lossy(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, DataError> {
        let _ = self.validate_ids_and_check_replacement(ids)?;
        let decoded = self
            .inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| DataError::new(format!("decode failed: {e}")))?;
        refuse_decode_len(decoded.len())?;
        Ok(decoded)
    }

    /// Return the token ID for a single vocabulary piece or added/special token
    /// (such as `<|im_start|>` or `<|endoftext|>`).
    pub fn piece_id(&self, piece: &str) -> Option<u32> {
        self.inner.token_to_id(piece)
    }

    /// Total vocabulary size including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Ensure every id is in the vocabulary, bound worst-case decoded length
    /// against `HF_TEXT_CAP`, and report whether any piece literally carries
    /// U+FFFD (or its GPT-2 byte-level UTF-8 encoding `ï¿½` = EF BF BD).
    fn validate_ids_and_check_replacement(&self, ids: &[u32]) -> Result<bool, DataError> {
        let mut piece_has_replacement = false;
        let mut est_bytes: usize = 0;
        for &id in ids {
            let Some(tok) = self.inner.id_to_token(id) else {
                return Err(DataError::new(format!(
                    "token id {id} is outside the vocabulary (size {})",
                    self.vocab_size()
                )));
            };
            if tok.contains('\u{FFFD}') || tok.contains("ï¿½") {
                piece_has_replacement = true;
            }
            // In byte-level BPE each byte is 1-2 UTF-8 bytes in the token
            // string, so `tok.len()` is a safe upper bound on decoded bytes
            // except when an added token expands; we still re-check
            // `refuse_decode_len(decoded.len())` after decoding.
            est_bytes = est_bytes.saturating_add(tok.len());
            if est_bytes as u64 > HF_TEXT_CAP.saturating_mul(2) {
                return Err(DataError::new(format!(
                    "decode output exceeds {HF_TEXT_CAP} byte cap"
                )));
            }
        }
        Ok(piece_has_replacement)
    }
}
