//! Byte-pair encoder.
//!
//! [`fixture_bpe`] round-trips a hand-written vocabulary. It does not use
//! tiktoken ranks.
//!
//! [`load_hf_gpt2`] reads a Hugging Face `vocab.json` and `merges.txt`;
//! [`load_hf_gpt2_dir`] reads them from a model directory and, when the
//! directory has a `tokenizer.json`, refuses a tokenizer whose pre-tokenizer
//! is not GPT-2's ([`check_gpt2_pre_tokenizer`]).
//! [`Bpe::encode_ordinary`] applies the GPT-2 regex split, the byte alphabet,
//! then those merges. Twenty strings match tiktoken 0.12.0 `encode_ordinary`
//! ([`TIKTOKEN_GPT2_BYTE_IDENTITY`]). That is not a million-line check.
//!
//! [`bytes_to_unicode`] is the GPT-2 byte alphabet (a fixed bijection from
//! bytes to Unicode scalars). It is not a merge table and it does not encode text.

use crate::error::DataError;
use crate::gpt2_class::{is_letter, is_number, is_o200k_lower, is_o200k_upper, is_space};
use crate::nfc::nfc_normalize;
use ojas_io::{parse_json_with, JsonLimits, JsonValue};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::OnceLock;

/// Byte-identity of [`Bpe::encode_ordinary`] with tiktoken `gpt2` `encode_ordinary`.
///
/// The twenty strings in the encoder test match tiktoken 0.12.0
/// `Encoding.encode_ordinary` using the gpt2 pattern (`r50k_pat_str`) and the
/// ranks in Hugging Face's `vocab.json`. The system `python3` does not
/// import tiktoken; the original check used the Step-Audio-EditX virtualenv
/// (tiktoken 0.12.0) and did not download vocab files. The test now runs
/// against the vendored `testdata/gpt2` (MIT; source and SHA-256 in its
/// README) and fails rather than skips when that table is missing. This is
/// not a million-line check.
pub const TIKTOKEN_GPT2_BYTE_IDENTITY: &str = "verified-20-strings";

/// GPT-2's end-of-text piece; [`Bpe::piece_id`] gives its id (50256 in
/// GPT-2's `vocab.json`). [`Bpe::encode_ordinary`] encodes this text as
/// ordinary text, never as that id.
pub const ENDOFTEXT: &str = "<|endoftext|>";

/// Normalization applied before pre-tokenization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Normalizer {
    #[default]
    None,
    Nfc,
}

/// Verified hand-coded regex pre-tokenizer families.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PreTokenizer {
    #[default]
    Gpt2,
    Qwen2,
    Llama3,
    O200k,
}

/// An entry from `tokenizer.json`'s `added_tokens` array.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AddedToken {
    id: u32,
    content: String,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    #[allow(dead_code)]
    normalized: bool,
    special: bool,
}

#[derive(Clone, Debug)]
/// Struct `Bpe`.
pub struct Bpe {
    tokens: Vec<Option<String>>,
    encoder: BTreeMap<String, u32>,
    /// `(left, right) -> (rank, merged id)`. Lower rank merges first.
    merges: PairMap,
    /// For each byte, the id of the one-character piece that is its
    /// [`bytes_to_unicode`] character, so [`Bpe::encode_ordinary`] does not
    /// look pieces up by text. `None` when the vocabulary has no such piece.
    byte_ids: [Option<u32>; 256],
    /// Every piece through the inverse byte alphabet, concatenated.
    piece_bytes: Vec<u8>,
    /// Per token, its range of `piece_bytes`, or `None` when its text has a
    /// character outside the byte alphabet.
    byte_spans: Vec<Option<(usize, usize)>>,
    normalizer: Normalizer,
    pre_tokenizer: PreTokenizer,
    ignore_merges: bool,
    added_tokens: Vec<AddedToken>,
    /// Indices into `added_tokens` bucketed by first UTF-8 byte, sorted by
    /// `content.len()` descending for leftmost-longest matching.
    added_by_first_byte: Box<[Vec<usize>; 256]>,
    /// Token id -> index into `added_tokens`.
    added_by_id: HashMap<u32, usize>,
}

/// `pair_key(left, right) -> (rank, merged id)`.
type PairMap = HashMap<u64, (u32, u32), BuildHasherDefault<PairHasher>>;

fn pair_key(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

/// Hasher for [`PairMap`] keys: one multiply, then the high half folded into
/// the low half, which picks the bucket. The table's keys come from the
/// vocabulary file, never from encoded text, so input text cannot shape the
/// table; it only chooses which pairs are looked up.
#[derive(Default)]
struct PairHasher(u64);

impl Hasher for PairHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, v: u64) {
        let h = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// Merge working buffers, reused across the pre-tokens of one encode.
#[derive(Default)]
struct MergeScratch {
    ids: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    alive: Vec<bool>,
    /// `(rank, left position)`, lowest first. An entry goes stale when its
    /// pair changes; [`Bpe::merge_into`] checks each one when it pops it.
    heap: BinaryHeap<Reverse<(u32, u32)>>,
}

/// Struct `BpeBuilder`.
pub struct BpeBuilder {
    tokens: BTreeMap<u32, String>,
    merges: Vec<(u32, u32, u32, u32)>,
}

impl BpeBuilder {
    /// Creates a new instance.
    pub fn new() -> Self {
        Self {
            tokens: BTreeMap::new(),
            merges: Vec::new(),
        }
    }

    /// Executes or returns token.
    pub fn token(mut self, id: u32, piece: &str) -> Result<Self, DataError> {
        if piece.is_empty() {
            return Err(DataError::new("empty BPE piece"));
        }
        if self.tokens.insert(id, piece.to_string()).is_some() {
            return Err(DataError::new(format!("duplicate token id {id}")));
        }
        Ok(self)
    }

    /// `merged` must already be a token whose text is `left` concatenated with `right`.
    /// `rank` is this fixture's order. It is not a tiktoken rank.
    pub fn merge(
        mut self,
        left: u32,
        right: u32,
        rank: u32,
        merged: u32,
    ) -> Result<Self, DataError> {
        self.merges.push((left, right, rank, merged));
        Ok(self)
    }

    /// Executes or returns build.
    pub fn build(self) -> Result<Bpe, DataError> {
        if self.tokens.is_empty() {
            return Err(DataError::new("BPE vocabulary is empty"));
        }
        let mut tokens = Vec::new();
        for (i, (id, piece)) in self.tokens.iter().enumerate() {
            if *id != i as u32 {
                return Err(DataError::new(format!(
                    "token ids must be 0..n without holes, missing {i}"
                )));
            }
            tokens.push(piece.clone());
        }
        let mut encoder = BTreeMap::new();
        for (id, piece) in tokens.iter().enumerate() {
            if encoder.insert(piece.clone(), id as u32).is_some() {
                return Err(DataError::new(format!("duplicate piece {piece:?}")));
            }
        }
        let mut merges = PairMap::default();
        for (left, right, rank, merged) in self.merges {
            let l = tokens.get(left as usize).ok_or_else(|| {
                DataError::new(format!("merge left id {left} is not in the vocabulary"))
            })?;
            let r = tokens.get(right as usize).ok_or_else(|| {
                DataError::new(format!("merge right id {right} is not in the vocabulary"))
            })?;
            let m = tokens.get(merged as usize).ok_or_else(|| {
                DataError::new(format!("merge result id {merged} is not in the vocabulary"))
            })?;
            if *m != format!("{l}{r}") {
                return Err(DataError::new(format!(
                    "merge {left}+{right} -> {merged} text is {m:?}, not the concatenation"
                )));
            }
            if merges
                .insert(pair_key(left, right), (rank, merged))
                .is_some()
            {
                return Err(DataError::new(format!(
                    "duplicate merge pair ({left}, {right})"
                )));
            }
        }
        Ok(Bpe::assemble(tokens, encoder, merges))
    }
}

impl Default for BpeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Bpe {
    fn assemble(tokens: Vec<String>, encoder: BTreeMap<String, u32>, merges: PairMap) -> Bpe {
        Self::assemble_with_config(
            tokens.into_iter().map(Some).collect(),
            encoder,
            merges,
            Normalizer::None,
            PreTokenizer::Gpt2,
            false,
            Vec::new(),
        )
    }

    fn assemble_with_config(
        tokens: Vec<Option<String>>,
        encoder: BTreeMap<String, u32>,
        merges: PairMap,
        normalizer: Normalizer,
        pre_tokenizer: PreTokenizer,
        ignore_merges: bool,
        added_tokens: Vec<AddedToken>,
    ) -> Bpe {
        let mut byte_ids = [None; 256];
        let mut buf = [0u8; 4];
        for (slot, ch) in byte_ids.iter_mut().zip(bytes_to_unicode()) {
            *slot = encoder.get(&*ch.encode_utf8(&mut buf)).copied();
        }
        let mut inv = [None; 512];
        for (b, ch) in bytes_to_unicode().iter().enumerate() {
            inv[u32::from(*ch) as usize] = Some(b as u8);
        }
        let mut piece_bytes = Vec::new();
        let byte_spans = tokens
            .iter()
            .map(|slot| {
                let piece = slot.as_deref()?;
                let start = piece_bytes.len();
                for ch in piece.chars() {
                    let Some(b) = inv.get(u32::from(ch) as usize).copied().flatten() else {
                        piece_bytes.truncate(start);
                        return None;
                    };
                    piece_bytes.push(b);
                }
                Some((start, piece_bytes.len()))
            })
            .collect();
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); 256];
        let mut added_by_id = HashMap::with_capacity(added_tokens.len());
        for (idx, tok) in added_tokens.iter().enumerate() {
            added_by_id.insert(tok.id, idx);
            if let Some(&first) = tok.content.as_bytes().first() {
                buckets[first as usize].push(idx);
            }
        }
        for bucket in &mut buckets {
            bucket.sort_by(|&a, &b| {
                added_tokens[b]
                    .content
                    .len()
                    .cmp(&added_tokens[a].content.len())
                    .then_with(|| added_tokens[a].id.cmp(&added_tokens[b].id))
            });
        }
        let added_by_first_byte: Box<[Vec<usize>; 256]> = buckets
            .into_boxed_slice()
            .try_into()
            .expect("256 byte buckets");
        Bpe {
            tokens,
            encoder,
            merges,
            byte_ids,
            piece_bytes,
            byte_spans,
            normalizer,
            pre_tokenizer,
            ignore_merges,
            added_tokens,
            added_by_first_byte,
            added_by_id,
        }
    }

    /// Encode `text` by splitting into vocabulary characters, then applying
    /// merges from lowest rank, leftmost first among equal ranks. A character
    /// that is not a vocabulary piece is an error. This split is one Unicode
    /// scalar per piece. GPT-2 regex splitting is [`Self::encode_ordinary`].
    /// Cost is O(n log n) in the character count. `text` longer than
    /// `HF_TEXT_CAP` is refused: each character keeps a few words of
    /// bookkeeping, and the file loaders already stop at that size.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, DataError> {
        refuse_encode_len(text)?;
        let mut scratch = MergeScratch::default();
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            let piece: &str = ch.encode_utf8(&mut buf);
            let id = self
                .encoder
                .get(piece)
                .ok_or_else(|| DataError::new(format!("no vocabulary piece for {piece:?}")))?;
            scratch.ids.push(*id);
        }
        let mut out = Vec::with_capacity(scratch.ids.len());
        self.merge_into(&mut scratch, &mut out);
        Ok(out)
    }

    /// `(rank, merged id)` of the pair `left, right`.
    #[inline]
    fn merge(&self, left: u32, right: u32) -> Option<&(u32, u32)> {
        self.merges.get(&pair_key(left, right))
    }

    /// Merge `scratch.ids` and append the result to `out`. A doubly linked
    /// list over positions; a merge keeps the left node. Every pair is pushed
    /// on the heap when it forms, and an entry is used only if its position
    /// is alive, has a right neighbour, and that pair's rank is still the
    /// entry's, so the lowest-rank, leftmost live pair always merges next.
    /// Positions fit `u32` because input is capped at [`HF_TEXT_CAP`] bytes.
    fn merge_into(&self, scratch: &mut MergeScratch, out: &mut Vec<u32>) {
        let MergeScratch {
            ids,
            next,
            prev,
            alive,
            heap,
        } = scratch;
        let n = ids.len();
        if n < 2 {
            out.extend_from_slice(ids);
            return;
        }
        let end = n as u32;
        next.clear();
        next.extend(1..=end);
        prev.clear();
        prev.extend((0..end).map(|i| i.wrapping_sub(1)));
        alive.clear();
        alive.resize(n, true);
        heap.clear();
        for l in 0..n - 1 {
            if let Some(&(rank, _)) = self.merge(ids[l], ids[l + 1]) {
                heap.push(Reverse((rank, l as u32)));
            }
        }
        while let Some(Reverse((rank, l))) = heap.pop() {
            let l = l as usize;
            let r = next[l];
            if !alive[l] || r >= end {
                continue;
            }
            let r = r as usize;
            let Some(&(stored, merged)) = self.merge(ids[l], ids[r]) else {
                continue;
            };
            if stored != rank {
                continue;
            }
            ids[l] = merged;
            alive[r] = false;
            let after = next[r];
            next[l] = after;
            if after < end {
                prev[after as usize] = l as u32;
                if let Some(&(rank, _)) = self.merge(merged, ids[after as usize]) {
                    heap.push(Reverse((rank, l as u32)));
                }
            }
            let before = prev[l];
            if before < end {
                if let Some(&(rank, _)) = self.merge(ids[before as usize], merged) {
                    heap.push(Reverse((rank, before)));
                }
            }
        }
        out.extend(
            ids.iter()
                .zip(alive.iter())
                .filter_map(|(&id, &live)| live.then_some(id)),
        );
    }

    /// The pieces of `ids` concatenated as written in the vocabulary. An id
    /// outside the vocabulary, or output over `HF_TEXT_CAP` bytes, is an
    /// error; the length is summed before anything is allocated.
    pub fn decode(&self, ids: &[u32]) -> Result<String, DataError> {
        let mut len = 0usize;
        for &id in ids {
            len = len.saturating_add(self.piece(id)?.len());
        }
        refuse_decode_len(len)?;
        let mut out = String::with_capacity(len);
        for &id in ids {
            out.push_str(self.piece(id)?);
        }
        Ok(out)
    }

    fn piece(&self, id: u32) -> Result<&str, DataError> {
        self.tokens
            .get(id as usize)
            .and_then(|o| o.as_deref())
            .ok_or_else(|| DataError::new(format!("token id {id} is outside the vocabulary")))
    }

    /// The id of `piece`, spelled as the vocabulary spells it: a special
    /// token such as [`ENDOFTEXT`] as itself, other GPT-2 pieces in the byte
    /// alphabet (`" the"` is `"Ġthe"`). `None` when no piece is that text.
    pub fn piece_id(&self, piece: &str) -> Option<u32> {
        self.encoder.get(piece).copied()
    }

    /// Returns `true` if `id` is registered as a special added token.
    pub fn is_special_token(&self, id: u32) -> bool {
        self.added_by_id
            .get(&id)
            .is_some_and(|&idx| self.added_tokens[idx].special)
    }

    fn normalize<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match self.normalizer {
            Normalizer::None => Cow::Borrowed(text),
            Normalizer::Nfc => nfc_normalize(text),
        }
    }

    fn encode_ordinary_into(
        &self,
        text: &str,
        scratch: &mut MergeScratch,
        ids: &mut Vec<u32>,
    ) -> Result<(), DataError> {
        if text.is_empty() {
            return Ok(());
        }
        let normalized = self.normalize(text);
        let norm_ref: &str = &normalized;
        // Pre-token -> its ids' span in `cached`. Keys borrow `norm_ref`. Only
        // pieces up to CACHE_PIECE_BYTES are kept, and at most CACHE_ENTRIES
        // of them, so `cached` holds at most 4 Mi ids on any input. The map
        // keeps std's randomly keyed hasher: its keys are caller text.
        let mut cache: HashMap<&str, (u32, u32)> = HashMap::new();
        let mut cached: Vec<u32> = Vec::new();
        let mut mapped_piece = String::new();
        let mut i = 0;
        while let Some(end) = self.pre_tokenizer.next_piece_end(norm_ref, i) {
            let piece = &norm_ref[i..end];
            i = end;
            if let Some(&(at, len)) = cache.get(piece) {
                ids.extend_from_slice(&cached[at as usize..(at + len) as usize]);
                continue;
            }
            let start = ids.len();
            if self.ignore_merges {
                mapped_piece.clear();
                let map = bytes_to_unicode();
                for &b in piece.as_bytes() {
                    mapped_piece.push(map[b as usize]);
                }
                if let Some(&id) = self.encoder.get(&mapped_piece) {
                    ids.push(id);
                    if piece.len() <= CACHE_PIECE_BYTES && cache.len() < CACHE_ENTRIES {
                        let at = cached.len() as u32;
                        cached.push(id);
                        cache.insert(piece, (at, 1));
                    }
                    continue;
                }
            }
            scratch.ids.clear();
            for &b in piece.as_bytes() {
                let id = self.byte_ids[b as usize].ok_or_else(|| {
                    let piece = bytes_to_unicode()[b as usize].to_string();
                    DataError::new(format!("no vocabulary piece for {piece:?}"))
                })?;
                scratch.ids.push(id);
            }
            self.merge_into(scratch, ids);
            if piece.len() <= CACHE_PIECE_BYTES && cache.len() < CACHE_ENTRIES {
                let at = cached.len() as u32;
                cached.extend_from_slice(&ids[start..]);
                cache.insert(piece, (at, (ids.len() - start) as u32));
            }
        }
        Ok(())
    }

    /// Ordinary byte-level BPE encode: apply the configured normalizer and
    /// pre-tokenizer, map each piece's bytes through [`bytes_to_unicode`],
    /// then merge. Special tokens are encoded as ordinary text.
    ///
    /// One call reuses its merge buffers across pre-tokens and keeps a
    /// bounded cache of the pre-tokens it has already encoded (repeated words
    /// are not merged again); nothing is kept between calls.
    /// `bench/results/2026-10-08-bpe-throughput` has the measurements.
    ///
    /// Byte-identity with tiktoken is [`TIKTOKEN_GPT2_BYTE_IDENTITY`].
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, DataError> {
        refuse_encode_len(text)?;
        let mut scratch = MergeScratch::default();
        let mut ids = Vec::with_capacity(text.len() / 4);
        self.encode_ordinary_into(text, &mut scratch, &mut ids)?;
        Ok(ids)
    }

    /// Special-token-aware byte-level BPE encode.
    ///
    /// Matches `added_tokens` from `tokenizer.json` using leftmost-longest
    /// matching before normalization and pre-tokenization, emitting their
    /// token ids directly. Intervening text is normalized, pre-tokenized,
    /// and BPE-merged. When no `added_tokens` are present, this is identical
    /// to [`Self::encode_ordinary`].
    pub fn encode_with_special(&self, text: &str) -> Result<Vec<u32>, DataError> {
        refuse_encode_len(text)?;
        if self.added_tokens.is_empty() {
            return self.encode_ordinary(text);
        }
        let mut scratch = MergeScratch::default();
        let mut ids = Vec::with_capacity(text.len() / 4);
        let bytes = text.as_bytes();
        let mut seg_start = 0usize;
        let mut pos = 0usize;
        while pos < bytes.len() {
            let bucket = &self.added_by_first_byte[bytes[pos] as usize];
            let mut matched: Option<&AddedToken> = None;
            for &idx in bucket {
                let tok = &self.added_tokens[idx];
                if !text[pos..].starts_with(&tok.content) {
                    continue;
                }
                if tok.single_word {
                    let prev_word = text[..pos].chars().next_back().is_some_and(is_word_char);
                    let next_word = text[pos + tok.content.len()..]
                        .chars()
                        .next()
                        .is_some_and(is_word_char);
                    if prev_word || next_word {
                        continue;
                    }
                }
                matched = Some(tok);
                break;
            }
            if let Some(tok) = matched {
                let mut seg = &text[seg_start..pos];
                if tok.lstrip {
                    seg = seg.trim_end_matches(is_space);
                }
                self.encode_ordinary_into(seg, &mut scratch, &mut ids)?;
                ids.push(tok.id);
                pos += tok.content.len();
                if tok.rstrip {
                    let rest = &text[pos..];
                    let trimmed = rest.trim_start_matches(is_space);
                    pos += rest.len() - trimmed.len();
                }
                seg_start = pos;
            } else {
                let ch = text[pos..].chars().next().expect("pos < bytes.len()");
                pos += ch.len_utf8();
            }
        }
        if seg_start < text.len() {
            self.encode_ordinary_into(&text[seg_start..], &mut scratch, &mut ids)?;
        }
        Ok(ids)
    }

    /// The bytes [`Self::encode_ordinary`] read: each piece through the
    /// inverse byte alphabet, with no UTF-8 check, so ids that stop inside a
    /// character still decode. An id outside the vocabulary, a piece
    /// character outside the alphabet, or output over `HF_TEXT_CAP` bytes
    /// is an error; the length is summed before anything is allocated.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, DataError> {
        let mut len = 0usize;
        for &id in ids {
            let (start, end) = self.byte_span(id)?;
            len = len.saturating_add(end - start);
        }
        refuse_decode_len(len)?;
        let mut out = Vec::with_capacity(len);
        for &id in ids {
            let (start, end) = self.byte_span(id)?;
            out.extend_from_slice(&self.piece_bytes[start..end]);
        }
        Ok(out)
    }

    fn byte_span(&self, id: u32) -> Result<(usize, usize), DataError> {
        let piece = self.piece(id)?;
        self.byte_spans[id as usize].ok_or_else(|| {
            let map = bytes_to_unicode();
            let ch = piece
                .chars()
                .find(|c| !map.contains(c))
                .unwrap_or('\u{FFFD}');
            DataError::new(format!("token text has no GPT-2 byte for {ch:?}"))
        })
    }

    /// Invert [`Self::encode_ordinary`]: [`Self::decode_bytes`], then UTF-8.
    /// Bytes that are not UTF-8 are an error; [`Self::decode_ordinary_lossy`]
    /// shows them instead.
    pub fn decode_ordinary(&self, ids: &[u32]) -> Result<String, DataError> {
        String::from_utf8(self.decode_bytes(ids)?)
            .map_err(|e| DataError::new(format!("decoded bytes are not utf-8: {e}")))
    }

    /// [`Self::decode_bytes`] with each invalid UTF-8 sequence replaced by
    /// U+FFFD, for showing a generation that stopped inside a character. The
    /// byte cap applies before the replacement, which can make the text up
    /// to three times longer.
    pub fn decode_ordinary_lossy(&self, ids: &[u32]) -> Result<String, DataError> {
        let bytes = self.decode_bytes(ids)?;
        Ok(match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        })
    }

    fn decode_bytes_with_special(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<Vec<u8>, DataError> {
        let mut len = 0usize;
        for &id in ids {
            if let Some(&idx) = self.added_by_id.get(&id) {
                let tok = &self.added_tokens[idx];
                if !(skip_special_tokens && tok.special) {
                    len = len.saturating_add(tok.content.len());
                }
            } else {
                let (start, end) = self.byte_span(id)?;
                len = len.saturating_add(end - start);
            }
        }
        refuse_decode_len(len)?;
        let mut out = Vec::with_capacity(len);
        for &id in ids {
            if let Some(&idx) = self.added_by_id.get(&id) {
                let tok = &self.added_tokens[idx];
                if !(skip_special_tokens && tok.special) {
                    out.extend_from_slice(tok.content.as_bytes());
                }
            } else {
                let (start, end) = self.byte_span(id)?;
                out.extend_from_slice(&self.piece_bytes[start..end]);
            }
        }
        Ok(out)
    }

    /// Special-token-aware strict UTF-8 decode.
    ///
    /// Regular BPE tokens are decoded through the inverse byte alphabet;
    /// `added_tokens` are emitted as their literal UTF-8 content, or omitted
    /// when `skip_special_tokens` is `true` and the token is marked `special`.
    pub fn decode_with_special(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, DataError> {
        String::from_utf8(self.decode_bytes_with_special(ids, skip_special_tokens)?)
            .map_err(|e| DataError::new(format!("decoded bytes are not utf-8: {e}")))
    }

    /// Special-token-aware lossy UTF-8 decode, replacing invalid UTF-8
    /// sequences with U+FFFD.
    pub fn decode_with_special_lossy(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, DataError> {
        let bytes = self.decode_bytes_with_special(ids, skip_special_tokens)?;
        Ok(match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        })
    }

    fn from_ranked_pieces(
        pieces: Vec<String>,
        merges: Vec<(String, String)>,
    ) -> Result<Bpe, DataError> {
        if pieces.is_empty() {
            return Err(DataError::new("BPE vocabulary is empty"));
        }
        let mut encoder = BTreeMap::new();
        for (id, piece) in pieces.iter().enumerate() {
            if piece.is_empty() {
                return Err(DataError::new(format!("empty BPE piece at id {id}")));
            }
            if encoder.insert(piece.clone(), id as u32).is_some() {
                return Err(DataError::new(format!("duplicate piece {piece:?}")));
            }
        }
        let mut merge_map = PairMap::default();
        for (rank, (left, right)) in merges.into_iter().enumerate() {
            let left_id = *encoder.get(&left).ok_or_else(|| {
                DataError::new(format!("merge left {left:?} is not in the vocabulary"))
            })?;
            let right_id = *encoder.get(&right).ok_or_else(|| {
                DataError::new(format!("merge right {right:?} is not in the vocabulary"))
            })?;
            let merged_text = format!("{left}{right}");
            let merged_id = *encoder.get(&merged_text).ok_or_else(|| {
                DataError::new(format!(
                    "merge {left:?}+{right:?} is {merged_text:?}, which is not in the vocabulary"
                ))
            })?;
            let rank_u = u32::try_from(rank)
                .map_err(|_| DataError::new(format!("merge rank {rank} exceeds u32")))?;
            if merge_map
                .insert(pair_key(left_id, right_id), (rank_u, merged_id))
                .is_some()
            {
                return Err(DataError::new(format!(
                    "duplicate merge pair ({left_id}, {right_id})"
                )));
            }
        }
        Ok(Bpe::assemble(pieces, encoder, merge_map))
    }
}

/// [`Bpe::encode_ordinary`]'s per-call pre-token cache bounds.
const CACHE_ENTRIES: usize = 1 << 16;
const CACHE_PIECE_BYTES: usize = 64;

/// GPT-2 pre-tokenizer pieces, in order, without collecting them.
///
/// Pattern: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
/// The optional space is one U+0020. The classes are in `crate::gpt2_class`.
pub fn gpt2_split(text: &str) -> impl Iterator<Item = &str> {
    let mut i = 0;
    std::iter::from_fn(move || {
        let end = next_piece_end(text, i)?;
        let piece = &text[i..end];
        i = end;
        Some(piece)
    })
}

/// End of the pre-token that starts at byte `i`, or `None` at the end.
fn next_piece_end(text: &str, i: usize) -> Option<usize> {
    const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
    let rest = &text[i..];
    let ch = rest.chars().next()?;
    if ch == '\'' {
        for c in CONTRACTIONS {
            if rest.starts_with(c) {
                return Some(i + c.len());
            }
        }
    }
    let end = opt_space_class(text, i, is_letter)
        .or_else(|| opt_space_class(text, i, is_number))
        .or_else(|| opt_space_class(text, i, is_other))
        .or_else(|| whitespace_token_end(text, i))
        .unwrap_or(i);
    Some(if end > i { end } else { i + ch.len_utf8() })
}

fn is_other(c: char) -> bool {
    !is_letter(c) && !is_number(c) && !is_space(c)
}

fn class_run(text: &str, i: usize, class: fn(char) -> bool) -> usize {
    let mut j = i;
    for (off, ch) in text[i..].char_indices() {
        if !class(ch) {
            break;
        }
        j = i + off + ch.len_utf8();
    }
    j
}

/// Optional single ASCII space, then one or more characters of `class`.
fn opt_space_class(text: &str, i: usize, class: fn(char) -> bool) -> Option<usize> {
    if text[i..].starts_with(' ') {
        let after = class_run(text, i + 1, class);
        if after > i + 1 {
            return Some(after);
        }
    }
    let end = class_run(text, i, class);
    (end > i).then_some(end)
}

/// `\s+(?!\S)` when that alternative matches, otherwise `\s+`.
fn whitespace_token_end(text: &str, i: usize) -> Option<usize> {
    let run_end = class_run(text, i, is_space);
    if run_end == i {
        return None;
    }
    let followed_by_non_ws = text[run_end..].chars().next().is_some_and(|c| !is_space(c));
    if !followed_by_non_ws {
        return Some(run_end);
    }
    let (off, _) = text[i..run_end].char_indices().next_back()?;
    let last = i + off;
    if last > i {
        Some(last)
    } else {
        Some(run_end)
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

impl PreTokenizer {
    fn next_piece_end(self, text: &str, i: usize) -> Option<usize> {
        match self {
            PreTokenizer::Gpt2 => next_piece_end(text, i),
            PreTokenizer::Qwen2 => qwen2_llama3_next_piece_end(text, i, 1),
            PreTokenizer::Llama3 => qwen2_llama3_next_piece_end(text, i, 3),
            PreTokenizer::O200k => o200k_next_piece_end(text, i),
        }
    }
}

/// Match `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at byte `i`.
fn match_contraction_ci(text: &str, i: usize) -> Option<usize> {
    const CONTRACTIONS: [&[u8]; 7] = [b"'s", b"'t", b"'re", b"'ve", b"'m", b"'ll", b"'d"];
    let bytes = &text.as_bytes()[i..];
    if bytes.first() != Some(&b'\'') {
        return None;
    }
    for c in CONTRACTIONS {
        if bytes.len() >= c.len() && bytes[..c.len()].eq_ignore_ascii_case(c) {
            return Some(i + c.len());
        }
    }
    None
}

/// Match `\s*[\r\n]+` at byte `i`: the longest prefix of the `\s` run ending
/// at a `\r` or `\n`.
fn newline_ws_end(text: &str, i: usize) -> Option<usize> {
    let run_end = class_run(text, i, is_space);
    if run_end == i {
        return None;
    }
    let slice = text.as_bytes();
    let mut last_nl = None;
    let mut k = i;
    while k < run_end {
        if matches!(slice[k], b'\r' | b'\n') {
            last_nl = Some(k + 1);
        }
        k += 1;
    }
    last_nl
}

/// Match `1..=max_digits` consecutive `\p{N}` characters starting at `i`.
fn number_run_bounded(text: &str, i: usize, max_digits: usize) -> Option<usize> {
    let mut j = i;
    let mut count = 0;
    for (off, ch) in text[i..].char_indices() {
        if count >= max_digits || !is_number(ch) {
            break;
        }
        j = i + off + ch.len_utf8();
        count += 1;
    }
    (count > 0).then_some(j)
}

/// Qwen2/2.5/3/3.5 (`max_digits = 1`) and Llama-3/`cl100k_base` (`max_digits = 3`):
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn qwen2_llama3_next_piece_end(text: &str, i: usize, max_digits: usize) -> Option<usize> {
    let rest = &text[i..];
    let ch = rest.chars().next()?;
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(end) = match_contraction_ci(text, i) {
        return Some(end);
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if !matches!(ch, '\r' | '\n') && !is_letter(ch) && !is_number(ch) {
        let after = i + ch.len_utf8();
        let end = class_run(text, after, is_letter);
        if end > after {
            return Some(end);
        }
    } else if is_letter(ch) {
        return Some(class_run(text, i, is_letter));
    }
    // 3. \p{N} or \p{N}{1,3}
    if let Some(end) = number_run_bounded(text, i, max_digits) {
        return Some(end);
    }
    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    if let Some(mut end) = opt_space_class(text, i, is_other) {
        let bytes = text.as_bytes();
        while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n') {
            end += 1;
        }
        return Some(end);
    }
    // 5. \s*[\r\n]+
    if let Some(end) = newline_ws_end(text, i) {
        return Some(end);
    }
    // 6-7. \s+(?!\S)|\s+
    if let Some(end) = whitespace_token_end(text, i) {
        return Some(end);
    }
    Some(i + ch.len_utf8())
}

/// Match `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?` at `p`.
fn o200k_branch1_body(text: &str, p: usize) -> Option<usize> {
    let u_end = class_run(text, p, is_o200k_upper);
    let l_end = class_run(text, u_end, is_o200k_lower);
    let body_end = if l_end > u_end {
        l_end
    } else if u_end > p {
        // Backtrack `U*` to the last char in `p..u_end` that also belongs to `L`
        // (`Lm | Lo | M`) so `L+` matches at least one character.
        let mut found = None;
        for (off, ch) in text[p..u_end].char_indices().rev() {
            if is_o200k_lower(ch) {
                found = Some(p + off + ch.len_utf8());
                break;
            }
        }
        found?
    } else {
        return None;
    };
    Some(match_contraction_ci(text, body_end).unwrap_or(body_end))
}

/// Match `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?` at `p`.
fn o200k_branch2_body(text: &str, p: usize) -> Option<usize> {
    let u_end = class_run(text, p, is_o200k_upper);
    if u_end == p {
        return None;
    }
    let l_end = class_run(text, u_end, is_o200k_lower);
    Some(match_contraction_ci(text, l_end).unwrap_or(l_end))
}

/// `o200k_base` pre-tokenizer pattern.
fn o200k_next_piece_end(text: &str, i: usize) -> Option<usize> {
    let rest = &text[i..];
    let ch = rest.chars().next()?;
    let opt_prefix = !matches!(ch, '\r' | '\n') && !is_letter(ch) && !is_number(ch);
    let after = i + ch.len_utf8();
    // 1. [^\r\n\p{L}\p{N}]? U* L+ (?i:contraction)?
    if opt_prefix {
        if let Some(end) = o200k_branch1_body(text, after) {
            return Some(end);
        }
    }
    if let Some(end) = o200k_branch1_body(text, i) {
        return Some(end);
    }
    // 2. [^\r\n\p{L}\p{N}]? U+ L* (?i:contraction)?
    if opt_prefix {
        if let Some(end) = o200k_branch2_body(text, after) {
            return Some(end);
        }
    }
    if let Some(end) = o200k_branch2_body(text, i) {
        return Some(end);
    }
    // 3. \p{N}{1,3}
    if let Some(end) = number_run_bounded(text, i, 3) {
        return Some(end);
    }
    // 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
    if let Some(mut end) = opt_space_class(text, i, is_other) {
        let bytes = text.as_bytes();
        while end < bytes.len() && matches!(bytes[end], b'\r' | b'\n' | b'/') {
            end += 1;
        }
        return Some(end);
    }
    // 5. \s*[\r\n]+
    if let Some(end) = newline_ws_end(text, i) {
        return Some(end);
    }
    // 6-7. \s+(?!\S)|\s+
    if let Some(end) = whitespace_token_end(text, i) {
        return Some(end);
    }
    Some(after)
}

/// Load a Hugging Face GPT-2 `vocab.json` (string to id) and `merges.txt`.
///
/// The first line is skipped when it starts with `#version`. Later lines that
/// start with `#` are merges of the `#` piece. Rank is the remaining line order,
/// starting at 0.
/// Files above this size are refused before the bytes are read into a `String`.
pub const HF_TEXT_CAP: u64 = 32 * 1024 * 1024;

/// Executes or returns load hf gpt2.
pub fn load_hf_gpt2(vocab_json: &Path, merges_txt: &Path) -> Result<Bpe, DataError> {
    let vocab = read_capped(vocab_json)?;
    let merges = read_capped(merges_txt)?;
    let pieces = parse_vocab_json(&vocab)?;
    let pairs = parse_merges(&merges)?;
    Bpe::from_ranked_pieces(pieces, pairs)
}

/// Load a model directory's `vocab.json` and `merges.txt` as [`load_hf_gpt2`]
/// does, after checking its `tokenizer.json`, when it has one, with
/// [`check_gpt2_pre_tokenizer`]. A directory with no `tokenizer.json` (the
/// original GPT-2 release has none) is loaded unchecked; a `tokenizer.json`
/// that is present but unreachable (a dangling symlink) or not a regular file
/// (a directory, a FIFO) is an error.
///
/// Use this wherever a directory is in hand. [`load_hf_gpt2`] itself never
/// opens `tokenizer.json`, and the C API's tokenizer entry
/// (`ojas-capi/src/tokenize.rs`) calls it on descriptor paths, so a Qwen2/3
/// vocabulary handed to it is accepted and tokenized with the wrong
/// pre-tokenizer. That path stays unguarded by decision: the Lappi caller
/// tokenizes offline and sends ids to ojas, so the C API's tokenizer is not
/// what feeds a Qwen3.5 run.
pub fn load_hf_gpt2_dir(dir: &Path) -> Result<Bpe, DataError> {
    let tokenizer_json = dir.join("tokenizer.json");
    // `symlink_metadata` tells absent from present-but-unreachable: a dangling
    // symlink is present, and `metadata` (which follows it) would call it
    // absent and load the tables unchecked.
    match std::fs::symlink_metadata(&tokenizer_json) {
        Ok(_) => check_gpt2_pre_tokenizer(&tokenizer_json)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(DataError::new(format!("{}: {e}", tokenizer_json.display()))),
    }
    load_hf_gpt2(&dir.join("vocab.json"), &dir.join("merges.txt"))
}

/// Limits for a whole `tokenizer.json`: the [`HF_TEXT_CAP`] input cap, a
/// depth past anything a pre-tokenizer `Sequence` nests, at most one node per
/// two input bytes, and a tree budget wide enough for a 250k-piece
/// vocabulary plus its merges as arrays of strings (Qwen3.5's file).
const TOKENIZER_JSON_LIMITS: JsonLimits = JsonLimits {
    max_input_bytes: HF_TEXT_CAP as usize,
    max_depth: 16,
    max_nodes: (HF_TEXT_CAP / 2) as usize,
    tree_bytes_per_input_byte: 48,
    tree_bytes_floor: 1 << 20,
};

/// Refuse a `tokenizer.json` that is not GPT-2's, by exactly these checks
/// (the contract [`gpt2_split`], the byte alphabet and the merge table
/// implement), each error naming what was found:
///
/// - `pre_tokenizer` is `{"type": "ByteLevel", "add_prefix_space": false,
///   "use_regex": true}`; `use_regex` may be absent (Hugging Face's default)
///   and `trim_offsets` only moves offsets, so it is not read. Refused:
///   `null`, a `Sequence` (Qwen2/3's `Split` regex then `ByteLevel` with
///   `use_regex` false), `add_prefix_space` true or absent (Hugging Face
///   defaults it to true), `use_regex` false or not a boolean, any other
///   `type`, and a missing key.
/// - `normalizer` is absent or `null` (GPT-2 has none; Qwen's is NFC, which
///   changes ids on non-NFC text).
/// - `model.type` is `BPE`.
///
/// Also refused: a path that is not a regular file once symlinks are followed
/// (a FIFO would block `open`), malformed JSON (duplicate keys included) and
/// a file over `HF_TEXT_CAP`. Nothing else in the file is read: the added tokens, the
/// post-processor and the decoder do not change what `encode_ordinary`
/// returns.
pub fn check_gpt2_pre_tokenizer(tokenizer_json: &Path) -> Result<(), DataError> {
    let shown = tokenizer_json.display();
    let fail = |why: &str| DataError::new(format!("{shown}: {why}"));
    // Only a regular file (after following a symlink) is opened: opening a FIFO
    // with no writer blocks forever. `read_capped` itself does not check, as it
    // also serves the C API's `/dev/fd/N` paths, which may be pipes.
    let kind = std::fs::metadata(tokenizer_json).map_err(|e| fail(&e.to_string()))?;
    if !kind.is_file() {
        return Err(fail("tokenizer.json is not a regular file"));
    }
    let text = read_capped(tokenizer_json)?;
    let root = parse_json_with(&text, &TOKENIZER_JSON_LIMITS)
        .map_err(|e| fail(&format!("not a tokenizer.json: {}", e.detail())))?;
    let key = |name: &str| {
        root.field_opt(name)
            .map_err(|e| fail(&format!("not a tokenizer.json: {}", e.detail())))
    };
    let pre = key("pre_tokenizer")?.ok_or_else(|| fail("has no pre_tokenizer key"))?;
    if let Some(found) = gpt2_pre_tokenizer_mismatch(pre) {
        return Err(fail(&format!(
            "pre_tokenizer is {found}, not GPT-2's ByteLevel(add_prefix_space=false, \
             use_regex=true); this loader's GPT-2 split and byte alphabet would give wrong ids"
        )));
    }
    match key("normalizer")? {
        None | Some(JsonValue::Null) => {}
        Some(n) => {
            let kind = match n.field_opt("type") {
                Ok(Some(JsonValue::String(s))) => s.as_str(),
                _ => "an untyped value",
            };
            return Err(fail(&format!(
                "normalizer is {kind}, not null: GPT-2 has none, and this loader applies none"
            )));
        }
    }
    let model_kind = match key("model")? {
        Some(m) => match m.field_opt("type") {
            Ok(Some(JsonValue::String(s))) => s.as_str(),
            _ => "an untyped value",
        },
        None => "missing",
    };
    if model_kind != "BPE" {
        return Err(fail(&format!(
            "model is {model_kind}, not BPE: this loader reads a BPE vocabulary and merges"
        )));
    }
    Ok(())
}

/// What `pre` is when it is not GPT-2's pre-tokenizer; `None` when it is.
fn gpt2_pre_tokenizer_mismatch(pre: &JsonValue) -> Option<String> {
    if matches!(pre, JsonValue::Null) {
        return Some("null (no pre-tokenization)".to_string());
    }
    let Ok(Some(kind)) = pre.field_opt("type") else {
        return Some("not an object with a type".to_string());
    };
    let Ok(kind) = kind.as_str() else {
        return Some("an object whose type is not a string".to_string());
    };
    match kind {
        "ByteLevel" => {
            match pre.field_opt("add_prefix_space") {
                Ok(Some(JsonValue::Bool(false))) => {}
                Ok(Some(JsonValue::Bool(true))) => {
                    return Some("ByteLevel with add_prefix_space true".to_string())
                }
                Ok(None) => {
                    return Some(
                        "ByteLevel with add_prefix_space unset (Hugging Face defaults it to true)"
                            .to_string(),
                    )
                }
                _ => return Some("ByteLevel with a non-boolean add_prefix_space".to_string()),
            }
            match pre.field_opt("use_regex") {
                Ok(None | Some(JsonValue::Bool(true))) => None,
                Ok(Some(JsonValue::Bool(false))) => Some(
                    "ByteLevel with use_regex false (an earlier pre-tokenizer does the split)"
                        .to_string(),
                ),
                _ => Some("ByteLevel with a non-boolean use_regex".to_string()),
            }
        }
        "Sequence" => {
            let inner = match pre.field_opt("pretokenizers") {
                Ok(Some(JsonValue::Array(items))) => items
                    .iter()
                    .map(|i| match i.field_opt("type") {
                        Ok(Some(JsonValue::String(s))) => s.as_str(),
                        _ => "?",
                    })
                    .collect::<Vec<_>>()
                    .join(", "),
                _ => "?".to_string(),
            };
            Some(format!("a Sequence of [{inner}]"))
        }
        other => Some(format!("a {other} pre-tokenizer")),
    }
}

const GPT2_SPLIT_REGEX: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

const QWEN2_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const LLAMA3_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const O200K_SPLIT_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Load a Hugging Face `tokenizer.json` directly into a [`Bpe`].
///
/// Supports:
/// - `normalizer`: `null`/absent or `{"type": "NFC"}`.
/// - `pre_tokenizer`: `ByteLevel(add_prefix_space=false, use_regex=true)` or
///   `Sequence([Split(Regex, behavior="Isolated", invert=false), ByteLevel(add_prefix_space=false, use_regex=false)])`
///   for the verified GPT-2, Qwen2/3/3.5, Llama-3 (`cl100k_base`), and
///   `o200k_base` regex patterns.
/// - `model`: `{"type": "BPE"}` with `vocab` object and `merges` array (either
///   `"left right"` strings or `["left", "right"]` 2-element string arrays).
/// - `added_tokens`: parsed and registered for [`Bpe::encode_with_special`],
///   [`Bpe::decode_with_special`], [`Bpe::decode_with_special_lossy`], and
///   [`Bpe::piece_id`].
///
/// Unsupported normalizers, pre-tokenizers, `Split` regex patterns, or model
/// types fail closed with a diagnostic error naming the unsupported component.
/// Enforces [`HF_TEXT_CAP`] and `TOKENIZER_JSON_LIMITS`.
pub fn load_hf_tokenizer_json(tokenizer_json: &Path) -> Result<Bpe, DataError> {
    let shown = tokenizer_json.display();
    let fail = |why: &str| DataError::new(format!("{shown}: {why}"));
    let text = read_capped(tokenizer_json)?;
    let root = parse_json_with(&text, &TOKENIZER_JSON_LIMITS)
        .map_err(|e| fail(&format!("not a tokenizer.json: {}", e.detail())))?;
    let key = |name: &str| {
        root.field_opt(name)
            .map_err(|e| fail(&format!("not a tokenizer.json: {}", e.detail())))
    };

    let normalizer = parse_tokenizer_normalizer(key("normalizer")?).map_err(|e| fail(&e))?;
    let pre = key("pre_tokenizer")?.ok_or_else(|| fail("has no pre_tokenizer key"))?;
    let pre_tokenizer = parse_tokenizer_pre_tokenizer(pre).map_err(|e| fail(&e))?;

    let model = key("model")?.ok_or_else(|| fail("has no model key"))?;
    let (mut pieces_by_id, merges, ignore_merges) =
        parse_tokenizer_model(model).map_err(|e| fail(&e))?;

    let added_tokens = match key("added_tokens")? {
        None | Some(JsonValue::Null) => Vec::new(),
        Some(v) => parse_tokenizer_added_tokens(v).map_err(|e| fail(&e))?,
    };

    // Merge added_tokens into the vocabulary table, ensuring id consistency.
    for tok in &added_tokens {
        if let Some(existing) = pieces_by_id.get(&tok.id) {
            if existing != &tok.content {
                return Err(fail(&format!(
                    "added_token id {} has content {:?}, conflicting with vocab piece {:?}",
                    tok.id, tok.content, existing
                )));
            }
        } else {
            pieces_by_id.insert(tok.id, tok.content.clone());
        }
    }

    if pieces_by_id.is_empty() {
        return Err(fail("BPE vocabulary is empty"));
    }
    let max_id = *pieces_by_id.keys().next_back().expect("non-empty");
    let max_slots = pieces_by_id.len().saturating_add(65_536);
    let slot_count = (max_id as usize)
        .checked_add(1)
        .ok_or_else(|| fail("token id overflows usize"))?;
    if slot_count > max_slots {
        return Err(fail(&format!(
            "token id {max_id} leaves an excessive gap past {} vocabulary entries",
            pieces_by_id.len()
        )));
    }
    let mut tokens: Vec<Option<String>> = vec![None; slot_count];
    let mut encoder = BTreeMap::new();
    for (id, piece) in pieces_by_id {
        if piece.is_empty() {
            return Err(fail(&format!("empty BPE piece at id {id}")));
        }
        if encoder.insert(piece.clone(), id).is_some() {
            return Err(fail(&format!("duplicate piece {piece:?}")));
        }
        tokens[id as usize] = Some(piece);
    }

    let mut merge_map = PairMap::default();
    for (rank, (left, right)) in merges.into_iter().enumerate() {
        let left_id = *encoder
            .get(&left)
            .ok_or_else(|| fail(&format!("merge left {left:?} is not in the vocabulary")))?;
        let right_id = *encoder
            .get(&right)
            .ok_or_else(|| fail(&format!("merge right {right:?} is not in the vocabulary")))?;
        let merged_text = format!("{left}{right}");
        let merged_id = *encoder.get(&merged_text).ok_or_else(|| {
            fail(&format!(
                "merge {left:?}+{right:?} is {merged_text:?}, which is not in the vocabulary"
            ))
        })?;
        let rank_u =
            u32::try_from(rank).map_err(|_| fail(&format!("merge rank {rank} exceeds u32")))?;
        if merge_map
            .insert(pair_key(left_id, right_id), (rank_u, merged_id))
            .is_some()
        {
            return Err(fail(&format!(
                "duplicate merge pair ({left_id}, {right_id})"
            )));
        }
    }

    Ok(Bpe::assemble_with_config(
        tokens,
        encoder,
        merge_map,
        normalizer,
        pre_tokenizer,
        ignore_merges,
        added_tokens,
    ))
}

fn parse_tokenizer_normalizer(val: Option<&JsonValue>) -> Result<Normalizer, String> {
    match val {
        None | Some(JsonValue::Null) => Ok(Normalizer::None),
        Some(n) => {
            let kind = match n.field_opt("type") {
                Ok(Some(JsonValue::String(s))) => s.as_str(),
                _ => return Err("unsupported normalizer: not an object with a string type".into()),
            };
            match kind {
                "NFC" => Ok(Normalizer::Nfc),
                other => Err(format!(
                    "unsupported normalizer {other:?}: only null and \"NFC\" are supported"
                )),
            }
        }
    }
}

fn parse_byte_level_flags(obj: &JsonValue, expect_use_regex: bool) -> Result<(), String> {
    match obj.field_opt("add_prefix_space") {
        Ok(Some(JsonValue::Bool(false))) => {}
        Ok(Some(JsonValue::Bool(true))) => {
            return Err("unsupported ByteLevel pre_tokenizer: add_prefix_space=true".into());
        }
        Ok(None) => {
            return Err(
                "unsupported ByteLevel pre_tokenizer: add_prefix_space is unset (defaults to true)"
                    .into(),
            );
        }
        _ => {
            return Err("unsupported ByteLevel pre_tokenizer: non-boolean add_prefix_space".into());
        }
    }
    match obj.field_opt("use_regex") {
        Ok(Some(JsonValue::Bool(v))) if *v == expect_use_regex => Ok(()),
        Ok(None) if expect_use_regex => Ok(()),
        Ok(None) => Err(
            "unsupported ByteLevel pre_tokenizer: use_regex is unset (defaults to true) inside Sequence"
                .into(),
        ),
        Ok(Some(JsonValue::Bool(v))) => Err(format!(
            "unsupported ByteLevel pre_tokenizer: use_regex={v}, expected {expect_use_regex}"
        )),
        _ => Err("unsupported ByteLevel pre_tokenizer: non-boolean use_regex".into()),
    }
}

fn parse_split_pre_tokenizer(obj: &JsonValue) -> Result<PreTokenizer, String> {
    let behavior = match obj.field_opt("behavior") {
        Ok(Some(JsonValue::String(s))) => s.as_str(),
        _ => return Err("unsupported Split pre_tokenizer: missing or non-string behavior".into()),
    };
    if behavior != "Isolated" {
        return Err(format!(
            "unsupported Split pre_tokenizer behavior {behavior:?}: only \"Isolated\" is supported"
        ));
    }
    match obj.field_opt("invert") {
        Ok(None | Some(JsonValue::Bool(false))) => {}
        Ok(Some(JsonValue::Bool(true))) => {
            return Err("unsupported Split pre_tokenizer: invert=true".into());
        }
        _ => return Err("unsupported Split pre_tokenizer: non-boolean invert".into()),
    }
    let pattern = obj
        .field_opt("pattern")
        .map_err(|e| format!("unsupported Split pre_tokenizer: {}", e.detail()))?
        .ok_or_else(|| "unsupported Split pre_tokenizer: missing pattern".to_string())?;
    let regex = match pattern.field_opt("Regex") {
        Ok(Some(JsonValue::String(s))) => s.as_str(),
        _ => {
            return Err(
                "unsupported Split pre_tokenizer pattern: expected {\"Regex\": \"...\"}".into(),
            );
        }
    };
    match regex {
        GPT2_SPLIT_REGEX => Ok(PreTokenizer::Gpt2),
        QWEN2_SPLIT_REGEX => Ok(PreTokenizer::Qwen2),
        LLAMA3_SPLIT_REGEX => Ok(PreTokenizer::Llama3),
        O200K_SPLIT_REGEX => Ok(PreTokenizer::O200k),
        other => Err(format!(
            "unsupported Split regex pattern {other:?}: only GPT-2, Qwen2/3/3.5, Llama-3 (cl100k), and o200k patterns are supported"
        )),
    }
}

fn parse_tokenizer_pre_tokenizer(pre: &JsonValue) -> Result<PreTokenizer, String> {
    if matches!(pre, JsonValue::Null) {
        return Err("unsupported pre_tokenizer: null (no pre-tokenization)".into());
    }
    let kind = match pre.field_opt("type") {
        Ok(Some(JsonValue::String(s))) => s.as_str(),
        _ => return Err("unsupported pre_tokenizer: not an object with a string type".into()),
    };
    match kind {
        "ByteLevel" => {
            parse_byte_level_flags(pre, true)?;
            Ok(PreTokenizer::Gpt2)
        }
        "Sequence" => {
            let items = match pre.field_opt("pretokenizers") {
                Ok(Some(JsonValue::Array(items))) => items,
                _ => {
                    return Err(
                        "unsupported Sequence pre_tokenizer: missing pretokenizers array".into(),
                    );
                }
            };
            if items.len() != 2 {
                let names = items
                    .iter()
                    .map(|i| match i.field_opt("type") {
                        Ok(Some(JsonValue::String(s))) => s.as_str(),
                        _ => "?",
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "unsupported Sequence pre_tokenizer [{names}]: expected [Split, ByteLevel]"
                ));
            }
            let first_type = items[0]
                .field_opt("type")
                .ok()
                .flatten()
                .and_then(|v| v.as_str().ok())
                .unwrap_or("?");
            let second_type = items[1]
                .field_opt("type")
                .ok()
                .flatten()
                .and_then(|v| v.as_str().ok())
                .unwrap_or("?");
            if first_type != "Split" || second_type != "ByteLevel" {
                return Err(format!(
                    "unsupported Sequence pre_tokenizer [{first_type}, {second_type}]: expected [Split, ByteLevel]"
                ));
            }
            let splitter = parse_split_pre_tokenizer(&items[0])?;
            parse_byte_level_flags(&items[1], false)?;
            Ok(splitter)
        }
        other => Err(format!(
            "unsupported pre_tokenizer type {other:?}: only ByteLevel and Sequence([Split, ByteLevel]) are supported"
        )),
    }
}

type ParsedModel = (BTreeMap<u32, String>, Vec<(String, String)>, bool);

fn parse_tokenizer_model(model: &JsonValue) -> Result<ParsedModel, String> {
    let model_type = match model.field_opt("type") {
        Ok(Some(JsonValue::String(s))) => s.as_str(),
        _ => return Err("unsupported model: missing or non-string model.type".into()),
    };
    if model_type != "BPE" {
        return Err(format!(
            "unsupported model.type {model_type:?}: only \"BPE\" is supported"
        ));
    }
    if let Ok(Some(JsonValue::Bool(true))) = model.field_opt("byte_fallback") {
        return Err("unsupported BPE model option: byte_fallback=true".into());
    }
    for opt in ["continuing_subword_prefix", "end_of_word_suffix"] {
        match model.field_opt(opt) {
            Ok(None | Some(JsonValue::Null)) => {}
            Ok(Some(JsonValue::String(s))) if s.is_empty() => {}
            Ok(Some(JsonValue::String(s))) => {
                return Err(format!("unsupported BPE model option: {opt}={s:?}"));
            }
            _ => return Err(format!("unsupported BPE model option: invalid {opt}")),
        }
    }
    let ignore_merges = match model.field_opt("ignore_merges") {
        Ok(None | Some(JsonValue::Null)) => false,
        Ok(Some(JsonValue::Bool(b))) => *b,
        _ => return Err("unsupported BPE model option: non-boolean ignore_merges".into()),
    };

    let vocab_val = model
        .field_opt("vocab")
        .map_err(|e| format!("model: {}", e.detail()))?
        .ok_or_else(|| "model has no vocab key".to_string())?;
    let vocab_obj = vocab_val
        .as_object()
        .map_err(|e| format!("model.vocab: {}", e.detail()))?;
    let mut pieces_by_id = BTreeMap::new();
    for (piece, id_val) in vocab_obj {
        let id_u64 = id_val
            .as_u64()
            .map_err(|e| format!("model.vocab[{piece:?}]: {}", e.detail()))?;
        let id = u32::try_from(id_u64)
            .map_err(|_| format!("model.vocab[{piece:?}]: token id {id_u64} exceeds u32"))?;
        if pieces_by_id.insert(id, piece.clone()).is_some() {
            return Err(format!("model.vocab: duplicate token id {id}"));
        }
    }

    let merges_val = model
        .field_opt("merges")
        .map_err(|e| format!("model: {}", e.detail()))?
        .ok_or_else(|| "model has no merges key".to_string())?;
    let merges_arr = merges_val
        .as_array()
        .map_err(|e| format!("model.merges: {}", e.detail()))?;
    let mut merges = Vec::with_capacity(merges_arr.len());
    for (idx, item) in merges_arr.iter().enumerate() {
        match item {
            JsonValue::String(s) => {
                let Some((left, right)) = s.split_once(' ') else {
                    return Err(format!("model.merges[{idx}] has no space: {s:?}"));
                };
                if left.is_empty() || right.is_empty() || right.contains(' ') {
                    return Err(format!("model.merges[{idx}] is not two pieces: {s:?}"));
                }
                merges.push((left.to_string(), right.to_string()));
            }
            JsonValue::Array(pair) => {
                if pair.len() != 2 {
                    return Err(format!(
                        "model.merges[{idx}] array has length {}, expected 2",
                        pair.len()
                    ));
                }
                let left = pair[0]
                    .as_str()
                    .map_err(|e| format!("model.merges[{idx}][0]: {}", e.detail()))?;
                let right = pair[1]
                    .as_str()
                    .map_err(|e| format!("model.merges[{idx}][1]: {}", e.detail()))?;
                if left.is_empty() || right.is_empty() {
                    return Err(format!("model.merges[{idx}] has an empty piece"));
                }
                merges.push((left.to_string(), right.to_string()));
            }
            other => {
                return Err(format!(
                    "model.merges[{idx}]: expected a string or 2-element string array, found {}",
                    other.kind()
                ));
            }
        }
    }

    Ok((pieces_by_id, merges, ignore_merges))
}

fn parse_tokenizer_added_tokens(val: &JsonValue) -> Result<Vec<AddedToken>, String> {
    let arr = val
        .as_array()
        .map_err(|e| format!("added_tokens: {}", e.detail()))?;
    let mut out = Vec::with_capacity(arr.len());
    let mut seen_ids = HashMap::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let id_u64 = item
            .field_opt("id")
            .map_err(|e| format!("added_tokens[{idx}]: {}", e.detail()))?
            .ok_or_else(|| format!("added_tokens[{idx}] missing id"))?
            .as_u64()
            .map_err(|e| format!("added_tokens[{idx}].id: {}", e.detail()))?;
        let id = u32::try_from(id_u64)
            .map_err(|_| format!("added_tokens[{idx}].id {id_u64} exceeds u32"))?;
        let content = item
            .field_opt("content")
            .map_err(|e| format!("added_tokens[{idx}]: {}", e.detail()))?
            .ok_or_else(|| format!("added_tokens[{idx}] missing content"))?
            .as_str()
            .map_err(|e| format!("added_tokens[{idx}].content: {}", e.detail()))?
            .to_string();
        if content.is_empty() {
            return Err(format!("added_tokens[{idx}] has empty content"));
        }
        let bool_field = |name: &str| -> Result<bool, String> {
            match item.field_opt(name) {
                Ok(None | Some(JsonValue::Null)) => Ok(false),
                Ok(Some(JsonValue::Bool(b))) => Ok(*b),
                _ => Err(format!("added_tokens[{idx}].{name} is not a boolean")),
            }
        };
        let single_word = bool_field("single_word")?;
        let lstrip = bool_field("lstrip")?;
        let rstrip = bool_field("rstrip")?;
        let normalized = bool_field("normalized")?;
        let special = bool_field("special")?;
        if let Some(prev) = seen_ids.insert(id, content.clone()) {
            return Err(format!(
                "added_tokens: duplicate id {id} ({prev:?} and {content:?})"
            ));
        }
        out.push(AddedToken {
            id,
            content,
            single_word,
            lstrip,
            rstrip,
            normalized,
            special,
        });
    }
    Ok(out)
}

fn read_capped(path: &Path) -> Result<String, DataError> {
    use std::io::Read;
    let file = std::fs::File::open(path)
        .map_err(|e| DataError::new(format!("{}: {e}", path.display())))?;
    let len = file
        .metadata()
        .map_err(|e| DataError::new(format!("{}: {e}", path.display())))?
        .len();
    if len > HF_TEXT_CAP {
        return Err(DataError::new(format!(
            "{}: {len} bytes exceeds {HF_TEXT_CAP} byte cap",
            path.display()
        )));
    }
    let mut limited = file.take(HF_TEXT_CAP.saturating_add(1));
    let mut text = String::new();
    limited
        .read_to_string(&mut text)
        .map_err(|e| DataError::new(format!("{}: {e}", path.display())))?;
    if text.len() as u64 > HF_TEXT_CAP {
        return Err(DataError::new(format!(
            "{}: exceeds {HF_TEXT_CAP} byte cap",
            path.display()
        )));
    }
    Ok(text)
}

/// `len == cap` is allowed. One byte over is not. [`refuse_encode_len`] passes
/// [`HF_TEXT_CAP`]; tests also pass a smaller cap.
fn exceeds_encode_cap(len: usize, cap: u64) -> bool {
    match u64::try_from(len) {
        Ok(n) => n > cap,
        Err(_) => true,
    }
}

fn refuse_decode_len(len: usize) -> Result<(), DataError> {
    if exceeds_encode_cap(len, HF_TEXT_CAP) {
        return Err(DataError::new(format!(
            "decode output of {len} bytes exceeds {HF_TEXT_CAP} byte cap"
        )));
    }
    Ok(())
}

fn refuse_encode_len(text: &str) -> Result<(), DataError> {
    if exceeds_encode_cap(text.len(), HF_TEXT_CAP) {
        return Err(DataError::new(format!(
            "encode input of {} bytes exceeds {HF_TEXT_CAP} byte cap",
            text.len()
        )));
    }
    Ok(())
}

/// Bytes charged per vocab entry besides the key heap: the pair slot, the
/// output string header, and a map node. Tuned so a real GPT-2 `vocab.json`
/// (~50k pieces, ~800 KiB) fits, and a file of the same size made of the
/// shortest keys does not grow without a bound.
const VOCAB_ENTRY_OVERHEAD: usize = 104;
const VOCAB_BYTE_FACTOR: usize = 7;
const VOCAB_BYTE_FLOOR: usize = 256 * 1024;

/// `ojas-io`'s JSON parser is not used for `vocab.json`. It accepts surrogate
/// pairs and only non-negative integers, while a vocab key rejects every
/// surrogate (`parse_json_string`). It is used for `tokenizer.json`
/// ([`check_gpt2_pre_tokenizer`]), which is read for one key. Each parser keeps
/// its grammar and caps its own input and tree.
fn parse_vocab_json(text: &str) -> Result<Vec<String>, DataError> {
    let bytes = text.as_bytes();
    let mut i = 0;
    if text.starts_with('\u{FEFF}') {
        i = '\u{FEFF}'.len_utf8();
    }
    skip_ws(bytes, &mut i);
    if bytes.get(i) != Some(&b'{') {
        return Err(DataError::new("vocab json must be an object"));
    }
    i += 1;
    let max_entries = text.len().saturating_add(1);
    let byte_cap = text
        .len()
        .saturating_mul(VOCAB_BYTE_FACTOR)
        .saturating_add(VOCAB_BYTE_FLOOR);
    let mut accounted = 0usize;
    let mut pairs = Vec::new();
    let mut after_comma = false;
    loop {
        skip_ws(bytes, &mut i);
        if bytes.get(i) == Some(&b'}') {
            if after_comma {
                return Err(DataError::new("trailing comma in vocab json"));
            }
            i += 1;
            break;
        }
        let key = parse_json_string(text, &mut i)?;
        if pairs.len() >= max_entries {
            return Err(DataError::new("vocab json exceeds its node budget"));
        }
        accounted = accounted
            .saturating_add(VOCAB_ENTRY_OVERHEAD)
            .saturating_add(key.len());
        if accounted > byte_cap {
            return Err(DataError::new("vocab json exceeds its byte budget"));
        }
        skip_ws(bytes, &mut i);
        if bytes.get(i) != Some(&b':') {
            return Err(DataError::new("expected ':' after a vocab key"));
        }
        i += 1;
        skip_ws(bytes, &mut i);
        let id = parse_u32(text, &mut i)?;
        pairs.push((id, key));
        skip_ws(bytes, &mut i);
        match bytes.get(i) {
            Some(&b',') => {
                i += 1;
                after_comma = true;
            }
            Some(&b'}') => {
                i += 1;
                break;
            }
            _ => return Err(DataError::new("expected ',' or '}' in vocab json")),
        }
    }
    skip_ws(bytes, &mut i);
    if i != bytes.len() {
        return Err(DataError::new("trailing data after vocab json"));
    }
    if pairs.is_empty() {
        return Err(DataError::new("BPE vocabulary is empty"));
    }
    let n = pairs.len();
    let mut pieces: Vec<Option<String>> = vec![None; n];
    for (id, key) in pairs {
        if key.is_empty() {
            return Err(DataError::new(format!("empty BPE piece at id {id}")));
        }
        let Some(slot) = pieces.get_mut(id as usize) else {
            return Err(DataError::new(format!("token id {id} is outside 0..{n}")));
        };
        if slot.is_some() {
            return Err(DataError::new(format!("duplicate token id {id}")));
        }
        *slot = Some(key);
    }
    let mut out = Vec::with_capacity(n);
    for (id, piece) in pieces.into_iter().enumerate() {
        let Some(piece) = piece else {
            return Err(DataError::new(format!(
                "token ids must be 0..n without holes, missing {id}"
            )));
        };
        out.push(piece);
    }
    Ok(out)
}

fn parse_merges(text: &str) -> Result<Vec<(String, String)>, DataError> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if n == 0 && line.starts_with("#version") {
            continue;
        }
        if line.is_empty() {
            continue;
        }
        let Some((left, right)) = line.split_once(' ') else {
            return Err(DataError::new(format!(
                "merge line {} has no space: {line:?}",
                n + 1
            )));
        };
        if left.is_empty() || right.is_empty() || right.contains(' ') {
            return Err(DataError::new(format!(
                "merge line {} is not two pieces: {line:?}",
                n + 1
            )));
        }
        out.push((left.to_string(), right.to_string()));
    }
    Ok(out)
}

fn skip_ws(bytes: &[u8], i: &mut usize) {
    while bytes
        .get(*i)
        .is_some_and(|c| matches!(c, b' ' | b'\t' | b'\n' | b'\r'))
    {
        *i += 1;
    }
}

fn parse_u32(text: &str, i: &mut usize) -> Result<u32, DataError> {
    let bytes = text.as_bytes();
    let start = *i;
    if start >= bytes.len() || !bytes[start].is_ascii_digit() {
        return Err(DataError::new("expected an integer token id"));
    }
    while bytes.get(*i).is_some_and(|c| c.is_ascii_digit()) {
        *i += 1;
    }
    let digits = &text[start..*i];
    digits
        .parse::<u32>()
        .map_err(|_| DataError::new(format!("token id {digits} does not fit in u32")))
}

fn parse_json_string(text: &str, i: &mut usize) -> Result<String, DataError> {
    let bytes = text.as_bytes();
    if bytes.get(*i) != Some(&b'"') {
        return Err(DataError::new("expected a JSON string"));
    }
    *i += 1;
    let mut out = Vec::new();
    while *i < bytes.len() {
        let c = bytes[*i];
        if c == b'"' {
            *i += 1;
            return String::from_utf8(out).map_err(|_| DataError::new("vocab key is not UTF-8"));
        }
        if c < 0x20 {
            return Err(DataError::new("raw control character in a vocab key"));
        }
        if c == b'\\' {
            *i += 1;
            let Some(esc) = bytes.get(*i).copied() else {
                return Err(DataError::new("truncated escape in a vocab key"));
            };
            *i += 1;
            match esc {
                b'"' | b'\\' | b'/' => out.push(esc),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    if *i + 4 > bytes.len() {
                        return Err(DataError::new("truncated unicode escape in a vocab key"));
                    }
                    let hex = std::str::from_utf8(&bytes[*i..*i + 4])
                        .map_err(|_| DataError::new("unicode escape is not ASCII"))?;
                    *i += 4;
                    let cp = u32::from_str_radix(hex, 16).map_err(|_| {
                        DataError::new(format!("unicode escape \\u{hex} is not hex"))
                    })?;
                    if (0xD800..=0xDFFF).contains(&cp) {
                        return Err(DataError::new("surrogate unicode escape in a vocab key"));
                    }
                    let Some(ch) = char::from_u32(cp) else {
                        return Err(DataError::new(format!("invalid codepoint U+{cp:04X}")));
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                _ => return Err(DataError::new(format!("unknown JSON escape \\{esc}"))),
            }
        } else {
            out.push(c);
            *i += 1;
        }
    }
    Err(DataError::new("unterminated vocab key"))
}

/// Custom vocabulary used by tests. Ranks are local to this fixture.
///
/// Pieces: `a=0`, `b=1`, `c=2`, `ab=3` (rank 0), `abc=4` (rank 1), `bc=5` (rank 2).
pub fn fixture_bpe() -> Bpe {
    BpeBuilder::new()
        .token(0, "a")
        .and_then(|b| b.token(1, "b"))
        .and_then(|b| b.token(2, "c"))
        .and_then(|b| b.token(3, "ab"))
        .and_then(|b| b.token(4, "abc"))
        .and_then(|b| b.token(5, "bc"))
        .and_then(|b| b.merge(0, 1, 0, 3))
        .and_then(|b| b.merge(3, 2, 1, 4))
        .and_then(|b| b.merge(1, 2, 2, 5))
        .expect("fixture vocabulary is consistent")
        .build()
        .expect("fixture vocabulary builds")
}

/// GPT-2 `bytes_to_unicode` map. Index `b` holds the Unicode scalar for byte `b`.
///
/// This table is the published byte alphabet. It does not assign token ranks.
pub fn bytes_to_unicode() -> [char; 256] {
    static TABLE: OnceLock<[char; 256]> = OnceLock::new();
    *TABLE.get_or_init(build_bytes_to_unicode)
}

fn build_bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(u32::from(b'!')..=u32::from(b'~'));
    bs.extend(0xA1u32..=0xACu32);
    bs.extend(0xAEu32..=0xFFu32);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, cp) in bs.into_iter().zip(cs) {
        out[b as usize] = char::from_u32(cp).unwrap_or('\u{FFFD}');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::CounterRng;

    /// Equality is allowed. One byte over is not. A full 32 MiB merge keeps
    /// several words per character, so the exact file-sized input is not
    /// encoded here; a smaller cap uses the same compare, and a short string
    /// still encodes.
    #[test]
    fn encode_cap_allows_the_exact_length_and_refuses_one_byte_over() {
        assert!(!exceeds_encode_cap(HF_TEXT_CAP as usize, HF_TEXT_CAP));
        assert!(exceeds_encode_cap(HF_TEXT_CAP as usize + 1, HF_TEXT_CAP));
        let small = 8u64;
        assert!(!exceeds_encode_cap(small as usize, small));
        assert!(exceeds_encode_cap(small as usize + 1, small));
        let err = fixture_bpe().encode("z").unwrap_err();
        assert!(err.to_string().contains("vocabulary"), "{err}");
        assert_eq!(fixture_bpe().encode("a").unwrap().len(), 1);
    }

    /// Output over the cap is refused by every decode before it is built:
    /// 8193 copies of a 4096-byte piece are 4 KiB over 32 MiB.
    #[test]
    fn decodes_refuse_output_past_the_file_cap() {
        let long = "a".repeat(4096);
        let bpe = BpeBuilder::new()
            .token(0, "a")
            .and_then(|b| b.token(1, &long))
            .and_then(BpeBuilder::build)
            .unwrap();
        let over = vec![1u32; (HF_TEXT_CAP as usize) / 4096 + 1];
        for err in [
            bpe.decode(&over).map(|_| ()),
            bpe.decode_bytes(&over).map(|_| ()),
            bpe.decode_ordinary(&over).map(|_| ()),
            bpe.decode_ordinary_lossy(&over).map(|_| ()),
        ] {
            let err = err.unwrap_err();
            assert!(err.to_string().contains("exceeds"), "{err}");
        }
        assert_eq!(bpe.decode_ordinary(&[1, 0]).unwrap().len(), 4097);
    }

    /// A cut inside "é" (0xC3 0xA9): strict decode refuses it, the bytes and
    /// the lossy text show it.
    #[test]
    fn lossy_and_byte_decode_show_a_cut_character() {
        let map = bytes_to_unicode();
        let bpe = BpeBuilder::new()
            .token(0, &map[0xC3].to_string())
            .and_then(|b| b.token(1, &map[0xA9].to_string()))
            .and_then(|b| b.token(2, "a"))
            .and_then(|b| b.token(3, "\u{3000}"))
            .and_then(BpeBuilder::build)
            .unwrap();
        let err = bpe.decode_ordinary(&[2, 0]).unwrap_err();
        assert!(err.to_string().contains("utf-8"), "{err}");
        assert_eq!(bpe.decode_bytes(&[2, 0]).unwrap(), [b'a', 0xC3]);
        assert_eq!(bpe.decode_ordinary_lossy(&[2, 0]).unwrap(), "a\u{FFFD}");
        assert_eq!(bpe.decode_ordinary_lossy(&[0, 1, 2]).unwrap(), "éa");
        assert_eq!(bpe.decode_ordinary(&[0, 1]).unwrap(), "é");
        for err in [
            bpe.decode_ordinary_lossy(&[3]).unwrap_err(),
            bpe.decode_bytes(&[4]).unwrap_err(),
        ] {
            let text = err.to_string();
            assert!(
                text.contains("no GPT-2 byte") || text.contains("outside"),
                "{text}"
            );
        }
        assert_eq!(bpe.piece_id("a"), Some(2));
        assert_eq!(bpe.piece_id("b"), None);
    }

    #[test]
    fn encode_refuses_input_past_the_file_cap() {
        let bpe = fixture_bpe();
        let text = "a".repeat(HF_TEXT_CAP as usize + 1);
        let err = bpe.encode(&text).unwrap_err();
        assert!(
            err.to_string().contains("cap"),
            "encode of {} bytes was not capped: {err}",
            text.len()
        );
    }

    #[test]
    fn dense_vocab_keys_exceed_the_tree_budget() {
        let mut text = String::from("{");
        for i in 0..50_000 {
            if i > 0 {
                text.push(',');
            }
            text.push_str(&format!("\"k{i}\":{i}"));
        }
        text.push('}');
        let dir = std::env::temp_dir().join(format!("ojas-vocab-budget-{}", std::process::id()));
        let _ = std::fs::create_dir(&dir);
        let vocab = dir.join("vocab.json");
        let merges = dir.join("merges.txt");
        std::fs::write(&vocab, &text).unwrap();
        std::fs::write(&merges, "#version: 0.2\n").unwrap();
        let err = load_hf_gpt2(&vocab, &merges).map(|_| ()).unwrap_err();
        let msg = err.to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            msg.contains("budget"),
            "vocab of {} bytes was not budgeted: {msg}",
            text.len()
        );
    }

    #[test]
    fn oversized_vocab_file_is_refused() {
        let vocab = std::env::temp_dir().join(format!("ojas-vocab-cap-{}", std::process::id()));
        let merges = std::env::temp_dir().join(format!("ojas-merges-cap-{}", std::process::id()));
        let file = std::fs::File::create(&vocab).unwrap();
        file.set_len(HF_TEXT_CAP + 1).unwrap();
        drop(file);
        std::fs::write(&merges, "#version: 0.2\n").unwrap();
        let err = load_hf_gpt2(&vocab, &merges).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("exceeds"), "{text}");
        let _ = std::fs::remove_file(vocab);
        let _ = std::fs::remove_file(merges);
    }

    #[test]
    fn fixture_round_trips_and_is_not_a_tiktoken_claim() {
        assert_eq!(TIKTOKEN_GPT2_BYTE_IDENTITY, "verified-20-strings");
        let bpe = fixture_bpe();
        for text in ["", "a", "ab", "abc", "bc", "cba", "aa"] {
            let ids = bpe.encode(text).unwrap();
            assert_eq!(bpe.decode(&ids).unwrap(), text, "{text}");
        }
        assert_eq!(bpe.encode("abc").unwrap(), vec![4]);
        assert_eq!(bpe.encode("cba").unwrap(), vec![2, 1, 0]);
        assert!(bpe.encode("z").is_err());
        assert!(bpe.decode(&[99]).is_err());
    }

    /// The rescan-everything merge loop: lowest rank, leftmost on ties.
    fn naive_encode(bpe: &Bpe, text: &str) -> Option<Vec<u32>> {
        let mut seq: Vec<u32> = text
            .chars()
            .map(|c| bpe.encoder.get(&c.to_string()).copied())
            .collect::<Option<_>>()?;
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..seq.len().saturating_sub(1) {
                if let Some(&(rank, _)) = bpe.merge(seq[i], seq[i + 1]) {
                    if best.is_none_or(|(b, _)| rank < b) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else {
                return Some(seq);
            };
            seq[i] = bpe.merge(seq[i], seq[i + 1]).unwrap().1;
            seq.remove(i + 1);
        }
    }

    /// Random vocabulary over `alphabet`, with merges of existing pieces and
    /// ranks drawn from a small range so equal ranks occur.
    fn random_bpe(rng: &mut CounterRng, alphabet: &[char], merges: usize) -> Bpe {
        let mut pieces: Vec<String> = alphabet.iter().map(|c| c.to_string()).collect();
        let mut b = BpeBuilder::new();
        for (i, p) in pieces.iter().enumerate() {
            b = b.token(i as u32, p).unwrap();
        }
        let mut pairs = std::collections::BTreeSet::new();
        for _ in 0..merges {
            let l = (rng.next_u64() % pieces.len() as u64) as u32;
            let r = (rng.next_u64() % pieces.len() as u64) as u32;
            let text = format!("{}{}", pieces[l as usize], pieces[r as usize]);
            if text.chars().count() > 6 || pieces.contains(&text) || !pairs.insert((l, r)) {
                continue;
            }
            let id = pieces.len() as u32;
            b = b.token(id, &text).unwrap();
            let rank = (rng.next_u64() % 8) as u32;
            b = b.merge(l, r, rank, id).unwrap();
            pieces.push(text);
        }
        b.build().unwrap()
    }

    #[test]
    fn heap_encoder_matches_the_naive_merge_loop() {
        let mut rng = CounterRng::new(0xB9E);
        let alphabet = ['a', 'b', 'c', 'é', '字'];
        let mut checked = 0;
        for _ in 0..60 {
            let bpe = random_bpe(&mut rng, &alphabet, 40);
            for _ in 0..50 {
                let len = (rng.next_u64() % 40) as usize;
                let text: String = (0..len)
                    .map(|_| alphabet[(rng.next_u64() % alphabet.len() as u64) as usize])
                    .collect();
                let got = bpe.encode(&text).unwrap();
                assert_eq!(Some(got.clone()), naive_encode(&bpe, &text), "{text:?}");
                assert_eq!(bpe.decode(&got).unwrap(), text);
                checked += 1;
            }
        }
        assert_eq!(checked, 3000);
    }

    #[test]
    fn hostile_text_and_ids_return_err_without_panicking() {
        let bpe = fixture_bpe();
        let mut rng = CounterRng::new(7);
        let soup = [
            'a',
            'b',
            'c',
            'z',
            '\0',
            '\u{FFFD}',
            '\u{10FFFF}',
            ' ',
            '\u{301}',
        ];
        for _ in 0..2000 {
            let len = (rng.next_u64() % 24) as usize;
            let text: String = (0..len)
                .map(|_| soup[(rng.next_u64() % soup.len() as u64) as usize])
                .collect();
            let ids: Vec<u32> = (0..len)
                .map(|_| match rng.next_u64() % 3 {
                    0 => (rng.next_u64() % 6) as u32,
                    1 => u32::MAX,
                    _ => rng.next_u64() as u32,
                })
                .collect();
            let caught = std::panic::catch_unwind(|| (bpe.encode(&text), bpe.decode(&ids)));
            let (enc, dec) = caught.unwrap_or_else(|_| panic!("panicked on {text:?} / {ids:?}"));
            let known = text.chars().all(|c| "abc".contains(c));
            assert_eq!(enc.is_ok(), known, "{text:?}");
            assert_eq!(dec.is_ok(), ids.iter().all(|&i| i < 6), "{ids:?}");
        }
        assert!(BpeBuilder::new().build().is_err());
        assert!(BpeBuilder::new().token(0, "").is_err());
        assert!(BpeBuilder::new().token(1, "a").unwrap().build().is_err());
        let merge_to_missing = BpeBuilder::new()
            .token(0, "a")
            .and_then(|b| b.merge(0, 0, 0, 9))
            .and_then(BpeBuilder::build);
        assert!(merge_to_missing.is_err());
    }

    #[test]
    fn long_input_encodes_in_near_linear_time() {
        let bpe = fixture_bpe();
        let text = "ab".repeat(20_000);
        let start = std::time::Instant::now();
        let ids = bpe.encode(&text).unwrap();
        let took = start.elapsed();
        assert_eq!(ids, vec![3; 20_000]);
        assert!(took.as_secs_f64() < 2.0, "40k chars took {took:?}");
    }

    #[test]
    fn gpt2_byte_alphabet_maps_space_and_is_bijective() {
        let map = bytes_to_unicode();
        assert_eq!(map[0x00], '\u{0100}');
        assert_eq!(map[0x20], '\u{0120}');
        assert_eq!(map[0x21], '!');
        assert_eq!(map[0x7E], '~');
        let mut uniq = map.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 256);
    }

    #[test]
    fn gpt2_pretokenizer_splits_the_twenty_strings() {
        let cases: &[(&str, &[&str])] = &[
            ("", &[]),
            (" ", &[" "]),
            ("\n", &["\n"]),
            ("hello", &["hello"]),
            ("hello world", &["hello", " world"]),
            ("don't", &["don", "'t"]),
            ("123", &["123"]),
            ("a\nb", &["a", "\n", "b"]),
            ("  trailing  ", &[" ", " trailing", "  "]),
            ("café", &["café"]),
            ("你好", &["你好"]),
            ("🙂", &["🙂"]),
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            ("\t\t", &["\t\t"]),
            ("'s", &["'s"]),
            ("end.", &["end", "."]),
            ("a  b", &["a", " ", " b"]),
            ("line\r\n", &["line", "\r\n"]),
            ("  ", &["  "]),
            ("I\u{2019}m", &["I", "\u{2019}", "m"]),
        ];
        assert_eq!(cases.len(), 20);
        for (text, parts) in cases {
            assert_eq!(gpt2_split(text).collect::<Vec<_>>(), *parts, "{text:?}");
        }
        assert_eq!(gpt2_split(" 12").collect::<Vec<_>>(), [" 12"]);
        assert_eq!(gpt2_split("  12").collect::<Vec<_>>(), [" ", " 12"]);
        assert_eq!(
            gpt2_split("a \nb").collect::<Vec<_>>(),
            ["a", " ", "\n", "b"]
        );
        for cp in [0u32, 0x20, 0x41, 0x2019, 0x4F60, 0x1F642, 0xA0, 0x3000] {
            let s = char::from_u32(cp).unwrap().to_string();
            assert_eq!(gpt2_split(&s).collect::<Vec<_>>(), [s.as_str()]);
        }
    }

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojas-bpe-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct RmDir(std::path::PathBuf);
    impl Drop for RmDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn hf_loader_keeps_hash_merges_and_unicode_escapes() {
        let dir = RmDir(tmp_dir("hash"));
        let vocab = dir.0.join("vocab.json");
        let merges = dir.0.join("merges.txt");
        std::fs::write(&vocab, "{\"#\":0,\"##\":1}").unwrap();
        std::fs::write(&merges, "#version: 0.2\n# #\n").unwrap();
        let bpe = load_hf_gpt2(&vocab, &merges).unwrap();
        assert_eq!(bpe.encode_ordinary("###").unwrap(), vec![1, 0]);
        assert_eq!(bpe.decode_ordinary(&[1, 0]).unwrap(), "###");

        std::fs::write(&vocab, r#"{"\u0120":0,"t":1,"\u0120t":2}"#).unwrap();
        std::fs::write(&merges, "#version: 0.2\n\u{0120} t\n").unwrap();
        let bpe = load_hf_gpt2(&vocab, &merges).unwrap();
        assert_eq!(bpe.encode_ordinary(" t").unwrap(), vec![2]);
        assert_eq!(bpe.decode_ordinary(&[2]).unwrap(), " t");

        std::fs::write(&vocab, r#"{"\"":0}"#).unwrap();
        std::fs::write(&merges, "#version: 0.2\n").unwrap();
        let bpe = load_hf_gpt2(&vocab, &merges).unwrap();
        assert_eq!(bpe.decode(&[0]).unwrap(), "\"");

        std::fs::write(&vocab, r#"{"a":0,}"#).unwrap();
        assert!(load_hf_gpt2(&vocab, &merges).is_err());
        std::fs::write(&vocab, "{}").unwrap();
        assert!(load_hf_gpt2(&vocab, &merges).is_err());
        assert!(load_hf_gpt2(std::path::Path::new("/no/such/ojas-vocab.json"), &merges).is_err());
    }

    /// Ids that match tiktoken 0.12.0 `encode_ordinary` on the gpt2 pattern.
    fn twenty_gpt2_ids() -> [(&'static str, &'static [u32]); 20] {
        [
            ("", &[]),
            (" ", &[220]),
            ("\n", &[198]),
            ("hello", &[31373]),
            ("hello world", &[31373, 995]),
            ("don't", &[9099, 470]),
            ("123", &[10163]),
            ("a\nb", &[64, 198, 65]),
            ("  trailing  ", &[220, 25462, 220, 220]),
            ("café", &[66, 1878, 2634]),
            ("你好", &[19526, 254, 25001, 121]),
            ("🙂", &[8582, 25081]),
            ("Hello, world!", &[15496, 11, 995, 0]),
            ("\t\t", &[197, 197]),
            ("'s", &[338]),
            ("end.", &[437, 13]),
            ("a  b", &[64, 220, 275]),
            ("line\r\n", &[1370, 201, 198]),
            ("  ", &[220, 220]),
            ("I\u{2019}m", &[40, 447, 247, 76]),
        ]
    }

    /// The vendored GPT-2 rank table. There is no other candidate: a missing
    /// table must fail the test, never skip it.
    fn rank_table_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/gpt2")
    }

    /// `vocab.json` and `merges.txt` in `dir`, or an error naming the dir and
    /// every file that is missing.
    fn rank_table_files(dir: &Path) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
        let vocab = dir.join("vocab.json");
        let merges = dir.join("merges.txt");
        let missing: Vec<&str> = [("vocab.json", &vocab), ("merges.txt", &merges)]
            .into_iter()
            .filter(|(_, path)| !path.is_file())
            .map(|(name, _)| name)
            .collect();
        if missing.is_empty() {
            Ok((vocab, merges))
        } else {
            Err(format!(
                "rank table at {} is missing {}",
                dir.display(),
                missing.join(" and ")
            ))
        }
    }

    /// Loads the table in `dir` and asserts GPT-2's fingerprint unconditionally.
    fn load_gpt2_rank_table(dir: &Path) -> Bpe {
        let (vocab, merges) = rank_table_files(dir).unwrap_or_else(|e| panic!("{e}"));
        let bpe = load_hf_gpt2(&vocab, &merges)
            .unwrap_or_else(|e| panic!("rank table at {} failed: {e}", dir.display()));
        let piece = |id: u32, text: &str| bpe.decode(&[id]).ok().as_deref() == Some(text);
        let gpt2 = bpe.tokens.len() == 50257
            && bpe.merges.len() == 50_000
            && piece(0, "!")
            && piece(1, "\"")
            && piece(59, "\\")
            && piece(31373, "hello")
            && piece(50256, "<|endoftext|>");
        assert!(
            gpt2,
            "rank table at {} is not GPT-2's: {} pieces, {} merges",
            dir.display(),
            bpe.tokens.len(),
            bpe.merges.len()
        );
        bpe
    }

    #[test]
    fn rank_table_files_names_each_missing_file() {
        let dir = tmp_dir("rank-files");
        let _guard = RmDir(dir.clone());
        let err = rank_table_files(&dir).unwrap_err();
        assert!(err.contains("vocab.json"), "{err}");
        assert!(err.contains("merges.txt"), "{err}");
        assert!(err.contains(&dir.display().to_string()), "{err}");
        std::fs::write(dir.join("vocab.json"), "{}").unwrap();
        let err = rank_table_files(&dir).unwrap_err();
        assert!(err.contains("merges.txt"), "{err}");
        assert!(!err.contains("vocab.json"), "{err}");
        std::fs::write(dir.join("merges.txt"), "").unwrap();
        let (vocab, merges) = rank_table_files(&dir).unwrap();
        assert_eq!(vocab, dir.join("vocab.json"));
        assert_eq!(merges, dir.join("merges.txt"));
    }

    #[test]
    #[should_panic(expected = "vocab.json")]
    fn rank_table_load_panics_on_an_empty_dir() {
        let dir = tmp_dir("rank-empty");
        let _guard = RmDir(dir.clone());
        load_gpt2_rank_table(&dir);
    }

    #[test]
    #[should_panic(expected = "is not GPT-2's")]
    fn rank_table_load_panics_on_a_non_gpt2_table() {
        let dir = tmp_dir("rank-tiny");
        let _guard = RmDir(dir.clone());
        std::fs::write(dir.join("vocab.json"), r#"{"a":0}"#).unwrap();
        std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
        load_gpt2_rank_table(&dir);
    }

    #[test]
    fn verified_20_strings_match_tiktoken_encode_ordinary() {
        assert_eq!(TIKTOKEN_GPT2_BYTE_IDENTITY, "verified-20-strings");
        let bpe = load_gpt2_rank_table(&rank_table_dir());
        assert_eq!(bpe.encode_ordinary(" t").unwrap(), vec![256]);
        assert_eq!(bpe.encode_ordinary("###").unwrap(), vec![21017]);
        assert_eq!(bpe.piece_id(ENDOFTEXT), Some(50256));
        let special = bpe.encode_ordinary(ENDOFTEXT).unwrap();
        assert!(!special.contains(&50256), "{special:?}");
        // 🙂 is [8582, 25081]; its first token stops inside the character.
        assert!(bpe.decode_ordinary(&[8582]).is_err());
        assert_eq!(bpe.decode_ordinary_lossy(&[8582]).unwrap(), "\u{FFFD}");
        let mut cut = bpe.decode_bytes(&[8582]).unwrap();
        cut.extend(bpe.decode_bytes(&[25081]).unwrap());
        assert_eq!(cut, "🙂".as_bytes());
        let rows = twenty_gpt2_ids();
        assert_eq!(rows.len(), 20);
        for (text, ids) in rows {
            let got = bpe.encode_ordinary(text).unwrap();
            assert_eq!(got, ids, "{text:?}");
            assert_eq!(bpe.decode_ordinary(&got).unwrap(), text);
        }
    }
}

#[cfg(test)]
mod pre_tokenizer_tests {
    use super::*;

    /// GPT-2's own `tokenizer.json` head, as `openai-community/gpt2` ships it
    /// (the pre-tokenizer is the part that matters; the model is a stub).
    const GPT2: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
        "normalizer":null,
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
        "post_processor":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},
        "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;

    /// Qwen2/3's: a `Split` on the Qwen regex, then `ByteLevel` without its own.
    const QWEN: &str = r#"{"version":"1.0","pre_tokenizer":{"type":"Sequence","pretokenizers":[
        {"type":"Split","pattern":{"Regex":"(?i:'s|'t)|\\p{N}| ?[^\\s\\p{L}\\p{N}]+"},"behavior":"Isolated","invert":false},
        {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},
        "model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;

    fn tmp(tag: &str, body: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("ojas-pretok-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tokenizer.json");
        std::fs::write(&file, body).unwrap();
        (dir, file)
    }

    fn check(tag: &str, body: &str) -> Result<(), String> {
        let (dir, file) = tmp(tag, body);
        let r = check_gpt2_pre_tokenizer(&file).map_err(|e| e.to_string());
        let _ = std::fs::remove_dir_all(dir);
        r
    }

    fn with_pre(pre: &str) -> String {
        format!(r#"{{"pre_tokenizer":{pre},"model":{{"type":"BPE"}}}}"#)
    }

    #[test]
    fn gpt2s_pre_tokenizer_is_accepted() {
        check("gpt2", GPT2).unwrap();
        // `use_regex` absent is Hugging Face's default (true).
        check(
            "noregex",
            &with_pre(r#"{"type":"ByteLevel","add_prefix_space":false}"#),
        )
        .unwrap();
    }

    #[test]
    fn qwens_pre_tokenizer_is_refused_by_name() {
        let err = check("qwen", QWEN).unwrap_err();
        assert!(err.contains("a Sequence of [Split, ByteLevel]"), "{err}");
        assert!(err.contains("tokenizer.json"), "{err}");
    }

    #[test]
    fn every_other_pre_tokenizer_is_refused_naming_what_was_found() {
        let cases: [(&str, String, &str); 10] = [
            ("null", with_pre("null"), "null"),
            (
                "prefix",
                with_pre(r#"{"type":"ByteLevel","add_prefix_space":true,"use_regex":true}"#),
                "add_prefix_space true",
            ),
            (
                "unsetprefix",
                with_pre(r#"{"type":"ByteLevel","use_regex":true}"#),
                "add_prefix_space unset",
            ),
            (
                "noregex",
                with_pre(r#"{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}"#),
                "use_regex false",
            ),
            (
                "badregex",
                with_pre(r#"{"type":"ByteLevel","add_prefix_space":false,"use_regex":"yes"}"#),
                "non-boolean use_regex",
            ),
            (
                "badprefix",
                with_pre(r#"{"type":"ByteLevel","add_prefix_space":0}"#),
                "non-boolean add_prefix_space",
            ),
            (
                "whitespace",
                with_pre(r#"{"type":"Whitespace"}"#),
                "a Whitespace pre-tokenizer",
            ),
            (
                "notype",
                with_pre(r#"{"add_prefix_space":false}"#),
                "not an object with a type",
            ),
            (
                "string",
                with_pre(r#""ByteLevel""#),
                "not an object with a type",
            ),
            ("badtype", with_pre(r#"{"type":7}"#), "type is not a string"),
        ];
        for (tag, body, found) in cases {
            let err = check(tag, &body).unwrap_err();
            assert!(err.contains(found), "{tag}: {err}");
        }
    }

    #[test]
    fn a_missing_key_malformed_json_and_a_non_object_are_refused() {
        let err = check("nokey", r#"{"model":{}}"#).unwrap_err();
        assert!(err.contains("no pre_tokenizer key"), "{err}");
        for (tag, body) in [
            ("trailing", r#"{"pre_tokenizer":null,}"#),
            ("truncated", r#"{"pre_tokenizer":{"type":"ByteLevel""#),
            ("empty", ""),
            ("array", "[]"),
            ("dup", r#"{"pre_tokenizer":null,"pre_tokenizer":null}"#),
        ] {
            let err = check(tag, body).unwrap_err();
            assert!(err.contains("not a tokenizer.json"), "{tag}: {err}");
        }
    }

    #[test]
    fn an_oversized_tokenizer_json_is_refused_before_it_is_read() {
        let (dir, file) = tmp("cap", "{}");
        std::fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_len(HF_TEXT_CAP + 1)
            .unwrap();
        let err = check_gpt2_pre_tokenizer(&file).unwrap_err().to_string();
        let _ = std::fs::remove_dir_all(dir);
        assert!(err.contains("exceeds"), "{err}");
    }

    #[test]
    fn a_missing_file_is_an_error_not_a_pass() {
        assert!(check_gpt2_pre_tokenizer(Path::new("/no/such/ojas-tokenizer.json")).is_err());
    }

    fn write_tables(dir: &Path) {
        std::fs::write(dir.join("vocab.json"), r#"{"a":0}"#).unwrap();
        std::fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
    }

    #[test]
    fn the_directory_entry_checks_tokenizer_json_before_it_loads_the_tables() {
        let (dir, _) = tmp("dir-qwen", QWEN);
        write_tables(&dir);
        let err = load_hf_gpt2_dir(&dir).map(|_| ()).unwrap_err().to_string();
        assert!(err.contains("Sequence"), "{err}");
        // The unguarded entry on the same directory accepts it: that is the gap.
        assert!(load_hf_gpt2(&dir.join("vocab.json"), &dir.join("merges.txt")).is_ok());
        std::fs::write(dir.join("tokenizer.json"), GPT2).unwrap();
        assert!(load_hf_gpt2_dir(&dir).is_ok());
        // No tokenizer.json at all: loaded unchecked, as the original GPT-2 release is.
        std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
        assert!(load_hf_gpt2_dir(&dir).is_ok());
        // A tokenizer.json that is not readable is an error, not a skip.
        std::fs::create_dir(dir.join("tokenizer.json")).unwrap();
        assert!(load_hf_gpt2_dir(&dir).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The real Qwen3.5 `tokenizer.json` from the local Hugging Face cache,
    /// when there is one (not committed). Ignored by default: it parses a
    /// 12 MB file.
    ///
    /// ```text
    /// cargo test -p ojas-data --lib -- --ignored real_qwen
    /// ```
    #[test]
    #[ignore = "loads the real Qwen3.5 tokenizer.json (12 MB) from the local Hugging Face cache; run with --ignored real_qwen"]
    fn real_qwen35_tokenizer_json_loads_and_matches_round_trip() {
        let Some(home) = std::env::var_os("HOME") else {
            panic!("no HOME");
        };
        let hub = std::path::PathBuf::from(home).join(".cache/huggingface/hub");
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
                let bpe = load_hf_tokenizer_json(&file)
                    .unwrap_or_else(|e| panic!("{name}: load_hf_tokenizer_json failed: {e}"));
                for text in ["Hello, world!", "123456", "你好世界", "🙂🚀", "caf\u{00E9}"] {
                    let ids = bpe.encode_ordinary(text).unwrap();
                    assert_eq!(bpe.decode_ordinary(&ids).unwrap(), text, "{name}: {text:?}");
                }
                // Non-NFC input normalizes to NFC and produces identical ids.
                assert_eq!(
                    bpe.encode_ordinary("cafe\u{0301}").unwrap(),
                    bpe.encode_ordinary("caf\u{00E9}").unwrap(),
                    "{name}: NFC mismatch"
                );
                // Special tokens round-trip through encode_with_special / decode_with_special.
                if let Some(im_start) = bpe.piece_id("<|im_start|>") {
                    let prompt = "<|im_start|>user\nHello!<|im_end|>";
                    let ids = bpe.encode_with_special(prompt).unwrap();
                    assert_eq!(ids.first().copied(), Some(im_start));
                    assert_eq!(bpe.decode_with_special(&ids, false).unwrap(), prompt);
                    assert_eq!(bpe.decode_with_special(&ids, true).unwrap(), "user\nHello!");
                }
                found += 1;
            }
        }
        assert!(
            found > 0,
            "no Qwen3.5 tokenizer.json under {}",
            hub.display()
        );
        eprintln!("{found} real Qwen3.5 tokenizer.json files loaded and verified");
    }
}

#[cfg(test)]
mod tokenizer_json_tests {
    use super::*;

    fn split_with(pre: PreTokenizer, text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut i = 0;
        while let Some(end) = pre.next_piece_end(text, i) {
            out.push(&text[i..end]);
            i = end;
        }
        out
    }

    fn json_escape_str(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    /// Build a complete 256-byte base vocab plus extra pieces as a JSON object string.
    fn byte_vocab_json(extra: &[(&str, u32)]) -> String {
        let map = bytes_to_unicode();
        let mut out = String::from("{");
        for (b, ch) in map.iter().enumerate() {
            if b > 0 {
                out.push(',');
            }
            let s = ch.to_string();
            out.push_str(&json_escape_str(&s));
            out.push(':');
            out.push_str(&b.to_string());
        }
        for &(piece, id) in extra {
            out.push(',');
            out.push_str(&json_escape_str(piece));
            out.push(':');
            out.push_str(&id.to_string());
        }
        out.push('}');
        out
    }

    fn write_tmp_json(tag: &str, body: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("ojas-tokjson-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tokenizer.json");
        std::fs::write(&file, body).unwrap();
        (dir, file)
    }

    #[test]
    fn qwen2_llama3_and_o200k_splitters_match_expected_boundaries() {
        // Digits: Qwen2 splits 1-by-1, Llama-3 and o200k split 3-by-3.
        assert_eq!(
            split_with(PreTokenizer::Qwen2, "12345"),
            vec!["1", "2", "3", "4", "5"]
        );
        assert_eq!(split_with(PreTokenizer::Llama3, "12345"), vec!["123", "45"]);
        assert_eq!(split_with(PreTokenizer::O200k, "12345"), vec!["123", "45"]);

        // Case-insensitive contractions in Qwen2 and Llama-3.
        assert_eq!(
            split_with(PreTokenizer::Qwen2, "DON'T I'RE they'VE"),
            vec!["DON", "'T", " I", "'RE", " they", "'VE"]
        );
        assert_eq!(
            split_with(PreTokenizer::Llama3, "don't DON'T"),
            vec!["don", "'t", " DON", "'T"]
        );

        // Trailing newlines attached to punctuation vs whitespace newline runs.
        assert_eq!(
            split_with(PreTokenizer::Qwen2, "Hello, world!\n\n  foo\r\n  bar"),
            vec!["Hello", ",", " world", "!\n\n", " ", " foo", "\r\n", " ", " bar"]
        );

        // CJK & emoji & punctuation prefix before letters (`[^\r\n\p{L}\p{N}]?\p{L}+`, ` ?[^\s\p{L}\p{N}]+`).
        assert_eq!(
            split_with(PreTokenizer::Qwen2, "你好!world 🙂abc"),
            vec!["你好", "!world", " 🙂", "abc"]
        );

        // o200k_base: contractions attach to words; UPPER/lower transitions; slash in punct.
        assert_eq!(
            split_with(PreTokenizer::O200k, "Hello's WORLD'S foo/bar\n"),
            vec!["Hello's", " WORLD'S", " foo", "/bar", "\n"]
        );
        assert_eq!(
            split_with(PreTokenizer::O200k, "ABCDef 你A"),
            vec!["ABCDef", " 你", "A"]
        );
    }

    #[test]
    fn qwen35_tokenizer_json_with_nfc_array_merges_and_special_tokens() {
        let map = bytes_to_unicode();
        let e_acute_bytes: String = "é".as_bytes().iter().map(|&b| map[b as usize]).collect();
        let vocab = byte_vocab_json(&[
            ("he", 256),
            ("ll", 257),
            ("hello", 258),
            ("hell", 259),
            (&e_acute_bytes, 260),
        ]);
        let e_c3 = json_escape_str(&map[0xC3].to_string());
        let e_a9 = json_escape_str(&map[0xA9].to_string());
        let qwen_regex = json_escape_str(QWEN2_SPLIT_REGEX);
        let body = format!(
            r#"{{
                "version": "1.0",
                "normalizer": {{"type": "NFC"}},
                "pre_tokenizer": {{
                    "type": "Sequence",
                    "pretokenizers": [
                        {{"type": "Split", "pattern": {{"Regex": {qwen_regex}}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}}
                    ]
                }},
                "added_tokens": [
                    {{"id": 1000, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
                    {{"id": 1001, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
                    {{"id": 1002, "content": "<|im_start|>system", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
                    {{"id": 1003, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
                ],
                "model": {{
                    "type": "BPE",
                    "vocab": {vocab},
                    "merges": [
                        ["h", "e"],
                        ["l", "l"],
                        ["he", "ll"],
                        ["hell", "o"],
                        [{e_c3}, {e_a9}]
                    ]
                }}
            }}"#
        );
        let (dir, file) = write_tmp_json("qwen35", &body);
        let bpe = load_hf_tokenizer_json(&file).unwrap();
        let _ = std::fs::remove_dir_all(dir);

        // 1. Regular ASCII + merges + Qwen2 single-digit splitting.
        assert_eq!(bpe.encode_ordinary("hello").unwrap(), vec![258]);
        assert_eq!(bpe.decode_ordinary(&[258]).unwrap(), "hello");

        // 2. Non-NFC input (e + combining acute) normalizes to precomposed é -> single merged id 260!
        let nfd_ids = bpe.encode_ordinary("e\u{0301}").unwrap();
        let nfc_ids = bpe.encode_ordinary("\u{00E9}").unwrap();
        assert_eq!(nfd_ids, vec![260]);
        assert_eq!(nfd_ids, nfc_ids);
        assert_eq!(bpe.decode_ordinary(&nfd_ids).unwrap(), "\u{00E9}");

        // 3. Hangul Jamo normalizes to composed syllable.
        assert_eq!(
            bpe.encode_ordinary("\u{1112}\u{1161}\u{11AB}").unwrap(),
            bpe.encode_ordinary("\u{D55C}").unwrap()
        );

        // 4. CJK and emoji round-trip cleanly.
        for s in ["你好世界", "🙂🚀", "caf\u{00E9} 123"] {
            let ids = bpe.encode_ordinary(s).unwrap();
            assert_eq!(bpe.decode_ordinary(&ids).unwrap(), s, "{s:?}");
        }

        // 5. Special tokens: encode_ordinary encodes as ordinary text; encode_with_special
        // matches leftmost-longest (`<|im_start|>system` -> 1002 over `<|im_start|>` -> 1000).
        assert_eq!(bpe.piece_id("<|im_start|>"), Some(1000));
        assert_eq!(bpe.piece_id("<|im_end|>"), Some(1001));
        assert_eq!(bpe.piece_id("<|im_start|>system"), Some(1002));
        assert!(bpe.is_special_token(1000));
        assert!(!bpe.is_special_token(258));

        let ord = bpe.encode_ordinary("<|im_start|>hello<|im_end|>").unwrap();
        assert!(!ord.contains(&1000) && !ord.contains(&1001));

        let with_sp = bpe
            .encode_with_special("<|im_start|>system\nhello<|im_end|>")
            .unwrap();
        assert_eq!(with_sp[0], 1002);
        assert_eq!(*with_sp.last().unwrap(), 1001);
        assert_eq!(
            bpe.decode_with_special(&with_sp, false).unwrap(),
            "<|im_start|>system\nhello<|im_end|>"
        );
        assert_eq!(bpe.decode_with_special(&with_sp, true).unwrap(), "\nhello");

        // 6. Lossy decode with cut multi-byte UTF-8 right before a special token.
        let cut = [258, 0xC3, 1001];
        assert!(bpe.decode_with_special(&cut, false).is_err());
        assert_eq!(
            bpe.decode_with_special_lossy(&cut, false).unwrap(),
            "hello\u{FFFD}<|im_end|>"
        );
        assert_eq!(
            bpe.decode_with_special_lossy(&cut, true).unwrap(),
            "hello\u{FFFD}"
        );
    }

    #[test]
    fn llama3_o200k_and_gpt2_tokenizer_json_load_and_support_string_merges() {
        let vocab = byte_vocab_json(&[("12", 256), ("123", 257), ("ab", 258)]);
        // Llama-3 (cl100k) with space-delimited string merges: "1234" -> ["123", "4"] -> [257, '4']
        let llama_regex = json_escape_str(LLAMA3_SPLIT_REGEX);
        let llama_body = format!(
            r#"{{
                "version": "1.0",
                "normalizer": null,
                "pre_tokenizer": {{
                    "type": "Sequence",
                    "pretokenizers": [
                        {{"type": "Split", "pattern": {{"Regex": {llama_regex}}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}
                    ]
                }},
                "model": {{"type": "BPE", "vocab": {vocab}, "merges": ["1 2", "12 3", "a b"]}}
            }}"#
        );
        let (dir, file) = write_tmp_json("llama3", &llama_body);
        let bpe = load_hf_tokenizer_json(&file).unwrap();
        let _ = std::fs::remove_dir_all(dir);
        assert_eq!(
            bpe.encode_ordinary("1234").unwrap(),
            vec![257, u32::from(b'4')]
        );

        // Same vocab/merges under Qwen2 splits "1234" digit-by-digit, so no digit merges fire!
        let qwen_regex = json_escape_str(QWEN2_SPLIT_REGEX);
        let qwen_body = format!(
            r#"{{
                "version": "1.0",
                "normalizer": {{"type": "NFC"}},
                "pre_tokenizer": {{
                    "type": "Sequence",
                    "pretokenizers": [
                        {{"type": "Split", "pattern": {{"Regex": {qwen_regex}}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}
                    ]
                }},
                "model": {{"type": "BPE", "vocab": {vocab}, "merges": ["1 2", "12 3", "a b"]}}
            }}"#
        );
        let (dir, file) = write_tmp_json("qwen-digits", &qwen_body);
        let qwen_bpe = load_hf_tokenizer_json(&file).unwrap();
        let _ = std::fs::remove_dir_all(dir);
        assert_eq!(
            qwen_bpe.encode_ordinary("1234").unwrap(),
            vec![
                u32::from(b'1'),
                u32::from(b'2'),
                u32::from(b'3'),
                u32::from(b'4')
            ]
        );

        // GPT-2 ByteLevel(add_prefix_space=false, use_regex=true)
        let gpt2_body = format!(
            r#"{{
                "version": "1.0",
                "normalizer": null,
                "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
                "model": {{"type": "BPE", "vocab": {vocab}, "merges": ["a b"]}}
            }}"#
        );
        let (dir, file) = write_tmp_json("gpt2", &gpt2_body);
        let gpt2_bpe = load_hf_tokenizer_json(&file).unwrap();
        let _ = std::fs::remove_dir_all(dir);
        assert_eq!(gpt2_bpe.encode_ordinary("ab").unwrap(), vec![258]);

        // o200k_base
        let o200k_regex = json_escape_str(O200K_SPLIT_REGEX);
        let o200k_body = format!(
            r#"{{
                "version": "1.0",
                "normalizer": null,
                "pre_tokenizer": {{
                    "type": "Sequence",
                    "pretokenizers": [
                        {{"type": "Split", "pattern": {{"Regex": {o200k_regex}}}, "behavior": "Isolated", "invert": false}},
                        {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}
                    ]
                }},
                "model": {{"type": "BPE", "vocab": {vocab}, "merges": ["1 2", "12 3"]}}
            }}"#
        );
        let (dir, file) = write_tmp_json("o200k", &o200k_body);
        let o200k_bpe = load_hf_tokenizer_json(&file).unwrap();
        let _ = std::fs::remove_dir_all(dir);
        assert_eq!(
            o200k_bpe.encode_ordinary("1234").unwrap(),
            vec![257, u32::from(b'4')]
        );
    }

    #[test]
    fn unsupported_tokenizer_json_components_fail_closed_with_diagnostic_errors() {
        let vocab = byte_vocab_json(&[]);
        let valid_pre = r#"{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}"#;
        let cases: [(&str, String, &str); 9] = [
            (
                "unigram",
                format!(
                    r#"{{"pre_tokenizer":{valid_pre},"model":{{"type":"Unigram","vocab":[]}}}}"#
                ),
                "Unigram",
            ),
            (
                "wordpiece",
                format!(
                    r#"{{"pre_tokenizer":{valid_pre},"model":{{"type":"WordPiece","vocab":{{}}}}}}"#
                ),
                "WordPiece",
            ),
            (
                "nfkc",
                format!(
                    r#"{{"normalizer":{{"type":"NFKC"}},"pre_tokenizer":{valid_pre},"model":{{"type":"BPE","vocab":{vocab},"merges":[]}}}}"#
                ),
                "NFKC",
            ),
            (
                "unknown-regex",
                format!(
                    r#"{{"pre_tokenizer":{{"type":"Sequence","pretokenizers":[
                        {{"type":"Split","pattern":{{"Regex":"[a-z]+"}},"behavior":"Isolated","invert":false}},
                        {{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}}
                    ]}},"model":{{"type":"BPE","vocab":{vocab},"merges":[]}}}}"#
                ),
                "[a-z]+",
            ),
            (
                "split-behavior",
                format!(
                    r#"{{"pre_tokenizer":{{"type":"Sequence","pretokenizers":[
                        {{"type":"Split","pattern":{{"Regex":{}}},"behavior":"Removed","invert":false}},
                        {{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}}
                    ]}},"model":{{"type":"BPE","vocab":{vocab},"merges":[]}}}}"#,
                    json_escape_str(QWEN2_SPLIT_REGEX)
                ),
                "Removed",
            ),
            (
                "metaspace",
                format!(
                    r#"{{"pre_tokenizer":{{"type":"Metaspace"}},"model":{{"type":"BPE","vocab":{vocab},"merges":[]}}}}"#
                ),
                "Metaspace",
            ),
            (
                "byte-fallback",
                format!(
                    r#"{{"pre_tokenizer":{valid_pre},"model":{{"type":"BPE","byte_fallback":true,"vocab":{vocab},"merges":[]}}}}"#
                ),
                "byte_fallback",
            ),
            (
                "prefix-space",
                format!(
                    r#"{{"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":true,"use_regex":true}},"model":{{"type":"BPE","vocab":{vocab},"merges":[]}}}}"#
                ),
                "add_prefix_space",
            ),
            (
                "bad-merge-array",
                format!(
                    r#"{{"pre_tokenizer":{valid_pre},"model":{{"type":"BPE","vocab":{vocab},"merges":[["a"]]}}}}"#
                ),
                "expected 2",
            ),
        ];
        for (tag, body, want) in cases {
            let (dir, file) = write_tmp_json(tag, &body);
            let err = load_hf_tokenizer_json(&file).unwrap_err().to_string();
            let _ = std::fs::remove_dir_all(dir);
            assert!(err.contains(want), "{tag}: expected {want:?} in {err:?}");
        }
    }
}
