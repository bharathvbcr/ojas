//! Pure-Rust Whisper GPT-2 byte-level BPE tokenizer loaded from HuggingFace
//! `tokenizer.json` (via `ojas_io::json`, with zero extra crate dependencies).
//!
//! Supports:
//! - GPT-2 byte-to-unicode bijection and regex-equivalent pre-tokenization
//! - BPE merge encoding (for prompts/prefixes and `non_speech_tokens`)
//! - Raw-byte and UTF-8 decoding (with or without special/timestamp tokens)
//! - Dynamic resolution of all Whisper special tokens across English-only
//!   (`vocab_size = 51864`), v1/v2 multilingual (`51865`), and v3/turbo (`51866`)
//! - All 100 Whisper language codes & English aliases (`"en"`/`"english"`, `"yue"`/`"cantonese"`, ...)
//! - `split_tokens_on_unicode`, `split_tokens_on_spaces`, and `split_to_word_tokens`
//!   matching OpenAI Whisper / `faster-whisper` for DTW word-level timestamp alignment.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use std::path::Path;

use ojas_io::json::{self, JsonLimits, JsonNumber, JsonValue};

/// Maximum `tokenizer.json` file size read from disk (64 MiB; Whisper's is ~2.5 MiB).
pub const MAX_TOKENIZER_BYTES: u64 = 64 << 20;
/// Maximum text length accepted by [`WhisperTokenizer::encode`].
pub const MAX_TEXT_BYTES: usize = 1 << 24;
/// Number of Whisper timestamp tokens (`<|0.00|>` through `<|30.00|>` inclusive at 0.02s steps).
pub const NUM_TIMESTAMP_TOKENS: u32 = 1501;
/// Seconds per timestamp token step.
pub const TIMESTAMP_STEP_SECONDS: f64 = 0.02;

const NONE: u32 = u32::MAX;
const EMPTY_KEY: u64 = u64::MAX;

/// Languages without ASCII word-separating spaces where Whisper splits word
/// timestamps on Unicode boundaries rather than spaces.
const NO_SPACE_LANGUAGES: &[&str] = &["zh", "ja", "th", "lo", "my", "yue"];

/// Official Whisper languages `(iso_code, english_name)` (v1/v2 99 + v3 Cantonese `yue`).
const WHISPER_LANGUAGES: &[(&str, &str)] = &[
    ("en", "english"),
    ("zh", "chinese"),
    ("de", "german"),
    ("es", "spanish"),
    ("ru", "russian"),
    ("ko", "korean"),
    ("fr", "french"),
    ("ja", "japanese"),
    ("pt", "portuguese"),
    ("tr", "turkish"),
    ("pl", "polish"),
    ("ca", "catalan"),
    ("nl", "dutch"),
    ("ar", "arabic"),
    ("sv", "swedish"),
    ("it", "italian"),
    ("id", "indonesian"),
    ("hi", "hindi"),
    ("fi", "finnish"),
    ("vi", "vietnamese"),
    ("he", "hebrew"),
    ("uk", "ukrainian"),
    ("el", "greek"),
    ("ms", "malay"),
    ("cs", "czech"),
    ("ro", "romanian"),
    ("da", "danish"),
    ("hu", "hungarian"),
    ("ta", "tamil"),
    ("no", "norwegian"),
    ("th", "thai"),
    ("ur", "urdu"),
    ("hr", "croatian"),
    ("bg", "bulgarian"),
    ("lt", "lithuanian"),
    ("la", "latin"),
    ("mi", "maori"),
    ("ml", "malayalam"),
    ("cy", "welsh"),
    ("sk", "slovak"),
    ("te", "telugu"),
    ("fa", "persian"),
    ("lv", "latvian"),
    ("bn", "bengali"),
    ("sr", "serbian"),
    ("az", "azerbaijani"),
    ("sl", "slovenian"),
    ("kn", "kannada"),
    ("et", "estonian"),
    ("mk", "macedonian"),
    ("br", "breton"),
    ("eu", "basque"),
    ("is", "icelandic"),
    ("hy", "armenian"),
    ("ne", "nepali"),
    ("mn", "mongolian"),
    ("bs", "bosnian"),
    ("kk", "kazakh"),
    ("sq", "albanian"),
    ("sw", "swahili"),
    ("gl", "galician"),
    ("mr", "marathi"),
    ("pa", "punjabi"),
    ("si", "sinhala"),
    ("km", "khmer"),
    ("sn", "shona"),
    ("yo", "yoruba"),
    ("so", "somali"),
    ("af", "afrikaans"),
    ("oc", "occitan"),
    ("ka", "georgian"),
    ("be", "belarusian"),
    ("tg", "tajik"),
    ("sd", "sindhi"),
    ("gu", "gujarati"),
    ("am", "amharic"),
    ("yi", "yiddish"),
    ("lo", "lao"),
    ("uz", "uzbek"),
    ("fo", "faroese"),
    ("ht", "haitian creole"),
    ("ps", "pashto"),
    ("tk", "turkmen"),
    ("nn", "nynorsk"),
    ("mt", "maltese"),
    ("sa", "sanskrit"),
    ("lb", "luxembourgish"),
    ("my", "myanmar"),
    ("bo", "tibetan"),
    ("tl", "tagalog"),
    ("mg", "malagasy"),
    ("as", "assamese"),
    ("tt", "tatar"),
    ("haw", "hawaiian"),
    ("ln", "lingala"),
    ("ha", "hausa"),
    ("ba", "bashkir"),
    ("jw", "javanese"),
    ("su", "sundanese"),
    ("yue", "cantonese"),
];

/// Extra language aliases from OpenAI Whisper's `TO_LANGUAGE_CODE`.
const LANGUAGE_ALIASES: &[(&str, &str)] = &[
    ("burmese", "my"),
    ("valencian", "ca"),
    ("flemish", "nl"),
    ("haitian", "ht"),
    ("letzeburgesch", "lb"),
    ("pushto", "ps"),
    ("panjabi", "pa"),
    ("moldavian", "ro"),
    ("moldovan", "ro"),
    ("sinhalese", "si"),
    ("castilian", "es"),
    ("mandarin", "zh"),
];

/// Normalize a language code or English language name (e.g. `"English"`, `"<|es|>"`,
/// `"mandarin"`, `"yue"`) to its canonical Whisper ISO code.
pub fn normalize_language_code(lang: &str) -> Option<&'static str> {
    let trimmed = lang
        .trim()
        .strip_prefix("<|")
        .and_then(|s| s.strip_suffix("|>"))
        .unwrap_or(lang.trim());
    let lower = trimmed.to_ascii_lowercase();
    for &(code, name) in WHISPER_LANGUAGES {
        if lower == code || lower == name {
            return Some(code);
        }
    }
    for &(alias, code) in LANGUAGE_ALIASES {
        if lower == alias {
            return Some(code);
        }
    }
    None
}

/// Build the GPT-2 byte-to-unicode mapping (`byte -> char`) and its inverse
/// (`codepoint <= 323 -> Option<u8>`).
fn build_gpt2_byte_tables() -> ([char; 256], [u16; 324]) {
    let mut b2u = ['\0'; 256];
    let mut present = [false; 256];

    for b in 33u8..=126 {
        b2u[b as usize] = b as char;
        present[b as usize] = true;
    }
    for b in 161u8..=172 {
        b2u[b as usize] = b as char;
        present[b as usize] = true;
    }
    for b in 174u8..=255 {
        b2u[b as usize] = b as char;
        present[b as usize] = true;
    }

    let mut n = 0u32;
    for (b, &is_present) in present.iter().enumerate() {
        if !is_present {
            b2u[b] = char::from_u32(256 + n).expect("256 + n <= 323 is a valid Unicode scalar");
            n += 1;
        }
    }

    let mut u2b = [u16::MAX; 324];
    for (b, &ch) in b2u.iter().enumerate() {
        u2b[ch as usize] = b as u16;
    }
    (b2u, u2b)
}

fn hash_bytes(b: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (b.len() as u64);
    let (words, rest) = b.as_chunks::<8>();
    for c in words {
        let w = u64::from_le_bytes(*c);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    for &x in rest {
        h = (h.rotate_left(5) ^ u64::from(x)).wrapping_mul(K);
    }
    h ^ (h >> 29)
}

struct VocabIndex {
    slots: Vec<u32>,
    mask: usize,
}

impl VocabIndex {
    fn build(arena: &[u8], spans: &[(u32, u32)]) -> Result<Self, String> {
        let count = spans.iter().filter(|&&(s, _)| s != NONE).count();
        let slots = (count.max(1) * 2).next_power_of_two().max(16);
        let mask = slots - 1;
        let mut table = vec![0u32; slots];
        for (id, &(s, e)) in spans.iter().enumerate() {
            if s == NONE {
                continue;
            }
            let bytes = &arena[s as usize..e as usize];
            let mut i = hash_bytes(bytes) as usize & mask;
            loop {
                let cur = table[i];
                if cur == 0 {
                    table[i] = id as u32 + 1;
                    break;
                }
                let (cs, ce) = spans[cur as usize - 1];
                if &arena[cs as usize..ce as usize] == bytes {
                    return Err(format!(
                        "whisper_tok: duplicate vocabulary entry for {:?} (ids {} and {id})",
                        String::from_utf8_lossy(bytes),
                        cur - 1
                    ));
                }
                i = (i + 1) & mask;
            }
        }
        Ok(Self { slots: table, mask })
    }
}

#[derive(Clone, Copy)]
struct MergeSlot {
    key: u64,
    rank: u32,
    new: u32,
}

struct MergeTable {
    slots: Vec<MergeSlot>,
    shift: u32,
    filter: Vec<u64>,
    filter_shift: u32,
}

impl MergeTable {
    fn with_capacity(entries: usize) -> Self {
        let slots = (entries.max(1) * 2).next_power_of_two().max(16);
        let bits = (entries.max(1) * 16).next_power_of_two().max(64);
        Self {
            slots: vec![
                MergeSlot {
                    key: EMPTY_KEY,
                    rank: 0,
                    new: 0,
                };
                slots
            ],
            shift: 64 - slots.trailing_zeros(),
            filter: vec![0; bits / 64],
            filter_shift: 64 - bits.trailing_zeros(),
        }
    }

    #[inline]
    fn key(a: u32, b: u32) -> u64 {
        (u64::from(a) << 32) | u64::from(b)
    }

    #[inline]
    fn slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    #[inline]
    fn filter_bit(&self, key: u64) -> usize {
        (key.wrapping_mul(0xD6E8_FEB8_6659_FD93) >> self.filter_shift) as usize
    }

    fn insert(&mut self, a: u32, b: u32, rank: u32, new: u32) {
        let key = Self::key(a, b);
        let bit = self.filter_bit(key);
        self.filter[bit / 64] |= 1 << (bit % 64);
        let mask = self.slots.len() - 1;
        let mut i = self.slot(key);
        loop {
            let s = &mut self.slots[i];
            if s.key == EMPTY_KEY || s.key == key {
                *s = MergeSlot { key, rank, new };
                return;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = Self::key(a, b);
        let bit = self.filter_bit(key);
        if self.filter[bit / 64] & (1 << (bit % 64)) == 0 {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut i = self.slot(key);
        loop {
            let s = self.slots[i];
            if s.key == key {
                return Some((s.rank, s.new));
            }
            if s.key == EMPTY_KEY {
                return None;
            }
            i = (i + 1) & mask;
        }
    }
}

#[derive(Clone, Copy)]
struct Symbol {
    c: u32,
    prev: i32,
    next: i32,
    len: u32,
}

#[derive(Default)]
struct Scratch {
    symbols: Vec<Symbol>,
    heap: BinaryHeap<Reverse<(u32, u32, u32)>>,
}

struct AddedToken {
    bytes: Vec<u8>,
    id: u32,
}

/// Pure-Rust Whisper GPT-2 byte-level BPE tokenizer.
pub struct WhisperTokenizer {
    arena: Vec<u8>,
    spans: Vec<(u32, u32)>,
    index: VocabIndex,
    merges: MergeTable,
    byte_to_unicode: [char; 256],
    unicode_to_byte: [u16; 324],
    /// Single-byte GPT-2 token id for each raw byte `0..256` (`NONE` if absent).
    byte_token_ids: [u32; 256],
    added: Vec<AddedToken>,
    added_by_byte: Vec<Vec<u32>>,
    specials: Vec<u32>,

    // Resolved Whisper special token IDs
    sot_id: u32,
    eot_id: u32,
    transcribe_id: Option<u32>,
    translate_id: Option<u32>,
    no_timestamps_id: u32,
    no_speech_id: Option<u32>,
    start_of_lm_id: Option<u32>,
    start_of_prev_id: Option<u32>,
    timestamp_begin_id: u32,
    timestamp_end_id: u32,
    languages: Vec<(String, u32)>,
}

impl std::fmt::Debug for WhisperTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperTokenizer")
            .field("vocab_size", &self.vocab_size())
            .field("sot", &self.sot_id)
            .field("eot", &self.eot_id)
            .field("timestamp_begin", &self.timestamp_begin_id)
            .field("languages", &self.languages.len())
            .finish_non_exhaustive()
    }
}

fn as_str<'a>(j: &'a JsonValue, what: &str) -> Result<&'a str, String> {
    match j {
        JsonValue::String(s) => Ok(s),
        _ => Err(format!("whisper_tok: {what} is not a string")),
    }
}

fn as_u32(j: &JsonValue, what: &str) -> Result<u32, String> {
    match j {
        JsonValue::Number(JsonNumber::U64(v)) if *v < u64::from(u32::MAX) => Ok(*v as u32),
        _ => Err(format!("whisper_tok: {what} is not a non-negative u32 integer")),
    }
}

fn as_bool_opt(j: Option<&JsonValue>, default: bool, what: &str) -> Result<bool, String> {
    match j {
        None | Some(JsonValue::Null) => Ok(default),
        Some(JsonValue::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("whisper_tok: {what} is not a boolean")),
    }
}

impl WhisperTokenizer {
    /// Load a Whisper tokenizer from a HuggingFace `tokenizer.json` file.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = ojas_io::read_regular_text(path, MAX_TOKENIZER_BYTES, "tokenizer.json cap")
            .map_err(|e| format!("whisper_tok: {e}"))?;
        Self::from_json(&text)
    }

    /// Parse a Whisper tokenizer from the text of a HuggingFace `tokenizer.json`.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let limits = JsonLimits {
            max_depth: 16,
            max_input_bytes: MAX_TOKENIZER_BYTES as usize,
            ..JsonLimits::DEFAULT
        };
        let root = json::parse_json_with(text, &limits).map_err(|e| format!("whisper_tok: {}", e.detail()))?;
        let JsonValue::Object(mut fields) = root else {
            return Err("whisper_tok: tokenizer.json root is not an object".into());
        };
        let mut take = |key: &str| -> Option<JsonValue> {
            fields
                .iter()
                .position(|(k, _)| k == key)
                .map(|i| fields.swap_remove(i).1)
        };

        let model = take("model").ok_or("whisper_tok: missing \"model\"")?;
        let added_json = take("added_tokens");

        let JsonValue::Object(mut model_fields) = model else {
            return Err("whisper_tok: \"model\" is not an object".into());
        };
        let mut take_model = |key: &str| -> Option<JsonValue> {
            model_fields
                .iter()
                .position(|(k, _)| k == key)
                .map(|i| model_fields.swap_remove(i).1)
        };

        let model_type = take_model("type").ok_or("whisper_tok: missing model.type")?;
        if as_str(&model_type, "model.type")? != "BPE" {
            return Err("whisper_tok: only BPE models are supported".into());
        }

        let Some(JsonValue::Object(vocab_entries)) = take_model("vocab") else {
            return Err("whisper_tok: model.vocab is missing or not an object".into());
        };
        let Some(JsonValue::Array(merge_entries)) = take_model("merges") else {
            return Err("whisper_tok: model.merges is missing or not an array".into());
        };

        // Parse added_tokens list first so we know total vocab_size = max_id + 1.
        let mut parsed_added: Vec<(u32, String, bool)> = Vec::new();
        if let Some(aj) = added_json {
            match aj {
                JsonValue::Null => {}
                JsonValue::Array(list) => {
                    for item in list {
                        let content = as_str(
                            item.get("content")
                                .ok_or("whisper_tok: added_tokens entry missing \"content\"")?,
                            "added_tokens.content",
                        )?
                        .to_string();
                        if content.is_empty() {
                            return Err("whisper_tok: added_tokens entry has empty content".into());
                        }
                        let id = as_u32(
                            item.get("id").ok_or("whisper_tok: added_tokens entry missing \"id\"")?,
                            "added_tokens.id",
                        )?;
                        let special = as_bool_opt(item.get("special"), false, "added_tokens.special")?;
                        parsed_added.push((id, content, special));
                    }
                }
                _ => return Err("whisper_tok: added_tokens is not an array".into()),
            }
        }

        let mut max_id: Option<u32> = None;
        let mut total_bytes: usize = 0;
        for (text_k, idj) in &vocab_entries {
            let id = as_u32(idj, "model.vocab id")?;
            max_id = Some(max_id.map_or(id, |m| m.max(id)));
            total_bytes = total_bytes
                .checked_add(text_k.len())
                .ok_or("whisper_tok: vocab byte length overflow")?;
        }
        for (id, content, _) in &parsed_added {
            max_id = Some(max_id.map_or(*id, |m| m.max(*id)));
            total_bytes = total_bytes
                .checked_add(content.len())
                .ok_or("whisper_tok: vocab byte length overflow")?;
        }
        let vocab_len = max_id
            .ok_or("whisper_tok: empty vocabulary")?
            .checked_add(1)
            .ok_or("whisper_tok: vocab_size overflow")? as usize;
        if vocab_len >= (1 << 24) {
            return Err(format!("whisper_tok: vocab_size {vocab_len} exceeds sanity limit"));
        }
        if total_bytes >= u32::MAX as usize {
            return Err("whisper_tok: vocabulary text exceeds u32 arena".into());
        }

        let mut arena = Vec::with_capacity(total_bytes);
        let mut spans = vec![(NONE, NONE); vocab_len];

        for (token_text, idj) in &vocab_entries {
            let id = as_u32(idj, "model.vocab id")? as usize;
            if spans[id].0 != NONE {
                return Err(format!("whisper_tok: duplicate vocabulary id {id}"));
            }
            let start = arena.len() as u32;
            arena.extend_from_slice(token_text.as_bytes());
            spans[id] = (start, arena.len() as u32);
        }
        drop(vocab_entries);

        let mut added = Vec::with_capacity(parsed_added.len());
        let mut specials = Vec::new();
        for (id, content, special) in parsed_added {
            let idx = id as usize;
            if spans[idx].0 != NONE {
                let (s, e) = spans[idx];
                if &arena[s as usize..e as usize] != content.as_bytes() {
                    return Err(format!(
                        "whisper_tok: added token id {id} ({content:?}) conflicts with vocab entry {:?}",
                        String::from_utf8_lossy(&arena[s as usize..e as usize])
                    ));
                }
            } else {
                let start = arena.len() as u32;
                arena.extend_from_slice(content.as_bytes());
                spans[idx] = (start, arena.len() as u32);
            }
            if !added.iter().any(|a: &AddedToken| a.id == id) {
                added.push(AddedToken {
                    bytes: content.into_bytes(),
                    id,
                });
            }
            if special {
                specials.push(id);
            }
        }
        specials.sort_unstable();
        specials.dedup();

        let mut added_by_byte = vec![Vec::new(); 256];
        for (i, a) in added.iter().enumerate() {
            added_by_byte[a.bytes[0] as usize].push(i as u32);
        }
        for list in &mut added_by_byte {
            list.sort_by_key(|&i| Reverse(added[i as usize].bytes.len()));
        }

        let index = VocabIndex::build(&arena, &spans)?;
        let (byte_to_unicode, unicode_to_byte) = build_gpt2_byte_tables();

        let lookup_raw = |bytes: &[u8]| -> Option<u32> {
            let mut i = hash_bytes(bytes) as usize & index.mask;
            loop {
                let cur = index.slots[i];
                if cur == 0 {
                    return None;
                }
                let (cs, ce) = spans[cur as usize - 1];
                if &arena[cs as usize..ce as usize] == bytes {
                    return Some(cur - 1);
                }
                i = (i + 1) & index.mask;
            }
        };

        let mut byte_token_ids = [NONE; 256];
        let mut utf8_buf = [0u8; 4];
        for (b, &ch) in byte_to_unicode.iter().enumerate() {
            let enc = ch.encode_utf8(&mut utf8_buf).as_bytes();
            if let Some(id) = lookup_raw(enc) {
                byte_token_ids[b] = id;
            }
        }

        let mut merges = MergeTable::with_capacity(merge_entries.len());
        let mut joined = Vec::new();
        for (rank, entry) in merge_entries.iter().enumerate() {
            let rank = u32::try_from(rank).map_err(|_| "whisper_tok: too many merges")?;
            let (a, b): (&str, &str) = match entry {
                JsonValue::Array(pair) => match pair.as_slice() {
                    [JsonValue::String(a), JsonValue::String(b)] => (a.as_str(), b.as_str()),
                    _ => return Err(format!("whisper_tok: merge {rank} is not a 2-string array")),
                },
                JsonValue::String(s) => {
                    let mut parts = s.split(' ');
                    match (parts.next(), parts.next(), parts.next()) {
                        (Some(a), Some(b), None) => (a, b),
                        _ => {
                            return Err(format!(
                                "whisper_tok: merge {rank} ({s:?}) is not two space-separated tokens"
                            ))
                        }
                    }
                }
                _ => return Err(format!("whisper_tok: merge {rank} is neither array nor string")),
            };
            let ida = lookup_raw(a.as_bytes())
                .ok_or_else(|| format!("whisper_tok: merge {rank} left token {a:?} not in vocab"))?;
            let idb = lookup_raw(b.as_bytes())
                .ok_or_else(|| format!("whisper_tok: merge {rank} right token {b:?} not in vocab"))?;
            joined.clear();
            joined.extend_from_slice(a.as_bytes());
            joined.extend_from_slice(b.as_bytes());
            let merged = lookup_raw(&joined)
                .ok_or_else(|| format!("whisper_tok: merge {rank} result {a:?}+{b:?} not in vocab"))?;
            merges.insert(ida, idb, rank, merged);
        }

        // Resolve required Whisper special tokens.
        let sot_id = lookup_raw(b"<|startoftranscript|>")
            .ok_or("whisper_tok: missing required special token <|startoftranscript|>")?;
        let eot_id = lookup_raw(b"<|endoftext|>").ok_or("whisper_tok: missing required special token <|endoftext|>")?;
        let no_timestamps_id =
            lookup_raw(b"<|notimestamps|>").ok_or("whisper_tok: missing required special token <|notimestamps|>")?;
        let timestamp_begin_id =
            lookup_raw(b"<|0.00|>").ok_or("whisper_tok: missing required special token <|0.00|>")?;
        let timestamp_end_id = lookup_raw(b"<|30.00|>").unwrap_or_else(|| {
            timestamp_begin_id
                .saturating_add(NUM_TIMESTAMP_TOKENS - 1)
                .min(vocab_len.saturating_sub(1) as u32)
        });
        if timestamp_end_id < timestamp_begin_id {
            return Err(format!(
                "whisper_tok: <|30.00|> ({timestamp_end_id}) precedes <|0.00|> ({timestamp_begin_id})"
            ));
        }

        let transcribe_id = lookup_raw(b"<|transcribe|>");
        let translate_id = lookup_raw(b"<|translate|>");
        let no_speech_id = lookup_raw(b"<|nospeech|>").or_else(|| lookup_raw(b"<|nocaptions|>"));
        let start_of_lm_id = lookup_raw(b"<|startoflm|>");
        let start_of_prev_id = lookup_raw(b"<|startofprev|>");

        let mut languages = Vec::new();
        for &(code, _) in WHISPER_LANGUAGES {
            let tag = format!("<|{code}|>");
            if let Some(id) = lookup_raw(tag.as_bytes()) {
                languages.push((code.to_string(), id));
            }
        }

        // Ensure all resolved Whisper control/timestamp tokens are marked special even
        // if a minimal tokenizer.json omitted `special: true`.
        for id in [sot_id, eot_id, no_timestamps_id]
            .into_iter()
            .chain(transcribe_id)
            .chain(translate_id)
            .chain(no_speech_id)
            .chain(start_of_lm_id)
            .chain(start_of_prev_id)
            .chain(languages.iter().map(|(_, id)| *id))
            .chain(timestamp_begin_id..=timestamp_end_id)
        {
            specials.push(id);
        }
        specials.sort_unstable();
        specials.dedup();

        Ok(Self {
            arena,
            spans,
            index,
            merges,
            byte_to_unicode,
            unicode_to_byte,
            byte_token_ids,
            added,
            added_by_byte,
            specials,
            sot_id,
            eot_id,
            transcribe_id,
            translate_id,
            no_timestamps_id,
            no_speech_id,
            start_of_lm_id,
            start_of_prev_id,
            timestamp_begin_id,
            timestamp_end_id,
            languages,
        })
    }

    /// Total vocabulary size (`max_token_id + 1`).
    pub fn vocab_size(&self) -> usize {
        self.spans.len()
    }

    /// Look up a token ID by its exact vocabulary string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.lookup(token.as_bytes())
    }

    /// Look up a token's raw vocabulary string by ID.
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        let &(s, e) = self.spans.get(id as usize)?;
        if s == NONE {
            return None;
        }
        std::str::from_utf8(&self.arena[s as usize..e as usize]).ok()
    }

    /// Returns `true` if `id` is a special or timestamp control token.
    pub fn is_special(&self, id: u32) -> bool {
        self.specials.binary_search(&id).is_ok()
    }

    /// `<|startoftranscript|>`
    pub fn sot(&self) -> u32 {
        self.sot_id
    }

    /// `<|endoftext|>`
    pub fn eot(&self) -> u32 {
        self.eot_id
    }

    /// `<|transcribe|>` (present on multilingual models).
    pub fn transcribe(&self) -> Option<u32> {
        self.transcribe_id
    }

    /// `<|translate|>` (present on multilingual models).
    pub fn translate(&self) -> Option<u32> {
        self.translate_id
    }

    /// `<|notimestamps|>`
    pub fn no_timestamps(&self) -> u32 {
        self.no_timestamps_id
    }

    /// `<|nospeech|>` (v3/turbo) or `<|nocaptions|>` (v1/v2).
    pub fn no_speech(&self) -> Option<u32> {
        self.no_speech_id
    }

    /// `<|startoflm|>`
    pub fn start_of_lm(&self) -> Option<u32> {
        self.start_of_lm_id
    }

    /// `<|startofprev|>`
    pub fn start_of_prev(&self) -> Option<u32> {
        self.start_of_prev_id
    }

    /// `<|0.00|>` — first timestamp token ID.
    pub fn timestamp_begin(&self) -> u32 {
        self.timestamp_begin_id
    }

    /// `<|30.00|>` — last timestamp token ID (`timestamp_begin + 1500` on standard Whisper).
    pub fn timestamp_end(&self) -> u32 {
        self.timestamp_end_id
    }

    /// Returns `true` if `id` falls in `[timestamp_begin, timestamp_end]`.
    pub fn is_timestamp(&self, id: u32) -> bool {
        id >= self.timestamp_begin_id && id <= self.timestamp_end_id
    }

    /// Convert a timestamp token ID to seconds (`0.00..=30.00` in 0.02s steps).
    pub fn timestamp_seconds(&self, id: u32) -> Option<f64> {
        if !self.is_timestamp(id) {
            return None;
        }
        Some(f64::from(id - self.timestamp_begin_id) * TIMESTAMP_STEP_SECONDS)
    }

    /// Returns `true` if this tokenizer carries multilingual language tokens.
    pub fn is_multilingual(&self) -> bool {
        !self.languages.is_empty()
    }

    /// Look up the Whisper language token ID for an ISO code or English name
    /// (e.g. `"en"`, `"English"`, `"es"`, `"mandarin"`, `"yue"`).
    pub fn language_token(&self, lang: &str) -> Option<u32> {
        let code = normalize_language_code(lang)?;
        self.languages.iter().find(|(c, _)| c == code).map(|(_, id)| *id)
    }

    /// All `(iso_code, token_id)` pairs present in this tokenizer.
    pub fn all_language_tokens(&self) -> Vec<(String, u32)> {
        self.languages.clone()
    }

    /// Build the initial Whisper decoder prompt sequence:
    /// - Multilingual: `[<|startoftranscript|>, <|lang|>, <|transcribe|translate|>, (<|notimestamps|>)]`
    /// - English-only: `[<|startoftranscript|>, (<|notimestamps|>)]`
    pub fn sot_sequence(
        &self,
        language: Option<&str>,
        translate: bool,
        include_timestamps: bool,
    ) -> Result<Vec<u32>, String> {
        let mut seq = Vec::with_capacity(4);
        seq.push(self.sot_id);

        if self.is_multilingual() {
            let lang = language.unwrap_or("en");
            let lang_id = self
                .language_token(lang)
                .ok_or_else(|| format!("whisper_tok: unsupported language {lang:?}"))?;
            seq.push(lang_id);
            let task_id = if translate {
                self.translate_id
                    .ok_or("whisper_tok: tokenizer has no <|translate|> token")?
            } else {
                self.transcribe_id
                    .ok_or("whisper_tok: tokenizer has no <|transcribe|> token")?
            };
            seq.push(task_id);
        } else {
            if let Some(lang) = language {
                if normalize_language_code(lang) != Some("en") {
                    return Err(format!(
                        "whisper_tok: English-only tokenizer does not support language {lang:?}"
                    ));
                }
            }
            if translate {
                return Err("whisper_tok: English-only tokenizer does not support translate".into());
            }
        }

        if !include_timestamps {
            seq.push(self.no_timestamps_id);
        }
        Ok(seq)
    }

    /// Sorted, deduplicated list of non-speech token IDs matching OpenAI Whisper's
    /// `Tokenizer.non_speech_tokens` (`suppress_tokens = [-1]` expansion).
    pub fn non_speech_tokens(&self) -> Vec<u32> {
        const SINGLE_SYMBOLS: &[&str] = &[
            "\"", "#", "$", "%", "&", "(", ")", "*", "+", "/", ":", ";", "<", "=", ">", "@", "[", "\\", "]", "^", "_",
            "`", "{", "|", "}", "~", "「", "」", "『", "』",
        ];
        const MULTI_SYMBOLS: &[&str] = &[
            "<<",
            ">>",
            "<<<",
            ">>>",
            "--",
            "---",
            "-(",
            "[\"'",
            "((",
            "))",
            "(((",
            ")))",
            "[[",
            "]]",
            "{{",
            "}}",
            "♪♪",
            "♪♪♪",
        ];
        const MISC_SYMBOLS: &[&str] = &["♩", "♪", "♫", "♬", "♭", "♮", "♯"];

        let mut result = BTreeSet::new();

        // Suppress hyphens and apostrophes only when preceded by a space (keep in-word contractions/compounds).
        for s in [" -", " '"] {
            if let Ok(toks) = self.encode(s) {
                if toks.len() == 1 {
                    result.insert(toks[0]);
                }
            }
        }

        for &sym in SINGLE_SYMBOLS.iter().chain(MULTI_SYMBOLS.iter()) {
            let spaced = format!(" {sym}");
            for candidate in [sym, spaced.as_str()] {
                if let Ok(toks) = self.encode(candidate) {
                    if toks.len() == 1 {
                        result.insert(toks[0]);
                    }
                }
            }
        }

        for &sym in MISC_SYMBOLS {
            let spaced = format!(" {sym}");
            for candidate in [sym, spaced.as_str()] {
                if let Ok(toks) = self.encode(candidate) {
                    if let Some(&first) = toks.first() {
                        result.insert(first);
                    }
                }
            }
        }

        result.into_iter().collect()
    }

    /// Encode UTF-8 text (including any literal Whisper special tokens such as `<|en|>`)
    /// into token IDs via GPT-2 byte-level BPE.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        if text.len() > MAX_TEXT_BYTES {
            return Err(format!(
                "whisper_tok: text length {} exceeds {MAX_TEXT_BYTES}-byte limit",
                text.len()
            ));
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut scratch = Scratch::default();
        let bytes = text.as_bytes();
        let (mut seg, mut i) = (0usize, 0usize);

        while i < bytes.len() {
            let cands = &self.added_by_byte[bytes[i] as usize];
            if !cands.is_empty() {
                if let Some(&idx) = cands
                    .iter()
                    .find(|&&c| bytes[i..].starts_with(&self.added[c as usize].bytes))
                {
                    self.encode_plain(&text[seg..i], &mut out, &mut scratch)?;
                    let tok = &self.added[idx as usize];
                    out.push(tok.id);
                    i += tok.bytes.len();
                    seg = i;
                    continue;
                }
            }
            i += text[i..].chars().next().map_or(1, char::len_utf8);
        }
        self.encode_plain(&text[seg..], &mut out, &mut scratch)?;
        Ok(out)
    }

    /// Decode token IDs into raw bytes (prior to UTF-8 conversion).
    /// When `skip_special_tokens` is `true`, special and timestamp tokens are omitted.
    pub fn decode_bytes(&self, ids: &[u32], skip_special_tokens: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let special = self.is_special(id);
            if skip_special_tokens && special {
                continue;
            }
            let Some(tok) = self.id_to_token(id) else {
                continue;
            };
            if special {
                out.extend_from_slice(tok.as_bytes());
            } else {
                self.push_gpt2_token_bytes(tok, &mut out);
            }
        }
        out
    }

    /// Decode token IDs into UTF-8 text (lossy on any incomplete trailing byte sequence).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let bytes = self.decode_bytes(ids, skip_special_tokens);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode token IDs keeping `<|0.00|>`..`<|30.00|>` timestamp markers while skipping
    /// all other special tokens, matching OpenAI Whisper's `decode_with_timestamps`.
    pub fn decode_with_timestamps(&self, ids: &[u32]) -> String {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if self.is_timestamp(id) {
                if let Some(tok) = self.id_to_token(id) {
                    out.extend_from_slice(tok.as_bytes());
                }
                continue;
            }
            if self.is_special(id) {
                continue;
            }
            if let Some(tok) = self.id_to_token(id) {
                self.push_gpt2_token_bytes(tok, &mut out);
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Group a token sequence into complete UTF-8 subwords `(words, word_tokens)`,
    /// merging any multi-token UTF-8 byte sequences (e.g. CJK characters or emoji).
    /// Matches OpenAI Whisper `Tokenizer.split_tokens_on_unicode`.
    pub fn split_tokens_on_unicode(&self, tokens: &[u32]) -> (Vec<String>, Vec<Vec<u32>>) {
        let mut words: Vec<String> = Vec::new();
        let mut word_tokens: Vec<Vec<u32>> = Vec::new();
        let mut cur_tokens: Vec<u32> = Vec::new();
        let mut cur_bytes: Vec<u8> = Vec::new();

        for &token in tokens {
            cur_tokens.push(token);
            if self.is_special(token) {
                if let Some(tok) = self.id_to_token(token) {
                    cur_bytes.extend_from_slice(tok.as_bytes());
                }
            } else if let Some(tok) = self.id_to_token(token) {
                self.push_gpt2_token_bytes(tok, &mut cur_bytes);
            }

            if let Ok(valid) = std::str::from_utf8(&cur_bytes) {
                words.push(valid.to_string());
                word_tokens.push(std::mem::take(&mut cur_tokens));
                cur_bytes.clear();
            }
        }

        if !cur_tokens.is_empty() {
            words.push(String::from_utf8_lossy(&cur_bytes).into_owned());
            word_tokens.push(cur_tokens);
        }

        (words, word_tokens)
    }

    /// Group a token sequence into space-delimited words `(words, word_tokens)`
    /// (with punctuation and special tokens split into their own slots for later
    /// punctuation merging). Matches OpenAI Whisper `Tokenizer.split_tokens_on_spaces`.
    pub fn split_tokens_on_spaces(&self, tokens: &[u32]) -> (Vec<String>, Vec<Vec<u32>>) {
        let (subwords, subword_tokens_list) = self.split_tokens_on_unicode(tokens);
        let mut words: Vec<String> = Vec::new();
        let mut word_tokens: Vec<Vec<u32>> = Vec::new();

        for (subword, sub_tokens) in subwords.into_iter().zip(subword_tokens_list) {
            let is_special = sub_tokens.first().is_some_and(|&id| self.is_special(id));
            let with_space = subword.starts_with(' ');
            let trimmed = subword.trim();
            let is_punct = !trimmed.is_empty() && trimmed.chars().all(is_whisper_punctuation);

            if is_special || with_space || is_punct || words.is_empty() {
                words.push(subword);
                word_tokens.push(sub_tokens);
            } else {
                words.last_mut().expect("words non-empty").push_str(&subword);
                word_tokens
                    .last_mut()
                    .expect("word_tokens non-empty")
                    .extend(sub_tokens);
            }
        }

        (words, word_tokens)
    }

    /// Split tokens into words using `split_tokens_on_unicode` for space-less languages
    /// (`zh`, `ja`, `th`, `lo`, `my`, `yue`) and `split_tokens_on_spaces` for all others.
    pub fn split_to_word_tokens(&self, tokens: &[u32], language: Option<&str>) -> (Vec<String>, Vec<Vec<u32>>) {
        let use_unicode = language
            .and_then(normalize_language_code)
            .is_some_and(|code| NO_SPACE_LANGUAGES.contains(&code));
        if use_unicode {
            self.split_tokens_on_unicode(tokens)
        } else {
            self.split_tokens_on_spaces(tokens)
        }
    }

    // ---- internals ---------------------------------------------------------

    fn lookup(&self, s: &[u8]) -> Option<u32> {
        let mut i = hash_bytes(s) as usize & self.index.mask;
        loop {
            let cur = self.index.slots[i];
            if cur == 0 {
                return None;
            }
            let (cs, ce) = self.spans[cur as usize - 1];
            if &self.arena[cs as usize..ce as usize] == s {
                return Some(cur - 1);
            }
            i = (i + 1) & self.index.mask;
        }
    }

    fn push_gpt2_token_bytes(&self, token_str: &str, out: &mut Vec<u8>) {
        for ch in token_str.chars() {
            let cp = ch as usize;
            if cp < self.unicode_to_byte.len() && self.unicode_to_byte[cp] != u16::MAX {
                out.push(self.unicode_to_byte[cp] as u8);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>, scratch: &mut Scratch) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        for piece in gpt2_pretokenize(text) {
            self.bpe_piece(piece.as_bytes(), out, scratch)?;
        }
        Ok(())
    }

    fn bpe_piece(&self, raw_bytes: &[u8], out: &mut Vec<u32>, scratch: &mut Scratch) -> Result<(), String> {
        if raw_bytes.is_empty() {
            return Ok(());
        }

        let syms = &mut scratch.symbols;
        syms.clear();
        let mut utf8_buf = [0u8; 4];
        for (i, &b) in raw_bytes.iter().enumerate() {
            let id = self.byte_token_ids[b as usize];
            let id = if id != NONE {
                id
            } else {
                let ch = self.byte_to_unicode[b as usize];
                let enc = ch.encode_utf8(&mut utf8_buf).as_bytes();
                self.lookup(enc)
                    .ok_or_else(|| format!("whisper_tok: byte 0x{b:02X} (char {:?}) missing from vocabulary", ch))?
            };
            syms.push(Symbol {
                c: id,
                prev: i as i32 - 1,
                next: -1,
                len: 1,
            });
        }

        let n = syms.len();
        for (i, s) in syms.iter_mut().enumerate() {
            s.next = if i + 1 < n { i as i32 + 1 } else { -1 };
        }

        let heap = &mut scratch.heap;
        heap.clear();
        for i in 0..n - 1 {
            if let Some((rank, new)) = self.merges.get(syms[i].c, syms[i + 1].c) {
                heap.push(Reverse((rank, i as u32, new)));
            }
        }

        while let Some(Reverse((_, pos, new))) = heap.pop() {
            let pos = pos as usize;
            if syms[pos].len == 0 || syms[pos].next == -1 {
                continue;
            }
            let next_pos = syms[pos].next as usize;
            let right = syms[next_pos];
            match self.merges.get(syms[pos].c, right.c) {
                Some((_, n2)) if n2 == new => {}
                _ => continue,
            }
            syms[pos].c = new;
            syms[pos].len += right.len;
            syms[pos].next = right.next;
            syms[next_pos].len = 0;
            if right.next > -1 && (right.next as usize) < n {
                syms[right.next as usize].prev = pos as i32;
            }
            let cur = syms[pos];
            if cur.prev >= 0 {
                let prev = syms[cur.prev as usize];
                if let Some((rank, nn)) = self.merges.get(prev.c, cur.c) {
                    heap.push(Reverse((rank, cur.prev as u32, nn)));
                }
            }
            if cur.next >= 0 && (cur.next as usize) < n {
                let next = syms[cur.next as usize];
                if let Some((rank, nn)) = self.merges.get(cur.c, next.c) {
                    heap.push(Reverse((rank, pos as u32, nn)));
                }
            }
        }

        out.extend(syms.iter().filter(|s| s.len != 0).map(|s| s.c));
        Ok(())
    }
}

/// Pure-Rust implementation of GPT-2's pre-tokenization regex:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let rest = &text[i..];

        // 1. Contractions: 's | 't | 're | 've | 'm | 'll | 'd
        if rest.starts_with("'re") || rest.starts_with("'ve") || rest.starts_with("'ll") {
            pieces.push(&text[i..i + 3]);
            i += 3;
            continue;
        }
        if rest.starts_with("'s") || rest.starts_with("'t") || rest.starts_with("'m") || rest.starts_with("'d") {
            pieces.push(&text[i..i + 2]);
            i += 2;
            continue;
        }

        // 2. Optional single ASCII space followed by \p{L}+, \p{N}+, or [^\s\p{L}\p{N}]+
        let body_start = if bytes[i] == b' ' && i + 1 < len {
            let next_ch = text[i + 1..].chars().next().expect("non-empty slice");
            if !next_ch.is_whitespace() {
                i + 1
            } else {
                i
            }
        } else {
            i
        };

        let first_ch = text[body_start..].chars().next().expect("non-empty slice");
        if first_ch.is_alphabetic() {
            let mut end = body_start + first_ch.len_utf8();
            for ch in text[end..].chars() {
                if ch.is_alphabetic() {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }
        if first_ch.is_numeric() {
            let mut end = body_start + first_ch.len_utf8();
            for ch in text[end..].chars() {
                if ch.is_numeric() {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }
        if !first_ch.is_whitespace() {
            let mut end = body_start + first_ch.len_utf8();
            for ch in text[end..].chars() {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }

        // 3. Whitespace: \s+(?!\S) | \s+
        let mut end = i;
        let mut last_ws_start = i;
        let mut ws_count = 0usize;
        for ch in text[i..].chars() {
            if ch.is_whitespace() {
                last_ws_start = end;
                end += ch.len_utf8();
                ws_count += 1;
            } else {
                break;
            }
        }
        if end < len && ws_count > 1 {
            // Followed by non-whitespace: leave the final whitespace char for the next match.
            pieces.push(&text[i..last_ws_start]);
            i = last_ws_start;
        } else {
            pieces.push(&text[i..end]);
            i = end;
        }
    }

    pieces
}

#[inline]
fn is_whisper_punctuation(ch: char) -> bool {
    ch.is_ascii_punctuation()
        || matches!(
            ch,
            '—' | '–'
                | '…'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '«'
                | '»'
                | '¡'
                | '¿'
                | '。'
                | '、'
                | '，'
                | '！'
                | '？'
                | '：'
                | '；'
                | '「'
                | '」'
                | '『'
                | '』'
        )
}
