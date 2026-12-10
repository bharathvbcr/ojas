//! Headerless little-endian `u16` and `u32` token bins, and FineWeb 256×`i32`
//! headers: `magic` 20240520 at word 0 for `u16` streams (version 1),
//! and `magic` 20240801 for `u32` streams (version 7 or 1), token count at word 2.
//!
//! Reads are positioned. A shard is not loaded with `fs::read`.
//! [`TokenBin::from_file`] reads a file the caller opened;
//! [`TokenBin::open`] and the `open_*` helpers open a path. Both refuse
//! anything but a regular file.

use crate::error::DataError;
use std::fs::File;
use std::path::Path;

pub const FINEWEB_MAGIC: i32 = 20240520;
pub const FINEWEB_VERSION: i32 = 1;
pub const FINEWEB_U32_MAGIC: i32 = 20240801;
pub const FINEWEB_U32_VERSION: i32 = 7;
pub const FINEWEB_HEADER_BYTES: u64 = 256 * 4;

/// Token stream word width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TokenWidth {
    U16,
    U32,
}

impl TokenWidth {
    #[inline]
    pub const fn bytes_per_token(self) -> usize {
        match self {
            TokenWidth::U16 => 2,
            TokenWidth::U32 => 4,
        }
    }
}

#[derive(Debug)]
pub struct TokenBin {
    file: File,
    /// Byte offset of token 0.
    data_offset: u64,
    len_tokens: u64,
    width: TokenWidth,
}

/// How a token bin's bytes are laid out. [`TokenBin::from_file`] and
/// [`TokenBin::open`] take one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinLayout {
    /// Little-endian tokens from byte 0. A byte length that is not a whole
    /// number of tokens is an error; the whole-token prefix is not returned.
    Headerless(TokenWidth),
    /// FineWeb header: 256 little-endian `i32`s, then `u16` tokens (magic
    /// [`FINEWEB_MAGIC`], version 1) or `u32` tokens (magic
    /// [`FINEWEB_U32_MAGIC`], version 7 or 1). Any other magic is an error,
    /// and the byte length must be exactly the header plus the token count's
    /// bytes. `None` takes the width the magic names; `Some(width)` also
    /// requires that width.
    FineWeb(Option<TokenWidth>),
}

impl TokenBin {
    /// Headerless `u16` little-endian stream. An odd file length is an error.
    /// The first even prefix is not returned.
    pub fn open_headerless(path: &Path) -> Result<Self, DataError> {
        Self::open_headerless_u16(path)
    }

    /// Headerless `u16` little-endian stream. Explicit alias for [`Self::open_headerless`].
    pub fn open_headerless_u16(path: &Path) -> Result<Self, DataError> {
        Self::open(path, BinLayout::Headerless(TokenWidth::U16))
    }

    /// Headerless `u32` little-endian stream. A file length not divisible by 4 is an error.
    /// The first multiple-of-4 prefix is not returned.
    pub fn open_headerless_u32(path: &Path) -> Result<Self, DataError> {
        Self::open(path, BinLayout::Headerless(TokenWidth::U32))
    }

    /// Headerless little-endian stream with specified [`TokenWidth`].
    pub fn open_headerless_with_width(path: &Path, width: TokenWidth) -> Result<Self, DataError> {
        Self::open(path, BinLayout::Headerless(width))
    }

    /// FineWeb header with either token width ([`BinLayout::FineWeb`] `None`).
    pub fn open_fineweb(path: &Path) -> Result<Self, DataError> {
        Self::open(path, BinLayout::FineWeb(None))
    }

    /// FineWeb `u16` header (magic [`FINEWEB_MAGIC`], version 1).
    pub fn open_fineweb_u16(path: &Path) -> Result<Self, DataError> {
        Self::open(path, BinLayout::FineWeb(Some(TokenWidth::U16)))
    }

    /// FineWeb `u32` header (magic [`FINEWEB_U32_MAGIC`], version 7 or 1).
    pub fn open_fineweb_u32(path: &Path) -> Result<Self, DataError> {
        Self::open(path, BinLayout::FineWeb(Some(TokenWidth::U32)))
    }

    /// Open `path` and read it as `layout` ([`Self::from_file`]). A path that
    /// names anything but a regular file is refused before it is opened, so a
    /// FIFO cannot block the open; [`Self::from_file`] checks the opened file
    /// again. Errors start with the path.
    pub fn open(path: &Path, layout: BinLayout) -> Result<Self, DataError> {
        let what = path.display();
        let meta = std::fs::metadata(path).map_err(|e| DataError::new(format!("{what}: {e}")))?;
        if !meta.is_file() {
            return Err(DataError::new(format!("{what}: not a regular file")));
        }
        let file = File::open(path).map_err(|e| DataError::new(format!("{what}: {e}")))?;
        Self::from_file(file, layout).map_err(|e| DataError::new(format!("{what}: {}", e.detail())))
    }

    /// Read a file the caller already opened (for example with
    /// `O_NOFOLLOW`) as `layout`. Anything but a regular file is refused
    /// before a byte is read, as `ojas_io::SafeTensors::from_file` does.
    /// Reads are positioned: the file's cursor is neither used nor moved.
    pub fn from_file(file: File, layout: BinLayout) -> Result<Self, DataError> {
        let meta = file.metadata().map_err(|e| DataError::new(e.to_string()))?;
        if !meta.is_file() {
            return Err(DataError::new("not a regular file"));
        }
        let len = meta.len();
        match layout {
            BinLayout::Headerless(width) => {
                let bpt = width.bytes_per_token() as u64;
                if len % bpt != 0 {
                    return Err(DataError::new(format!(
                        "truncated token bin, {len} bytes is not a multiple of {bpt}"
                    )));
                }
                Ok(Self {
                    file,
                    data_offset: 0,
                    len_tokens: len / bpt,
                    width,
                })
            }
            BinLayout::FineWeb(want) => {
                let bin = Self::fineweb(file, len)?;
                match want {
                    Some(w) if w != bin.width => Err(DataError::new(format!(
                        "expected {} FineWeb bin, found {:?}",
                        match w {
                            TokenWidth::U16 => "u16",
                            TokenWidth::U32 => "u32",
                        },
                        bin.width
                    ))),
                    _ => Ok(bin),
                }
            }
        }
    }

    fn fineweb(file: File, len: u64) -> Result<Self, DataError> {
        if len < FINEWEB_HEADER_BYTES {
            return Err(DataError::new(format!(
                "truncated FineWeb header, {len} bytes"
            )));
        }
        let mut header = [0u8; FINEWEB_HEADER_BYTES as usize];
        read_exact_at(&file, &mut header, 0).map_err(|e| DataError::new(format!("header: {e}")))?;
        let magic = read_i32(&header, 0);
        let version = read_i32(&header, 1);
        let count = read_i32(&header, 2);

        let (width, bytes_per_tok) = if magic == FINEWEB_MAGIC {
            if version != FINEWEB_VERSION {
                return Err(DataError::new(format!(
                    "version {version} != {FINEWEB_VERSION}"
                )));
            }
            (TokenWidth::U16, 2u64)
        } else if magic == FINEWEB_U32_MAGIC {
            if version != FINEWEB_U32_VERSION && version != 1 {
                return Err(DataError::new(format!(
                    "version {version} != {FINEWEB_U32_VERSION}"
                )));
            }
            (TokenWidth::U32, 4u64)
        } else {
            return Err(DataError::new(format!("magic {magic} != {FINEWEB_MAGIC}")));
        };

        if count < 0 {
            return Err(DataError::new(format!("token count {count} is negative")));
        }
        let count_u = count as u64;
        let payload = count_u
            .checked_mul(bytes_per_tok)
            .ok_or_else(|| DataError::new("token byte length overflows"))?;
        let expect = FINEWEB_HEADER_BYTES
            .checked_add(payload)
            .ok_or_else(|| DataError::new("file length overflows"))?;
        if len != expect {
            return Err(DataError::new(format!(
                "size mismatch, expected {expect} bytes, got {len}"
            )));
        }
        Ok(Self {
            file,
            data_offset: FINEWEB_HEADER_BYTES,
            len_tokens: count_u,
            width,
        })
    }

    pub fn len(&self) -> u64 {
        self.len_tokens
    }

    pub fn is_empty(&self) -> bool {
        self.len_tokens == 0
    }

    pub fn token_width(&self) -> TokenWidth {
        self.width
    }

    pub fn bytes_per_token(&self) -> usize {
        self.width.bytes_per_token()
    }

    /// Single-pass streaming SHA-256 of the entire file (header + payload)
    /// while validating that every payload token is `< vocab`.
    ///
    /// Uses a fixed 64 KiB read buffer and positioned reads, so neither the
    /// file's cursor nor a full-file allocation is needed.
    pub fn validate_and_sha256(&self, vocab: usize) -> Result<String, DataError> {
        const CHUNK_BYTES: usize = 64 * 1024;
        let bpt = self.width.bytes_per_token();
        let mut hasher = ojas_io::sha256::Sha256::new();
        let mut buf = vec![0u8; CHUNK_BYTES];

        // Hash any header prefix before token 0.
        let mut pos = 0u64;
        while pos < self.data_offset {
            let take = ((self.data_offset - pos) as usize).min(CHUNK_BYTES);
            read_exact_at(&self.file, &mut buf[..take], pos)
                .map_err(|e| DataError::new(format!("header read at {pos}: {e}")))?;
            hasher.update(&buf[..take]);
            pos += take as u64;
        }

        // Hash and validate payload tokens in aligned chunks.
        let total_payload_bytes = self
            .len_tokens
            .checked_mul(bpt as u64)
            .ok_or_else(|| DataError::new("payload byte length overflows"))?;
        let mut remaining = total_payload_bytes;
        let mut tok_idx = 0u64;
        let chunk_aligned = (CHUNK_BYTES / bpt) * bpt;
        while remaining > 0 {
            let take = (remaining as usize).min(chunk_aligned);
            read_exact_at(&self.file, &mut buf[..take], pos)
                .map_err(|e| DataError::new(format!("token read at {pos}: {e}")))?;
            hasher.update(&buf[..take]);
            for word in buf[..take].chunks_exact(bpt) {
                let val = match self.width {
                    TokenWidth::U16 => u32::from(u16::from_le_bytes([word[0], word[1]])),
                    TokenWidth::U32 => u32::from_le_bytes([word[0], word[1], word[2], word[3]]),
                };
                if (val as usize) >= vocab {
                    return Err(DataError::new(format!(
                        "token {val} at index {tok_idx} is >= vocab {vocab}"
                    )));
                }
                tok_idx += 1;
            }
            pos += take as u64;
            remaining -= take as u64;
        }
        Ok(ojas_io::sha256::to_hex(&hasher.finalize()))
    }

    /// Tokens starting at `index`, into `dst`.
    ///
    /// If this bin contains `u16` tokens, they are written directly to `dst`.
    /// If this bin contains `u32` tokens, tokens that fit in `u16` are converted;
    /// any token value exceeding `u16::MAX` (`65,535`) returns a [`DataError`]
    /// indicating the value and index, preventing silent truncation.
    pub fn read_into(&self, index: u64, dst: &mut [u16]) -> Result<(), DataError> {
        self.read_window(index, dst, &mut Vec::new(), |val, at| {
            u16::try_from(val).map_err(|_| {
                DataError::new(format!(
                    "token {val} at index {at} exceeds u16::MAX (65535)"
                ))
            })
        })
    }

    /// Tokens starting at `index`, into `dst`.
    ///
    /// Reads tokens directly from `u32` streams, or losslessly converts
    /// from `u16` streams without truncation or overflow.
    pub fn read_into_u32(&self, index: u64, dst: &mut [u32]) -> Result<(), DataError> {
        self.read_into_u32_with(index, dst, &mut Vec::new())
    }

    /// [`TokenBin::read_into_u32`] reading through the caller's `raw` scratch, which is
    /// cleared and grown to the window's byte length and keeps its capacity for the next
    /// call, so a loop of reads allocates once.
    pub(crate) fn read_into_u32_with(
        &self,
        index: u64,
        dst: &mut [u32],
        raw: &mut Vec<u8>,
    ) -> Result<(), DataError> {
        self.read_window(index, dst, raw, |val, _| Ok(val))
    }

    /// The one body of both reads, generic over the destination width `T`. Every token is
    /// widened to `u32` from the file's own width, then `decode` turns it into a `T`
    /// (given the token's index, for its error), so the bounds checks, the allocation
    /// refusal and the read are shared and only the narrowing differs.
    fn read_window<T>(
        &self,
        index: u64,
        dst: &mut [T],
        raw: &mut Vec<u8>,
        decode: impl Fn(u32, u64) -> Result<T, DataError>,
    ) -> Result<(), DataError> {
        let n =
            u64::try_from(dst.len()).map_err(|_| DataError::new("window length exceeds u64"))?;
        let end = index
            .checked_add(n)
            .ok_or_else(|| DataError::new("token index overflows"))?;
        if end > self.len_tokens {
            return Err(DataError::new(format!(
                "token window [{index}, {end}) past length {}",
                self.len_tokens
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let bpt = self.width.bytes_per_token();
        let byte_off = index
            .checked_mul(bpt as u64)
            .and_then(|b| b.checked_add(self.data_offset))
            .ok_or_else(|| DataError::new("token byte offset overflows"))?;
        let nbytes = dst
            .len()
            .checked_mul(bpt)
            .ok_or_else(|| DataError::new("window byte length overflows"))?;
        raw.clear();
        raw.try_reserve_exact(nbytes)
            .map_err(|_| DataError::new(format!("allocation of {nbytes} bytes refused")))?;
        raw.resize(nbytes, 0);
        read_exact_at(&self.file, raw, byte_off)
            .map_err(|e| DataError::new(format!("token read: {e}")))?;

        for (i, (word, slot)) in raw.chunks_exact(bpt).zip(dst.iter_mut()).enumerate() {
            let val = match self.width {
                TokenWidth::U16 => u32::from(u16::from_le_bytes([word[0], word[1]])),
                TokenWidth::U32 => u32::from_le_bytes([word[0], word[1], word[2], word[3]]),
            };
            *slot = decode(val, index + i as u64)?;
        }
        Ok(())
    }
}

fn read_i32(header: &[u8], index: usize) -> i32 {
    let o = index * 4;
    i32::from_le_bytes([header[o], header[o + 1], header[o + 2], header[o + 3]])
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut rest = buf;
        let mut at = offset;
        while !rest.is_empty() {
            let n = file.seek_read(rest, at)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short read",
                ));
            }
            at = at.saturating_add(n as u64);
            rest = &mut rest[n..];
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "positioned read needs unix or windows",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::CounterRng;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct Tmp(std::path::PathBuf);
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    fn tmp(tag: &str) -> Tmp {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        Tmp(std::env::temp_dir().join(format!("ojas-bin-{}-{tag}-{n}", std::process::id())))
    }

    fn write(path: &std::path::Path, bytes: &[u8]) {
        let mut f = File::create(path).unwrap();
        f.write_all(bytes).unwrap();
    }

    #[test]
    fn headerless_window_and_odd_length() {
        let path = tmp("raw");
        let mut bytes = Vec::new();
        for t in [1u16, 2, 3, 4] {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        write(&path.0, &bytes);
        let bin = TokenBin::open_headerless(&path.0).unwrap();
        assert_eq!(bin.len(), 4);
        let mut one = [0u16; 1];
        bin.read_into(2, &mut one).unwrap();
        assert_eq!(one, [3]);
        assert!(bin.read_into(3, &mut [0, 0]).is_err());

        let odd = tmp("odd");
        write(&odd.0, &[1, 2, 3]);
        assert!(TokenBin::open_headerless(&odd.0).is_err());
    }

    #[test]
    fn fineweb_magic_count_and_mismatch() {
        let path = tmp("fw");
        let mut bytes = vec![0u8; FINEWEB_HEADER_BYTES as usize];
        bytes[0..4].copy_from_slice(&FINEWEB_MAGIC.to_le_bytes());
        bytes[4..8].copy_from_slice(&FINEWEB_VERSION.to_le_bytes());
        bytes[8..12].copy_from_slice(&3i32.to_le_bytes());
        for t in [9u16, 8, 7] {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        write(&path.0, &bytes);
        let bin = TokenBin::open_fineweb(&path.0).unwrap();
        let mut got = [0u16; 3];
        bin.read_into(0, &mut got).unwrap();
        assert_eq!(got, [9, 8, 7]);

        let bad = tmp("magic");
        let mut wrong = bytes.clone();
        wrong[0..4].copy_from_slice(&1i32.to_le_bytes());
        write(&bad.0, &wrong);
        let err = TokenBin::open_fineweb(&bad.0).unwrap_err();
        assert!(err.detail().contains("magic"), "{err}");

        let short = tmp("short");
        write(&short.0, &bytes[..bytes.len() - 2]);
        assert!(TokenBin::open_fineweb(&short.0)
            .unwrap_err()
            .detail()
            .contains("size"));
    }

    fn fineweb(magic: i32, version: i32, count: i32, tokens: &[u16]) -> Vec<u8> {
        let mut bytes = vec![0u8; FINEWEB_HEADER_BYTES as usize];
        bytes[0..4].copy_from_slice(&magic.to_le_bytes());
        bytes[4..8].copy_from_slice(&version.to_le_bytes());
        bytes[8..12].copy_from_slice(&count.to_le_bytes());
        for t in tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        bytes
    }

    /// Every window of `bin` reads `tokens` when in range and errs otherwise.
    fn check_windows(bin: &TokenBin, tokens: &[u16], rng: &mut CounterRng) {
        assert_eq!(bin.len(), tokens.len() as u64);
        assert_eq!(bin.is_empty(), tokens.is_empty());
        for _ in 0..8 {
            let index = match rng.next_u64() % 4 {
                0 => u64::MAX - rng.next_u64() % 3,
                _ => rng.next_u64() % (tokens.len() as u64 + 3),
            };
            let mut dst = vec![0u16; (rng.next_u64() % 6) as usize];
            let fits = index
                .checked_add(dst.len() as u64)
                .is_some_and(|end| end <= tokens.len() as u64);
            let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                bin.read_into(index, &mut dst)
            }))
            .unwrap_or_else(|_| panic!("read_into({index}, {}) panicked", dst.len()));
            assert_eq!(got.is_ok(), fits, "window {index}+{}", dst.len());
            if fits {
                let i = index as usize;
                assert_eq!(dst, tokens[i..i + dst.len()]);
            }
        }
    }

    #[test]
    fn headerless_every_length_and_window() {
        let mut rng = CounterRng::new(11);
        let path = tmp("every");
        for len in 0..80usize {
            let bytes: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
            write(&path.0, &bytes);
            let opened = TokenBin::open_headerless(&path.0);
            assert_eq!(opened.is_ok(), len.is_multiple_of(2), "{len}");
            if let Ok(bin) = opened {
                let tokens: Vec<u16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                check_windows(&bin, &tokens, &mut rng);
            }
        }
    }

    #[test]
    fn mutated_fineweb_headers_never_panic_and_only_exact_files_open() {
        let mut rng = CounterRng::new(0xF1E);
        let path = tmp("fw-fuzz");
        let mut opened = 0;
        for _ in 0..600 {
            let n = (rng.next_u64() % 8) as usize;
            let tokens: Vec<u16> = (0..n).map(|_| rng.next_u64() as u16).collect();
            let pick = |rng: &mut CounterRng, good: i32| match rng.next_u64() % 4 {
                0 => rng.next_u64() as i32,
                1 => [i32::MIN, -1, 0, i32::MAX][(rng.next_u64() % 4) as usize],
                _ => good,
            };
            let magic = pick(&mut rng, FINEWEB_MAGIC);
            let version = pick(&mut rng, FINEWEB_VERSION);
            let count = pick(&mut rng, n as i32);
            let mut bytes = fineweb(magic, version, count, &tokens);
            if rng.next_u64().is_multiple_of(4) {
                let cut = (rng.next_u64() % (bytes.len() as u64 + 1)) as usize;
                bytes.truncate(cut);
            }
            write(&path.0, &bytes);
            let got = std::panic::catch_unwind(|| TokenBin::open_fineweb(&path.0))
                .unwrap_or_else(|_| panic!("open_fineweb panicked on {magic} {version} {count}"));
            let exact = magic == FINEWEB_MAGIC
                && version == FINEWEB_VERSION
                && count == n as i32
                && bytes.len() == FINEWEB_HEADER_BYTES as usize + 2 * n;
            assert_eq!(
                got.is_ok(),
                exact,
                "{magic} {version} {count} {}",
                bytes.len()
            );
            if let Ok(bin) = got {
                check_windows(&bin, &tokens, &mut rng);
                opened += 1;
            }
        }
        assert!(opened > 30, "opened {opened}");
        write(&path.0, &[]);
        assert!(TokenBin::open_fineweb(&path.0).is_err());
        assert!(TokenBin::open_headerless(&path.0).unwrap().is_empty());
    }

    #[test]
    fn odd_length_is_not_a_truncated_prefix() {
        for len in [1usize, 3, 5, 255] {
            let path = tmp("odd-len");
            let bytes: Vec<u8> = (0..len).map(|i| i as u8).collect();
            write(&path.0, &bytes);
            let opened = std::panic::catch_unwind(|| TokenBin::open_headerless(&path.0))
                .unwrap_or_else(|_| panic!("open panicked on {len} bytes"));
            let err = opened.expect_err("odd file was opened");
            assert!(
                err.detail().contains("multiple of 2") || err.detail().contains("truncated"),
                "{len}: {err}"
            );
        }
        let path = tmp("one-tok");
        write(&path.0, &0xBEEFu16.to_le_bytes());
        let bin = TokenBin::open_headerless(&path.0).unwrap();
        let mut got = [0u16; 1];
        bin.read_into(0, &mut got).unwrap();
        assert_eq!(got, [0xBEEF]);
    }

    #[test]
    fn fineweb_wrong_magic_and_count_that_disagrees_with_the_payload() {
        let token = 0xBEEFu16;
        let mut payload = token.to_le_bytes().to_vec();
        payload.extend_from_slice(&0x1111u16.to_le_bytes());

        let bad_magic = tmp("bad-magic");
        write(&bad_magic.0, &fineweb(1, FINEWEB_VERSION, 1, &[token]));
        let err = TokenBin::open_fineweb(&bad_magic.0).unwrap_err();
        assert!(err.detail().contains("magic"), "{err}");

        let negative = tmp("neg");
        write(
            &negative.0,
            &fineweb(FINEWEB_MAGIC, FINEWEB_VERSION, -1, &[]),
        );
        let err = TokenBin::open_fineweb(&negative.0).unwrap_err();
        assert!(err.detail().contains("negative"), "{err}");

        let short = tmp("count-high");
        write(
            &short.0,
            &fineweb(FINEWEB_MAGIC, FINEWEB_VERSION, 2, &[token]),
        );
        let err = TokenBin::open_fineweb(&short.0).unwrap_err();
        assert!(err.detail().contains("size"), "{err}");

        let extra = tmp("count-low");
        write(
            &extra.0,
            &fineweb(FINEWEB_MAGIC, FINEWEB_VERSION, 1, &[token, 0x1111]),
        );
        let err = TokenBin::open_fineweb(&extra.0).unwrap_err();
        assert!(err.detail().contains("size"), "{err}");

        let ok = tmp("count-ok");
        // Header's first words are the magic, not the token. A reader that
        // starts at byte 0 returns the magic instead of 0xBEEF.
        write(
            &ok.0,
            &fineweb(FINEWEB_MAGIC, FINEWEB_VERSION, 2, &[token, 0x1111]),
        );
        let bin = TokenBin::open_fineweb(&ok.0).unwrap();
        let mut got = [0u16; 2];
        bin.read_into(0, &mut got).unwrap();
        assert_eq!(got, [token, 0x1111]);
        assert_ne!(got[0], FINEWEB_MAGIC as u16);
    }

    fn fineweb_u32(magic: i32, version: i32, count: i32, tokens: &[u32]) -> Vec<u8> {
        let mut bytes = vec![0u8; FINEWEB_HEADER_BYTES as usize];
        bytes[0..4].copy_from_slice(&magic.to_le_bytes());
        bytes[4..8].copy_from_slice(&version.to_le_bytes());
        bytes[8..12].copy_from_slice(&count.to_le_bytes());
        for t in tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn headerless_u32_alignment_and_read_into_boundaries() {
        let path = tmp("u32-align");
        for bad_len in [1usize, 2, 3, 5, 6, 7, 9, 10, 11, 25] {
            let bytes = vec![0u8; bad_len];
            write(&path.0, &bytes);
            let err = TokenBin::open_headerless_u32(&path.0).unwrap_err();
            assert!(
                err.detail().contains("multiple of 4") || err.detail().contains("truncated"),
                "bad_len {bad_len}: {err}"
            );
        }

        // Qwen (248320) and Llama 3 (128256) and edge tokens
        let tokens = [0u32, 65535, 65536, 128_256, 248_320, u32::MAX - 1];
        let mut bytes = Vec::new();
        for &t in &tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        write(&path.0, &bytes);

        let bin = TokenBin::open_headerless_u32(&path.0).unwrap();
        assert_eq!(bin.len(), 6);
        assert_eq!(bin.token_width(), TokenWidth::U32);
        assert_eq!(bin.bytes_per_token(), 4);

        // read_into_u32 preserves all tokens exactly
        let mut got_u32 = [0u32; 6];
        bin.read_into_u32(0, &mut got_u32).unwrap();
        assert_eq!(got_u32, tokens);

        // read_into with u16:
        // Window [0..2] has tokens [0, 65535], which fit in u16.
        let mut got_u16 = [0u16; 2];
        bin.read_into(0, &mut got_u16).unwrap();
        assert_eq!(got_u16, [0, 65535]);

        // Window [2..3] has token 65536, which exceeds u16::MAX.
        // It must NOT silently truncate to 0! It must return an error.
        let mut bad_u16 = [0u16; 1];
        let err = bin.read_into(2, &mut bad_u16).unwrap_err();
        assert!(err.detail().contains("65536"), "{err}");
        assert!(err.detail().contains("exceeds u16::MAX"), "{err}");

        // Window [4..5] has token 248320 (Qwen). Must fail with error.
        let err2 = bin.read_into(4, &mut bad_u16).unwrap_err();
        assert!(err2.detail().contains("248320"), "{err2}");

        // open_headerless_with_width
        let bin2 = TokenBin::open_headerless_with_width(&path.0, TokenWidth::U32).unwrap();
        assert_eq!(bin2.len(), 6);
    }

    #[test]
    fn fineweb_u32_magic_and_versions() {
        let path = tmp("fw-u32");
        let tokens: [u32; 3] = [128_256, 248_320, 50_000];
        let bytes = fineweb_u32(FINEWEB_U32_MAGIC, FINEWEB_U32_VERSION, 3, &tokens);
        write(&path.0, &bytes);

        // open_fineweb auto-detects u32
        let bin = TokenBin::open_fineweb(&path.0).unwrap();
        assert_eq!(bin.token_width(), TokenWidth::U32);
        assert_eq!(bin.len(), 3);
        let mut got = [0u32; 3];
        bin.read_into_u32(0, &mut got).unwrap();
        assert_eq!(got, tokens);

        // Explicit constructor open_fineweb_u32
        let bin_explicit = TokenBin::open_fineweb_u32(&path.0).unwrap();
        assert_eq!(bin_explicit.len(), 3);

        // Explicit open_fineweb_u16 must refuse a u32 bin
        let err = TokenBin::open_fineweb_u16(&path.0).unwrap_err();
        assert!(err.detail().contains("expected u16"), "{err}");

        // Version 1 is also accepted for u32
        let v1_bytes = fineweb_u32(FINEWEB_U32_MAGIC, 1, 3, &tokens);
        write(&path.0, &v1_bytes);
        assert!(TokenBin::open_fineweb(&path.0).is_ok());

        // Invalid version is refused
        let bad_v = fineweb_u32(FINEWEB_U32_MAGIC, 99, 3, &tokens);
        write(&path.0, &bad_v);
        let err = TokenBin::open_fineweb(&path.0).unwrap_err();
        assert!(err.detail().contains("version"), "{err}");

        // Size mismatch: truncated payload
        let short = &bytes[..bytes.len() - 4];
        write(&path.0, short);
        let err = TokenBin::open_fineweb(&path.0).unwrap_err();
        assert!(err.detail().contains("size"), "{err}");
    }

    #[test]
    fn cross_width_lossless_widening() {
        let path = tmp("u16-to-u32");
        let u16_tokens: [u16; 4] = [10, 200, 3000, 65535];
        let mut bytes = Vec::new();
        for &t in &u16_tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        write(&path.0, &bytes);

        let bin = TokenBin::open_headerless_u16(&path.0).unwrap();
        assert_eq!(bin.token_width(), TokenWidth::U16);

        // read_into_u32 losslessly widens u16 tokens into u32
        let mut got = [0u32; 4];
        bin.read_into_u32(0, &mut got).unwrap();
        assert_eq!(got, [10u32, 200, 3000, 65535]);
    }

    #[test]
    fn mutated_fineweb_u32_headers_never_panic() {
        let mut rng = CounterRng::new(0x32F1E);
        let path = tmp("fw-u32-fuzz");
        let mut opened = 0;
        for _ in 0..600 {
            let n = (rng.next_u64() % 8) as usize;
            let tokens: Vec<u32> = (0..n).map(|_| rng.next_u64() as u32).collect();
            let pick = |rng: &mut CounterRng, good: i32| match rng.next_u64() % 4 {
                0 => rng.next_u64() as i32,
                1 => [i32::MIN, -1, 0, i32::MAX][(rng.next_u64() % 4) as usize],
                _ => good,
            };
            let magic = pick(&mut rng, FINEWEB_U32_MAGIC);
            let version = pick(&mut rng, FINEWEB_U32_VERSION);
            let count = pick(&mut rng, n as i32);
            let mut bytes = fineweb_u32(magic, version, count, &tokens);
            if rng.next_u64().is_multiple_of(4) {
                let cut = (rng.next_u64() % (bytes.len() as u64 + 1)) as usize;
                bytes.truncate(cut);
            }
            write(&path.0, &bytes);
            let got = std::panic::catch_unwind(|| TokenBin::open_fineweb(&path.0))
                .unwrap_or_else(|_| panic!("open_fineweb panicked on {magic} {version} {count}"));
            let exact = magic == FINEWEB_U32_MAGIC
                && (version == FINEWEB_U32_VERSION || version == 1)
                && count == n as i32
                && bytes.len() == FINEWEB_HEADER_BYTES as usize + 4 * n;
            assert_eq!(
                got.is_ok(),
                exact,
                "{magic} {version} {count} {}",
                bytes.len()
            );
            if let Ok(bin) = got {
                assert_eq!(bin.len(), tokens.len() as u64);
                let mut dst = vec![0u32; n];
                bin.read_into_u32(0, &mut dst).unwrap();
                assert_eq!(dst, tokens);
                opened += 1;
            }
        }
        assert!(opened > 30, "opened {opened}");
    }

    /// `from_file` reads the descriptor it is given (the path can be gone),
    /// and both entry points refuse anything but a regular file: a directory,
    /// and a FIFO, which `open` refuses before opening it, so it cannot block.
    #[cfg(unix)]
    #[test]
    fn from_file_reads_the_descriptor_and_non_regular_files_are_refused() {
        let path = tmp("fd");
        let bytes: Vec<u8> = [5u16, 6, 7].iter().flat_map(|t| t.to_le_bytes()).collect();
        write(&path.0, &bytes);
        let file = File::open(&path.0).unwrap();
        std::fs::remove_file(&path.0).unwrap();
        let bin = TokenBin::from_file(file, BinLayout::Headerless(TokenWidth::U16)).unwrap();
        let mut dst = [0u16; 3];
        bin.read_into(0, &mut dst).unwrap();
        assert_eq!(dst, [5, 6, 7]);

        let dir = std::env::temp_dir();
        let err =
            TokenBin::from_file(File::open(&dir).unwrap(), BinLayout::FineWeb(None)).unwrap_err();
        assert_eq!(err.detail(), "not a regular file");
        let err = TokenBin::open_headerless(&dir).unwrap_err();
        assert!(err.detail().ends_with("not a regular file"), "{err}");

        let fifo = tmp("fifo");
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo.0)
            .status()
            .expect("run mkfifo");
        assert!(made.success(), "mkfifo {}", fifo.0.display());
        for layout in [
            BinLayout::Headerless(TokenWidth::U32),
            BinLayout::FineWeb(Some(TokenWidth::U16)),
        ] {
            let err = TokenBin::open(&fifo.0, layout).unwrap_err();
            assert!(err.detail().ends_with("not a regular file"), "{err}");
        }
    }

    #[test]
    fn fineweb_width_is_checked_after_the_header() {
        let path = tmp("fw16");
        write(
            &path.0,
            &fineweb(FINEWEB_MAGIC, FINEWEB_VERSION, 2, &[1, 2]),
        );
        let err = TokenBin::open_fineweb_u32(&path.0).unwrap_err();
        assert!(
            err.detail()
                .ends_with("expected u32 FineWeb bin, found U16"),
            "{err}"
        );
        let bin = TokenBin::from_file(
            File::open(&path.0).unwrap(),
            BinLayout::FineWeb(Some(TokenWidth::U16)),
        )
        .unwrap();
        assert_eq!(bin.len(), 2);
    }
}
