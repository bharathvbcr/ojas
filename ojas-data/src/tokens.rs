//! Headerless little-endian `u16` and `u32` token bins, and FineWeb 256×`i32`
//! headers: `magic` 20240520 at word 0 for `u16` streams (version 1),
//! and `magic` 20240801 for `u32` streams (version 7 or 1), token count at word 2.
//!
//! Reads are positioned. A shard is not loaded with `fs::read`.
//! [`TokenBin::from_file`] reads a file the caller opened;
//! [`TokenBin::open`] and the `open_*` helpers open a path. Both refuse
//! anything but a regular file.

use crate::bpe::{Bpe, ENDOFTEXT};
use crate::error::DataError;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// Constant `FINEWEB_MAGIC`.
pub const FINEWEB_MAGIC: i32 = 20240520;
/// Constant `FINEWEB_VERSION`.
pub const FINEWEB_VERSION: i32 = 1;
/// Constant `FINEWEB_U32_MAGIC`.
pub const FINEWEB_U32_MAGIC: i32 = 20240801;
/// Constant `FINEWEB_U32_VERSION`.
pub const FINEWEB_U32_VERSION: i32 = 7;
/// Constant `FINEWEB_HEADER_BYTES`.
pub const FINEWEB_HEADER_BYTES: u64 = 256 * 4;

/// Token stream word width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TokenWidth {
    /// `U16` variant (u16).
    U16,
    /// `U32` variant (u32).
    U32,
}

impl TokenWidth {
    #[inline]
    /// Executes or returns bytes per token.
    pub const fn bytes_per_token(self) -> usize {
        match self {
            TokenWidth::U16 => 2,
            TokenWidth::U32 => 4,
        }
    }
}

#[derive(Debug)]
enum TokenBacking {
    File(File),
    Memory(Vec<u8>),
}

#[derive(Debug)]
/// Struct `TokenBin`.
pub struct TokenBin {
    backing: TokenBacking,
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
    /// Construct an in-memory `u16` token bin without disk I/O.
    pub fn from_u16(tokens: impl AsRef<[u16]>) -> Self {
        let tokens = tokens.as_ref();
        let mut bytes = Vec::with_capacity(tokens.len() * 2);
        for &t in tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        Self {
            backing: TokenBacking::Memory(bytes),
            data_offset: 0,
            len_tokens: tokens.len() as u64,
            width: TokenWidth::U16,
        }
    }

    /// Construct an in-memory `u32` token bin without disk I/O.
    pub fn from_u32(tokens: impl AsRef<[u32]>) -> Self {
        let tokens = tokens.as_ref();
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        Self {
            backing: TokenBacking::Memory(bytes),
            data_offset: 0,
            len_tokens: tokens.len() as u64,
            width: TokenWidth::U32,
        }
    }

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
                    backing: TokenBacking::File(file),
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
            backing: TokenBacking::File(file),
            data_offset: FINEWEB_HEADER_BYTES,
            len_tokens: count_u,
            width,
        })
    }

    /// Executes or returns len.
    pub fn len(&self) -> u64 {
        self.len_tokens
    }

    /// Executes or returns is empty.
    pub fn is_empty(&self) -> bool {
        self.len_tokens == 0
    }

    /// Executes or returns token width.
    pub fn token_width(&self) -> TokenWidth {
        self.width
    }

    /// Executes or returns bytes per token.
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

        let read_at = |dst: &mut [u8], offset: u64, what: &str| -> Result<(), DataError> {
            match &self.backing {
                TokenBacking::File(file) => read_exact_at(file, dst, offset)
                    .map_err(|e| DataError::new(format!("{what} read at {offset}: {e}"))),
                TokenBacking::Memory(mem) => {
                    let start = usize::try_from(offset)
                        .map_err(|_| DataError::new(format!("{what} offset {offset} overflows")))?;
                    let end = start
                        .checked_add(dst.len())
                        .ok_or_else(|| DataError::new(format!("{what} range overflows")))?;
                    let slice = mem.get(start..end).ok_or_else(|| {
                        DataError::new(format!(
                            "{what} range [{start}, {end}) past length {}",
                            mem.len()
                        ))
                    })?;
                    dst.copy_from_slice(slice);
                    Ok(())
                }
            }
        };

        // Hash any header prefix before token 0.
        let mut pos = 0u64;
        while pos < self.data_offset {
            let take = ((self.data_offset - pos) as usize).min(CHUNK_BYTES);
            read_at(&mut buf[..take], pos, "header")?;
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
            read_at(&mut buf[..take], pos, "token")?;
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

    /// Feed this shard's width, token count, and payload token bytes into `hasher`
    /// using positioned reads and a bounded 64 KiB buffer.
    pub(crate) fn update_content_digest(
        &self,
        hasher: &mut ojas_io::sha256::Sha256,
    ) -> Result<(), DataError> {
        const CHUNK_BYTES: usize = 64 * 1024;
        let bpt = self.width.bytes_per_token();
        hasher.update(&[bpt as u8]);
        hasher.update(&self.len_tokens.to_le_bytes());

        let total_payload_bytes = self
            .len_tokens
            .checked_mul(bpt as u64)
            .ok_or_else(|| DataError::new("payload byte length overflows"))?;
        if total_payload_bytes == 0 {
            return Ok(());
        }

        match &self.backing {
            TokenBacking::File(file) => {
                let mut buf = vec![0u8; CHUNK_BYTES];
                let mut pos = self.data_offset;
                let mut remaining = total_payload_bytes;
                while remaining > 0 {
                    let take = (remaining as usize).min(CHUNK_BYTES);
                    read_exact_at(file, &mut buf[..take], pos)
                        .map_err(|e| DataError::new(format!("token read at {pos}: {e}")))?;
                    hasher.update(&buf[..take]);
                    pos = pos
                        .checked_add(take as u64)
                        .ok_or_else(|| DataError::new("token byte offset overflows"))?;
                    remaining -= take as u64;
                }
            }
            TokenBacking::Memory(mem) => {
                let start = usize::try_from(self.data_offset)
                    .map_err(|_| DataError::new("token byte offset overflows"))?;
                let len = usize::try_from(total_payload_bytes)
                    .map_err(|_| DataError::new("payload byte length overflows"))?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| DataError::new("token byte range overflows"))?;
                let slice = mem.get(start..end).ok_or_else(|| {
                    DataError::new(format!(
                        "token range [{start}, {end}) past length {}",
                        mem.len()
                    ))
                })?;
                hasher.update(slice);
            }
        }
        Ok(())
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
        let slice: &[u8] = match &self.backing {
            TokenBacking::File(file) => {
                raw.clear();
                raw.try_reserve_exact(nbytes)
                    .map_err(|_| DataError::new(format!("allocation of {nbytes} bytes refused")))?;
                raw.resize(nbytes, 0);
                read_exact_at(file, raw, byte_off)
                    .map_err(|e| DataError::new(format!("token read: {e}")))?;
                raw.as_slice()
            }
            TokenBacking::Memory(buf) => {
                let start = usize::try_from(byte_off)
                    .map_err(|_| DataError::new("token byte offset overflows"))?;
                let end = start
                    .checked_add(nbytes)
                    .ok_or_else(|| DataError::new("window byte length overflows"))?;
                buf.get(start..end)
                    .ok_or_else(|| DataError::new("token read: unexpected eof"))?
            }
        };

        for (i, (word, slot)) in slice.chunks_exact(bpt).zip(dst.iter_mut()).enumerate() {
            let val = match self.width {
                TokenWidth::U16 => u32::from(u16::from_le_bytes([word[0], word[1]])),
                TokenWidth::U32 => u32::from_le_bytes([word[0], word[1], word[2], word[3]]),
            };
            *slot = decode(val, index + i as u64)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WriterFormat {
    Headerless,
    FineWeb,
}

/// Streaming writer for headerless and FineWeb token shards.
///
/// For FineWeb shards, a 1,024-byte (`FINEWEB_HEADER_BYTES`) placeholder header
/// is written on creation and finalized with the matching magic, version, and
/// final `i32` token count on [`TokenBinWriter::finish`].
#[derive(Debug)]
pub struct TokenBinWriter {
    writer: BufWriter<File>,
    format: WriterFormat,
    width: TokenWidth,
    len_tokens: u64,
}

impl TokenBinWriter {
    /// Create a headerless little-endian `u16` token shard writer.
    pub fn create_headerless_u16(path: &Path) -> Result<Self, DataError> {
        Self::create_headerless(path, TokenWidth::U16)
    }

    /// Create a headerless little-endian `u32` token shard writer.
    pub fn create_headerless_u32(path: &Path) -> Result<Self, DataError> {
        Self::create_headerless(path, TokenWidth::U32)
    }

    /// Create a headerless little-endian token shard writer with the given [`TokenWidth`].
    pub fn create_headerless(path: &Path, width: TokenWidth) -> Result<Self, DataError> {
        Self::create_inner(path, WriterFormat::Headerless, width)
    }

    /// Create a FineWeb `u16` token shard writer (magic [`FINEWEB_MAGIC`], version 1).
    pub fn create_fineweb_u16(path: &Path) -> Result<Self, DataError> {
        Self::create_fineweb(path, TokenWidth::U16)
    }

    /// Create a FineWeb `u32` token shard writer (magic [`FINEWEB_U32_MAGIC`], version 7).
    pub fn create_fineweb_u32(path: &Path) -> Result<Self, DataError> {
        Self::create_fineweb(path, TokenWidth::U32)
    }

    /// Create a FineWeb token shard writer with the given [`TokenWidth`].
    pub fn create_fineweb(path: &Path, width: TokenWidth) -> Result<Self, DataError> {
        Self::create_inner(path, WriterFormat::FineWeb, width)
    }

    fn create_inner(
        path: &Path,
        format: WriterFormat,
        width: TokenWidth,
    ) -> Result<Self, DataError> {
        let what = path.display();
        let file = File::create(path).map_err(|e| DataError::new(format!("{what}: {e}")))?;
        let mut writer = BufWriter::new(file);
        if format == WriterFormat::FineWeb {
            let placeholder = [0u8; FINEWEB_HEADER_BYTES as usize];
            writer
                .write_all(&placeholder)
                .map_err(|e| DataError::new(format!("{what}: header: {e}")))?;
        }
        Ok(Self {
            writer,
            format,
            width,
            len_tokens: 0,
        })
    }

    /// Number of tokens written so far.
    pub fn len(&self) -> u64 {
        self.len_tokens
    }

    /// Returns `true` if no tokens have been written yet.
    pub fn is_empty(&self) -> bool {
        self.len_tokens == 0
    }

    /// Token width of this shard.
    pub fn token_width(&self) -> TokenWidth {
        self.width
    }

    fn check_count_add(&self, add: usize) -> Result<u64, DataError> {
        let add_u64 =
            u64::try_from(add).map_err(|_| DataError::new("token count exceeds u64::MAX"))?;
        let next = self
            .len_tokens
            .checked_add(add_u64)
            .ok_or_else(|| DataError::new("token count overflows u64"))?;
        if self.format == WriterFormat::FineWeb && next > i32::MAX as u64 {
            return Err(DataError::new(format!(
                "FineWeb token count {next} exceeds i32::MAX ({})",
                i32::MAX
            )));
        }
        Ok(next)
    }

    /// Write a slice of `u16` tokens into the shard.
    ///
    /// When writing to a [`TokenWidth::U32`] shard, tokens are losslessly widened.
    pub fn write_u16(&mut self, tokens: &[u16]) -> Result<(), DataError> {
        let next = self.check_count_add(tokens.len())?;
        match self.width {
            TokenWidth::U16 => {
                for &t in tokens {
                    self.writer
                        .write_all(&t.to_le_bytes())
                        .map_err(|e| DataError::new(format!("token write: {e}")))?;
                }
            }
            TokenWidth::U32 => {
                for &t in tokens {
                    self.writer
                        .write_all(&u32::from(t).to_le_bytes())
                        .map_err(|e| DataError::new(format!("token write: {e}")))?;
                }
            }
        }
        self.len_tokens = next;
        Ok(())
    }

    /// Write a slice of `u32` tokens into the shard.
    ///
    /// When writing to a [`TokenWidth::U16`] shard, any token exceeding `u16::MAX`
    /// (`65,535`) is rejected before any bytes are written so values never silently truncate.
    pub fn write_u32(&mut self, tokens: &[u32]) -> Result<(), DataError> {
        let next = self.check_count_add(tokens.len())?;
        match self.width {
            TokenWidth::U16 => {
                for (i, &t) in tokens.iter().enumerate() {
                    if u16::try_from(t).is_err() {
                        let at = self.len_tokens + i as u64;
                        return Err(DataError::new(format!(
                            "token {t} at index {at} exceeds u16::MAX (65535)"
                        )));
                    }
                }
                for &t in tokens {
                    self.writer
                        .write_all(&(t as u16).to_le_bytes())
                        .map_err(|e| DataError::new(format!("token write: {e}")))?;
                }
            }
            TokenWidth::U32 => {
                for &t in tokens {
                    self.writer
                        .write_all(&t.to_le_bytes())
                        .map_err(|e| DataError::new(format!("token write: {e}")))?;
                }
            }
        }
        self.len_tokens = next;
        Ok(())
    }

    /// Encode `text` with [`Bpe::encode_ordinary`], optionally append [`ENDOFTEXT`],
    /// and write the resulting token IDs into the shard.
    ///
    /// Returns the number of tokens written.
    pub fn write_text(
        &mut self,
        bpe: &Bpe,
        text: &str,
        append_eot: bool,
    ) -> Result<usize, DataError> {
        let mut ids = bpe.encode_ordinary(text)?;
        if append_eot {
            let eot = bpe
                .piece_id(ENDOFTEXT)
                .ok_or_else(|| DataError::new(format!("vocabulary has no {ENDOFTEXT} piece")))?;
            ids.push(eot);
        }
        self.write_u32(&ids)?;
        Ok(ids.len())
    }

    /// Flush all buffered bytes and finalize the shard header (for FineWeb shards).
    ///
    /// Returns the total number of tokens written.
    pub fn finish(mut self) -> Result<u64, DataError> {
        self.writer
            .flush()
            .map_err(|e| DataError::new(format!("token flush: {e}")))?;
        if self.format == WriterFormat::FineWeb {
            let header = build_fineweb_header(self.width, self.len_tokens)?;
            let mut file = self
                .writer
                .into_inner()
                .map_err(|e| DataError::new(format!("token flush: {}", e.error())))?;
            file.seek(SeekFrom::Start(0))
                .map_err(|e| DataError::new(format!("header seek: {e}")))?;
            file.write_all(&header)
                .map_err(|e| DataError::new(format!("header write: {e}")))?;
            file.flush()
                .map_err(|e| DataError::new(format!("header flush: {e}")))?;
        }
        Ok(self.len_tokens)
    }
}

fn build_fineweb_header(
    width: TokenWidth,
    count: u64,
) -> Result<[u8; FINEWEB_HEADER_BYTES as usize], DataError> {
    let count_i32 = i32::try_from(count).map_err(|_| {
        DataError::new(format!(
            "FineWeb token count {count} exceeds i32::MAX ({})",
            i32::MAX
        ))
    })?;
    let (magic, version) = match width {
        TokenWidth::U16 => (FINEWEB_MAGIC, FINEWEB_VERSION),
        TokenWidth::U32 => (FINEWEB_U32_MAGIC, FINEWEB_U32_VERSION),
    };
    let mut header = [0u8; FINEWEB_HEADER_BYTES as usize];
    header[0..4].copy_from_slice(&magic.to_le_bytes());
    header[4..8].copy_from_slice(&version.to_le_bytes());
    header[8..12].copy_from_slice(&count_i32.to_le_bytes());
    Ok(header)
}

/// Write a headerless little-endian `u16` token shard to `path`.
pub fn write_headerless_u16(path: &Path, tokens: &[u16]) -> Result<(), DataError> {
    let mut w = TokenBinWriter::create_headerless_u16(path)?;
    w.write_u16(tokens)?;
    w.finish()?;
    Ok(())
}

/// Write a headerless little-endian `u32` token shard to `path`.
pub fn write_headerless_u32(path: &Path, tokens: &[u32]) -> Result<(), DataError> {
    let mut w = TokenBinWriter::create_headerless_u32(path)?;
    w.write_u32(tokens)?;
    w.finish()?;
    Ok(())
}

/// Write a FineWeb `u16` token shard (1,024-byte header + tokens) to `path`.
pub fn write_fineweb_u16(path: &Path, tokens: &[u16]) -> Result<(), DataError> {
    let mut w = TokenBinWriter::create_fineweb_u16(path)?;
    w.write_u16(tokens)?;
    w.finish()?;
    Ok(())
}

/// Write a FineWeb `u32` token shard (1,024-byte header + tokens) to `path`.
pub fn write_fineweb_u32(path: &Path, tokens: &[u32]) -> Result<(), DataError> {
    let mut w = TokenBinWriter::create_fineweb_u32(path)?;
    w.write_u32(tokens)?;
    w.finish()?;
    Ok(())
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

    #[test]
    fn in_memory_from_u16_and_from_u32_window_reads() {
        let mut rng = CounterRng::new(0xBEEF);
        let u16_tokens: Vec<u16> = vec![0, 1, 42, 50_256, u16::MAX];
        let bin16 = TokenBin::from_u16(&u16_tokens);
        assert_eq!(bin16.token_width(), TokenWidth::U16);
        assert_eq!(bin16.bytes_per_token(), 2);
        check_windows(&bin16, &u16_tokens, &mut rng);

        let mut widened = [0u32; 5];
        bin16.read_into_u32(0, &mut widened).unwrap();
        assert_eq!(widened, [0, 1, 42, 50_256, 65_535]);

        let empty16 = TokenBin::from_u16([]);
        assert!(empty16.is_empty());
        assert_eq!(empty16.len(), 0);
        empty16.read_into(0, &mut []).unwrap();
        assert!(empty16.read_into(0, &mut [0u16]).is_err());

        let u32_tokens: [u32; 5] = [0, 65_535, 65_536, 128_256, 248_320];
        let bin32 = TokenBin::from_u32(u32_tokens);
        assert_eq!(bin32.token_width(), TokenWidth::U32);
        assert_eq!(bin32.bytes_per_token(), 4);
        assert_eq!(bin32.len(), 5);

        let mut got32 = [0u32; 3];
        bin32.read_into_u32(2, &mut got32).unwrap();
        assert_eq!(got32, [65_536, 128_256, 248_320]);

        let mut got16 = [0u16; 2];
        bin32.read_into(0, &mut got16).unwrap();
        assert_eq!(got16, [0, 65_535]);

        let err = bin32.read_into(2, &mut [0u16; 1]).unwrap_err();
        assert!(err.detail().contains("65536"), "{err}");
        assert!(err.detail().contains("exceeds u16::MAX"), "{err}");
        assert!(bin32.read_into_u32(4, &mut [0u32; 2]).is_err());
    }

    #[test]
    fn write_headerless_and_fineweb_roundtrips() {
        let u16_tokens = [1u16, 2, 300, 50_256, u16::MAX];
        let u32_tokens = [0u32, 65_535, 65_536, 128_256, 248_320];

        let h16 = tmp("w-h16");
        write_headerless_u16(&h16.0, &u16_tokens).unwrap();
        let bin = TokenBin::open_headerless_u16(&h16.0).unwrap();
        assert_eq!(bin.len(), u16_tokens.len() as u64);
        let mut got16 = [0u16; 5];
        bin.read_into(0, &mut got16).unwrap();
        assert_eq!(got16, u16_tokens);

        let h32 = tmp("w-h32");
        write_headerless_u32(&h32.0, &u32_tokens).unwrap();
        let bin = TokenBin::open_headerless_u32(&h32.0).unwrap();
        assert_eq!(bin.len(), u32_tokens.len() as u64);
        let mut got32 = [0u32; 5];
        bin.read_into_u32(0, &mut got32).unwrap();
        assert_eq!(got32, u32_tokens);

        let fw16 = tmp("w-fw16");
        write_fineweb_u16(&fw16.0, &u16_tokens).unwrap();
        let meta = std::fs::metadata(&fw16.0).unwrap();
        assert_eq!(
            meta.len(),
            FINEWEB_HEADER_BYTES + (u16_tokens.len() as u64) * 2
        );
        let bin = TokenBin::open_fineweb_u16(&fw16.0).unwrap();
        assert_eq!(bin.len(), u16_tokens.len() as u64);
        bin.read_into(0, &mut got16).unwrap();
        assert_eq!(got16, u16_tokens);

        let fw32 = tmp("w-fw32");
        write_fineweb_u32(&fw32.0, &u32_tokens).unwrap();
        let meta = std::fs::metadata(&fw32.0).unwrap();
        assert_eq!(
            meta.len(),
            FINEWEB_HEADER_BYTES + (u32_tokens.len() as u64) * 4
        );
        let bin = TokenBin::open_fineweb_u32(&fw32.0).unwrap();
        assert_eq!(bin.len(), u32_tokens.len() as u64);
        bin.read_into_u32(0, &mut got32).unwrap();
        assert_eq!(got32, u32_tokens);

        // Streaming writer with multiple chunks and empty FineWeb shard
        let fw_stream = tmp("w-fw-stream");
        let mut w = TokenBinWriter::create_fineweb_u32(&fw_stream.0).unwrap();
        assert!(w.is_empty());
        assert_eq!(w.token_width(), TokenWidth::U32);
        w.write_u16(&[10, 20]).unwrap();
        w.write_u32(&[128_256]).unwrap();
        assert_eq!(w.len(), 3);
        assert_eq!(w.finish().unwrap(), 3);
        let bin = TokenBin::open_fineweb(&fw_stream.0).unwrap();
        assert_eq!(bin.token_width(), TokenWidth::U32);
        let mut got_stream = [0u32; 3];
        bin.read_into_u32(0, &mut got_stream).unwrap();
        assert_eq!(got_stream, [10, 20, 128_256]);

        let fw_empty = tmp("w-fw-empty");
        write_fineweb_u16(&fw_empty.0, &[]).unwrap();
        let bin = TokenBin::open_fineweb_u16(&fw_empty.0).unwrap();
        assert!(bin.is_empty());
    }

    #[test]
    fn writer_write_text_with_fixture_bpe_and_eot() {
        let bpe = crate::bpe::fixture_bpe();
        let path = tmp("w-bpe");
        let mut w = TokenBinWriter::create_fineweb_u16(&path.0).unwrap();
        let n1 = w.write_text(&bpe, "abc", false).unwrap();
        let n2 = w.write_text(&bpe, "bc", false).unwrap();
        assert_eq!(n1, 1);
        assert_eq!(n2, 1);

        // fixture_bpe has no <|endoftext|> piece, so append_eot=true must error cleanly
        let err = w.write_text(&bpe, "a", true).unwrap_err();
        assert!(err.detail().contains(ENDOFTEXT), "{err}");
        assert_eq!(w.len(), 2);
        assert_eq!(w.finish().unwrap(), 2);

        let bin = TokenBin::open_fineweb_u16(&path.0).unwrap();
        let mut got = [0u16; 2];
        bin.read_into(0, &mut got).unwrap();
        assert_eq!(got, [4, 5]);

        // BPE with ENDOFTEXT appends its piece ID when append_eot=true
        let bpe_eot = crate::bpe::BpeBuilder::new()
            .token(0, "a")
            .and_then(|b| b.token(1, "b"))
            .and_then(|b| b.token(2, "c"))
            .and_then(|b| b.token(3, "ab"))
            .and_then(|b| b.token(4, "abc"))
            .and_then(|b| b.token(5, ENDOFTEXT))
            .and_then(|b| b.merge(0, 1, 0, 3))
            .and_then(|b| b.merge(3, 2, 1, 4))
            .unwrap()
            .build()
            .unwrap();
        let path_eot = tmp("w-bpe-eot");
        let mut w = TokenBinWriter::create_headerless_u16(&path_eot.0).unwrap();
        let n = w.write_text(&bpe_eot, "abc", true).unwrap();
        assert_eq!(n, 2);
        w.finish().unwrap();

        let bin = TokenBin::open_headerless_u16(&path_eot.0).unwrap();
        let mut got_eot = [0u16; 2];
        bin.read_into(0, &mut got_eot).unwrap();
        assert_eq!(got_eot, [4, 5]);
    }

    #[test]
    fn writer_rejects_u16_overflow_without_partial_write() {
        let path = tmp("w-u16-ovf");
        let mut w = TokenBinWriter::create_headerless_u16(&path.0).unwrap();
        w.write_u32(&[1, 65_535]).unwrap();
        let err = w.write_u32(&[42, 65_536, 99]).unwrap_err();
        assert!(err.detail().contains("65536"), "{err}");
        assert!(err.detail().contains("index 3"), "{err}");
        assert!(err.detail().contains("exceeds u16::MAX"), "{err}");
        // Previous valid tokens remain intact and rejected batch wrote nothing
        assert_eq!(w.len(), 2);
        assert_eq!(w.finish().unwrap(), 2);

        let bin = TokenBin::open_headerless_u16(&path.0).unwrap();
        let mut got = [0u16; 2];
        bin.read_into(0, &mut got).unwrap();
        assert_eq!(got, [1, 65_535]);
    }

    #[test]
    fn writer_rejects_fineweb_count_over_i32_max() {
        // Direct header builder boundary: i32::MAX succeeds, i32::MAX + 1 fails
        let ok = build_fineweb_header(TokenWidth::U16, i32::MAX as u64).unwrap();
        assert_eq!(read_i32(&ok, 0), FINEWEB_MAGIC);
        assert_eq!(read_i32(&ok, 1), FINEWEB_VERSION);
        assert_eq!(read_i32(&ok, 2), i32::MAX);

        let err = build_fineweb_header(TokenWidth::U32, i32::MAX as u64 + 1).unwrap_err();
        assert!(err.detail().contains("i32::MAX"), "{err}");

        // Streaming writer refuses crossing i32::MAX on write_u16 and write_u32
        let path = tmp("w-fw-max");
        let mut w = TokenBinWriter::create_fineweb_u16(&path.0).unwrap();
        w.len_tokens = i32::MAX as u64;
        let err = w.write_u16(&[1]).unwrap_err();
        assert!(err.detail().contains("i32::MAX"), "{err}");
        let err = w.write_u32(&[1]).unwrap_err();
        assert!(err.detail().contains("i32::MAX"), "{err}");

        // Headerless writer is not bounded by i32::MAX
        let hpath = tmp("w-h-over-i32");
        let mut hw = TokenBinWriter::create_headerless_u16(&hpath.0).unwrap();
        hw.len_tokens = i32::MAX as u64;
        hw.write_u16(&[7]).unwrap();
        assert_eq!(hw.len(), i32::MAX as u64 + 1);
    }
}
