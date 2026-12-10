//! Strict safetensors reader and writer.
//!
//! A file is an 8-byte little-endian header length `n`, then `n` bytes of
//! UTF-8 JSON, then the data buffer. `n` must be in `1..=`[`MAX_HEADER_BYTES`]
//! (100_000_000, the upstream reference cap). Each tensor is
//! `dtype`, `shape`, and `data_offsets`. The tensors must tile the data
//! buffer with no gap and no overlap. Opening a file reads the header only;
//! [`SafeTensors::read_into`] copies one range with a positioned read.

use crate::error::IoError;
use crate::half::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use crate::json::{parse_json_with, JsonLimits, JsonNumber, JsonValue};
use crate::posread::read_exact_at;
use crate::replace::replace_with;
use crate::sha256::{to_hex, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::path::Path;

/// Default sequential read buffer for [`SafeTensorsStream`] (8 MiB).
pub const STREAM_CHUNK_BYTES: usize = 8 << 20;

/// Bytes a typed read decodes per `read_into`: the only buffer besides the
/// output.
const READ_CHUNK_BYTES: usize = 128 << 10;

/// Largest header accepted. The format's reference implementation uses
/// 100_000_000, not 100 MiB (104_857_600).
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Every dtype tag of the safetensors specification and of the released
/// safetensors 0.8.0 (its adapter tables add `"F8_E4M3FNUZ"`, `"F8_E5M2FNUZ"`
/// and `"C64"`), so one tensor of an unfamiliar type never rejects the file
/// that holds it. The header strings are: `"BOOL"`, `"F4"`, `"F6_E2M3"`, `"F6_E3M2"`, `"U8"`, `"I8"`,
/// `"F8_E5M2"`, `"F8_E4M3"`, `"F8_E8M0"`, `"F8_E4M3FNUZ"`, `"F8_E5M2FNUZ"`,
/// `"C64"` (two f32, 8 bytes), `"I16"`, `"U16"`, `"F16"`,
/// `"BF16"`, `"I32"`, `"U32"`, `"F32"`, `"F64"`, `"I64"` and `"U64"`.
///
/// This crate decodes F32, BF16, F16, I64 and U16 ([`SafeTensors::read_f32`],
/// [`SafeTensors::read_f32_widened`], [`SafeTensors::read_bf16_bits`],
/// [`SafeTensors::read_i64`], [`SafeTensors::read_u16`]); a tensor of any
/// other dtype parses, its raw bytes stay readable through
/// [`SafeTensors::read_bytes`], and a typed read of it is refused naming the
/// tensor and its dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StDtype {
    F32,
    BF16,
    F16,
    I64,
    U16,
    Bool,
    F4,
    F6E2M3,
    F6E3M2,
    U8,
    I8,
    F8E5M2,
    F8E4M3,
    F8E8M0,
    F8E4M3Fnuz,
    F8E5M2Fnuz,
    C64,
    I16,
    I32,
    U32,
    F64,
    U64,
}

pub type Dtype = StDtype;

impl StDtype {
    /// Bits per element: 4 and 6 for the sub-byte floats, otherwise 8 times
    /// [`Self::size`].
    pub fn bits(self) -> u64 {
        match self {
            StDtype::F4 => 4,
            StDtype::F6E2M3 | StDtype::F6E3M2 => 6,
            other => other.size() * 8,
        }
    }

    /// Bytes per element, for the byte-aligned dtypes. The sub-byte floats
    /// (`F4`, `F6_*`) have no whole-byte width and report 0; use
    /// [`Self::bits`] for sizes.
    pub fn size(self) -> u64 {
        match self {
            StDtype::F4 | StDtype::F6E2M3 | StDtype::F6E3M2 => 0,
            StDtype::Bool
            | StDtype::U8
            | StDtype::I8
            | StDtype::F8E5M2
            | StDtype::F8E4M3
            | StDtype::F8E8M0
            | StDtype::F8E4M3Fnuz
            | StDtype::F8E5M2Fnuz => 1,
            StDtype::U16 | StDtype::BF16 | StDtype::F16 | StDtype::I16 => 2,
            StDtype::F32 | StDtype::I32 | StDtype::U32 => 4,
            StDtype::I64 | StDtype::F64 | StDtype::U64 | StDtype::C64 => 8,
        }
    }

    fn tag(self) -> &'static str {
        match self {
            StDtype::F32 => "F32",
            StDtype::BF16 => "BF16",
            StDtype::F16 => "F16",
            StDtype::I64 => "I64",
            StDtype::U16 => "U16",
            StDtype::Bool => "BOOL",
            StDtype::F4 => "F4",
            StDtype::F6E2M3 => "F6_E2M3",
            StDtype::F6E3M2 => "F6_E3M2",
            StDtype::U8 => "U8",
            StDtype::I8 => "I8",
            StDtype::F8E5M2 => "F8_E5M2",
            StDtype::F8E4M3 => "F8_E4M3",
            StDtype::F8E8M0 => "F8_E8M0",
            StDtype::F8E4M3Fnuz => "F8_E4M3FNUZ",
            StDtype::F8E5M2Fnuz => "F8_E5M2FNUZ",
            StDtype::C64 => "C64",
            StDtype::I16 => "I16",
            StDtype::I32 => "I32",
            StDtype::U32 => "U32",
            StDtype::F64 => "F64",
            StDtype::U64 => "U64",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        Ok(match s {
            "F32" => StDtype::F32,
            "BF16" => StDtype::BF16,
            "F16" => StDtype::F16,
            "I64" => StDtype::I64,
            "U16" => StDtype::U16,
            "BOOL" => StDtype::Bool,
            "F4" => StDtype::F4,
            "F6_E2M3" => StDtype::F6E2M3,
            "F6_E3M2" => StDtype::F6E3M2,
            "U8" => StDtype::U8,
            "I8" => StDtype::I8,
            "F8_E5M2" => StDtype::F8E5M2,
            "F8_E4M3" => StDtype::F8E4M3,
            "F8_E8M0" => StDtype::F8E8M0,
            "F8_E4M3FNUZ" => StDtype::F8E4M3Fnuz,
            "F8_E5M2FNUZ" => StDtype::F8E5M2Fnuz,
            "C64" => StDtype::C64,
            "I16" => StDtype::I16,
            "I32" => StDtype::I32,
            "U32" => StDtype::U32,
            "F64" => StDtype::F64,
            "U64" => StDtype::U64,
            other => {
                return Err(format!(
                    "unknown dtype {other:?} (not a tag ojas knows; compared against safetensors 0.8.0)"
                ))
            }
        })
    }
}

/// Little-endian bytes of `values` stored as `dtype`, for [`TensorOut::data`].
///
/// F32 is a copy. BF16 and F16 round each value to nearest even
/// ([`f32_to_bf16`], [`f32_to_f16`]); a value past the format's range becomes
/// infinity, as torch's `.to(torch.float16)` does. Integer dtypes are refused.
pub fn encode_f32_as(dtype: StDtype, values: &[f32]) -> Result<Vec<u8>, IoError> {
    let width = match dtype {
        StDtype::F32 => 4,
        StDtype::BF16 | StDtype::F16 => 2,
        _ => {
            return Err(IoError::new(format!(
                "{dtype:?} is not a floating-point encoding"
            )))
        }
    };
    let len = values
        .len()
        .checked_mul(width)
        .ok_or_else(|| IoError::new("encoded length overflows"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| IoError::new(format!("allocation of {len} bytes refused")))?;
    for &v in values {
        match dtype {
            StDtype::BF16 => out.extend_from_slice(&f32_to_bf16(v).to_le_bytes()),
            StDtype::F16 => out.extend_from_slice(&f32_to_f16(v).to_le_bytes()),
            _ => out.extend_from_slice(&v.to_le_bytes()),
        }
    }
    Ok(out)
}

/// One tensor's header entry. Offsets are byte offsets into the data buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: StDtype,
    pub shape: Vec<u64>,
    pub begin: u64,
    pub end: u64,
}

impl TensorInfo {
    /// Product of `shape` (1 for a scalar).
    pub fn numel(&self) -> usize {
        let mut p = 1usize;
        for &d in &self.shape {
            p = p.saturating_mul(usize::try_from(d).unwrap_or(usize::MAX));
        }
        p
    }

    /// Shape converted to `usize` for host index calculations.
    pub fn shape_usize(&self) -> Vec<usize> {
        self.shape
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(usize::MAX))
            .collect()
    }
}

/// The index a sharded Hugging Face checkpoint ships beside its shards.
pub const INDEX_FILE_NAME: &str = "model.safetensors.index.json";

/// One tensor to write. `data.len()` must equal the shape product times the
/// dtype width. Products use checked arithmetic.
pub struct TensorOut<'a> {
    pub name: &'a str,
    pub dtype: StDtype,
    pub shape: &'a [u64],
    pub data: &'a [u8],
}

impl<'a> TensorOut<'a> {
    fn spec(&self) -> TensorSpec<'a> {
        TensorSpec {
            name: self.name,
            dtype: self.dtype,
            shape: self.shape,
        }
    }
}

/// One tensor declared to [`SafeTensorsWriter::new`]: a [`TensorOut`] without
/// its bytes, which are streamed later.
#[derive(Clone, Copy, Debug)]
pub struct TensorSpec<'a> {
    pub name: &'a str,
    pub dtype: StDtype,
    pub shape: &'a [u64],
}

/// What identifies a file's contents at one moment: size, modification time
/// (to the nanosecond), inode and device.
///
/// [`SafeTensors::from_file_with_limit`] records it and every read re-checks
/// it on the same handle (`fstat`, so no path swap matters); a mismatch is a
/// "changed since it was opened" error. A file rewritten in place after the
/// header was validated would otherwise be read with the old header's offsets
/// and yield plausible wrong weights, which is worse than a refusal. Limits
/// and consequences, by design:
///
/// * a rename-replace at the path is not detected, and must not be: the handle
///   still names the old inode, so reads keep serving that file's own
///   consistent bytes;
/// * a metadata-only change (`touch`) changes the mtime and so refuses the
///   next read: it fails closed rather than guessing the contents are
///   unchanged;
/// * a rewrite that restores the mtime (`utimes`) is not detected;
/// * the stamp is checked before and after each positioned read, which
///   narrows a rewrite racing a read to one entirely inside one nanosecond
///   tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    mtime: (i64, i64),
    ino: u64,
    dev: u64,
}

impl FileStamp {
    #[cfg(unix)]
    fn of(f: &File) -> std::io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let md = f.metadata()?;
        Ok(Self {
            len: md.len(),
            mtime: (md.mtime(), md.mtime_nsec()),
            ino: md.ino(),
            dev: md.dev(),
        })
    }

    /// No inode or device number is available off unix without unstable std,
    /// and a length-and-mtime-only stamp would weaken the fail-closed identity
    /// check, so the open is refused (`io_kind()` is `Some(Unsupported)`).
    #[cfg(not(unix))]
    fn of(_f: &File) -> std::io::Result<Self> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "file identity (inode and device) is not available on this platform",
        ))
    }

    /// Err if `f` no longer matches `self`.
    fn recheck(&self, f: &File) -> Result<(), IoError> {
        let now = Self::of(f).map_err(|e| IoError::io(e.to_string(), e))?;
        if now != *self {
            return Err(IoError::new(format!(
                "file changed since it was opened (was {self:?}, now {now:?}); \
                 refusing to read it with the old header's offsets"
            )));
        }
        Ok(())
    }
}

#[derive(Debug)]
enum Source<'a> {
    File {
        file: File,
        data_start: u64,
        /// The handle's identity when its header was validated. Checked on
        /// every read: one `fstat` per positioned chunk either side, which is
        /// far below the cost of the chunk's own I/O.
        stamp: FileStamp,
    },
    /// Data buffer only (the bytes after the header). Used by [`SafeTensors::parse`].
    Memory { data: &'a [u8] },
    /// The whole serialization, header included, owned by the reader. Used by
    /// [`SafeTensors::from_bytes`] for a checkpoint built on the host, which
    /// has no file to borrow from and no caller buffer to outlive.
    Owned { data: Vec<u8>, data_start: u64 },
}

/// A validated safetensors header, plus a handle for positioned data reads.
///
/// [`SafeTensors::parse`] borrows the caller's buffer. [`SafeTensors::open`]
/// does not, so its lifetime is `'static`.
#[derive(Debug)]
pub struct SafeTensors<'a> {
    source: Source<'a>,
    /// The caller's payload budget, applied to the header's declared bytes at
    /// open and again to each read's own allocation. `None` is unbounded; see
    /// [`check_payload_budget`] for why that is deliberate here.
    limit: Option<u64>,
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
}

impl<'a> SafeTensors<'a> {
    /// Validate `bytes` as a whole file. Does not touch the filesystem.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, IoError> {
        Self::parse_with_limit(bytes, None)
    }

    /// [`Self::parse`], refusing a buffer whose declared tensor bytes exceed
    /// `limit`, which also bounds every later read's own allocation.
    pub fn parse_with_limit(bytes: &'a [u8], limit: Option<u64>) -> Result<Self, IoError> {
        let (header, data_start, data_len) = split_header(bytes, bytes.len() as u64)?;
        let (tensors, metadata) = parse_header(&header, data_len)?;
        check_payload_budget("declared tensor bytes", data_len, limit)?;
        let data = bytes
            .get(data_start as usize..)
            .ok_or_else(|| IoError::new("truncated file"))?;
        Ok(Self {
            source: Source::Memory { data },
            limit,
            tensors,
            metadata,
        })
    }

    /// Validate `bytes`, a whole serialization the caller hands over, exactly
    /// as [`Self::open`] validates a file. For checkpoints built on the host
    /// (tests, conversions) that never touch the file system; unlike
    /// [`Self::parse`] the reader owns the buffer, so the result is `'static`.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<SafeTensors<'static>, IoError> {
        Self::from_bytes_with_limit(bytes, None)
    }

    /// [`Self::from_bytes`] under the payload budget
    /// [`Self::open_with_limit`] describes.
    pub fn from_bytes_with_limit(
        bytes: Vec<u8>,
        limit: Option<u64>,
    ) -> Result<SafeTensors<'static>, IoError> {
        let total = bytes.len() as u64;
        let (header, data_start, data_len) = split_header(&bytes, total)?;
        let (tensors, metadata) = parse_header(&header, data_len)?;
        check_payload_budget("declared tensor bytes", data_len, limit)?;
        Ok(SafeTensors {
            source: Source::Owned {
                data: bytes,
                data_start,
            },
            limit,
            tensors,
            metadata,
        })
    }

    /// Parse `bytes`, naming the caller's label in errors or logging if applicable.
    pub fn from_bytes_named(what: &str, bytes: Vec<u8>) -> Result<SafeTensors<'static>, IoError> {
        Self::from_bytes(bytes).map_err(|e| IoError::wrap(format!("{what}: {}", e.detail()), e))
    }

    /// Open `path` and validate its header. Tensor bytes stay on disk.
    pub fn open(path: &Path) -> Result<SafeTensors<'static>, IoError> {
        Self::open_with_limit(path, None)
    }

    /// [`Self::open`], refusing before any payload allocation a file whose
    /// declared tensor bytes exceed `limit`. The same budget is applied again
    /// to each read's own allocation, because a read can allocate more than
    /// the file declares: a 16-bit tensor widened to f32 takes twice its
    /// stored bytes. `None` is unbounded.
    pub fn open_with_limit(
        path: &Path,
        limit: Option<u64>,
    ) -> Result<SafeTensors<'static>, IoError> {
        let what = path.display();
        // Not `File::open`: a checkpoint can name a FIFO, and opening one for
        // reading blocks until a writer appears, so the loader would hang
        // instead of refusing. `open_regular_file` is the one owner of that
        // refusal. Symlinks are still followed, which a Hugging Face snapshot
        // needs.
        let (file, _) = crate::open::open_regular_file(path)
            .map_err(|e| IoError::wrap(e.detail().to_string(), e))?;
        Self::from_file_with_limit(file, limit)
            .map_err(|e| IoError::wrap(format!("{what}: {}", e.detail()), e))
    }

    /// Validate the header of a file the caller already opened, for example
    /// with `O_NOFOLLOW`. Same checks and caps as [`Self::open`], which calls
    /// this. Anything but a regular file is refused here before a byte is
    /// read; the open itself is the caller's, and [`Self::open`] does it
    /// through [`crate::open_regular_file`] so that a FIFO is refused rather
    /// than blocking it. Reads are positioned: the file's cursor is neither
    /// used nor moved.
    pub fn from_file(file: File) -> Result<SafeTensors<'static>, IoError> {
        Self::from_file_with_limit(file, None)
    }

    /// [`Self::from_file`] under the payload budget [`Self::open_with_limit`]
    /// describes.
    pub fn from_file_with_limit(
        file: File,
        limit: Option<u64>,
    ) -> Result<SafeTensors<'static>, IoError> {
        let meta = file.metadata().map_err(|e| IoError::io(e.to_string(), e))?;
        if !meta.is_file() {
            return Err(IoError::new("not a regular file"));
        }
        // One `fstat` is the source of both the length the header is validated
        // against and the identity every read re-checks, so a rewrite between
        // two of them cannot leave the two disagreeing.
        let stamp = FileStamp::of(&file).map_err(|e| IoError::io(e.to_string(), e))?;
        let file_len = stamp.len;
        if file_len < 8 {
            return Err(IoError::new(format!(
                "truncated file: header length needs 8 bytes, the file has {file_len}"
            )));
        }
        let mut prefix = [0u8; 8];
        read_exact_at(&file, &mut prefix, 0)
            .map_err(|e| IoError::io(format!("header length: {e}"), e))?;
        let n = u64::from_le_bytes(prefix);
        check_header_len(n, file_len)?;
        let n_us = usize::try_from(n).map_err(|_| IoError::new("header length exceeds usize"))?;
        let mut header = Vec::new();
        header
            .try_reserve_exact(n_us)
            .map_err(|_| IoError::new(format!("header allocation of {n_us} bytes refused")))?;
        header.resize(n_us, 0);
        read_exact_at(&file, &mut header, 8).map_err(|e| IoError::io(format!("header: {e}"), e))?;
        let data_start = 8 + n;
        let data_len = file_len - data_start;
        let (tensors, metadata) = parse_header(&header, data_len)?;
        check_payload_budget("declared tensor bytes", data_len, limit)?;
        Ok(SafeTensors {
            source: Source::File {
                file,
                data_start,
                stamp,
            },
            limit,
            tensors,
            metadata,
        })
    }

    /// Refuse, before it is made, an allocation of `elems` elements of
    /// `elem_size` bytes that exceeds the payload budget.
    ///
    /// `open` bounds what the header declares; a read can allocate more than
    /// that, so each allocating read is checked against the same budget
    /// through this one owner. The `_into` readers write into storage the
    /// caller already owns and so have nothing to bound here.
    fn check_alloc(&self, name: &str, elems: usize, elem_size: usize) -> Result<(), IoError> {
        let bytes = (elems as u64).saturating_mul(elem_size as u64);
        check_payload_budget(&format!("{name}: read allocation"), bytes, self.limit)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, IoError> {
        self.tensors
            .get(name)
            .ok_or_else(|| IoError::new(format!("no tensor {name:?}")))
    }

    /// Tensor bytes this file's header declares, which the tensors tile
    /// exactly. What a caller applying its own payload policy needs to know
    /// about an open file without re-reading the header.
    pub fn declared_payload_bytes(&self) -> u64 {
        declared_bytes_of(&self.tensors)
    }

    /// Copy `dst.len()` bytes of tensor `name`, starting `offset` bytes into
    /// that tensor. The read is positioned: the rest of the file is not loaded.
    /// `offset` past the tensor, or a range that would run past it, is an error.
    pub fn read_into(&self, name: &str, offset: u64, dst: &mut [u8]) -> Result<(), IoError> {
        let info = self.info(name)?;
        let span = info.end - info.begin;
        let need = u64::try_from(dst.len())
            .map_err(|_| IoError::new(format!("{name}: read length exceeds u64")))?;
        let end = offset
            .checked_add(need)
            .ok_or_else(|| IoError::new(format!("{name}: read offset overflows")))?;
        if end > span {
            return Err(IoError::new(format!(
                "{name}: read [{offset}, {end}) outside tensor length {span}"
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let at = info
            .begin
            .checked_add(offset)
            .ok_or_else(|| IoError::new(format!("{name}: data offset overflows")))?;
        match &self.source {
            Source::Memory { data } => {
                let start = usize::try_from(at)
                    .map_err(|_| IoError::new(format!("{name}: offset exceeds usize")))?;
                let stop = start + dst.len();
                let src = data
                    .get(start..stop)
                    .ok_or_else(|| IoError::new(format!("{name}: truncated tensor data")))?;
                dst.copy_from_slice(src);
                Ok(())
            }
            // The owned buffer holds the header too, so the data offset is
            // taken from where the header ended.
            Source::Owned { data, data_start } => {
                let abs = data_start
                    .checked_add(at)
                    .ok_or_else(|| IoError::new(format!("{name}: data offset overflows")))?;
                let start = usize::try_from(abs)
                    .map_err(|_| IoError::new(format!("{name}: offset exceeds usize")))?;
                let stop = start
                    .checked_add(dst.len())
                    .ok_or_else(|| IoError::new(format!("{name}: read end overflows")))?;
                let src = data
                    .get(start..stop)
                    .ok_or_else(|| IoError::new(format!("{name}: truncated tensor data")))?;
                dst.copy_from_slice(src);
                Ok(())
            }
            Source::File {
                file,
                data_start,
                stamp,
            } => {
                let abs = data_start
                    .checked_add(at)
                    .ok_or_else(|| IoError::new(format!("{name}: file offset overflows")))?;
                // From the handle whose header was validated, never the path
                // again, and only while that handle still names the same
                // contents. A truncation of this file is caught here rather
                // than coming back as short data.
                stamp
                    .recheck(file)
                    .map_err(|e| IoError::wrap(format!("{name}: {}", e.detail()), e))?;
                read_exact_at(file, dst, abs)
                    .map_err(|e| IoError::io(format!("{name}: data: {e}"), e))?;
                stamp
                    .recheck(file)
                    .map_err(|e| IoError::wrap(format!("{name}: {}", e.detail()), e))
            }
        }
    }

    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, IoError> {
        let info = self.info(name)?;
        let len = usize::try_from(info.end - info.begin)
            .map_err(|_| IoError::new(format!("{name}: tensor too large for this host")))?;
        self.check_alloc(name, len, 1)?;
        let mut dst = Vec::new();
        dst.try_reserve_exact(len)
            .map_err(|_| IoError::new(format!("{name}: allocation of {len} bytes refused")))?;
        dst.resize(len, 0);
        self.read_into(name, 0, &mut dst)?;
        Ok(dst)
    }

    /// Read the raw byte slice for a tensor by name and its header info.
    pub fn read_raw(&self, name: &str) -> Result<(TensorInfo, Vec<u8>), IoError> {
        let info = self.info(name)?.clone();
        let bytes = self.read_bytes(name)?;
        Ok((info, bytes))
    }

    pub fn read_f32(&self, name: &str) -> Result<(Vec<u64>, Vec<f32>), IoError> {
        self.read_typed(name, StDtype::F32, 4, |c| {
            f32::from_le_bytes([c[0], c[1], c[2], c[3]])
        })
    }

    /// An F32, BF16 or F16 tensor as f32. Half-width values decode exactly
    /// ([`bf16_to_f32`], [`f16_to_f32`]). Integer tensors are refused. Use
    /// [`Self::read_f32`] to require F32 storage.
    pub fn read_f32_widened(&self, name: &str) -> Result<(Vec<u64>, Vec<f32>), IoError> {
        let dtype = self.info(name)?.dtype;
        match dtype {
            StDtype::F32 => self.read_f32(name),
            StDtype::BF16 => self.read_typed(name, dtype, 2, |c| {
                bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))
            }),
            StDtype::F16 => self.read_typed(name, dtype, 2, |c| {
                f16_to_f32(u16::from_le_bytes([c[0], c[1]]))
            }),
            // Worded as `read_f32_into` words the same refusal: two readers
            // for one question used to answer it in two different sentences.
            _ => Err(IoError::new(format!(
                "{name}: cannot read {dtype:?} as f32"
            ))),
        }
    }

    /// A BF16 tensor's raw bits (`f32` bits `>> 16`), not widened: half the
    /// bytes of [`Self::read_f32_widened`]. Any other storage is refused.
    pub fn read_bf16_bits(&self, name: &str) -> Result<(Vec<u64>, Vec<u16>), IoError> {
        self.read_typed(name, StDtype::BF16, 2, |c| u16::from_le_bytes([c[0], c[1]]))
    }

    pub fn read_i64(&self, name: &str) -> Result<(Vec<u64>, Vec<i64>), IoError> {
        self.read_typed(name, StDtype::I64, 8, |c| {
            i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
        })
    }

    pub fn read_u16(&self, name: &str) -> Result<(Vec<u64>, Vec<u16>), IoError> {
        self.read_typed(name, StDtype::U16, 2, |c| u16::from_le_bytes([c[0], c[1]]))
    }

    /// A U8 tensor and its shape. Any other storage is refused.
    pub fn read_u8(&self, name: &str) -> Result<(Vec<u64>, Vec<u8>), IoError> {
        self.read_typed(name, StDtype::U8, 1, |c| c[0])
    }

    /// An I8 tensor (int8 weights) and its shape. Any other storage is
    /// refused: reinterpreting another dtype's bytes is the caller's decision,
    /// not the loader's.
    pub fn read_i8(&self, name: &str) -> Result<(Vec<u64>, Vec<i8>), IoError> {
        self.read_typed(name, StDtype::I8, 1, |c| c[0] as i8)
    }

    /// A U32 tensor and its shape (MLX packs eight 4-bit weights per
    /// element). Any other storage is refused.
    pub fn read_u32(&self, name: &str) -> Result<(Vec<u64>, Vec<u32>), IoError> {
        self.read_typed(name, StDtype::U32, 4, |c| {
            u32::from_le_bytes([c[0], c[1], c[2], c[3]])
        })
    }

    /// `name` decoded `READ_CHUNK_BYTES` at a time into one fallibly reserved
    /// output.
    fn read_typed<T, F>(
        &self,
        name: &str,
        dtype: StDtype,
        width: usize,
        decode: F,
    ) -> Result<(Vec<u64>, Vec<T>), IoError>
    where
        F: Fn(&[u8]) -> T,
    {
        let info = self.info(name)?;
        if info.dtype != dtype {
            return Err(IoError::new(format!(
                "{name}: expected {dtype:?}, found {:?}",
                info.dtype
            )));
        }
        let span = info.end - info.begin;
        let width_u64 = width as u64;
        if span % width_u64 != 0 {
            return Err(IoError::new(format!(
                "{name}: data is not a multiple of {width}"
            )));
        }
        let count = usize::try_from(span / width_u64)
            .map_err(|_| IoError::new(format!("{name}: tensor too large for this host")))?;
        // The output, not the stored bytes: widening BF16 to f32 asks for
        // twice what the header declared, which `open`'s budget did not bound.
        self.check_alloc(name, count, std::mem::size_of::<T>())?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| IoError::new(format!("{name}: allocation of {count} elements refused")))?;
        // One bounded chunk at a time into the reserved output: the peak is
        // the output plus `READ_CHUNK_BYTES`, never a second tensor-sized copy.
        // On the heap and sized to the tensor: a worker thread's stack may be
        // 512 KiB.
        let chunk_len = (count * width).min(READ_CHUNK_BYTES);
        let mut chunk = Vec::new();
        chunk.try_reserve_exact(chunk_len).map_err(|_| {
            IoError::new(format!("{name}: allocation of {chunk_len} bytes refused"))
        })?;
        chunk.resize(chunk_len, 0u8);
        let per_chunk = chunk_len / width;
        while values.len() < count {
            let take = (count - values.len()).min(per_chunk);
            let bytes = &mut chunk[..take * width];
            self.read_into(name, (values.len() * width) as u64, bytes)?;
            values.extend(bytes.chunks_exact(width).map(&decode));
        }
        Ok((info.shape.clone(), values))
    }

    /// Read floating-point tensor `name` widened to f32 (F32, BF16, or F16) into `dst`,
    /// after checking `shape`.
    pub fn read_f32_into(
        &self,
        name: &str,
        shape: &[usize],
        dst: &mut [f32],
    ) -> Result<(), IoError> {
        let info = self.info(name)?;
        if info.shape.len() != shape.len()
            || !info.shape.iter().zip(shape).all(|(&a, &b)| a == b as u64)
        {
            return Err(IoError::new(format!(
                "{name}: shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
        if dst.len() != info.numel() {
            return Err(IoError::new(format!(
                "{name}: dst len {} != tensor numel {}",
                dst.len(),
                info.numel()
            )));
        }
        match info.dtype {
            StDtype::F32 => {
                let mut offset = 0usize;
                let mut chunk = vec![0u8; (dst.len() * 4).min(READ_CHUNK_BYTES)];
                while offset < dst.len() {
                    let take = (dst.len() - offset).min(chunk.len() / 4);
                    let bytes = &mut chunk[..take * 4];
                    self.read_into(name, (offset * 4) as u64, bytes)?;
                    for (i, &c) in bytes.as_chunks::<4>().0.iter().enumerate() {
                        dst[offset + i] = f32::from_le_bytes(c);
                    }
                    offset += take;
                }
                Ok(())
            }
            StDtype::BF16 => {
                let mut offset = 0usize;
                let mut chunk = vec![0u8; (dst.len() * 2).min(READ_CHUNK_BYTES)];
                while offset < dst.len() {
                    let take = (dst.len() - offset).min(chunk.len() / 2);
                    let bytes = &mut chunk[..take * 2];
                    self.read_into(name, (offset * 2) as u64, bytes)?;
                    for (i, &c) in bytes.as_chunks::<2>().0.iter().enumerate() {
                        dst[offset + i] = bf16_to_f32(u16::from_le_bytes(c));
                    }
                    offset += take;
                }
                Ok(())
            }
            StDtype::F16 => {
                let mut offset = 0usize;
                let mut chunk = vec![0u8; (dst.len() * 2).min(READ_CHUNK_BYTES)];
                while offset < dst.len() {
                    let take = (dst.len() - offset).min(chunk.len() / 2);
                    let bytes = &mut chunk[..take * 2];
                    self.read_into(name, (offset * 2) as u64, bytes)?;
                    for (i, &c) in bytes.as_chunks::<2>().0.iter().enumerate() {
                        dst[offset + i] = f16_to_f32(u16::from_le_bytes(c));
                    }
                    offset += take;
                }
                Ok(())
            }
            other => Err(IoError::new(format!(
                "{name}: cannot read {other:?} as f32"
            ))),
        }
    }

    /// Read raw BF16 bits of tensor `name` into `dst`, after checking `shape`.
    pub fn read_bf16_bits_into(
        &self,
        name: &str,
        shape: &[usize],
        dst: &mut [u16],
    ) -> Result<(), IoError> {
        let info = self.info(name)?;
        if info.dtype != StDtype::BF16 {
            return Err(IoError::new(format!(
                "{name}: expected BF16, found {:?}",
                info.dtype
            )));
        }
        if info.shape.len() != shape.len()
            || !info.shape.iter().zip(shape).all(|(&a, &b)| a == b as u64)
        {
            return Err(IoError::new(format!(
                "{name}: shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
        if dst.len() != info.numel() {
            return Err(IoError::new(format!(
                "{name}: dst len {} != tensor numel {}",
                dst.len(),
                info.numel()
            )));
        }
        let mut offset = 0usize;
        let mut chunk = vec![0u8; (dst.len() * 2).min(READ_CHUNK_BYTES)];
        while offset < dst.len() {
            let take = (dst.len() - offset).min(chunk.len() / 2);
            let bytes = &mut chunk[..take * 2];
            self.read_into(name, (offset * 2) as u64, bytes)?;
            for (i, &c) in bytes.as_chunks::<2>().0.iter().enumerate() {
                dst[offset + i] = u16::from_le_bytes(c);
            }
            offset += take;
        }
        Ok(())
    }

    /// Read U32 tensor `name` into `dst`, after checking `shape`.
    pub fn read_u32_into(
        &self,
        name: &str,
        shape: &[usize],
        dst: &mut [u32],
    ) -> Result<(), IoError> {
        let info = self.info(name)?;
        if info.dtype != StDtype::U32 {
            return Err(IoError::new(format!(
                "{name}: expected U32, found {:?}",
                info.dtype
            )));
        }
        if info.shape.len() != shape.len()
            || !info.shape.iter().zip(shape).all(|(&a, &b)| a == b as u64)
        {
            return Err(IoError::new(format!(
                "{name}: shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
        if dst.len() != info.numel() {
            return Err(IoError::new(format!(
                "{name}: dst len {} != tensor numel {}",
                dst.len(),
                info.numel()
            )));
        }
        let mut offset = 0usize;
        let mut chunk = vec![0u8; (dst.len() * 4).min(READ_CHUNK_BYTES)];
        while offset < dst.len() {
            let take = (dst.len() - offset).min(chunk.len() / 4);
            let bytes = &mut chunk[..take * 4];
            self.read_into(name, (offset * 4) as u64, bytes)?;
            for (i, &c) in bytes.as_chunks::<4>().0.iter().enumerate() {
                dst[offset + i] = u32::from_le_bytes(c);
            }
            offset += take;
        }
        Ok(())
    }
}

/// What a model loader reads tensors through: one `.safetensors` file
/// ([`SafeTensors`]) or a sharded checkpoint ([`CheckpointView`]).
pub trait TensorSource {
    fn names(&self) -> Box<dyn Iterator<Item = &str> + '_>;
    fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), IoError>;
    fn read_bf16_bits(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), IoError>;
    fn read_f32_into(&self, name: &str, shape: &[usize], dst: &mut [f32]) -> Result<(), IoError>;
    fn read_bf16_bits_into(
        &self,
        name: &str,
        shape: &[usize],
        dst: &mut [u16],
    ) -> Result<(), IoError>;
    fn tensor_info(&self, name: &str) -> Result<TensorInfo, IoError>;
    fn read_u32_into(&self, name: &str, shape: &[usize], dst: &mut [u32]) -> Result<(), IoError>;
}

impl<'a> TensorSource for SafeTensors<'a> {
    fn names(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(SafeTensors::names(self))
    }
    fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), IoError> {
        let (shape, vals) = self.read_f32_widened(name)?;
        let shape_us = shape
            .into_iter()
            .map(|d| usize::try_from(d).unwrap_or(usize::MAX))
            .collect();
        Ok((shape_us, vals))
    }
    fn read_bf16_bits(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), IoError> {
        let (shape, vals) = self.read_bf16_bits(name)?;
        let shape_us = shape
            .into_iter()
            .map(|d| usize::try_from(d).unwrap_or(usize::MAX))
            .collect();
        Ok((shape_us, vals))
    }
    fn read_f32_into(&self, name: &str, shape: &[usize], dst: &mut [f32]) -> Result<(), IoError> {
        SafeTensors::read_f32_into(self, name, shape, dst)
    }
    fn read_bf16_bits_into(
        &self,
        name: &str,
        shape: &[usize],
        dst: &mut [u16],
    ) -> Result<(), IoError> {
        SafeTensors::read_bf16_bits_into(self, name, shape, dst)
    }
    fn tensor_info(&self, name: &str) -> Result<TensorInfo, IoError> {
        self.info(name).cloned()
    }
    fn read_u32_into(&self, name: &str, shape: &[usize], dst: &mut [u32]) -> Result<(), IoError> {
        SafeTensors::read_u32_into(self, name, shape, dst)
    }
}

/// A checkpoint's tensors across one or several `.safetensors` files, each
/// name resolved through the index's `weight_map`.
#[derive(Debug)]
pub struct CheckpointView {
    what: String,
    shards: Vec<SafeTensors<'static>>,
    owner: BTreeMap<String, usize>,
}

impl CheckpointView {
    pub fn open(path: &Path) -> Result<Self, IoError> {
        Self::open_with_limit(path, None)
    }

    pub fn open_with_limit(path: &Path, limit: Option<u64>) -> Result<Self, IoError> {
        let what = path.display().to_string();
        let md = std::fs::metadata(path).map_err(|e| IoError::io(format!("{what}: {e}"), e))?;
        if md.is_dir() {
            let index = path.join(INDEX_FILE_NAME);
            return match std::fs::symlink_metadata(&index) {
                Ok(_) => Self::open_index(&index, limit),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    Self::open_single(&path.join("model.safetensors"), limit)
                }
                Err(e) => Err(IoError::io(format!("{}: {e}", index.display()), e)),
            };
        }
        if path.extension().is_some_and(|e| e == "json") {
            Self::open_index(path, limit)
        } else {
            Self::open_single(path, limit)
        }
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Tensor bytes the shards' headers declare in total. What a caller
    /// applying its own payload policy needs for a whole checkpoint.
    pub fn declared_payload_bytes(&self) -> u64 {
        self.shards
            .iter()
            .map(declared_bytes)
            .fold(0u64, |a, b| a.saturating_add(b))
    }

    fn open_single(path: &Path, limit: Option<u64>) -> Result<Self, IoError> {
        // The budget is the reader's own now, so it holds for the shard's
        // header at open and for every read made through it afterwards.
        let st = SafeTensors::open_with_limit(path, limit)?;
        let what = path.display().to_string();
        let owner = st.names().map(|n| (n.to_string(), 0)).collect();
        Ok(Self {
            what,
            shards: vec![st],
            owner,
        })
    }

    fn open_index(index_path: &Path, limit: Option<u64>) -> Result<Self, IoError> {
        let what = index_path.display().to_string();
        let dir = match index_path.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        let text = crate::open::read_regular_text(index_path, MAX_INDEX_BYTES, "index cap")?;
        // Naming the index is not decoration: a refusal like "no weight_map"
        // or "unexpected end at byte 0", in a snapshot directory holding a
        // config, an index and several shards, does not say which file was
        // wrong.
        let by_file =
            parse_index(&text).map_err(|e| IoError::wrap(format!("{what}: {}", e.detail()), e))?;

        let mut paths: Vec<(&String, std::path::PathBuf)> = Vec::with_capacity(by_file.len());
        for (file, names) in &by_file {
            paths.push((
                file,
                shard_path(dir, file, &names[0])
                    .map_err(|e| IoError::wrap(format!("{what}: {}", e.detail()), e))?,
            ));
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut owner = BTreeMap::new();
        let mut declared = 0u64;
        for (i, ((file, path), names)) in paths.iter().zip(by_file.values()).enumerate() {
            // Per shard, inside the reader (so the shard's own reads stay
            // bounded too), and then cumulatively across the shards opened so
            // far: an oversized shard is named before the rest are touched.
            let st = SafeTensors::open_with_limit(path, limit)?;
            declared = declared.saturating_add(declared_bytes(&st));
            check_payload_budget(&what, declared, limit)?;
            for n in names {
                if st.info(n).is_err() {
                    return Err(IoError::new(format!(
                        "{what}: weight_map puts {n:?} in {file:?}, which has no such tensor"
                    )));
                }
            }
            for n in st.names() {
                if names.binary_search_by(|m| m.as_str().cmp(n)).is_err() {
                    let elsewhere = by_file.iter().find(|(_, ns)| ns.iter().any(|m| m == n));
                    return Err(IoError::new(match elsewhere {
                        Some((other, _)) => format!("{what}: tensor {n:?} is in both {file:?} and {other:?}"),
                        None => format!("{what}: {file:?} holds tensor {n:?}, which the weight_map does not list"),
                    }));
                }
                owner.insert(n.to_string(), i);
            }
            shards.push(st);
        }
        Ok(Self {
            what,
            shards,
            owner,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.shard(name).ok()?.info(name).ok()
    }

    pub fn shard(&self, name: &str) -> Result<&SafeTensors<'static>, IoError> {
        match self.owner.get(name) {
            Some(&i) => Ok(&self.shards[i]),
            None => Err(IoError::new(format!("{}: no tensor {name:?}", self.what))),
        }
    }
}

impl TensorSource for CheckpointView {
    fn names(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        Box::new(self.owner.keys().map(String::as_str))
    }
    fn read_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), IoError> {
        let st = self.shard(name)?;
        TensorSource::read_f32(st, name)
    }
    fn read_bf16_bits(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), IoError> {
        let st = self.shard(name)?;
        TensorSource::read_bf16_bits(st, name)
    }
    fn read_f32_into(&self, name: &str, shape: &[usize], dst: &mut [f32]) -> Result<(), IoError> {
        self.shard(name)?.read_f32_into(name, shape, dst)
    }
    fn read_bf16_bits_into(
        &self,
        name: &str,
        shape: &[usize],
        dst: &mut [u16],
    ) -> Result<(), IoError> {
        self.shard(name)?.read_bf16_bits_into(name, shape, dst)
    }
    fn tensor_info(&self, name: &str) -> Result<TensorInfo, IoError> {
        self.shard(name)?.info(name).cloned()
    }
    fn read_u32_into(&self, name: &str, shape: &[usize], dst: &mut [u32]) -> Result<(), IoError> {
        self.shard(name)?.read_u32_into(name, shape, dst)
    }
}

/// I/O counters collected by [`SafeTensorsStream`] during a single-pass read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamStats {
    /// Total bytes read sequentially from the file (header length + header + payload).
    pub bytes_read: u64,
    /// Number of underlying `File::read` syscalls issued.
    pub read_calls: u64,
    /// Configured sequential chunk buffer size in bytes.
    pub chunk_bytes: usize,
}

/// Finalized single-pass digest and I/O counters returned by
/// [`SafeTensorsStream::finish`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamDigest {
    /// Lowercase 64-character hex SHA-256 of the entire file (`[0..file_len)`).
    pub sha256_hex: String,
    /// Total bytes hashed (guaranteed equal to the file length).
    pub bytes_hashed: u64,
    /// Sequential file I/O counters.
    pub stats: StreamStats,
}

/// Sequential, single-pass safetensors reader with fused SHA-256 hashing.
///
/// Opens a regular file once, captures [`FileStamp`], parses the header from
/// the leading bytes while feeding them into [`Sha256`], and then streams the
/// payload sequentially from byte 0 to EOF in large chunks (default
/// [`STREAM_CHUNK_BYTES`] = 8 MiB) while updating the hasher.
///
/// At EOF, [`Self::finish`] drains any remaining trailing bytes into the
/// hasher, verifies that total bytes hashed equal the file length, re-checks
/// [`FileStamp`], and returns the finalized SHA-256 digest.
#[derive(Debug)]
pub struct SafeTensorsStream {
    file: File,
    stamp: FileStamp,
    file_len: u64,
    data_start: u64,
    data_len: u64,
    tensors: BTreeMap<String, TensorInfo>,
    metadata: BTreeMap<String, String>,
    hasher: Sha256,
    bytes_hashed: u64,
    buf: Vec<u8>,
    buf_pos: usize,
    buf_len: usize,
    data_pos: u64,
    read_calls: u64,
    chunk_bytes: usize,
}

/// Reads exactly `dst.len()` bytes sequentially from `file`, retrying on
/// `EINTR` and counting each successful or partial `read` call.
fn read_exact_seq(
    file: &mut File,
    mut dst: &mut [u8],
    read_calls: &mut u64,
    what: &str,
) -> Result<(), IoError> {
    while !dst.is_empty() {
        match file.read(dst) {
            Ok(0) => {
                return Err(IoError::new(format!(
                    "{what}: unexpected EOF (file shrank while streaming)"
                )));
            }
            Ok(n) => {
                *read_calls += 1;
                dst = &mut dst[n..];
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(IoError::io(format!("{what}: {e}"), e)),
        }
    }
    Ok(())
}

impl SafeTensorsStream {
    /// Opens `path` once as a regular file, validates its safetensors header
    /// while feeding the leading bytes into SHA-256, and prepares sequential
    /// payload streaming with [`STREAM_CHUNK_BYTES`].
    pub fn open(path: &Path) -> Result<Self, IoError> {
        Self::open_with_options(path, None, STREAM_CHUNK_BYTES)
    }

    /// [`Self::open`] with a payload byte limit and custom sequential read
    /// chunk size (clamped to at least 1 byte).
    pub fn open_with_options(
        path: &Path,
        limit: Option<u64>,
        chunk_bytes: usize,
    ) -> Result<Self, IoError> {
        let what = path.display();
        let (file, _) = crate::open::open_regular_file(path)
            .map_err(|e| IoError::wrap(e.detail().to_string(), e))?;
        Self::from_file_with_options(file, limit, chunk_bytes)
            .map_err(|e| IoError::wrap(format!("{what}: {}", e.detail()), e))
    }

    /// Creates a sequential stream over an already-opened regular `file`
    /// (cursor must be at byte 0).
    pub fn from_file(file: File) -> Result<Self, IoError> {
        Self::from_file_with_options(file, None, STREAM_CHUNK_BYTES)
    }

    /// [`Self::from_file`] with an optional payload limit and custom chunk size.
    pub fn from_file_with_options(
        mut file: File,
        limit: Option<u64>,
        chunk_bytes: usize,
    ) -> Result<Self, IoError> {
        let chunk_bytes = chunk_bytes.max(1);
        let meta = file.metadata().map_err(|e| IoError::io(e.to_string(), e))?;
        if !meta.is_file() {
            return Err(IoError::new("not a regular file"));
        }
        let stamp = FileStamp::of(&file).map_err(|e| IoError::io(e.to_string(), e))?;
        let file_len = stamp.len;
        if file_len < 8 {
            return Err(IoError::new(format!(
                "truncated file: header length needs 8 bytes, the file has {file_len}"
            )));
        }

        let mut hasher = Sha256::new();
        let mut read_calls = 0u64;

        let mut prefix = [0u8; 8];
        read_exact_seq(&mut file, &mut prefix, &mut read_calls, "header length")?;
        hasher.update(&prefix);
        let mut bytes_hashed = 8u64;

        let n = u64::from_le_bytes(prefix);
        check_header_len(n, file_len)?;
        let n_us = usize::try_from(n).map_err(|_| IoError::new("header length exceeds usize"))?;
        let mut header = Vec::new();
        header
            .try_reserve_exact(n_us)
            .map_err(|_| IoError::new(format!("header allocation of {n_us} bytes refused")))?;
        header.resize(n_us, 0);
        read_exact_seq(&mut file, &mut header, &mut read_calls, "header")?;
        hasher.update(&header);
        bytes_hashed = bytes_hashed
            .checked_add(n)
            .ok_or_else(|| IoError::new("hashed byte count overflows"))?;

        let data_start = 8 + n;
        let data_len = file_len - data_start;
        let (tensors, metadata) = parse_header(&header, data_len)?;
        check_payload_budget("declared tensor bytes", data_len, limit)?;

        let cap = usize::try_from(data_len).map_or(chunk_bytes, |d| d.min(chunk_bytes));
        let mut buf = Vec::new();
        buf.try_reserve_exact(cap)
            .map_err(|_| IoError::new(format!("stream buffer of {cap} bytes refused")))?;
        buf.resize(cap, 0u8);

        Ok(Self {
            file,
            stamp,
            file_len,
            data_start,
            data_len,
            tensors,
            metadata,
            hasher,
            bytes_hashed,
            buf,
            buf_pos: 0,
            buf_len: 0,
            data_pos: 0,
            read_calls,
            chunk_bytes,
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, IoError> {
        self.tensors
            .get(name)
            .ok_or_else(|| IoError::new(format!("no tensor {name:?}")))
    }

    pub fn declared_payload_bytes(&self) -> u64 {
        self.data_len
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// Current byte position within the tensor payload (`0..=declared_payload_bytes()`).
    pub fn data_pos(&self) -> u64 {
        self.data_pos
    }

    /// Current sequential I/O counters.
    pub fn stats(&self) -> StreamStats {
        StreamStats {
            bytes_read: self.bytes_hashed,
            read_calls: self.read_calls,
            chunk_bytes: self.chunk_bytes,
        }
    }

    /// Refills the internal sequential buffer when empty, feeding every newly
    /// read byte into SHA-256 exactly once.
    fn refill(&mut self) -> Result<usize, IoError> {
        debug_assert_eq!(self.buf_pos, self.buf_len);
        let remaining_file = self.file_len - self.bytes_hashed;
        if remaining_file == 0 {
            self.buf_pos = 0;
            self.buf_len = 0;
            return Ok(0);
        }
        let want =
            usize::try_from(remaining_file).map_or(self.buf.len(), |r| r.min(self.buf.len()));
        let mut filled = 0usize;
        while filled < want {
            match self.file.read(&mut self.buf[filled..want]) {
                Ok(0) => {
                    return Err(IoError::new(format!(
                        "file ended at byte {} of {} while streaming (it shrank)",
                        self.bytes_hashed + filled as u64,
                        self.file_len
                    )));
                }
                Ok(n) => {
                    self.read_calls += 1;
                    filled += n;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => {
                    return Err(IoError::io(
                        format!("read at byte {}: {e}", self.bytes_hashed + filled as u64),
                        e,
                    ))
                }
            }
        }
        self.hasher.update(&self.buf[..filled]);
        self.bytes_hashed += filled as u64;
        self.buf_pos = 0;
        self.buf_len = filled;
        Ok(filled)
    }

    /// Returns the next non-empty slice of up to `max_bytes` payload bytes and
    /// advances [`Self::data_pos`] by the returned slice's length. Returns an
    /// empty slice only when `max_bytes == 0` or the payload is exhausted.
    pub fn next_chunk(&mut self, max_bytes: usize) -> Result<&[u8], IoError> {
        if max_bytes == 0 || self.data_pos >= self.data_len {
            return Ok(&[]);
        }
        if self.buf_pos == self.buf_len && self.refill()? == 0 {
            return Ok(&[]);
        }
        let avail = self.buf_len - self.buf_pos;
        let rem = usize::try_from(self.data_len - self.data_pos).unwrap_or(usize::MAX);
        let take = avail.min(max_bytes).min(rem);
        let start = self.buf_pos;
        self.buf_pos += take;
        self.data_pos += take as u64;
        Ok(&self.buf[start..start + take])
    }

    /// Advances `n` payload bytes without copying or decoding them, while still
    /// reading them sequentially and feeding every byte into SHA-256.
    pub fn skip(&mut self, mut n: u64) -> Result<(), IoError> {
        let rem = self.data_len - self.data_pos;
        if n > rem {
            return Err(IoError::new(format!(
                "skip of {n} bytes past end of payload ({rem} remaining)"
            )));
        }
        while n > 0 {
            let take = usize::try_from(n).unwrap_or(usize::MAX);
            let chunk = self.next_chunk(take)?;
            if chunk.is_empty() {
                return Err(IoError::new("unexpected EOF while skipping payload"));
            }
            n -= chunk.len() as u64;
        }
        Ok(())
    }

    /// Reads exactly `dst.len()` sequential payload bytes into `dst`.
    pub fn read_exact_bytes(&mut self, mut dst: &mut [u8]) -> Result<(), IoError> {
        while !dst.is_empty() {
            let chunk = self.next_chunk(dst.len())?;
            if chunk.is_empty() {
                return Err(IoError::new("unexpected EOF while reading tensor bytes"));
            }
            let n = chunk.len();
            dst[..n].copy_from_slice(chunk);
            dst = &mut dst[n..];
        }
        Ok(())
    }

    /// Drains any unread trailing payload bytes into SHA-256, verifies that
    /// `bytes_hashed == file_len`, re-checks [`FileStamp`], and returns the
    /// finalized digest and I/O counters.
    pub fn finish(mut self) -> Result<StreamDigest, IoError> {
        let remaining = self.data_len - self.data_pos;
        if remaining > 0 {
            self.skip(remaining)?;
        }
        if self.bytes_hashed != self.file_len {
            return Err(IoError::new(format!(
                "hashed {} bytes, expected file length {}",
                self.bytes_hashed, self.file_len
            )));
        }
        self.stamp.recheck(&self.file)?;
        let stats = self.stats();
        let sha256_hex = to_hex(&self.hasher.finalize());
        Ok(StreamDigest {
            sha256_hex,
            bytes_hashed: self.bytes_hashed,
            stats,
        })
    }
}

/// The element count of `shape`, or `None` if it does not fit in `u64`.
///
/// A zero dimension makes the count zero whatever the other dimensions are, so
/// the verdict must not depend on the order of the dims. A plain left-to-right
/// `checked_mul` fold collapses `[0, 2^32, 2^32]` to 0 before it reaches the
/// overflow and so accepts it, while refusing `[2^32, 2^32, 0]` — the same
/// empty tensor, written the other way round. Both are valid empty tensors and
/// both are now accepted.
fn checked_numel(shape: &[u64]) -> Option<u64> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
}

/// Largest index accepted: a 9B checkpoint's is about 100 KB.
const MAX_INDEX_BYTES: u64 = 16 << 20;

fn parse_index(text: &str) -> Result<BTreeMap<String, Vec<String>>, IoError> {
    let val = crate::json::parse_json(text)?;
    let obj = match val {
        JsonValue::Object(o) => o,
        _ => return Err(IoError::new("index is not a JSON object")),
    };
    let mut weight_map = None;
    for (k, v) in obj {
        match (k.as_str(), v) {
            ("metadata", JsonValue::Object(_)) => {}
            ("weight_map", JsonValue::Object(entries)) => weight_map = Some(entries),
            (k, _) => return Err(IoError::new(format!("unexpected or mistyped field {k:?}"))),
        }
    }
    let entries = weight_map.ok_or_else(|| IoError::new("no weight_map"))?;
    if entries.is_empty() {
        return Err(IoError::new("weight_map is empty"));
    }
    let mut by_file: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, file_val) in entries {
        let file = match file_val {
            JsonValue::String(s) => s,
            _ => {
                return Err(IoError::new(format!(
                    "weight_map entry {name:?} is not a file name"
                )))
            }
        };
        by_file.entry(file).or_default().push(name);
    }
    for names in by_file.values_mut() {
        names.sort_unstable();
    }
    Ok(by_file)
}

/// Tensor bytes a header declares, summed over its entries.
fn declared_bytes_of(tensors: &BTreeMap<String, TensorInfo>) -> u64 {
    tensors
        .values()
        .map(|t| t.end.saturating_sub(t.begin))
        .sum()
}

/// Tensor bytes one shard's header declares.
fn declared_bytes(st: &SafeTensors<'static>) -> u64 {
    declared_bytes_of(&st.tensors)
}

/// The payload budget, stated once for both ways into a checkpoint.
///
/// `open_single` used to take the limit as `_limit` and drop it while
/// `open_index` enforced it inline, so one public call —
/// `open_with_limit(path, Some(n))` — either checked the budget or did not
/// depending on whether the path happened to be sharded, and said nothing
/// either way. A bound that silently does not apply is worse than no bound,
/// because the caller believes it has one. Both paths now go through here.
///
/// `None` is unbounded, and that is deliberate rather than an oversight:
/// `SafeTensors::open` validates a header without loading the file and reads
/// tensor bytes positioned from disk, so opening a checkpoint larger than
/// memory is a legitimate thing to do, and the read path bounds its own
/// allocations fallibly with `try_reserve_exact`. `limit` is for a caller that
/// wants an oversized checkpoint refused up front instead.
fn check_payload_budget(what: &str, declared: u64, limit: Option<u64>) -> Result<(), IoError> {
    if let Some(lim) = limit {
        if declared > lim {
            return Err(IoError::new(format!(
                "{what}: payload budget exceeded: the file declares {declared} tensor bytes, above the caller's limit of {lim}"
            )));
        }
    }
    Ok(())
}

fn shard_path(dir: &Path, file: &str, tensor: &str) -> Result<std::path::PathBuf, IoError> {
    let bare = !file.is_empty() && !file.contains(['/', '\\', '\0']) && file != "." && file != "..";
    if !bare {
        return Err(IoError::new(format!(
            "shard {file:?} (for {tensor:?}) is not a bare file name in the checkpoint directory"
        )));
    }
    Ok(dir.join(file))
}

/// Write tensors in `items` order. The header is padded with spaces so its
/// length is a multiple of 8. The reader accepts that padding. The target is
/// replaced by rename, so a failed write leaves the previous file intact.
/// The bytes stream from `items` to the file through [`SafeTensorsWriter`];
/// no second copy of the file is built in memory.
pub fn write_safetensors(
    path: &Path,
    items: &[TensorOut<'_>],
    metadata: &[(&str, &str)],
) -> Result<(), IoError> {
    let layout = layout_items(items, metadata)?;
    replace_with(path, |file| {
        let mut w = SafeTensorsWriter::with_layout(BufWriter::new(file), layout)?;
        for item in items {
            w.write(item.name, item.data)?;
        }
        w.finish().map(drop)
    })
}

/// The whole file in memory, byte for byte what [`write_safetensors`] and
/// [`SafeTensorsWriter`] produce for the same tensors and metadata.
pub fn encode_safetensors(
    items: &[TensorOut<'_>],
    metadata: &[(&str, &str)],
) -> Result<Vec<u8>, IoError> {
    let layout = layout_items(items, metadata)?;
    let total = usize::try_from(layout.file_len)
        .map_err(|_| IoError::new("encoded file length overflows"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| IoError::new("refused allocation for safetensors encode"))?;
    let mut w = SafeTensorsWriter::with_layout(out, layout)?;
    for item in items {
        w.write(item.name, item.data)?;
    }
    w.finish()
}

/// Length of the file [`SafeTensorsWriter::new`] would write for `tensors`
/// and `metadata`, with the same refusals, before anything is written. It is
/// [`SafeTensorsWriter::file_len`] without the writer.
pub fn safetensors_file_len(
    tensors: &[TensorSpec<'_>],
    metadata: &[(&str, &str)],
) -> Result<u64, IoError> {
    layout(tensors, metadata).map(|l| l.file_len)
}

/// `layout` for `items`, plus the check that each item's data is exactly its
/// declared size. Runs before anything is written.
fn layout_items(items: &[TensorOut<'_>], metadata: &[(&str, &str)]) -> Result<Layout, IoError> {
    let specs: Vec<TensorSpec<'_>> = items.iter().map(TensorOut::spec).collect();
    let layout = layout(&specs, metadata)?;
    for (item, (_, nbytes)) in items.iter().zip(&layout.tensors) {
        let data_len = u64::try_from(item.data.len())
            .map_err(|_| IoError::new(format!("{:?}: data length exceeds u64", item.name)))?;
        if *nbytes != data_len {
            return Err(IoError::new(format!(
                "{:?}: data is {data_len} bytes, shape times {:?} is {nbytes}",
                item.name, item.dtype
            )));
        }
    }
    Ok(layout)
}

/// Header and data layout of one file. Every writer path builds it here, so
/// there is one header encoder.
struct Layout {
    /// The JSON header, space-padded to a multiple of 8, without the 8-byte
    /// length prefix.
    header: Vec<u8>,
    /// Name and byte length of each tensor, in declared order, which is also
    /// data order.
    tensors: Vec<(String, u64)>,
    /// Prefix, header and data.
    file_len: u64,
}

/// Lay out `specs` in order. Names must be non-empty, unique and not
/// `__metadata__`; metadata keys must be unique; sizes and offsets use checked
/// arithmetic. The finished header is then run through the reader's own
/// [`parse_header`], so a header the reader would refuse (for example one
/// past the JSON parser's node or byte budget) is refused here, before any
/// byte is written.
fn layout(specs: &[TensorSpec<'_>], metadata: &[(&str, &str)]) -> Result<Layout, IoError> {
    let mut seen = std::collections::BTreeSet::new();
    let mut cursor = 0u64;
    let mut placed: Vec<(&TensorSpec<'_>, u64, u64)> = Vec::with_capacity(specs.len());
    for spec in specs {
        if spec.name.is_empty() {
            return Err(IoError::new("tensor name is empty"));
        }
        if spec.name == "__metadata__" {
            return Err(IoError::new("tensor name __metadata__ is reserved"));
        }
        if !seen.insert(spec.name) {
            return Err(IoError::new(format!("duplicate key {:?}", spec.name)));
        }
        let nbytes = byte_len(spec.name, spec.shape, spec.dtype)?;
        let end = cursor
            .checked_add(nbytes)
            .ok_or_else(|| IoError::new(format!("{:?}: data offsets overflow", spec.name)))?;
        placed.push((spec, cursor, end));
        cursor = end;
    }
    let mut seen_meta = std::collections::BTreeSet::new();
    for (k, _) in metadata {
        if !seen_meta.insert(*k) {
            return Err(IoError::new(format!("duplicate metadata key {k:?}")));
        }
    }

    let mut header = String::new();
    header.push('{');
    let mut first = true;
    if !metadata.is_empty() {
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            push_json_str(&mut header, k);
            header.push(':');
            push_json_str(&mut header, v);
        }
        header.push('}');
        first = false;
    }
    for (spec, begin, end) in &placed {
        if !first {
            header.push(',');
        }
        first = false;
        push_json_str(&mut header, spec.name);
        header.push_str(":{\"dtype\":");
        push_json_str(&mut header, spec.dtype.tag());
        header.push_str(",\"shape\":[");
        for (i, d) in spec.shape.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&d.to_string());
        }
        header.push_str("],\"data_offsets\":[");
        header.push_str(&begin.to_string());
        header.push(',');
        header.push_str(&end.to_string());
        header.push_str("]}");
    }
    header.push('}');
    let mut header_bytes = header.into_bytes();
    let pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.extend(std::iter::repeat_n(b' ', pad));
    let n =
        u64::try_from(header_bytes.len()).map_err(|_| IoError::new("header length exceeds u64"))?;
    if n == 0 || n > MAX_HEADER_BYTES {
        return Err(IoError::new(format!(
            "header length {n} outside 1..={MAX_HEADER_BYTES}"
        )));
    }
    parse_header(&header_bytes, cursor).map_err(|e| {
        IoError::wrap(
            format!("the reader would refuse this header: {}", e.detail()),
            e,
        )
    })?;
    let file_len = (8 + n)
        .checked_add(cursor)
        .ok_or_else(|| IoError::new("encoded file length overflows"))?;
    Ok(Layout {
        header: header_bytes,
        tensors: placed
            .iter()
            .map(|(spec, begin, end)| (spec.name.to_string(), end - begin))
            .collect(),
        file_len,
    })
}

/// Streams a safetensors file one tensor at a time, so the whole model never
/// has to be on the host at once.
///
/// [`Self::new`] takes every tensor's name, dtype and shape, plus the
/// metadata, and writes the header straight away: the offsets are fixed
/// before any data. [`Self::write`] then appends bytes to the named tensor, in
/// declared order, in as many pieces as the caller likes. A zero-byte tensor
/// needs no write. [`Self::finish`] checks that every declared byte arrived,
/// then flushes. The writer holds the header and one name and length per
/// tensor; tensor bytes go straight to `W`, and any buffering is `W`'s.
///
/// Refused, each with an [`IoError`]: anything the header layout refuses
/// (empty, reserved or duplicate names, duplicate metadata keys, size
/// overflow, a header the reader would refuse); a write to an undeclared
/// tensor, to an earlier one, or that skips a tensor still owed bytes; a
/// piece that runs past its tensor's end or past the end of the data; and
/// `finish` while bytes are still owed. Any error poisons the writer: later
/// calls refuse, and whatever reached `W` is a partial file for the caller to
/// discard.
#[must_use = "an unfinished writer leaves a short file"]
pub struct SafeTensorsWriter<W: Write> {
    out: W,
    tensors: Vec<(String, u64)>,
    /// Tensor being filled.
    at: usize,
    /// Bytes already written into `tensors[at]`.
    filled: u64,
    /// Data bytes still owed across all tensors.
    left: u64,
    data_len: u64,
    file_len: u64,
    poisoned: bool,
}

impl<W: Write> SafeTensorsWriter<W> {
    /// Validate the layout and write the header to `out`.
    pub fn new(
        out: W,
        tensors: &[TensorSpec<'_>],
        metadata: &[(&str, &str)],
    ) -> Result<Self, IoError> {
        Self::with_layout(out, layout(tensors, metadata)?)
    }

    fn with_layout(mut out: W, layout: Layout) -> Result<Self, IoError> {
        let n = u64::try_from(layout.header.len())
            .map_err(|_| IoError::new("header length exceeds u64"))?;
        out.write_all(&n.to_le_bytes())
            .and_then(|()| out.write_all(&layout.header))
            .map_err(|e| IoError::io(format!("safetensors header write: {e}"), e))?;
        let data_len = layout.file_len - 8 - n;
        Ok(Self {
            out,
            tensors: layout.tensors,
            at: 0,
            filled: 0,
            left: data_len,
            data_len,
            file_len: layout.file_len,
            poisoned: false,
        })
    }

    /// Length of the finished file: prefix, header and data.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Data bytes not yet written.
    pub fn remaining(&self) -> u64 {
        self.left
    }

    /// Append `bytes` to tensor `name`. The tensor must be the one being
    /// filled, or a later one once every tensor before it is complete.
    pub fn write(&mut self, name: &str, bytes: &[u8]) -> Result<(), IoError> {
        if self.poisoned {
            return Err(IoError::new(format!(
                "{name:?}: the writer refused an earlier call and is poisoned"
            )));
        }
        let r = self.write_unpoisoned(name, bytes);
        if r.is_err() {
            self.poisoned = true;
        }
        r
    }

    fn write_unpoisoned(&mut self, name: &str, bytes: &[u8]) -> Result<(), IoError> {
        let (at, filled) = self.target(name)?;
        let len = self.tensors[at].1;
        let n = u64::try_from(bytes.len())
            .map_err(|_| IoError::new(format!("{name:?}: piece length exceeds u64")))?;
        let room = len - filled;
        if n > room {
            if self.left == 0 {
                return Err(IoError::new(format!(
                    "{name:?}: {n} bytes past the end of the data; every declared byte is written"
                )));
            }
            return Err(IoError::new(format!(
                "{name:?}: {n} bytes runs past the tensor's end; {room} of {len} remain"
            )));
        }
        self.out
            .write_all(bytes)
            .map_err(|e| IoError::io(format!("{name:?}: write: {e}"), e))?;
        self.at = at;
        self.filled = filled + n;
        self.left -= n;
        Ok(())
    }

    /// Index of tensor `name` and the bytes it already holds, if a write to
    /// it now keeps declared order.
    fn target(&self, name: &str) -> Result<(usize, u64), IoError> {
        if self.tensors.get(self.at).is_some_and(|(n, _)| n == name) {
            return Ok((self.at, self.filled));
        }
        let Some(j) = self.tensors.iter().position(|(n, _)| n == name) else {
            return Err(IoError::new(format!("{name:?}: not a declared tensor")));
        };
        if j < self.at {
            return Err(IoError::new(format!(
                "{name:?}: already written; tensors go in declared order"
            )));
        }
        let (cur, cur_len) = &self.tensors[self.at];
        if self.filled != *cur_len {
            return Err(IoError::new(format!(
                "{name:?}: written while {cur:?} has {} of {cur_len} bytes",
                self.filled
            )));
        }
        if let Some((owed, len)) = self.tensors[self.at + 1..j].iter().find(|(_, l)| *l != 0) {
            return Err(IoError::new(format!(
                "{name:?}: out of order; {owed:?} ({len} bytes) comes first"
            )));
        }
        Ok((j, 0))
    }

    /// Check that every declared byte was written, flush, and return `W`.
    pub fn finish(mut self) -> Result<W, IoError> {
        if self.poisoned {
            return Err(IoError::new(
                "finish: the writer refused an earlier call and is poisoned",
            ));
        }
        if self.left != 0 {
            let short = self
                .tensors
                .iter()
                .enumerate()
                .skip(self.at)
                .find(|(i, (_, len))| {
                    let have = if *i == self.at { self.filled } else { 0 };
                    have < *len
                })
                .map_or("", |(_, (n, _))| n.as_str());
            return Err(IoError::new(format!(
                "finish with {} of {} data bytes unwritten; {short:?} is short",
                self.left, self.data_len
            )));
        }
        self.out
            .flush()
            .map_err(|e| IoError::io(format!("safetensors flush: {e}"), e))?;
        Ok(self.out)
    }
}

fn byte_len(name: &str, shape: &[u64], dtype: StDtype) -> Result<u64, IoError> {
    let numel = checked_numel(shape)
        .ok_or_else(|| IoError::new(format!("{name:?}: shape product overflows")))?;
    // Exact in u128 (a u64 numel times a width of at most 64 bits cannot
    // overflow it), so a byte count that fits u64 is never refused because
    // its bit count would not.
    let bits = u128::from(numel) * u128::from(dtype.bits());
    if !bits.is_multiple_of(8) {
        return Err(IoError::new(format!(
            "{name:?}: {numel} elements of {dtype:?} is not a whole number of bytes"
        )));
    }
    u64::try_from(bits / 8).map_err(|_| IoError::new(format!("{name:?}: byte size overflows")))
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn split_header(bytes: &[u8], file_len: u64) -> Result<(Vec<u8>, u64, u64), IoError> {
    let prefix = bytes
        .get(..8)
        .ok_or_else(|| IoError::new("truncated file: header length"))?;
    let mut len8 = [0u8; 8];
    len8.copy_from_slice(prefix);
    let n = u64::from_le_bytes(len8);
    check_header_len(n, file_len)?;
    let n_us = usize::try_from(n).map_err(|_| IoError::new("header length exceeds usize"))?;
    let header_end = 8usize
        .checked_add(n_us)
        .ok_or_else(|| IoError::new("header end overflows"))?;
    let header = bytes
        .get(8..header_end)
        .ok_or_else(|| IoError::new("truncated file: header runs past the end"))?
        .to_vec();
    let data_start = 8 + n;
    Ok((header, data_start, file_len - data_start))
}

fn check_header_len(n: u64, file_len: u64) -> Result<(), IoError> {
    if n == 0 || n > MAX_HEADER_BYTES {
        return Err(IoError::new(format!(
            "header length {n} outside 1..={MAX_HEADER_BYTES}"
        )));
    }
    let rest = file_len.saturating_sub(8);
    if n > rest {
        return Err(IoError::new(format!(
            "header length {n} runs past the end of a {file_len}-byte file"
        )));
    }
    Ok(())
}

type Header = (BTreeMap<String, TensorInfo>, BTreeMap<String, String>);

/// The header's own grammar profile, not the shared reader's defaults.
///
/// The header's strictness is mostly the schema walk below: the root is an
/// object, `__metadata__` holds only strings, and a tensor entry holds exactly
/// a string `dtype`, a `shape` of unsigned integers and two unsigned
/// `data_offsets`. Every value in a header sits at one of those positions, so
/// a float, boolean, `null` or negative number anywhere is refused there.
///
/// Of the two limits worth stating, one is the header's own and the other is
/// deliberately left at the shared default:
///
/// * **Depth 3, not 64.** The format nests exactly three containers: the root
///   object, a tensor entry, and that entry's `shape` or `data_offsets` array.
///   Nothing deeper is this format, so it is refused as nesting rather than
///   carried as far as the schema walk, where it would be reported as a
///   dimension that is not an integer.
///
/// The tree byte budget stays at the shared default of 8 bytes per input byte
/// plus 64 KiB, deliberately. A header that is almost all shape dimensions is
/// the worst case for amplification — `0,` is two input bytes and becomes a
/// number node, so the tree runs to about sixteen times the text — and such a
/// header is refused rather than built. tessl's reader had no such bound and
/// accepted it; this reader is the stricter of the two and stays that way,
/// because it is the one both repositories now go through. No real checkpoint
/// is near the bound: a header's bytes are mostly tensor names and dtype tags,
/// and the 2B's whole header is about 90 KB.
const HEADER_JSON: JsonLimits = JsonLimits {
    max_input_bytes: MAX_HEADER_BYTES as usize,
    max_depth: 3,
    ..JsonLimits::DEFAULT
};

fn parse_header(bytes: &[u8], data_len: u64) -> Result<Header, IoError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| IoError::new(format!("header is not UTF-8: {e}")))?;
    let root = parse_json_with(text, &HEADER_JSON)?;
    let JsonValue::Object(entries) = root else {
        return Err(IoError::new("header is not a JSON object"));
    };
    let mut tensors = BTreeMap::new();
    let mut metadata = BTreeMap::new();
    for (name, v) in entries {
        if name == "__metadata__" {
            let JsonValue::Object(m) = v else {
                return Err(IoError::new("__metadata__ is not an object"));
            };
            for (k, v) in m {
                let JsonValue::String(s) = v else {
                    return Err(IoError::new(format!(
                        "__metadata__ value for {k:?} is not a string"
                    )));
                };
                metadata.insert(k, s);
            }
            continue;
        }
        if name.is_empty() {
            return Err(IoError::new("tensor name is empty"));
        }
        let info = tensor_info(&name, v)?;
        tensors.insert(name, info);
    }
    check_tiling(&tensors, data_len)?;
    Ok((tensors, metadata))
}

fn tensor_info(name: &str, v: JsonValue) -> Result<TensorInfo, IoError> {
    let JsonValue::Object(fields) = v else {
        return Err(IoError::new(format!("{name}: entry is not an object")));
    };
    let (mut dtype, mut shape, mut offsets) = (None, None, None);
    for (k, v) in fields {
        match (k.as_str(), v) {
            ("dtype", JsonValue::String(s)) => {
                dtype = Some(StDtype::parse(&s).map_err(|e| IoError::new(format!("{name}: {e}")))?);
            }
            ("shape", JsonValue::Array(a)) => {
                let mut dims = Vec::with_capacity(a.len());
                for d in a {
                    match d {
                        JsonValue::Number(JsonNumber::U64(n)) => dims.push(n),
                        _ => {
                            return Err(IoError::new(format!("{name}: shape holds a non-integer")))
                        }
                    }
                }
                shape = Some(dims);
            }
            ("data_offsets", JsonValue::Array(a)) => match a.as_slice() {
                [JsonValue::Number(JsonNumber::U64(b)), JsonValue::Number(JsonNumber::U64(e))] => {
                    offsets = Some((*b, *e))
                }
                _ => {
                    return Err(IoError::new(format!(
                        "{name}: data_offsets is not [begin, end]"
                    )))
                }
            },
            (k, _) => {
                return Err(IoError::new(format!(
                    "{name}: unexpected or mistyped field {k:?}"
                )))
            }
        }
    }
    let (Some(dtype), Some(shape), Some((begin, end))) = (dtype, shape, offsets) else {
        return Err(IoError::new(format!(
            "{name}: needs dtype, shape and data_offsets"
        )));
    };
    Ok(TensorInfo {
        dtype,
        shape,
        begin,
        end,
    })
}

fn check_tiling(tensors: &BTreeMap<String, TensorInfo>, data_len: u64) -> Result<(), IoError> {
    let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(tensors.len());
    for (name, t) in tensors {
        if t.begin > t.end || t.end > data_len {
            return Err(IoError::new(format!(
                "{name}: data_offsets [{}, {}] outside the {data_len}-byte data buffer",
                t.begin, t.end
            )));
        }
        let want = byte_len(name, &t.shape, t.dtype)?;
        let got = t.end - t.begin;
        if got != want {
            return Err(IoError::new(format!(
                "{name}: {got} bytes in data_offsets, but shape {:?} x {:?} is {want}",
                t.shape, t.dtype
            )));
        }
        ranges.push((t.begin, t.end, name));
    }
    ranges.sort_unstable();
    let mut at = 0u64;
    for (b, e, name) in ranges {
        if b != at {
            return Err(IoError::new(format!(
                "{name}: starts at byte {b}, expected {at} (gap or overlap; tensors must tile the data buffer)"
            )));
        }
        at = e;
    }
    if at != data_len {
        return Err(IoError::new(format!(
            "the tensors cover {at} of {data_len} data bytes; the rest is an unindexed gap"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{tmp, tmp_dir, Mix};

    fn frame(header: &[u8], data: &[u8]) -> Vec<u8> {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header);
        v.extend_from_slice(data);
        v
    }

    #[test]
    fn truncated_file_is_an_error() {
        let err = SafeTensors::parse(&[1, 2, 3]).unwrap_err();
        assert!(
            err.detail().contains("truncated") || err.detail().contains("header length"),
            "{err}"
        );
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut past = frame(header, &1.0f32.to_le_bytes());
        let claimed = (header.len() as u64) + 50;
        past[..8].copy_from_slice(&claimed.to_le_bytes());
        assert!(SafeTensors::parse(&past)
            .unwrap_err()
            .detail()
            .contains("past the end"));
    }

    #[test]
    fn duplicate_key_is_an_error() {
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let err = SafeTensors::parse(&frame(header, &1.0f32.to_le_bytes())).unwrap_err();
        assert!(err.detail().contains("duplicate key"), "{err}");
    }

    #[test]
    fn overlapping_range_is_an_error() {
        let header = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#;
        let err = SafeTensors::parse(&frame(header, &[0u8; 6])).unwrap_err();
        assert!(
            err.detail().contains("overlap") || err.detail().contains("gap"),
            "{err}"
        );
    }

    #[test]
    fn huge_header_length_is_an_error() {
        for n in [MAX_HEADER_BYTES + 1, u64::MAX] {
            let err = SafeTensors::parse(&n.to_le_bytes()).unwrap_err();
            assert!(err.detail().contains("outside 1..="), "{n}: {err}");
        }
        assert_eq!(MAX_HEADER_BYTES, 100_000_000);
    }

    #[test]
    fn shape_product_overflow_is_an_error() {
        let header =
            br#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#;
        let err = SafeTensors::parse(&frame(header, &[])).unwrap_err();
        assert!(err.detail().contains("overflow"), "{err}");
    }

    #[test]
    fn round_trip_small_f32_and_read_into_one_range() {
        let values = [1.5f32, -2.25, 3.0];
        let mut data = Vec::new();
        for v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let path = tmp("rt");
        write_safetensors(
            &path.0,
            &[TensorOut {
                name: "w",
                dtype: StDtype::F32,
                shape: &[3],
                data: &data,
            }],
            &[("format", "ojas")],
        )
        .unwrap();
        let st = SafeTensors::open(&path.0).unwrap();
        assert_eq!(st.read_f32("w").unwrap(), (vec![3], values.to_vec()));
        assert_eq!(st.metadata()["format"], "ojas");
        let mut one = [0u8; 4];
        st.read_into("w", 4, &mut one).unwrap();
        assert_eq!(f32::from_le_bytes(one), -2.25);
        let file_len = std::fs::metadata(&path.0).unwrap().len();
        assert!(file_len > 12);
        assert!(file_len < 10_000);
    }

    #[test]
    fn round_trip_i64_and_u16() {
        let mut i64_data = Vec::new();
        for v in [0i64, -7, i64::MAX] {
            i64_data.extend_from_slice(&v.to_le_bytes());
        }
        let u16_data = 42u16.to_le_bytes();
        let bytes = encode_safetensors(
            &[
                TensorOut {
                    name: "ids",
                    dtype: StDtype::I64,
                    shape: &[3],
                    data: &i64_data,
                },
                TensorOut {
                    name: "tok",
                    dtype: StDtype::U16,
                    shape: &[1],
                    data: &u16_data,
                },
            ],
            &[],
        )
        .unwrap();
        let st = SafeTensors::parse(&bytes).unwrap();
        assert_eq!(st.read_i64("ids").unwrap().1, vec![0, -7, i64::MAX]);
        assert_eq!(st.read_u16("tok").unwrap().1, vec![42]);
    }

    #[test]
    fn ten_malformed_byte_strings_return_err() {
        let one = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let f32_one = 1.0f32.to_le_bytes();
        let dup = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let overlap = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#;
        let overflow =
            br#"{"a":{"dtype":"U16","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#;
        let mut utf8_header = br#"{"#.to_vec();
        utf8_header.push(0xff);
        utf8_header.extend_from_slice(br#"":1}"#);
        let mut past = frame(one, &f32_one);
        past[..8].copy_from_slice(&((one.len() as u64) + 8).to_le_bytes());
        let cases: [Vec<u8>; 10] = [
            vec![],
            vec![1, 2, 3],
            0u64.to_le_bytes().to_vec(),
            u64::MAX.to_le_bytes().to_vec(),
            frame(&utf8_header, &[]),
            frame(dup, &f32_one),
            frame(overlap, &[0u8; 6]),
            frame(one, &[0u8; 8]),
            frame(overflow, &[]),
            past,
        ];
        assert_eq!(cases.len(), 10);
        for (i, bytes) in cases.iter().enumerate() {
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                SafeTensors::parse(bytes)
            }));
            let parsed = caught.unwrap_or_else(|_| panic!("case {i} panicked"));
            assert!(parsed.is_err(), "case {i} returned Ok");
        }
    }

    fn write_w(path: &Path, values: &[f32]) {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = [values.len() as u64];
        write_safetensors(
            path,
            &[TensorOut {
                name: "w",
                dtype: StDtype::F32,
                shape: &shape,
                data: &data,
            }],
            &[],
        )
        .unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn rewrite_leaves_an_open_reader_on_the_old_file() {
        let path = tmp("swap");
        write_w(&path.0, &[1.0, 2.0]);
        let old = SafeTensors::open(&path.0).unwrap();
        write_w(&path.0, &[3.0, 4.0]);
        assert_eq!(old.read_f32("w").unwrap().1, vec![1.0, 2.0]);
        let new = SafeTensors::open(&path.0).unwrap();
        assert_eq!(new.read_f32("w").unwrap().1, vec![3.0, 4.0]);
    }

    #[test]
    fn failed_write_leaves_the_target_and_no_temp_file() {
        let dir = tmp_dir("st-fail");
        let target = dir.0.join("model.safetensors");
        write_w(&target, &[1.0]);
        let blocked = dir.0.join("sub");
        std::fs::create_dir(&blocked).unwrap();
        std::fs::write(blocked.join("keep"), b"x").unwrap();
        let data = 1.0f32.to_le_bytes();
        let item = [TensorOut {
            name: "w",
            dtype: StDtype::F32,
            shape: &[1],
            data: &data,
        }];
        assert!(write_safetensors(&blocked, &item, &[]).is_err());
        let bad = [TensorOut {
            name: "w",
            dtype: StDtype::F32,
            shape: &[2],
            data: &data,
        }];
        assert!(write_safetensors(&target, &bad, &[]).is_err());
        let mut names: Vec<_> = std::fs::read_dir(&dir.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, ["model.safetensors", "sub"]);
        assert_eq!(
            SafeTensors::open(&target).unwrap().read_f32("w").unwrap().1,
            vec![1.0]
        );
    }

    #[test]
    fn empty_tensor_name_is_an_error_like_the_writer() {
        let header = br#"{"":{"dtype":"U16","shape":[1],"data_offsets":[0,2]}}"#;
        let err = SafeTensors::parse(&frame(header, &[0, 0])).unwrap_err();
        assert!(err.detail().contains("empty"), "{err}");
    }

    struct Owned {
        name: String,
        dtype: StDtype,
        shape: Vec<u64>,
        data: Vec<u8>,
    }

    type Meta = Vec<(String, String)>;

    const SOUP: [char; 10] = ['a', 'Z', '0', '.', '"', '\\', '\n', '\u{1}', 'é', '😀'];

    fn soup_string(rng: &mut Mix, min: usize) -> String {
        let len = min + rng.below(6);
        (0..len).map(|_| SOUP[rng.below(SOUP.len())]).collect()
    }

    fn random_tensors(rng: &mut Mix) -> (Vec<Owned>, Meta) {
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        for _ in 0..rng.below(5) {
            let name = soup_string(rng, 1);
            if !seen.insert(name.clone()) {
                continue;
            }
            let dtype = [
                StDtype::F32,
                StDtype::I64,
                StDtype::U16,
                StDtype::BF16,
                StDtype::F16,
            ][rng.below(5)];
            let shape: Vec<u64> = (0..rng.below(5))
                .map(|_| match rng.below(5) {
                    0 => 0,
                    _ => 1 + rng.below(4) as u64,
                })
                .collect();
            let n = shape.iter().product::<u64>() * dtype.size();
            let data = (0..n).map(|_| rng.next() as u8).collect();
            out.push(Owned {
                name,
                dtype,
                shape,
                data,
            });
        }
        let mut keys = std::collections::BTreeSet::new();
        let meta = (0..rng.below(3))
            .map(|_| (soup_string(rng, 0), soup_string(rng, 0)))
            .filter(|(k, _)| keys.insert(k.clone()))
            .collect();
        (out, meta)
    }

    /// `open_with_limit` holds a single-file checkpoint to the budget, not
    /// only a sharded one.
    ///
    /// `open_single` took the limit as `_limit` and dropped it, so the same
    /// public call enforced the budget on a sharded checkpoint and ignored it
    /// on a single file, with nothing to tell the caller which had happened.
    /// The sharded half had the check inline; this half had neither the check
    /// nor a test, which is how it survived. `CheckpointView` has no caller
    /// inside ojas — `ojas-qwen35` goes through tessl's reader — so nothing
    /// exercised it either.
    #[test]
    fn a_single_file_checkpoint_is_held_to_the_payload_budget() {
        let path = tmp("budget_single");
        let t = [Owned {
            name: "w".into(),
            dtype: StDtype::F32,
            shape: vec![2, 3],
            data: vec![0u8; 24],
        }];
        write_safetensors(&path.0, &items(&t), &[]).unwrap();

        // Six f32s: 24 declared bytes. One byte under the declaration refuses.
        let err = CheckpointView::open_with_limit(&path.0, Some(23)).unwrap_err();
        assert!(
            err.detail().contains("payload budget exceeded"),
            "expected a budget refusal, got: {}",
            err.detail()
        );
        // Exactly the budget is allowed: the predicate is `declared > limit`.
        CheckpointView::open_with_limit(&path.0, Some(24)).unwrap();
        // And no limit opens it, which is what a reader that leaves the bytes
        // on disk should do.
        CheckpointView::open(&path.0).unwrap();
    }

    /// `SafeTensors` itself takes a payload budget, so a caller that opens one
    /// file does not have to go through `CheckpointView` to get the bound.
    ///
    /// Before this, `SafeTensors::open_with_limit` did not exist: the only
    /// bounded way in was `CheckpointView`, and a direct `SafeTensors::open`
    /// was unbounded whatever the caller wanted.
    #[test]
    fn safetensors_open_is_held_to_the_payload_budget() {
        let path = tmp("budget_st");
        let t = [Owned {
            name: "w".into(),
            dtype: StDtype::F32,
            shape: vec![2, 3],
            data: vec![0u8; 24],
        }];
        write_safetensors(&path.0, &items(&t), &[]).unwrap();

        let err = SafeTensors::open_with_limit(&path.0, Some(23)).unwrap_err();
        assert!(
            err.detail().contains("payload budget exceeded"),
            "expected a budget refusal, got: {}",
            err.detail()
        );
        // Exactly the budget is allowed, and no budget is unbounded.
        SafeTensors::open_with_limit(&path.0, Some(24)).unwrap();
        SafeTensors::open(&path.0).unwrap();

        // The same bound on the in-memory route.
        let bytes = std::fs::read(&path.0).unwrap();
        assert!(SafeTensors::parse_with_limit(&bytes, Some(23))
            .unwrap_err()
            .detail()
            .contains("payload budget exceeded"));
        SafeTensors::parse_with_limit(&bytes, Some(24)).unwrap();
    }

    /// A read is held to the budget as well as the open, because a read can
    /// allocate more than the header declares.
    ///
    /// Widening BF16 to f32 asks for twice the stored bytes. `open`'s check
    /// sees only the declared 16, so a budget of 16 used to admit a 32-byte
    /// allocation: the bound the caller asked for did not hold where it
    /// mattered. Nothing but the read itself can catch this.
    #[test]
    fn a_read_is_held_to_the_payload_budget_the_open_passed() {
        let path = tmp("budget_read");
        let t = [Owned {
            name: "w".into(),
            dtype: StDtype::BF16,
            shape: vec![8],
            data: vec![0u8; 16],
        }];
        write_safetensors(&path.0, &items(&t), &[]).unwrap();

        // 16 declared bytes, so the open passes at exactly 16.
        let st = SafeTensors::open_with_limit(&path.0, Some(16)).unwrap();
        // Reading the stored bits is 16 bytes and still fits.
        assert_eq!(st.read_bf16_bits("w").unwrap().1.len(), 8);
        // Widening to f32 wants 8 * 4 = 32, above the budget: refused.
        let err = st.read_f32_widened("w").unwrap_err();
        assert!(
            err.detail().contains("payload budget exceeded"),
            "expected a read-allocation refusal, got: {}",
            err.detail()
        );
        // With room for the widened result it reads.
        let st = SafeTensors::open_with_limit(&path.0, Some(32)).unwrap();
        assert_eq!(st.read_f32_widened("w").unwrap().1.len(), 8);
    }

    /// Every shard carries the budget, so reads made through a sharded view
    /// are bounded too, not only the open.
    ///
    /// `open_index` summed the shards and checked the total, but opened each
    /// shard with `SafeTensors::open`, which had no budget. The view was
    /// bounded; the reads through it were not.
    #[test]
    fn a_shard_read_is_held_to_the_budget_the_view_was_given() {
        let dir = tmp_dir("budget_shard");
        let t = [Owned {
            name: "w".into(),
            dtype: StDtype::BF16,
            shape: vec![8],
            data: vec![0u8; 16],
        }];
        let shard = dir.0.join("model-00001-of-00001.safetensors");
        write_safetensors(&shard, &items(&t), &[]).unwrap();
        let index = dir.0.join(INDEX_FILE_NAME);
        std::fs::write(
            &index,
            br#"{"weight_map":{"w":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();

        let view = CheckpointView::open_with_limit(&index, Some(16)).unwrap();
        // The stored bits fit; the widened read does not.
        assert_eq!(
            view.shard("w")
                .unwrap()
                .read_bf16_bits("w")
                .unwrap()
                .1
                .len(),
            8
        );
        let err = TensorSource::read_f32(&view, "w").unwrap_err();
        assert!(
            err.detail().contains("payload budget exceeded"),
            "expected a read-allocation refusal through the shard, got: {}",
            err.detail()
        );
    }

    /// A file rewritten under an open reader fails the read instead of
    /// serving the old header's offsets over new bytes.
    ///
    /// The header is validated once, at open; the offsets in it only describe
    /// the bytes that were there then. Reading a rewritten file through them
    /// returns whatever now sits at those positions, which is a model that
    /// loads and answers wrongly. The identity re-check turns that into a
    /// refusal. A truncation is the cheapest case to pin: it used to come back
    /// as short data, or as the right length of the wrong bytes.
    #[test]
    fn a_read_refuses_a_file_that_changed_since_it_was_opened() {
        let path = tmp("stamp_trunc");
        let t = [Owned {
            name: "w".into(),
            dtype: StDtype::F32,
            shape: vec![2],
            data: 1.0f32
                .to_le_bytes()
                .iter()
                .chain(2.0f32.to_le_bytes().iter())
                .copied()
                .collect(),
        }];
        write_safetensors(&path.0, &items(&t), &[]).unwrap();
        let st = SafeTensors::open(&path.0).unwrap();
        // It reads before anything changes.
        assert_eq!(st.read_f32("w").unwrap().1, vec![1.0, 2.0]);

        let len = std::fs::metadata(&path.0).unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path.0)
            .unwrap()
            .set_len(len - 2)
            .unwrap();
        let err = st.read_f32("w").unwrap_err();
        assert!(
            err.detail().contains("file changed since it was opened"),
            "expected the identity re-check to refuse, got: {}",
            err.detail()
        );
    }

    /// A different file at the same path does not reach an open reader: reads
    /// go to the handle whose header was validated, so they keep serving that
    /// file's own consistent bytes.
    ///
    /// This is the deliberate limit of the stamp above, and the reason it is
    /// built on `fstat` of the handle rather than on the path.
    #[test]
    fn a_read_comes_from_the_opened_file_even_if_the_path_is_replaced() {
        let dir = tmp_dir("stamp_swap");
        let first = dir.0.join("a.safetensors");
        let t = [Owned {
            name: "w".into(),
            dtype: StDtype::F32,
            shape: vec![1],
            data: 3.0f32.to_le_bytes().to_vec(),
        }];
        write_safetensors(&first, &items(&t), &[]).unwrap();
        let st = SafeTensors::open(&first).unwrap();

        // A new inode with other bytes is renamed over the path.
        let second = dir.0.join("b.safetensors");
        let other = [Owned {
            name: "w".into(),
            dtype: StDtype::F32,
            shape: vec![1],
            data: 9.0f32.to_le_bytes().to_vec(),
        }];
        write_safetensors(&second, &items(&other), &[]).unwrap();
        std::fs::rename(&second, &first).unwrap();

        assert_eq!(st.read_f32("w").unwrap().1, vec![3.0]);
    }

    /// A checkpoint built on the host reads back exactly as the same bytes on
    /// disk do, through a reader that owns its buffer.
    ///
    /// `parse` borrows the caller's slice, so it cannot outlive it; a loader
    /// that builds a checkpoint in memory and hands it over needs a reader
    /// that owns the bytes. This is the `from_bytes(Vec<u8>)` the tessl
    /// adapter needs, and it lives here rather than in the adapter so both
    /// sides get one validated route.
    #[test]
    fn from_bytes_owns_its_buffer_and_reads_what_open_reads() {
        let path = tmp("owned");
        let t = [
            Owned {
                name: "f".into(),
                dtype: StDtype::F32,
                shape: vec![2],
                data: 1.5f32
                    .to_le_bytes()
                    .iter()
                    .chain((-2.25f32).to_le_bytes().iter())
                    .copied()
                    .collect(),
            },
            Owned {
                name: "q".into(),
                dtype: StDtype::U32,
                shape: vec![2],
                data: 0x7654_3210u32
                    .to_le_bytes()
                    .iter()
                    .chain(0xfedc_ba98u32.to_le_bytes().iter())
                    .copied()
                    .collect(),
            },
        ];
        write_safetensors(&path.0, &items(&t), &[("format", "pt")]).unwrap();
        let bytes = std::fs::read(&path.0).unwrap();

        let opened = SafeTensors::open(&path.0).unwrap();
        // The owned reader outlives the buffer it was built from: `bytes` is
        // moved in, and nothing borrows it afterwards.
        let held = SafeTensors::from_bytes(bytes).unwrap();
        assert_eq!(
            held.names().collect::<Vec<_>>(),
            opened.names().collect::<Vec<_>>()
        );
        assert_eq!(held.metadata()["format"], "pt");
        assert_eq!(held.read_f32("f").unwrap(), opened.read_f32("f").unwrap());
        assert_eq!(held.read_u32("q").unwrap(), opened.read_u32("q").unwrap());
        assert_eq!(
            held.read_bytes("f").unwrap(),
            opened.read_bytes("f").unwrap()
        );

        // The same validation and the same budget as the file route.
        let bad = std::fs::read(&path.0).unwrap()[..6].to_vec();
        assert!(SafeTensors::from_bytes(bad).is_err());
        let bytes = std::fs::read(&path.0).unwrap();
        assert!(SafeTensors::from_bytes_with_limit(bytes, Some(1))
            .unwrap_err()
            .detail()
            .contains("payload budget exceeded"));
    }

    /// `read_u8`, `read_i8` and `read_u32` read their own dtype and refuse
    /// every other, so no reader reinterprets another dtype's bytes.
    #[test]
    fn the_integer_readers_refuse_every_other_dtype() {
        let path = tmp("ints");
        let t = [
            Owned {
                name: "i8".into(),
                dtype: StDtype::I8,
                shape: vec![3],
                data: vec![0x80, 0xff, 0x7f], // -128, -1, 127
            },
            Owned {
                name: "u8".into(),
                dtype: StDtype::U8,
                shape: vec![2, 2],
                data: vec![0, 1, 0x7f, 0xff],
            },
            Owned {
                name: "u32".into(),
                dtype: StDtype::U32,
                shape: vec![2],
                data: 0u32
                    .to_le_bytes()
                    .iter()
                    .chain(u32::MAX.to_le_bytes().iter())
                    .copied()
                    .collect(),
            },
        ];
        write_safetensors(&path.0, &items(&t), &[]).unwrap();
        let st = SafeTensors::open(&path.0).unwrap();

        assert_eq!(st.read_i8("i8").unwrap(), (vec![3], vec![-128, -1, 127]));
        assert_eq!(
            st.read_u8("u8").unwrap(),
            (vec![2, 2], vec![0, 1, 0x7f, 0xff])
        );
        assert_eq!(st.read_u32("u32").unwrap(), (vec![2], vec![0, u32::MAX]));

        assert!(st
            .read_u8("i8")
            .unwrap_err()
            .detail()
            .contains("expected U8, found I8"));
        assert!(st
            .read_i8("u8")
            .unwrap_err()
            .detail()
            .contains("expected I8, found U8"));
        assert!(st
            .read_u32("u8")
            .unwrap_err()
            .detail()
            .contains("expected U32, found U8"));
        // And they are not floats.
        assert!(st.read_f32_widened("u32").is_err());
    }

    /// The index is bounded before it is allocated, and a FIFO at its path is
    /// refused instead of blocking the loader.
    ///
    /// `open_index` read the index with `std::fs::read_to_string`, which sizes
    /// its allocation from whatever the file turns out to be and blocks on a
    /// FIFO. A checkpoint directory is caller-supplied input, so neither can
    /// be left to the file's cooperation.
    #[test]
    fn an_index_is_bounded_before_it_is_read() {
        let dir = tmp_dir("index_cap");
        let index = dir.0.join(INDEX_FILE_NAME);
        // Sparse, so the cap is tested without writing 16 MiB.
        let f = std::fs::File::create(&index).unwrap();
        f.set_len(MAX_INDEX_BYTES + 1).unwrap();
        drop(f);
        let err = CheckpointView::open(&index).unwrap_err();
        assert!(
            err.detail().contains("above the") && err.detail().contains("index cap"),
            "expected the index cap to refuse, got: {}",
            err.detail()
        );
    }

    /// An index of exactly the cap is read and parsed (it fails later, on the
    /// missing shard, not on the cap); one byte more is the cap refusal.
    #[test]
    fn an_index_at_the_cap_is_read_and_one_past_is_refused() {
        let dir = tmp_dir("index_at_cap");
        let index = dir.0.join(INDEX_FILE_NAME);
        let body = r#"{"weight_map":{"w":"a.safetensors"}}"#;
        let pad = " ".repeat(MAX_INDEX_BYTES as usize - body.len());
        std::fs::write(&index, format!("{body}{pad}")).unwrap();
        let err = CheckpointView::open(&index).unwrap_err();
        assert!(!err.detail().contains("index cap"), "{}", err.detail());
        std::fs::write(&index, format!("{body}{pad} ")).unwrap();
        let err = CheckpointView::open(&index).unwrap_err();
        assert!(err.detail().contains("index cap"), "{}", err.detail());
    }

    /// A shard that is a FIFO is refused instead of hanging the loader.
    ///
    /// `open` called `File::open` and left the regular-file check to
    /// `from_file`, which only runs once the open has returned. Opening a FIFO
    /// for reading blocks until a writer appears, so a checkpoint naming one as
    /// a shard hung the reader indefinitely — the docstring claimed "a FIFO
    /// cannot block the read", which was true of `from_file`, where the caller
    /// has already opened the file, and false of `open`, where this crate does.
    /// A character device is refused for the same reason.
    /// A refused index says which file was wrong.
    ///
    /// The index's own parse errors came back bare — "no weight_map", "JSON:
    /// unexpected end at byte 0" — so a caller holding a snapshot directory of
    /// a config, an index and nine shards was told something was malformed but
    /// not what. The shard-name refusal had the same gap.
    #[test]
    fn a_refused_index_names_the_index_file() {
        let dir = tmp_dir("index_named");
        let index = dir.0.join(INDEX_FILE_NAME);
        for text in [
            &br#"{"metadata":{}}"#[..],             // no weight_map
            &b""[..],                               // empty
            &br#"{"weight_map":{}}"#[..],           // empty weight_map
            &br#"{"weight_map":{"a":"../x"}}"#[..], // not a bare file name
        ] {
            std::fs::write(&index, text).unwrap();
            let err = CheckpointView::open(&index).unwrap_err();
            assert!(
                err.detail().contains(INDEX_FILE_NAME),
                "{:?} does not name the index",
                err.detail()
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_fifo_or_device_is_refused_without_blocking() {
        let dir = tmp_dir("st_fifo");
        let fifo = dir.0.join("w.safetensors");
        let made = std::process::Command::new("mkfifo").arg(&fifo).status();
        if !made.is_ok_and(|s| s.success()) {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let p = fifo.clone();
        let worker = std::thread::spawn(move || {
            tx.send(SafeTensors::open(&p).map(|_| ())).unwrap();
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(5));
        if got.is_err() {
            // Release the blocked open so the thread can end.
            let _ = std::fs::OpenOptions::new().write(true).open(&fifo);
        }
        worker.join().unwrap();
        let err = got.expect("open of a FIFO blocked").unwrap_err();
        assert!(err.detail().contains("not a regular file"), "{err}");

        // A symlink to a character device: followed, then refused.
        let link = dir.0.join("dev.safetensors");
        std::os::unix::fs::symlink("/dev/null", &link).unwrap();
        let err = SafeTensors::open(&link).unwrap_err();
        assert!(err.detail().contains("not a regular file"), "{err}");
        // And the refusal names the path the caller gave.
        assert!(err.detail().contains("dev.safetensors"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn a_fifo_index_is_refused_without_blocking() {
        let dir = tmp_dir("index_fifo");
        let index = dir.0.join(INDEX_FILE_NAME);
        let made = std::process::Command::new("mkfifo").arg(&index).status();
        if !made.is_ok_and(|s| s.success()) {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let p = index.clone();
        let worker = std::thread::spawn(move || {
            tx.send(CheckpointView::open(&p).map(|_| ())).unwrap();
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(5));
        if got.is_err() {
            // Release the blocked open so the thread can end.
            let _ = std::fs::OpenOptions::new().write(true).open(&index);
        }
        worker.join().unwrap();
        let err = got.expect("open of a FIFO index blocked").unwrap_err();
        assert!(err.detail().contains("not a regular file"), "{err}");
    }

    /// An empty tensor is accepted however its dimensions are ordered.
    ///
    /// `byte_len` folded the shape left with `checked_mul`, so `[0, 2^32,
    /// 2^32]` collapsed to 0 before it reached the overflow and opened, while
    /// `[2^32, 2^32, 0]` — the same empty tensor, written the other way round
    /// — was refused as an overflow. A verdict that depends on the order the
    /// dimensions happen to be written in is not a verdict about the file.
    #[test]
    fn the_shape_overflow_verdict_does_not_depend_on_dimension_order() {
        fn verdict(shape: [u64; 3]) -> Result<(), String> {
            let header = format!(
                r#"{{"t":{{"dtype":"U8","shape":[{},{},{}],"data_offsets":[0,0]}}}}"#,
                shape[0], shape[1], shape[2]
            );
            SafeTensors::parse(&frame(header.as_bytes(), &[]))
                .map(|_| ())
                .map_err(|e| e.detail().to_string())
        }

        let dims = [0u64, 1 << 32, 1 << 32];
        let perms = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let verdicts: Vec<_> = perms
            .iter()
            .map(|p| verdict([dims[p[0]], dims[p[1]], dims[p[2]]]))
            .collect();
        assert!(
            verdicts.iter().all(|v| *v == verdicts[0]),
            "the verdict changed with the order: {verdicts:?}"
        );
        // And the empty tensor is a valid empty tensor.
        assert!(verdicts[0].is_ok(), "{verdicts:?}");

        // Without the zero, the same dims overflow in every order.
        assert!(verdict([1 << 32, 1 << 32, 1])
            .unwrap_err()
            .contains("overflows"));
        assert!(verdict([1, 1 << 32, 1 << 32])
            .unwrap_err()
            .contains("overflows"));
    }

    fn items(t: &[Owned]) -> Vec<TensorOut<'_>> {
        t.iter()
            .map(|o| TensorOut {
                name: &o.name,
                dtype: o.dtype,
                shape: &o.shape,
                data: &o.data,
            })
            .collect()
    }

    fn meta_refs(meta: &Meta) -> Vec<(&str, &str)> {
        meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect()
    }

    fn assert_matches(st: &SafeTensors, t: &[Owned], meta: &Meta) {
        assert_eq!(st.names().count(), t.len());
        for o in t {
            let info = st.info(&o.name).unwrap();
            assert_eq!(
                (info.dtype, &info.shape),
                (o.dtype, &o.shape),
                "{:?}",
                o.name
            );
            assert_eq!(st.read_bytes(&o.name).unwrap(), o.data, "{:?}", o.name);
            let numel = o.shape.iter().product::<u64>() as usize;
            let typed = match o.dtype {
                StDtype::F32 => st.read_f32(&o.name).map(|(_, v)| v.len()),
                StDtype::I64 => st.read_i64(&o.name).map(|(_, v)| v.len()),
                StDtype::U16 => st.read_u16(&o.name).map(|(_, v)| v.len()),
                StDtype::BF16 | StDtype::F16 => {
                    assert!(st.read_f32(&o.name).is_err(), "{:?}", o.name);
                    st.read_f32_widened(&o.name).map(|(_, v)| v.len())
                }
                other => {
                    unreachable!("the generators draw only the five decoded dtypes, not {other:?}")
                }
            };
            assert_eq!(typed.unwrap(), numel);
            let wrong = match o.dtype {
                StDtype::U16 => st.read_f32(&o.name).map(|_| ()),
                _ => st.read_u16(&o.name).map(|_| ()),
            };
            assert!(wrong.is_err());
        }
        let want: BTreeMap<String, String> = meta.iter().cloned().collect();
        assert_eq!(st.metadata(), &want);
    }

    #[test]
    fn random_shapes_round_trip_through_bytes_and_files() {
        let mut rng = Mix::new(0x0517);
        for i in 0..600 {
            let (t, meta) = random_tensors(&mut rng);
            let bytes = encode_safetensors(&items(&t), &meta_refs(&meta)).unwrap();
            assert_eq!(header_len(&bytes) % 8, 0);
            assert_matches(&SafeTensors::parse(&bytes).unwrap(), &t, &meta);
            let specs: Vec<TensorSpec<'_>> = items(&t).iter().map(TensorOut::spec).collect();
            assert_eq!(
                safetensors_file_len(&specs, &meta_refs(&meta)).unwrap(),
                bytes.len() as u64,
                "the predicted length is the written one"
            );
            if i % 20 == 0 {
                let path = tmp("prop");
                write_safetensors(&path.0, &items(&t), &meta_refs(&meta)).unwrap();
                assert_eq!(std::fs::read(&path.0).unwrap(), bytes);
                assert_matches(&SafeTensors::open(&path.0).unwrap(), &t, &meta);
            }
        }
    }

    fn seed_files() -> Vec<Vec<u8>> {
        let mut rng = Mix::new(3);
        let mut tensors = |shape: &[u64], dtype: StDtype, name: &str| {
            let n = shape.iter().product::<u64>() * dtype.size();
            Owned {
                name: name.to_string(),
                dtype,
                shape: shape.to_vec(),
                data: (0..n).map(|_| rng.next() as u8).collect(),
            }
        };
        let rich = vec![
            tensors(&[2, 3], StDtype::F32, "w"),
            tensors(&[0, 5], StDtype::I64, "ids"),
            tensors(&[3], StDtype::U16, "tok"),
            tensors(&[], StDtype::F32, "s"),
        ];
        let meta = vec![
            ("format".to_string(), "pt".to_string()),
            ("k\"\\\n".to_string(), "v\u{1}é".to_string()),
        ];
        let zero = vec![tensors(&[0], StDtype::U16, "z")];
        let escaped =
            br#"{"\u00e9\ud83d\ude00" : {"dtype":"U16","shape":[1],"data_offsets":[0,2]}}"#;
        vec![
            encode_safetensors(&items(&rich), &meta_refs(&meta)).unwrap(),
            encode_safetensors(&[], &[]).unwrap(),
            encode_safetensors(&items(&zero), &[]).unwrap(),
            frame(escaped, &[7, 0]),
        ]
    }

    fn header_len(v: &[u8]) -> u64 {
        let mut len8 = [0u8; 8];
        len8.copy_from_slice(&v[..8]);
        u64::from_le_bytes(len8)
    }

    /// One random corruption of `base`, using `other` as splice material.
    fn mutate(rng: &mut Mix, base: &[u8], other: &[u8]) -> Vec<u8> {
        const BYTES: &[u8] = b"{}[]\":,\\u0123456789DdEe -.\x00\x7f\xc3\xff";
        const NUMBERS: [&str; 6] = [
            "18446744073709551615",
            "18446744073709551616",
            "99999999999999999999999",
            "0",
            "00",
            "4294967296",
        ];
        let mut v = base.to_vec();
        let op = if v.len() < 8 { 4 } else { rng.below(7) };
        let before = v.len();
        match op {
            0 => {
                for _ in 0..1 + rng.below(4) {
                    let i = rng.below(v.len());
                    v[i] ^= 1 << rng.below(8);
                }
            }
            1 => {
                let i = rng.below(v.len());
                v[i] = rng.next() as u8;
            }
            2 => v.truncate(rng.below(v.len() + 1)),
            3 => {
                let n = header_len(&v);
                let picks = [
                    0,
                    1,
                    n.wrapping_sub(1),
                    n.wrapping_add(1),
                    n.wrapping_add(8),
                    MAX_HEADER_BYTES,
                    MAX_HEADER_BYTES + 1,
                    1 << 32,
                    u64::MAX,
                    rng.next(),
                ];
                v[..8].copy_from_slice(&picks[rng.below(picks.len())].to_le_bytes());
            }
            4 => {
                let a = rng.below(other.len() + 1);
                let b = a + rng.below(other.len() - a + 1);
                let at = rng.below(v.len() + 1);
                let end = at + rng.below(v.len() - at + 1);
                v.splice(at..end, other[a..b].iter().copied());
            }
            5 => {
                let at = 8 + rng.below(v.len() - 7);
                for _ in 0..1 + rng.below(3) {
                    v.insert(at, BYTES[rng.below(BYTES.len())]);
                }
            }
            _ => {
                let stop = usize::try_from(header_len(&v))
                    .ok()
                    .and_then(|n| n.checked_add(8))
                    .map_or(v.len(), |e| e.min(v.len()));
                let digits: Vec<usize> = (8..stop).filter(|&i| v[i].is_ascii_digit()).collect();
                if !digits.is_empty() {
                    let s = digits[rng.below(digits.len())];
                    let mut e = s;
                    while e < v.len() && v[e].is_ascii_digit() {
                        e += 1;
                    }
                    let num = NUMBERS[rng.below(NUMBERS.len())].bytes();
                    v.splice(s..e, num);
                }
            }
        }
        if op >= 5 && rng.below(2) == 0 {
            let n = header_len(&v)
                .wrapping_add(v.len() as u64)
                .wrapping_sub(before as u64);
            v[..8].copy_from_slice(&n.to_le_bytes());
        }
        v
    }

    /// Every tensor of an accepted file reads at its stated size, and the
    /// file re-encodes to one with equal contents.
    fn check_accepted(st: &SafeTensors, input_len: usize) {
        let mut t = Vec::new();
        for name in st.names() {
            let info = st.info(name).unwrap();
            let data = st.read_bytes(name).unwrap();
            assert!(data.len() <= input_len);
            assert_eq!(data.len() as u64, info.end - info.begin);
            t.push(Owned {
                name: name.to_string(),
                dtype: info.dtype,
                shape: info.shape.clone(),
                data,
            });
        }
        let meta: Meta = st
            .metadata()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let again = encode_safetensors(&items(&t), &meta_refs(&meta)).unwrap();
        assert_matches(&SafeTensors::parse(&again).unwrap(), &t, &meta);
    }

    fn parse_checked(bytes: &[u8]) -> bool {
        std::panic::catch_unwind(|| match SafeTensors::parse(bytes) {
            Ok(st) => {
                check_accepted(&st, bytes.len());
                true
            }
            Err(_) => false,
        })
        .unwrap_or_else(|_| panic!("panicked on {bytes:?}"))
    }

    #[test]
    fn mutated_files_never_panic_and_accepted_ones_are_consistent() {
        let seeds = seed_files();
        let mut truncations = 0;
        for s in &seeds {
            assert!(parse_checked(s));
            for n in 0..s.len() {
                parse_checked(&s[..n]);
                truncations += 1;
            }
        }
        let mut rng = Mix::new(0x5AFE);
        let (mut accepted, mut via_file) = (0, 0);
        for i in 0..8000 {
            let base = &seeds[rng.below(seeds.len())];
            let other = &seeds[rng.below(seeds.len())];
            let mut v = mutate(&mut rng, base, other);
            for _ in 0..rng.below(3) {
                v = mutate(&mut rng, &v, other);
            }
            let ok = parse_checked(&v);
            accepted += usize::from(ok);
            if i % 80 == 0 {
                let path = tmp("fuzz");
                std::fs::write(&path.0, &v).unwrap();
                let opened = std::panic::catch_unwind(|| SafeTensors::open(&path.0))
                    .unwrap_or_else(|_| panic!("open panicked on {v:?}"));
                assert_eq!(opened.is_ok(), ok, "open and parse disagree on {v:?}");
                if let Ok(st) = opened {
                    let mem = SafeTensors::parse(&v).unwrap();
                    for name in mem.names() {
                        assert_eq!(st.read_bytes(name).unwrap(), mem.read_bytes(name).unwrap());
                    }
                }
                via_file += 1;
            }
        }
        assert_eq!(truncations, seeds.iter().map(Vec::len).sum::<usize>());
        assert_eq!(via_file, 100);
        assert!(
            accepted > 50 && accepted < 8000,
            "accepted {accepted} of 8000"
        );
    }

    fn assert_parse_err(bytes: &[u8], needle: &str) -> IoError {
        let caught =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| SafeTensors::parse(bytes)));
        let err = caught
            .unwrap_or_else(|_| panic!("parse panicked on {bytes:?}"))
            .expect_err("expected Err");
        assert!(
            err.detail().contains(needle),
            "expected {needle:?} in {err}"
        );
        err
    }

    #[test]
    fn header_length_that_wraps_when_added_to_eight_is_rejected() {
        // 8 + (u64::MAX - 7) wraps to 0 in wrapping arithmetic. That must not
        // become a zero-length header that parses as the file itself.
        for n in [u64::MAX, u64::MAX - 7, u64::MAX - 8, MAX_HEADER_BYTES + 1] {
            let err = assert_parse_err(&n.to_le_bytes(), "outside 1..=");
            assert!(!err.detail().contains("Ok"), "{n}");
        }
        let at_cap = MAX_HEADER_BYTES.to_le_bytes();
        let err = SafeTensors::parse(&at_cap).unwrap_err();
        assert!(
            !err.detail().contains("outside 1..="),
            "exactly {MAX_HEADER_BYTES} is inside the cap; got {err}"
        );
        assert!(
            err.detail().contains("past the end"),
            "short file claiming the maximum header: {err}"
        );
    }

    #[test]
    fn escaped_duplicate_key_overlap_and_byte_size_overflow() {
        let dup = br#"{"a":{"dtype":"U16","shape":[1],"data_offsets":[0,2]},"\u0061":{"dtype":"U16","shape":[1],"data_offsets":[0,2]}}"#;
        assert_parse_err(&frame(dup, &[1, 0]), "duplicate key");

        let contained = br#"{"outer":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"inner":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert_parse_err(&frame(contained, &[0u8; 8]), "overlap");

        let backwards = br#"{"w":{"dtype":"U16","shape":[1],"data_offsets":[5,3]}}"#;
        let err = SafeTensors::parse(&frame(backwards, &[0u8; 8])).unwrap_err();
        assert!(
            err.detail().contains("outside") || err.detail().contains("overlap"),
            "{err}"
        );

        // 2^62 elements times 8-byte I64 overflows the byte length. A wrapping
        // multiply would be 0 and would match data_offsets [0, 0].
        let wrapped =
            br#"{"a":{"dtype":"I64","shape":[4611686018427387904],"data_offsets":[0,0]}}"#;
        assert_parse_err(&frame(wrapped, &[]), "overflow");
    }

    #[test]
    fn deep_json_non_utf8_header_and_truncated_payload() {
        // The header's depth limit is the three containers the format nests
        // (root object, tensor entry, `shape` or `data_offsets` array), not
        // the shared reader's default of 64, so this asserts the refusal and
        // not a particular number. One level past the format is already too
        // deep, which `tessl_rejection_corpus.rs` pins with `shape: [[1]]`.
        let mut deep = br#"{"w":"#.to_vec();
        deep.extend(std::iter::repeat_n(b'[', 65));
        deep.extend(std::iter::repeat_n(b']', 65));
        deep.push(b'}');
        let err = assert_parse_err(&frame(&deep, &[]), "nesting deeper");
        assert!(err.detail().contains("nesting deeper than 3"), "{err}");

        let mut bad = br#"{"w":{"dtype":"U16","shape":[1],"data_offsets":[0,2]}}"#.to_vec();
        bad[3] = 0xff;
        assert_parse_err(&frame(&bad, &[1, 0]), "UTF-8");

        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert_parse_err(&frame(header, &[1, 2]), "outside");

        let path = tmp("trunc-open");
        std::fs::write(&path.0, [1, 2, 3]).unwrap();
        let opened = std::panic::catch_unwind(|| SafeTensors::open(&path.0))
            .expect("open panicked on a 3-byte file");
        let err = opened.expect_err("3-byte file opened");
        assert!(
            err.detail().contains("truncated") || err.detail().contains("header length"),
            "{err}"
        );
    }

    #[test]
    fn read_into_skips_bytes_before_a_nonzero_data_offset() {
        // 'a' occupies the prefix. 'b' starts at byte 4. A reader that ignores
        // begin, or that returns the file header, yields the prefix bytes.
        let header = br#"{"a":{"dtype":"U16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"U16","shape":[2],"data_offsets":[4,8]}}"#;
        let data: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD];
        let bytes = frame(header, &data);
        let st = SafeTensors::parse(&bytes).unwrap();
        let mut mid = [0u8; 2];
        st.read_into("b", 1, &mut mid).unwrap();
        assert_eq!(mid, [0xBB, 0xCC]);
        assert_ne!(mid, [0x22, 0x33]);
        assert_ne!(&bytes[..2], &mid);

        let path = tmp("offset");
        std::fs::write(&path.0, &bytes).unwrap();
        let opened = SafeTensors::open(&path.0).unwrap();
        let mut whole = [0u8; 4];
        opened.read_into("b", 0, &mut whole).unwrap();
        assert_eq!(whole, [0xAA, 0xBB, 0xCC, 0xDD]);
        // Poison the on-disk prefix, which is 'a''s range and not 'b''s.
        //
        // This used to assert that reading 'b' still returned its own bytes:
        // the read is positioned, so a rewrite elsewhere in the file did not
        // reach it. That is true of the bytes and was the wrong thing to
        // promise. The header 'b''s offsets came from describes the file as it
        // was at open, and an in-place rewrite can move what those offsets
        // mean; a reader that answers anyway is guessing. The identity
        // re-check retires that expectation deliberately and refuses instead,
        // which is the stronger contract and the one tessl's reader already
        // had.
        let mut poisoned = bytes.clone();
        let data_at = 8 + header.len();
        poisoned[data_at..data_at + 4].fill(0xA5);
        std::fs::write(&path.0, &poisoned).unwrap();
        let mut again = [0u8; 4];
        let err = opened.read_into("b", 0, &mut again).unwrap_err();
        assert!(
            err.detail().contains("file changed since it was opened"),
            "an in-place rewrite must refuse, not answer from stale offsets: {}",
            err.detail()
        );
        // And nothing was written into the caller's buffer.
        assert_eq!(again, [0u8; 4]);
    }

    #[test]
    fn empty_tensor_with_a_valid_dtype_round_trips() {
        let header = br#"{"e":{"dtype":"F32","shape":[0,7],"data_offsets":[0,0]},"w":{"dtype":"U16","shape":[1],"data_offsets":[0,2]}}"#;
        let bytes = frame(header, &[0xBE, 0xEF]);
        let st = SafeTensors::parse(&bytes).unwrap();
        let info = st.info("e").unwrap();
        assert_eq!(info.dtype, StDtype::F32);
        assert_eq!(info.shape, [0, 7]);
        assert_eq!(info.begin, 0);
        assert_eq!(info.end, 0);
        assert!(st.read_bytes("e").unwrap().is_empty());
        assert_eq!(st.read_f32("e").unwrap(), (vec![0, 7], Vec::<f32>::new()));
        assert!(st.read_into("e", 0, &mut []).is_ok());
        assert!(st.read_into("e", 0, &mut [0]).is_err());
        assert_eq!(st.read_u16("w").unwrap().1, vec![0xEFBE]);

        let scalar_empty = encode_safetensors(
            &[TensorOut {
                name: "z",
                dtype: StDtype::I64,
                shape: &[0],
                data: &[],
            }],
            &[],
        )
        .unwrap();
        let st = SafeTensors::parse(&scalar_empty).unwrap();
        assert_eq!(st.read_i64("z").unwrap(), (vec![0], Vec::<i64>::new()));
    }

    /// The shared reader accepts floats, booleans, `null` and negatives; the
    /// header schema still refuses each of them at every position a header
    /// has, as the integers-only grammar did.
    #[test]
    fn header_refuses_floats_bools_nulls_and_negatives_everywhere() {
        let good =
            br#"{"__metadata__":{"k":"v"},"w":{"dtype":"U16","shape":[1],"data_offsets":[0,2]}}"#;
        assert!(SafeTensors::parse(&frame(good, &[0, 0])).is_ok());
        let edits: [(&str, &str); 16] = [
            (r#""shape":[1]"#, r#""shape":[1.0]"#),
            (r#""shape":[1]"#, r#""shape":[1e0]"#),
            (r#""shape":[1]"#, r#""shape":[true]"#),
            (r#""shape":[1]"#, r#""shape":[null]"#),
            (r#""shape":[1]"#, r#""shape":[-1]"#),
            (r#""shape":[1]"#, r#""shape":[-0]"#),
            (r#""shape":[1]"#, r#""shape":null"#),
            (r#""data_offsets":[0,2]"#, r#""data_offsets":[0,2.0]"#),
            (r#""data_offsets":[0,2]"#, r#""data_offsets":[-0,2]"#),
            (r#""data_offsets":[0,2]"#, r#""data_offsets":[false,2]"#),
            (r#""dtype":"U16""#, r#""dtype":true"#),
            (r#""dtype":"U16""#, r#""dtype":null"#),
            (r#""k":"v""#, r#""k":null"#),
            (r#""k":"v""#, r#""k":1.5"#),
            (r#""k":"v""#, r#""k":false"#),
            (r#""__metadata__":{"k":"v"}"#, r#""__metadata__":null"#),
        ];
        for (from, to) in edits {
            let text = std::str::from_utf8(good).unwrap().replacen(from, to, 1);
            assert_ne!(text.as_bytes(), good.as_slice(), "{to}: edit did not apply");
            assert!(
                SafeTensors::parse(&frame(text.as_bytes(), &[0, 0])).is_err(),
                "{to} accepted"
            );
        }
        for root in ["[]", "null", "true", "1.5", "-1", "\"s\""] {
            let err = SafeTensors::parse(&frame(root.as_bytes(), &[])).unwrap_err();
            assert!(err.detail().contains("not a JSON object"), "{root}: {err}");
        }
    }

    #[test]
    fn stream_hashes_entire_file_once_and_matches_file_sha256() {
        let a_bytes: Vec<u8> = (0..1024u16).flat_map(|v| v.to_le_bytes()).collect();
        let unused_bytes: Vec<u8> = (0..4096usize).map(|i| (i as u8).wrapping_mul(37)).collect();
        let b_bytes: Vec<u8> = (0..512u32).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let raw = encode_safetensors(
            &[
                TensorOut {
                    name: "a",
                    dtype: StDtype::BF16,
                    shape: &[1024],
                    data: &a_bytes,
                },
                TensorOut {
                    name: "vision.unused",
                    dtype: StDtype::U8,
                    shape: &[4096],
                    data: &unused_bytes,
                },
                TensorOut {
                    name: "b",
                    dtype: StDtype::F32,
                    shape: &[512],
                    data: &b_bytes,
                },
            ],
            &[("note", "stream-test")],
        )
        .unwrap();
        let f = tmp("st-stream");
        std::fs::write(&f.0, &raw).unwrap();
        let want_hex = crate::sha256::file_sha256_hex(&f.0).unwrap();

        // Stream with a small chunk size to exercise multiple refills and boundary splits.
        let mut s = SafeTensorsStream::open_with_options(&f.0, None, 777).unwrap();
        let a_info = s.info("a").unwrap().clone();
        let b_info = s.info("b").unwrap().clone();
        assert_eq!(a_info.begin, 0);

        let mut got_a = vec![0u8; a_bytes.len()];
        s.read_exact_bytes(&mut got_a).unwrap();
        assert_eq!(got_a, a_bytes);

        // Skip the unused vision tensor (still hashed, never copied out).
        s.skip(b_info.begin - s.data_pos()).unwrap();

        let mut got_b = vec![0u8; b_bytes.len()];
        s.read_exact_bytes(&mut got_b).unwrap();
        assert_eq!(got_b, b_bytes);

        let digest = s.finish().unwrap();
        assert_eq!(digest.sha256_hex, want_hex);
        assert_eq!(digest.bytes_hashed, raw.len() as u64);
        assert_eq!(digest.stats.bytes_read, raw.len() as u64);
    }

    #[test]
    fn stream_finish_drains_trailing_unused_bytes_and_catches_file_change() {
        let a_bytes = vec![1u8; 64];
        let tail_bytes = vec![2u8; 512];
        let raw = encode_safetensors(
            &[
                TensorOut {
                    name: "a",
                    dtype: StDtype::U8,
                    shape: &[64],
                    data: &a_bytes,
                },
                TensorOut {
                    name: "mtp.tail",
                    dtype: StDtype::U8,
                    shape: &[512],
                    data: &tail_bytes,
                },
            ],
            &[],
        )
        .unwrap();
        let f = tmp("st-stream-tail");
        std::fs::write(&f.0, &raw).unwrap();
        let want_hex = crate::sha256::file_sha256_hex(&f.0).unwrap();

        // Read only "a"; finish() must drain "mtp.tail" into the hash.
        let mut s = SafeTensorsStream::open(&f.0).unwrap();
        let mut got_a = vec![0u8; 64];
        s.read_exact_bytes(&mut got_a).unwrap();
        let digest = s.finish().unwrap();
        assert_eq!(digest.sha256_hex, want_hex);
        assert_eq!(digest.bytes_hashed, raw.len() as u64);

        // Mutate the file after opening: finish() must detect FileStamp drift.
        let s2 = SafeTensorsStream::open(&f.0).unwrap();
        let mut grown = raw.clone();
        grown.push(0x99);
        std::fs::write(&f.0, &grown).unwrap();
        // Writing to the path replaces/truncates in place on Unix; `recheck` catches length/mtime.
        let err = s2.finish().unwrap_err();
        assert!(
            err.detail().contains("changed since it was opened"),
            "{err}"
        );
    }
}
