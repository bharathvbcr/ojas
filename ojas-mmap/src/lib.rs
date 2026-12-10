//! Isolated read-only memory-mapped file helper for immutable base checkpoints.
//!
//! All `unsafe` code required for [`memmap2::MmapOptions::map`] is isolated in
//! this crate so `ojas-io`, `ojas-core`, and `ojas-model` keep
//! `#![forbid(unsafe_code)]`.
//!
//! # Safety and residual `SIGBUS` hazard
//!
//! [`MappedFile::from_file`] maps an already-opened, regular, read-only
//! [`std::fs::File`] handle and records its [`FileStamp`] (size, modification
//! time to the nanosecond, inode, and device) before mapping. Callers should
//! call [`MappedFile::verify_unchanged`] after loading to detect an in-place
//! modification that raced the load.
//!
//! **Residual `SIGBUS` hazard:** on Unix, if an external process truncates a
//! mapped file on disk while it is mapped, dereferencing pages past the new
//! end-of-file delivers `SIGBUS`, which cannot be caught in safe Rust. For that
//! reason, [`MappedFile`] is restricted to immutable read-only base checkpoints
//! (such as SHA-256-pinned Hugging Face snapshots). Callers running on
//! untrusted or non-mappable filesystems should explicitly select the
//! positioned-`pread` (`SafeTensors::from_file`) mode instead; [`MappedFile`]
//! never silently falls back to `pread` if `mmap` fails.

#![deny(unsafe_code)]

use std::fmt;
use std::fs::File;
use std::io;
use std::ops::Deref;
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};

/// Error returned when mapping or re-verifying a file fails.
#[derive(Debug)]
pub struct MmapError {
    detail: String,
    kind: Option<io::ErrorKind>,
}

impl MmapError {
    fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
            kind: None,
        }
    }

    fn io(detail: impl Into<String>, err: io::Error) -> Self {
        Self {
            detail: detail.into(),
            kind: Some(err.kind()),
        }
    }

    /// Human-readable error message.
    pub fn detail(&self) -> &str {
        &self.detail
    }

    /// Underlying OS error kind, when the failure came from an I/O or mmap syscall.
    pub fn io_kind(&self) -> Option<io::ErrorKind> {
        self.kind
    }
}

impl fmt::Display for MmapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for MmapError {}

/// File identity at one moment: size, modification time (nanosecond
/// resolution), inode, and device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    pub len: u64,
    pub mtime: (i64, i64),
    pub ino: u64,
    pub dev: u64,
}

impl FileStamp {
    #[cfg(unix)]
    pub fn of(file: &File) -> io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let md = file.metadata()?;
        Ok(Self {
            len: md.len(),
            mtime: (md.mtime(), md.mtime_nsec()),
            ino: md.ino(),
            dev: md.dev(),
        })
    }

    /// Fail closed off Unix where inode and device identity are unavailable
    /// without unstable std APIs.
    #[cfg(not(unix))]
    pub fn of(_file: &File) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "file identity (inode and device) is not available on this platform",
        ))
    }

    /// Return an error if `file` no longer matches `self`.
    pub fn recheck(&self, file: &File) -> Result<(), MmapError> {
        let now = Self::of(file).map_err(|e| MmapError::io(e.to_string(), e))?;
        if now != *self {
            return Err(MmapError::new(format!(
                "mapped file changed since it was opened (was {self:?}, now {now:?})"
            )));
        }
        Ok(())
    }
}

struct Inner {
    mmap: Mmap,
    file: File,
    stamp: FileStamp,
}

/// Read-only memory mapping of an already-opened, regular, [`FileStamp`]-checked
/// [`File`].
///
/// Cheaply cloneable (`Arc`-backed) so a caller can move one handle into
/// `SafeTensors::from_bytes_backed` while retaining another to call
/// [`MappedFile::verify_unchanged`] after tensor loading completes.
#[derive(Clone)]
pub struct MappedFile {
    inner: Arc<Inner>,
}

impl MappedFile {
    /// Map `file` read-only after verifying that it is a non-empty regular file
    /// and capturing its [`FileStamp`].
    ///
    /// On Unix, issues a best-effort `MADV_SEQUENTIAL` hint after mapping.
    /// Never silently falls back to `pread`: if `file` is not a regular file,
    /// is empty, or cannot be mapped by the OS, returns `Err`.
    pub fn from_file(file: File) -> Result<Self, MmapError> {
        let meta = file
            .metadata()
            .map_err(|e| MmapError::io(format!("metadata: {e}"), e))?;
        if !meta.is_file() {
            return Err(MmapError::new("cannot mmap: not a regular file"));
        }
        let stamp = FileStamp::of(&file).map_err(|e| MmapError::io(format!("fstat: {e}"), e))?;
        if stamp.len == 0 {
            return Err(MmapError::new("cannot mmap: file is empty (0 bytes)"));
        }
        let len = usize::try_from(stamp.len)
            .map_err(|_| MmapError::new("cannot mmap: file length exceeds usize"))?;

        // SAFETY:
        // 1. `file` is an open, verified regular file handle whose length (`len > 0`)
        //    and identity (`stamp`) were captured immediately above.
        // 2. The mapping is read-only (`MmapOptions::map`, `PROT_READ | MAP_PRIVATE`)
        //    and restricted to immutable base checkpoints; callers re-verify
        //    `FileStamp` via `verify_unchanged()` after reading.
        // 3. Residual hazard: if an external process truncates the file on disk while
        //    mapped, accessing pages past the new EOF raises SIGBUS (documented at
        //    the crate root).
        #[allow(unsafe_code)]
        let mmap = unsafe { MmapOptions::new().len(len).map(&file) }
            .map_err(|e| MmapError::io(format!("mmap: {e}"), e))?;

        #[cfg(unix)]
        {
            // Best-effort sequential access hint: ignore errors from filesystems
            // or kernels that decline madvise without affecting correctness.
            let _ = mmap.advise(memmap2::Advice::Sequential);
        }

        Ok(Self {
            inner: Arc::new(Inner { mmap, file, stamp }),
        })
    }

    /// The [`FileStamp`] captured immediately before mapping.
    pub fn stamp(&self) -> FileStamp {
        self.inner.stamp
    }

    /// Re-check the underlying file descriptor's [`FileStamp`] via `fstat`.
    /// Returns `Err` if the file's size, mtime, inode, or device changed since
    /// [`Self::from_file`].
    pub fn verify_unchanged(&self) -> Result<(), MmapError> {
        self.inner.stamp.recheck(&self.inner.file)
    }

    /// Mapped bytes as a slice.
    pub fn as_slice(&self) -> &[u8] {
        &self.inner.mmap
    }

    /// Length of the mapping in bytes.
    pub fn len(&self) -> usize {
        self.inner.mmap.len()
    }

    /// Always false (empty files are refused by [`Self::from_file`]).
    pub fn is_empty(&self) -> bool {
        self.inner.mmap.is_empty()
    }
}

impl AsRef<[u8]> for MappedFile {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Deref for MappedFile {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl fmt::Debug for MappedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedFile")
            .field("len", &self.inner.mmap.len())
            .field("stamp", &self.inner.stamp)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("ojas-mmap-{tag}-{}-{id}", std::process::id()))
    }

    #[test]
    fn maps_regular_file_and_verifies_stamp() {
        let path = temp_path("ok");
        let payload = b"hello ojas-mmap read-only mapping!";
        std::fs::write(&path, payload).unwrap();

        let file = File::open(&path).unwrap();
        let mapped = MappedFile::from_file(file).unwrap();
        assert_eq!(mapped.as_ref(), payload);
        assert_eq!(mapped.len(), payload.len());
        assert!(!mapped.is_empty());
        mapped.verify_unchanged().unwrap();

        // Clone shares the mapping and can re-verify independently.
        let cloned = mapped.clone();
        assert_eq!(&*cloned, payload);
        cloned.verify_unchanged().unwrap();

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn detects_in_place_modification_via_verify_unchanged() {
        let path = temp_path("modified");
        std::fs::write(&path, b"original-bytes-1234").unwrap();

        let file = File::open(&path).unwrap();
        let mapped = MappedFile::from_file(file).unwrap();
        mapped.verify_unchanged().unwrap();

        // Append to the same inode so length changes.
        let mut w = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        w.write_all(b"-extra").unwrap();
        drop(w);

        let err = mapped.verify_unchanged().unwrap_err();
        assert!(
            err.detail().contains("changed since it was opened"),
            "{err}"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn refuses_empty_file() {
        let path = temp_path("empty");
        std::fs::write(&path, b"").unwrap();
        let file = File::open(&path).unwrap();
        let err = MappedFile::from_file(file).unwrap_err();
        assert!(err.detail().contains("empty"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_non_regular_file() {
        let dir = temp_path("dir");
        std::fs::create_dir_all(&dir).unwrap();
        let file = File::open(&dir).unwrap();
        let err = MappedFile::from_file(file).unwrap_err();
        assert!(err.detail().contains("not a regular file"), "{err}");
        let _ = std::fs::remove_dir(&dir);
    }
}
