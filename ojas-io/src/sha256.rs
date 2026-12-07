//! SHA-256 (FIPS 180-4), streaming and one-shot, and a bounded-memory digest
//! of a file.
//!
//! Hand-rolled because ojas carries no `sha2` dependency. It is for artifact
//! and checkpoint digests (integrity pins), not for anything secret: it makes
//! no constant-time claim.
//!
//! The block function runs on the CPU's SHA-256 instructions
//! ([`ojas_simd::sha256_compress_blocks`]: x86_64 SHA extensions, Armv8
//! `FEAT_SHA256`) when the CPU has them and they reproduce this module's
//! portable compression on a fixed three-block message, checked once per
//! process ([`hash_unit`] names the unit in use). Otherwise it runs the
//! portable compression here. SHA-256 is exact integer arithmetic, so the
//! digest is the same bits either way; only the speed differs (on a 4.5 GB
//! file, seconds on the instructions against tens of seconds portable).

use crate::error::IoError;
use crate::posread::ReadAt;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const INITIAL: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const BLOCK: usize = 64;

/// Streaming SHA-256 state.
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; BLOCK],
    buf_len: usize,
    total_bytes: u64,
    /// Whole blocks go to the CPU's SHA-256 unit ([`hardware`]).
    hardware: bool,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

fn compress(state: &mut [u32; 8], block: &[u8; BLOCK]) {
    let mut w = [0u32; 64];
    for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
        w[i] = u32::from_be_bytes(*word);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *s = s.wrapping_add(v);
    }
}

/// Whether whole blocks run on the CPU's SHA-256 unit: it exists
/// ([`ojas_simd::sha256_unit`]) and, on a fixed three-block message, left the
/// same state as [`compress`]. Decided once per process.
fn hardware() -> bool {
    static AGREES: OnceLock<bool> = OnceLock::new();
    *AGREES.get_or_init(|| {
        if ojas_simd::sha256_unit() == ojas_simd::Sha256Unit::None {
            return false;
        }
        let mut blocks = [[0u8; BLOCK]; 3];
        for (i, byte) in blocks.as_flattened_mut().iter_mut().enumerate() {
            *byte = (i as u8).wrapping_mul(151).wrapping_add(17);
        }
        let mut portable = INITIAL;
        for block in &blocks {
            compress(&mut portable, block);
        }
        let mut unit = INITIAL;
        ojas_simd::sha256_compress_blocks(&mut unit, &blocks) && unit == portable
    })
}

/// The unit this module's digests run their block function on:
/// [`ojas_simd::Sha256Unit::name`] of the CPU's SHA-256 unit when it is used,
/// `"portable"` on a CPU without one, and a refusal-shaped name when the CPU
/// has one that disagreed with the portable compression (the digests are then
/// portable, and correct).
pub fn hash_unit() -> &'static str {
    match (ojas_simd::sha256_unit(), hardware()) {
        (ojas_simd::Sha256Unit::None, _) => "portable",
        (unit, true) => unit.name(),
        (_, false) => "portable (the CPU's SHA-256 unit disagreed with the portable compression)",
    }
}

/// `blocks` through the block function, on the CPU's unit when `hardware`.
fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; BLOCK]], hardware: bool) {
    if hardware && ojas_simd::sha256_compress_blocks(state, blocks) {
        return;
    }
    for block in blocks {
        compress(state, block);
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: INITIAL,
            buf: [0; BLOCK],
            buf_len: 0,
            total_bytes: 0,
            hardware: hardware(),
        }
    }

    /// A state that never uses the CPU's unit: the portable oracle the
    /// hardware digests are compared with.
    #[cfg(test)]
    fn portable() -> Self {
        Self {
            hardware: false,
            ..Self::new()
        }
    }

    /// Absorbs `data`. Any split of a message across calls gives the same
    /// digest.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (BLOCK - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < BLOCK {
                return;
            }
            let block = self.buf;
            compress_blocks(&mut self.state, &[block], self.hardware);
            self.buf_len = 0;
        }
        let (blocks, rest) = data.as_chunks::<BLOCK>();
        compress_blocks(&mut self.state, blocks, self.hardware);
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    /// Pads, absorbs the bit length and returns the digest.
    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        let zeros = [0u8; BLOCK];
        let pad = if self.buf_len <= 56 {
            56 - self.buf_len
        } else {
            120 - self.buf_len
        };
        self.update(&zeros[..pad]);
        self.update(&bit_len.to_be_bytes());
        debug_assert_eq!(self.buf_len, 0);
        let mut out = [0u8; 32];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *chunk = word.to_be_bytes();
        }
        out
    }
}

/// The SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Lowercase hex of `bytes`.
pub fn to_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0xf) as usize] as char);
    }
    s
}

/// The SHA-256 digest of `data` as 64 lowercase hex characters.
pub fn sha256_hex(data: &[u8]) -> String {
    to_hex(&sha256(data))
}

/// Bytes read per call by [`file_sha256_hex`] and [`handle_sha256_hex`]: the
/// only buffer they hold, whatever the file's size.
pub const FILE_CHUNK_BYTES: usize = 1 << 20;

/// `path` for an error message. A symbolic link also names where it
/// resolves, so a refusal about a snapshot link says which blob it read.
/// The resolved path is for the message only; no identity is taken from it.
fn describe(path: &Path) -> String {
    match std::fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => match std::fs::canonicalize(path) {
            Ok(resolved) => format!("{} (resolves to {})", path.display(), resolved.display()),
            Err(_) => format!("{} (symbolic link that does not resolve)", path.display()),
        },
        _ => path.display().to_string(),
    }
}

/// The SHA-256 of the regular file `file` is open on, as 64 lowercase hex
/// characters, read from the start to end of file `FILE_CHUNK_BYTES` at a
/// time with positioned reads. On Unix the cursor is neither used nor moved,
/// so a caller can keep using the same handle; Windows' `seek_read` moves it,
/// so seek before reading the handle further there. Anything but a regular file is
/// refused before a byte is read, so a FIFO cannot block. A zero-length file
/// is the digest of the empty message.
///
/// Hashing the handle a caller then parses closes the window between "hash
/// the path" and "open the path" in which the file could be swapped.
pub fn handle_sha256_hex(file: &File) -> Result<String, IoError> {
    let meta = file
        .metadata()
        .map_err(|e| IoError::io(format!("metadata: {e}"), e))?;
    if !meta.is_file() {
        return Err(IoError::new("not a regular file"));
    }
    digest_exact(file, meta.len(), &mut ReadAt { file, pos: 0 })
}

/// Hashes exactly `len` bytes from `reader` (the length `file` had when the
/// caller took it, once), then re-reads `file`'s length. A file that ends
/// early, or whose length is not `len` afterwards, is refused: the digest
/// would otherwise name bytes the caller's later parse of the same handle
/// does not see.
fn digest_exact(file: &File, len: u64, reader: &mut impl Read) -> Result<String, IoError> {
    let mut chunk = Vec::new();
    let cap = usize::try_from(len).map_or(FILE_CHUNK_BYTES, |l| l.min(FILE_CHUNK_BYTES));
    chunk
        .try_reserve_exact(cap)
        .map_err(|_| IoError::new(format!("read buffer of {cap} bytes refused")))?;
    chunk.resize(cap, 0u8);
    let mut hash = Sha256::new();
    let mut done = 0u64;
    while done < len {
        let want = usize::try_from(len - done).map_or(cap, |r| r.min(cap));
        match reader.read(&mut chunk[..want]) {
            Ok(0) => {
                return Err(IoError::new(format!(
                    "file ended at byte {done} of {len} while hashing (it shrank)"
                )));
            }
            Ok(n) => {
                hash.update(&chunk[..n]);
                done += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(IoError::io(format!("read at byte {done}: {e}"), e)),
        }
    }
    let after = file
        .metadata()
        .map_err(|e| IoError::io(format!("metadata after hashing: {e}"), e))?
        .len();
    if after != len {
        return Err(IoError::new(format!(
            "file changed length while hashing: {len} bytes, now {after}"
        )));
    }
    Ok(to_hex(&hash.finalize()))
}

/// The SHA-256 of the file at `path` as 64 lowercase hex characters.
///
/// Memory is bounded by [`FILE_CHUNK_BYTES`], never the file's size. A
/// symbolic link is followed (a Hugging Face snapshot file is one); an error
/// about a link names the path it resolves to. A missing path, a directory
/// and any other non-regular file are errors; a zero-length file hashes to
/// the empty message's digest. The whole file is read once: about 0.4 s per GB
/// on a CPU's SHA-256 unit, about 2.7 s per GB on the portable compression
/// (M5 Pro; see `bench/sha256_throughput.rs` and [`hash_unit`]).
pub fn file_sha256_hex(path: &Path) -> Result<String, IoError> {
    open_sha256_hex(path).map(|(_, hex)| hex)
}

/// [`file_sha256_hex`] that also hands back the handle it hashed, so a caller
/// that goes on to parse the file reads the very bytes that were hashed (a
/// second `open` of the path could see a different file). Same errors.
pub fn open_sha256_hex(path: &Path) -> Result<(File, String), IoError> {
    // Opening a FIFO for reading blocks until a writer appears, so the path is
    // judged by `stat` (which follows links) before it is opened; the handle is
    // judged again in `handle_sha256_hex`.
    let meta =
        std::fs::metadata(path).map_err(|e| IoError::io(format!("{}: {e}", describe(path)), e))?;
    if !meta.is_file() {
        return Err(IoError::new(format!(
            "{}: not a regular file",
            describe(path)
        )));
    }
    let file = File::open(path).map_err(|e| IoError::io(format!("{}: {e}", describe(path)), e))?;
    let hex = handle_sha256_hex(&file)
        .map_err(|e| IoError::wrap(format!("{}: {}", describe(path), e.detail()), e))?;
    Ok((file, hex))
}

/// A file opened once and hashed once: the handle, the path it was opened
/// from, and the sha256 of the bytes it held, so a caller can hash a large
/// file early and parse it later without a second read or a second `open`.
///
/// The fields are private and [`HashedFile::open`] is the only constructor,
/// so a `HashedFile` never pairs a handle with a digest of some other
/// file. It also records the handle's length and modification time as they
/// were before hashing; [`HashedFile::unchanged`] compares them again, so a
/// write through the same file (same inode) between the hash and a later
/// parse is refused whenever it moved either. Replacing the path (a rename or
/// a new link) does not reach the handle at all.
#[derive(Debug)]
pub struct HashedFile {
    path: PathBuf,
    file: File,
    sha256: String,
    len: u64,
    modified: Option<SystemTime>,
}

impl HashedFile {
    /// Opens and hashes `path` as [`open_sha256_hex`] does, keeping the handle,
    /// the path, and the length and modification time the handle had before
    /// it was read. Same errors as [`open_sha256_hex`].
    pub fn open(path: &Path) -> Result<Self, IoError> {
        let (file, sha256) = open_sha256_hex(path)?;
        let meta = file
            .metadata()
            .map_err(|e| IoError::io(format!("{}: metadata: {e}", describe(path)), e))?;
        // `handle_sha256_hex` refused any length change while it read, so this
        // length is the one hashed. The time is the one after the read: a write
        // during the read either moved the length (refused above) or moved this
        // time past what an earlier stat would show, and `unchanged` compares
        // against this one.
        Ok(HashedFile {
            path: path.to_path_buf(),
            file,
            sha256,
            len: meta.len(),
            modified: meta.modified().ok(),
        })
    }

    /// The path the file was opened from, as given.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The sha256 of the bytes the handle held when it was hashed, 64
    /// lowercase hex characters.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// `Ok` if the handle's length and modification time are still the ones
    /// recorded when it was hashed. A change is refused, naming both.
    /// The check reads the handle's metadata only, never the path or a byte.
    pub fn unchanged(&self) -> Result<(), IoError> {
        let meta = self
            .file
            .metadata()
            .map_err(|e| IoError::io(format!("{}: metadata: {e}", describe(&self.path)), e))?;
        let modified = meta.modified().ok();
        if meta.len() != self.len || modified != self.modified {
            return Err(IoError::new(format!(
                "{}: changed since it was hashed: {} bytes, modified {:?}; now {} bytes, modified {:?}",
                describe(&self.path),
                self.len,
                self.modified,
                meta.len(),
                modified
            )));
        }
        Ok(())
    }

    /// The handle itself, the one that was hashed.
    pub fn into_file(self) -> File {
        self.file
    }

    /// A second handle on the same open file (`File::try_clone`, a duplicated
    /// descriptor): the same file the digest was taken of, never a new
    /// `open` of the path. Callers read it with positioned reads, so the
    /// shared cursor is not used.
    pub fn try_clone_file(&self) -> Result<File, IoError> {
        self.file.try_clone().map_err(|e| {
            IoError::io(
                format!("{}: duplicate handle: {e}", describe(&self.path)),
                e,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EMPTY: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    const TWO_BLOCK: &str = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";
    const MILLION_A: &str = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";

    #[test]
    fn fips_empty_string() {
        assert_eq!(sha256_hex(b""), EMPTY);
    }

    #[test]
    fn fips_abc() {
        assert_eq!(sha256_hex(b"abc"), ABC);
    }

    #[test]
    fn fips_448_bit_message() {
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(msg.len(), 56);
        assert_eq!(sha256_hex(msg), TWO_BLOCK);
    }

    #[test]
    fn fips_one_million_a() {
        let mut h = Sha256::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            h.update(&chunk);
        }
        assert_eq!(to_hex(&h.finalize()), MILLION_A);
        assert_eq!(sha256_hex(&vec![b'a'; 1_000_000]), MILLION_A);
    }

    #[test]
    fn hex_is_lowercase_and_padded() {
        assert_eq!(to_hex(&[0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
        assert_eq!(to_hex(&[]), "");
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(7).wrapping_add(3))
            .collect()
    }

    #[test]
    fn split_at_every_boundary_equals_one_shot() {
        let data = pattern(200);
        let want = sha256(&data);
        for split in 0..=data.len() {
            let mut h = Sha256::new();
            h.update(&data[..split]);
            h.update(&data[split..]);
            assert_eq!(h.finalize(), want, "split at {split}");
        }
    }

    #[test]
    fn chunked_equals_one_shot_for_lengths_0_to_300() {
        for len in 0..=300 {
            let data = pattern(len);
            let want = sha256(&data);
            for chunk in [1usize, 3, 7, 31, 55, 56, 63, 64, 65, 100] {
                let mut h = Sha256::new();
                for piece in data.chunks(chunk) {
                    h.update(piece);
                }
                assert_eq!(h.finalize(), want, "len {len}, chunk {chunk}");
            }
        }
    }

    /// The CPU's unit and the portable compression give the same digest for
    /// every length across the block and padding boundaries, under every
    /// split, and on a message long enough to stream many blocks per update.
    #[test]
    fn the_hardware_digest_equals_the_portable_digest() {
        for len in (0..=300).chain([4095, 4096, 4097, (1 << 20) + 13]) {
            let data = pattern(len);
            let mut portable = Sha256::portable();
            portable.update(&data);
            let want = portable.finalize();
            for chunk in [1usize, 7, 55, 64, 65, 1000, 1 << 16] {
                let mut h = Sha256::new();
                for piece in data.chunks(chunk) {
                    h.update(piece);
                }
                assert_eq!(h.finalize(), want, "len {len}, chunk {chunk}");
            }
        }
        let mut portable = Sha256::portable();
        portable.update(&vec![b'a'; 1_000_000]);
        assert_eq!(to_hex(&portable.finalize()), MILLION_A);
    }

    /// On a CPU with a SHA-256 unit the digests run on it: a unit that
    /// disagreed with the portable compression fails here, not silently.
    #[test]
    fn a_cpu_with_a_sha256_unit_hashes_on_it() {
        let unit = ojas_simd::sha256_unit();
        if unit == ojas_simd::Sha256Unit::None {
            assert_eq!(hash_unit(), "portable");
        } else {
            assert_eq!(hash_unit(), unit.name());
            assert!(Sha256::new().hardware);
        }
        assert!(!Sha256::portable().hardware);
    }

    #[test]
    fn empty_updates_change_nothing() {
        let mut h = Sha256::new();
        h.update(b"");
        h.update(b"abc");
        h.update(b"");
        assert_eq!(to_hex(&h.finalize()), ABC);
    }

    /// FIPS 180-4 encodes the length mod 2^64 bits: a byte count that is
    /// 2^61 larger must pad identically (no panic, no saturation).
    #[test]
    fn bit_length_wraps_mod_2_pow_64() {
        for tail in [0usize, 1, 55, 56, 63] {
            let data = pattern(tail);
            let mut a = Sha256::new();
            a.update(&data);
            let mut b = Sha256::new();
            b.update(&data);
            b.total_bytes = b.total_bytes.wrapping_add(1u64 << 61);
            assert_eq!(a.finalize(), b.finalize(), "tail {tail}");
        }
    }

    #[test]
    fn padding_boundaries_differ_from_each_other() {
        let digests: Vec<[u8; 32]> = (54..=66).map(|n| sha256(&pattern(n))).collect();
        for i in 0..digests.len() {
            for j in i + 1..digests.len() {
                assert_ne!(digests[i], digests[j], "lengths {} and {}", 54 + i, 54 + j);
            }
        }
    }

    use crate::test_util::{tmp, tmp_dir};

    #[test]
    fn file_digest_equals_one_shot_around_the_chunk_size() {
        const MIB: usize = 1 << 20;
        assert_eq!(FILE_CHUNK_BYTES, MIB);
        for len in [0, 1, MIB - 1, MIB, MIB + 1, 3 * MIB + 17] {
            let data = pattern(len);
            let file = tmp("sha-file");
            std::fs::write(&file.0, &data).unwrap();
            assert_eq!(
                file_sha256_hex(&file.0).unwrap(),
                sha256_hex(&data),
                "len {len}"
            );
        }
    }

    #[test]
    fn zero_length_file_is_the_empty_digest() {
        let file = tmp("sha-empty");
        std::fs::write(&file.0, b"").unwrap();
        assert_eq!(file_sha256_hex(&file.0).unwrap(), EMPTY);
    }

    #[test]
    fn missing_path_and_directory_are_refused() {
        let dir = tmp_dir("sha-dir");
        let missing = dir.0.join("missing");
        let err = file_sha256_hex(&missing).unwrap_err();
        assert!(err.detail().contains("missing"), "{err}");
        let err = file_sha256_hex(&dir.0).unwrap_err();
        assert!(err.detail().contains("not a regular file"), "{err}");
    }

    // Unix only: Windows' positioned read (`seek_read`) moves the cursor.
    #[cfg(unix)]
    #[test]
    fn handle_digest_ignores_and_keeps_the_cursor() {
        let data = pattern(5000);
        let file = tmp("sha-cursor");
        std::fs::write(&file.0, &data).unwrap();
        let mut open = File::open(&file.0).unwrap();
        let mut skip = [0u8; 100];
        std::io::Read::read_exact(&mut open, &mut skip).unwrap();
        assert_eq!(handle_sha256_hex(&open).unwrap(), sha256_hex(&data));
        let mut next = [0u8; 4];
        std::io::Read::read_exact(&mut open, &mut next).unwrap();
        assert_eq!(next, data[100..104]);
    }

    /// Appends to the file on the first read, as a writer racing the hash.
    struct Growing<'a> {
        file: &'a File,
        path: &'a Path,
        grown: bool,
    }

    impl Read for Growing<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if !self.grown {
                self.grown = true;
                let mut w = std::fs::OpenOptions::new().append(true).open(self.path)?;
                std::io::Write::write_all(&mut w, b"more")?;
            }
            crate::posread::read_at(self.file, buf, 0)
        }
    }

    #[test]
    fn a_file_that_grows_while_hashed_is_refused() {
        let file = tmp("sha-grow");
        std::fs::write(&file.0, pattern(5000)).unwrap();
        let open = File::open(&file.0).unwrap();
        let len = open.metadata().unwrap().len();
        let mut r = Growing {
            file: &open,
            path: &file.0,
            grown: false,
        };
        let err = digest_exact(&open, len, &mut r).unwrap_err();
        assert!(err.detail().contains("changed length"), "{err}");
    }

    #[test]
    fn a_file_that_ends_early_is_refused_not_hashed_short() {
        let file = tmp("sha-short");
        std::fs::write(&file.0, pattern(5000)).unwrap();
        let open = File::open(&file.0).unwrap();
        let mut r = std::io::Cursor::new(pattern(100));
        let err = digest_exact(&open, 5000, &mut r).unwrap_err();
        assert!(err.detail().contains("shrank"), "{err}");
    }

    /// One byte per read and an EINTR before each: the digest is unchanged.
    struct Trickle {
        data: Vec<u8>,
        at: usize,
        interrupt: bool,
    }

    impl Read for Trickle {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.interrupt.toggle();
            if self.interrupt {
                return Err(std::io::Error::from(ErrorKind::Interrupted));
            }
            if self.at == self.data.len() {
                return Ok(0);
            }
            buf[0] = self.data[self.at];
            self.at += 1;
            Ok(1)
        }
    }

    #[test]
    fn short_reads_and_interrupts_do_not_change_the_digest() {
        let data = pattern(777);
        let file = tmp("sha-trickle");
        std::fs::write(&file.0, &data).unwrap();
        let open = File::open(&file.0).unwrap();
        let mut r = Trickle {
            data: data.clone(),
            at: 0,
            interrupt: false,
        };
        assert_eq!(digest_exact(&open, 777, &mut r).unwrap(), sha256_hex(&data));
    }

    #[cfg(unix)]
    #[test]
    fn a_fifo_is_refused_without_blocking() {
        let dir = tmp_dir("sha-fifo");
        let fifo = dir.0.join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&fifo).status();
        if !made.is_ok_and(|s| s.success()) {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let p = fifo.clone();
        let worker = std::thread::spawn(move || {
            tx.send(file_sha256_hex(&p)).unwrap();
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(5));
        if got.is_err() {
            // Release the blocked open so the thread can end.
            let _ = std::fs::OpenOptions::new().write(true).open(&fifo);
        }
        worker.join().unwrap();
        let err = got.expect("open of a FIFO blocked").unwrap_err();
        assert!(err.detail().contains("not a regular file"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn symlink_is_followed_and_errors_name_the_target() {
        let dir = tmp_dir("sha-link");
        let real = dir.0.join("blob");
        let data = pattern(3000);
        std::fs::write(&real, &data).unwrap();
        let link = dir.0.join("snapshot");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        assert_eq!(file_sha256_hex(&link).unwrap(), sha256_hex(&data));

        let dir_link = dir.0.join("dir-link");
        std::os::unix::fs::symlink(&dir.0, &dir_link).unwrap();
        let err = file_sha256_hex(&dir_link).unwrap_err();
        assert!(err.detail().contains("resolves to"), "{err}");
        assert!(err.detail().contains("not a regular file"), "{err}");

        let dangling = dir.0.join("dangling");
        std::os::unix::fs::symlink(dir.0.join("nowhere"), &dangling).unwrap();
        let err = file_sha256_hex(&dangling).unwrap_err();
        assert!(err.detail().contains("does not resolve"), "{err}");
    }

    #[test]
    fn hashed_file_keeps_the_handle_it_hashed_when_the_path_is_replaced() {
        use crate::posread::read_exact_at;
        let dir = tmp_dir("sha-hashed-swap");
        let path = dir.0.join("model.safetensors");
        let first = pattern(5000);
        std::fs::write(&path, &first).unwrap();
        let hashed = HashedFile::open(&path).unwrap();
        assert_eq!(hashed.sha256(), sha256_hex(&first));
        assert_eq!(hashed.path(), path.as_path());

        // Another file renamed over the path: the path now names other bytes.
        let other = dir.0.join("other");
        let second = pattern(6000).iter().map(|b| b ^ 0x5a).collect::<Vec<u8>>();
        std::fs::write(&other, &second).unwrap();
        std::fs::rename(&other, &path).unwrap();
        assert_eq!(file_sha256_hex(&path).unwrap(), sha256_hex(&second));

        // The kept handle, and a duplicate of it, still read the hashed bytes.
        hashed.unchanged().unwrap();
        let dup = hashed.try_clone_file().unwrap();
        let mut back = vec![0u8; first.len()];
        read_exact_at(&dup, &mut back, 0).unwrap();
        assert_eq!(back, first);
        assert_eq!(handle_sha256_hex(&dup).unwrap(), hashed.sha256());
    }

    #[test]
    fn hashed_file_refuses_a_write_through_the_same_file() {
        use std::io::Write;
        let dir = tmp_dir("sha-hashed-write");
        let path = dir.0.join("model.safetensors");
        std::fs::write(&path, pattern(4096)).unwrap();
        let hashed = HashedFile::open(&path).unwrap();
        hashed.unchanged().unwrap();

        // Grown in place (same inode): the length moved.
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(b"tail").unwrap();
        drop(f);
        let err = hashed.unchanged().unwrap_err();
        assert!(
            err.detail().contains("changed since it was hashed"),
            "{err}"
        );

        // Same length, rewritten in place, with the time moved: refused too.
        std::fs::write(&path, pattern(4096)).unwrap();
        let hashed = HashedFile::open(&path).unwrap();
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let later = hashed.modified.unwrap() + std::time::Duration::from_secs(3600);
        f.set_modified(later).unwrap();
        drop(f);
        let err = hashed.unchanged().unwrap_err();
        assert!(
            err.detail().contains("changed since it was hashed"),
            "{err}"
        );
    }

    #[test]
    fn hashed_file_refuses_what_open_sha256_hex_refuses() {
        let dir = tmp_dir("sha-hashed-refuse");
        let err = HashedFile::open(&dir.0.join("missing")).unwrap_err();
        assert!(!err.detail().is_empty());
        let err = HashedFile::open(&dir.0).unwrap_err();
        assert!(err.detail().contains("not a regular file"), "{err}");
    }
}
