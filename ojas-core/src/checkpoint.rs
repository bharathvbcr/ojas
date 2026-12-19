//! Checkpoint schema v1.
//!
//! The on-disk layout is little-endian and is specified in `docs/checkpoint-v1.md`.
//! This module holds that schema as types plus the 12-byte prefix. It does not
//! read or write weights, optimizer state, or files.

use crate::dtype::DType;
use crate::OjasError;

/// `b"OJAS0001"`. Eight bytes.
pub const CHECKPOINT_MAGIC: [u8; 8] = *b"OJAS0001";

/// Constant `CHECKPOINT_VERSION`.
pub const CHECKPOINT_VERSION: u32 = 1;

/// Checkpoint schema v2 version number (adds `DType::Fp8E4M3` and `DType::Fp8E5M2` tags).
pub const CHECKPOINT_VERSION_V2: u32 = 2;

/// Checkpoint schema v3 version number (adds a length-prefixed UTF-8 `shard_digest` field
/// and supports all v2 dtype tags).
pub const CHECKPOINT_VERSION_V3: u32 = 3;

/// Magic and version at the front of a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointPrefix {
    /// Version (`version`).
    pub version: u32,
}

/// Twelve-byte prefix: magic, then version as `u32` little-endian (v1).
pub fn prefix_bytes() -> [u8; 12] {
    prefix_bytes_for_version(CHECKPOINT_VERSION)
}

/// Twelve-byte prefix for checkpoint v2 (FP8-capable schema).
pub fn prefix_bytes_v2() -> [u8; 12] {
    prefix_bytes_for_version(CHECKPOINT_VERSION_V2)
}

/// Twelve-byte prefix for checkpoint v3 (adds `shard_digest` and supports all v2 dtypes).
pub fn prefix_bytes_v3() -> [u8; 12] {
    prefix_bytes_for_version(CHECKPOINT_VERSION_V3)
}

/// Twelve-byte prefix for a given checkpoint schema version.
pub fn prefix_bytes_for_version(version: u32) -> [u8; 12] {
    let mut out = [0u8; 12];
    out[..8].copy_from_slice(&CHECKPOINT_MAGIC);
    out[8..].copy_from_slice(&version.to_le_bytes());
    out
}

/// Read [`prefix_bytes`]. A short buffer, a wrong magic, or a version other
/// than 1 is [`OjasError::OutOfRange`].
pub fn read_prefix(bytes: &[u8]) -> Result<CheckpointPrefix, OjasError> {
    let prefix = read_prefix_versioned(bytes)?;
    if prefix.version != CHECKPOINT_VERSION {
        return Err(OjasError::OutOfRange {
            op: "read_prefix",
            detail: format!(
                "checkpoint version {} != {CHECKPOINT_VERSION}",
                prefix.version
            ),
        });
    }
    Ok(prefix)
}

/// Read a v1, v2, or v3 checkpoint prefix. Any version outside `{1, 2, 3}` is
/// [`OjasError::OutOfRange`].
pub fn read_prefix_versioned(bytes: &[u8]) -> Result<CheckpointPrefix, OjasError> {
    let (magic, rest) = bytes
        .split_at_checked(8)
        .ok_or_else(|| OjasError::OutOfRange {
            op: "read_prefix",
            detail: format!("need 12 bytes, got {}", bytes.len()),
        })?;
    if magic != CHECKPOINT_MAGIC {
        return Err(OjasError::OutOfRange {
            op: "read_prefix",
            detail: "checkpoint magic mismatch".to_string(),
        });
    }
    let (ver, _) = rest
        .split_at_checked(4)
        .ok_or_else(|| OjasError::OutOfRange {
            op: "read_prefix",
            detail: format!("need 12 bytes, got {}", bytes.len()),
        })?;
    let buf: [u8; 4] = ver.try_into().map_err(|_| OjasError::OutOfRange {
        op: "read_prefix",
        detail: "version bytes are not 4 long".to_string(),
    })?;
    let version = u32::from_le_bytes(buf);
    if !matches!(
        version,
        CHECKPOINT_VERSION | CHECKPOINT_VERSION_V2 | CHECKPOINT_VERSION_V3
    ) {
        return Err(OjasError::OutOfRange {
            op: "read_prefix",
            detail: format!(
                "checkpoint version {version} not in {{{CHECKPOINT_VERSION}, {CHECKPOINT_VERSION_V2}, {CHECKPOINT_VERSION_V3}}}"
            ),
        });
    }
    Ok(CheckpointPrefix { version })
}

/// One named tensor payload in the checkpoint.
///
/// `byte_offset` is the start of element 0 inside `bytes`. A consumer that
/// ignores it reads the wrong columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedBlob {
    /// Name (`name`).
    pub name: String,
    /// Dtype (`dtype`).
    pub dtype: DType,
    /// Shape (`shape`).
    pub shape: Vec<u64>,
    /// Byte offset (`byte_offset`).
    pub byte_offset: u64,
    /// Bytes (`bytes`).
    pub bytes: Vec<u8>,
}

/// Optimizer tensors kept beside the weights.
///
/// Muon keeps one momentum buffer per matrix. AdamW keeps the first and
/// second moments. Gate weights are Muon matrices; gate bias, `vr_lambda`,
/// and norm weights are AdamW parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OptimizerCheckpoint {
    /// Muon momentum (`muon_momentum`).
    pub muon_momentum: Vec<NamedBlob>,
    /// Adamw first moment (`adamw_first_moment`).
    pub adamw_first_moment: Vec<NamedBlob>,
    /// Adamw second moment (`adamw_second_moment`).
    pub adamw_second_moment: Vec<NamedBlob>,
}

/// Position in the training stream. Units belong to the data loader.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DataCursor {
    /// Shard (`shard`).
    pub shard: u64,
    /// Token index (`token_index`).
    pub token_index: u64,
}

/// In-memory checkpoint v1.
///
/// `config` is an opaque byte string (the model config the training step
/// used). `tokenizer_hash` is 32 bytes. `git_sha` is 20 bytes, the raw SHA-1,
/// not hex. `rng_state` is an opaque byte string to this schema; its layout
/// is its producer's (the trainer writes `ojas_data::SamplerRngState`, v1,
/// specified in `docs/checkpoint-v1.md`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointV1 {
    /// Config (`config`).
    pub config: Vec<u8>,
    /// Tokenizer hash (`tokenizer_hash`).
    pub tokenizer_hash: [u8; 32],
    /// Git sha (`git_sha`).
    pub git_sha: [u8; 20],
    /// Weights (`weights`).
    pub weights: Vec<NamedBlob>,
    /// Optimizer (`optimizer`).
    pub optimizer: OptimizerCheckpoint,
    /// Step (`step`).
    pub step: u64,
    /// Rng state (`rng_state`).
    pub rng_state: Vec<u8>,
    /// Data cursor (`data_cursor`).
    pub data_cursor: DataCursor,
    /// Optional content digest (e.g. SHA-256 hex) of the backing token shard.
    /// Encoded in checkpoint v3; decoded as `None` for legacy v1 and v2 files.
    pub shard_digest: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_round_trips_and_ignores_trailing_bytes() {
        let prefix = prefix_bytes();
        assert_eq!(&prefix[..8], b"OJAS0001");
        assert_eq!(
            read_prefix(&prefix).unwrap(),
            CheckpointPrefix { version: 1 }
        );
        let mut longer = prefix.to_vec();
        longer.extend_from_slice(&[0xFF; 64]);
        assert_eq!(read_prefix(&longer).unwrap().version, 1);
    }

    #[test]
    fn every_truncation_and_corruption_is_refused() {
        let prefix = prefix_bytes();
        for len in 0..12 {
            let err = read_prefix(&prefix[..len]).unwrap_err();
            assert!(matches!(err, OjasError::OutOfRange { .. }), "{len}: {err}");
        }
        for byte in 0..12 {
            for flip in [0x01u8, 0x80, 0xFF] {
                let mut bad = prefix;
                bad[byte] ^= flip;
                assert!(read_prefix(&bad).is_err(), "byte {byte} flip {flip:#x}");
            }
        }
        for version in [0u32, 2, u32::MAX] {
            let mut bad = prefix;
            bad[8..].copy_from_slice(&version.to_le_bytes());
            assert!(read_prefix(&bad).is_err());
        }
    }
}
