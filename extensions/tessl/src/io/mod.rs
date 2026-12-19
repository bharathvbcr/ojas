//! Self-contained bounded-file, JSON, and SHA-256 helpers for `tessl`.
//!
//! Provides regular-file opening (`O_NONBLOCK` + `stat`/`fstat`), bounded UTF-8
//! text reading, strict JSON parsing, atomic file replacement, and portable
//! SHA-256 without depending on `ojas-io`.

pub mod error;
pub(crate) mod half;
pub mod json;
mod json_write;
pub mod open;
pub(crate) mod posread;
pub(crate) mod replace;
pub mod sha256;
#[cfg(test)]
pub(crate) mod test_util;

pub use error::IoError;
pub use open::{open_nofollow, open_regular_file, read_regular_text};

/// Default header size cap (64 MiB), matching the safetensors header limit.
pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
