//! Dev-only helpers shared by ojas test binaries.
//!
//! Use it only as a `[dev-dependencies]` path dependency. It is a leaf: it
//! names no ojas type, so any crate's tests can depend on it without a cycle.
//! A helper that needs an ojas type does not belong here.
//!
//! - [`alloc`] holds counting global allocators. A test binary still declares
//!   its own `#[global_allocator] static`, since the allocator is per binary.
//! - [`rng`] holds splitmix64.
//! - [`vals`] holds seeded `Vec` generators (one xorshift64 stream per call).
//! - [`close`] holds the comparator that refuses NaN, infinity, a length
//!   mismatch, empty input and an all-zero reference.
//! - [`refusal`] holds the helpers that pin a refusal to its exact variant and
//!   to an unchanged budget.
//! - [`skip`] holds the one counted skip mechanism for device tests.

#![deny(unsafe_code)]
#![deny(missing_docs)]

pub mod alloc;
pub mod close;
pub mod refusal;
pub mod rng;
pub mod skip;
pub mod vals;

pub use alloc::{thread_allocs, PeakAlloc, ThreadAllocCount};
pub use rng::{splitmix64_next, SplitMix64};
