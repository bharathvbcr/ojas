//! The next-token objective and its window batch, for a LoRA fine-tune of the Qwen3.5 tower through
//! [`super::TapeStepProvider`] under `ojas_train::lappi::trainer`.
//!
//! The types live in `ojas_train::lappi::lm` (they are generic over every provider, and ojas-train's
//! own frozen-entry tests drive them); this module is where the model crate names them, so a caller
//! of the tower reads one path.

pub use ojas_train::lappi::lm::{BatchedNextToken, BatchedWindowBatch, NextToken, WindowBatch};
