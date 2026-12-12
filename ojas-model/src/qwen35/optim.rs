//! AdamW over a list of trainable tensors, all or nothing.
//!
//! Re-exported from [`ojas_train::optim`], which owns the single shared
//! implementation used across `ojas-train` and `ojas-model`.

pub use ojas_train::optim::{
    adamw_all_or_nothing, apply_all, apply_all_no_sync, check_all, check_all_metadata, AdamWEntry,
    DeviceAdamW, GradKnown, OptimError, GRAD_ABS_LIMIT,
};
