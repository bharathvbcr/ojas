//! Re-exports of the unified learning-rate schedules from [`ojas_core::schedule`].

pub use ojas_core::schedule::{
    scaled_lr, CosineSchedule, LrSchedule, WsdSchedule, COSINE_FLOOR_FRAC, WSD_DECAY_FRAC,
};
