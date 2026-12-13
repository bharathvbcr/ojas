//! Backend-neutral parameter grouping and hybrid optimizer constants for the
//! Muon NS5 + AdamW parameter split.
//!
//! Grouping matches `optim.py` `_split_params` / `build_optimizers` for
//! `muon_ns5_adamw`, without a width multiplier (the tiny reference uses
//! `width_mult = 1`):
//! - `ndim >= 2` and not an embedding: Muon NS5, decoupled weight decay 0.1
//! - embeddings, including the tied head: AdamW, weight decay 0
//! - biases, norm weights, and every other vector: AdamW, weight decay 0

/// Muon decoupled weight decay. Nanolab `weight_decay` default, 2-D only.
pub const MUON_WEIGHT_DECAY: f64 = 0.1;

/// AdamW weight decay on embeddings and vectors in the Muon hybrid.
pub const ADAM_HYBRID_WEIGHT_DECAY: f64 = 0.0;

/// Nanolab `muon_momentum` default used by this hybrid step.
pub const MUON_MOMENTUM: f64 = 0.99;

/// Which optimizer owns a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimGroup {
    /// Hidden matrix. Muon NS5, weight decay [`MUON_WEIGHT_DECAY`].
    MuonMatrix,
    /// Token embedding or tied head. AdamW, weight decay 0.
    AdamEmbedding,
    /// Bias, norm scale, or any other vector. AdamW, weight decay 0.
    AdamVector,
}

/// `embedding` wins over rank: an embedding matrix does not go to Muon.
pub fn optim_group(ndim: usize, embedding: bool) -> OptimGroup {
    if embedding {
        OptimGroup::AdamEmbedding
    } else if ndim >= 2 {
        OptimGroup::MuonMatrix
    } else {
        OptimGroup::AdamVector
    }
}
