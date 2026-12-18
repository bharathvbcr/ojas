//! The plain language-model objective: next-token cross entropy over a window of ids, no loss
//! outside the model and no host parameters.
//!
//! [`WindowBatch`] is one micro-batch (one sequence): the ids the model is fed and the id each of
//! the first `targets.len()` positions must predict. [`NextToken`] plans it for
//! [`super::trainer::Trainer::train`]: the provider's row loss is scaled by `1 / (rows * accum)` so that the
//! `accum` micro-batches of one accumulation group, whose gradients the loop *sums*, add up to
//! the gradient of the mean over all their rows; the loss a micro-batch *reports* is its own mean
//! (`sum / rows`), so the group's loss (the plain mean of its micro-batches') is the per-token mean
//! over the group and does not shrink with `accum`.

use std::borrow::Cow;

use ojas_data::TokenBin;

use super::run_control::{ConsumedPrefix, FoldPart};
use super::trainer::{
    BatchCounts, ConsumedBatch, HostParams, MicroBatchPlan, MicroLoss, Objective, PackedBatchPlan,
    SequenceWork, TrainError,
};

/// One sequence: `tokens` are fed, position `i` of the first `targets.len()` predicts `targets[i]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowBatch {
    /// Index (`index`).
    pub index: u64,
    /// Tokens (`tokens`).
    pub tokens: Vec<u32>,
    /// Targets (`targets`).
    pub targets: Vec<u32>,
}

impl WindowBatch {
    /// A window of `ids` (at least 2): every id is fed and every id but the first is a target, so
    /// the last fed position has no target (`t` ids fed, `t - 1` rows scored).
    pub fn shifted(index: u64, ids: &[u32]) -> Result<Self, TrainError> {
        if ids.len() < 2 {
            return Err(TrainError::Refused(format!(
                "a shifted window needs at least 2 ids, got {}",
                ids.len()
            )));
        }
        Ok(Self {
            index,
            tokens: ids.to_vec(),
            targets: ids[1..].to_vec(),
        })
    }

    /// A window of `t` fed ids and the `t` ids after them as targets, from `ids` of length
    /// `t + 1` (the last id is only a target): `t` ids fed, `t` rows scored.
    pub fn full(index: u64, ids: &[u32]) -> Result<Self, TrainError> {
        if ids.len() < 2 {
            return Err(TrainError::Refused(format!(
                "a window needs at least 2 ids (one fed, one target), got {}",
                ids.len()
            )));
        }
        let t = ids.len() - 1;
        Ok(Self {
            index,
            tokens: ids[..t].to_vec(),
            targets: ids[1..].to_vec(),
        })
    }
}

impl ConsumedBatch for WindowBatch {
    fn index(&self) -> u64 {
        self.index
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        prefix.fold_index_and_u32_slices(self.index, &[&self.tokens, &self.targets]);
        Ok(())
    }
}

/// Next-token cross entropy over a [`WindowBatch`], for a loop whose accumulation group holds
/// `accum` micro-batches (1 for no accumulation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NextToken {
    accum: u32,
    rows: usize,
    shard_digest: Option<String>,
}

impl NextToken {
    /// Creates a new instance.
    pub fn new(accum: u32) -> Result<Self, TrainError> {
        if accum == 0 {
            return Err(TrainError::Refused(
                "an accumulation group holds at least one micro-batch".into(),
            ));
        }
        Ok(Self {
            accum,
            rows: 0,
            shard_digest: None,
        })
    }

    /// Bind the backing token shard's content digest (e.g. SHA-256 hex) into
    /// checkpoints and constant-time resume verification.
    pub fn with_shard_digest(mut self, digest: impl Into<String>) -> Self {
        self.shard_digest = Some(digest.into());
        self
    }

    /// Construct a next-token objective after streaming-validating `bin` against `vocab` via
    /// [`TokenBin::validate_and_sha256`] and binding the resulting SHA-256 hex digest into
    /// checkpoints and constant-time resume verification.
    pub fn from_token_bin(accum: u32, bin: &TokenBin, vocab: usize) -> Result<Self, TrainError> {
        let obj = Self::new(accum)?;
        let digest = bin
            .validate_and_sha256(vocab)
            .map_err(|e| TrainError::Refused(format!("token shard validation failed: {e}")))?;
        Ok(obj.with_shard_digest(digest))
    }

    fn plan_parts(
        &mut self,
        index: u64,
        tokens: Vec<u32>,
        targets: Vec<u32>,
    ) -> Result<MicroBatchPlan, TrainError> {
        let rows = targets.len();
        if rows == 0 || rows > tokens.len() {
            return Err(TrainError::Refused(format!(
                "batch {index}: {rows} targets for {} fed ids",
                tokens.len()
            )));
        }
        let rows_u32 = u32::try_from(rows)
            .map_err(|_| TrainError::Refused(format!("batch {index}: {rows} rows")))?;
        self.rows = rows;
        Ok(MicroBatchPlan {
            sequences: vec![SequenceWork {
                tokens,
                positions: (0..rows_u32).collect(),
                targets,
                hidden_at: Vec::new(),
            }],
            row_scale: 1.0 / (rows as f32 * self.accum as f32),
            counts: BatchCounts::default(),
        })
    }
}

impl Objective for NextToken {
    type Batch = WindowBatch;

    fn run_kind(&self) -> &'static str {
        "ft"
    }

    fn shard_digest(&self) -> Option<&str> {
        self.shard_digest.as_deref()
    }

    fn plan(&mut self, batch: &WindowBatch) -> Result<MicroBatchPlan, TrainError> {
        self.plan_parts(batch.index, batch.tokens.clone(), batch.targets.clone())
    }

    fn plan_owned(&mut self, batch: WindowBatch) -> Result<MicroBatchPlan, TrainError> {
        self.plan_parts(batch.index, batch.tokens, batch.targets)
    }

    fn plan_packed<'b>(
        &mut self,
        batch: &'b WindowBatch,
    ) -> Result<Option<PackedBatchPlan<'b>>, TrainError> {
        let rows = batch.targets.len();
        if rows == 0 || rows > batch.tokens.len() {
            return Err(TrainError::Refused(format!(
                "batch {}: {rows} targets for {} fed ids",
                batch.index,
                batch.tokens.len()
            )));
        }
        // Only full (unshifted) windows have 1-to-1 tokens and targets; shifted windows
        // fall back to `plan`.
        if rows != batch.tokens.len() {
            return Ok(None);
        }
        let rows_u32 = u32::try_from(rows)
            .map_err(|_| TrainError::Refused(format!("batch {}: {rows} rows", batch.index)))?;
        self.rows = rows;
        Ok(Some(PackedBatchPlan {
            tokens: &batch.tokens,
            positions: None,
            targets: Cow::Borrowed(&batch.targets),
            cu_seqlens: Cow::Owned(vec![0, rows_u32]),
            row_scale: 1.0 / (rows as f32 * self.accum as f32),
            counts: BatchCounts {
                supervised_tokens: rows as u64,
                total_positions: rows as u64,
                ..BatchCounts::default()
            },
        }))
    }

    fn hidden_grad(
        &mut self,
        _seq: usize,
        _positions: &[u32],
        _hidden: &[f32],
        _width: usize,
    ) -> Result<Vec<f32>, TrainError> {
        Err(TrainError::Refused(
            "this objective has no outside loss".into(),
        ))
    }

    fn close(&mut self, row_loss_sums: &[f64]) -> Result<MicroLoss, TrainError> {
        if self.rows == 0 {
            return Err(TrainError::Refused("close before plan".into()));
        }
        Ok(MicroLoss {
            total: row_loss_sums.iter().sum::<f64>() / self.rows as f64,
            channels: Vec::new(),
        })
    }

    fn host(&mut self) -> Option<&mut dyn HostParams> {
        None
    }

    fn host_ref(&self) -> Option<&dyn HostParams> {
        None
    }
}

/// Sentinel target id in [`PackedWindowBatch::targets`] marking a position excluded
/// from cross-entropy loss (e.g. an EOS boundary between packed documents).
/// Matches `ojas_data::PACKED_IGNORE_TARGET`.
pub const PACKED_IGNORE_TARGET: u32 = u32::MAX;

/// One packed multi-sequence micro-batch: `tokens` and `targets` have equal length `T_total`
/// and `cu_seqlens` (`[0, ..., T_total]`, length `S + 1`) marks segment boundaries.
/// Positions whose target equals [`PACKED_IGNORE_TARGET`] are fed to the model but excluded
/// from cross-entropy supervision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedWindowBatch {
    /// Zero-based micro-batch index within the epoch.
    pub index: u64,
    /// Concatenated input token ids for all packed segments.
    pub tokens: Vec<u32>,
    /// Concatenated next-token targets aligned with `tokens`.
    pub targets: Vec<u32>,
    /// Cumulative segment boundary offsets (`[0, ..., tokens.len()]`).
    pub cu_seqlens: Vec<u32>,
}

impl ConsumedBatch for PackedWindowBatch {
    fn index(&self) -> u64 {
        self.index
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        prefix.fold_parts(&[
            FoldPart::Bytes(&self.index.to_be_bytes()),
            FoldPart::U32Le(&self.tokens),
            FoldPart::U32Le(&self.targets),
            FoldPart::U32Le(&self.cu_seqlens),
        ]);
        Ok(())
    }
}

/// Next-token cross entropy over a [`PackedWindowBatch`]. Borrows `tokens`, `targets`, and
/// `cu_seqlens` directly in [`Objective::plan_packed`] (zero heap allocations) when the
/// provider supports packed execution, and splits into per-segment [`SequenceWork`] otherwise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedNextToken {
    accum: u32,
    rows: usize,
    shard_digest: Option<String>,
}

impl PackedNextToken {
    /// Construct a packed next-token objective over `accum` micro-batches per optimizer step.
    pub fn new(accum: u32) -> Result<Self, TrainError> {
        if accum == 0 {
            return Err(TrainError::Refused(
                "an accumulation group holds at least one micro-batch".into(),
            ));
        }
        Ok(Self {
            accum,
            rows: 0,
            shard_digest: None,
        })
    }

    /// Bind the backing token shard's content digest (e.g. SHA-256 hex) into
    /// checkpoints and constant-time resume verification.
    pub fn with_shard_digest(mut self, digest: impl Into<String>) -> Self {
        self.shard_digest = Some(digest.into());
        self
    }

    /// Construct a packed next-token objective after streaming-validating `bin` against `vocab`
    /// via [`TokenBin::validate_and_sha256`] and binding the resulting SHA-256 hex digest into
    /// checkpoints and constant-time resume verification.
    pub fn from_token_bin(accum: u32, bin: &TokenBin, vocab: usize) -> Result<Self, TrainError> {
        let obj = Self::new(accum)?;
        let digest = bin
            .validate_and_sha256(vocab)
            .map_err(|e| TrainError::Refused(format!("token shard validation failed: {e}")))?;
        Ok(obj.with_shard_digest(digest))
    }

    fn validate_packed(batch: &PackedWindowBatch) -> Result<(usize, usize), TrainError> {
        let total = batch.tokens.len();
        if total == 0 || batch.targets.len() != total {
            return Err(TrainError::Refused(format!(
                "packed batch {}: {} tokens vs {} targets",
                batch.index,
                total,
                batch.targets.len()
            )));
        }
        if batch.cu_seqlens.len() < 2
            || batch.cu_seqlens[0] != 0
            || *batch.cu_seqlens.last().unwrap() as usize != total
        {
            return Err(TrainError::Refused(format!(
                "packed batch {}: invalid cu_seqlens {:?} for {total} tokens",
                batch.index, batch.cu_seqlens
            )));
        }
        for w in batch.cu_seqlens.windows(2) {
            if w[1] <= w[0] {
                return Err(TrainError::Refused(format!(
                    "packed batch {}: cu_seqlens must be strictly increasing, got {:?}",
                    batch.index, batch.cu_seqlens
                )));
            }
        }
        let supervised = batch
            .targets
            .iter()
            .filter(|&&t| t != PACKED_IGNORE_TARGET)
            .count();
        if supervised == 0 {
            return Err(TrainError::Refused(format!(
                "packed batch {}: all {total} targets are masked (0 supervised tokens)",
                batch.index
            )));
        }
        Ok((total, supervised))
    }
}

impl Objective for PackedNextToken {
    type Batch = PackedWindowBatch;

    fn run_kind(&self) -> &'static str {
        "ft"
    }

    fn shard_digest(&self) -> Option<&str> {
        self.shard_digest.as_deref()
    }

    fn plan(&mut self, batch: &PackedWindowBatch) -> Result<MicroBatchPlan, TrainError> {
        let (total, supervised) = Self::validate_packed(batch)?;
        self.rows = supervised;
        let mut sequences = Vec::with_capacity(batch.cu_seqlens.len() - 1);
        for w in batch.cu_seqlens.windows(2) {
            let start = w[0] as usize;
            let end = w[1] as usize;
            let len = end - start;
            let len_u32 = u32::try_from(len).map_err(|_| {
                TrainError::Refused(format!(
                    "packed batch {}: segment length {len}",
                    batch.index
                ))
            })?;
            let seg_targets = &batch.targets[start..end];
            let (positions, targets) = if supervised == total {
                ((0..len_u32).collect(), seg_targets.to_vec())
            } else {
                let mut pos = Vec::with_capacity(len);
                let mut tgt = Vec::with_capacity(len);
                for (i, &t) in seg_targets.iter().enumerate() {
                    if t != PACKED_IGNORE_TARGET {
                        pos.push(i as u32);
                        tgt.push(t);
                    }
                }
                (pos, tgt)
            };
            sequences.push(SequenceWork {
                tokens: batch.tokens[start..end].to_vec(),
                positions,
                targets,
                hidden_at: Vec::new(),
            });
        }
        Ok(MicroBatchPlan {
            sequences,
            row_scale: 1.0 / (supervised as f32 * self.accum as f32),
            counts: BatchCounts {
                supervised_tokens: supervised as u64,
                total_positions: total as u64,
                ..BatchCounts::default()
            },
        })
    }

    fn plan_packed<'b>(
        &mut self,
        batch: &'b PackedWindowBatch,
    ) -> Result<Option<PackedBatchPlan<'b>>, TrainError> {
        let (total, supervised) = Self::validate_packed(batch)?;
        self.rows = supervised;
        let (positions, targets) = if supervised == total {
            (None, Cow::Borrowed(batch.targets.as_slice()))
        } else {
            let mut pos = Vec::with_capacity(supervised);
            let mut tgt = Vec::with_capacity(supervised);
            for (i, &t) in batch.targets.iter().enumerate() {
                if t != PACKED_IGNORE_TARGET {
                    let pos_u32 = u32::try_from(i).map_err(|_| {
                        TrainError::Refused(format!(
                            "packed batch {}: position {i} overflows u32",
                            batch.index
                        ))
                    })?;
                    pos.push(pos_u32);
                    tgt.push(t);
                }
            }
            (Some(pos), Cow::Owned(tgt))
        };
        Ok(Some(PackedBatchPlan {
            tokens: &batch.tokens,
            positions,
            targets,
            cu_seqlens: Cow::Borrowed(&batch.cu_seqlens),
            row_scale: 1.0 / (supervised as f32 * self.accum as f32),
            counts: BatchCounts {
                supervised_tokens: supervised as u64,
                total_positions: total as u64,
                ..BatchCounts::default()
            },
        }))
    }

    fn hidden_grad(
        &mut self,
        _seq: usize,
        _positions: &[u32],
        _hidden: &[f32],
        _width: usize,
    ) -> Result<Vec<f32>, TrainError> {
        Err(TrainError::Refused(
            "this objective has no outside loss".into(),
        ))
    }

    fn close(&mut self, row_loss_sums: &[f64]) -> Result<MicroLoss, TrainError> {
        if self.rows == 0 {
            return Err(TrainError::Refused("close before plan".into()));
        }
        Ok(MicroLoss {
            total: row_loss_sums.iter().sum::<f64>() / self.rows as f64,
            channels: Vec::new(),
        })
    }

    fn host(&mut self) -> Option<&mut dyn HostParams> {
        None
    }

    fn host_ref(&self) -> Option<&dyn HostParams> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_feeds_t_and_scores_t_while_shifted_scores_one_fewer() {
        let ids = [5u32, 6, 7, 8, 9];
        let f = WindowBatch::full(0, &ids).unwrap();
        assert_eq!((f.tokens.len(), f.targets.len()), (4, 4));
        assert_eq!(f.targets, vec![6, 7, 8, 9]);
        let s = WindowBatch::shifted(0, &ids).unwrap();
        assert_eq!((s.tokens.len(), s.targets.len()), (5, 4));
        assert!(WindowBatch::full(0, &[1]).is_err());
        assert!(WindowBatch::shifted(0, &[]).is_err());
    }

    #[test]
    fn row_scale_divides_by_the_group_and_the_reported_loss_does_not() {
        let b = WindowBatch::full(3, &[1, 2, 3, 4, 5]).unwrap();
        let mut one = NextToken::new(1).unwrap();
        let mut four = NextToken::new(4).unwrap();
        let p1 = one.plan(&b).unwrap();
        let p4 = four.plan(&b).unwrap();
        assert_eq!(p1.row_scale, 0.25);
        assert_eq!(p4.row_scale, 0.0625);
        let sums = [8.0f64];
        assert_eq!(one.close(&sums).unwrap().total, 2.0);
        assert_eq!(four.close(&sums).unwrap().total, 2.0);
        assert!(NextToken::new(0).is_err());
    }

    #[test]
    fn a_target_count_past_the_fed_ids_or_none_is_refused() {
        let mut o = NextToken::new(1).unwrap();
        let none = WindowBatch {
            index: 0,
            tokens: vec![1, 2],
            targets: vec![],
        };
        assert!(o.plan(&none).is_err());
        let over = WindowBatch {
            index: 0,
            tokens: vec![1],
            targets: vec![2, 3],
        };
        assert!(o.plan(&over).is_err());
        assert!(o.close(&[1.0]).is_err());
    }

    #[test]
    fn the_digest_sees_the_targets_not_only_the_tokens() {
        let a = WindowBatch {
            index: 1,
            tokens: vec![1, 2, 3],
            targets: vec![2, 3, 4],
        };
        let mut b = a.clone();
        b.targets[2] = 5;
        let (mut pa, mut pb) = (ConsumedPrefix::new(), ConsumedPrefix::new());
        a.fold_into(&mut pa).unwrap();
        b.fold_into(&mut pb).unwrap();
        assert_ne!(pa.hexdigest(), pb.hexdigest());
    }

    #[test]
    fn packed_next_token_with_shard_digest_returns_configured_digest() {
        let plain = PackedNextToken::new(1).unwrap();
        assert_eq!(plain.shard_digest(), None);

        let digest = "ab".repeat(32);
        let bound = PackedNextToken::new(2)
            .unwrap()
            .with_shard_digest(digest.clone());
        assert_eq!(bound.shard_digest(), Some(digest.as_str()));
    }

    #[test]
    fn from_token_bin_validates_vocab_and_binds_sha256() {
        let good = TokenBin::from_u32(vec![0, 1, 2, 15]);
        let expected = good.validate_and_sha256(16).unwrap();

        let next = NextToken::from_token_bin(1, &good, 16).unwrap();
        assert_eq!(next.shard_digest(), Some(expected.as_str()));

        let packed = PackedNextToken::from_token_bin(1, &good, 16).unwrap();
        assert_eq!(packed.shard_digest(), Some(expected.as_str()));

        let bad = TokenBin::from_u32(vec![0, 1, 16, 2]);
        let err_next = NextToken::from_token_bin(1, &bad, 16).unwrap_err();
        assert!(matches!(err_next, TrainError::Refused(_)));
        assert!(err_next.to_string().contains("token 16 at index 2"));

        let err_packed = PackedNextToken::from_token_bin(1, &bad, 16).unwrap_err();
        assert!(matches!(err_packed, TrainError::Refused(_)));
        assert!(err_packed.to_string().contains("token 16 at index 2"));
    }
}
