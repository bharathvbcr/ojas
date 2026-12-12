//! The plain language-model objective: next-token cross entropy over a window of ids, no loss
//! outside the model and no host parameters.
//!
//! [`WindowBatch`] is one micro-batch (one sequence): the ids the model is fed and the id each of
//! the first `targets.len()` positions must predict. [`NextToken`] plans it for
//! [`super::trainer::train`]: the provider's row loss is scaled by `1 / (rows * accum)` so that the
//! `accum` micro-batches of one accumulation group, whose gradients the loop *sums*, add up to
//! the gradient of the mean over all their rows; the loss a micro-batch *reports* is its own mean
//! (`sum / rows`), so the group's loss (the plain mean of its micro-batches') is the per-token mean
//! over the group and does not shrink with `accum`.

use super::run_control::{ConsumedPrefix, FoldPart};
use super::trainer::{
    BatchCounts, ConsumedBatch, HostParams, MicroBatchPlan, MicroLoss, Objective, SequenceWork,
    TrainError,
};

/// One sequence: `tokens` are fed, position `i` of the first `targets.len()` predicts `targets[i]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowBatch {
    pub index: u64,
    pub tokens: Vec<u32>,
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

    /// Like [`Self::full`], reusing the caller's owned `ids` buffer for `tokens` so only
    /// `targets` is allocated.
    pub fn from_owned_full(index: u64, mut ids: Vec<u32>) -> Result<Self, TrainError> {
        if ids.len() < 2 {
            return Err(TrainError::Refused(format!(
                "a window needs at least 2 ids (one fed, one target), got {}",
                ids.len()
            )));
        }
        let targets = ids[1..].to_vec();
        ids.pop();
        Ok(Self {
            index,
            tokens: ids,
            targets,
        })
    }

    /// Construct a batch directly from pre-built `tokens` and `targets` without cloning either.
    pub fn from_parts(index: u64, tokens: Vec<u32>, targets: Vec<u32>) -> Result<Self, TrainError> {
        if targets.is_empty() || targets.len() > tokens.len() {
            return Err(TrainError::Refused(format!(
                "batch {index}: {} targets for {} fed ids",
                targets.len(),
                tokens.len()
            )));
        }
        Ok(Self {
            index,
            tokens,
            targets,
        })
    }
}

impl ConsumedBatch for WindowBatch {
    fn index(&self) -> u64 {
        self.index
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        prefix.fold_parts(&[
            FoldPart::Bytes(&self.index.to_be_bytes()),
            FoldPart::U32Le(&self.tokens),
            FoldPart::U32Le(&self.targets),
        ]);
        Ok(())
    }
}

/// Next-token cross entropy over a [`WindowBatch`], for a loop whose accumulation group holds
/// `accum` micro-batches (1 for no accumulation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NextToken {
    accum: u32,
    rows: usize,
}

impl NextToken {
    pub fn new(accum: u32) -> Result<Self, TrainError> {
        if accum == 0 {
            return Err(TrainError::Refused(
                "an accumulation group holds at least one micro-batch".into(),
            ));
        }
        Ok(Self { accum, rows: 0 })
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

    fn plan(&mut self, batch: &WindowBatch) -> Result<MicroBatchPlan, TrainError> {
        self.plan_parts(batch.index, batch.tokens.clone(), batch.targets.clone())
    }

    fn plan_owned(&mut self, batch: WindowBatch) -> Result<MicroBatchPlan, TrainError> {
        self.plan_parts(batch.index, batch.tokens, batch.targets)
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
    fn from_owned_full_plan_owned_and_streaming_fold_match_reference() {
        let ids: Vec<u32> = (0..600).map(|i| i * 3 + 7).collect();
        let by_ref = WindowBatch::full(42, &ids).unwrap();
        let owned = WindowBatch::from_owned_full(42, ids.clone()).unwrap();
        assert_eq!(by_ref, owned);

        // ConsumedPrefix::fold_parts must match ConsumedPrefix::fold bit-for-bit.
        let mut via_parts = ConsumedPrefix::new();
        owned.fold_into(&mut via_parts).unwrap();
        let tok_bytes: Vec<u8> = by_ref.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let tgt_bytes: Vec<u8> = by_ref
            .targets
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        let mut via_bytes = ConsumedPrefix::new();
        via_bytes.fold(&[&42u64.to_be_bytes(), &tok_bytes, &tgt_bytes]);
        assert_eq!(via_parts.hexdigest(), via_bytes.hexdigest());
        assert_eq!(via_parts.n_folded(), via_bytes.n_folded());

        // NextToken::plan_owned must match NextToken::plan identically.
        let mut o_ref = NextToken::new(4).unwrap();
        let mut o_own = NextToken::new(4).unwrap();
        let p_ref = o_ref.plan(&by_ref).unwrap();
        let p_own = o_own.plan_owned(owned).unwrap();
        assert_eq!(p_ref, p_own);
    }
}
