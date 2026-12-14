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

use ojas_core::DataCursor;

use super::run_control::{ConsumedPrefix, FoldPart};
use super::trainer::{
    BatchCounts, ConsumedBatch, HostParams, MicroBatchPlan, MicroLoss, Objective, SequenceWork,
    TrainError,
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
    /// Construct from owned `tokens` and `targets` vectors without cloning.
    pub fn from_vecs(index: u64, tokens: Vec<u32>, targets: Vec<u32>) -> Result<Self, TrainError> {
        if tokens.is_empty() || targets.is_empty() || targets.len() > tokens.len() {
            return Err(TrainError::Refused(format!(
                "window {index}: {} targets for {} fed ids",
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
        prefix.fold_stream(&[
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
    /// Creates a new instance.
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

/// A multi-sequence micro-batch of equal-length [`WindowBatch`]es executed on one batched tape
/// via [`crate::lappi::step::StepProvider::accumulate_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedWindowBatch {
    /// Monotonically increasing batch index within the epoch.
    pub index: u64,
    /// Equal-length token windows belonging to this micro-batch.
    pub windows: Vec<WindowBatch>,
    /// Optional deterministic data cursor immediately after this micro-batch.
    pub cursor: Option<DataCursor>,
}

impl ConsumedBatch for BatchedWindowBatch {
    fn index(&self) -> u64 {
        self.index
    }

    fn fold_into(&self, prefix: &mut ConsumedPrefix) -> Result<(), TrainError> {
        let mut parts: Vec<FoldPart<'_>> = Vec::with_capacity(1 + 2 * self.windows.len());
        let idx_bytes = self.index.to_be_bytes();
        parts.push(FoldPart::Bytes(&idx_bytes));
        for w in &self.windows {
            parts.push(FoldPart::U32Le(&w.tokens));
            parts.push(FoldPart::U32Le(&w.targets));
        }
        prefix.fold_stream(&parts);
        Ok(())
    }

    fn data_cursor(&self) -> Option<DataCursor> {
        self.cursor
    }
}

/// Next-token cross entropy over a [`BatchedWindowBatch`] (`B >= 1` equal-length sequences per
/// micro-batch, `accum` micro-batches per optimizer step).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchedNextToken {
    accum: u32,
    rows: usize,
}

impl BatchedNextToken {
    /// Constructs a batched next-token objective for `accum` micro-batches per optimizer step.
    pub fn new(accum: u32) -> Result<Self, TrainError> {
        if accum == 0 {
            return Err(TrainError::Refused(
                "an accumulation group holds at least one micro-batch".into(),
            ));
        }
        Ok(Self { accum, rows: 0 })
    }

    fn plan_windows(
        &mut self,
        index: u64,
        windows: Vec<WindowBatch>,
    ) -> Result<MicroBatchPlan, TrainError> {
        if windows.is_empty() {
            return Err(TrainError::Refused(format!(
                "batch {index}: batched micro-batch has no sequences"
            )));
        }
        let seq_len = windows[0].tokens.len();
        let mut total_rows = 0usize;
        let mut sequences = Vec::with_capacity(windows.len());
        for (i, w) in windows.into_iter().enumerate() {
            let rows = w.targets.len();
            if rows == 0 || rows > w.tokens.len() {
                return Err(TrainError::Refused(format!(
                    "batch {index} seq {i}: {rows} targets for {} fed ids",
                    w.tokens.len()
                )));
            }
            if w.tokens.len() != seq_len {
                return Err(TrainError::Refused(format!(
                    "batch {index} seq {i}: length {} != {seq_len}",
                    w.tokens.len()
                )));
            }
            let rows_u32 = u32::try_from(rows)
                .map_err(|_| TrainError::Refused(format!("batch {index} seq {i}: {rows} rows")))?;
            total_rows = total_rows.checked_add(rows).ok_or_else(|| {
                TrainError::Refused(format!("batch {index}: total rows overflow"))
            })?;
            sequences.push(SequenceWork {
                tokens: w.tokens,
                positions: (0..rows_u32).collect(),
                targets: w.targets,
                hidden_at: Vec::new(),
            });
        }
        self.rows = total_rows;
        Ok(MicroBatchPlan {
            sequences,
            row_scale: 1.0 / (total_rows as f32 * self.accum as f32),
            counts: BatchCounts::default(),
        })
    }
}

impl Objective for BatchedNextToken {
    type Batch = BatchedWindowBatch;

    fn run_kind(&self) -> &'static str {
        "ft"
    }

    fn plan(&mut self, batch: &BatchedWindowBatch) -> Result<MicroBatchPlan, TrainError> {
        self.plan_windows(batch.index, batch.windows.clone())
    }

    fn plan_owned(&mut self, batch: BatchedWindowBatch) -> Result<MicroBatchPlan, TrainError> {
        self.plan_windows(batch.index, batch.windows)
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
}
