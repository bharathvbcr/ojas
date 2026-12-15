//! Shared stateless logit readback, device selection, and `HostTraffic`
//! helpers for device-resident decoders ([`crate::DeviceDecoder`] and
//! [`crate::Qwen35Decoder`]).

use ojas_core::{Backend, DType, OjasError, Tensor};

use crate::decode::check_token;
use crate::device::HostTraffic;
use crate::sample::{leading_candidates, ranked_candidates};

/// Fold that copies a lent `[1, vocab]` F32 logits row into a vector the
/// caller pre-reserved, so the fold allocates nothing on the thread it runs
/// on. A window longer than the reservation is refused rather than grown.
struct CopyOut {
    op: &'static str,
    row: Vec<f32>,
}

impl ojas_core::HostFold for CopyOut {
    fn fold(&mut self, _: usize, window: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSlice::F32(v) = window else {
            return Err(OjasError::Dtype {
                op: self.op,
                expected: DType::F32,
                got: window.dtype(),
            });
        };
        if v.len() > self.row.capacity() - self.row.len() {
            return Err(OjasError::Shape {
                op: self.op,
                detail: format!("{} logits for a row of {}", v.len(), self.row.capacity()),
            });
        }
        self.row.extend_from_slice(v);
        Ok(())
    }
}

/// Fold for `forward_top` with `k > 1`: ranks the lent `[1, vocab]` F32 row
/// in place via [`ranked_candidates`], with its refusals.
struct Ranked {
    op: &'static str,
    k: usize,
    ranked: Vec<(u32, f32)>,
}

impl ojas_core::HostFold for Ranked {
    fn fold(&mut self, _: usize, window: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSlice::F32(row) = window else {
            return Err(OjasError::Dtype {
                op: self.op,
                expected: DType::F32,
                got: window.dtype(),
            });
        };
        self.ranked = ranked_candidates(row, Some(self.k))?;
        Ok(())
    }
}

/// Copy the lent F32 window of `t` into `reserved` (already sized by the
/// caller, never grown here) and return it. The caller counts the transfer
/// and syncs; `op` names the caller in a dtype or length refusal.
pub(crate) fn copy_out<B: Backend>(
    backend: &B,
    op: &'static str,
    t: &Tensor,
    reserved: Vec<f32>,
) -> Result<Vec<f32>, OjasError> {
    let (CopyOut { row, .. }, _) = ojas_core::lend(backend, &[t], CopyOut { op, row: reserved })?;
    Ok(row)
}

/// `t` on the host: a device tensor is downloaded and counted as a readback;
/// a host tensor is shared as it is.
pub(crate) fn read_back<B: Backend>(
    backend: &B,
    traffic: &mut HostTraffic,
    t: &Tensor,
) -> Result<Tensor, OjasError> {
    if t.device().is_none() {
        return Ok(t.clone());
    }
    traffic.readback(t)?;
    backend.download(t)
}

/// Read back the `[1, vocab]` logits row into a pre-reserved host `Vec<f32>`,
/// counting the transfer in `traffic`, syncing `backend`, and checking the
/// returned length against `vocab`.
pub(crate) fn readback_logits<B: Backend>(
    backend: &B,
    traffic: &mut HostTraffic,
    logits: &Tensor,
    vocab: usize,
    forward_op: &'static str,
) -> Result<Vec<f32>, OjasError> {
    traffic.readback(logits)?;
    let mut row = Vec::new();
    row.try_reserve_exact(vocab)
        .map_err(|_| OjasError::CapacityExceeded {
            requested: (vocab * 4) as u64,
            cap: 0,
            live: 0,
        })?;
    let (CopyOut { row, .. }, _) = ojas_core::lend(
        backend,
        &[logits],
        CopyOut {
            op: forward_op,
            row,
        },
    )?;
    backend.sync()?;
    if row.len() != vocab {
        return Err(OjasError::Shape {
            op: forward_op,
            detail: format!("{} logits for vocab {vocab}", row.len()),
        });
    }
    Ok(row)
}

/// Select the greedy argmax token on `backend`, read back its 4-byte ID,
/// sync `backend`, validate the token against `vocab`, and return both the
/// validated ID and its device tensor for pending reuse.
pub(crate) fn readback_greedy<B: Backend>(
    backend: &B,
    traffic: &mut HostTraffic,
    logits: &Tensor,
    vocab: usize,
    forward_op: &'static str,
) -> Result<(u32, Tensor), OjasError> {
    let next = backend.argmax_rows(logits)?;
    let host = read_back(backend, traffic, &next)?;
    backend.sync()?;
    let id = match host.u32_slice()? {
        &[id] => id,
        other => {
            return Err(OjasError::Shape {
                op: forward_op,
                detail: format!("argmax_rows returned {} ids for one row", other.len()),
            })
        }
    };
    check_token(forward_op, id, vocab)?;
    Ok((id, next))
}

/// Select the `k` finite `(id, logit)` leaders ranked by `(logit desc, id
/// asc)`. For `k == 1`, selects on device via `topk_rows` and returns the
/// device ID tensor for pending reuse; for `k > 1`, ranks the lent row in
/// place via [`ojas_core::lend`]. Syncs `backend` and validates every
/// returned token ID against `vocab`.
#[allow(clippy::type_complexity)]
pub(crate) fn readback_top<B: Backend>(
    backend: &B,
    traffic: &mut HostTraffic,
    logits: &Tensor,
    vocab: usize,
    k: usize,
    forward_op: &'static str,
    top_op: &'static str,
) -> Result<(Vec<(u32, f32)>, Option<Tensor>), OjasError> {
    let (leaders, kept) = if k == 1 {
        let (values, ids) = backend.topk_rows(logits, 1)?;
        let host_values = read_back(backend, traffic, &values)?;
        let host_ids = read_back(backend, traffic, &ids)?;
        backend.sync()?;
        let leaders = leading_candidates(&host_values.to_f32_vec()?, host_ids.u32_slice()?)?;
        (leaders, Some(ids))
    } else {
        // Ranked where the row is lent: no copy of the row is made.
        if logits.device().is_some() {
            traffic.readback(logits)?;
        }
        let fold = Ranked {
            op: top_op,
            k,
            ranked: Vec::new(),
        };
        let (Ranked { ranked, .. }, _) = ojas_core::lend(backend, &[logits], fold)?;
        backend.sync()?;
        (ranked, None)
    };
    for &(id, _) in &leaders {
        check_token(forward_op, id, vocab)?;
    }
    Ok((leaders, kept))
}

#[cfg(test)]
mod tests {
    use ojas_core::{HostFold, HostSlice};

    use super::*;

    #[test]
    fn copy_out_reports_configured_op_on_dtype_and_shape_errors() {
        let mut fold = CopyOut {
            op: "Custom::forward",
            row: Vec::with_capacity(2),
        };
        let err = fold.fold(0, HostSlice::U32(&[1, 2])).unwrap_err();
        assert!(matches!(
            err,
            OjasError::Dtype {
                op: "Custom::forward",
                expected: DType::F32,
                got: DType::U32,
            }
        ));

        let err = fold.fold(0, HostSlice::F32(&[1.0, 2.0, 3.0])).unwrap_err();
        assert!(matches!(
            err,
            OjasError::Shape {
                op: "Custom::forward",
                ..
            }
        ));
    }

    #[test]
    fn ranked_reports_configured_op_on_dtype_error() {
        let mut fold = Ranked {
            op: "Custom::forward_top",
            k: 2,
            ranked: Vec::new(),
        };
        let err = fold.fold(0, HostSlice::U32(&[1, 2])).unwrap_err();
        assert!(matches!(
            err,
            OjasError::Dtype {
                op: "Custom::forward_top",
                expected: DType::F32,
                got: DType::U32,
            }
        ));
    }
}
