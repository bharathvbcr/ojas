//! Backend-agnostic asynchronous host snapshots of device tensors.
//!
//! A training loop that overlaps checkpointing with the next forward/backward
//! pass asks the backend for a [`SnapshotHandle`] through
//! [`BackendCore::snapshot_async`]. A device backend with a dedicated copy
//! stream (such as CUDA) enqueues non-blocking device-to-host copies into
//! pinned host staging memory and returns immediately; the background
//! checkpoint thread later calls [`SnapshotHandle::wait`] to await completion
//! and stream the host slices directly to disk.
//!
//! Non-CUDA backends inherit [`snapshot_by_download`], which downloads each
//! tensor synchronously and wraps the materialized host vectors in a ready
//! [`SnapshotHandle`].
//!
//! Dropping an un-waited [`SnapshotHandle`] (for example on an error path)
//! must release all staging resources and [`crate::Budget`] reservations
//! deterministically.

use std::fmt;

use crate::backend::BackendCore;
use crate::{DType, OjasError, Tensor};

const OP: &str = "snapshot_async";

/// A completed host-resident snapshot whose `f32` tensor slices can be read
/// directly (for example straight from pinned staging memory) without an extra
/// host copy.
///
/// Dropping a [`ReadySnapshot`] releases any underlying staging buffers and
/// [`crate::Budget`] reservations.
pub trait ReadySnapshot: Send {
    /// Number of tensors captured in this snapshot.
    fn len(&self) -> usize;

    /// `true` when the snapshot captured zero tensors.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow tensor `index` as a contiguous `f32` slice.
    fn as_f32_slice(&self, index: usize) -> Result<&[f32], OjasError>;
}

/// An in-flight (or already materialized) asynchronous host snapshot.
///
/// Must be `Send` so callers can move a [`SnapshotHandle`] onto a background
/// checkpoint thread.
pub trait HostSnapshot: Send {
    /// Wait for any in-flight device-to-host transfers to complete (with a
    /// bounded timeout on device backends) and yield a [`ReadySnapshot`] guard
    /// over the host-resident `f32` slices.
    fn wait(self: Box<Self>) -> Result<Box<dyn ReadySnapshot>, OjasError>;
}

/// Backend-agnostic handle to an asynchronous host snapshot of `f32` tensors.
pub struct SnapshotHandle {
    inner: Box<dyn HostSnapshot>,
}

impl SnapshotHandle {
    /// Wrap a backend-specific [`HostSnapshot`] implementation.
    pub fn new(inner: Box<dyn HostSnapshot>) -> Self {
        Self { inner }
    }

    /// Wrap already-materialized host `f32` vectors as a ready snapshot.
    pub fn ready(tensors: Vec<Vec<f32>>) -> Self {
        Self {
            inner: Box::new(SyncSnapshot { tensors }),
        }
    }

    /// Wait for the snapshot transfer to complete and return a [`ReadySnapshot`]
    /// guard borrowing the host-resident `f32` slices.
    pub fn wait(self) -> Result<Box<dyn ReadySnapshot>, OjasError> {
        self.inner.wait()
    }

    /// Wait for the snapshot transfer to complete and collect each tensor's
    /// `f32` values into owned `Vec<f32>`s.
    pub fn wait_f32(self) -> Result<Vec<Vec<f32>>, OjasError> {
        let ready = self.wait()?;
        let mut out = Vec::with_capacity(ready.len());
        for i in 0..ready.len() {
            out.push(ready.as_f32_slice(i)?.to_vec());
        }
        Ok(out)
    }
}

impl fmt::Debug for SnapshotHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnapshotHandle").finish_non_exhaustive()
    }
}

struct SyncSnapshot {
    tensors: Vec<Vec<f32>>,
}

impl HostSnapshot for SyncSnapshot {
    fn wait(self: Box<Self>) -> Result<Box<dyn ReadySnapshot>, OjasError> {
        Ok(Box::new(SyncReadySnapshot {
            tensors: self.tensors,
        }))
    }
}

struct SyncReadySnapshot {
    tensors: Vec<Vec<f32>>,
}

impl ReadySnapshot for SyncReadySnapshot {
    fn len(&self) -> usize {
        self.tensors.len()
    }

    fn as_f32_slice(&self, index: usize) -> Result<&[f32], OjasError> {
        self.tensors
            .get(index)
            .map(Vec::as_slice)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "snapshot tensor index {index} out of range for {} tensors",
                    self.tensors.len()
                ),
            })
    }
}

/// Validate that every tensor in `tensors` is a contiguous `F32` tensor.
pub fn validate_snapshot_tensors(tensors: &[&Tensor]) -> Result<(), OjasError> {
    for (index, t) in tensors.iter().enumerate() {
        if t.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: OP,
                expected: DType::F32,
                got: t.dtype(),
            });
        }
        if !t.is_contiguous()? {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "tensor {index} is a strided view; a snapshot requires contiguous tensors"
                ),
            });
        }
    }
    Ok(())
}

/// Default synchronous fallback for [`BackendCore::snapshot_async`]: validates
/// contiguity and `F32` dtype, then downloads each tensor via
/// [`BackendCore::download`].
pub fn snapshot_by_download<B: BackendCore + ?Sized>(
    b: &B,
    tensors: &[&Tensor],
) -> Result<SnapshotHandle, OjasError> {
    validate_snapshot_tensors(tensors)?;
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        let host = b.download(t)?;
        out.push(host.to_f32_vec()?);
    }
    Ok(SnapshotHandle::ready(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendId;
    use crate::Budget;

    struct HostOnly {
        budget: Budget,
    }

    impl BackendCore for HostOnly {
        fn id(&self) -> BackendId {
            BackendId::Cpu
        }

        fn budget(&self) -> &Budget {
            &self.budget
        }
    }

    #[test]
    fn snapshot_by_download_round_trips_on_background_thread() {
        let backend = HostOnly {
            budget: Budget::new(1 << 20),
        };
        let a = Tensor::from_f32(&[1.0, -2.5, 3.25], &[3], backend.budget()).unwrap();
        let b = Tensor::from_f32(&[4.0, 5.0], &[1, 2], backend.budget()).unwrap();
        let handle = backend.snapshot_async(&[&a, &b]).unwrap();
        let joined = std::thread::spawn(move || {
            let ready = handle.wait().unwrap();
            assert_eq!(ready.len(), 2);
            assert!(!ready.is_empty());
            let s0 = ready.as_f32_slice(0).unwrap().to_vec();
            let s1 = ready.as_f32_slice(1).unwrap().to_vec();
            assert!(ready.as_f32_slice(2).is_err());
            (s0, s1)
        })
        .join()
        .unwrap();
        assert_eq!(joined.0, vec![1.0, -2.5, 3.25]);
        assert_eq!(joined.1, vec![4.0, 5.0]);
    }

    #[test]
    fn snapshot_refuses_non_f32_and_strided_tensors() {
        let backend = HostOnly {
            budget: Budget::new(1 << 20),
        };
        let ids = Tensor::from_u32(&[1, 2], &[2], backend.budget()).unwrap();
        assert!(matches!(
            backend.snapshot_async(&[&ids]),
            Err(OjasError::Dtype {
                op: "snapshot_async",
                expected: DType::F32,
                got: DType::U32,
            })
        ));
        let mat = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], backend.budget()).unwrap();
        let strided = mat.narrow(0, &[2], &[2]).unwrap();
        assert!(matches!(
            backend.snapshot_async(&[&strided]),
            Err(OjasError::Shape {
                op: "snapshot_async",
                ..
            })
        ));
    }
}
