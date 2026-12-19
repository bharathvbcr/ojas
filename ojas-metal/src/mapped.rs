//! Zero-copy unified-memory adapters bridging `tessl::shared_buf::SharedBuf`
//! and `tessl::HostFence` to `ojas_core`'s [`Timeline`], [`DeviceBuffer`],
//! [`MappedBuffer`], [`HostLease`], and [`HostLeaseMut`] traits.

use std::any::Any;
use std::fmt;

use ojas_core::{
    BackendId, DeviceBuffer, FenceError, HostLease, HostLeaseMut, MappedBuffer, OjasError, Timeline,
};
use tessl::runtime::host_fence::HostFence;
use tessl::shared_buf::{HostAccessError, SharedBuf, SharedHostReadLease, SharedHostWriteLease};
use tessl::GpuRuntime;

/// Maps a `tessl::shared_buf::HostAccessError` into a typed [`FenceError`].
pub fn map_host_access_error(e: HostAccessError, stamp: u64, fence: &HostFence) -> FenceError {
    match e {
        HostAccessError::NotSubmitted { needed, submitted } => FenceError::NotSubmitted {
            value: needed,
            submitted,
        },
        HostAccessError::Busy(detail) => FenceError::Busy { detail },
        HostAccessError::Runtime(why) => {
            if GpuRuntime::is_event_wait_timeout(&why) {
                FenceError::TimedOut {
                    value: stamp,
                    completed: fence.checked_value().unwrap_or(0),
                    waited_ms: fence.wait_budget_ms(),
                }
            } else if why.contains("poisoned") || why.contains("DeviceLost") {
                FenceError::Poisoned
            } else if why.contains("timeout") || why.contains("exceeded") {
                FenceError::TimedOut {
                    value: stamp,
                    completed: fence.checked_value().unwrap_or(0),
                    waited_ms: fence.wait_budget_ms(),
                }
            } else {
                FenceError::Refused(OjasError::Backend {
                    id: BackendId::Metal,
                    detail: why,
                })
            }
        }
    }
}

/// [`Timeline`] adapter over `tessl`'s [`HostFence`].
#[derive(Clone, Debug)]
pub struct MetalTimeline {
    fence: HostFence,
}

impl MetalTimeline {
    /// Wraps a `tessl` [`HostFence`] as an `ojas_core::Timeline`.
    pub fn new(fence: HostFence) -> Self {
        Self { fence }
    }

    /// Returns the underlying `tessl` [`HostFence`].
    pub fn inner(&self) -> &HostFence {
        &self.fence
    }
}

impl Timeline for MetalTimeline {
    fn submitted(&self) -> Result<u64, FenceError> {
        if self.fence.ensure_not_poisoned().is_err() {
            return Err(FenceError::Poisoned);
        }
        Ok(self.fence.submitted())
    }

    fn completed(&self) -> Result<u64, FenceError> {
        if self.fence.ensure_not_poisoned().is_err() {
            return Err(FenceError::Poisoned);
        }
        self.fence.checked_value().map_err(|_| FenceError::Poisoned)
    }

    fn current_value(&self) -> u64 {
        self.fence.checked_value().unwrap_or(0)
    }

    fn wait(&self, value: u64) -> Result<(), FenceError> {
        self.fence
            .wait_stamp(value)
            .map_err(|e| map_host_access_error(e, value, &self.fence))
    }
}

/// [`HostLease`] adapter over `tessl::shared_buf::SharedHostReadLease`.
pub struct MetalReadLease {
    inner: SharedHostReadLease,
}

impl HostLease for MetalReadLease {
    fn as_bytes(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    fn as_f32(&self) -> Result<&[f32], OjasError> {
        self.inner.as_f32().ok_or_else(|| OjasError::Shape {
            op: "HostLease::as_f32",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }

    fn as_u32(&self) -> Result<&[u32], OjasError> {
        self.inner.as_u32().ok_or_else(|| OjasError::Shape {
            op: "HostLease::as_u32",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }
}

/// [`HostLeaseMut`] adapter over `tessl::shared_buf::SharedHostWriteLease`.
pub struct MetalWriteLease {
    inner: SharedHostWriteLease,
}

impl HostLease for MetalWriteLease {
    fn as_bytes(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    fn as_f32(&self) -> Result<&[f32], OjasError> {
        self.inner.as_f32().ok_or_else(|| OjasError::Shape {
            op: "HostLease::as_f32",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }

    fn as_u32(&self) -> Result<&[u32], OjasError> {
        self.inner.as_u32().ok_or_else(|| OjasError::Shape {
            op: "HostLease::as_u32",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }
}

impl HostLeaseMut for MetalWriteLease {
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.inner.as_bytes_mut()
    }

    fn as_f32_mut(&mut self) -> Result<&mut [f32], OjasError> {
        self.inner.as_f32_mut().ok_or_else(|| OjasError::Shape {
            op: "HostLeaseMut::as_f32_mut",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }

    fn as_u32_mut(&mut self) -> Result<&mut [u32], OjasError> {
        self.inner.as_u32_mut().ok_or_else(|| OjasError::Shape {
            op: "HostLeaseMut::as_u32_mut",
            detail: "buffer length or address is not 4-aligned".to_string(),
        })
    }
}

/// [`DeviceBuffer`] and [`MappedBuffer`] adapter over `tessl::shared_buf::SharedBuf`.
#[derive(Clone)]
pub struct MetalSharedBuf {
    inner: SharedBuf,
    timeline: MetalTimeline,
}

impl fmt::Debug for MetalSharedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalSharedBuf")
            .field("len", &self.inner.byte_len())
            .field("gpu_addr", &self.inner.gpu_address())
            .field("last_use", &self.inner.last_use())
            .field("last_write", &self.inner.last_write())
            .finish()
    }
}

impl MetalSharedBuf {
    /// Wraps a `tessl` [`SharedBuf`] for use as an `ojas_core::MappedBuffer`.
    pub fn new(inner: SharedBuf) -> Self {
        let timeline = MetalTimeline::new(inner.host_fence().clone());
        Self { inner, timeline }
    }

    /// Returns a reference to the underlying `tessl` [`SharedBuf`].
    pub fn inner(&self) -> &SharedBuf {
        &self.inner
    }

    /// Consumes the adapter and returns the underlying `tessl` [`SharedBuf`].
    pub fn into_inner(self) -> SharedBuf {
        self.inner
    }

    /// Zero-copy adoption into a `tessl::GpuBuffer`, if backed by a pooled buffer.
    pub fn to_gpu_buffer(&self) -> Option<tessl::GpuBuffer> {
        self.inner.to_gpu_buffer()
    }
}

impl From<SharedBuf> for MetalSharedBuf {
    fn from(inner: SharedBuf) -> Self {
        Self::new(inner)
    }
}

impl DeviceBuffer for MetalSharedBuf {
    fn backend(&self) -> BackendId {
        BackendId::Metal
    }

    fn byte_len(&self) -> usize {
        self.inner.byte_len()
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        const OP: &str = "MetalSharedBuf::read_bytes";
        let end = offset
            .checked_add(len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "offset + len overflows".into(),
            })?;
        if end > self.inner.byte_len() {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "range {offset}..{end} exceeds buffer length {}",
                    self.inner.byte_len()
                ),
            });
        }
        let lease = self
            .host_read()
            .map_err(|e| e.into_ojas(BackendId::Metal))?;
        Ok(lease.as_bytes()[offset..end].to_vec())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl MappedBuffer for MetalSharedBuf {
    fn host_ptr(&self) -> *mut u8 {
        self.inner.host_ptr()
    }

    fn gpu_address(&self) -> u64 {
        self.inner.gpu_address()
    }

    fn timeline(&self) -> &dyn Timeline {
        &self.timeline
    }

    fn host_read(&self) -> Result<Box<dyn HostLease>, FenceError> {
        let lease = self
            .inner
            .acquire_read()
            .map_err(|(e, stamp)| map_host_access_error(e, stamp, self.inner.host_fence()))?;
        Ok(Box::new(MetalReadLease { inner: lease }))
    }

    fn host_write(&self) -> Result<Box<dyn HostLeaseMut>, FenceError> {
        let lease = self
            .inner
            .acquire_write()
            .map_err(|(e, stamp)| map_host_access_error(e, stamp, self.inner.host_fence()))?;
        Ok(Box::new(MetalWriteLease { inner: lease }))
    }
}
