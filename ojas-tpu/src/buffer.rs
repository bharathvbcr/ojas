//! Device-resident TPU HBM buffer implementing [`ojas_core::DeviceBuffer`].

use std::any::Any;
use std::fmt;

use ojas_core::{BackendId, DeviceBuffer, OjasError};

#[cfg(feature = "tpu")]
use std::sync::Arc;

#[cfg(feature = "tpu")]
use crate::pjrt::{PjrtBufferHandle, TpuRuntime};

/// Opaque device-resident buffer allocated on a Google TPU via XLA PJRT.
///
/// Dropping a `TpuBuffer` destroys the underlying `PJRT_Buffer` handle on the
/// TPU runtime.
pub struct TpuBuffer {
    #[cfg(feature = "tpu")]
    pub(crate) handle: PjrtBufferHandle,
    #[cfg(feature = "tpu")]
    pub(crate) rt: Arc<TpuRuntime>,
    pub(crate) byte_len: usize,
}

#[cfg(feature = "tpu")]
// SAFETY: `PJRT_Buffer*` is owned exclusively by this `TpuBuffer` (shared only
// through `Arc<dyn DeviceBuffer>`), and all PJRT calls serialize through the
// synchronized `TpuRuntime`.
unsafe impl Send for TpuBuffer {}
#[cfg(feature = "tpu")]
// SAFETY: `TpuBuffer` exposes only synchronized read operations through `rt`.
unsafe impl Sync for TpuBuffer {}

impl fmt::Debug for TpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TpuBuffer")
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

impl DeviceBuffer for TpuBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Tpu
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "TpuBuffer::read_bytes",
                detail: "offset + len overflow".to_string(),
            })?;
        if end > self.byte_len {
            return Err(OjasError::OutOfRange {
                op: "TpuBuffer::read_bytes",
                detail: format!(
                    "slice {offset}..{end} exceeds buffer length {}",
                    self.byte_len
                ),
            });
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        #[cfg(not(feature = "tpu"))]
        {
            Err(OjasError::Unsupported {
                op: "TpuBuffer::read_bytes",
                detail: "ojas-tpu was compiled without the `tpu` feature".to_string(),
            })
        }
        #[cfg(feature = "tpu")]
        {
            let full = self.rt.download_buffer(&self.handle, self.byte_len)?;
            Ok(full[offset..end].to_vec())
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}
