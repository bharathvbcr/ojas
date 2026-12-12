//! Device-resident AWS Trainium HBM tensor implementing [`ojas_core::DeviceBuffer`].

use std::any::Any;
use std::fmt;

use ojas_core::{BackendId, DeviceBuffer, OjasError};

#[cfg(feature = "trainium")]
use std::sync::Arc;

#[cfg(feature = "trainium")]
use crate::nrt::{NrtTensorHandle, TrainiumRuntime};

/// Opaque device-resident tensor allocated in NeuronCore HBM via `libnrt.so`.
///
/// Dropping a `TrainiumBuffer` frees the underlying `nrt_tensor_t` on the
/// Neuron Runtime.
pub struct TrainiumBuffer {
    #[cfg(feature = "trainium")]
    pub(crate) handle: NrtTensorHandle,
    #[cfg(feature = "trainium")]
    pub(crate) rt: Arc<TrainiumRuntime>,
    pub(crate) byte_len: usize,
}

#[cfg(feature = "trainium")]
// SAFETY: `nrt_tensor_t*` is owned exclusively by this `TrainiumBuffer` (shared
// only through `Arc<dyn DeviceBuffer>`), and all NRT calls serialize through
// the synchronized `TrainiumRuntime`.
unsafe impl Send for TrainiumBuffer {}
#[cfg(feature = "trainium")]
unsafe impl Sync for TrainiumBuffer {}

impl fmt::Debug for TrainiumBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrainiumBuffer")
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

impl DeviceBuffer for TrainiumBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Trainium
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "TrainiumBuffer::read_bytes",
                detail: "offset + len overflow".to_string(),
            })?;
        if end > self.byte_len {
            return Err(OjasError::OutOfRange {
                op: "TrainiumBuffer::read_bytes",
                detail: format!(
                    "slice {offset}..{end} exceeds buffer length {}",
                    self.byte_len
                ),
            });
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        #[cfg(not(feature = "trainium"))]
        {
            Err(OjasError::Unsupported {
                op: "TrainiumBuffer::read_bytes",
                detail: "ojas-trainium was compiled without the `trainium` feature".to_string(),
            })
        }
        #[cfg(feature = "trainium")]
        {
            self.rt.read_tensor(&self.handle, offset, len)
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}
