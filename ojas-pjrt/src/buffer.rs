//! Device-resident PJRT buffer implementing [`ojas_core::DeviceBuffer`].

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use ojas_core::{BackendId, DeviceBuffer, OjasError};

use crate::ffi::{PjrtBuffer as RawPjrtBuf, PjrtClientHandle, RawPjrtBuffer};

/// Device-resident buffer owned by a PJRT client (Google TPU or AWS Trainium).
///
/// Dropping the buffer releases the underlying `PJRT_Buffer` via
/// `PJRT_Buffer_Destroy`.
pub struct PjrtBuffer {
    pub(crate) client: Arc<PjrtClientHandle>,
    pub(crate) raw: RawPjrtBuffer,
    pub(crate) byte_len: usize,
    pub(crate) backend_id: BackendId,
}

impl fmt::Debug for PjrtBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PjrtBuffer")
            .field("backend_id", &self.backend_id)
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

impl PjrtBuffer {
    pub(crate) fn new(client: Arc<PjrtClientHandle>, raw: RawPjrtBuffer, byte_len: usize) -> Self {
        let backend_id = client.target().backend_id();
        Self {
            client,
            raw,
            byte_len,
            backend_id,
        }
    }

    pub(crate) fn raw_ptr(&self) -> *mut RawPjrtBuf {
        self.raw.ptr
    }
}

impl Drop for PjrtBuffer {
    fn drop(&mut self) {
        self.client.destroy_buffer(self.raw.ptr);
    }
}

impl DeviceBuffer for PjrtBuffer {
    fn backend(&self) -> BackendId {
        self.backend_id
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "PjrtBuffer::read_bytes",
                detail: format!("offset {offset} + len {len} overflows usize"),
            })?;
        if end > self.byte_len {
            return Err(OjasError::OutOfRange {
                op: "PjrtBuffer::read_bytes",
                detail: format!(
                    "range {offset}..{end} exceeds allocation of {} bytes",
                    self.byte_len
                ),
            });
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut full = vec![0u8; self.byte_len];
        self.client.buffer_to_host(self.raw.ptr, &mut full)?;
        Ok(full[offset..end].to_vec())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}
