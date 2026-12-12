//! Device-resident HIP memory allocation implementing [`ojas_core::DeviceBuffer`].

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use ojas_core::{BackendId, DeviceBuffer, OjasError};

use crate::driver::HipDriver;

/// A single allocation on a HIP device.
///
/// The allocation is freed when the last `Arc<HipBuffer>` drops. Budget
/// accounting is owned by the enclosing `ojas_core::Tensor` via
/// `Tensor::from_device_reserved`.
pub struct HipBuffer {
    pub(crate) driver: Arc<dyn HipDriver>,
    pub(crate) ptr: u64,
    pub(crate) byte_len: usize,
}

impl fmt::Debug for HipBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipBuffer")
            .field("ptr", &format_args!("0x{:x}", self.ptr))
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

impl Drop for HipBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            self.driver.free(self.ptr, self.byte_len);
            self.ptr = 0;
        }
    }
}

impl DeviceBuffer for HipBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Hip
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "HipBuffer::read_bytes",
                detail: format!("offset {offset} + len {len} overflows usize"),
            })?;
        if end > self.byte_len {
            return Err(OjasError::OutOfRange {
                op: "HipBuffer::read_bytes",
                detail: format!(
                    "range {offset}..{end} exceeds allocation of {} bytes",
                    self.byte_len
                ),
            });
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0u8; len];
        self.driver.copy_d2h(self.ptr, offset, &mut out)?;
        Ok(out)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}
