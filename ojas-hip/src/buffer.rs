//! [`HipBuffer`]: device-resident AMD ROCm/HIP memory implementing
//! [`ojas_core::DeviceBuffer`].

use std::any::Any;
use std::fmt;

use ojas_core::{BackendId, DeviceBuffer, OjasError};

#[cfg(feature = "hip")]
use std::ffi::c_void;
#[cfg(feature = "hip")]
use std::sync::Arc;

#[cfg(feature = "hip")]
use crate::runtime::HipRuntime;

/// Device-owned memory on an AMD ROCm/HIP GPU.
pub struct HipBuffer {
    #[cfg(feature = "hip")]
    pub(crate) ptr: *mut c_void,
    #[cfg(feature = "hip")]
    pub(crate) rt: Arc<HipRuntime>,
    pub(crate) byte_len: usize,
}

#[cfg(feature = "hip")]
// SAFETY: `ptr` is a HIP device allocation owned exclusively by `HipBuffer`,
// synchronized through `HipRuntime`'s stream mutex on every read/write/free.
unsafe impl Send for HipBuffer {}
#[cfg(feature = "hip")]
unsafe impl Sync for HipBuffer {}

#[cfg(feature = "hip")]
impl Drop for HipBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            self.rt.free_device(self.ptr);
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl fmt::Debug for HipBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipBuffer")
            .field("byte_len", &self.byte_len)
            .finish()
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
        #[cfg(not(feature = "hip"))]
        {
            let _ = (offset, len);
            Err(OjasError::Unsupported {
                op: "HipBuffer::read_bytes",
                detail: "ojas-hip was built without the `hip` feature".to_string(),
            })
        }
        #[cfg(feature = "hip")]
        {
            self.rt.download_bytes(self.ptr, offset, len)
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}
