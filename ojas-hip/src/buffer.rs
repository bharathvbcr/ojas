//! HIP device buffer implementing [`ojas_core::DeviceBuffer`].

use std::any::Any;
#[cfg(feature = "hip")]
use std::fmt;

use ojas_core::{BackendId, DeviceBuffer, OjasError};

#[cfg(feature = "hip")]
use std::ffi::c_void;
#[cfg(feature = "hip")]
use std::sync::Arc;

#[cfg(feature = "hip")]
use crate::runtime::HipContext;

/// Device-resident HIP memory allocation implementing [`DeviceBuffer`].
#[cfg(feature = "hip")]
pub struct HipBuffer {
    ctx: Arc<HipContext>,
    ptr: *mut c_void,
    byte_len: usize,
    /// Optional host copy of `U32` token/target ids for zero-readback range validation.
    u32_shadow: Option<Vec<u32>>,
}

#[cfg(feature = "hip")]
// SAFETY: Device memory pointers are process-wide and every access synchronizes
// through `HipContext`'s internal mutex.
unsafe impl Send for HipBuffer {}
#[cfg(feature = "hip")]
// SAFETY: Shared references synchronize through `HipContext`'s internal mutex.
unsafe impl Sync for HipBuffer {}

#[cfg(feature = "hip")]
impl fmt::Debug for HipBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipBuffer")
            .field("ordinal", &self.ctx.ordinal())
            .field("byte_len", &self.byte_len)
            .finish()
    }
}

#[cfg(feature = "hip")]
impl HipBuffer {
    pub fn alloc_zeroed(ctx: Arc<HipContext>, byte_len: usize) -> Result<Self, OjasError> {
        let ptr = ctx.alloc_zeroed(byte_len)?;
        Ok(Self {
            ctx,
            ptr,
            byte_len,
            u32_shadow: None,
        })
    }

    pub fn from_bytes(
        ctx: Arc<HipContext>,
        bytes: &[u8],
        u32_shadow: Option<Vec<u32>>,
    ) -> Result<Self, OjasError> {
        let ptr = ctx.alloc_raw(bytes.len())?;
        if let Err(err) = ctx.upload_bytes(ptr, bytes) {
            ctx.free_raw(ptr);
            return Err(err);
        }
        Ok(Self {
            ctx,
            ptr,
            byte_len: bytes.len(),
            u32_shadow,
        })
    }

    pub fn dev_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn dev_ptr_at(&self, byte_offset: usize) -> *mut c_void {
        // SAFETY: `byte_offset <= self.byte_len` is enforced by `Tensor` view invariants.
        unsafe { self.ptr.cast::<u8>().add(byte_offset).cast::<c_void>() }
    }

    pub fn ctx(&self) -> &Arc<HipContext> {
        &self.ctx
    }

    pub fn u32_shadow(&self) -> Option<&[u32]> {
        self.u32_shadow.as_deref()
    }
}

#[cfg(feature = "hip")]
impl Drop for HipBuffer {
    fn drop(&mut self) {
        self.ctx.free_raw(self.ptr);
        self.ptr = std::ptr::null_mut();
    }
}

#[cfg(feature = "hip")]
impl DeviceBuffer for HipBuffer {
    fn backend(&self) -> BackendId {
        BackendId::Hip
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
        self.ctx.read_bytes_raw(self.ptr, offset, len)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

/// Uninhabited stub when the `hip` feature is disabled, keeping the default
/// build `#![forbid(unsafe_code)]`.
#[cfg(not(feature = "hip"))]
#[derive(Debug)]
pub struct HipBuffer(std::convert::Infallible);

#[cfg(not(feature = "hip"))]
impl DeviceBuffer for HipBuffer {
    fn backend(&self) -> BackendId {
        match self.0 {}
    }

    fn byte_len(&self) -> usize {
        match self.0 {}
    }

    fn read_bytes(&self, _offset: usize, _len: usize) -> Result<Vec<u8>, OjasError> {
        match self.0 {}
    }

    fn as_any(&self) -> &dyn Any {
        match self.0 {}
    }
}
