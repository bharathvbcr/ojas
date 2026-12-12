//! Native PJRT StableHLO backend for Google TPU and AWS Trainium.
//!
//! Dynamically loads vendor PJRT C API plugins (`libtpu.so` for
//! [`ojas_device::Device::Tpu`] and `libneuronpjrt.so` for
//! [`ojas_device::Device::Trainium`]) via `libloading` so no vendor SDK headers
//! or shared libraries are required at compile time.
//!
//! When the vendor plugin or device is absent at runtime, opening fails closed
//! with [`ojas_device::DeviceError::NoDevice`] — never silently substituting CPU.

#![deny(unsafe_code)]

pub mod backend;
pub mod buffer;
pub mod error;
pub mod ffi;
pub mod graph;
pub mod memory;
pub mod stablehlo;

#[cfg(test)]
mod mock_pjrt;

pub use backend::{PjrtBackend, PJRT_SUPPORTED_OPS, PJRT_TOPK_MAX_K};
pub use buffer::PjrtBuffer;
pub use error::{pjrt_error_to_ojas, PjrtErrorCode};
pub use ffi::PjrtTarget;
pub use graph::{GraphVal, StableHloGraph};
pub use memory::PjrtMemory;
pub use stablehlo::{ExecutableCache, StableHloModule, StableHloOp};
