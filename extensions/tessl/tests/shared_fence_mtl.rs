//! The `quant-prep` route to a fenced buffer: an `MTLTensor` over the bytes of
//! a buffer that backs a `SharedBuf` would be bound by resource id
//! (`Binder::bind_resource_id`), past the host fence, so `tensor_from_buffer`
//! refuses it. Needs `--features quant-prep`; creates a Metal device.
#![cfg(feature = "quant-prep")]
#![cfg(target_os = "macos")]

mod common;

use common::with_gpu;
use tessl::mtl_tensor::{probe_tensor_support, tensor_from_buffer};
use tessl::shared_buf::SharedAlloc;
use tessl::QuantDType;

#[test]
fn an_mtl_tensor_over_a_fenced_buffer_is_refused() {
    with_gpu(|rt| {
        let dims = [64usize, 32];
        let sa = probe_tensor_support(rt, QuantDType::Int8, &dims).expect("MTLTensor support");
        let alloc = SharedAlloc::new(rt, sa.size + sa.align).unwrap();
        let fenced = alloc.shared_buf().to_gpu_buffer().unwrap();
        // SAFETY: offset 0 is a multiple of every alignment; the call validates
        // the window and the runtime itself.
        let err = unsafe { tensor_from_buffer(rt, &fenced, 0, &dims, QuantDType::Int8) }
            .err()
            .expect("a resource-id bind would skip the fence");
        assert!(err.contains("SharedBuf"), "{err}");

        let plain = rt.alloc_buffer(sa.size + sa.align).unwrap();
        // SAFETY: as above.
        unsafe { tensor_from_buffer(rt, &plain, 0, &dims, QuantDType::Int8) }.expect("a plain buffer still wraps");
    });
}
