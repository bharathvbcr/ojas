//! The `SharedBuf` fence holds on every route to the buffer, not only the ones
//! that go through `SharedAlloc`.
//!
//! `SharedBuf::to_gpu_buffer` hands out a plain `GpuBuffer` over the same
//! pooled allocation. Mapping it on the host (`try_contents_*`) or binding it
//! (`bind_gpu_buf`) must see the host leases and the GPU stamps of the
//! `SharedBuf`, so a `&[u8]` from `SharedBuf::read` cannot be aliased by a
//! `&mut [T]` or a GPU write.
//!
//! Every assertion here is a deterministic refusal or a stamp check, never a
//! race.

#![cfg(target_os = "macos")]

mod common;

use common::with_gpu;
use objc2_metal::MTLBuffer;
use tessl::decode_icb::{
    begin_decode_icb_capture, end_decode_icb_capture, take_decode_icb_capture, DecodeIcb, DecodeIcbBind,
};
use tessl::dispatch::{dispatch_1d, set_gpu_buf, set_u32};
use tessl::icb_smoke::IcbCopySmoke;
use tessl::shared_buf::{HostAccessError, SharedAlloc};
use tessl::sq_norm::{SqNormPlan, SqWindow};
use tessl::tensor::GpuBuffer;
use tessl::{DType, GpuRuntime};

const WORDS: usize = 64;

/// `dst = src` over `WORDS` words, both bound through the public owned-buffer
/// binders, which carry no role.
fn copy_words(rt: &GpuRuntime, src: &GpuBuffer, dst: &GpuBuffer) -> Result<(), String> {
    let p = rt.pipeline("copy_u32")?;
    dispatch_1d(rt, &p, WORDS, |bnd| {
        set_gpu_buf(bnd, src, 0);
        set_gpu_buf(bnd, dst, 1);
        set_u32(bnd, WORDS as u32, 2);
    })
}

#[test]
fn a_host_read_lease_refuses_a_host_map_of_the_derived_buffer() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().expect("a pooled allocation");

        let lease = shared.read().unwrap();
        let err = gpu
            .try_contents_f32()
            .err()
            .expect("a `&mut [f32]` must not alias a live `HostRead`");
        assert!(err.contains("host lease"), "{err}");
        assert!(
            gpu.try_write_u32(&[0; WORDS]).is_err(),
            "the writers go through the same map"
        );
        drop(lease);

        let write = shared.write().unwrap();
        assert!(gpu.try_contents_f32().is_err(), "nor a live `HostWrite`");
        drop(write);

        drop(gpu.try_contents_f32().expect("no lease is live"));
    });
}

#[test]
fn a_live_map_of_the_derived_buffer_refuses_the_shared_buf_leases() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();

        let mapping = gpu.try_contents_f32().unwrap();
        assert!(
            matches!(shared.read(), Err(HostAccessError::Busy(_))),
            "a `&mut [f32]` is out: a `HostRead` would alias it"
        );
        assert!(matches!(shared.write(), Err(HostAccessError::Busy(_))));
        drop(mapping);

        drop(shared.read().expect("the mapping released its lease"));
        drop(shared.write().expect("and its exclusivity"));
    });
}

#[test]
fn a_bind_of_the_derived_buffer_is_refused_under_a_live_host_lease() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();
        let other = rt.alloc_buffer(WORDS * 4).unwrap();

        let lease = shared.read().unwrap();
        let err = copy_words(rt, &other, &gpu).expect_err("a GPU write under a live `HostRead`");
        assert!(err.contains("bind was refused"), "{err}");
        drop(lease);
    });
}

#[test]
fn an_owned_bind_is_a_write_even_when_the_kernel_only_reads() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();
        let other = rt.alloc_buffer(WORDS * 4).unwrap();

        // `bind_gpu_buf` carries no role, so it is treated as a write and a
        // live reader refuses it, whichever way the kernel uses the buffer.
        let lease = shared.read().unwrap();
        let err = copy_words(rt, &gpu, &other).expect_err("an owned bind is a write");
        assert!(err.contains("bind was refused"), "{err}");
        // The documented binder contract: a refused bind poisons the runtime.
        // `SharedBuf::check_gpu_access` is the non-poisoning pre-flight.
        assert!(rt.is_poisoned(), "a refused bind poisons, like every binder error");
        drop(lease);
    });
}

#[test]
fn a_bind_of_the_derived_buffer_stamps_it_so_host_leases_wait() {
    with_gpu(|rt| {
        rt.set_async_encode(true).unwrap();
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();
        let src = rt.alloc_buffer(WORDS * 4).unwrap();
        assert_eq!((shared.last_use(), shared.last_write()), (0, 0));

        // A GPU write queued on the adopted buffer, not committed.
        copy_words(rt, &src, &gpu).unwrap();
        assert!(shared.last_write() > 0, "the owned bind stamped the shared fence");
        assert_eq!(shared.last_use(), shared.last_write());

        let submitted = rt.last_signaled_value();
        assert!(
            shared.last_write() > submitted,
            "the writer is in an open command buffer"
        );
        for refused in [shared.write().err(), shared.read().err()] {
            let e = refused.expect("a host lease must not run ahead of the queued GPU write");
            assert!(e.is_not_submitted() || matches!(e, HostAccessError::Busy(_)), "{e:?}");
        }
        use ojas_core::DeviceBuffer;
        assert!(shared.read_bytes(0, 16).is_err(), "to_host waits or refuses until sync");

        rt.synchronize().unwrap();
        drop(shared.write().expect("after the sync the lease is granted"));
        assert_eq!(shared.read_bytes(0, 16).unwrap().len(), 16);
    });
}

#[test]
fn a_fenced_buffer_is_refused_during_an_icb_capture_but_a_plain_one_is_not() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();
        let other = rt.alloc_buffer(WORDS * 4).unwrap();

        begin_decode_icb_capture();
        let result = copy_words(rt, &other, &gpu);
        end_decode_icb_capture();
        let err = result.expect_err("a replayed tape would skip the stamp");
        assert!(err.contains("ICB capture"), "{err}");
        assert_eq!(shared.last_use(), 0, "a refused capture bind stamps nothing");
    });
    with_gpu(|rt| {
        let a = rt.alloc_buffer(WORDS * 4).unwrap();
        let b = rt.alloc_buffer(WORDS * 4).unwrap();
        begin_decode_icb_capture();
        let result = copy_words(rt, &a, &b);
        end_decode_icb_capture();
        result.expect("a buffer with no fence is still recorded on a tape");
    });
}

/// A tape of one `copy_u32` over two plain buffers, captured the sanctioned
/// way, with the destination bind then pointed at `fenced`.
/// `DecodeIcbBind::Buf` and `DecodeIcbCommand::binds` are public, so this is
/// safe code.
fn tape_over(rt: &GpuRuntime, src: &GpuBuffer, plain_dst: &GpuBuffer, fenced: &GpuBuffer) -> Result<DecodeIcb, String> {
    end_decode_icb_capture();
    begin_decode_icb_capture();
    let live = copy_words(rt, src, plain_dst);
    let capture = take_decode_icb_capture();
    live?;
    rt.synchronize()?;
    let mut commands = capture.expect("a capture").commands;
    let mut swapped = 0;
    for cmd in &mut commands {
        for bind in &mut cmd.binds {
            if let DecodeIcbBind::Buf { index: 1, buf, .. } = bind {
                *buf = fenced.clone();
                swapped += 1;
            }
        }
    }
    assert_eq!(swapped, 1, "the destination bind was swapped");
    DecodeIcb::from_commands(rt, commands)
}

#[test]
fn a_tape_builder_refuses_a_buffer_that_backs_a_shared_buf() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let fenced = shared.to_gpu_buffer().unwrap();
        let src = rt.alloc_buffer(WORDS * 4).unwrap();
        let dst = rt.alloc_buffer(WORDS * 4).unwrap();
        let err = tape_over(rt, &src, &dst, &fenced)
            .err()
            .expect("a tape replays without the binder, so it must refuse a fenced buffer");
        assert!(err.contains("SharedBuf") && err.contains("fence"), "{err}");
        assert_eq!(shared.last_use(), 0, "nothing was stamped or run");
    });
    with_gpu(|rt| {
        let src = rt.alloc_buffer(WORDS * 4).unwrap();
        let a = rt.alloc_buffer(WORDS * 4).unwrap();
        let b = rt.alloc_buffer(WORDS * 4).unwrap();
        tape_over(rt, &src, &a, &b).expect("a tape over plain buffers is still built");
    });
}

#[test]
fn a_sq_norm_plan_refuses_a_window_over_a_fenced_buffer() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let fenced = alloc.shared_buf().to_gpu_buffer().unwrap();
        let plain = rt.alloc_buffer(WORDS * 4).unwrap();
        SqNormPlan::new(rt, &[SqWindow::dense(&plain, 0, DType::F32, WORDS)], "plain").expect("a plain window");
        let err = SqNormPlan::new(rt, &[SqWindow::dense(&fenced, 0, DType::F32, WORDS)], "fenced")
            .err()
            .expect("the plan keeps the address, so it refuses a fenced buffer");
        assert!(err.contains("SharedBuf"), "{err}");
    });
}

#[test]
fn an_icb_smoke_command_refuses_a_fenced_buffer() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let fenced = alloc.shared_buf().to_gpu_buffer().unwrap();
        let plain = rt.alloc_buffer(WORDS * 4).unwrap();
        let mut smoke = IcbCopySmoke::new(rt, WORDS).expect("icb smoke");
        for (src, dst) in [(&fenced, &plain), (&plain, &fenced)] {
            let err = smoke
                .encode_copy(src, dst)
                .expect_err("an ICB command freezes the buffer");
            assert!(err.contains("SharedBuf"), "{err}");
        }
    });
}

/// AC7, with a role-less bind: a kernel that only reads the adopted buffer is
/// stamped as a write (`bind_gpu_buf` carries no role), so a host read waits
/// for the queued command: `NotSubmitted` until it is flushed.
#[test]
fn a_queued_role_less_read_of_the_adopted_buffer_holds_up_a_host_read_until_synced() {
    with_gpu(|rt| {
        rt.set_async_encode(true).unwrap();
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let adopted = shared.to_gpu_buffer().unwrap();
        let sink = rt.alloc_buffer(WORDS * 4).unwrap();
        copy_words(rt, &adopted, &sink).unwrap();
        assert!(
            shared.last_write() > rt.last_signaled_value(),
            "stamped as a write, still queued"
        );
        let err = shared.read().err().expect("a host read behind the queued command");
        assert!(err.is_not_submitted(), "{err:?}");
        rt.synchronize().unwrap();
        drop(shared.read().expect("after the sync the read is granted"));
    });
}

#[test]
fn a_refused_map_leaves_the_runtime_usable_and_unpoisoned() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let adopted = shared.to_gpu_buffer().unwrap();
        let a = rt.alloc_buffer(WORDS * 4).unwrap();
        let b = rt.alloc_buffer(WORDS * 4).unwrap();
        let lease = shared.read().unwrap();
        for _ in 0..3 {
            assert!(adopted.try_contents_f32().is_err());
        }
        assert!(!rt.is_poisoned(), "a refused map must not poison");
        copy_words(rt, &a, &b).expect("the runtime-wide lease was released by the refused map");
        drop(lease);
        drop(adopted.try_contents_f32().expect("and the buffer lease was not leaked"));
    });
}

#[test]
fn a_host_map_after_a_queued_bind_waits_for_it_and_sees_the_write() {
    with_gpu(|rt| {
        rt.set_async_encode(true).unwrap();
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let gpu = alloc.shared_buf().to_gpu_buffer().unwrap();
        let src = rt.alloc_buffer(WORDS * 4).unwrap();
        src.write_u32(&[0x5A5A_0001; WORDS]);
        copy_words(rt, &src, &gpu).unwrap();
        let words = gpu.try_read_u32().expect("a map commits, waits and reads");
        assert_eq!(
            words,
            vec![0x5A5A_0001; WORDS],
            "the map ran ahead of the queued GPU write"
        );
    });
}

/// A plan keeps only each window's address, so it must retain the buffer: a
/// dropped buffer would otherwise be recycled into a fresh `SharedAlloc`
/// (with its own, unstamped fence) while the plan still names its address.
#[test]
fn a_sq_norm_plan_keeps_its_buffer_out_of_the_freelist() {
    with_gpu(|rt| {
        let n = 4096usize;
        let plain = rt.alloc_buffer(n * 4).unwrap();
        let old_addr = plain.metal().contents().as_ptr() as usize;
        let plan = SqNormPlan::new(rt, &[SqWindow::dense(&plain, 0, DType::F32, n)], "pin").unwrap();
        rt.synchronize().unwrap();
        drop(plain);
        rt.synchronize().unwrap();
        let alloc = SharedAlloc::new(rt, n * 4).unwrap();
        assert_ne!(
            alloc.shared_buf().host_addr(),
            old_addr,
            "the pool recycled a buffer a live plan still names by address"
        );
        drop(plan);
    });
}
