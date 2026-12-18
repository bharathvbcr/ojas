//! `MetalBackend::upload_counts`: every accepted upload is counted once,
//! under the route it took, with its exact byte count, so a bench or test
//! can say how many bytes crossed from the host into device buffers (copied)
//! and how many were adopted without a copy. Before the counter existed only
//! readbacks were counted (`Budget::device_readbacks`), so "bytes copied at
//! load" could not be measured.

#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use common::*;
use ojas_core::{BackendCore, BackendFloat, Budget, DType, OjasError, Tensor};
use ojas_metal::{MetalBackend, UploadCounts};

fn settled(m: &MetalBackend) -> UploadCounts {
    ok("settle", m.sync());
    m.upload_counts()
}

#[test]
fn an_upload_with_nothing_recorded_is_one_mapped_write_of_its_bytes() {
    let m = metal();
    let c0 = settled(&m);
    // 3 MiB of f32.
    let n = (3 << 20) / 4;
    let v = values(n, 1, 1.0);
    let d = up(&m, &host(&v, &[n]));
    assert_eq!(
        m.upload_counts().since(&c0),
        UploadCounts {
            mapped_write: (1, 3 << 20),
            ..UploadCounts::default()
        }
    );
    assert_eq!(m.upload_counts().since(&c0).copied(), (1, 3 << 20));
    assert_eq!(down(&d), v);
}

#[test]
fn a_small_upload_behind_recorded_work_is_counted_inline() {
    let m = metal();
    let x = up(&m, &rand(&[64], 2, 1.0));
    let c0 = settled(&m);
    let _pending = ok("silu", m.silu_forward(&x));
    let v = [1.5f32, -3.25, 0.0, 7.0];
    let d = up(&m, &host(&v, &[4]));
    assert_eq!(
        m.upload_counts().since(&c0),
        UploadCounts {
            inline: (1, 16),
            ..UploadCounts::default()
        }
    );
    assert_eq!(down(&d), v);
}

#[test]
fn ids_behind_recorded_work_are_a_fresh_buffer_plus_a_host_snapshot() {
    let m = metal();
    let x = up(&m, &rand(&[64], 3, 1.0));
    let c0 = settled(&m);
    let _pending = ok("silu", m.silu_forward(&x));
    let ids: Vec<u32> = (0..1000).collect();
    let u = up(&m, &host_u32(&ids, &[ids.len()]));
    assert_eq!(
        m.upload_counts().since(&c0),
        UploadCounts {
            fresh_ids: (1, 4000),
            id_snapshots: (1, 4000),
            ..UploadCounts::default()
        }
    );
    // The snapshot is not a device copy.
    assert_eq!(m.upload_counts().since(&c0).copied(), (1, 4000));
    let got = ok("download", m.download(&u));
    assert_eq!(ok("u32", got.u32_slice()), ids.as_slice());
}

#[test]
fn a_refused_upload_and_a_tensor_already_on_the_device_count_nothing() {
    let budget = Budget::new(1 << 20);
    let m = ok("open", MetalBackend::new(budget));
    let c0 = settled(&m);
    // Over the backend's budget: refused before anything reaches the device.
    let big = Tensor::zeros(&[(2 << 20) / 4], DType::F32, &Budget::new(4 << 20)).unwrap();
    match m.upload(&big) {
        Err(OjasError::CapacityExceeded { .. }) => {}
        other => panic!("expected CapacityExceeded, got {other:?}"),
    }
    let d = up(&m, &host(&[1.0, 2.0], &[2]));
    let c1 = m.upload_counts();
    // Already on this device: shared, not uploaded again.
    let again = ok("re-upload", m.upload(&d));
    assert_eq!(m.upload_counts(), c1);
    assert_eq!(
        c1.since(&c0),
        UploadCounts {
            mapped_write: (1, 8),
            ..UploadCounts::default()
        }
    );
    assert_eq!(down(&again), vec![1.0, 2.0]);
}
