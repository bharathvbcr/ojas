//! A mapped view must upload its own window (byte offset and length) with
//! zero-copy adoption, never reading bytes outside its narrowed range.
//!
//! `MetalBackend::upload` and `Worker::upload` preserve `byte_offset` and
//! window length when adopting a `tessl::shared_buf::SharedBuf` sub-buffer
//! view. These tests use a real tessl `SharedBuf`.

#![cfg(all(target_os = "macos", feature = "metal"))]

use ojas_core::{BackendCore, BackendId, BackendModule, Budget, DType, OjasError, Tensor};
use std::sync::Arc;
use tessl::shared_buf::{SharedAlloc, SharedBuf};

fn shared(backend: &ojas_metal::MetalBackend, nbytes: usize) -> SharedBuf {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    backend
        .with_runtime(move |rt| {
            let a = SharedAlloc::new(rt, nbytes).map_err(|e| OjasError::Backend {
                id: BackendId::Metal,
                detail: e,
            })?;
            tx.send(a.into_shared_buf()).unwrap();
            Ok(())
        })
        .expect("with_runtime");
    rx.recv().unwrap()
}

fn fill_u32(s: &SharedBuf, v: &[u32]) {
    let mut w = s.write().unwrap();
    w.as_u32_mut().unwrap().copy_from_slice(v);
}

fn fill_f32(s: &SharedBuf, v: &[f32]) {
    let mut w = s.write().unwrap();
    w.as_f32_mut().unwrap().copy_from_slice(v);
}

/// Ids [0..8) with a view on the second half: upload adopts the sub-buffer
/// window at offset 16 and reads [4, 5, 6, 7], never 0..4.
#[test]
fn a_narrowed_mapped_ids_view_uploads_its_own_window_by_adoption() {
    let budget = Budget::new(64 << 20);
    let be = ojas_metal::MetalBackend::new(budget.clone()).expect("Metal");
    let s = shared(&be, 32);
    fill_u32(&s, &(0..8).collect::<Vec<u32>>());
    let t = Tensor::from_mapped(Arc::new(s), &[8], DType::U32, &budget).unwrap();
    let view = t.narrow(16, &[4], &[1]).unwrap();
    let c0 = be.upload_counts();
    let up = be.upload(&view).expect("narrowed ids view adopts");
    let c = be.upload_counts().since(&c0);
    assert_eq!(c.adopted, (1, 16), "narrowed ids view must be adopted");
    assert_eq!(
        be.download(&up).unwrap().to_u32_vec().unwrap(),
        vec![4, 5, 6, 7]
    );
}

/// A row view of a [4, 8] f32 mapped tensor: upload preserves both non-zero
/// offsets and shorter lengths at offset 0.
#[test]
fn a_mapped_row_view_uploads_its_own_window_by_adoption() {
    let budget = Budget::new(64 << 20);
    let be = ojas_metal::MetalBackend::new(budget.clone()).expect("Metal");
    let vals: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let s = shared(&be, 128);
    fill_f32(&s, &vals);
    let t = Tensor::from_mapped(Arc::new(s), &[4, 8], DType::F32, &budget).unwrap();

    let row = t.narrow(64, &[8], &[1]).unwrap();
    let c0 = be.upload_counts();
    let up_row = be.upload(&row).expect("row view adopts");
    assert_eq!(be.upload_counts().since(&c0).adopted, (1, 32));
    assert_eq!(
        be.download(&up_row).unwrap().to_f32_vec().unwrap(),
        vals[16..24].to_vec()
    );

    // A shorter view at offset 0 adopts only the first row.
    let head = t.narrow(0, &[8], &[1]).unwrap();
    let c1 = be.upload_counts();
    let up_head = be.upload(&head).expect("short view at offset 0 adopts");
    assert_eq!(be.upload_counts().since(&c1).adopted, (1, 32));
    assert_eq!(
        be.download(&up_head).unwrap().to_f32_vec().unwrap(),
        vals[0..8].to_vec()
    );
}

/// Ids [99, 99, 99, 99, 4, 5, 6, 7], view on the valid half: both host range
/// check and device gather see [4, 5, 6, 7] and never touch the out-of-range
/// 99s at offset 0.
#[test]
fn an_ids_view_over_the_valid_half_gathers_only_from_its_window() {
    let budget = Budget::new(64 << 20);
    let be = ojas_metal::MetalBackend::new(budget.clone()).expect("Metal");
    let s = shared(&be, 32);
    fill_u32(&s, &[99, 99, 99, 99, 4, 5, 6, 7]);
    let t = Tensor::from_mapped(Arc::new(s), &[8], DType::U32, &budget).unwrap();
    let valid = t.narrow(16, &[4], &[1]).unwrap();
    let up = be.upload(&valid).expect("valid-half ids view adopts");

    let table_data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let table = be
        .upload(&Tensor::from_f32(&table_data, &[8, 2], &budget).unwrap())
        .unwrap();
    let rows = be
        .embedding_forward(&table, &up)
        .expect("gather from valid half");
    be.sync().unwrap();
    assert_eq!(
        be.download(&rows).unwrap().to_f32_vec().unwrap(),
        vec![8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    );
}

/// The whole allocation still uploads, byte for byte.
#[test]
fn a_whole_mapped_buffer_still_uploads_its_own_data() {
    let budget = Budget::new(64 << 20);
    let be = ojas_metal::MetalBackend::new(budget.clone()).expect("Metal");
    let vals: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let s = shared(&be, 128);
    fill_f32(&s, &vals);
    let t = Tensor::from_mapped(Arc::new(s), &[4, 8], DType::F32, &budget).unwrap();
    let up = be.upload(&t).expect("whole mapped buffer");
    be.sync().unwrap();
    assert_eq!(be.download(&up).unwrap().to_f32_vec().unwrap(), vals);
}

/// Mapped ids adopted by one upload and bound by a recorded gather: the
/// device has not committed the gather, so the host lease that a second
/// upload takes for its range-check snapshot would be refused. The upload
/// commits first, then snapshots.
#[test]
fn a_second_upload_of_mapped_ids_behind_recorded_work_commits_first() {
    let budget = Budget::new(64 << 20);
    let be = ojas_metal::MetalBackend::new(budget.clone()).expect("Metal");
    let s = shared(&be, 16);
    fill_u32(&s, &[3, 0, 2, 1]);
    let t = Tensor::from_mapped(Arc::new(s), &[4], DType::U32, &budget).unwrap();
    let table: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let table = be
        .upload(&Tensor::from_f32(&table, &[4, 2], &budget).unwrap())
        .unwrap();
    be.sync().unwrap();
    let ids = be.upload(&t).expect("first upload adopts");
    let rows = be.embedding_forward(&table, &ids).expect("gather records");
    // The precondition: the gather's bind is recorded, not submitted. A
    // mid-command commit (tessl's TESSL_MID_COMMIT or
    // METAL_RUNTIME_MID_COMMIT) can submit it early, so it is only certain
    // without one.
    let mid_commit = ["TESSL_MID_COMMIT", "METAL_RUNTIME_MID_COMMIT"]
        .iter()
        .any(|k| std::env::var_os(k).is_some());
    if !mid_commit {
        match t.host_view_window() {
            Err(OjasError::Backend { id, detail }) => {
                assert_eq!(id, BackendId::Metal);
                assert!(detail.contains("flush pending work first"), "{detail}");
            }
            other => panic!(
                "expected an unsubmitted bind to refuse the lease, got {:?}",
                other.map(|lease| lease.as_bytes().len())
            ),
        }
    }
    let again = be
        .upload(&t)
        .expect("second upload commits, then snapshots");
    let rows2 = be.embedding_forward(&table, &again).unwrap();
    let want = vec![6.0, 7.0, 0.0, 1.0, 4.0, 5.0, 2.0, 3.0];
    assert_eq!(be.download(&rows).unwrap().to_f32_vec().unwrap(), want);
    assert_eq!(be.download(&rows2).unwrap().to_f32_vec().unwrap(), want);
}
