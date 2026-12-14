use ojas_core::{Budget, DType, DataCursor, Scratch, Tensor};
use ojas_data::{
    load_npy_tensor, stack_tensors, Augment, Collate, DataLoader, DataLoaderConfig, Dataset,
    DatasetError, DefaultCollate, ImageBatchSampler, ImageDataset, ImageSamplerConfig, ImageSet,
    Normalization, TensorDataset, CIFAR10_CHANNELS, CIFAR10_RECORD_BYTES, CIFAR10_SIDE,
    MNIST_IMAGES_MAGIC, MNIST_LABELS_MAGIC,
};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_npy_path(name: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("ojas-data-{name}-{}-{id}.npy", std::process::id()))
}

struct TempFile(PathBuf);

impl TempFile {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn write_npy_raw(path: &Path, descr: &str, shape: &[usize], payload: &[u8]) {
    let shape_str = if shape.is_empty() {
        "()".to_string()
    } else if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let mut header =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = File::create(path).unwrap();
    f.write_all(b"\x93NUMPY\x01\x00").unwrap();
    f.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.write_all(payload).unwrap();
}

fn synthetic_mnist(n: usize, rows: usize, cols: usize) -> ImageSet {
    let mut img_bytes = Vec::new();
    img_bytes.extend_from_slice(&MNIST_IMAGES_MAGIC.to_be_bytes());
    img_bytes.extend_from_slice(&(n as u32).to_be_bytes());
    img_bytes.extend_from_slice(&(rows as u32).to_be_bytes());
    img_bytes.extend_from_slice(&(cols as u32).to_be_bytes());
    for i in 0..n {
        for p in 0..(rows * cols) {
            img_bytes.push(((i * 31 + p * 7) % 256) as u8);
        }
    }

    let mut lab_bytes = Vec::new();
    lab_bytes.extend_from_slice(&MNIST_LABELS_MAGIC.to_be_bytes());
    lab_bytes.extend_from_slice(&(n as u32).to_be_bytes());
    for i in 0..n {
        lab_bytes.push((i % 10) as u8);
    }

    let budget = Budget::new(16 * 1024 * 1024);
    ImageSet::from_mnist(Cursor::new(img_bytes), Cursor::new(lab_bytes), &budget).unwrap()
}

fn synthetic_cifar10(n: usize) -> ImageSet {
    let mut bytes = Vec::with_capacity(n * CIFAR10_RECORD_BYTES);
    for i in 0..n {
        bytes.push((i % 10) as u8);
        for p in 0..(CIFAR10_RECORD_BYTES - 1) {
            bytes.push(((i * 17 + p * 3) % 256) as u8);
        }
    }
    let budget = Budget::new(16 * 1024 * 1024);
    ImageSet::from_cifar10(Cursor::new(bytes), &budget).unwrap()
}

#[test]
fn tensor_dataset_validates_empty_rank0_mismatch_and_bounds() {
    let budget = Budget::new(1 << 20);

    // Empty tensor list -> DatasetError::Empty
    assert!(matches!(
        TensorDataset::new(vec![]),
        Err(DatasetError::Empty { .. })
    ));

    // Rank-0 scalar tensor -> DatasetError::Empty
    let scalar = Tensor::from_f32(&[1.0], &[], &budget).unwrap();
    assert!(matches!(
        TensorDataset::from_tensor(scalar),
        Err(DatasetError::Empty { .. })
    ));

    // Axis-0 length 0 -> DatasetError::Empty
    let zero_rows = Tensor::zeros(&[0, 4], DType::F32, &budget).unwrap();
    assert!(matches!(
        TensorDataset::from_tensor(zero_rows),
        Err(DatasetError::Empty { .. })
    ));

    // Mismatched axis-0 lengths -> DatasetError::LengthMismatch
    let x = Tensor::zeros(&[10, 3], DType::F32, &budget).unwrap();
    let y = Tensor::zeros(&[9], DType::U32, &budget).unwrap();
    assert!(matches!(
        TensorDataset::from_pair(x.clone(), y),
        Err(DatasetError::LengthMismatch {
            expected: 10,
            got: 9,
            tensor_index: 1,
        })
    ));

    // Non-contiguous tensor -> DatasetError::ShapeMismatch
    let non_contig = x.view(&[5, 3], &[6, 1], 0).unwrap();
    assert!(matches!(
        TensorDataset::from_tensor(non_contig),
        Err(DatasetError::ShapeMismatch { .. })
    ));

    // Valid pair & bounds checking
    let y_ok = Tensor::from_u32(&(0..10u32).collect::<Vec<_>>(), &[10], &budget).unwrap();
    let ds = TensorDataset::from_pair(x, y_ok).unwrap();
    assert_eq!(ds.len(), 10);
    assert!(!ds.is_empty());
    let (sx, sy) = ds.get(3).unwrap();
    assert_eq!(sx.shape(), &[3]);
    assert_eq!(sy.shape(), &[] as &[usize]);
    assert_eq!(sy.to_u32_vec().unwrap(), vec![3]);
    assert!(matches!(
        ds.get(10),
        Err(DatasetError::IndexOutOfBounds { index: 10, len: 10 })
    ));
}

#[test]
fn dataloader_visits_every_sample_once_per_epoch_and_respects_drop_last() {
    let budget = Budget::new(4 * 1024 * 1024);
    let n = 17usize;
    let x_data: Vec<f32> = (0..n).flat_map(|i| [i as f32, (i * 10) as f32]).collect();
    let y_data: Vec<u32> = (0..n as u32).collect();
    let x = Tensor::from_f32(&x_data, &[n, 2], &budget).unwrap();
    let y = Tensor::from_u32(&y_data, &[n], &budget).unwrap();
    let ds = TensorDataset::from_pair(x, y).unwrap();

    // Sequential, drop_last = false: batches of sizes 5, 5, 5, 2
    let mut seq = DataLoader::new(
        &ds,
        DataLoaderConfig::new(5).with_shuffle(false),
        budget.clone(),
    )
    .unwrap();
    assert_eq!(seq.batches_per_epoch(), 4);
    let mut seen_seq = Vec::new();
    let mut sizes = Vec::new();
    for batch in &mut seq {
        let (bx, by) = batch.unwrap();
        sizes.push(bx.shape()[0]);
        assert_eq!(bx.shape()[1], 2);
        assert_eq!(by.shape(), &[bx.shape()[0]]);
        seen_seq.extend(by.to_u32_vec().unwrap());
    }
    assert_eq!(sizes, vec![5, 5, 5, 2]);
    assert_eq!(seen_seq, (0..n as u32).collect::<Vec<_>>());

    // Shuffled, drop_last = false: visits every sample exactly once per epoch,
    // and different epochs have different permutations.
    let mut shuf = DataLoader::new(
        &ds,
        DataLoaderConfig::new(5).with_shuffle(true).with_seed(99),
        budget.clone(),
    )
    .unwrap();
    let mut epoch0 = Vec::new();
    for batch in &mut shuf {
        let (bx, by) = batch.unwrap();
        let x_rows = bx.to_f32_vec().unwrap();
        let y_vals = by.to_u32_vec().unwrap();
        for (row, &label) in x_rows.as_chunks::<2>().0.iter().zip(&y_vals) {
            assert_eq!(row[0], label as f32);
            assert_eq!(row[1], (label * 10) as f32);
        }
        epoch0.extend(y_vals);
    }
    assert_eq!(epoch0.len(), n);
    let unique0: HashSet<u32> = epoch0.iter().copied().collect();
    assert_eq!(unique0.len(), n);

    shuf.next_epoch().unwrap();
    let mut epoch1 = Vec::new();
    for batch in &mut shuf {
        let (_bx, by) = batch.unwrap();
        epoch1.extend(by.to_u32_vec().unwrap());
    }
    assert_eq!(epoch1.len(), n);
    let unique1: HashSet<u32> = epoch1.iter().copied().collect();
    assert_eq!(unique1.len(), n);
    assert_ne!(
        epoch0, epoch1,
        "distinct epochs must produce distinct orders"
    );

    // drop_last = true: 17 / 5 = 3 batches of 5 (15 samples)
    let mut drop_loader = DataLoader::new(
        &ds,
        DataLoaderConfig::new(5)
            .with_shuffle(true)
            .with_drop_last(true)
            .with_seed(99),
        budget.clone(),
    )
    .unwrap();
    assert_eq!(drop_loader.batches_per_epoch(), 3);
    let mut drop_seen = Vec::new();
    for batch in &mut drop_loader {
        let (bx, by) = batch.unwrap();
        assert_eq!(bx.shape(), &[5, 2]);
        drop_seen.extend(by.to_u32_vec().unwrap());
    }
    assert_eq!(drop_seen, epoch0[..15]);

    // drop_last = true when batch_size > len yields 0 batches cleanly
    let mut empty_epoch =
        DataLoader::new(&ds, DataLoaderConfig::new(32).with_drop_last(true), budget).unwrap();
    assert_eq!(empty_epoch.batches_per_epoch(), 0);
    assert!(empty_epoch.next_batch().is_none());
}

#[test]
fn dataloader_cursor_save_and_resume_is_bit_identical() {
    let budget = Budget::new(4 * 1024 * 1024);
    let n = 23usize;
    let x = Tensor::randn_seeded(&[n, 4], 77, 0, &budget).unwrap();
    let y = Tensor::from_u32(&(0..n as u32).collect::<Vec<_>>(), &[n], &budget).unwrap();
    let ds = TensorDataset::from_pair(x, y).unwrap();
    let cfg = DataLoaderConfig::new(6).with_shuffle(true).with_seed(12345);

    // Reference run across 2 epochs
    let mut ref_loader = DataLoader::new(&ds, cfg, budget.clone()).unwrap();
    let mut ref_epoch0 = Vec::new();
    let mut mid_cursor = DataCursor::default();
    for step in 0..ref_loader.batches_per_epoch() {
        let (bx, by) = ref_loader.next_batch().unwrap().unwrap();
        ref_epoch0.push((bx.to_f32_vec().unwrap(), by.to_u32_vec().unwrap()));
        if step == 1 {
            mid_cursor = ref_loader.cursor();
        }
    }
    assert!(ref_loader.next_batch().is_none());
    let end_epoch0_cursor = ref_loader.cursor();
    ref_loader.next_epoch().unwrap();
    let mut ref_epoch1 = Vec::new();
    for batch in &mut ref_loader {
        let (bx, by) = batch.unwrap();
        ref_epoch1.push((bx.to_f32_vec().unwrap(), by.to_u32_vec().unwrap()));
    }

    // Resume mid-epoch 0
    assert_eq!(
        mid_cursor,
        DataCursor {
            shard: 0,
            token_index: 12
        }
    );
    let mut resumed = DataLoader::resume(&ds, cfg, budget.clone(), mid_cursor).unwrap();
    let mut resumed_tail = Vec::new();
    for batch in &mut resumed {
        let (bx, by) = batch.unwrap();
        resumed_tail.push((bx.to_f32_vec().unwrap(), by.to_u32_vec().unwrap()));
    }
    assert_eq!(resumed_tail, ref_epoch0[2..]);

    // Advance resumed loader to epoch 1 and verify bit-identity
    resumed.next_epoch().unwrap();
    let mut resumed_epoch1 = Vec::new();
    for batch in &mut resumed {
        let (bx, by) = batch.unwrap();
        resumed_epoch1.push((bx.to_f32_vec().unwrap(), by.to_u32_vec().unwrap()));
    }
    assert_eq!(resumed_epoch1, ref_epoch1);

    // Resume right at end of epoch 0
    let mut at_end = DataLoader::resume(&ds, cfg, budget.clone(), end_epoch0_cursor).unwrap();
    assert!(at_end.next_batch().is_none());
    at_end.next_epoch().unwrap();
    let first_of_e1 = at_end.next_batch().unwrap().unwrap();
    assert_eq!(first_of_e1.0.to_f32_vec().unwrap(), ref_epoch1[0].0);
    assert_eq!(first_of_e1.1.to_u32_vec().unwrap(), ref_epoch1[0].1);

    // Invalid cursor past dataset length is refused
    assert!(matches!(
        DataLoader::resume(
            &ds,
            cfg,
            budget,
            DataCursor {
                shard: 0,
                token_index: (n + 1) as u64
            }
        ),
        Err(DatasetError::InvalidConfig { .. })
    ));
}

#[test]
fn npy_loading_enforces_budget_and_types() {
    let x_file = TempFile(temp_npy_path("x_f32"));
    let y_file = TempFile(temp_npy_path("y_i64"));
    let f64_file = TempFile(temp_npy_path("bad_f64"));
    let neg_i64_file = TempFile(temp_npy_path("neg_i64"));

    // 8 samples x 4 f32 = 128 bytes
    let x_vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.5).collect();
    ojas_io::npy::write_npy_f32(x_file.path(), &[8, 4], &x_vals).unwrap();

    // 8 samples i64 labels -> 32 bytes as U32 tensor
    let y_vals: Vec<i64> = (0..8).map(|i| i * 3).collect();
    let y_bytes: Vec<u8> = y_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_npy_raw(y_file.path(), "<i8", &[8], &y_bytes);

    // Unsupported <f8
    let f64_bytes: Vec<u8> = [1.0f64, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    write_npy_raw(f64_file.path(), "<f8", &[2], &f64_bytes);

    // Negative <i8
    let neg_bytes: Vec<u8> = [-1i64, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
    write_npy_raw(neg_i64_file.path(), "<i8", &[2], &neg_bytes);

    // Exact budget for x (128 bytes) + y (32 bytes) = 160 bytes
    let exact_budget = Budget::new(160);
    {
        let ds = TensorDataset::from_npy_pair(x_file.path(), y_file.path(), &exact_budget).unwrap();
        assert_eq!(ds.len(), 8);
        assert_eq!(exact_budget.live_bytes().unwrap(), 160);
        let (sx, sy) = ds.get(2).unwrap();
        assert_eq!(sx.shape(), &[4]);
        assert_eq!(sx.to_f32_vec().unwrap(), vec![4.0, 4.5, 5.0, 5.5]);
        assert_eq!(sy.to_u32_vec().unwrap(), vec![6]);
    }
    assert_eq!(exact_budget.live_bytes().unwrap(), 0);

    // Too-small budget refuses cleanly with DatasetError::OverBudget and leaks 0 bytes
    let tight_budget = Budget::new(100);
    let err = load_npy_tensor(x_file.path(), &tight_budget).unwrap_err();
    assert!(
        matches!(err, DatasetError::OverBudget { .. }),
        "expected OverBudget, got {err:?}"
    );
    assert_eq!(tight_budget.live_bytes().unwrap(), 0);

    // Pair load fails cleanly when second tensor pushes over budget, releasing first tensor's charge
    let half_budget = Budget::new(140);
    let err = TensorDataset::from_npy_pair(x_file.path(), y_file.path(), &half_budget).unwrap_err();
    assert!(
        matches!(err, DatasetError::OverBudget { .. }),
        "expected OverBudget, got {err:?}"
    );
    assert_eq!(half_budget.live_bytes().unwrap(), 0);

    // <f8 and negative <i8 are rejected with DtypeMismatch
    let big_budget = Budget::new(1 << 20);
    assert!(matches!(
        load_npy_tensor(f64_file.path(), &big_budget),
        Err(DatasetError::DtypeMismatch { .. })
    ));
    assert!(matches!(
        load_npy_tensor(neg_i64_file.path(), &big_budget),
        Err(DatasetError::DtypeMismatch { .. })
    ));

    // Multi-file TensorDataset::from_npy_files + DataLoader
    let multi =
        TensorDataset::from_npy_files(&[x_file.path(), y_file.path()], &big_budget).unwrap();
    let mut loader = DataLoader::new(&multi, DataLoaderConfig::new(4), big_budget.clone()).unwrap();
    let batch = loader.next_batch().unwrap().unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].shape(), &[4, 4]);
    assert_eq!(batch[1].shape(), &[4]);
}

#[test]
fn image_dataset_adapter_matches_image_batch_sampler_and_enforces_budget() {
    let mnist = synthetic_mnist(10, 4, 4);
    let budget = Budget::new(1 << 20);

    // Compare unshuffled ImageDataset + DataLoader against ImageBatchSampler (Augment::NONE)
    let img_ds = ImageDataset::new(&mnist, Normalization::MNIST, budget.clone()).unwrap();
    let mut loader = DataLoader::new(
        &img_ds,
        DataLoaderConfig::new(4).with_shuffle(false),
        budget.clone(),
    )
    .unwrap();
    let (bx, by) = loader.next_batch().unwrap().unwrap();
    assert_eq!(bx.shape(), &[4, 1, 4, 4]);
    assert_eq!(bx.dtype(), DType::F32);
    assert_eq!(by.shape(), &[4]);
    assert_eq!(by.dtype(), DType::U32);

    // Check values against Normalization::MNIST formula for sample 0..4
    let mut sampler = ImageBatchSampler::new(
        &mnist,
        ImageSamplerConfig {
            batch: 10,
            seed: 0,
            drop_last: false,
            normalization: Normalization::MNIST,
            augment: Augment::NONE,
        },
    )
    .unwrap();
    let mut sx = vec![0.0f32; sampler.batch_floats()];
    let mut sy = vec![0u32; 10];
    let count = sampler.next_batch(&mut sx, &mut sy).unwrap();
    assert_eq!(count, 10);
    // Find each sample 0..4 in sampler's shuffled output and verify bit-identical pixels
    let bx_vals = bx.to_f32_vec().unwrap();
    let by_vals = by.to_u32_vec().unwrap();
    for sample_idx in 0..4 {
        assert_eq!(by_vals[sample_idx], u32::from(mnist.label(sample_idx)));
        let ord = (0..10)
            .find(|&o| sampler.index_at(0, o) == Some(sample_idx))
            .unwrap();
        assert_eq!(
            &bx_vals[sample_idx * 16..(sample_idx + 1) * 16],
            &sx[ord * 16..(ord + 1) * 16]
        );
    }

    // CIFAR-10 unnormalized adapter
    let cifar = synthetic_cifar10(5);
    let cifar_ds = ImageDataset::unnormalized(&cifar, budget.clone()).unwrap();
    let mut cifar_loader = DataLoader::new(
        &cifar_ds,
        DataLoaderConfig::new(2).with_shuffle(true).with_seed(7),
        budget.clone(),
    )
    .unwrap();
    let (cx, cy) = cifar_loader.next_batch().unwrap().unwrap();
    assert_eq!(
        cx.shape(),
        &[2, CIFAR10_CHANNELS, CIFAR10_SIDE, CIFAR10_SIDE]
    );
    assert_eq!(cy.shape(), &[2]);

    // Wrong channel count normalization is refused
    assert!(matches!(
        ImageDataset::new(&mnist, Normalization::CIFAR10, budget),
        Err(DatasetError::InvalidConfig { .. })
    ));

    // Budget enforcement on ImageDataset::get
    let tiny = Budget::new(16);
    let tiny_ds = ImageDataset::new(&mnist, Normalization::MNIST, tiny).unwrap();
    assert!(matches!(
        tiny_ds.get(0),
        Err(DatasetError::OverBudget { .. })
    ));
}

#[test]
fn custom_dataset_and_custom_collate_and_cursor_unchanged_on_error() {
    struct RecordDataset(Vec<(f32, u32)>);

    impl Dataset for RecordDataset {
        type Item = (f32, u32);

        fn len(&self) -> usize {
            self.0.len()
        }

        fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
            self.0
                .get(index)
                .copied()
                .ok_or(DatasetError::IndexOutOfBounds {
                    index,
                    len: self.0.len(),
                })
        }
    }

    struct RecordCollate;

    impl Collate<(f32, u32)> for RecordCollate {
        type Batch = (Tensor, Tensor);

        fn collate(
            &self,
            items: Vec<(f32, u32)>,
            budget: &Budget,
        ) -> Result<Self::Batch, DatasetError> {
            let xs: Vec<f32> = items.iter().map(|&(x, _)| x).collect();
            let ys: Vec<u32> = items.iter().map(|&(_, y)| y).collect();
            let bx = Tensor::from_f32(&xs, &[xs.len(), 1], budget)?;
            let by = Tensor::from_u32(&ys, &[ys.len()], budget)?;
            Ok((bx, by))
        }
    }

    let records = RecordDataset(vec![(1.0, 0), (2.0, 1), (3.0, 2), (4.0, 3)]);
    // Tight budget: 1 batch of 2 needs 2*4 + 2*4 = 16 bytes; cap at 12 bytes to trigger OverBudget
    let tight = Budget::new(12);
    let mut failing =
        DataLoader::with_collate(&records, RecordCollate, DataLoaderConfig::new(2), tight).unwrap();
    let before = failing.cursor();
    assert!(matches!(
        failing.next_batch(),
        Some(Err(DatasetError::OverBudget { .. }))
    ));
    assert_eq!(failing.cursor(), before, "error must not advance cursor");

    // Sufficient budget succeeds
    let ok_budget = Budget::new(1024);
    let mut loader = DataLoader::with_collate(
        &records,
        RecordCollate,
        DataLoaderConfig::new(2).with_shuffle(true).with_seed(5),
        ok_budget,
    )
    .unwrap();
    let (bx, by) = loader.next_batch().unwrap().unwrap();
    assert_eq!(bx.shape(), &[2, 1]);
    assert_eq!(by.shape(), &[2]);
}

#[test]
fn stack_tensors_supports_all_dtypes_and_validates_inputs() {
    let budget = Budget::new(1 << 20);

    // Bf16
    let b0 = Tensor::from_bf16_bits(&[0x3f80, 0x4000], &[2], &budget).unwrap();
    let b1 = Tensor::from_bf16_bits(&[0x4040, 0x4080], &[2], &budget).unwrap();
    let stacked_bf16 = stack_tensors(&[b0, b1], &budget).unwrap();
    assert_eq!(stacked_bf16.dtype(), DType::Bf16);
    assert_eq!(stacked_bf16.shape(), &[2, 2]);
    assert_eq!(
        stacked_bf16.bf16_slice().unwrap(),
        &[0x3f80, 0x4000, 0x4040, 0x4080]
    );

    // F16
    let mut s0 = Scratch::<u16>::try_alloc(2, &budget).unwrap();
    s0.as_mut_slice().copy_from_slice(&[0x3c00, 0x4000]);
    let f0 = Tensor::from_half_scratch(s0, DType::F16, &[2]).unwrap();
    let mut s1 = Scratch::<u16>::try_alloc(2, &budget).unwrap();
    s1.as_mut_slice().copy_from_slice(&[0x4200, 0x4400]);
    let f1 = Tensor::from_half_scratch(s1, DType::F16, &[2]).unwrap();
    let stacked_f16 = stack_tensors(&[f0, f1], &budget).unwrap();
    assert_eq!(stacked_f16.dtype(), DType::F16);
    assert_eq!(stacked_f16.shape(), &[2, 2]);
    let mut raw = vec![0u8; 8];
    stacked_f16.write_ne_bytes(&mut raw).unwrap();
    let words: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes(*c))
        .collect();
    assert_eq!(words, vec![0x3c00, 0x4000, 0x4200, 0x4400]);

    // Mismatched shape and dtype errors
    let a = Tensor::zeros(&[2], DType::F32, &budget).unwrap();
    let b = Tensor::zeros(&[3], DType::F32, &budget).unwrap();
    let c = Tensor::zeros(&[2], DType::U32, &budget).unwrap();
    assert!(matches!(
        stack_tensors(&[a.clone(), b], &budget),
        Err(DatasetError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        stack_tensors(&[a, c], &budget),
        Err(DatasetError::DtypeMismatch { .. })
    ));

    // DefaultCollate on 3-tuple
    let t0 = Tensor::from_f32(&[1.0], &[], &budget).unwrap();
    let t1 = Tensor::from_u32(&[2], &[], &budget).unwrap();
    let t2 = Tensor::from_f32(&[3.0], &[], &budget).unwrap();
    let (ca, cb, cc) = DefaultCollate
        .collate(vec![(t0.clone(), t1.clone(), t2.clone())], &budget)
        .unwrap();
    assert_eq!(ca.shape(), &[1]);
    assert_eq!(cb.shape(), &[1]);
    assert_eq!(cc.shape(), &[1]);
}
