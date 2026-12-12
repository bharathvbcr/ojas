use ojas_core::{Budget, DataCursor, Tensor};
use ojas_data::{
    write_pnm_chw, Augment, CounterRng, CsvConfig, CsvDataset, DataError, DataLoader,
    DataLoaderConfig, Dataset, FnCollate, ImageFolderConfig, ImageFolderDataset, MapDataset,
    Normalization, NpyDataset, NpyPairDataset, NpyRowData, SamplePair, TensorBatch,
    TensorBatchCollate, TensorDataset,
};
use ojas_io::npy::{write_npy_f32, write_npy_i64, write_npy_u32};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ojas-dataloader-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

type BatchFingerprint = (Vec<usize>, Vec<u32>, Option<(Vec<usize>, Vec<u32>)>);

fn batch_fingerprint(batch: &TensorBatch) -> BatchFingerprint {
    let x_shape = batch.x.shape().to_vec();
    let x_bits: Vec<u32> = batch
        .x
        .f32_slice()
        .expect("x f32")
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let y = batch.y.as_ref().map(|yt| {
        let shape = yt.shape().to_vec();
        let bits = match yt.dtype() {
            ojas_core::DType::F32 => yt
                .f32_slice()
                .expect("y f32")
                .iter()
                .map(|v| v.to_bits())
                .collect(),
            ojas_core::DType::U32 => yt.u32_slice().expect("y u32").to_vec(),
            other => panic!("unexpected y dtype {other:?}"),
        };
        (shape, bits)
    });
    (x_shape, x_bits, y)
}

#[test]
fn deterministic_random_access_across_worker_counts() {
    let budget = Budget::new(32 * 1024 * 1024);
    let n = 23usize;
    let feat = 6usize;
    let x_data: Vec<f32> = (0..n * feat).map(|i| (i as f32) * 0.125 - 2.0).collect();
    let y_data: Vec<u32> = (0..n).map(|i| (i % 5) as u32).collect();
    let x = Tensor::from_f32(&x_data, &[n, feat], &budget).unwrap();
    let y = Tensor::from_u32(&y_data, &[n], &budget).unwrap();
    let base = TensorDataset::new(x, y).unwrap();

    // Add a deterministic per-sample CounterRng jitter to verify RNG seeding
    // is identical across worker counts.
    let ds = Arc::new(MapDataset::new(
        base,
        |mut sample: SamplePair, rng: &mut CounterRng| {
            let noise = ((rng.next_u64() >> 40) as f32) * 1e-6;
            for v in &mut sample.x {
                *v += noise;
            }
            Ok(sample)
        },
    ));

    let collect_run = |num_workers: usize| {
        let run_budget = Budget::new(16 * 1024 * 1024);
        let cfg = DataLoaderConfig::new(4)
            .with_workers(num_workers)
            .with_prefetch_batches(4)
            .with_shuffle(true)
            .with_seed(98765)
            .with_drop_last(false);
        let mut loader = DataLoader::new(
            Arc::clone(&ds),
            Arc::new(TensorBatchCollate),
            run_budget,
            cfg,
        )
        .unwrap();
        let mut out = Vec::new();
        // 23 samples / batch 4 = 6 batches per epoch -> 14 batches spans > 2 epochs.
        for _ in 0..14 {
            let b = loader.next_batch().unwrap();
            out.push((batch_fingerprint(&b), loader.cursor()));
        }
        out
    };

    let baseline = collect_run(0);
    for workers in [1, 2, 4] {
        let run = collect_run(workers);
        assert_eq!(
            run, baseline,
            "num_workers={workers} diverged from num_workers=0"
        );
    }
}

#[test]
fn deterministic_iterable_across_worker_counts() {
    let dir = TempDir::new("csv-det");
    let csv_path = dir.path().join("data.csv");
    {
        let mut f = File::create(&csv_path).unwrap();
        writeln!(f, "f0,f1,f2,label").unwrap();
        for i in 0..19 {
            writeln!(
                f,
                "{:.4},{:.4},{:.4},{}",
                i as f32 * 0.5,
                -(i as f32) * 0.25,
                (i * i) as f32 * 0.1,
                i % 3
            )
            .unwrap();
        }
    }

    let ds = Arc::new(CsvDataset::open(&csv_path, CsvConfig::classification()).unwrap());

    for drop_last in [false, true] {
        let collect_run = |num_workers: usize| {
            let bdg = Budget::new(8 * 1024 * 1024);
            let cfg = DataLoaderConfig::new(4)
                .with_workers(num_workers)
                .with_prefetch_batches(3)
                .with_drop_last(drop_last)
                .with_seed(11);
            let mut loader =
                DataLoader::from_iterable(Arc::clone(&ds), Arc::new(TensorBatchCollate), bdg, cfg)
                    .unwrap();
            let mut out = Vec::new();
            for _ in 0..10 {
                let batch = loader.next_batch().unwrap();
                out.push((batch_fingerprint(&batch), loader.cursor()));
            }
            out
        };

        let baseline = collect_run(0);
        for workers in [1, 2, 4] {
            let run = collect_run(workers);
            assert_eq!(
                run, baseline,
                "iterable num_workers={workers} drop_last={drop_last} diverged from 0"
            );
        }
    }
}

#[test]
fn cursor_resume_identical_across_worker_counts() {
    let budget = Budget::new(32 * 1024 * 1024);
    let n = 18usize;
    let x_data: Vec<f32> = (0..n * 4).map(|i| i as f32 * 0.25).collect();
    let y_data: Vec<f32> = (0..n).map(|i| i as f32 * -0.5).collect();
    let x = Tensor::from_f32(&x_data, &[n, 4], &budget).unwrap();
    let y = Tensor::from_f32(&y_data, &[n, 1], &budget).unwrap();
    let ds = Arc::new(TensorDataset::new(x, y).unwrap());

    for drop_last in [false, true] {
        let base_cfg = DataLoaderConfig::new(4)
            .with_shuffle(true)
            .with_seed(4242)
            .with_drop_last(drop_last);

        // Full uninterrupted reference run with 0 workers.
        let mut ref_loader = DataLoader::new(
            Arc::clone(&ds),
            Arc::new(TensorBatchCollate),
            Budget::new(8 * 1024 * 1024),
            base_cfg.with_workers(0),
        )
        .unwrap();
        let mut expected = Vec::new();
        for _ in 0..12 {
            let b = ref_loader.next_batch().unwrap();
            expected.push((batch_fingerprint(&b), ref_loader.cursor()));
        }

        // Run first 3 batches with 2 workers, checkpoint cursor, drop loader.
        let mut first_half = DataLoader::new(
            Arc::clone(&ds),
            Arc::new(TensorBatchCollate),
            Budget::new(8 * 1024 * 1024),
            base_cfg.with_workers(2).with_prefetch_batches(4),
        )
        .unwrap();
        for item in expected.iter().take(3) {
            let b = first_half.next_batch().unwrap();
            assert_eq!((batch_fingerprint(&b), first_half.cursor()), *item);
        }
        let checkpoint: DataCursor = first_half.cursor();
        drop(first_half);

        // Resume with 0 workers and with 4 workers; both must match batches 3..12.
        for resume_workers in [0, 4] {
            let mut resumed = DataLoader::resume(
                Arc::clone(&ds),
                Arc::new(TensorBatchCollate),
                Budget::new(8 * 1024 * 1024),
                base_cfg
                    .with_workers(resume_workers)
                    .with_prefetch_batches(3),
                checkpoint,
            )
            .unwrap();
            for (step, item) in expected.iter().enumerate().skip(3) {
                let b = resumed.next_batch().unwrap();
                assert_eq!(
                    (batch_fingerprint(&b), resumed.cursor()),
                    *item,
                    "resume mismatch at step {step} (drop_last={drop_last}, workers={resume_workers})"
                );
            }
        }
    }
}

#[test]
fn iterable_cursor_resume_identical_across_worker_counts() {
    let dir = TempDir::new("csv-resume");
    let csv_path = dir.path().join("rows.csv");
    {
        let mut f = File::create(&csv_path).unwrap();
        writeln!(f, "a,b,y").unwrap();
        for i in 0..15 {
            writeln!(f, "{},{},{}", i as f32, (i * 2) as f32, i as f32 * 0.5).unwrap();
        }
    }
    let ds = Arc::new(CsvDataset::open(&csv_path, CsvConfig::regression()).unwrap());
    let base_cfg = DataLoaderConfig::new(4).with_drop_last(false).with_seed(7);

    let mut ref_loader = DataLoader::from_iterable(
        Arc::clone(&ds),
        Arc::new(TensorBatchCollate),
        Budget::new(4 * 1024 * 1024),
        base_cfg.with_workers(0),
    )
    .unwrap();
    let mut expected = Vec::new();
    for _ in 0..8 {
        let b = ref_loader.next_batch().unwrap();
        expected.push((batch_fingerprint(&b), ref_loader.cursor()));
    }

    let mut first = DataLoader::from_iterable(
        Arc::clone(&ds),
        Arc::new(TensorBatchCollate),
        Budget::new(4 * 1024 * 1024),
        base_cfg.with_workers(2).with_prefetch_batches(3),
    )
    .unwrap();
    for item in expected.iter().take(2) {
        let b = first.next_batch().unwrap();
        assert_eq!((batch_fingerprint(&b), first.cursor()), *item);
    }
    let cursor = first.cursor();
    drop(first);

    for workers in [0, 3] {
        let mut resumed = DataLoader::resume_iterable(
            Arc::clone(&ds),
            Arc::new(TensorBatchCollate),
            Budget::new(4 * 1024 * 1024),
            base_cfg.with_workers(workers).with_prefetch_batches(3),
            cursor,
        )
        .unwrap();
        for (step, item) in expected.iter().enumerate().skip(2) {
            let b = resumed.next_batch().unwrap();
            assert_eq!(
                (batch_fingerprint(&b), resumed.cursor()),
                *item,
                "iterable resume mismatch at step {step} (workers={workers})"
            );
        }
    }
}

#[test]
fn bounded_prefetch_respects_budget_and_releases_on_drop() {
    let parent_budget = Budget::new(64 * 1024 * 1024);
    let n = 32usize;
    let feat = 256usize; // 1024 bytes per sample -> 4096 bytes for x + 16 bytes for y = 4112 bytes/batch.
    let x = Tensor::from_f32(&vec![1.0f32; n * feat], &[n, feat], &parent_budget).unwrap();
    let y = Tensor::from_u32(&vec![0u32; n], &[n], &parent_budget).unwrap();
    let ds = Arc::new(TensorDataset::new(x, y).unwrap());

    let loader_parent = Budget::new(64 * 1024 * 1024);
    let max_prefetch_bytes = 9000u64; // Fits at most 2 batches (2 * 4112 = 8224 <= 9000 < 3 * 4112).
    let cfg = DataLoaderConfig::new(4)
        .with_workers(3)
        .with_prefetch_batches(6)
        .with_max_prefetch_bytes(max_prefetch_bytes)
        .with_shuffle(true)
        .with_seed(123);

    {
        let mut loader = DataLoader::new(
            Arc::clone(&ds),
            Arc::new(TensorBatchCollate),
            loader_parent.clone(),
            cfg,
        )
        .unwrap();

        for _ in 0..10 {
            let batch = loader.next_batch().unwrap();
            assert!(
                loader.budget().peak_bytes() <= max_prefetch_bytes,
                "prefetch peak {} exceeded cap {}",
                loader.budget().peak_bytes(),
                max_prefetch_bytes
            );
            drop(batch);
        }
    }

    // After dropping DataLoader, all prefetched batches and worker threads must be released.
    assert_eq!(
        loader_parent.live_bytes().unwrap(),
        0,
        "dangling Budget reservation after DataLoader drop"
    );
}

#[test]
fn single_batch_budget_backpressures_without_spurious_capacity_error() {
    let parent_budget = Budget::new(64 * 1024 * 1024);
    let n = 32usize;
    let feat = 256usize; // 4112 bytes per batch of 4.
    let x = Tensor::from_f32(&vec![1.0f32; n * feat], &[n, feat], &parent_budget).unwrap();
    let y = Tensor::from_u32(&vec![0u32; n], &[n], &parent_budget).unwrap();
    let ds = Arc::new(TensorDataset::new(x, y).unwrap());

    let loader_parent = Budget::new(64 * 1024 * 1024);
    let max_prefetch_bytes = 5000u64; // Fits 1 batch (4112), never 2 (8224).
    let cfg = DataLoaderConfig::new(4)
        .with_workers(3)
        .with_prefetch_batches(4)
        .with_max_prefetch_bytes(max_prefetch_bytes)
        .with_shuffle(true)
        .with_seed(99);

    {
        let mut loader = DataLoader::new(
            Arc::clone(&ds),
            Arc::new(TensorBatchCollate),
            loader_parent.clone(),
            cfg,
        )
        .unwrap();

        for _ in 0..12 {
            let batch = loader.next_batch().unwrap();
            // Hold the live batch briefly so workers hit budget backpressure before drop.
            std::thread::sleep(std::time::Duration::from_millis(2));
            assert!(
                loader.budget().peak_bytes() <= max_prefetch_bytes,
                "prefetch peak {} exceeded cap {}",
                loader.budget().peak_bytes(),
                max_prefetch_bytes
            );
            drop(batch);
        }
    }

    assert_eq!(loader_parent.live_bytes().unwrap(), 0);
}

#[test]
fn budget_too_small_for_single_batch_returns_error_without_deadlock() {
    let build_budget = Budget::new(1024 * 1024);
    let x = Tensor::from_f32(&vec![1.0f32; 8 * 64], &[8, 64], &build_budget).unwrap();
    let y = Tensor::from_u32(&[1u32; 8], &[8], &build_budget).unwrap();
    let ds = Arc::new(TensorDataset::new(x, y).unwrap());

    for workers in [0, 2] {
        // 1 batch needs 4 * 64 * 4 + 4 * 4 = 1040 bytes; cap at 512 bytes.
        let tiny_budget = Budget::new(512);
        let cfg = DataLoaderConfig::new(4)
            .with_workers(workers)
            .with_prefetch_batches(2);
        let mut loader = DataLoader::new(
            Arc::clone(&ds),
            Arc::new(TensorBatchCollate),
            tiny_budget.clone(),
            cfg,
        )
        .unwrap();
        let before = loader.cursor();
        let err = loader.next_batch().unwrap_err();
        assert!(
            err.is_capacity_exceeded(),
            "expected capacity_exceeded for workers={workers}, got: {err}"
        );
        assert_eq!(loader.cursor(), before, "cursor must not move on error");
        drop(loader);
        assert_eq!(tiny_budget.live_bytes().unwrap(), 0);
    }
}

struct FaultyDataset {
    len: usize,
    fail_at: Option<usize>,
    panic_at: Option<usize>,
}

impl Dataset for FaultyDataset {
    type Item = SamplePair;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize, _rng: &mut CounterRng) -> Result<Self::Item, DataError> {
        if self.panic_at == Some(index) {
            panic!("synthetic dataset panic at {index}");
        }
        if self.fail_at == Some(index) {
            return Err(DataError::from(ojas_core::OjasError::OutOfRange {
                op: "FaultyDataset",
                detail: format!("synthetic io failure at {index}"),
            }));
        }
        Ok(SamplePair::classification(
            vec![index as f32, (index * 2) as f32],
            vec![2],
            (index % 3) as u32,
        ))
    }
}

#[test]
fn worker_errors_and_panics_propagate_without_deadlock() {
    // 1. Error at sample index 5 -> batch 0 (0..4) succeeds, batch 1 (4..8) fails.
    for workers in [0, 3] {
        let ds = Arc::new(FaultyDataset {
            len: 12,
            fail_at: Some(5),
            panic_at: None,
        });
        let budget = Budget::new(1024 * 1024);
        let cfg = DataLoaderConfig::new(4)
            .with_workers(workers)
            .with_prefetch_batches(3);
        let mut loader =
            DataLoader::new(ds, Arc::new(TensorBatchCollate), budget.clone(), cfg).unwrap();
        let b0 = loader.next_batch().unwrap();
        assert_eq!(b0.x.shape(), &[4, 2]);
        let cursor_after_b0 = loader.cursor();
        let err = loader.next_batch().unwrap_err();
        assert!(err.detail().contains("synthetic io failure at 5"));
        assert_eq!(loader.cursor(), cursor_after_b0);
        drop(b0);
        drop(loader);
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    // 2. Worker panic in multi-worker mode converts to DataError cleanly without deadlock.
    let ds = Arc::new(FaultyDataset {
        len: 8,
        fail_at: None,
        panic_at: Some(1),
    });
    let budget = Budget::new(1024 * 1024);
    let cfg = DataLoaderConfig::new(4)
        .with_workers(2)
        .with_prefetch_batches(2);
    let mut loader =
        DataLoader::new(ds, Arc::new(TensorBatchCollate), budget.clone(), cfg).unwrap();
    let err = loader.next_batch().unwrap_err();
    assert!(err.detail().contains("panicked"));
    drop(loader);
    assert_eq!(budget.live_bytes().unwrap(), 0);

    // 3. Corrupt CSV row surfaces clean DataError in multi-worker mode.
    let dir = TempDir::new("csv-bad");
    let bad_csv = dir.path().join("bad.csv");
    fs::write(&bad_csv, "x0,x1,y\n1.0,2.0,0\n3.0,not_a_float,1\n").unwrap();
    let csv_ds = Arc::new(CsvDataset::open(&bad_csv, CsvConfig::classification()).unwrap());
    let mut loader = DataLoader::from_iterable(
        csv_ds,
        Arc::new(TensorBatchCollate),
        Budget::new(1024 * 1024),
        DataLoaderConfig::new(2)
            .with_workers(2)
            .with_prefetch_batches(2),
    )
    .unwrap();
    let err = loader.next_batch().unwrap_err();
    assert!(err.detail().contains("not f32"));
}

#[test]
fn streaming_npy_dataset_and_pair_roundtrip() {
    let dir = TempDir::new("npy-stream");
    let x_path = dir.path().join("x.npy");
    let y_i64_path = dir.path().join("y_i64.npy");
    let y_u32_path = dir.path().join("y_u32.npy");

    let n = 10usize;
    let x_vals: Vec<f32> = (0..n * 3).map(|i| i as f32 * 0.5).collect();
    let y_i64: Vec<i64> = (0..n as i64).map(|i| i % 4).collect();
    let y_u32: Vec<u32> = (0..n as u32).map(|i| i % 4).collect();

    write_npy_f32(&x_path, &[n, 3], &x_vals).unwrap();
    write_npy_i64(&y_i64_path, &[n], &y_i64).unwrap();
    write_npy_u32(&y_u32_path, &[n], &y_u32).unwrap();

    let single = NpyDataset::open(&x_path).unwrap();
    assert_eq!(single.len(), n);
    assert_eq!(single.sample_shape(), &[3]);
    let row4 = single.read_row(4).unwrap();
    assert_eq!(row4.data, NpyRowData::F32(vec![6.0, 6.5, 7.0]));

    for y_path in [&y_i64_path, &y_u32_path] {
        let pair = Arc::new(NpyPairDataset::open(&x_path, y_path).unwrap());
        let bdg = Budget::new(4 * 1024 * 1024);
        let mut loader = DataLoader::new(
            pair,
            Arc::new(TensorBatchCollate),
            bdg,
            DataLoaderConfig::new(4)
                .with_workers(2)
                .with_prefetch_batches(2),
        )
        .unwrap();
        let b0 = loader.next_batch().unwrap();
        assert_eq!(b0.x.shape(), &[4, 3]);
        assert_eq!(b0.x.f32_slice().unwrap(), &x_vals[0..12]);
        assert_eq!(b0.target().unwrap().u32_slice().unwrap(), &[0, 1, 2, 3]);
    }
}

/// Write a minimal uncompressed 24-bit bottom-up BMP (width x height, RGB CHW input).
fn write_bmp24_chw(path: &Path, height: usize, width: usize, chw: &[u8]) {
    let plane = height * width;
    let row_raw = width * 3;
    let row_pad = (row_raw + 3) & !3;
    let pixel_bytes = row_pad * height;
    let file_size = 54 + pixel_bytes;

    let mut buf = vec![0u8; file_size];
    buf[0..2].copy_from_slice(b"BM");
    buf[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    buf[10..14].copy_from_slice(&54u32.to_le_bytes());
    buf[14..18].copy_from_slice(&40u32.to_le_bytes());
    buf[18..22].copy_from_slice(&(width as i32).to_le_bytes());
    buf[22..26].copy_from_slice(&(height as i32).to_le_bytes());
    buf[26..28].copy_from_slice(&1u16.to_le_bytes());
    buf[28..30].copy_from_slice(&24u16.to_le_bytes());

    for y in 0..height {
        let bmp_row = height - 1 - y;
        let off = 54 + bmp_row * row_pad;
        for x in 0..width {
            let idx = y * width + x;
            buf[off + x * 3] = chw[2 * plane + idx]; // B
            buf[off + x * 3 + 1] = chw[plane + idx]; // G
            buf[off + x * 3 + 2] = chw[idx]; // R
        }
    }
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    fs::write(path, &buf).unwrap();
}

#[test]
fn image_folder_ppm_bmp_and_augment_determinism() {
    let dir = TempDir::new("img-folder");
    let (c, h, w) = (3usize, 5usize, 5usize); // odd width exercises BMP 4-byte row padding!
    for (cls_idx, cls) in ["alpha", "beta"].iter().enumerate() {
        for img_idx in 0..4usize {
            let mut chw = vec![0u8; c * h * w];
            for (k, p) in chw.iter_mut().enumerate() {
                *p = ((cls_idx * 50 + img_idx * 17 + k * 7) % 256) as u8;
            }
            if img_idx % 2 == 0 {
                let p = dir.path().join(cls).join(format!("img_{img_idx}.ppm"));
                write_pnm_chw(&p, c, h, w, &chw).unwrap();
            } else {
                let p = dir.path().join(cls).join(format!("img_{img_idx}.bmp"));
                write_bmp24_chw(&p, h, w, &chw);
            }
        }
    }

    let cfg = ImageFolderConfig::default()
        .with_normalization(Normalization::CIFAR10)
        .with_augment(Augment {
            crop_pad: 1,
            flip: true,
        });
    let ds = Arc::new(ImageFolderDataset::open(dir.path(), cfg).unwrap());
    assert_eq!(ds.classes(), &["alpha".to_string(), "beta".to_string()]);
    assert_eq!(ds.len(), 8);

    let run = |workers: usize| {
        let mut loader = DataLoader::new(
            Arc::clone(&ds),
            Arc::new(TensorBatchCollate),
            Budget::new(8 * 1024 * 1024),
            DataLoaderConfig::new(4)
                .with_workers(workers)
                .with_prefetch_batches(3)
                .with_shuffle(true)
                .with_seed(777),
        )
        .unwrap();
        let mut out = Vec::new();
        for _ in 0..4 {
            let b = loader.next_batch().unwrap();
            assert_eq!(b.x.shape(), &[4, 3, 5, 5]);
            out.push((batch_fingerprint(&b), loader.cursor()));
        }
        out
    };

    assert_eq!(run(0), run(3));
}

#[test]
fn custom_collate_fn_works() {
    struct SeqDataset(usize);
    impl Dataset for SeqDataset {
        type Item = u32;
        fn len(&self) -> usize {
            self.0
        }
        fn get(&self, index: usize, _rng: &mut CounterRng) -> Result<Self::Item, DataError> {
            Ok(index as u32)
        }
    }

    let collator = Arc::new(FnCollate(|items: &[u32], budget: &Budget| {
        let t = Tensor::from_u32(items, &[items.len()], budget)?;
        Ok(t)
    }));
    let mut loader = DataLoader::new(
        Arc::new(SeqDataset(10)),
        collator,
        Budget::new(1024 * 1024),
        DataLoaderConfig::new(3)
            .with_workers(2)
            .with_prefetch_batches(2),
    )
    .unwrap();
    let b0 = loader.next_batch().unwrap();
    let b1 = loader.next_batch().unwrap();
    let b2 = loader.next_batch().unwrap();
    let b3 = loader.next_batch().unwrap();
    assert_eq!(b0.u32_slice().unwrap(), &[0, 1, 2]);
    assert_eq!(b1.u32_slice().unwrap(), &[3, 4, 5]);
    assert_eq!(b2.u32_slice().unwrap(), &[6, 7, 8]);
    assert_eq!(b3.u32_slice().unwrap(), &[9]);
}
