//! Round-trip integration tests driving `ojas-nn::Trainer::step` with
//! streaming `.npy`, CSV, and `ImageFolderDataset` readers via `DataLoader`.

use ojas_core::{AdamWConfig, Budget, Conv2dParams};
use ojas_cpu::CpuBackend;
use ojas_data::{
    write_pnm_chw, CsvConfig, CsvDataset, DataLoader, DataLoaderConfig, ImageFolderConfig,
    ImageFolderDataset, NpyPairDataset, TensorBatchCollate,
};
use ojas_io::npy::write_npy_f32;
use ojas_nn::{
    AdamW, Conv2d, Flatten, Linear, LrSchedule, ParamStore, Relu, Sequential, Trainer,
    TrainerConfig,
};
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
            "ojas-nn-dataloader-{prefix}-{}-{id}",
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

#[test]
fn train_regression_mlp_with_streaming_npy_dataloader() {
    let dir = TempDir::new("npy");
    let x_path = dir.path().join("x.npy");
    let y_path = dir.path().join("y.npy");

    // y = 2 * x0 - 1.5 * x1 + 0.5 * x2 - 0.25
    let n = 64usize;
    let mut x_data = Vec::with_capacity(n * 3);
    let mut y_data = Vec::with_capacity(n);
    for i in 0..n {
        let x0 = (i as f32 / n as f32) * 2.0 - 1.0;
        let x1 = ((i * 7 % n) as f32 / n as f32) * 2.0 - 1.0;
        let x2 = ((i * 13 % n) as f32 / n as f32) * 2.0 - 1.0;
        x_data.extend_from_slice(&[x0, x1, x2]);
        y_data.push(2.0 * x0 - 1.5 * x1 + 0.5 * x2 - 0.25);
    }
    write_npy_f32(&x_path, &[n, 3], &x_data).unwrap();
    write_npy_f32(&y_path, &[n, 1], &y_data).unwrap();

    let budget = Budget::new(64 * 1024 * 1024);
    let backend = CpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let model = Sequential::<CpuBackend>::new()
        .push(Linear::new("fc1", 3, 16, true, 1, &budget, &mut store).unwrap())
        .push(Relu)
        .push(Linear::new("fc2", 16, 1, true, 2, &budget, &mut store).unwrap());

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(5e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(5e-2)).unwrap();

    let ds = Arc::new(NpyPairDataset::open(&x_path, &y_path).unwrap());
    let mut loader = DataLoader::new(
        ds,
        Arc::new(TensorBatchCollate),
        budget.clone(),
        DataLoaderConfig::new(16)
            .with_workers(2)
            .with_prefetch_batches(3)
            .with_max_prefetch_bytes(256 * 1024)
            .with_shuffle(true)
            .with_seed(17),
    )
    .unwrap();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..40 {
        let batch = loader.next_batch().unwrap();
        let report = trainer
            .step(&[batch], |tape, b| {
                let x_var = tape.frozen_leaf(b.x.clone())?;
                let y_var = tape.frozen_leaf(b.target().unwrap().clone())?;
                let pred = model.forward_tape(tape, x_var)?;
                tape.mse_loss(pred, y_var)
            })
            .unwrap();
        assert!(report.loss.is_finite());
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }
    assert!(
        last_loss < first_loss * 0.25,
        "streaming npy training did not converge: {first_loss:.4} -> {last_loss:.4}"
    );
}

#[test]
fn train_classifier_with_streaming_csv_dataloader() {
    let dir = TempDir::new("csv");
    let csv_path = dir.path().join("classify.csv");
    {
        let mut f = File::create(&csv_path).unwrap();
        writeln!(f, "x0,x1,label").unwrap();
        for i in 0..64 {
            let label = i % 2;
            let sign = if label == 0 { -1.0f32 } else { 1.0f32 };
            let jitter = ((i % 7) as f32 - 3.0) * 0.05;
            writeln!(f, "{:.4},{:.4},{label}", sign + jitter, sign * 0.8 - jitter).unwrap();
        }
    }

    let budget = Budget::new(64 * 1024 * 1024);
    let backend = CpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let model = Sequential::<CpuBackend>::new()
        .push(Linear::new("fc1", 2, 12, true, 10, &budget, &mut store).unwrap())
        .push(Relu)
        .push(Linear::new("head", 12, 2, true, 11, &budget, &mut store).unwrap());

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(5e-2, 0.0),
        &budget,
    )
    .unwrap();
    let mut trainer = Trainer::new(backend, opt, TrainerConfig::new(5e-2)).unwrap();

    let ds = Arc::new(CsvDataset::open(&csv_path, CsvConfig::classification()).unwrap());
    let mut loader = DataLoader::from_iterable(
        ds,
        Arc::new(TensorBatchCollate),
        budget.clone(),
        DataLoaderConfig::new(16)
            .with_workers(2)
            .with_prefetch_batches(3)
            .with_seed(5),
    )
    .unwrap();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..30 {
        let batch = loader.next_batch().unwrap();
        let report = trainer
            .step(&[batch], |tape, b| {
                let x_var = tape.frozen_leaf(b.x.clone())?;
                let logits = model.forward_tape(tape, x_var)?;
                tape.cross_entropy(logits, b.target().unwrap().clone(), None)
            })
            .unwrap();
        assert!(report.loss.is_finite());
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }
    assert!(
        last_loss < first_loss * 0.25,
        "streaming csv training did not converge: {first_loss:.4} -> {last_loss:.4}"
    );
}

#[test]
fn train_cnn_with_image_folder_dataloader() {
    let dir = TempDir::new("img");
    let (c, h, w) = (3usize, 8usize, 8usize);
    // Class 0 ("dark"): low pixel intensities; Class 1 ("light"): high pixel intensities.
    for i in 0..16usize {
        let dark = vec![(20 + (i % 15) * 2) as u8; c * h * w];
        let light = vec![(210 + (i % 15) * 2) as u8; c * h * w];
        write_pnm_chw(
            &dir.path().join("dark").join(format!("d_{i:02}.ppm")),
            c,
            h,
            w,
            &dark,
        )
        .unwrap();
        write_pnm_chw(
            &dir.path().join("light").join(format!("l_{i:02}.ppm")),
            c,
            h,
            w,
            &light,
        )
        .unwrap();
    }

    let budget = Budget::new(64 * 1024 * 1024);
    let backend = CpuBackend::new(budget.clone());
    let mut store = ParamStore::new();
    let cp = Conv2dParams {
        stride: [2, 2],
        padding: [1, 1],
        dilation: [1, 1],
        groups: 1,
    };
    let model = Sequential::<CpuBackend>::new()
        .push(Conv2d::new("conv1", 3, 6, [3, 3], cp, true, 1, &budget, &mut store).unwrap())
        .push(Relu)
        .push(Flatten { start_dim: 1 })
        .push(Linear::new("head", 6 * 4 * 4, 2, true, 2, &budget, &mut store).unwrap());

    let opt = AdamW::new(
        &backend,
        store.trainable(),
        AdamWConfig::nanolab(3e-2, 0.0),
        &budget,
    )
    .unwrap();
    let cfg = TrainerConfig {
        grad_accum_steps: 1,
        max_grad_norm: Some(5.0),
        lr_schedule: LrSchedule::Constant(3e-2),
    };
    let mut trainer = Trainer::new(backend, opt, cfg).unwrap();

    let ds = Arc::new(ImageFolderDataset::open(dir.path(), ImageFolderConfig::default()).unwrap());
    let mut loader = DataLoader::new(
        ds,
        Arc::new(TensorBatchCollate),
        budget.clone(),
        DataLoaderConfig::new(8)
            .with_workers(2)
            .with_prefetch_batches(3)
            .with_shuffle(true)
            .with_seed(99),
    )
    .unwrap();

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for step in 0..25 {
        let batch = loader.next_batch().unwrap();
        let report = trainer
            .step(&[batch], |tape, b| {
                let x_var = tape.frozen_leaf(b.x.clone())?;
                let logits = model.forward_tape(tape, x_var)?;
                tape.cross_entropy(logits, b.target().unwrap().clone(), None)
            })
            .unwrap();
        assert!(report.loss.is_finite());
        if step == 0 {
            first_loss = report.loss;
        }
        last_loss = report.loss;
    }
    assert!(
        last_loss < first_loss * 0.25,
        "image_folder cnn training did not converge: {first_loss:.4} -> {last_loss:.4}"
    );
}
