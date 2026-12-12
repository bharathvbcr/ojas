//! Benchmark comparing synchronous (`num_workers = 0`) vs background-prefetched
//! (`num_workers = 2` / `4`) disk-backed batch loading overlapped with a device
//! step.

use ojas_core::Budget;
use ojas_data::{
    write_pnm_chw, Augment, DataLoader, DataLoaderConfig, ImageFolderConfig, ImageFolderDataset,
    Normalization, TensorBatchCollate,
};
use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("ojas-prefetch-bench-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);

    let (c, h, w) = (3usize, 64usize, 64usize);
    let num_images = 64usize;
    let mut pixels = vec![0u8; c * h * w];
    for i in 0..num_images {
        let cls = if i % 2 == 0 { "class_a" } else { "class_b" };
        for (k, p) in pixels.iter_mut().enumerate() {
            *p = ((i * 31 + k * 13) % 256) as u8;
        }
        let path = dir.join(cls).join(format!("img_{i:04}.ppm"));
        write_pnm_chw(&path, c, h, w, &pixels)?;
    }

    let img_cfg = ImageFolderConfig::default()
        .with_normalization(Normalization::CIFAR10)
        .with_augment(Augment::CIFAR10);
    let ds = Arc::new(ImageFolderDataset::open(&dir, img_cfg)?);

    let steps = 24usize;
    let simulated_device_step = Duration::from_millis(4);

    println!(
        "Disk-backed ImageFolderDataset ({num_images} x {c}x{h}x{w} PPM, batch=8, steps={steps}, device_step={}ms):",
        simulated_device_step.as_millis()
    );

    let mut sync_ms = 0.0f64;
    for workers in [0usize, 2, 4] {
        let budget = Budget::new(64 * 1024 * 1024);
        let cfg = DataLoaderConfig::new(8)
            .with_workers(workers)
            .with_prefetch_batches(4)
            .with_shuffle(true)
            .with_seed(42);
        let mut loader =
            DataLoader::new(Arc::clone(&ds), Arc::new(TensorBatchCollate), budget, cfg)?;

        // Warm up one batch.
        let _ = loader.next_batch()?;

        let t0 = Instant::now();
        for _ in 0..steps {
            let batch = loader.next_batch()?;
            // Simulate GPU forward/backward step overlapping with background host prefetch.
            std::thread::sleep(simulated_device_step);
            drop(batch);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let per_step_ms = elapsed_ms / steps as f64;
        if workers == 0 {
            sync_ms = per_step_ms;
        }
        let speedup = sync_ms / per_step_ms;
        println!(
            "  num_workers={workers}: total={elapsed_ms:.2} ms | per_step={per_step_ms:.2} ms | speedup={speedup:.2}x"
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
