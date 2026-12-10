//! Minimal CPU training step using [`ModelSpec::tiny`] and [`Trainer`].
//!
//! Run with:
//!
//! ```sh
//! cargo run --release -p ojas-model --example first_training_step
//! ```

use std::path::PathBuf;

use ojas_core::{Budget, Numerics};
use ojas_cpu::{CosineSchedule, CpuBackend, LrSchedule};
use ojas_data::TokenBin;
use ojas_model::{init_params, ModelSpec, TrainConfig, Trainer};

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn write_tiny_tokens(vocab: usize, count: usize) -> std::io::Result<TempFile> {
    let path = std::env::temp_dir().join(format!(
        "ojas-first-training-step-{}.bin",
        std::process::id()
    ));
    let mut bytes = Vec::with_capacity(count * 2);
    let mut tok = 1u32;
    let vocab_u32 = u32::try_from(vocab).expect("vocab fits in u32");
    for i in 0..count {
        if i % 97 == 0 {
            tok = ((i as u32 / 97) * 31 + 7) % vocab_u32;
        } else {
            tok = (5 * tok + 3) % vocab_u32;
        }
        bytes.extend_from_slice(&(tok as u16).to_le_bytes());
    }
    std::fs::write(&path, &bytes)?;
    Ok(TempFile(path))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = ModelSpec::tiny();
    let budget = Budget::new(1 << 30);
    let params = init_params(&spec, 7, &budget)?;

    let schedule = LrSchedule::Cosine(CosineSchedule::new(2, 40)?);
    let cfg = TrainConfig::nanolab(2, 32, 2, 1337, schedule);

    let tmp = write_tiny_tokens(spec.vocab, 4_096)?;
    let bin = TokenBin::open_headerless(&tmp.0)?;

    let backend = CpuBackend::new(budget).with_numerics(Numerics::Exact);
    let mut trainer = Trainer::new(backend, spec, &params, bin, cfg)?;

    let report = trainer.step()?;
    assert!(
        report.loss.is_finite(),
        "expected finite loss, got {}",
        report.loss
    );
    println!("step={} loss={:.6}", report.step, report.loss);
    Ok(())
}
