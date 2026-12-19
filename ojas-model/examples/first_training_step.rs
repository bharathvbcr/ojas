//! Minimal nanolab GPT training step on the CPU backend.
//!
//! Generates a temporary synthetic headerless u16 token file so no external
//! dataset is required, runs a single `Trainer::step()` on `ModelSpec::tiny()`,
//! prints the finite step loss, and removes the temporary file.
//!
//! Run with:
//! `cargo run --release -p ojas-model --example first_training_step`

use std::path::PathBuf;

use ojas_core::{Budget, Numerics};
use ojas_cpu::CpuBackend;
use ojas_data::TokenBin;
use ojas_model::{
    gpt_train_config, gpt_trainer, init_params, GptProviderConfig, GptTrainerExt, ModelSpec,
};
use ojas_train::schedule::LrSchedule;

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn synthetic_token_bin(
    len: usize,
    vocab: u16,
) -> Result<(TempFile, TokenBin), Box<dyn std::error::Error>> {
    let mut bytes = Vec::with_capacity(len * 2);
    let mut x = 1u32;
    let v = u32::from(vocab);
    for i in 0..len {
        if i % 97 == 0 {
            x = (i as u32 / 97 * 31 + 7) % v;
        } else {
            x = (5 * x + 3) % v;
        }
        bytes.extend_from_slice(&(x as u16).to_le_bytes());
    }
    let path = std::env::temp_dir().join(format!(
        "ojas-first-training-step-{}.bin",
        std::process::id()
    ));
    std::fs::write(&path, &bytes)?;
    let guard = TempFile(path);
    let bin = TokenBin::open_headerless(&guard.0)?;
    Ok((guard, bin))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = ModelSpec::tiny();
    let budget = Budget::new(1 << 30);
    let params = init_params(&spec, 7, &budget)?;
    let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);

    let schedule = LrSchedule::cosine(2, 40)?;
    let train_cfg = gpt_train_config(2, 1337, schedule);
    let provider_cfg = GptProviderConfig::new(2, 32);

    let (_tmp, bin) = synthetic_token_bin(4_096, spec.vocab as u16)?;
    let mut trainer = gpt_trainer(backend, spec, &params, bin, provider_cfg, train_cfg)?;

    let report = trainer.step_sampled()?;
    assert!(
        report.loss.is_finite(),
        "expected finite loss, got {}",
        report.loss
    );
    println!(
        "step={} loss={:.6} grad_norm={:.6} tokens={}",
        report.step, report.loss, report.grad_norm, report.tokens
    );
    Ok(())
}
