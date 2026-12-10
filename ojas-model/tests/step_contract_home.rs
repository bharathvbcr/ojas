//! The Tape providers implement the core step contracts in `ojas-core`
//! (re-exported by `ojas_train::lappi::step`).

use ojas_core::step::{BatchStepProvider, StepProvider};
use ojas_cpu::CpuBackend;
use ojas_model::image_mlp::{ImageMlpProvider, ImageTensorBatch};
use ojas_model::qwen35::TapeStepProvider;

fn is_core_provider<P: StepProvider>() {}
fn is_core_batch_provider<P: BatchStepProvider<B>, B: ?Sized>() {}

#[test]
fn the_tape_providers_implement_the_core_contract() {
    is_core_provider::<TapeStepProvider<CpuBackend>>();
    is_core_batch_provider::<ImageMlpProvider<CpuBackend>, ImageTensorBatch>();
}
