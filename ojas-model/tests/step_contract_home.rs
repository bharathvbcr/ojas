//! The Tape providers implement the core step contracts in `ojas-core`
//! (re-exported by `ojas_train::step`). Passing a provider where the core-path bound is
//! required compiles only when the paths name one trait.

use ojas_core::step::{BatchStepProvider, StepProvider};
use ojas_cpu::CpuBackend;
use ojas_model::image_mlp::{ImageMlpProvider, ImageTensorBatch};
use ojas_model::qwen35::TapeStepProvider;
use ojas_model::GptStepProvider;

fn is_core_provider<P: StepProvider>() {}
fn is_core_batch_provider<P: BatchStepProvider<B>, B: ?Sized>() {}

#[test]
fn the_tape_providers_implement_the_core_contract() {
    is_core_provider::<GptStepProvider<CpuBackend>>();
    is_core_provider::<TapeStepProvider<CpuBackend>>();
    is_core_batch_provider::<ImageMlpProvider<CpuBackend>, ImageTensorBatch>();
}
