//! The nanolab GPT, written once (`docs/framework-design.md` §1-§3).
//!
//! - [`ModelSpec`]: the shape, with [`ModelSpec::nanolab_124m`] and the CI
//!   [`ModelSpec::tiny`].
//! - [`param_table`]: nanolab `state_dict` names, shapes, init rule and
//!   optimizer group; [`ModelParams`] is the typed view of that table.
//! - [`init_params`]: order-independent init, one `CounterRng` per name.
//!   [`load_model`] reads a safetensors file with the same names and its
//!   `ojas.spec` metadata.
//! - [`Graph`]: one op vocabulary with two executors, `ojas_autograd::Tape`
//!   (training) and [`Eval`] (eager). [`block`] is the nanolab block over
//!   any `Graph`; [`forward_loss`] ends in the fused tied-head CE, with
//!   each block optionally a checkpointed segment ([`ActivationCheckpoint`]).
//! - [`qwen35`]: the Qwen3.5 hybrid text tower (gated delta net and gated
//!   attention layers) over the same [`Graph`], loaded from a Hugging Face
//!   checkpoint.
//! - [`GptStepProvider`]: the §3 step on any `Backend`, implementing
//!   [`ojas_core::step::StepProvider`] for the unified
//!   [`ojas_train::trainer::Trainer`]; [`GptTrainerExt::save`] and
//!   [`resume_gpt_trainer`] for the §4 checkpoint directory.
//!
//! # Example
//!
//! ```
//! use ojas_core::{Budget, Numerics};
//! use ojas_cpu::CpuBackend;
//! use ojas_data::TokenBin;
//! use ojas_model::{
//!     gpt_train_config, gpt_trainer, init_params, GptProviderConfig, GptTrainerExt, ModelSpec,
//! };
//! use ojas_train::schedule::LrSchedule;
//!
//! let spec = ModelSpec::tiny();
//! let params = init_params(&spec, 7, &Budget::new(1 << 30))?;
//! let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
//!
//! let mut bytes = Vec::with_capacity(256 * 2);
//! for i in 0..256u16 {
//!     bytes.extend_from_slice(&((i * 5 + 3) % (spec.vocab as u16)).to_le_bytes());
//! }
//! let path = std::env::temp_dir().join(format!("ojas-model-doc-{}.bin", std::process::id()));
//! std::fs::write(&path, &bytes)?;
//! let bin = TokenBin::open_headerless(&path)?;
//!
//! let schedule = LrSchedule::cosine(2, 40)?;
//! let train_cfg = gpt_train_config(1, 1337, schedule);
//! let provider_cfg = GptProviderConfig::new(1, 8);
//! let mut trainer = gpt_trainer(backend, spec, &params, bin, provider_cfg, train_cfg)?;
//! let report = trainer.step_sampled()?;
//! let _ = std::fs::remove_file(&path);
//! assert!(report.loss.is_finite());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod block;
mod checkpoint;
pub mod gguf_load;
mod graph;
pub mod image_mlp;
mod init;
mod json;
mod load;
pub mod lora;
mod names;
pub mod onnx_exec;
pub mod preflight;
pub mod qwen35;
mod spec;
mod trainer;

pub use gguf_load::{GgufFeedForward, GgufLinear};
pub use onnx_exec::{OnnxLowerError, OnnxProgram};

pub use block::{
    bind, bind_frozen, block, block_with, block_with_lora, causal_attention, forward_hidden,
    forward_hidden_with_lora, forward_logits, forward_logits_with_lora, forward_loss,
    forward_loss_with_lora, ActivationCheckpoint, BlockOut, Rope,
};
pub use checkpoint::{
    check_save_target, resume_gpt_trainer, SaveError, SavePoll, MODEL_FILE, OPTIM_FILE,
    RUN_METADATA_KEY, STATE_FILE, STATE_FORMAT, STEP_METADATA_KEY,
};
pub use graph::{Eval, Graph};
pub use init::{fnv1a, init_params, init_values};
pub use load::{
    load_model, load_model_from_path, load_params, load_spec, COMPILED_PREFIX, LM_HEAD,
};
pub use lora::{BlockLora, LoraConfig, LoraError, LoraPair, LoraTargets, ModelLora};
pub use names::{
    block_param_count, param_bytes, param_count, param_table, BlockParams, Init, ModelParams,
    ParamInfo, BLOCK_PARAMS, INIT_STD,
};
pub use ojas_train::trainer::{NonFinitePolicy, TrainConfig, TrainState, Trainer};
pub use spec::{
    swiglu_hidden, ModelArch, ModelSpec, MAX_LAYERS, SPEC_ARCH, SPEC_FORMAT, SPEC_FORMAT_V2,
    SPEC_FORMAT_V3, SPEC_METADATA_KEY,
};
pub use trainer::{
    gpt_train_config, gpt_trainer, gpt_trainer_with_lora, GptProviderConfig, GptStepProvider,
    GptTrainerExt, MomentsRef, StepReport, DEFAULT_CE_CHUNK, NANOLAB_ADAM_LR, NANOLAB_GRAD_CLIP,
    NANOLAB_MATRIX_LR,
};

/// Curated user-facing model, graph, and trainer types for `ojas-model`.
pub mod prelude {
    pub use crate::{
        gpt_train_config, gpt_trainer, init_params, load_model, load_params, load_spec,
        resume_gpt_trainer, ActivationCheckpoint, Eval, GptProviderConfig, GptStepProvider,
        GptTrainerExt, Graph, ModelParams, ModelSpec, NonFinitePolicy, StepReport, TrainConfig,
        TrainState, Trainer,
    };
}

/// Host tensor written straight into `backend`'s storage via [`ojas_core::upload_from`].
struct HostTensorSource(ojas_core::Tensor);

impl ojas_core::HostSource for HostTensorSource {
    fn write(&mut self, sink: &mut ojas_core::HostSink<'_>) -> Result<(), ojas_core::OjasError> {
        match (sink, self.0.host_slice()?) {
            (ojas_core::HostSink::F32(s), ojas_core::HostSlice::F32(v)) => {
                s.extend(v);
                Ok(())
            }
            (ojas_core::HostSink::Bf16(s), ojas_core::HostSlice::Bf16(v)) => {
                s.extend(v);
                Ok(())
            }
            (ojas_core::HostSink::F16(s), ojas_core::HostSlice::F16(v)) => {
                s.extend(v);
                Ok(())
            }
            (sink, slice) => Err(ojas_core::OjasError::Dtype {
                op: "upload_host_tensor",
                expected: sink.dtype(),
                got: slice.dtype(),
            }),
        }
    }
}

/// Place `tensor` onto `backend` through [`ojas_core::upload_from`] when it is a
/// contiguous host float tensor (`F32`, `Bf16`, or `F16`), falling back to
/// `backend.upload` otherwise.
pub(crate) fn upload_host_tensor<B: ojas_core::BackendCore + ?Sized>(
    backend: &B,
    tensor: &ojas_core::Tensor,
) -> Result<ojas_core::Tensor, ojas_core::OjasError> {
    if tensor.device().is_none()
        && tensor.is_contiguous()?
        && matches!(
            tensor.dtype(),
            ojas_core::DType::F32 | ojas_core::DType::Bf16 | ojas_core::DType::F16
        )
    {
        ojas_core::upload_from(
            backend,
            tensor.shape(),
            tensor.dtype(),
            HostTensorSource(tensor.clone()),
        )
        .map(|(t, _)| t)
    } else {
        backend.upload(tensor)
    }
}
