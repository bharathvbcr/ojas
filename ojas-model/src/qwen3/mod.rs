//! The Qwen 3 pure dense text model (`Qwen3ForCausalLM` / `Qwen3Model`)
//! written once over [`crate::Graph`], sibling to [`crate::qwen35`].
//!
//! Qwen 3 dense uses pure full-attention layers with ungated query projections,
//! per-head RMS QK-norm (plain scale `w`, not `1 + w`), full half-split RoPE,
//! SwiGLU MLP, `model.` Hugging Face tensor prefixes, and an optional untied
//! `lm_head.weight` (required for `Qwen3-8B`).
//!
//! - [`Qwen3Spec`]: validated dense shape, [`Qwen3Spec::qwen3_8b`] /
//!   [`Qwen3Spec::tiny`] presets, and fail-closed
//!   [`Qwen3Spec::from_hf_config_json`] (rejecting sparse MoE keys and any
//!   unknown key).
//! - [`Qwen3Params`], [`hf_tensors`], [`init_params`], [`load_hf`], and
//!   [`load_hf_from_path`]: parameter layout and single/multi-shard Hugging
//!   Face SafeTensors loading via [`ojas_io::TensorSource`] /
//!   [`ojas_io::CheckpointView`].
//! - [`Qwen3Tables`], [`bind`], [`bind_frozen`], [`forward_hidden`],
//!   [`forward_logits`], and [`forward_loss`]: full-attention forward pass over
//!   [`crate::Graph`] (`Eval` and `Tape`).

mod forward;
mod params;
mod spec;

pub use forward::{bind, bind_frozen, forward_hidden, forward_logits, forward_loss, Qwen3Tables};
pub use params::{
    hf_tensors, init_params, load_hf, load_hf_from_path, HfTensor, Qwen3AttnParams,
    Qwen3LayerParams, Qwen3Params, LM_HEAD_NAME, MODEL_PREFIX,
};
pub use spec::Qwen3Spec;
