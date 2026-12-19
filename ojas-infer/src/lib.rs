//! Nanolab GPT inference.
//!
//! The model is defined once, in `ojas-model`: [`GptConfig`] is its
//! [`ojas_model::ModelSpec`] and [`GptWeights`] its
//! [`ojas_model::ModelParams`], under nanolab's `state_dict` names. The
//! whole-sequence forward is `ojas_model::Eval` through
//! [`ojas_model::forward_logits`].
//!
//! - [`CpuGpt`] is the host path: [`DeviceDecoder`]'s step on an
//!   [`ojas_cpu::CpuBackend`] against a caller-owned host [`KvCache`].
//! - [`DeviceDecoder`] decodes on any [`ojas_core::Backend`] with the KV
//!   cache resident there: prefill and decode through `Eval` with
//!   `kv_cache_write` and `cached_attention_forward`, one logit-row
//!   readback per call, sampling on the host. It runs grouped-query
//!   attention.
//!
//! Both decode with [`argmax_token`] or [`sample_token`] (temperature, top-k
//! and top-p from a seeded [`SplitMix64`]) through one shared loop.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod batch_scheduler;
mod cache;
mod decode;
mod device;
mod gpt;
mod paged;
mod qwen35;
mod readback;
mod sample;
mod scheduler;

pub use batch_scheduler::{
    BatchScheduler, BatchSchedulerConfig, BatchSequenceRequest, CancelReason, FinishReason,
    PoolStats, RequestId, StepEvent,
};
pub use cache::KvCacheDType;
pub use device::{DeviceDecoder, HostTraffic};
pub use gpt::{argmax_token, BlockWeights, CpuGpt, GptConfig, GptWeights, KvCache};
pub use ojas_model::qwen35::Qwen35CacheSnapshot;
pub use ojas_model::{BlockParams, ModelParams, ModelSpec};
pub use paged::{BlockTable, PagedKvConfig, PagedKvPool};
pub use qwen35::Qwen35Decoder;
pub use sample::{
    apply_penalties, sample_token, sample_token_with_history, GenerateConfig, SamplingConfig,
    SplitMix64,
};
pub use scheduler::{
    token_logprob, ContinuousBatchScheduler, SchedulerConfig, ScoreOutput, SequenceId,
    SequenceOutput, SequenceRequest, StepReport,
};

#[doc(hidden)]
pub use ojas_core::OjasError;
