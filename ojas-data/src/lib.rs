//! Token bins, MNIST/CIFAR-10 image readers and a seeded `f32` image batch
//! sampler, a seeded epoch batch sampler, a counter RNG, and a BPE
//! tokenizer.
//!
//! Twenty strings match tiktoken 0.12.0 `gpt2` `encode_ordinary`
//! ([`bpe::TIKTOKEN_GPT2_BYTE_IDENTITY`] is `verified-20-strings`). That check used
//! the Step-Audio-EditX virtualenv and the local Hugging Face table at
//! `MLSystemsLab/Step-Audio-EditX/funasr_detach/models/whisper/utils/assets/gpt2`
//! (`vocab.json`, `merges.txt`); it did not download ranks and it is not a
//! million-line check. System `python3` does not import tiktoken. The test now
//! runs against the vendored `testdata/gpt2` (MIT; source and SHA-256 in its
//! README) and fails rather than skips when that table is missing.
//! [`bpe::fixture_bpe`] is a separate tiny vocabulary.
//!
//! Token files are read with `File` positioned reads. There is no `memmap2`
//! dependency.

#![forbid(unsafe_code)]

mod bpe;
mod error;
mod gpt2_class;
mod image;
mod rng;
mod sampler;
mod tokens;

pub use bpe::{
    bytes_to_unicode, check_gpt2_pre_tokenizer, fixture_bpe, gpt2_split, load_hf_gpt2,
    load_hf_gpt2_dir, Bpe, BpeBuilder, ENDOFTEXT, TIKTOKEN_GPT2_BYTE_IDENTITY,
};
pub use error::DataError;
pub use image::{
    augment_draw, Augment, AugmentDraw, ImageBatchSampler, ImageError, ImageSamplerConfig,
    ImageSet, Normalization, CIFAR10_CHANNELS, CIFAR10_RECORD_BYTES, CIFAR10_SIDE, MAX_CHANNELS,
    MNIST_IMAGES_MAGIC, MNIST_LABELS_MAGIC, NUM_CLASSES,
};
pub use rng::CounterRng;
pub use sampler::{
    Batch, BatchSampler, SamplerConfig, SamplerRngState, RNG_GENERATOR_FEISTEL4_SPLITMIX64,
    RNG_STATE_BYTES, RNG_STATE_VERSION,
};
pub use tokens::{
    BinLayout, TokenBin, TokenWidth, FINEWEB_HEADER_BYTES, FINEWEB_MAGIC, FINEWEB_U32_MAGIC,
    FINEWEB_U32_VERSION, FINEWEB_VERSION,
};

/// Commonly used dataset, token-loader, sampler, and tokenizer items.
///
/// ```
/// use ojas_data::prelude::*;
///
/// let mut rng = CounterRng::new(42);
/// let _ = rng.next_u64();
/// ```
pub mod prelude {
    pub use crate::bpe::Bpe;
    pub use crate::error::DataError;
    pub use crate::image::{ImageBatchSampler, ImageSet};
    pub use crate::rng::CounterRng;
    pub use crate::sampler::{Batch, BatchSampler, SamplerConfig};
    pub use crate::tokens::TokenBin;
}

#[doc(hidden)]
pub use ojas_core::DType;
