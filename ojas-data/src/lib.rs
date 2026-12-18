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
//!
//! # Example
//!
//! ```
//! use ojas_data::{BatchSampler, SamplerConfig, TokenBin};
//!
//! let mut bytes = Vec::with_capacity(128 * 2);
//! for i in 0..128u16 {
//!     bytes.extend_from_slice(&(i % 64).to_le_bytes());
//! }
//! let path = std::env::temp_dir().join(format!("ojas-data-doc-{}.bin", std::process::id()));
//! std::fs::write(&path, &bytes)?;
//!
//! let bin = TokenBin::open_headerless(&path)?;
//! let mut sampler = BatchSampler::new(&bin, SamplerConfig { seq_len: 8, batch: 2, seed: 7 })?;
//! let batch = sampler.next_batch()?;
//! let _ = std::fs::remove_file(&path);
//!
//! assert_eq!(batch.x.len(), 16);
//! assert_eq!(batch.y[0], batch.x[1]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod bpe;
mod dataloader;
mod dataset;
mod error;
mod gpt2_class;
mod image;
mod nfc;
mod rng;
mod sampler;
mod tokens;

pub use bpe::{
    bytes_to_unicode, check_gpt2_pre_tokenizer, fixture_bpe, gpt2_split, load_hf_gpt2,
    load_hf_gpt2_dir, load_hf_tokenizer_json, Bpe, BpeBuilder, ENDOFTEXT, HF_TEXT_CAP,
    TIKTOKEN_GPT2_BYTE_IDENTITY,
};
pub use dataloader::{stack_tensors, Collate, DataLoader, DataLoaderConfig, DefaultCollate};
pub use dataset::{
    load_npy_tensor, Dataset, DatasetError, ImageDataset, PreferencePair, PreferencePairDataset,
    TensorDataset,
};
pub use error::DataError;
pub use image::{
    augment_draw, Augment, AugmentDraw, ImageBatchSampler, ImageError, ImageSamplerConfig,
    ImageSet, Normalization, CIFAR10_CHANNELS, CIFAR10_RECORD_BYTES, CIFAR10_SIDE, MAX_CHANNELS,
    MNIST_IMAGES_MAGIC, MNIST_LABELS_MAGIC, NUM_CLASSES,
};
pub use ojas_core::DataCursor;
pub use rng::CounterRng;
pub use sampler::{
    Batch, BatchSampler, MultiShardPacker, PackedBatch, PackedPrefetchSampler, PackedSamplerConfig,
    PackedSamplerState, PrefetchSampler, SamplerConfig, SamplerRngState, DEFAULT_PREFETCH_STEPS,
    MAX_PREFETCH_STEPS, PACKED_IGNORE_TARGET, PACKED_STATE_BYTES, PACKED_STATE_VERSION,
    RNG_GENERATOR_FEISTEL4_SPLITMIX64, RNG_STATE_BYTES, RNG_STATE_VERSION,
};
pub use tokens::{
    write_fineweb_u16, write_fineweb_u32, write_headerless_u16, write_headerless_u32, BinLayout,
    TokenBin, TokenBinWriter, TokenWidth, FINEWEB_HEADER_BYTES, FINEWEB_MAGIC, FINEWEB_U32_MAGIC,
    FINEWEB_U32_VERSION, FINEWEB_VERSION,
};

#[doc(hidden)]
pub use ojas_core::DType;

/// Curated user-facing data loading, sampling, and tokenizer types for `ojas-data`.
pub mod prelude {
    pub use crate::{
        load_npy_tensor, stack_tensors, Batch, BatchSampler, BinLayout, Bpe, BpeBuilder, Collate,
        CounterRng, DataError, DataLoader, DataLoaderConfig, Dataset, DatasetError, DefaultCollate,
        ImageBatchSampler, ImageDataset, ImageError, ImageSamplerConfig, ImageSet, Normalization,
        PreferencePair, PreferencePairDataset, SamplerConfig, SamplerRngState, TensorDataset,
        TokenBin, TokenWidth,
    };
}
