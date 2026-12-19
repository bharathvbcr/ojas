//! Safetensors and checkpoint v1 file IO.
//!
//! The header length cap is [`safetensors::MAX_HEADER_BYTES`] (100_000_000).
//! Tensor ranges must tile the data buffer. [`safetensors::SafeTensors::read_into`]
//! loads one range with a positioned read. Safetensors F32, BF16, F16, I64
//! and U16 are read and written; BF16 and F16 decode to f32 exactly and
//! encode with round-to-nearest-even ([`f32_to_bf16`], [`f32_to_f16`]).
//!
//! [`SafeTensors::read_into_slab`] and [`SafeTensors::read_into_sink`] read a
//! list of tensors straight into caller storage at a named alignment (an
//! unaligned caller slice is fine); [`OwnedSlab`] is such storage charged to a
//! `Budget`. [`SafeTensors::read_tensor_into`] reads one tensor by name.
//!
//! [`SafeTensorsWriter`] streams a file one tensor at a time after writing
//! the header up front; [`encode_safetensors`] and [`write_safetensors`] are
//! built on it. [`SafeTensors::from_file`] reads a file the caller opened.
//! [`replace_dir_with`] swaps in a whole directory; its docs give what a
//! reader sees if the writer dies at each step.
//!
//! [`read_affine_quantized`] reads one MLX affine-quantised linear (q8 or q4) into an
//! `ojas_core::AffineQuantized`, and [`affine_spec_from_config`] reads the config block that names
//! its width and group size; refusals are the typed [`AffineLoadError`].
//!
//! [`json`] reads strict JSON and, through [`JsonValue::render`] and
//! [`JsonObj`], writes it compactly; [`npy`] reads `.npy` goldens.
//!
//! [`sha256`] is the workspace's one SHA-256 (streaming, one-shot, and
//! [`sha256::file_sha256_hex`], a digest of a file read in bounded chunks).
//!
//! # Example
//!
//! ```
//! use ojas_io::{encode_safetensors, SafeTensors, StDtype, TensorOut};
//!
//! let mut raw = Vec::with_capacity(8);
//! for v in [1.5f32, -2.25] {
//!     raw.extend_from_slice(&v.to_le_bytes());
//! }
//! let encoded = encode_safetensors(
//!     &[TensorOut { name: "w", dtype: StDtype::F32, shape: &[2], data: &raw }],
//!     &[],
//! )?;
//! let st = SafeTensors::parse(&encoded)?;
//! let (shape, values) = st.read_f32("w")?;
//! assert_eq!(shape, vec![2]);
//! assert_eq!(values, vec![1.5, -2.25]);
//! # Ok::<(), ojas_io::IoError>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod affine;
mod checkpoint;
mod error;
pub mod gguf;
pub mod gguf_quant;
pub mod half;
pub mod json;
mod json_write;
pub mod npy;
pub mod onnx;
pub mod onnx_graph;
mod open;
mod posread;
mod replace;
pub mod safetensors;
pub mod sha256;
mod slab;
#[cfg(test)]
mod test_util;

pub use affine::{affine_spec_from_config, read_affine_quantized, AffineLoadError};
pub use checkpoint::{
    checkpoint_file_len, decode_checkpoint, encode_checkpoint, read_checkpoint,
    read_checkpoint_from, write_checkpoint, MAX_CHECKPOINT_BYTES,
};
pub use error::IoError;
pub use gguf::{
    encode_gguf, GgufDtype, GgufFile, GgufTensorInfo, GgufTensorOut, GgufValue,
    MAX_GGUF_HEADER_BYTES,
};
pub use half::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f32_to_fp8_e4m3, f32_to_fp8_e5m2,
    fp8_e4m3_to_f32, fp8_e5m2_to_f32, widen_in_place,
};
pub use json::{parse_json, parse_json_with, JsonLimits, JsonNumber, JsonValue};
pub use json_write::{quote, JsonObj};
pub use onnx::{
    encode_onnx_model, OnnxDtype, OnnxModel, OnnxTensorInfo, OnnxTensorOut, MAX_ONNX_HEADER_BYTES,
};
pub use open::{open_nofollow, open_regular_file, read_regular_text};
pub use replace::{recover_replaced_dir, replace_dir_with, replace_dir_with_if};
pub use safetensors::{
    encode_f32_as, encode_safetensors, safetensors_file_len, write_safetensors, CheckpointView,
    Dtype, SafeTensors, SafeTensorsWriter, StDtype, TensorInfo, TensorOut, TensorSource,
    TensorSpec, INDEX_FILE_NAME, MAX_HEADER_BYTES, MAX_INDEX_BYTES,
};

pub use slab::{OwnedSlab, SlabEntry, SlabSink, TensorSink, MAX_SLAB_ALIGN};

#[doc(hidden)]
pub use ojas_core::CheckpointV1;

/// Curated user-facing checkpoint, safetensors, and JSON IO types for `ojas-io`.
pub mod prelude {
    pub use crate::{
        encode_safetensors, parse_json, read_checkpoint, write_checkpoint, write_safetensors,
        CheckpointView, Dtype, IoError, JsonLimits, JsonObj, JsonValue, OwnedSlab, SafeTensors,
        SafeTensorsWriter, StDtype, TensorInfo, TensorOut, TensorSource, TensorSpec,
    };
}
