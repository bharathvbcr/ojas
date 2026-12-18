//! Generic [`Dataset`] trait, [`TensorDataset`] (in-memory and `.npy`), and
//! [`ImageDataset`] adapter over [`ImageSet`].
//!
//! All tensor allocations charge their bytes to an explicit [`Budget`] and
//! return a typed [`DatasetError`] on refusal.

use crate::error::DataError;
use crate::image::{ImageError, ImageSet, Normalization, MAX_CHANNELS};
use ojas_core::{Budget, OjasError, Reservation, Scratch, Tensor};
use std::borrow::Borrow;
use std::fmt;
use std::marker::PhantomData;
use std::path::Path;

/// Typed, recoverable error returned by [`Dataset`], [`TensorDataset`],
/// [`ImageDataset`], [`crate::Collate`], and [`crate::DataLoader`].
#[derive(Debug)]
#[non_exhaustive]
pub enum DatasetError {
    /// A dataset, tensor list, or batch is empty, or a tensor has rank 0 or
    /// zero samples along axis 0.
    Empty {
        /// Human-readable description of the empty input.
        detail: String,
    },
    /// Tensors in a [`TensorDataset`] do not share the same sample count along
    /// axis 0.
    LengthMismatch {
        /// Expected sample count from the first tensor.
        expected: usize,
        /// Actual sample count on the mismatched tensor.
        got: usize,
        /// Index of the mismatched tensor in the list.
        tensor_index: usize,
    },
    /// A requested sample index is out of range (`index >= len`).
    IndexOutOfBounds {
        /// Requested sample index.
        index: usize,
        /// Total number of samples in the dataset.
        len: usize,
    },
    /// Tensors have incompatible shapes for collation or dataset construction.
    ShapeMismatch {
        /// Human-readable description of the shape mismatch.
        detail: String,
    },
    /// Tensors or `.npy` arrays have an incompatible or unsupported dtype.
    DtypeMismatch {
        /// Human-readable description of the dtype mismatch.
        detail: String,
    },
    /// Invalid loader configuration or resume cursor.
    InvalidConfig {
        /// Human-readable description of the invalid configuration.
        detail: String,
    },
    /// Allocation would exceed the caller's [`Budget`].
    OverBudget {
        /// Bytes requested by the refused allocation.
        requested: u64,
        /// Budget cap in bytes.
        cap: u64,
        /// Bytes currently live against the budget.
        live: u64,
    },
    /// Underlying `ojas-core` tensor or budget error.
    Core(OjasError),
    /// File or `.npy` parsing I/O error.
    Io(String),
}

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty { detail } => write!(f, "dataset: empty: {detail}"),
            Self::LengthMismatch {
                expected,
                got,
                tensor_index,
            } => write!(
                f,
                "dataset: tensor {tensor_index} has {got} samples on axis 0, expected {expected}"
            ),
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "dataset: index {index} out of bounds for len {len}")
            }
            Self::ShapeMismatch { detail } => write!(f, "dataset: shape mismatch: {detail}"),
            Self::DtypeMismatch { detail } => write!(f, "dataset: dtype mismatch: {detail}"),
            Self::InvalidConfig { detail } => write!(f, "dataset: invalid config: {detail}"),
            Self::OverBudget {
                requested,
                cap,
                live,
            } => write!(
                f,
                "dataset: over budget (requested {requested} bytes, cap {cap}, live {live})"
            ),
            Self::Core(e) => write!(f, "dataset: {e}"),
            Self::Io(detail) => write!(f, "dataset: io: {detail}"),
        }
    }
}

impl std::error::Error for DatasetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(e) => Some(e),
            _ => None,
        }
    }
}

impl From<OjasError> for DatasetError {
    fn from(e: OjasError) -> Self {
        match e {
            OjasError::CapacityExceeded {
                requested,
                cap,
                live,
            } => Self::OverBudget {
                requested,
                cap,
                live,
            },
            other => Self::Core(other),
        }
    }
}

impl From<ImageError> for DatasetError {
    fn from(e: ImageError) -> Self {
        match e {
            ImageError::OverBudget { requested, cap } => Self::OverBudget {
                requested,
                cap,
                live: 0,
            },
            ImageError::Empty => Self::Empty {
                detail: e.to_string(),
            },
            ImageError::Config(detail) => Self::InvalidConfig { detail },
            ImageError::Io(detail) => Self::Io(detail),
            other => Self::InvalidConfig {
                detail: other.to_string(),
            },
        }
    }
}

impl From<DatasetError> for DataError {
    fn from(e: DatasetError) -> Self {
        DataError::new(e.to_string())
    }
}

/// Indexable collection of training or evaluation samples.
pub trait Dataset {
    /// Type of a single sample returned by [`Dataset::get`].
    type Item;

    /// Total number of samples in the dataset.
    fn len(&self) -> usize;

    /// Returns `true` when the dataset contains no samples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieves the sample at `index` (`0..self.len()`).
    fn get(&self, index: usize) -> Result<Self::Item, DatasetError>;
}

impl<D: Dataset + ?Sized> Dataset for &D {
    type Item = D::Item;

    fn len(&self) -> usize {
        (**self).len()
    }

    fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
        (**self).get(index)
    }
}

/// Validate that `tensor` is host-resident, contiguous, has rank >= 1, and
/// returns its axis-0 sample count (refusing 0).
fn validate_sample_tensor(tensor: &Tensor, tensor_index: usize) -> Result<usize, DatasetError> {
    if tensor.device().is_some() {
        return Err(DatasetError::InvalidConfig {
            detail: format!(
                "tensor {tensor_index} is on device; TensorDataset requires host tensors"
            ),
        });
    }
    if !tensor.is_contiguous()? {
        return Err(DatasetError::ShapeMismatch {
            detail: format!("tensor {tensor_index} is not contiguous"),
        });
    }
    let shape = tensor.shape();
    if shape.is_empty() {
        return Err(DatasetError::Empty {
            detail: format!("tensor {tensor_index} is rank 0; expected at least 1 dimension"),
        });
    }
    if shape[0] == 0 {
        return Err(DatasetError::Empty {
            detail: format!("tensor {tensor_index} has 0 samples along axis 0"),
        });
    }
    Ok(shape[0])
}

/// Zero-copy slice of `tensor` at sample `index` along axis 0.
///
/// For shape `[N, d1, ..., dk]`, returns a view of shape `[d1, ..., dk]`.
/// For 1D shape `[N]`, returns a 0D scalar view of shape `[]`.
fn slice_axis0(tensor: &Tensor, index: usize, len: usize) -> Result<Tensor, DatasetError> {
    if index >= len {
        return Err(DatasetError::IndexOutOfBounds { index, len });
    }
    let stride0 = tensor.strides()[0];
    let elem_offset = index
        .checked_mul(stride0)
        .ok_or_else(|| DatasetError::ShapeMismatch {
            detail: "sample element offset overflows usize".to_string(),
        })?;
    let byte_offset = elem_offset
        .checked_mul(tensor.dtype().size())
        .ok_or_else(|| DatasetError::ShapeMismatch {
            detail: "sample byte offset overflows usize".to_string(),
        })?;
    let sample_shape = &tensor.shape()[1..];
    let sample_strides = &tensor.strides()[1..];
    Ok(tensor.narrow(byte_offset, sample_shape, sample_strides)?)
}

/// Load a `.npy` file (`<f4` or non-negative `<i8` fitting in `u32`) into a
/// [`Budget`]-charged [`Tensor`].
///
/// `<f4` arrays become [`ojas_core::DType::F32`]; `<i8` arrays with values in
/// `0..=u32::MAX` become [`ojas_core::DType::U32`]. `<f8` arrays are refused
/// with [`DatasetError::DtypeMismatch`] rather than silently narrowed.
///
/// Memory is checked against `budget` before allocating the payload, returning
/// [`DatasetError::OverBudget`] if the tensor does not fit.
pub fn load_npy_tensor(path: impl AsRef<Path>, budget: &Budget) -> Result<Tensor, DatasetError> {
    let path = path.as_ref();
    let live = budget.live_bytes()?;
    let cap = budget.cap_bytes();
    let remaining = cap.saturating_sub(live);
    // `<i8` occupies 8 bytes/elem on disk vs 4 bytes/elem in a `DType::U32`
    // tensor, so allow up to 2x remaining bytes during disk decode; the exact
    // tensor charge is enforced below by `Tensor::from_f32` / `Tensor::from_u32`.
    let read_limit = remaining.saturating_mul(2);
    let arr = ojas_io::npy::read_npy_with_limit(path, Some(read_limit)).map_err(|msg| {
        if let Some(requested) = parse_npy_budget_exceeded(&msg) {
            DatasetError::OverBudget {
                requested,
                cap,
                live,
            }
        } else if msg.contains("unsupported dtype") {
            DatasetError::DtypeMismatch { detail: msg }
        } else {
            DatasetError::Io(msg)
        }
    })?;

    if let Some(data) = arr.data_f32 {
        Ok(Tensor::from_f32(&data, &arr.shape, budget)?)
    } else if let Some(data) = arr.data_i64 {
        let mut u32s = Vec::new();
        u32s.try_reserve_exact(data.len())
            .map_err(|_| DatasetError::OverBudget {
                requested: (data.len() as u64).saturating_mul(4),
                cap,
                live,
            })?;
        for (i, &v) in data.iter().enumerate() {
            let converted = u32::try_from(v).map_err(|_| DatasetError::DtypeMismatch {
                detail: format!(
                    "{}: <i8 value {v} at index {i} does not fit in u32 (0..={})",
                    path.display(),
                    u32::MAX
                ),
            })?;
            u32s.push(converted);
        }
        Ok(Tensor::from_u32(&u32s, &arr.shape, budget)?)
    } else if arr.data_f64.is_some() {
        Err(DatasetError::DtypeMismatch {
            detail: format!(
                "{}: <f8 (.npy float64) is not supported as an ojas Tensor dtype; convert to <f4",
                path.display()
            ),
        })
    } else {
        Err(DatasetError::Io(format!(
            "{}: .npy array contained no data buffer",
            path.display()
        )))
    }
}

/// Extract the declared byte count from `ojas_io::npy::read_npy_with_limit`'s
/// `"payload budget exceeded: the file declares {want} tensor bytes, ..."`
/// error message.
fn parse_npy_budget_exceeded(msg: &str) -> Option<u64> {
    let marker = "payload budget exceeded: the file declares ";
    let start = msg.find(marker)? + marker.len();
    let rest = &msg[start..];
    let digits = rest.split_whitespace().next()?;
    digits.parse::<u64>().ok()
}

/// Dataset wrapping one or more aligned host [`Tensor`]s sliced along axis 0.
///
/// The type parameter `T` determines the item yielded by [`Dataset::get`]:
/// - `TensorDataset<Tensor>` via [`TensorDataset::from_tensor`] or [`TensorDataset::from_npy`]
/// - `TensorDataset<(Tensor, Tensor)>` via [`TensorDataset::from_pair`] or [`TensorDataset::from_npy_pair`]
/// - `TensorDataset<Vec<Tensor>>` (default) via [`TensorDataset::new`] or [`TensorDataset::from_npy_files`]
///
/// Every sample returned by [`Dataset::get`] is a zero-copy [`Tensor::narrow`]
/// view over the underlying storage.
#[derive(Clone, Debug)]
pub struct TensorDataset<T = Vec<Tensor>> {
    tensors: Vec<Tensor>,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> TensorDataset<T> {
    fn from_validated(tensors: Vec<Tensor>) -> Result<Self, DatasetError> {
        if tensors.is_empty() {
            return Err(DatasetError::Empty {
                detail: "TensorDataset requires at least one tensor".to_string(),
            });
        }
        let expected = validate_sample_tensor(&tensors[0], 0)?;
        for (idx, tensor) in tensors.iter().enumerate().skip(1) {
            let got = validate_sample_tensor(tensor, idx)?;
            if got != expected {
                return Err(DatasetError::LengthMismatch {
                    expected,
                    got,
                    tensor_index: idx,
                });
            }
        }
        Ok(Self {
            tensors,
            len: expected,
            _marker: PhantomData,
        })
    }

    /// Borrow the underlying tensors held by this dataset.
    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }
}

impl TensorDataset<Vec<Tensor>> {
    /// Wrap one or more aligned tensors into a `TensorDataset` whose items are
    /// `Vec<Tensor>`.
    pub fn new(tensors: Vec<Tensor>) -> Result<Self, DatasetError> {
        Self::from_validated(tensors)
    }

    /// Load one or more aligned `.npy` files into [`Budget`]-charged tensors.
    pub fn from_npy_files<P: AsRef<Path>>(
        paths: &[P],
        budget: &Budget,
    ) -> Result<Self, DatasetError> {
        if paths.is_empty() {
            return Err(DatasetError::Empty {
                detail: "from_npy_files requires at least one path".to_string(),
            });
        }
        let mut tensors = Vec::with_capacity(paths.len());
        for path in paths {
            tensors.push(load_npy_tensor(path, budget)?);
        }
        Self::from_validated(tensors)
    }
}

impl TensorDataset<Tensor> {
    /// Wrap a single tensor into a `TensorDataset` whose items are [`Tensor`].
    pub fn from_tensor(tensor: Tensor) -> Result<Self, DatasetError> {
        Self::from_validated(vec![tensor])
    }

    /// Load a single `.npy` file into a [`Budget`]-charged `TensorDataset<Tensor>`.
    pub fn from_npy(path: impl AsRef<Path>, budget: &Budget) -> Result<Self, DatasetError> {
        let tensor = load_npy_tensor(path, budget)?;
        Self::from_validated(vec![tensor])
    }
}

impl TensorDataset<(Tensor, Tensor)> {
    /// Wrap an aligned `(features, targets)` tensor pair into a `TensorDataset`
    /// whose items are `(Tensor, Tensor)`.
    pub fn from_pair(x: Tensor, y: Tensor) -> Result<Self, DatasetError> {
        Self::from_validated(vec![x, y])
    }

    /// Load an aligned `(features, targets)` pair of `.npy` files into a
    /// [`Budget`]-charged `TensorDataset<(Tensor, Tensor)>`.
    pub fn from_npy_pair(
        x_path: impl AsRef<Path>,
        y_path: impl AsRef<Path>,
        budget: &Budget,
    ) -> Result<Self, DatasetError> {
        let x = load_npy_tensor(x_path, budget)?;
        let y = load_npy_tensor(y_path, budget)?;
        Self::from_validated(vec![x, y])
    }
}

impl Dataset for TensorDataset<Vec<Tensor>> {
    type Item = Vec<Tensor>;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
        if index >= self.len {
            return Err(DatasetError::IndexOutOfBounds {
                index,
                len: self.len,
            });
        }
        self.tensors
            .iter()
            .map(|t| slice_axis0(t, index, self.len))
            .collect()
    }
}

impl Dataset for TensorDataset<Tensor> {
    type Item = Tensor;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
        slice_axis0(&self.tensors[0], index, self.len)
    }
}

impl Dataset for TensorDataset<(Tensor, Tensor)> {
    type Item = (Tensor, Tensor);

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
        let x = slice_axis0(&self.tensors[0], index, self.len)?;
        let y = slice_axis0(&self.tensors[1], index, self.len)?;
        Ok((x, y))
    }
}

/// [`Dataset`] adapter over [`ImageSet`] (owned or borrowed) that yields
/// [`Budget`]-charged `(image, label)` [`Tensor`] pairs.
///
/// Each image is widened from `u8` to normalized `f32` of shape `[C, H, W]`
/// using the same 256-entry per-channel lookup table as
/// [`crate::ImageBatchSampler`], and each label is a 0D `u32` tensor (`[]`).
/// When batched by [`crate::DataLoader`] with [`crate::DefaultCollate`],
/// batches have shapes `([B, C, H, W] F32, [B] U32)`.
#[derive(Debug)]
pub struct ImageDataset<S = ImageSet> {
    set: S,
    normalization: Normalization,
    lut: [[f32; 256]; MAX_CHANNELS],
    budget: Budget,
}

impl<S: Borrow<ImageSet>> ImageDataset<S> {
    /// Wrap an [`ImageSet`] (or `&ImageSet`) with per-channel `normalization`
    /// and a `budget` for per-sample tensor allocation.
    pub fn new(set: S, normalization: Normalization, budget: Budget) -> Result<Self, DatasetError> {
        let inner = set.borrow();
        if inner.is_empty() {
            return Err(DatasetError::Empty {
                detail: "ImageSet has 0 images".to_string(),
            });
        }
        if normalization.channels() != inner.channels() {
            return Err(DatasetError::InvalidConfig {
                detail: format!(
                    "normalization has {} channels, ImageSet has {}",
                    normalization.channels(),
                    inner.channels()
                ),
            });
        }
        let lut = normalization.build_lut();
        Ok(Self {
            set,
            normalization,
            lut,
            budget,
        })
    }

    /// Wrap an [`ImageSet`] scaling raw `u8` pixels to `[0.0, 1.0]` (`mean = 0`, `std = 1`).
    pub fn unnormalized(set: S, budget: Budget) -> Result<Self, DatasetError> {
        let c = set.borrow().channels();
        let mean = [0.0f32; MAX_CHANNELS];
        let std = [1.0f32; MAX_CHANNELS];
        let norm = Normalization::new(&mean[..c], &std[..c])?;
        Self::new(set, norm, budget)
    }

    /// Borrow the underlying [`ImageSet`].
    pub fn image_set(&self) -> &ImageSet {
        self.set.borrow()
    }

    /// Per-channel normalization applied to each sample.
    pub fn normalization(&self) -> Normalization {
        self.normalization
    }
}

impl<S: Borrow<ImageSet>> Dataset for ImageDataset<S> {
    type Item = (Tensor, Tensor);

    fn len(&self) -> usize {
        self.set.borrow().len()
    }

    fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
        let set = self.set.borrow();
        if index >= set.len() {
            return Err(DatasetError::IndexOutOfBounds {
                index,
                len: set.len(),
            });
        }
        let c = set.channels();
        let h = set.height();
        let w = set.width();
        let plane_len = h * w;
        let src = set.image(index);

        let mut scratch = Scratch::<f32>::try_alloc(set.image_len(), &self.budget)?;
        let dst = scratch.as_mut_slice();
        for (ch, table) in self.lut[..c].iter().enumerate() {
            let range = ch * plane_len..(ch + 1) * plane_len;
            for (o, &p) in dst[range.clone()].iter_mut().zip(&src[range]) {
                *o = table[usize::from(p)];
            }
        }
        let image = Tensor::from_scratch(scratch, &[c, h, w])?;
        let label = Tensor::from_u32(&[u32::from(set.label(index))], &[], &self.budget)?;
        Ok((image, label))
    }
}

/// A single preference-learning `(prompt, chosen, rejected)` token pair with
/// optional cached reference-policy log-probabilities.
///
/// The prompt prefix is shared between the preferred (`chosen`) and
/// dispreferred (`rejected`) completions. When `ref_chosen_logp` and
/// `ref_rejected_logp` are both `Some`, DPO training can skip the reference
/// forward pass for this pair.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferencePair {
    /// Prompt token IDs (may be empty if completions include their own prefix).
    pub prompt: Vec<u32>,
    /// Preferred completion token IDs.
    pub chosen: Vec<u32>,
    /// Dispreferred completion token IDs.
    pub rejected: Vec<u32>,
    /// Optional cached reference log-probability sum over `chosen` completion tokens.
    pub ref_chosen_logp: Option<f32>,
    /// Optional cached reference log-probability sum over `rejected` completion tokens.
    pub ref_rejected_logp: Option<f32>,
}

impl PreferencePair {
    /// Construct a preference pair without cached reference log-probabilities.
    pub fn new(prompt: Vec<u32>, chosen: Vec<u32>, rejected: Vec<u32>) -> Self {
        Self {
            prompt,
            chosen,
            rejected,
            ref_chosen_logp: None,
            ref_rejected_logp: None,
        }
    }

    /// Attach cached reference log-probabilities to this pair.
    pub fn with_ref_logps(mut self, ref_chosen_logp: f32, ref_rejected_logp: f32) -> Self {
        self.ref_chosen_logp = Some(ref_chosen_logp);
        self.ref_rejected_logp = Some(ref_rejected_logp);
        self
    }

    /// Return `Some((ref_chosen_logp, ref_rejected_logp))` when both cached
    /// reference log-probabilities are present.
    pub fn ref_logps(&self) -> Option<(f32, f32)> {
        match (self.ref_chosen_logp, self.ref_rejected_logp) {
            (Some(c), Some(r)) => Some((c, r)),
            _ => None,
        }
    }

    /// Build next-token `(inputs, targets)` for `prompt ++ chosen`, masking
    /// prompt target positions with `ignore_index`.
    pub fn chosen_inputs_and_targets(&self, ignore_index: u32) -> (Vec<u32>, Vec<u32>) {
        build_completion_inputs_targets(&self.prompt, &self.chosen, ignore_index)
    }

    /// Build next-token `(inputs, targets)` for `prompt ++ rejected`, masking
    /// prompt target positions with `ignore_index`.
    pub fn rejected_inputs_and_targets(&self, ignore_index: u32) -> (Vec<u32>, Vec<u32>) {
        build_completion_inputs_targets(&self.prompt, &self.rejected, ignore_index)
    }
}

fn build_completion_inputs_targets(
    prompt: &[u32],
    completion: &[u32],
    ignore_index: u32,
) -> (Vec<u32>, Vec<u32>) {
    let total = prompt.len() + completion.len();
    debug_assert!(total >= 2);
    let seq_len = total - 1;
    let mut full = Vec::with_capacity(total);
    full.extend_from_slice(prompt);
    full.extend_from_slice(completion);

    let inputs = full[..seq_len].to_vec();
    let mut targets = full[1..].to_vec();
    let mask_count = prompt.len().saturating_sub(1);
    for t in &mut targets[..mask_count] {
        *t = ignore_index;
    }
    (inputs, targets)
}

#[derive(Debug, Clone, Copy)]
struct PairSpan {
    prompt_start: usize,
    chosen_start: usize,
    rejected_start: usize,
    end: usize,
    ref_chosen_logp: Option<f32>,
    ref_rejected_logp: Option<f32>,
}

/// [`Budget`]-charged in-memory dataset of [`PreferencePair`] token pairs for
/// preference alignment (e.g. DPO).
///
/// All token IDs are stored in a contiguous [`Scratch<u32>`] allocation and
/// per-pair metadata is reserved against the caller's [`Budget`]. Invalid token
/// IDs, empty completions, half-present or non-finite cached reference
/// log-probabilities, and budget overruns are refused with typed
/// [`DatasetError`]s.
pub struct PreferencePairDataset {
    tokens: Scratch<u32>,
    spans: Vec<PairSpan>,
    _span_reservation: Reservation,
    vocab_size: u32,
}

impl fmt::Debug for PreferencePairDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreferencePairDataset")
            .field("len", &self.spans.len())
            .field("total_tokens", &self.tokens.len())
            .field("vocab_size", &self.vocab_size)
            .finish()
    }
}

impl PreferencePairDataset {
    /// Validate and store `pairs` under `budget`, checking that every token ID
    /// is `< vocab_size` and every completion has at least one scored target
    /// token.
    pub fn new(
        pairs: &[PreferencePair],
        vocab_size: u32,
        budget: &Budget,
    ) -> Result<Self, DatasetError> {
        if pairs.is_empty() {
            return Err(DatasetError::Empty {
                detail: "PreferencePairDataset requires at least one pair".to_string(),
            });
        }
        if vocab_size == 0 {
            return Err(DatasetError::InvalidConfig {
                detail: "PreferencePairDataset requires vocab_size > 0".to_string(),
            });
        }

        let mut total_tokens = 0usize;
        for (i, pair) in pairs.iter().enumerate() {
            if pair.chosen.is_empty() {
                return Err(DatasetError::Empty {
                    detail: format!("pair {i} has empty chosen completion"),
                });
            }
            if pair.rejected.is_empty() {
                return Err(DatasetError::Empty {
                    detail: format!("pair {i} has empty rejected completion"),
                });
            }
            if pair.prompt.len().saturating_add(pair.chosen.len()) < 2 {
                return Err(DatasetError::InvalidConfig {
                    detail: format!(
                        "pair {i} prompt + chosen has fewer than 2 tokens (need at least 1 next-token target)"
                    ),
                });
            }
            if pair.prompt.len().saturating_add(pair.rejected.len()) < 2 {
                return Err(DatasetError::InvalidConfig {
                    detail: format!(
                        "pair {i} prompt + rejected has fewer than 2 tokens (need at least 1 next-token target)"
                    ),
                });
            }
            for (field, slice) in [
                ("prompt", pair.prompt.as_slice()),
                ("chosen", pair.chosen.as_slice()),
                ("rejected", pair.rejected.as_slice()),
            ] {
                for (pos, &tok) in slice.iter().enumerate() {
                    if tok >= vocab_size {
                        return Err(DatasetError::InvalidConfig {
                            detail: format!(
                                "pair {i} {field}[{pos}] token {tok} >= vocab_size {vocab_size}"
                            ),
                        });
                    }
                }
            }
            match (pair.ref_chosen_logp, pair.ref_rejected_logp) {
                (Some(rc), Some(rr)) => {
                    if !rc.is_finite() || !rr.is_finite() {
                        return Err(DatasetError::InvalidConfig {
                            detail: format!(
                                "pair {i} cached reference log-probabilities must be finite (got chosen={rc}, rejected={rr})"
                            ),
                        });
                    }
                }
                (None, None) => {}
                _ => {
                    return Err(DatasetError::InvalidConfig {
                        detail: format!(
                            "pair {i} must provide both ref_chosen_logp and ref_rejected_logp or neither"
                        ),
                    });
                }
            }
            let pair_tokens = pair
                .prompt
                .len()
                .checked_add(pair.chosen.len())
                .and_then(|n| n.checked_add(pair.rejected.len()))
                .ok_or_else(|| DatasetError::ShapeMismatch {
                    detail: "preference pair token count overflows usize".to_string(),
                })?;
            total_tokens = total_tokens.checked_add(pair_tokens).ok_or_else(|| {
                DatasetError::ShapeMismatch {
                    detail: "PreferencePairDataset total token count overflows usize".to_string(),
                }
            })?;
        }

        let span_bytes = pairs
            .len()
            .checked_mul(std::mem::size_of::<PairSpan>())
            .ok_or_else(|| DatasetError::ShapeMismatch {
                detail: "PreferencePairDataset metadata byte size overflows usize".to_string(),
            })?;
        let span_reservation = budget.try_reserve(u64::try_from(span_bytes).unwrap_or(u64::MAX))?;
        let mut tokens = Scratch::<u32>::try_alloc(total_tokens, budget)?;
        let dst = tokens.as_mut_slice();
        let mut spans = Vec::with_capacity(pairs.len());
        let mut cursor = 0usize;
        for pair in pairs {
            let prompt_start = cursor;
            dst[cursor..cursor + pair.prompt.len()].copy_from_slice(&pair.prompt);
            cursor += pair.prompt.len();
            let chosen_start = cursor;
            dst[cursor..cursor + pair.chosen.len()].copy_from_slice(&pair.chosen);
            cursor += pair.chosen.len();
            let rejected_start = cursor;
            dst[cursor..cursor + pair.rejected.len()].copy_from_slice(&pair.rejected);
            cursor += pair.rejected.len();
            spans.push(PairSpan {
                prompt_start,
                chosen_start,
                rejected_start,
                end: cursor,
                ref_chosen_logp: pair.ref_chosen_logp,
                ref_rejected_logp: pair.ref_rejected_logp,
            });
        }

        Ok(Self {
            tokens,
            spans,
            _span_reservation: span_reservation,
            vocab_size,
        })
    }

    /// Vocabulary size validated for every token in this dataset.
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    /// Total number of stored tokens across all pairs (prompt + chosen + rejected).
    pub fn total_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Update the cached reference log-probabilities for the pair at `index`.
    pub fn set_ref_logps(
        &mut self,
        index: usize,
        ref_chosen_logp: f32,
        ref_rejected_logp: f32,
    ) -> Result<(), DatasetError> {
        let len = self.spans.len();
        let span = self
            .spans
            .get_mut(index)
            .ok_or(DatasetError::IndexOutOfBounds { index, len })?;
        if !ref_chosen_logp.is_finite() || !ref_rejected_logp.is_finite() {
            return Err(DatasetError::InvalidConfig {
                detail: format!(
                    "pair {index} cached reference log-probabilities must be finite (got chosen={ref_chosen_logp}, rejected={ref_rejected_logp})"
                ),
            });
        }
        span.ref_chosen_logp = Some(ref_chosen_logp);
        span.ref_rejected_logp = Some(ref_rejected_logp);
        Ok(())
    }
}

impl Dataset for PreferencePairDataset {
    type Item = PreferencePair;

    fn len(&self) -> usize {
        self.spans.len()
    }

    fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
        let len = self.spans.len();
        let span = self
            .spans
            .get(index)
            .ok_or(DatasetError::IndexOutOfBounds { index, len })?;
        let data = self.tokens.as_slice();
        Ok(PreferencePair {
            prompt: data[span.prompt_start..span.chosen_start].to_vec(),
            chosen: data[span.chosen_start..span.rejected_start].to_vec(),
            rejected: data[span.rejected_start..span.end].to_vec(),
            ref_chosen_logp: span.ref_chosen_logp,
            ref_rejected_logp: span.ref_rejected_logp,
        })
    }
}

#[cfg(test)]
mod preference_pair_tests {
    use super::*;

    #[test]
    fn preference_pair_dataset_round_trip_budget_and_masking() {
        let budget = Budget::new(64 * 1024);
        let before = budget.live_bytes().unwrap();

        let p0 = PreferencePair::new(vec![1, 2], vec![3, 4, 5], vec![6, 7]);
        let p1 =
            PreferencePair::new(vec![], vec![8, 9], vec![10, 11, 12]).with_ref_logps(-1.25, -2.5);
        let mut ds = PreferencePairDataset::new(&[p0.clone(), p1.clone()], 32, &budget).unwrap();
        assert_eq!(ds.len(), 2);
        assert!(!ds.is_empty());
        assert_eq!(ds.vocab_size(), 32);
        assert_eq!(ds.total_tokens(), 2 + 3 + 2 + 2 + 3);
        assert!(budget.live_bytes().unwrap() > before);

        assert_eq!(ds.get(0).unwrap(), p0);
        assert_eq!(ds.get(1).unwrap(), p1);
        assert_eq!(ds.get(0).unwrap().ref_logps(), None);
        assert_eq!(ds.get(1).unwrap().ref_logps(), Some((-1.25, -2.5)));

        // Masking alignment: prompt=[1, 2], chosen=[3, 4, 5] -> inputs=[1, 2, 3, 4], targets=[IGNORE, 3, 4, 5].
        let (ci, ct) = ds.get(0).unwrap().chosen_inputs_and_targets(999);
        assert_eq!(ci, vec![1, 2, 3, 4]);
        assert_eq!(ct, vec![999, 3, 4, 5]);
        let (ri, rt) = ds.get(0).unwrap().rejected_inputs_and_targets(999);
        assert_eq!(ri, vec![1, 2, 6]);
        assert_eq!(rt, vec![999, 6, 7]);

        // Empty prompt: chosen=[8, 9] -> inputs=[8], targets=[9] (no ignored positions).
        let (ci1, ct1) = ds.get(1).unwrap().chosen_inputs_and_targets(999);
        assert_eq!(ci1, vec![8]);
        assert_eq!(ct1, vec![9]);

        // Caching ref log-probs after construction.
        ds.set_ref_logps(0, -0.5, -1.5).unwrap();
        assert_eq!(ds.get(0).unwrap().ref_logps(), Some((-0.5, -1.5)));
        assert!(matches!(
            ds.set_ref_logps(0, f32::NAN, -1.0),
            Err(DatasetError::InvalidConfig { .. })
        ));
        assert!(matches!(
            ds.get(2),
            Err(DatasetError::IndexOutOfBounds { index: 2, len: 2 })
        ));

        drop(ds);
        assert_eq!(budget.live_bytes().unwrap(), before);
    }

    #[test]
    fn preference_pair_dataset_refuses_invalid_inputs_and_budget_overrun() {
        let budget = Budget::new(64 * 1024);

        // Empty dataset.
        assert!(matches!(
            PreferencePairDataset::new(&[], 16, &budget),
            Err(DatasetError::Empty { .. })
        ));
        // Zero vocab.
        let valid = PreferencePair::new(vec![1], vec![2], vec![3]);
        assert!(matches!(
            PreferencePairDataset::new(std::slice::from_ref(&valid), 0, &budget),
            Err(DatasetError::InvalidConfig { .. })
        ));
        // Empty completion.
        let empty_chosen = PreferencePair::new(vec![1], vec![], vec![2]);
        assert!(matches!(
            PreferencePairDataset::new(&[empty_chosen], 16, &budget),
            Err(DatasetError::Empty { .. })
        ));
        // Empty prompt + 1-token completion (no next-token target).
        let too_short = PreferencePair::new(vec![], vec![2], vec![3, 4]);
        assert!(matches!(
            PreferencePairDataset::new(&[too_short], 16, &budget),
            Err(DatasetError::InvalidConfig { .. })
        ));
        // Token out of vocab range.
        let oob = PreferencePair::new(vec![1], vec![16], vec![3]);
        assert!(matches!(
            PreferencePairDataset::new(&[oob], 16, &budget),
            Err(DatasetError::InvalidConfig { .. })
        ));
        // Half-present ref log-probs.
        let half_ref = PreferencePair {
            prompt: vec![1],
            chosen: vec![2],
            rejected: vec![3],
            ref_chosen_logp: Some(-1.0),
            ref_rejected_logp: None,
        };
        assert!(matches!(
            PreferencePairDataset::new(&[half_ref], 16, &budget),
            Err(DatasetError::InvalidConfig { .. })
        ));
        // Non-finite ref log-probs.
        let inf_ref =
            PreferencePair::new(vec![1], vec![2], vec![3]).with_ref_logps(f32::INFINITY, -1.0);
        assert!(matches!(
            PreferencePairDataset::new(&[inf_ref], 16, &budget),
            Err(DatasetError::InvalidConfig { .. })
        ));
        // Tight budget triggers OverBudget.
        let tiny_budget = Budget::new(16);
        assert!(matches!(
            PreferencePairDataset::new(&[valid], 16, &tiny_budget),
            Err(DatasetError::OverBudget { .. })
        ));
    }
}
