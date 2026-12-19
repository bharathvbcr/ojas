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
use std::mem::size_of;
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
                ..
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

/// One validated preference pair `(prompt, chosen, rejected)` for Direct
/// Preference Optimization (DPO), with optional cached reference
/// log-probabilities `(ref_chosen_logp, ref_rejected_logp)`.
///
/// `chosen` and `rejected` each store the full causal sequence
/// `[prompt..., completion...]` sharing the exact first `prompt_len` tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferencePair {
    /// Number of leading prompt tokens shared by `chosen` and `rejected`.
    pub prompt_len: usize,
    /// Full chosen token sequence (`[prompt..., chosen_completion...]`).
    pub chosen: Vec<u32>,
    /// Full rejected token sequence (`[prompt..., rejected_completion...]`).
    pub rejected: Vec<u32>,
    /// Optional cached frozen-reference log-probabilities
    /// `(log pi_ref(chosen | prompt), log pi_ref(rejected | prompt))`.
    pub ref_logps: Option<(f64, f64)>,
}

impl PreferencePair {
    /// Build a preference pair from a shared `prompt` and separate `chosen` and
    /// `rejected` completion slices.
    pub fn new(prompt: &[u32], chosen_completion: &[u32], rejected_completion: &[u32]) -> Self {
        let mut chosen = Vec::with_capacity(prompt.len().saturating_add(chosen_completion.len()));
        chosen.extend_from_slice(prompt);
        chosen.extend_from_slice(chosen_completion);

        let mut rejected =
            Vec::with_capacity(prompt.len().saturating_add(rejected_completion.len()));
        rejected.extend_from_slice(prompt);
        rejected.extend_from_slice(rejected_completion);

        Self {
            prompt_len: prompt.len(),
            chosen,
            rejected,
            ref_logps: None,
        }
    }

    /// Build a preference pair from pre-concatenated `[prompt..., completion...]`
    /// sequences and their shared `prompt_len`.
    pub fn from_sequences(prompt_len: usize, chosen: Vec<u32>, rejected: Vec<u32>) -> Self {
        Self {
            prompt_len,
            chosen,
            rejected,
            ref_logps: None,
        }
    }

    /// Attach cached reference log-probabilities `(chosen_logp, rejected_logp)`.
    pub fn with_ref_logps(mut self, chosen_logp: f64, rejected_logp: f64) -> Self {
        self.ref_logps = Some((chosen_logp, rejected_logp));
        self
    }

    /// Shared prompt token slice (`&self.chosen[..self.prompt_len]`).
    pub fn prompt(&self) -> &[u32] {
        let end = self.prompt_len.min(self.chosen.len());
        &self.chosen[..end]
    }

    /// Chosen completion tokens following the shared prompt.
    pub fn chosen_completion(&self) -> &[u32] {
        let start = self.prompt_len.min(self.chosen.len());
        &self.chosen[start..]
    }

    /// Rejected completion tokens following the shared prompt.
    pub fn rejected_completion(&self) -> &[u32] {
        let start = self.prompt_len.min(self.rejected.len());
        &self.rejected[start..]
    }

    /// Build next-token `(inputs, targets)` for `chosen`, masking prompt target
    /// positions with `ignore_index`.
    pub fn chosen_inputs_and_targets(&self, ignore_index: u32) -> (Vec<u32>, Vec<u32>) {
        build_completion_inputs_targets(&self.chosen, self.prompt_len, ignore_index)
    }

    /// Build next-token `(inputs, targets)` for `rejected`, masking prompt
    /// target positions with `ignore_index`.
    pub fn rejected_inputs_and_targets(&self, ignore_index: u32) -> (Vec<u32>, Vec<u32>) {
        build_completion_inputs_targets(&self.rejected, self.prompt_len, ignore_index)
    }
}

fn build_completion_inputs_targets(
    full: &[u32],
    prompt_len: usize,
    ignore_index: u32,
) -> (Vec<u32>, Vec<u32>) {
    debug_assert!(full.len() >= 2);
    let seq_len = full.len() - 1;
    let inputs = full[..seq_len].to_vec();
    let mut targets = full[1..].to_vec();
    let mask_count = prompt_len.saturating_sub(1).min(targets.len());
    for t in &mut targets[..mask_count] {
        *t = ignore_index;
    }
    (inputs, targets)
}

/// A [`Budget`]-charged in-memory dataset of validated [`PreferencePair`]s for
/// Direct Preference Optimization (DPO), supporting deterministic indexed
/// access and optional cached reference log-probabilities.
pub struct PreferencePairDataset {
    pairs: Vec<PreferencePair>,
    vocab_size: usize,
    budget: Budget,
    bytes: u64,
    _reservation: Reservation,
}

impl fmt::Debug for PreferencePairDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreferencePairDataset")
            .field("len", &self.pairs.len())
            .field("vocab_size", &self.vocab_size)
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl PreferencePairDataset {
    /// Validate `pairs` against `vocab_size`, charge their exact byte footprint
    /// to `budget`, and construct a [`PreferencePairDataset`].
    ///
    /// Refuses:
    /// - `vocab_size == 0` (`DatasetError::InvalidConfig`)
    /// - empty `pairs` (`DatasetError::Empty`)
    /// - `prompt_len == 0` (`DatasetError::InvalidConfig`)
    /// - `prompt_len` exceeding either sequence or mismatched prompt prefixes
    ///   (`DatasetError::ShapeMismatch`)
    /// - empty chosen or rejected completion (`DatasetError::Empty`)
    /// - any token `>= vocab_size` or sequence length exceeding `u32::MAX`
    ///   (`DatasetError::InvalidConfig`)
    /// - non-finite cached reference log-probabilities (`DatasetError::InvalidConfig`)
    /// - allocations exceeding `budget` (`DatasetError::OverBudget`)
    pub fn new(
        pairs: Vec<PreferencePair>,
        vocab_size: usize,
        budget: Budget,
    ) -> Result<Self, DatasetError> {
        if vocab_size == 0 {
            return Err(DatasetError::InvalidConfig {
                detail: "vocab_size must be at least 1".to_string(),
            });
        }
        if pairs.is_empty() {
            return Err(DatasetError::Empty {
                detail: "PreferencePairDataset requires at least one pair".to_string(),
            });
        }

        let mut total_bytes: u64 = 0;
        let pair_overhead = size_of::<PreferencePair>() as u64;
        let tok_bytes = size_of::<u32>() as u64;

        for (idx, pair) in pairs.iter().enumerate() {
            if pair.prompt_len == 0 {
                return Err(DatasetError::InvalidConfig {
                    detail: format!("pair {idx}: prompt_len must be at least 1"),
                });
            }
            if pair.prompt_len > pair.chosen.len() || pair.prompt_len > pair.rejected.len() {
                return Err(DatasetError::ShapeMismatch {
                    detail: format!(
                        "pair {idx}: prompt_len {} exceeds chosen ({}) or rejected ({}) length",
                        pair.prompt_len,
                        pair.chosen.len(),
                        pair.rejected.len()
                    ),
                });
            }
            if pair.chosen.len() == pair.prompt_len {
                return Err(DatasetError::Empty {
                    detail: format!("pair {idx}: chosen completion is empty"),
                });
            }
            if pair.rejected.len() == pair.prompt_len {
                return Err(DatasetError::Empty {
                    detail: format!("pair {idx}: rejected completion is empty"),
                });
            }
            if pair.chosen[..pair.prompt_len] != pair.rejected[..pair.prompt_len] {
                return Err(DatasetError::ShapeMismatch {
                    detail: format!(
                        "pair {idx}: chosen and rejected prompt prefixes of length {} do not match",
                        pair.prompt_len
                    ),
                });
            }
            if u32::try_from(pair.chosen.len()).is_err()
                || u32::try_from(pair.rejected.len()).is_err()
            {
                return Err(DatasetError::InvalidConfig {
                    detail: format!("pair {idx}: sequence length exceeds u32::MAX"),
                });
            }
            if let Some(&bad) = pair.chosen.iter().find(|&&id| id as usize >= vocab_size) {
                return Err(DatasetError::InvalidConfig {
                    detail: format!("pair {idx}: chosen token {bad} >= vocab_size {vocab_size}"),
                });
            }
            if let Some(&bad) = pair.rejected.iter().find(|&&id| id as usize >= vocab_size) {
                return Err(DatasetError::InvalidConfig {
                    detail: format!("pair {idx}: rejected token {bad} >= vocab_size {vocab_size}"),
                });
            }
            if let Some((rc, rr)) = pair.ref_logps {
                if !rc.is_finite() || !rr.is_finite() {
                    return Err(DatasetError::InvalidConfig {
                        detail: format!(
                            "pair {idx}: cached reference log-probabilities ({rc}, {rr}) must be finite"
                        ),
                    });
                }
            }

            let tokens_total = (pair.chosen.len() as u64)
                .checked_add(pair.rejected.len() as u64)
                .and_then(|n| n.checked_mul(tok_bytes))
                .and_then(|b| b.checked_add(pair_overhead))
                .ok_or_else(|| DatasetError::InvalidConfig {
                    detail: format!("pair {idx}: byte size overflow"),
                })?;
            total_bytes = total_bytes.checked_add(tokens_total).ok_or_else(|| {
                DatasetError::InvalidConfig {
                    detail: "PreferencePairDataset total byte size overflow".to_string(),
                }
            })?;
        }

        let reservation = budget.try_reserve(total_bytes)?;
        Ok(Self {
            pairs,
            vocab_size,
            budget,
            bytes: total_bytes,
            _reservation: reservation,
        })
    }

    /// Number of preference pairs in this dataset.
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Returns `true` if this dataset contains no pairs (always `false` for a
    /// constructed dataset, since empty datasets are refused by [`Self::new`]).
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Vocabulary size bound validated for every token in this dataset.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Bytes reserved against the caller's [`Budget`] for this dataset.
    pub fn bytes_reserved(&self) -> u64 {
        self.bytes
    }

    /// Borrow the [`Budget`] this dataset is charged against.
    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    /// Borrow the pair at `index` without cloning.
    pub fn pair(&self, index: usize) -> Result<&PreferencePair, DatasetError> {
        self.pairs.get(index).ok_or(DatasetError::IndexOutOfBounds {
            index,
            len: self.pairs.len(),
        })
    }

    /// Cache finite frozen-reference log-probabilities `(chosen_logp, rejected_logp)`
    /// on the pair at `index`.
    pub fn set_ref_logps(
        &mut self,
        index: usize,
        chosen_logp: f64,
        rejected_logp: f64,
    ) -> Result<(), DatasetError> {
        if !chosen_logp.is_finite() || !rejected_logp.is_finite() {
            return Err(DatasetError::InvalidConfig {
                detail: format!(
                    "pair {index}: cached reference log-probabilities ({chosen_logp}, {rejected_logp}) must be finite"
                ),
            });
        }
        let len = self.pairs.len();
        let pair = self
            .pairs
            .get_mut(index)
            .ok_or(DatasetError::IndexOutOfBounds { index, len })?;
        pair.ref_logps = Some((chosen_logp, rejected_logp));
        Ok(())
    }

    /// Returns `true` if every pair in the dataset has cached reference
    /// log-probabilities.
    pub fn has_all_ref_logps(&self) -> bool {
        self.pairs.iter().all(|p| p.ref_logps.is_some())
    }
}

impl Dataset for PreferencePairDataset {
    type Item = PreferencePair;

    fn len(&self) -> usize {
        self.pairs.len()
    }

    fn get(&self, index: usize) -> Result<Self::Item, DatasetError> {
        self.pair(index).cloned()
    }
}

#[cfg(test)]
mod preference_pair_tests {
    use super::*;

    #[test]
    fn valid_dataset_charges_budget_and_caches_ref_logps() {
        let budget = Budget::new(1024 * 1024);
        let p0 = PreferencePair::new(&[1, 2], &[3, 4], &[5]);
        let p1 = PreferencePair::new(&[6], &[7], &[8, 9]).with_ref_logps(-1.5, -2.25);

        let mut ds = PreferencePairDataset::new(vec![p0.clone(), p1.clone()], 16, budget.clone())
            .expect("valid preference dataset");
        assert_eq!(ds.len(), 2);
        assert_eq!(ds.vocab_size(), 16);
        assert_eq!(budget.live_bytes().unwrap(), ds.bytes_reserved());
        assert!(ds.bytes_reserved() > 0);
        assert!(!ds.has_all_ref_logps());

        assert_eq!(ds.get(0).unwrap(), p0);
        assert_eq!(ds.pair(1).unwrap().prompt(), &[6]);
        assert_eq!(ds.pair(1).unwrap().chosen_completion(), &[7]);
        assert_eq!(ds.pair(1).unwrap().rejected_completion(), &[8, 9]);
        assert!(matches!(
            ds.get(2),
            Err(DatasetError::IndexOutOfBounds { index: 2, len: 2 })
        ));

        ds.set_ref_logps(0, -0.75, -1.25).unwrap();
        assert!(ds.has_all_ref_logps());
        assert_eq!(ds.pair(0).unwrap().ref_logps, Some((-0.75, -1.25)));
        assert!(matches!(
            ds.set_ref_logps(0, f64::NAN, -1.0),
            Err(DatasetError::InvalidConfig { .. })
        ));

        drop(ds);
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    #[test]
    fn rejects_empty_completions_prompt_mismatch_oob_tokens_and_over_budget() {
        let budget = Budget::new(1024 * 1024);

        // Empty dataset
        assert!(matches!(
            PreferencePairDataset::new(vec![], 16, budget.clone()),
            Err(DatasetError::Empty { .. })
        ));

        // Empty chosen completion
        assert!(matches!(
            PreferencePairDataset::new(
                vec![PreferencePair::new(&[1, 2], &[], &[3])],
                16,
                budget.clone()
            ),
            Err(DatasetError::Empty { .. })
        ));

        // Empty rejected completion
        assert!(matches!(
            PreferencePairDataset::new(
                vec![PreferencePair::new(&[1, 2], &[3], &[])],
                16,
                budget.clone()
            ),
            Err(DatasetError::Empty { .. })
        ));

        // Empty prompt (prompt_len == 0)
        assert!(matches!(
            PreferencePairDataset::new(
                vec![PreferencePair::new(&[], &[1], &[2])],
                16,
                budget.clone()
            ),
            Err(DatasetError::InvalidConfig { .. })
        ));

        // Prompt-length mismatch (prompt_len > sequence length)
        assert!(matches!(
            PreferencePairDataset::new(
                vec![PreferencePair::from_sequences(
                    4,
                    vec![1, 2, 3],
                    vec![1, 2, 3, 4, 5]
                )],
                16,
                budget.clone()
            ),
            Err(DatasetError::ShapeMismatch { .. })
        ));

        // Prompt prefix mismatch
        assert!(matches!(
            PreferencePairDataset::new(
                vec![PreferencePair::from_sequences(
                    2,
                    vec![1, 2, 3],
                    vec![1, 9, 4]
                )],
                16,
                budget.clone()
            ),
            Err(DatasetError::ShapeMismatch { .. })
        ));

        // Out-of-range token
        assert!(matches!(
            PreferencePairDataset::new(
                vec![PreferencePair::new(&[1, 2], &[16], &[3])],
                16,
                budget.clone()
            ),
            Err(DatasetError::InvalidConfig { .. })
        ));

        // Non-finite cached ref logp
        assert!(matches!(
            PreferencePairDataset::new(
                vec![PreferencePair::new(&[1], &[2], &[3]).with_ref_logps(f64::INFINITY, -1.0)],
                16,
                budget.clone()
            ),
            Err(DatasetError::InvalidConfig { .. })
        ));

        // Over-budget allocation
        let tiny = Budget::new(8);
        assert!(matches!(
            PreferencePairDataset::new(
                vec![PreferencePair::new(&[1, 2], &[3, 4], &[5, 6])],
                16,
                tiny
            ),
            Err(DatasetError::OverBudget { .. })
        ));
    }

    #[test]
    fn preference_pair_builds_prompt_masked_inputs_and_targets() {
        let p = PreferencePair::new(&[10, 11, 12], &[13, 14], &[15]);
        let (ci, ct) = p.chosen_inputs_and_targets(u32::MAX);
        assert_eq!(ci, vec![10, 11, 12, 13]);
        assert_eq!(ct, vec![u32::MAX, u32::MAX, 13, 14]);
        let (ri, rt) = p.rejected_inputs_and_targets(u32::MAX);
        assert_eq!(ri, vec![10, 11, 12]);
        assert_eq!(rt, vec![u32::MAX, u32::MAX, 15]);
    }
}
