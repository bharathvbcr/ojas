//! Generic [`Dataset`] trait, [`TensorDataset`] (in-memory and `.npy`), and
//! [`ImageDataset`] adapter over [`ImageSet`].
//!
//! All tensor allocations charge their bytes to an explicit [`Budget`] and
//! return a typed [`DatasetError`] on refusal.

use crate::error::DataError;
use crate::image::{ImageError, ImageSet, Normalization, MAX_CHANNELS};
use ojas_core::{Budget, OjasError, Scratch, Tensor};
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
