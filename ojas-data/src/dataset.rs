//! Generic random-access [`Dataset`] and streaming [`IterableDataset`] traits,
//! common sample/batch types, in-memory [`TensorDataset`], and combinators.

use crate::error::DataError;
use crate::rng::CounterRng;
use ojas_core::{DType, Tensor};

/// Random-access dataset of samples.
///
/// Implementations must be thread-safe (`Send + Sync`) so a multi-worker
/// [`crate::DataLoader`] can fetch independent indices concurrently.
///
/// Each call receives a per-sample [`CounterRng`] seeded deterministically
/// from `(seed, epoch, index)`, guaranteeing identical stochastic transforms
/// regardless of worker count or batch size.
pub trait Dataset: Send + Sync {
    /// Sample produced for one dataset index.
    type Item: Send;

    /// Total number of samples in one epoch.
    fn len(&self) -> usize;

    /// Returns `true` when the dataset has no samples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fetch sample `index` (`0..self.len()`) using the deterministic per-sample
    /// `rng`.
    fn get(&self, index: usize, rng: &mut CounterRng) -> Result<Self::Item, DataError>;
}

/// Boxed streaming sample iterator yielded by [`IterableDataset::iter_epoch`].
pub type SampleIter<T> = Box<dyn Iterator<Item = Result<T, DataError>> + Send>;

/// Sequential / streaming dataset that yields samples lazily without requiring
/// random access or loading the full dataset into memory.
pub trait IterableDataset: Send + Sync {
    /// Sample yielded by the stream.
    type Item: Send;

    /// Open a fresh sequential iterator for `epoch`, skipping the first
    /// `start_index` samples so [`ojas_core::DataCursor`] resume starts at the
    /// exact next sample.
    ///
    /// Stochastic transforms inside the iterator should derive their per-sample
    /// RNG from `(seed, epoch, ordinal)` via [`crate::counter_stream`].
    fn iter_epoch(
        &self,
        epoch: u64,
        start_index: u64,
        seed: u64,
    ) -> Result<SampleIter<Self::Item>, DataError>;
}

/// Target payload carried by a [`SamplePair`].
#[derive(Clone, Debug, PartialEq)]
pub enum TargetSample {
    /// No target (unsupervised / features-only dataset).
    None,
    /// Floating-point target tensor (regression, dense targets) with per-sample shape.
    F32 { values: Vec<f32>, shape: Vec<usize> },
    /// Unsigned integer target tensor (classification labels, token IDs) with per-sample shape.
    U32 { values: Vec<u32>, shape: Vec<usize> },
}

/// One decoded host sample consisting of `f32` features and an optional target.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplePair {
    pub x: Vec<f32>,
    pub x_shape: Vec<usize>,
    pub y: TargetSample,
}

impl SamplePair {
    /// Construct a classification sample with a scalar `u32` class label.
    pub fn classification(x: Vec<f32>, x_shape: Vec<usize>, label: u32) -> Self {
        Self {
            x,
            x_shape,
            y: TargetSample::U32 {
                values: vec![label],
                shape: Vec::new(),
            },
        }
    }

    /// Construct a regression sample with `f32` targets of shape `y_shape`.
    pub fn regression(x: Vec<f32>, x_shape: Vec<usize>, y: Vec<f32>, y_shape: Vec<usize>) -> Self {
        Self {
            x,
            x_shape,
            y: TargetSample::F32 {
                values: y,
                shape: y_shape,
            },
        }
    }

    /// Construct a features-only sample with no target.
    pub fn features_only(x: Vec<f32>, x_shape: Vec<usize>) -> Self {
        Self {
            x,
            x_shape,
            y: TargetSample::None,
        }
    }
}

/// Collated mini-batch of [`ojas_core::Budget`]-charged [`Tensor`]s ready for
/// `ojas_nn::Trainer::step`.
#[derive(Clone, Debug)]
pub struct TensorBatch {
    /// Batched input features with leading batch dimension `[B, ...]`.
    pub x: Tensor,
    /// Optional batched targets with leading batch dimension `[B, ...]`.
    pub y: Option<Tensor>,
}

impl TensorBatch {
    /// Return a reference to the target tensor, or an error if this batch has
    /// no targets.
    pub fn target(&self) -> Result<&Tensor, DataError> {
        self.y
            .as_ref()
            .ok_or_else(|| DataError::new("TensorBatch has no target tensor"))
    }
}

/// In-memory random-access [`Dataset`] backed by host-resident [`Tensor`]s
/// sliced along axis 0.
#[derive(Clone, Debug)]
pub struct TensorDataset {
    x: Tensor,
    y: Option<Tensor>,
    len: usize,
    x_sample_shape: Vec<usize>,
    x_stride: usize,
    y_sample_shape: Vec<usize>,
    y_stride: usize,
}

impl TensorDataset {
    /// Build a supervised `TensorDataset` from contiguous host tensors `x`
    /// (`DType::F32`, shape `[N, ...]`) and `y` (`DType::F32` or `DType::U32`,
    /// shape `[N, ...]`).
    pub fn new(x: Tensor, y: Tensor) -> Result<Self, DataError> {
        let mut ds = Self::features_only(x)?;
        if y.dtype() != DType::F32 && y.dtype() != DType::U32 {
            return Err(DataError::new(format!(
                "TensorDataset: y dtype {:?} unsupported (expected F32 or U32)",
                y.dtype()
            )));
        }
        if !y.is_contiguous()? {
            return Err(DataError::new("TensorDataset: y must be contiguous"));
        }
        // Verify host placement eagerly.
        match y.dtype() {
            DType::F32 => {
                y.f32_slice()?;
            }
            DType::U32 => {
                y.u32_slice()?;
            }
            _ => unreachable!(),
        }
        let y_shape = y.shape();
        if y_shape.is_empty() || y_shape[0] != ds.len {
            return Err(DataError::new(format!(
                "TensorDataset: y shape {:?} does not match x leading dim {}",
                y_shape, ds.len
            )));
        }
        let y_sample_shape = y_shape[1..].to_vec();
        let y_stride = y_sample_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| DataError::new("TensorDataset: y sample size overflows"))?;
        ds.y = Some(y);
        ds.y_sample_shape = y_sample_shape;
        ds.y_stride = y_stride;
        Ok(ds)
    }

    /// Build a features-only `TensorDataset` from a contiguous host `F32`
    /// tensor of shape `[N, ...]`.
    pub fn features_only(x: Tensor) -> Result<Self, DataError> {
        if x.dtype() != DType::F32 {
            return Err(DataError::new(format!(
                "TensorDataset: x dtype {:?} unsupported (expected F32)",
                x.dtype()
            )));
        }
        if !x.is_contiguous()? {
            return Err(DataError::new("TensorDataset: x must be contiguous"));
        }
        // Verify host placement eagerly.
        x.f32_slice()?;
        let x_shape = x.shape();
        if x_shape.is_empty() || x_shape[0] == 0 {
            return Err(DataError::new(
                "TensorDataset: x must have rank >= 1 and non-zero leading dimension",
            ));
        }
        let len = x_shape[0];
        let x_sample_shape = x_shape[1..].to_vec();
        let x_stride = x_sample_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| DataError::new("TensorDataset: x sample size overflows"))?;
        Ok(Self {
            x,
            y: None,
            len,
            x_sample_shape,
            x_stride,
            y_sample_shape: Vec::new(),
            y_stride: 0,
        })
    }
}

impl Dataset for TensorDataset {
    type Item = SamplePair;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize, _rng: &mut CounterRng) -> Result<Self::Item, DataError> {
        if index >= self.len {
            return Err(DataError::new(format!(
                "TensorDataset: index {index} out of bounds for len {}",
                self.len
            )));
        }
        let x_slice = self.x.f32_slice()?;
        let x_start = index
            .checked_mul(self.x_stride)
            .ok_or_else(|| DataError::new("TensorDataset: x offset overflows"))?;
        let x_end = x_start
            .checked_add(self.x_stride)
            .ok_or_else(|| DataError::new("TensorDataset: x end offset overflows"))?;
        let x = x_slice[x_start..x_end].to_vec();

        let y = match &self.y {
            None => TargetSample::None,
            Some(yt) => {
                let y_start = index
                    .checked_mul(self.y_stride)
                    .ok_or_else(|| DataError::new("TensorDataset: y offset overflows"))?;
                let y_end = y_start
                    .checked_add(self.y_stride)
                    .ok_or_else(|| DataError::new("TensorDataset: y end offset overflows"))?;
                match yt.dtype() {
                    DType::F32 => TargetSample::F32 {
                        values: yt.f32_slice()?[y_start..y_end].to_vec(),
                        shape: self.y_sample_shape.clone(),
                    },
                    DType::U32 => TargetSample::U32 {
                        values: yt.u32_slice()?[y_start..y_end].to_vec(),
                        shape: self.y_sample_shape.clone(),
                    },
                    other => {
                        return Err(DataError::new(format!(
                            "TensorDataset: unsupported y dtype {other:?}"
                        )));
                    }
                }
            }
        };

        Ok(SamplePair {
            x,
            x_shape: self.x_sample_shape.clone(),
            y,
        })
    }
}

/// Zips two equal-length random-access [`Dataset`]s into pairs `(A::Item, B::Item)`.
#[derive(Debug)]
pub struct PairedDataset<A, B> {
    first: A,
    second: B,
}

impl<A: Dataset, B: Dataset> PairedDataset<A, B> {
    pub fn new(first: A, second: B) -> Result<Self, DataError> {
        if first.len() != second.len() {
            return Err(DataError::new(format!(
                "PairedDataset: length mismatch ({} vs {})",
                first.len(),
                second.len()
            )));
        }
        Ok(Self { first, second })
    }
}

impl<A: Dataset, B: Dataset> Dataset for PairedDataset<A, B> {
    type Item = (A::Item, B::Item);

    fn len(&self) -> usize {
        self.first.len()
    }

    fn get(&self, index: usize, rng: &mut CounterRng) -> Result<Self::Item, DataError> {
        let a = self.first.get(index, rng)?;
        let b = self.second.get(index, rng)?;
        Ok((a, b))
    }
}

/// Applies a deterministic per-sample transform `F` to every item yielded by a
/// [`Dataset`].
pub struct MapDataset<D, F> {
    inner: D,
    transform: F,
}

impl<D, F> MapDataset<D, F> {
    pub fn new(inner: D, transform: F) -> Self {
        Self { inner, transform }
    }
}

impl<D, F, T> Dataset for MapDataset<D, F>
where
    D: Dataset,
    T: Send,
    F: Fn(D::Item, &mut CounterRng) -> Result<T, DataError> + Send + Sync,
{
    type Item = T;

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn get(&self, index: usize, rng: &mut CounterRng) -> Result<Self::Item, DataError> {
        let item = self.inner.get(index, rng)?;
        (self.transform)(item, rng)
    }
}
