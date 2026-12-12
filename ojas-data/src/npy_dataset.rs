//! Streaming `.npy` dataset readers backed by positioned file reads.
//!
//! Neither [`NpyDataset`] nor [`NpyPairDataset`] loads the full `.npy` payload
//! into memory; only the header is parsed at open time, and individual rows
//! along axis 0 are read on demand with `read_exact_at`.

use crate::dataset::{Dataset, IterableDataset, SamplePair, TargetSample};
use crate::error::DataError;
use crate::rng::{counter_stream, CounterRng};
use ojas_io::npy::{read_exact_at, read_npy_header, NpyDtype, NpyHeader};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// One decoded row from a streaming [`NpyDataset`].
#[derive(Clone, Debug, PartialEq)]
pub enum NpyRowData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U8(Vec<u8>),
}

/// One row read from an [`NpyDataset`], with its per-sample shape (`header.shape[1..]`).
#[derive(Clone, Debug, PartialEq)]
pub struct NpySample {
    pub shape: Vec<usize>,
    pub data: NpyRowData,
}

/// Streaming reader over a single C-order `.npy` file sliced along axis 0.
///
/// Implements both [`Dataset`] (random-access via positioned reads) and
/// [`IterableDataset`] (sequential streaming).
#[derive(Clone, Debug)]
pub struct NpyDataset {
    file: Arc<File>,
    header: NpyHeader,
    len: usize,
    sample_shape: Vec<usize>,
    row_elems: usize,
    row_bytes: u64,
}

impl NpyDataset {
    /// Open `path`, validate its `.npy` header and exact payload length, and
    /// prepare for streaming row reads without loading the payload.
    pub fn open(path: &Path) -> Result<Self, DataError> {
        let (file, header) = read_npy_header(path).map_err(DataError::new)?;
        if header.shape.is_empty() || header.shape[0] == 0 {
            return Err(DataError::new(format!(
                "npy dataset {}: expected rank >= 1 with non-zero axis 0, got {:?}",
                path.display(),
                header.shape
            )));
        }
        let len = header.shape[0];
        let sample_shape = header.shape[1..].to_vec();
        let row_elems = sample_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| DataError::new("npy dataset: row element count overflows"))?;
        let row_bytes = (row_elems as u64)
            .checked_mul(header.dtype.item_size() as u64)
            .ok_or_else(|| DataError::new("npy dataset: row byte size overflows"))?;
        Ok(Self {
            file: Arc::new(file),
            header,
            len,
            sample_shape,
            row_elems,
            row_bytes,
        })
    }

    /// Shape of a single row (`header.shape[1..]`).
    pub fn sample_shape(&self) -> &[usize] {
        &self.sample_shape
    }

    /// Element dtype declared in the `.npy` header.
    pub fn dtype(&self) -> NpyDtype {
        self.header.dtype
    }

    /// Full tensor shape declared in the `.npy` header.
    pub fn shape(&self) -> &[usize] {
        &self.header.shape
    }

    fn read_row_bytes(&self, index: usize) -> Result<Vec<u8>, DataError> {
        if index >= self.len {
            return Err(DataError::new(format!(
                "npy dataset: index {index} out of bounds for len {}",
                self.len
            )));
        }
        let byte_offset = (index as u64)
            .checked_mul(self.row_bytes)
            .and_then(|off| self.header.data_offset.checked_add(off))
            .ok_or_else(|| DataError::new("npy dataset: row file offset overflows"))?;
        let row_bytes_usize = usize::try_from(self.row_bytes)
            .map_err(|_| DataError::new("npy dataset: row byte size exceeds usize"))?;
        let mut raw = Vec::new();
        raw.try_reserve_exact(row_bytes_usize)
            .map_err(|_| DataError::new("npy dataset: row buffer allocation refused"))?;
        raw.resize(row_bytes_usize, 0);
        read_exact_at(&self.file, &mut raw, byte_offset)
            .map_err(|e| DataError::new(format!("npy dataset: read row {index}: {e}")))?;
        Ok(raw)
    }

    /// Read row `index` and decode it in its native [`NpyDtype`].
    pub fn read_row(&self, index: usize) -> Result<NpySample, DataError> {
        let raw = self.read_row_bytes(index)?;
        let data = match self.header.dtype {
            NpyDtype::F32 => {
                let mut out = Vec::with_capacity(self.row_elems);
                for chunk in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*chunk));
                }
                NpyRowData::F32(out)
            }
            NpyDtype::F64 => {
                let mut out = Vec::with_capacity(self.row_elems);
                for chunk in raw.as_chunks::<8>().0 {
                    out.push(f64::from_le_bytes(*chunk));
                }
                NpyRowData::F64(out)
            }
            NpyDtype::I64 => {
                let mut out = Vec::with_capacity(self.row_elems);
                for chunk in raw.as_chunks::<8>().0 {
                    out.push(i64::from_le_bytes(*chunk));
                }
                NpyRowData::I64(out)
            }
            NpyDtype::U32 => {
                let mut out = Vec::with_capacity(self.row_elems);
                for chunk in raw.as_chunks::<4>().0 {
                    out.push(u32::from_le_bytes(*chunk));
                }
                NpyRowData::U32(out)
            }
            NpyDtype::I32 => {
                let mut out = Vec::with_capacity(self.row_elems);
                for chunk in raw.as_chunks::<4>().0 {
                    out.push(i32::from_le_bytes(*chunk));
                }
                NpyRowData::I32(out)
            }
            NpyDtype::U8 => NpyRowData::U8(raw),
        };
        Ok(NpySample {
            shape: self.sample_shape.clone(),
            data,
        })
    }

    /// Read row `index` as finite `f32` values (accepts `F32`, `F64`, or `U8`
    /// normalized or raw cast).
    pub fn read_row_f32(&self, index: usize) -> Result<Vec<f32>, DataError> {
        let row = self.read_row(index)?;
        let vals: Vec<f32> = match row.data {
            NpyRowData::F32(v) => v,
            NpyRowData::F64(v) => v.into_iter().map(|x| x as f32).collect(),
            NpyRowData::U8(v) => v.into_iter().map(f32::from).collect(),
            other => {
                return Err(DataError::new(format!(
                    "npy dataset: cannot read {other:?} row as f32 features"
                )));
            }
        };
        if vals.iter().any(|x| !x.is_finite()) {
            return Err(DataError::new(format!(
                "npy dataset: row {index} contains non-finite float value"
            )));
        }
        Ok(vals)
    }

    /// Read row `index` as `u32` target values (accepts `U32`, `I32`, `I64`, `U8`).
    pub fn read_row_u32(&self, index: usize) -> Result<Vec<u32>, DataError> {
        let row = self.read_row(index)?;
        match row.data {
            NpyRowData::U32(v) => Ok(v),
            NpyRowData::U8(v) => Ok(v.into_iter().map(u32::from).collect()),
            NpyRowData::I32(v) => v
                .into_iter()
                .map(|x| {
                    u32::try_from(x).map_err(|_| {
                        DataError::new(format!(
                            "npy dataset: negative i32 label {x} at row {index}"
                        ))
                    })
                })
                .collect(),
            NpyRowData::I64(v) => v
                .into_iter()
                .map(|x| {
                    u32::try_from(x).map_err(|_| {
                        DataError::new(format!(
                            "npy dataset: i64 label {x} out of u32 range at row {index}"
                        ))
                    })
                })
                .collect(),
            other => Err(DataError::new(format!(
                "npy dataset: cannot read {other:?} row as u32 targets"
            ))),
        }
    }
}

impl Dataset for NpyDataset {
    type Item = NpySample;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize, _rng: &mut CounterRng) -> Result<Self::Item, DataError> {
        self.read_row(index)
    }
}

impl IterableDataset for NpyDataset {
    type Item = NpySample;

    fn iter_epoch(
        &self,
        epoch: u64,
        start_index: u64,
        seed: u64,
    ) -> Result<Box<dyn Iterator<Item = Result<Self::Item, DataError>> + Send>, DataError> {
        let ds = self.clone();
        let len = ds.len;
        let start = usize::try_from(start_index).unwrap_or(len);
        Ok(Box::new((start..len).map(move |idx| {
            let mut rng = counter_stream(seed, epoch, idx as u64);
            ds.get(idx, &mut rng)
        })))
    }
}

/// Streaming paired `(features.npy, targets.npy)` dataset yielding
/// [`SamplePair`]s directly ready for [`crate::TensorBatchCollate`].
///
/// Features must be floating-point (`<f4`, `<f8`, or `|u1`). Targets may be
/// floating-point (regression -> `TargetSample::F32`) or integer (`<u4`, `<i4`,
/// `<i8`, `|u1` -> `TargetSample::U32`).
#[derive(Clone, Debug)]
pub struct NpyPairDataset {
    features: NpyDataset,
    targets: NpyDataset,
}

impl NpyPairDataset {
    /// Open paired feature and target `.npy` files for streaming row access.
    pub fn open(features_path: &Path, targets_path: &Path) -> Result<Self, DataError> {
        let features = NpyDataset::open(features_path)?;
        let targets = NpyDataset::open(targets_path)?;
        if features.len() != targets.len() {
            return Err(DataError::new(format!(
                "NpyPairDataset: row count mismatch (features={}, targets={})",
                features.len(),
                targets.len()
            )));
        }
        match features.dtype() {
            NpyDtype::F32 | NpyDtype::F64 | NpyDtype::U8 => {}
            other => {
                return Err(DataError::new(format!(
                    "NpyPairDataset: unsupported feature dtype {other:?}"
                )));
            }
        }
        Ok(Self { features, targets })
    }

    pub fn feature_shape(&self) -> &[usize] {
        self.features.sample_shape()
    }

    pub fn target_shape(&self) -> &[usize] {
        self.targets.sample_shape()
    }
}

impl Dataset for NpyPairDataset {
    type Item = SamplePair;

    fn len(&self) -> usize {
        self.features.len()
    }

    fn get(&self, index: usize, _rng: &mut CounterRng) -> Result<Self::Item, DataError> {
        let x = self.features.read_row_f32(index)?;
        let y = match self.targets.dtype() {
            NpyDtype::F32 | NpyDtype::F64 => TargetSample::F32 {
                values: self.targets.read_row_f32(index)?,
                shape: self.targets.sample_shape().to_vec(),
            },
            NpyDtype::U32 | NpyDtype::I32 | NpyDtype::I64 | NpyDtype::U8 => TargetSample::U32 {
                values: self.targets.read_row_u32(index)?,
                shape: self.targets.sample_shape().to_vec(),
            },
        };
        Ok(SamplePair {
            x,
            x_shape: self.features.sample_shape().to_vec(),
            y,
        })
    }
}

impl IterableDataset for NpyPairDataset {
    type Item = SamplePair;

    fn iter_epoch(
        &self,
        epoch: u64,
        start_index: u64,
        seed: u64,
    ) -> Result<Box<dyn Iterator<Item = Result<Self::Item, DataError>> + Send>, DataError> {
        let ds = self.clone();
        let len = ds.len();
        let start = usize::try_from(start_index).unwrap_or(len);
        Ok(Box::new((start..len).map(move |idx| {
            let mut rng = counter_stream(seed, epoch, idx as u64);
            ds.get(idx, &mut rng)
        })))
    }
}
