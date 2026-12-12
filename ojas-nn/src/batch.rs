//! Lightweight in-memory mini-batching and `.npy` loading helpers for `ojas-nn`.
//!
//! [`TensorBatcher`] pairs an input [`Tensor`] and a target [`Tensor`] with equal
//! leading dimension, shuffles sample indices deterministically per epoch, and
//! gathers each mini-batch into [`Budget`]-charged tensors that can be passed
//! directly to [`crate::Trainer::step`].
//!
//! [`npy_array_to_tensor`] and [`load_npy_tensor`] bridge [`ojas_io::npy`] into
//! [`Budget`]-charged host tensors (`<f4` -> [`DType::F32`], `<i8` -> [`DType::U32`]).

use std::iter::FusedIterator;
use std::path::Path;

use ojas_core::{
    mix_seed_stream, shape_product, splitmix64_counter, Budget, DType, HostSlice, OjasError,
    Scratch, Tensor,
};
use ojas_io::npy::{read_npy_with_limit, NpyArray};

/// Deterministic, [`Budget`]-charged mini-batcher over paired in-memory host tensors.
///
/// Both `inputs` and `targets` must be contiguous host tensors with rank >= 1,
/// non-zero element count, and equal leading dimension (`shape[0]`).
#[derive(Clone, Debug)]
pub struct TensorBatcher {
    inputs: Tensor,
    targets: Tensor,
    batch_size: usize,
    seed: u64,
    drop_last: bool,
    budget: Budget,
    num_samples: usize,
}

impl TensorBatcher {
    /// Construct a new [`TensorBatcher`] over paired `(inputs, targets)` tensors.
    ///
    /// # Errors
    /// - [`OjasError::OutOfRange`] if `batch_size == 0`.
    /// - [`OjasError::Placement`] if either tensor is not in host memory.
    /// - [`OjasError::Shape`] if either tensor is non-contiguous, rank 0, empty,
    ///   or if `inputs.shape()[0] != targets.shape()[0]`.
    pub fn new(
        inputs: Tensor,
        targets: Tensor,
        batch_size: usize,
        seed: u64,
        drop_last: bool,
        budget: Budget,
    ) -> Result<Self, OjasError> {
        const OP: &str = "TensorBatcher::new";
        if batch_size == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "batch_size must be >= 1".to_string(),
            });
        }
        // Validate host placement, contiguity, and window bounds up front.
        let _ = inputs.host_slice()?;
        let _ = targets.host_slice()?;

        let x_shape = inputs.shape();
        let y_shape = targets.shape();
        if x_shape.is_empty() || y_shape.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "inputs ({x_shape:?}) and targets ({y_shape:?}) must have rank >= 1"
                ),
            });
        }
        if inputs.num_elements()? == 0 || targets.num_elements()? == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("inputs ({x_shape:?}) and targets ({y_shape:?}) must be non-empty"),
            });
        }
        let num_samples = x_shape[0];
        if num_samples != y_shape[0] {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "mismatched sample counts: inputs has {num_samples}, targets has {}",
                    y_shape[0]
                ),
            });
        }

        Ok(Self {
            inputs,
            targets,
            batch_size,
            seed,
            drop_last,
            budget,
            num_samples,
        })
    }

    /// Number of paired samples (`shape[0]`).
    pub fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Configured maximum mini-batch size.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Base seed used for deterministic per-epoch shuffling.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Whether a trailing partial batch smaller than `batch_size` is dropped.
    pub fn drop_last(&self) -> bool {
        self.drop_last
    }

    /// Number of mini-batches yielded per epoch.
    pub fn num_batches(&self) -> usize {
        if self.drop_last {
            self.num_samples / self.batch_size
        } else {
            self.num_samples.div_ceil(self.batch_size)
        }
    }

    /// Borrow the underlying input dataset tensor.
    pub fn inputs(&self) -> &Tensor {
        &self.inputs
    }

    /// Borrow the underlying target dataset tensor.
    pub fn targets(&self) -> &Tensor {
        &self.targets
    }

    /// Deterministic permutation of sample indices `0..num_samples` for `epoch`.
    pub fn epoch_order(&self, epoch: u64) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.num_samples).collect();
        let base = mix_seed_stream(self.seed, epoch);
        let mut counter = 0u64;
        for i in (1..order.len()).rev() {
            let bound = (i + 1) as u64;
            let threshold = bound.wrapping_neg() % bound;
            let j = loop {
                let r = splitmix64_counter(base, counter);
                counter = counter.wrapping_add(1);
                if r >= threshold {
                    break (r % bound) as usize;
                }
            };
            order.swap(i, j);
        }
        order
    }

    /// Return an iterator over shuffled, [`Budget`]-charged `(inputs, targets)`
    /// mini-batches for `epoch`.
    pub fn epoch(&self, epoch: u64) -> TensorBatchIter<'_> {
        let mut order = self.epoch_order(epoch);
        if self.drop_last {
            let usable = (order.len() / self.batch_size) * self.batch_size;
            order.truncate(usable);
        }
        TensorBatchIter {
            batcher: self,
            order,
            cursor: 0,
        }
    }
}

/// Iterator over shuffled mini-batches produced by [`TensorBatcher::epoch`].
#[derive(Debug)]
pub struct TensorBatchIter<'a> {
    batcher: &'a TensorBatcher,
    order: Vec<usize>,
    cursor: usize,
}

impl Iterator for TensorBatchIter<'_> {
    type Item = Result<(Tensor, Tensor), OjasError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.order.len() {
            return None;
        }
        let end = (self.cursor + self.batcher.batch_size).min(self.order.len());
        let indices = &self.order[self.cursor..end];
        self.cursor = end;

        let bx = match gather_rows(&self.batcher.inputs, indices, &self.batcher.budget) {
            Ok(t) => t,
            Err(e) => return Some(Err(e)),
        };
        let by = match gather_rows(&self.batcher.targets, indices, &self.batcher.budget) {
            Ok(t) => t,
            Err(e) => return Some(Err(e)),
        };
        Some(Ok((bx, by)))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.order.len().saturating_sub(self.cursor);
        let batches = remaining.div_ceil(self.batcher.batch_size);
        (batches, Some(batches))
    }
}

impl ExactSizeIterator for TensorBatchIter<'_> {}
impl FusedIterator for TensorBatchIter<'_> {}

/// Gather `indices` along axis 0 of contiguous host tensor `src` into a new
/// [`Budget`]-charged [`Tensor`].
fn gather_rows(src: &Tensor, indices: &[usize], budget: &Budget) -> Result<Tensor, OjasError> {
    const OP: &str = "TensorBatcher::next";
    let tail = &src.shape()[1..];
    let row_elems = shape_product(tail)?;
    let total_elems =
        indices
            .len()
            .checked_mul(row_elems)
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: format!("{} * {row_elems} overflows usize", indices.len()),
            })?;

    let mut out_shape = Vec::with_capacity(src.shape().len());
    out_shape.push(indices.len());
    out_shape.extend_from_slice(tail);

    match src.host_slice()? {
        HostSlice::F32(data) => {
            let scratch = Scratch::<f32>::try_extend(total_elems, budget, |dst| {
                for &idx in indices {
                    let start = idx * row_elems;
                    dst.extend_from_slice(&data[start..start + row_elems]);
                }
            })?;
            Tensor::from_scratch(scratch, &out_shape)
        }
        HostSlice::U32(data) => {
            let scratch = Scratch::<u32>::try_extend(total_elems, budget, |dst| {
                for &idx in indices {
                    let start = idx * row_elems;
                    dst.extend_from_slice(&data[start..start + row_elems]);
                }
            })?;
            Tensor::from_scratch(scratch, &out_shape)
        }
        HostSlice::Bf16(data) => {
            let scratch = Scratch::<u16>::try_extend(total_elems, budget, |dst| {
                for &idx in indices {
                    let start = idx * row_elems;
                    dst.extend_from_slice(&data[start..start + row_elems]);
                }
            })?;
            Tensor::from_half_scratch(scratch, DType::Bf16, &out_shape)
        }
        HostSlice::F16(data) => {
            let scratch = Scratch::<u16>::try_extend(total_elems, budget, |dst| {
                for &idx in indices {
                    let start = idx * row_elems;
                    dst.extend_from_slice(&data[start..start + row_elems]);
                }
            })?;
            Tensor::from_half_scratch(scratch, DType::F16, &out_shape)
        }
    }
}

/// Convert an [`NpyArray`] buffer into a [`Budget`]-charged host [`Tensor`].
///
/// - `<f4` (`data_f32`) becomes a [`DType::F32`] tensor.
/// - `<i8` (`data_i64`) becomes a [`DType::U32`] tensor after verifying every
///   element fits in `0..=u32::MAX`.
/// - `<f8` (`data_f64`) is refused with [`OjasError::Unsupported`] rather than
///   silently narrowed.
pub fn npy_array_to_tensor(array: &NpyArray, budget: &Budget) -> Result<Tensor, OjasError> {
    const OP: &str = "npy_array_to_tensor";
    let expected = shape_product(&array.shape)?;

    match (&array.data_f32, &array.data_i64, &array.data_f64) {
        (Some(values), None, None) => {
            if values.len() != expected {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!(
                        "npy shape {:?} expects {expected} elements, got {}",
                        array.shape,
                        values.len()
                    ),
                });
            }
            let scratch = Scratch::<f32>::try_from_slice(values, budget)?;
            Tensor::from_scratch(scratch, &array.shape)
        }
        (None, Some(values), None) => {
            if values.len() != expected {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!(
                        "npy shape {:?} expects {expected} elements, got {}",
                        array.shape,
                        values.len()
                    ),
                });
            }
            for (idx, &v) in values.iter().enumerate() {
                if u32::try_from(v).is_err() {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!(
                            "integer element {v} at index {idx} is outside 0..={}",
                            u32::MAX
                        ),
                    });
                }
            }
            let scratch = Scratch::<u32>::try_extend(values.len(), budget, |dst| {
                for &v in values {
                    dst.push(v as u32);
                }
            })?;
            Tensor::from_scratch(scratch, &array.shape)
        }
        (None, None, Some(_)) => Err(OjasError::Unsupported {
            op: OP,
            detail: "float64 (<f8) .npy arrays are not supported; convert to float32 (<f4)"
                .to_string(),
        }),
        _ => Err(OjasError::Shape {
            op: OP,
            detail: "NpyArray must contain exactly one populated payload buffer".to_string(),
        }),
    }
}

/// Read a `.npy` file from `path` via [`ojas_io::npy`] and convert it into a
/// [`Budget`]-charged host [`Tensor`].
///
/// Files whose payload cannot possibly fit in `budget` are refused before their
/// payload is allocated, returning [`OjasError::CapacityExceeded`].
pub fn load_npy_tensor(path: &Path, budget: &Budget) -> Result<Tensor, OjasError> {
    const OP: &str = "load_npy_tensor";
    // `<i8` stores 8 bytes per element on disk for a 4-byte `U32` tensor, so
    // allow up to `2 * cap_bytes` during pre-read validation; exact tensor bytes
    // are then reserved from `budget` in `npy_array_to_tensor`.
    let pre_read_limit = budget.cap_bytes().saturating_mul(2);
    let array = read_npy_with_limit(path, Some(pre_read_limit)).map_err(|err| {
        if err.contains("payload budget exceeded") {
            let requested = parse_declared_bytes(&err).unwrap_or(pre_read_limit.saturating_add(1));
            let live = budget.live_bytes().unwrap_or(0);
            OjasError::CapacityExceeded {
                requested,
                cap: budget.cap_bytes(),
                live,
            }
        } else if err.contains("unsupported dtype")
            || err.contains("fortran-order")
            || err.contains("unsupported npy format version")
        {
            OjasError::Unsupported {
                op: OP,
                detail: err,
            }
        } else {
            OjasError::OutOfRange {
                op: OP,
                detail: err,
            }
        }
    })?;
    npy_array_to_tensor(&array, budget)
}

/// Extract the byte count from `ojas-io`'s `"the file declares {want} tensor bytes"`
/// refusal message, if present.
fn parse_declared_bytes(msg: &str) -> Option<u64> {
    const MARKER: &str = "the file declares ";
    let rest = msg.split_once(MARKER)?.1;
    let digits = rest.split_whitespace().next()?;
    digits.parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_npy_path(name: &str) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ojas_nn_batch_{name}_{}_{id}.npy",
            std::process::id()
        ))
    }

    /// Write a v1.0 C-order `.npy` file for any `<f4`, `<i8`, or `<f8` payload.
    fn write_npy_raw(path: &Path, descr: &str, shape: &[usize], payload: &[u8]) {
        let shape_str = if shape.is_empty() {
            "()".to_string()
        } else if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            format!(
                "({})",
                shape
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend(u16::try_from(header.len()).unwrap().to_le_bytes());
        out.extend(header.as_bytes());
        out.extend(payload);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn rejects_mismatched_sample_counts_zero_batch_and_empty_tensors() {
        let budget = Budget::new(1 << 20);
        let x4 = Tensor::from_f32(&[1.0; 8], &[4, 2], &budget).unwrap();
        let y3 = Tensor::from_f32(&[2.0; 3], &[3], &budget).unwrap();

        let err = TensorBatcher::new(x4.clone(), y3, 2, 0, false, budget.clone()).unwrap_err();
        assert!(matches!(err, OjasError::Shape { .. }), "got {err:?}");

        let y4 = Tensor::from_f32(&[2.0; 4], &[4], &budget).unwrap();
        let err =
            TensorBatcher::new(x4.clone(), y4.clone(), 0, 0, false, budget.clone()).unwrap_err();
        assert!(matches!(err, OjasError::OutOfRange { .. }), "got {err:?}");

        // Empty leading dimension
        let empty_x = Tensor::zeros(&[0, 2], DType::F32, &budget).unwrap();
        let empty_y = Tensor::zeros(&[0], DType::U32, &budget).unwrap();
        let err = TensorBatcher::new(empty_x, empty_y, 2, 0, false, budget.clone()).unwrap_err();
        assert!(matches!(err, OjasError::Shape { .. }), "got {err:?}");

        // Non-zero leading dimension but zero inner dimension
        let zero_inner_x = Tensor::zeros(&[4, 0], DType::F32, &budget).unwrap();
        let err =
            TensorBatcher::new(zero_inner_x, y4.clone(), 2, 0, false, budget.clone()).unwrap_err();
        assert!(matches!(err, OjasError::Shape { .. }), "got {err:?}");

        // Rank-0 scalar tensor
        let scalar_x = Tensor::from_f32(&[1.0], &[], &budget).unwrap();
        let scalar_y = Tensor::from_f32(&[2.0], &[], &budget).unwrap();
        let err = TensorBatcher::new(scalar_x, scalar_y, 1, 0, false, budget.clone()).unwrap_err();
        assert!(matches!(err, OjasError::Shape { .. }), "got {err:?}");
    }

    #[test]
    fn deterministic_epoch_shuffling_visits_every_sample_once_and_honors_drop_last() {
        let budget = Budget::new(1 << 20);
        let n = 10usize;
        let x_data: Vec<f32> = (0..n).flat_map(|i| [i as f32, (i * 10) as f32]).collect();
        let y_data: Vec<u32> = (0..n as u32).collect();
        let x = Tensor::from_f32(&x_data, &[n, 2], &budget).unwrap();
        let y = Tensor::from_u32(&y_data, &[n], &budget).unwrap();

        // drop_last = false: 10 samples with batch_size 4 -> [4, 4, 2]
        let batcher =
            TensorBatcher::new(x.clone(), y.clone(), 4, 12345, false, budget.clone()).unwrap();
        assert_eq!(batcher.num_samples(), 10);
        assert_eq!(batcher.num_batches(), 3);

        let ep0_a: Vec<(Vec<f32>, Vec<u32>)> = batcher
            .epoch(0)
            .map(|r| {
                let (bx, by) = r.unwrap();
                (bx.to_f32_vec().unwrap(), by.to_u32_vec().unwrap())
            })
            .collect();
        let ep0_b: Vec<(Vec<f32>, Vec<u32>)> = batcher
            .epoch(0)
            .map(|r| {
                let (bx, by) = r.unwrap();
                (bx.to_f32_vec().unwrap(), by.to_u32_vec().unwrap())
            })
            .collect();
        assert_eq!(ep0_a, ep0_b, "same (seed, epoch) must be deterministic");

        // Verify batch shapes and paired alignment, and that every sample appears once.
        let sizes: Vec<usize> = ep0_a.iter().map(|(_, by)| by.len()).collect();
        assert_eq!(sizes, vec![4, 4, 2]);
        let mut seen = Vec::new();
        for (bx, by) in &ep0_a {
            for (k, &label) in by.iter().enumerate() {
                assert_eq!(bx[k * 2], label as f32);
                assert_eq!(bx[k * 2 + 1], (label * 10) as f32);
                seen.push(label);
            }
        }
        let mut sorted = seen.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n as u32).collect::<Vec<_>>());

        // Different epoch yields a different permutation.
        let ep1_order = batcher.epoch_order(1);
        assert_ne!(batcher.epoch_order(0), ep1_order);

        // drop_last = true: 10 samples with batch_size 4 -> [4, 4] (8 samples total)
        let batcher_drop =
            TensorBatcher::new(x.clone(), y.clone(), 4, 12345, true, budget.clone()).unwrap();
        assert_eq!(batcher_drop.num_batches(), 2);
        let iter = batcher_drop.epoch(0);
        assert_eq!(iter.len(), 2);
        let dropped_batches: Vec<(Tensor, Tensor)> = iter.collect::<Result<_, _>>().unwrap();
        assert_eq!(dropped_batches.len(), 2);
        assert_eq!(dropped_batches[0].0.shape(), &[4, 2]);
        assert_eq!(dropped_batches[1].0.shape(), &[4, 2]);

        // drop_last = true when num_samples < batch_size -> 0 batches
        let batcher_empty = TensorBatcher::new(x, y, 16, 12345, true, budget).unwrap();
        assert_eq!(batcher_empty.num_batches(), 0);
        assert_eq!(batcher_empty.epoch(0).count(), 0);
    }

    #[test]
    fn gathered_batches_charge_budget_and_refuse_over_budget() {
        // Dataset: x [4, 2] f32 = 32 bytes, y [4] u32 = 16 bytes -> 48 bytes total.
        // One batch of size 2: bx [2, 2] f32 = 16 bytes, by [2] u32 = 8 bytes -> 24 bytes.
        let budget = Budget::new(72);
        let x =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2], &budget).unwrap();
        let y = Tensor::from_u32(&[0, 1, 2, 3], &[4], &budget).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 48);

        let batcher = TensorBatcher::new(x, y, 2, 7, false, budget.clone()).unwrap();
        let mut iter = batcher.epoch(0);
        let (bx, by) = iter.next().unwrap().unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 72);

        // Holding the first batch leaves 0 headroom, so the second batch must fail cleanly.
        let err = iter.next().unwrap().unwrap_err();
        assert!(
            matches!(err, OjasError::CapacityExceeded { .. }),
            "expected CapacityExceeded, got {err:?}"
        );
        assert_eq!(budget.live_bytes().unwrap(), 72);

        drop(bx);
        drop(by);
        assert_eq!(budget.live_bytes().unwrap(), 48);
    }

    #[test]
    fn npy_helper_converts_f32_and_i64_and_refuses_over_budget_and_invalid() {
        let f32_path = temp_npy_path("f32");
        let i64_path = temp_npy_path("i64");
        let neg_path = temp_npy_path("neg_i64");
        let f64_path = temp_npy_path("f64");

        let f32_vals = [1.5f32, -2.25, 3.0, 4.5, 5.0, 6.0];
        let f32_payload: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_raw(&f32_path, "<f4", &[3, 2], &f32_payload);

        let i64_vals = [0i64, 42, 299];
        let i64_payload: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_raw(&i64_path, "<i8", &[3], &i64_payload);

        let neg_payload: Vec<u8> = [-1i64, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_raw(&neg_path, "<i8", &[2], &neg_payload);

        let f64_payload: Vec<u8> = [1.0f64, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        write_npy_raw(&f64_path, "<f8", &[2], &f64_payload);

        // Exact budget for both tensors: 6 * 4 = 24 bytes (f32) + 3 * 4 = 12 bytes (u32) = 36 bytes.
        let budget = Budget::new(36);
        let x = load_npy_tensor(&f32_path, &budget).unwrap();
        assert_eq!(x.dtype(), DType::F32);
        assert_eq!(x.shape(), &[3, 2]);
        assert_eq!(x.to_f32_vec().unwrap(), f32_vals);
        assert_eq!(budget.live_bytes().unwrap(), 24);

        let y = load_npy_tensor(&i64_path, &budget).unwrap();
        assert_eq!(y.dtype(), DType::U32);
        assert_eq!(y.shape(), &[3]);
        assert_eq!(y.to_u32_vec().unwrap(), vec![0, 42, 299]);
        assert_eq!(budget.live_bytes().unwrap(), 36);

        // Over-budget refusal when headroom is exhausted (file fits in 2*cap, exceeds remaining headroom).
        let err = load_npy_tensor(&f32_path, &budget).unwrap_err();
        assert!(
            matches!(err, OjasError::CapacityExceeded { .. }),
            "expected CapacityExceeded on tight headroom, got {err:?}"
        );

        // Over-budget refusal before reading payload (file > 2*cap).
        let tiny_budget = Budget::new(8);
        let err = load_npy_tensor(&f32_path, &tiny_budget).unwrap_err();
        assert!(
            matches!(err, OjasError::CapacityExceeded { .. }),
            "expected CapacityExceeded on tiny cap, got {err:?}"
        );
        assert_eq!(tiny_budget.live_bytes().unwrap(), 0);

        // Negative integer and float64 refusals.
        let big_budget = Budget::new(1 << 16);
        let err = load_npy_tensor(&neg_path, &big_budget).unwrap_err();
        assert!(matches!(err, OjasError::OutOfRange { .. }), "got {err:?}");

        let err = load_npy_tensor(&f64_path, &big_budget).unwrap_err();
        assert!(matches!(err, OjasError::Unsupported { .. }), "got {err:?}");

        // Direct NpyArray conversion with mismatched shape is refused.
        let bad_arr = NpyArray {
            shape: vec![2, 2],
            data_f32: Some(vec![1.0, 2.0]),
            data_i64: None,
            data_f64: None,
        };
        let err = npy_array_to_tensor(&bad_arr, &big_budget).unwrap_err();
        assert!(matches!(err, OjasError::Shape { .. }), "got {err:?}");

        let _ = fs::remove_file(&f32_path);
        let _ = fs::remove_file(&i64_path);
        let _ = fs::remove_file(&neg_path);
        let _ = fs::remove_file(&f64_path);
    }
}
