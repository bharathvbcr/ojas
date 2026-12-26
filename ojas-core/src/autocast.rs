//! Dynamic bf16 autocast for any [`Backend`].
//!
//! A region is a per-thread stack on one [`Autocast`] value (shared across
//! clones of that wrapper), not a process global. Inside a
//! [`AutocastMode::Bf16`] region, matmul-class ops round untagged f32 operands
//! and their activation outputs:
//! - On backends where [`crate::BackendCore::native_bf16_compute`] is `true`,
//!   ops that accept `Bf16` operands allocate 2-byte `DType::Bf16` copies via
//!   `to_bf16`.
//! - Otherwise (`native_bf16_compute() == false`, e.g. CPU and wgpu), copies
//!   are rounded 4-byte `F32` tensors via `cast_bf16`, avoiding double 2-byte
//!   plus 4-byte widening scratch.
//!
//! A `Bf16` tensor the caller holds passes through to the matmul-class ops that
//! take it ([`crate::BackendCore::bf16_operands`]). The storage compute tag
//! records that the bits are already rounded, so a second cast clones.
//! Norms, embeddings, the loss, the optimizer and the gated delta rule (its
//! state is a running sum over the whole sequence) stay f32. A device tensor
//! is never downloaded to round it.
//!
//! # Policy for the SAM and EmbeddingGemma 2 encoder ops
//!
//! Each op added for the SAM and EmbeddingGemma 2 encoders has one
//! [`AutocastClass`], assigned
//! once in `SAM_AUTOCAST_POLICY` below and enforced op by op by
//! `ojas-cpu/tests/autocast_sam_policy.rs`, which also fails when a
//! `Backend` method is added without a class. The classes are matmul-class
//! (round operands, round the output), pointwise (round the output only
//! when the gating operands are already bf16-tagged), reduction (always
//! f32) and data movement (never round, carry the tag). GELU (erf and tanh),
//! ReLU, scale, the broadcast ops, max pooling, bilinear resampling and
//! interleaved RoPE are all pointwise, like SiLU and half-split RoPE before
//! them; the three norms, softmax, the masked sequence mean and L2
//! normalization pin f32, and so do the norm backwards (GroupNorm's too).
//!
//! [`Backend`]: crate::Backend

use crate::backend::{
    AdagradBatchEntry, AdagradConfig, AdamBatchEntry, AdamConfig, AdamWConfig, AffineGrad,
    AttentionGrad, AttentionOpts, Backend, BackendCore, BackendFloat, BackendId, BackendInt,
    BackendModule, BackendOptim, CeChunk, CeGrads, GatedRmsGrad, GdnDecayGrad, GdnForward, GdnGrad,
    GdnInputs, LinearCe, MuonNs5Config, PerHeadGateGrad, RMSpropBatchEntry, RmspropConfig,
    SgdConfig, ValueResidualGrad,
};
use crate::batch_norm::{BatchNormOut, RunningStats};
use crate::budget::Budget;
use crate::dtype::DType;
use crate::error::OjasError;
use crate::fp8::FP8_E4M3_MAX;
use crate::spatial::{Conv2dParams, ConvGrad, ConvTranspose2dParams};
use crate::tensor::{Tensor, COMPUTE_BF16, COMPUTE_F16, COMPUTE_F32, COMPUTE_FP8_E4M3};
use std::collections::HashMap;
use std::ops::Deref;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, ThreadId};

/// Bit 31 of the depth word. The live frame count is at most 64 × 64.
const POISON_BIT: u32 = 1 << 31;
const MAX_DEPTH: usize = 64;
const MAX_THREADS: usize = 64;

/// Whether the calling thread's innermost region lowers matmul-class ops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutocastMode {
    /// Leave every op in f32. This is the mode of an empty stack.
    #[default]
    Off,
    /// Round operands and activation outputs of matmul-class ops to bf16.
    Bf16,
    /// Round operands and activation outputs of matmul-class ops to IEEE f16.
    /// Pair with [`GradScaler`] to prevent gradient underflow and skip steps on overflow.
    F16,
    /// Lower matmul-class ops to FP8 (E4M3FN) with delayed per-tensor scaling.
    /// Backends without FP8 support fail closed with [`OjasError::Unsupported`].
    Fp8,
}

/// Maximum amax history window length allowed by [`Fp8DelayedScalingConfig`].
pub const MAX_FP8_HISTORY_LEN: usize = 1024;
/// Maximum number of distinct named tensors tracked in one [`Autocast`] FP8 scaling table.
pub const MAX_FP8_TRACKED_TENSORS: usize = 4096;

/// Configuration for delayed per-tensor FP8 dynamic scaling in [`AutocastMode::Fp8`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fp8DelayedScalingConfig {
    /// Number of recent steps to retain in each tensor's `amax` ring buffer (`1..=MAX_FP8_HISTORY_LEN`).
    pub history_len: usize,
    /// Safety margin in powers of two (`scale = fp8_max / (amax * 2^margin)`).
    pub margin: u32,
    /// Upper clamp on scale factor to avoid overflow when `amax` is near zero.
    pub max_scale: f32,
    /// Lower clamp on scale factor.
    pub min_scale: f32,
}

impl Default for Fp8DelayedScalingConfig {
    fn default() -> Self {
        Self {
            history_len: 16,
            margin: 0,
            max_scale: 65536.0,
            min_scale: 1e-6,
        }
    }
}

impl Fp8DelayedScalingConfig {
    /// Validates that history length, margin, and scale bounds are finite and within range.
    pub fn validate(&self) -> Result<(), OjasError> {
        const OP: &str = "Fp8DelayedScalingConfig::validate";
        if self.history_len == 0 || self.history_len > MAX_FP8_HISTORY_LEN {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "history_len {} must be in 1..={MAX_FP8_HISTORY_LEN}",
                    self.history_len
                ),
            });
        }
        if self.margin > 16 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("margin {} exceeds maximum 16", self.margin),
            });
        }
        if !self.max_scale.is_finite() || !self.min_scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        if self.min_scale <= 0.0 || self.max_scale < self.min_scale {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "invalid scale bounds [{}, {}]",
                    self.min_scale, self.max_scale
                ),
            });
        }
        Ok(())
    }
}

/// Per-tensor delayed scaling state (bounded `amax` ring buffer + current scale).
#[derive(Clone, Debug)]
struct Fp8TensorScale {
    amax_history: Vec<f32>,
    cursor: usize,
    scale: f32,
}

impl Fp8TensorScale {
    fn new(history_len: usize) -> Result<Self, OjasError> {
        let mut amax_history = Vec::new();
        if amax_history.try_reserve_exact(history_len).is_err() {
            return Err(OjasError::capacity_exceeded(
                (history_len * std::mem::size_of::<f32>()) as u64,
                0,
                0,
            ));
        }
        amax_history.resize(history_len, 0.0);
        Ok(Self {
            amax_history,
            cursor: 0,
            scale: 1.0,
        })
    }

    fn record_amax(&mut self, amax: f32) -> Result<(), OjasError> {
        if !amax.is_finite() || amax < 0.0 {
            return Err(OjasError::NonFinite {
                op: "Autocast::record_fp8_amax",
            });
        }
        let slot = self.cursor % self.amax_history.len();
        self.amax_history[slot] = self.amax_history[slot].max(amax);
        Ok(())
    }

    fn step(&mut self, cfg: Fp8DelayedScalingConfig) {
        let max_amax = self.amax_history.iter().copied().fold(0.0f32, f32::max);
        if max_amax > 0.0 {
            let margin_factor = (1u32 << cfg.margin) as f32;
            let raw = FP8_E4M3_MAX / (max_amax * margin_factor);
            if raw.is_finite() {
                self.scale = raw.clamp(cfg.min_scale, cfg.max_scale);
            } else {
                self.scale = cfg.max_scale;
            }
        }
        self.cursor = self.cursor.wrapping_add(1);
        let next_slot = self.cursor % self.amax_history.len();
        self.amax_history[next_slot] = 0.0;
    }
}

struct Fp8ScalingTable {
    config: Fp8DelayedScalingConfig,
    entries: HashMap<String, Fp8TensorScale>,
}

impl Fp8ScalingTable {
    fn new(config: Fp8DelayedScalingConfig) -> Self {
        Self {
            config,
            entries: HashMap::new(),
        }
    }
}

/// `bits << 16`. Every bf16 value is an f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round to nearest even on the dropped 16 bits.
///
/// NaN keeps its sign and the top payload bits and sets the quiet bit
/// `0x0040`. The largest non-NaN magnitude, with the sign bit set
/// (`0xFF7FFFFF`), plus the round increment `0x8000` is `0xFF87FFFF` and
/// does not wrap a `u32`.
///
/// This is the one NaN rule of every ojas bf16 conversion: this function on
/// the host (ojas-io and the CPU's `to_bf16` and `cast_bf16` call it), and
/// the same integer sequence in the Metal and wgpu kernels. It is not torch's: torch 2.13 on arm64 (CPU and MPS,
/// measured 2026-10-10) maps every f32 NaN to `0x7FC0`, dropping the sign
/// and the payload; torch's x86 vector paths were not measured. The
/// difference is kept on purpose (decided 2026-10-10, gp-bf16-compute-tier):
/// the matmul-class ops refuse a NaN operand before reading it, so the bits
/// of a bf16 NaN reach only `cast_bf16`, `to_bf16` and checkpoint writes,
/// where keeping the payload round-trips a quiet NaN bit for bit.
/// `ojas-io/tests/half_float.rs` pins the rule. (f16 is not split this way:
/// ojas's `f32_to_f16` and torch's both keep the sign and the top payload.)
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round = 0x7FFF + ((bits >> 16) & 1);
    ((bits + round) >> 16) as u16
}

/// Round `value` to bf16 and widen it back to f32. The low 16 bits are zero.
pub fn round_f32_to_bf16(value: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(value))
}

/// Exact widening of an IEEE-754 f16 bit pattern to f32, including subnormals,
/// signed zeros, infinities and NaN payloads.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let man = u32::from(bits & 0x03FF);
    match (exp, man) {
        (0, 0) => f32::from_bits(sign),
        // man * 2^-24 is exact in f32: man < 2^10 and the result is normal.
        (0, _) => f32::from_bits(sign | (man as f32 * f32::from_bits(0x3380_0000)).to_bits()),
        (31, 0) => f32::from_bits(sign | 0x7F80_0000),
        (31, _) => f32::from_bits(sign | 0x7F80_0000 | (man << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (man << 13)),
    }
}

/// Round to nearest even IEEE-754 f16; `|value| >= 65520` becomes infinity,
/// values at or below `2^-25` in magnitude become a signed zero. NaN keeps its
/// sign and top 10 payload bits and sets the quiet bit `0x0200`.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7C00 | 0x0200 | ((abs >> 13) & 0x03FF) as u16;
    }
    let e = (abs >> 23) as i32 - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = (14 - e) as u32;
        let r = round_shift(m, shift);
        return sign | r as u16;
    }
    let h = ((e as u32) << 10) | ((abs >> 13) & 0x03FF);
    let rem = abs & 0x1FFF;
    let h = if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h + 1
    } else {
        h
    };
    sign | h as u16
}

fn round_shift(m: u32, shift: u32) -> u32 {
    let r = m >> shift;
    let rem = m & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && r & 1 == 1) {
        r + 1
    } else {
        r
    }
}

/// Round `value` to IEEE-754 f16 and widen it back to f32.
pub fn round_f32_to_f16(value: f32) -> f32 {
    f16_to_f32(f32_to_f16(value))
}

/// Configuration for [`GradScaler`], matching PyTorch `torch.amp.GradScaler`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradScalerConfig {
    /// Initial loss scale factor (default `65536.0`, i.e. `2^16`).
    pub init_scale: f64,
    /// Factor by which the scale is multiplied after `growth_interval` finite steps (default `2.0`).
    pub growth_factor: f64,
    /// Factor by which the scale is multiplied when inf/NaN gradients are detected (default `0.5`).
    pub backoff_factor: f64,
    /// Consecutive finite steps required before growing the scale (default `2000`).
    pub growth_interval: u64,
    /// Whether scaling is active. When `false`, every method is a pass-through.
    pub enabled: bool,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            init_scale: 65536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            enabled: true,
        }
    }
}

/// Dynamic loss scaler for [`AutocastMode::F16`] mixed-precision training.
///
/// Scales losses before backward to preserve small f16 gradients, unscales
/// gradients before clipping and the optimizer step while checking for
/// inf/NaN overflow, skips the optimizer step when overflow is detected, and
/// dynamically adjusts the scale factor on [`GradScaler::update`].
#[derive(Clone, Debug)]
pub struct GradScaler {
    config: GradScalerConfig,
    scale: f64,
    growth_tracker: u64,
    found_inf: bool,
    unscaled: bool,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self::new(GradScalerConfig::default()).expect("default GradScalerConfig is valid")
    }
}

impl GradScaler {
    /// Validate `config` and construct a [`GradScaler`].
    pub fn new(config: GradScalerConfig) -> Result<Self, OjasError> {
        const OP: &str = "grad_scaler";
        if !config.init_scale.is_finite() || config.init_scale <= 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("init_scale {} must be finite and > 0", config.init_scale),
            });
        }
        if !config.growth_factor.is_finite() || config.growth_factor <= 1.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "growth_factor {} must be finite and > 1",
                    config.growth_factor
                ),
            });
        }
        if !config.backoff_factor.is_finite()
            || config.backoff_factor <= 0.0
            || config.backoff_factor >= 1.0
        {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "backoff_factor {} must be finite and in (0, 1)",
                    config.backoff_factor
                ),
            });
        }
        if config.growth_interval == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "growth_interval must be >= 1".to_string(),
            });
        }
        Ok(Self {
            config,
            scale: config.init_scale,
            growth_tracker: 0,
            found_inf: false,
            unscaled: false,
        })
    }

    /// Current loss scale factor (`1.0` when disabled).
    pub fn scale(&self) -> f64 {
        if self.config.enabled {
            self.scale
        } else {
            1.0
        }
    }

    /// Whether scaling is enabled.
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Number of consecutive finite steps since the last scale change.
    pub fn growth_tracker(&self) -> u64 {
        self.growth_tracker
    }

    /// Whether inf/NaN was detected during the current step's unscale.
    pub fn found_inf(&self) -> bool {
        self.found_inf
    }

    /// Scale a scalar loss value before backward.
    pub fn scale_loss(&self, loss: f32) -> f32 {
        if self.config.enabled {
            loss * (self.scale as f32)
        } else {
            loss
        }
    }

    /// Scale a loss or upstream-gradient tensor on `backend`.
    pub fn scale_tensor<B: Backend + ?Sized>(
        &self,
        backend: &B,
        tensor: &Tensor,
    ) -> Result<Tensor, OjasError> {
        if !self.config.enabled {
            return Ok(tensor.clone());
        }
        backend.scale_forward(tensor, self.scale as f32)
    }

    /// Unscale `grads` in place by `1 / scale` and check for inf/NaN values.
    ///
    /// Returns `Ok(true)` if all gradients are finite after unscaling, or
    /// `Ok(false)` if any gradient contained inf/NaN (in which case
    /// [`Self::found_inf`] is set to `true` and the caller should skip the
    /// optimizer step).
    pub fn unscale_grads<B: Backend + ?Sized>(
        &mut self,
        backend: &B,
        grads: &mut [Tensor],
    ) -> Result<bool, OjasError> {
        if !self.config.enabled {
            self.unscaled = true;
            self.found_inf = false;
            return Ok(true);
        }
        let inv_scale = (1.0 / self.scale) as f32;
        if !inv_scale.is_finite() || inv_scale == 0.0 {
            self.unscaled = true;
            self.found_inf = true;
            return Ok(false);
        }
        // Check finiteness before mutating gradients so an overflow leaves
        // gradients inspectable and never triggers a hard NonFinite error.
        let grad_refs: Vec<&Tensor> = grads.iter().collect();
        let has_nonfinite = match backend.scan_f32_grads(&grad_refs, false) {
            Ok(summaries) => summaries.iter().any(|s| s.non_finite),
            Err(OjasError::NonFinite { .. }) => true,
            Err(e) => return Err(e),
        };
        if has_nonfinite {
            self.unscaled = true;
            self.found_inf = true;
            return Ok(false);
        }
        for g in grads.iter_mut() {
            match backend.scale_grad(g, inv_scale) {
                Ok(()) => {}
                Err(OjasError::NonFinite { .. }) => {
                    self.unscaled = true;
                    self.found_inf = true;
                    return Ok(false);
                }
                Err(e) => return Err(e),
            }
        }
        self.unscaled = true;
        self.found_inf = false;
        Ok(true)
    }

    /// Unscale `grads` (if not already unscaled this step) and invoke
    /// `optimizer_step` only if all gradients are finite.
    ///
    /// Returns `Ok(true)` if `optimizer_step` ran, or `Ok(false)` if the step
    /// was skipped due to inf/NaN overflow.
    pub fn step<B: Backend + ?Sized, F>(
        &mut self,
        backend: &B,
        grads: &mut [Tensor],
        optimizer_step: F,
    ) -> Result<bool, OjasError>
    where
        F: FnOnce(&[Tensor]) -> Result<(), OjasError>,
    {
        if !self.unscaled {
            self.unscale_grads(backend, grads)?;
        }
        if self.found_inf {
            return Ok(false);
        }
        optimizer_step(grads)?;
        Ok(true)
    }

    /// Adjust the loss scale based on whether inf/NaN was seen this step, and
    /// reset per-step state for the next iteration.
    pub fn update(&mut self) {
        if !self.config.enabled {
            self.found_inf = false;
            self.unscaled = false;
            return;
        }
        if self.found_inf {
            self.scale *= self.config.backoff_factor;
            self.growth_tracker = 0;
        } else {
            self.growth_tracker = self.growth_tracker.saturating_add(1);
            if self.growth_tracker >= self.config.growth_interval {
                let next = self.scale * self.config.growth_factor;
                if next.is_finite() {
                    self.scale = next;
                }
                self.growth_tracker = 0;
            }
        }
        self.found_inf = false;
        self.unscaled = false;
    }
}

/// How [`Autocast`] treats one op inside a [`AutocastMode::Bf16`] region.
/// Operand indices count the op's tensor parameters in `Backend` method
/// order, with an `AttentionOpts` bias after the last one. Outside a region
/// every class passes the call through.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutocastClass {
    /// A matmul-class op. Untagged `F32` operands round to bf16 before the
    /// op (`prep`), except the operands in `f32_operands`, which the inner
    /// backend reads as they are. The outputs are rounded and tagged
    /// (`emit`), except those in `f32_outputs`.
    Matmul {
        f32_operands: &'static [usize],
        f32_outputs: &'static [usize],
    },
    /// An elementwise, pooling, resampling or rotation op: nothing rounds
    /// before the op, and the output is rounded and
    /// tagged only when every operand in `tag_from` is already
    /// bf16-tagged (`promote`). An untagged input never starts rounding.
    Pointwise { tag_from: &'static [usize] },
    /// A reduction (a norm's statistics, a softmax sum): nothing rounds and
    /// the output is tagged `F32` whatever the tags of the operands
    /// (`pass` then `keep_f32`).
    Reduction,
    /// Data movement: values are copied, never rounded, and the output is
    /// bf16-tagged only when every input is (`copy_tag`).
    Move,
    /// An op with no tensor input (a constant): never rounded, and the
    /// output keeps whatever tag the inner backend gave it (a fresh
    /// allocation is `F32`-tagged); `Autocast` does not set one.
    Source,
}

/// The class of every op added for the SAM and EmbeddingGemma 2 encoders (the
/// attention, encoder and spatial ops): the specification of the policy. The methods of
/// [`Autocast`] implement it and nothing reads this table at run time; the
/// test named below is what keeps the two in agreement. `rope_interleaved_*`
/// gate on the data operand only; the cos and sin tables do not. The
/// convolutions round their bias with the other operands; `linear_bias_forward`
/// keeps its bias `F32`. Attention rounds its bias and leaves the saved
/// log-sum-exp `F32`, as the causal pair does. The convolution backwards read
/// their bias for its shape only, so it is not rounded, and keep the weight
/// and bias gradients `F32`, as `linear_backward` keeps its weight gradient;
/// `linear_bias_backward` does the same. `max_pool2d_backward` gates on the
/// incoming gradient, not the input. The norm and softmax backwards are
/// reductions like their forwards: `F32` whatever the tags. The pointwise
/// backwards gate on every operand they read, as `silu_backward` does.
/// `interpolate_bilinear_backward` gates on the incoming gradient only (the
/// input is read for its shape), as `max_pool2d_backward` does.
/// `avg_pool2d_forward` is a reduction (a window's `f64` mean stays `f32`
/// whatever the tags, unlike the max, which only selects a value);
/// `avg_pool2d_backward` gates on the incoming gradient as the max's does
/// (one division of each copied sum). `batch_norm_forward` and
/// `batch_norm_backward` are reductions like the other norms: the statistics,
/// the running statistics and the sums stay `f32` whatever the tags.
/// `seq_mean_forward` and `l2_normalize_forward` are reductions: the mean's
/// `f64` sum and the norm stay `f32` whatever the tags (the `key_lens`
/// operand is an integer and passes through). `attention` with a `scale` or
/// `radius` follows the attention entries unchanged: the options pass to the
/// inner backend as given.
///
/// `ojas-cpu/tests/autocast_sam_policy.rs` runs each entry against
/// `Autocast<CpuBackend>`, so an op added to the `Backend` trait or changed
/// in `Autocast` without a matching entry here fails that test.
#[doc(hidden)]
pub const SAM_AUTOCAST_POLICY: &[(&str, AutocastClass)] = &[
    (
        "attention_forward",
        AutocastClass::Matmul {
            f32_operands: &[],
            f32_outputs: &[],
        },
    ),
    (
        "attention_forward_saving",
        AutocastClass::Matmul {
            f32_operands: &[],
            f32_outputs: &[1],
        },
    ),
    // The saved output (3) is never rounded: an untagged one passes through
    // f32 and a bf16-tagged one is replaced by an f32 recompute, because the
    // backward's `dO · O` must cancel the softmax row sum (see
    // `Autocast::causal_sdpa_backward`). The log-sum-exp (4) stays f32 too.
    (
        "attention_backward",
        AutocastClass::Matmul {
            f32_operands: &[3, 4],
            f32_outputs: &[],
        },
    ),
    (
        "linear_bias_forward",
        AutocastClass::Matmul {
            f32_operands: &[2],
            f32_outputs: &[],
        },
    ),
    (
        "conv2d_forward",
        AutocastClass::Matmul {
            f32_operands: &[],
            f32_outputs: &[],
        },
    ),
    (
        "conv_transpose2d_forward",
        AutocastClass::Matmul {
            f32_operands: &[],
            f32_outputs: &[],
        },
    ),
    (
        "conv2d_backward",
        AutocastClass::Matmul {
            f32_operands: &[2],
            f32_outputs: &[1, 2],
        },
    ),
    (
        "conv_transpose2d_backward",
        AutocastClass::Matmul {
            f32_operands: &[2],
            f32_outputs: &[1, 2],
        },
    ),
    (
        "linear_bias_backward",
        AutocastClass::Matmul {
            f32_operands: &[2],
            f32_outputs: &[1, 2],
        },
    ),
    (
        "gelu_erf_forward",
        AutocastClass::Pointwise { tag_from: &[0] },
    ),
    (
        "gelu_erf_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "gelu_tanh_forward",
        AutocastClass::Pointwise { tag_from: &[0] },
    ),
    (
        "gelu_tanh_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    ("relu_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "relu_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "swiglu_forward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "swiglu_backward",
        AutocastClass::Pointwise {
            tag_from: &[0, 1, 2],
        },
    ),
    ("scale_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "broadcast_add_forward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "broadcast_add_backward",
        AutocastClass::Pointwise {
            tag_from: &[0, 1, 2],
        },
    ),
    (
        "broadcast_mul_forward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "broadcast_mul_backward",
        AutocastClass::Pointwise {
            tag_from: &[0, 1, 2],
        },
    ),
    (
        "max_pool2d_forward",
        AutocastClass::Pointwise { tag_from: &[0] },
    ),
    (
        "max_pool2d_backward",
        AutocastClass::Pointwise { tag_from: &[1] },
    ),
    ("avg_pool2d_forward", AutocastClass::Reduction),
    (
        "avg_pool2d_backward",
        AutocastClass::Pointwise { tag_from: &[1] },
    ),
    ("batch_norm_forward", AutocastClass::Reduction),
    ("batch_norm_backward", AutocastClass::Reduction),
    (
        "interpolate_bilinear_forward",
        AutocastClass::Pointwise { tag_from: &[0] },
    ),
    (
        "interpolate_bilinear_backward",
        AutocastClass::Pointwise { tag_from: &[1] },
    ),
    (
        "rope_interleaved_forward",
        AutocastClass::Pointwise { tag_from: &[0] },
    ),
    (
        "rope_interleaved_backward",
        AutocastClass::Pointwise { tag_from: &[0] },
    ),
    ("layer_norm_forward", AutocastClass::Reduction),
    ("layer_norm_backward", AutocastClass::Reduction),
    ("channel_layer_norm_forward", AutocastClass::Reduction),
    ("channel_layer_norm_backward", AutocastClass::Reduction),
    ("group_norm_forward", AutocastClass::Reduction),
    ("group_norm_backward", AutocastClass::Reduction),
    ("softmax_forward", AutocastClass::Reduction),
    ("softmax_backward", AutocastClass::Reduction),
    ("seq_mean_forward", AutocastClass::Reduction),
    ("seq_mean_backward", AutocastClass::Reduction),
    ("l2_normalize_forward", AutocastClass::Reduction),
    ("l2_normalize_backward", AutocastClass::Reduction),
    ("concat", AutocastClass::Move),
    ("slice", AutocastClass::Move),
    ("slice_backward", AutocastClass::Move),
    ("tanh_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "tanh_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    ("reduce_sum", AutocastClass::Reduction),
    ("reduce_sum_backward", AutocastClass::Move),
    ("reduce_mean", AutocastClass::Reduction),
    (
        "reduce_mean_backward",
        AutocastClass::Pointwise { tag_from: &[0] },
    ),
    ("fill", AutocastClass::Source),
    (
        "sub_forward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "sub_backward",
        AutocastClass::Pointwise {
            tag_from: &[0, 1, 2],
        },
    ),
    (
        "div_forward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "div_backward",
        AutocastClass::Pointwise {
            tag_from: &[0, 1, 2],
        },
    ),
    ("pow_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "pow_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    ("sqrt_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "sqrt_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    ("exp_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "exp_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    ("log_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "log_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "dropout_forward",
        AutocastClass::Pointwise { tag_from: &[0] },
    ),
    (
        "dropout_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    ("mse_loss_forward", AutocastClass::Reduction),
    ("mse_loss_backward", AutocastClass::Reduction),
    ("l1_loss_forward", AutocastClass::Reduction),
    ("l1_loss_backward", AutocastClass::Reduction),
    ("huber_loss_forward", AutocastClass::Reduction),
    ("huber_loss_backward", AutocastClass::Reduction),
    (
        "broadcast_sub_forward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "broadcast_sub_backward",
        AutocastClass::Pointwise {
            tag_from: &[0, 1, 2],
        },
    ),
    (
        "broadcast_div_forward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    (
        "broadcast_div_backward",
        AutocastClass::Pointwise {
            tag_from: &[0, 1, 2],
        },
    ),
    ("abs_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "abs_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    ("neg_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    ("neg_backward", AutocastClass::Pointwise { tag_from: &[0] }),
    ("clamp_forward", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "clamp_backward",
        AutocastClass::Pointwise { tag_from: &[0, 1] },
    ),
    ("reduce_max", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "reduce_max_backward",
        AutocastClass::Pointwise { tag_from: &[1] },
    ),
    ("reduce_min", AutocastClass::Pointwise { tag_from: &[0] }),
    (
        "reduce_min_backward",
        AutocastClass::Pointwise { tag_from: &[1] },
    ),
    ("log_softmax_forward", AutocastClass::Reduction),
    ("log_softmax_backward", AutocastClass::Reduction),
    ("softplus_forward", AutocastClass::Reduction),
    ("softplus_backward", AutocastClass::Reduction),
    ("sequence_log_probs_forward", AutocastClass::Reduction),
    ("sequence_log_probs_backward", AutocastClass::Reduction),
    (
        "matmul_forward",
        AutocastClass::Matmul {
            f32_operands: &[],
            f32_outputs: &[],
        },
    ),
    (
        "matmul_backward",
        AutocastClass::Matmul {
            f32_operands: &[],
            f32_outputs: &[],
        },
    ),
    ("bce_loss_forward", AutocastClass::Reduction),
    ("bce_loss_backward", AutocastClass::Reduction),
    ("bce_loss_with_opts_forward", AutocastClass::Reduction),
    ("bce_loss_with_opts_backward", AutocastClass::Reduction),
    ("bce_with_logits_forward", AutocastClass::Reduction),
    ("bce_with_logits_backward", AutocastClass::Reduction),
    (
        "bce_with_logits_with_opts_forward",
        AutocastClass::Reduction,
    ),
    (
        "bce_with_logits_with_opts_backward",
        AutocastClass::Reduction,
    ),
    ("log_sigmoid_forward", AutocastClass::Reduction),
    ("log_sigmoid_backward", AutocastClass::Reduction),
    ("kl_div_forward", AutocastClass::Reduction),
    ("kl_div_backward", AutocastClass::Reduction),
    ("nll_loss_forward", AutocastClass::Reduction),
    ("nll_loss_backward", AutocastClass::Reduction),
];

/// Native half-precision dtype-boundary contract for every `op` method in
/// [`crate::BACKEND_OP_METHODS`].
///
/// When `native_bf16_compute()` or `native_f16_compute()` is enabled on the
/// inner backend, matmul-class ops emit 2-byte `DType::Bf16` / `DType::F16`
/// tensors carrying `COMPUTE_BF16` / `COMPUTE_F16`. Every op must explicitly
/// declare how [`Autocast`] handles those tagged half-precision operands.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutocastDtypeBoundary {
    /// Inner backend requires `DType::F32` on float tensor operands (or widens
    /// `F32` cache writes): [`Autocast`] must widen tagged 2-byte half operands
    /// via `ensure_f32` while leaving untagged caller-owned half tensors
    /// untouched.
    F32Boundary,
    /// Pointwise op that executes natively on matching half-precision operands
    /// (via `align_pointwise_*` or direct pass-through + `promote`).
    NativeHalfPointwise,
    /// Matmul, convolution, attention, gated-projection, or fused linear-CE op
    /// that lowers operands via `prep` / `prep_keyed` and emits via `emit` /
    /// `emit_keyed`.
    MatmulClass,
    /// Host/device transfer, view/slice/concat/fill, or table lookup that
    /// preserves storage dtype (with mixed-dtype widening in `concat`).
    StorageOrView,
    /// Explicit dtype cast, dequantization, region control, IR execution, or
    /// synchronization.
    ControlOrCast,
    /// In-place F32 master-gradient inspection/scaling or batch optimizer step
    /// operating on caller-owned F32 slices or entry structs.
    MasterGradOrBatchOptimizer,
}

/// Exhaustive native-half dtype-boundary policy for every `op` method in
/// [`crate::BACKEND_OP_METHODS`], in trait order.
///
/// Enforced by unit tests in `ojas-core/src/autocast.rs` (completeness against
/// `BACKEND_OP_METHODS` and runtime native `Bf16`/`F16` audit of every
/// [`AutocastDtypeBoundary::F32Boundary`] op) and statically checked by
/// `xtask/src/capabilities.rs`.
#[doc(hidden)]
pub const AUTOCAST_DTYPE_BOUNDARY_POLICY: &[(&str, AutocastDtypeBoundary)] = &[
    ("upload", AutocastDtypeBoundary::StorageOrView),
    ("download", AutocastDtypeBoundary::StorageOrView),
    ("lend_host", AutocastDtypeBoundary::StorageOrView),
    (
        "scan_f32_grads",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    ("upload_from", AutocastDtypeBoundary::StorageOrView),
    ("execute_ir", AutocastDtypeBoundary::ControlOrCast),
    ("permute", AutocastDtypeBoundary::StorageOrView),
    ("embedding_forward", AutocastDtypeBoundary::StorageOrView),
    ("embedding_backward", AutocastDtypeBoundary::F32Boundary),
    ("linear_forward", AutocastDtypeBoundary::MatmulClass),
    ("linear_backward", AutocastDtypeBoundary::MatmulClass),
    ("linear_backward_input", AutocastDtypeBoundary::MatmulClass),
    ("linear_backward_weight", AutocastDtypeBoundary::MatmulClass),
    ("rms_norm_forward", AutocastDtypeBoundary::F32Boundary),
    ("rms_norm_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "rope_half_split_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "rope_half_split_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    ("rms_qk_norm_forward", AutocastDtypeBoundary::F32Boundary),
    ("rms_qk_norm_backward", AutocastDtypeBoundary::F32Boundary),
    ("rms_qkv_norm_forward", AutocastDtypeBoundary::F32Boundary),
    ("causal_sdpa_forward", AutocastDtypeBoundary::MatmulClass),
    ("causal_sdpa_backward", AutocastDtypeBoundary::MatmulClass),
    (
        "causal_sdpa_backward_recompute",
        AutocastDtypeBoundary::MatmulClass,
    ),
    ("attention_forward", AutocastDtypeBoundary::MatmulClass),
    (
        "attention_forward_saving",
        AutocastDtypeBoundary::MatmulClass,
    ),
    ("attention_backward", AutocastDtypeBoundary::MatmulClass),
    (
        "per_head_sigmoid_gate_forward",
        AutocastDtypeBoundary::MatmulClass,
    ),
    (
        "per_head_sigmoid_gate_backward",
        AutocastDtypeBoundary::MatmulClass,
    ),
    (
        "per_head_sigmoid_gate_forward_saving",
        AutocastDtypeBoundary::MatmulClass,
    ),
    (
        "per_head_sigmoid_gate_backward_saved",
        AutocastDtypeBoundary::MatmulClass,
    ),
    (
        "value_residual_blend_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "value_residual_blend_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    ("chunked_gdn_forward", AutocastDtypeBoundary::F32Boundary),
    ("chunked_gdn_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "causal_conv1d_silu_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "causal_conv1d_silu_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "causal_conv1d_silu_packed_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "causal_conv1d_silu_packed_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    ("gated_rms_norm_forward", AutocastDtypeBoundary::F32Boundary),
    (
        "gated_rms_norm_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    ("rope_partial_forward", AutocastDtypeBoundary::F32Boundary),
    ("rope_partial_backward", AutocastDtypeBoundary::F32Boundary),
    ("sigmoid_forward", AutocastDtypeBoundary::F32Boundary),
    ("sigmoid_backward", AutocastDtypeBoundary::F32Boundary),
    ("gdn_log_decay_forward", AutocastDtypeBoundary::F32Boundary),
    ("gdn_log_decay_backward", AutocastDtypeBoundary::F32Boundary),
    ("conv2d_forward", AutocastDtypeBoundary::MatmulClass),
    (
        "conv_transpose2d_forward",
        AutocastDtypeBoundary::MatmulClass,
    ),
    ("max_pool2d_forward", AutocastDtypeBoundary::F32Boundary),
    ("conv2d_backward", AutocastDtypeBoundary::MatmulClass),
    (
        "conv_transpose2d_backward",
        AutocastDtypeBoundary::MatmulClass,
    ),
    ("max_pool2d_backward", AutocastDtypeBoundary::F32Boundary),
    ("avg_pool2d_forward", AutocastDtypeBoundary::F32Boundary),
    ("avg_pool2d_backward", AutocastDtypeBoundary::F32Boundary),
    ("batch_norm_forward", AutocastDtypeBoundary::F32Boundary),
    ("batch_norm_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "interpolate_bilinear_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "interpolate_bilinear_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "rope_interleaved_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "rope_interleaved_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    ("silu_forward", AutocastDtypeBoundary::NativeHalfPointwise),
    ("silu_backward", AutocastDtypeBoundary::NativeHalfPointwise),
    ("mul_forward", AutocastDtypeBoundary::NativeHalfPointwise),
    ("mul_backward", AutocastDtypeBoundary::NativeHalfPointwise),
    ("swiglu_forward", AutocastDtypeBoundary::NativeHalfPointwise),
    (
        "swiglu_backward",
        AutocastDtypeBoundary::NativeHalfPointwise,
    ),
    (
        "residual_add_forward",
        AutocastDtypeBoundary::NativeHalfPointwise,
    ),
    (
        "residual_add_backward",
        AutocastDtypeBoundary::NativeHalfPointwise,
    ),
    ("layer_norm_forward", AutocastDtypeBoundary::F32Boundary),
    ("layer_norm_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "channel_layer_norm_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "channel_layer_norm_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    ("group_norm_forward", AutocastDtypeBoundary::F32Boundary),
    ("group_norm_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "gelu_erf_forward",
        AutocastDtypeBoundary::NativeHalfPointwise,
    ),
    (
        "gelu_erf_backward",
        AutocastDtypeBoundary::NativeHalfPointwise,
    ),
    (
        "gelu_tanh_forward",
        AutocastDtypeBoundary::NativeHalfPointwise,
    ),
    (
        "gelu_tanh_backward",
        AutocastDtypeBoundary::NativeHalfPointwise,
    ),
    ("relu_forward", AutocastDtypeBoundary::NativeHalfPointwise),
    ("relu_backward", AutocastDtypeBoundary::NativeHalfPointwise),
    ("tanh_forward", AutocastDtypeBoundary::F32Boundary),
    ("tanh_backward", AutocastDtypeBoundary::F32Boundary),
    ("reduce_sum", AutocastDtypeBoundary::F32Boundary),
    ("reduce_sum_backward", AutocastDtypeBoundary::F32Boundary),
    ("reduce_mean", AutocastDtypeBoundary::F32Boundary),
    ("reduce_mean_backward", AutocastDtypeBoundary::F32Boundary),
    ("concat", AutocastDtypeBoundary::StorageOrView),
    ("slice", AutocastDtypeBoundary::StorageOrView),
    ("slice_backward", AutocastDtypeBoundary::StorageOrView),
    ("fill", AutocastDtypeBoundary::StorageOrView),
    ("linear_bias_forward", AutocastDtypeBoundary::MatmulClass),
    ("linear_bias_backward", AutocastDtypeBoundary::MatmulClass),
    ("broadcast_add_forward", AutocastDtypeBoundary::F32Boundary),
    ("broadcast_add_backward", AutocastDtypeBoundary::F32Boundary),
    ("broadcast_mul_forward", AutocastDtypeBoundary::F32Boundary),
    ("broadcast_mul_backward", AutocastDtypeBoundary::F32Boundary),
    ("scale_forward", AutocastDtypeBoundary::F32Boundary),
    ("softmax_forward", AutocastDtypeBoundary::F32Boundary),
    ("softmax_backward", AutocastDtypeBoundary::F32Boundary),
    ("seq_mean_forward", AutocastDtypeBoundary::F32Boundary),
    ("seq_mean_backward", AutocastDtypeBoundary::F32Boundary),
    ("l2_normalize_forward", AutocastDtypeBoundary::F32Boundary),
    ("l2_normalize_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "cross_entropy_mean_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "cross_entropy_mean_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "clip_grad_norm",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    ("adamw_step", AutocastDtypeBoundary::F32Boundary),
    (
        "adamw_step_batch",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    (
        "adam_step_batch",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    (
        "rmsprop_step_batch",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    ("adagrad_step", AutocastDtypeBoundary::F32Boundary),
    (
        "adagrad_step_batch",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    (
        "grad_scaler_unscale_check",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    (
        "check_grads_finite",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    ("muon_ns5_step", AutocastDtypeBoundary::F32Boundary),
    ("sgd_step", AutocastDtypeBoundary::F32Boundary),
    ("adam_step", AutocastDtypeBoundary::F32Boundary),
    ("rmsprop_step", AutocastDtypeBoundary::F32Boundary),
    ("sync", AutocastDtypeBoundary::ControlOrCast),
    ("accumulate_grad", AutocastDtypeBoundary::F32Boundary),
    ("linear_accumulate", AutocastDtypeBoundary::MatmulClass),
    (
        "scale_grad",
        AutocastDtypeBoundary::MasterGradOrBatchOptimizer,
    ),
    ("adamw_step_scaled", AutocastDtypeBoundary::F32Boundary),
    ("sub_forward", AutocastDtypeBoundary::F32Boundary),
    ("sub_backward", AutocastDtypeBoundary::F32Boundary),
    ("div_forward", AutocastDtypeBoundary::F32Boundary),
    ("div_backward", AutocastDtypeBoundary::F32Boundary),
    ("pow_forward", AutocastDtypeBoundary::F32Boundary),
    ("pow_backward", AutocastDtypeBoundary::F32Boundary),
    ("sqrt_forward", AutocastDtypeBoundary::F32Boundary),
    ("sqrt_backward", AutocastDtypeBoundary::F32Boundary),
    ("exp_forward", AutocastDtypeBoundary::F32Boundary),
    ("exp_backward", AutocastDtypeBoundary::F32Boundary),
    ("log_forward", AutocastDtypeBoundary::F32Boundary),
    ("log_backward", AutocastDtypeBoundary::F32Boundary),
    ("dropout_forward", AutocastDtypeBoundary::F32Boundary),
    ("dropout_backward", AutocastDtypeBoundary::F32Boundary),
    ("mse_loss_forward", AutocastDtypeBoundary::F32Boundary),
    ("mse_loss_backward", AutocastDtypeBoundary::F32Boundary),
    ("l1_loss_forward", AutocastDtypeBoundary::F32Boundary),
    ("l1_loss_backward", AutocastDtypeBoundary::F32Boundary),
    ("huber_loss_forward", AutocastDtypeBoundary::F32Boundary),
    ("huber_loss_backward", AutocastDtypeBoundary::F32Boundary),
    ("broadcast_sub_forward", AutocastDtypeBoundary::F32Boundary),
    ("broadcast_sub_backward", AutocastDtypeBoundary::F32Boundary),
    ("broadcast_div_forward", AutocastDtypeBoundary::F32Boundary),
    ("broadcast_div_backward", AutocastDtypeBoundary::F32Boundary),
    ("abs_forward", AutocastDtypeBoundary::F32Boundary),
    ("abs_backward", AutocastDtypeBoundary::F32Boundary),
    ("neg_forward", AutocastDtypeBoundary::F32Boundary),
    ("neg_backward", AutocastDtypeBoundary::F32Boundary),
    ("clamp_forward", AutocastDtypeBoundary::F32Boundary),
    ("clamp_backward", AutocastDtypeBoundary::F32Boundary),
    ("reduce_max", AutocastDtypeBoundary::F32Boundary),
    ("reduce_max_backward", AutocastDtypeBoundary::F32Boundary),
    ("reduce_min", AutocastDtypeBoundary::F32Boundary),
    ("reduce_min_backward", AutocastDtypeBoundary::F32Boundary),
    ("log_softmax_forward", AutocastDtypeBoundary::F32Boundary),
    ("log_softmax_backward", AutocastDtypeBoundary::F32Boundary),
    ("softplus_forward", AutocastDtypeBoundary::F32Boundary),
    ("softplus_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "sequence_log_probs_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "sequence_log_probs_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    ("matmul_forward", AutocastDtypeBoundary::MatmulClass),
    ("matmul_backward", AutocastDtypeBoundary::MatmulClass),
    ("bce_loss_forward", AutocastDtypeBoundary::F32Boundary),
    ("bce_loss_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "bce_loss_with_opts_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "bce_loss_with_opts_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "bce_with_logits_with_opts_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "bce_with_logits_with_opts_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "bce_with_logits_forward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    (
        "bce_with_logits_backward",
        AutocastDtypeBoundary::F32Boundary,
    ),
    ("log_sigmoid_forward", AutocastDtypeBoundary::F32Boundary),
    ("log_sigmoid_backward", AutocastDtypeBoundary::F32Boundary),
    ("kl_div_forward", AutocastDtypeBoundary::F32Boundary),
    ("kl_div_backward", AutocastDtypeBoundary::F32Boundary),
    ("nll_loss_forward", AutocastDtypeBoundary::F32Boundary),
    ("nll_loss_backward", AutocastDtypeBoundary::F32Boundary),
    (
        "linear_cross_entropy_mean",
        AutocastDtypeBoundary::MatmulClass,
    ),
    (
        "cached_attention_forward",
        AutocastDtypeBoundary::MatmulClass,
    ),
    ("kv_cache_write", AutocastDtypeBoundary::F32Boundary),
    ("paged_kv_write", AutocastDtypeBoundary::F32Boundary),
    (
        "paged_kv_attention_forward",
        AutocastDtypeBoundary::MatmulClass,
    ),
    ("dequant_affine_bf16", AutocastDtypeBoundary::ControlOrCast),
    ("dequant_fp8_bf16", AutocastDtypeBoundary::ControlOrCast),
    ("paged_kv_cache_write", AutocastDtypeBoundary::F32Boundary),
    ("paged_kv_copy_blocks", AutocastDtypeBoundary::StorageOrView),
    (
        "cached_attention_masked_forward",
        AutocastDtypeBoundary::MatmulClass,
    ),
    (
        "cached_attention_forward_with_bias",
        AutocastDtypeBoundary::MatmulClass,
    ),
    (
        "paged_attention_forward",
        AutocastDtypeBoundary::MatmulClass,
    ),
    ("linear_q_forward", AutocastDtypeBoundary::MatmulClass),
    (
        "linear_q_backward_input",
        AutocastDtypeBoundary::MatmulClass,
    ),
    ("linear_quant_forward", AutocastDtypeBoundary::MatmulClass),
    ("argmax_rows", AutocastDtypeBoundary::F32Boundary),
    ("topk_rows", AutocastDtypeBoundary::F32Boundary),
    ("cast_bf16", AutocastDtypeBoundary::ControlOrCast),
    ("cast_f16", AutocastDtypeBoundary::ControlOrCast),
    ("to_bf16", AutocastDtypeBoundary::ControlOrCast),
    ("to_f16", AutocastDtypeBoundary::ControlOrCast),
    ("to_f32", AutocastDtypeBoundary::ControlOrCast),
    ("cast_fp8_e4m3", AutocastDtypeBoundary::ControlOrCast),
    ("cast_fp8_e5m2", AutocastDtypeBoundary::ControlOrCast),
    ("to_fp8_e4m3", AutocastDtypeBoundary::ControlOrCast),
    ("to_fp8_e5m2", AutocastDtypeBoundary::ControlOrCast),
    ("to_fp8_e4m3_scaled", AutocastDtypeBoundary::ControlOrCast),
    ("autocast_region", AutocastDtypeBoundary::ControlOrCast),
];

struct Frame {
    id: u64,
    mode: AutocastMode,
}

struct RegionState {
    poisoned: bool,
    next_id: u64,
    threads: HashMap<ThreadId, Vec<Frame>>,
}

struct Shared {
    depth: AtomicU32,
    state: Mutex<RegionState>,
    fp8_scaling: Mutex<Fp8ScalingTable>,
}

/// Holds the region mutex. A panic while it is held sets the poison bit, so
/// the depth-0 fast path still fails closed.
struct Held<'a> {
    guard: MutexGuard<'a, RegionState>,
    depth: &'a AtomicU32,
    disarm: bool,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        if !self.disarm {
            self.depth.fetch_or(POISON_BIT, Ordering::Release);
            self.guard.poisoned = true;
        }
    }
}

fn lock(shared: &Shared) -> Result<Held<'_>, OjasError> {
    match shared.state.lock() {
        Ok(guard) => Ok(Held {
            guard,
            depth: &shared.depth,
            disarm: false,
        }),
        Err(poisoned) => {
            let mut guard = poisoned.into_inner();
            guard.poisoned = true;
            shared.depth.fetch_or(POISON_BIT, Ordering::Release);
            Err(OjasError::Poisoned)
        }
    }
}

fn with_state<T>(
    shared: &Shared,
    body: impl FnOnce(&mut RegionState) -> Result<T, OjasError>,
) -> Result<T, OjasError> {
    let mut held = lock(shared)?;
    // `MutexGuard` poisons if it was acquired before a panic and dropped
    // during that panic. Catch the panic, record ours, and unlock while this
    // thread is not unwinding, then resume. A drop that already is unwinding
    // acquired the lock in that state, which does not poison, so it runs the
    // body directly.
    if thread::panicking() {
        let result = body(&mut held.guard);
        held.disarm = true;
        return result;
    }
    match catch_unwind(AssertUnwindSafe(|| body(&mut held.guard))) {
        Ok(result) => {
            held.disarm = true;
            result
        }
        Err(payload) => {
            held.depth.fetch_or(POISON_BIT, Ordering::Release);
            held.guard.poisoned = true;
            held.disarm = true;
            drop(held);
            resume_unwind(payload);
        }
    }
}

fn alloc_frame_id(next: &mut u64) -> Result<u64, OjasError> {
    if *next == u64::MAX {
        return Err(OjasError::OutOfRange {
            op: "autocast_region",
            detail: "frame id would wrap".into(),
        });
    }
    let id = *next;
    *next += 1;
    Ok(id)
}

fn pop(shared: &Shared, thread: ThreadId, id: u64) {
    if shared.depth.load(Ordering::Acquire) & POISON_BIT != 0 {
        return;
    }
    let _ = with_state(shared, |state| {
        if state.poisoned {
            shared.depth.fetch_or(POISON_BIT, Ordering::Release);
            return Ok(());
        }
        let Some(stack) = state.threads.get_mut(&thread) else {
            state.poisoned = true;
            shared.depth.fetch_or(POISON_BIT, Ordering::Release);
            return Ok(());
        };
        if let Some(pos) = stack.iter().rposition(|frame| frame.id == id) {
            stack.remove(pos);
            if stack.is_empty() {
                state.threads.remove(&thread);
            }
            shared.depth.fetch_sub(1, Ordering::Release);
        } else {
            state.poisoned = true;
            shared.depth.fetch_or(POISON_BIT, Ordering::Release);
        }
        Ok(())
    });
}

/// Ends one autocast region when dropped. Not `Send`: the frame belongs to
/// the thread that entered it. Dropping guards out of order removes only the
/// dropped guard's frame without poisoning the wrapper.
#[must_use = "the guard ends the autocast region when dropped; bind it"]
pub struct AutocastGuard {
    pop: Option<Box<dyn FnOnce()>>,
}

impl AutocastGuard {
    pub(crate) fn noop() -> Self {
        Self { pop: None }
    }
}

impl std::fmt::Debug for AutocastGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AutocastGuard")
            .field("active", &self.pop.is_some())
            .finish()
    }
}

impl Drop for AutocastGuard {
    fn drop(&mut self) {
        if let Some(pop) = self.pop.take() {
            pop();
        }
    }
}

/// Policy wrapper. Delegates every op to `inner`. Implements `Clone` when
/// `B: Clone`; clones share the per-thread region stack.
pub struct Autocast<B: Backend> {
    inner: B,
    shared: Arc<Shared>,
}

impl<B: Backend + Clone> Clone for Autocast<B> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            shared: Arc::clone(&self.shared),
        }
    }
}

impl<B: Backend> Autocast<B> {
    /// Creates a new instance.
    pub fn new(inner: B) -> Self {
        Self {
            inner,
            shared: Arc::new(Shared {
                depth: AtomicU32::new(0),
                state: Mutex::new(RegionState {
                    poisoned: false,
                    next_id: 0,
                    threads: HashMap::new(),
                }),
                fp8_scaling: Mutex::new(Fp8ScalingTable::new(Fp8DelayedScalingConfig::default())),
            }),
        }
    }

    /// Construct an [`Autocast`] wrapper with a custom [`Fp8DelayedScalingConfig`].
    pub fn with_fp8_scaling(inner: B, config: Fp8DelayedScalingConfig) -> Result<Self, OjasError> {
        config.validate()?;
        Ok(Self {
            inner,
            shared: Arc::new(Shared {
                depth: AtomicU32::new(0),
                state: Mutex::new(RegionState {
                    poisoned: false,
                    next_id: 0,
                    threads: HashMap::new(),
                }),
                fp8_scaling: Mutex::new(Fp8ScalingTable::new(config)),
            }),
        })
    }

    /// Record an observed `amax` for named tensor `key` in the current step's
    /// FP8 delayed-scaling history.
    pub fn record_fp8_amax(&self, key: &str, amax: f32) -> Result<(), OjasError> {
        let mut table = self
            .shared
            .fp8_scaling
            .lock()
            .map_err(|_| OjasError::Poisoned)?;
        let history_len = table.config.history_len;
        if !table.entries.contains_key(key) {
            if table.entries.len() >= MAX_FP8_TRACKED_TENSORS {
                return Err(OjasError::capacity_exceeded(
                    1,
                    MAX_FP8_TRACKED_TENSORS as u64,
                    table.entries.len() as u64,
                ));
            }
            let entry = Fp8TensorScale::new(history_len)?;
            table.entries.insert(key.to_string(), entry);
        }
        table
            .entries
            .get_mut(key)
            .expect("inserted above")
            .record_amax(amax)
    }

    /// Advance all tracked FP8 delayed-scaling histories by one step, updating
    /// each tensor's scale factor from its bounded `amax` window.
    pub fn step_fp8_scaling(&self) -> Result<(), OjasError> {
        let mut table = self
            .shared
            .fp8_scaling
            .lock()
            .map_err(|_| OjasError::Poisoned)?;
        let cfg = table.config;
        for entry in table.entries.values_mut() {
            entry.step(cfg);
        }
        Ok(())
    }

    /// Current delayed FP8 scale factor for `key` (`1.0` if not yet recorded).
    pub fn fp8_scale_for(&self, key: &str) -> Result<f32, OjasError> {
        let table = self
            .shared
            .fp8_scaling
            .lock()
            .map_err(|_| OjasError::Poisoned)?;
        Ok(table.entries.get(key).map(|e| e.scale).unwrap_or(1.0))
    }

    /// Innermost region on this thread is active ([`AutocastMode::Bf16`],
    /// [`AutocastMode::F16`], or [`AutocastMode::Fp8`]).
    ///
    /// Poison fails closed even when the depth word's low bits are zero.
    pub fn autocast_enabled(&self) -> Result<bool, OjasError> {
        Ok(self.active_mode()? != AutocastMode::Off)
    }

    fn active_mode(&self) -> Result<AutocastMode, OjasError> {
        let depth = self.shared.depth.load(Ordering::Acquire);
        if depth & POISON_BIT != 0 {
            return Err(OjasError::Poisoned);
        }
        if depth & !POISON_BIT == 0 {
            return Ok(AutocastMode::Off);
        }
        let thread = thread::current().id();
        with_state(&self.shared, |state| {
            if state.poisoned {
                return Err(OjasError::Poisoned);
            }
            Ok(state
                .threads
                .get(&thread)
                .and_then(|stack| stack.last())
                .map_or(AutocastMode::Off, |frame| frame.mode))
        })
    }

    fn region(&self) -> Result<bool, OjasError> {
        Ok(self.active_mode()? != AutocastMode::Off)
    }

    #[inline]
    fn half_tag(tensor: &Tensor) -> Option<HalfPrecision> {
        HalfPrecision::from_tag(tensor.compute_tag())
    }

    /// Returns `Some(p)` only when `tensors` is non-empty and every tensor
    /// carries the same half-precision compute tag `p`.
    #[inline]
    fn common_half_tag(tensors: &[&Tensor]) -> Option<HalfPrecision> {
        let (&first, rest) = tensors.split_first()?;
        let p = Self::half_tag(first)?;
        rest.iter()
            .all(|t| Self::half_tag(t) == Some(p))
            .then_some(p)
    }

    /// Widen an autocast-emitted 2-byte half operand (`DType::Bf16` tagged
    /// `COMPUTE_BF16`, or `DType::F16` tagged `COMPUTE_F16`) to `DType::F32`
    /// (preserving its compute tag) via `self.inner.to_f32`; leave
    /// `DType::F32`, caller-owned untagged half tensors, and any other dtype
    /// untouched as a zero-copy reference so the inner validator keeps its own
    /// dtype contract and op name.
    fn ensure_f32<'a>(&self, tensor: &'a Tensor) -> Result<Operand<'a>, OjasError> {
        if let Some(p) = Self::half_tag(tensor) {
            if tensor.dtype() == p.dtype() {
                let widened = self.inner.to_f32(tensor)?;
                widened.set_compute_tag(p.compute_tag());
                return Ok(Operand::Rounded(widened));
            }
        }
        Ok(Operand::Same(tensor))
    }

    /// For a 2-operand native-half op: if both operands have the same dtype
    /// (`F32`, `Bf16`, or `F16`), pass both through with zero `to_f32` calls.
    /// If mixed, widen any autocast-emitted half operand to `F32`.
    fn align_pointwise_2<'a>(
        &self,
        a: &'a Tensor,
        b: &'a Tensor,
    ) -> Result<(Operand<'a>, Operand<'a>), OjasError> {
        if a.dtype() == b.dtype() {
            Ok((Operand::Same(a), Operand::Same(b)))
        } else {
            Ok((self.ensure_f32(a)?, self.ensure_f32(b)?))
        }
    }

    /// For a 3-operand native-half op: pass through when all dtypes match,
    /// otherwise widen any autocast-emitted half operand to `F32`.
    fn align_pointwise_3<'a>(
        &self,
        a: &'a Tensor,
        b: &'a Tensor,
        c: &'a Tensor,
    ) -> Result<(Operand<'a>, Operand<'a>, Operand<'a>), OjasError> {
        if a.dtype() == b.dtype() && b.dtype() == c.dtype() {
            Ok((Operand::Same(a), Operand::Same(b), Operand::Same(c)))
        } else {
            Ok((
                self.ensure_f32(a)?,
                self.ensure_f32(b)?,
                self.ensure_f32(c)?,
            ))
        }
    }

    /// An operand of a matmul-class op that requires `F32` storage: an
    /// autocast-emitted `DType::Bf16`/`DType::F16`/`DType::Fp8E4M3` tensor is
    /// widened to `F32` (preserving its compute tag) via `to_f32`; an
    /// already-rounded `F32` tensor or an operand outside a region passes
    /// through as it is; otherwise a rounded 4-byte `F32` copy (`cast_bf16`,
    /// `cast_f16`, or delayed-scaled FP8 keyed by `key`).
    fn prep_keyed<'a>(&self, key: &str, tensor: &'a Tensor) -> Result<Operand<'a>, OjasError> {
        let mode = self.active_mode()?;
        if matches!(tensor.dtype(), DType::Bf16 | DType::F16 | DType::Fp8E4M3) {
            return self.ensure_f32(tensor);
        }
        match HalfPrecision::from_mode(mode) {
            None => Ok(Operand::Same(tensor)),
            Some(HalfPrecision::Fp8E4M3) => {
                if tensor.compute_tag() == COMPUTE_FP8_E4M3 {
                    return Ok(Operand::Same(tensor));
                }
                if self.native_compute(HalfPrecision::Fp8E4M3) {
                    let quantized = self.round_fp8_native_scaled(key, tensor)?;
                    let widened = self.inner.to_f32(&quantized)?;
                    widened.set_compute_tag(COMPUTE_FP8_E4M3);
                    return Ok(Operand::Rounded(widened));
                }
                Ok(Operand::Rounded(self.round_fp8_scaled(key, tensor)?))
            }
            Some(p) => {
                if tensor.dtype() == p.dtype() || tensor.compute_tag() == p.compute_tag() {
                    return Ok(Operand::Same(tensor));
                }
                Ok(Operand::Rounded(self.round_emulated(p, tensor)?))
            }
        }
    }

    /// An operand of a matmul-class op that accepts native low-precision storage
    /// (`DType::Bf16`, `DType::F16`, or 1-byte `DType::Fp8E4M3`): inside a
    /// region, rounds to the region's precision (routing [`AutocastMode::Fp8`]
    /// operands through device-resident scaled 1-byte FP8 quantization when
    /// `native_fp8_compute()` is enabled, or host-emulated delayed scaling
    /// otherwise); outside one, as it is.
    fn prep_bf16_keyed<'a>(&self, key: &str, tensor: &'a Tensor) -> Result<Operand<'a>, OjasError> {
        match HalfPrecision::from_mode(self.active_mode()?) {
            None => Ok(Operand::Same(tensor)),
            Some(HalfPrecision::Fp8E4M3) => {
                if self.native_compute(HalfPrecision::Fp8E4M3) {
                    if tensor.dtype() == DType::Fp8E4M3 {
                        return Ok(Operand::Same(tensor));
                    }
                    let f32_src = self.ensure_f32(tensor)?;
                    Ok(Operand::Rounded(
                        self.round_fp8_native_scaled(key, &f32_src)?,
                    ))
                } else {
                    self.prep_keyed(key, tensor)
                }
            }
            Some(p) => self.prep_rounded(p, tensor),
        }
    }

    fn native_compute(&self, p: HalfPrecision) -> bool {
        match p {
            HalfPrecision::Bf16 => self.inner.native_bf16_compute(),
            HalfPrecision::F16 => self.inner.native_f16_compute(),
            HalfPrecision::Fp8E4M3 => self.inner.native_fp8_compute(),
        }
    }

    /// A rounded half-precision operand whether or not a region is open (the
    /// half-tagged backward recompute runs outside one): when native compute
    /// for `p` is enabled, a 2-byte `p.dtype()` copy via `to_bf16`/`to_f16`;
    /// otherwise a rounded 4-byte `F32` copy via `cast_bf16`/`cast_f16`, so
    /// CPU and wgpu avoid double 2-byte plus 4-byte widening scratch.
    fn prep_rounded<'a>(
        &self,
        p: HalfPrecision,
        tensor: &'a Tensor,
    ) -> Result<Operand<'a>, OjasError> {
        self.pass()?;
        if tensor.dtype() == p.dtype() || tensor.compute_tag() == p.compute_tag() {
            return Ok(Operand::Same(tensor));
        }
        if self.native_compute(p) {
            return Ok(Operand::Rounded(self.round_native(p, tensor)?));
        }
        Ok(Operand::Rounded(self.round_emulated(p, tensor)?))
    }

    /// Like [`Self::prep_rounded`], routing [`HalfPrecision::Fp8E4M3`] through
    /// delayed per-tensor scaling keyed by `key`.
    fn prep_rounded_keyed<'a>(
        &self,
        p: HalfPrecision,
        key: &str,
        tensor: &'a Tensor,
    ) -> Result<Operand<'a>, OjasError> {
        if p == HalfPrecision::Fp8E4M3 {
            self.pass()?;
            if self.native_compute(HalfPrecision::Fp8E4M3) {
                if tensor.dtype() == DType::Fp8E4M3 {
                    return Ok(Operand::Same(tensor));
                }
                let f32_src = self.ensure_f32(tensor)?;
                return Ok(Operand::Rounded(
                    self.round_fp8_native_scaled(key, &f32_src)?,
                ));
            }
            if matches!(tensor.dtype(), DType::Bf16 | DType::F16) {
                return self.ensure_f32(tensor);
            }
            if tensor.dtype() == DType::Fp8E4M3 || tensor.compute_tag() == COMPUTE_FP8_E4M3 {
                return Ok(Operand::Same(tensor));
            }
            return Ok(Operand::Rounded(self.round_fp8_scaled(key, tensor)?));
        }
        self.prep_rounded(p, tensor)
    }

    /// Quantize `tensor` to 1-byte `DType::Fp8E4M3` via the inner backend's
    /// fused device-resident delayed scaling op (`to_fp8_e4m3_scaled`), tagging
    /// the output with `COMPUTE_FP8_E4M3`.
    fn round_fp8_native_scaled(&self, key: &str, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let quantized = self.inner.to_fp8_e4m3_scaled(key, tensor)?;
        quantized.set_compute_tag(COMPUTE_FP8_E4M3);
        Ok(quantized)
    }

    /// Measure `tensor`'s `amax` via `BackendCore::scan_f32_grads`, record it in
    /// `self.shared.fp8_scaling` under `key`, scale by the current delayed scale
    /// factor, round with `cast_fp8_e4m3`, and unscale back to `F32` when
    /// `scale != 1.0`.
    fn round_fp8_scaled(&self, key: &str, tensor: &Tensor) -> Result<Tensor, OjasError> {
        const OP: &str = "Autocast::round_fp8_scaled";
        if tensor.dtype() != DType::F32 {
            return self.round_emulated(HalfPrecision::Fp8E4M3, tensor);
        }
        let summaries = self.inner.scan_f32_grads(&[tensor], false)?;
        let summary = summaries.first().copied();
        if summary.is_some_and(|s| s.non_finite) {
            return self.round_emulated(HalfPrecision::Fp8E4M3, tensor);
        }
        let amax = summary.map_or(0.0, |s| s.max_abs);
        self.record_fp8_amax(key, amax)?;
        let scale = self.fp8_scale_for(key)?;
        let inv_scale = 1.0f32 / scale;
        if !scale.is_finite() || scale <= 0.0 || !inv_scale.is_finite() {
            return Err(OjasError::NonFinite { op: OP });
        }
        let rounded = if scale == 1.0 {
            self.inner.cast_fp8_e4m3(tensor)?
        } else {
            let scaled = self.inner.scale_forward(tensor, scale)?;
            let quantized = self.inner.cast_fp8_e4m3(&scaled)?;
            self.inner.scale_forward(&quantized, inv_scale)?
        };
        rounded.set_compute_tag(COMPUTE_FP8_E4M3);
        Ok(rounded)
    }

    fn round_emulated(&self, p: HalfPrecision, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let rounded = match p {
            HalfPrecision::Bf16 => self.inner.cast_bf16(tensor)?,
            HalfPrecision::F16 => self.inner.cast_f16(tensor)?,
            HalfPrecision::Fp8E4M3 => self.inner.cast_fp8_e4m3(tensor)?,
        };
        rounded.set_compute_tag(p.compute_tag());
        Ok(rounded)
    }

    fn round_native(&self, p: HalfPrecision, tensor: &Tensor) -> Result<Tensor, OjasError> {
        let rounded = match p {
            HalfPrecision::Bf16 => self.inner.to_bf16(tensor)?,
            HalfPrecision::F16 => self.inner.to_f16(tensor)?,
            HalfPrecision::Fp8E4M3 => self.inner.to_fp8_e4m3(tensor)?,
        };
        rounded.set_compute_tag(p.compute_tag());
        Ok(rounded)
    }

    fn emit_precision(&self, p: HalfPrecision, tensor: Tensor) -> Result<Tensor, OjasError> {
        if p == HalfPrecision::Fp8E4M3 {
            return Ok(self.keep_f32(tensor));
        }
        if tensor.dtype() == p.dtype() {
            tensor.set_compute_tag(p.compute_tag());
            return Ok(tensor);
        }
        if tensor.compute_tag() == p.compute_tag() {
            return Ok(tensor);
        }
        self.round_emulated(p, &tensor)
    }

    /// Emit a matmul-class output in the active region's precision, routing
    /// [`AutocastMode::Fp8`] outputs through delayed per-tensor scaling keyed
    /// by `key` (1-byte `DType::Fp8E4M3` with device-resident scale when
    /// `native_fp8_compute()` is enabled, or host-emulated `F32` otherwise).
    fn emit_keyed(&self, key: &str, tensor: Tensor) -> Result<Tensor, OjasError> {
        match HalfPrecision::from_mode(self.active_mode()?) {
            None => Ok(tensor),
            Some(HalfPrecision::Fp8E4M3) => {
                if tensor.dtype() == DType::Fp8E4M3 {
                    tensor.set_compute_tag(COMPUTE_FP8_E4M3);
                    return Ok(tensor);
                }
                if self.native_compute(HalfPrecision::Fp8E4M3) {
                    return self.round_fp8_native_scaled(key, &tensor);
                }
                if tensor.compute_tag() == COMPUTE_FP8_E4M3 {
                    return Ok(tensor);
                }
                self.round_fp8_scaled(key, &tensor)
            }
            Some(p) => self.emit_precision(p, tensor),
        }
    }

    /// Emit a matmul-class output for an op with native low-precision storage
    /// support, routing [`AutocastMode::Fp8`] outputs through delayed
    /// per-tensor scaling keyed by `key`.
    fn emit_bf16_keyed(&self, key: &str, tensor: Tensor) -> Result<Tensor, OjasError> {
        match HalfPrecision::from_mode(self.active_mode()?) {
            None => Ok(tensor),
            Some(HalfPrecision::Fp8E4M3) => self.emit_keyed(key, tensor),
            Some(p) => self.emit_rounded(p, tensor),
        }
    }

    /// [`Self::prep_rounded`] for an output.
    fn emit_rounded(&self, p: HalfPrecision, tensor: Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        if tensor.dtype() == p.dtype() {
            tensor.set_compute_tag(p.compute_tag());
            return Ok(tensor);
        }
        if tensor.compute_tag() == p.compute_tag() {
            return Ok(tensor);
        }
        if self.native_compute(p) {
            return self.round_native(p, &tensor);
        }
        self.round_emulated(p, &tensor)
    }

    /// Like [`Self::emit_rounded`], routing [`HalfPrecision::Fp8E4M3`] outputs
    /// through delayed per-tensor scaling keyed by `key`.
    fn emit_rounded_keyed(
        &self,
        p: HalfPrecision,
        key: &str,
        tensor: Tensor,
    ) -> Result<Tensor, OjasError> {
        if p == HalfPrecision::Fp8E4M3 {
            self.pass()?;
            if tensor.dtype() == DType::Fp8E4M3 {
                tensor.set_compute_tag(COMPUTE_FP8_E4M3);
                return Ok(tensor);
            }
            if self.native_compute(HalfPrecision::Fp8E4M3) {
                return self.round_fp8_native_scaled(key, &tensor);
            }
            if tensor.compute_tag() == COMPUTE_FP8_E4M3 {
                return Ok(tensor);
            }
            return self.round_fp8_scaled(key, &tensor);
        }
        self.emit_rounded(p, tensor)
    }

    fn promote(
        &self,
        on: bool,
        tagged: Option<HalfPrecision>,
        tensor: Tensor,
    ) -> Result<Tensor, OjasError> {
        let Some(p) = tagged else {
            return Ok(tensor);
        };
        if p == HalfPrecision::Fp8E4M3 {
            return Ok(self.keep_f32(tensor));
        }
        if on {
            self.emit_precision(p, tensor)
        } else if tensor.dtype() == p.dtype() {
            tensor.set_compute_tag(p.compute_tag());
            Ok(tensor)
        } else {
            Ok(tensor)
        }
    }

    fn pass(&self) -> Result<(), OjasError> {
        self.region().map(|_| ())
    }

    fn keep_f32(&self, tensor: Tensor) -> Tensor {
        tensor.set_compute_tag(COMPUTE_F32);
        tensor
    }

    /// [`Self::keep_f32`] on each gradient of an input, weight and bias.
    fn keep_affine_f32(&self, grad: AffineGrad) -> AffineGrad {
        AffineGrad {
            input: self.keep_f32(grad.input),
            weight: self.keep_f32(grad.weight),
            bias: self.keep_f32(grad.bias),
        }
    }

    fn copy_tag(&self, src: &Tensor, dst: Tensor) -> Tensor {
        dst.set_compute_tag(src.compute_tag());
        dst
    }

    fn wrote(&self, tensor: &Tensor) {
        tensor.set_compute_tag(COMPUTE_F32);
    }
}

/// The reduced precision an autocast region rounds to and a compute tag
/// records: the two 2-byte halves, and FP8 E4M3, which is held as `F32`
/// storage rounded by `cast_fp8_e4m3` (tagged `COMPUTE_FP8_E4M3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HalfPrecision {
    Bf16,
    F16,
    Fp8E4M3,
}

impl HalfPrecision {
    #[inline]
    fn from_mode(mode: AutocastMode) -> Option<Self> {
        match mode {
            AutocastMode::Off => None,
            AutocastMode::Bf16 => Some(Self::Bf16),
            AutocastMode::F16 => Some(Self::F16),
            AutocastMode::Fp8 => Some(Self::Fp8E4M3),
        }
    }

    #[inline]
    fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            COMPUTE_BF16 => Some(Self::Bf16),
            COMPUTE_F16 => Some(Self::F16),
            COMPUTE_FP8_E4M3 => Some(Self::Fp8E4M3),
            _ => None,
        }
    }

    #[inline]
    fn from_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::Bf16 => Some(Self::Bf16),
            DType::F16 => Some(Self::F16),
            DType::Fp8E4M3 => Some(Self::Fp8E4M3),
            _ => None,
        }
    }

    #[inline]
    fn dtype(self) -> DType {
        match self {
            Self::Bf16 => DType::Bf16,
            Self::F16 => DType::F16,
            Self::Fp8E4M3 => DType::Fp8E4M3,
        }
    }

    #[inline]
    fn compute_tag(self) -> u8 {
        match self {
            Self::Bf16 => COMPUTE_BF16,
            Self::F16 => COMPUTE_F16,
            Self::Fp8E4M3 => COMPUTE_FP8_E4M3,
        }
    }
}

enum Operand<'a> {
    Same(&'a Tensor),
    Rounded(Tensor),
}

impl Deref for Operand<'_> {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        match self {
            Operand::Same(tensor) => tensor,
            Operand::Rounded(tensor) => tensor,
        }
    }
}

impl<B: Backend> BackendCore for Autocast<B> {
    fn id(&self) -> BackendId {
        self.inner.id()
    }

    fn budget(&self) -> &Budget {
        self.inner.budget()
    }

    fn numerics(&self) -> crate::backend::Numerics {
        self.inner.numerics()
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        self.inner.capabilities()
    }

    fn cast_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        if tensor.dtype() == DType::F32 && tensor.compute_tag() == COMPUTE_BF16 {
            return Ok(tensor.clone());
        }
        self.round_emulated(HalfPrecision::Bf16, tensor)
    }

    fn cast_f16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        if tensor.dtype() == DType::F32 && tensor.compute_tag() == COMPUTE_F16 {
            return Ok(tensor.clone());
        }
        self.round_emulated(HalfPrecision::F16, tensor)
    }

    fn bf16_operands(&self) -> bool {
        self.inner.bf16_operands()
    }

    fn native_bf16_compute(&self) -> bool {
        self.inner.native_bf16_compute()
    }

    fn native_f16_compute(&self) -> bool {
        self.inner.native_f16_compute()
    }

    fn native_fp8_compute(&self) -> bool {
        self.inner.native_fp8_compute()
    }

    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.to_bf16(tensor)
    }

    fn to_f16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.to_f16(tensor)
    }

    /// The widened values are half-exact, so the result is tagged rounded and
    /// a later cast clones it.
    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let out = self.inner.to_f32(tensor)?;
        if let Some(p) = HalfPrecision::from_dtype(tensor.dtype()) {
            out.set_compute_tag(p.compute_tag());
        }
        Ok(out)
    }

    fn cast_fp8_e4m3(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        if tensor.dtype() == DType::F32 && tensor.compute_tag() == COMPUTE_FP8_E4M3 {
            return Ok(tensor.clone());
        }
        self.round_emulated(HalfPrecision::Fp8E4M3, tensor)
    }

    fn cast_fp8_e5m2(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.cast_fp8_e5m2(tensor)
    }

    fn to_fp8_e4m3(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.to_fp8_e4m3(tensor)
    }

    fn to_fp8_e5m2(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.to_fp8_e5m2(tensor)
    }

    fn to_fp8_e4m3_scaled(&self, key: &str, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.to_fp8_e4m3_scaled(key, tensor)
    }

    fn autocast_region(&self, mode: AutocastMode) -> Result<AutocastGuard, OjasError> {
        if self.shared.depth.load(Ordering::Acquire) & POISON_BIT != 0 {
            return Err(OjasError::Poisoned);
        }
        if mode == AutocastMode::Fp8 {
            // Native FP8 quantizes through `to_fp8_e4m3_scaled`; emulated FP8
            // rounds through `cast_fp8_e4m3`. The capability, not the backend
            // id, decides: a backend that advertises the cast may emulate.
            let supported = self.inner.native_fp8_compute()
                || self.inner.capabilities().supports("cast_fp8_e4m3");
            if !supported {
                return Err(OjasError::Unsupported {
                    op: "autocast_region",
                    detail: format!(
                        "{:?} backend does not support AutocastMode::Fp8 \
                         (missing native_fp8_compute / cast_fp8_e4m3 capability)",
                        self.inner.id()
                    ),
                });
            }
        }
        let thread = thread::current().id();
        let id = with_state(&self.shared, |state| {
            if state.poisoned {
                return Err(OjasError::Poisoned);
            }
            let new_thread = !state.threads.contains_key(&thread);
            if new_thread && state.threads.len() >= MAX_THREADS {
                return Err(OjasError::OutOfRange {
                    op: "autocast_region",
                    detail: format!("at most {MAX_THREADS} threads may hold an autocast region"),
                });
            }
            let depth_now = state.threads.get(&thread).map(Vec::len).unwrap_or(0);
            if depth_now >= MAX_DEPTH {
                return Err(OjasError::OutOfRange {
                    op: "autocast_region",
                    detail: format!("autocast region depth exceeds {MAX_DEPTH}"),
                });
            }
            // Insert only after the id is allocated, so a refusal cannot
            // leave an empty thread entry or advance `next_id`.
            let id = alloc_frame_id(&mut state.next_id)?;
            state
                .threads
                .entry(thread)
                .or_default()
                .push(Frame { id, mode });
            self.shared.depth.fetch_add(1, Ordering::Release);
            Ok(id)
        })?;
        let shared = Arc::clone(&self.shared);
        Ok(AutocastGuard {
            pop: Some(Box::new(move || pop(&shared, thread, id))),
        })
    }

    fn autocast_mode(&self) -> Result<AutocastMode, OjasError> {
        self.active_mode()
    }

    fn step_fp8_scaling(&self) -> Result<(), OjasError> {
        self.pass()?;
        Autocast::step_fp8_scaling(self)?;
        self.inner.step_fp8_scaling()
    }

    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let out = self.inner.upload(tensor)?;
        Ok(self.copy_tag(tensor, out))
    }

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let out = self.inner.download(tensor)?;
        Ok(self.copy_tag(tensor, out))
    }

    /// Passed through after the region check, so a poisoned wrapper does not
    /// lend. A lend creates no tensor and its windows are read-only, so no
    /// compute tag is copied or cleared.
    fn lend_host(
        &self,
        tensors: &[&Tensor],
        fold: Box<dyn crate::HostFold>,
    ) -> Result<crate::Lent, OjasError> {
        self.pass()?;
        self.inner.lend_host(tensors, fold)
    }

    /// Passed through after the region check, so a poisoned wrapper does not
    /// scan gradients. Gradients are `F32` and read-only, so no compute tag is
    /// copied or cleared.
    fn scan_f32_grads(
        &self,
        tensors: &[&Tensor],
        norm: bool,
    ) -> Result<Vec<crate::GradScanSummary>, OjasError> {
        self.pass()?;
        self.inner.scan_f32_grads(tensors, norm)
    }

    /// Passed through after the region check, so a poisoned wrapper does not
    /// upload. The source writes the dtype the caller asked for, as an
    /// `upload` keeps its tensor's dtype, so nothing is rounded and the new
    /// tensor carries no compute tag.
    fn upload_from(
        &self,
        shape: &[usize],
        dtype: crate::DType,
        source: Box<dyn crate::HostSource>,
    ) -> Result<crate::Sourced, OjasError> {
        self.pass()?;
        self.inner.upload_from(shape, dtype, source)
    }

    fn optimizer_scratch_bytes(
        &self,
        kind: crate::backend::OptimizerKind,
        rows: usize,
        cols: usize,
    ) -> Result<Option<u64>, OjasError> {
        self.pass()?;
        self.inner.optimizer_scratch_bytes(kind, rows, cols)
    }

    fn sync(&self) -> Result<(), OjasError> {
        self.pass()?;
        self.inner.sync()
    }

    fn execute_ir(
        &self,
        op: &'static str,
        graph: &crate::IrGraph,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, OjasError> {
        self.pass()?;
        self.inner.execute_ir(op, graph, inputs)
    }
}

impl<B: Backend> BackendFloat for Autocast<B> {
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        self.pass()?;
        let out = self.inner.permute(input, dims)?;
        Ok(self.copy_tag(input, out))
    }

    fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let out = self.inner.sigmoid_forward(&input)?;
        Ok(self.keep_f32(out))
    }

    fn sigmoid_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out = self.inner.sigmoid_backward(&input, &grad_output)?;
        Ok(self.keep_f32(out))
    }

    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let tagged = Self::half_tag(input);
        let out = self.inner.silu_forward(input)?;
        self.promote(on, tagged, out)
    }

    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let (input, grad_output) = self.align_pointwise_2(input, grad_output)?;
        let tagged = Self::common_half_tag(&[&input, &grad_output]);
        let out = self.inner.silu_backward(&input, &grad_output)?;
        self.promote(on, tagged, out)
    }

    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let (a, b) = self.align_pointwise_2(a, b)?;
        let tagged = Self::common_half_tag(&[&a, &b]);
        let out = self.inner.mul_forward(&a, &b)?;
        self.promote(on, tagged, out)
    }

    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let (a, b, grad_output) = self.align_pointwise_3(a, b, grad_output)?;
        let tagged = Self::common_half_tag(&[&a, &b, &grad_output]);
        let (ga, gb) = self.inner.mul_backward(&a, &b, &grad_output)?;
        Ok((self.promote(on, tagged, ga)?, self.promote(on, tagged, gb)?))
    }

    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let (x, y) = self.align_pointwise_2(x, y)?;
        let tagged = Self::common_half_tag(&[&x, &y]);
        let out = self.inner.residual_add_forward(&x, &y)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise, like SiLU: an output computed from a half-tagged input
    /// is rounded and tagged; one from an untagged input is left alone.
    fn gelu_erf_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let tagged = Self::half_tag(input);
        let out = self.inner.gelu_erf_forward(input)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise, like [`crate::BackendFloat::gelu_erf_forward`].
    fn gelu_tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let tagged = Self::half_tag(input);
        let out = self.inner.gelu_tanh_forward(input)?;
        self.promote(on, tagged, out)
    }

    /// Data movement: no value is rounded or computed. The output carries a
    /// half-precision tag only when every input shares that same tag, since
    /// only then is every value exact in that half precision.
    fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        self.pass()?;
        let mixed = inputs
            .first()
            .is_some_and(|first| inputs.iter().any(|t| t.dtype() != first.dtype()));
        let widened: Vec<Operand<'_>> = if mixed {
            inputs
                .iter()
                .map(|t| self.ensure_f32(t))
                .collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        let refs: Vec<&Tensor> = if mixed {
            widened.iter().map(Deref::deref).collect()
        } else {
            inputs.to_vec()
        };
        let out = self.inner.concat(&refs, axis)?;
        let tag = Self::common_half_tag(inputs).map_or(COMPUTE_F32, HalfPrecision::compute_tag);
        out.set_compute_tag(tag);
        Ok(out)
    }

    /// A constant is exact in its dtype ([`crate::shapes::fill_dims`] refuses a value
    /// that is not), so nothing is rounded and the output keeps the backend's
    /// tag.
    fn fill(&self, shape: &[usize], dtype: DType, value: f32) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.fill(shape, dtype, value)
    }

    /// Data movement, as [`Self::permute`]: the tag follows the input.
    fn slice(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let out = self.inner.slice(input, axis, start, len)?;
        Ok(self.copy_tag(input, out))
    }

    fn slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let out = self
            .inner
            .slice_backward(grad_output, in_shape, axis, start)?;
        Ok(self.copy_tag(grad_output, out))
    }

    fn relu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let tagged = Self::half_tag(input);
        let out = self.inner.relu_forward(input)?;
        self.promote(on, tagged, out)
    }

    fn relu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let (input, grad_output) = self.align_pointwise_2(input, grad_output)?;
        let tagged = Self::common_half_tag(&[&input, &grad_output]);
        let out = self.inner.relu_backward(&input, &grad_output)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise on one operand, like [`crate::BackendFloat::relu_forward`].
    fn tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.tanh_forward(&input)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise, like [`crate::BackendFloat::relu_backward`]: rounded and
    /// tagged only when the output and the incoming gradient share a
    /// half-precision tag.
    fn tanh_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let output = self.ensure_f32(output)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&output, &grad_output]);
        let out = self.inner.tanh_backward(&output, &grad_output)?;
        self.promote(on, tagged, out)
    }

    /// A reduction: the `f64` sum stays `f32` whatever the tags of the
    /// operand, like [`crate::BackendFloat::softmax_forward`].
    fn reduce_sum(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let out = self.inner.reduce_sum(&input, axis)?;
        Ok(self.keep_f32(out))
    }

    /// Data movement, like [`crate::BackendFloat::slice_backward`]: the gradient
    /// is copied along the axis, never rounded, and the tag follows it.
    fn reduce_sum_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out = self
            .inner
            .reduce_sum_backward(&grad_output, in_shape, axis)?;
        Ok(self.copy_tag(&grad_output, out))
    }

    /// A reduction, like [`Self::reduce_sum`].
    fn reduce_mean(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let out = self.inner.reduce_mean(&input, axis)?;
        Ok(self.keep_f32(out))
    }

    /// Pointwise on the gradient (one division of each copied value), like
    /// [`crate::BackendFloat::scale_forward`].
    fn reduce_mean_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::half_tag(&grad_output);
        let out = self
            .inner
            .reduce_mean_backward(&grad_output, in_shape, axis)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise, like [`crate::BackendFloat::residual_add_forward`]: rounded and
    /// tagged only when both operands share a half-precision tag.
    fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let tagged = Self::common_half_tag(&[&a, &b]);
        let out = self.inner.broadcast_add_forward(&a, &b)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise, like [`crate::BackendFloat::mul_forward`].
    fn broadcast_mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let tagged = Self::common_half_tag(&[&a, &b]);
        let out = self.inner.broadcast_mul_forward(&a, &b)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise on one operand, like [`crate::BackendFloat::silu_forward`].
    fn scale_forward(&self, input: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.scale_forward(&input, scale)?;
        self.promote(on, tagged, out)
    }

    fn softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let out = self.inner.softmax_forward(&input)?;
        Ok(self.keep_f32(out))
    }

    /// A reduction like the forward: the dot stays `f32` and the gradient is
    /// not rounded to the compute dtype.
    fn softmax_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let output = self.ensure_f32(output)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out = self.inner.softmax_backward(&output, &grad_output)?;
        Ok(self.keep_f32(out))
    }

    /// Pointwise, like [`crate::BackendFloat::silu_backward`]: rounded and tagged only
    /// when the input and the incoming gradient are both bf16-tagged.
    fn gelu_erf_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let (input, grad_output) = self.align_pointwise_2(input, grad_output)?;
        let tagged = Self::common_half_tag(&[&input, &grad_output]);
        let out = self.inner.gelu_erf_backward(&input, &grad_output)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise, like [`crate::BackendFloat::gelu_erf_backward`].
    fn gelu_tanh_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let (input, grad_output) = self.align_pointwise_2(input, grad_output)?;
        let tagged = Self::common_half_tag(&[&input, &grad_output]);
        let out = self.inner.gelu_tanh_backward(&input, &grad_output)?;
        self.promote(on, tagged, out)
    }

    /// A reduction: the `f64` sum over each sequence stays `f32` and the
    /// output is not rounded to the compute dtype. `key_lens` is an integer
    /// tensor and passes through.
    fn seq_mean_forward(&self, x: &Tensor, key_lens: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let x = self.ensure_f32(x)?;
        let out = self.inner.seq_mean_forward(&x, key_lens)?;
        Ok(self.keep_f32(out))
    }

    /// The gradient of a reduction: one division of the incoming gradient,
    /// kept `f32` as the forward's output is. `x` is read for its shape and
    /// `key_lens` is an integer tensor, so neither is rounded.
    fn seq_mean_backward(
        &self,
        x: &Tensor,
        key_lens: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let x = self.ensure_f32(x)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out = self.inner.seq_mean_backward(&x, key_lens, &grad_output)?;
        Ok(self.keep_f32(out))
    }

    /// A reduction: the norm stays `f32` and the output is not rounded to
    /// the compute dtype.
    fn l2_normalize_forward(&self, x: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        self.pass()?;
        let x = self.ensure_f32(x)?;
        let out = self.inner.l2_normalize_forward(&x, eps)?;
        Ok(self.keep_f32(out))
    }

    /// The gradient of a reduction: the norm and the dot product stay `f32`
    /// and the gradient is not rounded to the compute dtype.
    fn l2_normalize_backward(
        &self,
        x: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let x = self.ensure_f32(x)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out = self.inner.l2_normalize_backward(&x, &grad_output, eps)?;
        Ok(self.keep_f32(out))
    }

    /// Pointwise, like [`crate::BackendFloat::residual_add_backward`]: rounded and
    /// tagged only when both operands and the incoming gradient are
    /// bf16-tagged.
    fn broadcast_add_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&a, &b, &grad_output]);
        let (ga, gb) = self.inner.broadcast_add_backward(&a, &b, &grad_output)?;
        Ok((self.promote(on, tagged, ga)?, self.promote(on, tagged, gb)?))
    }

    /// Pointwise, like [`crate::BackendFloat::mul_backward`].
    fn broadcast_mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&a, &b, &grad_output]);
        let (ga, gb) = self.inner.broadcast_mul_backward(&a, &b, &grad_output)?;
        Ok((self.promote(on, tagged, ga)?, self.promote(on, tagged, gb)?))
    }

    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let (x, y, grad_output) = self.align_pointwise_3(x, y, grad_output)?;
        let tagged = Self::common_half_tag(&[&x, &y, &grad_output]);
        let (gx, gy) = self.inner.residual_add_backward(&x, &y, &grad_output)?;
        Ok((self.promote(on, tagged, gx)?, self.promote(on, tagged, gy)?))
    }

    /// Outside a region the inner op, as every pass-through op. Inside one, this wrapper's own
    /// [`BackendModule::linear_forward`] (rounded operands, rounded and tagged product) and then
    /// its [`BackendFloat::residual_add_forward`], so the sum is the one those two calls make
    /// and is promoted by the same rule.
    fn linear_accumulate(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        if !self.region()? {
            if let Some(p) = Self::half_tag(acc) {
                if acc.dtype() == p.dtype() {
                    let widened = self.inner.to_f32(acc)?;
                    widened.set_compute_tag(p.compute_tag());
                    *acc = widened;
                }
            }
            self.inner.linear_accumulate(acc, input, weight)?;
            self.wrote(acc);
            return Ok(());
        }
        let acc_f32 = self.ensure_f32(acc)?;
        crate::shapes::linear_accumulate_dims(&acc_f32, input, weight)?;
        let product = self.linear_forward(input, weight)?;
        *acc = self.residual_add_forward(&acc_f32, &product)?;
        Ok(())
    }

    fn sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let tagged = Self::common_half_tag(&[&a, &b]);
        let out = self.inner.sub_forward(&a, &b)?;
        self.promote(on, tagged, out)
    }

    fn sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&a, &b, &grad_output]);
        let (ga, gb) = self.inner.sub_backward(&a, &b, &grad_output)?;
        Ok((self.promote(on, tagged, ga)?, self.promote(on, tagged, gb)?))
    }

    fn div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let tagged = Self::common_half_tag(&[&a, &b]);
        let out = self.inner.div_forward(&a, &b)?;
        self.promote(on, tagged, out)
    }

    fn div_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&a, &b, &grad_output]);
        let (ga, gb) = self.inner.div_backward(&a, &b, &grad_output)?;
        Ok((self.promote(on, tagged, ga)?, self.promote(on, tagged, gb)?))
    }

    fn pow_forward(&self, input: &Tensor, exponent: f32) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.pow_forward(&input, exponent)?;
        self.promote(on, tagged, out)
    }

    fn pow_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        exponent: f32,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&input, &grad_output]);
        let out = self.inner.pow_backward(&input, &grad_output, exponent)?;
        self.promote(on, tagged, out)
    }

    fn sqrt_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.sqrt_forward(&input)?;
        self.promote(on, tagged, out)
    }

    fn sqrt_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let output = self.ensure_f32(output)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&output, &grad_output]);
        let out = self.inner.sqrt_backward(&output, &grad_output)?;
        self.promote(on, tagged, out)
    }

    fn exp_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.exp_forward(&input)?;
        self.promote(on, tagged, out)
    }

    fn exp_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let output = self.ensure_f32(output)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&output, &grad_output]);
        let out = self.inner.exp_backward(&output, &grad_output)?;
        self.promote(on, tagged, out)
    }

    fn log_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.log_forward(&input)?;
        self.promote(on, tagged, out)
    }

    fn log_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&input, &grad_output]);
        let out = self.inner.log_backward(&input, &grad_output)?;
        self.promote(on, tagged, out)
    }

    fn dropout_forward(
        &self,
        input: &Tensor,
        p: f32,
        seed: u64,
        stream: u64,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let (out, mask) = self.inner.dropout_forward(&input, p, seed, stream)?;
        Ok((
            self.promote(on, tagged, out)?,
            self.promote(on, tagged, mask)?,
        ))
    }

    fn dropout_backward(&self, mask: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let mask = self.ensure_f32(mask)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&mask, &grad_output]);
        let out = self.inner.dropout_backward(&mask, &grad_output)?;
        self.promote(on, tagged, out)
    }

    fn broadcast_sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let tagged = Self::common_half_tag(&[&a, &b]);
        let out = self.inner.broadcast_sub_forward(&a, &b)?;
        self.promote(on, tagged, out)
    }

    fn broadcast_sub_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&a, &b, &grad_output]);
        let (ga, gb) = self.inner.broadcast_sub_backward(&a, &b, &grad_output)?;
        Ok((self.promote(on, tagged, ga)?, self.promote(on, tagged, gb)?))
    }

    fn broadcast_div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let tagged = Self::common_half_tag(&[&a, &b]);
        let out = self.inner.broadcast_div_forward(&a, &b)?;
        self.promote(on, tagged, out)
    }

    fn broadcast_div_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let a = self.ensure_f32(a)?;
        let b = self.ensure_f32(b)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&a, &b, &grad_output]);
        let (ga, gb) = self.inner.broadcast_div_backward(&a, &b, &grad_output)?;
        Ok((self.promote(on, tagged, ga)?, self.promote(on, tagged, gb)?))
    }

    fn abs_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.abs_forward(&input)?;
        self.promote(on, tagged, out)
    }

    fn abs_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&input, &grad_output]);
        let out = self.inner.abs_backward(&input, &grad_output)?;
        self.promote(on, tagged, out)
    }

    fn neg_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.neg_forward(&input)?;
        self.promote(on, tagged, out)
    }

    fn neg_backward(&self, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::half_tag(&grad_output);
        let out = self.inner.neg_backward(&grad_output)?;
        self.promote(on, tagged, out)
    }

    fn clamp_forward(&self, input: &Tensor, min: f32, max: f32) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.clamp_forward(&input, min, max)?;
        self.promote(on, tagged, out)
    }

    fn clamp_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        min: f32,
        max: f32,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&input, &grad_output]);
        let out = self.inner.clamp_backward(&input, &grad_output, min, max)?;
        self.promote(on, tagged, out)
    }

    fn reduce_max(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.reduce_max(&input, axis)?;
        self.promote(on, tagged, out)
    }

    fn reduce_max_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::half_tag(&grad_output);
        let out = self.inner.reduce_max_backward(&input, &grad_output, axis)?;
        self.promote(on, tagged, out)
    }

    fn reduce_min(&self, input: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.reduce_min(&input, axis)?;
        self.promote(on, tagged, out)
    }

    fn reduce_min_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        axis: usize,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::half_tag(&grad_output);
        let out = self.inner.reduce_min_backward(&input, &grad_output, axis)?;
        self.promote(on, tagged, out)
    }

    fn log_softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let out = self.inner.log_softmax_forward(&input)?;
        Ok(self.keep_f32(out))
    }

    fn log_softmax_backward(
        &self,
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let output = self.ensure_f32(output)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out = self.inner.log_softmax_backward(&output, &grad_output)?;
        Ok(self.keep_f32(out))
    }

    fn softplus_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let out = self.inner.softplus_forward(&input)?;
        Ok(self.keep_f32(out))
    }

    fn softplus_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out = self.inner.softplus_backward(&input, &grad_output)?;
        Ok(self.keep_f32(out))
    }

    fn sequence_log_probs_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let logits = self.ensure_f32(logits)?;
        let out = self
            .inner
            .sequence_log_probs_forward(&logits, targets, ignore_index)?;
        Ok(self.keep_f32(out))
    }

    fn sequence_log_probs_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        grad_output: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let logits = self.ensure_f32(logits)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out =
            self.inner
                .sequence_log_probs_backward(&logits, targets, &grad_output, ignore_index)?;
        Ok(self.keep_f32(out))
    }
}

impl<B: Backend> BackendInt for Autocast<B> {
    /// A selection, not arithmetic: the operand passes through unrounded.
    fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let x = self.ensure_f32(x)?;
        self.inner.argmax_rows(&x)
    }

    /// A selection, not arithmetic: the operand passes through unrounded.
    fn topk_rows(&self, x: &Tensor, k: usize) -> Result<(Tensor, Tensor), OjasError> {
        self.pass()?;
        let x = self.ensure_f32(x)?;
        self.inner.topk_rows(&x, k)
    }
}

impl<B: Backend> BackendModule for Autocast<B> {
    fn embedding_forward(&self, table: &Tensor, token_ids: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.embedding_forward(table, token_ids)
    }

    fn embedding_backward(
        &self,
        table: &Tensor,
        token_ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let grad_output = self.ensure_f32(grad_output)?;
        self.inner
            .embedding_backward(table, token_ids, &grad_output)
    }

    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        let input = self.prep_bf16_keyed("linear_forward.input", input)?;
        let weight = self.prep_bf16_keyed("linear_forward.weight", weight)?;
        let out = self.inner.linear_forward(&input, &weight)?;
        self.emit_bf16_keyed("linear_forward.output", out)
    }

    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let input = self.prep_bf16_keyed("linear_backward.input", input)?;
        let weight = self.prep_bf16_keyed("linear_backward.weight", weight)?;
        let grad_output = self.prep_bf16_keyed("linear_backward.grad_output", grad_output)?;
        let (grad_input, grad_weight) =
            self.inner.linear_backward(&input, &weight, &grad_output)?;
        Ok((
            self.emit_bf16_keyed("linear_backward.grad_input", grad_input)?,
            self.keep_f32(grad_weight),
        ))
    }

    fn linear_backward_input(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_bf16_keyed("linear_backward_input.input", input)?;
        let weight = self.prep_bf16_keyed("linear_backward_input.weight", weight)?;
        let grad_output = self.prep_bf16_keyed("linear_backward_input.grad_output", grad_output)?;
        let grad_input = self
            .inner
            .linear_backward_input(&input, &weight, &grad_output)?;
        self.emit_bf16_keyed("linear_backward_input.grad_input", grad_input)
    }

    /// The weight gradient of [`Self::linear_backward`] alone: the operands
    /// round as there, and the gradient stays `f32`.
    fn linear_backward_weight(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_bf16_keyed("linear_backward_weight.input", input)?;
        let weight = self.prep_bf16_keyed("linear_backward_weight.weight", weight)?;
        let grad_output =
            self.prep_bf16_keyed("linear_backward_weight.grad_output", grad_output)?;
        let grad_weight = self
            .inner
            .linear_backward_weight(&input, &weight, &grad_output)?;
        Ok(self.keep_f32(grad_weight))
    }

    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        self.inner.rms_norm_forward(&input, &weight, eps)
    }

    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let grad_output = self.ensure_f32(grad_output)?;
        self.inner
            .rms_norm_backward(&input, &weight, &grad_output, eps)
    }

    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let cos = self.ensure_f32(cos)?;
        let sin = self.ensure_f32(sin)?;
        let tagged = Self::half_tag(x);
        let out = self.inner.rope_half_split_forward(x, &cos, &sin)?;
        self.promote(on, tagged, out)
    }

    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let cos = self.ensure_f32(cos)?;
        let sin = self.ensure_f32(sin)?;
        let tagged = Self::half_tag(grad_output);
        let out = self
            .inner
            .rope_half_split_backward(grad_output, &cos, &sin)?;
        self.promote(on, tagged, out)
    }

    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.pass()?;
        let q = self.ensure_f32(q)?;
        let k = self.ensure_f32(k)?;
        let q_weight = self.ensure_f32(q_weight)?;
        let k_weight = self.ensure_f32(k_weight)?;
        self.inner
            .rms_qk_norm_forward(&q, &k, &q_weight, &k_weight, eps)
    }

    fn rms_qk_norm_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        grad_q: &Tensor,
        grad_k: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        self.pass()?;
        let q = self.ensure_f32(q)?;
        let k = self.ensure_f32(k)?;
        let q_weight = self.ensure_f32(q_weight)?;
        let k_weight = self.ensure_f32(k_weight)?;
        let grad_q = self.ensure_f32(grad_q)?;
        let grad_k = self.ensure_f32(grad_k)?;
        self.inner
            .rms_qk_norm_backward(&q, &k, &q_weight, &k_weight, &grad_q, &grad_k, eps)
    }

    fn rms_qkv_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_weight: Option<&Tensor>,
        k_weight: Option<&Tensor>,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.pass()?;
        let q = self.ensure_f32(q)?;
        let k = self.ensure_f32(k)?;
        let v = self.ensure_f32(v)?;
        let q_weight = q_weight.map(|w| self.ensure_f32(w)).transpose()?;
        let k_weight = k_weight.map(|w| self.ensure_f32(w)).transpose()?;
        self.inner
            .rms_qkv_norm_forward(&q, &k, &v, q_weight.as_deref(), k_weight.as_deref(), eps)
    }

    /// The output is emitted like any activation. The log-sum-exp is a row
    /// statistic the backward subtracts from every score, so it stays `F32`
    /// unrounded.
    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let q = self.prep_bf16_keyed("causal_sdpa_forward.q", q)?;
        let k = self.prep_bf16_keyed("causal_sdpa_forward.k", k)?;
        let v = self.prep_bf16_keyed("causal_sdpa_forward.v", v)?;
        let (out, lse) = self.inner.causal_sdpa_forward(&q, &k, &v, window)?;
        Ok((
            self.emit_bf16_keyed("causal_sdpa_forward.output", out)?,
            lse,
        ))
    }

    /// `lse` is passed through unrounded (see the forward).
    ///
    /// An `output` this wrapper emitted is bf16-rounded, and a backward that
    /// forms each row's `Dr = dO · O` from it no longer cancels the softmax
    /// row sum: `Σ_j dS_ij` picks up `dO · (O − round(O))`, about
    /// `2^-9 |dO| |O|`, while the true `dS` shrinks like `1 − P_max` in sharp
    /// heads (`ojas-cpu/tests/attention_rowsum_autocast.rs` measured dQ errors
    /// thousands of times the f32 floor). So the output is never rounded
    /// here: an untagged one passes through f32, like `lse`, and a
    /// bf16-tagged one is not used at all. The inner backend recomputes the
    /// f32 output from the same operands instead, at the cost of one
    /// attention forward.
    fn causal_sdpa_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        if let Some(p) = Self::half_tag(output) {
            let q = self.prep_rounded_keyed(p, "causal_sdpa_backward.q", q)?;
            let k = self.prep_rounded_keyed(p, "causal_sdpa_backward.k", k)?;
            let v = self.prep_rounded_keyed(p, "causal_sdpa_backward.v", v)?;
            let grad_output =
                self.prep_rounded_keyed(p, "causal_sdpa_backward.grad_output", grad_output)?;
            let (gq, gk, gv) =
                self.inner
                    .causal_sdpa_backward_recompute(&q, &k, &v, &grad_output, window)?;
            return Ok((
                self.emit_rounded_keyed(p, "causal_sdpa_backward.grad_q", gq)?,
                self.emit_rounded_keyed(p, "causal_sdpa_backward.grad_k", gk)?,
                self.emit_rounded_keyed(p, "causal_sdpa_backward.grad_v", gv)?,
            ));
        }
        let q = self.prep_bf16_keyed("causal_sdpa_backward.q", q)?;
        let k = self.prep_bf16_keyed("causal_sdpa_backward.k", k)?;
        let v = self.prep_bf16_keyed("causal_sdpa_backward.v", v)?;
        let grad_output = self.prep_bf16_keyed("causal_sdpa_backward.grad_output", grad_output)?;
        let (gq, gk, gv) =
            self.inner
                .causal_sdpa_backward(&q, &k, &v, output, lse, &grad_output, window)?;
        Ok((
            self.emit_bf16_keyed("causal_sdpa_backward.grad_q", gq)?,
            self.emit_bf16_keyed("causal_sdpa_backward.grad_k", gk)?,
            self.emit_bf16_keyed("causal_sdpa_backward.grad_v", gv)?,
        ))
    }

    /// The inner backend's own recompute (a device may fuse it) sees the
    /// operands the forward and backward above would give it, and its
    /// gradients are emitted the same way.
    fn causal_sdpa_backward_recompute(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        let q = self.prep_bf16_keyed("causal_sdpa_backward_recompute.q", q)?;
        let k = self.prep_bf16_keyed("causal_sdpa_backward_recompute.k", k)?;
        let v = self.prep_bf16_keyed("causal_sdpa_backward_recompute.v", v)?;
        let grad_output =
            self.prep_bf16_keyed("causal_sdpa_backward_recompute.grad_output", grad_output)?;
        let (gq, gk, gv) =
            self.inner
                .causal_sdpa_backward_recompute(&q, &k, &v, &grad_output, window)?;
        Ok((
            self.emit_bf16_keyed("causal_sdpa_backward_recompute.grad_q", gq)?,
            self.emit_bf16_keyed("causal_sdpa_backward_recompute.grad_k", gk)?,
            self.emit_bf16_keyed("causal_sdpa_backward_recompute.grad_v", gv)?,
        ))
    }

    /// The output is emitted like any activation. The bias is an operand
    /// of the score, rounded with `q`, `k` and `v`; the key lengths are
    /// integers and pass through.
    fn attention_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        let q = self.prep_bf16_keyed("attention_forward.q", q)?;
        let k = self.prep_bf16_keyed("attention_forward.k", k)?;
        let v = self.prep_bf16_keyed("attention_forward.v", v)?;
        let bias = opts
            .bias
            .map(|b| {
                if opts.allow_neg_inf_bias {
                    Ok(Operand::Same(b))
                } else {
                    self.prep_bf16_keyed("attention_forward.bias", b)
                }
            })
            .transpose()?;
        let opts = AttentionOpts {
            bias: bias.as_deref(),
            ..opts
        };
        let out = self.inner.attention_forward(&q, &k, &v, opts)?;
        self.emit_bf16_keyed("attention_forward.output", out)
    }

    /// The log-sum-exp stays `F32` unrounded, as the causal forward's does.
    fn attention_forward_saving(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        opts: AttentionOpts<'_>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let q = self.prep_bf16_keyed("attention_forward_saving.q", q)?;
        let k = self.prep_bf16_keyed("attention_forward_saving.k", k)?;
        let v = self.prep_bf16_keyed("attention_forward_saving.v", v)?;
        let bias = opts
            .bias
            .map(|b| {
                if opts.allow_neg_inf_bias {
                    Ok(Operand::Same(b))
                } else {
                    self.prep_bf16_keyed("attention_forward_saving.bias", b)
                }
            })
            .transpose()?;
        let opts = AttentionOpts {
            bias: bias.as_deref(),
            ..opts
        };
        let (out, lse) = self.inner.attention_forward_saving(&q, &k, &v, opts)?;
        Ok((
            self.emit_bf16_keyed("attention_forward_saving.output", out)?,
            lse,
        ))
    }

    /// `lse` is passed through unrounded (see the forward). The output is
    /// never rounded: an untagged one passes through f32, and a half/fp8-tagged
    /// one is replaced by the inner backend's f32 recompute, for the row-sum
    /// reason given on [`Self::causal_sdpa_backward`].
    fn attention_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        opts: AttentionOpts<'_>,
        bias_grad: bool,
    ) -> Result<AttentionGrad, OjasError> {
        if let Some(p) = Self::half_tag(output) {
            let q = self.prep_rounded_keyed(p, "attention_backward.q", q)?;
            let k = self.prep_rounded_keyed(p, "attention_backward.k", k)?;
            let v = self.prep_rounded_keyed(p, "attention_backward.v", v)?;
            let grad_output =
                self.prep_rounded_keyed(p, "attention_backward.grad_output", grad_output)?;
            let bias = opts
                .bias
                .map(|b| {
                    if opts.allow_neg_inf_bias {
                        Ok(Operand::Same(b))
                    } else {
                        self.prep_rounded_keyed(p, "attention_backward.bias", b)
                    }
                })
                .transpose()?;
            let opts = AttentionOpts {
                bias: bias.as_deref(),
                ..opts
            };
            // The same operands the forward saw, so the recomputed lse has
            // the saved lse's bits.
            let (output, lse) = self.inner.attention_forward_saving(&q, &k, &v, opts)?;
            let grads = self.inner.attention_backward(
                &q,
                &k,
                &v,
                &output,
                &lse,
                &grad_output,
                opts,
                bias_grad,
            )?;
            return Ok(AttentionGrad {
                q: self.emit_rounded_keyed(p, "attention_backward.grad_q", grads.q)?,
                k: self.emit_rounded_keyed(p, "attention_backward.grad_k", grads.k)?,
                v: self.emit_rounded_keyed(p, "attention_backward.grad_v", grads.v)?,
                bias: grads
                    .bias
                    .map(|g| self.emit_rounded_keyed(p, "attention_backward.grad_bias", g))
                    .transpose()?,
            });
        }
        let q = self.prep_bf16_keyed("attention_backward.q", q)?;
        let k = self.prep_bf16_keyed("attention_backward.k", k)?;
        let v = self.prep_bf16_keyed("attention_backward.v", v)?;
        let grad_output = self.prep_bf16_keyed("attention_backward.grad_output", grad_output)?;
        let bias = opts
            .bias
            .map(|b| {
                if opts.allow_neg_inf_bias {
                    Ok(Operand::Same(b))
                } else {
                    self.prep_bf16_keyed("attention_backward.bias", b)
                }
            })
            .transpose()?;
        let opts = AttentionOpts {
            bias: bias.as_deref(),
            ..opts
        };
        let grads = self.inner.attention_backward(
            &q,
            &k,
            &v,
            output,
            lse,
            &grad_output,
            opts,
            bias_grad,
        )?;
        Ok(AttentionGrad {
            q: self.emit_bf16_keyed("attention_backward.grad_q", grads.q)?,
            k: self.emit_bf16_keyed("attention_backward.grad_k", grads.k)?,
            v: self.emit_bf16_keyed("attention_backward.grad_v", grads.v)?,
            bias: grads
                .bias
                .map(|g| self.emit_bf16_keyed("attention_backward.grad_bias", g))
                .transpose()?,
        })
    }

    fn per_head_sigmoid_gate_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_keyed("per_head_sigmoid_gate_forward.input", input)?;
        let weight = self.prep_keyed("per_head_sigmoid_gate_forward.weight", weight)?;
        let bias = self.ensure_f32(bias)?;
        let attn_out = self.prep_keyed("per_head_sigmoid_gate_forward.attn_out", attn_out)?;
        let out = self
            .inner
            .per_head_sigmoid_gate_forward(&input, &weight, &bias, &attn_out)?;
        self.emit_keyed("per_head_sigmoid_gate_forward.output", out)
    }

    fn per_head_sigmoid_gate_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        let input = self.prep_keyed("per_head_sigmoid_gate_backward.input", input)?;
        let weight = self.prep_keyed("per_head_sigmoid_gate_backward.weight", weight)?;
        let bias = self.ensure_f32(bias)?;
        let attn_out = self.prep_keyed("per_head_sigmoid_gate_backward.attn_out", attn_out)?;
        let grad_output =
            self.prep_keyed("per_head_sigmoid_gate_backward.grad_output", grad_output)?;
        let grad = self.inner.per_head_sigmoid_gate_backward(
            &input,
            &weight,
            &bias,
            &attn_out,
            &grad_output,
        )?;
        Ok(PerHeadGateGrad {
            input: self.emit_keyed("per_head_sigmoid_gate_backward.grad_input", grad.input)?,
            weight: self.keep_f32(grad.weight),
            bias: self.keep_f32(grad.bias),
            attn_out: self.emit_keyed(
                "per_head_sigmoid_gate_backward.grad_attn_out",
                grad.attn_out,
            )?,
        })
    }

    fn per_head_sigmoid_gate_forward_saving(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
    ) -> Result<(Tensor, Option<Tensor>), OjasError> {
        let input = self.prep_keyed("per_head_sigmoid_gate_forward_saving.input", input)?;
        let weight = self.prep_keyed("per_head_sigmoid_gate_forward_saving.weight", weight)?;
        let bias = self.ensure_f32(bias)?;
        let attn_out =
            self.prep_keyed("per_head_sigmoid_gate_forward_saving.attn_out", attn_out)?;
        let (out, scales) = self
            .inner
            .per_head_sigmoid_gate_forward_saving(&input, &weight, &bias, &attn_out)?;
        Ok((
            self.emit_keyed("per_head_sigmoid_gate_forward_saving.output", out)?,
            scales,
        ))
    }

    fn per_head_sigmoid_gate_backward_saved(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        attn_out: &Tensor,
        grad_output: &Tensor,
        scales: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        let input = self.prep_keyed("per_head_sigmoid_gate_backward_saved.input", input)?;
        let weight = self.prep_keyed("per_head_sigmoid_gate_backward_saved.weight", weight)?;
        let bias = self.ensure_f32(bias)?;
        let attn_out =
            self.prep_keyed("per_head_sigmoid_gate_backward_saved.attn_out", attn_out)?;
        let grad_output = self.prep_keyed(
            "per_head_sigmoid_gate_backward_saved.grad_output",
            grad_output,
        )?;
        let scales = self.ensure_f32(scales)?;
        let grad = self.inner.per_head_sigmoid_gate_backward_saved(
            &input,
            &weight,
            &bias,
            &attn_out,
            &grad_output,
            &scales,
        )?;
        Ok(PerHeadGateGrad {
            input: self.emit_keyed(
                "per_head_sigmoid_gate_backward_saved.grad_input",
                grad.input,
            )?,
            weight: self.keep_f32(grad.weight),
            bias: self.keep_f32(grad.bias),
            attn_out: self.emit_keyed(
                "per_head_sigmoid_gate_backward_saved.grad_attn_out",
                grad.attn_out,
            )?,
        })
    }

    fn value_residual_blend_forward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let value = self.ensure_f32(value)?;
        let value0 = self.ensure_f32(value0)?;
        let lambda = self.ensure_f32(lambda)?;
        let tagged = Self::common_half_tag(&[&value, &value0, &lambda]);
        let out = self
            .inner
            .value_residual_blend_forward(&value, &value0, &lambda)?;
        self.promote(on, tagged, out)
    }

    fn value_residual_blend_backward(
        &self,
        value: &Tensor,
        value0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        let on = self.region()?;
        let value = self.ensure_f32(value)?;
        let value0 = self.ensure_f32(value0)?;
        let lambda = self.ensure_f32(lambda)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::common_half_tag(&[&value, &value0, &lambda, &grad_output]);
        let grad =
            self.inner
                .value_residual_blend_backward(&value, &value0, &lambda, &grad_output)?;
        Ok(ValueResidualGrad {
            value: self.promote(on, tagged, grad.value)?,
            value0: self.promote(on, tagged, grad.value0)?,
            lambda: self.promote(on, tagged, grad.lambda)?,
        })
    }

    /// Always f32: operands are passed as given and every output is tagged
    /// f32, inside a region or not.
    fn chunked_gdn_forward(&self, inputs: GdnInputs<'_>) -> Result<GdnForward, OjasError> {
        self.pass()?;
        let q = self.ensure_f32(inputs.q)?;
        let k = self.ensure_f32(inputs.k)?;
        let v = self.ensure_f32(inputs.v)?;
        let g = self.ensure_f32(inputs.g)?;
        let beta = self.ensure_f32(inputs.beta)?;
        let initial_state = inputs
            .initial_state
            .map(|s| self.ensure_f32(s))
            .transpose()?;
        let out = self.inner.chunked_gdn_forward(GdnInputs {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            initial_state: initial_state.as_deref(),
            cu_seqlens: inputs.cu_seqlens,
        })?;
        Ok(GdnForward {
            output: self.keep_f32(out.output),
            final_state: self.keep_f32(out.final_state),
            checkpoints: self.keep_f32(out.checkpoints),
        })
    }

    fn chunked_gdn_backward(
        &self,
        inputs: GdnInputs<'_>,
        checkpoints: &Tensor,
        grad_output: &Tensor,
        grad_final_state: Option<&Tensor>,
    ) -> Result<GdnGrad, OjasError> {
        self.pass()?;
        let q = self.ensure_f32(inputs.q)?;
        let k = self.ensure_f32(inputs.k)?;
        let v = self.ensure_f32(inputs.v)?;
        let g = self.ensure_f32(inputs.g)?;
        let beta = self.ensure_f32(inputs.beta)?;
        let initial_state = inputs
            .initial_state
            .map(|s| self.ensure_f32(s))
            .transpose()?;
        let checkpoints = self.ensure_f32(checkpoints)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let grad_final_state = grad_final_state.map(|s| self.ensure_f32(s)).transpose()?;
        let grad = self.inner.chunked_gdn_backward(
            GdnInputs {
                q: &q,
                k: &k,
                v: &v,
                g: &g,
                beta: &beta,
                initial_state: initial_state.as_deref(),
                cu_seqlens: inputs.cu_seqlens,
            },
            &checkpoints,
            &grad_output,
            grad_final_state.as_deref(),
        )?;
        Ok(GdnGrad {
            q: self.keep_f32(grad.q),
            k: self.keep_f32(grad.k),
            v: self.keep_f32(grad.v),
            g: self.keep_f32(grad.g),
            beta: self.keep_f32(grad.beta),
            initial_state: grad.initial_state.map(|t| self.keep_f32(t)),
        })
    }

    /// Fused SwiGLU follows pointwise rounding rules, matching `silu` and `mul`.
    fn swiglu_forward(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let (gate, up) = self.align_pointwise_2(gate, up)?;
        let tagged = Self::common_half_tag(&[&gate, &up]);
        let out = self.inner.swiglu_forward(&gate, &up)?;
        self.promote(on, tagged, out)
    }

    fn swiglu_backward(
        &self,
        gate: &Tensor,
        up: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let on = self.region()?;
        let (gate, up, grad_output) = self.align_pointwise_3(gate, up, grad_output)?;
        let tagged = Self::common_half_tag(&[&gate, &up, &grad_output]);
        let (dg, du) = self.inner.swiglu_backward(&gate, &up, &grad_output)?;
        Ok((self.promote(on, tagged, dg)?, self.promote(on, tagged, du)?))
    }

    /// The Qwen3.5 hybrid-layer ops below are not matmul-class: always f32,
    /// operands passed as given and every output tagged f32, as for the
    /// gated delta rule.
    fn causal_conv1d_silu_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let out = self.inner.causal_conv1d_silu_forward(&input, &weight)?;
        Ok(self.keep_f32(out))
    }

    fn causal_conv1d_silu_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let (gx, gw) = self
            .inner
            .causal_conv1d_silu_backward(&input, &weight, &grad_output)?;
        Ok((self.keep_f32(gx), self.keep_f32(gw)))
    }

    fn causal_conv1d_silu_packed_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let out = self
            .inner
            .causal_conv1d_silu_packed_forward(&input, &weight, cu_seqlens)?;
        Ok(self.keep_f32(out))
    }

    fn causal_conv1d_silu_packed_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        cu_seqlens: &[u32],
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let (gx, gw) = self.inner.causal_conv1d_silu_packed_backward(
            &input,
            &weight,
            cu_seqlens,
            &grad_output,
        )?;
        Ok((self.keep_f32(gx), self.keep_f32(gw)))
    }

    fn gated_rms_norm_forward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let gate = self.ensure_f32(gate)?;
        let weight = self.ensure_f32(weight)?;
        let out = self
            .inner
            .gated_rms_norm_forward(&input, &gate, &weight, eps)?;
        Ok(self.keep_f32(out))
    }

    fn gated_rms_norm_backward(
        &self,
        input: &Tensor,
        gate: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<GatedRmsGrad, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let gate = self.ensure_f32(gate)?;
        let weight = self.ensure_f32(weight)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let grad = self
            .inner
            .gated_rms_norm_backward(&input, &gate, &weight, &grad_output, eps)?;
        Ok(GatedRmsGrad {
            input: self.keep_f32(grad.input),
            gate: self.keep_f32(grad.gate),
            weight: self.keep_f32(grad.weight),
        })
    }

    fn rope_partial_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let cos = self.ensure_f32(cos)?;
        let sin = self.ensure_f32(sin)?;
        let out = self.inner.rope_partial_forward(x, &cos, &sin)?;
        if let Some(p) = Self::half_tag(x) {
            if out.dtype() == p.dtype() {
                out.set_compute_tag(p.compute_tag());
                return Ok(out);
            }
        }
        Ok(self.keep_f32(out))
    }

    fn rope_partial_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let cos = self.ensure_f32(cos)?;
        let sin = self.ensure_f32(sin)?;
        let out = self.inner.rope_partial_backward(grad_output, &cos, &sin)?;
        if let Some(p) = Self::half_tag(grad_output) {
            if out.dtype() == p.dtype() {
                out.set_compute_tag(p.compute_tag());
                return Ok(out);
            }
        }
        Ok(self.keep_f32(out))
    }

    fn gdn_log_decay_forward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let a = self.ensure_f32(a)?;
        let a_log = self.ensure_f32(a_log)?;
        let dt_bias = self.ensure_f32(dt_bias)?;
        let out = self.inner.gdn_log_decay_forward(&a, &a_log, &dt_bias)?;
        Ok(self.keep_f32(out))
    }

    fn gdn_log_decay_backward(
        &self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<GdnDecayGrad, OjasError> {
        self.pass()?;
        let a = self.ensure_f32(a)?;
        let a_log = self.ensure_f32(a_log)?;
        let dt_bias = self.ensure_f32(dt_bias)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let grad = self
            .inner
            .gdn_log_decay_backward(&a, &a_log, &dt_bias, &grad_output)?;
        Ok(GdnDecayGrad {
            input: self.keep_f32(grad.input),
            a_log: self.keep_f32(grad.a_log),
            dt_bias: self.keep_f32(grad.dt_bias),
        })
    }

    fn conv2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_keyed("conv2d_forward.input", input)?;
        let weight = self.prep_keyed("conv2d_forward.weight", weight)?;
        let bias = bias
            .map(|b| self.prep_keyed("conv2d_forward.bias", b))
            .transpose()?;
        let out = self
            .inner
            .conv2d_forward(&input, &weight, bias.as_deref(), params)?;
        self.emit_keyed("conv2d_forward.output", out)
    }

    fn conv_transpose2d_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose2dParams,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_keyed("conv_transpose2d_forward.input", input)?;
        let weight = self.prep_keyed("conv_transpose2d_forward.weight", weight)?;
        let bias = bias
            .map(|b| self.prep_keyed("conv_transpose2d_forward.bias", b))
            .transpose()?;
        let out = self
            .inner
            .conv_transpose2d_forward(&input, &weight, bias.as_deref(), params)?;
        self.emit_keyed("conv_transpose2d_forward.output", out)
    }

    fn max_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self.inner.max_pool2d_forward(&input, kernel, stride)?;
        self.promote(on, tagged, out)
    }

    /// As [`crate::BackendModule::linear_backward`]: the operands rounded, the input
    /// gradient emitted rounded, the weight and bias gradients kept f32.
    fn conv2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: Conv2dParams,
    ) -> Result<ConvGrad, OjasError> {
        let input = self.prep_keyed("conv2d_backward.input", input)?;
        let weight = self.prep_keyed("conv2d_backward.weight", weight)?;
        let bias = bias.map(|b| self.ensure_f32(b)).transpose()?;
        let grad_output = self.prep_keyed("conv2d_backward.grad_output", grad_output)?;
        let grad =
            self.inner
                .conv2d_backward(&input, &weight, bias.as_deref(), &grad_output, params)?;
        Ok(ConvGrad {
            input: self.emit_keyed("conv2d_backward.grad_input", grad.input)?,
            weight: self.keep_f32(grad.weight),
            bias: grad.bias.map(|b| self.keep_f32(b)),
        })
    }

    fn conv_transpose2d_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        grad_output: &Tensor,
        params: ConvTranspose2dParams,
    ) -> Result<ConvGrad, OjasError> {
        let input = self.prep_keyed("conv_transpose2d_backward.input", input)?;
        let weight = self.prep_keyed("conv_transpose2d_backward.weight", weight)?;
        let bias = bias.map(|b| self.ensure_f32(b)).transpose()?;
        let grad_output = self.prep_keyed("conv_transpose2d_backward.grad_output", grad_output)?;
        let grad = self.inner.conv_transpose2d_backward(
            &input,
            &weight,
            bias.as_deref(),
            &grad_output,
            params,
        )?;
        Ok(ConvGrad {
            input: self.emit_keyed("conv_transpose2d_backward.grad_input", grad.input)?,
            weight: self.keep_f32(grad.weight),
            bias: grad.bias.map(|b| self.keep_f32(b)),
        })
    }

    fn max_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::half_tag(&grad_output);
        let out = self
            .inner
            .max_pool2d_backward(&input, &grad_output, kernel, stride)?;
        self.promote(on, tagged, out)
    }

    /// A reduction like [`crate::BackendFloat::seq_mean_forward`]: the window
    /// means stay `f32` whatever the tags of the operand.
    fn avg_pool2d_forward(
        &self,
        input: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let out = self.inner.avg_pool2d_forward(&input, kernel, stride)?;
        Ok(self.keep_f32(out))
    }

    /// Pointwise, like [`crate::BackendModule::max_pool2d_backward`]: gated on the
    /// incoming gradient, since the input is read for its shape only.
    fn avg_pool2d_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::half_tag(&grad_output);
        let out = self
            .inner
            .avg_pool2d_backward(&input, &grad_output, kernel, stride)?;
        self.promote(on, tagged, out)
    }

    fn interpolate_bilinear_forward(
        &self,
        input: &Tensor,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let tagged = Self::half_tag(&input);
        let out = self
            .inner
            .interpolate_bilinear_forward(&input, out_size, align_corners)?;
        self.promote(on, tagged, out)
    }

    /// Pointwise, like [`crate::BackendModule::max_pool2d_backward`]: gated on the
    /// incoming gradient, since the input is read for its shape only.
    fn interpolate_bilinear_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let tagged = Self::half_tag(&grad_output);
        let out = self
            .inner
            .interpolate_bilinear_backward(&input, &grad_output, align_corners)?;
        self.promote(on, tagged, out)
    }

    fn rope_interleaved_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let cos = self.ensure_f32(cos)?;
        let sin = self.ensure_f32(sin)?;
        let tagged = Self::half_tag(x);
        let out = self.inner.rope_interleaved_forward(x, &cos, &sin)?;
        self.promote(on, tagged, out)
    }

    fn rope_interleaved_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let on = self.region()?;
        let cos = self.ensure_f32(cos)?;
        let sin = self.ensure_f32(sin)?;
        let tagged = Self::half_tag(grad_output);
        let out = self
            .inner
            .rope_interleaved_backward(grad_output, &cos, &sin)?;
        self.promote(on, tagged, out)
    }

    fn layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let bias = self.ensure_f32(bias)?;
        let out = self.inner.layer_norm_forward(&input, &weight, &bias, eps)?;
        Ok(self.keep_f32(out))
    }

    fn channel_layer_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let bias = self.ensure_f32(bias)?;
        let out = self
            .inner
            .channel_layer_norm_forward(&input, &weight, &bias, eps)?;
        Ok(self.keep_f32(out))
    }

    /// A reduction like LayerNorm: the statistics stay `f32` and the output
    /// is not rounded to the compute dtype.
    fn group_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let bias = self.ensure_f32(bias)?;
        let out = self
            .inner
            .group_norm_forward(&input, &weight, &bias, groups, eps)?;
        Ok(self.keep_f32(out))
    }

    /// A reduction like [`crate::BackendModule::group_norm_forward`]: the group statistics
    /// and the sums stay `f32` and no gradient is rounded.
    fn group_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let bias = self.ensure_f32(bias)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let grad =
            self.inner
                .group_norm_backward(&input, &weight, &bias, &grad_output, groups, eps)?;
        Ok(self.keep_affine_f32(grad))
    }

    /// A reduction like [`crate::BackendModule::group_norm_forward`]: the batch
    /// statistics, the updated running statistics and the output stay `f32`
    /// and nothing is rounded to the compute dtype.
    #[allow(clippy::too_many_arguments)]
    fn batch_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        running_mean: &Tensor,
        running_var: &Tensor,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<BatchNormOut, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let bias = self.ensure_f32(bias)?;
        let running_mean = self.ensure_f32(running_mean)?;
        let running_var = self.ensure_f32(running_var)?;
        let out = self.inner.batch_norm_forward(
            &input,
            &weight,
            &bias,
            &running_mean,
            &running_var,
            training,
            momentum,
            eps,
        )?;
        Ok(BatchNormOut {
            output: self.keep_f32(out.output),
            saved_mean: self.keep_f32(out.saved_mean),
            saved_invstd: self.keep_f32(out.saved_invstd),
            running: out.running.map(|r| RunningStats {
                mean: self.keep_f32(r.mean),
                var: self.keep_f32(r.var),
            }),
        })
    }

    /// A reduction like [`crate::BackendModule::batch_norm_forward`]: the sums
    /// stay `f32` and no gradient is rounded.
    fn batch_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        saved_mean: &Tensor,
        saved_invstd: &Tensor,
        grad_output: &Tensor,
        training: bool,
    ) -> Result<AffineGrad, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let saved_mean = self.ensure_f32(saved_mean)?;
        let saved_invstd = self.ensure_f32(saved_invstd)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let grad = self.inner.batch_norm_backward(
            &input,
            &weight,
            &saved_mean,
            &saved_invstd,
            &grad_output,
            training,
        )?;
        Ok(self.keep_affine_f32(grad))
    }

    /// A matmul-class op: the operands round in a region and the output
    /// rounds, as [`crate::BackendModule::linear_forward`] does. The bias stays `f32`.
    fn linear_bias_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_bf16_keyed("linear_bias_forward.input", input)?;
        let weight = self.prep_bf16_keyed("linear_bias_forward.weight", weight)?;
        let bias = self.ensure_f32(bias)?;
        let out = self.inner.linear_bias_forward(&input, &weight, &bias)?;
        self.emit_bf16_keyed("linear_bias_forward.output", out)
    }

    /// Reductions like [`crate::BackendModule::layer_norm_forward`]: the statistics and
    /// the three sums stay `f32` and no gradient is rounded.
    fn layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let bias = self.ensure_f32(bias)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let grad = self
            .inner
            .layer_norm_backward(&input, &weight, &bias, &grad_output, eps)?;
        Ok(self.keep_affine_f32(grad))
    }

    fn channel_layer_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<AffineGrad, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let weight = self.ensure_f32(weight)?;
        let bias = self.ensure_f32(bias)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let grad =
            self.inner
                .channel_layer_norm_backward(&input, &weight, &bias, &grad_output, eps)?;
        Ok(self.keep_affine_f32(grad))
    }

    /// As [`crate::BackendModule::linear_backward`]: the operands rounded, the input
    /// gradient emitted rounded, the weight and bias gradients kept `f32`.
    /// The bias is read for its shape only, so it is not rounded.
    fn linear_bias_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        grad_output: &Tensor,
    ) -> Result<AffineGrad, OjasError> {
        let input = self.prep_bf16_keyed("linear_bias_backward.input", input)?;
        let weight = self.prep_bf16_keyed("linear_bias_backward.weight", weight)?;
        let bias = self.ensure_f32(bias)?;
        let grad_output = self.prep_bf16_keyed("linear_bias_backward.grad_output", grad_output)?;
        let grad = self
            .inner
            .linear_bias_backward(&input, &weight, &bias, &grad_output)?;
        Ok(AffineGrad {
            input: self.emit_bf16_keyed("linear_bias_backward.grad_input", grad.input)?,
            weight: self.keep_f32(grad.weight),
            bias: self.keep_f32(grad.bias),
        })
    }

    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let logits = self.ensure_f32(logits)?;
        self.inner
            .cross_entropy_mean_forward(&logits, targets, ignore_index)
    }

    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let logits = self.ensure_f32(logits)?;
        self.inner
            .cross_entropy_mean_backward(&logits, targets, ignore_index)
    }

    fn linear_cross_entropy_mean(
        &self,
        input: &Tensor,
        weight: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
        chunk: CeChunk,
        grads: CeGrads,
    ) -> Result<LinearCe, OjasError> {
        let input = self.prep_keyed("linear_cross_entropy_mean.input", input)?;
        let weight = self.prep_bf16_keyed("linear_cross_entropy_mean.weight", weight)?;
        let out = self.inner.linear_cross_entropy_mean(
            &input,
            &weight,
            targets,
            ignore_index,
            chunk,
            grads,
        )?;
        Ok(LinearCe {
            loss: out.loss,
            grad_input: match out.grad_input {
                Some(grad) => Some(self.emit_keyed("linear_cross_entropy_mean.grad_input", grad)?),
                None => None,
            },
            grad_weight: out.grad_weight.map(|grad| self.keep_f32(grad)),
        })
    }

    fn cached_attention_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let q = self.prep_keyed("cached_attention_forward.q", q)?;
        let k_cache = self.prep_keyed("cached_attention_forward.k_cache", k_cache)?;
        let v_cache = self.prep_keyed("cached_attention_forward.v_cache", v_cache)?;
        let out = self
            .inner
            .cached_attention_forward(&q, &k_cache, &v_cache, kv_len, window)?;
        self.emit_keyed("cached_attention_forward.output", out)
    }

    fn cached_attention_masked_forward(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor, OjasError> {
        let q = self.prep_keyed("cached_attention_masked_forward.q", q)?;
        let k_cache = self.prep_keyed("cached_attention_masked_forward.k_cache", k_cache)?;
        let v_cache = self.prep_keyed("cached_attention_masked_forward.v_cache", v_cache)?;
        let out = self
            .inner
            .cached_attention_masked_forward(&q, &k_cache, &v_cache, kv_len, window, mask)?;
        self.emit_keyed("cached_attention_masked_forward.output", out)
    }

    fn cached_attention_forward_with_bias(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
        bias: Option<&Tensor>,
        allow_neg_inf_bias: bool,
    ) -> Result<Tensor, OjasError> {
        let q = self.prep_keyed("cached_attention_forward.q", q)?;
        let k_cache = self.prep_keyed("cached_attention_forward.k_cache", k_cache)?;
        let v_cache = self.prep_keyed("cached_attention_forward.v_cache", v_cache)?;
        let bias = bias
            .map(|b| {
                if allow_neg_inf_bias {
                    Ok(Operand::Same(b))
                } else {
                    self.prep_keyed("attention_forward.bias", b)
                }
            })
            .transpose()?;
        let out = self.inner.cached_attention_forward_with_bias(
            &q,
            &k_cache,
            &v_cache,
            kv_len,
            window,
            bias.as_deref(),
            allow_neg_inf_bias,
        )?;
        self.emit_keyed("cached_attention_forward.output", out)
    }

    fn kv_cache_write(&self, cache: &mut Tensor, src: &Tensor, at: usize) -> Result<(), OjasError> {
        self.pass()?;
        let src = self.ensure_f32(src)?;
        self.inner.kv_cache_write(cache, &src, at)?;
        self.wrote(cache);
        Ok(())
    }

    fn paged_kv_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
        block_size: usize,
        page_dtype: crate::KvPageDType,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let src = self.ensure_f32(src)?;
        self.inner
            .paged_kv_write(cache_pool, &src, slot_mapping, block_size, page_dtype)?;
        self.wrote(cache_pool);
        Ok(())
    }

    fn paged_kv_attention_forward(
        &self,
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        block_tables: &Tensor,
        seq_lens: &Tensor,
        block_size: usize,
        page_dtype: crate::KvPageDType,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let q = self.prep_keyed("paged_kv_attention_forward.q", q)?;
        let out = self.inner.paged_kv_attention_forward(
            &q,
            k_pool,
            v_pool,
            block_tables,
            seq_lens,
            block_size,
            page_dtype,
            window,
        )?;
        self.emit_keyed("paged_kv_attention_forward.output", out)
    }

    /// Integer codes and bf16 parameters; the output is bf16 by construction: passed through,
    /// nothing rounded.
    fn dequant_affine_bf16(
        &self,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: crate::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.dequant_affine_bf16(packed, scales, biases, spec)
    }

    fn dequant_fp8_bf16(
        &self,
        data: &Tensor,
        scales: &Tensor,
        spec: crate::Fp8Spec,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        self.inner.dequant_fp8_bf16(data, scales, spec)
    }

    fn paged_kv_cache_write(
        &self,
        cache_pool: &mut Tensor,
        src: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let src = self.ensure_f32(src)?;
        self.inner
            .paged_kv_cache_write(cache_pool, &src, slot_mapping)?;
        self.wrote(cache_pool);
        Ok(())
    }

    fn paged_kv_copy_blocks(
        &self,
        cache_pool: &mut Tensor,
        block_mapping: &Tensor,
    ) -> Result<(), OjasError> {
        self.pass()?;
        self.inner.paged_kv_copy_blocks(cache_pool, block_mapping)?;
        self.wrote(cache_pool);
        Ok(())
    }

    fn paged_attention_forward(
        &self,
        q: &Tensor,
        k_pool: &Tensor,
        v_pool: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        query_offsets: &Tensor,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let q = self.prep_keyed("paged_attention_forward.q", q)?;
        let out = self.inner.paged_attention_forward(
            &q,
            k_pool,
            v_pool,
            block_tables,
            context_lens,
            query_offsets,
            window,
        )?;
        self.emit_keyed("paged_attention_forward.output", out)
    }

    /// Quantised linear forward: `input` rounds in a bf16 region as for [`Self::linear_forward`];
    /// integer codes and bf16 scale/bias parameters pass through unchanged; the output rounds and
    /// is bf16-tagged.
    fn linear_q_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: crate::AffineSpec,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_keyed("linear_q_forward.input", input)?;
        let out = self
            .inner
            .linear_q_forward(&input, packed, scales, biases, spec)?;
        self.emit_keyed("linear_q_forward.output", out)
    }

    /// Unified quantised linear forward: `input` rounds in a bf16 region as for
    /// [`Self::linear_forward`]; packed codes and scales/biases pass through unchanged.
    fn linear_quant_forward(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: Option<&Tensor>,
        biases: Option<&Tensor>,
        scheme: crate::QuantScheme,
        rows: usize,
        cols: usize,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_keyed("linear_quant_forward.input", input)?;
        let out = self
            .inner
            .linear_quant_forward(&input, packed, scales, biases, scheme, rows, cols)?;
        self.emit_keyed("linear_quant_forward.output", out)
    }

    /// Quantised linear backward-input: `input` and `grad_output` round in a bf16 region as for
    /// [`Self::linear_backward_input`]; integer codes and bf16 scale/bias parameters pass through
    /// unchanged; the gradient rounds and is bf16-tagged.
    fn linear_q_backward_input(
        &self,
        input: &Tensor,
        packed: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        spec: crate::AffineSpec,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let input = self.prep_keyed("linear_q_backward_input.input", input)?;
        let grad_output = self.prep_keyed("linear_q_backward_input.grad_output", grad_output)?;
        let grad_input = self.inner.linear_q_backward_input(
            &input,
            packed,
            scales,
            biases,
            spec,
            &grad_output,
        )?;
        self.emit_keyed("linear_q_backward_input.grad_input", grad_input)
    }

    fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.mse_loss_forward(&pred, &target)?;
        Ok(self.keep_f32(out))
    }

    fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.mse_loss_backward(&pred, &target)?;
        Ok(self.keep_f32(out))
    }

    fn l1_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.l1_loss_forward(&pred, &target)?;
        Ok(self.keep_f32(out))
    }

    fn l1_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.l1_loss_backward(&pred, &target)?;
        Ok(self.keep_f32(out))
    }

    fn huber_loss_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.huber_loss_forward(&pred, &target, delta)?;
        Ok(self.keep_f32(out))
    }

    fn huber_loss_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.huber_loss_backward(&pred, &target, delta)?;
        Ok(self.keep_f32(out))
    }

    fn matmul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let a = self.prep_keyed("matmul_forward.a", a)?;
        let b = self.prep_keyed("matmul_forward.b", b)?;
        let out = self.inner.matmul_forward(&a, &b)?;
        self.emit_keyed("matmul_forward.output", out)
    }

    fn matmul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let a = self.prep_keyed("matmul_backward.a", a)?;
        let b = self.prep_keyed("matmul_backward.b", b)?;
        let grad_output = self.prep_keyed("matmul_backward.grad_output", grad_output)?;
        let (ga, gb) = self.inner.matmul_backward(&a, &b, &grad_output)?;
        Ok((
            self.emit_keyed("matmul_backward.grad_a", ga)?,
            self.emit_keyed("matmul_backward.grad_b", gb)?,
        ))
    }

    fn bce_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.bce_loss_forward(&pred, &target)?;
        Ok(self.keep_f32(out))
    }

    fn bce_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.bce_loss_backward(&pred, &target)?;
        Ok(self.keep_f32(out))
    }

    fn bce_loss_with_opts_forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        opts: crate::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let pw = opts.pos_weight.map(|t| self.ensure_f32(t)).transpose()?;
        let w = opts.weight.map(|t| self.ensure_f32(t)).transpose()?;
        let m = opts.mask.map(|t| self.ensure_f32(t)).transpose()?;
        let opts_f32 = crate::BceOpts {
            reduction: opts.reduction,
            pos_weight: pw.as_deref(),
            weight: w.as_deref(),
            mask: m.as_deref(),
        };
        let out = self
            .inner
            .bce_loss_with_opts_forward(&pred, &target, opts_f32)?;
        Ok(self.keep_f32(out))
    }

    fn bce_loss_with_opts_backward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: crate::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let pred = self.ensure_f32(pred)?;
        let target = self.ensure_f32(target)?;
        let g = grad_output.map(|t| self.ensure_f32(t)).transpose()?;
        let pw = opts.pos_weight.map(|t| self.ensure_f32(t)).transpose()?;
        let w = opts.weight.map(|t| self.ensure_f32(t)).transpose()?;
        let m = opts.mask.map(|t| self.ensure_f32(t)).transpose()?;
        let opts_f32 = crate::BceOpts {
            reduction: opts.reduction,
            pos_weight: pw.as_deref(),
            weight: w.as_deref(),
            mask: m.as_deref(),
        };
        let out = self
            .inner
            .bce_loss_with_opts_backward(&pred, &target, g.as_deref(), opts_f32)?;
        Ok(self.keep_f32(out))
    }

    fn bce_with_logits_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let logits = self.ensure_f32(logits)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.bce_with_logits_forward(&logits, &target)?;
        Ok(self.keep_f32(out))
    }

    fn bce_with_logits_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let logits = self.ensure_f32(logits)?;
        let target = self.ensure_f32(target)?;
        let out = self.inner.bce_with_logits_backward(&logits, &target)?;
        Ok(self.keep_f32(out))
    }

    fn bce_with_logits_with_opts_forward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        opts: crate::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let logits = self.ensure_f32(logits)?;
        let target = self.ensure_f32(target)?;
        let pw = opts.pos_weight.map(|t| self.ensure_f32(t)).transpose()?;
        let w = opts.weight.map(|t| self.ensure_f32(t)).transpose()?;
        let m = opts.mask.map(|t| self.ensure_f32(t)).transpose()?;
        let opts_f32 = crate::BceOpts {
            reduction: opts.reduction,
            pos_weight: pw.as_deref(),
            weight: w.as_deref(),
            mask: m.as_deref(),
        };
        let out = self
            .inner
            .bce_with_logits_with_opts_forward(&logits, &target, opts_f32)?;
        Ok(self.keep_f32(out))
    }

    fn bce_with_logits_with_opts_backward(
        &self,
        logits: &Tensor,
        target: &Tensor,
        grad_output: Option<&Tensor>,
        opts: crate::BceOpts<'_>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let logits = self.ensure_f32(logits)?;
        let target = self.ensure_f32(target)?;
        let g = grad_output.map(|t| self.ensure_f32(t)).transpose()?;
        let pw = opts.pos_weight.map(|t| self.ensure_f32(t)).transpose()?;
        let w = opts.weight.map(|t| self.ensure_f32(t)).transpose()?;
        let m = opts.mask.map(|t| self.ensure_f32(t)).transpose()?;
        let opts_f32 = crate::BceOpts {
            reduction: opts.reduction,
            pos_weight: pw.as_deref(),
            weight: w.as_deref(),
            mask: m.as_deref(),
        };
        let out = self.inner.bce_with_logits_with_opts_backward(
            &logits,
            &target,
            g.as_deref(),
            opts_f32,
        )?;
        Ok(self.keep_f32(out))
    }

    fn log_sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let out = self.inner.log_sigmoid_forward(&input)?;
        Ok(self.keep_f32(out))
    }

    fn log_sigmoid_backward(
        &self,
        input: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let input = self.ensure_f32(input)?;
        let grad_output = self.ensure_f32(grad_output)?;
        let out = self.inner.log_sigmoid_backward(&input, &grad_output)?;
        Ok(self.keep_f32(out))
    }

    fn kl_div_forward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let log_probs = self.ensure_f32(log_probs)?;
        let targets = self.ensure_f32(targets)?;
        let out = self.inner.kl_div_forward(&log_probs, &targets)?;
        Ok(self.keep_f32(out))
    }

    fn kl_div_backward(&self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        self.pass()?;
        let log_probs = self.ensure_f32(log_probs)?;
        let targets = self.ensure_f32(targets)?;
        let out = self.inner.kl_div_backward(&log_probs, &targets)?;
        Ok(self.keep_f32(out))
    }

    fn nll_loss_forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let log_probs = self.ensure_f32(log_probs)?;
        let out = self
            .inner
            .nll_loss_forward(&log_probs, targets, ignore_index)?;
        Ok(self.keep_f32(out))
    }

    fn nll_loss_backward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.pass()?;
        let log_probs = self.ensure_f32(log_probs)?;
        let out = self
            .inner
            .nll_loss_backward(&log_probs, targets, ignore_index)?;
        Ok(self.keep_f32(out))
    }
}

impl<B: Backend> BackendOptim for Autocast<B> {
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        self.pass()?;
        let norm = self.inner.clip_grad_norm(grads, max_norm)?;
        for grad in grads.iter() {
            self.wrote(grad);
        }
        Ok(norm)
    }

    /// Outside a region, or for an operand not sharing a half-precision tag,
    /// the inner sum, recorded f32 (a trainer's micro-batch accumulators,
    /// which it adds with the region closed). Inside a region two gradients
    /// sharing the same half-precision tag add as
    /// [`crate::BackendFloat::residual_add_forward`] does here, the sum
    /// rounded: that is a tape's gradient fan-in, which composed that op until
    /// 2026-10-07 and keeps its bits.
    fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
        let on = self.region()?;
        let common = Self::common_half_tag(&[acc, grad]);
        let grad = self.ensure_f32(grad)?;
        if on && common.is_some() {
            let acc_f32 = self.ensure_f32(acc)?;
            crate::shapes::accumulate_grad_dims(&acc_f32, &grad)?;
            *acc = self.residual_add_forward(&acc_f32, &grad)?;
            return Ok(());
        }
        if let Some(p) = Self::half_tag(acc) {
            if acc.dtype() == p.dtype() {
                let widened = self.inner.to_f32(acc)?;
                widened.set_compute_tag(p.compute_tag());
                *acc = widened;
            }
        }
        self.inner.accumulate_grad(acc, &grad)?;
        self.wrote(acc);
        Ok(())
    }

    fn scale_grad(&self, grad: &mut Tensor, scale: f32) -> Result<(), OjasError> {
        self.pass()?;
        self.inner.scale_grad(grad, scale)?;
        self.wrote(grad);
        Ok(())
    }

    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let grad = self.ensure_f32(grad)?;
        self.inner
            .adamw_step(param, &grad, moment1, moment2, step, config)?;
        self.wrote(param);
        self.wrote(moment1);
        self.wrote(moment2);
        Ok(())
    }

    fn adamw_step_scaled(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamWConfig,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let grad = self.ensure_f32(grad)?;
        self.inner
            .adamw_step_scaled(param, &grad, moment1, moment2, step, config, grad_scale)?;
        self.wrote(param);
        self.wrote(moment1);
        self.wrote(moment2);
        Ok(())
    }

    fn adamw_step_batch(
        &self,
        entries: &mut [crate::AdamWBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.pass()?;
        self.inner.adamw_step_batch(entries, step, grad_scale)?;
        for e in entries.iter() {
            self.wrote(e.param);
            self.wrote(e.moment1);
            self.wrote(e.moment2);
        }
        Ok(())
    }

    fn adam_step_batch(
        &self,
        entries: &mut [AdamBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.pass()?;
        self.inner.adam_step_batch(entries, step, grad_scale)?;
        for e in entries.iter() {
            self.wrote(e.param);
            self.wrote(e.moment1);
            self.wrote(e.moment2);
        }
        Ok(())
    }

    fn rmsprop_step_batch(
        &self,
        entries: &mut [RMSpropBatchEntry<'_>],
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.pass()?;
        self.inner.rmsprop_step_batch(entries, grad_scale)?;
        for e in entries.iter() {
            self.wrote(e.param);
            self.wrote(e.square_avg);
        }
        Ok(())
    }

    fn adagrad_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        state_sum: &mut Tensor,
        step: u64,
        config: AdagradConfig,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let grad = self.ensure_f32(grad)?;
        self.inner
            .adagrad_step(param, &grad, state_sum, step, config)?;
        self.wrote(param);
        self.wrote(state_sum);
        Ok(())
    }

    fn adagrad_step_batch(
        &self,
        entries: &mut [AdagradBatchEntry<'_>],
        step: u64,
        grad_scale: f32,
    ) -> Result<(), OjasError> {
        self.pass()?;
        self.inner.adagrad_step_batch(entries, step, grad_scale)?;
        for e in entries.iter() {
            self.wrote(e.param);
            self.wrote(e.state_sum);
        }
        Ok(())
    }

    fn grad_scaler_unscale_check(
        &self,
        grads: &mut [Tensor],
        inv_scale: f32,
    ) -> Result<bool, OjasError> {
        self.pass()?;
        let ok = self.inner.grad_scaler_unscale_check(grads, inv_scale)?;
        for g in grads.iter() {
            self.wrote(g);
        }
        Ok(ok)
    }

    fn check_grads_finite(&self, grads: &[&Tensor], max_abs: Option<f32>) -> Result<(), OjasError> {
        self.pass()?;
        self.inner.check_grads_finite(grads, max_abs)
    }

    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        config: MuonNs5Config,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let grad = self.ensure_f32(grad)?;
        self.inner.muon_ns5_step(param, &grad, momentum, config)?;
        self.wrote(param);
        self.wrote(momentum);
        Ok(())
    }

    fn sgd_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        mut momentum_buf: Option<&mut Tensor>,
        step: u64,
        config: SgdConfig,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let grad = self.ensure_f32(grad)?;
        self.inner
            .sgd_step(param, &grad, momentum_buf.as_deref_mut(), step, config)?;
        self.wrote(param);
        if let Some(buf) = momentum_buf {
            self.wrote(buf);
        }
        Ok(())
    }

    fn adam_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        moment1: &mut Tensor,
        moment2: &mut Tensor,
        step: u64,
        config: AdamConfig,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let grad = self.ensure_f32(grad)?;
        self.inner
            .adam_step(param, &grad, moment1, moment2, step, config)?;
        self.wrote(param);
        self.wrote(moment1);
        self.wrote(moment2);
        Ok(())
    }

    fn rmsprop_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        square_avg: &mut Tensor,
        mut momentum_buf: Option<&mut Tensor>,
        mut grad_avg: Option<&mut Tensor>,
        config: RmspropConfig,
    ) -> Result<(), OjasError> {
        self.pass()?;
        let grad = self.ensure_f32(grad)?;
        self.inner.rmsprop_step(
            param,
            &grad,
            square_avg,
            momentum_buf.as_deref_mut(),
            grad_avg.as_deref_mut(),
            config,
        )?;
        self.wrote(param);
        self.wrote(square_avg);
        if let Some(buf) = momentum_buf {
            self.wrote(buf);
        }
        if let Some(ga) = grad_avg {
            self.wrote(ga);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Numerics;
    use crate::permute_output_shape;
    use crate::tensor::DeviceBuffer;
    use std::any::Any;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::AtomicU64;
    use std::sync::Barrier;

    const DIRTY: u32 = 0x3f80_0001;
    const ONE: u32 = 0x3f80_0000;

    struct Rec {
        budget: Budget,
        numerics: Numerics,
        casts: AtomicU64,
        linear_calls: AtomicU64,
        saving_calls: AtomicU64,
        saved_calls: AtomicU64,
        grad_bits: AtomicU32,
        seen_input: AtomicU32,
        seen_weight: AtomicU32,
        seen_bias: AtomicU32,
        seen_attn: AtomicU32,
        seen_k: AtomicU32,
        seen_lse: AtomicU32,
        scale_bits: AtomicU32,
        bf16_ops: bool,
        native_bf16: bool,
        native_f16: bool,
        validate_pointwise: bool,
        native_fp8: bool,
        backend_id: BackendId,
        fp8_cast_cap: bool,
        to_bf16_calls: AtomicU64,
        to_f16_calls: AtomicU64,
        cast_f16_calls: AtomicU64,
        to_fp8_scaled_calls: AtomicU64,
        scan_f32_grads_calls: AtomicU64,
        to_f32_calls: AtomicU64,
    }

    impl Clone for Rec {
        fn clone(&self) -> Self {
            Self {
                budget: self.budget.clone(),
                numerics: self.numerics,
                casts: AtomicU64::new(self.casts.load(Ordering::Relaxed)),
                linear_calls: AtomicU64::new(self.linear_calls.load(Ordering::Relaxed)),
                saving_calls: AtomicU64::new(self.saving_calls.load(Ordering::Relaxed)),
                saved_calls: AtomicU64::new(self.saved_calls.load(Ordering::Relaxed)),
                grad_bits: AtomicU32::new(self.grad_bits.load(Ordering::Relaxed)),
                seen_input: AtomicU32::new(self.seen_input.load(Ordering::Relaxed)),
                seen_weight: AtomicU32::new(self.seen_weight.load(Ordering::Relaxed)),
                seen_bias: AtomicU32::new(self.seen_bias.load(Ordering::Relaxed)),
                seen_attn: AtomicU32::new(self.seen_attn.load(Ordering::Relaxed)),
                seen_k: AtomicU32::new(self.seen_k.load(Ordering::Relaxed)),
                seen_lse: AtomicU32::new(self.seen_lse.load(Ordering::Relaxed)),
                scale_bits: AtomicU32::new(self.scale_bits.load(Ordering::Relaxed)),
                bf16_ops: self.bf16_ops,
                native_bf16: self.native_bf16,
                native_f16: self.native_f16,
                validate_pointwise: self.validate_pointwise,
                native_fp8: self.native_fp8,
                backend_id: self.backend_id,
                fp8_cast_cap: self.fp8_cast_cap,
                to_bf16_calls: AtomicU64::new(self.to_bf16_calls.load(Ordering::Relaxed)),
                to_f16_calls: AtomicU64::new(self.to_f16_calls.load(Ordering::Relaxed)),
                cast_f16_calls: AtomicU64::new(self.cast_f16_calls.load(Ordering::Relaxed)),
                to_fp8_scaled_calls: AtomicU64::new(
                    self.to_fp8_scaled_calls.load(Ordering::Relaxed),
                ),
                scan_f32_grads_calls: AtomicU64::new(
                    self.scan_f32_grads_calls.load(Ordering::Relaxed),
                ),
                to_f32_calls: AtomicU64::new(self.to_f32_calls.load(Ordering::Relaxed)),
            }
        }
    }

    impl Rec {
        fn new(budget: Budget) -> Self {
            Self {
                budget,
                numerics: Numerics::Exact,
                casts: AtomicU64::new(0),
                linear_calls: AtomicU64::new(0),
                saving_calls: AtomicU64::new(0),
                saved_calls: AtomicU64::new(0),
                grad_bits: AtomicU32::new(0),
                seen_input: AtomicU32::new(0),
                seen_weight: AtomicU32::new(0),
                seen_bias: AtomicU32::new(0),
                seen_attn: AtomicU32::new(0),
                seen_k: AtomicU32::new(0),
                seen_lse: AtomicU32::new(0),
                scale_bits: AtomicU32::new(0),
                bf16_ops: false,
                native_bf16: false,
                native_f16: false,
                validate_pointwise: false,
                native_fp8: false,
                backend_id: BackendId::Cpu,
                fp8_cast_cap: true,
                to_bf16_calls: AtomicU64::new(0),
                to_f16_calls: AtomicU64::new(0),
                cast_f16_calls: AtomicU64::new(0),
                to_fp8_scaled_calls: AtomicU64::new(0),
                scan_f32_grads_calls: AtomicU64::new(0),
                to_f32_calls: AtomicU64::new(0),
            }
        }

        /// Report [`crate::BackendCore::bf16_operands`], as the CPU and wgpu do. The
        /// recorded ops still read their operands as `F32`.
        fn taking_bf16(mut self) -> Self {
            self.bf16_ops = true;
            self
        }

        /// Report [`crate::BackendCore::native_bf16_compute`] (and `bf16_operands`).
        fn with_native_bf16_compute(mut self) -> Self {
            self.bf16_ops = true;
            self.native_bf16 = true;
            self
        }

        /// Report [`crate::BackendCore::native_f16_compute`].
        fn with_native_f16_compute(mut self) -> Self {
            self.native_f16 = true;
            self
        }

        /// Enforce the real `ojas-core::shapes` / `ojas-core::spatial`
        /// validators on all 16 pointwise, RoPE, and data-movement ops.
        fn validating_pointwise(mut self) -> Self {
            self.validate_pointwise = true;
            self
        }

        fn alloc_validated(&self, dtype: DType, shape: &[usize]) -> Result<Tensor, OjasError> {
            let n: usize = shape.iter().product();
            match dtype {
                DType::F32 => Tensor::from_f32(&vec![0.5; n], shape, &self.budget),
                DType::Bf16 => Tensor::from_bf16_bits(&vec![0x3f00; n], shape, &self.budget),
                DType::F16 => Tensor::from_f16_bits(&vec![0x3800; n], shape, &self.budget),
                other => Err(OjasError::Dtype {
                    op: "Rec::alloc_validated",
                    expected: DType::F32,
                    got: other,
                }),
            }
        }

        /// Report [`crate::BackendCore::native_fp8_compute`].
        fn with_native_fp8_compute(mut self) -> Self {
            self.native_fp8 = true;
            self
        }

        fn with_backend_id(mut self, id: BackendId) -> Self {
            self.backend_id = id;
            self
        }

        fn without_fp8_cast_capability(mut self) -> Self {
            self.fp8_cast_cap = false;
            self
        }

        fn with_numerics(mut self, numerics: Numerics) -> Self {
            self.numerics = numerics;
            self
        }
    }

    fn first_bits(tensor: &Tensor) -> u32 {
        if tensor.dtype() == DType::Bf16 {
            return tensor
                .bf16_slice()
                .ok()
                .and_then(|values| values.first().copied())
                .map(|b| bf16_to_f32(b).to_bits())
                .unwrap_or(0);
        }
        if tensor.dtype() == DType::F16 {
            return tensor
                .f16_slice()
                .ok()
                .and_then(|values| values.first().copied())
                .map(|b| f16_to_f32(b).to_bits())
                .unwrap_or(0);
        }
        if tensor.dtype() == DType::Fp8E4M3 {
            return tensor
                .fp8_slice()
                .ok()
                .and_then(|values| values.first().copied())
                .map(|b| crate::fp8_e4m3_to_f32(b).to_bits())
                .unwrap_or(0);
        }
        tensor
            .f32_slice()
            .ok()
            .and_then(|values| values.first().copied())
            .map(f32::to_bits)
            .unwrap_or(0)
    }

    fn note(slot: &AtomicU32, tensor: &Tensor) {
        slot.store(first_bits(tensor), Ordering::Relaxed);
    }

    fn finite(op: &'static str, tensor: &Tensor) -> Result<(), OjasError> {
        if tensor.dtype() == DType::Bf16 {
            let values = tensor.bf16_slice()?;
            if values.iter().any(|&b| !bf16_to_f32(b).is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            return Ok(());
        }
        if tensor.dtype() == DType::F16 {
            let values = tensor.f16_slice()?;
            if values.iter().any(|&b| !f16_to_f32(b).is_finite()) {
                return Err(OjasError::NonFinite { op });
            }
            return Ok(());
        }
        if tensor.dtype() == DType::Fp8E4M3 {
            let values = tensor.fp8_slice()?;
            if values.iter().any(|&b| !crate::fp8_e4m3_is_finite(b)) {
                return Err(OjasError::NonFinite { op });
            }
            return Ok(());
        }
        let values = tensor.f32_slice()?;
        if values.iter().any(|value| !value.is_finite()) {
            Err(OjasError::NonFinite { op })
        } else {
            Ok(())
        }
    }

    fn dirty(budget: &Budget, shape: &[usize]) -> Result<Tensor, OjasError> {
        let n = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim));
        let Some(n) = n else {
            return Err(OjasError::OutOfRange {
                op: "rec",
                detail: "shape product overflow".into(),
            });
        };
        Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], shape, budget)
    }

    fn sigmoid(x: f32) -> f32 {
        if x >= 0.0 {
            let z = (-x).exp();
            1.0 / (1.0 + z)
        } else {
            let z = x.exp();
            z / (1.0 + z)
        }
    }

    impl BackendCore for Rec {
        fn id(&self) -> BackendId {
            self.backend_id
        }

        fn budget(&self) -> &Budget {
            &self.budget
        }

        fn numerics(&self) -> Numerics {
            self.numerics
        }

        fn capabilities(&self) -> crate::backend::BackendCapabilities {
            if self.fp8_cast_cap {
                crate::backend::BackendCapabilities {
                    supported_ops: &["cast_fp8_e4m3"],
                    exact_ops: &[],
                    supported_dtypes: &[DType::F32, DType::Bf16, DType::F16],
                    subnormals: crate::backend::SubnormalMode::Preserve,
                }
            } else {
                crate::backend::BackendCapabilities::empty()
            }
        }

        fn scan_f32_grads(
            &self,
            tensors: &[&Tensor],
            norm: bool,
        ) -> Result<Vec<crate::GradScanSummary>, OjasError> {
            self.scan_f32_grads_calls.fetch_add(1, Ordering::Relaxed);
            crate::lend::scan_f32_grads_by_lend(self, tensors, norm)
        }

        fn bf16_operands(&self) -> bool {
            self.bf16_ops
        }

        fn native_bf16_compute(&self) -> bool {
            self.native_bf16
        }

        fn native_f16_compute(&self) -> bool {
            self.native_f16
        }

        fn native_fp8_compute(&self) -> bool {
            self.native_fp8
        }

        fn to_fp8_e4m3_scaled(&self, _key: &str, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.to_fp8_scaled_calls.fetch_add(1, Ordering::Relaxed);
            let bits: Vec<u8> = tensor
                .f32_slice()?
                .iter()
                .map(|&v| crate::f32_to_fp8_e4m3(v))
                .collect();
            Tensor::from_fp8_bits(&bits, tensor.shape(), self.budget())
        }

        fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.to_bf16_calls.fetch_add(1, Ordering::Relaxed);
            let bits: Vec<u16> = tensor
                .f32_slice()?
                .iter()
                .map(|&v| f32_to_bf16(v))
                .collect();
            Tensor::from_bf16_bits(&bits, tensor.shape(), self.budget())
        }

        fn to_f16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.to_f16_calls.fetch_add(1, Ordering::Relaxed);
            let bits: Vec<u16> = tensor.f32_slice()?.iter().map(|&v| f32_to_f16(v)).collect();
            Tensor::from_f16(&bits, tensor.shape(), self.budget())
        }

        fn cast_f16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.cast_f16_calls.fetch_add(1, Ordering::Relaxed);
            let rounded: Vec<f32> = tensor
                .f32_slice()?
                .iter()
                .map(|&v| round_f32_to_f16(v))
                .collect();
            Tensor::from_f32(&rounded, tensor.shape(), self.budget())
        }

        fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            self.to_f32_calls.fetch_add(1, Ordering::Relaxed);
            let values: Vec<f32> = match tensor.dtype() {
                DType::Bf16 => tensor
                    .bf16_slice()?
                    .iter()
                    .map(|&b| bf16_to_f32(b))
                    .collect(),
                DType::F16 => tensor.f16_slice()?.iter().map(|&b| f16_to_f32(b)).collect(),
                DType::Fp8E4M3 => tensor
                    .fp8_slice()?
                    .iter()
                    .map(|&b| crate::fp8_e4m3_to_f32(b))
                    .collect(),
                other => {
                    return Err(OjasError::Dtype {
                        op: "to_f32",
                        expected: DType::Bf16,
                        got: other,
                    });
                }
            };
            Tensor::from_f32(&values, tensor.shape(), self.budget())
        }

        fn cast_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
            const OP: &str = "cast_bf16";
            if tensor.dtype() != DType::F32 {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got: tensor.dtype(),
                });
            }
            if tensor.device().is_some() {
                return Err(OjasError::Unsupported {
                    op: OP,
                    detail: "recording backend does not download a device tensor".into(),
                });
            }
            self.casts.fetch_add(1, Ordering::Relaxed);
            let src = tensor.f32_slice()?;
            let mut out = Tensor::zeros(tensor.shape(), DType::F32, self.budget())?;
            {
                let dst = out.f32_slice_mut()?;
                for (dst, src) in dst.iter_mut().zip(src.iter()) {
                    *dst = round_f32_to_bf16(*src);
                }
            }
            Ok(out)
        }
    }

    impl BackendFloat for Rec {
        fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                let out_shape = crate::shapes::permute_dims(input, dims)?;
                return self.alloc_validated(input.dtype(), &out_shape);
            }
            const OP: &str = "permute";
            let out_shape = permute_output_shape(OP, input.shape(), dims)?;
            let src = read_f32_or_bf16(input)?;
            let mut out = vec![0.0f32; src.len()];
            let rank = input.shape().len();
            if src.is_empty() {
                return write_like(input.dtype(), &out, &out_shape, self.budget());
            }
            let mut in_strides = vec![1usize; rank];
            for axis in (0..rank.saturating_sub(1)).rev() {
                in_strides[axis] = in_strides[axis + 1].saturating_mul(input.shape()[axis + 1]);
            }
            let mut coord = vec![0usize; rank];
            for dest in out.iter_mut() {
                let mut src_index = 0usize;
                for axis in 0..rank {
                    src_index += coord[axis] * in_strides[dims[axis]];
                }
                *dest = src[src_index];
                for axis in (0..rank).rev() {
                    coord[axis] += 1;
                    if coord[axis] < out_shape[axis] {
                        break;
                    }
                    coord[axis] = 0;
                }
            }
            write_like(input.dtype(), &out, &out_shape, self.budget())
        }

        fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            let x = read_f32_or_bf16(input)?;
            let y: Vec<f32> = x.iter().map(|value| value * sigmoid(*value)).collect();
            write_like(input.dtype(), &y, input.shape(), self.budget())
        }

        fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::silu_backward_dims(input, grad_output)?;
                return self.alloc_validated(input.dtype(), input.shape());
            }
            let x = read_f32_or_bf16(input)?;
            let g = read_f32_or_bf16(grad_output)?;
            if x.len() != g.len() {
                return Err(OjasError::Shape {
                    op: "silu_backward",
                    detail: "input and grad differ".into(),
                });
            }
            let y: Vec<f32> = x
                .iter()
                .zip(g.iter())
                .map(|(value, grad)| {
                    let s = sigmoid(*value);
                    grad * s * (1.0 + value * (1.0 - s))
                })
                .collect();
            write_like(input.dtype(), &y, input.shape(), self.budget())
        }

        fn mul_forward(&self, left: &Tensor, right: &Tensor) -> Result<Tensor, OjasError> {
            let a = read_f32_or_bf16(left)?;
            let b = read_f32_or_bf16(right)?;
            if left.shape() != right.shape() {
                return Err(OjasError::Shape {
                    op: "mul_forward",
                    detail: "operands differ".into(),
                });
            }
            let y: Vec<f32> = a.iter().zip(b.iter()).map(|(a, b)| a * b).collect();
            write_like(left.dtype(), &y, left.shape(), self.budget())
        }

        fn mul_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            let av = read_f32_or_bf16(a)?;
            let bv = read_f32_or_bf16(b)?;
            let g = read_f32_or_bf16(grad_output)?;
            if av.len() != bv.len() || av.len() != g.len() {
                return Err(OjasError::Shape {
                    op: "mul_backward",
                    detail: "operands differ".into(),
                });
            }
            let ga: Vec<f32> = g.iter().zip(bv.iter()).map(|(grad, b)| grad * b).collect();
            let gb: Vec<f32> = g.iter().zip(av.iter()).map(|(grad, a)| grad * a).collect();
            Ok((
                write_like(a.dtype(), &ga, a.shape(), self.budget())?,
                write_like(b.dtype(), &gb, b.shape(), self.budget())?,
            ))
        }

        fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
            let a = read_f32_or_bf16(x)?;
            let b = read_f32_or_bf16(y)?;
            if x.shape() != y.shape() {
                return Err(OjasError::Shape {
                    op: "residual_add_forward",
                    detail: "shapes differ".into(),
                });
            }
            let sum: Vec<f32> = a.iter().zip(b.iter()).map(|(a, b)| a + b).collect();
            write_like(x.dtype(), &sum, x.shape(), self.budget())
        }

        fn residual_add_backward(
            &self,
            x: &Tensor,
            y: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            if x.shape() != y.shape() || x.shape() != grad_output.shape() {
                return Err(OjasError::Shape {
                    op: "residual_add_backward",
                    detail: "shapes differ".into(),
                });
            }
            let g = read_f32_or_bf16(grad_output)?;
            Ok((
                write_like(x.dtype(), &g, x.shape(), self.budget())?,
                write_like(y.dtype(), &g, y.shape(), self.budget())?,
            ))
        }
        fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                let dims = crate::shapes::concat_dims(inputs, axis)?;
                return self.alloc_validated(inputs[0].dtype(), &dims.out_shape);
            }
            let mut vals = Vec::new();
            for t in inputs {
                vals.extend(read_f32_or_bf16(t)?);
            }
            let dtype = inputs.first().map_or(DType::F32, |t| t.dtype());
            let n = vals.len();
            write_like(dtype, &vals, &[n], self.budget())
        }

        fn slice(
            &self,
            input: &Tensor,
            axis: usize,
            start: usize,
            len: usize,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                let d = crate::shapes::slice_dims(input, axis, start, len)?;
                return self.alloc_validated(input.dtype(), &d.out_shape);
            }
            let d = crate::shapes::slice_dims(input, axis, start, len)?;
            let vals = read_f32_or_bf16(input)?;
            let n: usize = d.out_shape.iter().product();
            write_like(input.dtype(), &vals[..n], &d.out_shape, self.budget())
        }

        fn slice_backward(
            &self,
            grad_output: &Tensor,
            in_shape: &[usize],
            axis: usize,
            start: usize,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::slice_backward_dims(grad_output, in_shape, axis, start)?;
                return self.alloc_validated(grad_output.dtype(), in_shape);
            }
            let d = crate::shapes::slice_backward_dims(grad_output, in_shape, axis, start)?;
            let _ = read_f32_or_bf16(grad_output)?;
            let n: usize = d.out_shape.iter().product();
            write_like(
                grad_output.dtype(),
                &vec![0.0; n],
                &d.out_shape,
                self.budget(),
            )
        }

        fn gelu_erf_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::gelu_erf_backward_dims(input, grad_output)?;
                return self.alloc_validated(input.dtype(), input.shape());
            }
            let _ = read_f32_or_bf16(input)?;
            let g = read_f32_or_bf16(grad_output)?;
            write_like(input.dtype(), &g, input.shape(), self.budget())
        }

        fn gelu_tanh_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::gelu_tanh_backward_dims(input, grad_output)?;
                return self.alloc_validated(input.dtype(), input.shape());
            }
            let _ = read_f32_or_bf16(input)?;
            let g = read_f32_or_bf16(grad_output)?;
            write_like(input.dtype(), &g, input.shape(), self.budget())
        }

        fn relu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::relu_backward_dims(input, grad_output)?;
                return self.alloc_validated(input.dtype(), input.shape());
            }
            let _ = read_f32_or_bf16(input)?;
            let g = read_f32_or_bf16(grad_output)?;
            write_like(input.dtype(), &g, input.shape(), self.budget())
        }

        fn sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("sigmoid_forward", &[input], input.shape(), self.budget())
        }

        fn sigmoid_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "sigmoid_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn tanh_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("tanh_forward", &[input], input.shape(), self.budget())
        }

        fn tanh_backward(
            &self,
            output: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "tanh_backward",
                &[output, grad_output],
                output.shape(),
                self.budget(),
            )
        }

        fn reduce_sum(&self, input: &Tensor, _axis: usize) -> Result<Tensor, OjasError> {
            f32_mix_out("reduce_sum", &[input], &[1], self.budget())
        }

        fn reduce_sum_backward(
            &self,
            grad_output: &Tensor,
            in_shape: &[usize],
            _axis: usize,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "reduce_sum_backward",
                &[grad_output],
                in_shape,
                self.budget(),
            )
        }

        fn reduce_mean(&self, input: &Tensor, _axis: usize) -> Result<Tensor, OjasError> {
            f32_mix_out("reduce_mean", &[input], &[1], self.budget())
        }

        fn reduce_mean_backward(
            &self,
            grad_output: &Tensor,
            in_shape: &[usize],
            _axis: usize,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "reduce_mean_backward",
                &[grad_output],
                in_shape,
                self.budget(),
            )
        }

        fn broadcast_add_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("broadcast_add_forward", &[a, b], a.shape(), self.budget())
        }

        fn broadcast_add_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "broadcast_add_backward",
                    &[a, b, grad_output],
                    a.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "broadcast_add_backward",
                    &[b, a, grad_output],
                    b.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn broadcast_mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("broadcast_mul_forward", &[a, b], a.shape(), self.budget())
        }

        fn broadcast_mul_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "broadcast_mul_backward",
                    &[a, b, grad_output],
                    a.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "broadcast_mul_backward",
                    &[b, a, grad_output],
                    b.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn scale_forward(&self, input: &Tensor, _scale: f32) -> Result<Tensor, OjasError> {
            f32_mix_out("scale_forward", &[input], input.shape(), self.budget())
        }

        fn softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("softmax_forward", &[input], input.shape(), self.budget())
        }

        fn softmax_backward(
            &self,
            output: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "softmax_backward",
                &[output, grad_output],
                output.shape(),
                self.budget(),
            )
        }

        fn seq_mean_forward(&self, x: &Tensor, _key_lens: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("seq_mean_forward", &[x], x.shape(), self.budget())
        }

        fn seq_mean_backward(
            &self,
            x: &Tensor,
            _key_lens: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "seq_mean_backward",
                &[x, grad_output],
                x.shape(),
                self.budget(),
            )
        }

        fn l2_normalize_forward(&self, x: &Tensor, _eps: f32) -> Result<Tensor, OjasError> {
            f32_mix_out("l2_normalize_forward", &[x], x.shape(), self.budget())
        }

        fn l2_normalize_backward(
            &self,
            x: &Tensor,
            grad_output: &Tensor,
            _eps: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "l2_normalize_backward",
                &[x, grad_output],
                x.shape(),
                self.budget(),
            )
        }

        fn sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("sub_forward", &[a, b], a.shape(), self.budget())
        }

        fn sub_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "sub_backward",
                    &[a, b, grad_output],
                    a.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "sub_backward",
                    &[b, a, grad_output],
                    b.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("div_forward", &[a, b], a.shape(), self.budget())
        }

        fn div_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "div_backward",
                    &[a, b, grad_output],
                    a.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "div_backward",
                    &[b, a, grad_output],
                    b.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn pow_forward(&self, input: &Tensor, _exponent: f32) -> Result<Tensor, OjasError> {
            f32_mix_out("pow_forward", &[input], input.shape(), self.budget())
        }

        fn pow_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
            _exponent: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "pow_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn sqrt_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("sqrt_forward", &[input], input.shape(), self.budget())
        }

        fn sqrt_backward(
            &self,
            output: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "sqrt_backward",
                &[output, grad_output],
                output.shape(),
                self.budget(),
            )
        }

        fn exp_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("exp_forward", &[input], input.shape(), self.budget())
        }

        fn exp_backward(&self, output: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "exp_backward",
                &[output, grad_output],
                output.shape(),
                self.budget(),
            )
        }

        fn log_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("log_forward", &[input], input.shape(), self.budget())
        }

        fn log_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "log_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn dropout_forward(
            &self,
            input: &Tensor,
            _p: f32,
            _seed: u64,
            _stream: u64,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out("dropout_forward", &[input], input.shape(), self.budget())?,
                f32_mix_out("dropout_forward", &[input], input.shape(), self.budget())?,
            ))
        }

        fn dropout_backward(
            &self,
            mask: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "dropout_backward",
                &[mask, grad_output],
                mask.shape(),
                self.budget(),
            )
        }

        fn broadcast_sub_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("broadcast_sub_forward", &[a, b], a.shape(), self.budget())
        }

        fn broadcast_sub_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "broadcast_sub_backward",
                    &[a, b, grad_output],
                    a.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "broadcast_sub_backward",
                    &[b, a, grad_output],
                    b.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn broadcast_div_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("broadcast_div_forward", &[a, b], a.shape(), self.budget())
        }

        fn broadcast_div_backward(
            &self,
            a: &Tensor,
            b: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "broadcast_div_backward",
                    &[a, b, grad_output],
                    a.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "broadcast_div_backward",
                    &[b, a, grad_output],
                    b.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn abs_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("abs_forward", &[input], input.shape(), self.budget())
        }

        fn abs_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "abs_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn neg_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("neg_forward", &[input], input.shape(), self.budget())
        }

        fn neg_backward(&self, grad_output: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "neg_backward",
                &[grad_output],
                grad_output.shape(),
                self.budget(),
            )
        }

        fn clamp_forward(&self, input: &Tensor, _min: f32, _max: f32) -> Result<Tensor, OjasError> {
            f32_mix_out("clamp_forward", &[input], input.shape(), self.budget())
        }

        fn clamp_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
            _min: f32,
            _max: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "clamp_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn reduce_max(&self, input: &Tensor, _axis: usize) -> Result<Tensor, OjasError> {
            f32_mix_out("reduce_max", &[input], &[1], self.budget())
        }

        fn reduce_max_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
            _axis: usize,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "reduce_max_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn reduce_min(&self, input: &Tensor, _axis: usize) -> Result<Tensor, OjasError> {
            f32_mix_out("reduce_min", &[input], &[1], self.budget())
        }

        fn reduce_min_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
            _axis: usize,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "reduce_min_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn log_softmax_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "log_softmax_forward",
                &[input],
                input.shape(),
                self.budget(),
            )
        }

        fn log_softmax_backward(
            &self,
            output: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "log_softmax_backward",
                &[output, grad_output],
                output.shape(),
                self.budget(),
            )
        }

        fn softplus_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("softplus_forward", &[input], input.shape(), self.budget())
        }

        fn softplus_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "softplus_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn sequence_log_probs_forward(
            &self,
            logits: &Tensor,
            _targets: &Tensor,
            _ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out("sequence_log_probs_forward", &[logits], &[1], self.budget())
        }

        fn sequence_log_probs_backward(
            &self,
            logits: &Tensor,
            _targets: &Tensor,
            grad_output: &Tensor,
            _ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "sequence_log_probs_backward",
                &[logits, grad_output],
                logits.shape(),
                self.budget(),
            )
        }
    }

    impl BackendInt for Rec {
        fn argmax_rows(&self, x: &Tensor) -> Result<Tensor, OjasError> {
            let _ = require_f32("argmax_rows", x)?;
            Tensor::from_u32(&[0], &[1], self.budget())
        }

        fn topk_rows(&self, x: &Tensor, _k: usize) -> Result<(Tensor, Tensor), OjasError> {
            let vals = f32_mix_out("topk_rows", &[x], &[1], self.budget())?;
            let idx = Tensor::from_u32(&[0], &[1], self.budget())?;
            Ok((vals, idx))
        }
    }

    impl BackendModule for Rec {
        fn swiglu_forward(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::swiglu_forward_dims(gate, up)?;
                return self.alloc_validated(gate.dtype(), gate.shape());
            }
            let g = read_f32_or_bf16(gate)?;
            let u = read_f32_or_bf16(up)?;
            let vals: Vec<f32> = g.iter().zip(u.iter()).map(|(a, b)| a * b).collect();
            write_like(gate.dtype(), &vals, gate.shape(), self.budget())
        }

        fn swiglu_backward(
            &self,
            gate: &Tensor,
            up: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            if self.validate_pointwise {
                crate::shapes::swiglu_backward_dims(gate, up, grad_output)?;
                return Ok((
                    self.alloc_validated(gate.dtype(), gate.shape())?,
                    self.alloc_validated(up.dtype(), up.shape())?,
                ));
            }
            let _ = read_f32_or_bf16(gate)?;
            let _ = read_f32_or_bf16(up)?;
            let g = read_f32_or_bf16(grad_output)?;
            Ok((
                write_like(gate.dtype(), &g, gate.shape(), self.budget())?,
                write_like(up.dtype(), &g, up.shape(), self.budget())?,
            ))
        }

        fn embedding_forward(
            &self,
            table: &Tensor,
            token_ids: &Tensor,
        ) -> Result<Tensor, OjasError> {
            const OP: &str = "embedding_forward";
            if table.dtype() != DType::F32 {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::F32,
                    got: table.dtype(),
                });
            }
            if token_ids.dtype() != DType::U32 {
                return Err(OjasError::Dtype {
                    op: OP,
                    expected: DType::U32,
                    got: token_ids.dtype(),
                });
            }
            let rows = table.f32_slice()?;
            let ids = token_ids.u32_slice()?;
            let width = *table.shape().last().unwrap_or(&0);
            if width == 0 || rows.len() % width != 0 {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: "embedding table has no rows".into(),
                });
            }
            let vocab = rows.len() / width;
            let mut data = vec![0.0f32; ids.len() * width];
            for (row, &id) in ids.iter().enumerate() {
                let id = id as usize;
                if id >= vocab {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!("token id {id} outside vocab {vocab}"),
                    });
                }
                data[row * width..(row + 1) * width]
                    .copy_from_slice(&rows[id * width..(id + 1) * width]);
            }
            let mut shape = token_ids.shape().to_vec();
            shape.push(width);
            Tensor::from_f32(&data, &shape, self.budget())
        }

        fn embedding_backward(
            &self,
            table: &Tensor,
            _token_ids: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            let _ = require_f32("embedding_backward", grad_output)?;
            f32_mix_out(
                "embedding_backward",
                &[grad_output],
                table.shape(),
                self.budget(),
            )
        }

        fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
            const OP: &str = "linear_forward";
            self.linear_calls.fetch_add(1, Ordering::Relaxed);
            note(&self.seen_input, input);
            note(&self.seen_weight, weight);
            finite(OP, input)?;
            finite(OP, weight)?;
            dirty(self.budget(), input.shape())
        }

        fn linear_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            const OP: &str = "linear_backward";
            note(&self.seen_input, input);
            finite(OP, input)?;
            finite(OP, weight)?;
            finite(OP, grad_output)?;
            Ok((
                dirty(self.budget(), input.shape())?,
                dirty(self.budget(), weight.shape())?,
            ))
        }

        fn rms_norm_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            eps: f32,
        ) -> Result<Tensor, OjasError> {
            const OP: &str = "rms_norm_forward";
            let x = input.f32_slice()?;
            let w = weight.f32_slice()?;
            let cols = w.len();
            if cols == 0 || x.len() % cols != 0 {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: "rms weight does not match the last axis".into(),
                });
            }
            let mut y = vec![0.0f32; x.len()];
            let rows = x.len() / cols;
            for row in 0..rows {
                let sl = &x[row * cols..(row + 1) * cols];
                let mut sum = 0.0f32;
                for value in sl {
                    sum += value * value;
                }
                let inv = 1.0 / (sum / cols as f32 + eps).sqrt();
                for col in 0..cols {
                    y[row * cols + col] = sl[col] * inv * w[col];
                }
            }
            Tensor::from_f32(&y, input.shape(), self.budget())
        }

        fn rms_norm_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            grad_output: &Tensor,
            _eps: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "rms_norm_backward",
                    &[input, weight, grad_output],
                    input.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "rms_norm_backward",
                    &[weight, input, grad_output],
                    weight.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn rms_qk_norm_forward(
            &self,
            q: &Tensor,
            k: &Tensor,
            q_weight: &Tensor,
            k_weight: &Tensor,
            _eps: f32,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "rms_qk_norm_forward",
                    &[q, q_weight],
                    q.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "rms_qk_norm_forward",
                    &[k, k_weight],
                    k.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn rms_qk_norm_backward(
            &self,
            q: &Tensor,
            k: &Tensor,
            q_weight: &Tensor,
            k_weight: &Tensor,
            grad_q: &Tensor,
            grad_k: &Tensor,
            _eps: f32,
        ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "rms_qk_norm_backward",
                    &[q, q_weight, grad_q],
                    q.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "rms_qk_norm_backward",
                    &[k, k_weight, grad_k],
                    k.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "rms_qk_norm_backward",
                    &[q_weight, q, grad_q],
                    q_weight.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "rms_qk_norm_backward",
                    &[k_weight, k, grad_k],
                    k_weight.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn rms_qkv_norm_forward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            q_weight: Option<&Tensor>,
            k_weight: Option<&Tensor>,
            _eps: f32,
        ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
            let mut inputs = vec![q, k, v];
            if let Some(qw) = q_weight {
                inputs.push(qw);
            }
            if let Some(kw) = k_weight {
                inputs.push(kw);
            }
            Ok((
                f32_mix_out("rms_qkv_norm_forward", &inputs, q.shape(), self.budget())?,
                f32_mix_out("rms_qkv_norm_forward", &inputs, k.shape(), self.budget())?,
                f32_mix_out("rms_qkv_norm_forward", &inputs, v.shape(), self.budget())?,
            ))
        }

        fn rope_half_split_forward(
            &self,
            x: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::rope_half_split_forward_dims(x, cos, sin)?;
                return self.alloc_validated(x.dtype(), x.shape());
            }
            let y = rope_apply(x, cos, sin, false)?;
            write_like(x.dtype(), &y, x.shape(), self.budget())
        }

        fn rope_half_split_backward(
            &self,
            grad_output: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::rope_half_split_backward_dims(grad_output, cos, sin)?;
                return self.alloc_validated(grad_output.dtype(), grad_output.shape());
            }
            let y = rope_apply(grad_output, cos, sin, true)?;
            write_like(grad_output.dtype(), &y, grad_output.shape(), self.budget())
        }

        fn rope_partial_forward(
            &self,
            x: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::rope_partial_forward_dims(x, cos, sin)?;
                return self.alloc_validated(x.dtype(), x.shape());
            }
            let y = rope_apply(x, cos, sin, false)?;
            write_like(x.dtype(), &y, x.shape(), self.budget())
        }

        fn rope_partial_backward(
            &self,
            grad_output: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::shapes::rope_partial_backward_dims(grad_output, cos, sin)?;
                return self.alloc_validated(grad_output.dtype(), grad_output.shape());
            }
            let y = rope_apply(grad_output, cos, sin, true)?;
            write_like(grad_output.dtype(), &y, grad_output.shape(), self.budget())
        }

        fn attention_forward_saving(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            opts: AttentionOpts<'_>,
        ) -> Result<(Tensor, Tensor), OjasError> {
            const OP: &str = "attention_forward_saving";
            note(&self.seen_input, q);
            note(&self.seen_k, k);
            finite(OP, q)?;
            finite(OP, k)?;
            finite(OP, v)?;
            if let Some(bias) = opts.bias {
                finite(OP, bias)?;
            }
            let rows = &q.shape()[..q.shape().len().saturating_sub(1)];
            Ok((
                dirty(self.budget(), q.shape())?,
                dirty(self.budget(), rows)?,
            ))
        }

        fn attention_backward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            output: &Tensor,
            lse: &Tensor,
            grad_output: &Tensor,
            opts: AttentionOpts<'_>,
            bias_grad: bool,
        ) -> Result<AttentionGrad, OjasError> {
            const OP: &str = "attention_backward";
            note(&self.seen_lse, lse);
            finite(OP, q)?;
            finite(OP, k)?;
            finite(OP, v)?;
            finite(OP, output)?;
            finite(OP, grad_output)?;
            if let Some(bias) = opts.bias {
                finite(OP, bias)?;
            }
            Ok(AttentionGrad {
                q: dirty(self.budget(), q.shape())?,
                k: dirty(self.budget(), k.shape())?,
                v: dirty(self.budget(), v.shape())?,
                bias: if bias_grad {
                    opts.bias
                        .map(|b| dirty(self.budget(), b.shape()))
                        .transpose()?
                } else {
                    None
                },
            })
        }

        fn causal_sdpa_forward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            _: Option<usize>,
        ) -> Result<(Tensor, Tensor), OjasError> {
            const OP: &str = "causal_sdpa_forward";
            note(&self.seen_input, q);
            note(&self.seen_k, k);
            finite(OP, q)?;
            finite(OP, k)?;
            finite(OP, v)?;
            let rows = &q.shape()[..q.shape().len().saturating_sub(1)];
            Ok((
                dirty(self.budget(), q.shape())?,
                dirty(self.budget(), rows)?,
            ))
        }

        fn causal_sdpa_backward(
            &self,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            output: &Tensor,
            lse: &Tensor,
            grad_output: &Tensor,
            _: Option<usize>,
        ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
            const OP: &str = "causal_sdpa_backward";
            note(&self.seen_lse, lse);
            finite(OP, q)?;
            finite(OP, k)?;
            finite(OP, v)?;
            finite(OP, output)?;
            finite(OP, grad_output)?;
            Ok((
                dirty(self.budget(), q.shape())?,
                dirty(self.budget(), k.shape())?,
                dirty(self.budget(), v.shape())?,
            ))
        }

        fn per_head_sigmoid_gate_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            attn_out: &Tensor,
        ) -> Result<Tensor, OjasError> {
            const OP: &str = "per_head_sigmoid_gate_forward";
            let _ = (
                input.f32_slice()?,
                weight.f32_slice()?,
                bias.f32_slice()?,
                attn_out.f32_slice()?,
            );
            note(&self.seen_input, input);
            note(&self.seen_weight, weight);
            note(&self.seen_bias, bias);
            note(&self.seen_attn, attn_out);
            finite(OP, input)?;
            finite(OP, weight)?;
            finite(OP, bias)?;
            finite(OP, attn_out)?;
            dirty(self.budget(), attn_out.shape())
        }

        fn per_head_sigmoid_gate_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            attn_out: &Tensor,
            grad_output: &Tensor,
        ) -> Result<PerHeadGateGrad, OjasError> {
            const OP: &str = "per_head_sigmoid_gate_backward";
            let _ = (
                input.f32_slice()?,
                weight.f32_slice()?,
                bias.f32_slice()?,
                attn_out.f32_slice()?,
                grad_output.f32_slice()?,
            );
            note(&self.seen_input, input);
            note(&self.seen_weight, weight);
            note(&self.seen_bias, bias);
            note(&self.seen_attn, attn_out);
            note(&self.grad_bits, grad_output);
            finite(OP, input)?;
            finite(OP, weight)?;
            finite(OP, bias)?;
            finite(OP, attn_out)?;
            finite(OP, grad_output)?;
            Ok(PerHeadGateGrad {
                input: dirty(self.budget(), input.shape())?,
                weight: dirty(self.budget(), weight.shape())?,
                bias: dirty(self.budget(), bias.shape())?,
                attn_out: dirty(self.budget(), attn_out.shape())?,
            })
        }

        fn per_head_sigmoid_gate_forward_saving(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            attn_out: &Tensor,
        ) -> Result<(Tensor, Option<Tensor>), OjasError> {
            self.saving_calls.fetch_add(1, Ordering::Relaxed);
            let out = self.per_head_sigmoid_gate_forward(input, weight, bias, attn_out)?;
            let scales = Tensor::from_f32(&[f32::from_bits(DIRTY)], &[1], self.budget())?;
            Ok((out, Some(scales)))
        }

        fn per_head_sigmoid_gate_backward_saved(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            attn_out: &Tensor,
            grad_output: &Tensor,
            scales: &Tensor,
        ) -> Result<PerHeadGateGrad, OjasError> {
            self.saved_calls.fetch_add(1, Ordering::Relaxed);
            note(&self.scale_bits, scales);
            self.per_head_sigmoid_gate_backward(input, weight, bias, attn_out, grad_output)
        }

        fn value_residual_blend_forward(
            &self,
            value: &Tensor,
            value0: &Tensor,
            lambda: &Tensor,
        ) -> Result<Tensor, OjasError> {
            let v = value.f32_slice()?;
            let v0 = value0.f32_slice()?;
            let lam = lambda.f32_slice()?;
            if v.len() != v0.len() || lam.len() != 1 {
                return Err(OjasError::Shape {
                    op: "value_residual_blend_forward",
                    detail: "value, value0, and scalar lambda".into(),
                });
            }
            let s = sigmoid(lam[0]);
            let y: Vec<f32> = v
                .iter()
                .zip(v0.iter())
                .map(|(value, value0)| (1.0 - s) * value + s * value0)
                .collect();
            Tensor::from_f32(&y, value.shape(), self.budget())
        }

        fn value_residual_blend_backward(
            &self,
            value: &Tensor,
            value0: &Tensor,
            lambda: &Tensor,
            grad_output: &Tensor,
        ) -> Result<ValueResidualGrad, OjasError> {
            let v = value.f32_slice()?;
            let v0 = value0.f32_slice()?;
            let lam = lambda.f32_slice()?;
            let g = grad_output.f32_slice()?;
            if v.len() != v0.len() || v.len() != g.len() || lam.len() != 1 {
                return Err(OjasError::Shape {
                    op: "value_residual_blend_backward",
                    detail: "value, value0, grad, and scalar lambda".into(),
                });
            }
            let s = sigmoid(lam[0]);
            let ds = s * (1.0 - s);
            let gv: Vec<f32> = g.iter().map(|grad| (1.0 - s) * grad).collect();
            let gv0: Vec<f32> = g.iter().map(|grad| s * grad).collect();
            let mut gl = 0.0f32;
            for i in 0..v.len() {
                gl += g[i] * (v0[i] - v[i]) * ds;
            }
            Ok(ValueResidualGrad {
                value: Tensor::from_f32(&gv, value.shape(), self.budget())?,
                value0: Tensor::from_f32(&gv0, value0.shape(), self.budget())?,
                lambda: Tensor::from_f32(&[gl], lambda.shape(), self.budget())?,
            })
        }

        fn cross_entropy_mean_forward(
            &self,
            logits: &Tensor,
            targets: &Tensor,
            ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            const OP: &str = "cross_entropy_mean_forward";
            let logits_v = logits.f32_slice()?;
            let targets_v = targets.u32_slice()?;
            if logits.shape().len() != 2 || targets_v.len() != logits.shape()[0] {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: "logits [N, V] and targets [N]".into(),
                });
            }
            let vocab = logits.shape()[1];
            let mut sum = 0.0f32;
            let mut count = 0u32;
            for (row, &target) in targets_v.iter().enumerate() {
                if ignore_index == Some(target) {
                    continue;
                }
                if target as usize >= vocab {
                    return Err(OjasError::OutOfRange {
                        op: OP,
                        detail: format!("target {target} outside vocab {vocab}"),
                    });
                }
                let sl = &logits_v[row * vocab..(row + 1) * vocab];
                let max = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if !max.is_finite() {
                    return Err(OjasError::NonFinite { op: OP });
                }
                let mut lse = 0.0f32;
                for value in sl {
                    lse += (value - max).exp();
                }
                sum += max + lse.ln() - sl[target as usize];
                count += 1;
            }
            if count == 0 {
                return Err(OjasError::NonFinite { op: OP });
            }
            Tensor::from_f32(&[sum / count as f32], &[1], self.budget())
        }

        fn cross_entropy_mean_backward(
            &self,
            logits: &Tensor,
            _targets: &Tensor,
            _ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "cross_entropy_mean_backward",
                &[logits],
                logits.shape(),
                self.budget(),
            )
        }

        fn linear_cross_entropy_mean(
            &self,
            input: &Tensor,
            weight: &Tensor,
            _targets: &Tensor,
            _ignore_index: Option<u32>,
            _chunk: CeChunk,
            grads: CeGrads,
        ) -> Result<LinearCe, OjasError> {
            let _ = input.f32_slice()?;
            finite("linear_cross_entropy_mean", input)?;
            finite("linear_cross_entropy_mean", weight)?;
            note(&self.seen_input, input);
            note(&self.seen_weight, weight);
            let loss = Tensor::from_f32(&[f32::from_bits(DIRTY)], &[1], self.budget())?;
            Ok(LinearCe {
                loss,
                grad_input: if grads.input {
                    Some(dirty(self.budget(), input.shape())?)
                } else {
                    None
                },
                grad_weight: if grads.weight {
                    Some(dirty(self.budget(), weight.shape())?)
                } else {
                    None
                },
            })
        }

        fn cached_attention_forward(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            _kv_len: usize,
            _window: Option<usize>,
        ) -> Result<Tensor, OjasError> {
            const OP: &str = "cached_attention_forward";
            note(&self.seen_input, q);
            note(&self.seen_k, k_cache);
            note(&self.seen_weight, v_cache);
            finite(OP, q)?;
            finite(OP, k_cache)?;
            finite(OP, v_cache)?;
            dirty(self.budget(), q.shape())
        }

        fn cached_attention_masked_forward(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            _kv_len: usize,
            _window: Option<usize>,
            _mask: Option<&Tensor>,
        ) -> Result<Tensor, OjasError> {
            const OP: &str = "cached_attention_masked_forward";
            note(&self.seen_input, q);
            note(&self.seen_k, k_cache);
            note(&self.seen_weight, v_cache);
            finite(OP, q)?;
            finite(OP, k_cache)?;
            finite(OP, v_cache)?;
            dirty(self.budget(), q.shape())
        }

        fn cached_attention_forward_with_bias(
            &self,
            q: &Tensor,
            k_cache: &Tensor,
            v_cache: &Tensor,
            _kv_len: usize,
            _window: Option<usize>,
            _bias: Option<&Tensor>,
            _allow_neg_inf_bias: bool,
        ) -> Result<Tensor, OjasError> {
            const OP: &str = "cached_attention_forward_with_bias";
            note(&self.seen_input, q);
            note(&self.seen_k, k_cache);
            note(&self.seen_weight, v_cache);
            finite(OP, q)?;
            finite(OP, k_cache)?;
            finite(OP, v_cache)?;
            dirty(self.budget(), q.shape())
        }

        fn kv_cache_write(
            &self,
            cache: &mut Tensor,
            src: &Tensor,
            _at: usize,
        ) -> Result<(), OjasError> {
            let src = require_f32("kv_cache_write", src)?;
            let cache = cache.f32_slice_mut()?;
            if src.len() > cache.len() {
                return Err(OjasError::Shape {
                    op: "kv_cache_write",
                    detail: "src longer than cache".into(),
                });
            }
            cache[..src.len()].copy_from_slice(src);
            Ok(())
        }

        fn paged_kv_write(
            &self,
            cache_pool: &mut Tensor,
            src: &Tensor,
            _slot_mapping: &Tensor,
            _block_size: usize,
            _page_dtype: crate::KvPageDType,
        ) -> Result<(), OjasError> {
            let src = require_f32("paged_kv_write", src)?;
            let pool = cache_pool.f32_slice_mut()?;
            for (dst, &s) in pool.iter_mut().zip(src.iter()) {
                *dst = s;
            }
            Ok(())
        }

        fn paged_kv_cache_write(
            &self,
            cache_pool: &mut Tensor,
            src: &Tensor,
            _slot_mapping: &Tensor,
        ) -> Result<(), OjasError> {
            let src = require_f32("paged_kv_cache_write", src)?;
            let pool = cache_pool.f32_slice_mut()?;
            for (dst, &s) in pool.iter_mut().zip(src.iter()) {
                *dst = s;
            }
            Ok(())
        }

        fn chunked_gdn_forward(&self, inputs: GdnInputs<'_>) -> Result<GdnForward, OjasError> {
            let mut list = vec![inputs.q, inputs.k, inputs.v, inputs.g, inputs.beta];
            if let Some(st) = inputs.initial_state {
                list.push(st);
            }
            Ok(GdnForward {
                output: f32_mix_out(
                    "chunked_gdn_forward",
                    &list,
                    inputs.v.shape(),
                    self.budget(),
                )?,
                final_state: f32_mix_out(
                    "chunked_gdn_forward",
                    &list,
                    inputs.q.shape(),
                    self.budget(),
                )?,
                checkpoints: f32_mix_out(
                    "chunked_gdn_forward",
                    &list,
                    inputs.g.shape(),
                    self.budget(),
                )?,
            })
        }

        fn chunked_gdn_backward(
            &self,
            inputs: GdnInputs<'_>,
            checkpoints: &Tensor,
            grad_output: &Tensor,
            grad_final_state: Option<&Tensor>,
        ) -> Result<GdnGrad, OjasError> {
            let mut list = vec![
                inputs.q,
                inputs.k,
                inputs.v,
                inputs.g,
                inputs.beta,
                checkpoints,
                grad_output,
            ];
            if let Some(st) = inputs.initial_state {
                list.push(st);
            }
            if let Some(gf) = grad_final_state {
                list.push(gf);
            }
            Ok(GdnGrad {
                q: f32_mix_out(
                    "chunked_gdn_backward",
                    &list,
                    inputs.q.shape(),
                    self.budget(),
                )?,
                k: f32_mix_out(
                    "chunked_gdn_backward",
                    &list,
                    inputs.k.shape(),
                    self.budget(),
                )?,
                v: f32_mix_out(
                    "chunked_gdn_backward",
                    &list,
                    inputs.v.shape(),
                    self.budget(),
                )?,
                g: f32_mix_out(
                    "chunked_gdn_backward",
                    &list,
                    inputs.g.shape(),
                    self.budget(),
                )?,
                beta: f32_mix_out(
                    "chunked_gdn_backward",
                    &list,
                    inputs.beta.shape(),
                    self.budget(),
                )?,
                initial_state: inputs
                    .initial_state
                    .map(|st| f32_mix_out("chunked_gdn_backward", &list, st.shape(), self.budget()))
                    .transpose()?,
            })
        }

        fn causal_conv1d_silu_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "causal_conv1d_silu_forward",
                &[input, weight],
                input.shape(),
                self.budget(),
            )
        }

        fn causal_conv1d_silu_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "causal_conv1d_silu_backward",
                    &[input, weight, grad_output],
                    input.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "causal_conv1d_silu_backward",
                    &[weight, input, grad_output],
                    weight.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn causal_conv1d_silu_packed_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            _cu_seqlens: &[u32],
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "causal_conv1d_silu_packed_forward",
                &[input, weight],
                input.shape(),
                self.budget(),
            )
        }

        fn causal_conv1d_silu_packed_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            _cu_seqlens: &[u32],
            grad_output: &Tensor,
        ) -> Result<(Tensor, Tensor), OjasError> {
            Ok((
                f32_mix_out(
                    "causal_conv1d_silu_packed_backward",
                    &[input, weight, grad_output],
                    input.shape(),
                    self.budget(),
                )?,
                f32_mix_out(
                    "causal_conv1d_silu_packed_backward",
                    &[weight, input, grad_output],
                    weight.shape(),
                    self.budget(),
                )?,
            ))
        }

        fn gated_rms_norm_forward(
            &self,
            input: &Tensor,
            gate: &Tensor,
            weight: &Tensor,
            _eps: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "gated_rms_norm_forward",
                &[input, gate, weight],
                input.shape(),
                self.budget(),
            )
        }

        fn gated_rms_norm_backward(
            &self,
            input: &Tensor,
            gate: &Tensor,
            weight: &Tensor,
            grad_output: &Tensor,
            _eps: f32,
        ) -> Result<GatedRmsGrad, OjasError> {
            Ok(GatedRmsGrad {
                input: f32_mix_out(
                    "gated_rms_norm_backward",
                    &[input, gate, weight, grad_output],
                    input.shape(),
                    self.budget(),
                )?,
                gate: f32_mix_out(
                    "gated_rms_norm_backward",
                    &[gate, input, weight, grad_output],
                    gate.shape(),
                    self.budget(),
                )?,
                weight: f32_mix_out(
                    "gated_rms_norm_backward",
                    &[weight, input, gate, grad_output],
                    weight.shape(),
                    self.budget(),
                )?,
            })
        }

        fn gdn_log_decay_forward(
            &self,
            a: &Tensor,
            a_log: &Tensor,
            dt_bias: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "gdn_log_decay_forward",
                &[a, a_log, dt_bias],
                a.shape(),
                self.budget(),
            )
        }

        fn gdn_log_decay_backward(
            &self,
            a: &Tensor,
            a_log: &Tensor,
            dt_bias: &Tensor,
            grad_output: &Tensor,
        ) -> Result<GdnDecayGrad, OjasError> {
            Ok(GdnDecayGrad {
                input: f32_mix_out(
                    "gdn_log_decay_backward",
                    &[a, a_log, dt_bias, grad_output],
                    a.shape(),
                    self.budget(),
                )?,
                a_log: f32_mix_out(
                    "gdn_log_decay_backward",
                    &[a_log, a, dt_bias, grad_output],
                    a_log.shape(),
                    self.budget(),
                )?,
                dt_bias: f32_mix_out(
                    "gdn_log_decay_backward",
                    &[dt_bias, a, a_log, grad_output],
                    dt_bias.shape(),
                    self.budget(),
                )?,
            })
        }

        fn max_pool2d_forward(
            &self,
            input: &Tensor,
            _kernel: [usize; 2],
            _stride: [usize; 2],
        ) -> Result<Tensor, OjasError> {
            f32_mix_out("max_pool2d_forward", &[input], input.shape(), self.budget())
        }

        fn max_pool2d_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
            _kernel: [usize; 2],
            _stride: [usize; 2],
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "max_pool2d_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn avg_pool2d_forward(
            &self,
            input: &Tensor,
            _kernel: [usize; 2],
            _stride: [usize; 2],
        ) -> Result<Tensor, OjasError> {
            f32_mix_out("avg_pool2d_forward", &[input], input.shape(), self.budget())
        }

        fn avg_pool2d_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
            _kernel: [usize; 2],
            _stride: [usize; 2],
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "avg_pool2d_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn batch_norm_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            running_mean: &Tensor,
            running_var: &Tensor,
            training: bool,
            _momentum: f32,
            _eps: f32,
        ) -> Result<BatchNormOut, OjasError> {
            let list = [input, weight, bias, running_mean, running_var];
            Ok(BatchNormOut {
                output: f32_mix_out("batch_norm_forward", &list, input.shape(), self.budget())?,
                saved_mean: f32_mix_out(
                    "batch_norm_forward",
                    &list,
                    running_mean.shape(),
                    self.budget(),
                )?,
                saved_invstd: f32_mix_out(
                    "batch_norm_forward",
                    &list,
                    running_var.shape(),
                    self.budget(),
                )?,
                running: if training {
                    Some(RunningStats {
                        mean: f32_mix_out(
                            "batch_norm_forward",
                            &list,
                            running_mean.shape(),
                            self.budget(),
                        )?,
                        var: f32_mix_out(
                            "batch_norm_forward",
                            &list,
                            running_var.shape(),
                            self.budget(),
                        )?,
                    })
                } else {
                    None
                },
            })
        }

        fn batch_norm_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            saved_mean: &Tensor,
            saved_invstd: &Tensor,
            grad_output: &Tensor,
            _training: bool,
        ) -> Result<AffineGrad, OjasError> {
            let list = [input, weight, saved_mean, saved_invstd, grad_output];
            Ok(AffineGrad {
                input: f32_mix_out("batch_norm_backward", &list, input.shape(), self.budget())?,
                weight: f32_mix_out("batch_norm_backward", &list, weight.shape(), self.budget())?,
                bias: f32_mix_out("batch_norm_backward", &list, weight.shape(), self.budget())?,
            })
        }

        fn interpolate_bilinear_forward(
            &self,
            input: &Tensor,
            _out_size: [usize; 2],
            _align_corners: bool,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "interpolate_bilinear_forward",
                &[input],
                input.shape(),
                self.budget(),
            )
        }

        fn interpolate_bilinear_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
            _align_corners: bool,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "interpolate_bilinear_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn rope_interleaved_forward(
            &self,
            x: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::spatial::rope_interleaved_forward_dims(x, cos, sin)?;
                return self.alloc_validated(x.dtype(), x.shape());
            }
            let y = rope_apply(x, cos, sin, false)?;
            write_like(x.dtype(), &y, x.shape(), self.budget())
        }

        fn rope_interleaved_backward(
            &self,
            grad_output: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
        ) -> Result<Tensor, OjasError> {
            if self.validate_pointwise {
                crate::spatial::rope_interleaved_backward_dims(grad_output, cos, sin)?;
                return self.alloc_validated(grad_output.dtype(), grad_output.shape());
            }
            let y = rope_apply(grad_output, cos, sin, true)?;
            write_like(grad_output.dtype(), &y, grad_output.shape(), self.budget())
        }

        fn layer_norm_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            _eps: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "layer_norm_forward",
                &[input, weight, bias],
                input.shape(),
                self.budget(),
            )
        }

        fn layer_norm_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            grad_output: &Tensor,
            _eps: f32,
        ) -> Result<AffineGrad, OjasError> {
            let list = [input, weight, bias, grad_output];
            Ok(AffineGrad {
                input: f32_mix_out("layer_norm_backward", &list, input.shape(), self.budget())?,
                weight: f32_mix_out("layer_norm_backward", &list, weight.shape(), self.budget())?,
                bias: f32_mix_out("layer_norm_backward", &list, bias.shape(), self.budget())?,
            })
        }

        fn channel_layer_norm_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            _eps: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "channel_layer_norm_forward",
                &[input, weight, bias],
                input.shape(),
                self.budget(),
            )
        }

        fn channel_layer_norm_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            grad_output: &Tensor,
            _eps: f32,
        ) -> Result<AffineGrad, OjasError> {
            let list = [input, weight, bias, grad_output];
            Ok(AffineGrad {
                input: f32_mix_out(
                    "channel_layer_norm_backward",
                    &list,
                    input.shape(),
                    self.budget(),
                )?,
                weight: f32_mix_out(
                    "channel_layer_norm_backward",
                    &list,
                    weight.shape(),
                    self.budget(),
                )?,
                bias: f32_mix_out(
                    "channel_layer_norm_backward",
                    &list,
                    bias.shape(),
                    self.budget(),
                )?,
            })
        }

        fn group_norm_forward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            _groups: usize,
            _eps: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "group_norm_forward",
                &[input, weight, bias],
                input.shape(),
                self.budget(),
            )
        }

        fn group_norm_backward(
            &self,
            input: &Tensor,
            weight: &Tensor,
            bias: &Tensor,
            grad_output: &Tensor,
            _groups: usize,
            _eps: f32,
        ) -> Result<AffineGrad, OjasError> {
            let list = [input, weight, bias, grad_output];
            Ok(AffineGrad {
                input: f32_mix_out("group_norm_backward", &list, input.shape(), self.budget())?,
                weight: f32_mix_out("group_norm_backward", &list, weight.shape(), self.budget())?,
                bias: f32_mix_out("group_norm_backward", &list, bias.shape(), self.budget())?,
            })
        }

        fn mse_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("mse_loss_forward", &[pred, target], &[1], self.budget())
        }

        fn mse_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "mse_loss_backward",
                &[pred, target],
                pred.shape(),
                self.budget(),
            )
        }

        fn l1_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("l1_loss_forward", &[pred, target], &[1], self.budget())
        }

        fn l1_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "l1_loss_backward",
                &[pred, target],
                pred.shape(),
                self.budget(),
            )
        }

        fn huber_loss_forward(
            &self,
            pred: &Tensor,
            target: &Tensor,
            _delta: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out("huber_loss_forward", &[pred, target], &[1], self.budget())
        }

        fn huber_loss_backward(
            &self,
            pred: &Tensor,
            target: &Tensor,
            _delta: f32,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "huber_loss_backward",
                &[pred, target],
                pred.shape(),
                self.budget(),
            )
        }

        fn bce_loss_forward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out("bce_loss_forward", &[pred, target], &[1], self.budget())
        }

        fn bce_loss_backward(&self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "bce_loss_backward",
                &[pred, target],
                pred.shape(),
                self.budget(),
            )
        }

        fn bce_with_logits_forward(
            &self,
            logits: &Tensor,
            target: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "bce_with_logits_forward",
                &[logits, target],
                &[1],
                self.budget(),
            )
        }

        fn bce_with_logits_backward(
            &self,
            logits: &Tensor,
            target: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "bce_with_logits_backward",
                &[logits, target],
                logits.shape(),
                self.budget(),
            )
        }

        fn bce_loss_with_opts_forward(
            &self,
            pred: &Tensor,
            target: &Tensor,
            _opts: crate::BceOpts<'_>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "bce_loss_with_opts_forward",
                &[pred, target],
                &[1],
                self.budget(),
            )
        }

        fn bce_loss_with_opts_backward(
            &self,
            pred: &Tensor,
            target: &Tensor,
            _grad_output: Option<&Tensor>,
            _opts: crate::BceOpts<'_>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "bce_loss_with_opts_backward",
                &[pred, target],
                pred.shape(),
                self.budget(),
            )
        }

        fn bce_with_logits_with_opts_forward(
            &self,
            logits: &Tensor,
            target: &Tensor,
            _opts: crate::BceOpts<'_>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "bce_with_logits_with_opts_forward",
                &[logits, target],
                &[1],
                self.budget(),
            )
        }

        fn bce_with_logits_with_opts_backward(
            &self,
            logits: &Tensor,
            target: &Tensor,
            _grad_output: Option<&Tensor>,
            _opts: crate::BceOpts<'_>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "bce_with_logits_with_opts_backward",
                &[logits, target],
                logits.shape(),
                self.budget(),
            )
        }

        fn log_sigmoid_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "log_sigmoid_forward",
                &[input],
                input.shape(),
                self.budget(),
            )
        }

        fn log_sigmoid_backward(
            &self,
            input: &Tensor,
            grad_output: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "log_sigmoid_backward",
                &[input, grad_output],
                input.shape(),
                self.budget(),
            )
        }

        fn kl_div_forward(
            &self,
            log_probs: &Tensor,
            targets: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out("kl_div_forward", &[log_probs, targets], &[1], self.budget())
        }

        fn kl_div_backward(
            &self,
            log_probs: &Tensor,
            targets: &Tensor,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "kl_div_backward",
                &[log_probs, targets],
                log_probs.shape(),
                self.budget(),
            )
        }

        fn nll_loss_forward(
            &self,
            log_probs: &Tensor,
            _targets: &Tensor,
            _ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out("nll_loss_forward", &[log_probs], &[1], self.budget())
        }

        fn nll_loss_backward(
            &self,
            log_probs: &Tensor,
            _targets: &Tensor,
            _ignore_index: Option<u32>,
        ) -> Result<Tensor, OjasError> {
            f32_mix_out(
                "nll_loss_backward",
                &[log_probs],
                log_probs.shape(),
                self.budget(),
            )
        }
    }

    fn require_f32<'a>(op: &'static str, tensor: &'a Tensor) -> Result<&'a [f32], OjasError> {
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got: tensor.dtype(),
            });
        }
        tensor.f32_slice()
    }

    fn f32_mix_out(
        op: &'static str,
        inputs: &[&Tensor],
        shape: &[usize],
        budget: &Budget,
    ) -> Result<Tensor, OjasError> {
        let mut acc = 0.25f32;
        for t in inputs {
            let sl = require_f32(op, t)?;
            for &v in sl {
                acc = acc * 0.5 + v * 0.25;
            }
        }
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|i| acc + (i as f32) * 0.0625).collect();
        Tensor::from_f32(&vals, shape, budget)
    }

    impl BackendOptim for Rec {
        fn clip_grad_norm(&self, grads: &mut [Tensor], _max_norm: f32) -> Result<f32, OjasError> {
            for grad in grads.iter() {
                finite("clip_grad_norm", grad)?;
            }
            Ok(1.0)
        }

        fn accumulate_grad(&self, acc: &mut Tensor, grad: &Tensor) -> Result<(), OjasError> {
            let g = require_f32("accumulate_grad", grad)?;
            if acc.shape() != grad.shape() {
                return Err(OjasError::Shape {
                    op: "accumulate_grad",
                    detail: "shapes differ".into(),
                });
            }
            let a = acc.f32_slice_mut()?;
            for (dst, &src) in a.iter_mut().zip(g.iter()) {
                *dst += src;
            }
            Ok(())
        }

        fn adamw_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            _moment1: &mut Tensor,
            _moment2: &mut Tensor,
            _step: u64,
            _config: AdamWConfig,
        ) -> Result<(), OjasError> {
            let g = require_f32("adamw_step", grad)?;
            finite("adamw_step", grad)?;
            note(&self.grad_bits, grad);
            if let Ok(p) = param.f32_slice_mut() {
                for (dst, &src) in p.iter_mut().zip(g.iter()) {
                    *dst -= src * 0.01;
                }
            }
            Ok(())
        }

        fn adamw_step_scaled(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            _moment1: &mut Tensor,
            _moment2: &mut Tensor,
            _step: u64,
            _config: AdamWConfig,
            _grad_scale: f32,
        ) -> Result<(), OjasError> {
            let g = require_f32("adamw_step_scaled", grad)?;
            let p = param.f32_slice_mut()?;
            for (dst, &src) in p.iter_mut().zip(g.iter()) {
                *dst -= src * 0.01;
            }
            Ok(())
        }

        fn adamw_step_batch(
            &self,
            entries: &mut [crate::AdamWBatchEntry<'_>],
            _step: u64,
            grad_scale: f32,
        ) -> Result<(), OjasError> {
            if !grad_scale.is_finite() {
                return Err(OjasError::NonFinite {
                    op: "adamw_step_batch",
                });
            }
            for e in entries.iter() {
                finite("adamw_step_batch", e.grad)?;
                note(&self.grad_bits, e.grad);
            }
            Ok(())
        }

        fn adagrad_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            _state_sum: &mut Tensor,
            _step: u64,
            _config: AdagradConfig,
        ) -> Result<(), OjasError> {
            let g = require_f32("adagrad_step", grad)?;
            let p = param.f32_slice_mut()?;
            for (dst, &src) in p.iter_mut().zip(g.iter()) {
                *dst -= src * 0.01;
            }
            Ok(())
        }

        fn check_grads_finite(
            &self,
            grads: &[&Tensor],
            max_abs: Option<f32>,
        ) -> Result<(), OjasError> {
            crate::shapes::check_grads_finite_dims(grads, max_abs)?;
            for g in grads {
                finite("check_grads_finite", g)?;
                note(&self.grad_bits, g);
            }
            Ok(())
        }

        fn muon_ns5_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            _momentum: &mut Tensor,
            _config: MuonNs5Config,
        ) -> Result<(), OjasError> {
            let g = require_f32("muon_ns5_step", grad)?;
            finite("muon_ns5_step", grad)?;
            note(&self.grad_bits, grad);
            if let Ok(p) = param.f32_slice_mut() {
                for (dst, &src) in p.iter_mut().zip(g.iter()) {
                    *dst -= src * 0.01;
                }
            }
            Ok(())
        }

        fn sgd_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            _momentum_buf: Option<&mut Tensor>,
            _step: u64,
            _config: SgdConfig,
        ) -> Result<(), OjasError> {
            let g = require_f32("sgd_step", grad)?;
            let p = param.f32_slice_mut()?;
            for (dst, &src) in p.iter_mut().zip(g.iter()) {
                *dst -= src * 0.01;
            }
            Ok(())
        }

        fn adam_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            _moment1: &mut Tensor,
            _moment2: &mut Tensor,
            _step: u64,
            _config: AdamConfig,
        ) -> Result<(), OjasError> {
            let g = require_f32("adam_step", grad)?;
            let p = param.f32_slice_mut()?;
            for (dst, &src) in p.iter_mut().zip(g.iter()) {
                *dst -= src * 0.01;
            }
            Ok(())
        }

        fn rmsprop_step(
            &self,
            param: &mut Tensor,
            grad: &Tensor,
            _square_avg: &mut Tensor,
            _momentum_buf: Option<&mut Tensor>,
            _grad_avg: Option<&mut Tensor>,
            _config: RmspropConfig,
        ) -> Result<(), OjasError> {
            let g = require_f32("rmsprop_step", grad)?;
            let p = param.f32_slice_mut()?;
            for (dst, &src) in p.iter_mut().zip(g.iter()) {
                *dst -= src * 0.01;
            }
            Ok(())
        }
    }

    fn read_f32_or_bf16(tensor: &Tensor) -> Result<Vec<f32>, OjasError> {
        if tensor.dtype() == DType::Bf16 {
            Ok(tensor
                .bf16_slice()?
                .iter()
                .map(|&b| bf16_to_f32(b))
                .collect())
        } else if tensor.dtype() == DType::F16 {
            Ok(tensor.f16_slice()?.iter().map(|&b| f16_to_f32(b)).collect())
        } else {
            Ok(tensor.f32_slice()?.to_vec())
        }
    }

    fn write_like(
        dtype: DType,
        vals: &[f32],
        shape: &[usize],
        budget: &Budget,
    ) -> Result<Tensor, OjasError> {
        if dtype == DType::Bf16 {
            let bits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
            Tensor::from_bf16_bits(&bits, shape, budget)
        } else if dtype == DType::F16 {
            let bits: Vec<u16> = vals.iter().map(|&v| f32_to_f16(v)).collect();
            Tensor::from_f16_bits(&bits, shape, budget)
        } else {
            Tensor::from_f32(vals, shape, budget)
        }
    }

    fn rope_apply(
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        backward: bool,
    ) -> Result<Vec<f32>, OjasError> {
        const OP: &str = "rope_half_split_forward";
        let xv = read_f32_or_bf16(x)?;
        let cv = require_f32(OP, cos)?;
        let sv = require_f32(OP, sin)?;
        if xv.len() != cv.len() || xv.len() != sv.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "x, cos, and sin differ".into(),
            });
        }
        let d = *x.shape().last().unwrap_or(&0);
        if d == 0 || !d.is_multiple_of(2) || xv.len() % d != 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: "last axis must be a positive even width".into(),
            });
        }
        let half = d / 2;
        let mut y = vec![0.0f32; xv.len()];
        let rows = xv.len() / d;
        for row in 0..rows {
            for i in 0..half {
                let x1 = xv[row * d + i];
                let x2 = xv[row * d + half + i];
                let c = cv[row * d + i];
                let s = sv[row * d + i];
                if backward {
                    y[row * d + i] = c * x1 + s * x2;
                    y[row * d + half + i] = c * x2 - s * x1;
                } else {
                    y[row * d + i] = x1 * c + (-x2) * s;
                    y[row * d + half + i] = x2 * c + x1 * s;
                }
            }
        }
        Ok(y)
    }

    fn host(budget: &Budget, bits: u32) -> Tensor {
        Tensor::from_f32(&[f32::from_bits(bits)], &[1], budget).unwrap()
    }

    fn tag(tensor: &Tensor) {
        tensor.set_compute_tag(COMPUTE_BF16);
    }

    fn bits_of(tensor: &Tensor) -> u32 {
        tensor.to_f32_vec().unwrap()[0].to_bits()
    }

    fn wrap(cap: u64) -> (Autocast<Rec>, Budget) {
        let budget = Budget::new(cap);
        let autocast = Autocast::new(Rec::new(budget.clone()));
        (autocast, budget)
    }

    #[test]
    fn round_known_vectors_and_every_bf16_pattern() {
        assert_eq!(
            round_f32_to_bf16(f32::from_bits(0x8000_0000)).to_bits(),
            0x8000_0000
        );
        assert_eq!(
            round_f32_to_bf16(f32::from_bits(0x7f80_0001)).to_bits(),
            0x7fc0_0000
        );
        assert_eq!(
            round_f32_to_bf16(f32::from_bits(0x3f80_8000)).to_bits(),
            0x3f80_0000
        );
        assert_eq!(
            round_f32_to_bf16(f32::from_bits(0x3f81_8000)).to_bits(),
            0x3f82_0000
        );
        assert_eq!(round_f32_to_bf16(f32::from_bits(0x0000_0001)).to_bits(), 0);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xff80);
        let quiet = round_f32_to_bf16(f32::from_bits(0x7f80_0001));
        assert_eq!(round_f32_to_bf16(quiet).to_bits(), quiet.to_bits());
        let neg_max = round_f32_to_bf16(f32::from_bits(0xFF7F_FFFF));
        assert_eq!(neg_max.to_bits() & 0xffff, 0);
        for bits in 0..=u16::MAX {
            let value = bf16_to_f32(bits);
            assert_eq!(value.to_bits(), u32::from(bits) << 16);
            let back = f32_to_bf16(value);
            if value.is_nan() {
                assert_eq!(back, bits | 0x0040);
            } else {
                assert_eq!(back, bits);
            }
            let rounded = round_f32_to_bf16(value);
            assert_eq!(rounded.to_bits() & 0xffff, 0);
            assert_eq!(round_f32_to_bf16(rounded).to_bits(), rounded.to_bits());
        }
    }

    #[test]
    fn frame_id_stops_at_u64_max_without_wrapping() {
        let mut next = u64::MAX - 1;
        assert_eq!(alloc_frame_id(&mut next).unwrap(), u64::MAX - 1);
        assert_eq!(next, u64::MAX);
        assert!(matches!(
            alloc_frame_id(&mut next),
            Err(OjasError::OutOfRange {
                op: "autocast_region",
                ..
            })
        ));
        assert_eq!(next, u64::MAX);
    }

    #[test]
    fn rejected_enter_does_not_keep_an_empty_thread_or_advance_the_id() {
        let (autocast, _) = wrap(1 << 12);
        {
            let mut state = autocast.shared.state.lock().unwrap();
            state.next_id = u64::MAX;
        }
        let err = autocast.autocast_region(AutocastMode::Bf16).unwrap_err();
        assert!(matches!(err, OjasError::OutOfRange { .. }));
        let state = autocast.shared.state.lock().unwrap();
        assert!(state.threads.is_empty());
        assert_eq!(state.next_id, u64::MAX);
        assert_eq!(autocast.shared.depth.load(Ordering::Acquire), 0);
    }

    #[test]
    fn regions_are_per_instance_per_thread_and_nest() {
        let (a, _) = wrap(1 << 12);
        let (b, _) = wrap(1 << 12);
        assert!(!a.autocast_enabled().unwrap());
        let outer = a.autocast_region(AutocastMode::Bf16).unwrap();
        assert!(a.autocast_enabled().unwrap());
        assert!(!b.autocast_enabled().unwrap());
        let inner = a.autocast_region(AutocastMode::Off).unwrap();
        assert!(!a.autocast_enabled().unwrap());
        drop(inner);
        assert!(a.autocast_enabled().unwrap());
        let seen = thread::scope(|scope| {
            let a = &a;
            scope
                .spawn(move || a.autocast_enabled().unwrap())
                .join()
                .unwrap()
        });
        assert!(!seen);
        assert!(a.autocast_enabled().unwrap());
        drop(outer);
        assert!(!a.autocast_enabled().unwrap());
    }

    #[test]
    fn autocast_mode_tracks_region_stack_out_of_order_drops_and_poison() {
        let (a, _) = wrap(1 << 12);
        assert_eq!(a.autocast_mode().unwrap(), AutocastMode::Off);
        let outer = a.autocast_region(AutocastMode::Bf16).unwrap();
        assert_eq!(a.autocast_mode().unwrap(), AutocastMode::Bf16);
        let inner = a.autocast_region(AutocastMode::Off).unwrap();
        assert_eq!(a.autocast_mode().unwrap(), AutocastMode::Off);
        let seen = thread::scope(|scope| {
            let a = &a;
            scope
                .spawn(move || a.autocast_mode().unwrap())
                .join()
                .unwrap()
        });
        assert_eq!(seen, AutocastMode::Off);
        drop(inner);
        assert_eq!(a.autocast_mode().unwrap(), AutocastMode::Bf16);
        drop(outer);
        assert_eq!(a.autocast_mode().unwrap(), AutocastMode::Off);

        // Dropping guards out of order removes only the dropped frame (the
        // wrapper is not poisoned), so the mode follows the frames left.
        let first = a.autocast_region(AutocastMode::Bf16).unwrap();
        let second = a.autocast_region(AutocastMode::Off).unwrap();
        drop(first);
        assert_eq!(a.autocast_mode().unwrap(), AutocastMode::Off);
        drop(second);
        assert_eq!(a.autocast_mode().unwrap(), AutocastMode::Off);

        // A poisoned wrapper fails closed.
        a.shared.depth.fetch_or(POISON_BIT, Ordering::Release);
        assert!(matches!(a.autocast_mode(), Err(OjasError::Poisoned)));
    }

    #[test]
    fn guard_is_not_send_and_autocast_clone_shares_region_state() {
        trait AmbiguousIfSend<A> {
            fn some_item() {}
        }
        impl<T: ?Sized> AmbiguousIfSend<()> for T {}
        impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
        let _ = <AutocastGuard as AmbiguousIfSend<_>>::some_item;

        let a = Autocast::new(Rec::new(Budget::new(1 << 12)));
        let b = a.clone();
        assert!(!a.autocast_enabled().unwrap());
        assert!(!b.autocast_enabled().unwrap());

        let g1 = a.autocast_region(AutocastMode::Bf16).unwrap();
        assert!(a.autocast_enabled().unwrap());
        assert!(b.autocast_enabled().unwrap());

        let g2 = b.autocast_region(AutocastMode::Off).unwrap();
        assert!(!a.autocast_enabled().unwrap());
        assert!(!b.autocast_enabled().unwrap());

        drop(g2);
        assert!(a.autocast_enabled().unwrap());
        assert!(b.autocast_enabled().unwrap());

        drop(g1);
        assert!(!a.autocast_enabled().unwrap());
        assert!(!b.autocast_enabled().unwrap());
    }

    #[test]
    fn unwind_restores_the_outer_region() {
        let (autocast, _) = wrap(1 << 12);
        let _outer = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let caught = catch_unwind(AssertUnwindSafe(|| {
            let _inner = autocast.autocast_region(AutocastMode::Off).unwrap();
            panic!("inner region");
        }));
        assert!(caught.is_err());
        assert!(autocast.autocast_enabled().unwrap());
    }

    #[test]
    fn a_thousand_regions_return_to_off() {
        let (autocast, _) = wrap(1 << 12);
        for _ in 0..1000 {
            let guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
            assert!(autocast.autocast_enabled().unwrap());
            drop(guard);
            assert!(!autocast.autocast_enabled().unwrap());
        }
    }

    #[test]
    fn depth_cap_leaves_the_stack_and_forget_holds_it() {
        let (autocast, _) = wrap(1 << 12);
        let mut guards = Vec::new();
        for _ in 0..MAX_DEPTH {
            guards.push(autocast.autocast_region(AutocastMode::Bf16).unwrap());
        }
        assert!(matches!(
            autocast.autocast_region(AutocastMode::Off),
            Err(OjasError::OutOfRange { .. })
        ));
        assert!(autocast.autocast_enabled().unwrap());
        assert_eq!(
            autocast.shared.depth.load(Ordering::Acquire) & !POISON_BIT,
            MAX_DEPTH as u32
        );
        for guard in guards {
            std::mem::forget(guard);
        }
        assert!(autocast.autocast_enabled().unwrap());
        assert!(matches!(
            autocast.autocast_region(AutocastMode::Bf16),
            Err(OjasError::OutOfRange { .. })
        ));
    }

    #[test]
    fn thread_cap_releases_when_the_guards_drop() {
        let autocast = Arc::new(Autocast::new(Rec::new(Budget::new(1 << 12))));
        let arrived = Arc::new(Barrier::new(MAX_THREADS + 1));
        let release = Arc::new(Barrier::new(MAX_THREADS + 1));
        let mut handles = Vec::new();
        for _ in 0..MAX_THREADS {
            let autocast = Arc::clone(&autocast);
            let arrived = Arc::clone(&arrived);
            let release = Arc::clone(&release);
            handles.push(thread::spawn(move || {
                let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
                arrived.wait();
                release.wait();
            }));
        }
        arrived.wait();
        assert!(matches!(
            autocast.autocast_region(AutocastMode::Bf16),
            Err(OjasError::OutOfRange { .. })
        ));
        release.wait();
        for handle in handles {
            handle.join().unwrap();
        }
        thread::spawn({
            let autocast = Arc::clone(&autocast);
            move || {
                let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
                assert!(autocast.autocast_enabled().unwrap());
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn overlapping_linears_do_not_poison() {
        let autocast = Arc::new(Autocast::new(Rec::new(Budget::new(1 << 20))));
        let start = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let autocast = Arc::clone(&autocast);
            let start = Arc::clone(&start);
            handles.push(thread::spawn(move || {
                let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
                start.wait();
                for _ in 0..20 {
                    let x = host(autocast.budget(), ONE);
                    let w = host(autocast.budget(), ONE);
                    autocast.linear_forward(&x, &w).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert!(!autocast.autocast_enabled().unwrap());
        assert_eq!(autocast.inner.linear_calls.load(Ordering::Relaxed), 160);
    }

    #[test]
    fn non_lifo_drop_removes_only_its_frame_and_stays_usable() {
        let (autocast, _) = wrap(1 << 16);
        let thread_modes = || -> Option<Vec<AutocastMode>> {
            autocast
                .shared
                .state
                .lock()
                .unwrap()
                .threads
                .get(&thread::current().id())
                .map(|stack| stack.iter().map(|frame| frame.mode).collect())
        };

        let first = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let second = autocast.autocast_region(AutocastMode::Off).unwrap();
        assert!(!autocast.autocast_enabled().unwrap());
        assert_eq!(
            thread_modes(),
            Some(vec![AutocastMode::Bf16, AutocastMode::Off])
        );

        // Drop the outer guard first: only `first` is removed, `second` stays active,
        // and the wrapper is not poisoned.
        drop(first);
        let depth = autocast.shared.depth.load(Ordering::Acquire);
        assert_eq!(depth & POISON_BIT, 0);
        assert_eq!(depth & !POISON_BIT, 1);
        assert!(!autocast.autocast_enabled().unwrap());
        assert_eq!(thread_modes(), Some(vec![AutocastMode::Off]));

        // Drop the remaining guard: depth returns to 0, thread entry is removed, and ops still run.
        drop(second);
        assert_eq!(autocast.shared.depth.load(Ordering::Acquire), 0);
        assert!(!autocast.autocast_enabled().unwrap());
        assert_eq!(thread_modes(), None);

        // Three-deep middle drop: outer Bf16, middle Off, inner Bf16.
        let g1 = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let g2 = autocast.autocast_region(AutocastMode::Off).unwrap();
        let g3 = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        assert!(autocast.autocast_enabled().unwrap());
        assert_eq!(
            thread_modes(),
            Some(vec![
                AutocastMode::Bf16,
                AutocastMode::Off,
                AutocastMode::Bf16
            ])
        );
        drop(g2);
        assert_eq!(autocast.shared.depth.load(Ordering::Acquire), 2);
        assert!(autocast.autocast_enabled().unwrap());
        assert_eq!(
            thread_modes(),
            Some(vec![AutocastMode::Bf16, AutocastMode::Bf16])
        );
        drop(g3);
        assert_eq!(autocast.shared.depth.load(Ordering::Acquire), 1);
        assert!(autocast.autocast_enabled().unwrap());
        assert_eq!(thread_modes(), Some(vec![AutocastMode::Bf16]));
        let x = host(autocast.budget(), ONE);
        autocast.linear_forward(&x, &x).unwrap();
        assert_eq!(autocast.inner.linear_calls.load(Ordering::Relaxed), 1);
        drop(g1);
        assert_eq!(autocast.shared.depth.load(Ordering::Acquire), 0);
        assert!(!autocast.autocast_enabled().unwrap());
        assert_eq!(thread_modes(), None);
    }

    #[test]
    fn out_of_order_guard_drop_removes_only_matching_frame_without_poisoning() {
        let (autocast, _) = wrap(1 << 16);
        let first = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let second = autocast.autocast_region(AutocastMode::Off).unwrap();
        assert!(!autocast.autocast_enabled().unwrap());
        drop(first);
        let depth = autocast.shared.depth.load(Ordering::Acquire);
        assert_eq!(depth & POISON_BIT, 0);
        assert_eq!(depth & !POISON_BIT, 1);
        assert!(!autocast.autocast_enabled().unwrap());

        let third = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        assert!(autocast.autocast_enabled().unwrap());
        assert_eq!(autocast.shared.depth.load(Ordering::Acquire), 2);
        drop(second);
        assert_eq!(autocast.shared.depth.load(Ordering::Acquire), 1);
        assert!(autocast.autocast_enabled().unwrap());
        let x = host(autocast.budget(), DIRTY);
        let y = autocast.linear_forward(&x, &x).unwrap();
        assert_eq!(bits_of(&y), ONE);
        assert_eq!(autocast.inner.linear_calls.load(Ordering::Relaxed), 1);

        drop(third);
        assert_eq!(autocast.shared.depth.load(Ordering::Acquire), 0);
        assert!(!autocast.autocast_enabled().unwrap());
        autocast.sync().unwrap();
    }

    #[test]
    fn mutex_panic_poisons_every_thread_and_leaves_accessors() {
        let (autocast, _) = wrap(1 << 16);
        let shared = Arc::clone(&autocast.shared);
        let _ = thread::spawn(move || {
            let _ = with_state(&shared, |_| -> Result<(), OjasError> {
                panic!("mutex panic");
            });
        })
        .join();
        assert!(matches!(
            autocast.autocast_enabled(),
            Err(OjasError::Poisoned)
        ));
        assert_eq!(autocast.id(), BackendId::Cpu);
        assert_eq!(autocast.numerics(), Numerics::Exact);
        let _ = autocast.budget();
        let x = host(autocast.budget(), ONE);
        let err = autocast.linear_forward(&x, &x).unwrap_err();
        assert!(matches!(err, OjasError::Poisoned));
        assert_eq!(autocast.inner.linear_calls.load(Ordering::Relaxed), 0);
        let autocast = Arc::new(autocast);
        let err = thread::spawn({
            let autocast = Arc::clone(&autocast);
            move || autocast.sync().unwrap_err()
        })
        .join()
        .unwrap();
        assert!(matches!(err, OjasError::Poisoned));
    }

    #[test]
    fn cloned_autocast_shares_per_thread_region_stack() {
        let inner = Arc::new(Rec::new(Budget::new(1 << 16)));
        let a = Autocast::new(Arc::clone(&inner));
        let b = a.clone();
        assert!(!a.autocast_enabled().unwrap());
        assert!(!b.autocast_enabled().unwrap());

        let guard = a.autocast_region(AutocastMode::Bf16).unwrap();
        assert!(a.autocast_enabled().unwrap());
        assert!(b.autocast_enabled().unwrap());

        // Another thread using a clone still sees its own empty stack.
        let b_other = b.clone();
        let other_enabled = thread::spawn(move || b_other.autocast_enabled().unwrap())
            .join()
            .unwrap();
        assert!(!other_enabled);

        let x = host(b.budget(), DIRTY);
        let y = b.linear_forward(&x, &x).unwrap();
        assert_eq!(bits_of(&y), ONE);
        assert_eq!(y.compute_tag(), COMPUTE_BF16);

        drop(guard);
        assert!(!a.autocast_enabled().unwrap());
        assert!(!b.autocast_enabled().unwrap());
    }

    #[test]
    fn native_bf16_compute_emits_two_byte_bf16_and_halves_budget() {
        let n = 256usize;
        let f32_budget = Budget::new(1 << 20);
        let f32_ac = Autocast::new(Rec::new(f32_budget.clone()).taking_bf16());
        assert!(!f32_ac.native_bf16_compute());

        let bf16_budget = Budget::new(1 << 20);
        let bf16_ac = Autocast::new(Rec::new(bf16_budget.clone()).with_native_bf16_compute());
        assert!(bf16_ac.native_bf16_compute());

        let x_f32 =
            Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], &[16, 16], &f32_budget).unwrap();
        let w_f32 =
            Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], &[16, 16], &f32_budget).unwrap();
        let x_bf =
            Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], &[16, 16], &bf16_budget).unwrap();
        let w_bf =
            Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], &[16, 16], &bf16_budget).unwrap();

        let _g1 = f32_ac.autocast_region(AutocastMode::Bf16).unwrap();
        let base_f32 = f32_budget.live_bytes().unwrap();
        let y_f32 = f32_ac.linear_forward(&x_f32, &w_f32).unwrap();
        let held_f32 = f32_budget.live_bytes().unwrap() - base_f32;

        let _g2 = bf16_ac.autocast_region(AutocastMode::Bf16).unwrap();
        let base_bf = bf16_budget.live_bytes().unwrap();
        let y_bf = bf16_ac.linear_forward(&x_bf, &w_bf).unwrap();
        let held_bf = bf16_budget.live_bytes().unwrap() - base_bf;

        assert_eq!(y_f32.dtype(), DType::F32);
        assert_eq!(y_bf.dtype(), DType::Bf16);
        assert_eq!(y_bf.compute_tag(), COMPUTE_BF16);
        assert_eq!(bf16_ac.inner.casts.load(Ordering::Relaxed), 0);
        assert_eq!(bf16_ac.inner.to_bf16_calls.load(Ordering::Relaxed), 3);
        assert_eq!(held_f32, (n * 4) as u64);
        assert_eq!(held_bf, (n * 2) as u64);
        assert_eq!(held_bf * 2, held_f32);
        assert_eq!(bf16_ac.inner.seen_input.load(Ordering::Relaxed), ONE);
        assert_eq!(bf16_ac.inner.seen_weight.load(Ordering::Relaxed), ONE);

        // Passing the emitted Bf16 tensor into linear_backward reuses it without recasting.
        let before = bf16_ac.inner.to_bf16_calls.load(Ordering::Relaxed);
        let (gx, gw) = bf16_ac.linear_backward(&x_bf, &w_bf, &y_bf).unwrap();
        assert_eq!(gx.dtype(), DType::Bf16);
        assert_eq!(gw.dtype(), DType::F32);
        assert_eq!(bf16_ac.inner.casts.load(Ordering::Relaxed), 0);
        // Only x_bf, w_bf, and gx were cast; y_bf was already DType::Bf16.
        assert_eq!(
            bf16_ac.inner.to_bf16_calls.load(Ordering::Relaxed) - before,
            3
        );
        assert_eq!(bf16_ac.inner.to_f32_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn native_f16_compute_emits_two_byte_f16_and_halves_budget() {
        let n = 256usize;
        let f32_budget = Budget::new(1 << 20);
        let f32_ac = Autocast::new(Rec::new(f32_budget.clone()));
        assert!(!f32_ac.native_f16_compute());

        let f16_budget = Budget::new(1 << 20);
        let f16_ac = Autocast::new(Rec::new(f16_budget.clone()).with_native_f16_compute());
        assert!(f16_ac.native_f16_compute());

        let x_f32 =
            Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], &[16, 16], &f32_budget).unwrap();
        let w_f32 =
            Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], &[16, 16], &f32_budget).unwrap();
        let x_hf =
            Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], &[16, 16], &f16_budget).unwrap();
        let w_hf =
            Tensor::from_f32(&vec![f32::from_bits(DIRTY); n], &[16, 16], &f16_budget).unwrap();

        let _g1 = f32_ac.autocast_region(AutocastMode::F16).unwrap();
        assert_eq!(f32_ac.autocast_mode().unwrap(), AutocastMode::F16);
        let base_f32 = f32_budget.live_bytes().unwrap();
        let y_f32 = f32_ac.linear_forward(&x_f32, &w_f32).unwrap();
        let held_f32 = f32_budget.live_bytes().unwrap() - base_f32;

        let _g2 = f16_ac.autocast_region(AutocastMode::F16).unwrap();
        assert_eq!(f16_ac.autocast_mode().unwrap(), AutocastMode::F16);
        let base_hf = f16_budget.live_bytes().unwrap();
        let y_hf = f16_ac.linear_forward(&x_hf, &w_hf).unwrap();
        let held_hf = f16_budget.live_bytes().unwrap() - base_hf;

        assert_eq!(y_f32.dtype(), DType::F32);
        assert_eq!(y_f32.compute_tag(), COMPUTE_F16);
        assert_eq!(y_hf.dtype(), DType::F16);
        assert_eq!(y_hf.compute_tag(), COMPUTE_F16);
        assert_eq!(f16_ac.inner.cast_f16_calls.load(Ordering::Relaxed), 0);
        assert_eq!(f16_ac.inner.to_f16_calls.load(Ordering::Relaxed), 3);
        assert_eq!(held_f32, (n * 4) as u64);
        assert_eq!(held_hf, (n * 2) as u64);
        assert_eq!(held_hf * 2, held_f32);
        assert_eq!(f16_ac.inner.seen_input.load(Ordering::Relaxed), ONE);
        assert_eq!(f16_ac.inner.seen_weight.load(Ordering::Relaxed), ONE);

        // Passing the emitted F16 tensor into linear_backward reuses it without recasting.
        let before = f16_ac.inner.to_f16_calls.load(Ordering::Relaxed);
        let (gx, gw) = f16_ac.linear_backward(&x_hf, &w_hf, &y_hf).unwrap();
        assert_eq!(gx.dtype(), DType::F16);
        assert_eq!(gw.dtype(), DType::F32);
        assert_eq!(f16_ac.inner.cast_f16_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            f16_ac.inner.to_f16_calls.load(Ordering::Relaxed) - before,
            3
        );
    }

    #[test]
    fn panic_inside_held_sets_the_bit_without_poisoning_the_mutex() {
        let (autocast, _) = wrap(1 << 12);
        let shared = Arc::clone(&autocast.shared);
        let caught = catch_unwind(AssertUnwindSafe(|| {
            let _ = with_state(&shared, |_| -> Result<(), OjasError> {
                panic!("held");
            });
        }));
        assert!(caught.is_err());
        assert_ne!(
            autocast.shared.depth.load(Ordering::Acquire) & POISON_BIT,
            0
        );
        let mut held = lock(&autocast.shared).unwrap();
        assert!(held.guard.poisoned);
        held.disarm = true;
        assert!(matches!(
            autocast.autocast_enabled(),
            Err(OjasError::Poisoned)
        ));
    }

    #[test]
    fn panic_while_holding_the_raw_mutex_is_poison() {
        let (autocast, _) = wrap(1 << 12);
        let shared = Arc::clone(&autocast.shared);
        let _ = thread::spawn(move || {
            let _guard = shared.state.lock().unwrap();
            panic!("raw mutex");
        })
        .join();
        assert!(matches!(lock(&autocast.shared), Err(OjasError::Poisoned)));
        assert_ne!(
            autocast.shared.depth.load(Ordering::Acquire) & POISON_BIT,
            0
        );
    }

    #[test]
    fn fast_numerics_pass_through_and_off_linear_is_not_rounded() {
        let budget = Budget::new(1 << 16);
        let autocast = Autocast::new(Rec::new(budget.clone()).with_numerics(Numerics::Fast));
        assert_eq!(autocast.numerics(), Numerics::Fast);
        let x = host(&budget, DIRTY);
        let y = autocast.linear_forward(&x, &x).unwrap();
        assert_eq!(bits_of(&y), DIRTY);
        assert_eq!(y.compute_tag(), COMPUTE_F32);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 0);
        assert_eq!(autocast.inner.linear_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn bf16_region_rounds_linear_operands_and_the_activation() {
        let (autocast, budget) = wrap(1 << 16);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let x = host(&budget, DIRTY);
        let w = host(&budget, DIRTY);
        let y = autocast.linear_forward(&x, &w).unwrap();
        assert_eq!(autocast.inner.seen_input.load(Ordering::Relaxed), ONE);
        assert_eq!(autocast.inner.seen_weight.load(Ordering::Relaxed), ONE);
        assert_eq!(bits_of(&y), ONE);
        assert_eq!(y.compute_tag(), COMPUTE_BF16);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 3);
        assert_eq!(bits_of(&x), DIRTY);
    }

    /// A backend that takes `Bf16` operands widens them back to `f32`, so a
    /// region's operand copy is rounded `F32` storage there too: one 4-byte
    /// copy (`cast_bf16`), not a 2-byte `to_bf16` copy the op then widens
    /// into 4 more bytes. The bits are the same either way
    /// ([`crate::BackendCore::bf16_operands`]).
    #[test]
    fn a_region_rounds_in_f32_storage_even_when_the_backend_takes_bf16() {
        let budget = Budget::new(1 << 16);
        let autocast = Autocast::new(Rec::new(budget.clone()).taking_bf16());
        assert!(autocast.bf16_operands());
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let x = host(&budget, DIRTY);
        let w = host(&budget, DIRTY);
        let y = autocast.linear_forward(&x, &w).unwrap();
        assert_eq!(autocast.inner.seen_input.load(Ordering::Relaxed), ONE);
        assert_eq!(autocast.inner.seen_weight.load(Ordering::Relaxed), ONE);
        assert_eq!(bits_of(&y), ONE);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 3);
        let gy = host(&budget, DIRTY);
        autocast.linear_backward(&x, &w, &gy).unwrap();
        assert_eq!(autocast.inner.seen_input.load(Ordering::Relaxed), ONE);
        assert_eq!(autocast.inner.to_bf16_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_tagged_operand_is_not_cast_again() {
        let (autocast, budget) = wrap(1 << 16);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let x = host(&budget, ONE);
        tag(&x);
        let w = host(&budget, ONE);
        tag(&w);
        let y = autocast.linear_forward(&x, &w).unwrap();
        assert_eq!(y.compute_tag(), COMPUTE_BF16);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 1);
        let again = autocast.cast_bf16(&y).unwrap();
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 1);
        assert_eq!(again.compute_tag(), COMPUTE_BF16);
    }

    #[test]
    fn explicit_cast_outside_a_region_rounds_once() {
        let (autocast, budget) = wrap(1 << 16);
        let x = host(&budget, 0x3f81_8000);
        let y = autocast.cast_bf16(&x).unwrap();
        assert_eq!(bits_of(&y), 0x3f82_0000);
        assert_eq!(y.compute_tag(), COMPUTE_BF16);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 1);
    }

    /// Outside a region every method but `autocast_region` and `autocast_mode`
    /// (whose region stack this wrapper owns) reaches the inner backend, so a
    /// new trait method that `Autocast` forgets to forward runs the trait
    /// default here and fails this test.
    #[test]
    fn every_method_but_the_region_reaches_the_inner_backend() {
        use crate::backend::tests::{every_call_reaches_except, Marker};
        let inner = Marker {
            budget: Budget::new(1 << 10),
        };
        let wrapped = Autocast::new(&inner);
        let checked =
            every_call_reaches_except(&wrapped, &inner, &["autocast_region", "autocast_mode"]);
        assert_eq!(checked, crate::BACKEND_METHODS.len());
    }

    #[test]
    fn signalling_nan_cast_reaches_linear_as_non_finite() {
        let (autocast, budget) = wrap(1 << 16);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let x = host(&budget, 0x7f80_0001);
        let w = host(&budget, ONE);
        let err = autocast.linear_forward(&x, &w).unwrap_err();
        assert!(matches!(
            err,
            OjasError::NonFinite {
                op: "linear_forward"
            }
        ));
        assert_eq!(autocast.inner.linear_calls.load(Ordering::Relaxed), 1);
        assert!(autocast.inner.casts.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn cast_capacity_does_not_call_linear_or_keep_the_charge() {
        let budget = Budget::new(8);
        let autocast = Autocast::new(Rec::new(budget.clone()));
        let x = host(&budget, ONE);
        let w = host(&budget, DIRTY);
        assert_eq!(budget.live_bytes().unwrap(), 8);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let err = autocast.linear_forward(&x, &w).unwrap_err();
        assert!(matches!(
            err,
            OjasError::CapacityExceeded {
                requested: 4,
                cap: 8,
                live: 8,
                ..
            }
        ));
        assert_eq!(autocast.inner.linear_calls.load(Ordering::Relaxed), 0);
        assert_eq!(budget.live_bytes().unwrap(), 8);
    }

    #[derive(Debug)]
    struct FakeDev {
        backend: BackendId,
        bytes: Vec<u8>,
        reads: AtomicU64,
    }

    impl DeviceBuffer for FakeDev {
        fn backend(&self) -> BackendId {
            self.backend
        }
        fn byte_len(&self) -> usize {
            self.bytes.len()
        }
        fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, OjasError> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let end = offset
                .checked_add(len)
                .ok_or_else(|| OjasError::OutOfRange {
                    op: "read_bytes",
                    detail: "offset overflow".into(),
                })?;
            if end > self.bytes.len() {
                return Err(OjasError::OutOfRange {
                    op: "read_bytes",
                    detail: "read past the buffer".into(),
                });
            }
            Ok(self.bytes[offset..end].to_vec())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn device_linear_refuses_without_a_readback() {
        let (autocast, budget) = wrap(1 << 16);
        let device = Arc::new(FakeDev {
            backend: BackendId::Metal,
            bytes: vec![0; 4],
            reads: AtomicU64::new(0),
        });
        let x = Tensor::from_device(device.clone(), &[1], DType::F32, &budget).unwrap();
        let w = host(&budget, ONE);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let err = autocast.linear_forward(&x, &w).unwrap_err();
        assert!(matches!(
            err,
            OjasError::Unsupported {
                op: "cast_bf16",
                ..
            }
        ));
        assert_eq!(autocast.inner.linear_calls.load(Ordering::Relaxed), 0);
        assert_eq!(device.reads.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn permute_keeps_a_signalling_nan_and_the_tag() {
        let (autocast, budget) = wrap(1 << 16);
        let values = Tensor::from_f32(&[f32::from_bits(0x7f80_0001), 1.0], &[2], &budget).unwrap();
        tag(&values);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let out = autocast.permute(&values, &[0]).unwrap();
        assert_eq!(out.to_f32_vec().unwrap()[0].to_bits(), 0x7f80_0001);
        assert_eq!(out.compute_tag(), COMPUTE_BF16);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn master_grads_stay_f32_and_activation_grads_round() {
        let (autocast, budget) = wrap(1 << 16);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let input = host(&budget, DIRTY);
        let weight = host(&budget, DIRTY);
        let grad = host(&budget, DIRTY);
        let (grad_input, grad_weight) = autocast.linear_backward(&input, &weight, &grad).unwrap();
        assert_eq!(bits_of(&grad_input), ONE);
        assert_eq!(grad_input.compute_tag(), COMPUTE_BF16);
        assert_eq!(bits_of(&grad_weight), DIRTY);
        assert_eq!(grad_weight.compute_tag(), COMPUTE_F32);
        assert_eq!(autocast.inner.seen_input.load(Ordering::Relaxed), ONE);
    }

    #[test]
    fn sdpa_and_cached_attention_round_copies_and_leave_the_cache() {
        let (autocast, budget) = wrap(1 << 16);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let q = host(&budget, DIRTY);
        let k = host(&budget, DIRTY);
        let v = host(&budget, DIRTY);
        let (out, lse) = autocast.causal_sdpa_forward(&q, &k, &v, None).unwrap();
        assert_eq!(out.compute_tag(), COMPUTE_BF16);
        assert_eq!(bits_of(&out), ONE);
        // The log-sum-exp is never rounded, on the way out or back in.
        assert_eq!(lse.compute_tag(), COMPUTE_F32);
        assert_eq!(bits_of(&lse), DIRTY);
        assert_eq!(autocast.inner.seen_k.load(Ordering::Relaxed), ONE);
        assert_eq!(bits_of(&k), DIRTY);
        let (gq, gk, gv) = autocast
            .causal_sdpa_backward(&q, &k, &v, &out, &lse, &out, None)
            .unwrap();
        assert_eq!(autocast.inner.seen_lse.load(Ordering::Relaxed), DIRTY);
        assert_eq!(gq.compute_tag(), COMPUTE_BF16);
        assert_eq!(gk.compute_tag(), COMPUTE_BF16);
        assert_eq!(gv.compute_tag(), COMPUTE_BF16);
        let cached = autocast
            .cached_attention_forward(&q, &k, &v, 1, None)
            .unwrap();
        assert_eq!(cached.compute_tag(), COMPUTE_BF16);
        assert_eq!(bits_of(&k), DIRTY);
        assert_eq!(autocast.inner.seen_k.load(Ordering::Relaxed), ONE);
    }

    #[test]
    fn gate_skips_bias_and_keeps_weight_grads_and_scales() {
        let (autocast, budget) = wrap(1 << 20);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let input = host(&budget, DIRTY);
        let weight = host(&budget, DIRTY);
        let bias = host(&budget, DIRTY);
        let attn = host(&budget, DIRTY);
        let (out, scales) = autocast
            .per_head_sigmoid_gate_forward_saving(&input, &weight, &bias, &attn)
            .unwrap();
        assert_eq!(autocast.inner.saving_calls.load(Ordering::Relaxed), 1);
        assert_eq!(autocast.inner.seen_bias.load(Ordering::Relaxed), DIRTY);
        assert_eq!(autocast.inner.seen_input.load(Ordering::Relaxed), ONE);
        assert_eq!(autocast.inner.seen_weight.load(Ordering::Relaxed), ONE);
        assert_eq!(out.compute_tag(), COMPUTE_BF16);
        let scales = scales.unwrap();
        assert_eq!(bits_of(&scales), DIRTY);
        assert_eq!(scales.compute_tag(), COMPUTE_F32);
        autocast.inner.seen_weight.store(0, Ordering::Relaxed);
        autocast.inner.seen_bias.store(0, Ordering::Relaxed);
        let grad = autocast
            .per_head_sigmoid_gate_backward_saved(&input, &weight, &bias, &attn, &out, &scales)
            .unwrap();
        assert_eq!(autocast.inner.saved_calls.load(Ordering::Relaxed), 1);
        assert_eq!(autocast.inner.seen_weight.load(Ordering::Relaxed), ONE);
        assert_eq!(autocast.inner.seen_bias.load(Ordering::Relaxed), DIRTY);
        assert_eq!(autocast.inner.scale_bits.load(Ordering::Relaxed), DIRTY);
        assert_eq!(grad.input.compute_tag(), COMPUTE_BF16);
        assert_eq!(grad.attn_out.compute_tag(), COMPUTE_BF16);
        assert_eq!(grad.weight.compute_tag(), COMPUTE_F32);
        assert_eq!(bits_of(&grad.weight), DIRTY);
        assert_eq!(grad.bias.compute_tag(), COMPUTE_F32);
        assert_eq!(bits_of(&grad.bias), DIRTY);
    }

    #[test]
    fn gate_backward_rounds_weight_and_skips_bias() {
        let (autocast, budget) = wrap(1 << 20);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let input = host(&budget, DIRTY);
        let weight = host(&budget, DIRTY);
        let bias = host(&budget, DIRTY);
        let attn = host(&budget, DIRTY);
        let grad_output = host(&budget, DIRTY);
        let grad = autocast
            .per_head_sigmoid_gate_backward(&input, &weight, &bias, &attn, &grad_output)
            .unwrap();
        assert_eq!(autocast.inner.seen_input.load(Ordering::Relaxed), ONE);
        assert_eq!(autocast.inner.seen_weight.load(Ordering::Relaxed), ONE);
        assert_eq!(autocast.inner.seen_bias.load(Ordering::Relaxed), DIRTY);
        assert_eq!(autocast.inner.seen_attn.load(Ordering::Relaxed), ONE);
        assert_eq!(autocast.inner.grad_bits.load(Ordering::Relaxed), ONE);
        assert_eq!(grad.input.compute_tag(), COMPUTE_BF16);
        assert_eq!(bits_of(&grad.input), ONE);
        assert_eq!(grad.attn_out.compute_tag(), COMPUTE_BF16);
        assert_eq!(bits_of(&grad.attn_out), ONE);
        assert_eq!(grad.weight.compute_tag(), COMPUTE_F32);
        assert_eq!(bits_of(&grad.weight), DIRTY);
        assert_eq!(grad.bias.compute_tag(), COMPUTE_F32);
        assert_eq!(bits_of(&grad.bias), DIRTY);
    }

    #[test]
    fn promotion_follows_tagged_activations_only() {
        let (autocast, budget) = wrap(1 << 20);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let tagged_one = host(&budget, ONE);
        tag(&tagged_one);
        let dirty = host(&budget, DIRTY);
        let sum = autocast.residual_add_forward(&tagged_one, &dirty).unwrap();
        let raw = f32::from_bits(ONE) + f32::from_bits(DIRTY);
        assert_eq!(bits_of(&sum), raw.to_bits());
        assert_eq!(sum.compute_tag(), COMPUTE_F32);

        let both = host(&budget, ONE);
        tag(&both);
        let other = host(&budget, 0x3f00_0000);
        tag(&other);
        let product = autocast.mul_forward(&both, &other).unwrap();
        assert_eq!(product.compute_tag(), COMPUTE_BF16);
        assert_eq!(bits_of(&product) & 0xffff, 0);

        let x = Tensor::from_f32(
            &[f32::from_bits(DIRTY), f32::from_bits(DIRTY)],
            &[2],
            &budget,
        )
        .unwrap();
        let cos = Tensor::from_f32(&[1.0, 1.0], &[2], &budget).unwrap();
        let sin = Tensor::from_f32(&[0.0, 0.0], &[2], &budget).unwrap();
        tag(&cos);
        tag(&sin);
        let rotated = autocast.rope_half_split_forward(&x, &cos, &sin).unwrap();
        assert_eq!(rotated.to_f32_vec().unwrap()[0].to_bits(), DIRTY);
        assert_eq!(rotated.compute_tag(), COMPUTE_F32);

        let value = host(&budget, ONE);
        let value0 = host(&budget, 0x4000_0000);
        tag(&value);
        tag(&value0);
        let lambda = host(&budget, DIRTY);
        let blended = autocast
            .value_residual_blend_forward(&value, &value0, &lambda)
            .unwrap();
        let s = sigmoid(f32::from_bits(DIRTY));
        let expect = (1.0 - s) * 1.0 + s * 2.0;
        assert_eq!(bits_of(&blended), expect.to_bits());
        assert_eq!(blended.compute_tag(), COMPUTE_F32);
        // The mul above is the only cast: its product is a new untagged tensor.
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn silu_of_a_tagged_input_rounds_and_an_untagged_one_does_not() {
        let (autocast, budget) = wrap(1 << 16);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let tagged = host(&budget, ONE);
        tag(&tagged);
        let out = autocast.silu_forward(&tagged).unwrap();
        let raw = 1.0 * sigmoid(1.0);
        assert_ne!(raw.to_bits() & 0xffff, 0);
        assert_eq!(bits_of(&out), round_f32_to_bf16(raw).to_bits());
        assert_eq!(out.compute_tag(), COMPUTE_BF16);
        let plain = host(&budget, ONE);
        let left = autocast.silu_forward(&plain).unwrap();
        assert_eq!(bits_of(&left), raw.to_bits());
        assert_eq!(left.compute_tag(), COMPUTE_F32);
    }

    #[test]
    fn fp32_ops_do_not_round_and_clear_tags_only_after_success() {
        let (autocast, budget) = wrap(1 << 20);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let table = Tensor::from_f32(&[1.5, 2.5], &[2, 1], &budget).unwrap();
        let ids = Tensor::from_u32(&[1], &[1], &budget).unwrap();
        let embedded = autocast.embedding_forward(&table, &ids).unwrap();
        assert_eq!(embedded.to_f32_vec().unwrap(), vec![2.5]);
        assert_eq!(embedded.compute_tag(), COMPUTE_F32);

        let row = Tensor::from_f32(&[3.0, 4.0], &[2], &budget).unwrap();
        let weight = Tensor::from_f32(&[1.0, 1.0], &[2], &budget).unwrap();
        tag(&row);
        let normed = autocast.rms_norm_forward(&row, &weight, 1e-6).unwrap();
        assert_eq!(normed.compute_tag(), COMPUTE_F32);
        assert_ne!(normed.to_f32_vec().unwrap()[0].to_bits() & 0xffff, 0);

        let logits = Tensor::from_f32(&[0.0, 0.0], &[1, 2], &budget).unwrap();
        let targets = Tensor::from_u32(&[0], &[1], &budget).unwrap();
        let loss = autocast
            .cross_entropy_mean_forward(&logits, &targets, None)
            .unwrap();
        assert!(loss.to_f32_vec().unwrap()[0].is_finite());
        assert_eq!(loss.compute_tag(), COMPUTE_F32);

        // A gradient not tagged bf16 takes the inner f32 sum, unrounded.
        let mut acc = host(&budget, ONE);
        tag(&acc);
        let plain = host(&budget, DIRTY);
        let before = autocast.inner.casts.load(Ordering::Relaxed);
        autocast.accumulate_grad(&mut acc, &plain).unwrap();
        let raw = f32::from_bits(ONE) + f32::from_bits(DIRTY);
        assert_eq!(bits_of(&acc), raw.to_bits());
        assert_eq!(acc.compute_tag(), COMPUTE_F32);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), before);
        // Two bf16-tagged gradients inside the region are a tape's fan-in:
        // the bits and tag of `residual_add_forward` here.
        let mut acc = host(&budget, ONE);
        tag(&acc);
        let grad = host(&budget, DIRTY);
        tag(&grad);
        let fan_in = autocast.residual_add_forward(&acc, &grad).unwrap();
        autocast.accumulate_grad(&mut acc, &grad).unwrap();
        assert_eq!(bits_of(&acc), bits_of(&fan_in));
        assert_eq!(acc.compute_tag(), fan_in.compute_tag());
        let before = autocast.inner.casts.load(Ordering::Relaxed);
        let wrong = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
        tag(&acc);
        assert!(autocast.accumulate_grad(&mut acc, &wrong).is_err());
        assert_eq!(acc.compute_tag(), COMPUTE_BF16);

        let mut param = host(&budget, ONE);
        let mut moment1 = host(&budget, ONE);
        let mut moment2 = host(&budget, ONE);
        let step_grad = host(&budget, DIRTY);
        tag(&param);
        tag(&moment1);
        tag(&moment2);
        autocast
            .adamw_step(
                &mut param,
                &step_grad,
                &mut moment1,
                &mut moment2,
                0,
                AdamWConfig::nanolab(1e-3, 0.0),
            )
            .unwrap();
        assert_eq!(autocast.inner.grad_bits.load(Ordering::Relaxed), DIRTY);
        assert_eq!(param.compute_tag(), COMPUTE_F32);
        assert_eq!(moment1.compute_tag(), COMPUTE_F32);
        assert_eq!(moment2.compute_tag(), COMPUTE_F32);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), before);

        tag(&param);
        tag(&moment1);
        tag(&moment2);
        {
            let mut batch = [crate::AdamWBatchEntry {
                param: &mut param,
                grad: &step_grad,
                moment1: &mut moment1,
                moment2: &mut moment2,
                config: AdamWConfig::nanolab(1e-3, 0.0),
            }];
            autocast.adamw_step_batch(&mut batch, 0, 0.5).unwrap();
        }
        assert_eq!(param.compute_tag(), COMPUTE_F32);
        assert_eq!(moment1.compute_tag(), COMPUTE_F32);
        assert_eq!(moment2.compute_tag(), COMPUTE_F32);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), before);

        let mut momentum = host(&budget, ONE);
        tag(&param);
        tag(&momentum);
        autocast
            .muon_ns5_step(
                &mut param,
                &step_grad,
                &mut momentum,
                MuonNs5Config::nanolab_default(),
            )
            .unwrap();
        assert_eq!(autocast.inner.grad_bits.load(Ordering::Relaxed), DIRTY);
        assert_eq!(param.compute_tag(), COMPUTE_F32);
        assert_eq!(momentum.compute_tag(), COMPUTE_F32);

        let nan = host(&budget, 0x7f80_0001);
        tag(&param);
        let err = autocast
            .adamw_step(
                &mut param,
                &nan,
                &mut moment1,
                &mut moment2,
                0,
                AdamWConfig::nanolab(1e-3, 0.0),
            )
            .unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { op: "adamw_step" }));
        assert_eq!(param.compute_tag(), COMPUTE_BF16);

        let mut clipped = host(&budget, DIRTY);
        tag(&clipped);
        let norm = autocast
            .clip_grad_norm(std::slice::from_mut(&mut clipped), 1.0)
            .unwrap();
        assert_eq!(norm, 1.0);
        assert_eq!(bits_of(&clipped), DIRTY);
        assert_eq!(clipped.compute_tag(), COMPUTE_F32);

        let mut cache = host(&budget, ONE);
        tag(&cache);
        let src = host(&budget, DIRTY);
        tag(&src);
        autocast.kv_cache_write(&mut cache, &src, 0).unwrap();
        assert_eq!(bits_of(&cache), DIRTY);
        assert_eq!(cache.compute_tag(), COMPUTE_F32);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), before);
    }

    #[test]
    fn fused_loss_rounds_activation_grad_only() {
        let (autocast, budget) = wrap(1 << 16);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let input = host(&budget, DIRTY);
        let weight = host(&budget, DIRTY);
        let targets = Tensor::from_u32(&[0], &[1], &budget).unwrap();
        let out = autocast
            .linear_cross_entropy_mean(
                &input,
                &weight,
                &targets,
                None,
                CeChunk { rows: 1, cols: 1 },
                CeGrads::BOTH,
            )
            .unwrap();
        assert_eq!(bits_of(&out.loss), DIRTY);
        assert_eq!(out.loss.compute_tag(), COMPUTE_F32);
        let grad_input = out.grad_input.unwrap();
        let grad_weight = out.grad_weight.unwrap();
        assert_eq!(bits_of(&grad_input), ONE);
        assert_eq!(grad_input.compute_tag(), COMPUTE_BF16);
        assert_eq!(bits_of(&grad_weight), DIRTY);
        assert_eq!(grad_weight.compute_tag(), COMPUTE_F32);
        assert_eq!(autocast.inner.seen_input.load(Ordering::Relaxed), ONE);
    }

    #[test]
    fn storage_tag_follows_reshape_and_clears_on_mutation() {
        let budget = Budget::new(1 << 16);
        let tensor = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
        assert!(!tensor.bf16_exact());
        tag(&tensor);
        assert!(tensor.bf16_exact());
        let viewed = tensor.reshape(&[1, 2]).unwrap();
        assert_eq!(viewed.compute_tag(), COMPUTE_BF16);
        assert!(viewed.bf16_exact());
        viewed.set_compute_tag(COMPUTE_F32);
        assert_eq!(tensor.compute_tag(), COMPUTE_F32);
        assert!(!tensor.bf16_exact());
        drop(viewed);

        tag(&tensor);
        let mut unique = tensor;
        unique.f32_slice_mut().unwrap()[0] = 3.0;
        assert_eq!(unique.compute_tag(), COMPUTE_F32);
        assert!(!unique.bf16_exact());

        let shared = host(&budget, ONE);
        tag(&shared);
        let mut alias = shared.clone();
        assert!(alias.f32_slice_mut().is_err());
        assert_eq!(shared.compute_tag(), COMPUTE_BF16);
        assert_eq!(alias.compute_tag(), COMPUTE_BF16);

        let mut host_tensor = host(&budget, ONE);
        tag(&host_tensor);
        assert!(matches!(
            host_tensor.device_buffer_mut(),
            Err(OjasError::Placement { .. })
        ));
        assert_eq!(host_tensor.compute_tag(), COMPUTE_BF16);

        let device = Arc::new(FakeDev {
            backend: BackendId::Wgpu,
            bytes: vec![0; 4],
            reads: AtomicU64::new(0),
        });
        let extra = Arc::clone(&device);
        let mut device_tensor = Tensor::from_device(device, &[1], DType::F32, &budget).unwrap();
        tag(&device_tensor);
        assert!(device_tensor.device_buffer_mut().is_err());
        assert_eq!(device_tensor.compute_tag(), COMPUTE_F32);
        drop(extra);

        let device = Arc::new(FakeDev {
            backend: BackendId::Wgpu,
            bytes: vec![0; 4],
            reads: AtomicU64::new(0),
        });
        let mut device_tensor = Tensor::from_device(device, &[1], DType::F32, &budget).unwrap();
        tag(&device_tensor);
        device_tensor.device_buffer_mut().unwrap();
        assert_eq!(device_tensor.compute_tag(), COMPUTE_F32);
    }

    #[test]
    fn upload_and_download_copy_the_tag_without_rounding() {
        let (autocast, budget) = wrap(1 << 12);
        let _guard = autocast.autocast_region(AutocastMode::Bf16).unwrap();
        let tensor = host(&budget, DIRTY);
        tag(&tensor);
        let up = autocast.upload(&tensor).unwrap();
        assert_eq!(bits_of(&up), DIRTY);
        assert_eq!(up.compute_tag(), COMPUTE_BF16);
        let down = autocast.download(&tensor).unwrap();
        assert_eq!(bits_of(&down), DIRTY);
        assert_eq!(down.compute_tag(), COMPUTE_BF16);
        assert_eq!(autocast.inner.casts.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn native_bf16_compute_chains_f32_boundary_ops_with_numerical_parity() {
        let f32_budget = Budget::new(1 << 20);
        let f32_ac = Autocast::new(Rec::new(f32_budget.clone()).taking_bf16());
        let bf16_budget = Budget::new(1 << 20);
        let bf16_ac = Autocast::new(Rec::new(bf16_budget.clone()).with_native_bf16_compute());

        let make = |budget: &Budget, shape: &[usize], vals: &[f32]| {
            Tensor::from_f32(vals, shape, budget).unwrap()
        };
        let x_vals = [1.25f32, -0.75, 0.5, 2.0, -1.5, 0.25, 0.75, -0.5];
        let w_vals = [
            0.5f32, -0.25, 0.75, 1.0, 0.25, 0.5, -0.5, 0.75, 1.0, -0.75, 0.25, 0.5, -0.25, 0.75,
            0.5, -1.0,
        ];
        let rms_w_vals = [1.0f32, 0.5, 1.5, 0.75];
        let cos_vals = [1.0f32, 0.5, 0.875, 0.25, 0.5, 1.0, 0.25, 0.875];
        let sin_vals = [0.0f32, 0.5, 0.25, 0.75, 0.5, 0.0, 0.75, 0.25];
        let bias_vals = [0.125f32, -0.25, 0.5, 0.25];

        let run_chain = |ac: &Autocast<Rec>, budget: &Budget| {
            let x = make(budget, &[2, 4], &x_vals);
            let w = make(budget, &[4, 4], &w_vals);
            let rms_w = make(budget, &[4], &rms_w_vals);
            let cos = make(budget, &[2, 4], &cos_vals);
            let sin = make(budget, &[2, 4], &sin_vals);
            let bias = make(budget, &[4], &bias_vals);
            let targets = Tensor::from_u32(&[1, 2], &[2], budget).unwrap();

            let _guard = ac.autocast_region(AutocastMode::Bf16).unwrap();

            // 1. linear_forward -> DType::Bf16 when native_bf16_compute() is true.
            let lin = ac.linear_forward(&x, &w).unwrap();
            let lin2 = ac.linear_forward(&lin, &w).unwrap();
            assert_eq!(
                ac.inner.to_f32_calls.load(Ordering::Relaxed),
                0,
                "consecutive matmuls must not widen bf16 tensors"
            );

            // 2. rms_norm_forward on bf16 activation.
            let normed = ac.rms_norm_forward(&lin, &rms_w, 1e-5).unwrap();

            // 3. silu_forward + silu_backward on bf16 activation (pointwise promotion).
            let act = ac.silu_forward(&lin).unwrap();
            let d_act = ac.silu_backward(&lin, &lin2).unwrap();

            // 4. residual_add_forward with two bf16 activations and with mixed f32/bf16.
            let res_both_bf = ac.residual_add_forward(&lin, &lin2).unwrap();
            let res_mixed = ac.residual_add_forward(&x, &lin).unwrap();

            // 5. linear_accumulate (f32 acc + bf16 product, and bf16 acc + bf16 product).
            let mut acc_f32 = make(budget, &[2, 4], &x_vals);
            ac.linear_accumulate(&mut acc_f32, &x, &w).unwrap();
            let mut acc_bf = lin.clone();
            ac.linear_accumulate(&mut acc_bf, &x, &w).unwrap();

            // 6. per_head_sigmoid_gate_forward & backward on bf16 activations (via prep).
            let gated = ac
                .per_head_sigmoid_gate_forward(&lin, &w, &bias, &lin2)
                .unwrap();
            let gated_grad = ac
                .per_head_sigmoid_gate_backward(&lin, &w, &bias, &lin2, &lin)
                .unwrap();

            // 7. linear_cross_entropy_mean on bf16 input (via prep) with F32 weight.
            let lce = ac
                .linear_cross_entropy_mean(
                    &lin,
                    &w,
                    &targets,
                    None,
                    CeChunk { rows: 2, cols: 2 },
                    CeGrads::BOTH,
                )
                .unwrap();

            // 8. cross_entropy_mean_forward, rope_half_split_forward, permute on bf16 activation.
            let ce = ac.cross_entropy_mean_forward(&lin, &targets, None).unwrap();
            let roped = ac.rope_half_split_forward(&lin, &cos, &sin).unwrap();
            let permed = ac.permute(&lin, &[1, 0]).unwrap();

            // 9. accumulate_grad fan-in with two bf16-tagged gradients.
            let mut grad_acc = lin.clone();
            ac.accumulate_grad(&mut grad_acc, &lin2).unwrap();

            (
                lin,
                normed,
                act,
                d_act,
                res_both_bf,
                res_mixed,
                acc_f32,
                acc_bf,
                gated,
                gated_grad,
                lce,
                ce,
                roped,
                permed,
                grad_acc,
            )
        };

        let (
            f_lin,
            f_normed,
            f_act,
            f_d_act,
            f_res_both,
            f_res_mixed,
            f_acc_f32,
            f_acc_bf,
            f_gated,
            f_gated_grad,
            f_lce,
            f_ce,
            f_roped,
            f_permed,
            f_grad_acc,
        ) = run_chain(&f32_ac, &f32_budget);

        let (
            b_lin,
            b_normed,
            b_act,
            b_d_act,
            b_res_both,
            b_res_mixed,
            b_acc_f32,
            b_acc_bf,
            b_gated,
            b_gated_grad,
            b_lce,
            b_ce,
            b_roped,
            b_permed,
            b_grad_acc,
        ) = run_chain(&bf16_ac, &bf16_budget);

        // Matmul output stays 2-byte Bf16 when native_bf16_compute() is true.
        assert_eq!(f_lin.dtype(), DType::F32);
        assert_eq!(b_lin.dtype(), DType::Bf16);
        assert_eq!(b_lin.compute_tag(), COMPUTE_BF16);

        // Zero to_f32 calls when native_bf16_compute() is false.
        assert_eq!(f32_ac.inner.to_f32_calls.load(Ordering::Relaxed), 0);
        // Widening occurred at F32 boundaries when native_bf16_compute() is true.
        assert!(bf16_ac.inner.to_f32_calls.load(Ordering::Relaxed) > 0);

        // Exact bit-for-bit numerical parity and identical compute_tags across all ops.
        let as_f32_bits = |t: &Tensor| -> Vec<u32> {
            match t.dtype() {
                DType::F32 => t.f32_slice().unwrap().iter().map(|v| v.to_bits()).collect(),
                DType::Bf16 => t
                    .bf16_slice()
                    .unwrap()
                    .iter()
                    .map(|&b| bf16_to_f32(b).to_bits())
                    .collect(),
                other => panic!("unexpected dtype {other:?}"),
            }
        };
        let assert_parity = |name: &str, expected: &Tensor, actual: &Tensor| {
            assert_eq!(
                as_f32_bits(expected),
                as_f32_bits(actual),
                "{name} values diverged"
            );
            assert_eq!(
                expected.compute_tag(),
                actual.compute_tag(),
                "{name} compute_tag diverged"
            );
        };

        assert_parity("linear_forward", &f_lin, &b_lin);
        assert_parity("rms_norm_forward", &f_normed, &b_normed);
        assert_parity("silu_forward", &f_act, &b_act);
        assert_parity("silu_backward", &f_d_act, &b_d_act);
        assert_parity("residual_add_forward(bf, bf)", &f_res_both, &b_res_both);
        assert_parity("residual_add_forward(f32, bf)", &f_res_mixed, &b_res_mixed);
        assert_parity("linear_accumulate(f32 acc)", &f_acc_f32, &b_acc_f32);
        assert_parity("linear_accumulate(bf16 acc)", &f_acc_bf, &b_acc_bf);
        assert_parity("per_head_sigmoid_gate_forward", &f_gated, &b_gated);
        assert_parity(
            "per_head_sigmoid_gate_backward.input",
            &f_gated_grad.input,
            &b_gated_grad.input,
        );
        assert_parity(
            "per_head_sigmoid_gate_backward.weight",
            &f_gated_grad.weight,
            &b_gated_grad.weight,
        );
        assert_parity(
            "per_head_sigmoid_gate_backward.bias",
            &f_gated_grad.bias,
            &b_gated_grad.bias,
        );
        assert_parity(
            "per_head_sigmoid_gate_backward.attn_out",
            &f_gated_grad.attn_out,
            &b_gated_grad.attn_out,
        );
        assert_parity("linear_cross_entropy_mean.loss", &f_lce.loss, &b_lce.loss);
        assert_parity(
            "linear_cross_entropy_mean.grad_input",
            f_lce.grad_input.as_ref().unwrap(),
            b_lce.grad_input.as_ref().unwrap(),
        );
        assert_parity(
            "linear_cross_entropy_mean.grad_weight",
            f_lce.grad_weight.as_ref().unwrap(),
            b_lce.grad_weight.as_ref().unwrap(),
        );
        assert_parity("cross_entropy_mean_forward", &f_ce, &b_ce);
        assert_parity("rope_half_split_forward", &f_roped, &b_roped);
        assert_parity("permute", &f_permed, &b_permed);
        assert_parity("accumulate_grad", &f_grad_acc, &b_grad_acc);
    }

    #[test]
    fn untagged_bf16_is_not_widened_or_recomputed_outside_region() {
        let budget = Budget::new(1 << 20);
        let ac = Autocast::new(Rec::new(budget.clone()).with_native_bf16_compute());

        let x = Tensor::from_f32(
            &[1.25, -0.75, 0.5, 2.0, -1.5, 0.25, 0.75, -0.5],
            &[2, 4],
            &budget,
        )
        .unwrap();
        let w = Tensor::from_f32(&[1.0, 0.5, 1.5, 0.75], &[4], &budget).unwrap();
        let untagged_bf16 = ac.to_bf16(&x).unwrap();
        assert_eq!(untagged_bf16.dtype(), DType::Bf16);
        assert_eq!(untagged_bf16.compute_tag(), COMPUTE_F32);

        // Outside a region, an untagged caller-owned Bf16 tensor must NOT be
        // widened at F32-only boundaries so the inner dtype contract is kept.
        let err = ac.rms_norm_forward(&untagged_bf16, &w, 1e-5).unwrap_err();
        assert!(matches!(err, OjasError::Dtype { .. }), "got {err:?}");
        assert_eq!(ac.inner.to_f32_calls.load(Ordering::Relaxed), 0);

        // Outside a region, an untagged Bf16 `output` in causal_sdpa_backward
        // must pass through directly (no recompute, no bf16 emit rounding).
        let q = Tensor::from_f32(&[0.5; 16], &[1, 2, 2, 4], &budget).unwrap();
        let k = q.clone();
        let v = q.clone();
        let lse = Tensor::from_f32(&[0.25; 4], &[1, 2, 2], &budget).unwrap();
        let untagged_out = ac.to_bf16(&q).unwrap();
        let (gq, _, _) = ac
            .causal_sdpa_backward(&q, &k, &v, &untagged_out, &lse, &q, None)
            .unwrap();
        assert_eq!(gq.dtype(), DType::F32);
        assert_eq!(gq.compute_tag(), COMPUTE_F32);

        // By contrast, an autocast-emitted Bf16 `output` (tagged COMPUTE_BF16)
        // from a forward region MUST trigger recompute + emit_rounded even when
        // backward runs after the region closes, and MUST widen at F32 boundaries.
        let (tagged_out, saved_lse) = {
            let _guard = ac.autocast_region(AutocastMode::Bf16).unwrap();
            ac.causal_sdpa_forward(&q, &k, &v, None).unwrap()
        };
        assert_eq!(tagged_out.dtype(), DType::Bf16);
        assert_eq!(tagged_out.compute_tag(), COMPUTE_BF16);

        let (gq_recomp, _, _) = ac
            .causal_sdpa_backward(&q, &k, &v, &tagged_out, &saved_lse, &q, None)
            .unwrap();
        assert_eq!(gq_recomp.dtype(), DType::Bf16);
        assert_eq!(gq_recomp.compute_tag(), COMPUTE_BF16);

        let lin_out = {
            let _guard = ac.autocast_region(AutocastMode::Bf16).unwrap();
            let lin_w = Tensor::from_f32(&[0.5; 16], &[4, 4], &budget).unwrap();
            ac.linear_forward(&x, &lin_w).unwrap()
        };
        assert_eq!(lin_out.dtype(), DType::Bf16);
        assert_eq!(lin_out.compute_tag(), COMPUTE_BF16);
        let normed = ac.rms_norm_forward(&lin_out, &w, 1e-5).unwrap();
        assert_eq!(normed.dtype(), DType::F32);
        assert!(ac.inner.to_f32_calls.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn f16_attention_backward_recomputes_and_emits_in_f16() {
        // Both emulated F32-backed F16 and native DType::F16 paths must
        // recompute and emit gradients in F16 without any BF16 casts.
        for native in [false, true] {
            let budget = Budget::new(1 << 20);
            let rec = if native {
                Rec::new(budget.clone()).with_native_f16_compute()
            } else {
                Rec::new(budget.clone())
            };
            let ac = Autocast::new(rec);
            let q = Tensor::from_f32(&[f32::from_bits(DIRTY); 16], &[1, 2, 2, 4], &budget).unwrap();
            let k = q.clone();
            let v = q.clone();
            let grad_out = q.clone();
            let bias =
                Tensor::from_f32(&[f32::from_bits(DIRTY); 8], &[1, 2, 2, 2], &budget).unwrap();

            let (sdpa_out, sdpa_lse) = {
                let _guard = ac.autocast_region(AutocastMode::F16).unwrap();
                ac.causal_sdpa_forward(&q, &k, &v, None).unwrap()
            };
            let expected_dtype = if native { DType::F16 } else { DType::F32 };
            assert_eq!(sdpa_out.dtype(), expected_dtype);
            assert_eq!(sdpa_out.compute_tag(), COMPUTE_F16);

            // Backward runs outside any active region, driven solely by output's COMPUTE_F16 tag.
            let (gq, gk, gv) = ac
                .causal_sdpa_backward(&q, &k, &v, &sdpa_out, &sdpa_lse, &grad_out, None)
                .unwrap();
            for g in [&gq, &gk, &gv] {
                assert_eq!(g.dtype(), expected_dtype);
                assert_eq!(g.compute_tag(), COMPUTE_F16);
            }
            assert_eq!(ac.inner.casts.load(Ordering::Relaxed), 0);
            assert_eq!(ac.inner.to_bf16_calls.load(Ordering::Relaxed), 0);
            if native {
                assert!(ac.inner.to_f16_calls.load(Ordering::Relaxed) > 0);
            } else {
                assert!(ac.inner.cast_f16_calls.load(Ordering::Relaxed) > 0);
            }

            let opts = AttentionOpts {
                bias: Some(&bias),
                ..AttentionOpts::default()
            };
            let (attn_out, attn_lse) = {
                let _guard = ac.autocast_region(AutocastMode::F16).unwrap();
                ac.attention_forward_saving(&q, &k, &v, opts).unwrap()
            };
            assert_eq!(attn_out.dtype(), expected_dtype);
            assert_eq!(attn_out.compute_tag(), COMPUTE_F16);

            let grads = ac
                .attention_backward(&q, &k, &v, &attn_out, &attn_lse, &grad_out, opts, true)
                .unwrap();
            for g in [&grads.q, &grads.k, &grads.v, grads.bias.as_ref().unwrap()] {
                assert_eq!(g.dtype(), expected_dtype);
                assert_eq!(g.compute_tag(), COMPUTE_F16);
            }
            assert_eq!(ac.inner.casts.load(Ordering::Relaxed), 0);
            assert_eq!(ac.inner.to_bf16_calls.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn concat_and_pointwise_preserve_matching_half_tags_and_drop_mixed() {
        let budget = Budget::new(1 << 20);
        let ac = Autocast::new(Rec::new(budget.clone()));
        let raw_a = Tensor::from_f32(&[1.25, -0.5], &[2], &budget).unwrap();
        let raw_b = Tensor::from_f32(&[0.75, 2.0], &[2], &budget).unwrap();

        let f16_a = ac.cast_f16(&raw_a).unwrap();
        let f16_b = ac.cast_f16(&raw_b).unwrap();
        let bf16_a = ac.cast_bf16(&raw_a).unwrap();
        let bf16_b = ac.cast_bf16(&raw_b).unwrap();

        let cat_f16 = ac.concat(&[&f16_a, &f16_b], 0).unwrap();
        assert_eq!(cat_f16.compute_tag(), COMPUTE_F16);

        let cat_bf16 = ac.concat(&[&bf16_a, &bf16_b], 0).unwrap();
        assert_eq!(cat_bf16.compute_tag(), COMPUTE_BF16);

        let cat_mixed_half = ac.concat(&[&bf16_a, &f16_b], 0).unwrap();
        assert_eq!(cat_mixed_half.compute_tag(), COMPUTE_F32);

        let cat_mixed_f32 = ac.concat(&[&f16_a, &raw_b], 0).unwrap();
        assert_eq!(cat_mixed_f32.compute_tag(), COMPUTE_F32);

        // Mixing BF16-tagged and F16-tagged inputs in a pointwise op inside a
        // region falls back to COMPUTE_F32 rather than conflating the tags.
        let _guard = ac.autocast_region(AutocastMode::F16).unwrap();
        let prod_f16 = ac.mul_forward(&f16_a, &f16_b).unwrap();
        assert_eq!(prod_f16.compute_tag(), COMPUTE_F16);

        let prod_mixed = ac.mul_forward(&bf16_a, &f16_b).unwrap();
        assert_eq!(prod_mixed.compute_tag(), COMPUTE_F32);
    }

    #[test]
    fn emit_promote_and_rope_partial_preserve_compute_f16() {
        let budget = Budget::new(1 << 20);
        let ac = Autocast::new(Rec::new(budget.clone()).with_native_f16_compute());

        let x_f32 = Tensor::from_f32(&[1.25, -0.75, 0.5, 2.0], &[1, 1, 1, 4], &budget).unwrap();
        let cos = Tensor::from_f32(&[1.0; 4], &[1, 1, 1, 4], &budget).unwrap();
        let sin = Tensor::from_f32(&[0.0; 4], &[1, 1, 1, 4], &budget).unwrap();

        // emit on DType::F16 inside AutocastMode::F16 must tag COMPUTE_F16.
        {
            let _guard = ac.autocast_region(AutocastMode::F16).unwrap();
            let native_f16 = ac.to_f16(&x_f32).unwrap();
            assert_eq!(native_f16.compute_tag(), COMPUTE_F32);
            let emitted = ac.emit_keyed("test.native_f16", native_f16).unwrap();
            assert_eq!(emitted.dtype(), DType::F16);
            assert_eq!(emitted.compute_tag(), COMPUTE_F16);

            // promote on F16-tagged F32 inside an active region emits COMPUTE_F16.
            let f16_tagged_f32 = ac.cast_f16(&x_f32).unwrap();
            let silu_f32 = ac.silu_forward(&f16_tagged_f32).unwrap();
            assert_eq!(silu_f32.dtype(), DType::F32);
            assert_eq!(silu_f32.compute_tag(), COMPUTE_F16);
        }

        // promote outside an active region preserves COMPUTE_F16 on DType::F16.
        let tagged_f16 = ac.to_f16(&x_f32).unwrap();
        tagged_f16.set_compute_tag(COMPUTE_F16);
        let silu_outside = ac.silu_forward(&tagged_f16).unwrap();
        assert_eq!(silu_outside.dtype(), DType::F16);
        assert_eq!(silu_outside.compute_tag(), COMPUTE_F16);

        // rope_partial_forward and rope_partial_backward preserve COMPUTE_F16
        // on tagged DType::F16 tensors, while keeping F32 and untagged F16 as COMPUTE_F32.
        let roped_fwd = ac.rope_partial_forward(&tagged_f16, &cos, &sin).unwrap();
        assert_eq!(roped_fwd.dtype(), DType::F16);
        assert_eq!(roped_fwd.compute_tag(), COMPUTE_F16);

        let roped_bwd = ac.rope_partial_backward(&tagged_f16, &cos, &sin).unwrap();
        assert_eq!(roped_bwd.dtype(), DType::F16);
        assert_eq!(roped_bwd.compute_tag(), COMPUTE_F16);

        let untagged_f16 = ac.to_f16(&x_f32).unwrap();
        let roped_untagged = ac.rope_partial_forward(&untagged_f16, &cos, &sin).unwrap();
        assert_eq!(roped_untagged.compute_tag(), COMPUTE_F32);

        let tagged_f32 = ac.cast_f16(&x_f32).unwrap();
        let roped_f32 = ac.rope_partial_forward(&tagged_f32, &cos, &sin).unwrap();
        assert_eq!(roped_f32.compute_tag(), COMPUTE_F32);
    }

    #[test]
    fn round_fp8_scaled_fails_closed_on_non_finite_inv_scale_and_respects_capacity() {
        let budget = Budget::new(1 << 20);
        // Very small min_scale so 1.0 / scale overflows f32 to +Inf.
        let cfg = Fp8DelayedScalingConfig {
            history_len: 1,
            margin: 0,
            min_scale: 1e-40,
            max_scale: 65536.0,
        };
        let ac = Autocast::with_fp8_scaling(Rec::new(budget.clone()), cfg).unwrap();
        // Force a tiny scale whose reciprocal is non-finite (f32::INFINITY).
        {
            let mut table = ac.shared.fp8_scaling.lock().unwrap();
            let mut entry = Fp8TensorScale::new(1).unwrap();
            entry.scale = 1e-40;
            table
                .entries
                .insert("linear_forward.input".to_string(), entry);
        }
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
        let w = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &budget).unwrap();
        let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
        let err = ac.linear_forward(&x, &w).unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::NonFinite {
                    op: "Autocast::round_fp8_scaled"
                }
            ),
            "expected NonFinite on non-finite 1/scale, got {err:?}"
        );
        drop(_guard);

        // Respect MAX_FP8_TRACKED_TENSORS when recording a new op slot.
        let ac_full = Autocast::new(Rec::new(budget.clone()));
        for i in 0..MAX_FP8_TRACKED_TENSORS {
            ac_full.record_fp8_amax(&format!("slot_{i}"), 1.0).unwrap();
        }
        let _guard = ac_full.autocast_region(AutocastMode::Fp8).unwrap();
        let err = ac_full.linear_forward(&x, &w).unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::CapacityExceeded {
                    cap,
                    ..
                } if cap == MAX_FP8_TRACKED_TENSORS as u64
            ),
            "expected CapacityExceeded when table is full, got {err:?}"
        );
    }

    #[test]
    fn fp8_promote_and_emit_precision_keep_f32_without_unscaled_rounding() {
        let budget = Budget::new(1 << 20);
        let ac = Autocast::new(Rec::new(budget.clone()));
        let vals = [1000.0f32, -1000.0, 1e-4, -1e-4];
        let fp8_tagged = Tensor::from_f32(&vals, &[2, 2], &budget).unwrap();
        fp8_tagged.set_compute_tag(COMPUTE_FP8_E4M3);

        {
            let _guard = ac.autocast_region(AutocastMode::Fp8).unwrap();
            let silu = ac.silu_forward(&fp8_tagged).unwrap();
            assert_eq!(silu.dtype(), DType::F32);
            assert_eq!(silu.compute_tag(), COMPUTE_F32);
            let out = silu.to_f32_vec().unwrap();
            assert!(
                (out[0] - 1000.0).abs() < 1e-3,
                "silu(1000.0) must not clamp to 448.0, got {}",
                out[0]
            );
            assert!(
                out[2] > 0.0 && (out[2] - 5e-5).abs() < 1e-6,
                "silu(1e-4) must not flush to 0.0, got {}",
                out[2]
            );
            // promote must not populate fp8_scaling or allocate scaling entries.
            assert!(ac.shared.fp8_scaling.lock().unwrap().entries.is_empty());

            // emit_precision must never route HalfPrecision::Fp8E4M3 to unscaled round_emulated.
            let emitted = ac
                .emit_precision(HalfPrecision::Fp8E4M3, fp8_tagged.clone())
                .unwrap();
            assert_eq!(emitted.dtype(), DType::F32);
            assert_eq!(emitted.compute_tag(), COMPUTE_F32);
            assert_eq!(emitted.to_f32_vec().unwrap(), vals);
        }
    }

    #[test]
    fn autocast_dtype_boundary_policy_matches_backend_op_methods() {
        use std::collections::BTreeSet;

        let expected: BTreeSet<&str> = crate::BACKEND_OP_METHODS.iter().copied().collect();
        let mut seen = BTreeSet::new();
        for &(op, _policy) in AUTOCAST_DTYPE_BOUNDARY_POLICY {
            assert!(
                seen.insert(op),
                "duplicate entry `{op}` in AUTOCAST_DTYPE_BOUNDARY_POLICY"
            );
        }

        let missing: Vec<&str> = expected.difference(&seen).copied().collect();
        let stale: Vec<&str> = seen.difference(&expected).copied().collect();
        assert!(
            missing.is_empty() && stale.is_empty(),
            "AUTOCAST_DTYPE_BOUNDARY_POLICY out of sync with BACKEND_OP_METHODS: missing={missing:?}, stale={stale:?}"
        );
    }

    fn tensor_as_f32_bits(t: &Tensor) -> Vec<u32> {
        match t.dtype() {
            DType::F32 => t.f32_slice().unwrap().iter().map(|v| v.to_bits()).collect(),
            DType::Bf16 => t
                .bf16_slice()
                .unwrap()
                .iter()
                .map(|&b| bf16_to_f32(b).to_bits())
                .collect(),
            DType::F16 => t
                .f16_slice()
                .unwrap()
                .iter()
                .map(|&b| f16_to_f32(b).to_bits())
                .collect(),
            DType::U32 => t.u32_slice().unwrap().to_vec(),
            other => panic!("unexpected dtype {other:?}"),
        }
    }

    struct BoundaryInputs<'a> {
        half_a: &'a Tensor,
        half_b: &'a Tensor,
        half_c: &'a Tensor,
        half_1d: &'a Tensor,
        half_scalar: &'a Tensor,
        u32_ids: &'a Tensor,
    }

    /// Invoke a single `F32Boundary` op on `ac` using autocast-emitted half
    /// operands (`half_a`, `half_b`, `half_c` of shape `[2, 4]`, plus `half_1d`
    /// of shape `[4]`, `half_scalar` of shape `[1]`, `u32_ids` of shape `[2]`)
    /// and return all observable output/mutated tensors.
    fn invoke_f32_boundary_op(
        op: &'static str,
        ac: &Autocast<Rec>,
        budget: &Budget,
        inputs: &BoundaryInputs<'_>,
    ) -> Result<Vec<Tensor>, OjasError> {
        let &BoundaryInputs {
            half_a,
            half_b,
            half_c,
            half_1d,
            half_scalar,
            u32_ids,
        } = inputs;
        let mut f32_param = Tensor::from_f32(
            &[0.5, -0.25, 0.75, 1.0, -0.5, 0.25, 0.125, -0.75],
            &[2, 4],
            budget,
        )?;
        let mut f32_state1 = Tensor::zeros(&[2, 4], DType::F32, budget)?;
        let mut f32_state2 = Tensor::zeros(&[2, 4], DType::F32, budget)?;
        let cu_seqlens = [0u32, 2];

        Ok(match op {
            "embedding_backward" => vec![ac.embedding_backward(&f32_param, u32_ids, half_b)?],
            "rms_norm_forward" => vec![ac.rms_norm_forward(half_a, half_1d, 1e-5)?],
            "rms_norm_backward" => {
                let (gx, gw) = ac.rms_norm_backward(half_a, half_1d, half_b, 1e-5)?;
                vec![gx, gw]
            }
            "rope_half_split_forward" => vec![ac.rope_half_split_forward(half_a, half_b, half_c)?],
            "rope_half_split_backward" => {
                vec![ac.rope_half_split_backward(half_a, half_b, half_c)?]
            }
            "rms_qk_norm_forward" => {
                let (q, k) = ac.rms_qk_norm_forward(half_a, half_b, half_1d, half_1d, 1e-5)?;
                vec![q, k]
            }
            "rms_qk_norm_backward" => {
                let (gq, gk, gqw, gkw) = ac
                    .rms_qk_norm_backward(half_a, half_b, half_1d, half_1d, half_c, half_a, 1e-5)?;
                vec![gq, gk, gqw, gkw]
            }
            "rms_qkv_norm_forward" => {
                let (q, k, v) = ac.rms_qkv_norm_forward(
                    half_a,
                    half_b,
                    half_c,
                    Some(half_1d),
                    Some(half_1d),
                    1e-5,
                )?;
                vec![q, k, v]
            }
            "value_residual_blend_forward" => {
                vec![ac.value_residual_blend_forward(half_a, half_b, half_scalar)?]
            }
            "value_residual_blend_backward" => {
                let g = ac.value_residual_blend_backward(half_a, half_b, half_scalar, half_c)?;
                vec![g.value, g.value0, g.lambda]
            }
            "chunked_gdn_forward" => {
                let out = ac.chunked_gdn_forward(GdnInputs {
                    q: half_a,
                    k: half_b,
                    v: half_c,
                    g: half_1d,
                    beta: half_1d,
                    initial_state: Some(half_a),
                    cu_seqlens: None,
                })?;
                vec![out.output, out.final_state, out.checkpoints]
            }
            "chunked_gdn_backward" => {
                let g = ac.chunked_gdn_backward(
                    GdnInputs {
                        q: half_a,
                        k: half_b,
                        v: half_c,
                        g: half_1d,
                        beta: half_1d,
                        initial_state: Some(half_a),
                        cu_seqlens: None,
                    },
                    half_1d,
                    half_c,
                    Some(half_b),
                )?;
                vec![g.q, g.k, g.v, g.g, g.beta, g.initial_state.unwrap()]
            }
            "causal_conv1d_silu_forward" => vec![ac.causal_conv1d_silu_forward(half_a, half_b)?],
            "causal_conv1d_silu_backward" => {
                let (gx, gw) = ac.causal_conv1d_silu_backward(half_a, half_b, half_c)?;
                vec![gx, gw]
            }
            "causal_conv1d_silu_packed_forward" => {
                vec![ac.causal_conv1d_silu_packed_forward(half_a, half_b, &cu_seqlens)?]
            }
            "causal_conv1d_silu_packed_backward" => {
                let (gx, gw) =
                    ac.causal_conv1d_silu_packed_backward(half_a, half_b, &cu_seqlens, half_c)?;
                vec![gx, gw]
            }
            "gated_rms_norm_forward" => {
                vec![ac.gated_rms_norm_forward(half_a, half_b, half_1d, 1e-5)?]
            }
            "gated_rms_norm_backward" => {
                let g = ac.gated_rms_norm_backward(half_a, half_b, half_1d, half_c, 1e-5)?;
                vec![g.input, g.gate, g.weight]
            }
            "rope_partial_forward" => vec![ac.rope_partial_forward(half_a, half_b, half_c)?],
            "rope_partial_backward" => vec![ac.rope_partial_backward(half_a, half_b, half_c)?],
            "sigmoid_forward" => vec![ac.sigmoid_forward(half_a)?],
            "sigmoid_backward" => vec![ac.sigmoid_backward(half_a, half_b)?],
            "gdn_log_decay_forward" => vec![ac.gdn_log_decay_forward(half_a, half_b, half_c)?],
            "gdn_log_decay_backward" => {
                let g = ac.gdn_log_decay_backward(half_a, half_b, half_c, half_a)?;
                vec![g.input, g.a_log, g.dt_bias]
            }
            "max_pool2d_forward" => vec![ac.max_pool2d_forward(half_a, [2, 2], [2, 2])?],
            "max_pool2d_backward" => {
                vec![ac.max_pool2d_backward(half_a, half_b, [2, 2], [2, 2])?]
            }
            "avg_pool2d_forward" => vec![ac.avg_pool2d_forward(half_a, [2, 2], [2, 2])?],
            "avg_pool2d_backward" => {
                vec![ac.avg_pool2d_backward(half_a, half_b, [2, 2], [2, 2])?]
            }
            "batch_norm_forward" => {
                let out = ac.batch_norm_forward(
                    half_a, half_1d, half_1d, half_1d, half_1d, true, 0.1, 1e-5,
                )?;
                let running = out.running.unwrap();
                vec![
                    out.output,
                    out.saved_mean,
                    out.saved_invstd,
                    running.mean,
                    running.var,
                ]
            }
            "batch_norm_backward" => {
                let g = ac.batch_norm_backward(half_a, half_1d, half_1d, half_1d, half_b, true)?;
                vec![g.input, g.weight, g.bias]
            }
            "interpolate_bilinear_forward" => {
                vec![ac.interpolate_bilinear_forward(half_a, [2, 4], false)?]
            }
            "interpolate_bilinear_backward" => {
                vec![ac.interpolate_bilinear_backward(half_a, half_b, false)?]
            }
            "rope_interleaved_forward" => {
                vec![ac.rope_interleaved_forward(half_a, half_b, half_c)?]
            }
            "rope_interleaved_backward" => {
                vec![ac.rope_interleaved_backward(half_a, half_b, half_c)?]
            }
            "layer_norm_forward" => vec![ac.layer_norm_forward(half_a, half_1d, half_1d, 1e-5)?],
            "layer_norm_backward" => {
                let g = ac.layer_norm_backward(half_a, half_1d, half_1d, half_b, 1e-5)?;
                vec![g.input, g.weight, g.bias]
            }
            "channel_layer_norm_forward" => {
                vec![ac.channel_layer_norm_forward(half_a, half_1d, half_1d, 1e-5)?]
            }
            "channel_layer_norm_backward" => {
                let g = ac.channel_layer_norm_backward(half_a, half_1d, half_1d, half_b, 1e-5)?;
                vec![g.input, g.weight, g.bias]
            }
            "group_norm_forward" => {
                vec![ac.group_norm_forward(half_a, half_1d, half_1d, 2, 1e-5)?]
            }
            "group_norm_backward" => {
                let g = ac.group_norm_backward(half_a, half_1d, half_1d, half_b, 2, 1e-5)?;
                vec![g.input, g.weight, g.bias]
            }
            "tanh_forward" => vec![ac.tanh_forward(half_a)?],
            "tanh_backward" => vec![ac.tanh_backward(half_a, half_b)?],
            "reduce_sum" => vec![ac.reduce_sum(half_a, 1)?],
            "reduce_sum_backward" => vec![ac.reduce_sum_backward(half_scalar, &[2, 4], 1)?],
            "reduce_mean" => vec![ac.reduce_mean(half_a, 1)?],
            "reduce_mean_backward" => vec![ac.reduce_mean_backward(half_scalar, &[2, 4], 1)?],
            "broadcast_add_forward" => vec![ac.broadcast_add_forward(half_a, half_b)?],
            "broadcast_add_backward" => {
                let (ga, gb) = ac.broadcast_add_backward(half_a, half_b, half_c)?;
                vec![ga, gb]
            }
            "broadcast_mul_forward" => vec![ac.broadcast_mul_forward(half_a, half_b)?],
            "broadcast_mul_backward" => {
                let (ga, gb) = ac.broadcast_mul_backward(half_a, half_b, half_c)?;
                vec![ga, gb]
            }
            "scale_forward" => vec![ac.scale_forward(half_a, 0.5)?],
            "softmax_forward" => vec![ac.softmax_forward(half_a)?],
            "softmax_backward" => vec![ac.softmax_backward(half_a, half_b)?],
            "seq_mean_forward" => vec![ac.seq_mean_forward(half_a, u32_ids)?],
            "seq_mean_backward" => vec![ac.seq_mean_backward(half_a, u32_ids, half_b)?],
            "l2_normalize_forward" => vec![ac.l2_normalize_forward(half_a, 1e-5)?],
            "l2_normalize_backward" => vec![ac.l2_normalize_backward(half_a, half_b, 1e-5)?],
            "cross_entropy_mean_forward" => {
                vec![ac.cross_entropy_mean_forward(half_a, u32_ids, None)?]
            }
            "cross_entropy_mean_backward" => {
                vec![ac.cross_entropy_mean_backward(half_a, u32_ids, None)?]
            }
            "adamw_step" => {
                ac.adamw_step(
                    &mut f32_param,
                    half_a,
                    &mut f32_state1,
                    &mut f32_state2,
                    1,
                    AdamWConfig::nanolab(1e-3, 0.01),
                )?;
                vec![f32_param]
            }
            "adagrad_step" => {
                ac.adagrad_step(
                    &mut f32_param,
                    half_a,
                    &mut f32_state1,
                    1,
                    AdagradConfig::new(1e-2),
                )?;
                vec![f32_param]
            }
            "muon_ns5_step" => {
                ac.muon_ns5_step(
                    &mut f32_param,
                    half_a,
                    &mut f32_state1,
                    MuonNs5Config::nanolab_default(),
                )?;
                vec![f32_param]
            }
            "sgd_step" => {
                ac.sgd_step(
                    &mut f32_param,
                    half_a,
                    Some(&mut f32_state1),
                    1,
                    SgdConfig::new(1e-2),
                )?;
                vec![f32_param]
            }
            "adam_step" => {
                ac.adam_step(
                    &mut f32_param,
                    half_a,
                    &mut f32_state1,
                    &mut f32_state2,
                    1,
                    AdamConfig::new(1e-3),
                )?;
                vec![f32_param]
            }
            "rmsprop_step" => {
                ac.rmsprop_step(
                    &mut f32_param,
                    half_a,
                    &mut f32_state1,
                    None,
                    None,
                    RmspropConfig::new(1e-2),
                )?;
                vec![f32_param]
            }
            "accumulate_grad" => {
                ac.accumulate_grad(&mut f32_param, half_a)?;
                vec![f32_param]
            }
            "adamw_step_scaled" => {
                ac.adamw_step_scaled(
                    &mut f32_param,
                    half_a,
                    &mut f32_state1,
                    &mut f32_state2,
                    1,
                    AdamWConfig::nanolab(1e-3, 0.01),
                    1.0,
                )?;
                vec![f32_param]
            }
            "sub_forward" => vec![ac.sub_forward(half_a, half_b)?],
            "sub_backward" => {
                let (ga, gb) = ac.sub_backward(half_a, half_b, half_c)?;
                vec![ga, gb]
            }
            "div_forward" => vec![ac.div_forward(half_a, half_b)?],
            "div_backward" => {
                let (ga, gb) = ac.div_backward(half_a, half_b, half_c)?;
                vec![ga, gb]
            }
            "pow_forward" => vec![ac.pow_forward(half_a, 2.0)?],
            "pow_backward" => vec![ac.pow_backward(half_a, half_b, 2.0)?],
            "sqrt_forward" => vec![ac.sqrt_forward(half_a)?],
            "sqrt_backward" => vec![ac.sqrt_backward(half_a, half_b)?],
            "exp_forward" => vec![ac.exp_forward(half_a)?],
            "exp_backward" => vec![ac.exp_backward(half_a, half_b)?],
            "log_forward" => vec![ac.log_forward(half_a)?],
            "log_backward" => vec![ac.log_backward(half_a, half_b)?],
            "dropout_forward" => {
                let (out, mask) = ac.dropout_forward(half_a, 0.1, 7, 0)?;
                vec![out, mask]
            }
            "dropout_backward" => vec![ac.dropout_backward(half_a, half_b)?],
            "mse_loss_forward" => vec![ac.mse_loss_forward(half_a, half_b)?],
            "mse_loss_backward" => vec![ac.mse_loss_backward(half_a, half_b)?],
            "l1_loss_forward" => vec![ac.l1_loss_forward(half_a, half_b)?],
            "l1_loss_backward" => vec![ac.l1_loss_backward(half_a, half_b)?],
            "huber_loss_forward" => vec![ac.huber_loss_forward(half_a, half_b, 1.0)?],
            "huber_loss_backward" => vec![ac.huber_loss_backward(half_a, half_b, 1.0)?],
            "broadcast_sub_forward" => vec![ac.broadcast_sub_forward(half_a, half_b)?],
            "broadcast_sub_backward" => {
                let (ga, gb) = ac.broadcast_sub_backward(half_a, half_b, half_c)?;
                vec![ga, gb]
            }
            "broadcast_div_forward" => vec![ac.broadcast_div_forward(half_a, half_b)?],
            "broadcast_div_backward" => {
                let (ga, gb) = ac.broadcast_div_backward(half_a, half_b, half_c)?;
                vec![ga, gb]
            }
            "abs_forward" => vec![ac.abs_forward(half_a)?],
            "abs_backward" => vec![ac.abs_backward(half_a, half_b)?],
            "neg_forward" => vec![ac.neg_forward(half_a)?],
            "neg_backward" => vec![ac.neg_backward(half_a)?],
            "clamp_forward" => vec![ac.clamp_forward(half_a, -1.0, 1.0)?],
            "clamp_backward" => vec![ac.clamp_backward(half_a, half_b, -1.0, 1.0)?],
            "reduce_max" => vec![ac.reduce_max(half_a, 1)?],
            "reduce_max_backward" => vec![ac.reduce_max_backward(half_a, half_b, 1)?],
            "reduce_min" => vec![ac.reduce_min(half_a, 1)?],
            "reduce_min_backward" => vec![ac.reduce_min_backward(half_a, half_b, 1)?],
            "log_softmax_forward" => vec![ac.log_softmax_forward(half_a)?],
            "log_softmax_backward" => vec![ac.log_softmax_backward(half_a, half_b)?],
            "softplus_forward" => vec![ac.softplus_forward(half_a)?],
            "softplus_backward" => vec![ac.softplus_backward(half_a, half_b)?],
            "sequence_log_probs_forward" => {
                vec![ac.sequence_log_probs_forward(half_a, u32_ids, None)?]
            }
            "sequence_log_probs_backward" => {
                vec![ac.sequence_log_probs_backward(half_a, u32_ids, half_b, None)?]
            }
            "bce_loss_forward" => vec![ac.bce_loss_forward(half_a, half_b)?],
            "bce_loss_backward" => vec![ac.bce_loss_backward(half_a, half_b)?],
            "bce_with_logits_forward" => vec![ac.bce_with_logits_forward(half_a, half_b)?],
            "bce_with_logits_backward" => vec![ac.bce_with_logits_backward(half_a, half_b)?],
            "bce_loss_with_opts_forward" => {
                vec![ac.bce_loss_with_opts_forward(half_a, half_b, crate::BceOpts::default())?]
            }
            "bce_loss_with_opts_backward" => vec![ac.bce_loss_with_opts_backward(
                half_a,
                half_b,
                None,
                crate::BceOpts::default(),
            )?],
            "bce_with_logits_with_opts_forward" => vec![ac.bce_with_logits_with_opts_forward(
                half_a,
                half_b,
                crate::BceOpts::default(),
            )?],
            "bce_with_logits_with_opts_backward" => vec![ac.bce_with_logits_with_opts_backward(
                half_a,
                half_b,
                None,
                crate::BceOpts::default(),
            )?],
            "log_sigmoid_forward" => vec![ac.log_sigmoid_forward(half_a)?],
            "log_sigmoid_backward" => vec![ac.log_sigmoid_backward(half_a, half_b)?],
            "kl_div_forward" => vec![ac.kl_div_forward(half_a, half_b)?],
            "kl_div_backward" => vec![ac.kl_div_backward(half_a, half_b)?],
            "nll_loss_forward" => vec![ac.nll_loss_forward(half_a, u32_ids, None)?],
            "nll_loss_backward" => vec![ac.nll_loss_backward(half_a, u32_ids, None)?],
            "kv_cache_write" => {
                ac.kv_cache_write(&mut f32_param, half_a, 0)?;
                vec![f32_param]
            }
            "paged_kv_write" => {
                ac.paged_kv_write(&mut f32_param, half_a, u32_ids, 4, crate::KvPageDType::F32)?;
                vec![f32_param]
            }
            "paged_kv_cache_write" => {
                ac.paged_kv_cache_write(&mut f32_param, half_a, u32_ids)?;
                vec![f32_param]
            }
            "argmax_rows" => vec![ac.argmax_rows(half_a)?],
            "topk_rows" => {
                let (vals, idx) = ac.topk_rows(half_a, 1)?;
                vec![vals, idx]
            }
            other => panic!("missing F32Boundary audit arm for op `{other}`"),
        })
    }

    #[test]
    fn native_half_f32_boundary_audit_covers_every_f32_boundary_op() {
        use std::collections::BTreeSet;

        let f32_boundary_ops: Vec<&'static str> = AUTOCAST_DTYPE_BOUNDARY_POLICY
            .iter()
            .filter_map(|&(op, policy)| {
                (policy == AutocastDtypeBoundary::F32Boundary).then_some(op)
            })
            .collect();
        assert!(!f32_boundary_ops.is_empty());

        let vals_a = [0.75f32, 0.25, 0.5, 1.25, 0.625, 0.375, 0.875, 0.5];
        let vals_b = [0.5f32, 0.75, 0.25, 0.625, 0.375, 0.875, 0.5, 0.25];
        let vals_c = [0.25f32, 0.5, 0.75, 0.375, 0.875, 0.625, 0.25, 0.5];
        let vals_1d = [0.5f32, 0.75, 0.25, 0.625];
        let vals_scalar = [0.5f32];

        for (mode, expected_native_dtype, expected_tag) in [
            (AutocastMode::Bf16, DType::Bf16, COMPUTE_BF16),
            (AutocastMode::F16, DType::F16, COMPUTE_F16),
        ] {
            let emu_budget = Budget::new(1 << 24);
            let emu_ac = Autocast::new(Rec::new(emu_budget.clone()).taking_bf16());

            let nat_budget = Budget::new(1 << 24);
            let nat_rec = match mode {
                AutocastMode::Bf16 => Rec::new(nat_budget.clone()).with_native_bf16_compute(),
                AutocastMode::F16 => Rec::new(nat_budget.clone()).with_native_f16_compute(),
                _ => unreachable!(),
            };
            let nat_ac = Autocast::new(nat_rec);

            let make_tagged = |ac: &Autocast<Rec>,
                               budget: &Budget,
                               vals: &[f32],
                               shape: &[usize],
                               native: bool| {
                let f32_t = Tensor::from_f32(vals, shape, budget).unwrap();
                let t = if native {
                    match mode {
                        AutocastMode::Bf16 => ac.inner.to_bf16(&f32_t).unwrap(),
                        AutocastMode::F16 => ac.inner.to_f16(&f32_t).unwrap(),
                        _ => unreachable!(),
                    }
                } else {
                    match mode {
                        AutocastMode::Bf16 => ac.inner.cast_bf16(&f32_t).unwrap(),
                        AutocastMode::F16 => ac.inner.cast_f16(&f32_t).unwrap(),
                        _ => unreachable!(),
                    }
                };
                t.set_compute_tag(expected_tag);
                t
            };

            let emu_a = make_tagged(&emu_ac, &emu_budget, &vals_a, &[2, 4], false);
            let emu_b = make_tagged(&emu_ac, &emu_budget, &vals_b, &[2, 4], false);
            let emu_c = make_tagged(&emu_ac, &emu_budget, &vals_c, &[2, 4], false);
            let emu_1d = make_tagged(&emu_ac, &emu_budget, &vals_1d, &[4], false);
            let emu_scalar = make_tagged(&emu_ac, &emu_budget, &vals_scalar, &[1], false);
            let emu_u32 = Tensor::from_u32(&[0, 1], &[2], &emu_budget).unwrap();

            let nat_a = make_tagged(&nat_ac, &nat_budget, &vals_a, &[2, 4], true);
            let nat_b = make_tagged(&nat_ac, &nat_budget, &vals_b, &[2, 4], true);
            let nat_c = make_tagged(&nat_ac, &nat_budget, &vals_c, &[2, 4], true);
            let nat_1d = make_tagged(&nat_ac, &nat_budget, &vals_1d, &[4], true);
            let nat_scalar = make_tagged(&nat_ac, &nat_budget, &vals_scalar, &[1], true);
            let nat_u32 = Tensor::from_u32(&[0, 1], &[2], &nat_budget).unwrap();

            assert_eq!(nat_a.dtype(), expected_native_dtype);
            assert_eq!(emu_a.dtype(), DType::F32);

            let _emu_guard = emu_ac.autocast_region(mode).unwrap();
            let _nat_guard = nat_ac.autocast_region(mode).unwrap();

            let emu_inputs = BoundaryInputs {
                half_a: &emu_a,
                half_b: &emu_b,
                half_c: &emu_c,
                half_1d: &emu_1d,
                half_scalar: &emu_scalar,
                u32_ids: &emu_u32,
            };
            let nat_inputs = BoundaryInputs {
                half_a: &nat_a,
                half_b: &nat_b,
                half_c: &nat_c,
                half_1d: &nat_1d,
                half_scalar: &nat_scalar,
                u32_ids: &nat_u32,
            };

            let mut tested = BTreeSet::new();
            for &op in &f32_boundary_ops {
                let to_f32_before = nat_ac.inner.to_f32_calls.load(Ordering::Relaxed);
                let emu_outs = invoke_f32_boundary_op(op, &emu_ac, &emu_budget, &emu_inputs)
                    .unwrap_or_else(|e| {
                        panic!("emulated {mode:?} failed for F32Boundary op `{op}`: {e:?}")
                    });

                let nat_outs = invoke_f32_boundary_op(op, &nat_ac, &nat_budget, &nat_inputs)
                    .unwrap_or_else(|e| {
                        panic!("native {mode:?} failed for F32Boundary op `{op}`: {e:?}")
                    });

                let to_f32_after = nat_ac.inner.to_f32_calls.load(Ordering::Relaxed);
                assert!(
                    to_f32_after > to_f32_before,
                    "native {mode:?} op `{op}` did not widen half operand via to_f32"
                );
                assert_eq!(
                    emu_ac.inner.to_f32_calls.load(Ordering::Relaxed),
                    0,
                    "emulated {mode:?} op `{op}` unexpectedly called to_f32"
                );

                assert_eq!(
                    emu_outs.len(),
                    nat_outs.len(),
                    "{mode:?} op `{op}` output count mismatch"
                );
                for (idx, (e_out, n_out)) in emu_outs.iter().zip(nat_outs.iter()).enumerate() {
                    assert_eq!(
                        tensor_as_f32_bits(e_out),
                        tensor_as_f32_bits(n_out),
                        "{mode:?} op `{op}` output[{idx}] bit-for-bit parity mismatch"
                    );
                    if matches!(op, "rope_partial_forward" | "rope_partial_backward") {
                        assert_eq!(
                            n_out.compute_tag(),
                            expected_tag,
                            "{mode:?} op `{op}` native output[{idx}] should preserve half compute_tag"
                        );
                        assert_eq!(
                            e_out.compute_tag(),
                            COMPUTE_F32,
                            "{mode:?} op `{op}` emulated output[{idx}] should keep F32 compute_tag"
                        );
                    } else {
                        assert_eq!(
                            e_out.compute_tag(),
                            n_out.compute_tag(),
                            "{mode:?} op `{op}` output[{idx}] compute_tag mismatch"
                        );
                    }
                }
                tested.insert(op);
            }

            assert_eq!(tested.len(), f32_boundary_ops.len());
        }
    }

    #[test]
    fn untagged_half_operands_are_not_widened_on_fixed_f32_boundary_ops() {
        const FIXED_28: &[&str] = &[
            "causal_conv1d_silu_packed_forward",
            "causal_conv1d_silu_packed_backward",
            "broadcast_sub_forward",
            "broadcast_sub_backward",
            "broadcast_div_forward",
            "broadcast_div_backward",
            "abs_forward",
            "abs_backward",
            "neg_forward",
            "neg_backward",
            "clamp_forward",
            "clamp_backward",
            "reduce_max",
            "reduce_max_backward",
            "reduce_min",
            "reduce_min_backward",
            "log_softmax_forward",
            "log_softmax_backward",
            "bce_loss_forward",
            "bce_loss_backward",
            "bce_with_logits_forward",
            "bce_with_logits_backward",
            "kl_div_forward",
            "kl_div_backward",
            "nll_loss_forward",
            "nll_loss_backward",
            "adagrad_step",
            "paged_kv_cache_write",
        ];

        for mode in [AutocastMode::Bf16, AutocastMode::F16] {
            let budget = Budget::new(1 << 22);
            let rec = match mode {
                AutocastMode::Bf16 => Rec::new(budget.clone()).with_native_bf16_compute(),
                AutocastMode::F16 => Rec::new(budget.clone()).with_native_f16_compute(),
                _ => unreachable!(),
            };
            let ac = Autocast::new(rec);

            let make_untagged = |shape: &[usize]| {
                let n: usize = shape.iter().product();
                let f32_t = Tensor::from_f32(&vec![0.5; n], shape, &budget).unwrap();
                let t = match mode {
                    AutocastMode::Bf16 => ac.inner.to_bf16(&f32_t).unwrap(),
                    AutocastMode::F16 => ac.inner.to_f16(&f32_t).unwrap(),
                    _ => unreachable!(),
                };
                assert_eq!(t.compute_tag(), COMPUTE_F32);
                t
            };

            let u_a = make_untagged(&[2, 4]);
            let u_b = make_untagged(&[2, 4]);
            let u_c = make_untagged(&[2, 4]);
            let u_1d = make_untagged(&[4]);
            let u_scalar = make_untagged(&[1]);
            let u32_ids = Tensor::from_u32(&[0, 1], &[2], &budget).unwrap();

            let inputs = BoundaryInputs {
                half_a: &u_a,
                half_b: &u_b,
                half_c: &u_c,
                half_1d: &u_1d,
                half_scalar: &u_scalar,
                u32_ids: &u32_ids,
            };

            let _guard = ac.autocast_region(mode).unwrap();
            for &op in FIXED_28 {
                let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
                let err = invoke_f32_boundary_op(op, &ac, &budget, &inputs).unwrap_err();
                assert!(
                    matches!(
                        err,
                        OjasError::Dtype {
                            expected: DType::F32,
                            ..
                        }
                    ),
                    "untagged {mode:?} op `{op}` should fail with Dtype(expected: F32), got {err:?}"
                );
                assert_eq!(
                    ac.inner.to_f32_calls.load(Ordering::Relaxed),
                    before,
                    "untagged {mode:?} op `{op}` must not widen caller-owned half tensor"
                );
            }
        }
    }

    #[test]
    fn bce_ops_widen_tagged_bf16_and_f16_operands_to_f32() {
        let budget = Budget::new(1 << 20);
        let ac = Autocast::new(Rec::new(budget.clone()));
        let pred_f32 = Tensor::from_f32(&[0.25, 0.75], &[2], &budget).unwrap();
        let target_f32 = Tensor::from_f32(&[0.0, 1.0], &[2], &budget).unwrap();

        for (mode, tag) in [
            (AutocastMode::Bf16, COMPUTE_BF16),
            (AutocastMode::F16, COMPUTE_F16),
        ] {
            let _guard = ac.autocast_region(mode).unwrap();
            let (pred_half, target_half) = match mode {
                AutocastMode::Bf16 => (
                    ac.to_bf16(&pred_f32).unwrap(),
                    ac.to_bf16(&target_f32).unwrap(),
                ),
                AutocastMode::F16 => (
                    ac.to_f16(&pred_f32).unwrap(),
                    ac.to_f16(&target_f32).unwrap(),
                ),
                _ => unreachable!(),
            };

            // Untagged caller-owned half tensors are left untouched so inner rejects dtype.
            assert!(matches!(
                ac.bce_loss_forward(&pred_half, &target_half),
                Err(OjasError::Dtype {
                    op: "bce_loss_forward",
                    ..
                })
            ));

            // Autocast-emitted (tagged) half operands are widened to F32 via ensure_f32.
            pred_half.set_compute_tag(tag);
            target_half.set_compute_tag(tag);

            let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
            let fwd = ac.bce_loss_forward(&pred_half, &target_half).unwrap();
            assert_eq!(fwd.dtype(), DType::F32);
            assert_eq!(fwd.compute_tag(), COMPUTE_F32);
            assert_eq!(ac.inner.to_f32_calls.load(Ordering::Relaxed) - before, 2);

            let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
            let bwd = ac.bce_loss_backward(&pred_half, &target_half).unwrap();
            assert_eq!(bwd.dtype(), DType::F32);
            assert_eq!(bwd.compute_tag(), COMPUTE_F32);
            assert_eq!(ac.inner.to_f32_calls.load(Ordering::Relaxed) - before, 2);

            let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
            let lfwd = ac
                .bce_with_logits_forward(&pred_half, &target_half)
                .unwrap();
            assert_eq!(lfwd.dtype(), DType::F32);
            assert_eq!(lfwd.compute_tag(), COMPUTE_F32);
            assert_eq!(ac.inner.to_f32_calls.load(Ordering::Relaxed) - before, 2);

            let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
            let lbwd = ac
                .bce_with_logits_backward(&pred_half, &target_half)
                .unwrap();
            assert_eq!(lbwd.dtype(), DType::F32);
            assert_eq!(lbwd.compute_tag(), COMPUTE_F32);
            assert_eq!(ac.inner.to_f32_calls.load(Ordering::Relaxed) - before, 2);
        }
    }

    #[test]
    fn f16_autocast_keeps_all_16_pointwise_rope_and_movement_ops_native() {
        let budget = Budget::new(1 << 22);
        let ac = Autocast::new(Rec::new(budget.clone()).with_native_f16_compute());
        let _guard = ac.autocast_region(AutocastMode::F16).unwrap();

        let make_tagged_f16 = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            let f32_t = Tensor::from_f32(&vec![0.5; n], shape, &budget).unwrap();
            let t = ac.inner.to_f16(&f32_t).unwrap();
            t.set_compute_tag(COMPUTE_F16);
            t
        };

        let a = make_tagged_f16(&[2, 3, 4]);
        let b = make_tagged_f16(&[2, 3, 4]);
        let g = make_tagged_f16(&[2, 3, 4]);
        let a_f32 = Tensor::from_f32(&[0.5; 24], &[2, 3, 4], &budget).unwrap();

        // 1. All 4 data-movement ops stay native DType::F16 with zero to_f32 casts.
        let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
        let p = ac.permute(&a, &[0, 2, 1]).unwrap();
        assert_eq!(p.dtype(), DType::F16);
        assert_eq!(p.compute_tag(), COMPUTE_F16);

        let s = ac.slice(&a, 1, 0, 2).unwrap();
        assert_eq!(s.dtype(), DType::F16);
        assert_eq!(s.compute_tag(), COMPUTE_F16);

        let sb = ac.slice_backward(&s, &[2, 3, 4], 1, 0).unwrap();
        assert_eq!(sb.dtype(), DType::F16);
        assert_eq!(sb.compute_tag(), COMPUTE_F16);

        let c = ac.concat(&[&a, &b], 1).unwrap();
        assert_eq!(c.dtype(), DType::F16);
        assert_eq!(c.compute_tag(), COMPUTE_F16);
        assert_eq!(
            ac.inner.to_f32_calls.load(Ordering::Relaxed),
            before,
            "homogeneous F16 movement ops must not call to_f32"
        );

        // Mixed F16 + F32 concat still widens the F16 input to F32.
        let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
        let mixed = ac.concat(&[&a, &a_f32], 1).unwrap();
        assert_eq!(mixed.dtype(), DType::F32);
        assert_eq!(mixed.compute_tag(), COMPUTE_F32);
        assert_eq!(ac.inner.to_f32_calls.load(Ordering::Relaxed) - before, 1);

        // 2. All 12 arithmetic ops pass matching tagged DType::F16 operands
        // through natively: the validators accept F16 and a backend that
        // reports `native_f16_compute()` implements (or explicitly refuses)
        // these ops on F16, so Autocast never widens them behind its back.
        let check_widens = |label: &str, expected_casts: u64, f: &dyn Fn() -> Tensor| {
            let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
            let out = f();
            let casts = ac.inner.to_f32_calls.load(Ordering::Relaxed) - before;
            assert_eq!(
                casts, expected_casts,
                "{label}: expected {expected_casts} to_f32 calls, got {casts}"
            );
            assert_eq!(
                out.dtype(),
                DType::F16,
                "{label}: expected native F16 output"
            );
        };

        check_widens("silu_backward", 0, &|| ac.silu_backward(&a, &g).unwrap());
        check_widens("swiglu_forward", 0, &|| ac.swiglu_forward(&a, &b).unwrap());
        check_widens("swiglu_backward", 0, &|| {
            ac.swiglu_backward(&a, &b, &g).unwrap().0
        });
        check_widens("gelu_erf_backward", 0, &|| {
            ac.gelu_erf_backward(&a, &g).unwrap()
        });
        check_widens("gelu_tanh_backward", 0, &|| {
            ac.gelu_tanh_backward(&a, &g).unwrap()
        });
        check_widens("relu_backward", 0, &|| ac.relu_backward(&a, &g).unwrap());

        let x4 = make_tagged_f16(&[1, 3, 2, 8]);
        let cos = Tensor::from_f32(&[1.0; 48], &[1, 3, 2, 8], &budget).unwrap();
        let sin = Tensor::from_f32(&[0.0; 48], &[1, 3, 2, 8], &budget).unwrap();

        check_widens("rope_half_split_forward", 0, &|| {
            ac.rope_half_split_forward(&x4, &cos, &sin).unwrap()
        });
        check_widens("rope_half_split_backward", 0, &|| {
            ac.rope_half_split_backward(&x4, &cos, &sin).unwrap()
        });
        check_widens("rope_partial_forward", 0, &|| {
            ac.rope_partial_forward(&x4, &cos, &sin).unwrap()
        });
        check_widens("rope_partial_backward", 0, &|| {
            ac.rope_partial_backward(&x4, &cos, &sin).unwrap()
        });
        check_widens("rope_interleaved_forward", 0, &|| {
            ac.rope_interleaved_forward(&x4, &cos, &sin).unwrap()
        });
        check_widens("rope_interleaved_backward", 0, &|| {
            ac.rope_interleaved_backward(&x4, &cos, &sin).unwrap()
        });
    }

    #[test]
    fn bf16_autocast_keeps_pointwise_and_rope_unwidened() {
        let budget = Budget::new(1 << 22);
        let ac = Autocast::new(Rec::new(budget.clone()).with_native_bf16_compute());
        let _guard = ac.autocast_region(AutocastMode::Bf16).unwrap();

        let make_tagged_bf16 = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            let f32_t = Tensor::from_f32(&vec![0.5; n], shape, &budget).unwrap();
            let t = ac.inner.to_bf16(&f32_t).unwrap();
            t.set_compute_tag(COMPUTE_BF16);
            t
        };

        let a = make_tagged_bf16(&[2, 3, 4]);
        let b = make_tagged_bf16(&[2, 3, 4]);
        let g = make_tagged_bf16(&[2, 3, 4]);
        let x4 = make_tagged_bf16(&[1, 3, 2, 8]);
        let cos = Tensor::from_f32(&[1.0; 48], &[1, 3, 2, 8], &budget).unwrap();
        let sin = Tensor::from_f32(&[0.0; 48], &[1, 3, 2, 8], &budget).unwrap();

        let before = ac.inner.to_f32_calls.load(Ordering::Relaxed);
        let _ = ac.silu_backward(&a, &g).unwrap();
        let _ = ac.swiglu_forward(&a, &b).unwrap();
        let _ = ac.swiglu_backward(&a, &b, &g).unwrap();
        let _ = ac.gelu_erf_backward(&a, &g).unwrap();
        let _ = ac.gelu_tanh_backward(&a, &g).unwrap();
        let _ = ac.relu_backward(&a, &g).unwrap();
        let _ = ac.rope_half_split_forward(&x4, &cos, &sin).unwrap();
        let _ = ac.rope_half_split_backward(&x4, &cos, &sin).unwrap();
        let _ = ac.rope_partial_forward(&x4, &cos, &sin).unwrap();
        let _ = ac.rope_partial_backward(&x4, &cos, &sin).unwrap();
        let _ = ac.rope_interleaved_forward(&x4, &cos, &sin).unwrap();
        let _ = ac.rope_interleaved_backward(&x4, &cos, &sin).unwrap();
        assert_eq!(
            ac.inner.to_f32_calls.load(Ordering::Relaxed),
            before,
            "homogeneous Bf16 pointwise and RoPE ops must stay un-widened"
        );
    }

    #[test]
    fn f16_autocast_passes_all_16_pointwise_rope_and_data_movement_ops_natively_past_real_validators(
    ) {
        let budget = Budget::new(1 << 22);
        let ac = Autocast::new(
            Rec::new(budget.clone())
                .with_native_f16_compute()
                .validating_pointwise(),
        );
        assert!(ac.native_f16_compute());

        let _guard = ac.autocast_region(AutocastMode::F16).unwrap();

        let make_tagged_f16 = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            let f32_t = Tensor::from_f32(&vec![0.5; n], shape, &budget).unwrap();
            let t = ac.inner.to_f16(&f32_t).unwrap();
            t.set_compute_tag(COMPUTE_F16);
            assert_eq!(t.dtype(), DType::F16);
            t
        };

        let a = make_tagged_f16(&[2, 4]);
        let b = make_tagged_f16(&[2, 4]);
        let c = make_tagged_f16(&[2, 4]);
        let slice_grad = make_tagged_f16(&[2, 2]);
        let rope_x = make_tagged_f16(&[1, 2, 2, 4]);
        let cos_half = Tensor::from_f32(&[1.0; 8], &[2, 4], &budget).unwrap();
        let sin_half = Tensor::from_f32(&[0.0; 8], &[2, 4], &budget).unwrap();
        let cos_partial = Tensor::from_f32(&[1.0; 4], &[2, 2], &budget).unwrap();
        let sin_partial = Tensor::from_f32(&[0.0; 4], &[2, 2], &budget).unwrap();

        let to_f32_count = || ac.inner.to_f32_calls.load(Ordering::Relaxed);

        // Matching tagged F16 passes through every op with zero widening: the
        // validators accept F16, so a native-F16 backend runs it in F16.
        // 6 pointwise / SwiGLU ops via align_pointwise_2 and align_pointwise_3
        let before = to_f32_count();
        let out = ac.silu_backward(&a, &b).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac.swiglu_forward(&a, &b).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let (dg, du) = ac.swiglu_backward(&a, &b, &c).unwrap();
        assert_eq!(dg.dtype(), DType::F16);
        assert_eq!(dg.compute_tag(), COMPUTE_F16);
        assert_eq!(du.dtype(), DType::F16);
        assert_eq!(du.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac.gelu_erf_backward(&a, &b).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac.gelu_tanh_backward(&a, &b).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac.relu_backward(&a, &b).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        // 4 data-movement ops: permute, slice, slice_backward, concat
        let before = to_f32_count();
        let out = ac.permute(&a, &[1, 0]).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac.slice(&a, 1, 0, 2).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac.slice_backward(&slice_grad, &[2, 4], 1, 0).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac.concat(&[&a, &b], 0).unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        // 6 RoPE ops: half-split, partial, and interleaved forward + backward
        let before = to_f32_count();
        let out = ac
            .rope_half_split_forward(&rope_x, &cos_half, &sin_half)
            .unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac
            .rope_half_split_backward(&rope_x, &cos_half, &sin_half)
            .unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac
            .rope_partial_forward(&rope_x, &cos_partial, &sin_partial)
            .unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac
            .rope_partial_backward(&rope_x, &cos_partial, &sin_partial)
            .unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac
            .rope_interleaved_forward(&rope_x, &cos_partial, &sin_partial)
            .unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);

        let before = to_f32_count();
        let out = ac
            .rope_interleaved_backward(&rope_x, &cos_partial, &sin_partial)
            .unwrap();
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(out.compute_tag(), COMPUTE_F16);
        assert_eq!(to_f32_count() - before, 0);
    }

    #[test]
    fn bf16_autocast_emits_zero_to_f32_casts_for_matching_bf16_on_all_16_ops() {
        let budget = Budget::new(1 << 22);
        let ac = Autocast::new(
            Rec::new(budget.clone())
                .with_native_bf16_compute()
                .validating_pointwise(),
        );
        assert!(ac.native_bf16_compute());

        let _guard = ac.autocast_region(AutocastMode::Bf16).unwrap();

        let make_tagged_bf16 = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            let f32_t = Tensor::from_f32(&vec![0.5; n], shape, &budget).unwrap();
            let t = ac.inner.to_bf16(&f32_t).unwrap();
            t.set_compute_tag(COMPUTE_BF16);
            assert_eq!(t.dtype(), DType::Bf16);
            t
        };

        let a = make_tagged_bf16(&[2, 4]);
        let b = make_tagged_bf16(&[2, 4]);
        let c = make_tagged_bf16(&[2, 4]);
        let slice_grad = make_tagged_bf16(&[2, 2]);
        let rope_x = make_tagged_bf16(&[1, 2, 2, 4]);
        let cos_half = Tensor::from_f32(&[1.0; 8], &[2, 4], &budget).unwrap();
        let sin_half = Tensor::from_f32(&[0.0; 8], &[2, 4], &budget).unwrap();
        let cos_partial = Tensor::from_f32(&[1.0; 4], &[2, 2], &budget).unwrap();
        let sin_partial = Tensor::from_f32(&[0.0; 4], &[2, 2], &budget).unwrap();

        let check_bf16 = |t: &Tensor| {
            assert_eq!(t.dtype(), DType::Bf16);
            assert_eq!(t.compute_tag(), COMPUTE_BF16);
        };

        check_bf16(&ac.silu_backward(&a, &b).unwrap());
        check_bf16(&ac.swiglu_forward(&a, &b).unwrap());
        let (dg, du) = ac.swiglu_backward(&a, &b, &c).unwrap();
        check_bf16(&dg);
        check_bf16(&du);
        check_bf16(&ac.gelu_erf_backward(&a, &b).unwrap());
        check_bf16(&ac.gelu_tanh_backward(&a, &b).unwrap());
        check_bf16(&ac.relu_backward(&a, &b).unwrap());
        check_bf16(&ac.permute(&a, &[1, 0]).unwrap());
        check_bf16(&ac.slice(&a, 1, 0, 2).unwrap());
        check_bf16(&ac.slice_backward(&slice_grad, &[2, 4], 1, 0).unwrap());
        check_bf16(&ac.concat(&[&a, &b], 0).unwrap());
        check_bf16(
            &ac.rope_half_split_forward(&rope_x, &cos_half, &sin_half)
                .unwrap(),
        );
        check_bf16(
            &ac.rope_half_split_backward(&rope_x, &cos_half, &sin_half)
                .unwrap(),
        );
        check_bf16(
            &ac.rope_partial_forward(&rope_x, &cos_partial, &sin_partial)
                .unwrap(),
        );
        check_bf16(
            &ac.rope_partial_backward(&rope_x, &cos_partial, &sin_partial)
                .unwrap(),
        );
        check_bf16(
            &ac.rope_interleaved_forward(&rope_x, &cos_partial, &sin_partial)
                .unwrap(),
        );
        check_bf16(
            &ac.rope_interleaved_backward(&rope_x, &cos_partial, &sin_partial)
                .unwrap(),
        );

        assert_eq!(
            ac.inner.to_f32_calls.load(Ordering::Relaxed),
            0,
            "native Bf16 fast paths must emit zero to_f32 casts across all 16 ops"
        );
    }

    #[test]
    fn untagged_f16_passes_real_validators_unwidened_on_all_16_ops() {
        let budget = Budget::new(1 << 22);
        let ac = Autocast::new(
            Rec::new(budget.clone())
                .with_native_f16_compute()
                .validating_pointwise(),
        );

        let make_untagged_f16 = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            let f32_t = Tensor::from_f32(&vec![0.5; n], shape, &budget).unwrap();
            let t = ac.inner.to_f16(&f32_t).unwrap();
            assert_eq!(t.dtype(), DType::F16);
            assert_eq!(t.compute_tag(), COMPUTE_F32);
            t
        };

        let a = make_untagged_f16(&[2, 4]);
        let b = make_untagged_f16(&[2, 4]);
        let c = make_untagged_f16(&[2, 4]);
        let slice_grad = make_untagged_f16(&[2, 2]);
        let rope_x = make_untagged_f16(&[1, 2, 2, 4]);
        let cos_half = Tensor::from_f32(&[1.0; 8], &[2, 4], &budget).unwrap();
        let sin_half = Tensor::from_f32(&[0.0; 8], &[2, 4], &budget).unwrap();
        let cos_partial = Tensor::from_f32(&[1.0; 4], &[2, 2], &budget).unwrap();
        let sin_partial = Tensor::from_f32(&[0.0; 4], &[2, 2], &budget).unwrap();

        // F16 is a valid operand dtype for these 16 ops, so a caller-owned
        // (untagged) F16 tensor reaches the backend as F16 and is never widened.
        let assert_f16_out = |name: &str, out: Tensor| {
            assert_eq!(out.dtype(), DType::F16, "{name}: expected F16 output");
        };

        assert_f16_out("silu_backward", ac.silu_backward(&a, &b).unwrap());
        assert_f16_out("swiglu_forward", ac.swiglu_forward(&a, &b).unwrap());
        assert_f16_out("swiglu_backward", ac.swiglu_backward(&a, &b, &c).unwrap().0);
        assert_f16_out("gelu_erf_backward", ac.gelu_erf_backward(&a, &b).unwrap());
        assert_f16_out("gelu_tanh_backward", ac.gelu_tanh_backward(&a, &b).unwrap());
        assert_f16_out("relu_backward", ac.relu_backward(&a, &b).unwrap());
        assert_f16_out("permute", ac.permute(&a, &[1, 0]).unwrap());
        assert_f16_out("slice", ac.slice(&a, 1, 0, 2).unwrap());
        assert_f16_out(
            "slice_backward",
            ac.slice_backward(&slice_grad, &[2, 4], 1, 0).unwrap(),
        );
        assert_f16_out("concat", ac.concat(&[&a, &b], 0).unwrap());
        assert_f16_out(
            "rope_half_split_forward",
            ac.rope_half_split_forward(&rope_x, &cos_half, &sin_half)
                .unwrap(),
        );
        assert_f16_out(
            "rope_half_split_backward",
            ac.rope_half_split_backward(&rope_x, &cos_half, &sin_half)
                .unwrap(),
        );
        assert_f16_out(
            "rope_partial_forward",
            ac.rope_partial_forward(&rope_x, &cos_partial, &sin_partial)
                .unwrap(),
        );
        assert_f16_out(
            "rope_partial_backward",
            ac.rope_partial_backward(&rope_x, &cos_partial, &sin_partial)
                .unwrap(),
        );
        assert_f16_out(
            "rope_interleaved_forward",
            ac.rope_interleaved_forward(&rope_x, &cos_partial, &sin_partial)
                .unwrap(),
        );
        assert_f16_out(
            "rope_interleaved_backward",
            ac.rope_interleaved_backward(&rope_x, &cos_partial, &sin_partial)
                .unwrap(),
        );

        assert_eq!(
            ac.inner.to_f32_calls.load(Ordering::Relaxed),
            0,
            "untagged F16 operands must never be widened"
        );
    }

    #[test]
    fn native_fp8_compute_routes_linear_through_one_byte_fp8_without_host_scans() {
        let budget = Budget::new(1 << 20);
        let default_ac = Autocast::new(Rec::new(budget.clone()));
        assert!(!default_ac.native_fp8_compute());
        assert!(!default_ac.native_compute(HalfPrecision::Fp8E4M3));

        let native_ac = Autocast::new(
            Rec::new(budget.clone())
                .with_backend_id(BackendId::Cuda)
                .with_native_fp8_compute(),
        );
        assert!(native_ac.native_fp8_compute());
        assert!(native_ac.native_compute(HalfPrecision::Fp8E4M3));

        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &budget).unwrap();
        let w = Tensor::from_f32(&[0.5, -0.5, 1.0, 0.25], &[2, 2], &budget).unwrap();
        let dy = Tensor::from_f32(&[0.1, 0.2, 0.3, 0.4], &[2, 2], &budget).unwrap();

        let _guard = native_ac.autocast_region(AutocastMode::Fp8).unwrap();
        let y = native_ac.linear_forward(&x, &w).unwrap();
        assert_eq!(y.dtype(), DType::Fp8E4M3);
        assert_eq!(y.compute_tag(), COMPUTE_FP8_E4M3);

        let (dx, dw) = native_ac.linear_backward(&x, &w, &dy).unwrap();
        assert_eq!(dx.dtype(), DType::Fp8E4M3);
        assert_eq!(dx.compute_tag(), COMPUTE_FP8_E4M3);
        assert_eq!(dw.dtype(), DType::F32);
        assert_eq!(dw.compute_tag(), COMPUTE_F32);

        assert_eq!(
            native_ac.inner.scan_f32_grads_calls.load(Ordering::Relaxed),
            0,
            "native FP8 compute must not call scan_f32_grads"
        );
        assert!(
            native_ac.inner.to_fp8_scaled_calls.load(Ordering::Relaxed) >= 5,
            "expected native FP8 quantization calls for linear forward + backward"
        );
    }

    #[test]
    fn autocast_region_fp8_fails_closed_without_capability() {
        let budget = Budget::new(1 << 20);
        for id in [BackendId::Metal, BackendId::Wgpu, BackendId::Cuda] {
            let ac = Autocast::new(
                Rec::new(budget.clone())
                    .with_backend_id(id)
                    .without_fp8_cast_capability(),
            );
            let err = ac.autocast_region(AutocastMode::Fp8).unwrap_err();
            assert!(
                matches!(
                    err,
                    OjasError::Unsupported {
                        op: "autocast_region",
                        ..
                    }
                ),
                "{id:?} without native_fp8_compute must refuse AutocastMode::Fp8, got {err:?}"
            );
            assert_eq!(ac.autocast_mode().unwrap(), AutocastMode::Off);
        }

        // CPU backend without cast_fp8_e4m3 capability also fails closed.
        let cpu_no_fp8 = Autocast::new(
            Rec::new(budget.clone())
                .with_backend_id(BackendId::Cpu)
                .without_fp8_cast_capability(),
        );
        let err = cpu_no_fp8.autocast_region(AutocastMode::Fp8).unwrap_err();
        assert!(
            matches!(
                err,
                OjasError::Unsupported {
                    op: "autocast_region",
                    ..
                }
            ),
            "CPU without cast_fp8_e4m3 must refuse AutocastMode::Fp8, got {err:?}"
        );
    }
}
