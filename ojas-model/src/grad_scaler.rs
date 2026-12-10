//! Deterministic dynamic loss scaling for `AutocastMode::F16` training.
//!
//! IEEE-754 binary16 has a maximum finite magnitude of `65504.0` and a smallest
//! normal magnitude of `2^-14` (`~6.1e-5`). Without loss scaling, small
//! gradients underflow to zero in FP16; with too large a scale, intermediate
//! gradients overflow to infinity. [`GradScaler`] scales the backward seed
//! before backprop, unscales gradients before clipping/optimizer updates,
//! synchronizes the backend so deferred GPU non-finite faults (CUDA, Metal,
//! WGPU) surface before any parameter or optimizer moment is modified, and
//! deterministically backs off or grows the scale factor.

use ojas_core::{AutocastMode, Backend, OjasError, Tensor};

/// Default initial loss scale for `AutocastMode::F16`.
///
/// Chosen so tiny models (`batch * seq_len >= 4`) keep initial backward seeds
/// well below binary16's `65504.0` ceiling while lifting small gradients above
/// the binary16 subnormal floor (`~6.1e-5`).
pub const DEFAULT_INIT_SCALE: f32 = 1024.0;
pub const DEFAULT_GROWTH_FACTOR: f32 = 2.0;
pub const DEFAULT_BACKOFF_FACTOR: f32 = 0.5;
pub const DEFAULT_GROWTH_INTERVAL: u64 = 2000;
pub const DEFAULT_MIN_SCALE: f32 = 1.0;
pub const DEFAULT_MAX_SCALE: f32 = 65536.0;

/// Deterministic dynamic loss scaler integrated with [`crate::Trainer`].
#[derive(Clone, Debug, PartialEq)]
pub struct GradScaler {
    enabled: bool,
    scale: f32,
    growth_factor: f32,
    backoff_factor: f32,
    growth_interval: u64,
    growth_tracker: u64,
    min_scale: f32,
    max_scale: f32,
    skipped_steps: u64,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self::disabled()
    }
}

impl GradScaler {
    /// Enabled scaler with explicit parameters.
    pub fn new(
        init_scale: f32,
        growth_factor: f32,
        backoff_factor: f32,
        growth_interval: u64,
    ) -> Result<Self, OjasError> {
        const OP: &str = "GradScaler::new";
        if !init_scale.is_finite() || init_scale <= 0.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("init_scale must be finite and > 0, got {init_scale}"),
            });
        }
        if !growth_factor.is_finite() || growth_factor <= 1.0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("growth_factor must be finite and > 1, got {growth_factor}"),
            });
        }
        if !backoff_factor.is_finite() || !(0.0 < backoff_factor && backoff_factor < 1.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!(
                    "backoff_factor must be finite and in (0, 1), got {backoff_factor}"
                ),
            });
        }
        if growth_interval == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "growth_interval must be >= 1".to_string(),
            });
        }
        Ok(Self {
            enabled: true,
            scale: init_scale,
            growth_factor,
            backoff_factor,
            growth_interval,
            growth_tracker: 0,
            min_scale: DEFAULT_MIN_SCALE.min(init_scale),
            max_scale: DEFAULT_MAX_SCALE.max(init_scale),
            skipped_steps: 0,
        })
    }

    /// No-op scaler used for `AutocastMode::Off` and `AutocastMode::Bf16`.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            scale: 1.0,
            growth_factor: DEFAULT_GROWTH_FACTOR,
            backoff_factor: DEFAULT_BACKOFF_FACTOR,
            growth_interval: DEFAULT_GROWTH_INTERVAL,
            growth_tracker: 0,
            min_scale: DEFAULT_MIN_SCALE,
            max_scale: DEFAULT_MAX_SCALE,
            skipped_steps: 0,
        }
    }

    /// Enabled with default parameters for `AutocastMode::F16`, disabled otherwise.
    pub fn for_mode(mode: AutocastMode) -> Self {
        match mode {
            AutocastMode::F16 => Self {
                enabled: true,
                scale: DEFAULT_INIT_SCALE,
                growth_factor: DEFAULT_GROWTH_FACTOR,
                backoff_factor: DEFAULT_BACKOFF_FACTOR,
                growth_interval: DEFAULT_GROWTH_INTERVAL,
                growth_tracker: 0,
                min_scale: DEFAULT_MIN_SCALE,
                max_scale: DEFAULT_MAX_SCALE,
                skipped_steps: 0,
            },
            AutocastMode::Off | AutocastMode::Bf16 => Self::disabled(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Current loss scale (`1.0` when disabled).
    pub fn scale(&self) -> f32 {
        if self.enabled {
            self.scale
        } else {
            1.0
        }
    }

    /// Reciprocal of [`Self::scale`] (`1.0` when disabled).
    pub fn inv_scale(&self) -> f32 {
        if self.enabled {
            1.0 / self.scale
        } else {
            1.0
        }
    }

    /// Override the current scale factor (finite and `> 0`).
    pub fn set_scale(&mut self, scale: f32) -> Result<(), OjasError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(OjasError::OutOfRange {
                op: "GradScaler::set_scale",
                detail: format!("scale must be finite and > 0, got {scale}"),
            });
        }
        self.scale = scale;
        if scale < self.min_scale {
            self.min_scale = scale;
        }
        if scale > self.max_scale {
            self.max_scale = scale;
        }
        Ok(())
    }

    /// Consecutive overflow-free steps since the last scale change.
    pub fn growth_tracker(&self) -> u64 {
        self.growth_tracker
    }

    /// Total optimizer steps skipped due to gradient overflow.
    pub fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    /// Unscale every gradient in place by `1 / scale` and synchronize `backend`
    /// so deferred GPU non-finite faults (CUDA/Metal/WGPU) are reported before
    /// `clip_grad_norm` or optimizer parameter updates run.
    pub fn unscale_grads<B: Backend>(
        &self,
        backend: &B,
        grads: &mut [Tensor],
    ) -> Result<(), OjasError> {
        if !self.enabled {
            return Ok(());
        }
        let inv = self.inv_scale();
        if !inv.is_finite() || inv <= 0.0 {
            return Err(OjasError::NonFinite {
                op: "GradScaler::unscale_grads",
            });
        }
        for grad in grads.iter_mut() {
            backend.scale_grad(grad, inv)?;
        }
        // Flush deferred non-finite fault words (CUDA qd_finite_check_f32,
        // Metal, WGPU) so an overflowed backward or unscale aborts the step
        // before any parameter or optimizer moment is modified.
        backend.sync()
    }

    /// Deterministically update the scale after a step attempt.
    ///
    /// - When `found_overflow` is `true`, multiplies `scale` by
    ///   `backoff_factor` (clamped at `min_scale`), resets `growth_tracker` to
    ///   `0`, and increments `skipped_steps`.
    /// - When `found_overflow` is `false`, increments `growth_tracker`, and
    ///   when it reaches `growth_interval`, multiplies `scale` by
    ///   `growth_factor` (clamped at `max_scale`) and resets `growth_tracker`.
    pub fn update(&mut self, found_overflow: bool) {
        if !self.enabled {
            return;
        }
        if found_overflow {
            self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
            self.growth_tracker = 0;
            self.skipped_steps += 1;
        } else {
            self.growth_tracker += 1;
            if self.growth_tracker >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
                self.growth_tracker = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_scaler_is_identity() {
        let mut s = GradScaler::for_mode(AutocastMode::Off);
        assert!(!s.enabled());
        assert_eq!(s.scale(), 1.0);
        assert_eq!(s.inv_scale(), 1.0);
        s.update(true);
        assert_eq!(s.scale(), 1.0);
        assert_eq!(s.skipped_steps(), 0);

        let bf16 = GradScaler::for_mode(AutocastMode::Bf16);
        assert!(!bf16.enabled());
    }

    #[test]
    fn f16_scaler_backs_off_and_grows_deterministically() {
        let mut s = GradScaler::new(1024.0, 2.0, 0.5, 2).unwrap();
        assert!(s.enabled());
        assert_eq!(s.scale(), 1024.0);

        s.update(true);
        assert_eq!(s.scale(), 512.0);
        assert_eq!(s.skipped_steps(), 1);
        assert_eq!(s.growth_tracker(), 0);

        s.update(false);
        assert_eq!(s.scale(), 512.0);
        assert_eq!(s.growth_tracker(), 1);

        s.update(false);
        assert_eq!(s.scale(), 1024.0);
        assert_eq!(s.growth_tracker(), 0);
    }
}
