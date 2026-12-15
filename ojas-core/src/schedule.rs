//! Unified learning-rate schedules for ojas trainers.
//!
//! [`LrSchedule`] supports both:
//! - **Multiplier mode** (nanolab): constructed via [`LrSchedule::cosine`] or
//!   [`LrSchedule::wsd`] (or converted from [`CosineSchedule`] / [`WsdSchedule`])
//!   and evaluated with [`LrSchedule::multiplier`], returning a multiplier on each
//!   optimizer group's initial learning rate.
//! - **Absolute LR mode** (lappi): constructed via [`LrSchedule::new`],
//!   [`LrSchedule::with_decay`], [`LrSchedule::real_ft`], or
//!   [`LrSchedule::real_ft_with_floor`] and evaluated with [`LrSchedule::lr_at`],
//!   matching Python's `LRSchedule` operation order in `f64`.
//!
//! Supported [`Decay`] modes: [`Decay::Cosine`], [`Decay::Wsd`], [`Decay::Constant`],
//! [`Decay::Linear`], [`Decay::Step`], [`Decay::Exponential`], and [`Decay::OneCycle`].

use std::fmt;

use crate::OjasError;

/// Floor as a fraction of the peak. Nanolab `lr_floor_frac` default.
pub const COSINE_FLOOR_FRAC: f64 = 0.1;

/// Nanolab `wsd_decay_frac` default: the last fifth of the run decays.
pub const WSD_DECAY_FRAC: f64 = 0.2;

/// `run_control.MAX_LOSS_POINTS`: one loss point per optimizer step bounds the schedule too.
pub const MAX_LOSS_POINTS: u64 = 5_000_000;

/// Largest integer that is exact in `f64`. `step + 1` must stay inside it.
const F64_INT_MAX: u64 = 1 << 53;

/// Errors returned when constructing or evaluating an [`LrSchedule`].
#[derive(Debug, Clone, PartialEq)]
pub enum ScheduleError {
    /// Invalid schedule configuration or parameter value.
    Invalid(String),
    /// Requested step is past the end of the schedule.
    PastEnd {
        /// Requested 0-based optimizer step index.
        step: u64,
        /// Total number of scheduled steps.
        total: u64,
    },
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(m) => f.write_str(m),
            Self::PastEnd { step, total } => write!(
                f,
                "step {step} is past the end of a {total}-step schedule. The loop and the schedule \
                 disagree about how long this run is; that is a bug in one of them, not a rate to clamp."
            ),
        }
    }
}

impl std::error::Error for ScheduleError {}

/// How the rate falls from the peak to `min_lr` once the warmup ends. The warmup is the same
/// linear ramp for every kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Decay {
    /// Cosine decay: `0.5 * (1 + cos(pi * x))`. What [`LrSchedule::new`] builds.
    Cosine,
    /// Warmup-stable-decay: holds the peak until `total - trunc(decay_frac * total)`,
    /// then decays linearly toward `min_lr`.
    Wsd {
        /// Fraction of total steps spent in the final linear decay phase (`[0, 1]`).
        decay_frac: f64,
    },
    /// The peak, held to the last step.
    Constant,
    /// `1 - x`: straight down toward `min_lr`, which the last step approaches but does not reach.
    Linear,
    /// `gamma^k`, `k = (step - warmup) / every` (integer division): the rate is multiplied by
    /// `gamma` every `every` steps. Evaluated with `f64::powi`, not with a Python `**` oracle;
    /// the two may differ in the last bit.
    Step {
        /// Number of post-warmup steps between multiplicative decay events (`> 0`).
        every: u64,
        /// Multiplicative decay factor in `(0, 1]`.
        gamma: f64,
    },
    /// `gamma^(step - warmup)`: smooth per-step exponential decay after warmup.
    Exponential {
        /// Multiplicative decay factor per step (`gamma`).
        gamma: f64,
    },
    /// Two-phase cosine 1cycle schedule (Smith & Topin, 2019; PyTorch `OneCycleLR`):
    /// cosine rise from `peak_lr / div_factor` to `peak_lr` over the first `pct_start`
    /// fraction of `total_steps`, followed by cosine decay to
    /// `(peak_lr / div_factor / final_div_factor).max(min_lr)`.
    OneCycle {
        /// Fraction of `total_steps` spent rising to `peak_lr`.
        pct_start: f64,
        /// Initial learning rate divisor (`initial_lr = peak_lr / div_factor`).
        div_factor: f64,
        /// Final learning rate divisor (`final_lr = initial_lr / final_div_factor`).
        final_div_factor: f64,
    },
}

impl Decay {
    /// Validate the decay parameters:
    /// - `Step`: `every > 0` and `gamma` finite in `(0, 1]`
    /// - `Wsd`: `decay_frac` finite in `[0, 1]`
    /// - `Exponential`: `gamma` finite in `(0, 1]`
    /// - `OneCycle`: `pct_start` finite in `(0, 1)`, `div_factor` finite `>= 1.0`,
    ///   `final_div_factor` finite `>= 1.0`
    pub fn validate(&self) -> Result<(), ScheduleError> {
        match *self {
            Self::Step { every, gamma } => {
                if every == 0 {
                    return Err(ScheduleError::Invalid(
                        "step decay: every must be positive, got 0".into(),
                    ));
                }
                if !(gamma.is_finite() && gamma > 0.0 && gamma <= 1.0) {
                    return Err(ScheduleError::Invalid(format!(
                        "step decay: gamma must be finite and in (0, 1], got {gamma}"
                    )));
                }
            }
            Self::Wsd { decay_frac } => {
                if !(decay_frac.is_finite() && (0.0..=1.0).contains(&decay_frac)) {
                    return Err(ScheduleError::Invalid(format!(
                        "wsd decay: decay_frac must be finite and in [0, 1], got {decay_frac}"
                    )));
                }
            }
            Self::Exponential { gamma } => {
                if !(gamma.is_finite() && gamma > 0.0 && gamma <= 1.0) {
                    return Err(ScheduleError::Invalid(format!(
                        "exponential decay: gamma must be finite and in (0, 1], got {gamma}"
                    )));
                }
            }
            Self::OneCycle {
                pct_start,
                div_factor,
                final_div_factor,
            } => {
                if !(pct_start.is_finite() && pct_start > 0.0 && pct_start < 1.0) {
                    return Err(ScheduleError::Invalid(format!(
                        "one_cycle decay: pct_start must be finite and in (0, 1), got {pct_start}"
                    )));
                }
                if !(div_factor.is_finite() && div_factor >= 1.0) {
                    return Err(ScheduleError::Invalid(format!(
                        "one_cycle decay: div_factor must be finite and >= 1, got {div_factor}"
                    )));
                }
                if !(final_div_factor.is_finite() && final_div_factor >= 1.0) {
                    return Err(ScheduleError::Invalid(format!(
                        "one_cycle decay: final_div_factor must be finite and >= 1, got {final_div_factor}"
                    )));
                }
            }
            Self::Cosine | Self::Constant | Self::Linear => {}
        }
        Ok(())
    }
}

/// Fixed-length cosine schedule (multiplier mode, floor [`COSINE_FLOOR_FRAC`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CosineSchedule {
    warmup_steps: u64,
    total_steps: u64,
}

impl CosineSchedule {
    /// `total_steps` must be non-zero, and both counts exact in `f64`.
    /// `warmup_steps` 0 means no warmup.
    pub fn new(warmup_steps: u64, total_steps: u64) -> Result<Self, OjasError> {
        if total_steps == 0 {
            return Err(OjasError::OutOfRange {
                op: "cosine_schedule",
                detail: "total steps 0".to_string(),
            });
        }
        exact_step("cosine_schedule", warmup_steps)?;
        exact_step("cosine_schedule", total_steps)?;
        Ok(Self {
            warmup_steps,
            total_steps,
        })
    }

    /// Number of linear warmup steps.
    pub fn warmup_steps(self) -> u64 {
        self.warmup_steps
    }

    /// Total number of scheduled steps.
    pub fn total_steps(self) -> u64 {
        self.total_steps
    }

    /// Multiplier applied to a group's initial learning rate at `step` (0-based).
    pub fn multiplier(self, step: u64) -> Result<f64, OjasError> {
        cosine_multiplier(self.warmup_steps, self.total_steps, COSINE_FLOOR_FRAC, step)
    }
}

/// Nanolab warmup-stable-decay (`schedules.py` `WSDSchedule`), as a
/// multiplier on each group's initial learning rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WsdSchedule {
    warmup_steps: u64,
    total_steps: u64,
    decay_frac: f64,
}

impl WsdSchedule {
    /// Construct a new WSD schedule. `total_steps` must be non-zero, `decay_frac` in `[0, 1]`,
    /// and both step counts exact in `f64`.
    pub fn new(warmup_steps: u64, total_steps: u64, decay_frac: f64) -> Result<Self, OjasError> {
        const OP: &str = "wsd_schedule";
        if total_steps == 0 {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: "total steps 0".to_string(),
            });
        }
        if !(decay_frac.is_finite() && (0.0..=1.0).contains(&decay_frac)) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("decay fraction {decay_frac} is outside [0, 1]"),
            });
        }
        exact_step(OP, warmup_steps)?;
        exact_step(OP, total_steps)?;
        Ok(Self {
            warmup_steps,
            total_steps,
            decay_frac,
        })
    }

    /// Number of linear warmup steps.
    pub fn warmup_steps(self) -> u64 {
        self.warmup_steps
    }

    /// Total number of scheduled steps.
    pub fn total_steps(self) -> u64 {
        self.total_steps
    }

    /// Fraction of total steps spent in the final linear decay phase.
    pub fn decay_frac(self) -> f64 {
        self.decay_frac
    }

    /// Multiplier applied to a group's initial learning rate at `step` (0-based).
    pub fn multiplier(self, step: u64) -> Result<f64, OjasError> {
        wsd_multiplier(
            self.warmup_steps,
            self.total_steps,
            self.decay_frac,
            COSINE_FLOOR_FRAC,
            step,
        )
    }
}

/// Unified learning-rate schedule: linear warmup, then a [`Decay`] (cosine, WSD,
/// constant, linear, or step) toward `min_lr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LrSchedule {
    peak_lr: f64,
    total_steps: u64,
    warmup_steps: u64,
    min_lr: f64,
    decay: Decay,
}

impl From<CosineSchedule> for LrSchedule {
    fn from(s: CosineSchedule) -> Self {
        Self {
            peak_lr: 1.0,
            total_steps: s.total_steps,
            warmup_steps: s.warmup_steps,
            min_lr: COSINE_FLOOR_FRAC,
            decay: Decay::Cosine,
        }
    }
}

impl From<WsdSchedule> for LrSchedule {
    fn from(s: WsdSchedule) -> Self {
        Self {
            peak_lr: 1.0,
            total_steps: s.total_steps,
            warmup_steps: s.warmup_steps,
            min_lr: COSINE_FLOOR_FRAC,
            decay: Decay::Wsd {
                decay_frac: s.decay_frac,
            },
        }
    }
}

impl LrSchedule {
    /// Nanolab multiplier-mode cosine schedule (peak 1.0, floor [`COSINE_FLOOR_FRAC`]).
    pub fn cosine(warmup_steps: u64, total_steps: u64) -> Result<Self, OjasError> {
        Ok(Self::from(CosineSchedule::new(warmup_steps, total_steps)?))
    }

    /// Nanolab multiplier-mode WSD schedule (peak 1.0, floor [`COSINE_FLOOR_FRAC`]).
    pub fn wsd(warmup_steps: u64, total_steps: u64, decay_frac: f64) -> Result<Self, OjasError> {
        Ok(Self::from(WsdSchedule::new(
            warmup_steps,
            total_steps,
            decay_frac,
        )?))
    }

    /// The checks of `LRSchedule.__post_init__`, in its order; cosine decay.
    pub fn new(
        peak_lr: f64,
        total_steps: u64,
        warmup_steps: u64,
        min_lr: f64,
    ) -> Result<Self, ScheduleError> {
        Self::with_decay(peak_lr, total_steps, warmup_steps, min_lr, Decay::Cosine)
    }

    /// [`LrSchedule::new`] with the decay given. Every check of `new` applies to every kind;
    /// a step decay is also refused for `every == 0` and for a `gamma` that is not finite or
    /// is outside `(0, 1]`, and a WSD decay is refused for `decay_frac` outside `[0, 1]`.
    pub fn with_decay(
        peak_lr: f64,
        total_steps: u64,
        warmup_steps: u64,
        min_lr: f64,
        decay: Decay,
    ) -> Result<Self, ScheduleError> {
        let bad = |m: String| Err(ScheduleError::Invalid(m));
        if !peak_lr.is_finite() {
            return bad(format!("peak_lr must be finite, got {peak_lr}"));
        }
        if !min_lr.is_finite() {
            return bad(format!("min_lr must be finite, got {min_lr}"));
        }
        if peak_lr <= 0.0 {
            return bad(format!("peak_lr must be positive, got {peak_lr}"));
        }
        if min_lr < 0.0 {
            return bad(format!("min_lr must be non-negative, got {min_lr}"));
        }
        if min_lr > peak_lr {
            return bad(format!(
                "min_lr {min_lr} exceeds peak_lr {peak_lr}: the schedule would decay upwards"
            ));
        }
        if total_steps == 0 {
            return bad(format!("total_steps must be positive, got {total_steps}"));
        }
        if total_steps > MAX_LOSS_POINTS {
            return bad(format!(
                "total_steps {total_steps} exceeds MAX_LOSS_POINTS {MAX_LOSS_POINTS}: the loss log \
                 this schedule implies would not be bounded"
            ));
        }
        if warmup_steps >= total_steps {
            return bad(format!(
                "warmup_steps {warmup_steps} >= total_steps {total_steps}: the run would end before \
                 the warmup does, so the peak rate is never reached and the recipe's stated peak_lr \
                 describes a rate this run never uses"
            ));
        }
        decay.validate()?;
        Ok(Self {
            peak_lr,
            total_steps,
            warmup_steps,
            min_lr,
            decay,
        })
    }

    /// `tools/real_ft_run._control`'s schedule: peak `lr`, warmup `max(1, steps // 20)`, floor
    /// `lr / 10`.
    pub fn real_ft(lr: f64, steps: u64) -> Result<Self, ScheduleError> {
        Self::real_ft_with_floor(lr, steps, lr / 10.0)
    }

    /// `tools/real_ft_run._control` under `--min-lr min_lr`: the same peak and warmup as
    /// [`LrSchedule::real_ft`], with the given cosine floor.
    pub fn real_ft_with_floor(lr: f64, steps: u64, min_lr: f64) -> Result<Self, ScheduleError> {
        Self::new(lr, steps, (steps / 20).max(1), min_lr)
    }

    /// Two-phase cosine 1cycle schedule ([`Decay::OneCycle`]) with `warmup_steps = 0` and
    /// `min_lr = 0.0`.
    pub fn one_cycle(
        peak_lr: f64,
        total_steps: u64,
        pct_start: f64,
        div_factor: f64,
        final_div_factor: f64,
    ) -> Result<Self, ScheduleError> {
        Self::with_decay(
            peak_lr,
            total_steps,
            0,
            0.0,
            Decay::OneCycle {
                pct_start,
                div_factor,
                final_div_factor,
            },
        )
    }

    /// Peak learning rate reached at the end of warmup.
    pub fn peak_lr(&self) -> f64 {
        self.peak_lr
    }

    /// Total number of scheduled steps.
    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }

    /// Number of linear warmup steps.
    pub fn warmup_steps(&self) -> u64 {
        self.warmup_steps
    }

    /// Minimum learning rate floor.
    pub fn min_lr(&self) -> f64 {
        self.min_lr
    }

    /// Post-warmup decay mode.
    pub fn decay(&self) -> Decay {
        self.decay
    }

    /// The absolute learning rate for `step` (0-based over optimizer steps).
    /// Refuses `step >= total_steps` with [`ScheduleError::PastEnd`].
    pub fn lr_at(&self, step: u64) -> Result<f64, ScheduleError> {
        if step >= self.total_steps {
            return Err(ScheduleError::PastEnd {
                step,
                total: self.total_steps,
            });
        }
        if let Decay::OneCycle {
            pct_start,
            div_factor,
            final_div_factor,
        } = self.decay
        {
            if self.total_steps == 1 {
                return Ok(self.peak_lr);
            }
            let initial_lr = self.peak_lr / div_factor;
            let final_lr = (initial_lr / final_div_factor).max(self.min_lr);
            let up_end = (((self.total_steps as f64) * pct_start).floor() as u64)
                .clamp(1, self.total_steps - 1);
            if step <= up_end {
                let pct = step as f64 / up_end as f64;
                let cos_val = 0.5 * (1.0 + (std::f64::consts::PI * pct).cos());
                return Ok(self.peak_lr + (initial_lr - self.peak_lr) * cos_val);
            }
            let down_span = (self.total_steps - 1) - up_end;
            let pct = (step - up_end) as f64 / down_span as f64;
            let cos_val = 0.5 * (1.0 + (std::f64::consts::PI * pct).cos());
            return Ok(final_lr + (self.peak_lr - final_lr) * cos_val);
        }
        // u64 -> f64 is exact for every value MAX_LOSS_POINTS admits.
        if step < self.warmup_steps {
            return Ok(self.peak_lr * (step + 1) as f64 / self.warmup_steps as f64);
        }
        let span = self.total_steps - self.warmup_steps;
        let progress = (step - self.warmup_steps) as f64 / span as f64;
        let decay = match self.decay {
            Decay::Cosine => 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()),
            Decay::Wsd { decay_frac } => {
                let decay_steps = (decay_frac * self.total_steps as f64) as u64;
                let decay_start = self.total_steps - decay_steps;
                if step < decay_start {
                    1.0
                } else {
                    1.0 - (step - decay_start) as f64 / decay_steps.max(1) as f64
                }
            }
            Decay::Constant => 1.0,
            Decay::Linear => 1.0 - progress,
            Decay::Step { every, gamma } => {
                let k = i32::try_from((step - self.warmup_steps) / every).map_err(|_| {
                    ScheduleError::Invalid(format!(
                        "step decay exponent for step {step} does not fit an i32"
                    ))
                })?;
                gamma.powi(k)
            }
            Decay::Exponential { gamma } => {
                let k = i32::try_from(step - self.warmup_steps).map_err(|_| {
                    ScheduleError::Invalid(format!(
                        "exponential decay exponent for step {step} does not fit an i32"
                    ))
                })?;
                gamma.powi(k)
            }
            Decay::OneCycle { .. } => unreachable!("handled above"),
        };
        Ok(self.min_lr + (self.peak_lr - self.min_lr) * decay)
    }

    /// Multiplier applied to a group's initial learning rate at `step` (0-based).
    ///
    /// For schedules built with [`LrSchedule::cosine`] or [`LrSchedule::wsd`], this
    /// matches nanolab's exact `f64` operation order and boundary rules.
    pub fn multiplier(self, step: u64) -> Result<f64, OjasError> {
        let floor = if self.peak_lr == 1.0 {
            self.min_lr
        } else {
            self.min_lr / self.peak_lr
        };
        match self.decay {
            Decay::Cosine => cosine_multiplier(self.warmup_steps, self.total_steps, floor, step),
            Decay::Wsd { decay_frac } => {
                wsd_multiplier(self.warmup_steps, self.total_steps, decay_frac, floor, step)
            }
            Decay::Constant
            | Decay::Linear
            | Decay::Step { .. }
            | Decay::Exponential { .. }
            | Decay::OneCycle { .. } => {
                let lr = self.lr_at(step).map_err(|e| OjasError::OutOfRange {
                    op: "lr_schedule",
                    detail: e.to_string(),
                })?;
                let mult = lr / self.peak_lr;
                if !mult.is_finite() {
                    return Err(OjasError::NonFinite { op: "lr_schedule" });
                }
                Ok(mult)
            }
        }
    }
}

/// `initial_lr * multiplier`. Both factors and the product must be finite.
pub fn scaled_lr(initial_lr: f64, multiplier: f64) -> Result<f64, OjasError> {
    const OP: &str = "cosine_schedule";
    if !(initial_lr.is_finite() && multiplier.is_finite()) {
        return Err(OjasError::NonFinite { op: OP });
    }
    let lr = initial_lr * multiplier;
    if !lr.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    Ok(lr)
}

fn cosine_multiplier(
    warmup_steps: u64,
    total_steps: u64,
    floor: f64,
    step: u64,
) -> Result<f64, OjasError> {
    const OP: &str = "cosine_schedule";
    if step.checked_add(1).is_none() {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "step counter is u64::MAX".to_string(),
        });
    }
    exact_step(OP, step)?;
    exact_step(OP, step + 1)?;
    let step_f = step as f64;
    let warmup = warmup_steps as f64;
    if step < warmup_steps {
        return Ok((step_f + 1.0) / warmup);
    }
    let span = (total_steps as f64) - warmup;
    let denom = if span < 1.0 { 1.0 } else { span };
    let t = ((step_f - warmup) / denom).clamp(0.0, 1.0);
    let multiplier = floor + (1.0 - floor) * 0.5 * (1.0 + crate::cos_f64(std::f64::consts::PI * t));
    if !multiplier.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    Ok(multiplier)
}

fn wsd_multiplier(
    warmup_steps: u64,
    total_steps: u64,
    decay_frac: f64,
    floor: f64,
    step: u64,
) -> Result<f64, OjasError> {
    const OP: &str = "wsd_schedule";
    if step.checked_add(1).is_none() {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: "step counter is u64::MAX".to_string(),
        });
    }
    exact_step(OP, step)?;
    exact_step(OP, step + 1)?;
    if step > total_steps {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("step {step} is past the schedule's {total_steps} steps"),
        });
    }
    if step < warmup_steps {
        return Ok((step as f64 + 1.0) / warmup_steps as f64);
    }
    let decay_steps = (decay_frac * total_steps as f64) as u64;
    let decay_start = total_steps - decay_steps;
    if step < decay_start {
        return Ok(1.0);
    }
    let frac = (step - decay_start) as f64 / decay_steps.max(1) as f64;
    let multiplier = floor + (1.0 - floor) * (1.0 - frac);
    if !multiplier.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    Ok(multiplier)
}

fn exact_step(op: &'static str, step: u64) -> Result<(), OjasError> {
    if step > F64_INT_MAX {
        Err(OjasError::OutOfRange {
            op,
            detail: format!("step {step} is not an exact f64 integer"),
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_cosine_and_wsd_multipliers() {
        let cos = LrSchedule::cosine(2, 10).unwrap();
        assert_eq!(cos.multiplier(0).unwrap(), 0.5);
        assert_eq!(cos.multiplier(1).unwrap(), 1.0);
        assert_eq!(cos.multiplier(2).unwrap(), 1.0);
        assert_eq!(cos.multiplier(10).unwrap(), COSINE_FLOOR_FRAC);

        let wsd = LrSchedule::wsd(2, 10, 0.2).unwrap();
        assert_eq!(wsd.multiplier(0).unwrap(), 0.5);
        assert_eq!(wsd.multiplier(1).unwrap(), 1.0);
        assert_eq!(wsd.multiplier(7).unwrap(), 1.0);
        assert_eq!(wsd.multiplier(10).unwrap(), COSINE_FLOOR_FRAC);
        assert!(wsd.multiplier(11).is_err());
    }

    #[test]
    fn unified_wsd_lr_at_works() {
        let s = LrSchedule::with_decay(1e-3, 10, 2, 1e-4, Decay::Wsd { decay_frac: 0.2 }).unwrap();
        assert_eq!(s.lr_at(0).unwrap(), 5e-4);
        assert_eq!(s.lr_at(1).unwrap(), 1e-3);
        assert_eq!(s.lr_at(7).unwrap(), 1e-3);
        assert!((s.lr_at(9).unwrap() - 5.5e-4).abs() < 1e-12);
        assert_eq!(
            s.lr_at(10),
            Err(ScheduleError::PastEnd {
                step: 10,
                total: 10
            })
        );
    }

    #[test]
    fn step_decay_multiplier_and_lr_at_agree() {
        let s = LrSchedule::with_decay(
            1e-2,
            20,
            2,
            0.0,
            Decay::Step {
                every: 4,
                gamma: 0.5,
            },
        )
        .unwrap();
        for step in 0..20 {
            let lr = s.lr_at(step).unwrap();
            let mult = s.multiplier(step).unwrap();
            assert!((lr - mult * 1e-2).abs() < 1e-15);
        }
    }
}
