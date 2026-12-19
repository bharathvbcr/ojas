//! The learning-rate schedule: re-exports the unified [`LrSchedule`], [`Decay`],
//! [`ScheduleError`], and [`MAX_LOSS_POINTS`] from [`ojas_core::schedule`] and adds
//! Lappi's JSON serialization (`DecayJson`, `LrScheduleJson`).

use ojas_io::json::JsonValue as Value;

pub use ojas_core::schedule::{
    scaled_lr, Decay, LrSchedule, ScheduleError, COSINE_FLOOR_FRAC, MAX_LOSS_POINTS, WSD_DECAY_FRAC,
};

use super::pyjson::{float, obj, PyJsonError};

/// JSON serialization for [`Decay`] in Lappi checkpoints and manifests.
pub trait DecayJson: Sized {
    /// Parse the optional `"decay"` member of a schedule JSON object.
    /// Absent is [`Decay::Cosine`].
    fn from_json(schedule: &Value) -> Result<Self, ScheduleError>;
}

impl DecayJson for Decay {
    fn from_json(schedule: &Value) -> Result<Self, ScheduleError> {
        decay_from_json(schedule)
    }
}

/// JSON serialization for [`LrSchedule`] in Lappi checkpoints and manifests.
pub trait LrScheduleJson {
    /// `LRSchedule.to_json`, as the checkpoint and the manifest record it.
    fn to_json(&self) -> Result<Value, PyJsonError>;
}

impl LrScheduleJson for LrSchedule {
    fn to_json(&self) -> Result<Value, PyJsonError> {
        schedule_to_json(self)
    }
}

/// Parse the optional `"decay"` member of a schedule JSON object.
/// Absent is [`Decay::Cosine`]; an explicit `{"kind": "cosine"}` is refused.
pub fn decay_from_json(schedule: &Value) -> Result<Decay, ScheduleError> {
    let bad = |m: String| ScheduleError::Invalid(m);
    let d = match schedule.field_opt("decay") {
        Ok(None) => return Ok(Decay::Cosine),
        Ok(Some(d)) => d,
        Err(e) => return Err(bad(format!("schedule is not an object: {e}"))),
    };
    if d.as_object().is_err() {
        return Err(bad("decay is not an object".into()));
    }
    let member = |key: &str| match d.field_opt(key) {
        Ok(Some(v)) => Ok(v),
        _ => Err(bad(format!("decay has no {key:?}"))),
    };
    let kind = member("kind")?
        .as_str()
        .map_err(|_| bad("decay kind is not a string".into()))?;
    let (decay, allowed): (Decay, &[&str]) = match kind {
        "constant" => (Decay::Constant, &["kind"]),
        "linear" => (Decay::Linear, &["kind"]),
        "step" => (
            Decay::Step {
                every: member("every")?
                    .as_u64()
                    .map_err(|_| bad("decay every is not a non-negative integer".into()))?,
                gamma: member("gamma")?
                    .as_f64()
                    .map_err(|_| bad("decay gamma is not a number".into()))?,
            },
            &["kind", "every", "gamma"],
        ),
        "wsd" => (
            Decay::Wsd {
                decay_frac: member("decay_frac")?
                    .as_f64()
                    .map_err(|_| bad("decay decay_frac is not a number".into()))?,
            },
            &["kind", "decay_frac"],
        ),
        "exponential" => (
            Decay::Exponential {
                gamma: member("gamma")?
                    .as_f64()
                    .map_err(|_| bad("decay gamma is not a number".into()))?,
            },
            &["kind", "gamma"],
        ),
        "one_cycle" => (
            Decay::OneCycle {
                pct_start: member("pct_start")?
                    .as_f64()
                    .map_err(|_| bad("decay pct_start is not a number".into()))?,
                div_factor: member("div_factor")?
                    .as_f64()
                    .map_err(|_| bad("decay div_factor is not a number".into()))?,
                final_div_factor: member("final_div_factor")?
                    .as_f64()
                    .map_err(|_| bad("decay final_div_factor is not a number".into()))?,
            },
            &["kind", "pct_start", "div_factor", "final_div_factor"],
        ),
        other => {
            return Err(bad(format!(
                "decay kind {other:?} is not constant, linear, step, wsd, exponential or one_cycle"
            )));
        }
    };
    d.deny_unknown_keys(allowed)
        .map_err(|e| bad(format!("decay {kind:?}: {e}")))?;
    decay.validate()?;
    Ok(decay)
}

fn decay_to_json(decay: Decay) -> Result<Option<Value>, PyJsonError> {
    Ok(match decay {
        Decay::Cosine => None,
        Decay::Constant => Some(obj([("kind", Value::from("constant"))])?),
        Decay::Linear => Some(obj([("kind", Value::from("linear"))])?),
        Decay::Step { every, gamma } => Some(obj([
            ("kind", Value::from("step")),
            ("every", Value::from(every)),
            ("gamma", float(gamma)?),
        ])?),
        Decay::Wsd { decay_frac } => Some(obj([
            ("kind", Value::from("wsd")),
            ("decay_frac", float(decay_frac)?),
        ])?),
        Decay::Exponential { gamma } => Some(obj([
            ("kind", Value::from("exponential")),
            ("gamma", float(gamma)?),
        ])?),
        Decay::OneCycle {
            pct_start,
            div_factor,
            final_div_factor,
        } => Some(obj([
            ("kind", Value::from("one_cycle")),
            ("pct_start", float(pct_start)?),
            ("div_factor", float(div_factor)?),
            ("final_div_factor", float(final_div_factor)?),
        ])?),
    })
}

/// `LRSchedule.to_json`, as the checkpoint and the manifest record it. A cosine schedule
/// writes exactly Python's four keys; any other decay adds a `"decay"` object.
pub fn schedule_to_json(schedule: &LrSchedule) -> Result<Value, PyJsonError> {
    let mut pairs = vec![
        ("peak_lr", float(schedule.peak_lr())?),
        ("total_steps", Value::from(schedule.total_steps())),
        ("warmup_steps", Value::from(schedule.warmup_steps())),
        ("min_lr", float(schedule.min_lr())?),
    ];
    if let Some(d) = decay_to_json(schedule.decay())? {
        pairs.push(("decay", d));
    }
    obj(pairs)
}

/// Whether [`ReduceOnPlateau`] tracks a metric that should decrease (loss) or increase (accuracy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlateauMode {
    /// Metric improves when it decreases (e.g. validation loss).
    Min,
    /// Metric improves when it increases (e.g. validation accuracy).
    Max,
}

/// How [`ReduceOnPlateau`] compares a new metric against the best seen so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdMode {
    /// Relative threshold: `best * (1 - threshold)` in `Min`, `best * (1 + threshold)` in `Max`.
    Rel,
    /// Absolute threshold: `best - threshold` in `Min`, `best + threshold` in `Max`.
    Abs,
}

/// Configuration for [`ReduceOnPlateau`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReduceOnPlateauConfig {
    /// Initial learning rate before any reductions.
    pub initial_lr: f64,
    /// Whether lower (`Min`) or higher (`Max`) metric values represent improvement.
    pub mode: PlateauMode,
    /// Multiplicative factor applied when reducing the learning rate (`(0, 1)`).
    pub factor: f64,
    /// Number of non-improving observations allowed before reducing the learning rate.
    pub patience: u64,
    /// Minimum change required to qualify as a metric improvement.
    pub threshold: f64,
    /// How `threshold` is interpreted (`Rel` or `Abs`).
    pub threshold_mode: ThresholdMode,
    /// Number of observations to wait after a reduction before resuming normal monitoring.
    pub cooldown: u64,
    /// Lower bound on the learning rate.
    pub min_lr: f64,
    /// Minimum absolute change required to apply a learning-rate update.
    pub eps: f64,
}

impl ReduceOnPlateauConfig {
    /// Default configuration matching PyTorch's `ReduceLROnPlateau`:
    /// `mode = Min`, `factor = 0.1`, `patience = 10`, `threshold = 1e-4`,
    /// `threshold_mode = Rel`, `cooldown = 0`, `min_lr = 0.0`, `eps = 1e-8`.
    pub fn new(initial_lr: f64) -> Self {
        Self {
            initial_lr,
            mode: PlateauMode::Min,
            factor: 0.1,
            patience: 10,
            threshold: 1e-4,
            threshold_mode: ThresholdMode::Rel,
            cooldown: 0,
            min_lr: 0.0,
            eps: 1e-8,
        }
    }

    /// Set the monitored metric direction (`Min` or `Max`).
    pub fn with_mode(mut self, mode: PlateauMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set the multiplicative decay factor applied on plateau.
    pub fn with_factor(mut self, factor: f64) -> Self {
        self.factor = factor;
        self
    }

    /// Set the number of non-improving observations before reducing the learning rate.
    pub fn with_patience(mut self, patience: u64) -> Self {
        self.patience = patience;
        self
    }

    /// Set the minimum metric improvement threshold.
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    /// Set whether `threshold` is relative (`Rel`) or absolute (`Abs`).
    pub fn with_threshold_mode(mut self, threshold_mode: ThresholdMode) -> Self {
        self.threshold_mode = threshold_mode;
        self
    }

    /// Set the cooldown period after each learning-rate reduction.
    pub fn with_cooldown(mut self, cooldown: u64) -> Self {
        self.cooldown = cooldown;
        self
    }

    /// Set the lower bound on the learning rate.
    pub fn with_min_lr(mut self, min_lr: f64) -> Self {
        self.min_lr = min_lr;
        self
    }

    /// Set the minimum absolute learning-rate change required to apply an update.
    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
}

/// Metric-driven learning-rate scheduler that reduces the rate by `factor` when a monitored
/// metric stops improving for `patience + 1` consecutive observations.
///
/// Mirrors PyTorch's `torch.optim.lr_scheduler.ReduceLROnPlateau`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReduceOnPlateau {
    config: ReduceOnPlateauConfig,
    lr: f64,
    best: Option<f64>,
    num_bad_epochs: u64,
    cooldown_counter: u64,
}

impl ReduceOnPlateau {
    /// Validate `config` and construct a new [`ReduceOnPlateau`] scheduler.
    pub fn new(config: ReduceOnPlateauConfig) -> Result<Self, ScheduleError> {
        let bad = |m: String| Err(ScheduleError::Invalid(m));
        if !(config.initial_lr.is_finite() && config.initial_lr > 0.0) {
            return bad(format!(
                "reduce_on_plateau: initial_lr must be finite and positive, got {}",
                config.initial_lr
            ));
        }
        if !(config.factor.is_finite() && config.factor > 0.0 && config.factor < 1.0) {
            return bad(format!(
                "reduce_on_plateau: factor must be finite and in (0, 1), got {}",
                config.factor
            ));
        }
        if !(config.threshold.is_finite() && config.threshold >= 0.0) {
            return bad(format!(
                "reduce_on_plateau: threshold must be finite and non-negative, got {}",
                config.threshold
            ));
        }
        if !(config.min_lr.is_finite()
            && config.min_lr >= 0.0
            && config.min_lr <= config.initial_lr)
        {
            return bad(format!(
                "reduce_on_plateau: min_lr must be finite and in [0, initial_lr], got {}",
                config.min_lr
            ));
        }
        if !(config.eps.is_finite() && config.eps >= 0.0) {
            return bad(format!(
                "reduce_on_plateau: eps must be finite and non-negative, got {}",
                config.eps
            ));
        }
        Ok(Self {
            lr: config.initial_lr,
            config,
            best: None,
            num_bad_epochs: 0,
            cooldown_counter: 0,
        })
    }

    /// The current learning rate.
    pub fn current_lr(&self) -> f64 {
        self.lr
    }

    /// The best metric value observed so far, or `None` before the first [`Self::step`].
    pub fn best(&self) -> Option<f64> {
        self.best
    }

    /// Number of consecutive non-improving observations since the last improvement or reduction.
    pub fn num_bad_epochs(&self) -> u64 {
        self.num_bad_epochs
    }

    /// Remaining cooldown steps before normal patience counting resumes.
    pub fn cooldown_counter(&self) -> u64 {
        self.cooldown_counter
    }

    /// Configuration this scheduler was created with.
    pub fn config(&self) -> ReduceOnPlateauConfig {
        self.config
    }

    fn is_better(&self, metric: f64, best: f64) -> bool {
        match (self.config.mode, self.config.threshold_mode) {
            (PlateauMode::Min, ThresholdMode::Rel) => metric < best * (1.0 - self.config.threshold),
            (PlateauMode::Min, ThresholdMode::Abs) => metric < best - self.config.threshold,
            (PlateauMode::Max, ThresholdMode::Rel) => metric > best * (1.0 + self.config.threshold),
            (PlateauMode::Max, ThresholdMode::Abs) => metric > best + self.config.threshold,
        }
    }

    /// Record a new scalar metric observation and return the resulting learning rate.
    ///
    /// Refuses non-finite metrics (`NaN` or `±Inf`) without mutating state.
    pub fn step(&mut self, metric: f64) -> Result<f64, ScheduleError> {
        if !metric.is_finite() {
            return Err(ScheduleError::Invalid(format!(
                "reduce_on_plateau: metric must be finite, got {metric}"
            )));
        }
        match self.best {
            None => {
                self.best = Some(metric);
                self.num_bad_epochs = 0;
            }
            Some(best) if self.is_better(metric, best) => {
                self.best = Some(metric);
                self.num_bad_epochs = 0;
            }
            Some(_) => {
                self.num_bad_epochs += 1;
            }
        }

        if self.cooldown_counter > 0 {
            self.cooldown_counter -= 1;
            self.num_bad_epochs = 0;
        }

        if self.num_bad_epochs > self.config.patience {
            let new_lr = (self.lr * self.config.factor).max(self.config.min_lr);
            if self.lr - new_lr > self.config.eps {
                self.lr = new_lr;
            }
            self.cooldown_counter = self.config.cooldown;
            self.num_bad_epochs = 0;
        }

        Ok(self.lr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_what_lrschedule_refuses() {
        assert!(LrSchedule::new(0.0, 10, 1, 0.0).is_err());
        assert!(LrSchedule::new(f64::NAN, 10, 1, 0.0).is_err());
        assert!(LrSchedule::new(1e-5, 10, 1, -1.0).is_err());
        assert!(
            LrSchedule::new(1e-5, 10, 1, 1e-4).is_err(),
            "decays upwards"
        );
        assert!(LrSchedule::new(1e-5, 0, 0, 0.0).is_err());
        assert!(
            LrSchedule::new(1e-5, 10, 10, 0.0).is_err(),
            "warmup never ends"
        );
        assert!(LrSchedule::new(1e-5, MAX_LOSS_POINTS + 1, 1, 0.0).is_err());
        assert!(
            LrSchedule::new(1e-5, 10, 0, 0.0).is_ok(),
            "no warmup is a schedule"
        );
    }

    #[test]
    fn refuses_a_step_past_the_end_rather_than_clamping() {
        let s = LrSchedule::real_ft(1e-5, 20).unwrap();
        assert!(s.lr_at(19).is_ok());
        assert_eq!(
            s.lr_at(20),
            Err(ScheduleError::PastEnd {
                step: 20,
                total: 20
            })
        );
    }

    #[test]
    fn real_ft_warms_up_for_at_least_one_step() {
        for steps in [1u64, 2, 19] {
            let s = LrSchedule::real_ft(1e-5, steps);
            if steps == 1 {
                assert!(
                    s.is_err(),
                    "warmup 1 >= total 1 is refused, as LRSchedule refuses it"
                );
            } else {
                assert_eq!(s.unwrap().warmup_steps(), 1);
            }
        }
        assert_eq!(LrSchedule::real_ft(1e-5, 20).unwrap().warmup_steps(), 1);
        assert_eq!(LrSchedule::real_ft(1e-5, 1505).unwrap().warmup_steps(), 75);
        let s = LrSchedule::real_ft(1e-5, 100).unwrap();
        assert_eq!(s.min_lr(), 1e-5 / 10.0);
        assert_eq!(
            s.lr_at(4).unwrap(),
            1e-5,
            "the last warmup step is the peak exactly"
        );
    }

    #[test]
    fn real_ft_with_floor_is_real_ft_but_for_the_floor() {
        for steps in [2u64, 20, 200, 9683] {
            let default = LrSchedule::real_ft(1e-5, steps).unwrap();
            let same = LrSchedule::real_ft_with_floor(1e-5, steps, 1e-5 / 10.0).unwrap();
            assert_eq!(default, same, "real_ft is real_ft_with_floor at lr / 10");
            let zero = LrSchedule::real_ft_with_floor(1e-5, steps, 0.0).unwrap();
            assert_eq!(zero.warmup_steps(), default.warmup_steps());
            assert_eq!(zero.min_lr(), 0.0);
            let last = zero.lr_at(steps - 1).unwrap();
            assert!(
                last > 0.0,
                "the last step of a zero floor is still a positive rate"
            );
            assert!(last <= default.lr_at(steps - 1).unwrap());
        }
        assert!(LrSchedule::real_ft_with_floor(1e-5, 200, -1e-9).is_err());
        assert!(LrSchedule::real_ft_with_floor(1e-5, 200, f64::NAN).is_err());
        assert!(
            LrSchedule::real_ft_with_floor(1e-5, 200, 2e-5).is_err(),
            "above the peak"
        );
    }
}
