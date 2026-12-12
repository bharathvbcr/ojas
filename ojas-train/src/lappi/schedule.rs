//! The learning-rate schedule: re-exports the unified [`LrSchedule`], [`Decay`],
//! [`ScheduleError`], and [`MAX_LOSS_POINTS`] from [`ojas_core::schedule`] and adds
//! Lappi's JSON serialization (`DecayJson`, `LrScheduleJson`).

use ojas_io::json::JsonValue as Value;

pub use ojas_core::schedule::{Decay, LrSchedule, MAX_LOSS_POINTS, ScheduleError};

use super::pyjson::{PyJsonError, float, obj};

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
        other => {
            return Err(bad(format!(
                "decay kind {other:?} is not constant, linear or step"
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
