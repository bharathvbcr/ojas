//! Strict versioned JSON encoding and decoding for calibration artifacts via
//! [`ojas_io::parse_json`] and [`ojas_io::JsonObj`].
//!
//! Every serialized artifact includes an explicit `schema_version` (`1`) and
//! `kind` discriminator. Decoders call [`JsonValue::deny_unknown_keys`] and
//! reject unknown versions, missing fields, wrong types, non-finite numbers,
//! and violated parameter invariants.

use crate::isotonic::IsotonicCalibrator;
use crate::platt::PlattScaler;
use crate::temperature::TemperatureScaler;
use crate::threshold::DualThresholdPolicy;
use ojas_core::{Budget, OjasError};
use ojas_io::{parse_json, IoError, JsonObj, JsonValue};

/// Current JSON schema version for all `ojas-calibrate` artifacts.
pub const SCHEMA_VERSION: u64 = 1;

const KIND_TEMPERATURE: &str = "temperature";
const KIND_PLATT: &str = "platt";
const KIND_ISOTONIC: &str = "isotonic";
const KIND_DUAL_THRESHOLD: &str = "dual_threshold_policy";

/// Unified sum type for any fitted post-hoc calibrator artifact.
#[derive(Clone, Debug, PartialEq)]
pub enum Calibrator {
    /// Temperature scaling (`logits / T`).
    Temperature(TemperatureScaler),
    /// Platt logistic scaling (`sigmoid(a * z + b)`).
    Platt(PlattScaler),
    /// Non-parametric isotonic PAVA calibrator.
    Isotonic(IsotonicCalibrator),
}

impl Calibrator {
    /// Calibrate a single binary score/logit into a probability in `[0.0, 1.0]`.
    pub fn calibrate_binary_value(&self, value: f64) -> Result<f64, OjasError> {
        match self {
            Calibrator::Temperature(s) => s.calibrate_binary_logit(value),
            Calibrator::Platt(s) => s.calibrate_logit(value),
            Calibrator::Isotonic(s) => s.calibrate_score(value),
        }
    }

    /// Calibrate a batch of binary `f64` logits/scores into probabilities.
    pub fn calibrate_binary(&self, values: &[f64], budget: &Budget) -> Result<Vec<f64>, OjasError> {
        match self {
            Calibrator::Temperature(s) => s.calibrate_binary(values, budget),
            Calibrator::Platt(s) => s.calibrate(values, budget),
            Calibrator::Isotonic(s) => s.calibrate(values, budget),
        }
    }

    /// Calibrate a batch of binary `f32` logits/scores into `f32` probabilities.
    pub fn calibrate_binary_f32(
        &self,
        values: &[f32],
        budget: &Budget,
    ) -> Result<Vec<f32>, OjasError> {
        match self {
            Calibrator::Temperature(s) => s.calibrate_binary_f32(values, budget),
            Calibrator::Platt(s) => s.calibrate_f32(values, budget),
            Calibrator::Isotonic(s) => s.calibrate_f32(values, budget),
        }
    }

    /// Encode this calibrator as a [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        match self {
            Calibrator::Temperature(s) => s.to_json_value(),
            Calibrator::Platt(s) => s.to_json_value(),
            Calibrator::Isotonic(s) => s.to_json_value(),
        }
    }

    /// Encode this calibrator as compact strict JSON.
    pub fn to_json(&self) -> String {
        self.to_json_value().render()
    }

    /// Decode any supported calibrator from a [`JsonValue`].
    pub fn from_json_value(value: &JsonValue) -> Result<Self, OjasError> {
        const OP: &str = "Calibrator::from_json_value";
        check_version(OP, value)?;
        let kind = value.get_str("kind").map_err(|e| io_to_ojas(OP, e))?;
        match kind {
            KIND_TEMPERATURE => Ok(Calibrator::Temperature(TemperatureScaler::from_json_value(
                value,
            )?)),
            KIND_PLATT => Ok(Calibrator::Platt(PlattScaler::from_json_value(value)?)),
            KIND_ISOTONIC => Ok(Calibrator::Isotonic(IsotonicCalibrator::from_json_value(
                value,
            )?)),
            other => Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("unknown calibrator kind {other:?}"),
            }),
        }
    }

    /// Decode any supported calibrator from strict JSON text.
    pub fn from_json(text: &str) -> Result<Self, OjasError> {
        const OP: &str = "Calibrator::from_json";
        let value = parse_json(text).map_err(|e| io_to_ojas(OP, e))?;
        Self::from_json_value(&value)
    }
}

impl TemperatureScaler {
    /// Encode this temperature scaler as a [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        JsonObj::new()
            .with("schema_version", SCHEMA_VERSION)
            .with("kind", KIND_TEMPERATURE)
            .with("temperature", self.temperature())
            .into()
    }

    /// Encode this temperature scaler as compact strict JSON.
    pub fn to_json(&self) -> String {
        self.to_json_value().render()
    }

    /// Decode a [`TemperatureScaler`] from a [`JsonValue`].
    pub fn from_json_value(value: &JsonValue) -> Result<Self, OjasError> {
        const OP: &str = "TemperatureScaler::from_json_value";
        value
            .deny_unknown_keys(&["schema_version", "kind", "temperature"])
            .map_err(|e| io_to_ojas(OP, e))?;
        check_version(OP, value)?;
        check_kind(OP, value, KIND_TEMPERATURE)?;
        let temperature = value
            .get_f64("temperature")
            .map_err(|e| io_to_ojas(OP, e))?;
        Self::new(temperature)
    }

    /// Decode a [`TemperatureScaler`] from strict JSON text.
    pub fn from_json(text: &str) -> Result<Self, OjasError> {
        const OP: &str = "TemperatureScaler::from_json";
        let value = parse_json(text).map_err(|e| io_to_ojas(OP, e))?;
        Self::from_json_value(&value)
    }
}

impl PlattScaler {
    /// Encode this Platt scaler as a [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        JsonObj::new()
            .with("schema_version", SCHEMA_VERSION)
            .with("kind", KIND_PLATT)
            .with("slope", self.slope())
            .with("intercept", self.intercept())
            .into()
    }

    /// Encode this Platt scaler as compact strict JSON.
    pub fn to_json(&self) -> String {
        self.to_json_value().render()
    }

    /// Decode a [`PlattScaler`] from a [`JsonValue`].
    pub fn from_json_value(value: &JsonValue) -> Result<Self, OjasError> {
        const OP: &str = "PlattScaler::from_json_value";
        value
            .deny_unknown_keys(&["schema_version", "kind", "slope", "intercept"])
            .map_err(|e| io_to_ojas(OP, e))?;
        check_version(OP, value)?;
        check_kind(OP, value, KIND_PLATT)?;
        let slope = value.get_f64("slope").map_err(|e| io_to_ojas(OP, e))?;
        let intercept = value.get_f64("intercept").map_err(|e| io_to_ojas(OP, e))?;
        Self::new(slope, intercept)
    }

    /// Decode a [`PlattScaler`] from strict JSON text.
    pub fn from_json(text: &str) -> Result<Self, OjasError> {
        const OP: &str = "PlattScaler::from_json";
        let value = parse_json(text).map_err(|e| io_to_ojas(OP, e))?;
        Self::from_json_value(&value)
    }
}

impl IsotonicCalibrator {
    /// Encode this isotonic calibrator as a [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        let xs: Vec<JsonValue> = self
            .x_knots()
            .iter()
            .copied()
            .map(JsonValue::from)
            .collect();
        let ys: Vec<JsonValue> = self
            .y_knots()
            .iter()
            .copied()
            .map(JsonValue::from)
            .collect();
        JsonObj::new()
            .with("schema_version", SCHEMA_VERSION)
            .with("kind", KIND_ISOTONIC)
            .with("x_knots", JsonValue::Array(xs))
            .with("y_knots", JsonValue::Array(ys))
            .into()
    }

    /// Encode this isotonic calibrator as compact strict JSON.
    pub fn to_json(&self) -> String {
        self.to_json_value().render()
    }

    /// Decode an [`IsotonicCalibrator`] from a [`JsonValue`].
    pub fn from_json_value(value: &JsonValue) -> Result<Self, OjasError> {
        const OP: &str = "IsotonicCalibrator::from_json_value";
        value
            .deny_unknown_keys(&["schema_version", "kind", "x_knots", "y_knots"])
            .map_err(|e| io_to_ojas(OP, e))?;
        check_version(OP, value)?;
        check_kind(OP, value, KIND_ISOTONIC)?;
        let x_arr = value.get_array("x_knots").map_err(|e| io_to_ojas(OP, e))?;
        let y_arr = value.get_array("y_knots").map_err(|e| io_to_ojas(OP, e))?;
        let mut x_knots = Vec::with_capacity(x_arr.len());
        for elem in x_arr {
            x_knots.push(elem.as_f64().map_err(|e| io_to_ojas(OP, e))?);
        }
        let mut y_knots = Vec::with_capacity(y_arr.len());
        for elem in y_arr {
            y_knots.push(elem.as_f64().map_err(|e| io_to_ojas(OP, e))?);
        }
        Self::new(x_knots, y_knots)
    }

    /// Decode an [`IsotonicCalibrator`] from strict JSON text.
    pub fn from_json(text: &str) -> Result<Self, OjasError> {
        const OP: &str = "IsotonicCalibrator::from_json";
        let value = parse_json(text).map_err(|e| io_to_ojas(OP, e))?;
        Self::from_json_value(&value)
    }
}

impl DualThresholdPolicy {
    /// Encode this dual-threshold policy as a [`JsonValue`].
    pub fn to_json_value(&self) -> JsonValue {
        JsonObj::new()
            .with("schema_version", SCHEMA_VERSION)
            .with("kind", KIND_DUAL_THRESHOLD)
            .with("t_low", self.t_low())
            .with("t_high", self.t_high())
            .into()
    }

    /// Encode this dual-threshold policy as compact strict JSON.
    pub fn to_json(&self) -> String {
        self.to_json_value().render()
    }

    /// Decode a [`DualThresholdPolicy`] from a [`JsonValue`].
    pub fn from_json_value(value: &JsonValue) -> Result<Self, OjasError> {
        const OP: &str = "DualThresholdPolicy::from_json_value";
        value
            .deny_unknown_keys(&["schema_version", "kind", "t_low", "t_high"])
            .map_err(|e| io_to_ojas(OP, e))?;
        check_version(OP, value)?;
        check_kind(OP, value, KIND_DUAL_THRESHOLD)?;
        let t_low = value.get_f64("t_low").map_err(|e| io_to_ojas(OP, e))?;
        let t_high = value.get_f64("t_high").map_err(|e| io_to_ojas(OP, e))?;
        Self::new(t_low, t_high)
    }

    /// Decode a [`DualThresholdPolicy`] from strict JSON text.
    pub fn from_json(text: &str) -> Result<Self, OjasError> {
        const OP: &str = "DualThresholdPolicy::from_json";
        let value = parse_json(text).map_err(|e| io_to_ojas(OP, e))?;
        Self::from_json_value(&value)
    }
}

fn check_version(op: &'static str, value: &JsonValue) -> Result<(), OjasError> {
    let version = value
        .get_u64("schema_version")
        .map_err(|e| io_to_ojas(op, e))?;
    if version != SCHEMA_VERSION {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("unsupported schema_version {version} (expected {SCHEMA_VERSION})"),
        });
    }
    Ok(())
}

fn check_kind(op: &'static str, value: &JsonValue, expected: &str) -> Result<(), OjasError> {
    let kind = value.get_str("kind").map_err(|e| io_to_ojas(op, e))?;
    if kind != expected {
        return Err(OjasError::OutOfRange {
            op,
            detail: format!("unexpected kind {kind:?} (expected {expected:?})"),
        });
    }
    Ok(())
}

fn io_to_ojas(op: &'static str, err: IoError) -> OjasError {
    OjasError::OutOfRange {
        op,
        detail: err.to_string(),
    }
}
