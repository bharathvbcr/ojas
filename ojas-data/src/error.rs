use std::fmt;

/// Recoverable data-loader or tokenizer failure.
#[derive(Debug)]
pub struct DataError {
    detail: String,
    capacity_exceeded: bool,
}

impl DataError {
    pub(crate) fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
            capacity_exceeded: false,
        }
    }

    pub(crate) fn capacity_exceeded(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
            capacity_exceeded: true,
        }
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }

    /// Returns `true` when this error was caused by exceeding a [`ojas_core::Budget`].
    pub fn is_capacity_exceeded(&self) -> bool {
        self.capacity_exceeded
    }
}

impl From<ojas_core::OjasError> for DataError {
    fn from(err: ojas_core::OjasError) -> Self {
        match err {
            ojas_core::OjasError::CapacityExceeded { .. } => {
                Self::capacity_exceeded(err.to_string())
            }
            other => Self::new(other.to_string()),
        }
    }
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for DataError {}
