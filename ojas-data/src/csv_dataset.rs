//! Streaming CSV tabular dataset reader implementing [`IterableDataset`].
//!
//! Rows are streamed line-by-line via `BufReader<File>` so files larger than
//! available memory can be trained on without loading the entire CSV into RAM.

use crate::dataset::{IterableDataset, SamplePair, TargetSample};
use crate::error::DataError;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// How columns of each CSV row map to features (`x`) and targets (`y`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CsvTarget {
    /// All columns are `f32` features; no target tensor is emitted.
    FeaturesOnly,
    /// Last column is a `u32` class label; preceding columns are `f32` features.
    LastColumnClassification,
    /// Last column is an `f32` regression target; preceding columns are `f32` features.
    LastColumnRegression,
    /// Specific 0-based column is a `u32` class label; all other columns are `f32` features.
    ClassificationColumn(usize),
    /// Specific 0-based columns are `f32` regression targets; all other columns are `f32` features.
    RegressionColumns(Vec<usize>),
}

/// Configuration for [`CsvDataset`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsvConfig {
    /// Field delimiter byte (default `b','`).
    pub delimiter: u8,
    /// Whether the first non-empty line is a header to skip (default `true`).
    pub has_header: bool,
    /// How to split columns into features and targets.
    pub target: CsvTarget,
    /// Skip blank/whitespace-only lines (default `true`).
    pub skip_empty_lines: bool,
}

impl Default for CsvConfig {
    fn default() -> Self {
        Self {
            delimiter: b',',
            has_header: true,
            target: CsvTarget::LastColumnRegression,
            skip_empty_lines: true,
        }
    }
}

impl CsvConfig {
    pub fn classification() -> Self {
        Self {
            target: CsvTarget::LastColumnClassification,
            ..Self::default()
        }
    }

    pub fn regression() -> Self {
        Self {
            target: CsvTarget::LastColumnRegression,
            ..Self::default()
        }
    }

    pub fn with_header(mut self, has_header: bool) -> Self {
        self.has_header = has_header;
        self
    }

    pub fn with_delimiter(mut self, delimiter: u8) -> Self {
        self.delimiter = delimiter;
        self
    }

    pub fn with_target(mut self, target: CsvTarget) -> Self {
        self.target = target;
        self
    }
}

/// Streaming CSV tabular dataset implementing [`IterableDataset`].
#[derive(Clone, Debug)]
pub struct CsvDataset {
    path: PathBuf,
    config: CsvConfig,
}

impl CsvDataset {
    /// Validate that `path` exists as a readable regular file and construct a
    /// streaming `CsvDataset` without loading rows into memory.
    pub fn open(path: impl AsRef<Path>, config: CsvConfig) -> Result<Self, DataError> {
        let path = path.as_ref().to_path_buf();
        let meta = std::fs::metadata(&path)
            .map_err(|e| DataError::new(format!("csv {}: {e}", path.display())))?;
        if !meta.is_file() {
            return Err(DataError::new(format!(
                "csv {}: not a regular file",
                path.display()
            )));
        }
        if config.delimiter == b'\n' || config.delimiter == b'\r' {
            return Err(DataError::new(
                "csv: delimiter cannot be a newline character",
            ));
        }
        Ok(Self { path, config })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn config(&self) -> &CsvConfig {
        &self.config
    }
}

struct CsvRowIter {
    path: PathBuf,
    reader: BufReader<File>,
    config: CsvConfig,
    line_buf: String,
    line_no: u64,
    expected_cols: Option<usize>,
}

impl CsvRowIter {
    fn open(path: PathBuf, config: CsvConfig, start_index: u64) -> Result<Self, DataError> {
        let file = File::open(&path)
            .map_err(|e| DataError::new(format!("csv {}: {e}", path.display())))?;
        let mut iter = Self {
            path,
            reader: BufReader::new(file),
            config,
            line_buf: String::new(),
            line_no: 0,
            expected_cols: None,
        };
        if iter.config.has_header {
            // Consume one header line (skipping leading empty lines if configured).
            loop {
                iter.line_buf.clear();
                let n = iter.reader.read_line(&mut iter.line_buf).map_err(|e| {
                    DataError::new(format!("csv {}: read header: {e}", iter.path.display()))
                })?;
                if n == 0 {
                    break;
                }
                iter.line_no += 1;
                if iter.config.skip_empty_lines && iter.line_buf.trim().is_empty() {
                    continue;
                }
                break;
            }
        }
        // Skip `start_index` data rows for DataCursor resume.
        let mut skipped = 0u64;
        while skipped < start_index {
            iter.line_buf.clear();
            let n = iter.reader.read_line(&mut iter.line_buf).map_err(|e| {
                DataError::new(format!(
                    "csv {}: skip row {skipped}: {e}",
                    iter.path.display()
                ))
            })?;
            if n == 0 {
                break;
            }
            iter.line_no += 1;
            if iter.config.skip_empty_lines && iter.line_buf.trim().is_empty() {
                continue;
            }
            skipped += 1;
        }
        Ok(iter)
    }

    fn parse_line(&mut self, raw_line: &str) -> Result<SamplePair, DataError> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let delim = char::from(self.config.delimiter);
        let fields: Vec<&str> = line.split(delim).map(str::trim).collect();
        let ncols = fields.len();
        if ncols == 0 {
            return Err(DataError::new(format!(
                "csv {}:{}: empty row",
                self.path.display(),
                self.line_no
            )));
        }
        if let Some(expected) = self.expected_cols {
            if ncols != expected {
                return Err(DataError::new(format!(
                    "csv {}:{}: expected {expected} columns, got {ncols}",
                    self.path.display(),
                    self.line_no
                )));
            }
        } else {
            self.expected_cols = Some(ncols);
        }

        let parse_f32 = |col: usize, s: &str| -> Result<f32, DataError> {
            let v: f32 = s.parse().map_err(|e| {
                DataError::new(format!(
                    "csv {}:{}: column {col} ({s:?}) is not f32: {e}",
                    self.path.display(),
                    self.line_no
                ))
            })?;
            if !v.is_finite() {
                return Err(DataError::new(format!(
                    "csv {}:{}: column {col} ({s:?}) is non-finite",
                    self.path.display(),
                    self.line_no
                )));
            }
            Ok(v)
        };

        let parse_u32 = |col: usize, s: &str| -> Result<u32, DataError> {
            s.parse::<u32>().map_err(|e| {
                DataError::new(format!(
                    "csv {}:{}: column {col} ({s:?}) is not u32: {e}",
                    self.path.display(),
                    self.line_no
                ))
            })
        };

        match &self.config.target {
            CsvTarget::FeaturesOnly => {
                let mut x = Vec::with_capacity(ncols);
                for (i, &f) in fields.iter().enumerate() {
                    x.push(parse_f32(i, f)?);
                }
                Ok(SamplePair::features_only(x, vec![ncols]))
            }
            CsvTarget::LastColumnClassification => {
                if ncols < 2 {
                    return Err(DataError::new(format!(
                        "csv {}:{}: need at least 2 columns for features + label, got {ncols}",
                        self.path.display(),
                        self.line_no
                    )));
                }
                let mut x = Vec::with_capacity(ncols - 1);
                for (i, &f) in fields[..ncols - 1].iter().enumerate() {
                    x.push(parse_f32(i, f)?);
                }
                let label = parse_u32(ncols - 1, fields[ncols - 1])?;
                Ok(SamplePair::classification(x, vec![ncols - 1], label))
            }
            CsvTarget::LastColumnRegression => {
                if ncols < 2 {
                    return Err(DataError::new(format!(
                        "csv {}:{}: need at least 2 columns for features + target, got {ncols}",
                        self.path.display(),
                        self.line_no
                    )));
                }
                let mut x = Vec::with_capacity(ncols - 1);
                for (i, &f) in fields[..ncols - 1].iter().enumerate() {
                    x.push(parse_f32(i, f)?);
                }
                let y_val = parse_f32(ncols - 1, fields[ncols - 1])?;
                Ok(SamplePair::regression(
                    x,
                    vec![ncols - 1],
                    vec![y_val],
                    vec![1],
                ))
            }
            CsvTarget::ClassificationColumn(target_col) => {
                let tc = *target_col;
                if tc >= ncols || ncols < 2 {
                    return Err(DataError::new(format!(
                        "csv {}:{}: classification target column {tc} out of range for {ncols} columns",
                        self.path.display(),
                        self.line_no
                    )));
                }
                let mut x = Vec::with_capacity(ncols - 1);
                for (i, &f) in fields.iter().enumerate() {
                    if i != tc {
                        x.push(parse_f32(i, f)?);
                    }
                }
                let label = parse_u32(tc, fields[tc])?;
                Ok(SamplePair::classification(x, vec![ncols - 1], label))
            }
            CsvTarget::RegressionColumns(target_cols) => {
                if target_cols.is_empty() {
                    return Err(DataError::new("csv: RegressionColumns cannot be empty"));
                }
                for &tc in target_cols {
                    if tc >= ncols {
                        return Err(DataError::new(format!(
                            "csv {}:{}: regression target column {tc} out of range for {ncols} columns",
                            self.path.display(),
                            self.line_no
                        )));
                    }
                }
                let mut x = Vec::new();
                let mut y = Vec::with_capacity(target_cols.len());
                for (i, &f) in fields.iter().enumerate() {
                    if !target_cols.contains(&i) {
                        x.push(parse_f32(i, f)?);
                    }
                }
                if x.is_empty() {
                    return Err(DataError::new(format!(
                        "csv {}:{}: no feature columns left after removing targets",
                        self.path.display(),
                        self.line_no
                    )));
                }
                for &tc in target_cols {
                    y.push(parse_f32(tc, fields[tc])?);
                }
                let x_len = x.len();
                let y_len = y.len();
                Ok(SamplePair {
                    x,
                    x_shape: vec![x_len],
                    y: TargetSample::F32 {
                        values: y,
                        shape: vec![y_len],
                    },
                })
            }
        }
    }
}

impl Iterator for CsvRowIter {
    type Item = Result<SamplePair, DataError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            self.line_buf.clear();
            match self.reader.read_line(&mut self.line_buf) {
                Ok(0) => return None,
                Ok(_) => {
                    self.line_no += 1;
                    if self.config.skip_empty_lines && self.line_buf.trim().is_empty() {
                        continue;
                    }
                    let line = std::mem::take(&mut self.line_buf);
                    let res = self.parse_line(&line);
                    self.line_buf = line;
                    return Some(res);
                }
                Err(e) => {
                    return Some(Err(DataError::new(format!(
                        "csv {}:{}: I/O error: {e}",
                        self.path.display(),
                        self.line_no + 1
                    ))));
                }
            }
        }
    }
}

impl IterableDataset for CsvDataset {
    type Item = SamplePair;

    fn iter_epoch(
        &self,
        _epoch: u64,
        start_index: u64,
        _seed: u64,
    ) -> Result<Box<dyn Iterator<Item = Result<Self::Item, DataError>> + Send>, DataError> {
        let iter = CsvRowIter::open(self.path.clone(), self.config.clone(), start_index)?;
        Ok(Box::new(iter))
    }
}
