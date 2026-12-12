//! Shared atomic checkpoint directory staging, target-directory guard, and
//! crash-recovery helpers used by `ojas-model` and `ojas-nn`.

use std::cell::RefCell;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::path::Path;

use crate::error::IoError;
use crate::replace::{recover_replaced_dir, replace_dir_with_if};

/// Weights file of a three-file checkpoint directory.
pub const MODEL_FILE: &str = "model.safetensors";
/// Optimizer-moment file of a three-file checkpoint directory.
pub const OPTIM_FILE: &str = "optim.safetensors";
/// Checkpoint v1 state file of a three-file checkpoint directory.
pub const STATE_FILE: &str = "state.ojck";
/// Safetensors metadata key holding the completed step count, in decimal.
pub const STEP_METADATA_KEY: &str = "ojas.step";
/// Safetensors metadata key holding the run id.
pub const RUN_METADATA_KEY: &str = "ojas.run";

/// Disk space allowed per checkpoint file on top of its length, for the
/// filesystem rounding it up to whole blocks and for its directory entry.
/// A mebibyte covers every block size in use.
pub const DISK_SLACK_PER_FILE: u64 = 1 << 20;

/// The file Finder drops into a directory it has opened.
/// [`check_checkpoint_target_dir`] lets it ride along, as a regular file only.
const FINDER_FILE: &str = ".DS_Store";

/// Error returned by [`save_checkpoint_dir`].
#[derive(Debug)]
pub enum CheckpointDirError<E> {
    /// The target directory exists and is neither empty nor an earlier
    /// checkpoint matching the expected layout. Nothing was touched.
    TargetRefused(String),
    /// The caller's staging callback returned an error; the old directory is
    /// intact and the staging directory was removed.
    Fill(E),
    /// Filesystem or atomic-replace failure outside the target guard and
    /// staging callback.
    Io(IoError),
}

impl<E: fmt::Display> fmt::Display for CheckpointDirError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TargetRefused(detail) => f.write_str(detail),
            Self::Fill(e) => e.fmt(f),
            Self::Io(e) => e.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for CheckpointDirError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::TargetRefused(_) => None,
            Self::Fill(e) => Some(e),
            Self::Io(e) => Some(e),
        }
    }
}

/// The directory [`replace_dir_with_if`] stages `dir` in: its parent, or `.`
/// for a bare name.
pub fn checkpoint_staging_parent(dir: &Path) -> &Path {
    match dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// May `dir`, an existing directory, be replaced by a checkpoint with layout
/// `files` and required `marker`?
///
/// Only an empty directory, or one that holds `marker` and nothing outside
/// `files`, each a regular file. Entries are judged without following links,
/// and by exact name. A regular `.DS_Store` file is allowed beside the
/// checkpoint files or in an otherwise empty directory.
pub fn check_checkpoint_target_dir(dir: &Path, files: &[&str], marker: &str) -> Result<(), String> {
    let what = dir.display();
    let listed = files.join(", ");
    let refuse = |why: String| {
        Err(format!(
            "{what}: {why}; SAVE replaces only an absent path, an empty directory or an \
             earlier checkpoint ({listed}) and left it as it was"
        ))
    };
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return refuse(format!("the directory cannot be listed ({e})")),
    };
    let mut held = 0usize;
    let mut has_state = false;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => return refuse(format!("the directory cannot be listed ({e})")),
        };
        let name = entry.file_name();
        if name == OsStr::new(FINDER_FILE) {
            match entry.file_type() {
                Ok(kind) if kind.is_file() => continue,
                _ => return refuse(format!("{FINDER_FILE} in it is not a regular file")),
            }
        }
        if !files.iter().any(|f| name == OsStr::new(f)) {
            return refuse(format!(
                "it is not a checkpoint directory: it holds {:?}",
                name.to_string_lossy()
            ));
        }
        match entry.file_type() {
            Ok(kind) if kind.is_file() => {}
            Ok(_) => {
                return refuse(format!(
                    "{:?} in it is not a regular file",
                    name.to_string_lossy()
                ))
            }
            Err(e) => return refuse(format!("{:?} cannot be inspected ({e})", name)),
        }
        has_state |= name == OsStr::new(marker);
        held += 1;
    }
    if held > 0 && !has_state {
        return refuse(format!(
            "it is not a checkpoint directory: it has no {marker}"
        ));
    }
    Ok(())
}

/// [`check_checkpoint_target_dir`] for the standard three-file checkpoint
/// layout (`model.safetensors`, `optim.safetensors`, `state.ojck`).
pub fn check_three_file_checkpoint_target(dir: &Path) -> Result<(), String> {
    check_checkpoint_target_dir(dir, &[MODEL_FILE, OPTIM_FILE, STATE_FILE], STATE_FILE)
}

/// Atomically stage and swap a checkpoint directory at `dir`.
///
/// Under the parent directory lock, verifies any existing `dir` with
/// [`check_checkpoint_target_dir`], invokes `fill` with a fresh staging
/// directory, syncs everything, and swaps the stage into `dir`.
pub fn save_checkpoint_dir<E, F>(
    dir: &Path,
    files: &[&str],
    marker: &str,
    fill: F,
) -> Result<(), CheckpointDirError<E>>
where
    E: fmt::Display,
    F: FnOnce(&Path) -> Result<(), E>,
{
    let failed: RefCell<Option<CheckpointDirError<E>>> = RefCell::new(None);
    let keep = |e: CheckpointDirError<E>| {
        let detail = e.to_string();
        *failed.borrow_mut() = Some(e);
        IoError::new(detail)
    };
    let swapped = replace_dir_with_if(
        dir,
        |existing| {
            check_checkpoint_target_dir(existing, files, marker)
                .map_err(|d| keep(CheckpointDirError::TargetRefused(d)))
        },
        |stage| fill(stage).map_err(|e| keep(CheckpointDirError::Fill(e))),
    );
    match (swapped, failed.into_inner()) {
        (Ok(()), _) => Ok(()),
        (Err(_), Some(err)) => Err(err),
        (Err(e), None) => Err(CheckpointDirError::Io(e)),
    }
}

/// Recover a checkpoint directory if a previous atomic swap crashed between
/// moving the old directory to backup and renaming the new stage into place.
pub fn recover_checkpoint_dir(dir: &Path) -> Result<bool, IoError> {
    recover_replaced_dir(dir)
}
