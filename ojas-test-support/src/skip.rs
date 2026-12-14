//! The one skip mechanism for device tests.
//!
//! Stable libtest cannot mark a test ignored at run time, so a test with no
//! device prints one line carrying [`TOKEN`] and returns. CI counts those lines
//! against `scripts/skip_counts.txt`: a test that cannot run still shows `ok`
//! to libtest, but it cannot hide.
//!
//! The line is written with [`std::io::Write`] on the real stderr handle, not
//! with `eprintln!`. The macros go through libtest's output capture, which
//! discards a passing test's output, so a captured line would never reach the
//! log the gate counts.
//!
//! Only `OJAS_ALLOW_NO_GPU=1` allows a skip. `0`, an empty value and any other
//! text do not.
//!
//! `OJAS_FORCE_NO_GPU` (`metal`, `wgpu` or `all`) is a test-only seam: it makes
//! [`open_or_skip`] treat that backend's open as failed, so a machine with a GPU
//! reproduces a runner without one.

use std::fmt::{Debug, Display};
use std::io::Write;

/// The unique marker CI counts. Nothing else in the tree may print it.
pub const TOKEN: &str = "OJAS-SKIP:";

/// The only environment variable that lets a missing device skip.
pub const ALLOW_NO_GPU: &str = "OJAS_ALLOW_NO_GPU";

/// Test-only: names the backend (`metal`, `wgpu`) or `all` whose open is forced to fail.
pub const FORCE_NO_GPU: &str = "OJAS_FORCE_NO_GPU";

/// Which GPU backend a skip line belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gpu {
    /// `Metal` variant (metal).
    Metal,
    /// `Wgpu` variant (wgpu).
    Wgpu,
}

impl Gpu {
    fn name(self) -> &'static str {
        match self {
            Gpu::Metal => "metal",
            Gpu::Wgpu => "wgpu",
        }
    }
}

/// True only for `Some("1")`.
pub fn allow_from(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Whether `OJAS_ALLOW_NO_GPU=1` is set in the environment.
pub fn allow_no_gpu() -> bool {
    allow_from(std::env::var(ALLOW_NO_GPU).ok().as_deref())
}

/// Whether a `OJAS_FORCE_NO_GPU` value forces `gpu`: `all`, or the backend's own name.
/// Unset means not forced. Any other value panics, so a typo cannot silently force nothing.
pub fn forced_from(value: Option<&str>, gpu: Gpu) -> bool {
    match value {
        None => false,
        Some("all") => true,
        Some("metal") => gpu == Gpu::Metal,
        Some("wgpu") => gpu == Gpu::Wgpu,
        Some(other) => panic!("{FORCE_NO_GPU}={other:?} is not metal, wgpu or all"),
    }
}

/// Whether `OJAS_FORCE_NO_GPU` in the environment forces `gpu`.
pub fn forced(gpu: Gpu) -> bool {
    forced_from(std::env::var(FORCE_NO_GPU).ok().as_deref(), gpu)
}

/// `"OJAS-SKIP: [metal] <what>: <reason>"`, without the `[..]` when `gpu` is `None`.
pub fn line(gpu: Option<Gpu>, what: &str, reason: &str) -> String {
    match gpu {
        Some(g) => format!("{TOKEN} [{}] {what}: {reason}", g.name()),
        None => format!("{TOKEN} {what}: {reason}"),
    }
}

/// Writes `line` and a newline to the real stderr, bypassing libtest's capture.
///
/// Panics if the write fails: a skip must be loud, or the test must fail.
pub fn emit(line: &str) {
    let mut err = std::io::stderr().lock();
    err.write_all(format!("{line}\n").as_bytes())
        .and_then(|()| err.flush())
        .unwrap_or_else(|e| panic!("could not write the {TOKEN} line to stderr: {e}"));
}

/// Emits one counted skip line. The only emitter for skips that are not a failed open
/// (running as root, an opt-out, no TensorOps).
pub fn skip(gpu: Option<Gpu>, what: &str, reason: impl Display) {
    emit(&line(gpu, what, &reason.to_string()));
}

/// The pure core of [`open_or_skip`].
///
/// - `Ok` and not `forced`: `Some`.
/// - `forced`: the opened device is dropped and the open counts as failed.
/// - Failed with `allow`: `sink` gets one line and the result is `None`.
/// - Failed without `allow`: panics, naming `OJAS_ALLOW_NO_GPU=1`.
pub fn open_or_skip_with<T, E: Debug>(
    gpu: Gpu,
    what: &str,
    opened: Result<T, E>,
    allow: bool,
    forced: bool,
    sink: &mut dyn FnMut(String),
) -> Option<T> {
    let reason = match opened {
        Ok(device) if !forced => return Some(device),
        Ok(_) => format!("forced off by {FORCE_NO_GPU}"),
        Err(err) => format!("{err:?}"),
    };
    if allow {
        sink(line(Some(gpu), what, &reason));
        None
    } else {
        panic!(
            "{what} did not open ({reason}); set {ALLOW_NO_GPU}=1 to skip on a machine without this device"
        );
    }
}

/// Opens a device or skips: `Some` on success, a counted skip line and `None` when the
/// open failed and `OJAS_ALLOW_NO_GPU=1`, a panic otherwise.
pub fn open_or_skip<T, E: Debug>(gpu: Gpu, what: &str, opened: Result<T, E>) -> Option<T> {
    open_or_skip_with(gpu, what, opened, allow_no_gpu(), forced(gpu), &mut |l| {
        emit(&l)
    })
}
