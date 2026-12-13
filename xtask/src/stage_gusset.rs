use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Pinned gussetseal CLI that supports `-strip-lto` (added after gusset v0.0.3).
/// Invoked from the repository root (outside `go/go.mod`) so `go/go.mod` stays
/// pinned to `github.com/bharathvbcr/gusset v0.0.3`.
const GUSSETSEAL_TOOL: &str =
    "github.com/bharathvbcr/gusset/tools/gussetseal@v0.0.4-0.20261205023559-4bf426aeaa18";

const ARCHIVE_NAME: &str = "libgusset.a";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Debug,
    Release,
}

impl Profile {
    pub fn as_str(self) -> &'static str {
        match self {
            Profile::Debug => "debug",
            Profile::Release => "release",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageConfig {
    pub profile: Profile,
    pub repo_root: Option<PathBuf>,
}

pub fn run(args: &[String]) -> Result<(), String> {
    let Some(cfg) = parse_args(args)? else {
        println!(
            "Usage: cargo run -p xtask -- stage-gusset [--release | --profile <debug|release>] [--repo-root <path>]"
        );
        return Ok(());
    };

    let root = match cfg.repo_root {
        Some(r) => r,
        None => env::current_dir().map_err(|e| format!("failed to get cwd: {e}"))?,
    };
    if !root.join("Cargo.toml").is_file() {
        return Err(format!(
            "{} does not contain Cargo.toml; run from the ojas repository root or pass --repo-root",
            root.display()
        ));
    }

    build_engine(&root, cfg.profile)?;

    let cargo_target_dir = match env::var_os("CARGO_TARGET_DIR") {
        Some(dir) if !dir.is_empty() => {
            let p = PathBuf::from(dir);
            if p.is_absolute() {
                p
            } else {
                root.join(p)
            }
        }
        _ => root.join("target"),
    };
    let raw_archive = cargo_target_dir
        .join(cfg.profile.as_str())
        .join(ARCHIVE_NAME);
    let stage_dir = root
        .join("target")
        .join("gusset-stage")
        .join(cfg.profile.as_str());
    let staged_archive = stage_dir.join(ARCHIVE_NAME);

    stage_archive_with_runner(&raw_archive, &stage_dir, |src, dst| {
        run_gussetseal_strip(&root, src, dst)
    })?;

    println!(
        "xtask stage-gusset: staged {} from {}",
        staged_archive.display(),
        raw_archive.display()
    );
    Ok(())
}

pub fn parse_args(args: &[String]) -> Result<Option<StageConfig>, String> {
    let mut profile = Profile::Debug;
    let mut repo_root: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--release" => {
                profile = Profile::Release;
                i += 1;
            }
            "--profile" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--profile requires `debug` or `release`".to_string())?;
                profile = match val.as_str() {
                    "debug" => Profile::Debug,
                    "release" => Profile::Release,
                    other => {
                        return Err(format!(
                            "unknown profile `{other}` (expected `debug` or `release`)"
                        ));
                    }
                };
                i += 1;
            }
            "--repo-root" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--repo-root requires a directory path".to_string())?;
                repo_root = Some(PathBuf::from(val));
                i += 1;
            }
            "-h" | "--help" => {
                return Ok(None);
            }
            other => {
                return Err(format!(
                    "unknown argument `{other}` for stage-gusset (use `--help` for usage)"
                ));
            }
        }
    }

    Ok(Some(StageConfig { profile, repo_root }))
}

fn build_engine(root: &Path, profile: Profile) -> Result<(), String> {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut cmd = Command::new(&cargo);
    cmd.current_dir(root)
        .arg("build")
        .arg("-p")
        .arg("ojas-gusset-engine");
    if profile == Profile::Release {
        cmd.arg("--release");
    }
    let status = cmd
        .status()
        .map_err(|e| format!("failed to run `cargo build -p ojas-gusset-engine`: {e}"))?;
    if !status.success() {
        return Err(format!(
            "`cargo build -p ojas-gusset-engine{}` failed with {status}",
            if profile == Profile::Release {
                " --release"
            } else {
                ""
            }
        ));
    }
    Ok(())
}

fn run_gussetseal_strip(root: &Path, src: &Path, dst: &Path) -> Result<(), String> {
    let go = env::var_os("GO").unwrap_or_else(|| "go".into());
    let status = Command::new(&go)
        .current_dir(root)
        .arg("run")
        .arg(GUSSETSEAL_TOOL)
        .arg("-strip-lto")
        .arg("-o")
        .arg(dst)
        .arg(src)
        .status()
        .map_err(|e| format!("failed to invoke `go run {GUSSETSEAL_TOOL} -strip-lto`: {e}"))?;
    if !status.success() {
        return Err(format!(
            "`gussetseal -strip-lto` failed with {status}; bitcode stripping requires `llvm-objcopy`, the rustup `llvm-tools` component (`rustup component add llvm-tools`), or GNU `objcopy` on Linux (any prior staged archive has been removed)"
        ));
    }
    Ok(())
}

/// Cleans `stage_dir`, runs `stripper(raw_archive, stage_dir/libgusset.a)`, and
/// guarantees that:
/// 1. Any prior staged archive is removed before stripping so a failure never
///    leaves stale link inputs.
/// 2. On success, `stage_dir` contains only the non-empty `libgusset.a`.
pub fn stage_archive_with_runner<F>(
    raw_archive: &Path,
    stage_dir: &Path,
    stripper: F,
) -> Result<PathBuf, String>
where
    F: FnOnce(&Path, &Path) -> Result<(), String>,
{
    clean_stage_dir(stage_dir)?;

    let meta = fs::metadata(raw_archive).map_err(|e| {
        format!(
            "built archive {} could not be read: {e}",
            raw_archive.display()
        )
    })?;
    if meta.len() == 0 {
        return Err(format!("built archive {} is empty", raw_archive.display()));
    }

    let staged_archive = stage_dir.join(ARCHIVE_NAME);
    if let Err(err) = stripper(raw_archive, &staged_archive) {
        let _ = clean_stage_dir(stage_dir);
        return Err(err);
    }

    verify_clean_stage_dir(stage_dir, &staged_archive)?;
    Ok(staged_archive)
}

fn clean_stage_dir(stage_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(stage_dir)
        .map_err(|e| format!("failed to create {}: {e}", stage_dir.display()))?;
    let entries = fs::read_dir(stage_dir)
        .map_err(|e| format!("failed to read {}: {e}", stage_dir.display()))?;
    for entry in entries {
        let entry =
            entry.map_err(|e| format!("failed to read entry in {}: {e}", stage_dir.display()))?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .map_err(|e| format!("failed to inspect {}: {e}", path.display()))?;
        if file_type.is_dir() {
            fs::remove_dir_all(&path)
                .map_err(|e| format!("failed to remove {}: {e}", path.display()))?;
        } else {
            fs::remove_file(&path)
                .map_err(|e| format!("failed to remove {}: {e}", path.display()))?;
        }
    }
    Ok(())
}

fn verify_clean_stage_dir(stage_dir: &Path, staged_archive: &Path) -> Result<(), String> {
    let meta = fs::metadata(staged_archive).map_err(|e| {
        format!(
            "staged archive {} is missing after stripping: {e}",
            staged_archive.display()
        )
    })?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(format!(
            "staged archive {} is empty or not a regular file",
            staged_archive.display()
        ));
    }

    let mut entries = Vec::new();
    for entry in fs::read_dir(stage_dir)
        .map_err(|e| format!("failed to read {}: {e}", stage_dir.display()))?
    {
        let entry =
            entry.map_err(|e| format!("failed to read entry in {}: {e}", stage_dir.display()))?;
        entries.push(entry.file_name());
    }
    if entries.len() != 1 || entries[0] != ARCHIVE_NAME {
        return Err(format!(
            "staging directory {} must contain only {ARCHIVE_NAME}, found {:?}",
            stage_dir.display(),
            entries
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!(
            "ojas-xtask-stage-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parse_args_defaults_to_debug() {
        let cfg = parse_args(&[]).unwrap().unwrap();
        assert_eq!(cfg.profile, Profile::Debug);
        assert_eq!(cfg.repo_root, None);
    }

    #[test]
    fn parse_args_accepts_release_and_profile_flags() {
        let cfg = parse_args(&["--release".to_string()]).unwrap().unwrap();
        assert_eq!(cfg.profile, Profile::Release);

        let cfg = parse_args(&["--profile".to_string(), "release".to_string()])
            .unwrap()
            .unwrap();
        assert_eq!(cfg.profile, Profile::Release);

        let cfg = parse_args(&[
            "--profile".to_string(),
            "debug".to_string(),
            "--repo-root".to_string(),
            "/tmp/ojas".to_string(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(cfg.profile, Profile::Debug);
        assert_eq!(cfg.repo_root, Some(PathBuf::from("/tmp/ojas")));
    }

    #[test]
    fn parse_args_rejects_unknown_profile() {
        let err = parse_args(&["--profile".to_string(), "fast".to_string()]).unwrap_err();
        assert!(err.contains("unknown profile"), "unexpected error: {err}");
    }

    #[test]
    fn staging_removes_prior_archive_when_stripper_fails() {
        let root = temp_dir("fail");
        let raw = root.join("raw-libgusset.a");
        let stage_dir = root.join("stage");
        fs::create_dir_all(&stage_dir).unwrap();
        fs::write(&raw, b"!<arch>\nraw").unwrap();
        fs::write(stage_dir.join(ARCHIVE_NAME), b"stale archive").unwrap();
        fs::write(stage_dir.join("stray.a"), b"stray").unwrap();

        let err = stage_archive_with_runner(&raw, &stage_dir, |_src, _dst| {
            Err("no objcopy available".to_string())
        })
        .unwrap_err();
        assert!(err.contains("no objcopy"), "unexpected error: {err}");
        assert!(
            !stage_dir.join(ARCHIVE_NAME).exists(),
            "prior staged archive must be removed on failure"
        );
        assert_eq!(fs::read_dir(&stage_dir).unwrap().count(), 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn staging_leaves_only_stripped_archive_on_success() {
        let root = temp_dir("ok");
        let raw = root.join("raw-libgusset.a");
        let stage_dir = root.join("stage");
        fs::create_dir_all(&stage_dir).unwrap();
        fs::write(&raw, b"!<arch>\nraw").unwrap();
        fs::write(stage_dir.join(ARCHIVE_NAME), b"stale archive").unwrap();
        fs::write(stage_dir.join("stray.o"), b"stray").unwrap();

        let staged = stage_archive_with_runner(&raw, &stage_dir, |_src, dst| {
            fs::write(dst, b"!<arch>\nstripped").map_err(|e| e.to_string())
        })
        .unwrap();

        assert_eq!(staged, stage_dir.join(ARCHIVE_NAME));
        assert_eq!(fs::read(&staged).unwrap(), b"!<arch>\nstripped");
        let entries: Vec<_> = fs::read_dir(&stage_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from(ARCHIVE_NAME)]);

        let _ = fs::remove_dir_all(&root);
    }
}
