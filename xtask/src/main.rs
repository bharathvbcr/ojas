#![forbid(unsafe_code)]

mod capabilities;
mod json;
mod snippets;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

const DEFAULT_OUTPUT: &str = "docs/data/capabilities.json";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Subcommand {
    DocParity,
    DocSnippets,
}

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let mut subcommand = Subcommand::DocParity;
    let mut check = false;
    let mut output: Option<PathBuf> = None;
    let mut repo_root: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "doc-parity" => {
                subcommand = Subcommand::DocParity;
                i += 1;
            }
            "doc-snippets" => {
                subcommand = Subcommand::DocSnippets;
                i += 1;
            }
            "--check" => {
                check = true;
                i += 1;
            }
            "--output" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "--output requires a file path".to_string())?;
                output = Some(PathBuf::from(val));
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
                println!(
                    "Usage:\n  cargo run -p xtask -- [doc-parity] [--check] [--output <path>] [--repo-root <path>]\n  cargo run -p xtask -- doc-snippets [--check] [--repo-root <path>]"
                );
                return Ok(());
            }
            other => {
                return Err(format!(
                    "unknown argument `{other}` (use `--help` for usage)"
                ));
            }
        }
    }

    let root = match repo_root {
        Some(r) => r,
        None => env::current_dir().map_err(|e| format!("failed to get cwd: {e}"))?,
    };
    if !root.join("Cargo.toml").is_file() {
        return Err(format!(
            "{} does not contain Cargo.toml; run from the ojas repository root or pass --repo-root",
            root.display()
        ));
    }

    if subcommand == Subcommand::DocSnippets {
        if output.is_some() {
            return Err("--output is only supported with `doc-parity`".to_string());
        }
        return snippets::check(&root);
    }

    let out_path = match output {
        Some(p) if p.is_absolute() => p,
        Some(p) => root.join(p),
        None => root.join(DEFAULT_OUTPUT),
    };

    let caps = capabilities::collect(&root)?;
    let rendered = caps.to_pretty_json();

    if check {
        let existing = fs::read_to_string(&out_path).map_err(|e| {
            format!(
                "{} could not be read ({e}); run `cargo run -p xtask -- doc-parity`",
                out_path.display()
            )
        })?;
        if existing != rendered {
            return Err(format!(
                "{} is out of date with the codebase; run `cargo run -p xtask -- doc-parity`",
                out_path.display()
            ));
        }
        println!(
            "xtask doc-parity: {} is up to date ({} backend methods)",
            out_path.display(),
            caps.total_backend_methods
        );
        return Ok(());
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(&out_path, rendered)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    println!(
        "xtask doc-parity: wrote {} ({} backend methods)",
        out_path.display(),
        caps.total_backend_methods
    );
    Ok(())
}
