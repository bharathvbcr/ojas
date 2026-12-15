#![forbid(unsafe_code)]

mod capabilities;
mod json;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

const DEFAULT_OUTPUT: &str = "docs/data/capabilities.json";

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
    let mut check = false;
    let mut output: Option<PathBuf> = None;
    let mut repo_root: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "doc-parity" => {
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
                    "Usage: cargo run -p xtask -- [doc-parity] [--check] [--output <path>] [--repo-root <path>]"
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
        check_workspace_member_count(&root)?;
        check_op_coverage_md(&root)?;
        println!(
            "xtask doc-parity: {} is up to date ({} backend methods), workspace crate count and op-coverage.md verified",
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

fn count_manifest_members(path: &std::path::Path) -> Result<usize, String> {
    let cargo_toml =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let mut in_members = false;
    let mut count = 0usize;
    for line in cargo_toml.lines() {
        let trimmed = line.trim();
        if !in_members {
            if trimmed.starts_with("members") && trimmed.contains('[') {
                in_members = true;
            }
            continue;
        }
        if trimmed.starts_with(']') {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix('"') {
            if rest.contains('"') {
                count += 1;
            }
        }
    }
    Ok(count)
}

fn check_workspace_member_count(root: &std::path::Path) -> Result<(), String> {
    let mut count = count_manifest_members(&root.join("Cargo.toml"))?;
    let siblings_manifest = root.join("siblings/Cargo.toml");
    if siblings_manifest.is_file() {
        count += count_manifest_members(&siblings_manifest)?;
    }
    if count == 0 {
        return Err("could not parse [workspace] members from Cargo.toml".to_string());
    }

    let using_ojas = fs::read_to_string(root.join("docs/handbook/using-ojas.md"))
        .map_err(|e| format!("failed to read docs/handbook/using-ojas.md: {e}"))?;
    let expected_using = format!("({count} crates)");
    if !using_ojas.contains(&expected_using) {
        return Err(format!(
            "docs/handbook/using-ojas.md does not state `{expected_using}` matching workspace manifests ({count} members)"
        ));
    }

    let readme = fs::read_to_string(root.join("README.md"))
        .map_err(|e| format!("failed to read README.md: {e}"))?;
    let expected_readme = format!("All {count} workspace members");
    if !readme.contains(&expected_readme) {
        return Err(format!(
            "README.md does not state `{expected_readme}` matching workspace manifests ({count} members)"
        ));
    }
    Ok(())
}

fn check_op_coverage_md(root: &std::path::Path) -> Result<(), String> {
    let backend_rs = fs::read_to_string(root.join("ojas-core/src/backend.rs"))
        .map_err(|e| format!("failed to read ojas-core/src/backend.rs: {e}"))?;
    let parsed = syn::parse_file(&backend_rs)
        .map_err(|e| format!("failed to parse ojas-core/src/backend.rs: {e}"))?;
    let traits = ["BackendCore", "BackendFloat", "BackendInt", "BackendModule"];
    let mut methods = Vec::new();
    for item in parsed.items {
        if let syn::Item::Trait(t) = item {
            let tname = t.ident.to_string();
            if traits.contains(&tname.as_str()) {
                for ti in t.items {
                    if let syn::TraitItem::Fn(f) = ti {
                        methods.push(f.sig.ident.to_string());
                    }
                }
            }
        }
    }
    if methods.is_empty() {
        return Err("found 0 Backend trait methods in ojas-core/src/backend.rs".to_string());
    }
    let op_cov = fs::read_to_string(root.join("docs/op-coverage.md"))
        .map_err(|e| format!("failed to read docs/op-coverage.md: {e}"))?;
    let missing: Vec<String> = methods
        .into_iter()
        .filter(|m| !op_cov.contains(&format!("`{m}`")))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "docs/op-coverage.md is missing {} Backend method(s): {}",
            missing.len(),
            missing.join(", ")
        ));
    }
    Ok(())
}
