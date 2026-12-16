//! CLI for generating or checking GPU kernel artifacts from the shared `ojas-kernelgen` IR.
//!
//! Usage:
//!   cargo run -p ojas-kernelgen -- --write [--msl-out <path>] [--cuda-out <path>]
//!   cargo run -p ojas-kernelgen -- --check [--msl-out <path>] [--cuda-out <path>]

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut mode_write = false;
    let mut mode_check = false;
    let mut msl_out: Option<PathBuf> = None;
    let mut cuda_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--write" => mode_write = true,
            "--check" => mode_check = true,
            "--msl-out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --msl-out requires a path argument");
                    return ExitCode::FAILURE;
                }
                msl_out = Some(PathBuf::from(&args[i]));
            }
            "--cuda-out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: --cuda-out requires a path argument");
                    return ExitCode::FAILURE;
                }
                cuda_out = Some(PathBuf::from(&args[i]));
            }
            other => {
                eprintln!("error: unknown argument `{other}`");
                eprintln!("usage: ojas-kernelgen [--write | --check] [--msl-out <path>] [--cuda-out <path>]");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    if mode_write == mode_check {
        eprintln!("error: specify exactly one of --write or --check");
        return ExitCode::FAILURE;
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("ojas workspace root")
        .to_path_buf();

    let mut targets: Vec<(PathBuf, String)> = vec![
        (
            root.join("ojas-kernels/src/wgsl/generated_math.wgsl"),
            ojas_kernelgen::generate_wgsl(),
        ),
        (
            root.join("ojas-kernelgen/src/generated_host.rs"),
            ojas_kernelgen::generate_rust_host(),
        ),
    ];

    if let Some(msl_path) = msl_out {
        targets.push((msl_path, ojas_kernelgen::generate_msl()));
    } else if root.join("ojas-metal").is_dir() {
        targets.push((
            root.join("ojas-metal/kernels/generated_math.metal"),
            ojas_kernelgen::generate_msl(),
        ));
    }

    if let Some(cuda_path) = cuda_out {
        targets.push((cuda_path, ojas_kernelgen::generate_cuda()));
    }

    if mode_write {
        for (path, content) in &targets {
            if let Some(parent) = path.parent() {
                if let Err(e) = fs::create_dir_all(parent) {
                    eprintln!("error creating {}: {e}", parent.display());
                    return ExitCode::FAILURE;
                }
            }
            if let Err(e) = fs::write(path, content) {
                eprintln!("error writing {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
            println!("wrote {}", path.display());
        }
        ExitCode::SUCCESS
    } else {
        let mut stale = false;
        for (path, expected) in &targets {
            match fs::read_to_string(path) {
                Ok(actual) if actual == *expected => {
                    println!("fresh {}", path.display());
                }
                Ok(_) => {
                    eprintln!("STALE {}", path.display());
                    stale = true;
                }
                Err(e) => {
                    eprintln!("MISSING {} ({e})", path.display());
                    stale = true;
                }
            }
        }
        if stale {
            eprintln!(
                "kernelgen check failed: regenerate with `cargo run -p ojas-kernelgen -- --write`"
            );
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        }
    }
}
