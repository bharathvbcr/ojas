//! `ojas-quant-base`: make or verify a quantised base (MLX affine q8 or q4) with its dense twin.
//!
//! ```text
//! ojas-quant-base make --source FILE --sha256 HEX --config FILE --bits 8|4 --prefix P --out DIR
//!                      [--budget-mib N]
//! ojas-quant-base verify --manifest FILE --source FILE [--budget-mib N]
//! ojas-quant-base digest FILE
//! ```
//!
//! `make` and `verify` print the manifest on success; `digest` prints the content digest. Exit
//! codes: 0 ok, 1 refused or mismatch (the message names the field), 2 usage. The library is
//! [`ojas_model::qwen35::quant_base`]; this is a thin shell over it.

use std::path::PathBuf;
use std::process::ExitCode;

use ojas_core::{AffineSpec, Budget};
use ojas_model::qwen35::quant_base::{
    content_digest, make_quant_base, verify_quant_base, PackRequest,
};

const USAGE: &str = "usage:
  ojas-quant-base make --source FILE --sha256 HEX --config FILE --bits 8|4 --prefix P --out DIR [--budget-mib N]
  ojas-quant-base verify --manifest FILE --source FILE [--budget-mib N]
  ojas-quant-base digest FILE";

/// The default budget: room for the largest wrapped weight of the 2B tower many times over.
const DEFAULT_BUDGET_MIB: u64 = 1024;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(out) => {
            print!("{out}");
            ExitCode::SUCCESS
        }
        Err(Failure::Usage(msg)) => {
            eprintln!("ojas-quant-base: {msg}\n{USAGE}");
            ExitCode::from(2)
        }
        Err(Failure::Refused(msg)) => {
            eprintln!("ojas-quant-base: refused: {msg}");
            ExitCode::from(1)
        }
    }
}

enum Failure {
    Usage(String),
    Refused(String),
}

/// `--key value` pairs; every key at most once, every key known.
fn flags(args: &[String], known: &[&str]) -> Result<Vec<(String, String)>, Failure> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut it = args.iter();
    while let Some(key) = it.next() {
        let Some(name) = key.strip_prefix("--") else {
            return Err(Failure::Usage(format!("unexpected argument {key:?}")));
        };
        if !known.contains(&name) {
            return Err(Failure::Usage(format!("unknown flag --{name}")));
        }
        if out.iter().any(|(k, _)| k == name) {
            return Err(Failure::Usage(format!("--{name} given twice")));
        }
        let value = it
            .next()
            .ok_or_else(|| Failure::Usage(format!("--{name} needs a value")))?;
        out.push((name.to_string(), value.clone()));
    }
    Ok(out)
}

fn get<'a>(flags: &'a [(String, String)], name: &str) -> Result<&'a str, Failure> {
    flags
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
        .ok_or_else(|| Failure::Usage(format!("--{name} is required")))
}

fn budget(flags: &[(String, String)]) -> Result<Budget, Failure> {
    let mib = match flags.iter().find(|(k, _)| k == "budget-mib") {
        None => DEFAULT_BUDGET_MIB,
        Some((_, v)) => v.parse::<u64>().ok().filter(|&n| n > 0).ok_or_else(|| {
            Failure::Usage(format!("--budget-mib {v:?} is not a positive integer"))
        })?,
    };
    let bytes = mib
        .checked_mul(1 << 20)
        .ok_or_else(|| Failure::Usage(format!("--budget-mib {mib} overflows")))?;
    Ok(Budget::new(bytes))
}

fn run(args: &[String]) -> Result<String, Failure> {
    let refused = |e: &dyn std::fmt::Display| Failure::Refused(e.to_string());
    let (cmd, rest) = args
        .split_first()
        .ok_or_else(|| Failure::Usage("no command".to_string()))?;
    match cmd.as_str() {
        "make" => {
            let f = flags(
                rest,
                &[
                    "source",
                    "sha256",
                    "config",
                    "bits",
                    "prefix",
                    "out",
                    "budget-mib",
                ],
            )?;
            let bits: u32 = get(&f, "bits")?
                .parse()
                .map_err(|_| Failure::Usage("--bits is 8 or 4".to_string()))?;
            let spec = AffineSpec::new(bits, ojas_core::AFFINE_GROUP_SIZE)
                .map_err(|e| Failure::Usage(e.to_string()))?;
            let (source, config, out) = (
                PathBuf::from(get(&f, "source")?),
                PathBuf::from(get(&f, "config")?),
                PathBuf::from(get(&f, "out")?),
            );
            let req = PackRequest {
                source: &source,
                source_sha256: get(&f, "sha256")?,
                source_config: &config,
                spec,
                prefix: get(&f, "prefix")?,
                out_dir: &out,
            };
            let m = make_quant_base(&req, &budget(&f)?).map_err(|e| refused(&e))?;
            Ok(m.to_json())
        }
        "verify" => {
            let f = flags(rest, &["manifest", "source", "budget-mib"])?;
            let (manifest, source) = (
                PathBuf::from(get(&f, "manifest")?),
                PathBuf::from(get(&f, "source")?),
            );
            let m = verify_quant_base(&manifest, &source, &budget(&f)?).map_err(|e| refused(&e))?;
            Ok(m.to_json())
        }
        "digest" => match rest {
            [file] => {
                let d = content_digest(&PathBuf::from(file)).map_err(|e| refused(&e))?;
                Ok(format!("{d}\n"))
            }
            _ => Err(Failure::Usage("digest takes one FILE".to_string())),
        },
        other => Err(Failure::Usage(format!("unknown command {other:?}"))),
    }
}
