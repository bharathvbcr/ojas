#![forbid(unsafe_code)]

mod capabilities;
mod json;

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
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
        check_readme_crate_catalog(&root)?;
        check_umbrella_docs(&root)?;
        check_op_coverage_md(&root)?;
        check_dtype_and_autocast_docs(&root)?;
        println!(
            "xtask doc-parity: {} is up to date ({} backend methods), workspace crate count, catalog, umbrella docs, op-coverage.md, and DType/AutocastMode docs verified",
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

fn parse_workspace_members(cargo_toml: &str) -> Result<Vec<String>, String> {
    let mut in_members = false;
    let mut members = Vec::new();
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
            if let Some(end) = rest.find('"') {
                members.push(rest[..end].to_string());
            }
        }
    }
    if members.is_empty() {
        return Err("could not parse [workspace] members from Cargo.toml".to_string());
    }
    Ok(members)
}

fn check_workspace_member_count(root: &Path) -> Result<(), String> {
    let cargo_toml = fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|e| format!("failed to read Cargo.toml: {e}"))?;
    let count = parse_workspace_members(&cargo_toml)?.len();

    let using_ojas = fs::read_to_string(root.join("docs/handbook/using-ojas.md"))
        .map_err(|e| format!("failed to read docs/handbook/using-ojas.md: {e}"))?;
    let expected_using = format!("({count} crates)");
    if !using_ojas.contains(&expected_using) {
        return Err(format!(
            "docs/handbook/using-ojas.md does not state `{expected_using}` matching Cargo.toml ({count} members)"
        ));
    }

    let readme = fs::read_to_string(root.join("README.md"))
        .map_err(|e| format!("failed to read README.md: {e}"))?;
    let expected_readme = format!("All {count} workspace members");
    if !readme.contains(&expected_readme) {
        return Err(format!(
            "README.md does not state `{expected_readme}` matching Cargo.toml ({count} members)"
        ));
    }
    Ok(())
}

fn check_readme_crate_catalog(root: &Path) -> Result<(), String> {
    let cargo_toml = fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|e| format!("failed to read Cargo.toml: {e}"))?;
    let members = parse_workspace_members(&cargo_toml)?;
    let readme = fs::read_to_string(root.join("README.md"))
        .map_err(|e| format!("failed to read README.md: {e}"))?;
    validate_readme_crate_catalog(&readme, &members)
}

fn validate_readme_crate_catalog(readme: &str, workspace_members: &[String]) -> Result<(), String> {
    let mut in_catalog = false;
    let mut seen_all = BTreeSet::new();
    let mut catalog_crates = BTreeSet::new();

    for line in readme.lines() {
        let trimmed = line.trim();
        if !in_catalog {
            if trimmed == "## Workspace Crate Catalog" {
                in_catalog = true;
            }
            continue;
        }
        if trimmed.starts_with("## ") || trimmed == "---" {
            break;
        }
        if let Some(label) = parse_catalog_row_label(trimmed) {
            if !seen_all.insert(label.to_string()) {
                return Err(format!(
                    "README.md Workspace Crate Catalog contains duplicate row for `{label}`"
                ));
            }
            // Exclude non-Cargo directory rows such as `go/`.
            if !label.ends_with('/') {
                catalog_crates.insert(label.to_string());
            }
        }
    }

    if !in_catalog {
        return Err("README.md is missing `## Workspace Crate Catalog` section".to_string());
    }

    let expected: BTreeSet<String> = workspace_members.iter().cloned().collect();
    let missing: Vec<String> = expected.difference(&catalog_crates).cloned().collect();
    if !missing.is_empty() {
        return Err(format!(
            "README.md Workspace Crate Catalog is missing workspace member(s): {}",
            missing.join(", ")
        ));
    }
    let extra: Vec<String> = catalog_crates.difference(&expected).cloned().collect();
    if !extra.is_empty() {
        return Err(format!(
            "README.md Workspace Crate Catalog lists non-workspace crate(s): {}",
            extra.join(", ")
        ));
    }
    Ok(())
}

fn parse_catalog_row_label(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("| [`")?;
    let end = rest.find("`](")?;
    Some(&rest[..end])
}

struct UmbrellaApi {
    public_modules: BTreeSet<String>,
    public_root_types: BTreeSet<String>,
    deprecated_root_types: BTreeSet<String>,
    prelude_exports: BTreeSet<String>,
}

fn parse_umbrella_api(lib_rs: &str) -> Result<UmbrellaApi, String> {
    let parsed =
        syn::parse_file(lib_rs).map_err(|e| format!("failed to parse ojas/src/lib.rs: {e}"))?;
    let mut public_modules = BTreeSet::new();
    let mut public_root_types = BTreeSet::new();
    let mut deprecated_root_types = BTreeSet::new();
    let mut prelude_exports = BTreeSet::new();

    for item in parsed.items {
        match item {
            syn::Item::Mod(m) if matches!(m.vis, syn::Visibility::Public(_)) => {
                let name = m.ident.to_string();
                if name == "prelude" {
                    if let Some((_, items)) = m.content {
                        for sub in items {
                            if let syn::Item::Use(u) = sub {
                                if matches!(u.vis, syn::Visibility::Public(_)) {
                                    collect_use_tree_names(&u.tree, &mut prelude_exports);
                                }
                            }
                        }
                    }
                }
                public_modules.insert(name);
            }
            syn::Item::Use(u) if matches!(u.vis, syn::Visibility::Public(_)) => {
                collect_use_tree_names(&u.tree, &mut public_modules);
            }
            syn::Item::Type(t) if matches!(t.vis, syn::Visibility::Public(_)) => {
                let name = t.ident.to_string();
                if t.attrs.iter().any(|a| a.path().is_ident("deprecated")) {
                    deprecated_root_types.insert(name.clone());
                }
                public_root_types.insert(name);
            }
            _ => {}
        }
    }

    Ok(UmbrellaApi {
        public_modules,
        public_root_types,
        deprecated_root_types,
        prelude_exports,
    })
}

fn collect_use_tree_names(tree: &syn::UseTree, out: &mut BTreeSet<String>) {
    match tree {
        syn::UseTree::Path(p) => collect_use_tree_names(&p.tree, out),
        syn::UseTree::Name(n) => {
            out.insert(n.ident.to_string());
        }
        syn::UseTree::Rename(r) => {
            out.insert(r.rename.to_string());
        }
        syn::UseTree::Group(g) => {
            for item in &g.items {
                collect_use_tree_names(item, out);
            }
        }
        syn::UseTree::Glob(_) => {}
    }
}

fn check_umbrella_docs(root: &Path) -> Result<(), String> {
    let lib_rs = fs::read_to_string(root.join("ojas/src/lib.rs"))
        .map_err(|e| format!("failed to read ojas/src/lib.rs: {e}"))?;
    let readme = fs::read_to_string(root.join("README.md"))
        .map_err(|e| format!("failed to read README.md: {e}"))?;
    let ojas_readme = fs::read_to_string(root.join("ojas/README.md"))
        .map_err(|e| format!("failed to read ojas/README.md: {e}"))?;
    let migration_md = fs::read_to_string(root.join("MIGRATION.md"))
        .map_err(|e| format!("failed to read MIGRATION.md: {e}"))?;
    validate_umbrella_docs(&lib_rs, &readme, &ojas_readme, &migration_md)
}

fn validate_umbrella_docs(
    lib_rs: &str,
    readme: &str,
    ojas_readme: &str,
    migration_md: &str,
) -> Result<(), String> {
    let api = parse_umbrella_api(lib_rs)?;

    for (doc_name, content) in [
        ("README.md", readme),
        ("ojas/README.md", ojas_readme),
        ("MIGRATION.md", migration_md),
    ] {
        validate_ojas_path_refs(doc_name, content, &api)?;
    }

    validate_prelude_alias_doc("ojas/README.md", ojas_readme, &api)?;

    let ojas_row = readme
        .lines()
        .find(|line| parse_catalog_row_label(line.trim()) == Some("ojas"))
        .ok_or_else(|| "README.md Workspace Crate Catalog is missing `ojas` row".to_string())?;
    validate_prelude_alias_doc("README.md (`ojas` catalog row)", ojas_row, &api)?;

    validate_migration_prelude_imports(migration_md, &api)?;
    Ok(())
}

fn validate_ojas_path_refs(doc_name: &str, content: &str, api: &UmbrellaApi) -> Result<(), String> {
    let bytes = content.as_bytes();
    let needle = b"ojas::";
    let mut pos = 0;
    while let Some(rel) = content[pos..].find("ojas::") {
        let start = pos + rel;
        let preceded_by_ident = start > 0
            && (bytes[start - 1].is_ascii_alphanumeric()
                || bytes[start - 1] == b'_'
                || bytes[start - 1] == b'-');
        let after = start + needle.len();
        pos = after;
        if preceded_by_ident {
            continue;
        }
        let rest = &content[after..];
        let ident_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if ident_len == 0 {
            continue;
        }
        let ident = &rest[..ident_len];
        let is_module_path = rest[ident_len..].starts_with("::");
        let valid = if is_module_path {
            api.public_modules.contains(ident)
        } else {
            api.public_modules.contains(ident) || api.public_root_types.contains(ident)
        };
        if !valid {
            return Err(format!(
                "{doc_name} references `ojas::{ident}`, which is not exported by ojas/src/lib.rs"
            ));
        }
    }
    Ok(())
}

fn validate_prelude_alias_doc(
    doc_name: &str,
    content: &str,
    api: &UmbrellaApi,
) -> Result<(), String> {
    for deprecated in &api.deprecated_root_types {
        if contains_identifier(content, deprecated) {
            return Err(format!(
                "{doc_name} references deprecated alias `{deprecated}` instead of current ojas::prelude exports"
            ));
        }
    }
    for token in backticked_identifiers(content) {
        if (token.ends_with("TrainConfig") || token.ends_with("LrSchedule"))
            && !api.prelude_exports.contains(token)
        {
            return Err(format!(
                "{doc_name} documents prelude alias `{token}`, which is not exported in ojas::prelude"
            ));
        }
    }
    Ok(())
}

fn validate_migration_prelude_imports(migration_md: &str, api: &UmbrellaApi) -> Result<(), String> {
    for line in migration_md.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        if let Some(idx) = trimmed.find("ojas::prelude::{") {
            let after = &trimmed[idx + "ojas::prelude::{".len()..];
            if let Some(end) = after.find('}') {
                for raw in after[..end].split(',') {
                    let sym = raw.trim();
                    if !sym.is_empty() && sym != "*" && !api.prelude_exports.contains(sym) {
                        return Err(format!(
                            "MIGRATION.md imports `ojas::prelude::{sym}`, which is not exported in ojas::prelude"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn contains_identifier(text: &str, ident: &str) -> bool {
    let bytes = text.as_bytes();
    let mut pos = 0;
    while let Some(rel) = text[pos..].find(ident) {
        let start = pos + rel;
        let end = start + ident.len();
        let before_ok =
            start == 0 || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
        let after_ok =
            end == bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if before_ok && after_ok {
            return true;
        }
        pos = end;
    }
    false
}

fn backticked_identifiers(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut parts = text.split('`');
    let _ = parts.next();
    while let Some(code) = parts.next() {
        if !code.is_empty() && code.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            out.push(code);
        }
        let _ = parts.next();
    }
    out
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

struct EnumInfo {
    variants: Vec<String>,
    non_exhaustive: bool,
}

fn parse_pub_enum(src: &str, enum_name: &str, path_label: &str) -> Result<EnumInfo, String> {
    let parsed = syn::parse_file(src).map_err(|e| format!("failed to parse {path_label}: {e}"))?;
    for item in parsed.items {
        if let syn::Item::Enum(e) = item {
            if matches!(e.vis, syn::Visibility::Public(_)) && e.ident == enum_name {
                let non_exhaustive = e.attrs.iter().any(|a| a.path().is_ident("non_exhaustive"));
                let variants: Vec<String> = e
                    .variants
                    .into_iter()
                    .map(|v| v.ident.to_string())
                    .collect();
                if variants.is_empty() {
                    return Err(format!(
                        "`pub enum {enum_name}` in {path_label} has 0 variants"
                    ));
                }
                return Ok(EnumInfo {
                    variants,
                    non_exhaustive,
                });
            }
        }
    }
    Err(format!(
        "could not find `pub enum {enum_name}` in {path_label}"
    ))
}

fn check_dtype_and_autocast_docs(root: &Path) -> Result<(), String> {
    let dtype_rs = fs::read_to_string(root.join("ojas-core/src/dtype.rs"))
        .map_err(|e| format!("failed to read ojas-core/src/dtype.rs: {e}"))?;
    let autocast_rs = fs::read_to_string(root.join("ojas-core/src/autocast.rs"))
        .map_err(|e| format!("failed to read ojas-core/src/autocast.rs: {e}"))?;
    let readme = fs::read_to_string(root.join("README.md"))
        .map_err(|e| format!("failed to read README.md: {e}"))?;
    let dtype_policy = fs::read_to_string(root.join("docs/dtype-policy.md"))
        .map_err(|e| format!("failed to read docs/dtype-policy.md: {e}"))?;
    let specs = fs::read_to_string(root.join("docs/handbook/specifications.md"))
        .map_err(|e| format!("failed to read docs/handbook/specifications.md: {e}"))?;
    let using_ojas = fs::read_to_string(root.join("docs/handbook/using-ojas.md"))
        .map_err(|e| format!("failed to read docs/handbook/using-ojas.md: {e}"))?;
    let limitations = fs::read_to_string(
        root.join("docs/handbook/limitations-and-known-issues.md"),
    )
    .map_err(|e| format!("failed to read docs/handbook/limitations-and-known-issues.md: {e}"))?;
    let migration = fs::read_to_string(root.join("MIGRATION.md"))
        .map_err(|e| format!("failed to read MIGRATION.md: {e}"))?;

    validate_dtype_and_autocast_docs(
        &dtype_rs,
        &autocast_rs,
        &readme,
        &dtype_policy,
        &specs,
        &using_ojas,
        &limitations,
        &migration,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_dtype_and_autocast_docs(
    dtype_rs: &str,
    autocast_rs: &str,
    readme: &str,
    dtype_policy: &str,
    specs: &str,
    using_ojas: &str,
    limitations: &str,
    migration: &str,
) -> Result<(), String> {
    let dtype = parse_pub_enum(dtype_rs, "DType", "ojas-core/src/dtype.rs")?;
    let autocast = parse_pub_enum(autocast_rs, "AutocastMode", "ojas-core/src/autocast.rs")?;

    // Every DType variant must appear in each public doc that enumerates DType.
    for (doc_name, content) in [
        ("README.md", readme),
        ("docs/dtype-policy.md", dtype_policy),
        ("docs/handbook/specifications.md", specs),
        ("docs/handbook/using-ojas.md", using_ojas),
        ("docs/handbook/limitations-and-known-issues.md", limitations),
    ] {
        let missing: Vec<&str> = dtype
            .variants
            .iter()
            .map(String::as_str)
            .filter(|v| !contains_identifier(content, v))
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "{doc_name} is missing {} DType variant(s) from ojas-core/src/dtype.rs: {}",
                missing.len(),
                missing.join(", ")
            ));
        }
    }

    // Every AutocastMode variant must appear in each doc's AutocastMode specification sentence.
    for (doc_name, content) in [
        ("docs/dtype-policy.md", dtype_policy),
        ("docs/handbook/specifications.md", specs),
        ("docs/handbook/using-ojas.md", using_ojas),
    ] {
        let scope = autocast_spec_sentence(content).unwrap_or(content);
        let missing: Vec<&str> = autocast
            .variants
            .iter()
            .map(String::as_str)
            .filter(|v| !contains_identifier(scope, v))
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "{doc_name} is missing {} AutocastMode variant(s) from ojas-core/src/autocast.rs: {}",
                missing.len(),
                missing.join(", ")
            ));
        }
    }

    // Reject stale claims about DType::U8 when U8 is a live DType variant.
    if dtype.variants.iter().any(|v| v == "U8") {
        let lower_lim = limitations.to_ascii_lowercase();
        if lower_lim.contains("no `dtype u8`") || lower_lim.contains("no `dtype::u8`") {
            return Err(
                "docs/handbook/limitations-and-known-issues.md claims there is no DType U8, contradicting ojas-core/src/dtype.rs"
                    .to_string(),
            );
        }
    }

    // Verify MIGRATION.md stays consistent with #[non_exhaustive] on DType.
    if dtype.non_exhaustive {
        let lower_mig = migration.to_ascii_lowercase();
        if lower_mig.contains("not `#[non_exhaustive]`")
            || lower_mig.contains("not #[non_exhaustive]")
        {
            return Err(
                "MIGRATION.md claims DType is not #[non_exhaustive], contradicting ojas-core/src/dtype.rs"
                    .to_string(),
            );
        }
        if !migration.contains("#[non_exhaustive]") {
            return Err(
                "MIGRATION.md does not document #[non_exhaustive] on DType from ojas-core/src/dtype.rs"
                    .to_string(),
            );
        }
    }

    Ok(())
}

fn autocast_spec_sentence(content: &str) -> Option<&str> {
    let idx = content.find("`AutocastMode`")?;
    let rest = &content[idx..];
    let end = rest
        .find(". ")
        .or_else(|| rest.find('\n'))
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_LIB_RS: &str = r#"
        pub type GptTrainConfig = ();
        pub type StepLoopTrainConfig = ();
        pub type GptLrSchedule = ();
        pub type StepLoopLrSchedule = ();

        #[deprecated(note = "use `GptTrainConfig` instead")]
        pub type NanolabTrainConfig = GptTrainConfig;

        pub mod nn {}
        pub mod train {}
        pub mod prelude {
            pub use crate::{
                GptLrSchedule, GptTrainConfig, StepLoopLrSchedule, StepLoopTrainConfig,
            };
        }
    "#;

    #[test]
    fn catalog_validator_accepts_non_cargo_go_row_and_rejects_duplicates() {
        let members = vec!["ojas".to_string(), "ojas-core".to_string()];
        let valid = "\
## Workspace Crate Catalog

| Crate | Purpose |
| :--- | :--- |
| [`ojas`](ojas) | facade |
| [`ojas-core`](ojas-core) | core |
| [`go/`](go) | Go SDK |
---
";
        assert!(validate_readme_crate_catalog(valid, &members).is_ok());

        let dup = "\
## Workspace Crate Catalog

| Crate | Purpose |
| :--- | :--- |
| [`ojas`](ojas) | facade |
| [`ojas-core`](ojas-core) | core |
| [`ojas`](ojas) | duplicate |
---
";
        let err = validate_readme_crate_catalog(dup, &members).unwrap_err();
        assert!(
            err.contains("duplicate row for `ojas`"),
            "unexpected: {err}"
        );
    }

    #[test]
    fn umbrella_docs_reject_missing_module_and_deprecated_aliases() {
        let readme =
            "| [`ojas`](ojas) | facade | `ojas::prelude::*`, `ojas::nn`, `GptTrainConfig` | ok |\n";
        let ojas_readme = "Import `ojas::prelude::*` (`GptTrainConfig`, `StepLoopTrainConfig`, `GptLrSchedule`, `StepLoopLrSchedule`) and `ojas::nn`.\n";
        let migration = "Re-exported via `ojas::nn`. Use `ojas::prelude::{GptTrainConfig}`.\n";

        assert!(validate_umbrella_docs(SAMPLE_LIB_RS, readme, ojas_readme, migration).is_ok());

        let bad_module = "Re-exported via `ojas::missing_mod`.\n";
        let err =
            validate_umbrella_docs(SAMPLE_LIB_RS, readme, ojas_readme, bad_module).unwrap_err();
        assert!(err.contains("ojas::missing_mod"), "unexpected: {err}");

        let stale_readme = "Import `ojas::prelude::*` (`NanolabTrainConfig`).\n";
        let err =
            validate_umbrella_docs(SAMPLE_LIB_RS, readme, stale_readme, migration).unwrap_err();
        assert!(
            err.contains("deprecated alias `NanolabTrainConfig`"),
            "unexpected: {err}"
        );
    }

    #[test]
    fn dtype_and_autocast_doc_validator_catches_drift() {
        let dtype_rs = r#"
            #[non_exhaustive]
            pub enum DType { F32, Bf16, F16, U32, U8, Fp8E4M3 }
        "#;
        let autocast_rs = r#"
            pub enum AutocastMode { Off, Bf16, F16, Fp8 }
        "#;
        let ok_doc = "DType: F32, Bf16, F16, U32, U8, Fp8E4M3. AutocastMode: Off, Bf16, F16, Fp8.";
        let ok_mig = "DType is marked #[non_exhaustive].";

        assert!(validate_dtype_and_autocast_docs(
            dtype_rs,
            autocast_rs,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_mig,
        )
        .is_ok());

        // Missing a DType variant in README.md fails.
        let stale_readme = "DType: F32, Bf16, F16, U32.";
        let err = validate_dtype_and_autocast_docs(
            dtype_rs,
            autocast_rs,
            stale_readme,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_mig,
        )
        .unwrap_err();
        assert!(err.contains("Fp8E4M3"), "unexpected: {err}");

        // Missing AutocastMode::Fp8 in docs/dtype-policy.md fails.
        let stale_policy = "DType: F32, Bf16, F16, U32, U8, Fp8E4M3. AutocastMode: Off, Bf16, F16.";
        let err = validate_dtype_and_autocast_docs(
            dtype_rs,
            autocast_rs,
            ok_doc,
            stale_policy,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_mig,
        )
        .unwrap_err();
        assert!(err.contains("Fp8"), "unexpected: {err}");

        // Stale "no `DType U8`" claim fails.
        let stale_lim = "DType: F32, Bf16, F16, U32, U8, Fp8E4M3. There is no `DType U8` in ojas.";
        let err = validate_dtype_and_autocast_docs(
            dtype_rs,
            autocast_rs,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_doc,
            stale_lim,
            ok_mig,
        )
        .unwrap_err();
        assert!(err.contains("no DType U8"), "unexpected: {err}");

        // Stale "not `#[non_exhaustive]`" claim in MIGRATION.md fails.
        let stale_mig = "DType (which is not `#[non_exhaustive]`) gained variants.";
        let err = validate_dtype_and_autocast_docs(
            dtype_rs,
            autocast_rs,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_doc,
            ok_doc,
            stale_mig,
        )
        .unwrap_err();
        assert!(err.contains("not #[non_exhaustive]"), "unexpected: {err}");
    }
}
