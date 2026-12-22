#![forbid(unsafe_code)]

mod capabilities;
mod json;

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const DEFAULT_OUTPUT: &str = "docs/data/capabilities.json";
const DOC_PARITY_MARKER_FILES: &[&str] = &[
    "README.md",
    "docs/dtype-policy.md",
    "docs/handbook/specifications.md",
    "docs/handbook/using-ojas.md",
];
const ONBOARDING_DOC_FILES: &[&str] = &[
    "README.md",
    "docs/handbook/README.md",
    "docs/handbook/getting-started.md",
    "docs/handbook/limitations-and-known-issues.md",
    "docs/handbook/specifications.md",
    "docs/handbook/for-ai-agents.md",
    "docs/handbook/why-ojas.md",
];
const RETIRED_SIBLING_PATHS: &[&str] = &[
    "../tessl",
    "../../tessl",
    "../../devtools/gusset",
    "../../../devtools/gusset",
];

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
        check_generated_doc_blocks(&root, &caps)?;
        check_workspace_member_count(&root)?;
        check_readme_crate_catalog(&root)?;
        check_umbrella_docs(&root)?;
        check_op_coverage_md(&root)?;
        check_onboarding_docs(&root)?;
        println!(
            "xtask doc-parity: {} is up to date ({} backend methods, {} DType variants, {} AutocastMode variants), generated doc blocks, workspace crate count, catalog, umbrella docs, op-coverage.md, and onboarding docs verified",
            out_path.display(),
            caps.total_backend_methods,
            caps.dtype.variants.len(),
            caps.autocast_mode.variants.len()
        );
        return Ok(());
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(&out_path, rendered)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    let updated_docs = write_generated_doc_blocks(&root, &caps)?;
    println!(
        "xtask doc-parity: wrote {} ({} backend methods, {} DType variants, {} AutocastMode variants) and synced {} generated doc file(s)",
        out_path.display(),
        caps.total_backend_methods,
        caps.dtype.variants.len(),
        caps.autocast_mode.variants.len(),
        updated_docs
    );
    Ok(())
}

fn format_code_list(items: &[String]) -> String {
    let quoted: Vec<String> = items.iter().map(|s| format!("`{s}`")).collect();
    match quoted.len() {
        0 => "none".to_string(),
        1 => quoted[0].clone(),
        2 => format!("{} and {}", quoted[0], quoted[1]),
        n => format!("{}, and {}", quoted[..n - 1].join(", "), quoted[n - 1]),
    }
}

fn format_plain_list(items: &[String]) -> String {
    items.join(", ")
}

fn format_tag_list(items: &[String]) -> String {
    items
        .iter()
        .enumerate()
        .map(|(idx, name)| format!("{idx}={name}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn xtask_marker_value(key: &str, caps: &capabilities::Capabilities) -> Result<String, String> {
    match key {
        "dtype.code_list" => Ok(format_code_list(&caps.dtype.variants)),
        "dtype.plain_list" => Ok(format_plain_list(&caps.dtype.variants)),
        "dtype.tag_list" => Ok(format_tag_list(&caps.dtype.variants)),
        "autocast_mode.code_list" => Ok(format_code_list(&caps.autocast_mode.variants)),
        other => Err(format!("unknown xtask doc-parity marker key `{other}`")),
    }
}

fn render_xtask_spans(
    doc_name: &str,
    content: &str,
    caps: &capabilities::Capabilities,
) -> Result<(String, usize), String> {
    const OPEN_PREFIX: &str = "<!--xtask:";
    const OPEN_SUFFIX: &str = "-->";
    const CLOSE_TAG: &str = "<!--/xtask-->";

    let mut out = String::with_capacity(content.len());
    let mut rest = content;
    let mut count = 0usize;

    while let Some(open_idx) = rest.find(OPEN_PREFIX) {
        out.push_str(&rest[..open_idx]);
        let after_prefix = &rest[open_idx + OPEN_PREFIX.len()..];
        let Some(key_end) = after_prefix.find(OPEN_SUFFIX) else {
            return Err(format!("{doc_name}: unclosed `{OPEN_PREFIX}` marker"));
        };
        let key = after_prefix[..key_end].trim();
        let after_open = &after_prefix[key_end + OPEN_SUFFIX.len()..];
        let Some(close_idx) = after_open.find(CLOSE_TAG) else {
            return Err(format!(
                "{doc_name}: missing `{CLOSE_TAG}` for marker `{OPEN_PREFIX}{key}{OPEN_SUFFIX}`"
            ));
        };
        let rendered_val = xtask_marker_value(key, caps)?;
        out.push_str(OPEN_PREFIX);
        out.push_str(key);
        out.push_str(OPEN_SUFFIX);
        out.push_str(&rendered_val);
        out.push_str(CLOSE_TAG);
        rest = &after_open[close_idx + CLOSE_TAG.len()..];
        count += 1;
    }

    out.push_str(rest);
    Ok((out, count))
}

fn check_generated_doc_blocks(
    root: &Path,
    caps: &capabilities::Capabilities,
) -> Result<(), String> {
    for rel in DOC_PARITY_MARKER_FILES {
        let path = root.join(rel);
        let existing =
            fs::read_to_string(&path).map_err(|e| format!("failed to read {rel}: {e}"))?;
        let (rendered, count) = render_xtask_spans(rel, &existing, caps)?;
        if count == 0 {
            return Err(format!(
                "{rel} contains no `<!--xtask:...-->` markers; add generated DType/AutocastMode markers"
            ));
        }
        if existing != rendered {
            return Err(format!(
                "{rel} has stale generated `<!--xtask:...-->` block(s); run `cargo run -p xtask -- doc-parity`"
            ));
        }
    }
    Ok(())
}

fn write_generated_doc_blocks(
    root: &Path,
    caps: &capabilities::Capabilities,
) -> Result<usize, String> {
    let mut total = 0usize;
    for rel in DOC_PARITY_MARKER_FILES {
        let path = root.join(rel);
        let existing =
            fs::read_to_string(&path).map_err(|e| format!("failed to read {rel}: {e}"))?;
        let (rendered, count) = render_xtask_spans(rel, &existing, caps)?;
        if count == 0 {
            return Err(format!(
                "{rel} contains no `<!--xtask:...-->` markers; add generated DType/AutocastMode markers"
            ));
        }
        if existing != rendered {
            fs::write(&path, rendered).map_err(|e| format!("failed to write {rel}: {e}"))?;
        }
        total += 1;
    }
    Ok(total)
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

fn check_onboarding_docs(root: &Path) -> Result<(), String> {
    let workspace_packages = load_workspace_package_names(root)?;
    for rel in ONBOARDING_DOC_FILES {
        let path = root.join(rel);
        let content =
            fs::read_to_string(&path).map_err(|e| format!("failed to read {rel}: {e}"))?;
        validate_onboarding_doc_with_packages(root, rel, &content, &workspace_packages)?;
    }
    Ok(())
}

fn load_workspace_package_names(root: &Path) -> Result<BTreeSet<String>, String> {
    let cargo_toml = fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|e| format!("failed to read Cargo.toml: {e}"))?;
    let members = parse_workspace_members(&cargo_toml)?;
    let mut packages = BTreeSet::new();
    for member in members {
        let member_manifest = root.join(&member).join("Cargo.toml");
        let manifest_text = fs::read_to_string(&member_manifest)
            .map_err(|e| format!("failed to read {}: {e}", member_manifest.display()))?;
        let pkg_name = parse_package_name(&manifest_text).ok_or_else(|| {
            format!(
                "could not parse [package] name from {}",
                member_manifest.display()
            )
        })?;
        packages.insert(pkg_name);
    }
    Ok(packages)
}

fn parse_package_name(manifest: &str) -> Option<String> {
    let mut in_package = false;
    for line in manifest.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_package = trimmed == "[package]";
            continue;
        }
        if !in_package {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("name") {
            let rest = rest.trim_start();
            if let Some(rest) = rest.strip_prefix('=') {
                let rest = rest.trim_start();
                if let Some(quoted) = rest.strip_prefix('"') {
                    if let Some(end) = quoted.find('"') {
                        return Some(quoted[..end].to_string());
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
fn validate_onboarding_doc(root: &Path, doc_name: &str, content: &str) -> Result<(), String> {
    let workspace_packages = load_workspace_package_names(root)?;
    validate_onboarding_doc_with_packages(root, doc_name, content, &workspace_packages)
}

fn validate_onboarding_doc_with_packages(
    root: &Path,
    doc_name: &str,
    content: &str,
    workspace_packages: &BTreeSet<String>,
) -> Result<(), String> {
    let mut in_doc_drift_section = false;
    for (line_idx, line) in content.lines().enumerate() {
        let line_no = line_idx + 1;
        let trimmed = line.trim();
        if trimmed == "## Doc drift noticed" {
            in_doc_drift_section = true;
            continue;
        } else if trimmed.starts_with("## ") {
            in_doc_drift_section = false;
        }

        for retired in RETIRED_SIBLING_PATHS {
            if line.contains(retired) {
                return Err(format!(
                    "{doc_name}:{line_no} references retired sibling-checkout path `{retired}`; use the in-repo `ffi/gusset` path, or name tessl by its repository (github.com/bharathvbcr/tessl)"
                ));
            }
        }
        for script_rel in extract_script_paths(line) {
            if !root.join(script_rel).exists() {
                return Err(format!(
                    "{doc_name}:{line_no} references missing script path `{script_rel}`"
                ));
            }
        }
        if !in_doc_drift_section {
            for pkg in extract_cargo_test_packages(line) {
                if !workspace_packages.contains(pkg) {
                    return Err(format!(
                        "{doc_name}:{line_no} references unknown workspace package `{pkg}` in `cargo test -p {pkg}`"
                    ));
                }
            }
            if has_stale_pkg_config_path(line) {
                return Err(format!(
                    "{doc_name}:{line_no} references stale PKG_CONFIG_PATH (`$PWD` or `$PWD/linux`); use `PKG_CONFIG_PATH=\"$PWD/.pkgconfig/<os>-<profile>\"` (matching `go/gen-pkgconfig.sh`)"
                ));
            }
        }
    }
    Ok(())
}

fn extract_cargo_test_packages(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(rel) = line[pos..].find("cargo test ") {
        let start = pos + rel + "cargo test ".len();
        pos = start;
        let tail = &line[start..];
        let mut iter = tail.split_whitespace();
        while let Some(raw_tok) = iter.next() {
            let tok = raw_tok.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | '(' | ')'));
            if matches!(tok, "&&" | "||" | ";" | "|") {
                break;
            }
            let pkg_candidate = if tok == "-p" || tok == "--package" {
                iter.next()
            } else {
                tok.strip_prefix("--package=")
            };
            if let Some(raw_pkg) = pkg_candidate {
                let pkg = raw_pkg.trim_matches(|c: char| {
                    matches!(c, '`' | '"' | '\'' | ',' | '.' | ';' | ':' | ')' | '(')
                });
                if !pkg.is_empty()
                    && !(pkg.starts_with('<') && pkg.ends_with('>'))
                    && !pkg.starts_with('$')
                {
                    out.push(pkg);
                }
                if raw_pkg.contains('`') {
                    break;
                }
            }
            if raw_tok.ends_with('`') {
                break;
            }
        }
    }
    out
}

fn has_stale_pkg_config_path(line: &str) -> bool {
    if line.contains("\"$PWD/linux\"")
        || line.contains("'$PWD/linux'")
        || line.contains("PKG_CONFIG_PATH=$PWD/linux")
        || line.contains("\"$PWD/darwin\"")
        || line.contains("'$PWD/darwin'")
        || line.contains("PKG_CONFIG_PATH=$PWD/darwin")
    {
        return true;
    }
    if line.contains("PKG_CONFIG_PATH=\"$PWD\"") || line.contains("PKG_CONFIG_PATH='$PWD'") {
        return true;
    }
    let mut pos = 0;
    while let Some(rel) = line[pos..].find("PKG_CONFIG_PATH=$PWD") {
        let after = pos + rel + "PKG_CONFIG_PATH=$PWD".len();
        pos = after;
        let next = line.as_bytes().get(after).copied();
        if next.is_none() || matches!(next, Some(b' ' | b'\t' | b'`' | b';' | b')')) {
            return true;
        }
    }
    false
}

fn extract_script_paths(line: &str) -> Vec<&str> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(rel) = line[pos..].find("scripts/") {
        let start = pos + rel;
        let preceded_by_path_char = start > 0
            && (bytes[start - 1].is_ascii_alphanumeric()
                || bytes[start - 1] == b'_'
                || bytes[start - 1] == b'-');
        let after_prefix = start + "scripts/".len();
        pos = after_prefix;
        if preceded_by_path_char {
            continue;
        }
        let rest = &line[after_prefix..];
        let path_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
            .count();
        if path_len == 0 {
            continue;
        }
        let candidate = line[start..after_prefix + path_len].trim_end_matches('.');
        if candidate.len() > "scripts/".len() {
            out.push(candidate);
        }
        pos = after_prefix + path_len;
    }
    out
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
    fn renders_and_validates_xtask_enum_doc_markers() {
        let caps = capabilities::Capabilities {
            schema_version: 1,
            siblings: vec![],
            extensions: vec![],
            total_backend_methods: 0,
            refusing_trait_defaults: vec![],
            backends: vec![],
            external_backends: vec![],
            attention: capabilities::AttentionCaps {
                metal_causal_max_head_dim: 512,
                metal_general_max_head_dim: 256,
                wgpu_max_head_dim: 256,
                gqa_training_supported: true,
            },
            dtype: capabilities::EnumInfo {
                non_exhaustive: true,
                variants: vec!["F32".into(), "Bf16".into(), "U8".into()],
            },
            autocast_mode: capabilities::EnumInfo {
                non_exhaustive: false,
                variants: vec!["Off".into(), "Bf16".into(), "F16".into(), "Fp8".into()],
            },
        };

        let doc = "DTypes: <!--xtask:dtype.code_list-->old<!--/xtask-->.\n\
                   Plain: <!--xtask:dtype.plain_list-->old<!--/xtask-->.\n\
                   Tags: <!--xtask:dtype.tag_list-->old<!--/xtask-->.\n\
                   Modes: <!--xtask:autocast_mode.code_list-->old<!--/xtask-->.\n";
        let (rendered, count) = render_xtask_spans("sample.md", doc, &caps).unwrap();
        assert_eq!(count, 4);
        assert!(
            rendered.contains("<!--xtask:dtype.code_list-->`F32`, `Bf16`, and `U8`<!--/xtask-->")
        );
        assert!(rendered.contains("<!--xtask:dtype.plain_list-->F32, Bf16, U8<!--/xtask-->"));
        assert!(rendered.contains("<!--xtask:dtype.tag_list-->0=F32, 1=Bf16, 2=U8<!--/xtask-->"));
        assert!(rendered.contains(
            "<!--xtask:autocast_mode.code_list-->`Off`, `Bf16`, `F16`, and `Fp8`<!--/xtask-->"
        ));

        let (again, count2) = render_xtask_spans("sample.md", &rendered, &caps).unwrap();
        assert_eq!(count2, 4);
        assert_eq!(again, rendered);

        let err =
            render_xtask_spans("bad.md", "<!--xtask:unknown-->x<!--/xtask-->", &caps).unwrap_err();
        assert!(err.contains("unknown xtask doc-parity marker key"));

        let err = render_xtask_spans("bad.md", "<!--xtask:dtype.code_list-->unclosed", &caps)
            .unwrap_err();
        assert!(err.contains("missing `<!--/xtask-->`"));
    }

    #[test]
    fn onboarding_doc_parity_rejects_deleted_scripts_and_retired_siblings() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .to_path_buf();

        let valid = "\
Run `./scripts/fmt_check.sh` and `go run scripts/sitegen/main.go -check`.\n\
External optional repos `../sparsl` and `../ojas-cuda` remain outside the workspace.\n\
In-repo crates live under `extensions/tessl` and `ffi/gusset`.\n";
        assert!(validate_onboarding_doc(&root, "sample.md", valid).is_ok());

        let deleted_siblings = "Layout check: `./scripts/check_siblings.sh`.\n";
        let err = validate_onboarding_doc(&root, "sample.md", deleted_siblings).unwrap_err();
        assert!(
            err.contains("missing script path `scripts/check_siblings.sh`"),
            "unexpected: {err}"
        );

        let deleted_any = "See `scripts/does_not_exist.sh:12-20`.\n";
        let err = validate_onboarding_doc(&root, "sample.md", deleted_any).unwrap_err();
        assert!(
            err.contains("missing script path `scripts/does_not_exist.sh`"),
            "unexpected: {err}"
        );

        for retired in [
            "Look in `../tessl/build.rs:8`.\n",
            "Depends on `../../tessl`.\n",
            "Bridge at `../../devtools/gusset`.\n",
            "Crate at `../../../devtools/gusset/crates/gusset`.\n",
        ] {
            let err = validate_onboarding_doc(&root, "sample.md", retired).unwrap_err();
            assert!(
                err.contains("retired sibling-checkout path"),
                "unexpected for {retired:?}: {err}"
            );
        }
    }

    #[test]
    fn onboarding_doc_parity_validates_cargo_test_packages_and_pkg_config_paths() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .to_path_buf();

        let valid = "\
Run `cargo test -p ojas-ml --test facade` and `cargo test -p <crate> --release`.\n\
Set `PKG_CONFIG_PATH=\"$PWD/.pkgconfig/<os>-<profile>\"` or `PKG_CONFIG_PATH=\"$PWD/.pkgconfig/$(uname -s | tr '[:upper:]' '[:lower:]')-debug\"`.\n\
## Doc drift noticed\n\
Historical note mentioning `cargo test -p ojas` and `PKG_CONFIG_PATH=\"$PWD\"`.\n";
        assert!(validate_onboarding_doc(&root, "sample.md", valid).is_ok());

        let stale_pkg = "Run `cargo test -p ojas` to test the umbrella crate.\n";
        let err = validate_onboarding_doc(&root, "sample.md", stale_pkg).unwrap_err();
        assert!(
            err.contains("unknown workspace package `ojas`"),
            "unexpected: {err}"
        );

        for stale_pc in [
            "Set `PKG_CONFIG_PATH=\"$PWD\"` from `go/`.\n",
            "Or `\"$PWD/linux\"` on Linux.\n",
            "Run `PKG_CONFIG_PATH=$PWD go test ./...`.\n",
        ] {
            let err = validate_onboarding_doc(&root, "sample.md", stale_pc).unwrap_err();
            assert!(
                err.contains("stale PKG_CONFIG_PATH"),
                "unexpected for {stale_pc:?}: {err}"
            );
        }
    }
}
