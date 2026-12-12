//! Extracts workspace dependency and backend capability facts from
//! `cargo metadata --no-deps` and Rust source ASTs, producing deterministic
//! JSON for `docs/data/capabilities.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use syn::{Expr, ImplItem, Item, Lit, Stmt, TraitItem, Type};

use crate::json::{self, Value};

const BACKEND_TRAITS: &[&str] = &["BackendCore", "BackendFloat", "BackendInt", "BackendModule"];

#[derive(Debug, PartialEq, Eq)]
pub struct SiblingDep {
    pub name: String,
    pub checkout_path: String,
    pub repo: String,
    pub required: bool,
    pub declared_by: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ExtensionInfo {
    pub name: String,
    pub checkout_path: String,
    pub repo: String,
    pub wired_in_workspace: bool,
    pub declared_by: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct BackendCoverage {
    pub name: String,
    pub crate_name: String,
    pub implemented: usize,
    pub trait_defaults: Vec<String>,
    pub refusing_defaults: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct AttentionCaps {
    pub metal_causal_max_head_dim: u32,
    pub metal_general_max_head_dim: u32,
    pub wgpu_max_head_dim: u32,
    pub gqa_training_supported: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub schema_version: u32,
    pub siblings: Vec<SiblingDep>,
    pub extensions: Vec<ExtensionInfo>,
    pub total_backend_methods: usize,
    pub refusing_trait_defaults: Vec<String>,
    pub backends: Vec<BackendCoverage>,
    pub attention: AttentionCaps,
}

impl Capabilities {
    pub fn to_json_value(&self) -> Value {
        let mut root = BTreeMap::new();
        root.insert(
            "schema_version".to_string(),
            Value::Int(i64::from(self.schema_version)),
        );

        let siblings_arr = self
            .siblings
            .iter()
            .map(|s| {
                let mut m = BTreeMap::new();
                m.insert("name".to_string(), Value::String(s.name.clone()));
                m.insert(
                    "checkout_path".to_string(),
                    Value::String(s.checkout_path.clone()),
                );
                m.insert("repo".to_string(), Value::String(s.repo.clone()));
                m.insert("required".to_string(), Value::Bool(s.required));
                m.insert(
                    "declared_by".to_string(),
                    Value::Array(
                        s.declared_by
                            .iter()
                            .map(|c| Value::String(c.clone()))
                            .collect(),
                    ),
                );
                Value::Object(m)
            })
            .collect();
        root.insert("siblings".to_string(), Value::Array(siblings_arr));

        let extensions_arr = self
            .extensions
            .iter()
            .map(|e| {
                let mut m = BTreeMap::new();
                m.insert("name".to_string(), Value::String(e.name.clone()));
                m.insert(
                    "checkout_path".to_string(),
                    Value::String(e.checkout_path.clone()),
                );
                m.insert("repo".to_string(), Value::String(e.repo.clone()));
                m.insert(
                    "wired_in_workspace".to_string(),
                    Value::Bool(e.wired_in_workspace),
                );
                m.insert(
                    "declared_by".to_string(),
                    Value::Array(
                        e.declared_by
                            .iter()
                            .map(|c| Value::String(c.clone()))
                            .collect(),
                    ),
                );
                Value::Object(m)
            })
            .collect();
        root.insert("extensions".to_string(), Value::Array(extensions_arr));

        let mut backends_obj = BTreeMap::new();
        backends_obj.insert(
            "total_methods".to_string(),
            Value::Int(self.total_backend_methods as i64),
        );
        backends_obj.insert(
            "refusing_trait_defaults".to_string(),
            Value::Array(
                self.refusing_trait_defaults
                    .iter()
                    .map(|m| Value::String(m.clone()))
                    .collect(),
            ),
        );

        let mut by_name = BTreeMap::new();
        for b in &self.backends {
            let mut bm = BTreeMap::new();
            bm.insert("crate".to_string(), Value::String(b.crate_name.clone()));
            bm.insert("implemented".to_string(), Value::Int(b.implemented as i64));
            bm.insert(
                "trait_defaults".to_string(),
                Value::Array(
                    b.trait_defaults
                        .iter()
                        .map(|m| Value::String(m.clone()))
                        .collect(),
                ),
            );
            bm.insert(
                "refusing_defaults".to_string(),
                Value::Array(
                    b.refusing_defaults
                        .iter()
                        .map(|m| Value::String(m.clone()))
                        .collect(),
                ),
            );
            by_name.insert(b.name.clone(), Value::Object(bm));
        }
        backends_obj.insert("implementations".to_string(), Value::Object(by_name));
        root.insert("backends".to_string(), Value::Object(backends_obj));

        let mut attn = BTreeMap::new();
        attn.insert(
            "metal_causal_max_head_dim".to_string(),
            Value::Int(i64::from(self.attention.metal_causal_max_head_dim)),
        );
        attn.insert(
            "metal_general_max_head_dim".to_string(),
            Value::Int(i64::from(self.attention.metal_general_max_head_dim)),
        );
        attn.insert(
            "wgpu_max_head_dim".to_string(),
            Value::Int(i64::from(self.attention.wgpu_max_head_dim)),
        );
        attn.insert(
            "gqa_training_supported".to_string(),
            Value::Bool(self.attention.gqa_training_supported),
        );
        root.insert("attention".to_string(), Value::Object(attn));

        Value::Object(root)
    }

    pub fn to_pretty_json(&self) -> String {
        self.to_json_value().to_pretty_json()
    }
}

pub fn collect(repo_root: &Path) -> Result<Capabilities, String> {
    let canonical_root = fs::canonicalize(repo_root)
        .map_err(|e| format!("failed to canonicalize {}: {e}", repo_root.display()))?;

    let metadata_json = run_cargo_metadata(&canonical_root, None)?;
    let (mut siblings, mut extensions) = parse_workspace_metadata(&metadata_json, &canonical_root)?;
    let siblings_manifest = canonical_root.join("siblings/Cargo.toml");
    if siblings_manifest.is_file() {
        let (sib_deps, sib_exts) =
            match run_cargo_metadata(&canonical_root, Some(&siblings_manifest)) {
                Ok(sib_json) => parse_workspace_metadata(&sib_json, &canonical_root)?,
                Err(_) => parse_sibling_manifests_fallback(&siblings_manifest, &canonical_root)?,
            };
        merge_sibling_deps(&mut siblings, sib_deps);
        merge_extensions(&mut extensions, sib_exts);
    }

    let core_backend_path = canonical_root.join("ojas-core/src/backend.rs");
    let core_backend_src = fs::read_to_string(&core_backend_path)
        .map_err(|e| format!("failed to read {}: {e}", core_backend_path.display()))?;
    let core_ast = syn::parse_file(&core_backend_src)
        .map_err(|e| format!("failed to parse {}: {e}", core_backend_path.display()))?;

    let macro_methods = parse_with_backend_methods(&core_ast)?;
    let (trait_methods, refusing_trait_defaults) = parse_backend_traits(&core_ast)?;

    let macro_set: BTreeSet<&str> = macro_methods.iter().map(String::as_str).collect();
    let trait_set: BTreeSet<&str> = trait_methods.iter().map(String::as_str).collect();
    if macro_set != trait_set {
        let missing_in_macro: Vec<&str> = trait_set.difference(&macro_set).copied().collect();
        let extra_in_macro: Vec<&str> = macro_set.difference(&trait_set).copied().collect();
        return Err(format!(
            "with_backend_methods! disagrees with Backend* traits: missing_in_macro={missing_in_macro:?}, extra_in_macro={extra_in_macro:?}"
        ));
    }

    let refusing_set: BTreeSet<&str> = refusing_trait_defaults.iter().map(String::as_str).collect();

    let backend_specs = [
        ("cpu", "ojas-cpu", "ojas-cpu/src/backend.rs", "CpuBackend"),
        (
            "metal",
            "ojas-metal",
            "ojas-metal/src/backend.rs",
            "MetalBackend",
        ),
        (
            "wgpu",
            "ojas-wgpu",
            "ojas-wgpu/src/backend.rs",
            "WgpuBackend",
        ),
    ];

    let mut backends = Vec::new();
    for (name, crate_name, rel_path, ty_name) in backend_specs {
        let path = canonical_root.join(rel_path);
        let src = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let ast = syn::parse_file(&src)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
        let overrides = parse_backend_impl_overrides(&ast, ty_name)?;

        for method in &overrides {
            if !macro_set.contains(method.as_str()) {
                return Err(format!(
                    "{rel_path} overrides unknown Backend method `{method}`"
                ));
            }
        }

        let trait_defaults: Vec<String> = macro_set
            .iter()
            .filter(|m| !overrides.contains(**m))
            .map(|m| (*m).to_string())
            .collect();
        let refusing_defaults: Vec<String> = trait_defaults
            .iter()
            .filter(|m| refusing_set.contains(m.as_str()))
            .cloned()
            .collect();

        backends.push(BackendCoverage {
            name: name.to_string(),
            crate_name: crate_name.to_string(),
            implemented: overrides.len(),
            trait_defaults,
            refusing_defaults,
        });
    }

    let metal_causal_max_head_dim = parse_u32_const(&core_ast, "METAL_MAX_HEAD_DIM")?;
    let metal_general_max_head_dim = parse_u32_const(&core_ast, "METAL_MAX_GENERAL_HEAD_DIM")?;

    let geometry_path = canonical_root.join("ojas-kernels/src/geometry.rs");
    let geometry_src = fs::read_to_string(&geometry_path)
        .map_err(|e| format!("failed to read {}: {e}", geometry_path.display()))?;
    let geometry_ast = syn::parse_file(&geometry_src)
        .map_err(|e| format!("failed to parse {}: {e}", geometry_path.display()))?;
    let wgpu_max_head_dim = parse_u32_const(&geometry_ast, "ATTENTION_MAX_HEAD_DIM")?;

    let spec_path = canonical_root.join("ojas-model/src/spec.rs");
    let spec_src = fs::read_to_string(&spec_path)
        .map_err(|e| format!("failed to read {}: {e}", spec_path.display()))?;
    let spec_ast = syn::parse_file(&spec_src)
        .map_err(|e| format!("failed to parse {}: {e}", spec_path.display()))?;
    let gqa_training_supported = parse_gqa_training_support(&spec_ast)?;

    Ok(Capabilities {
        schema_version: 1,
        siblings,
        extensions,
        total_backend_methods: macro_methods.len(),
        refusing_trait_defaults,
        backends,
        attention: AttentionCaps {
            metal_causal_max_head_dim,
            metal_general_max_head_dim,
            wgpu_max_head_dim,
            gqa_training_supported,
        },
    })
}

fn run_cargo_metadata(repo_root: &Path, manifest_path: Option<&Path>) -> Result<String, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let mut cmd = Command::new(cargo);
    cmd.args(["metadata", "--no-deps", "--format-version", "1"]);
    if let Some(manifest) = manifest_path {
        cmd.arg("--manifest-path").arg(manifest);
    }
    let output = cmd
        .current_dir(repo_root)
        .output()
        .map_err(|e| format!("failed to invoke `cargo metadata`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "`cargo metadata --no-deps` failed ({}): {stderr}",
            output.status
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|e| format!("`cargo metadata` output was not valid UTF-8: {e}"))
}

fn parse_sibling_manifests_fallback(
    siblings_manifest: &Path,
    repo_root: &Path,
) -> Result<(Vec<SiblingDep>, Vec<ExtensionInfo>), String> {
    let content = fs::read_to_string(siblings_manifest)
        .map_err(|e| format!("failed to read {}: {e}", siblings_manifest.display()))?;
    let sib_dir = siblings_manifest.parent().unwrap_or(repo_root);
    let norm_root = normalize_path(repo_root);

    let mut members = Vec::new();
    let mut in_members = false;
    for line in content.lines() {
        let trimmed = line.split('#').next().unwrap_or("").trim();
        if trimmed.starts_with("members") && trimmed.contains('[') {
            in_members = true;
        }
        if in_members {
            let mut rest = trimmed;
            while let Some(start) = rest.find('"') {
                let after = &rest[start + 1..];
                if let Some(end) = after.find('"') {
                    members.push(after[..end].to_string());
                    rest = &after[end + 1..];
                } else {
                    break;
                }
            }
            if trimmed.contains(']') {
                in_members = false;
            }
        }
    }

    let mut external_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut sparsl_declarers: BTreeSet<String> = BTreeSet::new();

    for member in members {
        let member_dir = normalize_path(&sib_dir.join(&member));
        let manifest_path = member_dir.join("Cargo.toml");
        let manifest = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;

        let mut pkg_name = String::new();
        let mut in_package = false;
        let mut in_deps = false;
        for line in manifest.lines() {
            let trimmed = line.split('#').next().unwrap_or("").trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                in_package = trimmed == "[package]";
                in_deps = trimmed.contains("dependencies");
                continue;
            }
            if in_package && pkg_name.is_empty() {
                if let Some(rest) = trimmed.strip_prefix("name") {
                    let rest = rest.trim();
                    if let Some(rest) = rest.strip_prefix('=') {
                        let val = rest.trim().trim_matches('"').trim_matches('\'');
                        pkg_name = val.to_string();
                    }
                }
            } else if in_deps && !pkg_name.is_empty() {
                if let Some((lhs, rhs)) = trimmed.split_once('=') {
                    let dep_name = lhs.trim().trim_matches('"').trim_matches('\'');
                    if dep_name == "sparsl" {
                        sparsl_declarers.insert(pkg_name.clone());
                    }
                    if let Some(idx) = rhs.find("path") {
                        let after_path = rhs[idx + 4..].trim_start();
                        if let Some(after_eq) = after_path.strip_prefix('=') {
                            let after_eq = after_eq.trim_start();
                            let quote = after_eq.chars().next();
                            if quote == Some('"') || quote == Some('\'') {
                                let q = quote.unwrap();
                                if let Some(end) = after_eq[1..].find(q) {
                                    let rel = &after_eq[1..1 + end];
                                    let dep_path = normalize_path(&member_dir.join(rel));
                                    if !dep_path.starts_with(&norm_root) {
                                        external_deps
                                            .entry(dep_name.to_string())
                                            .or_default()
                                            .insert(pkg_name.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut siblings = Vec::new();
    for (dep_name, declarers) in external_deps {
        let (checkout_path, repo) = known_sibling_metadata(&dep_name);
        siblings.push(SiblingDep {
            name: dep_name,
            checkout_path,
            repo,
            required: true,
            declared_by: declarers.into_iter().collect(),
        });
    }

    let extensions = vec![ExtensionInfo {
        name: "sparsl".to_string(),
        checkout_path: "code/research/sparsl".to_string(),
        repo: "github.com/bharathvbcr/sparsl".to_string(),
        wired_in_workspace: !sparsl_declarers.is_empty(),
        declared_by: sparsl_declarers.into_iter().collect(),
    }];

    Ok((siblings, extensions))
}

fn merge_sibling_deps(base: &mut Vec<SiblingDep>, extra: Vec<SiblingDep>) {
    let mut by_name: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for s in base.drain(..).chain(extra) {
        by_name.entry(s.name).or_default().extend(s.declared_by);
    }
    for (name, declarers) in by_name {
        let (checkout_path, repo) = known_sibling_metadata(&name);
        base.push(SiblingDep {
            name,
            checkout_path,
            repo,
            required: true,
            declared_by: declarers.into_iter().collect(),
        });
    }
}

fn merge_extensions(base: &mut Vec<ExtensionInfo>, extra: Vec<ExtensionInfo>) {
    let mut by_name: BTreeMap<String, ExtensionInfo> = BTreeMap::new();
    for ext in base.drain(..).chain(extra) {
        let entry = by_name.entry(ext.name.clone()).or_insert(ExtensionInfo {
            name: ext.name,
            checkout_path: ext.checkout_path,
            repo: ext.repo,
            wired_in_workspace: false,
            declared_by: Vec::new(),
        });
        let mut set: BTreeSet<String> = entry.declared_by.iter().cloned().collect();
        set.extend(ext.declared_by);
        entry.declared_by = set.into_iter().collect();
        entry.wired_in_workspace = !entry.declared_by.is_empty();
    }
    base.extend(by_name.into_values());
}

pub fn parse_workspace_metadata(
    metadata_json: &str,
    repo_root: &Path,
) -> Result<(Vec<SiblingDep>, Vec<ExtensionInfo>), String> {
    let root = json::parse(metadata_json)?;
    let packages = root
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| "cargo metadata missing `packages` array".to_string())?;

    let mut external_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut sparsl_declarers: BTreeSet<String> = BTreeSet::new();

    for pkg in packages {
        let pkg_name = pkg
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "package missing `name`".to_string())?;
        let deps = pkg
            .get("dependencies")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("package `{pkg_name}` missing `dependencies`"))?;

        for dep in deps {
            let dep_name = dep
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("dependency in `{pkg_name}` missing `name`"))?;
            if dep_name == "sparsl" {
                sparsl_declarers.insert(pkg_name.to_string());
            }
            if let Some(dep_path_str) = dep.get("path").and_then(Value::as_str) {
                let dep_path = normalize_path(Path::new(dep_path_str));
                let norm_root = normalize_path(repo_root);
                if !dep_path.starts_with(&norm_root) {
                    external_deps
                        .entry(dep_name.to_string())
                        .or_default()
                        .insert(pkg_name.to_string());
                }
            }
        }
    }

    let mut siblings = Vec::new();
    for (dep_name, declarers) in external_deps {
        let (checkout_path, repo) = known_sibling_metadata(&dep_name);
        siblings.push(SiblingDep {
            name: dep_name,
            checkout_path,
            repo,
            required: true,
            declared_by: declarers.into_iter().collect(),
        });
    }

    let extensions = vec![ExtensionInfo {
        name: "sparsl".to_string(),
        checkout_path: "code/research/sparsl".to_string(),
        repo: "github.com/bharathvbcr/sparsl".to_string(),
        wired_in_workspace: !sparsl_declarers.is_empty(),
        declared_by: sparsl_declarers.into_iter().collect(),
    }];

    Ok((siblings, extensions))
}

fn known_sibling_metadata(dep_name: &str) -> (String, String) {
    match dep_name {
        "tessl" => (
            "code/research/tessl".to_string(),
            "github.com/bharathvbcr/tessl".to_string(),
        ),
        "gusset" => (
            "code/devtools/gusset".to_string(),
            "github.com/bharathvbcr/gusset".to_string(),
        ),
        other => (
            format!("code/research/{other}"),
            format!("github.com/bharathvbcr/{other}"),
        ),
    }
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

pub fn parse_with_backend_methods(ast: &syn::File) -> Result<Vec<String>, String> {
    for item in &ast.items {
        if let Item::Macro(mac) = item {
            if mac
                .ident
                .as_ref()
                .is_some_and(|id| id == "with_backend_methods")
            {
                let mut methods = Vec::new();
                extract_macro_fn_names(mac.mac.tokens.clone(), &mut methods);
                if methods.is_empty() {
                    return Err("with_backend_methods! contained no fn entries".to_string());
                }
                return Ok(methods);
            }
        }
    }
    Err(
        "could not find `macro_rules! with_backend_methods` in ojas-core/src/backend.rs"
            .to_string(),
    )
}

fn extract_macro_fn_names(tokens: proc_macro2::TokenStream, out: &mut Vec<String>) {
    use proc_macro2::TokenTree;
    let stream: Vec<TokenTree> = tokens.into_iter().collect();
    let mut i = 0;
    while i < stream.len() {
        match &stream[i] {
            TokenTree::Ident(ident) if ident == "op" || ident == "pure" => {
                if let (Some(TokenTree::Ident(fn_kw)), Some(TokenTree::Ident(name))) =
                    (stream.get(i + 1), stream.get(i + 2))
                {
                    if fn_kw == "fn" {
                        out.push(name.to_string());
                        i += 3;
                        continue;
                    }
                }
            }
            TokenTree::Group(group) => {
                extract_macro_fn_names(group.stream(), out);
            }
            _ => {}
        }
        i += 1;
    }
}

pub fn parse_backend_traits(ast: &syn::File) -> Result<(Vec<String>, Vec<String>), String> {
    let mut all_methods = Vec::new();
    let mut refusing_defaults = BTreeSet::new();
    let mut found_traits = BTreeSet::new();

    for item in &ast.items {
        if let Item::Trait(tr) = item {
            let trait_name = tr.ident.to_string();
            if !BACKEND_TRAITS.contains(&trait_name.as_str()) {
                continue;
            }
            found_traits.insert(trait_name);
            for trait_item in &tr.items {
                if let TraitItem::Fn(func) = trait_item {
                    let name = func.sig.ident.to_string();
                    all_methods.push(name.clone());
                    if let Some(block) = &func.default {
                        if block_unconditionally_refuses(block) {
                            refusing_defaults.insert(name);
                        }
                    }
                }
            }
        }
    }

    if found_traits.len() != BACKEND_TRAITS.len() {
        return Err(format!(
            "expected traits {BACKEND_TRAITS:?}, found {found_traits:?}"
        ));
    }

    Ok((all_methods, refusing_defaults.into_iter().collect()))
}

/// Returns true when a trait default block unconditionally returns
/// `Err(unsupported_op(...))` (ignoring leading `let _ = ...;` statements).
fn block_unconditionally_refuses(block: &syn::Block) -> bool {
    let Some(last) = block.stmts.last() else {
        return false;
    };
    let expr = match last {
        Stmt::Expr(expr, _) => expr,
        _ => return false,
    };
    expr_is_err_unsupported_op(expr)
}

fn expr_is_err_unsupported_op(expr: &Expr) -> bool {
    let Expr::Call(call) = expr else {
        return false;
    };
    let is_err = matches!(
        &*call.func,
        Expr::Path(p) if p.path.segments.last().is_some_and(|s| s.ident == "Err")
    );
    if !is_err || call.args.len() != 1 {
        return false;
    }
    match &call.args[0] {
        Expr::Call(inner) => matches!(
            &*inner.func,
            Expr::Path(p) if p.path.segments.last().is_some_and(|s| s.ident == "unsupported_op")
        ),
        Expr::Struct(st) => st
            .path
            .segments
            .last()
            .is_some_and(|s| s.ident == "Unsupported"),
        _ => false,
    }
}

pub fn parse_backend_impl_overrides(
    ast: &syn::File,
    backend_ty_name: &str,
) -> Result<BTreeSet<String>, String> {
    let mut overrides = BTreeSet::new();
    let mut matched_impls = 0usize;

    for item in &ast.items {
        if let Item::Impl(imp) = item {
            let Some((_, trait_path, _)) = &imp.trait_ else {
                continue;
            };
            let Some(trait_seg) = trait_path.segments.last() else {
                continue;
            };
            if !BACKEND_TRAITS.contains(&trait_seg.ident.to_string().as_str()) {
                continue;
            }
            if !type_matches_ident(&imp.self_ty, backend_ty_name) {
                continue;
            }
            matched_impls += 1;
            for impl_item in &imp.items {
                if let ImplItem::Fn(func) = impl_item {
                    overrides.insert(func.sig.ident.to_string());
                }
            }
        }
    }

    if matched_impls == 0 {
        return Err(format!(
            "found no `impl Backend* for {backend_ty_name}` blocks"
        ));
    }
    Ok(overrides)
}

fn type_matches_ident(ty: &Type, ident: &str) -> bool {
    matches!(
        ty,
        Type::Path(tp) if tp.path.segments.last().is_some_and(|s| s.ident == ident)
    )
}

pub fn parse_u32_const(ast: &syn::File, const_name: &str) -> Result<u32, String> {
    for item in &ast.items {
        if let Item::Const(c) = item {
            if c.ident == const_name {
                if let Expr::Lit(expr_lit) = &*c.expr {
                    if let Lit::Int(lit_int) = &expr_lit.lit {
                        return lit_int
                            .base10_parse::<u32>()
                            .map_err(|e| format!("failed to parse `{const_name}` as u32: {e}"));
                    }
                }
                return Err(format!(
                    "`{const_name}` is not a simple integer literal constant"
                ));
            }
        }
    }
    Err(format!("could not find `const {const_name}`"))
}

pub fn parse_gqa_training_support(ast: &syn::File) -> Result<bool, String> {
    let mut validate_allows_gqa = false;
    let mut training_delegates_to_validate = false;

    for item in &ast.items {
        if let Item::Impl(imp) = item {
            if imp.trait_.is_some() || !type_matches_ident(&imp.self_ty, "ModelSpec") {
                continue;
            }
            for impl_item in &imp.items {
                if let ImplItem::Fn(func) = impl_item {
                    let name = func.sig.ident.to_string();
                    if name == "validate" {
                        validate_allows_gqa = block_has_gqa_divisibility_check(&func.block)
                            && !block_rejects_gqa(&func.block);
                    } else if name == "validate_for_training" {
                        training_delegates_to_validate = block_calls_self_validate(&func.block)
                            && !block_rejects_gqa(&func.block);
                    }
                }
            }
        }
    }

    Ok(validate_allows_gqa && training_delegates_to_validate)
}

fn block_has_gqa_divisibility_check(block: &syn::Block) -> bool {
    block.stmts.iter().any(|stmt| {
        let s = quote_stmt_compact(stmt);
        s.contains("n_head") && s.contains("n_kv_head") && s.contains("is_multiple_of")
    })
}

fn block_rejects_gqa(block: &syn::Block) -> bool {
    block.stmts.iter().any(|stmt| {
        let s = quote_stmt_compact(stmt);
        (s.contains("n_kv_head!=self.n_head") || s.contains("n_head!=self.n_kv_head"))
            && s.contains("Unsupported")
    })
}

fn block_calls_self_validate(block: &syn::Block) -> bool {
    block.stmts.iter().any(|stmt| {
        let s = quote_stmt_compact(stmt);
        s.contains("self.validate()")
    })
}

fn quote_stmt_compact(stmt: &Stmt) -> String {
    use quote::ToTokens;
    let ts = stmt.to_token_stream();
    let mut out = String::new();
    for ch in ts.to_string().chars() {
        if !ch.is_whitespace() {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_workspace_metadata_siblings_and_unwired_sparsl() {
        let sample = r#"{
            "packages": [
                {
                    "name": "ojas-metal",
                    "dependencies": [
                        {"name": "ojas-core", "path": "/repo/code/research/ojas/ojas-core"},
                        {"name": "tessl", "path": "/repo/code/research/tessl"}
                    ]
                },
                {
                    "name": "ojas-capi",
                    "dependencies": [
                        {"name": "gusset", "path": "/repo/code/devtools/gusset/crates/gusset"}
                    ]
                }
            ]
        }"#;
        let (siblings, extensions) =
            parse_workspace_metadata(sample, Path::new("/repo/code/research/ojas")).unwrap();
        assert_eq!(siblings.len(), 2);
        assert_eq!(siblings[0].name, "gusset");
        assert_eq!(siblings[0].checkout_path, "code/devtools/gusset");
        assert_eq!(siblings[0].declared_by, vec!["ojas-capi"]);
        assert_eq!(siblings[1].name, "tessl");
        assert_eq!(siblings[1].checkout_path, "code/research/tessl");
        assert_eq!(siblings[1].declared_by, vec!["ojas-metal"]);

        assert_eq!(extensions.len(), 1);
        assert_eq!(extensions[0].name, "sparsl");
        assert!(!extensions[0].wired_in_workspace);
        assert!(extensions[0].declared_by.is_empty());
    }

    #[test]
    fn parses_backend_macro_traits_and_overrides() {
        let core = r#"
            pub const METAL_MAX_HEAD_DIM: u32 = 512;
            pub const METAL_MAX_GENERAL_HEAD_DIM: u32 = 256;

            pub trait BackendCore {
                fn id(&self) -> usize;
                fn autocast_region(&self) -> Result<(), ()> { Ok(()) }
            }
            pub trait BackendFloat {
                fn group_norm_backward(&self) -> Result<(), ()> {
                    Err(unsupported_op(self.id(), "group_norm_backward"))
                }
            }
            pub trait BackendInt {}
            pub trait BackendModule {}

            macro_rules! with_backend_methods {
                ($cb:ident, $ctx:tt) => {
                    $cb! { $ctx
                        pure fn id(&self) -> usize;
                        op fn autocast_region(&self) -> Result<(), ()>;
                        op fn group_norm_backward(&self) -> Result<(), ()>;
                    }
                };
            }
        "#;
        let ast = syn::parse_file(core).unwrap();
        let macro_methods = parse_with_backend_methods(&ast).unwrap();
        assert_eq!(
            macro_methods,
            vec!["id", "autocast_region", "group_norm_backward"]
        );
        let (trait_methods, refusing) = parse_backend_traits(&ast).unwrap();
        assert_eq!(trait_methods.len(), 3);
        assert_eq!(refusing, vec!["group_norm_backward"]);
        assert_eq!(parse_u32_const(&ast, "METAL_MAX_HEAD_DIM").unwrap(), 512);
        assert_eq!(
            parse_u32_const(&ast, "METAL_MAX_GENERAL_HEAD_DIM").unwrap(),
            256
        );

        let impl_src = r#"
            impl BackendCore for MetalBackend {
                fn id(&self) -> usize { 1 }
            }
            impl BackendFloat for MetalBackend {}
        "#;
        let impl_ast = syn::parse_file(impl_src).unwrap();
        let overrides = parse_backend_impl_overrides(&impl_ast, "MetalBackend").unwrap();
        assert_eq!(overrides.len(), 1);
        assert!(overrides.contains("id"));
    }

    #[test]
    fn detects_gqa_training_support_and_rejection() {
        let supported = r#"
            impl ModelSpec {
                pub fn validate(&self) -> Result<(), ()> {
                    if !self.n_head.is_multiple_of(self.n_kv_head) {
                        return Err(());
                    }
                    Ok(())
                }
                pub fn validate_for_training(&self) -> Result<(), ()> {
                    self.validate()
                }
            }
        "#;
        let ast = syn::parse_file(supported).unwrap();
        assert!(parse_gqa_training_support(&ast).unwrap());

        let rejected = r#"
            impl ModelSpec {
                pub fn validate(&self) -> Result<(), ()> {
                    if !self.n_head.is_multiple_of(self.n_kv_head) {
                        return Err(());
                    }
                    Ok(())
                }
                pub fn validate_for_training(&self) -> Result<(), ()> {
                    if self.n_kv_head != self.n_head {
                        return Err(OjasError::Unsupported { op: "gqa", detail: String::new() });
                    }
                    self.validate()
                }
            }
        "#;
        let ast2 = syn::parse_file(rejected).unwrap();
        assert!(!parse_gqa_training_support(&ast2).unwrap());
    }

    #[test]
    fn json_output_is_deterministic_with_sorted_keys() {
        let caps = Capabilities {
            schema_version: 1,
            siblings: vec![],
            extensions: vec![],
            total_backend_methods: 120,
            refusing_trait_defaults: vec!["group_norm_backward".to_string()],
            backends: vec![],
            attention: AttentionCaps {
                metal_causal_max_head_dim: 512,
                metal_general_max_head_dim: 256,
                wgpu_max_head_dim: 256,
                gqa_training_supported: true,
            },
        };
        let a = caps.to_pretty_json();
        let b = caps.to_pretty_json();
        assert_eq!(a, b);
        let attention_pos = a.find("\"attention\"").unwrap();
        let backends_pos = a.find("\"backends\"").unwrap();
        let extensions_pos = a.find("\"extensions\"").unwrap();
        let schema_pos = a.find("\"schema_version\"").unwrap();
        let siblings_pos = a.find("\"siblings\"").unwrap();
        assert!(attention_pos < backends_pos);
        assert!(backends_pos < extensions_pos);
        assert!(extensions_pos < schema_pos);
        assert!(schema_pos < siblings_pos);
    }
}
