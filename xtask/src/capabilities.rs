//! Extracts workspace dependency and backend capability facts from
//! `cargo metadata --no-deps` and Rust source ASTs, producing deterministic
//! JSON for `docs/data/capabilities.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use ojas_io::{JsonObj, JsonValue};
use syn::{Expr, ImplItem, Item, Lit, Stmt, TraitItem, Type};

use crate::json;

const BACKEND_TRAITS: &[&str] = &[
    "BackendCore",
    "BackendFloat",
    "BackendInt",
    "BackendModule",
    "BackendOptim",
];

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
pub struct ExternalBackendInfo {
    pub name: String,
    pub crate_name: String,
    pub repo: String,
    pub status_note: String,
}

#[derive(Debug, PartialEq, Eq)]
pub struct AttentionCaps {
    pub metal_causal_max_head_dim: u32,
    pub metal_general_max_head_dim: u32,
    pub wgpu_max_head_dim: u32,
    pub gqa_training_supported: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct EnumInfo {
    pub non_exhaustive: bool,
    pub variants: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub schema_version: u32,
    pub siblings: Vec<SiblingDep>,
    pub extensions: Vec<ExtensionInfo>,
    pub total_backend_methods: usize,
    pub refusing_trait_defaults: Vec<String>,
    pub backends: Vec<BackendCoverage>,
    pub external_backends: Vec<ExternalBackendInfo>,
    pub attention: AttentionCaps,
    pub dtype: EnumInfo,
    pub autocast_mode: EnumInfo,
}

impl Capabilities {
    pub fn to_json_value(&self) -> JsonValue {
        let siblings_arr: Vec<JsonValue> = self
            .siblings
            .iter()
            .map(|s| {
                JsonObj::new()
                    .with("name", s.name.clone())
                    .with("checkout_path", s.checkout_path.clone())
                    .with("repo", s.repo.clone())
                    .with("required", s.required)
                    .with("declared_by", s.declared_by.clone())
                    .into()
            })
            .collect();

        let extensions_arr: Vec<JsonValue> = self
            .extensions
            .iter()
            .map(|e| {
                JsonObj::new()
                    .with("name", e.name.clone())
                    .with("checkout_path", e.checkout_path.clone())
                    .with("repo", e.repo.clone())
                    .with("wired_in_workspace", e.wired_in_workspace)
                    .with("declared_by", e.declared_by.clone())
                    .into()
            })
            .collect();

        let mut by_name = JsonObj::new();
        for b in &self.backends {
            let bm = JsonObj::new()
                .with("crate", b.crate_name.clone())
                .with("implemented", b.implemented)
                .with("trait_defaults", b.trait_defaults.clone())
                .with("refusing_defaults", b.refusing_defaults.clone());
            by_name.push(&b.name, bm);
        }

        let mut external_by_name = JsonObj::new();
        for ext in &self.external_backends {
            let em = JsonObj::new()
                .with("crate", ext.crate_name.clone())
                .with("repo", ext.repo.clone())
                .with("status_note", ext.status_note.clone());
            external_by_name.push(&ext.name, em);
        }

        let backends_obj = JsonObj::new()
            .with("total_methods", self.total_backend_methods)
            .with(
                "refusing_trait_defaults",
                self.refusing_trait_defaults.clone(),
            )
            .with("implementations", by_name)
            .with("external", external_by_name);

        let attn = JsonObj::new()
            .with(
                "metal_causal_max_head_dim",
                self.attention.metal_causal_max_head_dim,
            )
            .with(
                "metal_general_max_head_dim",
                self.attention.metal_general_max_head_dim,
            )
            .with("wgpu_max_head_dim", self.attention.wgpu_max_head_dim)
            .with(
                "gqa_training_supported",
                self.attention.gqa_training_supported,
            );

        let dtype_obj = JsonObj::new()
            .with("non_exhaustive", self.dtype.non_exhaustive)
            .with("variants", self.dtype.variants.clone());

        let autocast_mode_obj = JsonObj::new()
            .with("non_exhaustive", self.autocast_mode.non_exhaustive)
            .with("variants", self.autocast_mode.variants.clone());

        JsonObj::new()
            .with("schema_version", self.schema_version)
            .with("siblings", siblings_arr)
            .with("extensions", extensions_arr)
            .with("backends", backends_obj)
            .with("attention", attn)
            .with("dtype", dtype_obj)
            .with("autocast_mode", autocast_mode_obj)
            .into()
    }

    pub fn to_pretty_json(&self) -> String {
        json::to_pretty_json(&self.to_json_value())
    }
}

pub fn collect(repo_root: &Path) -> Result<Capabilities, String> {
    let canonical_root = fs::canonicalize(repo_root)
        .map_err(|e| format!("failed to canonicalize {}: {e}", repo_root.display()))?;

    let metadata_json = run_cargo_metadata(&canonical_root)?;
    let (siblings, extensions) = parse_workspace_metadata(&metadata_json, &canonical_root)?;

    let core_backend_path = canonical_root.join("ojas-core/src/backend.rs");
    let core_backend_src = fs::read_to_string(&core_backend_path)
        .map_err(|e| format!("failed to read {}: {e}", core_backend_path.display()))?;
    let core_ast = syn::parse_file(&core_backend_src)
        .map_err(|e| format!("failed to parse {}: {e}", core_backend_path.display()))?;

    let macro_methods = parse_with_backend_methods(&core_ast)?;
    let macro_op_methods = parse_with_backend_op_methods(&core_ast)?;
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

    let autocast_path = canonical_root.join("ojas-core/src/autocast.rs");
    let autocast_src = fs::read_to_string(&autocast_path)
        .map_err(|e| format!("failed to read {}: {e}", autocast_path.display()))?;
    let autocast_ast = syn::parse_file(&autocast_src)
        .map_err(|e| format!("failed to parse {}: {e}", autocast_path.display()))?;
    verify_autocast_dtype_boundary_policy(&macro_op_methods, &autocast_ast)?;

    let refusing_set: BTreeSet<&str> = refusing_trait_defaults.iter().map(String::as_str).collect();

    let backend_specs = [
        ("cpu", "ojas-cpu", "ojas-cpu/src/backend.rs", "CpuBackend"),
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

    let dtype_path = canonical_root.join("ojas-core/src/dtype.rs");
    let dtype_src = fs::read_to_string(&dtype_path)
        .map_err(|e| format!("failed to read {}: {e}", dtype_path.display()))?;
    let dtype_ast = syn::parse_file(&dtype_src)
        .map_err(|e| format!("failed to parse {}: {e}", dtype_path.display()))?;
    let dtype = parse_pub_enum(&dtype_ast, "DType")?;

    let autocast_path = canonical_root.join("ojas-core/src/autocast.rs");
    let autocast_src = fs::read_to_string(&autocast_path)
        .map_err(|e| format!("failed to read {}: {e}", autocast_path.display()))?;
    let autocast_ast = syn::parse_file(&autocast_src)
        .map_err(|e| format!("failed to parse {}: {e}", autocast_path.display()))?;
    let autocast_mode = parse_pub_enum(&autocast_ast, "AutocastMode")?;

    let external_backends = known_external_backends();

    Ok(Capabilities {
        schema_version: 1,
        siblings,
        extensions,
        total_backend_methods: macro_methods.len(),
        refusing_trait_defaults,
        backends,
        external_backends,
        attention: AttentionCaps {
            metal_causal_max_head_dim,
            metal_general_max_head_dim,
            wgpu_max_head_dim,
            gqa_training_supported,
        },
        dtype,
        autocast_mode,
    })
}

pub fn known_external_backends() -> Vec<ExternalBackendInfo> {
    vec![ExternalBackendInfo {
        name: "metal".to_string(),
        crate_name: "ojas-metal".to_string(),
        repo: "github.com/bharathvbcr/tessl".to_string(),
        status_note: "external backend (ojas-metal in github.com/bharathvbcr/tessl); op coverage is maintained in the tessl repository".to_string(),
    }]
}

fn run_cargo_metadata(repo_root: &Path) -> Result<String, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let output = Command::new(cargo)
        .args(["metadata", "--no-deps", "--format-version", "1"])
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

pub fn parse_workspace_metadata(
    metadata_json: &str,
    repo_root: &Path,
) -> Result<(Vec<SiblingDep>, Vec<ExtensionInfo>), String> {
    let root = ojas_io::parse_json(metadata_json).map_err(|e| e.to_string())?;
    let packages = root
        .get("packages")
        .and_then(|v| v.as_array().ok())
        .ok_or_else(|| "cargo metadata missing `packages` array".to_string())?;

    let mut external_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut sparsl_declarers: BTreeSet<String> = BTreeSet::new();

    for pkg in packages {
        let pkg_name = pkg
            .get("name")
            .and_then(|v| v.as_str().ok())
            .ok_or_else(|| "package missing `name`".to_string())?;
        let deps = pkg
            .get("dependencies")
            .and_then(|v| v.as_array().ok())
            .ok_or_else(|| format!("package `{pkg_name}` missing `dependencies`"))?;

        for dep in deps {
            let dep_name = dep
                .get("name")
                .and_then(|v| v.as_str().ok())
                .ok_or_else(|| format!("dependency in `{pkg_name}` missing `name`"))?;
            if dep_name == "sparsl" {
                sparsl_declarers.insert(pkg_name.to_string());
            }
            if let Some(dep_path_str) = dep.get("path").and_then(|v| v.as_str().ok()) {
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
    parse_with_backend_methods_filtered(ast, false)
}

pub fn parse_with_backend_op_methods(ast: &syn::File) -> Result<Vec<String>, String> {
    parse_with_backend_methods_filtered(ast, true)
}

fn parse_with_backend_methods_filtered(
    ast: &syn::File,
    ops_only: bool,
) -> Result<Vec<String>, String> {
    for item in &ast.items {
        if let Item::Macro(mac) = item {
            if mac
                .ident
                .as_ref()
                .is_some_and(|id| id == "with_backend_methods")
            {
                let mut methods = Vec::new();
                extract_macro_fn_names(mac.mac.tokens.clone(), ops_only, &mut methods);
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

fn extract_macro_fn_names(tokens: proc_macro2::TokenStream, ops_only: bool, out: &mut Vec<String>) {
    use proc_macro2::TokenTree;
    let stream: Vec<TokenTree> = tokens.into_iter().collect();
    let mut i = 0;
    while i < stream.len() {
        match &stream[i] {
            TokenTree::Ident(ident) if ident == "op" || (!ops_only && ident == "pure") => {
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
                extract_macro_fn_names(group.stream(), ops_only, out);
            }
            _ => {}
        }
        i += 1;
    }
}

pub fn verify_autocast_dtype_boundary_policy(
    op_methods: &[String],
    autocast_ast: &syn::File,
) -> Result<(), String> {
    let mut policy: BTreeMap<String, String> = BTreeMap::new();
    let mut found_const = false;

    for item in &autocast_ast.items {
        if let Item::Const(c) = item {
            if c.ident == "AUTOCAST_DTYPE_BOUNDARY_POLICY" {
                found_const = true;
                let array = match c.expr.as_ref() {
                    Expr::Reference(r) => match r.expr.as_ref() {
                        Expr::Array(a) => a,
                        _ => {
                            return Err(
                                "AUTOCAST_DTYPE_BOUNDARY_POLICY must be a slice literal `&[...]`"
                                    .to_string(),
                            );
                        }
                    },
                    _ => {
                        return Err(
                            "AUTOCAST_DTYPE_BOUNDARY_POLICY must be a slice literal `&[...]`"
                                .to_string(),
                        );
                    }
                };
                for elem in &array.elems {
                    let Expr::Tuple(tup) = elem else {
                        return Err(
                            "AUTOCAST_DTYPE_BOUNDARY_POLICY entries must be `(op, policy)` tuples"
                                .to_string(),
                        );
                    };
                    if tup.elems.len() != 2 {
                        return Err(
                            "AUTOCAST_DTYPE_BOUNDARY_POLICY entries must have 2 tuple elements"
                                .to_string(),
                        );
                    }
                    let op_name = match &tup.elems[0] {
                        Expr::Lit(syn::ExprLit {
                            lit: syn::Lit::Str(s),
                            ..
                        }) => s.value(),
                        _ => {
                            return Err(
                                "AUTOCAST_DTYPE_BOUNDARY_POLICY first tuple element must be a string literal"
                                    .to_string(),
                            );
                        }
                    };
                    let variant = match &tup.elems[1] {
                        Expr::Path(p) => p
                            .path
                            .segments
                            .last()
                            .map(|seg| seg.ident.to_string())
                            .ok_or_else(|| {
                                format!(
                                    "AUTOCAST_DTYPE_BOUNDARY_POLICY entry `{op_name}` has empty policy path"
                                )
                            })?,
                        _ => {
                            return Err(format!(
                                "AUTOCAST_DTYPE_BOUNDARY_POLICY entry `{op_name}` second element must be a path"
                            ));
                        }
                    };
                    if policy.insert(op_name.clone(), variant).is_some() {
                        return Err(format!(
                            "duplicate entry `{op_name}` in AUTOCAST_DTYPE_BOUNDARY_POLICY"
                        ));
                    }
                }
            }
        }
    }

    if !found_const {
        return Err(
            "could not find `AUTOCAST_DTYPE_BOUNDARY_POLICY` in ojas-core/src/autocast.rs"
                .to_string(),
        );
    }

    let op_set: BTreeSet<&str> = op_methods.iter().map(String::as_str).collect();
    let policy_set: BTreeSet<&str> = policy.keys().map(String::as_str).collect();
    if op_set != policy_set {
        let missing: Vec<&str> = op_set.difference(&policy_set).copied().collect();
        let extra: Vec<&str> = policy_set.difference(&op_set).copied().collect();
        return Err(format!(
            "AUTOCAST_DTYPE_BOUNDARY_POLICY disagrees with BACKEND_OP_METHODS: missing={missing:?}, extra={extra:?}"
        ));
    }

    let mut autocast_method_bodies: BTreeMap<String, String> = BTreeMap::new();
    for item in &autocast_ast.items {
        if let Item::Impl(imp) = item {
            let Some((_, ref trait_path, _)) = imp.trait_ else {
                continue;
            };
            let trait_name = trait_path
                .segments
                .last()
                .map(|s| s.ident.to_string())
                .unwrap_or_default();
            if !BACKEND_TRAITS.contains(&trait_name.as_str()) {
                continue;
            }
            let self_ty_name = match imp.self_ty.as_ref() {
                syn::Type::Path(tp) => tp
                    .path
                    .segments
                    .last()
                    .map(|s| s.ident.to_string())
                    .unwrap_or_default(),
                _ => continue,
            };
            if self_ty_name != "Autocast" {
                continue;
            }
            for impl_item in &imp.items {
                if let syn::ImplItem::Fn(func) = impl_item {
                    let name = func.sig.ident.to_string();
                    let body_tokens = quote::ToTokens::to_token_stream(&func.block).to_string();
                    autocast_method_bodies.insert(name, body_tokens);
                }
            }
        }
    }

    let mut missing_widening = Vec::new();
    for (op, variant) in &policy {
        if variant == "F32Boundary" {
            let Some(body) = autocast_method_bodies.get(op) else {
                return Err(format!(
                    "Autocast is missing Backend impl method for F32Boundary op `{op}`"
                ));
            };
            if !body.contains("ensure_f32") {
                missing_widening.push(op.as_str());
            }
        }
    }

    if !missing_widening.is_empty() {
        return Err(format!(
            "Autocast F32Boundary methods missing `ensure_f32`: {missing_widening:?}"
        ));
    }

    Ok(())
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

pub fn parse_pub_enum(ast: &syn::File, enum_name: &str) -> Result<EnumInfo, String> {
    for item in &ast.items {
        if let Item::Enum(en) = item {
            if en.ident == enum_name && matches!(en.vis, syn::Visibility::Public(_)) {
                let non_exhaustive = en
                    .attrs
                    .iter()
                    .any(|attr| attr.path().is_ident("non_exhaustive"));
                let variants: Vec<String> =
                    en.variants.iter().map(|v| v.ident.to_string()).collect();
                if variants.is_empty() {
                    return Err(format!("`pub enum {enum_name}` has no variants"));
                }
                return Ok(EnumInfo {
                    non_exhaustive,
                    variants,
                });
            }
        }
    }
    Err(format!("could not find `pub enum {enum_name}`"))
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
            pub trait BackendOptim {}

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
    fn parses_pub_enum_variants_and_non_exhaustive_attr() {
        let src = r#"
            #[derive(Clone, Copy, Debug)]
            #[non_exhaustive]
            pub enum DType {
                F32,
                Bf16,
                U8,
            }

            pub enum AutocastMode {
                Off,
                Bf16,
                F16,
                Fp8,
            }
        "#;
        let ast = syn::parse_file(src).unwrap();
        let dtype = parse_pub_enum(&ast, "DType").unwrap();
        assert!(dtype.non_exhaustive);
        assert_eq!(dtype.variants, vec!["F32", "Bf16", "U8"]);

        let mode = parse_pub_enum(&ast, "AutocastMode").unwrap();
        assert!(!mode.non_exhaustive);
        assert_eq!(mode.variants, vec!["Off", "Bf16", "F16", "Fp8"]);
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
            external_backends: known_external_backends(),
            attention: AttentionCaps {
                metal_causal_max_head_dim: 512,
                metal_general_max_head_dim: 256,
                wgpu_max_head_dim: 256,
                gqa_training_supported: true,
            },
            dtype: EnumInfo {
                non_exhaustive: true,
                variants: vec!["F32".to_string(), "Bf16".to_string()],
            },
            autocast_mode: EnumInfo {
                non_exhaustive: false,
                variants: vec!["Off".to_string(), "Bf16".to_string(), "Fp8".to_string()],
            },
        };
        let a = caps.to_pretty_json();
        let b = caps.to_pretty_json();
        assert_eq!(a, b);
        let attention_pos = a.find("\"attention\"").unwrap();
        let autocast_pos = a.find("\"autocast_mode\"").unwrap();
        let backends_pos = a.find("\"backends\"").unwrap();
        let dtype_pos = a.find("\"dtype\"").unwrap();
        let extensions_pos = a.find("\"extensions\"").unwrap();
        let schema_pos = a.find("\"schema_version\"").unwrap();
        let siblings_pos = a.find("\"siblings\"").unwrap();
        assert!(attention_pos < autocast_pos);
        assert!(autocast_pos < backends_pos);
        assert!(backends_pos < dtype_pos);
        assert!(dtype_pos < extensions_pos);
        assert!(extensions_pos < schema_pos);
        assert!(schema_pos < siblings_pos);
    }

    #[test]
    fn emits_external_backends_metadata_without_numeric_counts() {
        let caps = Capabilities {
            schema_version: 1,
            siblings: vec![],
            extensions: vec![],
            total_backend_methods: 216,
            refusing_trait_defaults: vec![],
            backends: vec![],
            external_backends: known_external_backends(),
            attention: AttentionCaps {
                metal_causal_max_head_dim: 512,
                metal_general_max_head_dim: 256,
                wgpu_max_head_dim: 256,
                gqa_training_supported: true,
            },
            dtype: EnumInfo {
                non_exhaustive: true,
                variants: vec!["F32".to_string()],
            },
            autocast_mode: EnumInfo {
                non_exhaustive: false,
                variants: vec!["Off".to_string()],
            },
        };
        let rendered = caps.to_pretty_json();
        let parsed = ojas_io::parse_json(&rendered).unwrap();
        let backends = parsed.get("backends").unwrap();
        let external = backends.get("external").unwrap();
        let metal = external.get("metal").unwrap();
        assert_eq!(metal.get("crate").unwrap().as_str().unwrap(), "ojas-metal");
        assert_eq!(
            metal.get("repo").unwrap().as_str().unwrap(),
            "github.com/bharathvbcr/tessl"
        );
        assert!(metal
            .get("status_note")
            .unwrap()
            .as_str()
            .unwrap()
            .contains("ojas-metal"));
        assert!(
            metal.get("implemented").is_none(),
            "external backends must not emit numeric implemented counts"
        );
        let external_pos = rendered.find("\"external\"").unwrap();
        let impls_pos = rendered.find("\"implementations\"").unwrap();
        assert!(external_pos < impls_pos);
    }

    #[test]
    fn verifies_autocast_f32_boundary_policy_and_detects_missing_ensure_f32() {
        let ops = vec!["abs_forward".to_string(), "linear_forward".to_string()];

        let ok_src = r#"
            pub const AUTOCAST_DTYPE_BOUNDARY_POLICY: &[(&str, AutocastDtypeBoundary)] = &[
                ("abs_forward", AutocastDtypeBoundary::F32Boundary),
                ("linear_forward", AutocastDtypeBoundary::MatmulClass),
            ];
            impl<B: Backend> BackendFloat for Autocast<B> {
                fn abs_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
                    let input = self.ensure_f32(input)?;
                    self.inner.abs_forward(&input)
                }
            }
            impl<B: Backend> BackendModule for Autocast<B> {
                fn linear_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
                    self.inner.linear_forward(a, b)
                }
            }
        "#;
        let ok_ast = syn::parse_file(ok_src).unwrap();
        verify_autocast_dtype_boundary_policy(&ops, &ok_ast).unwrap();

        let missing_widening_src = r#"
            pub const AUTOCAST_DTYPE_BOUNDARY_POLICY: &[(&str, AutocastDtypeBoundary)] = &[
                ("abs_forward", AutocastDtypeBoundary::F32Boundary),
                ("linear_forward", AutocastDtypeBoundary::MatmulClass),
            ];
            impl<B: Backend> BackendFloat for Autocast<B> {
                fn abs_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
                    self.inner.abs_forward(input)
                }
            }
        "#;
        let bad_ast = syn::parse_file(missing_widening_src).unwrap();
        let err = verify_autocast_dtype_boundary_policy(&ops, &bad_ast).unwrap_err();
        assert!(
            err.contains("abs_forward"),
            "expected error naming `abs_forward`, got: {err}"
        );
    }
}
