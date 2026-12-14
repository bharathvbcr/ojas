//! Extracts Rust documentation snippets from `site/index.html` and
//! `docs/handbook/using-ojas.md`, compiles them against the workspace crates
//! in a temporary Cargo package under `target/doc-snippets/`, and verifies
//! that the landing page hero snippet output matches `codeOutputs.rust`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use syn::Item;

const SITE_INDEX_REL: &str = "site/index.html";
const HANDBOOK_REL: &str = "docs/handbook/using-ojas.md";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeroSnippet {
    pub source: String,
    pub line: usize,
    pub code: String,
    pub expected_output: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocSnippet {
    pub source: String,
    pub line: usize,
    pub code: String,
    pub module_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedSnippet {
    pub source: String,
    pub line: usize,
    pub info: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedMarkdown {
    pub snippets: Vec<DocSnippet>,
    pub skipped: Vec<SkippedSnippet>,
}

/// Runs the full `doc-snippets --check` pipeline against `root`.
pub fn check(root: &Path) -> Result<(), String> {
    let site_path = root.join(SITE_INDEX_REL);
    let site_html = fs::read_to_string(&site_path)
        .map_err(|e| format!("failed to read {}: {e}", site_path.display()))?;
    let hero = extract_site_hero(&site_html)?;

    let handbook_path = root.join(HANDBOOK_REL);
    let handbook_md = fs::read_to_string(&handbook_path)
        .map_err(|e| format!("failed to read {}: {e}", handbook_path.display()))?;
    let markdown = extract_markdown_rust_snippets(HANDBOOK_REL, &handbook_md);

    if markdown.snippets.is_empty() {
        return Err(format!("no Rust snippets found in {HANDBOOK_REL}"));
    }

    let mut all_codes: Vec<&str> = Vec::with_capacity(markdown.snippets.len() + 1);
    all_codes.push(hero.code.as_str());
    for s in &markdown.snippets {
        all_codes.push(s.code.as_str());
    }

    let deps = discover_workspace_crates(root, &all_codes);
    let harness_dir = write_harness(root, &hero, &markdown.snippets, &deps)?;
    let manifest_path = harness_dir.join("Cargo.toml");
    let target_dir = harness_dir.join("target");

    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());

    let check_out = Command::new(&cargo)
        .arg("check")
        .arg("--manifest-path")
        .arg(&manifest_path)
        .arg("--all-targets")
        .env("CARGO_TARGET_DIR", &target_dir)
        .output()
        .map_err(|e| format!("failed to run `{cargo} check` for doc-snippets: {e}"))?;

    if !check_out.status.success() {
        let stderr = String::from_utf8_lossy(&check_out.stderr);
        let mut failing_locations = Vec::new();
        if stderr.contains("site_hero.rs") {
            failing_locations.push(format!("{}:{}", hero.source, hero.line));
        }
        for s in &markdown.snippets {
            let file_marker = format!("{}.rs", s.module_name);
            if stderr.contains(&file_marker) {
                failing_locations.push(format!("{}:{}", s.source, s.line));
            }
        }
        let loc_summary = if failing_locations.is_empty() {
            "unknown snippet location".to_string()
        } else {
            failing_locations.join(", ")
        };
        return Err(format!(
            "doc-snippets compile check failed in {loc_summary}:\n{stderr}"
        ));
    }

    let run_out = Command::new(&cargo)
        .arg("run")
        .arg("--manifest-path")
        .arg(&manifest_path)
        .arg("--bin")
        .arg("site_hero")
        .arg("--quiet")
        .env("CARGO_TARGET_DIR", &target_dir)
        .output()
        .map_err(|e| format!("failed to run `{cargo} run --bin site_hero`: {e}"))?;

    if !run_out.status.success() {
        let stderr = String::from_utf8_lossy(&run_out.stderr);
        return Err(format!(
            "hero snippet at {}:{} exited with {}:\n{stderr}",
            hero.source, hero.line, run_out.status
        ));
    }

    let actual_stdout = normalize_output(&String::from_utf8_lossy(&run_out.stdout));
    let expected_stdout = normalize_output(&hero.expected_output);
    if actual_stdout != expected_stdout {
        return Err(format!(
            "hero snippet stdout does not match codeOutputs.rust in {}:\n--- expected ---\n{}\n--- actual ---\n{}",
            hero.source, expected_stdout, actual_stdout
        ));
    }

    for skipped in &markdown.skipped {
        println!(
            "xtask doc-snippets: skipped {}:{} ({})",
            skipped.source, skipped.line, skipped.info
        );
    }
    println!(
        "xtask doc-snippets: ok (1 hero snippet compiled & stdout matched, {} handbook snippets compiled, {} skipped)",
        markdown.snippets.len(),
        markdown.skipped.len()
    );
    Ok(())
}

fn normalize_output(s: &str) -> String {
    s.replace("\r\n", "\n").trim_end_matches('\n').to_string()
}

/// Extracts `codeSnippets.rust` and `codeOutputs.rust` from `site/index.html`.
pub fn extract_site_hero(html: &str) -> Result<HeroSnippet, String> {
    let (code, line) = extract_js_object_string_field(html, "const codeSnippets", "rust")
        .map_err(|e| format!("{SITE_INDEX_REL}: failed to extract codeSnippets.rust: {e}"))?;
    let (expected_output, _) = extract_js_object_string_field(html, "const codeOutputs", "rust")
        .map_err(|e| format!("{SITE_INDEX_REL}: failed to extract codeOutputs.rust: {e}"))?;

    if code.trim().is_empty() {
        return Err(format!(
            "{SITE_INDEX_REL}:{line}: codeSnippets.rust is empty"
        ));
    }
    if expected_output.trim().is_empty() {
        return Err(format!("{SITE_INDEX_REL}: codeOutputs.rust is empty"));
    }

    Ok(HeroSnippet {
        source: SITE_INDEX_REL.to_string(),
        line,
        code,
        expected_output,
    })
}

fn extract_js_object_string_field(
    src: &str,
    obj_marker: &str,
    field: &str,
) -> Result<(String, usize), String> {
    let obj_start = src
        .find(obj_marker)
        .ok_or_else(|| format!("missing `{obj_marker}`"))?;
    let brace_rel = src[obj_start..]
        .find('{')
        .ok_or_else(|| format!("missing `{{` after `{obj_marker}`"))?;
    let body_start = obj_start + brace_rel + 1;

    // Scan top-level properties inside `{ ... }` until matching `}`.
    let bytes = src.as_bytes();
    let mut i = body_start;
    while i < bytes.len() {
        i = skip_js_ws_and_comments(src, i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'}' {
            break;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }

        // Parse property key (identifier or quoted string).
        let (key, next_i) = parse_js_key(src, i)?;
        i = skip_js_ws_and_comments(src, next_i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err(format!("expected `:` after property `{key}`"));
        }
        i = skip_js_ws_and_comments(src, i + 1);
        if i >= bytes.len() {
            return Err(format!("unexpected EOF after `{key}:`"));
        }

        let val_line = line_number_at(src, i);
        let (val, after_val) = parse_js_string_literal(src, i)?;
        if key == field {
            return Ok((val, val_line));
        }
        i = after_val;
    }

    Err(format!("property `{field}` not found in `{obj_marker}`"))
}

fn skip_js_ws_and_comments(src: &str, mut i: usize) -> usize {
    let bytes = src.as_bytes();
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            break;
        }
    }
    i
}

fn parse_js_key(src: &str, i: usize) -> Result<(String, usize), String> {
    let bytes = src.as_bytes();
    if bytes[i] == b'\'' || bytes[i] == b'"' {
        return parse_js_string_literal(src, i);
    }
    let start = i;
    let mut end = i;
    while end < bytes.len()
        && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_' || bytes[end] == b'$')
    {
        end += 1;
    }
    if end == start {
        return Err(format!(
            "expected property name at line {}",
            line_number_at(src, i)
        ));
    }
    Ok((src[start..end].to_string(), end))
}

fn parse_js_string_literal(src: &str, start: usize) -> Result<(String, usize), String> {
    let mut chars = src[start..].char_indices();
    let (_, quote) = chars
        .next()
        .ok_or_else(|| "unexpected EOF reading string literal".to_string())?;
    if quote != '\'' && quote != '"' && quote != '`' {
        return Err(format!(
            "expected JS string literal starting with quote or backtick at line {}",
            line_number_at(src, start)
        ));
    }

    let mut out = String::new();
    while let Some((rel, ch)) = chars.next() {
        if ch == quote {
            return Ok((out, start + rel + ch.len_utf8()));
        }
        if ch == '\\' {
            let (_, esc) = chars
                .next()
                .ok_or_else(|| "unterminated escape in JS string literal".to_string())?;
            match esc {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '\'' => out.push('\''),
                '"' => out.push('"'),
                '`' => out.push('`'),
                '$' => out.push('$'),
                '\n' => {}
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else {
            out.push(ch);
        }
    }
    Err(format!(
        "unterminated JS string literal starting at line {}",
        line_number_at(src, start)
    ))
}

fn line_number_at(src: &str, byte_offset: usize) -> usize {
    src[..byte_offset].bytes().filter(|&b| b == b'\n').count() + 1
}

/// Extracts fenced Rust code blocks from a markdown document.
///
/// Blocks tagged with `ignore`, `skip`, or `compile_fail` (for example
/// ```` ```rust,ignore ````) are recorded in `skipped` and excluded from
/// compilation.
pub fn extract_markdown_rust_snippets(source: &str, markdown: &str) -> ExtractedMarkdown {
    let mut snippets = Vec::new();
    let mut skipped = Vec::new();

    let lines: Vec<&str> = markdown.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if let Some((fence_char, fence_len, info)) = parse_fence_open(trimmed) {
            let start_line = i + 1;
            let mut body = Vec::new();
            i += 1;
            while i < lines.len() {
                if is_fence_close(lines[i].trim_start(), fence_char, fence_len) {
                    i += 1;
                    break;
                }
                body.push(lines[i]);
                i += 1;
            }

            let tokens: Vec<String> = info
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|t| !t.is_empty())
                .map(|t| t.to_ascii_lowercase())
                .collect();

            if let Some(lang) = tokens.first() {
                if lang == "rust" || lang == "rs" {
                    let is_skipped = tokens[1..]
                        .iter()
                        .any(|t| matches!(t.as_str(), "ignore" | "skip" | "compile_fail"));
                    if is_skipped {
                        skipped.push(SkippedSnippet {
                            source: source.to_string(),
                            line: start_line,
                            info: info.trim().to_string(),
                        });
                    } else {
                        snippets.push(DocSnippet {
                            source: source.to_string(),
                            line: start_line,
                            code: body.join("\n"),
                            module_name: format!("handbook_line_{start_line}"),
                        });
                    }
                }
            }
            continue;
        }
        i += 1;
    }

    ExtractedMarkdown { snippets, skipped }
}

fn parse_fence_open(trimmed: &str) -> Option<(char, usize, &str)> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let len = trimmed.chars().take_while(|&c| c == first).count();
    if len < 3 {
        return None;
    }
    let rest = &trimmed[len..];
    if first == '`' && rest.contains('`') {
        return None;
    }
    Some((first, len, rest))
}

fn is_fence_close(trimmed: &str, fence_char: char, min_len: usize) -> bool {
    let len = trimmed.chars().take_while(|&c| c == fence_char).count();
    len >= min_len && trimmed[len..].trim().is_empty()
}

/// Scans snippet source code for `ojas_*` crate references and maps them to
/// existing workspace crate directories under `root`.
pub fn discover_workspace_crates(root: &Path, codes: &[&str]) -> BTreeMap<String, PathBuf> {
    let mut crate_names = BTreeSet::new();
    crate_names.insert("ojas-core".to_string());

    for code in codes {
        let bytes = code.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = &code[start..i];
                if let Some(suffix) = ident.strip_prefix("ojas_") {
                    if !suffix.is_empty() {
                        crate_names.insert(format!("ojas-{}", suffix.replace('_', "-")));
                    }
                } else if ident == "ojas" {
                    crate_names.insert("ojas".to_string());
                }
            } else {
                i += 1;
            }
        }
    }

    let mut deps = BTreeMap::new();
    for name in crate_names {
        let dir = root.join(&name);
        if dir.join("Cargo.toml").is_file() {
            deps.insert(name, dir);
        }
    }
    deps
}

/// Wraps a handbook snippet in a compile-checked function body unless it
/// already defines a top-level `fn main`.
pub fn wrap_snippet(code: &str, source: &str, line: usize) -> String {
    let has_main = syn::parse_file(code)
        .map(|file| {
            file.items
                .iter()
                .any(|item| matches!(item, Item::Fn(f) if f.sig.ident == "main"))
        })
        .unwrap_or(false);

    if has_main {
        format!(
            "// Source: {source}:{line}\n#![allow(dead_code, unused_variables, unused_imports, unused_mut)]\n\n{code}\n"
        )
    } else {
        format!(
            "// Source: {source}:{line}\n#[allow(dead_code, unused_variables, unused_imports, unused_mut)]\npub fn snippet() {{\n{code}\n}}\n"
        )
    }
}

fn write_harness(
    root: &Path,
    hero: &HeroSnippet,
    snippets: &[DocSnippet],
    deps: &BTreeMap<String, PathBuf>,
) -> Result<PathBuf, String> {
    let harness_dir = root.join("target").join("doc-snippets");
    let src_dir = harness_dir.join("src");
    let bin_dir = src_dir.join("bin");

    if src_dir.exists() {
        fs::remove_dir_all(&src_dir)
            .map_err(|e| format!("failed to clean {}: {e}", src_dir.display()))?;
    }
    fs::create_dir_all(&bin_dir)
        .map_err(|e| format!("failed to create {}: {e}", bin_dir.display()))?;

    let mut manifest = String::new();
    manifest.push_str("[workspace]\n\n");
    manifest.push_str("[package]\n");
    manifest.push_str("name = \"ojas-doc-snippets\"\n");
    manifest.push_str("version = \"0.1.0\"\n");
    manifest.push_str("edition = \"2021\"\n");
    manifest.push_str("publish = false\n\n");
    manifest.push_str("[dependencies]\n");
    for (name, dir) in deps {
        let escaped = toml_escape_path(dir);
        manifest.push_str(&format!("{name} = {{ path = \"{escaped}\" }}\n"));
    }

    let ojas_core = root.join("ojas-core");
    let ojas_io = root.join("ojas-io");
    if ojas_core.join("Cargo.toml").is_file() && ojas_io.join("Cargo.toml").is_file() {
        manifest.push_str("\n[patch.crates-io]\n");
        manifest.push_str(&format!(
            "ojas-core = {{ path = \"{}\" }}\n",
            toml_escape_path(&ojas_core)
        ));
        manifest.push_str(&format!(
            "ojas-io = {{ path = \"{}\" }}\n",
            toml_escape_path(&ojas_io)
        ));
    }

    fs::write(harness_dir.join("Cargo.toml"), manifest)
        .map_err(|e| format!("failed to write harness Cargo.toml: {e}"))?;

    let mut lib_rs = String::from("// Generated by `xtask doc-snippets`.\n");
    for snippet in snippets {
        lib_rs.push_str(&format!("pub mod {};\n", snippet.module_name));
        let wrapped = wrap_snippet(&snippet.code, &snippet.source, snippet.line);
        let mod_path = src_dir.join(format!("{}.rs", snippet.module_name));
        fs::write(&mod_path, wrapped)
            .map_err(|e| format!("failed to write {}: {e}", mod_path.display()))?;
    }
    fs::write(src_dir.join("lib.rs"), lib_rs)
        .map_err(|e| format!("failed to write harness lib.rs: {e}"))?;

    let hero_src = format!("// Source: {}:{}\n{}\n", hero.source, hero.line, hero.code);
    fs::write(bin_dir.join("site_hero.rs"), hero_src)
        .map_err(|e| format!("failed to write harness site_hero.rs: {e}"))?;

    Ok(harness_dir)
}

fn toml_escape_path(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_site_hero_snippet_and_unescapes_output() {
        let html = r#"
<script>
const codeSnippets = {
  go: `package main`,
  rust: `fn main() {
    println!("hello");
}`,
};
const codeOutputs = {
  rust: 'line 1\nline 2',
};
</script>
"#;
        let hero = extract_site_hero(html).expect("hero extracted");
        assert_eq!(hero.source, SITE_INDEX_REL);
        assert_eq!(hero.line, 5);
        assert_eq!(hero.code, "fn main() {\n    println!(\"hello\");\n}");
        assert_eq!(hero.expected_output, "line 1\nline 2");
    }

    #[test]
    fn extracts_markdown_rust_blocks_and_respects_ignore() {
        let md = "\
# Title

```rust
let x = 1;
```

```rust,ignore
MetalBackend::new()
```

```go
fmt.Println(\"hi\")
```

```rust
fn main() {}
```
";
        let extracted = extract_markdown_rust_snippets("docs/test.md", md);
        assert_eq!(extracted.snippets.len(), 2);
        assert_eq!(extracted.snippets[0].line, 3);
        assert_eq!(extracted.snippets[0].code, "let x = 1;");
        assert_eq!(extracted.snippets[1].line, 15);
        assert_eq!(extracted.snippets[1].code, "fn main() {}");

        assert_eq!(extracted.skipped.len(), 1);
        assert_eq!(extracted.skipped[0].line, 7);
        assert_eq!(extracted.skipped[0].info, "rust,ignore");
    }

    #[test]
    fn wraps_statements_but_preserves_fn_main() {
        let stmts = wrap_snippet("let a = 1;", "doc.md", 10);
        assert!(stmts.contains("pub fn snippet()"));
        assert!(stmts.contains("// Source: doc.md:10"));

        let with_main = wrap_snippet("fn main() { let a = 1; }", "doc.md", 20);
        assert!(!with_main.contains("pub fn snippet()"));
        assert!(with_main.contains("fn main()"));
    }
}
