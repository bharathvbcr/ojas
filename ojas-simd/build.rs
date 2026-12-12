//! Link directives for the optional `cblas` feature on non-macOS targets.
//!
//! Default builds (without `--features cblas`) emit no link directives and
//! require no external C libraries.
//!
//! When `--features cblas` is enabled off macOS, links `openblas` by default.
//! Set `OJAS_CBLAS_LIB` (comma-separated library names, e.g. `mkl_rt` or
//! `blis`) and optionally `OJAS_CBLAS_LIB_DIR` to link another CBLAS provider.

fn main() {
    println!("cargo:rerun-if-env-changed=OJAS_CBLAS_LIB");
    println!("cargo:rerun-if-env-changed=OJAS_CBLAS_LIB_DIR");

    let cblas = std::env::var_os("CARGO_FEATURE_CBLAS").is_some();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if !cblas || target_os == "macos" {
        return;
    }

    if let Ok(dir) = std::env::var("OJAS_CBLAS_LIB_DIR") {
        let dir = dir.trim();
        if !dir.is_empty() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }

    let libs = std::env::var("OJAS_CBLAS_LIB").unwrap_or_else(|_| "openblas".to_string());
    for lib in libs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        println!("cargo:rustc-link-lib={lib}");
    }
}
