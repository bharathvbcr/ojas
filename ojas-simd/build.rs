//! Optional CBLAS library discovery when the `cblas` feature is enabled.
//!
//! When `cblas` is not enabled, this build script does nothing so default
//! builds have zero external C library dependencies.

fn main() {
    println!("cargo:rerun-if-env-changed=OJAS_CBLAS_LIB");
    println!("cargo:rerun-if-env-changed=OJAS_CBLAS_LIB_DIR");

    if std::env::var_os("CARGO_FEATURE_CBLAS").is_none() {
        return;
    }

    if let Ok(dir) = std::env::var("OJAS_CBLAS_LIB_DIR") {
        if !dir.is_empty() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }
    if let Ok(lib) = std::env::var("OJAS_CBLAS_LIB") {
        if !lib.is_empty() {
            println!("cargo:rustc-link-lib={lib}");
            return;
        }
    }

    // Probe pkg-config first for OpenBLAS / BLIS / CBLAS / BLAS.
    for pkg in ["openblas", "blis", "cblas", "blas"] {
        if try_pkg_config(pkg) {
            return;
        }
    }

    // Probe standard Unix library directories for unversioned or versioned
    // CBLAS shared libraries (preferring OpenBLAS / BLIS / cblas / blas).
    let dirs = [
        "/usr/local/lib",
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
    ];
    let unversioned = ["openblas", "blis", "cblas", "blas"];
    for dir in dirs {
        for lib in unversioned {
            let so = format!("{dir}/lib{lib}.so");
            let dylib = format!("{dir}/lib{lib}.dylib");
            if std::path::Path::new(&so).exists() || std::path::Path::new(&dylib).exists() {
                println!("cargo:rustc-link-search=native={dir}");
                println!("cargo:rustc-link-lib=dylib={lib}");
                return;
            }
        }
    }
    let versioned = [
        "libopenblas.so.0",
        "libopenblas.so.3",
        "libblis.so.4",
        "libcblas.so.3",
        "libblas.so.3",
    ];
    for dir in dirs {
        for name in versioned {
            let path = format!("{dir}/{name}");
            if std::path::Path::new(&path).exists() {
                println!("cargo:rustc-link-search=native={dir}");
                println!("cargo:rustc-link-lib=dylib:+verbatim={name}");
                return;
            }
        }
    }

    // Final fallback: let the system linker resolve `-lblas`.
    println!("cargo:rustc-link-lib=blas");
}

fn try_pkg_config(pkg: &str) -> bool {
    let Ok(output) = std::process::Command::new("pkg-config")
        .args(["--libs", pkg])
        .output()
    else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let Ok(flags) = String::from_utf8(output.stdout) else {
        return false;
    };
    let mut linked = false;
    for token in flags.split_whitespace() {
        if let Some(dir) = token.strip_prefix("-L") {
            if !dir.is_empty() {
                println!("cargo:rustc-link-search=native={dir}");
            }
        } else if let Some(lib) = token.strip_prefix("-l") {
            if !lib.is_empty() {
                println!("cargo:rustc-link-lib={lib}");
                linked = true;
            }
        }
    }
    linked
}
