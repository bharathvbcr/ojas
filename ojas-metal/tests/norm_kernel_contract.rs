//! Static MSL contract tests for Metal normalization kernels in `ojas-metal`,
//! verifying `norm_rescale.h` registration, header inclusion, shared rescaling
//! helper delegation across all eight normalization kernels, and cross-repo
//! parity against sibling `../tessl`, plus macOS runtime parity tests against
//! `ojas-cpu`.

const OJAS_BACKEND_METAL: &str = include_str!("../kernels/ojas_backend.metal");
const GEMMA_OPS_METAL: &str = include_str!("../kernels/gemma_ops.metal");
const OJAS_VISION_METAL: &str = include_str!("../kernels/ojas_vision.metal");
const ENCODER_BWD_METAL: &str = include_str!("../kernels/encoder_bwd.metal");
const BUILD_RS: &str = include_str!("../build.rs");

const RESCALE_KERNEL_FILES: &[(&str, &str)] = &[
    ("gemma_ops.metal", GEMMA_OPS_METAL),
    ("ojas_backend.metal", OJAS_BACKEND_METAL),
    ("ojas_vision.metal", OJAS_VISION_METAL),
    ("encoder_bwd.metal", ENCODER_BWD_METAL),
];

const RESCALE_KERNEL_CONTRACTS: &[(&str, &str, &[&str])] = &[
    (
        "gemma_ops.metal",
        "ojas_l2_normalize_fwd",
        &["tessl_norm_sum_sq_serial("],
    ),
    (
        "gemma_ops.metal",
        "ojas_l2_normalize_bwd",
        &["tessl_norm_sum_sq_serial("],
    ),
    (
        "ojas_backend.metal",
        "ojas_ln_fwd",
        &["tessl_norm_ln_stats_serial("],
    ),
    (
        "ojas_backend.metal",
        "ojas_gated_rms_fwd",
        &["tessl_norm_rms_rstd_serial("],
    ),
    (
        "ojas_backend.metal",
        "ojas_gated_rms_bwd_part",
        &["tessl_norm_rms_rstd_serial("],
    ),
    (
        "ojas_vision.metal",
        "ojas_bn_stats",
        &[
            "tessl_norm_needs_rescale(",
            "tessl_norm_tg_tree_sum(",
            "tessl_norm_tg_tree_max(",
            "tessl_norm_bn_finalize(",
        ],
    ),
    (
        "encoder_bwd.metal",
        "ojas_ln_bwd_rows",
        &[
            "tessl_norm_needs_rescale(",
            "tessl_norm_tg_tree_max_f4(",
            "tessl_norm_rstd_rescaled(",
        ],
    ),
    (
        "encoder_bwd.metal",
        "ojas_cln_bwd_pos",
        &["tessl_norm_needs_rescale(", "tessl_norm_rstd_rescaled("],
    ),
];

/// Strip `//` line comments and `/* ... */` block comments so contract checks
/// inspect only active MSL tokens.
fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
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
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

/// Extract `(params, body)` for a function definition matching `marker`.
fn extract_fn<'a>(clean_msl: &'a str, marker: &str) -> Option<(&'a str, &'a str)> {
    let start = clean_msl.find(marker)?;
    let after_marker = &clean_msl[start + marker.len()..];
    let open_paren = after_marker.find('(')?;
    let mut depth = 0usize;
    let mut close_paren = None;
    for (idx, ch) in after_marker[open_paren..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close_paren = Some(open_paren + idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_paren = close_paren?;
    let params = &after_marker[open_paren + 1..close_paren];
    let after_params = &after_marker[close_paren + 1..];
    let open_brace = after_params.find('{')?;
    let mut bdepth = 0usize;
    let mut close_brace = None;
    for (idx, ch) in after_params[open_brace..].char_indices() {
        match ch {
            '{' => bdepth += 1,
            '}' => {
                bdepth -= 1;
                if bdepth == 0 {
                    close_brace = Some(open_brace + idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_brace = close_brace?;
    let body = &after_params[open_brace + 1..close_brace];
    Some((params, body))
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn validate_norm_rescale_contract(files: &[(&str, &str)], build_rs: &str) -> Result<(), String> {
    if !build_rs.contains("\"norm_rescale.h\"") {
        return Err("build.rs SHARED_HEADERS missing \"norm_rescale.h\"".to_string());
    }
    for &(file_name, src) in files {
        let clean = strip_comments(src);
        if !clean.contains("#include \"norm_rescale.h\"") {
            return Err(format!("{file_name} missing `#include \"norm_rescale.h\"`"));
        }
    }
    for &(file_name, kernel, required_calls) in RESCALE_KERNEL_CONTRACTS {
        let (_, src) = files
            .iter()
            .find(|&&(name, _)| name == file_name)
            .ok_or_else(|| format!("missing shader source `{file_name}`"))?;
        let clean = strip_comments(src);
        let marker = format!("kernel void {kernel}");
        let (_, body) = extract_fn(&clean, &marker)
            .ok_or_else(|| format!("missing kernel `{kernel}` in `{file_name}`"))?;
        for &call in required_calls {
            if !body.contains(call) {
                return Err(format!(
                    "kernel `{kernel}` in `{file_name}` missing shared `norm_rescale.h` call `{call}`"
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn norm_rescale_header_is_included_registered_and_used_by_all_norm_kernels() {
    if let Err(e) = validate_norm_rescale_contract(RESCALE_KERNEL_FILES, BUILD_RS) {
        panic!("Metal norm_rescale.h contract violated: {e}");
    }
    let sibling_header =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tessl/kernels/norm_rescale.h");
    if sibling_header.is_file() {
        let header_src = std::fs::read_to_string(&sibling_header)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", sibling_header.display()));
        assert!(
            header_src.contains("TESSL_NORM_RESCALE_H"),
            "canonical header at {} missing TESSL_NORM_RESCALE_H guard",
            sibling_header.display()
        );
    }
}

#[test]
fn contract_fails_if_any_norm_kernel_drops_norm_rescale_header_or_helper() {
    let mutated_build = BUILD_RS.replace("\"norm_rescale.h\"", "\"removed.h\"");
    let err = validate_norm_rescale_contract(RESCALE_KERNEL_FILES, &mutated_build)
        .expect_err("dropping norm_rescale.h from build.rs must fail");
    assert!(err.contains("norm_rescale.h"), "got: {err}");

    for &(target_file, target_src) in RESCALE_KERNEL_FILES {
        let mutated_src = target_src.replace("#include \"norm_rescale.h\"", "");
        let mutated_files: Vec<(&str, &str)> = RESCALE_KERNEL_FILES
            .iter()
            .map(|&(name, src)| {
                if name == target_file {
                    (name, mutated_src.as_str())
                } else {
                    (name, src)
                }
            })
            .collect();
        let err = validate_norm_rescale_contract(&mutated_files, BUILD_RS).expect_err(&format!(
            "dropping norm_rescale.h include from {target_file} must fail"
        ));
        assert!(err.contains(target_file), "got: {err}");
    }

    for &(target_file, kernel, required_calls) in RESCALE_KERNEL_CONTRACTS {
        let (_, target_src) = RESCALE_KERNEL_FILES
            .iter()
            .find(|&&(name, _)| name == target_file)
            .unwrap();
        let marker = format!("kernel void {kernel}");
        let start = target_src.find(&marker).unwrap();
        let end = target_src[start + marker.len()..]
            .find("\nkernel void ")
            .map_or(target_src.len(), |off| start + marker.len() + off);
        let section = &target_src[start..end];
        let call = required_calls[0];
        let replaced = section.replace(call, "unscaled_removed(");
        assert_ne!(section, replaced, "`{kernel}` had no `{call}`");
        let mut mutated_src = String::with_capacity(target_src.len());
        mutated_src.push_str(&target_src[..start]);
        mutated_src.push_str(&replaced);
        mutated_src.push_str(&target_src[end..]);
        let mutated_files: Vec<(&str, &str)> = RESCALE_KERNEL_FILES
            .iter()
            .map(|&(name, src)| {
                if name == target_file {
                    (name, mutated_src.as_str())
                } else {
                    (name, src)
                }
            })
            .collect();
        let err = validate_norm_rescale_contract(&mutated_files, BUILD_RS)
            .expect_err(&format!("dropping `{call}` from `{kernel}` must fail"));
        assert!(
            err.contains(kernel),
            "expected `{kernel}` in error, got: {err}"
        );
    }
}

#[test]
fn norm_kernels_do_not_drift_against_sibling_tessl_checkout() {
    let sibling_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tessl");
    let sibling_header = sibling_root.join("kernels/norm_rescale.h");
    let sibling_kernels = sibling_root.join("ojas-metal/kernels");
    // CI checks out sibling `tessl` at `main`, which may predate the companion
    // PR that introduces `kernels/norm_rescale.h`. Enforce zero kernel drift
    // whenever the sibling checkout carries `norm_rescale.h`.
    if !sibling_header.is_file() || !sibling_kernels.is_dir() {
        return;
    }
    for &(file_name, kernel, _) in RESCALE_KERNEL_CONTRACTS {
        let (_, local_src) = RESCALE_KERNEL_FILES
            .iter()
            .find(|&&(name, _)| name == file_name)
            .unwrap();
        let sibling_path = sibling_kernels.join(file_name);
        let sibling_src = std::fs::read_to_string(&sibling_path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", sibling_path.display()));
        let marker = format!("kernel void {kernel}");
        let local_clean = strip_comments(local_src);
        let sibling_clean = strip_comments(&sibling_src);
        let (lp, lb) = extract_fn(&local_clean, &marker)
            .unwrap_or_else(|| panic!("missing `{kernel}` in local `{file_name}`"));
        let (sp, sb) = extract_fn(&sibling_clean, &marker)
            .unwrap_or_else(|| panic!("missing `{kernel}` in sibling `{file_name}`"));
        assert_eq!(
            normalize_ws(lp),
            normalize_ws(sp),
            "parameter drift in `{kernel}` (`{file_name}`) between ojas and tessl"
        );
        assert_eq!(
            normalize_ws(lb),
            normalize_ws(sb),
            "body drift in `{kernel}` (`{file_name}`) between ojas and tessl"
        );
    }
}

#[cfg(target_os = "macos")]
mod common;

#[cfg(target_os = "macos")]
mod runtime {
    use super::common::{cpu, deferred, host, metal, ok, same_tensor, up};
    use ojas_core::{BackendCore, BackendModule, OjasError};

    const EPS: f32 = 1e-5;

    #[test]
    fn norm_rescale_l2_overflow_underflow_and_nonfinite_parity() {
        let (m, c) = (metal(), cpu());
        const L2_EPS: f32 = 1e-12;

        let x_ov = host(&[2.0e19, 0.0], &[1, 2]);
        let g_ov = host(&[0.0, 1.0], &[1, 2]);
        let (dx_ov, dg_ov) = (up(&m, &x_ov), up(&m, &g_ov));
        let want_fwd = ok("cpu l2 fwd ov", c.l2_normalize_forward(&x_ov, L2_EPS));
        let want_bwd = ok(
            "cpu l2 bwd ov",
            c.l2_normalize_backward(&x_ov, &g_ov, L2_EPS),
        );
        for bf16 in [false, true] {
            m.set_bf16_accumulation(bf16);
            let got_fwd = ok("metal l2 fwd ov", m.l2_normalize_forward(&dx_ov, L2_EPS));
            let got_bwd = ok(
                "metal l2 bwd ov",
                m.l2_normalize_backward(&dx_ov, &dg_ov, L2_EPS),
            );
            ok("sync", m.sync());
            let rtol = if bf16 { 2e-2 } else { 1e-4 };
            same_tensor("l2 fwd ov", &got_fwd, &want_fwd, 1e-5, rtol);
            same_tensor("l2 bwd ov", &got_bwd, &want_bwd, 1e-24, rtol);
        }

        let x_uf = host(&[1.0e-24, 0.0], &[1, 2]);
        let g_uf = host(&[0.0, 1.0], &[1, 2]);
        let (dx_uf, dg_uf) = (up(&m, &x_uf), up(&m, &g_uf));
        for eps in [1e-12f32, 1e-30f32] {
            let want_bwd_uf = ok("cpu l2 bwd uf", c.l2_normalize_backward(&x_uf, &g_uf, eps));
            for bf16 in [false, true] {
                m.set_bf16_accumulation(bf16);
                match m.l2_normalize_backward(&dx_uf, &dg_uf, eps) {
                    Ok(got) => {
                        ok("sync", m.sync());
                        let rtol = if bf16 { 2e-2 } else { 1e-4 };
                        same_tensor("l2 bwd uf", &got, &want_bwd_uf, 1.0, rtol);
                    }
                    Err(OjasError::Unsupported { .. }) if eps != L2_EPS => {}
                    Err(e) => panic!("unexpected l2_normalize_backward error for eps={eps}: {e:?}"),
                }
            }
        }

        let x_nan = up(&m, &host(&[f32::NAN, 1.0], &[1, 2]));
        m.set_bf16_accumulation(true);
        let r = m.l2_normalize_forward(&x_nan, L2_EPS);
        deferred(&m, "l2 fwd nan", r, "l2_normalize_forward");
        let r = m.l2_normalize_backward(&x_nan, &dg_ov, L2_EPS);
        deferred(&m, "l2 bwd nan", r, "l2_normalize_backward");
        m.set_bf16_accumulation(false);
    }

    #[test]
    fn norm_rescale_ln_and_gated_rms_overflow_parity() {
        let (m, c) = (metal(), cpu());
        let x = host(&[2.0e19, -2.0e19], &[1, 2]);
        let w = host(&[1.0, 1.0], &[2]);
        let b = host(&[3.0, 3.0], &[2]);
        let z = host(&[0.5, -0.5], &[1, 2]);
        let gy = host(&[1.0, -0.5], &[1, 2]);
        let (dx, dw, db, dz, dgy) = (up(&m, &x), up(&m, &w), up(&m, &b), up(&m, &z), up(&m, &gy));

        let want_ln = ok("cpu ln fwd ov", c.layer_norm_forward(&x, &w, &b, EPS));
        let want_grms = ok("cpu grms fwd ov", c.gated_rms_norm_forward(&x, &z, &w, EPS));
        let want_grms_bwd = ok(
            "cpu grms bwd ov",
            c.gated_rms_norm_backward(&x, &z, &w, &gy, EPS),
        );

        for bf16 in [false, true] {
            m.set_bf16_accumulation(bf16);
            let rtol = if bf16 { 2e-2 } else { 1e-4 };
            let got_ln = ok("metal ln fwd ov", m.layer_norm_forward(&dx, &dw, &db, EPS));
            let got_grms = ok(
                "metal grms fwd ov",
                m.gated_rms_norm_forward(&dx, &dz, &dw, EPS),
            );
            let got_grms_bwd = ok(
                "metal grms bwd ov",
                m.gated_rms_norm_backward(&dx, &dz, &dw, &dgy, EPS),
            );
            ok("sync", m.sync());
            same_tensor("ln fwd ov", &got_ln, &want_ln, 1e-4, rtol);
            same_tensor("grms fwd ov", &got_grms, &want_grms, 1e-4, rtol);
            same_tensor(
                "grms bwd dx ov",
                &got_grms_bwd.input,
                &want_grms_bwd.input,
                1e-24,
                rtol,
            );
            same_tensor(
                "grms bwd dz ov",
                &got_grms_bwd.gate,
                &want_grms_bwd.gate,
                1e-4,
                rtol,
            );
            same_tensor(
                "grms bwd dw ov",
                &got_grms_bwd.weight,
                &want_grms_bwd.weight,
                1e-4,
                rtol,
            );
        }

        let x_nan = up(&m, &host(&[2.0e19, f32::NAN], &[1, 2]));
        m.set_bf16_accumulation(true);
        let r = m.layer_norm_forward(&x_nan, &dw, &db, EPS);
        deferred(&m, "ln fwd nan", r, "layer_norm_forward");
        let r = m.gated_rms_norm_forward(&x_nan, &dz, &dw, EPS);
        deferred(&m, "grms fwd nan", r, "gated_rms_norm_forward");
        m.set_bf16_accumulation(false);
    }

    #[test]
    fn norm_rescale_batch_norm_large_finite_parity() {
        let (m, c) = (metal(), cpu());
        let data: Vec<f32> = (0..16)
            .map(|i| if i % 2 == 0 { 1.0e19 } else { -1.0e19 })
            .collect();
        let x = host(&data, &[2, 1, 2, 4]);
        let w = host(&[1.0], &[1]);
        let b = host(&[0.5], &[1]);
        let rm = host(&[0.0], &[1]);
        let rv = host(&[1.0], &[1]);
        let (dx, dw, db, drm, drv) = (up(&m, &x), up(&m, &w), up(&m, &b), up(&m, &rm), up(&m, &rv));

        let want = ok(
            "cpu bn large",
            c.batch_norm_forward(&x, &w, &b, &rm, &rv, true, 0.1, EPS),
        );
        let got = ok(
            "metal bn large",
            m.batch_norm_forward(&dx, &dw, &db, &drm, &drv, true, 0.1, EPS),
        );
        ok("sync", m.sync());
        same_tensor("bn output", &got.output, &want.output, 1e-4, 1e-4);
        same_tensor(
            "bn saved_mean",
            &got.saved_mean,
            &want.saved_mean,
            1e-4,
            1e-4,
        );
        same_tensor(
            "bn saved_invstd",
            &got.saved_invstd,
            &want.saved_invstd,
            1e-24,
            1e-4,
        );
        let (gr, wr) = (
            got.running.as_ref().unwrap(),
            want.running.as_ref().unwrap(),
        );
        same_tensor("bn running mean", &gr.mean, &wr.mean, 1e-4, 1e-4);
        same_tensor("bn running var", &gr.var, &wr.var, 1e33, 1e-4);

        let mut nan_data = data;
        nan_data[3] = f32::NAN;
        let dx_nan = up(&m, &host(&nan_data, &[2, 1, 2, 4]));
        let r = m.batch_norm_forward(&dx_nan, &dw, &db, &drm, &drv, true, 0.1, EPS);
        deferred(&m, "bn nan", r, "batch_norm_forward");
    }

    #[test]
    fn norm_rescale_ln_and_cln_bwd_overflow_parity() {
        let (m, c) = (metal(), cpu());
        let x_ln = host(&[2.0e19, -2.0e19, 1.0e19, -1.0e19], &[1, 4]);
        let w = host(&[1.0, 1.5, 0.5, 2.0], &[4]);
        let b = host(&[0.0, 0.0, 0.0, 0.0], &[4]);
        let gy_ln = host(&[1.0, -0.5, 2.0, 0.25], &[1, 4]);
        let (dx_ln, dw, db, dgy_ln) = (up(&m, &x_ln), up(&m, &w), up(&m, &b), up(&m, &gy_ln));

        let want_ln = ok(
            "cpu ln bwd ov",
            c.layer_norm_backward(&x_ln, &w, &b, &gy_ln, EPS),
        );
        let x_cln = host(&[2.0e19, -2.0e19, 1.0e19, -1.0e19], &[1, 4, 1]);
        let gy_cln = host(&[1.0, -0.5, 2.0, 0.25], &[1, 4, 1]);
        let (dx_cln, dgy_cln) = (up(&m, &x_cln), up(&m, &gy_cln));
        let want_cln = ok(
            "cpu cln bwd ov",
            c.channel_layer_norm_backward(&x_cln, &w, &b, &gy_cln, EPS),
        );

        for bf16 in [false, true] {
            m.set_bf16_accumulation(bf16);
            let rtol = if bf16 { 2e-2 } else { 1e-4 };
            let got_ln = ok(
                "metal ln bwd ov",
                m.layer_norm_backward(&dx_ln, &dw, &db, &dgy_ln, EPS),
            );
            let got_cln = ok(
                "metal cln bwd ov",
                m.channel_layer_norm_backward(&dx_cln, &dw, &db, &dgy_cln, EPS),
            );
            ok("sync", m.sync());
            same_tensor("ln bwd dx ov", &got_ln.input, &want_ln.input, 1e-24, rtol);
            same_tensor("ln bwd dw ov", &got_ln.weight, &want_ln.weight, 1e-4, rtol);
            same_tensor("ln bwd db ov", &got_ln.bias, &want_ln.bias, 1e-4, rtol);
            same_tensor(
                "cln bwd dx ov",
                &got_cln.input,
                &want_cln.input,
                1e-24,
                rtol,
            );
            same_tensor(
                "cln bwd dw ov",
                &got_cln.weight,
                &want_cln.weight,
                1e-4,
                rtol,
            );
            same_tensor("cln bwd db ov", &got_cln.bias, &want_cln.bias, 1e-4, rtol);
        }

        let x_nan = up(&m, &host(&[2.0e19, f32::NAN, 1.0e19, -1.0e19], &[1, 4]));
        m.set_bf16_accumulation(false);
        let r = m.layer_norm_backward(&x_nan, &dw, &db, &dgy_ln, EPS);
        deferred(&m, "ln bwd nan", r, "layer_norm_backward");
    }
}
