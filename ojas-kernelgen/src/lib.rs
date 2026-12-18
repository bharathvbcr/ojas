//! Shared declarative GPU kernel codegen for `ojas` and `ojas-cuda`.
//!
//! Defines a typed expression IR (`ir`) for pointwise, broadcast, and deterministic
//! reduction kernels, declarative op specs (`specs`), and four deterministic emitters:
//! - WGSL (`emit_wgsl`) for `ojas-wgpu`
//! - MSL (`emit_msl`) for `ojas-metal`
//! - Strict `#include`-free CUDA C (`emit_cuda`) for `ojas-cuda`
//! - Rust host mirrors (`emit_rust`) for bit-exact validation (`generated_host`)

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod emit_cuda;
pub mod emit_msl;
pub mod emit_rust;
pub mod emit_wgsl;
/// Generated Rust host-mirror kernels emitted by [`emit_rust()`] for bit-exact validation.
#[rustfmt::skip]
pub mod generated_host;
pub mod ir;
pub mod specs;

pub use emit_cuda::{cuda_entry_names, emit_cuda};
pub use emit_msl::emit_msl;
pub use emit_rust::emit_rust;
pub use emit_wgsl::emit_wgsl;
pub use specs::{all_specs, cuda_extended_specs, shared_specs};

/// Emit the WGSL shader for all WGSL-targeted specs.
pub fn generate_wgsl() -> String {
    emit_wgsl(&all_specs())
}

/// Emit the MSL shader for all MSL-targeted specs.
pub fn generate_msl() -> String {
    emit_msl(&all_specs())
}

/// Emit the `#include`-free CUDA C source for all CUDA-targeted specs.
pub fn generate_cuda() -> String {
    emit_cuda(&all_specs())
}

/// Emit the Rust host-mirror module for all Rust-targeted specs.
pub fn generate_rust_host() -> String {
    emit_rust(&all_specs())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use ojas_core::{mix_seed_stream, BackendFloat, BackendModule, Budget, Tensor};
    use ojas_cpu::CpuBackend;

    use super::*;

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn generated_artifacts_in_ojas_are_fresh() {
        let root = workspace_root();
        let wgsl_path = root.join("ojas-kernels/src/wgsl/generated_math.wgsl");
        let msl_path = root.join("ojas-metal/kernels/generated_math.metal");
        let host_path = root.join("ojas-kernelgen/src/generated_host.rs");

        let wgsl_disk = std::fs::read_to_string(&wgsl_path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", wgsl_path.display()));
        assert_eq!(
            wgsl_disk,
            generate_wgsl(),
            "ojas-kernels/src/wgsl/generated_math.wgsl is stale; run `cargo run -p ojas-kernelgen -- --write`"
        );

        let msl_disk = std::fs::read_to_string(&msl_path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", msl_path.display()));
        assert_eq!(
            msl_disk,
            generate_msl(),
            "ojas-metal/kernels/generated_math.metal is stale; run `cargo run -p ojas-kernelgen -- --write`"
        );

        let host_disk = std::fs::read_to_string(&host_path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", host_path.display()));
        assert_eq!(
            host_disk,
            generate_rust_host(),
            "ojas-kernelgen/src/generated_host.rs is stale; run `cargo run -p ojas-kernelgen -- --write`"
        );
    }

    const FORBIDDEN_CUDA_TOKENS: &[&str] = &[
        "\0",
        "#include",
        "atomic",
        "atomicAdd",
        "__expf",
        "__logf",
        "__sinf",
        "__cosf",
        "__fdividef",
        "rsqrtf",
        "expf(",
        "logf(",
        "powf(",
        "tanhf(",
        "erff(",
    ];

    fn lint_cuda_source(cu: &str) -> Result<(), String> {
        for &forbidden in FORBIDDEN_CUDA_TOKENS {
            if cu.contains(forbidden) {
                return Err(format!(
                    "generated CUDA C contains forbidden token `{forbidden}`"
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_output_is_include_free_and_lint_clean() {
        let cu = generate_cuda();
        lint_cuda_source(&cu).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            cu.contains("qd_exp("),
            "generated CUDA C must use qd_exp from act_prelude!()"
        );
        assert!(
            cu.contains("qd_log("),
            "generated CUDA C must use qd_log from act_prelude!()"
        );
        for required in [
            "QD_GEN_EXP2_J256_HI",
            "QD_GEN_EXP2_J256_LO",
            "qd_gen_exp_in_range_f64(",
            "qd_gen_ln_wide(",
            "qd_gen_pow(",
            "qd_gen_tanh(",
            "qd_gen_erf(",
            "qd_gen_gelu_tanh_bwd_scalar(",
        ] {
            assert!(
                cu.contains(required),
                "generated CUDA C must contain `{required}`"
            );
        }
        let entries = cuda_entry_names(&all_specs());
        assert!(
            entries.len() >= 38,
            "expected >= 38 CUDA entries, got {}",
            entries.len()
        );
        for entry in &entries {
            assert!(
                cu.contains(&format!("void {entry}(")),
                "missing CUDA entry `{entry}`"
            );
        }
    }

    #[test]
    fn cuda_lint_rejects_libdevice_math_tokens() {
        let clean = generate_cuda();
        assert!(lint_cuda_source(&clean).is_ok());
        for bad in ["expf(", "logf(", "powf(", "tanhf(", "erff("] {
            let poisoned = format!("{clean}\n// {bad}x)");
            let err =
                lint_cuda_source(&poisoned).expect_err(&format!("CUDA lint must reject `{bad}`"));
            assert!(
                err.contains(bad),
                "expected error mentioning `{bad}`, got: {err}"
            );
        }
    }

    #[test]
    fn host_mirrors_match_cpu_backend_for_all_20_shared_ops() {
        let budget = Budget::new(16 * 1024 * 1024);
        let cpu = CpuBackend::new(budget.clone());

        let a_data = vec![-2.5f32, -0.5, 0.25, 1.0, 2.0, 3.5, 4.0, 0.75];
        let b_data = vec![1.5f32, -1.25, 0.5, 2.0, -0.75, 1.25, 2.5, 0.5];
        let pos_data = vec![0.25f32, 0.5, 1.0, 1.5, 2.0, 3.5, 4.0, 9.0];
        let g_data = vec![0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];

        let a = Tensor::from_f32(&a_data, &[2, 4], &budget).unwrap();
        let b = Tensor::from_f32(&b_data, &[2, 4], &budget).unwrap();
        let pos = Tensor::from_f32(&pos_data, &[2, 4], &budget).unwrap();
        let g = Tensor::from_f32(&g_data, &[2, 4], &budget).unwrap();

        let assert_close = |name: &str, got: &[f32], want: &[f32], tol: f32| {
            assert_eq!(got.len(), want.len(), "{name}: length mismatch");
            for (i, (&x, &y)) in got.iter().zip(want).enumerate() {
                assert!(
                    (x - y).abs() <= tol,
                    "{name}[{i}]: got {x}, want {y} (diff {}, tol {tol})",
                    (x - y).abs()
                );
            }
        };

        // sub
        let mut out = vec![0.0; 8];
        assert!(!generated_host::host_sub_fwd(&a_data, &b_data, &mut out));
        assert_close(
            "sub_fwd",
            &out,
            &cpu.sub_forward(&a, &b).unwrap().to_f32_vec().unwrap(),
            0.0,
        );

        let (mut ga, mut gb) = (vec![0.0; 8], vec![0.0; 8]);
        assert!(!generated_host::host_sub_bwd(
            &a_data, &b_data, &g_data, &mut ga, &mut gb
        ));
        let (cga, cgb) = cpu.sub_backward(&a, &b, &g).unwrap();
        assert_close("sub_bwd_a", &ga, &cga.to_f32_vec().unwrap(), 0.0);
        assert_close("sub_bwd_b", &gb, &cgb.to_f32_vec().unwrap(), 0.0);

        // div
        assert!(!generated_host::host_div_fwd(&a_data, &b_data, &mut out));
        assert_close(
            "div_fwd",
            &out,
            &cpu.div_forward(&a, &b).unwrap().to_f32_vec().unwrap(),
            1e-6,
        );

        assert!(!generated_host::host_div_bwd(
            &a_data, &b_data, &g_data, &mut ga, &mut gb
        ));
        let (cga, cgb) = cpu.div_backward(&a, &b, &g).unwrap();
        assert_close("div_bwd_a", &ga, &cga.to_f32_vec().unwrap(), 1e-6);
        assert_close("div_bwd_b", &gb, &cgb.to_f32_vec().unwrap(), 1e-6);

        // pow
        for exp in [0.0f32, 1.0, 2.0, 2.5, -1.0] {
            assert!(!generated_host::host_pow_fwd(&pos_data, &mut out, exp));
            assert_close(
                "pow_fwd",
                &out,
                &cpu.pow_forward(&pos, exp).unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
            assert!(!generated_host::host_pow_bwd(
                &pos_data, &g_data, &mut out, exp
            ));
            assert_close(
                "pow_bwd",
                &out,
                &cpu.pow_backward(&pos, &g, exp)
                    .unwrap()
                    .to_f32_vec()
                    .unwrap(),
                1e-5,
            );
        }

        // sqrt
        assert!(!generated_host::host_sqrt_fwd(&pos_data, &mut out));
        let cpu_sqrt = cpu.sqrt_forward(&pos).unwrap();
        assert_close("sqrt_fwd", &out, &cpu_sqrt.to_f32_vec().unwrap(), 1e-6);
        let mut dx = vec![0.0; 8];
        assert!(!generated_host::host_sqrt_bwd(&out, &g_data, &mut dx));
        assert_close(
            "sqrt_bwd",
            &dx,
            &cpu.sqrt_backward(&cpu_sqrt, &g)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );

        // exp
        assert!(!generated_host::host_exp_fwd(&a_data, &mut out));
        let cpu_exp = cpu.exp_forward(&a).unwrap();
        assert_close("exp_fwd", &out, &cpu_exp.to_f32_vec().unwrap(), 1e-5);
        assert!(!generated_host::host_exp_bwd(&out, &g_data, &mut dx));
        assert_close(
            "exp_bwd",
            &dx,
            &cpu.exp_backward(&cpu_exp, &g)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-5,
        );

        // log
        assert!(!generated_host::host_log_fwd(&pos_data, &mut out));
        assert_close(
            "log_fwd",
            &out,
            &cpu.log_forward(&pos).unwrap().to_f32_vec().unwrap(),
            1e-6,
        );
        assert!(!generated_host::host_log_bwd(&pos_data, &g_data, &mut dx));
        assert_close(
            "log_bwd",
            &dx,
            &cpu.log_backward(&pos, &g).unwrap().to_f32_vec().unwrap(),
            1e-6,
        );

        // dropout (bit-exact mask!)
        let (p, seed, stream) = (0.3f32, 42u64, 7u64);
        let base = mix_seed_stream(seed, stream);
        let scale = (1.0f64 / (1.0f64 - f64::from(p))) as f32;
        let (mut dout, mut dmask) = (vec![0.0; 8], vec![0.0; 8]);
        assert!(!generated_host::host_dropout_fwd(
            &a_data,
            &mut dout,
            &mut dmask,
            p,
            scale,
            base as u32,
            (base >> 32) as u32,
        ));
        let (cout, cmask) = cpu.dropout_forward(&a, p, seed, stream).unwrap();
        assert_eq!(
            dmask,
            cmask.to_f32_vec().unwrap(),
            "dropout mask must be bit-exact"
        );
        assert_close("dropout_fwd", &dout, &cout.to_f32_vec().unwrap(), 1e-6);
        assert!(!generated_host::host_dropout_bwd(&dmask, &g_data, &mut dx));
        assert_close(
            "dropout_bwd",
            &dx,
            &cpu.dropout_backward(&cmask, &g)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );

        // mse_loss, l1_loss, huber_loss
        let (mse, fault) = generated_host::host_mse_loss_fwd(&a_data, &b_data);
        assert!(!fault);
        assert_close(
            "mse_fwd",
            &[mse],
            &cpu.mse_loss_forward(&a, &b).unwrap().to_f32_vec().unwrap(),
            1e-6,
        );
        assert!(!generated_host::host_mse_loss_bwd(
            &a_data,
            &b_data,
            &mut dx,
            2.0 / 8.0
        ));
        assert_close(
            "mse_bwd",
            &dx,
            &cpu.mse_loss_backward(&a, &b).unwrap().to_f32_vec().unwrap(),
            1e-6,
        );

        let (l1, fault) = generated_host::host_l1_loss_fwd(&a_data, &b_data);
        assert!(!fault);
        assert_close(
            "l1_fwd",
            &[l1],
            &cpu.l1_loss_forward(&a, &b).unwrap().to_f32_vec().unwrap(),
            1e-6,
        );
        assert!(!generated_host::host_l1_loss_bwd(
            &a_data,
            &b_data,
            &mut dx,
            1.0 / 8.0
        ));
        assert_close(
            "l1_bwd",
            &dx,
            &cpu.l1_loss_backward(&a, &b).unwrap().to_f32_vec().unwrap(),
            1e-6,
        );

        let delta = 1.25f32;
        let (hub, fault) = generated_host::host_huber_loss_fwd(&a_data, &b_data, delta);
        assert!(!fault);
        assert_close(
            "huber_fwd",
            &[hub],
            &cpu.huber_loss_forward(&a, &b, delta)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );
        assert!(!generated_host::host_huber_loss_bwd(
            &a_data,
            &b_data,
            &mut dx,
            delta,
            1.0 / 8.0
        ));
        assert_close(
            "huber_bwd",
            &dx,
            &cpu.huber_loss_backward(&a, &b, delta)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );
    }

    #[test]
    fn gelu_tanh_backward_large_inputs_do_not_produce_nan() {
        let xs = [1e20f32, -1e20, 1e38, -1e38, 100.0, -100.0];
        let gs = [1.5f32, -2.0, 0.5, 3.0, -1.0, 2.5];
        let mut out = [0.0f32; 6];
        let fault = generated_host::host_gelu_tanh_bwd(&xs, &gs, &mut out);
        assert!(
            !fault,
            "gelu_tanh_backward must not fault on large finite inputs"
        );
        // For large positive x, d/dx gelu_tanh(x) == 1.0 -> dx == g.
        // For large negative x, d/dx gelu_tanh(x) == 0.0 -> dx == 0.0.
        assert_eq!(out[0], 1.5);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[2], 0.5);
        assert_eq!(out[3], 0.0);
        assert_eq!(out[4], -1.0);
        assert_eq!(out[5], 0.0);
    }

    #[test]
    fn exp2_j256_bits_matches_ojas_core() {
        let core_src = include_str!("../../ojas-core/src/exp2_j256.rs");
        let mut core_pairs = Vec::with_capacity(256);
        for line in core_src.lines() {
            let mut rest = line;
            let mut vals = Vec::new();
            while let Some(idx) = rest.find("f64::from_bits(0x") {
                let hex_start = idx + "f64::from_bits(0x".len();
                let hex_end = hex_start + rest[hex_start..].find(')').expect("closing paren");
                let v = u64::from_str_radix(&rest[hex_start..hex_end], 16).expect("hex u64");
                vals.push(v);
                rest = &rest[hex_end + 1..];
            }
            if vals.len() == 2 {
                core_pairs.push((vals[0], vals[1]));
            }
        }
        assert_eq!(core_pairs.len(), 256);
        assert_eq!(core_pairs.as_slice(), &emit_cuda::EXP2_J256_BITS);
    }

    #[test]
    fn host_pow_tanh_erf_and_gelu_tanh_bwd_match_ojas_core_to_zero_ulp() {
        use ojas_core::{erf_exact, gelu_tanh_backward_exact, pow_exact, tanh_exact};

        // Edge cases, subnormals, negative bases with integer/fractional exponents, and random pairs.
        let bases = [
            0.0f32,
            -0.0,
            f32::from_bits(1),           // smallest positive subnormal
            f32::from_bits(0x8000_0001), // smallest negative subnormal
            f32::from_bits(0x007f_ffff), // largest subnormal
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-20,
            -1e-20,
            0.25,
            -0.25,
            0.5,
            -0.5,
            1.0,
            -1.0,
            1.5,
            -1.5,
            2.0,
            -2.0,
            std::f32::consts::PI,
            -std::f32::consts::PI,
            100.0,
            -100.0,
            1e20,
            -1e20,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let exponents = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            2.0,
            -2.0,
            3.0,
            -3.0,
            4.0,
            -4.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            16_777_215.0,
            -16_777_215.0,
            16_777_216.0,
            -16_777_216.0,
            100.0,
            -100.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for &x in &bases {
            for &p in &exponents {
                let got = generated_host::host_pow(x, p);
                let want = pow_exact(x, p);
                if want.is_nan() {
                    assert!(got.is_nan(), "pow({x:e}, {p:e}): got {got}, want NaN");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "pow({x:e}, {p:e}): got {got:e} ({:#010x}), want {want:e} ({:#010x})",
                        got.to_bits(),
                        want.to_bits()
                    );
                }
            }
        }

        // Deterministic SplitMix64 sweep of 2048 random (x, p) pairs.
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next_u32 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 32) as u32
        };
        for _ in 0..2048 {
            let x = f32::from_bits(next_u32());
            let p = ((next_u32() as f64 / u32::MAX as f64) * 16.0 - 8.0) as f32;
            let got = generated_host::host_pow(x, p);
            let want = pow_exact(x, p);
            if want.is_nan() {
                assert!(got.is_nan(), "pow({x:e}, {p:e}): got {got}, want NaN");
            } else {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "pow({x:e}, {p:e}): got {got:e} ({:#010x}), want {want:e} ({:#010x})",
                    got.to_bits(),
                    want.to_bits()
                );
            }
        }

        // tanh and erf 0-ULP parity with ojas_core::tanh_exact / erf_exact.
        for &x in &bases {
            let got_t = generated_host::host_tanh(x);
            let want_t = tanh_exact(x);
            if want_t.is_nan() {
                assert!(got_t.is_nan(), "tanh({x:e}): got {got_t}, want NaN");
            } else {
                assert_eq!(
                    got_t.to_bits(),
                    want_t.to_bits(),
                    "tanh({x:e}): got {got_t:e}, want {want_t:e}"
                );
            }
            let got_e = generated_host::host_erf(x);
            let want_e = erf_exact(x);
            if want_e.is_nan() {
                assert!(got_e.is_nan(), "erf({x:e}): got {got_e}, want NaN");
            } else {
                assert_eq!(
                    got_e.to_bits(),
                    want_e.to_bits(),
                    "erf({x:e}): got {got_e:e}, want {want_e:e}"
                );
            }
        }

        // gelu_tanh_bwd overflow guard on large finite inputs (must not form 0 * +Inf = NaN).
        let large_x = [
            -f32::MAX,
            -1e20,
            -100.0,
            -10.0,
            -1.0,
            0.0,
            1.0,
            10.0,
            100.0,
            1e20,
            f32::MAX,
        ];
        let gs = [1.0f32; 11];
        let mut out = [0.0f32; 11];
        let fault = generated_host::host_gelu_tanh_bwd(&large_x, &gs, &mut out);
        assert!(
            !fault,
            "gelu_tanh_bwd must not fault on large finite inputs: {out:?}"
        );
        for (&x, &got) in large_x.iter().zip(&out) {
            let want = gelu_tanh_backward_exact(x, 1.0);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "gelu_tanh_bwd({x:e}, 1.0): got {got:e}, want {want:e}"
            );
        }
    }

    fn ulp_distance(a: f32, b: f32) -> u32 {
        if a == 0.0 && b == 0.0 {
            return 0;
        }
        let to_ordered = |x: f32| -> i64 {
            let bits = x.to_bits() as i32;
            if bits < 0 {
                0x8000_0000_u32 as i64 - (bits as u32 as i64)
            } else {
                bits as i64
            }
        };
        (to_ordered(a) - to_ordered(b)).unsigned_abs() as u32
    }

    #[test]
    fn extended_range_backward_witnesses_match_cpu_within_two_ulp() {
        let budget = Budget::new(4 * 1024 * 1024);
        let cpu = CpuBackend::new(budget.clone());

        let min_sub = f32::from_bits(1);
        let max_sub = f32::from_bits(0x007f_ffff);

        // Witnesses 1-3: div_backward across |b| > sqrt(f32::MAX), |b| < sqrt(f32::MIN_POSITIVE),
        // numerator -g*a overflow, and subnormal thresholds.
        let div_cases: &[(f32, f32, f32)] = &[
            (1e20, 1e20, 1e20),
            (1e30, 1e30, 1e30),
            (f32::MAX, f32::MAX, f32::MAX),
            (-2e25, 3e25, 4.5e25),
            (1e-25, 1e-25, 1e-25),
            (1e-30, 1e-30, 1e-30),
            (f32::MIN_POSITIVE, f32::MIN_POSITIVE, f32::MIN_POSITIVE),
            (min_sub, min_sub, min_sub),
            (max_sub, max_sub, max_sub),
            (1e25, 1e18, 1e25),
            (1e30, 1e25, 1e30),
            (1e-25, 1e-18, 1e-25),
            (0.0, 1e30, 1e30),
            (1e30, 1e30, 0.0),
        ];
        let a_v: Vec<f32> = div_cases.iter().map(|c| c.0).collect();
        let b_v: Vec<f32> = div_cases.iter().map(|c| c.1).collect();
        let g_v: Vec<f32> = div_cases.iter().map(|c| c.2).collect();
        let ta = Tensor::from_f32(&a_v, &[div_cases.len()], &budget).unwrap();
        let tb = Tensor::from_f32(&b_v, &[div_cases.len()], &budget).unwrap();
        let tg = Tensor::from_f32(&g_v, &[div_cases.len()], &budget).unwrap();
        let (cga, cgb) = cpu.div_backward(&ta, &tb, &tg).unwrap();
        let cga = cga.to_f32_vec().unwrap();
        let cgb = cgb.to_f32_vec().unwrap();
        let (mut hga, mut hgb) = (vec![0.0; div_cases.len()], vec![0.0; div_cases.len()]);
        let fault = generated_host::host_div_bwd(&a_v, &b_v, &g_v, &mut hga, &mut hgb);
        assert!(
            !fault,
            "host_div_bwd faulted unexpectedly on finite witnesses"
        );
        for i in 0..div_cases.len() {
            assert!(
                ulp_distance(hga[i], cga[i]) <= 2,
                "div_bwd ga[{i}] {:?}: got {:e}, want {:e} (ulp={})",
                div_cases[i],
                hga[i],
                cga[i],
                ulp_distance(hga[i], cga[i])
            );
            assert!(
                ulp_distance(hgb[i], cgb[i]) <= 2,
                "div_bwd gb[{i}] {:?}: got {:e}, want {:e} (ulp={})",
                div_cases[i],
                hgb[i],
                cgb[i],
                ulp_distance(hgb[i], cgb[i])
            );
        }

        // Witness 4: sqrt_backward across y > f32::MAX / 2, y near 1.0, and subnormals.
        let sqrt_cases: &[(f32, f32)] = &[
            (2.5e38, 1e38),
            (f32::MAX, f32::MAX),
            (f32::MAX, -f32::MAX),
            (f32::MAX * 0.5, 1e38),
            (0.75, f32::MAX),
            (0.5, f32::MAX),
            (0.5, min_sub),
            (min_sub, min_sub),
            (max_sub, max_sub),
            (1.0, 0.0),
        ];
        let y_v: Vec<f32> = sqrt_cases.iter().map(|c| c.0).collect();
        let sg_v: Vec<f32> = sqrt_cases.iter().map(|c| c.1).collect();
        let ty = Tensor::from_f32(&y_v, &[sqrt_cases.len()], &budget).unwrap();
        let tsg = Tensor::from_f32(&sg_v, &[sqrt_cases.len()], &budget).unwrap();
        let c_sqrt = cpu.sqrt_backward(&ty, &tsg).unwrap().to_f32_vec().unwrap();
        let mut h_sqrt = vec![0.0; sqrt_cases.len()];
        let fault = generated_host::host_sqrt_bwd(&y_v, &sg_v, &mut h_sqrt);
        assert!(
            !fault,
            "host_sqrt_bwd faulted unexpectedly on finite witnesses"
        );
        for i in 0..sqrt_cases.len() {
            assert!(
                ulp_distance(h_sqrt[i], c_sqrt[i]) <= 2,
                "sqrt_bwd[{i}] {:?}: got {:e}, want {:e} (ulp={})",
                sqrt_cases[i],
                h_sqrt[i],
                c_sqrt[i],
                ulp_distance(h_sqrt[i], c_sqrt[i])
            );
        }

        // Witnesses 5-6: pow_backward for e == 2.0 (2*x overflow) and general e (g*e overflow/underflow).
        let pow_cases: &[(f32, f32, f32)] = &[
            (2.5e38, 0.25, 2.0),
            (f32::MAX, 0.25, 2.0),
            (0.25, f32::MAX, 2.0),
            (1e-30, 1e-15, 2.0),
            (min_sub, 0.5, 2.0),
            (0.5, 1e38, 5.0),
            (1e-10, 1e38, 4.0),
            (1e-5, 1e38, 3.0),
            (1e-8, 1e-38, -2.0),
            (0.25, 2e38, 3.0),
        ];
        for &(x, g, e) in pow_cases {
            let tx = Tensor::from_f32(&[x], &[1], &budget).unwrap();
            let tg = Tensor::from_f32(&[g], &[1], &budget).unwrap();
            let want = cpu.pow_backward(&tx, &tg, e).unwrap().to_f32_vec().unwrap()[0];
            let mut got = [0.0f32; 1];
            let fault = generated_host::host_pow_bwd(&[x], &[g], &mut got, e);
            assert!(
                !fault,
                "host_pow_bwd({x:e}, {g:e}, e={e}) faulted unexpectedly"
            );
            assert!(
                ulp_distance(got[0], want) <= 2,
                "pow_bwd({x:e}, {g:e}, e={e}): got {:e}, want {:e} (ulp={})",
                got[0],
                want,
                ulp_distance(got[0], want)
            );
        }
    }

    #[test]
    fn extended_range_backward_true_overflow_and_domain_faults() {
        let mut out0 = [0.0f32; 1];
        let mut out1 = [0.0f32; 1];

        // div_backward: b == 0 and true overflow must fault.
        assert!(generated_host::host_div_bwd(
            &[1.0],
            &[0.0],
            &[1.0],
            &mut out0,
            &mut out1
        ));
        assert!(generated_host::host_div_bwd(
            &[1e20],
            &[1e-20],
            &[1.0],
            &mut out0,
            &mut out1
        ));

        // sqrt_backward: y <= 0 and true overflow must fault.
        assert!(generated_host::host_sqrt_bwd(&[0.0], &[1.0], &mut out0));
        assert!(generated_host::host_sqrt_bwd(&[-1.0], &[1.0], &mut out0));
        assert!(generated_host::host_sqrt_bwd(
            &[0.25],
            &[f32::MAX],
            &mut out0
        ));
        assert!(generated_host::host_sqrt_bwd(
            &[f32::from_bits(1)],
            &[1.0],
            &mut out0
        ));

        // pow_backward: true overflow and domain violation must fault.
        assert!(generated_host::host_pow_bwd(
            &[f32::MAX],
            &[1.0],
            &mut out0,
            2.0
        ));
        assert!(generated_host::host_pow_bwd(
            &[2.0],
            &[f32::MAX],
            &mut out0,
            3.0
        ));
        assert!(generated_host::host_pow_bwd(
            &[-1.0],
            &[1.0],
            &mut out0,
            1.5
        ));
    }

    #[test]
    fn extended_range_backward_randomized_sweep_within_two_ulp() {
        let mut state = 0xfeed_face_cafe_beefu64;
        let mut next_u32 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 32) as u32
        };
        let mut next_finite = || loop {
            let v = f32::from_bits(next_u32());
            if v.is_finite() {
                return v;
            }
        };

        for _ in 0..2048 {
            let a = next_finite();
            let b = next_finite();
            let g = next_finite();

            // div_bwd vs f64 reference
            if b != 0.0 {
                let want_ga = (f64::from(g) / f64::from(b)) as f32;
                let want_gb = (-f64::from(g) * f64::from(a) / (f64::from(b) * f64::from(b))) as f32;
                let (mut ga, mut gb) = ([0.0f32; 1], [0.0f32; 1]);
                let fault = generated_host::host_div_bwd(&[a], &[b], &[g], &mut ga, &mut gb);
                if want_ga.is_finite() && want_gb.is_finite() {
                    assert!(
                        !fault,
                        "div_bwd({a:e}, {b:e}, {g:e}) spurious fault: want_ga={want_ga:e}, want_gb={want_gb:e}"
                    );
                    assert!(
                        ulp_distance(ga[0], want_ga) <= 2,
                        "div_bwd ga({a:e}, {b:e}, {g:e}): got {:e}, want {want_ga:e} (ulp={})",
                        ga[0],
                        ulp_distance(ga[0], want_ga)
                    );
                    assert!(
                        ulp_distance(gb[0], want_gb) <= 2,
                        "div_bwd gb({a:e}, {b:e}, {g:e}): got {:e}, want {want_gb:e} (ulp={})",
                        gb[0],
                        ulp_distance(gb[0], want_gb)
                    );
                } else {
                    assert!(
                        fault,
                        "div_bwd({a:e}, {b:e}, {g:e}) missed non-finite fault"
                    );
                }
            }

            // pow_bwd (e == 2.0) vs f64 reference
            let want_p = (2.0 * f64::from(a) * f64::from(g)) as f32;
            let mut dx = [0.0f32; 1];
            let fault_p = generated_host::host_pow_bwd(&[a], &[g], &mut dx, 2.0);
            if want_p.is_finite() {
                assert!(!fault_p, "pow_bwd({a:e}, {g:e}, 2.0) spurious fault");
                assert!(
                    ulp_distance(dx[0], want_p) <= 2,
                    "pow_bwd({a:e}, {g:e}, 2.0): got {:e}, want {want_p:e} (ulp={})",
                    dx[0],
                    ulp_distance(dx[0], want_p)
                );
            } else {
                assert!(fault_p, "pow_bwd({a:e}, {g:e}, 2.0) missed overflow fault");
            }

            // sqrt_bwd vs f64 reference
            let y = b.abs();
            if y > 0.0 {
                let want_s = (f64::from(g) / (2.0 * f64::from(y))) as f32;
                let mut dxs = [0.0f32; 1];
                let fault_s = generated_host::host_sqrt_bwd(&[y], &[g], &mut dxs);
                if want_s.is_finite() {
                    assert!(!fault_s, "sqrt_bwd({y:e}, {g:e}) spurious fault");
                    assert!(
                        ulp_distance(dxs[0], want_s) <= 2,
                        "sqrt_bwd({y:e}, {g:e}): got {:e}, want {want_s:e} (ulp={})",
                        dxs[0],
                        ulp_distance(dxs[0], want_s)
                    );
                } else {
                    assert!(fault_s, "sqrt_bwd({y:e}, {g:e}) missed overflow fault");
                }
            }
        }
    }

    #[test]
    fn wide_float_ir_validates_and_emits_all_four_targets() {
        use crate::ir::{
            binary, check_finite, f32_lit, let_f32, let_wide, load, narrow, read_f32, select,
            store, unary, validate_spec, var, wide_lit, widen, write_f32, BinaryOp, BufferAccess,
            BufferDecl, KernelKind, KernelSpec, ParamDecl, ScalarType, TargetMask, UnaryOp,
        };

        // 1. WideFloat in buffer or param must be rejected by validate_spec.
        let bad_buf_spec = KernelSpec {
            op_name: "bad_wide_buf",
            kernel_name: "bad_wide_buf",
            doc: "Invalid WideFloat buffer.",
            buffers: vec![
                BufferDecl {
                    name: "x0",
                    ty: ScalarType::WideFloat,
                    access: BufferAccess::Read,
                },
                write_f32("y0"),
            ],
            params: vec![],
            kind: KernelKind::Elementwise { stmts: vec![] },
            targets: TargetMask::ALL,
        };
        assert!(
            validate_spec(&bad_buf_spec).is_err(),
            "WideFloat must be forbidden in BufferDecl"
        );

        let bad_param_spec = KernelSpec {
            op_name: "bad_wide_param",
            kernel_name: "bad_wide_param",
            doc: "Invalid WideFloat param.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![ParamDecl {
                name: "alpha",
                ty: ScalarType::WideFloat,
            }],
            kind: KernelKind::Elementwise { stmts: vec![] },
            targets: TargetMask::ALL,
        };
        assert!(
            validate_spec(&bad_param_spec).is_err(),
            "WideFloat must be forbidden in ParamDecl"
        );

        // 2. Valid WideFloat local-intermediate spec emits cleanly on all 4 targets.
        let wide_spec = KernelSpec {
            op_name: "wide_test",
            kernel_name: "wide_test",
            doc: "Test WideFloat lowering across all four targets.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("a", load("x0")),
                    let_f32("b", load("x1")),
                    check_finite(var("a")),
                    check_finite(var("b")),
                    let_wide("aw", widen(var("a"))),
                    let_wide("bw", widen(var("b"))),
                    let_wide(
                        "sum",
                        binary(
                            BinaryOp::Add,
                            unary(UnaryOp::Abs, var("aw")),
                            binary(BinaryOp::Sub, var("bw"), wide_lit(2.0)),
                        ),
                    ),
                    let_wide(
                        "picked",
                        select(
                            binary(BinaryOp::Gt, var("a"), f32_lit(0.0)),
                            binary(BinaryOp::Div, unary(UnaryOp::Neg, var("sum")), var("bw")),
                            binary(BinaryOp::Mul, var("aw"), var("bw")),
                        ),
                    ),
                    store("y0", narrow(var("picked"))),
                ],
            },
            targets: TargetMask::ALL,
        };
        validate_spec(&wide_spec).expect("valid WideFloat spec must pass validation");

        let cu = emit_cuda(std::slice::from_ref(&wide_spec));
        lint_cuda_source(&cu).expect("WideFloat CUDA output must pass NVRTC lint");
        assert!(cu.contains("const double aw = ((double)(a));"));
        assert!(cu.contains("fabs(aw)"));

        let rs = emit_rust(std::slice::from_ref(&wide_spec));
        assert!(rs.contains("let aw: f64 = f64::from(a);"));
        assert!(rs.contains("as f32"));

        let msl = emit_msl(std::slice::from_ref(&wide_spec));
        assert!(msl.contains("struct GenWideFloat"));
        assert!(msl.contains("const GenWideFloat aw = gen_wide_from_f32(a);"));
        assert!(msl.contains("gen_wide_to_f32(picked)"));

        let wgsl = emit_wgsl(std::slice::from_ref(&wide_spec));
        assert!(wgsl.contains("struct GenWideFloat"));
        assert!(wgsl.contains("let aw = gen_wide_from_f32(a);"));
        assert!(wgsl.contains("gen_wide_select("));
        assert!(wgsl.contains("gen_wide_to_f32(picked)"));
    }

    #[test]
    fn wide_float_backward_witnesses_match_cpu_bit_for_bit() {
        let budget = Budget::new(4 * 1024 * 1024);
        let cpu = CpuBackend::new(budget.clone());

        // Witness 1..3: div_backward (b^2 overflow, b^2 underflow, -g*a numerator overflow).
        let div_cases: &[(f32, f32, f32)] = &[
            (1.0e38, 1.0e20, 1.0),       // b^2 overflows f32 (silent 0 in f32)
            (1.0e-30, 1.0e-20, 1.0e-10), // b^2 and -g*a underflow f32 (spurious NaN in f32)
            (1.0e25, 1.0e15, 1.0e20),    // -g*a overflows f32 while gb is finite
            (1.0e38, 1.0e20, 1.0e10),    // both -g*a and b^2 overflow f32 while gb is finite
        ];
        for &(a, b, g) in div_cases {
            let ta = Tensor::from_f32(&[a], &[1], &budget).unwrap();
            let tb = Tensor::from_f32(&[b], &[1], &budget).unwrap();
            let tg = Tensor::from_f32(&[g], &[1], &budget).unwrap();
            let (cga, cgb) = cpu.div_backward(&ta, &tb, &tg).unwrap();
            let want_ga = cga.to_f32_vec().unwrap()[0];
            let want_gb = cgb.to_f32_vec().unwrap()[0];

            let (mut ga, mut gb) = ([0.0f32; 1], [0.0f32; 1]);
            let fault = generated_host::host_div_bwd(&[a], &[b], &[g], &mut ga, &mut gb);
            assert!(!fault, "div_bwd({a:e}, {b:e}, {g:e}) must not fault");
            assert_eq!(ga[0].to_bits(), want_ga.to_bits(), "div_bwd ga mismatch");
            assert_eq!(gb[0].to_bits(), want_gb.to_bits(), "div_bwd gb mismatch");
        }

        // Witness 4: sqrt_backward (2 * y overflows f32 -> silent 0 in f32).
        for &(y, g) in &[
            (2.0e38f32, 1.0e38f32),
            (2.0e38f32, 1.0f32),
            (f32::MAX, f32::MAX),
        ] {
            let ty = Tensor::from_f32(&[y], &[1], &budget).unwrap();
            let tg = Tensor::from_f32(&[g], &[1], &budget).unwrap();
            let want = cpu.sqrt_backward(&ty, &tg).unwrap().to_f32_vec().unwrap()[0];

            let mut dx = [0.0f32; 1];
            let fault = generated_host::host_sqrt_bwd(&[y], &[g], &mut dx);
            assert!(!fault, "sqrt_bwd({y:e}, {g:e}) must not fault");
            assert_eq!(dx[0].to_bits(), want.to_bits(), "sqrt_bwd dx mismatch");
        }

        // Witness 5 & 6: pow_backward (2 * x overflows for e=2; g * e overflows for general e).
        for &(x, g, e) in &[
            (2.0e38f32, 0.25f32, 2.0f32),
            (f32::MAX, 0.0f32, 2.0f32),
            (0.5f32, 1.0e38f32, 4.0f32),
            (0.25f32, 2.0e38f32, 3.0f32),
        ] {
            let tx = Tensor::from_f32(&[x], &[1], &budget).unwrap();
            let tg = Tensor::from_f32(&[g], &[1], &budget).unwrap();
            let want = cpu.pow_backward(&tx, &tg, e).unwrap().to_f32_vec().unwrap()[0];

            let mut dx = [0.0f32; 1];
            let fault = generated_host::host_pow_bwd(&[x], &[g], &mut dx, e);
            assert!(!fault, "pow_bwd({x:e}, {g:e}, {e}) must not fault");
            assert_eq!(dx[0].to_bits(), want.to_bits(), "pow_bwd dx mismatch");
        }

        // True overflow and domain errors must still fault.
        let (mut ga, mut gb) = ([0.0f32; 1], [0.0f32; 1]);
        assert!(generated_host::host_div_bwd(
            &[1.0],
            &[0.0],
            &[1.0],
            &mut ga,
            &mut gb
        ));
        assert!(generated_host::host_div_bwd(
            &[1.0e30],
            &[1.0e-10],
            &[1.0e20],
            &mut ga,
            &mut gb
        ));

        let mut dx = [0.0f32; 1];
        assert!(generated_host::host_sqrt_bwd(&[0.0], &[1.0], &mut dx));
        assert!(generated_host::host_sqrt_bwd(
            &[1.0e-30],
            &[1.0e20],
            &mut dx
        ));
        assert!(generated_host::host_pow_bwd(
            &[1.0e30],
            &[1.0e20],
            &mut dx,
            2.0
        ));
        assert!(generated_host::host_pow_bwd(&[-1.0], &[1.0], &mut dx, 2.5));
    }
}
