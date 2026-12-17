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
        assert!(
            cu.contains("qd_gen_tanh("),
            "generated CUDA C must use deterministic qd_gen_tanh helper"
        );
        assert!(
            cu.contains("qd_gen_erf("),
            "generated CUDA C must use deterministic qd_gen_erf helper"
        );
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
}
