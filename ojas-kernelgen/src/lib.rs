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
mod ftz;
mod rescale;
/// Generated Rust host-mirror kernels emitted by [`emit_rust()`] for bit-exact validation.
#[rustfmt::skip]
pub mod generated_host;
pub mod ir;
pub mod specs;

pub use emit_cuda::{cuda_entry_names, emit_cuda};
pub use emit_msl::emit_msl;
pub use emit_rust::emit_rust;
pub use emit_wgsl::{emit_wgsl, emit_wgsl_prelude};
pub use specs::{all_specs, cuda_extended_specs, shared_specs};

/// Emit the WGSL shader for all WGSL-targeted specs.
pub fn generate_wgsl() -> String {
    emit_wgsl(&all_specs())
}

/// Emit the shared WGSL helper prelude (`generated_wide.wgsl`).
pub fn generate_wgsl_prelude() -> String {
    emit_wgsl_prelude()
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
        let host_path = root.join("ojas-kernelgen/src/generated_host.rs");

        let wgsl_disk = std::fs::read_to_string(&wgsl_path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", wgsl_path.display()));
        assert_eq!(
            wgsl_disk,
            generate_wgsl(),
            "ojas-kernels/src/wgsl/generated_math.wgsl is stale; run `cargo run -p ojas-kernelgen -- --write`"
        );

        let wide_path = root.join("ojas-kernels/src/wgsl/generated_wide.wgsl");
        let wide_disk = std::fs::read_to_string(&wide_path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", wide_path.display()));
        assert_eq!(
            wide_disk,
            generate_wgsl_prelude(),
            "ojas-kernels/src/wgsl/generated_wide.wgsl is stale; run `cargo run -p ojas-kernelgen -- --write`"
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

        // bce_loss (unweighted)
        let probs_data = [0.1f32, 0.25, 0.5, 0.75, 0.9, 0.33, 0.67, 0.85];
        let targ_data = [0.0f32, 1.0, 0.5, 1.0, 0.0, 0.2, 0.8, 1.0];
        let probs = Tensor::from_f32(&probs_data, &[2, 4], &budget).unwrap();
        let targ = Tensor::from_f32(&targ_data, &[2, 4], &budget).unwrap();
        let (bce, fault) = generated_host::host_bce_loss_fwd(&probs_data, &targ_data);
        assert!(!fault);
        assert_close(
            "bce_fwd",
            &[bce],
            &cpu.bce_loss_forward(&probs, &targ)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );
        assert!(!generated_host::host_bce_loss_bwd(
            &probs_data,
            &targ_data,
            &mut dx,
            1.0 / 8.0
        ));
        assert_close(
            "bce_bwd",
            &dx,
            &cpu.bce_loss_backward(&probs, &targ)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-5,
        );

        // bce_with_logits (unweighted)
        let (bwl, fault) = generated_host::host_bce_with_logits_fwd(&a_data, &targ_data);
        assert!(!fault);
        assert_close(
            "bwl_fwd",
            &[bwl],
            &cpu.bce_with_logits_forward(&a, &targ)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );
        assert!(!generated_host::host_bce_with_logits_bwd(
            &a_data,
            &targ_data,
            &mut dx,
            1.0 / 8.0
        ));
        assert_close(
            "bwl_bwd",
            &dx,
            &cpu.bce_with_logits_backward(&a, &targ)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );

        // configurable BCE (with pos_weight, weight, mask, and all 3 reductions)
        let pw_data = [2.0f32, 0.5, 3.0, 1.5];
        let w_data = [1.0f32, 2.0, 0.5, 1.5, 0.75, 1.25, 2.5, 0.25];
        let mask_data = [1.0f32, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let pw_t = Tensor::from_f32(&pw_data, &[4], &budget).unwrap();
        let w_t = Tensor::from_f32(&w_data, &[2, 4], &budget).unwrap();
        let m_t = Tensor::from_f32(&mask_data, &[2, 4], &budget).unwrap();
        for (mode, red) in [
            (0u32, ojas_core::LossReduction::Mean),
            (1u32, ojas_core::LossReduction::Sum),
            (2u32, ojas_core::LossReduction::None),
        ] {
            let opts = ojas_core::BceOpts {
                reduction: red,
                pos_weight: Some(&pw_t),
                weight: Some(&w_t),
                mask: Some(&m_t),
            };
            let mut y = vec![0.0f32; if mode == 2 { 8 } else { 1 }];
            assert!(!generated_host::host_bce_loss_opts_fwd(
                &probs_data,
                &targ_data,
                Some(&pw_data),
                Some(&w_data),
                Some(&mask_data),
                mode,
                &mut y,
            ));
            let cpu_y = cpu
                .bce_loss_with_opts_forward(&probs, &targ, opts)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            assert_close("bce_opts_fwd", &y, &cpu_y, 1e-5);

            let go_data = if mode == 2 {
                g_data.to_vec()
            } else {
                vec![0.75f32]
            };
            let go_t = if mode == 2 {
                g.clone()
            } else {
                Tensor::from_f32(&go_data, &[1], &budget).unwrap()
            };
            assert!(!generated_host::host_bce_loss_opts_bwd(
                &probs_data,
                &targ_data,
                Some(&pw_data),
                Some(&w_data),
                Some(&mask_data),
                Some(&go_data),
                mode,
                &mut dx,
            ));
            let cpu_dx = cpu
                .bce_loss_with_opts_backward(&probs, &targ, Some(&go_t), opts)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            assert_close("bce_opts_bwd", &dx, &cpu_dx, 1e-4);

            assert!(!generated_host::host_bce_with_logits_opts_fwd(
                &a_data,
                &targ_data,
                Some(&pw_data),
                Some(&w_data),
                Some(&mask_data),
                mode,
                &mut y,
            ));
            let cpu_y = cpu
                .bce_with_logits_with_opts_forward(&a, &targ, opts)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            assert_close("bwl_opts_fwd", &y, &cpu_y, 1e-5);

            assert!(!generated_host::host_bce_with_logits_opts_bwd(
                &a_data,
                &targ_data,
                Some(&pw_data),
                Some(&w_data),
                Some(&mask_data),
                Some(&go_data),
                mode,
                &mut dx,
            ));
            let cpu_dx = cpu
                .bce_with_logits_with_opts_backward(&a, &targ, Some(&go_t), opts)
                .unwrap()
                .to_f32_vec()
                .unwrap();
            assert_close("bwl_opts_bwd", &dx, &cpu_dx, 1e-5);
        }

        // all-masked Mean faults
        let zeros = [0.0f32; 8];
        let mut y1 = [0.0f32];
        assert!(generated_host::host_bce_with_logits_opts_fwd(
            &a_data,
            &targ_data,
            None,
            None,
            Some(&zeros),
            0,
            &mut y1,
        ));
        assert!(y1[0].is_nan());

        // log_softmax
        let mut lsm = vec![0.0f32; 8];
        assert!(!generated_host::host_log_softmax_fwd(
            &a_data, &mut lsm, 2, 4
        ));
        let cpu_lsm = cpu.log_softmax_forward(&a).unwrap();
        assert_close(
            "log_softmax_fwd",
            &lsm,
            &cpu_lsm.to_f32_vec().unwrap(),
            1e-6,
        );
        assert!(!generated_host::host_log_softmax_bwd(
            &lsm, &g_data, &mut dx, 2, 4
        ));
        assert_close(
            "log_softmax_bwd",
            &dx,
            &cpu.log_softmax_backward(&cpu_lsm, &g)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-5,
        );

        // kl_div
        let (kl, fault) = generated_host::host_kl_div_fwd(&lsm, &probs_data);
        assert!(!fault);
        assert_close(
            "kl_div_fwd",
            &[kl],
            &cpu.kl_div_forward(&cpu_lsm, &probs)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-5,
        );
        assert!(!generated_host::host_kl_div_bwd(
            &lsm,
            &probs_data,
            &mut dx,
            1.0 / 8.0
        ));
        assert_close(
            "kl_div_bwd",
            &dx,
            &cpu.kl_div_backward(&cpu_lsm, &probs)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );

        // nll_loss
        let targets = [1u32, 3u32];
        let targets_t = Tensor::from_u32(&targets, &[2], &budget).unwrap();
        let (nll, fault) = generated_host::host_nll_loss_fwd(&lsm, &targets, 2, 4, None);
        assert!(!fault);
        assert_close(
            "nll_fwd",
            &[nll],
            &cpu.nll_loss_forward(&cpu_lsm, &targets_t, None)
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            1e-6,
        );
        assert!(!generated_host::host_nll_loss_bwd(
            &lsm, &targets, &mut dx, 2, 4, None, -0.5
        ));
        assert_close(
            "nll_bwd",
            &dx,
            &cpu.nll_loss_backward(&cpu_lsm, &targets_t, None)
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

    #[test]
    fn regression_loss_two_pass_max_rescaled_extreme_ranges() {
        let budget = Budget::new(32 * 1024 * 1024);
        let cpu = CpuBackend::new(budget.clone());

        let assert_rel_close = |name: &str, got: f32, want: f32, rel_tol: f32| {
            assert!(
                got.is_finite() && want.is_finite(),
                "{name}: expected finite values, got={got:e}, want={want:e}"
            );
            let denom = want.abs().max(f32::MIN_POSITIVE);
            let rel = (got - want).abs() / denom;
            assert!(
                rel <= rel_tol,
                "{name}: got {got:e}, want {want:e} (rel_err {rel:e} > {rel_tol:e})"
            );
        };

        // 1. Forward MSE overflow avoidance: single large element whose square overflows f32,
        //    but mean is finite (1e40 / 1000 = 1e37).
        let mut p_mse_big = vec![0.0f32; 1000];
        p_mse_big[0] = 1e20;
        let t_zeros_1000 = vec![0.0f32; 1000];
        let (got, fault) = generated_host::host_mse_loss_fwd(&p_mse_big, &t_zeros_1000);
        let want = cpu
            .mse_loss_forward(
                &Tensor::from_f32(&p_mse_big, &[1000], &budget).unwrap(),
                &Tensor::from_f32(&t_zeros_1000, &[1000], &budget).unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(!fault, "mse_fwd big outlier must not fault");
        assert_rel_close("mse_fwd_big_outlier", got, want, 1e-5);

        // 2. Forward MSE sum overflow avoidance: 4 * (1.5e19)^2 = 9e38 overflows sum, mean = 2.25e38.
        let p_mse_sum = vec![1.5e19f32; 4];
        let t_zeros_4 = vec![0.0f32; 4];
        let (got, fault) = generated_host::host_mse_loss_fwd(&p_mse_sum, &t_zeros_4);
        let want = cpu
            .mse_loss_forward(
                &Tensor::from_f32(&p_mse_sum, &[4], &budget).unwrap(),
                &Tensor::from_f32(&t_zeros_4, &[4], &budget).unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(!fault, "mse_fwd sum overflow witness must not fault");
        assert_rel_close("mse_fwd_sum_overflow", got, want, 1e-5);

        // 3. Forward L1 near-FLT_MAX opposite-sign inputs: p - t overflows, mean = FLT_MAX.
        let p_l1_opp = [f32::MAX, 0.0];
        let t_l1_opp = [-f32::MAX, 0.0];
        let (got, fault) = generated_host::host_l1_loss_fwd(&p_l1_opp, &t_l1_opp);
        let want = cpu
            .l1_loss_forward(
                &Tensor::from_f32(&p_l1_opp, &[2], &budget).unwrap(),
                &Tensor::from_f32(&t_l1_opp, &[2], &budget).unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(!fault, "l1_fwd opposite-sign FLT_MAX must not fault");
        assert_rel_close("l1_fwd_opposite_flt_max", got, want, 1e-5);

        // 4. Forward Huber near-FLT_MAX opposite-sign (linear branch) and quadratic-branch overflow.
        let (got, fault) = generated_host::host_huber_loss_fwd(&p_l1_opp, &t_l1_opp, 1.0);
        let want = cpu
            .huber_loss_forward(
                &Tensor::from_f32(&p_l1_opp, &[2], &budget).unwrap(),
                &Tensor::from_f32(&t_l1_opp, &[2], &budget).unwrap(),
                1.0,
            )
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(!fault, "huber_fwd opposite-sign FLT_MAX must not fault");
        assert_rel_close("huber_fwd_opposite_flt_max", got, want, 1e-5);

        let mut p_hub_quad = vec![0.0f32; 1000];
        p_hub_quad[0] = 3e19;
        let (got, fault) = generated_host::host_huber_loss_fwd(&p_hub_quad, &t_zeros_1000, 1e20);
        let want = cpu
            .huber_loss_forward(
                &Tensor::from_f32(&p_hub_quad, &[1000], &budget).unwrap(),
                &Tensor::from_f32(&t_zeros_1000, &[1000], &budget).unwrap(),
                1e20,
            )
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(!fault, "huber_fwd quadratic outlier must not fault");
        assert_rel_close("huber_fwd_quad_outlier", got, want, 1e-5);

        // 5. Tiny-magnitude (1e-20f) MSE with large n (5000): must stay non-zero (1e-40f).
        let p_tiny = vec![1e-20f32; 5000];
        let t_tiny = vec![0.0f32; 5000];
        let (got, fault) = generated_host::host_mse_loss_fwd(&p_tiny, &t_tiny);
        let want = cpu
            .mse_loss_forward(
                &Tensor::from_f32(&p_tiny, &[5000], &budget).unwrap(),
                &Tensor::from_f32(&t_tiny, &[5000], &budget).unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        assert!(!fault, "mse_fwd tiny magnitude must not fault");
        assert!(got > 0.0, "mse_fwd tiny magnitude must not underflow to 0");
        assert_rel_close("mse_fwd_tiny_1e-20", got, want, 1e-3);

        // 6. Backward MSE on opposite-sign large inputs with n >= 2.
        let p_bwd = [2e38f32, -2e38, 0.0];
        let t_bwd = [-2e38f32, 2e38, 0.0];
        let mut grad = [0.0f32; 3];
        let fault = generated_host::host_mse_loss_bwd(&p_bwd, &t_bwd, &mut grad, 2.0 / 3.0);
        let want_bwd = cpu
            .mse_loss_backward(
                &Tensor::from_f32(&p_bwd, &[3], &budget).unwrap(),
                &Tensor::from_f32(&t_bwd, &[3], &budget).unwrap(),
            )
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert!(!fault, "mse_bwd opposite-sign large inputs must not fault");
        for (i, (&g, &w)) in grad.iter().zip(&want_bwd).enumerate() {
            assert_rel_close(&format!("mse_bwd_opp[{i}]"), g, w, 1e-5);
        }

        // 7. Zero-difference inputs return 0.0 with no fault.
        let same = vec![42.25f32; 16];
        assert_eq!(
            generated_host::host_mse_loss_fwd(&same, &same),
            (0.0, false)
        );
        assert_eq!(generated_host::host_l1_loss_fwd(&same, &same), (0.0, false));
        assert_eq!(
            generated_host::host_huber_loss_fwd(&same, &same, 1.0),
            (0.0, false)
        );

        // 8. True overflow still flags fault.
        let (_, fault_mse_ovf) = generated_host::host_mse_loss_fwd(&[1e20; 4], &[0.0; 4]);
        assert!(fault_mse_ovf, "true MSE overflow must fault");
        let (_, fault_l1_ovf) = generated_host::host_l1_loss_fwd(&[f32::MAX], &[-f32::MAX]);
        assert!(fault_l1_ovf, "true L1 overflow must fault");
        let (_, fault_hub_ovf) =
            generated_host::host_huber_loss_fwd(&[f32::MAX], &[-f32::MAX], 2.0);
        assert!(fault_hub_ovf, "true Huber overflow must fault");

        // 9. Non-finite inputs still flag fault.
        let (_, fault_nan) = generated_host::host_mse_loss_fwd(&[f32::NAN, 1.0], &[0.0, 0.0]);
        assert!(fault_nan, "NaN input must fault");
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
        // The struct is the prelude's (generated_wide.wgsl), never the body's.
        assert!(emit_wgsl_prelude().contains("struct GenWideFloat"));
        assert!(!wgsl.contains("struct GenWideFloat"));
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

    #[test]
    fn bce_with_logits_sterbenz_tail_matches_cpu_down_to_neg_80() {
        let budget = Budget::new(1 << 24);
        let cpu = CpuBackend::new(budget.clone());

        for &x in &[-17.0f32, -25.0, -40.0, -80.0] {
            let logits = Tensor::from_f32(&[x], &[1], &budget).unwrap();
            let target = Tensor::from_f32(&[0.0], &[1], &budget).unwrap();

            let cpu_unweighted = cpu
                .bce_with_logits_forward(&logits, &target)
                .unwrap()
                .to_f32_vec()
                .unwrap()[0];
            assert!(
                cpu_unweighted > 0.0 && cpu_unweighted.is_finite(),
                "cpu bce_with_logits({x}) must stay positive and finite, got {cpu_unweighted:e}"
            );
            let (host_val, fault) = generated_host::host_bce_with_logits_fwd(&[x], &[0.0]);
            assert!(!fault);
            let rel = (host_val - cpu_unweighted).abs() / cpu_unweighted.abs();
            assert!(
                rel <= 1e-5,
                "bce_with_logits({x}): host={host_val:e} vs cpu={cpu_unweighted:e} (rel={rel:e})"
            );

            let cpu_opts = cpu
                .bce_with_logits_with_opts_forward(&logits, &target, ojas_core::BceOpts::default())
                .unwrap()
                .to_f32_vec()
                .unwrap()[0];
            assert!(
                cpu_opts > 0.0 && cpu_opts.is_finite(),
                "cpu bce_with_logits_with_opts({x}) must stay positive and finite, got {cpu_opts:e}"
            );
            let mut host_opts = [0.0f32; 1];
            let opts_fault = generated_host::host_bce_with_logits_opts_fwd(
                &[x],
                &[0.0],
                None,
                None,
                None,
                0,
                &mut host_opts,
            );
            assert!(!opts_fault);
            let rel_opts = (host_opts[0] - cpu_opts).abs() / cpu_opts.abs();
            assert!(
                rel_opts <= 1e-5,
                "bce_with_logits_opts({x}): host={:e} vs cpu={cpu_opts:e} (rel={rel_opts:e})",
                host_opts[0]
            );
        }
    }

    #[test]
    fn generated_kernels_emit_typed_out_of_range_fault_channels_and_safe_reductions() {
        let msl = generate_msl();
        assert!(msl.contains("GEN_ST_RANGE"));
        assert!(msl.contains("gen_block_sum_wide"));
        assert!(msl.contains("gen_block_sum_u32"));

        let wgsl = generate_wgsl();
        assert!(wgsl.contains("raise_range()"));
        assert!(wgsl.contains("gen_tree_sum_wide"));
        assert!(wgsl.contains("gen_tree_sum_u32"));

        let cuda = generate_cuda();
        assert!(cuda.contains("qd_gen_raise_range"));
        assert!(
            cuda.contains("qd_check_out_bits(0x7fc00000u, fault + 1, code);"),
            "CUDA qd_gen_raise_range must lower fault[1] via fault + 1"
        );
        assert!(
            !cuda.contains("code | 1u"),
            "CUDA qd_gen_raise_range must not bit-pack code | 1u into fault[0]"
        );
        assert!(
            cuda.contains(
                "if (fault != nullptr) {\nqd_check_out_bits(0x7fc00000u, fault + 1, code);\n}"
            ),
            "CUDA qd_gen_raise_range must not form fault + 1 from a null fault pointer"
        );
        assert!(cuda.contains("qd_gen_check_out_f64"));
        assert!(
            !cuda.contains("float chk = (float)sh[0]"),
            "CUDA stage-1 NLL reduction must not prematurely narrow double partial to float"
        );
        assert!(
            !cuda.contains("float chk = (float)sh_s[0]"),
            "CUDA stage-1 BCE-opts reduction must not prematurely narrow double partial to float"
        );
        assert!(
            !cuda.contains("float chk = (float)loss_d"),
            "CUDA stage-1 BCE-opts reduction must not prematurely narrow double term to float"
        );
    }

    const FLUSH_CALL: &str = "gen_flush_subnormal(";

    /// The `f32` storage bindings every generated WGSL kernel shares.
    const WGSL_F32_BUFFERS: [&str; 8] = ["x0", "x1", "x2", "x3", "x4", "x5", "y0", "y1"];

    /// Text of the top-level function whose definition starts with
    /// `signature`, through its closing brace.
    fn fn_text<'a>(src: &'a str, signature: &str) -> &'a str {
        let start = src
            .find(signature)
            .unwrap_or_else(|| panic!("no `{signature}` in the generated source"));
        let len = src[start..]
            .find("\n}\n")
            .unwrap_or_else(|| panic!("`{signature}` has no closing brace"));
        &src[start..start + len + 2]
    }

    /// The full text of the function at `signature`, through the brace that
    /// closes its body. Unlike `fn_text` it does not assume nested blocks are
    /// indented, which the flat MSL kernels and the helper prelude are not.
    fn balanced_fn_text<'a>(src: &'a str, signature: &str) -> &'a str {
        let start = src
            .find(signature)
            .unwrap_or_else(|| panic!("no `{signature}` in the generated source"));
        let open = src[start..]
            .find('{')
            .unwrap_or_else(|| panic!("`{signature}` has no body"));
        let mut depth = 0usize;
        for (i, c) in src[start + open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &src[start..start + open + i + 1];
                    }
                }
                _ => {}
            }
        }
        panic!("`{signature}` has no closing brace")
    }

    fn is_ident_byte(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'_'
    }

    /// Every access to one of the `f32` buffers `names` in `body` that does
    /// not go through the flush helper (a load must be the helper's argument,
    /// a store's right-hand side must be a helper call), and how many
    /// accesses were examined.
    fn unflushed_accesses(body: &str, names: &[&str]) -> (usize, Vec<String>) {
        let bytes = body.as_bytes();
        let mut examined = 0usize;
        let mut bad = Vec::new();
        for name in names {
            let pat = format!("{name}[");
            let mut from = 0;
            while let Some(off) = body[from..].find(&pat) {
                let at = from + off;
                from = at + pat.len();
                if at > 0 && is_ident_byte(bytes[at - 1]) {
                    continue;
                }
                let line_start = body[..at].rfind('\n').map_or(0, |p| p + 1);
                if body[line_start..at].contains("//") {
                    continue; // inside a comment
                }
                examined += 1;
                let mut depth = 0usize;
                let mut close = at + name.len();
                for (k, &b) in bytes.iter().enumerate().skip(at + name.len()) {
                    match b {
                        b'[' => depth += 1,
                        b']' => {
                            depth -= 1;
                            if depth == 0 {
                                close = k;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let access = &body[at..=close];
                if body[..at].ends_with(FLUSH_CALL) {
                    continue;
                }
                let rest = body[close + 1..].trim_start();
                if let Some(rhs) = rest.strip_prefix('=') {
                    if !rhs.starts_with('=') {
                        if rhs.trim_start().starts_with(FLUSH_CALL) {
                            continue;
                        }
                        let line_end = rhs.find('\n').unwrap_or(rhs.len());
                        bad.push(format!("store {access} ={}", &rhs[..line_end]));
                        continue;
                    }
                }
                let line_end = body[at..].find('\n').map_or(body.len(), |p| at + p);
                bad.push(format!(
                    "load {access} in `{}`",
                    body[line_start..line_end].trim()
                ));
            }
        }
        (examined, bad)
    }

    /// `(kernel name, f32 device buffer names, body)` for every MSL kernel.
    fn msl_kernels(msl: &str) -> Vec<MslKernel> {
        let declared = |header: &str, decls: &[&str]| -> Vec<String> {
            let mut names = Vec::new();
            for decl in decls {
                for (at, _) in header.match_indices(decl) {
                    let ident: String = header[at + decl.len()..]
                        .bytes()
                        .take_while(|&b| is_ident_byte(b))
                        .map(char::from)
                        .collect();
                    names.push(ident);
                }
            }
            names
        };
        let mut kernels = Vec::new();
        let starts: Vec<usize> = msl.match_indices("kernel void ").map(|(i, _)| i).collect();
        for (k, &start) in starts.iter().enumerate() {
            let end = starts.get(k + 1).copied().unwrap_or(msl.len());
            let chunk = &msl[start..end];
            let name_end = chunk.find('(').expect("kernel parameter list");
            let body_start = chunk.find("\n{").expect("kernel body");
            let header = &chunk[..body_start];
            kernels.push(MslKernel {
                name: chunk["kernel void ".len()..name_end].to_string(),
                floats: declared(header, &["device const float *", "device float *"]),
                others: declared(
                    header,
                    &[
                        "device const GenWideFloat *",
                        "device GenWideFloat *",
                        "device const uint *",
                        "device uint *",
                    ],
                ),
                body: chunk[body_start..].to_string(),
            });
        }
        kernels
    }

    /// One generated MSL kernel: its name, its `f32` device buffers, its
    /// other (`GenWideFloat`, `uint`) device buffers, and its body.
    struct MslKernel {
        name: String,
        floats: Vec<String>,
        others: Vec<String>,
        body: String,
    }

    #[test]
    fn generated_msl_and_wgsl_flush_subnormals_explicitly() {
        let msl = generate_msl();
        let wgsl = generate_wgsl();
        let wide = generate_wgsl_prelude();
        assert_eq!(
            wgsl.matches("fn gen_flush_subnormal(").count(),
            0,
            "WGSL: the flush helper is the prelude's, not the math module's"
        );

        // One shared helper per language, the bit-level flush from
        // `ojas-kernels/src/wgsl/quant.wgsl`: no float multiply.
        for (lang, src, signature, bits) in [
            (
                "MSL",
                &msl,
                "inline float gen_flush_subnormal(float x)",
                "as_type<float>(w & 0x80000000u)",
            ),
            (
                "WGSL",
                &wide,
                "fn gen_flush_subnormal(x: f32) -> f32",
                "bitcast<f32>(w & 0x80000000u)",
            ),
        ] {
            assert_eq!(
                src.matches(signature).count(),
                1,
                "{lang}: the flush helper must be defined exactly once"
            );
            let helper = fn_text(src, signature);
            assert!(
                helper.contains("(w & 0x7f800000u) == 0u") && helper.contains(bits),
                "{lang}: the helper must map a zero exponent field to the signed zero from the bits:\n{helper}"
            );
            assert!(
                !helper.contains(" * "),
                "{lang}: the helper must not multiply:\n{helper}"
            );
        }

        // The wide-float helpers: one path, no float-multiply subnormal branch.
        for (lang, src, normalize, to_f32) in [
            (
                "MSL",
                &msl,
                "inline GenWideFloat gen_wide_normalize(",
                "inline float gen_wide_to_f32(",
            ),
            (
                "WGSL",
                &wide,
                "fn gen_wide_normalize(",
                "fn gen_wide_to_f32(",
            ),
        ] {
            let body = fn_text(src, normalize);
            assert!(
                body.contains(FLUSH_CALL),
                "{lang}: gen_wide_normalize must flush its input:\n{body}"
            );
            assert!(
                !body.contains("16777216"),
                "{lang}: gen_wide_normalize still rescales subnormals by 2^24:\n{body}"
            );
            let body = fn_text(src, to_f32);
            assert!(
                !body.contains("0x00800000u") && !body.contains("-150"),
                "{lang}: gen_wide_to_f32 still builds subnormal results:\n{body}"
            );
        }

        // Every f32 load from, and store to, a device buffer is flushed.
        let bindings_end = wgsl.find("const GEN_CHUNK").expect("WGSL binding block");
        let (examined, bad) = unflushed_accesses(&wgsl[bindings_end..], &WGSL_F32_BUFFERS);
        assert!(
            examined >= 100,
            "WGSL: only {examined} f32 buffer accesses found"
        );
        assert!(
            bad.is_empty(),
            "WGSL f32 buffer accesses without the flush:\n{}",
            bad.join("\n")
        );
        // ...and no wide-float or u32 buffer is passed through it.
        let (others, not_flushed) =
            unflushed_accesses(&wgsl[bindings_end..], &["wx0", "wy0", "uy0", "u0"]);
        assert!(
            others > 0,
            "WGSL: no wide-float or u32 buffer accesses found"
        );
        assert_eq!(
            not_flushed.len(),
            others,
            "WGSL: a wide-float or u32 buffer access goes through the f32 flush"
        );

        let kernels = msl_kernels(&msl);
        assert!(
            kernels.len() >= 45,
            "expected every MSL kernel, found {}",
            kernels.len()
        );
        let mut examined = 0usize;
        let mut bad = Vec::new();
        for kernel in &kernels {
            let names: Vec<&str> = kernel.floats.iter().map(String::as_str).collect();
            let (n, accesses) = unflushed_accesses(&kernel.body, &names);
            examined += n;
            for access in accesses {
                bad.push(format!("{}: {access}", kernel.name));
            }
            let names: Vec<&str> = kernel.others.iter().map(String::as_str).collect();
            let (n, not_flushed) = unflushed_accesses(&kernel.body, &names);
            assert_eq!(
                not_flushed.len(),
                n,
                "{}: a wide-float or uint buffer access goes through the f32 flush",
                kernel.name
            );
        }
        assert!(
            examined >= 100,
            "MSL: only {examined} f32 buffer accesses found"
        );
        assert!(
            bad.is_empty(),
            "MSL f32 buffer accesses without the flush:\n{}",
            bad.join("\n")
        );
    }

    /// The max-rescaled loss finish multiplies the scaled mean back up by the
    /// scale only through the wide-float rescale helpers, in both languages.
    ///
    /// This is structural: no host run can reproduce a shader compiler that
    /// reorders `s * (s * mean)` into `(s * s) * mean`, which is what made
    /// wgpu on Metal fault on a finite MSE. The behavioural check is
    /// `regression_losses_extreme_range_and_underflow_match_cpu_on_wgpu`.
    #[test]
    fn max_scaled_finish_rescales_only_through_the_wide_helpers() {
        let msl = generate_msl();
        let wgsl = generate_wgsl();
        // WGSL's helpers live in the prelude (generated_wide.wgsl), once.
        let wide = generate_wgsl_prelude();
        for (lang, src, helpers, finish, sig2, sig3) in [
            (
                "MSL",
                msl.as_str(),
                msl.as_str(),
                "kernel void ojas_gen_reduce_max_scaled_finish(",
                "inline float gen_rescale2(",
                "inline float gen_rescale3(",
            ),
            (
                "WGSL",
                wgsl.as_str(),
                wide.as_str(),
                "fn gen_reduce_max_scaled_finish(",
                "fn gen_rescale2(",
                "fn gen_rescale3(",
            ),
        ] {
            for sig in [sig2, sig3] {
                assert_eq!(
                    helpers.matches(sig).count(),
                    1,
                    "{lang}: `{sig}` must be defined exactly once"
                );
                if lang == "WGSL" {
                    assert_eq!(
                        src.matches(sig).count(),
                        0,
                        "WGSL: `{sig}` belongs to the prelude, not the math module"
                    );
                }
                let helper = balanced_fn_text(helpers, sig);
                assert!(
                    helper.contains("gen_wide_to_f32(gen_wide_mul(gen_wide_from_f32(a), "),
                    "{lang}: `{sig}` must multiply in the wide float:\n{helper}"
                );
                assert!(
                    !helper.contains(" * "),
                    "{lang}: `{sig}` must not multiply in f32:\n{helper}"
                );
            }
            let body = balanced_fn_text(src, finish);
            let assignments: Vec<&str> = body
                .lines()
                .map(str::trim)
                .filter(|l| l.starts_with("res = "))
                .collect();
            assert_eq!(
                assignments.len(),
                5,
                "{lang}: the finish has one result per loss branch (MSE, L1, 3 x Huber):\n{body}"
            );
            for line in &assignments {
                let rhs = line.trim_start_matches("res = ");
                assert!(
                    rhs.starts_with("gen_rescale2(") || rhs.starts_with("gen_rescale3("),
                    "{lang}: `{line}` rescales outside the wide-float helpers"
                );
                assert!(
                    !rhs.contains(" * ("),
                    "{lang}: `{line}` passes a nested f32 product to the helper"
                );
            }
            // The half-difference that sets and uses the scale is taken from the
            // bits, so it cannot be refactored into the overflowing 0.5 * (p - t).
            assert!(
                !src.contains("0.5 * p - 0.5 * t") && !src.contains("0.5f * p - 0.5f * t"),
                "{lang}: a max-scaled kernel still halves p and t in f32"
            );
            let half_diffs = src
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .filter(|l| l.contains("gen_half(p) - gen_half(t)"))
                .count();
            assert_eq!(
                half_diffs, 4,
                "{lang}: diff_max and the MSE, L1 and Huber partials each take one bit-level half-difference"
            );
        }
        // WGSL has no precise divide: a compiler dividing through a reciprocal
        // flushes 1 / m to zero once m > 2^126, so the partials divide by the
        // scale in the wide float (MSL's precise::divide is already exact).
        for partial in [
            "fn gen_mse_loss_fwd_partial(",
            "fn gen_l1_loss_fwd_partial(",
            "fn gen_huber_loss_fwd_partial(",
        ] {
            let body = balanced_fn_text(&wgsl, partial);
            assert!(
                body.contains("let u = gen_quot(gen_half(p) - gen_half(t), m);"),
                "WGSL `{partial}` must divide by the scale through gen_quot:\n{body}"
            );
            assert!(
                !body.contains("/ m"),
                "WGSL `{partial}` divides by the scale in f32:\n{body}"
            );
        }
        let quot = balanced_fn_text(&wide, "fn gen_quot(");
        assert!(
            quot.contains(
                "gen_wide_to_f32(gen_wide_div(gen_wide_from_f32(a), gen_wide_from_f32(b)))"
            ),
            "WGSL gen_quot must divide in the wide float:\n{quot}"
        );
        let half = balanced_fn_text(&wide, "fn gen_half(");
        assert!(
            half.contains("w - 0x00800000u") && !half.contains(" * "),
            "WGSL gen_half must halve from the bits:\n{half}"
        );
    }

    /// The MSE backward overflow fallback scales each operand before the
    /// subtraction through the wide float, so a shader compiler cannot factor
    /// `(s * p) - (s * t)` back into `s * (p - t)`, which overflows exactly
    /// when the fallback is taken. Structural, like the finish check above;
    /// the behavioural check is case 6 of
    /// `regression_losses_extreme_range_and_underflow_match_cpu_on_wgpu`.
    #[test]
    fn mse_backward_fallback_scales_through_the_wide_float() {
        let wgsl = generate_wgsl();
        let body = balanced_fn_text(&wgsl, "fn gen_mse_loss_bwd(");
        assert!(
            !body.contains("(s * p) - (s * t)"),
            "WGSL mse_loss_bwd still scales p and t in f32:\n{body}"
        );
        for operand in ["p", "t"] {
            let product = format!(
                "gen_wide_to_f32(gen_wide_mul(gen_wide_from_f32(s), gen_wide_from_f32({operand})))"
            );
            assert!(
                body.contains(&product),
                "WGSL mse_loss_bwd must scale `{operand}` in the wide float:\n{body}"
            );
        }
    }

    /// Every `f32` quotient the WGSL emitter writes from a spec goes through
    /// the prelude's `gen_quot`, never a bare `/`: wgpu's fast math divided
    /// 1e38 by 2e38 through a reciprocal that flushed to zero. Structural, as
    /// above (no host run reproduces the reciprocal); the behavioural check is
    /// `div_forward_matches_cpu_across_the_range_and_faults_where_it_does` in
    /// `ojas-wgpu`.
    ///
    /// The template text keeps a fixed allowlist of bare divisions, each
    /// safe for its operand range; a new one fails here until it is either
    /// routed through `gen_quot` or added with its reason.
    #[test]
    fn wgsl_divides_through_gen_quot_and_keeps_only_the_allowlisted_bare_divisions() {
        let wgsl = generate_wgsl();
        let wide = generate_wgsl_prelude();
        for (kernel, quotients) in [
            ("fn gen_div_fwd(", &["gen_quot(a, b)"][..]),
            ("fn gen_log_bwd(", &["gen_quot(g, x)"][..]),
        ] {
            let body = balanced_fn_text(&wgsl, kernel);
            for q in quotients {
                assert!(
                    body.contains(q),
                    "WGSL `{kernel}` must divide via `{q}`:\n{body}"
                );
            }
        }
        let allowed: &[(&str, &str)] = &[
            // Mantissas in [1, 2): the reciprocal cannot leave the normal range.
            (
                "return gen_wide_normalize(a.m / b.m, a.e - b.e);",
                "mantissa quotient",
            ),
            // gen_quot's own divide, behind its guard: |b| < 2^126 or b non-finite.
            ("return a / b;", "gen_quot below 2^126"),
            // A power of two: the reciprocal is exact.
            ("return f32(top24) / 16777216.0;", "uniform from 24 bits"),
            // u32 loop bound and index arithmetic.
            (
                "for (var j = 0u; j < GEN_CHUNK / 256u; j = j + 1u) {",
                "u32",
            ),
            ("let r = i / cols;", "u32"),
            // d_scaled is 1 or a normal gen_quot result <= 1, so 1 / d_scaled is finite.
            (
                "acc = acc + 0.5 * ua * (ua / d_scaled);",
                "Huber quadratic term",
            ),
            // den = p (1 - p) <= 1/4 with p a flushed f32 in (0, 1).
            (
                "let d_i = select(0.0, select(gen_nan(), num / den, in_open), dom_ok);",
                "BCE grad",
            ),
            // u = exp(-|x|) <= 1, so s in [1, 2] and d in [0, 1].
            (
                "let l1p = select(u * (log(s) / d), u * (1.0 - 0.5 * u), u < 1.0e-4);",
                "log1p",
            ),
            // Denominators in [1, 2].
            ("sig = 1.0 / (1.0 + exp(-x));", "sigmoid"),
            ("sig = e / (1.0 + e);", "sigmoid"),
            // pf(1u) is the element count as f32: at most 2^32, at least 1.
            ("let mean = total / pf(1u);", "mean of n"),
        ];
        let mut unexpected = Vec::new();
        for src in [&wgsl, &wide] {
            for line in src.lines().map(str::trim) {
                if line.starts_with("//") || !line.contains(" / ") {
                    continue;
                }
                if !allowed.iter().any(|(text, _)| *text == line) {
                    unexpected.push(line.to_string());
                }
            }
        }
        assert!(
            unexpected.is_empty(),
            "WGSL divisions outside gen_quot and the allowlist:\n{}",
            unexpected.join("\n")
        );
        // MSL divides with precise::divide; its gen_quot is defined, never called.
        let msl = generate_msl();
        assert_eq!(
            msl.matches("gen_quot(").count(),
            1,
            "MSL must define gen_quot and never call it"
        );
        assert!(msl.contains("precise::divide("));
    }

    /// Host-side oracle for the WGSL `gen_quot`: a model of the emitted text
    /// (the exponent guard, the target's `/` on one side and the GenWideFloat
    /// divide on the other) run with IEEE host division gives the FTZ'd IEEE
    /// quotient for zeros, subnormals, infinities, NaN and the divisors past
    /// 2^126. Only |b| in [2^126, 2^128) takes the wide divide. The GPU's own
    /// `/` is checked by the `ojas-wgpu` parity test.
    #[test]
    fn wgsl_gen_quot_model_matches_ieee_division() {
        fn ftz(x: f32) -> f32 {
            if x.is_subnormal() {
                f32::from_bits(x.to_bits() & 0x8000_0000)
            } else {
                x
            }
        }
        fn normalize(m_in: f32, e: i32) -> (f32, i32) {
            let m = ftz(m_in);
            let u = m.to_bits();
            let exp_bits = u & 0x7f80_0000;
            if exp_bits == 0x7f80_0000 || exp_bits == 0 {
                return (m, 0);
            }
            let de = ((u >> 23) & 0xff) as i32 - 127;
            (f32::from_bits((u & 0x807f_ffff) | 0x3f80_0000), e + de)
        }
        fn to_f32((m, e): (f32, i32)) -> f32 {
            let u = m.to_bits();
            if (u & 0x7f80_0000) == 0x7f80_0000 || (u & 0x7fff_ffff) == 0 {
                return m;
            }
            let sign = u & 0x8000_0000;
            if e > 127 {
                return f32::from_bits(sign | 0x7f80_0000);
            }
            if e >= -126 {
                return f32::from_bits((u & 0x807f_ffff) | (((e + 127) as u32) << 23));
            }
            f32::from_bits(sign)
        }
        // Returns the quotient and whether the wide divide produced it.
        fn model(a: f32, b: f32) -> (f32, bool) {
            let eb = b.to_bits() & 0x7f80_0000;
            if eb < 0x7e80_0000 || eb == 0x7f80_0000 {
                return (ftz(ftz(a) / ftz(b)), false);
            }
            let (am, ae) = normalize(a, 0);
            let (bm, be) = normalize(b, 0);
            (to_f32(normalize(am / bm, ae - be)), true)
        }
        let quot = balanced_fn_text(&generate_wgsl_prelude(), "fn gen_quot(").to_string();
        for needle in [
            "let eb = bitcast<u32>(b) & 0x7f800000u;",
            "if (eb < 0x7e800000u || eb == 0x7f800000u) {",
            "return a / b;",
            "return gen_wide_to_f32(gen_wide_div(gen_wide_from_f32(a), gen_wide_from_f32(b)));",
        ] {
            assert!(quot.contains(needle), "gen_quot lost `{needle}`:\n{quot}");
        }
        let two126 = f32::from_bits(0x7e80_0000);
        let samples = [
            0.0,
            -0.0,
            1.0,
            -3.5,
            7.0,
            1e-40,
            -1e-40,
            f32::MIN_POSITIVE,
            1e30,
            1e38,
            -2e38,
            3e38,
            two126,
            f32::from_bits(0x7e7f_ffff),
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let mut wide_taken = 0;
        for &a in &samples {
            for &b in &samples {
                let want = ftz(ftz(a) / ftz(b));
                let (got, wide) = model(a, b);
                let in_band = b.is_finite() && b.abs() >= two126;
                assert_eq!(wide, in_band, "{a:e} / {b:e}: wide path taken = {wide}");
                wide_taken += usize::from(wide);
                if want.is_nan() {
                    assert!(got.is_nan(), "{a:e} / {b:e} gave {got:e}, want NaN");
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "{a:e} / {b:e} gave {got:e}, want {want:e}"
                    );
                }
            }
        }
        assert!(wide_taken > 0);
    }

    /// Host-side oracle for the emitted `gen_half`: it is exactly `0.5 * x`
    /// whenever that is normal, the zero of `x`'s sign when it would be
    /// subnormal (the FTZ contract), and leaves inf and NaN alone.
    #[test]
    fn gen_half_bit_pattern_matches_an_ftz_half() {
        fn half_bits(x: f32) -> f32 {
            let w = x.to_bits();
            let e = w & 0x7f80_0000;
            if e == 0x7f80_0000 {
                return x;
            }
            if e <= 0x0080_0000 {
                return f32::from_bits(w & 0x8000_0000);
            }
            f32::from_bits(w - 0x0080_0000)
        }
        let src = generate_wgsl_prelude();
        let half = balanced_fn_text(&src, "fn gen_half(");
        for needle in [
            "e == 0x7f800000u",
            "e <= 0x00800000u",
            "w & 0x80000000u",
            "w - 0x00800000u",
        ] {
            assert!(half.contains(needle), "gen_half lost `{needle}`:\n{half}");
        }
        let samples = [
            f32::MAX,
            -f32::MAX,
            1e20,
            -3.5,
            1.0,
            f32::MIN_POSITIVE * 2.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-40,
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for x in samples {
            let want = {
                let h = 0.5 * x;
                if h.is_subnormal() {
                    f32::from_bits(h.to_bits() & 0x8000_0000)
                } else if x.is_subnormal() {
                    f32::from_bits(x.to_bits() & 0x8000_0000)
                } else {
                    h
                }
            };
            assert_eq!(half_bits(x).to_bits(), want.to_bits(), "gen_half({x:e})");
        }
        assert!(half_bits(f32::NAN).is_nan());
    }
}
