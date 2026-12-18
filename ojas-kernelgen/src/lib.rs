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
}
