//! Declarative specifications for all generated GPU kernels.
//!
//! - 20 shared ops (emitted to WGSL, MSL, CUDA C, and Rust host mirrors):
//!   `sub`, `div`, `pow`, `sqrt`, `exp`, `log`, `dropout`, `mse_loss`, `l1_loss`, `huber_loss`
//!   (forward and backward).
//! - 18 additional ops for CUDA C and Rust host mirrors:
//!   `relu`, `gelu_erf`, `gelu_tanh`, `tanh`, `broadcast_add`, `broadcast_mul`,
//!   `reduce_sum`, `reduce_mean`, `softmax` (forward and backward).

use crate::ir::{
    binary, check_finite, f32_lit, let_bool, let_f32, let_wide, load, nan_f32, narrow, param,
    param_f32, param_u32, read_f32, select, store, unary, var, wide_lit, widen, write_f32,
    BinaryOp, BroadcastOp, Expr, KernelKind, KernelSpec, ReduceKind, TargetMask, UnaryOp,
};

/// Returns all kernel specifications in canonical deterministic order.
pub fn all_specs() -> Vec<KernelSpec> {
    let mut specs = shared_specs();
    specs.extend(cuda_extended_specs());
    specs
}

/// The 20 shared math, dropout, and regression loss ops targeted at all backends.
pub fn shared_specs() -> Vec<KernelSpec> {
    use BinaryOp::*;
    use UnaryOp::*;

    vec![
        // 1. sub_forward: y0 = x0 - x1
        KernelSpec {
            op_name: "sub_forward",
            kernel_name: "sub_fwd",
            doc: "Elementwise subtraction y = a - b.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("a", load("x0")),
                    let_f32("b", load("x1")),
                    check_finite(var("a")),
                    check_finite(var("b")),
                    store("y0", binary(Sub, var("a"), var("b"))),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 2. sub_backward: y0 = g, y1 = -g (also checks x0, x1 for non-finite)
        KernelSpec {
            op_name: "sub_backward",
            kernel_name: "sub_bwd",
            doc: "Subtraction backward: ga = g, gb = -g.",
            buffers: vec![
                read_f32("x0"),
                read_f32("x1"),
                read_f32("x2"),
                write_f32("y0"),
                write_f32("y1"),
            ],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    check_finite(load("x0")),
                    check_finite(load("x1")),
                    let_f32("g", load("x2")),
                    check_finite(var("g")),
                    store("y0", var("g")),
                    store("y1", unary(Neg, var("g"))),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 3. div_forward: y0 = if b == 0 { NaN } else { a / b }
        KernelSpec {
            op_name: "div_forward",
            kernel_name: "div_fwd",
            doc: "Elementwise division y = a / b (b == 0 produces NaN fault).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("a", load("x0")),
                    let_f32("b", load("x1")),
                    check_finite(var("a")),
                    check_finite(var("b")),
                    let_f32(
                        "out",
                        select(
                            binary(Eq, var("b"), f32_lit(0.0)),
                            nan_f32(),
                            binary(Div, var("a"), var("b")),
                        ),
                    ),
                    store("y0", var("out")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 4. div_backward: ga = g / b, gb = (-g * a) / (b * b) in WideFloat
        KernelSpec {
            op_name: "div_backward",
            kernel_name: "div_bwd",
            doc: "Division backward: ga = g / b, gb = -g * a / (b * b).",
            buffers: vec![
                read_f32("x0"),
                read_f32("x1"),
                read_f32("x2"),
                write_f32("y0"),
                write_f32("y1"),
            ],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("a", load("x0")),
                    let_f32("b", load("x1")),
                    let_f32("g", load("x2")),
                    check_finite(var("a")),
                    check_finite(var("b")),
                    check_finite(var("g")),
                    let_bool("zero_b", binary(Eq, var("b"), f32_lit(0.0))),
                    let_wide("aw", widen(var("a"))),
                    let_wide("bw", widen(var("b"))),
                    let_wide("gw", widen(var("g"))),
                    let_f32(
                        "ga",
                        select(
                            var("zero_b"),
                            nan_f32(),
                            narrow(binary(Div, var("gw"), var("bw"))),
                        ),
                    ),
                    let_f32(
                        "gb",
                        select(
                            var("zero_b"),
                            nan_f32(),
                            narrow(binary(
                                Div,
                                binary(Mul, unary(Neg, var("gw")), var("aw")),
                                binary(Mul, var("bw"), var("bw")),
                            )),
                        ),
                    ),
                    store("y0", var("ga")),
                    store("y1", var("gb")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 5. pow_forward: y0 = pow(x, exponent)
        KernelSpec {
            op_name: "pow_forward",
            kernel_name: "pow_fwd",
            doc: "Elementwise power y = x^exponent.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![param_f32("exponent")],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    store("y0", binary(Pow, var("x"), param("exponent"))),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 6. pow_backward: y0 = g * exponent * x^(exponent - 1) in WideFloat
        KernelSpec {
            op_name: "pow_backward",
            kernel_name: "pow_bwd",
            doc: "Power backward: dx = g * exponent * x^(exponent - 1).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![param_f32("exponent")],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("g", load("x1")),
                    let_f32("e", param("exponent")),
                    check_finite(var("x")),
                    check_finite(var("g")),
                    let_wide("xw", widen(var("x"))),
                    let_wide("gw", widen(var("g"))),
                    let_wide("ew", widen(var("e"))),
                    let_f32(
                        "dx",
                        select(
                            binary(Eq, var("e"), f32_lit(0.0)),
                            f32_lit(0.0),
                            select(
                                binary(Eq, var("e"), f32_lit(1.0)),
                                var("g"),
                                select(
                                    binary(Eq, var("e"), f32_lit(2.0)),
                                    narrow(binary(
                                        Mul,
                                        binary(Mul, wide_lit(2.0), var("xw")),
                                        var("gw"),
                                    )),
                                    narrow(binary(
                                        Mul,
                                        binary(Mul, var("gw"), var("ew")),
                                        widen(binary(
                                            Pow,
                                            var("x"),
                                            binary(Sub, var("e"), f32_lit(1.0)),
                                        )),
                                    )),
                                ),
                            ),
                        ),
                    ),
                    store("y0", var("dx")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 7. sqrt_forward: y0 = if x < 0 { NaN } else { sqrt(x) }
        KernelSpec {
            op_name: "sqrt_forward",
            kernel_name: "sqrt_fwd",
            doc: "Elementwise square root y = sqrt(x) (negative x faults).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    let_f32(
                        "out",
                        select(
                            binary(Lt, var("x"), f32_lit(0.0)),
                            nan_f32(),
                            unary(Sqrt, var("x")),
                        ),
                    ),
                    store("y0", var("out")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 8. sqrt_backward: y0 = if output <= 0 { NaN } else { g / (2 * output) } in WideFloat
        KernelSpec {
            op_name: "sqrt_backward",
            kernel_name: "sqrt_bwd",
            doc: "Square root backward from saved output: dx = g / (2 * output).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("y", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("y")),
                    check_finite(var("g")),
                    let_f32(
                        "dx",
                        select(
                            binary(Le, var("y"), f32_lit(0.0)),
                            nan_f32(),
                            narrow(binary(
                                Div,
                                widen(var("g")),
                                binary(Mul, wide_lit(2.0), widen(var("y"))),
                            )),
                        ),
                    ),
                    store("y0", var("dx")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 9. exp_forward: y0 = exp(x)
        KernelSpec {
            op_name: "exp_forward",
            kernel_name: "exp_fwd",
            doc: "Elementwise exponential y = exp(x).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    store("y0", unary(Exp, var("x"))),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 10. exp_backward: y0 = g * output
        KernelSpec {
            op_name: "exp_backward",
            kernel_name: "exp_bwd",
            doc: "Exponential backward from saved output: dx = g * output.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("y", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("y")),
                    check_finite(var("g")),
                    store("y0", binary(Mul, var("g"), var("y"))),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 11. log_forward: y0 = if x <= 0 { NaN } else { ln(x) }
        KernelSpec {
            op_name: "log_forward",
            kernel_name: "log_fwd",
            doc: "Elementwise natural logarithm y = ln(x) (x <= 0 faults).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    let_f32(
                        "out",
                        select(
                            binary(Le, var("x"), f32_lit(0.0)),
                            nan_f32(),
                            unary(Log, var("x")),
                        ),
                    ),
                    store("y0", var("out")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 12. log_backward: y0 = if x <= 0 { NaN } else { g / x }
        KernelSpec {
            op_name: "log_backward",
            kernel_name: "log_bwd",
            doc: "Natural logarithm backward: dx = g / x (x <= 0 faults).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("x")),
                    check_finite(var("g")),
                    let_f32(
                        "dx",
                        select(
                            binary(Le, var("x"), f32_lit(0.0)),
                            nan_f32(),
                            binary(Div, var("g"), var("x")),
                        ),
                    ),
                    store("y0", var("dx")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 13. dropout_forward: deterministic counter-based SplitMix64 inverted dropout
        KernelSpec {
            op_name: "dropout_forward",
            kernel_name: "dropout_fwd",
            doc: "Deterministic inverted dropout with SplitMix64 counter RNG.",
            buffers: vec![read_f32("x0"), write_f32("y0"), write_f32("y1")],
            params: vec![
                param_f32("p"),
                param_f32("scale"),
                param_u32("base_lo"),
                param_u32("base_hi"),
            ],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    let_f32("p_val", param("p")),
                    let_f32("scale_val", param("scale")),
                    let_f32(
                        "u",
                        Expr::SplitMix64Uniform {
                            base_lo_param: "base_lo",
                            base_hi_param: "base_hi",
                        },
                    ),
                    let_bool(
                        "keep",
                        binary(
                            Or,
                            binary(Eq, var("p_val"), f32_lit(0.0)),
                            binary(Ge, var("u"), var("p_val")),
                        ),
                    ),
                    let_f32(
                        "m",
                        select(
                            binary(Eq, var("p_val"), f32_lit(0.0)),
                            f32_lit(1.0),
                            select(var("keep"), var("scale_val"), f32_lit(0.0)),
                        ),
                    ),
                    let_f32(
                        "out",
                        select(
                            binary(Eq, var("p_val"), f32_lit(0.0)),
                            var("x"),
                            select(
                                var("keep"),
                                binary(Mul, var("x"), var("scale_val")),
                                f32_lit(0.0),
                            ),
                        ),
                    ),
                    store("y0", var("out")),
                    store("y1", var("m")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 14. dropout_backward: y0 = if m == 0 { 0 } else { g * m }
        KernelSpec {
            op_name: "dropout_backward",
            kernel_name: "dropout_bwd",
            doc: "Dropout backward: dx = (mask == 0) ? 0 : g * mask.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("m", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("m")),
                    check_finite(var("g")),
                    let_f32(
                        "dx",
                        select(
                            binary(Eq, var("m"), f32_lit(0.0)),
                            f32_lit(0.0),
                            binary(Mul, var("g"), var("m")),
                        ),
                    ),
                    store("y0", var("dx")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 15. mse_loss_forward: mean((pred - target)^2)
        KernelSpec {
            op_name: "mse_loss_forward",
            kernel_name: "mse_loss_fwd",
            doc: "Mean squared error loss reduction: mean((pred - target)^2).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::BlockReduceMean {
                map_stmts: vec![
                    let_f32("p", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("p")),
                    check_finite(var("t")),
                    let_f32("d", binary(Sub, var("p"), var("t"))),
                ],
                term: binary(Mul, var("d"), var("d")),
            },
            targets: TargetMask::ALL,
        },
        // 16. mse_loss_backward: 2 * (pred - target) / N
        KernelSpec {
            op_name: "mse_loss_backward",
            kernel_name: "mse_loss_bwd",
            doc: "MSE loss backward: dpred = (2 / N) * (pred - target).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![param_f32("scale")],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("p", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("p")),
                    check_finite(var("t")),
                    store(
                        "y0",
                        binary(Mul, param("scale"), binary(Sub, var("p"), var("t"))),
                    ),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 17. l1_loss_forward: mean(|pred - target|)
        KernelSpec {
            op_name: "l1_loss_forward",
            kernel_name: "l1_loss_fwd",
            doc: "Mean absolute error loss reduction: mean(|pred - target|).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::BlockReduceMean {
                map_stmts: vec![
                    let_f32("p", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("p")),
                    check_finite(var("t")),
                ],
                term: unary(Abs, binary(Sub, var("p"), var("t"))),
            },
            targets: TargetMask::ALL,
        },
        // 18. l1_loss_backward: sign(pred - target) / N
        KernelSpec {
            op_name: "l1_loss_backward",
            kernel_name: "l1_loss_bwd",
            doc: "L1 loss backward: dpred = sign(pred - target) / N.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![param_f32("inv_n")],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("p", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("p")),
                    check_finite(var("t")),
                    let_f32("d", binary(Sub, var("p"), var("t"))),
                    let_f32("s", param("inv_n")),
                    let_f32(
                        "dx",
                        select(
                            binary(Gt, var("d"), f32_lit(0.0)),
                            var("s"),
                            select(
                                binary(Lt, var("d"), f32_lit(0.0)),
                                unary(Neg, var("s")),
                                f32_lit(0.0),
                            ),
                        ),
                    ),
                    store("y0", var("dx")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 19. huber_loss_forward: mean(huber(pred - target, delta))
        KernelSpec {
            op_name: "huber_loss_forward",
            kernel_name: "huber_loss_fwd",
            doc: "Huber loss reduction with threshold delta > 0.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![param_f32("delta")],
            kind: KernelKind::BlockReduceMean {
                map_stmts: vec![
                    let_f32("p", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("p")),
                    check_finite(var("t")),
                    let_f32("a", unary(Abs, binary(Sub, var("p"), var("t")))),
                    let_f32("dd", param("delta")),
                ],
                term: select(
                    binary(Le, var("a"), var("dd")),
                    binary(Mul, f32_lit(0.5), binary(Mul, var("a"), var("a"))),
                    binary(
                        Mul,
                        var("dd"),
                        binary(Sub, var("a"), binary(Mul, f32_lit(0.5), var("dd"))),
                    ),
                ),
            },
            targets: TargetMask::ALL,
        },
        // 20. huber_loss_backward: clamp(pred - target, -delta, delta) / N
        KernelSpec {
            op_name: "huber_loss_backward",
            kernel_name: "huber_loss_bwd",
            doc: "Huber loss backward: dpred = clamp(pred - target, -delta, delta) / N.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![param_f32("delta"), param_f32("inv_n")],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("p", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("p")),
                    check_finite(var("t")),
                    let_f32("d", binary(Sub, var("p"), var("t"))),
                    let_f32("dd", param("delta")),
                    let_f32(
                        "g",
                        select(
                            binary(Le, unary(Abs, var("d")), var("dd")),
                            var("d"),
                            select(
                                binary(Gt, var("d"), f32_lit(0.0)),
                                var("dd"),
                                unary(Neg, var("dd")),
                            ),
                        ),
                    ),
                    store("y0", binary(Mul, var("g"), param("inv_n"))),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 21. bce_loss_forward: -mean(t * ln(p) + (1 - t) * ln(1 - p))
        KernelSpec {
            op_name: "bce_loss_forward",
            kernel_name: "bce_loss_fwd",
            doc: "Binary cross-entropy loss reduction: -mean(t * ln(p) + (1 - t) * ln(1 - p)).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::BlockReduceMean {
                map_stmts: vec![
                    let_f32("p", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("p")),
                    check_finite(var("t")),
                    let_bool(
                        "dom_ok",
                        binary(
                            And,
                            binary(
                                And,
                                binary(Ge, var("p"), f32_lit(0.0)),
                                binary(Le, var("p"), f32_lit(1.0)),
                            ),
                            binary(
                                And,
                                binary(Ge, var("t"), f32_lit(0.0)),
                                binary(Le, var("t"), f32_lit(1.0)),
                            ),
                        ),
                    ),
                    let_f32(
                        "term1",
                        select(
                            binary(Eq, var("t"), f32_lit(0.0)),
                            f32_lit(0.0),
                            select(
                                binary(Eq, var("p"), f32_lit(0.0)),
                                nan_f32(),
                                binary(Mul, var("t"), unary(Log, var("p"))),
                            ),
                        ),
                    ),
                    let_f32(
                        "term2",
                        select(
                            binary(Eq, var("t"), f32_lit(1.0)),
                            f32_lit(0.0),
                            select(
                                binary(Eq, var("p"), f32_lit(1.0)),
                                nan_f32(),
                                binary(
                                    Mul,
                                    binary(Sub, f32_lit(1.0), var("t")),
                                    unary(Log, binary(Sub, f32_lit(1.0), var("p"))),
                                ),
                            ),
                        ),
                    ),
                ],
                term: select(
                    var("dom_ok"),
                    unary(Neg, binary(Add, var("term1"), var("term2"))),
                    nan_f32(),
                ),
            },
            targets: TargetMask::ALL,
        },
        // 22. bce_loss_backward: (p - t) / (p * (1 - p) * N)
        KernelSpec {
            op_name: "bce_loss_backward",
            kernel_name: "bce_loss_bwd",
            doc: "BCE loss backward: dpred = (pred - target) / (pred * (1 - pred) * N).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![param_f32("inv_n")],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("p", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("p")),
                    check_finite(var("t")),
                    let_bool(
                        "dom_ok",
                        binary(
                            And,
                            binary(
                                And,
                                binary(Gt, var("p"), f32_lit(0.0)),
                                binary(Lt, var("p"), f32_lit(1.0)),
                            ),
                            binary(
                                And,
                                binary(Ge, var("t"), f32_lit(0.0)),
                                binary(Le, var("t"), f32_lit(1.0)),
                            ),
                        ),
                    ),
                    let_f32(
                        "dx",
                        select(
                            var("dom_ok"),
                            binary(
                                Mul,
                                binary(
                                    Div,
                                    binary(Sub, var("p"), var("t")),
                                    binary(Mul, var("p"), binary(Sub, f32_lit(1.0), var("p"))),
                                ),
                                param("inv_n"),
                            ),
                            nan_f32(),
                        ),
                    ),
                    store("y0", var("dx")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 23. bce_with_logits_forward: mean(max(x, 0) - x * t + ln(1 + exp(-|x|)))
        KernelSpec {
            op_name: "bce_with_logits_forward",
            kernel_name: "bce_with_logits_fwd",
            doc: "Numerically stable BCE-with-logits forward reduction.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::BlockReduceMean {
                map_stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("x")),
                    check_finite(var("t")),
                    let_f32("mx", binary(Max, var("x"), f32_lit(0.0))),
                    let_f32("ax", unary(Abs, var("x"))),
                    let_f32(
                        "l1p",
                        unary(
                            Log,
                            binary(Add, f32_lit(1.0), unary(Exp, unary(Neg, var("ax")))),
                        ),
                    ),
                ],
                term: binary(
                    Add,
                    binary(Sub, var("mx"), binary(Mul, var("x"), var("t"))),
                    var("l1p"),
                ),
            },
            targets: TargetMask::ALL,
        },
        // 24. bce_with_logits_backward: (sigmoid(x) - t) / N
        KernelSpec {
            op_name: "bce_with_logits_backward",
            kernel_name: "bce_with_logits_bwd",
            doc: "BCE-with-logits backward: dlogits = (sigmoid(x) - t) / N.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![param_f32("inv_n")],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("t", load("x1")),
                    check_finite(var("x")),
                    check_finite(var("t")),
                    let_f32(
                        "sig",
                        select(
                            binary(Ge, var("x"), f32_lit(0.0)),
                            binary(
                                Div,
                                f32_lit(1.0),
                                binary(Add, f32_lit(1.0), unary(Exp, unary(Neg, var("x")))),
                            ),
                            binary(
                                Div,
                                unary(Exp, var("x")),
                                binary(Add, f32_lit(1.0), unary(Exp, var("x"))),
                            ),
                        ),
                    ),
                    store(
                        "y0",
                        binary(Mul, binary(Sub, var("sig"), var("t")), param("inv_n")),
                    ),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 25. bce_loss_with_opts_forward
        KernelSpec {
            op_name: "bce_loss_with_opts_forward",
            kernel_name: "bce_loss_opts_fwd",
            doc: "Configurable BCE loss forward (pos_weight, weight, mask, reduction).",
            buffers: vec![
                read_f32("x0"),
                read_f32("x1"),
                read_f32("x2"),
                read_f32("x3"),
                read_f32("x4"),
                write_f32("y0"),
                write_f32("y1"),
            ],
            params: vec![],
            kind: KernelKind::BceOptsForward { from_logits: false },
            targets: TargetMask::ALL,
        },
        // 26. bce_loss_with_opts_backward
        KernelSpec {
            op_name: "bce_loss_with_opts_backward",
            kernel_name: "bce_loss_opts_bwd",
            doc: "Configurable BCE loss backward (pos_weight, weight, mask, grad_output).",
            buffers: vec![
                read_f32("x0"),
                read_f32("x1"),
                read_f32("x2"),
                read_f32("x3"),
                read_f32("x4"),
                read_f32("x5"),
                write_f32("y0"),
            ],
            params: vec![],
            kind: KernelKind::BceOptsBackward { from_logits: false },
            targets: TargetMask::ALL,
        },
        // 27. bce_with_logits_with_opts_forward
        KernelSpec {
            op_name: "bce_with_logits_with_opts_forward",
            kernel_name: "bce_with_logits_opts_fwd",
            doc: "Configurable BCE-with-logits forward (pos_weight, weight, mask, reduction).",
            buffers: vec![
                read_f32("x0"),
                read_f32("x1"),
                read_f32("x2"),
                read_f32("x3"),
                read_f32("x4"),
                write_f32("y0"),
                write_f32("y1"),
            ],
            params: vec![],
            kind: KernelKind::BceOptsForward { from_logits: true },
            targets: TargetMask::ALL,
        },
        // 28. bce_with_logits_with_opts_backward
        KernelSpec {
            op_name: "bce_with_logits_with_opts_backward",
            kernel_name: "bce_with_logits_opts_bwd",
            doc: "Configurable BCE-with-logits backward (pos_weight, weight, mask, grad_output).",
            buffers: vec![
                read_f32("x0"),
                read_f32("x1"),
                read_f32("x2"),
                read_f32("x3"),
                read_f32("x4"),
                read_f32("x5"),
                write_f32("y0"),
            ],
            params: vec![],
            kind: KernelKind::BceOptsBackward { from_logits: true },
            targets: TargetMask::ALL,
        },
        // 29. kl_div_forward: mean(q * (ln(q) - log_probs))
        KernelSpec {
            op_name: "kl_div_forward",
            kernel_name: "kl_div_fwd",
            doc: "KL divergence forward reduction: mean(targets * (ln(targets) - log_probs)).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::BlockReduceMean {
                map_stmts: vec![
                    let_f32("lp", load("x0")),
                    let_f32("q", load("x1")),
                    check_finite(var("lp")),
                    check_finite(var("q")),
                ],
                term: select(
                    binary(Lt, var("q"), f32_lit(0.0)),
                    nan_f32(),
                    select(
                        binary(Eq, var("q"), f32_lit(0.0)),
                        f32_lit(0.0),
                        binary(Mul, var("q"), binary(Sub, unary(Log, var("q")), var("lp"))),
                    ),
                ),
            },
            targets: TargetMask::ALL,
        },
        // 30. kl_div_backward: -targets / N
        KernelSpec {
            op_name: "kl_div_backward",
            kernel_name: "kl_div_bwd",
            doc: "KL divergence backward: dlog_probs = -targets / N.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![param_f32("inv_n")],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("lp", load("x0")),
                    let_f32("q", load("x1")),
                    check_finite(var("lp")),
                    check_finite(var("q")),
                    let_f32(
                        "dx",
                        select(
                            binary(Lt, var("q"), f32_lit(0.0)),
                            nan_f32(),
                            select(
                                binary(Eq, var("q"), f32_lit(0.0)),
                                f32_lit(0.0),
                                binary(Mul, unary(Neg, var("q")), param("inv_n")),
                            ),
                        ),
                    ),
                    store("y0", var("dx")),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 31. log_softmax_forward
        KernelSpec {
            op_name: "log_softmax_forward",
            kernel_name: "log_softmax_fwd",
            doc: "Numerically stable row-wise log-softmax forward.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::RowLogSoftmaxForward,
            targets: TargetMask::ALL,
        },
        // 32. log_softmax_backward
        KernelSpec {
            op_name: "log_softmax_backward",
            kernel_name: "log_softmax_bwd",
            doc: "Row-wise log-softmax backward: dx = g - exp(y) * sum(g).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::RowLogSoftmaxBackward,
            targets: TargetMask::ALL,
        },
        // 33. nll_loss_forward
        KernelSpec {
            op_name: "nll_loss_forward",
            kernel_name: "nll_loss_fwd",
            doc: "Negative log-likelihood forward reduction over log_probs and u32 targets.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::NllLossForward,
            targets: TargetMask::ALL,
        },
        // 34. nll_loss_backward
        KernelSpec {
            op_name: "nll_loss_backward",
            kernel_name: "nll_loss_bwd",
            doc: "Negative log-likelihood backward scattering -1/valid to target indices.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::NllLossBackward,
            targets: TargetMask::ALL,
        },
        // 35. log_sigmoid_forward: y0 = log(sigmoid(x)) via stable Sterbenz log1p(exp(-|x|))
        KernelSpec {
            op_name: "log_sigmoid_forward",
            kernel_name: "log_sigmoid_fwd",
            doc: "Numerically stable elementwise log(sigmoid(x)).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    let_f32("u", unary(Exp, unary(Neg, unary(Abs, var("x"))))),
                    let_f32("s", binary(Add, f32_lit(1.0), var("u"))),
                    let_f32("d", binary(Sub, var("s"), f32_lit(1.0))),
                    let_f32(
                        "lp",
                        select(
                            binary(Eq, var("d"), f32_lit(0.0)),
                            var("u"),
                            binary(Mul, var("u"), binary(Div, unary(Log, var("s")), var("d"))),
                        ),
                    ),
                    store(
                        "y0",
                        select(
                            binary(Ge, var("x"), f32_lit(0.0)),
                            unary(Neg, var("lp")),
                            binary(Sub, var("x"), var("lp")),
                        ),
                    ),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 36. log_sigmoid_backward: y0 = g * sigmoid(-x)
        KernelSpec {
            op_name: "log_sigmoid_backward",
            kernel_name: "log_sigmoid_bwd",
            doc: "Log-sigmoid backward: dx = g * sigmoid(-x).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("x")),
                    check_finite(var("g")),
                    let_f32("u", unary(Exp, unary(Neg, unary(Abs, var("x"))))),
                    let_f32("denom", binary(Add, f32_lit(1.0), var("u"))),
                    let_f32(
                        "s_neg",
                        select(
                            binary(Ge, var("x"), f32_lit(0.0)),
                            binary(Div, var("u"), var("denom")),
                            binary(Div, f32_lit(1.0), var("denom")),
                        ),
                    ),
                    store("y0", binary(Mul, var("g"), var("s_neg"))),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 37. softplus_forward: y0 = log(1 + exp(x)) via stable Sterbenz log1p(exp(-|x|))
        KernelSpec {
            op_name: "softplus_forward",
            kernel_name: "softplus_fwd",
            doc: "Numerically stable elementwise softplus(x) = log(1 + exp(x)).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    let_f32("u", unary(Exp, unary(Neg, unary(Abs, var("x"))))),
                    let_f32("s", binary(Add, f32_lit(1.0), var("u"))),
                    let_f32("d", binary(Sub, var("s"), f32_lit(1.0))),
                    let_f32(
                        "lp",
                        select(
                            binary(Eq, var("d"), f32_lit(0.0)),
                            var("u"),
                            binary(Mul, var("u"), binary(Div, unary(Log, var("s")), var("d"))),
                        ),
                    ),
                    store(
                        "y0",
                        select(
                            binary(Ge, var("x"), f32_lit(0.0)),
                            binary(Add, var("x"), var("lp")),
                            var("lp"),
                        ),
                    ),
                ],
            },
            targets: TargetMask::ALL,
        },
        // 38. softplus_backward: y0 = g * sigmoid(x)
        KernelSpec {
            op_name: "softplus_backward",
            kernel_name: "softplus_bwd",
            doc: "Softplus backward: dx = g * sigmoid(x).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("x")),
                    check_finite(var("g")),
                    let_f32("u", unary(Exp, unary(Neg, unary(Abs, var("x"))))),
                    let_f32("denom", binary(Add, f32_lit(1.0), var("u"))),
                    let_f32(
                        "sig",
                        select(
                            binary(Ge, var("x"), f32_lit(0.0)),
                            binary(Div, f32_lit(1.0), var("denom")),
                            binary(Div, var("u"), var("denom")),
                        ),
                    ),
                    store("y0", binary(Mul, var("g"), var("sig"))),
                ],
            },
            targets: TargetMask::ALL,
        },
    ]
}

/// The 18 additional activations, broadcasts, reductions, and softmax ops
/// emitted for CUDA C and Rust host mirrors.
pub fn cuda_extended_specs() -> Vec<KernelSpec> {
    use BinaryOp::*;
    use UnaryOp::*;

    // Constants for GELU (erf and tanh approximations).
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2; // 0.70710678
    const INV_SQRT_2PI: f32 = 0.398_942_3; // 1 / sqrt(2 * pi)
    const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2 / pi)
    const GELU_TANH_C: f32 = 0.044_715;

    vec![
        // 21. relu_forward
        KernelSpec {
            op_name: "relu_forward",
            kernel_name: "relu_fwd",
            doc: "ReLU activation forward: y = max(x, 0).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    store(
                        "y0",
                        select(binary(Lt, var("x"), f32_lit(0.0)), f32_lit(0.0), var("x")),
                    ),
                ],
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 22. relu_backward
        KernelSpec {
            op_name: "relu_backward",
            kernel_name: "relu_bwd",
            doc: "ReLU activation backward: dx = (x > 0) ? g : 0.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("x")),
                    check_finite(var("g")),
                    store(
                        "y0",
                        select(binary(Gt, var("x"), f32_lit(0.0)), var("g"), f32_lit(0.0)),
                    ),
                ],
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 23. tanh_forward
        KernelSpec {
            op_name: "tanh_forward",
            kernel_name: "tanh_fwd",
            doc: "Hyperbolic tangent forward: y = tanh(x).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    store("y0", unary(Tanh, var("x"))),
                ],
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 24. tanh_backward: dx = g * (1 - y * y)
        KernelSpec {
            op_name: "tanh_backward",
            kernel_name: "tanh_bwd",
            doc: "Hyperbolic tangent backward from saved output: dx = g * (1 - y * y).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("y", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("y")),
                    check_finite(var("g")),
                    store(
                        "y0",
                        binary(
                            Mul,
                            var("g"),
                            binary(Sub, f32_lit(1.0), binary(Mul, var("y"), var("y"))),
                        ),
                    ),
                ],
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 25. gelu_erf_forward: 0.5 * x * (1 + erf(x / sqrt(2)))
        KernelSpec {
            op_name: "gelu_erf_forward",
            kernel_name: "gelu_erf_fwd",
            doc: "Exact GELU forward: 0.5 * x * (1 + erf(x / sqrt(2))).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    let_f32(
                        "cdf",
                        binary(
                            Mul,
                            f32_lit(0.5),
                            binary(
                                Add,
                                f32_lit(1.0),
                                unary(Erf, binary(Mul, var("x"), f32_lit(INV_SQRT_2))),
                            ),
                        ),
                    ),
                    store("y0", binary(Mul, var("x"), var("cdf"))),
                ],
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 26. gelu_erf_backward: g * (0.5 * (1 + erf(x / sqrt(2))) + x * exp(-0.5 * x * x) / sqrt(2*pi))
        KernelSpec {
            op_name: "gelu_erf_backward",
            kernel_name: "gelu_erf_bwd",
            doc: "Exact GELU backward.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("x")),
                    check_finite(var("g")),
                    let_f32(
                        "cdf",
                        binary(
                            Mul,
                            f32_lit(0.5),
                            binary(
                                Add,
                                f32_lit(1.0),
                                unary(Erf, binary(Mul, var("x"), f32_lit(INV_SQRT_2))),
                            ),
                        ),
                    ),
                    let_f32(
                        "pdf",
                        binary(
                            Mul,
                            f32_lit(INV_SQRT_2PI),
                            unary(
                                Exp,
                                binary(Mul, f32_lit(-0.5), binary(Mul, var("x"), var("x"))),
                            ),
                        ),
                    ),
                    store(
                        "y0",
                        binary(
                            Mul,
                            var("g"),
                            binary(Add, var("cdf"), binary(Mul, var("x"), var("pdf"))),
                        ),
                    ),
                ],
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 27. gelu_tanh_forward: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        KernelSpec {
            op_name: "gelu_tanh_forward",
            kernel_name: "gelu_tanh_fwd",
            doc: "Tanh-approximate GELU forward.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    check_finite(var("x")),
                    let_f32("x3", binary(Mul, binary(Mul, var("x"), var("x")), var("x"))),
                    let_f32(
                        "inner",
                        binary(
                            Mul,
                            f32_lit(SQRT_2_OVER_PI),
                            binary(Add, var("x"), binary(Mul, f32_lit(GELU_TANH_C), var("x3"))),
                        ),
                    ),
                    let_f32("t", unary(Tanh, var("inner"))),
                    store(
                        "y0",
                        binary(
                            Mul,
                            binary(Mul, f32_lit(0.5), var("x")),
                            binary(Add, f32_lit(1.0), var("t")),
                        ),
                    ),
                ],
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 28. gelu_tanh_backward
        KernelSpec {
            op_name: "gelu_tanh_backward",
            kernel_name: "gelu_tanh_bwd",
            doc: "Tanh-approximate GELU backward.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::Elementwise {
                stmts: vec![
                    let_f32("x", load("x0")),
                    let_f32("g", load("x1")),
                    check_finite(var("x")),
                    check_finite(var("g")),
                    let_f32("x2", binary(Mul, var("x"), var("x"))),
                    let_f32("x3", binary(Mul, var("x2"), var("x"))),
                    let_f32(
                        "inner",
                        binary(
                            Mul,
                            f32_lit(SQRT_2_OVER_PI),
                            binary(Add, var("x"), binary(Mul, f32_lit(GELU_TANH_C), var("x3"))),
                        ),
                    ),
                    let_f32("t", unary(Tanh, var("inner"))),
                    let_f32(
                        "sech2",
                        binary(Sub, f32_lit(1.0), binary(Mul, var("t"), var("t"))),
                    ),
                    let_f32(
                        "dinner",
                        binary(
                            Mul,
                            f32_lit(SQRT_2_OVER_PI),
                            binary(
                                Add,
                                f32_lit(1.0),
                                binary(Mul, f32_lit(3.0 * GELU_TANH_C), var("x2")),
                            ),
                        ),
                    ),
                    let_f32(
                        "sech2_term",
                        select(
                            binary(Eq, var("sech2"), f32_lit(0.0)),
                            f32_lit(0.0),
                            binary(
                                Mul,
                                binary(Mul, f32_lit(0.5), var("x")),
                                binary(Mul, var("sech2"), var("dinner")),
                            ),
                        ),
                    ),
                    let_f32(
                        "deriv",
                        binary(
                            Add,
                            binary(Mul, f32_lit(0.5), binary(Add, f32_lit(1.0), var("t"))),
                            var("sech2_term"),
                        ),
                    ),
                    store("y0", binary(Mul, var("g"), var("deriv"))),
                ],
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 29. broadcast_add_forward
        KernelSpec {
            op_name: "broadcast_add_forward",
            kernel_name: "bcast_add_fwd",
            doc: "General N-D broadcast addition forward.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::BroadcastForward {
                op: BroadcastOp::Add,
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 30. broadcast_add_backward
        KernelSpec {
            op_name: "broadcast_add_backward",
            kernel_name: "bcast_add_bwd",
            doc: "General N-D broadcast addition backward (deterministic reduction).",
            buffers: vec![
                read_f32("x0"),
                read_f32("x1"),
                read_f32("x2"),
                write_f32("y0"),
            ],
            params: vec![],
            kind: KernelKind::BroadcastBackward {
                op: BroadcastOp::Add,
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 31. broadcast_mul_forward
        KernelSpec {
            op_name: "broadcast_mul_forward",
            kernel_name: "bcast_mul_fwd",
            doc: "General N-D broadcast multiplication forward.",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::BroadcastForward {
                op: BroadcastOp::Mul,
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 32. broadcast_mul_backward
        KernelSpec {
            op_name: "broadcast_mul_backward",
            kernel_name: "bcast_mul_bwd",
            doc: "General N-D broadcast multiplication backward (deterministic reduction).",
            buffers: vec![
                read_f32("x0"),
                read_f32("x1"),
                read_f32("x2"),
                write_f32("y0"),
            ],
            params: vec![],
            kind: KernelKind::BroadcastBackward {
                op: BroadcastOp::Mul,
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 33. reduce_sum
        KernelSpec {
            op_name: "reduce_sum",
            kernel_name: "reduce_sum_fwd",
            doc: "Deterministic axis sum reduction.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::AxisReduceForward {
                kind: ReduceKind::Sum,
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 34. reduce_sum_backward
        KernelSpec {
            op_name: "reduce_sum_backward",
            kernel_name: "reduce_sum_bwd",
            doc: "Axis sum reduction backward (broadcast).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::AxisReduceBackward {
                kind: ReduceKind::Sum,
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 35. reduce_mean
        KernelSpec {
            op_name: "reduce_mean",
            kernel_name: "reduce_mean_fwd",
            doc: "Deterministic axis mean reduction.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::AxisReduceForward {
                kind: ReduceKind::Mean,
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 36. reduce_mean_backward
        KernelSpec {
            op_name: "reduce_mean_backward",
            kernel_name: "reduce_mean_bwd",
            doc: "Axis mean reduction backward (scaled broadcast).",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::AxisReduceBackward {
                kind: ReduceKind::Mean,
            },
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 37. softmax_forward
        KernelSpec {
            op_name: "softmax_forward",
            kernel_name: "softmax_fwd",
            doc: "Numerically stable row-wise softmax forward.",
            buffers: vec![read_f32("x0"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::RowSoftmaxForward,
            targets: TargetMask::CUDA_AND_RUST,
        },
        // 38. softmax_backward
        KernelSpec {
            op_name: "softmax_backward",
            kernel_name: "softmax_bwd",
            doc: "Row-wise softmax backward: dx = y * (g - dot(g, y)).",
            buffers: vec![read_f32("x0"), read_f32("x1"), write_f32("y0")],
            params: vec![],
            kind: KernelKind::RowSoftmaxBackward,
            targets: TargetMask::CUDA_AND_RUST,
        },
    ]
}
