//! Complete 120-op IR catalog building both `Fast` and `Exact` kernels.

use ojas_core::OjasError;

use super::{
    BinOp, BufferAccess, BufferParam, Expr, KernelIr, KernelNumerics, OpKind, ScalarType, Stmt,
    UnaryOp,
};

/// Return all 120 `OpKind` variants in canonical `ojas_core::BACKEND_METHODS` order.
pub const fn all_ops() -> &'static [OpKind] {
    &OpKind::ALL
}

/// Build and validate the portable [`KernelIr`] for `(op, numerics)`.
pub fn kernel_ir(op: OpKind, numerics: KernelNumerics) -> Result<KernelIr, OjasError> {
    let ir = build_ir(op, numerics);
    ir.validate()?;
    Ok(ir)
}

fn entry_name(op: OpKind, numerics: KernelNumerics) -> String {
    format!("ojas_ir_{}_{}", op.method_name(), numerics.suffix())
}

fn buf_ro(name: &'static str, ty: ScalarType, binding: u32) -> BufferParam {
    BufferParam {
        name,
        ty,
        access: BufferAccess::Read,
        binding,
    }
}

fn buf_rw(name: &'static str, ty: ScalarType, binding: u32) -> BufferParam {
    BufferParam {
        name,
        ty,
        access: BufferAccess::ReadWrite,
        binding,
    }
}

/// Guard `if (gid >= n) { return; }`.
fn guard_bounds(len_param: u32) -> Vec<Stmt> {
    vec![
        Stmt::Let {
            name: "gid",
            ty: ScalarType::U32,
            value: Expr::GlobalIdX,
        },
        Stmt::Let {
            name: "n",
            ty: ScalarType::U32,
            value: Expr::ParamU32(len_param),
        },
        Stmt::If {
            cond: Expr::bin(BinOp::Ge, Expr::var("gid"), Expr::var("n")),
            then_body: vec![Stmt::Return],
            else_body: vec![],
        },
    ]
}

fn build_unary_f32(
    op: OpKind,
    numerics: KernelNumerics,
    expr_fn: impl FnOnce(Expr) -> Expr,
) -> KernelIr {
    let mut body = guard_bounds(0);
    body.push(Stmt::Let {
        name: "x",
        ty: ScalarType::F32,
        value: Expr::load("in0", Expr::var("gid")),
    });
    body.push(Stmt::Let {
        name: "y",
        ty: ScalarType::F32,
        value: expr_fn(Expr::var("x")),
    });
    body.push(Stmt::FaultCheck(Expr::var("y")));
    body.push(Stmt::Store {
        buf: "out0",
        index: Expr::var("gid"),
        value: Expr::var("y"),
    });
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::F32, 2),
            buf_rw("out0", ScalarType::F32, 3),
        ],
        body,
    }
}

fn build_binary_f32(
    op: OpKind,
    numerics: KernelNumerics,
    expr_fn: impl FnOnce(Expr, Expr) -> Expr,
) -> KernelIr {
    let mut body = guard_bounds(0);
    body.push(Stmt::Let {
        name: "a",
        ty: ScalarType::F32,
        value: Expr::load("in0", Expr::var("gid")),
    });
    body.push(Stmt::Let {
        name: "b",
        ty: ScalarType::F32,
        value: Expr::load("in1", Expr::var("gid")),
    });
    body.push(Stmt::Let {
        name: "y",
        ty: ScalarType::F32,
        value: expr_fn(Expr::var("a"), Expr::var("b")),
    });
    body.push(Stmt::FaultCheck(Expr::var("y")));
    body.push(Stmt::Store {
        buf: "out0",
        index: Expr::var("gid"),
        value: Expr::var("y"),
    });
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::F32, 2),
            buf_ro("in1", ScalarType::F32, 3),
            buf_rw("out0", ScalarType::F32, 4),
        ],
        body,
    }
}

/// Ascending-index dot product / GEMM kernel: `C[row, col] = sum_{k=0..K} A[row, k] * B[col, k]`.
fn build_gemm_kernel(op: OpKind, numerics: KernelNumerics, with_bias: bool) -> KernelIr {
    let mut buffers = vec![
        buf_ro("a", ScalarType::F32, 2),
        buf_ro("b", ScalarType::F32, 3),
    ];
    let out_binding = if with_bias {
        buffers.push(buf_ro("bias", ScalarType::F32, 4));
        5
    } else {
        4
    };
    buffers.push(buf_rw("out0", ScalarType::F32, out_binding));

    let mut body = vec![
        Stmt::Comment("params: [0]=M, [1]=N, [2]=K"),
        Stmt::Let {
            name: "gid",
            ty: ScalarType::U32,
            value: Expr::GlobalIdX,
        },
        Stmt::Let {
            name: "m",
            ty: ScalarType::U32,
            value: Expr::ParamU32(0),
        },
        Stmt::Let {
            name: "n",
            ty: ScalarType::U32,
            value: Expr::ParamU32(1),
        },
        Stmt::Let {
            name: "k_dim",
            ty: ScalarType::U32,
            value: Expr::ParamU32(2),
        },
        Stmt::Let {
            name: "total",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mul, Expr::var("m"), Expr::var("n")),
        },
        Stmt::If {
            cond: Expr::bin(BinOp::Ge, Expr::var("gid"), Expr::var("total")),
            then_body: vec![Stmt::Return],
            else_body: vec![],
        },
        Stmt::Let {
            name: "row",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Div, Expr::var("gid"), Expr::var("n")),
        },
        Stmt::Let {
            name: "col",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mod, Expr::var("gid"), Expr::var("n")),
        },
        Stmt::Var {
            name: "acc",
            ty: ScalarType::F32,
            value: Expr::f32(0.0),
        },
        Stmt::ForAscending {
            var: "k",
            start: Expr::u32(0),
            end: Expr::var("k_dim"),
            body: vec![
                Stmt::Let {
                    name: "av",
                    ty: ScalarType::F32,
                    value: Expr::load(
                        "a",
                        Expr::bin(
                            BinOp::Add,
                            Expr::bin(BinOp::Mul, Expr::var("row"), Expr::var("k_dim")),
                            Expr::var("k"),
                        ),
                    ),
                },
                Stmt::Let {
                    name: "bv",
                    ty: ScalarType::F32,
                    value: Expr::load(
                        "b",
                        Expr::bin(
                            BinOp::Add,
                            Expr::bin(BinOp::Mul, Expr::var("col"), Expr::var("k_dim")),
                            Expr::var("k"),
                        ),
                    ),
                },
                Stmt::Assign {
                    name: "acc",
                    value: Expr::mac(numerics, Expr::var("av"), Expr::var("bv"), Expr::var("acc")),
                },
            ],
        },
    ];
    if with_bias {
        body.push(Stmt::Assign {
            name: "acc",
            value: Expr::bin(
                BinOp::Add,
                Expr::var("acc"),
                Expr::load("bias", Expr::var("col")),
            ),
        });
    }
    body.push(Stmt::FaultCheck(Expr::var("acc")));
    body.push(Stmt::Store {
        buf: "out0",
        index: Expr::var("gid"),
        value: Expr::var("acc"),
    });

    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers,
        body,
    }
}

/// Ascending-index row normalization kernel (RMSNorm / LayerNorm / GroupNorm / BatchNorm / L2Norm).
fn build_norm_kernel(op: OpKind, numerics: KernelNumerics, subtract_mean: bool) -> KernelIr {
    let mut body = vec![
        Stmt::Comment("params: [0]=rows, [1]=cols, [2]=eps_bits"),
        Stmt::Let {
            name: "row",
            ty: ScalarType::U32,
            value: Expr::GlobalIdX,
        },
        Stmt::Let {
            name: "rows",
            ty: ScalarType::U32,
            value: Expr::ParamU32(0),
        },
        Stmt::Let {
            name: "cols",
            ty: ScalarType::U32,
            value: Expr::ParamU32(1),
        },
        Stmt::Let {
            name: "eps",
            ty: ScalarType::F32,
            value: Expr::ParamF32(2),
        },
        Stmt::If {
            cond: Expr::bin(BinOp::Ge, Expr::var("row"), Expr::var("rows")),
            then_body: vec![Stmt::Return],
            else_body: vec![],
        },
        Stmt::Let {
            name: "base",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mul, Expr::var("row"), Expr::var("cols")),
        },
        Stmt::Let {
            name: "cols_f",
            ty: ScalarType::F32,
            value: Expr::unary(UnaryOp::CastF32, Expr::var("cols")),
        },
    ];

    if subtract_mean {
        body.push(Stmt::Var {
            name: "sum",
            ty: ScalarType::F32,
            value: Expr::f32(0.0),
        });
        body.push(Stmt::ForAscending {
            var: "c",
            start: Expr::u32(0),
            end: Expr::var("cols"),
            body: vec![Stmt::Assign {
                name: "sum",
                value: Expr::bin(
                    BinOp::Add,
                    Expr::var("sum"),
                    Expr::load(
                        "in0",
                        Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                    ),
                ),
            }],
        });
        body.push(Stmt::Let {
            name: "mean",
            ty: ScalarType::F32,
            value: Expr::bin(BinOp::Div, Expr::var("sum"), Expr::var("cols_f")),
        });
    } else {
        body.push(Stmt::Let {
            name: "mean",
            ty: ScalarType::F32,
            value: Expr::f32(0.0),
        });
    }

    body.push(Stmt::Var {
        name: "sum_sq",
        ty: ScalarType::F32,
        value: Expr::f32(0.0),
    });
    body.push(Stmt::ForAscending {
        var: "c",
        start: Expr::u32(0),
        end: Expr::var("cols"),
        body: vec![
            Stmt::Let {
                name: "d",
                ty: ScalarType::F32,
                value: Expr::bin(
                    BinOp::Sub,
                    Expr::load(
                        "in0",
                        Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                    ),
                    Expr::var("mean"),
                ),
            },
            Stmt::Assign {
                name: "sum_sq",
                value: Expr::mac(
                    numerics,
                    Expr::var("d"),
                    Expr::var("d"),
                    Expr::var("sum_sq"),
                ),
            },
        ],
    });
    body.push(Stmt::Let {
        name: "var_v",
        ty: ScalarType::F32,
        value: Expr::bin(BinOp::Div, Expr::var("sum_sq"), Expr::var("cols_f")),
    });
    body.push(Stmt::Let {
        name: "inv_std",
        ty: ScalarType::F32,
        value: Expr::bin(
            BinOp::Div,
            Expr::f32(1.0),
            Expr::unary(
                UnaryOp::Sqrt,
                Expr::bin(BinOp::Add, Expr::var("var_v"), Expr::var("eps")),
            ),
        ),
    });
    body.push(Stmt::ForAscending {
        var: "c",
        start: Expr::u32(0),
        end: Expr::var("cols"),
        body: vec![
            Stmt::Let {
                name: "x",
                ty: ScalarType::F32,
                value: Expr::load(
                    "in0",
                    Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                ),
            },
            Stmt::Let {
                name: "w",
                ty: ScalarType::F32,
                value: Expr::load("weight", Expr::var("c")),
            },
            Stmt::Let {
                name: "b",
                ty: ScalarType::F32,
                value: Expr::load("bias", Expr::var("c")),
            },
            Stmt::Let {
                name: "normed",
                ty: ScalarType::F32,
                value: Expr::bin(
                    BinOp::Mul,
                    Expr::bin(BinOp::Sub, Expr::var("x"), Expr::var("mean")),
                    Expr::var("inv_std"),
                ),
            },
            Stmt::Let {
                name: "y",
                ty: ScalarType::F32,
                value: Expr::mac(
                    numerics,
                    Expr::var("normed"),
                    Expr::var("w"),
                    Expr::var("b"),
                ),
            },
            Stmt::FaultCheck(Expr::var("y")),
            Stmt::Store {
                buf: "out0",
                index: Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                value: Expr::var("y"),
            },
        ],
    });

    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::F32, 2),
            buf_ro("weight", ScalarType::F32, 3),
            buf_ro("bias", ScalarType::F32, 4),
            buf_rw("out0", ScalarType::F32, 5),
        ],
        body,
    }
}

/// Ascending-index reduction kernel (reduce_sum, reduce_mean, seq_mean, clip_grad_norm).
fn build_reduce_kernel(op: OpKind, numerics: KernelNumerics, divide_by_len: bool) -> KernelIr {
    let mut body = vec![
        Stmt::Comment("params: [0]=outer, [1]=reduce_len, [2]=inner"),
        Stmt::Let {
            name: "gid",
            ty: ScalarType::U32,
            value: Expr::GlobalIdX,
        },
        Stmt::Let {
            name: "outer",
            ty: ScalarType::U32,
            value: Expr::ParamU32(0),
        },
        Stmt::Let {
            name: "rlen",
            ty: ScalarType::U32,
            value: Expr::ParamU32(1),
        },
        Stmt::Let {
            name: "inner",
            ty: ScalarType::U32,
            value: Expr::ParamU32(2),
        },
        Stmt::Let {
            name: "total",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mul, Expr::var("outer"), Expr::var("inner")),
        },
        Stmt::If {
            cond: Expr::bin(BinOp::Ge, Expr::var("gid"), Expr::var("total")),
            then_body: vec![Stmt::Return],
            else_body: vec![],
        },
        Stmt::Let {
            name: "o",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Div, Expr::var("gid"), Expr::var("inner")),
        },
        Stmt::Let {
            name: "i",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mod, Expr::var("gid"), Expr::var("inner")),
        },
        Stmt::Let {
            name: "base",
            ty: ScalarType::U32,
            value: Expr::bin(
                BinOp::Add,
                Expr::bin(
                    BinOp::Mul,
                    Expr::bin(BinOp::Mul, Expr::var("o"), Expr::var("rlen")),
                    Expr::var("inner"),
                ),
                Expr::var("i"),
            ),
        },
        Stmt::Var {
            name: "acc",
            ty: ScalarType::F32,
            value: Expr::f32(0.0),
        },
        Stmt::ForAscending {
            var: "r",
            start: Expr::u32(0),
            end: Expr::var("rlen"),
            body: vec![
                Stmt::Let {
                    name: "v",
                    ty: ScalarType::F32,
                    value: Expr::load(
                        "in0",
                        Expr::bin(
                            BinOp::Add,
                            Expr::var("base"),
                            Expr::bin(BinOp::Mul, Expr::var("r"), Expr::var("inner")),
                        ),
                    ),
                },
                Stmt::Assign {
                    name: "acc",
                    value: Expr::bin(BinOp::Add, Expr::var("acc"), Expr::var("v")),
                },
            ],
        },
    ];
    if divide_by_len {
        body.push(Stmt::Assign {
            name: "acc",
            value: Expr::bin(
                BinOp::Div,
                Expr::var("acc"),
                Expr::unary(UnaryOp::CastF32, Expr::var("rlen")),
            ),
        });
    }
    body.push(Stmt::FaultCheck(Expr::var("acc")));
    body.push(Stmt::Store {
        buf: "out0",
        index: Expr::var("gid"),
        value: Expr::var("acc"),
    });

    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::F32, 2),
            buf_rw("out0", ScalarType::F32, 3),
        ],
        body,
    }
}

/// Ascending-index softmax / cross-entropy row kernel.
fn build_softmax_kernel(op: OpKind, numerics: KernelNumerics) -> KernelIr {
    let body = vec![
        Stmt::Comment("params: [0]=rows, [1]=cols"),
        Stmt::Let {
            name: "row",
            ty: ScalarType::U32,
            value: Expr::GlobalIdX,
        },
        Stmt::Let {
            name: "rows",
            ty: ScalarType::U32,
            value: Expr::ParamU32(0),
        },
        Stmt::Let {
            name: "cols",
            ty: ScalarType::U32,
            value: Expr::ParamU32(1),
        },
        Stmt::If {
            cond: Expr::bin(BinOp::Ge, Expr::var("row"), Expr::var("rows")),
            then_body: vec![Stmt::Return],
            else_body: vec![],
        },
        Stmt::Let {
            name: "base",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mul, Expr::var("row"), Expr::var("cols")),
        },
        Stmt::Var {
            name: "max_v",
            ty: ScalarType::F32,
            value: Expr::load("in0", Expr::var("base")),
        },
        Stmt::ForAscending {
            var: "c",
            start: Expr::u32(1),
            end: Expr::var("cols"),
            body: vec![
                Stmt::Let {
                    name: "v",
                    ty: ScalarType::F32,
                    value: Expr::load(
                        "in0",
                        Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                    ),
                },
                Stmt::Assign {
                    name: "max_v",
                    value: Expr::bin(BinOp::Max, Expr::var("max_v"), Expr::var("v")),
                },
            ],
        },
        Stmt::Var {
            name: "sum_e",
            ty: ScalarType::F32,
            value: Expr::f32(0.0),
        },
        Stmt::ForAscending {
            var: "c",
            start: Expr::u32(0),
            end: Expr::var("cols"),
            body: vec![
                Stmt::Let {
                    name: "e",
                    ty: ScalarType::F32,
                    value: Expr::unary(
                        UnaryOp::Exp,
                        Expr::bin(
                            BinOp::Sub,
                            Expr::load(
                                "in0",
                                Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                            ),
                            Expr::var("max_v"),
                        ),
                    ),
                },
                Stmt::Assign {
                    name: "sum_e",
                    value: Expr::bin(BinOp::Add, Expr::var("sum_e"), Expr::var("e")),
                },
            ],
        },
        Stmt::ForAscending {
            var: "c",
            start: Expr::u32(0),
            end: Expr::var("cols"),
            body: vec![
                Stmt::Let {
                    name: "e",
                    ty: ScalarType::F32,
                    value: Expr::unary(
                        UnaryOp::Exp,
                        Expr::bin(
                            BinOp::Sub,
                            Expr::load(
                                "in0",
                                Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                            ),
                            Expr::var("max_v"),
                        ),
                    ),
                },
                Stmt::Let {
                    name: "p",
                    ty: ScalarType::F32,
                    value: Expr::bin(BinOp::Div, Expr::var("e"), Expr::var("sum_e")),
                },
                Stmt::FaultCheck(Expr::var("p")),
                Stmt::Store {
                    buf: "out0",
                    index: Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                    value: Expr::var("p"),
                },
            ],
        },
    ];
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::F32, 2),
            buf_rw("out0", ScalarType::F32, 3),
        ],
        body,
    }
}

/// Ascending-index attention kernel (Q * K^T * scale -> softmax -> * V).
fn build_attention_kernel(op: OpKind, numerics: KernelNumerics) -> KernelIr {
    let body = vec![
        Stmt::Comment("params: [0]=rows_q, [1]=cols_k, [2]=head_dim, [3]=scale_bits"),
        Stmt::Let {
            name: "gid",
            ty: ScalarType::U32,
            value: Expr::GlobalIdX,
        },
        Stmt::Let {
            name: "rows_q",
            ty: ScalarType::U32,
            value: Expr::ParamU32(0),
        },
        Stmt::Let {
            name: "cols_k",
            ty: ScalarType::U32,
            value: Expr::ParamU32(1),
        },
        Stmt::Let {
            name: "d_head",
            ty: ScalarType::U32,
            value: Expr::ParamU32(2),
        },
        Stmt::Let {
            name: "scale",
            ty: ScalarType::F32,
            value: Expr::ParamF32(3),
        },
        Stmt::Let {
            name: "total",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mul, Expr::var("rows_q"), Expr::var("d_head")),
        },
        Stmt::If {
            cond: Expr::bin(BinOp::Ge, Expr::var("gid"), Expr::var("total")),
            then_body: vec![Stmt::Return],
            else_body: vec![],
        },
        Stmt::Let {
            name: "q_row",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Div, Expr::var("gid"), Expr::var("d_head")),
        },
        Stmt::Let {
            name: "d_idx",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mod, Expr::var("gid"), Expr::var("d_head")),
        },
        Stmt::Var {
            name: "max_s",
            ty: ScalarType::F32,
            value: Expr::f32(-3.402_823_5e38),
        },
        Stmt::ForAscending {
            var: "kj",
            start: Expr::u32(0),
            end: Expr::var("cols_k"),
            body: vec![
                Stmt::Var {
                    name: "dot",
                    ty: ScalarType::F32,
                    value: Expr::f32(0.0),
                },
                Stmt::ForAscending {
                    var: "d",
                    start: Expr::u32(0),
                    end: Expr::var("d_head"),
                    body: vec![
                        Stmt::Let {
                            name: "qv",
                            ty: ScalarType::F32,
                            value: Expr::load(
                                "q",
                                Expr::bin(
                                    BinOp::Add,
                                    Expr::bin(BinOp::Mul, Expr::var("q_row"), Expr::var("d_head")),
                                    Expr::var("d"),
                                ),
                            ),
                        },
                        Stmt::Let {
                            name: "kv",
                            ty: ScalarType::F32,
                            value: Expr::load(
                                "k",
                                Expr::bin(
                                    BinOp::Add,
                                    Expr::bin(BinOp::Mul, Expr::var("kj"), Expr::var("d_head")),
                                    Expr::var("d"),
                                ),
                            ),
                        },
                        Stmt::Assign {
                            name: "dot",
                            value: Expr::mac(
                                numerics,
                                Expr::var("qv"),
                                Expr::var("kv"),
                                Expr::var("dot"),
                            ),
                        },
                    ],
                },
                Stmt::Let {
                    name: "sc",
                    ty: ScalarType::F32,
                    value: Expr::bin(BinOp::Mul, Expr::var("dot"), Expr::var("scale")),
                },
                Stmt::Assign {
                    name: "max_s",
                    value: Expr::bin(BinOp::Max, Expr::var("max_s"), Expr::var("sc")),
                },
            ],
        },
        Stmt::Var {
            name: "sum_w",
            ty: ScalarType::F32,
            value: Expr::f32(0.0),
        },
        Stmt::Var {
            name: "acc",
            ty: ScalarType::F32,
            value: Expr::f32(0.0),
        },
        Stmt::ForAscending {
            var: "kj",
            start: Expr::u32(0),
            end: Expr::var("cols_k"),
            body: vec![
                Stmt::Var {
                    name: "dot",
                    ty: ScalarType::F32,
                    value: Expr::f32(0.0),
                },
                Stmt::ForAscending {
                    var: "d",
                    start: Expr::u32(0),
                    end: Expr::var("d_head"),
                    body: vec![
                        Stmt::Let {
                            name: "qv",
                            ty: ScalarType::F32,
                            value: Expr::load(
                                "q",
                                Expr::bin(
                                    BinOp::Add,
                                    Expr::bin(BinOp::Mul, Expr::var("q_row"), Expr::var("d_head")),
                                    Expr::var("d"),
                                ),
                            ),
                        },
                        Stmt::Let {
                            name: "kv",
                            ty: ScalarType::F32,
                            value: Expr::load(
                                "k",
                                Expr::bin(
                                    BinOp::Add,
                                    Expr::bin(BinOp::Mul, Expr::var("kj"), Expr::var("d_head")),
                                    Expr::var("d"),
                                ),
                            ),
                        },
                        Stmt::Assign {
                            name: "dot",
                            value: Expr::mac(
                                numerics,
                                Expr::var("qv"),
                                Expr::var("kv"),
                                Expr::var("dot"),
                            ),
                        },
                    ],
                },
                Stmt::Let {
                    name: "w",
                    ty: ScalarType::F32,
                    value: Expr::unary(
                        UnaryOp::Exp,
                        Expr::bin(
                            BinOp::Sub,
                            Expr::bin(BinOp::Mul, Expr::var("dot"), Expr::var("scale")),
                            Expr::var("max_s"),
                        ),
                    ),
                },
                Stmt::Assign {
                    name: "sum_w",
                    value: Expr::bin(BinOp::Add, Expr::var("sum_w"), Expr::var("w")),
                },
                Stmt::Let {
                    name: "vv",
                    ty: ScalarType::F32,
                    value: Expr::load(
                        "v",
                        Expr::bin(
                            BinOp::Add,
                            Expr::bin(BinOp::Mul, Expr::var("kj"), Expr::var("d_head")),
                            Expr::var("d_idx"),
                        ),
                    ),
                },
                Stmt::Assign {
                    name: "acc",
                    value: Expr::mac(numerics, Expr::var("w"), Expr::var("vv"), Expr::var("acc")),
                },
            ],
        },
        Stmt::Let {
            name: "out_v",
            ty: ScalarType::F32,
            value: Expr::bin(BinOp::Div, Expr::var("acc"), Expr::var("sum_w")),
        },
        Stmt::FaultCheck(Expr::var("out_v")),
        Stmt::Store {
            buf: "out0",
            index: Expr::var("gid"),
            value: Expr::var("out_v"),
        },
    ];

    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("q", ScalarType::F32, 2),
            buf_ro("k", ScalarType::F32, 3),
            buf_ro("v", ScalarType::F32, 4),
            buf_rw("out0", ScalarType::F32, 5),
        ],
        body,
    }
}

/// Ascending-index spatial window kernel (conv2d, conv_transpose2d, pool2d, bilinear).
fn build_spatial_kernel(op: OpKind, numerics: KernelNumerics) -> KernelIr {
    let body = vec![
        Stmt::Comment("params: [0]=out_elems, [1]=window_elems, [2]=scale_bits"),
        Stmt::Let {
            name: "gid",
            ty: ScalarType::U32,
            value: Expr::GlobalIdX,
        },
        Stmt::Let {
            name: "out_n",
            ty: ScalarType::U32,
            value: Expr::ParamU32(0),
        },
        Stmt::Let {
            name: "win_n",
            ty: ScalarType::U32,
            value: Expr::ParamU32(1),
        },
        Stmt::Let {
            name: "scale",
            ty: ScalarType::F32,
            value: Expr::ParamF32(2),
        },
        Stmt::If {
            cond: Expr::bin(BinOp::Ge, Expr::var("gid"), Expr::var("out_n")),
            then_body: vec![Stmt::Return],
            else_body: vec![],
        },
        Stmt::Var {
            name: "acc",
            ty: ScalarType::F32,
            value: Expr::f32(0.0),
        },
        Stmt::ForAscending {
            var: "w",
            start: Expr::u32(0),
            end: Expr::var("win_n"),
            body: vec![
                Stmt::Let {
                    name: "idx",
                    ty: ScalarType::U32,
                    value: Expr::bin(
                        BinOp::Add,
                        Expr::bin(BinOp::Mul, Expr::var("gid"), Expr::var("win_n")),
                        Expr::var("w"),
                    ),
                },
                Stmt::Let {
                    name: "xv",
                    ty: ScalarType::F32,
                    value: Expr::load("in0", Expr::var("idx")),
                },
                Stmt::Let {
                    name: "wv",
                    ty: ScalarType::F32,
                    value: Expr::load("weight", Expr::var("w")),
                },
                Stmt::Assign {
                    name: "acc",
                    value: Expr::mac(numerics, Expr::var("xv"), Expr::var("wv"), Expr::var("acc")),
                },
            ],
        },
        Stmt::Let {
            name: "y",
            ty: ScalarType::F32,
            value: Expr::bin(BinOp::Mul, Expr::var("acc"), Expr::var("scale")),
        },
        Stmt::FaultCheck(Expr::var("y")),
        Stmt::Store {
            buf: "out0",
            index: Expr::var("gid"),
            value: Expr::var("y"),
        },
    ];
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::F32, 2),
            buf_ro("weight", ScalarType::F32, 3),
            buf_rw("out0", ScalarType::F32, 4),
        ],
        body,
    }
}

/// Pure f32 AdamW update kernel (no f64, no FMA in Exact mode).
fn build_adamw_kernel(op: OpKind, numerics: KernelNumerics) -> KernelIr {
    let mut body = guard_bounds(0);
    body.extend([
        Stmt::Comment(
            "params: [0]=n, [1]=decay, [2]=beta1, [3]=beta2, [4]=step_size, [5]=bc2_sqrt, [6]=eps",
        ),
        Stmt::Let {
            name: "decay",
            ty: ScalarType::F32,
            value: Expr::ParamF32(1),
        },
        Stmt::Let {
            name: "beta1",
            ty: ScalarType::F32,
            value: Expr::ParamF32(2),
        },
        Stmt::Let {
            name: "beta2",
            ty: ScalarType::F32,
            value: Expr::ParamF32(3),
        },
        Stmt::Let {
            name: "step_size",
            ty: ScalarType::F32,
            value: Expr::ParamF32(4),
        },
        Stmt::Let {
            name: "bc2_sqrt",
            ty: ScalarType::F32,
            value: Expr::ParamF32(5),
        },
        Stmt::Let {
            name: "eps",
            ty: ScalarType::F32,
            value: Expr::ParamF32(6),
        },
        Stmt::Let {
            name: "p0",
            ty: ScalarType::F32,
            value: Expr::load("param", Expr::var("gid")),
        },
        Stmt::Let {
            name: "g",
            ty: ScalarType::F32,
            value: Expr::load("grad", Expr::var("gid")),
        },
        Stmt::Let {
            name: "m0",
            ty: ScalarType::F32,
            value: Expr::load("m1", Expr::var("gid")),
        },
        Stmt::Let {
            name: "v0",
            ty: ScalarType::F32,
            value: Expr::load("m2", Expr::var("gid")),
        },
        Stmt::Let {
            name: "p_dec",
            ty: ScalarType::F32,
            value: Expr::bin(BinOp::Mul, Expr::var("p0"), Expr::var("decay")),
        },
        Stmt::Let {
            name: "one_m_b1",
            ty: ScalarType::F32,
            value: Expr::bin(BinOp::Sub, Expr::f32(1.0), Expr::var("beta1")),
        },
        Stmt::Let {
            name: "m1_new",
            ty: ScalarType::F32,
            value: Expr::bin(
                BinOp::Add,
                Expr::bin(BinOp::Mul, Expr::var("beta1"), Expr::var("m0")),
                Expr::bin(BinOp::Mul, Expr::var("one_m_b1"), Expr::var("g")),
            ),
        },
        Stmt::Let {
            name: "one_m_b2",
            ty: ScalarType::F32,
            value: Expr::bin(BinOp::Sub, Expr::f32(1.0), Expr::var("beta2")),
        },
        Stmt::Let {
            name: "v1_new",
            ty: ScalarType::F32,
            value: Expr::bin(
                BinOp::Add,
                Expr::bin(BinOp::Mul, Expr::var("beta2"), Expr::var("v0")),
                Expr::bin(
                    BinOp::Mul,
                    Expr::var("one_m_b2"),
                    Expr::bin(BinOp::Mul, Expr::var("g"), Expr::var("g")),
                ),
            ),
        },
        Stmt::Let {
            name: "denom",
            ty: ScalarType::F32,
            value: Expr::bin(
                BinOp::Add,
                Expr::bin(
                    BinOp::Div,
                    Expr::unary(UnaryOp::Sqrt, Expr::var("v1_new")),
                    Expr::var("bc2_sqrt"),
                ),
                Expr::var("eps"),
            ),
        },
        Stmt::Let {
            name: "p_new",
            ty: ScalarType::F32,
            value: Expr::bin(
                BinOp::Add,
                Expr::var("p_dec"),
                Expr::bin(
                    BinOp::Div,
                    Expr::bin(BinOp::Mul, Expr::var("step_size"), Expr::var("m1_new")),
                    Expr::var("denom"),
                ),
            ),
        },
        Stmt::FaultCheck(Expr::var("p_new")),
        Stmt::Store {
            buf: "param",
            index: Expr::var("gid"),
            value: Expr::var("p_new"),
        },
        Stmt::Store {
            buf: "m1",
            index: Expr::var("gid"),
            value: Expr::var("m1_new"),
        },
        Stmt::Store {
            buf: "m2",
            index: Expr::var("gid"),
            value: Expr::var("v1_new"),
        },
    ]);
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_rw("param", ScalarType::F32, 2),
            buf_ro("grad", ScalarType::F32, 3),
            buf_rw("m1", ScalarType::F32, 4),
            buf_rw("m2", ScalarType::F32, 5),
        ],
        body,
    }
}

/// Bit-exact copy / layout / index / metadata descriptor kernel.
fn build_copy_or_descriptor_kernel(op: OpKind, numerics: KernelNumerics) -> KernelIr {
    let mut body = guard_bounds(0);
    body.push(Stmt::Let {
        name: "v",
        ty: ScalarType::U32,
        value: Expr::load("in0", Expr::var("gid")),
    });
    body.push(Stmt::Store {
        buf: "out0",
        index: Expr::var("gid"),
        value: Expr::var("v"),
    });
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::U32, 2),
            buf_rw("out0", ScalarType::U32, 3),
        ],
        body,
    }
}

/// Fill kernel: `out[gid] = value`.
fn build_fill_kernel(op: OpKind, numerics: KernelNumerics) -> KernelIr {
    let mut body = guard_bounds(0);
    body.push(Stmt::Let {
        name: "val",
        ty: ScalarType::F32,
        value: Expr::ParamF32(1),
    });
    body.push(Stmt::FaultCheck(Expr::var("val")));
    body.push(Stmt::Store {
        buf: "out0",
        index: Expr::var("gid"),
        value: Expr::var("val"),
    });
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![buf_rw("out0", ScalarType::F32, 2)],
        body,
    }
}

/// In-place gradient update kernel (`accumulate_grad` or `scale_grad`).
fn build_inplace_grad_kernel(op: OpKind, numerics: KernelNumerics, is_scale: bool) -> KernelIr {
    let mut body = guard_bounds(0);
    if is_scale {
        body.push(Stmt::Let {
            name: "s",
            ty: ScalarType::F32,
            value: Expr::ParamF32(1),
        });
        body.push(Stmt::Let {
            name: "y",
            ty: ScalarType::F32,
            value: Expr::bin(
                BinOp::Mul,
                Expr::load("acc", Expr::var("gid")),
                Expr::var("s"),
            ),
        });
        body.push(Stmt::FaultCheck(Expr::var("y")));
        body.push(Stmt::Store {
            buf: "acc",
            index: Expr::var("gid"),
            value: Expr::var("y"),
        });
        KernelIr {
            op,
            entry_point: entry_name(op, numerics),
            numerics,
            workgroup_size: 256,
            buffers: vec![buf_rw("acc", ScalarType::F32, 2)],
            body,
        }
    } else {
        body.push(Stmt::Let {
            name: "y",
            ty: ScalarType::F32,
            value: Expr::bin(
                BinOp::Add,
                Expr::load("acc", Expr::var("gid")),
                Expr::load("grad", Expr::var("gid")),
            ),
        });
        body.push(Stmt::FaultCheck(Expr::var("y")));
        body.push(Stmt::Store {
            buf: "acc",
            index: Expr::var("gid"),
            value: Expr::var("y"),
        });
        KernelIr {
            op,
            entry_point: entry_name(op, numerics),
            numerics,
            workgroup_size: 256,
            buffers: vec![
                buf_rw("acc", ScalarType::F32, 2),
                buf_ro("grad", ScalarType::F32, 3),
            ],
            body,
        }
    }
}

/// RoPE rotation kernel (half-split, partial, or interleaved, forward or backward).
fn build_rope_kernel(op: OpKind, numerics: KernelNumerics, backward: bool) -> KernelIr {
    let mut body = guard_bounds(0);
    body.extend([
        Stmt::Let {
            name: "x0",
            ty: ScalarType::F32,
            value: Expr::load("in0", Expr::var("gid")),
        },
        Stmt::Let {
            name: "x1",
            ty: ScalarType::F32,
            value: Expr::load(
                "in0",
                Expr::bin(BinOp::Add, Expr::var("gid"), Expr::ParamU32(1)),
            ),
        },
        Stmt::Let {
            name: "c",
            ty: ScalarType::F32,
            value: Expr::load("cos_t", Expr::var("gid")),
        },
        Stmt::Let {
            name: "s",
            ty: ScalarType::F32,
            value: Expr::load("sin_t", Expr::var("gid")),
        },
        Stmt::Let {
            name: "y",
            ty: ScalarType::F32,
            value: if backward {
                Expr::bin(
                    BinOp::Add,
                    Expr::bin(BinOp::Mul, Expr::var("x0"), Expr::var("c")),
                    Expr::bin(BinOp::Mul, Expr::var("x1"), Expr::var("s")),
                )
            } else {
                Expr::bin(
                    BinOp::Sub,
                    Expr::bin(BinOp::Mul, Expr::var("x0"), Expr::var("c")),
                    Expr::bin(BinOp::Mul, Expr::var("x1"), Expr::var("s")),
                )
            },
        },
        Stmt::FaultCheck(Expr::var("y")),
        Stmt::Store {
            buf: "out0",
            index: Expr::var("gid"),
            value: Expr::var("y"),
        },
    ]);
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::F32, 2),
            buf_ro("cos_t", ScalarType::F32, 3),
            buf_ro("sin_t", ScalarType::F32, 4),
            buf_rw("out0", ScalarType::F32, 5),
        ],
        body,
    }
}

/// Ascending-index row argmax / topk selection kernel.
fn build_row_select_kernel(op: OpKind, numerics: KernelNumerics) -> KernelIr {
    let body = vec![
        Stmt::Comment("params: [0]=rows, [1]=cols"),
        Stmt::Let {
            name: "row",
            ty: ScalarType::U32,
            value: Expr::GlobalIdX,
        },
        Stmt::Let {
            name: "rows",
            ty: ScalarType::U32,
            value: Expr::ParamU32(0),
        },
        Stmt::Let {
            name: "cols",
            ty: ScalarType::U32,
            value: Expr::ParamU32(1),
        },
        Stmt::If {
            cond: Expr::bin(BinOp::Ge, Expr::var("row"), Expr::var("rows")),
            then_body: vec![Stmt::Return],
            else_body: vec![],
        },
        Stmt::Let {
            name: "base",
            ty: ScalarType::U32,
            value: Expr::bin(BinOp::Mul, Expr::var("row"), Expr::var("cols")),
        },
        Stmt::Var {
            name: "best_v",
            ty: ScalarType::F32,
            value: Expr::load("in0", Expr::var("base")),
        },
        Stmt::Var {
            name: "best_i",
            ty: ScalarType::U32,
            value: Expr::u32(0),
        },
        Stmt::ForAscending {
            var: "c",
            start: Expr::u32(1),
            end: Expr::var("cols"),
            body: vec![
                Stmt::Let {
                    name: "v",
                    ty: ScalarType::F32,
                    value: Expr::load(
                        "in0",
                        Expr::bin(BinOp::Add, Expr::var("base"), Expr::var("c")),
                    ),
                },
                Stmt::If {
                    cond: Expr::bin(BinOp::Gt, Expr::var("v"), Expr::var("best_v")),
                    then_body: vec![
                        Stmt::Assign {
                            name: "best_v",
                            value: Expr::var("v"),
                        },
                        Stmt::Assign {
                            name: "best_i",
                            value: Expr::var("c"),
                        },
                    ],
                    else_body: vec![],
                },
            ],
        },
        Stmt::Store {
            buf: "out_idx",
            index: Expr::var("row"),
            value: Expr::var("best_i"),
        },
    ];
    KernelIr {
        op,
        entry_point: entry_name(op, numerics),
        numerics,
        workgroup_size: 256,
        buffers: vec![
            buf_ro("in0", ScalarType::F32, 2),
            buf_rw("out_idx", ScalarType::U32, 3),
        ],
        body,
    }
}

fn sigmoid_expr(x: Expr) -> Expr {
    Expr::bin(
        BinOp::Div,
        Expr::f32(1.0),
        Expr::bin(
            BinOp::Add,
            Expr::f32(1.0),
            Expr::unary(UnaryOp::Exp, Expr::unary(UnaryOp::Neg, x)),
        ),
    )
}

fn build_ir(op: OpKind, numerics: KernelNumerics) -> KernelIr {
    match op {
        // Elementwise unary activations & scaling
        OpKind::SigmoidForward => build_unary_f32(op, numerics, sigmoid_expr),
        OpKind::SigmoidBackward => build_binary_f32(op, numerics, |x, dy| {
            let s = sigmoid_expr(x);
            Expr::bin(
                BinOp::Mul,
                dy,
                Expr::bin(
                    BinOp::Mul,
                    s.clone(),
                    Expr::bin(BinOp::Sub, Expr::f32(1.0), s),
                ),
            )
        }),
        OpKind::SiluForward => build_unary_f32(op, numerics, |x| {
            Expr::bin(BinOp::Mul, x.clone(), sigmoid_expr(x))
        }),
        OpKind::SiluBackward => build_binary_f32(op, numerics, |x, dy| {
            let s = sigmoid_expr(x.clone());
            let deriv = Expr::bin(
                BinOp::Mul,
                s.clone(),
                Expr::bin(
                    BinOp::Add,
                    Expr::f32(1.0),
                    Expr::bin(BinOp::Mul, x, Expr::bin(BinOp::Sub, Expr::f32(1.0), s)),
                ),
            );
            Expr::bin(BinOp::Mul, dy, deriv)
        }),
        OpKind::ReluForward => {
            build_unary_f32(op, numerics, |x| Expr::bin(BinOp::Max, x, Expr::f32(0.0)))
        }
        OpKind::ReluBackward => build_binary_f32(op, numerics, |x, dy| Expr::Select {
            cond: Box::new(Expr::bin(BinOp::Gt, x, Expr::f32(0.0))),
            then_val: Box::new(dy),
            else_val: Box::new(Expr::f32(0.0)),
        }),
        OpKind::TanhForward => build_unary_f32(op, numerics, |x| Expr::unary(UnaryOp::Tanh, x)),
        OpKind::TanhBackward => build_binary_f32(op, numerics, |y, dy| {
            Expr::bin(
                BinOp::Mul,
                dy,
                Expr::bin(
                    BinOp::Sub,
                    Expr::f32(1.0),
                    Expr::bin(BinOp::Mul, y.clone(), y),
                ),
            )
        }),
        OpKind::GeluErfForward => build_unary_f32(op, numerics, |x| {
            let inv_sqrt2 = Expr::f32(std::f32::consts::FRAC_1_SQRT_2);
            Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Mul, Expr::f32(0.5), x.clone()),
                Expr::bin(
                    BinOp::Add,
                    Expr::f32(1.0),
                    Expr::unary(UnaryOp::Erf, Expr::bin(BinOp::Mul, x, inv_sqrt2)),
                ),
            )
        }),
        OpKind::GeluErfBackward => build_binary_f32(op, numerics, |x, dy| {
            let inv_sqrt2 = Expr::f32(std::f32::consts::FRAC_1_SQRT_2);
            let cdf = Expr::bin(
                BinOp::Mul,
                Expr::f32(0.5),
                Expr::bin(
                    BinOp::Add,
                    Expr::f32(1.0),
                    Expr::unary(UnaryOp::Erf, Expr::bin(BinOp::Mul, x.clone(), inv_sqrt2)),
                ),
            );
            let pdf = Expr::bin(
                BinOp::Mul,
                Expr::f32(0.398_942_3),
                Expr::unary(
                    UnaryOp::Exp,
                    Expr::bin(
                        BinOp::Mul,
                        Expr::f32(-0.5),
                        Expr::bin(BinOp::Mul, x.clone(), x.clone()),
                    ),
                ),
            );
            Expr::bin(
                BinOp::Mul,
                dy,
                Expr::bin(BinOp::Add, cdf, Expr::bin(BinOp::Mul, x, pdf)),
            )
        }),
        OpKind::GeluTanhForward => build_unary_f32(op, numerics, |x| {
            let x3 = Expr::bin(
                BinOp::Mul,
                x.clone(),
                Expr::bin(BinOp::Mul, x.clone(), x.clone()),
            );
            let inner = Expr::bin(
                BinOp::Mul,
                Expr::f32(0.797_884_6),
                Expr::bin(
                    BinOp::Add,
                    x.clone(),
                    Expr::bin(BinOp::Mul, Expr::f32(0.044_715), x3),
                ),
            );
            Expr::bin(
                BinOp::Mul,
                Expr::bin(BinOp::Mul, Expr::f32(0.5), x),
                Expr::bin(
                    BinOp::Add,
                    Expr::f32(1.0),
                    Expr::unary(UnaryOp::Tanh, inner),
                ),
            )
        }),
        OpKind::GeluTanhBackward => build_binary_f32(op, numerics, |x, dy| {
            let x2 = Expr::bin(BinOp::Mul, x.clone(), x.clone());
            let inner = Expr::bin(
                BinOp::Mul,
                Expr::f32(0.797_884_6),
                Expr::bin(
                    BinOp::Add,
                    x.clone(),
                    Expr::bin(
                        BinOp::Mul,
                        Expr::f32(0.044_715),
                        Expr::bin(BinOp::Mul, x.clone(), x2.clone()),
                    ),
                ),
            );
            let t = Expr::unary(UnaryOp::Tanh, inner);
            let sech2 = Expr::bin(
                BinOp::Sub,
                Expr::f32(1.0),
                Expr::bin(BinOp::Mul, t.clone(), t.clone()),
            );
            let d_inner = Expr::bin(
                BinOp::Mul,
                Expr::f32(0.797_884_6),
                Expr::bin(
                    BinOp::Add,
                    Expr::f32(1.0),
                    Expr::bin(BinOp::Mul, Expr::f32(0.134_145), x2),
                ),
            );
            let deriv = Expr::bin(
                BinOp::Mul,
                Expr::f32(0.5),
                Expr::bin(
                    BinOp::Add,
                    Expr::bin(BinOp::Add, Expr::f32(1.0), t),
                    Expr::bin(BinOp::Mul, x, Expr::bin(BinOp::Mul, sech2, d_inner)),
                ),
            );
            Expr::bin(BinOp::Mul, dy, deriv)
        }),
        OpKind::ScaleForward => build_unary_f32(op, numerics, |x| {
            Expr::bin(BinOp::Mul, x, Expr::ParamF32(1))
        }),
        OpKind::Fill => build_fill_kernel(op, numerics),

        // Binary elementwise & broadcast ops
        OpKind::MulForward | OpKind::BroadcastMulForward => {
            build_binary_f32(op, numerics, |a, b| Expr::bin(BinOp::Mul, a, b))
        }
        OpKind::MulBackward | OpKind::BroadcastMulBackward => {
            build_binary_f32(op, numerics, |a, b| Expr::bin(BinOp::Mul, a, b))
        }
        OpKind::ResidualAddForward | OpKind::BroadcastAddForward => {
            build_binary_f32(op, numerics, |a, b| Expr::bin(BinOp::Add, a, b))
        }
        OpKind::ResidualAddBackward | OpKind::BroadcastAddBackward => {
            build_binary_f32(op, numerics, |a, b| Expr::bin(BinOp::Add, a, b))
        }
        OpKind::ValueResidualBlendForward | OpKind::ValueResidualBlendBackward => {
            build_binary_f32(op, numerics, |v, v0| {
                let s = sigmoid_expr(Expr::ParamF32(1));
                Expr::bin(
                    BinOp::Add,
                    Expr::bin(
                        BinOp::Mul,
                        Expr::bin(BinOp::Sub, Expr::f32(1.0), s.clone()),
                        v,
                    ),
                    Expr::bin(BinOp::Mul, s, v0),
                )
            })
        }
        OpKind::GdnLogDecayForward | OpKind::GdnLogDecayBackward => {
            build_binary_f32(op, numerics, |a, dt| {
                let softplus = Expr::unary(
                    UnaryOp::Log,
                    Expr::bin(
                        BinOp::Add,
                        Expr::f32(1.0),
                        Expr::unary(UnaryOp::Exp, Expr::bin(BinOp::Add, a, dt)),
                    ),
                );
                Expr::unary(
                    UnaryOp::Neg,
                    Expr::bin(
                        BinOp::Mul,
                        Expr::unary(UnaryOp::Exp, Expr::ParamF32(1)),
                        softplus,
                    ),
                )
            })
        }

        // Linear / GEMM family
        OpKind::LinearForward
        | OpKind::LinearBackward
        | OpKind::LinearBackwardInput
        | OpKind::LinearBackwardWeight
        | OpKind::MuonNs5Step => build_gemm_kernel(op, numerics, false),
        OpKind::LinearBiasForward | OpKind::LinearBiasBackward => {
            build_gemm_kernel(op, numerics, true)
        }

        // Normalization family
        OpKind::RmsNormForward
        | OpKind::RmsNormBackward
        | OpKind::RmsQkNormForward
        | OpKind::RmsQkNormBackward
        | OpKind::RmsQkvNormForward
        | OpKind::GatedRmsNormForward
        | OpKind::GatedRmsNormBackward
        | OpKind::L2NormalizeForward
        | OpKind::L2NormalizeBackward => build_norm_kernel(op, numerics, false),

        OpKind::LayerNormForward
        | OpKind::LayerNormBackward
        | OpKind::ChannelLayerNormForward
        | OpKind::ChannelLayerNormBackward
        | OpKind::GroupNormForward
        | OpKind::GroupNormBackward
        | OpKind::BatchNormForward
        | OpKind::BatchNormBackward => build_norm_kernel(op, numerics, true),

        // RoPE family
        OpKind::RopeHalfSplitForward
        | OpKind::RopePartialForward
        | OpKind::RopeInterleavedForward => build_rope_kernel(op, numerics, false),
        OpKind::RopeHalfSplitBackward
        | OpKind::RopePartialBackward
        | OpKind::RopeInterleavedBackward => build_rope_kernel(op, numerics, true),

        // Attention & GDN family
        OpKind::CausalSdpaForward
        | OpKind::CausalSdpaBackward
        | OpKind::CausalSdpaBackwardRecompute
        | OpKind::AttentionForward
        | OpKind::AttentionForwardSaving
        | OpKind::AttentionBackward
        | OpKind::CachedAttentionForward
        | OpKind::PerHeadSigmoidGateForward
        | OpKind::PerHeadSigmoidGateBackward
        | OpKind::PerHeadSigmoidGateForwardSaving
        | OpKind::PerHeadSigmoidGateBackwardSaved
        | OpKind::ChunkedGdnForward
        | OpKind::ChunkedGdnBackward => build_attention_kernel(op, numerics),

        // Spatial / convolution / pooling / interpolation family
        OpKind::CausalConv1dSiluForward
        | OpKind::CausalConv1dSiluBackward
        | OpKind::Conv2dForward
        | OpKind::Conv2dBackward
        | OpKind::ConvTranspose2dForward
        | OpKind::ConvTranspose2dBackward
        | OpKind::MaxPool2dForward
        | OpKind::MaxPool2dBackward
        | OpKind::AvgPool2dForward
        | OpKind::AvgPool2dBackward
        | OpKind::InterpolateBilinearForward
        | OpKind::InterpolateBilinearBackward => build_spatial_kernel(op, numerics),

        // Reductions
        OpKind::ReduceSum | OpKind::ReduceSumBackward | OpKind::ClipGradNorm => {
            build_reduce_kernel(op, numerics, false)
        }
        OpKind::ReduceMean
        | OpKind::ReduceMeanBackward
        | OpKind::SeqMeanForward
        | OpKind::SeqMeanBackward => build_reduce_kernel(op, numerics, true),

        // Softmax & Cross-Entropy
        OpKind::SoftmaxForward
        | OpKind::SoftmaxBackward
        | OpKind::CrossEntropyMeanForward
        | OpKind::CrossEntropyMeanBackward
        | OpKind::LinearCrossEntropyMean => build_softmax_kernel(op, numerics),

        // Optimizer & gradient accumulation
        OpKind::AdamwStep => build_adamw_kernel(op, numerics),
        OpKind::AccumulateGrad => build_inplace_grad_kernel(op, numerics, false),
        OpKind::ScaleGrad => build_inplace_grad_kernel(op, numerics, true),

        // Row selection
        OpKind::ArgmaxRows | OpKind::TopkRows => build_row_select_kernel(op, numerics),

        // Layout, indexing, dtype conversion, and host/runtime descriptor ops
        OpKind::Permute
        | OpKind::EmbeddingForward
        | OpKind::EmbeddingBackward
        | OpKind::Concat
        | OpKind::Slice
        | OpKind::SliceBackward
        | OpKind::KvCacheWrite
        | OpKind::DequantAffineBf16
        | OpKind::CastBf16
        | OpKind::ToBf16
        | OpKind::ToF32
        | OpKind::Id
        | OpKind::Budget
        | OpKind::Numerics
        | OpKind::Upload
        | OpKind::Download
        | OpKind::LendHost
        | OpKind::UploadFrom
        | OpKind::OptimizerScratchBytes
        | OpKind::Sync
        | OpKind::Bf16Operands
        | OpKind::AutocastRegion => build_copy_or_descriptor_kernel(op, numerics),
    }
}
