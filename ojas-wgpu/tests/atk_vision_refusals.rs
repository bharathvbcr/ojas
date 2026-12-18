//! Shape-first and placement contract tests for vision/CNN ops and
//! `linear_backward_input` / `linear_backward_weight` on `WgpuBackend`.

mod common;

use common::*;
use ojas_core::{
    f32_to_bf16, BackendCore, BackendFloat, BackendId, BackendModule, Budget, OjasError, Tensor,
};
use ojas_wgpu::WgpuBackend;

fn dev(seed: u64, shape: &[usize]) -> Tensor {
    up(&host(seed, shape))
}

fn shape_or_range<T>(got: Result<T, OjasError>, op: &str) {
    match got {
        Err(
            OjasError::Shape { op: named, .. }
            | OjasError::Dtype { op: named, .. }
            | OjasError::OutOfRange { op: named, .. },
        ) => assert_eq!(named, op),
        Err(other) => panic!("{op}: expected Shape/Dtype/OutOfRange, got {other:?}"),
        Ok(_) => panic!("{op}: WgpuBackend accepted a malformed call"),
    }
}

fn placement<T>(got: Result<T, OjasError>, op: &str) {
    match got {
        Err(OjasError::Placement {
            op: named,
            expected: Some(BackendId::Wgpu),
            found: None,
        }) => assert_eq!(named, op),
        Err(other) => panic!("{op}: expected Placement(Wgpu, None), got {other:?}"),
        Ok(_) => panic!("{op}: WgpuBackend accepted a host tensor"),
    }
}

#[test]
fn malformed_calls_to_vision_and_cnn_ops_are_refused_shape_first_by_name() {
    let g = gpu();
    let x = dev(1, &[2, 8]);
    let img = dev(2, &[2, 4, 4, 4]);
    let c = dev(3, &[4]);
    let ids = up(&host_u32(&[1; 16], &[2, 8]));
    shape_or_range(g.tanh_forward(&ids), "tanh_forward");
    shape_or_range(g.tanh_backward(&x, &dev(4, &[3, 8])), "tanh_backward");
    shape_or_range(g.reduce_sum(&x, usize::MAX), "reduce_sum");
    shape_or_range(g.reduce_mean(&x, 7), "reduce_mean");
    shape_or_range(
        g.reduce_sum_backward(&dev(5, &[5]), &[2, 8], 1),
        "reduce_sum_backward",
    );
    shape_or_range(
        g.reduce_mean_backward(&dev(5, &[2]), &[2, 0], 9),
        "reduce_mean_backward",
    );
    shape_or_range(
        g.avg_pool2d_forward(&img, [0, 0], [0, 0]),
        "avg_pool2d_forward",
    );
    shape_or_range(
        g.avg_pool2d_forward(&img, [usize::MAX, 1], [1, usize::MAX]),
        "avg_pool2d_forward",
    );
    shape_or_range(
        g.avg_pool2d_backward(&img, &dev(6, &[2, 4, 3, 3]), [2, 2], [2, 2]),
        "avg_pool2d_backward",
    );
    let c3 = dev(7, &[3]);
    shape_or_range(
        g.batch_norm_forward(&img, &c3, &c, &c, &c, true, 0.1, 1e-5),
        "batch_norm_forward",
    );
    shape_or_range(
        g.batch_norm_forward(&img, &c, &c, &c, &c, true, 2.0, 0.0),
        "batch_norm_forward",
    );
    shape_or_range(
        g.batch_norm_forward(&x, &c, &c, &c, &c, false, 0.1, 1e-5),
        "batch_norm_forward",
    );
    shape_or_range(
        g.batch_norm_backward(&img, &c3, &c, &c, &img, true),
        "batch_norm_backward",
    );
}

#[test]
fn host_operands_to_vision_and_cnn_ops_are_refused_by_placement() {
    let g = gpu();
    let x = host(1, &[2, 8]);
    let img = host(2, &[2, 4, 4, 4]);
    let c = host(3, &[4]);
    placement(g.tanh_forward(&x), "tanh_forward");
    placement(g.reduce_mean(&x, 0), "reduce_mean");
    placement(
        g.avg_pool2d_forward(&img, [2, 2], [2, 2]),
        "avg_pool2d_forward",
    );
    placement(
        g.batch_norm_forward(&img, &c, &c, &c, &c, true, 0.1, 1e-5),
        "batch_norm_forward",
    );
}

fn bits(t: &Tensor) -> Vec<u32> {
    down(t).iter().map(|v| v.to_bits()).collect()
}

fn dev_bf16(seed: u64, shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    let bits: Vec<u16> = data(seed, n).into_iter().map(f32_to_bf16).collect();
    up(&Tensor::from_bf16_bits(&bits, shape, host_budget()).unwrap())
}

#[test]
fn linear_backward_input_and_weight_equal_full_path_for_every_input_rank_f32_and_bf16() {
    let g = gpu();
    for (x_shape, w_shape, y_shape) in [
        (vec![1usize, 16], vec![8usize, 16], vec![1usize, 8]),
        (vec![3, 5, 16], vec![8, 16], vec![3, 5, 8]),
        (vec![16], vec![8, 16], vec![8]),
        (vec![33, 7], vec![65, 7], vec![33, 65]),
    ] {
        // F32
        let x = dev(10, &x_shape);
        let w = dev(11, &w_shape);
        let gy = dev(12, &y_shape);
        let (full_dx, full_dw) = g.linear_backward(&x, &w, &gy).expect("full path");
        let want_dx = bits(&full_dx);
        let want_dw = bits(&full_dw);
        for run in 0..20 {
            let only_dx = g
                .linear_backward_input(&x, &w, &gy)
                .expect("linear_backward_input");
            let only_dw = g
                .linear_backward_weight(&x, &w, &gy)
                .expect("linear_backward_weight");
            assert_eq!(only_dx.shape(), x_shape.as_slice(), "{x_shape:?}");
            assert_eq!(only_dw.shape(), w_shape.as_slice(), "{x_shape:?}");
            assert_eq!(bits(&only_dx), want_dx, "f32 dx {x_shape:?} run {run}");
            assert_eq!(bits(&only_dw), want_dw, "f32 dw {x_shape:?} run {run}");
        }

        // Bf16
        let x_bf = dev_bf16(20, &x_shape);
        let w_bf = dev_bf16(21, &w_shape);
        let gy_bf = dev_bf16(22, &y_shape);
        let (full_dx, full_dw) = g.linear_backward(&x_bf, &w_bf, &gy_bf).expect("bf16 full");
        let only_dx = g
            .linear_backward_input(&x_bf, &w_bf, &gy_bf)
            .expect("bf16 linear_backward_input");
        let only_dw = g
            .linear_backward_weight(&x_bf, &w_bf, &gy_bf)
            .expect("bf16 linear_backward_weight");
        assert_eq!(bits(&only_dx), bits(&full_dx), "bf16 dx {x_shape:?}");
        assert_eq!(bits(&only_dw), bits(&full_dw), "bf16 dw {x_shape:?}");
    }
}

#[test]
fn linear_backward_input_and_weight_check_placement_and_contiguity_on_unused_operand() {
    let g = gpu();
    let hx = host(1, &[4, 8]);
    let hw = host(2, &[6, 8]);
    let hgy = host(3, &[4, 6]);
    let x = up(&hx);
    let w = up(&hw);
    let gy = up(&hgy);

    // Host unused operand: `input` for linear_backward_input, `weight` for linear_backward_weight.
    placement(
        g.linear_backward_input(&hx, &w, &gy),
        "linear_backward_input",
    );
    placement(
        g.linear_backward_input(&x, &hw, &gy),
        "linear_backward_input",
    );
    placement(
        g.linear_backward_input(&x, &w, &hgy),
        "linear_backward_input",
    );
    placement(
        g.linear_backward_weight(&x, &hw, &gy),
        "linear_backward_weight",
    );
    placement(
        g.linear_backward_weight(&hx, &w, &gy),
        "linear_backward_weight",
    );
    placement(
        g.linear_backward_weight(&x, &w, &hgy),
        "linear_backward_weight",
    );

    // Non-contiguous view on unused operand must still be refused under the op's own name.
    let x_nc = dev(4, &[8, 4]).view(&[4, 8], &[1, 4], 0).unwrap();
    let w_nc = dev(5, &[8, 6]).view(&[6, 8], &[1, 6], 0).unwrap();
    shape_or_range(
        g.linear_backward_input(&x_nc, &w, &gy),
        "linear_backward_input",
    );
    shape_or_range(
        g.linear_backward_weight(&x, &w_nc, &gy),
        "linear_backward_weight",
    );
}

#[test]
fn linear_backward_input_and_weight_bf16_charge_only_their_single_output_under_tight_budget() {
    let (m, k, n) = (132usize, 144usize, 136usize);
    let dx_bytes = (m * k * 4) as u64;
    let dw_bytes = (n * k * 4) as u64;
    let mk_bf = |seed, shape: &[usize]| {
        let len: usize = shape.iter().product();
        let b: Vec<u16> = data(seed, len).into_iter().map(f32_to_bf16).collect();
        Tensor::from_bf16_bits(&b, shape, host_budget()).unwrap()
    };
    let hx = mk_bf(41, &[m, k]);
    let hw = mk_bf(42, &[n, k]);
    let hgy = mk_bf(43, &[m, n]);

    let probe = own();
    let (dx, dw, dgy) = (
        probe.upload(&hx).unwrap(),
        probe.upload(&hw).unwrap(),
        probe.upload(&hgy).unwrap(),
    );
    let op_bytes = probe.budget().live_bytes().unwrap();
    drop((dx, dw, dgy, probe));

    // Only enough room for operands + dx (not dx + dw).
    let g_in = WgpuBackend::with_context(gpu().context().clone(), Budget::new(op_bytes + dx_bytes));
    let (x, w, gy) = (
        g_in.upload(&hx).unwrap(),
        g_in.upload(&hw).unwrap(),
        g_in.upload(&hgy).unwrap(),
    );
    g_in.sync().unwrap();
    assert!(matches!(
        g_in.linear_backward(&x, &w, &gy),
        Err(OjasError::CapacityExceeded { .. })
    ));
    let live = g_in.budget().live_bytes().unwrap();
    g_in.budget().reset_peak();
    let gx = g_in.linear_backward_input(&x, &w, &gy).unwrap();
    assert_eq!(g_in.budget().peak_bytes() - live, dx_bytes);
    drop((gx, x, w, gy, g_in));

    // Only enough room for operands + dw (not dx + dw).
    let g_w = WgpuBackend::with_context(gpu().context().clone(), Budget::new(op_bytes + dw_bytes));
    let (x, w, gy) = (
        g_w.upload(&hx).unwrap(),
        g_w.upload(&hw).unwrap(),
        g_w.upload(&hgy).unwrap(),
    );
    g_w.sync().unwrap();
    assert!(matches!(
        g_w.linear_backward(&x, &w, &gy),
        Err(OjasError::CapacityExceeded { .. })
    ));
    let live = g_w.budget().live_bytes().unwrap();
    g_w.budget().reset_peak();
    let gw = g_w.linear_backward_weight(&x, &w, &gy).unwrap();
    assert_eq!(g_w.budget().peak_bytes() - live, dw_bytes);
    drop((gw, x, w, gy, g_w));
}

#[test]
fn linear_backward_weight_refuses_a_malformed_call_under_its_own_name_on_wgpu() {
    let g = gpu();
    let x = dev(1, &[3, 6]);
    let w = dev(2, &[7, 6]);
    let bad = [
        ("grad off by one row", dev(3, &[4, 7])),
        ("grad with the wrong width", dev(3, &[3, 6])),
    ];
    for (what, gy) in bad {
        match g.linear_backward_weight(&x, &w, &gy) {
            Err(OjasError::Shape { op, .. }) => {
                assert_eq!(
                    op, "linear_backward_weight",
                    "{what}: refused under another op's name"
                );
            }
            other => panic!("{what}: expected Shape, got {other:?}"),
        }
    }
    let ids = up(&host_u32(&[1; 18], &[3, 6]));
    match g.linear_backward_weight(&ids, &w, &dev(3, &[3, 7])) {
        Err(OjasError::Dtype { op, .. }) => {
            assert_eq!(
                op, "linear_backward_weight",
                "refused under another op's name"
            );
        }
        other => panic!("expected Dtype, got {other:?}"),
    }
}

#[test]
fn linear_backward_input_and_weight_refuse_nonfinite_unread_operands_f32_and_bf16() {
    let c = cpu();
    let (rows, kin, nout) = (3usize, 5usize, 7usize);
    let base_x = data(71, rows * kin);
    let base_w = data(72, nout * kin);
    let base_gy = data(73, rows * nout);

    let make_tensor = |vals: &[f32], shape: &[usize], bf16: bool| -> Tensor {
        if bf16 {
            let bits: Vec<u16> = vals.iter().copied().map(f32_to_bf16).collect();
            Tensor::from_bf16_bits(&bits, shape, host_budget()).unwrap()
        } else {
            Tensor::from_f32(vals, shape, host_budget()).unwrap()
        }
    };

    for bf16 in [false, true] {
        let hx_ok = make_tensor(&base_x, &[rows, kin], bf16);
        let hw_ok = make_tensor(&base_w, &[nout, kin], bf16);
        let hgy_ok = make_tensor(&base_gy, &[rows, nout], bf16);

        for (tag, bad) in [
            ("nan", f32::NAN),
            ("+inf", f32::INFINITY),
            ("-inf", f32::NEG_INFINITY),
        ] {
            for pos in [0usize, rows * kin - 1] {
                let mut x_vals = base_x.clone();
                x_vals[pos] = bad;
                let hx_bad = make_tensor(&x_vals, &[rows, kin], bf16);

                // CPU reference fails closed with NonFinite under op's own name.
                assert!(
                    matches!(
                        c.linear_backward_input(&hx_bad, &hw_ok, &hgy_ok),
                        Err(OjasError::NonFinite {
                            op: "linear_backward_input"
                        })
                    ),
                    "cpu linear_backward_input bf16={bf16} {tag} pos={pos}"
                );

                // wgpu must match CPU fail-closed parity.
                let g = fresh();
                let x = g.upload(&hx_bad).unwrap();
                let w = g.upload(&hw_ok).unwrap();
                let gy = g.upload(&hgy_ok).unwrap();
                let res = g.linear_backward_input(&x, &w, &gy).and_then(|_| g.sync());
                assert!(
                    matches!(
                        res,
                        Err(OjasError::NonFinite {
                            op: "linear_backward_input"
                        })
                    ),
                    "wgpu linear_backward_input bf16={bf16} {tag} pos={pos}: got {res:?}"
                );
            }

            for pos in [0usize, nout * kin - 1] {
                let mut w_vals = base_w.clone();
                w_vals[pos] = bad;
                let hw_bad = make_tensor(&w_vals, &[nout, kin], bf16);

                assert!(
                    matches!(
                        c.linear_backward_weight(&hx_ok, &hw_bad, &hgy_ok),
                        Err(OjasError::NonFinite {
                            op: "linear_backward_weight"
                        })
                    ),
                    "cpu linear_backward_weight bf16={bf16} {tag} pos={pos}"
                );

                let g = fresh();
                let x = g.upload(&hx_ok).unwrap();
                let w = g.upload(&hw_bad).unwrap();
                let gy = g.upload(&hgy_ok).unwrap();
                let res = g.linear_backward_weight(&x, &w, &gy).and_then(|_| g.sync());
                assert!(
                    matches!(
                        res,
                        Err(OjasError::NonFinite {
                            op: "linear_backward_weight"
                        })
                    ),
                    "wgpu linear_backward_weight bf16={bf16} {tag} pos={pos}: got {res:?}"
                );
            }
        }
    }

    // Mid-word Bf16 slice (byte_offset == 2, first == 1): a NaN in the
    // excluded prefix/suffix element must not trigger a false positive, while
    // a NaN inside the slice must be refused.
    let g = fresh();
    let hw = make_tensor(&base_w, &[nout, kin], true);
    let hgy = make_tensor(&base_gy, &[rows, nout], true);
    let mut padded = Vec::with_capacity(rows * kin + 2);
    padded.push(f32_to_bf16(f32::NAN));
    padded.extend(base_x.iter().copied().map(f32_to_bf16));
    padded.push(f32_to_bf16(f32::INFINITY));
    let full_clean = Tensor::from_bf16_bits(&padded, &[rows * kin + 2], host_budget()).unwrap();
    let dev_full = g.upload(&full_clean).unwrap();
    let x_slice_clean = dev_full.view(&[rows, kin], &[kin, 1], 2).unwrap();
    assert_eq!(x_slice_clean.byte_offset(), 2);
    let w = g.upload(&hw).unwrap();
    let gy = g.upload(&hgy).unwrap();
    g.linear_backward_input(&x_slice_clean, &w, &gy).unwrap();
    g.sync().unwrap();

    padded[1 + rows * kin - 1] = f32_to_bf16(f32::NEG_INFINITY);
    let full_bad = Tensor::from_bf16_bits(&padded, &[rows * kin + 2], host_budget()).unwrap();
    let dev_full_bad = g.upload(&full_bad).unwrap();
    let x_slice_bad = dev_full_bad.view(&[rows, kin], &[kin, 1], 2).unwrap();
    let res = g
        .linear_backward_input(&x_slice_bad, &w, &gy)
        .and_then(|_| g.sync());
    assert!(
        matches!(
            res,
            Err(OjasError::NonFinite {
                op: "linear_backward_input"
            })
        ),
        "mid-word bf16 slice with -inf inside must fail: got {res:?}"
    );
}
