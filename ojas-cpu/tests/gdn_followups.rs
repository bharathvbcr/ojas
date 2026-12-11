//! CPU GDN forward follow-ups: bit identity, rejection, and the release harness.
//!
//! The ignored benches write `bench/results/2026-10-14-cpu-gdn-followups/`.
//! They do not assert on the clock.

use std::fs;
use std::time::Instant;

use ojas_core::{
    BackendFloat, BackendModule, Budget, DType, GdnInputs, Numerics, OjasError, Tensor,
    GDN_CHECKPOINT_TOKENS, RMS_NORM_EPS,
};
use ojas_cpu::CpuBackend;

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// Folds of forward `(y, state, checkpoints)` and backward `(dq, dk, dv, dg, dbeta[, ds0])`
/// for the shapes in `forward_and_backward_bits_match_across_threads_and_exact`,
/// state false then true. Recorded on the shared 64-token WY kernel.
const DIGESTS: [&str; 12] = [
    "3ec8ff61954c076b 377840788e88af66 0000000000000000 e0c9cb7a7504ddb3,13071aaac855c6a8,5a82d747e814a7b0,0000000000000000,00000000bbbc03db",
    "f60104cc141437e7 23798bbf6335ef40 02db25d5e8dd622c 9227b360e3a8fc4e,bfcf7337a52b2be0,c88cbfcb672b01e0,000000003a10f4ec,000000003bd3c14e,cc95436948cf3090",
    "76dd00b39c025432 34772f4dc01bdec8 0000000000000000 561bdd2916ca6369,6a941265c6c2e0f5,76809a02dcc71d60,0000000000000000,2a9845dd5ed0bc82",
    "fc01c53aa559e1f0 f235e08196f5d8d5 ee3d50c5927d3b04 80ea7f8d37953f71,f25e0e3fffa67f6c,16dbcc424523a5e0,8d2e4cbad1f44810,68cdff3b8f01ae1a,2fb1d9612444b120",
    "16a3424f19f6881c bad3770730a401cd 36dc6a62dfe65ff9 fb44fd86e29e8ddb,7369121f23e3d9a1,d113b8ca4a6c1ff0,c8fd2c4257b48442,219fdc9eb453b578",
    "60211108a1eae6ad 58afc3c823300009 0cd1b99ab4ed9493 cc459b53539caa23,8426925df3a2cedf,9c398a8946e7b188,eb563ae21cb1901e,35c117ecce97d87a,49ad6865c5a1fe40",
    "8d1a50696cbd5328 1b1a87bc6152c045 4a122fa674395ebf a9efe6cbe89dc501,794c4f766a581318,d70a397ed9c2ea58,ddc12614eda8b770,b043ba33c6ac4f58",
    "9b2f7858ca11c928 8ae5d938f90d61a2 4d1bb14b209aff37 e6f1a64fceb8c058,7d1155d38862ddd1,a7d9c388f1c07180,a41ccd3eb82d31a7,23f524717156fe90,a2acb2a5d59b5528",
    "0d99f42d2b72fbcd 66a75687e7e95756 0000000000000000 d53e0214cb775122,d6782a0039bf0c7c,2d46f61189ae26b0,23de421fc1c55051,07a522ecbe9ad66e",
    "4050188cdf0cbf6c dafb4da8bf6a78a1 e02009750b72a34c 901482cad9c07f0f,dfe4578b06c284b6,13565affdb238b00,4c3f773c2b9340dd,b6ad3e2e833b1f7b,76361abc9e6ab030",
    "ce8b2d0b148fb63c cec32b6b2c35926b 0000000000000000 ff95522d787267dc,3aa4cee3cdaaaf77,0bffd4990c50db2e,78140b2de48cca9f,91935c5163499df6",
    "65408b870977994b 4b52673fb0a22c6e c17625457549a814 699eb2297f873f8d,0c422dbe37d1cc29,41f15a08132e986a,b91a5f6c2cf1def4,cef5cdf272b24ae9,3ea5705b6a1603bb",
];

fn fold_bits(words: &[u32]) -> u64 {
    words.iter().fold(0u64, |acc, w| {
        acc.wrapping_mul(0x9E37_79B1_85EB_CA87)
            .wrapping_add(u64::from(*w))
    })
}

fn f32_fill(budget: &Budget, n: usize, shape: &[usize], value: f32) -> Tensor {
    Tensor::from_f32(&vec![value; n], shape, budget).unwrap()
}

fn pattern(n: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i % 17) as f32 - 8.0) * scale + bias)
        .collect()
}

#[derive(Clone, Copy)]
struct Shape {
    b: usize,
    t: usize,
    h: usize,
    dk: usize,
    dv: usize,
}

struct Case {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    s0: Option<Tensor>,
}

fn build(budget: &Budget, s: Shape, with_state: bool) -> Case {
    let rows = s.b * s.t * s.h;
    let qn = rows * s.dk;
    let vn = rows * s.dv;
    let gn = rows;
    let case = Case {
        q: Tensor::from_f32(&pattern(qn, 0.05, 0.1), &[s.b, s.t, s.h, s.dk], budget).unwrap(),
        k: Tensor::from_f32(&pattern(qn, 0.04, -0.2), &[s.b, s.t, s.h, s.dk], budget).unwrap(),
        v: Tensor::from_f32(&pattern(vn, 0.03, 0.05), &[s.b, s.t, s.h, s.dv], budget).unwrap(),
        g: Tensor::from_f32(&pattern(gn, 0.01, -0.05), &[s.b, s.t, s.h], budget).unwrap(),
        beta: Tensor::from_f32(&pattern(gn, 0.02, 0.4), &[s.b, s.t, s.h], budget).unwrap(),
        s0: None,
    };
    if !with_state {
        return case;
    }
    let sn = s.b * s.h * s.dk * s.dv;
    Case {
        s0: Some(
            Tensor::from_f32(&pattern(sn, 0.01, 0.0), &[s.b, s.h, s.dk, s.dv], budget).unwrap(),
        ),
        ..case
    }
}

fn inputs(c: &Case) -> GdnInputs<'_> {
    GdnInputs {
        q: &c.q,
        k: &c.k,
        v: &c.v,
        g: &c.g,
        beta: &c.beta,
        initial_state: c.s0.as_ref(),
    }
}

fn forward_bits(cpu: &CpuBackend, c: &Case) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let y = cpu.chunked_gdn_forward(inputs(c)).unwrap();
    (bits(&y.output), bits(&y.final_state), bits(&y.checkpoints))
}

fn backward_bits(cpu: &CpuBackend, c: &Case, grad_state: bool) -> Vec<Vec<u32>> {
    let y = cpu.chunked_gdn_forward(inputs(c)).unwrap();
    let gy = f32_fill(
        cpu.budget(),
        y.output.num_elements().unwrap(),
        y.output.shape(),
        0.02,
    );
    let gs = if grad_state {
        Some(f32_fill(
            cpu.budget(),
            y.final_state.num_elements().unwrap(),
            y.final_state.shape(),
            0.01,
        ))
    } else {
        None
    };
    let g = cpu
        .chunked_gdn_backward(inputs(c), &y.checkpoints, &gy, gs.as_ref())
        .unwrap();
    let mut out = vec![
        bits(&g.q),
        bits(&g.k),
        bits(&g.v),
        bits(&g.g),
        bits(&g.beta),
    ];
    if let Some(ds) = g.initial_state {
        out.push(bits(&ds));
    }
    out
}

fn cpu(threads: usize, numerics: Numerics) -> CpuBackend {
    let budget = Budget::new(1 << 30);
    let cpu = if threads == 1 {
        CpuBackend::new(budget)
    } else {
        CpuBackend::with_threads(budget, threads).unwrap()
    };
    cpu.with_numerics(numerics)
}

#[test]
fn forward_and_backward_bits_match_across_threads_and_exact() {
    let shapes = [
        Shape {
            b: 1,
            t: 1,
            h: 1,
            dk: 4,
            dv: 4,
        },
        Shape {
            b: 2,
            t: 1,
            h: 1,
            dk: 4,
            dv: 8,
        },
        Shape {
            b: 1,
            t: GDN_CHECKPOINT_TOKENS + 1,
            h: 1,
            dk: 4,
            dv: 6,
        },
        Shape {
            b: 1,
            t: GDN_CHECKPOINT_TOKENS + 1,
            h: 3,
            dk: 4,
            dv: 6,
        },
        Shape {
            b: 2,
            t: 3,
            h: 4,
            dk: 8,
            dv: 4,
        },
        Shape {
            b: 2,
            t: 5,
            h: 1,
            dk: 3,
            dv: 5,
        },
    ];
    for (i, shape) in shapes.iter().enumerate() {
        for with_state in [false, true] {
            let exact1 = cpu(1, Numerics::Exact);
            let exact6 = cpu(6, Numerics::Exact);
            let built = build(exact1.budget(), Shape { ..*shape }, with_state);
            // Tensors are bound to `exact1`'s budget. The other backends only
            // read them and charge their own outputs, so the values are shared
            // by cloning onto each budget.
            let on = |backend: &CpuBackend| {
                let b = backend.budget();
                Case {
                    q: Tensor::from_f32(&built.q.to_f32_vec().unwrap(), built.q.shape(), b)
                        .unwrap(),
                    k: Tensor::from_f32(&built.k.to_f32_vec().unwrap(), built.k.shape(), b)
                        .unwrap(),
                    v: Tensor::from_f32(&built.v.to_f32_vec().unwrap(), built.v.shape(), b)
                        .unwrap(),
                    g: Tensor::from_f32(&built.g.to_f32_vec().unwrap(), built.g.shape(), b)
                        .unwrap(),
                    beta: Tensor::from_f32(
                        &built.beta.to_f32_vec().unwrap(),
                        built.beta.shape(),
                        b,
                    )
                    .unwrap(),
                    s0: built
                        .s0
                        .as_ref()
                        .map(|s| Tensor::from_f32(&s.to_f32_vec().unwrap(), s.shape(), b).unwrap()),
                }
            };
            let a = on(&exact1);
            let e = on(&exact6);
            let fa = forward_bits(&exact1, &a);
            let fe = forward_bits(&exact6, &e);
            assert_eq!(fa, fe, "forward shape {i} state {with_state} exact threads");
            let ba = backward_bits(&exact1, &a, with_state);
            let be = backward_bits(&exact6, &e, with_state);
            assert_eq!(
                ba, be,
                "backward shape {i} state {with_state} exact threads"
            );
            #[cfg(not(target_os = "macos"))]
            {
                let fast = cpu(1, Numerics::Fast);
                let wide = cpu(6, Numerics::Fast);
                let ff = on(&fast);
                let fw = on(&wide);
                assert_eq!(
                    forward_bits(&fast, &ff),
                    fa,
                    "forward shape {i} state {with_state} fast"
                );
                assert_eq!(
                    forward_bits(&wide, &fw),
                    fa,
                    "forward shape {i} state {with_state} fast threads"
                );
                assert_eq!(
                    backward_bits(&fast, &ff, with_state),
                    ba,
                    "backward shape {i} state {with_state} fast"
                );
                assert_eq!(
                    backward_bits(&wide, &fw, with_state),
                    ba,
                    "backward shape {i} state {with_state} fast threads"
                );
            }
            let got = format!(
                "{:016x} {:016x} {:016x} {}",
                fold_bits(&fa.0),
                fold_bits(&fa.1),
                fold_bits(&fa.2),
                ba.iter()
                    .map(|w| format!("{:016x}", fold_bits(w)))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            assert_eq!(
                got,
                DIGESTS[i * 2 + usize::from(with_state)],
                "shape {i} state {with_state}"
            );
        }
    }
}

#[test]
fn non_finite_q_k_or_v_is_rejected_and_cancellation_leaves_the_backend_usable() {
    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::with_threads(budget.clone(), 4).unwrap();
    let shape_q = [1usize, 4, 2, 4];
    let shape_v = [1usize, 4, 2, 4];
    let shape_g = [1usize, 4, 2];
    let g = pattern(8, 0.01, -0.05);
    let beta = pattern(8, 0.02, 0.4);

    for name in ["q", "k", "v"] {
        let mut q = pattern(32, 0.05, 0.1);
        let mut k = pattern(32, 0.04, -0.2);
        let mut v = pattern(32, 0.03, 0.05);
        match name {
            "q" => q[3] = f32::NAN,
            "k" => k[3] = f32::NAN,
            "v" => v[7] = f32::NAN,
            _ => unreachable!(),
        }
        let budget = Budget::new(1 << 20);
        let cpu = CpuBackend::new(budget.clone());
        let tq = Tensor::from_f32(&q, &shape_q, &budget).unwrap();
        let tk = Tensor::from_f32(&k, &shape_q, &budget).unwrap();
        let tv = Tensor::from_f32(&v, &shape_v, &budget).unwrap();
        let tg = Tensor::from_f32(&g, &shape_g, &budget).unwrap();
        let tb = Tensor::from_f32(&beta, &shape_g, &budget).unwrap();
        let held = budget.live_bytes().unwrap();
        let err = cpu
            .chunked_gdn_forward(GdnInputs {
                q: &tq,
                k: &tk,
                v: &tv,
                g: &tg,
                beta: &tb,
                initial_state: None,
            })
            .unwrap_err();
        assert!(
            matches!(err, OjasError::NonFinite { .. }),
            "{name}: {err:?}"
        );
        assert_eq!(budget.live_bytes().unwrap(), held, "{name} leaked a charge");
    }
    let q = pattern(32, 0.05, 0.1);
    let k = pattern(32, 0.04, -0.2);
    let v = pattern(32, 0.03, 0.05);

    let tq = Tensor::from_f32(&q, &shape_q, cpu.budget()).unwrap();
    let tk = Tensor::from_f32(&k, &shape_q, cpu.budget()).unwrap();
    let tv = Tensor::from_f32(&v, &shape_v, cpu.budget()).unwrap();
    let tg = Tensor::from_f32(&g, &shape_g, cpu.budget()).unwrap();
    let tb = Tensor::from_f32(&beta, &shape_g, cpu.budget()).unwrap();
    let call = || {
        cpu.chunked_gdn_forward(GdnInputs {
            q: &tq,
            k: &tk,
            v: &tv,
            g: &tg,
            beta: &tb,
            initial_state: None,
        })
    };
    cpu.set_cancel(|| {
        Err(OjasError::Unsupported {
            op: "cancel",
            detail: "stop".to_string(),
        })
    });
    let held = cpu.budget().live_bytes().unwrap();
    let err = call().unwrap_err();
    assert!(
        matches!(err, OjasError::Unsupported { op: "cancel", .. }),
        "{err:?}"
    );
    assert_eq!(cpu.budget().live_bytes().unwrap(), held);
    // A second refusal is the same error, not a stuck backend or a success
    // that kept a partial write.
    let err = call().unwrap_err();
    assert!(
        matches!(err, OjasError::Unsupported { op: "cancel", .. }),
        "{err:?}"
    );
    cpu.set_cancel(|| Ok(()));
    let y = call().unwrap();
    assert!(y.output.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
    assert!(y
        .final_state
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));
}

#[test]
fn malformed_shapes_and_an_overflowing_product_are_refused_not_panicked() {
    let budget = Budget::new(1 << 20);
    let cpu = CpuBackend::new(budget.clone());
    let q = f32_fill(&budget, 4, &[1, 1, 4], 0.1);
    let k = f32_fill(&budget, 8, &[1, 1, 1, 8], 0.1);
    let v = f32_fill(&budget, 8, &[1, 1, 1, 8], 0.1);
    let g = f32_fill(&budget, 1, &[1, 1, 1], 0.0);
    let beta = f32_fill(&budget, 1, &[1, 1, 1], 0.5);
    let err = cpu
        .chunked_gdn_forward(GdnInputs {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            initial_state: None,
        })
        .unwrap_err();
    assert!(matches!(err, OjasError::Shape { .. }), "{err:?}");

    let zero = Tensor::from_f32(&[], &[1, 0, 1, 4], &budget).unwrap();
    let err = cpu
        .chunked_gdn_forward(GdnInputs {
            q: &zero,
            k: &k,
            v: &v,
            g: &g,
            beta: &beta,
            initial_state: None,
        })
        .unwrap_err();
    assert!(matches!(err, OjasError::Shape { .. }), "{err:?}");

    let err = Tensor::zeros(&[usize::MAX, usize::MAX], DType::F32, &budget).unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::OutOfRange { .. } | OjasError::CapacityExceeded { .. }
        ),
        "{err:?}"
    );

    let err = Tensor::from_f32(&[1.0], &[usize::MAX / 2, 8], &budget).unwrap_err();
    assert!(
        matches!(
            err,
            OjasError::OutOfRange { .. } | OjasError::CapacityExceeded { .. }
        ),
        "{err:?}"
    );
}

/// Peak bytes for a serial forward (`CpuBackend::new`, so `inflight` is 1:
/// these shapes are under `2 * TASK_WORK`).
///
/// Already live: the input tensors. `fill_outs` then charges the output,
/// the final state and the checkpoints, and `room_for` charges
/// `rows * 2 * Dk` normalized q and k, plus `rows * Dv` head-major output
/// only when `H > 1`, plus one task (`Dk * Dv + 2 * Dv`). Each slot is 4
/// bytes (`payload_bytes` / `Scratch::try_alloc`). The previous forward
/// also charged two norm slots per row.
///
/// H = 1, B = 1, T = 2, Dk = Dv = 4, no state: inputs 28 f32 = 112;
/// outputs 8 + 16 + 16 = 40 f32 = 160; scratch 16 + 0 + 24 = 40 f32 = 160;
/// cap 432. H = 2: inputs 56 f32 = 224; outputs 16 + 32 + 32 = 80 f32 = 320;
/// scratch 32 + 16 + 24 = 72 f32 = 288; cap 832.
#[test]
fn forward_budget_matches_the_scratch_that_is_allocated() {
    fn run(h: usize, cap: u64, expect_ok: bool) {
        let budget = Budget::new(cap);
        let cpu = CpuBackend::new(budget.clone());
        let case = build(
            &budget,
            Shape {
                b: 1,
                t: 2,
                h,
                dk: 4,
                dv: 4,
            },
            false,
        );
        let inputs_live = budget.live_bytes().unwrap();
        let got = cpu.chunked_gdn_forward(inputs(&case));
        if expect_ok {
            let y = got.expect("cap holds outputs plus the new scratch");
            let outs = (y.output.num_elements().unwrap()
                + y.final_state.num_elements().unwrap()
                + y.checkpoints.num_elements().unwrap()) as u64
                * 4;
            assert_eq!(budget.live_bytes().unwrap(), inputs_live + outs);
            assert!(y.output.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
        } else {
            let err = got.expect_err("one byte under the peak must refuse");
            assert!(matches!(err, OjasError::CapacityExceeded { .. }), "{err:?}");
            assert_eq!(budget.live_bytes().unwrap(), inputs_live);
        }
    }
    fn measure_peak(h: usize) -> u64 {
        let budget = Budget::new(1 << 24);
        let cpu = CpuBackend::new(budget.clone());
        let case = build(
            &budget,
            Shape {
                b: 1,
                t: 2,
                h,
                dk: 4,
                dv: 4,
            },
            false,
        );
        let _ = cpu.chunked_gdn_forward(inputs(&case)).unwrap();
        budget.peak_bytes()
    }
    let peak1 = measure_peak(1);
    let peak2 = measure_peak(2);
    run(1, peak1, true);
    run(1, peak1 - 1, false);
    run(2, peak2, true);
    run(2, peak2 - 1, false);
}

#[test]
fn mul_forward_bits_match_at_one_thread_and_six() {
    let n = 1024 * 1024;
    let one = CpuBackend::new(Budget::new(1 << 28));
    let six = CpuBackend::with_threads(Budget::new(1 << 28), 6).unwrap();
    let run = |cpu: &CpuBackend| {
        let a = f32_fill(cpu.budget(), n, &[n], 1.25);
        let b = Tensor::from_f32(&pattern(n, 0.01, 0.5), &[n], cpu.budget()).unwrap();
        bits(&cpu.mul_forward(&a, &b).unwrap())
    };
    assert_eq!(run(&one), run(&six));
}

fn loadavg() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unavailable".to_string())
}

fn min_median(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = samples.len() / 2;
    let median = if samples.len().is_multiple_of(2) {
        (samples[mid - 1] + samples[mid]) / 2.0
    } else {
        samples[mid]
    };
    (samples[0], median)
}

fn time_us(warmup: usize, reps: usize, mut f: impl FnMut()) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        f();
        samples.push(t.elapsed().as_secs_f64() * 1e6);
    }
    min_median(&mut samples)
}

/// Release timings of the public CPU API on the tree this binary was built
/// from. Not a pass/fail clock check.
#[test]
#[ignore = "release measurement; writes bench/results"]
fn followup_bench_public() {
    const WARMUP: usize = 3;
    const REPS: usize = 20;
    let mut lines = vec![format!(
        "public API baseline-or-after. warmup {WARMUP} reps {REPS} min/median us. threads noted per row. load {}",
        loadavg()
    )];

    let gdn_shapes = [
        (1usize, 512usize, 1usize, 128usize, 128usize),
        (1, 512, 16, 128, 128),
        (4, 512, 1, 128, 128),
    ];
    for &(b, t, h, dk, dv) in &gdn_shapes {
        for &threads in &[1usize, 6] {
            let cpu = cpu(threads, Numerics::Fast);
            let case = build(cpu.budget(), Shape { b, t, h, dk, dv }, false);
            let (mn, med) = time_us(WARMUP, REPS, || {
                let y = cpu.chunked_gdn_forward(inputs(&case)).unwrap();
                std::hint::black_box(y.output.num_elements().unwrap());
            });
            lines.push(format!(
                "gdn_fwd B={b} T={t} H={h} Dk={dk} Dv={dv} threads={threads} min_us={mn:.1} med_us={med:.1}"
            ));
            eprintln!("{}", lines.last().unwrap());
        }
    }
    // Backward spot check, same H>1 shape the forward copy still takes.
    {
        let threads = 6usize;
        let cpu = cpu(threads, Numerics::Fast);
        let case = build(
            cpu.budget(),
            Shape {
                b: 1,
                t: 512,
                h: 16,
                dk: 128,
                dv: 128,
            },
            false,
        );
        let y = cpu.chunked_gdn_forward(inputs(&case)).unwrap();
        let gy = f32_fill(
            cpu.budget(),
            y.output.num_elements().unwrap(),
            y.output.shape(),
            0.02,
        );
        let (mn, med) = time_us(1, 8, || {
            let g = cpu
                .chunked_gdn_backward(inputs(&case), &y.checkpoints, &gy, None)
                .unwrap();
            std::hint::black_box(g.q.num_elements().unwrap());
        });
        lines.push(format!(
            "gdn_bwd B=1 T=512 H=16 Dk=128 Dv=128 threads={threads} reps=8 warmup=1 min_us={mn:.1} med_us={med:.1}"
        ));
        eprintln!("{}", lines.last().unwrap());
    }

    // Public mul at the piece-rule sizes, whatever cut production uses.
    for &threads in &[1usize, 4, 6, 8] {
        let cpu = cpu(threads, Numerics::Fast);
        for &n in &[1024 * 1024, 1024 * 2048, 1024 * 4096] {
            let a = f32_fill(cpu.budget(), n, &[n], 1.25);
            let b = f32_fill(cpu.budget(), n, &[n], 0.75);
            let (mn, med) = time_us(WARMUP, REPS, || {
                let y = cpu.mul_forward(&a, &b).unwrap();
                std::hint::black_box(y.num_elements().unwrap());
            });
            lines.push(format!(
                "mul_fwd n={n} threads={threads} min_us={mn:.1} med_us={med:.1}"
            ));
            eprintln!("{}", lines.last().unwrap());
        }
    }

    // Small and large RMS, a public `chunks_into` pass (row split).
    for &threads in &[1usize, 2, 4, 6] {
        let cpu = cpu(threads, Numerics::Fast);
        for &(rows, dim, label) in &[(1536usize, 128usize, "small"), (65536, 128, "large")] {
            let n = rows * dim;
            let x = f32_fill(cpu.budget(), n, &[rows, dim], 0.5);
            let w = f32_fill(cpu.budget(), dim, &[dim], 1.0);
            let (mn, med) = time_us(WARMUP, REPS, || {
                let y = cpu.rms_norm_forward(&x, &w, RMS_NORM_EPS).unwrap();
                std::hint::black_box(y.num_elements().unwrap());
            });
            lines.push(format!(
                "rms_fwd {label} rows={rows} dim={dim} threads={threads} min_us={mn:.1} med_us={med:.1}"
            ));
            eprintln!("{}", lines.last().unwrap());
        }
    }

    // Scoped spawn the pool pays: 8 MiB stack, 1 extra thread vs 5.
    for &extra in &[1usize, 5] {
        let (mn, med) = time_us(5, 50, || {
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(extra);
                for _ in 0..extra {
                    handles.push(
                        std::thread::Builder::new()
                            .stack_size(8 << 20)
                            .spawn_scoped(scope, || 1u64)
                            .unwrap(),
                    );
                }
                let mut acc = 0u64;
                for handle in handles {
                    acc += handle.join().unwrap();
                }
                std::hint::black_box(acc);
            });
        });
        lines.push(format!(
            "spawn_extra={extra} stack=8MiB reps=50 warmup=5 min_us={mn:.1} med_us={med:.1}"
        ));
        eprintln!("{}", lines.last().unwrap());
    }

    let dir = format!(
        "{}/../bench/results/2026-10-14-cpu-gdn-followups",
        env!("CARGO_MANIFEST_DIR")
    );
    fs::create_dir_all(&dir).unwrap();
    let tag = std::env::var("OJAS_FOLLOWUP_TAG").unwrap_or_default();
    let name = if tag.is_empty() {
        "public.txt".to_string()
    } else {
        format!("public-{tag}.txt")
    };
    let path = format!("{dir}/{name}");
    fs::write(&path, lines.join("\n") + "\n").unwrap();
    eprintln!("wrote {path}");
}
