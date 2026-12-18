//! `Tape::attention_masked`: finite-difference gradcheck for `q`, `k`, `v`,
//! and `bias` under 4D `DType::Bool` masks (including zero gradients for
//! masked entries and all-masked rows) and checkpoint recomputation parity.

use ojas_autograd::{central_diff, gradients_match, Tape, Var};
use ojas_core::{Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_test_support::vals::vals_f64 as vals;

const H: f64 = 1e-3;
const ATOL: f64 = 2e-3;
const RTOL: f64 = 2e-2;

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 24)).with_numerics(Numerics::Exact)
}

fn f32t(budget: &Budget, data: &[f64], shape: &[usize]) -> Tensor {
    let f: Vec<f32> = data.iter().map(|&v| v as f32).collect();
    Tensor::from_f32(&f, shape, budget).unwrap()
}

fn sum_all(tape: &mut Tape<&CpuBackend>, mut x: Var) -> Var {
    for _ in 0..4 {
        x = tape.reduce_sum(x, 0).unwrap();
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn eval_loss(
    b: &CpuBackend,
    q: &[f64],
    k: &[f64],
    v: &[f64],
    bias: &[f64],
    mask: &[bool],
    r: &[f64],
    (batch, heads, kv_heads, tq, tk, d): (usize, usize, usize, usize, usize, usize),
) -> f64 {
    let mut tape = Tape::new(b);
    let qv = tape
        .leaf(f32t(b.budget(), q, &[batch, heads, tq, d]))
        .unwrap();
    let kv = tape
        .leaf(f32t(b.budget(), k, &[batch, kv_heads, tk, d]))
        .unwrap();
    let vv = tape
        .leaf(f32t(b.budget(), v, &[batch, kv_heads, tk, d]))
        .unwrap();
    let bv = tape
        .leaf(f32t(b.budget(), bias, &[1, heads, tq, tk]))
        .unwrap();
    let rv = tape
        .frozen_leaf(f32t(b.budget(), r, &[batch, heads, tq, d]))
        .unwrap();
    let m = Tensor::from_bool(mask, &[1, 1, tq, tk], b.budget()).unwrap();
    let out = tape
        .attention_masked(
            qv,
            kv,
            vv,
            Some(bv),
            None,
            Some(m),
            false,
            None,
            None,
            None,
            false,
        )
        .unwrap();
    let prod = tape.mul(out, rv).unwrap();
    let loss = sum_all(&mut tape, prod);
    tape.value(loss).unwrap().f32_slice().unwrap()[0] as f64
}

#[test]
fn tape_attention_masked_gradcheck_q_k_v_bias_and_all_masked_row() {
    let b = cpu();
    let dims = (2, 2, 1, 4, 5, 3);
    let (batch, heads, kv_heads, tq, tk, d) = dims;
    let q = vals(101, batch * heads * tq * d, 0.5);
    let k = vals(102, batch * kv_heads * tk * d, 0.5);
    let v = vals(103, batch * kv_heads * tk * d, 0.5);
    let bias = vals(104, heads * tq * tk, 0.3);
    let r = vals(105, batch * heads * tq * d, 0.6);

    // Row 0: prefix (0, 1)
    // Row 1: branch A (0, 1, 2)
    // Row 2: all-masked row (all false)
    // Row 3: branch B (0, 1, 3, 4)
    let mask = vec![
        true, true, false, false, false, true, true, true, false, false, false, false, false,
        false, false, true, true, false, true, true,
    ];

    let mut tape = Tape::new(&b);
    let qv = tape
        .leaf(f32t(b.budget(), &q, &[batch, heads, tq, d]))
        .unwrap();
    let kv = tape
        .leaf(f32t(b.budget(), &k, &[batch, kv_heads, tk, d]))
        .unwrap();
    let vv = tape
        .leaf(f32t(b.budget(), &v, &[batch, kv_heads, tk, d]))
        .unwrap();
    let bv = tape
        .leaf(f32t(b.budget(), &bias, &[1, heads, tq, tk]))
        .unwrap();
    let rv = tape
        .frozen_leaf(f32t(b.budget(), &r, &[batch, heads, tq, d]))
        .unwrap();
    let m = Tensor::from_bool(&mask, &[1, 1, tq, tk], b.budget()).unwrap();
    let out = tape
        .attention_masked(
            qv,
            kv,
            vv,
            Some(bv),
            None,
            Some(m),
            false,
            None,
            None,
            None,
            false,
        )
        .unwrap();
    let prod = tape.mul(out, rv).unwrap();
    let loss = sum_all(&mut tape, prod);
    tape.backward(loss).unwrap();

    let dq = tape
        .grad(qv)
        .unwrap()
        .present()
        .unwrap()
        .f32_slice()
        .unwrap()
        .to_vec();
    let dk = tape
        .grad(kv)
        .unwrap()
        .present()
        .unwrap()
        .f32_slice()
        .unwrap()
        .to_vec();
    let dv = tape
        .grad(vv)
        .unwrap()
        .present()
        .unwrap()
        .f32_slice()
        .unwrap()
        .to_vec();
    let db = tape
        .grad(bv)
        .unwrap()
        .present()
        .unwrap()
        .f32_slice()
        .unwrap()
        .to_vec();

    // Masked bias entries and all-masked query row must have exact zero gradients.
    for h in 0..heads {
        for i in 0..tq {
            for j in 0..tk {
                if !mask[i * tk + j] {
                    assert_eq!(
                        db[(h * tq + i) * tk + j],
                        0.0,
                        "masked dbias ({h},{i},{j}) must be 0"
                    );
                }
            }
        }
    }
    for bi in 0..batch {
        for hi in 0..heads {
            for di in 0..d {
                let idx = ((bi * heads + hi) * tq + 2) * d + di;
                assert_eq!(dq[idx], 0.0, "all-masked row dQ must be 0");
            }
        }
    }

    let num_q = central_diff(&q, H, |x| {
        Ok(eval_loss(&b, x, &k, &v, &bias, &mask, &r, dims))
    })
    .unwrap();
    let num_k = central_diff(&k, H, |x| {
        Ok(eval_loss(&b, &q, x, &v, &bias, &mask, &r, dims))
    })
    .unwrap();
    let num_v = central_diff(&v, H, |x| {
        Ok(eval_loss(&b, &q, &k, x, &bias, &mask, &r, dims))
    })
    .unwrap();
    let num_b = central_diff(&bias, H, |x| {
        Ok(eval_loss(&b, &q, &k, &v, x, &mask, &r, dims))
    })
    .unwrap();

    gradients_match(&dq, &num_q, ATOL, RTOL).expect("dQ mismatch");
    gradients_match(&dk, &num_k, ATOL, RTOL).expect("dK mismatch");
    gradients_match(&dv, &num_v, ATOL, RTOL).expect("dV mismatch");
    gradients_match(&db, &num_b, ATOL, RTOL).expect("dbias mismatch");
}

#[test]
fn tape_attention_masked_checkpoint_recomputation_is_bit_identical() {
    let b = cpu();
    let (batch, heads, kv_heads, seq, d) = (1usize, 2usize, 2usize, 4usize, 4usize);
    let q = vals(201, batch * heads * seq * d, 0.5);
    let k = vals(202, batch * kv_heads * seq * d, 0.5);
    let v = vals(203, batch * kv_heads * seq * d, 0.5);
    let r = vals(204, batch * heads * seq * d, 0.5);
    let mask = vec![
        true, false, false, false, true, true, false, false, true, false, true, false, true, false,
        true, true,
    ];

    let run = |ckpt: bool| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut tape = Tape::new(&b);
        let qv = tape
            .leaf(f32t(b.budget(), &q, &[batch, heads, seq, d]))
            .unwrap();
        let kv = tape
            .leaf(f32t(b.budget(), &k, &[batch, kv_heads, seq, d]))
            .unwrap();
        let vv = tape
            .leaf(f32t(b.budget(), &v, &[batch, kv_heads, seq, d]))
            .unwrap();
        let rv = tape
            .frozen_leaf(f32t(b.budget(), &r, &[batch, heads, seq, d]))
            .unwrap();
        let m = Tensor::from_bool(&mask, &[1, 1, seq, seq], b.budget()).unwrap();
        let out = if ckpt {
            let outs = tape
                .checkpoint(move |t| {
                    let y = t.attention_masked(
                        qv,
                        kv,
                        vv,
                        None,
                        None,
                        Some(m),
                        false,
                        None,
                        None,
                        None,
                        false,
                    )?;
                    Ok(vec![y])
                })
                .unwrap();
            outs[0]
        } else {
            tape.attention_masked(
                qv,
                kv,
                vv,
                None,
                None,
                Some(m),
                false,
                None,
                None,
                None,
                false,
            )
            .unwrap()
        };
        let prod = tape.mul(out, rv).unwrap();
        let loss = sum_all(&mut tape, prod);
        tape.backward(loss).unwrap();
        let to_bits = |v: Var| {
            tape.grad(v)
                .unwrap()
                .present()
                .unwrap()
                .f32_slice()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<u32>>()
        };
        (to_bits(qv), to_bits(kv), to_bits(vv))
    };

    assert_eq!(run(false), run(true));
}
