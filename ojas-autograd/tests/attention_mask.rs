//! Autograd tests for `Tape::attention_masked`: finite-difference gradcheck,
//! all-masked query rows, and checkpoint recomputation.

use ojas_autograd::{Grad, Tape};
use ojas_core::{Budget, Tensor};
use ojas_cpu::CpuBackend;

fn backend() -> CpuBackend {
    CpuBackend::with_threads(Budget::new(1 << 24), 2).unwrap()
}

fn fill_vals(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((x >> 40) as u32) as f32 / ((1u32 << 24) as f32);
            bits * 1.2 - 0.6
        })
        .collect()
}

fn grad_slice<'a>(g: Grad<&'a Tensor>) -> &'a [f32] {
    match g {
        Grad::Present(t) => t.f32_slice().unwrap(),
        other => panic!("expected Present grad, got {other:?}"),
    }
}

#[test]
fn tape_attention_masked_gradcheck_and_checkpoint_parity() {
    let be = backend();
    let b = be.budget();
    let (batch, heads, kv_heads, tq, tk, d) = (1, 2, 2, 4, 4, 4);

    let qv = fill_vals(batch * heads * tq * d, 101);
    let kv = fill_vals(batch * kv_heads * tk * d, 102);
    let vv = fill_vals(batch * kv_heads * tk * d, 103);
    let bv = fill_vals(heads * tq * tk, 104);
    let wv = fill_vals(batch * heads * tq * d, 105);

    // Row 0: [1,0,0,0], Row 1: [1,1,0,0], Row 2: [0,0,0,0] (all masked!), Row 3: [1,0,1,1]
    let mask_bools: Vec<bool> = [
        [true, false, false, false],
        [true, true, false, false],
        [false, false, false, false],
        [true, false, true, true],
    ]
    .into_iter()
    .flatten()
    .collect();
    let mask = Tensor::from_bool(&mask_bools, &[1, 1, tq, tk], b).unwrap();
    let w = Tensor::from_f32(&wv, &[batch, heads, tq, d], b).unwrap();

    let loss_fn = |qv: &[f32], kv: &[f32], vv: &[f32], bv: &[f32]| -> f32 {
        let mut tape = Tape::new(&be);
        let q = tape
            .leaf(Tensor::from_f32(qv, &[batch, heads, tq, d], b).unwrap())
            .unwrap();
        let k = tape
            .leaf(Tensor::from_f32(kv, &[batch, kv_heads, tk, d], b).unwrap())
            .unwrap();
        let v = tape
            .leaf(Tensor::from_f32(vv, &[batch, kv_heads, tk, d], b).unwrap())
            .unwrap();
        let bias = tape
            .leaf(Tensor::from_f32(bv, &[1, heads, tq, tk], b).unwrap())
            .unwrap();
        let out = tape
            .attention_masked(
                q,
                k,
                v,
                Some(bias),
                None,
                Some(mask.clone()),
                false,
                None,
                None,
                None,
            )
            .unwrap();
        tape.value(out)
            .unwrap()
            .f32_slice()
            .unwrap()
            .iter()
            .zip(&wv)
            .map(|(&o, &wi)| o * wi)
            .sum()
    };

    // Uncheckpointed forward + backward.
    let mut tape = Tape::new(&be);
    let q = tape
        .leaf(Tensor::from_f32(&qv, &[batch, heads, tq, d], b).unwrap())
        .unwrap();
    let k = tape
        .leaf(Tensor::from_f32(&kv, &[batch, kv_heads, tk, d], b).unwrap())
        .unwrap();
    let v = tape
        .leaf(Tensor::from_f32(&vv, &[batch, kv_heads, tk, d], b).unwrap())
        .unwrap();
    let bias = tape
        .leaf(Tensor::from_f32(&bv, &[1, heads, tq, tk], b).unwrap())
        .unwrap();
    let out = tape
        .attention_masked(
            q,
            k,
            v,
            Some(bias),
            None,
            Some(mask.clone()),
            false,
            None,
            None,
            None,
        )
        .unwrap();
    tape.backward_with_grad(out, w.clone()).unwrap();

    let out_vals = tape.value(out).unwrap().f32_slice().unwrap().to_vec();
    let gq = grad_slice(tape.grad(q).unwrap()).to_vec();
    let gk = grad_slice(tape.grad(k).unwrap()).to_vec();
    let gv = grad_slice(tape.grad(v).unwrap()).to_vec();
    let gb = grad_slice(tape.grad(bias).unwrap()).to_vec();

    // All-masked row 2 has zero dq.
    for h in 0..heads {
        for c in 0..d {
            assert_eq!(gq[(h * tq + 2) * d + c], 0.0);
        }
    }

    // Finite-difference check on Q, K, V, bias.
    let eps = 1e-3f32;
    for i in 0..qv.len() {
        let (mut p, mut m) = (qv.clone(), qv.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (loss_fn(&p, &kv, &vv, &bv) - loss_fn(&m, &kv, &vv, &bv)) / (2.0 * eps);
        assert!(
            (gq[i] - num).abs() < 2e-3,
            "dq[{i}]: got={} num={num}",
            gq[i]
        );
    }
    for i in 0..kv.len() {
        let (mut p, mut m) = (kv.clone(), kv.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (loss_fn(&qv, &p, &vv, &bv) - loss_fn(&qv, &m, &vv, &bv)) / (2.0 * eps);
        assert!(
            (gk[i] - num).abs() < 2e-3,
            "dk[{i}]: got={} num={num}",
            gk[i]
        );
    }
    for i in 0..vv.len() {
        let (mut p, mut m) = (vv.clone(), vv.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (loss_fn(&qv, &kv, &p, &bv) - loss_fn(&qv, &kv, &m, &bv)) / (2.0 * eps);
        assert!(
            (gv[i] - num).abs() < 2e-3,
            "dv[{i}]: got={} num={num}",
            gv[i]
        );
    }
    for i in 0..bv.len() {
        let (mut p, mut m) = (bv.clone(), bv.clone());
        p[i] += eps;
        m[i] -= eps;
        let num = (loss_fn(&qv, &kv, &vv, &p) - loss_fn(&qv, &kv, &vv, &m)) / (2.0 * eps);
        assert!(
            (gb[i] - num).abs() < 2e-3,
            "db[{i}]: got={} num={num}",
            gb[i]
        );
    }

    // Checkpointed forward + backward must be bit-identical.
    let mut ctape = Tape::new(&be);
    let cq = ctape
        .leaf(Tensor::from_f32(&qv, &[batch, heads, tq, d], b).unwrap())
        .unwrap();
    let ck = ctape
        .leaf(Tensor::from_f32(&kv, &[batch, kv_heads, tk, d], b).unwrap())
        .unwrap();
    let cv = ctape
        .leaf(Tensor::from_f32(&vv, &[batch, kv_heads, tk, d], b).unwrap())
        .unwrap();
    let cbias = ctape
        .leaf(Tensor::from_f32(&bv, &[1, heads, tq, tk], b).unwrap())
        .unwrap();
    let cout = ctape
        .checkpoint(|t| {
            let y = t.attention_masked(
                cq,
                ck,
                cv,
                Some(cbias),
                None,
                Some(mask.clone()),
                false,
                None,
                None,
                None,
            )?;
            Ok(vec![y])
        })
        .unwrap()
        .pop()
        .unwrap();
    ctape.backward_with_grad(cout, w).unwrap();

    assert_eq!(ctape.value(cout).unwrap().f32_slice().unwrap(), out_vals);
    assert_eq!(grad_slice(ctape.grad(cq).unwrap()), gq);
    assert_eq!(grad_slice(ctape.grad(ck).unwrap()), gk);
    assert_eq!(grad_slice(ctape.grad(cv).unwrap()), gv);
    assert_eq!(grad_slice(ctape.grad(cbias).unwrap()), gb);
}
