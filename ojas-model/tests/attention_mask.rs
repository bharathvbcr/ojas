//! `Graph::attention_masked` and `Graph::cached_attn_masked` on `Eval` and `Tape`:
//! - Prefix-shared branched evaluation with zero cross-branch leakage
//! - Bit-identical parity between `Graph::cached_attn_masked` and uncached
//!   `Graph::attention_masked`
//! - `Graph::attention_masked` works on `Tape` with backward
//! - `Graph::cached_attn_masked` refuses on `Tape` with `OjasError::Unsupported`

use ojas_autograd::Tape;
use ojas_core::{BackendModule, Budget, DType, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_model::{Eval, Graph};

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 24)).with_numerics(Numerics::Exact)
}

fn det(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
        })
        .collect()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.f32_slice().unwrap().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn graph_cached_attn_masked_matches_uncached_branched_eval() {
    let b = cpu();
    let (batch, heads, kv_heads, cap, dim) = (1, 4, 2, 8, 6);
    let prefix = 2usize;
    let t_new = 4usize; // 2 branch A + 2 branch B
    let kv_len = prefix + t_new;

    let k_all = Tensor::from_f32(
        &det(batch * kv_len * kv_heads * dim, 1, 0.5),
        &[batch, kv_len, kv_heads, dim],
        b.budget(),
    )
    .unwrap();
    let v_all = Tensor::from_f32(
        &det(batch * kv_len * kv_heads * dim, 2, 0.5),
        &[batch, kv_len, kv_heads, dim],
        b.budget(),
    )
    .unwrap();
    let q_new = Tensor::from_f32(
        &det(batch * t_new * heads * dim, 3, 0.5),
        &[batch, t_new, heads, dim],
        b.budget(),
    )
    .unwrap();

    let mut k_cache = Tensor::zeros(&[batch, cap, kv_heads, dim], DType::F32, b.budget()).unwrap();
    let mut v_cache = Tensor::zeros(&[batch, cap, kv_heads, dim], DType::F32, b.budget()).unwrap();
    b.kv_cache_write(&mut k_cache, &k_all, 0).unwrap();
    b.kv_cache_write(&mut v_cache, &v_all, 0).unwrap();

    let mask_rows = [
        [true, true, true, false, false, false],
        [true, true, true, true, false, false],
        [true, true, false, false, true, false],
        [true, true, false, false, true, true],
    ];
    let mask = Tensor::from_bool(
        &mask_rows
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect::<Vec<_>>(),
        &[1, 1, t_new, kv_len],
        b.budget(),
    )
    .unwrap();

    let mut eval = Eval::new(&b);
    let cached_out = eval
        .cached_attn_masked(&q_new, &k_cache, &v_cache, kv_len, None, Some(&mask))
        .unwrap();

    let q_bhtd = eval.permute(&q_new, &[0, 2, 1, 3]).unwrap();
    let k_bhtd = eval.permute(&k_all, &[0, 2, 1, 3]).unwrap();
    let v_bhtd = eval.permute(&v_all, &[0, 2, 1, 3]).unwrap();
    let uncached_bhtd = eval
        .attention_masked(
            &q_bhtd,
            &k_bhtd,
            &v_bhtd,
            None,
            None,
            Some(&mask),
            true,
            None,
            None,
            None,
            false,
        )
        .unwrap();
    let uncached_out = eval.permute(&uncached_bhtd, &[0, 2, 1, 3]).unwrap();

    assert_eq!(bits(&cached_out), bits(&uncached_out));
}

#[test]
fn graph_attention_masked_works_on_tape_and_cached_attn_masked_refuses_on_tape() {
    let b = cpu();
    let q = Tensor::from_f32(&det(2 * 3 * 4, 10, 0.5), &[1, 2, 3, 4], b.budget()).unwrap();
    let k = Tensor::from_f32(&det(2 * 3 * 4, 11, 0.5), &[1, 2, 3, 4], b.budget()).unwrap();
    let v = Tensor::from_f32(&det(2 * 3 * 4, 12, 0.5), &[1, 2, 3, 4], b.budget()).unwrap();
    let mask = Tensor::from_bool(
        &[true, false, false, true, true, false, true, false, true],
        &[1, 1, 3, 3],
        b.budget(),
    )
    .unwrap();

    let mut tape = Tape::new(&b);
    let qv = tape.leaf(q).unwrap();
    let kv = tape.leaf(k).unwrap();
    let vv = tape.leaf(v).unwrap();

    // Graph::attention_masked succeeds on Tape and supports backward.
    let out = Graph::attention_masked(
        &mut tape,
        &qv,
        &kv,
        &vv,
        None,
        None,
        Some(&mask),
        false,
        None,
        None,
        None,
        false,
    )
    .unwrap();
    let mut loss = out;
    for _ in 0..4 {
        loss = tape.reduce_sum(loss, 0).unwrap();
    }
    tape.backward(loss).unwrap();
    assert!(tape
        .grad(qv)
        .unwrap()
        .present()
        .unwrap()
        .f32_slice()
        .unwrap()
        .iter()
        .all(|x| x.is_finite()));

    // Graph::cached_attn_masked refuses on Tape with Unsupported.
    let err = Graph::cached_attn_masked(&mut tape, &qv, &kv, &vv, 3, None, Some(&mask));
    assert!(matches!(
        err,
        Err(OjasError::Unsupported {
            op: "Graph::cached_attn_masked",
            ..
        })
    ));
}
