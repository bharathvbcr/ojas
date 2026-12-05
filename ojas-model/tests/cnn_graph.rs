//! Average pooling and inference-mode BatchNorm2d through the `Graph`
//! vocabulary (card ft-96023b34): `Eval` runs them eagerly with no record and
//! its values are the `Tape`'s forward values bit for bit under
//! `Numerics::Exact`. A tape keeps every value it records; `Eval` keeps none,
//! which the budget's live bytes show (the no-growth check).

use ojas_autograd::Tape;
use ojas_core::{Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_model::{Eval, Graph};

const EPS: f32 = 1e-5;

fn values(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i + salt) * 37 + 11) % 101) as f32 / 25.0 - 2.0)
        .collect()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn eval_runs_the_cnn_ops_without_recording_and_matches_the_tape_forward() {
    let budget = Budget::new(1 << 26);
    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let shape = [4usize, 6, 8, 8];
    let n: usize = shape.iter().product();
    let x = Tensor::from_f32(&values(n, 0), &shape, &budget).unwrap();
    let per_channel = |salt: usize, shift: f32, scale: f32| {
        let v: Vec<f32> = values(6, salt).iter().map(|u| shift + scale * u).collect();
        Tensor::from_f32(&v, &[6], &budget).unwrap()
    };
    let (w, b) = (per_channel(1, 1.0, 0.2), per_channel(2, 0.0, 0.3));
    let (rm, rv) = (per_channel(3, 0.0, 0.1), per_channel(4, 1.5, 0.2));

    let mut eval = Eval::new(backend.clone());
    let baseline = budget.live_bytes().unwrap();
    let mut eval_bits = Vec::new();
    for round in 0..40 {
        let pooled = Graph::avg_pool2d(&mut eval, &x, [2, 2], [2, 2]).unwrap();
        let normed = Graph::batch_norm2d_eval(&mut eval, &pooled, &w, &b, &rm, &rv, EPS).unwrap();
        let global = Graph::avg_pool2d(&mut eval, &normed, [4, 4], [4, 4]).unwrap();
        assert_eq!(pooled.shape(), [4, 6, 4, 4].as_slice());
        assert_eq!(global.shape(), [4, 6, 1, 1].as_slice());
        if round == 0 {
            eval_bits = vec![bits(&pooled), bits(&normed), bits(&global)];
        }
        drop((pooled, normed, global));
        assert_eq!(
            budget.live_bytes().unwrap(),
            baseline,
            "round {round}: Eval kept a value"
        );
    }

    let mut tape = Tape::new(backend.clone());
    let xv = tape.leaf(x.clone()).unwrap();
    let wv = tape.leaf(w.clone()).unwrap();
    let bv = tape.leaf(b.clone()).unwrap();
    let before_tape = budget.live_bytes().unwrap();
    let pooled = Graph::avg_pool2d(&mut tape, &xv, [2, 2], [2, 2]).unwrap();
    let normed = Graph::batch_norm2d_eval(&mut tape, &pooled, &wv, &bv, &rm, &rv, EPS).unwrap();
    let global = Graph::avg_pool2d(&mut tape, &normed, [4, 4], [4, 4]).unwrap();
    let tape_bits = vec![
        bits(tape.value(pooled).unwrap()),
        bits(tape.value(normed).unwrap()),
        bits(tape.value(global).unwrap()),
    ];
    assert_eq!(tape_bits, eval_bits, "Eval and Tape forward values differ");
    assert!(
        budget.live_bytes().unwrap() > before_tape,
        "a tape keeps the values it records"
    );
}
