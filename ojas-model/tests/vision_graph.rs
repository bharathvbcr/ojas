//! The vision ops through the `Graph` vocabulary (card ft-4f11ce5a): `Eval`
//! runs `tanh`, `reduce_sum` and `reduce_mean` eagerly with no record, and
//! its values are the `Tape`'s forward values bit for bit under
//! `Numerics::Exact`. A tape keeps every value it records; `Eval` keeps none,
//! which the budget's live bytes show.

use ojas_autograd::Tape;
use ojas_core::{Budget, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_model::{Eval, Graph};

fn values(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 + 11) % 101) as f32 / 25.0 - 2.0)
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
fn eval_runs_the_vision_ops_without_recording_and_matches_the_tape_forward() {
    let budget = Budget::new(1 << 26);
    let backend = CpuBackend::new(budget.clone()).with_numerics(Numerics::Exact);
    let shape = [4usize, 6, 8];
    let x = Tensor::from_f32(&values(4 * 6 * 8), &shape, &budget).unwrap();

    let mut eval = Eval::new(backend.clone());
    let baseline = budget.live_bytes().unwrap();
    let mut eval_bits = Vec::new();
    for round in 0..40 {
        let y = Graph::tanh(&mut eval, &x).unwrap();
        let s = Graph::reduce_sum(&mut eval, &y, 1).unwrap();
        let m = Graph::reduce_mean(&mut eval, &s, 0).unwrap();
        assert_eq!(m.shape(), [8].as_slice());
        if round == 0 {
            eval_bits = vec![bits(&y), bits(&s), bits(&m)];
        }
        drop((y, s, m));
        assert_eq!(
            budget.live_bytes().unwrap(),
            baseline,
            "round {round}: Eval kept a value"
        );
    }

    let mut tape = Tape::new(backend.clone());
    let xv = tape.leaf(x.clone()).unwrap();
    let before_tape = budget.live_bytes().unwrap();
    let y = Graph::tanh(&mut tape, &xv).unwrap();
    let s = Graph::reduce_sum(&mut tape, &y, 1).unwrap();
    let m = Graph::reduce_mean(&mut tape, &s, 0).unwrap();
    let tape_bits = vec![
        bits(tape.value(y).unwrap()),
        bits(tape.value(s).unwrap()),
        bits(tape.value(m).unwrap()),
    ];
    assert_eq!(tape_bits, eval_bits, "Eval and Tape forward values differ");
    assert!(
        budget.live_bytes().unwrap() > before_tape,
        "a tape keeps the values it records"
    );
}
