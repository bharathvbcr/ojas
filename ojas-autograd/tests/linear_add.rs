//! Tests for `BackendModule::linear_forward_add`,
//! `BackendModule::linear_backward_input_add`, `Tape::linear_add`, and
//! frozen-weight `Rec::Linear` backward fan-in accumulation.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ojas_autograd::Tape;
use ojas_core::{
    forward_backend_methods, Autocast, AutocastMode, BackendCore, BackendFloat, BackendInt,
    BackendModule, Budget, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;

fn budget() -> Budget {
    Budget::new(1 << 26)
}

fn tens(seed: u32, shape: &[usize], b: &Budget) -> Tensor {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n)
        .map(|i| {
            (((i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed * 97))
                % 1000) as f32
                / 500.0
                - 1.0
        })
        .collect();
    Tensor::from_f32(&v, shape, b).unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.f32_slice().unwrap().iter().map(|v| v.to_bits()).collect()
}

macro_rules! all_but_linear_add {
    (linear_forward_add, { $($item:tt)* }) => {};
    (linear_backward_input_add, { $($item:tt)* }) => {};
    ($name:ident, { $($item:tt)* }) => {
        $($item)*
    };
}

struct Spy {
    inner: CpuBackend,
    fwd_add_calls: Arc<AtomicUsize>,
    fwd_add_unique: Arc<AtomicUsize>,
    bwd_add_calls: Arc<AtomicUsize>,
    bwd_add_unique: Arc<AtomicUsize>,
}

impl BackendCore for Spy {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_linear_add, core }
    );
}

impl BackendFloat for Spy {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_linear_add, float }
    );
}

impl BackendInt for Spy {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_linear_add, int }
    );
}

impl BackendModule for Spy {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_linear_add, module }
    );

    fn linear_forward_add(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
    ) -> Result<(), OjasError> {
        self.fwd_add_calls.fetch_add(1, Ordering::SeqCst);
        if !acc.shares_allocation() {
            self.fwd_add_unique.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.linear_forward_add(acc, input, weight)
    }

    fn linear_backward_input_add(
        &self,
        acc: &mut Tensor,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(), OjasError> {
        self.bwd_add_calls.fetch_add(1, Ordering::SeqCst);
        if !acc.shares_allocation() {
            self.bwd_add_unique.fetch_add(1, Ordering::SeqCst);
        }
        self.inner
            .linear_backward_input_add(acc, input, weight, grad_output)
    }
}

#[test]
fn cpu_and_autocast_defaults_match_out_of_place_bit_for_bit() {
    let b = budget();
    let cpu = CpuBackend::new(b.clone());
    let x = tens(1, &[4, 8], &b);
    let w = tens(2, &[6, 8], &b);
    let base = tens(3, &[4, 6], &b);
    let dy = tens(4, &[4, 6], &b);
    let acc_dx = tens(5, &[4, 8], &b);

    // CPU default forward add
    let delta = cpu.linear_forward(&x, &w).unwrap();
    let want_y = cpu.residual_add_forward(&base, &delta).unwrap();
    let mut got_y = base.clone();
    cpu.linear_forward_add(&mut got_y, &x, &w).unwrap();
    assert_eq!(bits(&got_y), bits(&want_y));

    // CPU default backward input add
    let dx = cpu.linear_backward_input(&x, &w, &dy).unwrap();
    let mut want_dx = acc_dx.clone();
    cpu.accumulate_grad(&mut want_dx, &dx).unwrap();
    let mut got_dx = acc_dx.clone();
    cpu.linear_backward_input_add(&mut got_dx, &x, &w, &dy)
        .unwrap();
    assert_eq!(bits(&got_dx), bits(&want_dx));

    // Autocast inside and outside bf16 region
    for region in [false, true] {
        let ac = Autocast::new(CpuBackend::new(b.clone()));
        let _g = region.then(|| ac.autocast_region(AutocastMode::Bf16).unwrap());
        let d = ac.linear_forward(&x, &w).unwrap();
        let wy = ac.residual_add_forward(&base, &d).unwrap();
        let mut gy = base.clone();
        ac.linear_forward_add(&mut gy, &x, &w).unwrap();
        assert_eq!(bits(&gy), bits(&wy), "region={region} fwd");

        let dx = ac.linear_backward_input(&x, &w, &dy).unwrap();
        let mut wdx = acc_dx.clone();
        ac.accumulate_grad(&mut wdx, &dx).unwrap();
        let mut gdx = acc_dx.clone();
        ac.linear_backward_input_add(&mut gdx, &x, &w, &dy).unwrap();
        assert_eq!(bits(&gdx), bits(&wdx), "region={region} bwd");
    }
}

#[test]
fn tape_linear_add_and_fanin_backward_match_unfused_and_use_unique_buffers() {
    let b = budget();
    let x_t = tens(10, &[3, 8], &b);
    let w_base_t = tens(11, &[6, 8], &b);
    let w_a_t = tens(12, &[2, 8], &b);
    let w_b_t = tens(13, &[6, 2], &b);
    let w_side_t = tens(14, &[6, 8], &b);

    // Reference unfused tape
    let mut ref_tape = Tape::new(CpuBackend::new(b.clone()));
    let rx = ref_tape.leaf(x_t.clone()).unwrap();
    let rw_base = ref_tape.frozen_leaf(w_base_t.clone()).unwrap();
    let rw_a = ref_tape.leaf(w_a_t.clone()).unwrap();
    let rw_b = ref_tape.leaf(w_b_t.clone()).unwrap();
    let rw_side = ref_tape.frozen_leaf(w_side_t.clone()).unwrap();
    let r_base = ref_tape.linear(rx, rw_base).unwrap();
    let r_down = ref_tape.linear(rx, rw_a).unwrap();
    let r_delta = ref_tape.linear(r_down, rw_b).unwrap();
    let r_y1 = ref_tape.add(r_base, r_delta).unwrap();
    let r_y2 = ref_tape.linear(rx, rw_side).unwrap();
    let r_out = ref_tape.add(r_y1, r_y2).unwrap();
    ref_tape.backward(r_out).unwrap();

    // Fused tape with Spy backend (both plain and checkpointed)
    for checkpointed in [false, true] {
        let fwd_add_calls = Arc::new(AtomicUsize::new(0));
        let fwd_add_unique = Arc::new(AtomicUsize::new(0));
        let bwd_add_calls = Arc::new(AtomicUsize::new(0));
        let bwd_add_unique = Arc::new(AtomicUsize::new(0));
        let spy = Spy {
            inner: CpuBackend::new(b.clone()),
            fwd_add_calls: Arc::clone(&fwd_add_calls),
            fwd_add_unique: Arc::clone(&fwd_add_unique),
            bwd_add_calls: Arc::clone(&bwd_add_calls),
            bwd_add_unique: Arc::clone(&bwd_add_unique),
        };
        let mut tape = Tape::new(spy);
        let x = tape.leaf(x_t.clone()).unwrap();
        let w_base = tape.frozen_leaf(w_base_t.clone()).unwrap();
        let w_a = tape.leaf(w_a_t.clone()).unwrap();
        let w_b = tape.leaf(w_b_t.clone()).unwrap();
        let w_side = tape.frozen_leaf(w_side_t.clone()).unwrap();

        let out = if checkpointed {
            tape.checkpoint(|t| {
                let base = t.linear(x, w_base)?;
                let down = t.linear(x, w_a)?;
                let y1 = t.linear_add(base, down, w_b)?;
                let y2 = t.linear(x, w_side)?;
                let sum = t.add(y1, y2)?;
                Ok(vec![sum])
            })
            .unwrap()[0]
        } else {
            let base = tape.linear(x, w_base).unwrap();
            let down = tape.linear(x, w_a).unwrap();
            let y1 = tape.linear_add(base, down, w_b).unwrap();
            let y2 = tape.linear(x, w_side).unwrap();
            tape.add(y1, y2).unwrap()
        };

        assert_eq!(
            bits(tape.value(out).unwrap()),
            bits(ref_tape.value(r_out).unwrap()),
            "checkpointed={checkpointed} forward"
        );
        tape.backward(out).unwrap();

        for (name, got, want) in [
            ("x", tape.grad(x).unwrap(), ref_tape.grad(rx).unwrap()),
            ("w_a", tape.grad(w_a).unwrap(), ref_tape.grad(rw_a).unwrap()),
            ("w_b", tape.grad(w_b).unwrap(), ref_tape.grad(rw_b).unwrap()),
        ] {
            assert_eq!(
                bits(got),
                bits(want),
                "checkpointed={checkpointed} grad {name}"
            );
        }

        let expected_fwd = if checkpointed { 2 } else { 1 };
        assert_eq!(fwd_add_calls.load(Ordering::SeqCst), expected_fwd);
        assert_eq!(
            fwd_add_unique.load(Ordering::SeqCst),
            expected_fwd,
            "checkpointed={checkpointed}: base output should be uniquely owned"
        );
        // Both frozen base projections accumulate into x's gradient: y2 runs
        // first (populates grads[x]), then lora_down adds, then w_base runs
        // linear_backward_input_add into the existing uniquely owned grads[x].
        assert!(
            bwd_add_calls.load(Ordering::SeqCst) >= 1,
            "checkpointed={checkpointed}: frozen linear fan-in should call linear_backward_input_add"
        );
        assert_eq!(
            bwd_add_unique.load(Ordering::SeqCst),
            bwd_add_calls.load(Ordering::SeqCst)
        );
    }
}

#[test]
fn tape_checkpoint_preserves_pre_segment_accumulator_across_replay() {
    let b = budget();
    let x_t = tens(20, &[3, 4], &b);
    let w1_t = tens(21, &[5, 4], &b);
    let w2_t = tens(22, &[5, 4], &b);

    let mut ref_tape = Tape::new(CpuBackend::new(b.clone()));
    let rx = ref_tape.leaf(x_t.clone()).unwrap();
    let rw1 = ref_tape.leaf(w1_t.clone()).unwrap();
    let rw2 = ref_tape.leaf(w2_t.clone()).unwrap();
    let r_base = ref_tape.linear(rx, rw1).unwrap();
    let r_delta = ref_tape.linear(rx, rw2).unwrap();
    let r_out = ref_tape.add(r_base, r_delta).unwrap();
    ref_tape.backward(r_out).unwrap();

    let mut tape = Tape::new(CpuBackend::new(b.clone()));
    let x = tape.leaf(x_t).unwrap();
    let w1 = tape.leaf(w1_t).unwrap();
    let w2 = tape.leaf(w2_t).unwrap();
    // Created BEFORE the checkpoint segment!
    let base = tape.linear(x, w1).unwrap();
    let base_before = bits(tape.value(base).unwrap());
    let out = tape
        .checkpoint(|t| Ok(vec![t.linear_add(base, x, w2)?]))
        .unwrap()[0];
    assert_eq!(
        bits(tape.value(base).unwrap()),
        base_before,
        "pre-segment accumulator must not be mutated in place"
    );
    assert_eq!(
        bits(tape.value(out).unwrap()),
        bits(ref_tape.value(r_out).unwrap())
    );
    tape.backward(out).unwrap();
    assert_eq!(
        bits(tape.grad(x).unwrap()),
        bits(ref_tape.grad(rx).unwrap())
    );
    assert_eq!(
        bits(tape.grad(w1).unwrap()),
        bits(ref_tape.grad(rw1).unwrap())
    );
    assert_eq!(
        bits(tape.grad(w2).unwrap()),
        bits(ref_tape.grad(rw2).unwrap())
    );
}
