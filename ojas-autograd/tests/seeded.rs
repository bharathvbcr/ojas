//! A1 `Tape::backward_seeded` (gate G6) and A2 `Tape::take_grad`.
//!
//! G6: a seed of 0.5 gives exactly 0.5x the seed-1 gradients. Scaling by a
//! power of two commutes with every rounding in the backward chain, so the
//! comparison is bit for bit on each device the tests reach here: the CPU
//! tape (`Exact` and the default `Fast`), and the `Resident` doubles that
//! drive the tape's host and device paths with CPU kernels. `wgpu_tape.rs`
//! runs the same gate on a real wgpu adapter. All data stay in a
//! normal range so no product underflows.

mod common;

use common::{bits, data, fill_like, gate_g6, grads, host_bits, ones_like, record, Resident};
use ojas_autograd::{Grad, Tape};
use ojas_core::{
    BackendFloat, BackendId, BackendOptim, Budget, CeChunk, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;

fn cpu_exact() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact)
}

#[test]
fn g6_half_seed_halves_gradients_on_cpu_exact() {
    gate_g6(cpu_exact, "cpu exact");
}

#[test]
fn g6_half_seed_halves_gradients_on_cpu_default_numerics() {
    gate_g6(|| CpuBackend::new(Budget::new(1 << 26)), "cpu default");
}

#[test]
fn g6_half_seed_halves_gradients_on_the_host_double() {
    gate_g6(Resident::host, "host double");
}

/// The root-CE shortcut in `tape.rs`: on a device backend a cross-entropy at
/// the root used to pass its unscaled gradient through, which is right only
/// for a seed of 1. This is the case that fails if the shortcut ignores the
/// seed.
#[test]
fn g6_half_seed_halves_gradients_on_the_device_double() {
    gate_g6(Resident::new, "device double");
}

/// Same graph across the reachable devices: each device double equals the
/// CPU `Exact` tape bit for bit at seed 0.5, so the seed means the same
/// thing on every one of them.
#[test]
fn g6_half_seed_agrees_across_devices() {
    for doubled in [false, true] {
        let want = grads(cpu_exact(), doubled, 0.5);
        assert_eq!(grads(Resident::host(), doubled, 0.5), want, "host double");
        assert_eq!(grads(Resident::new(), doubled, 0.5), want, "device double");
    }
}

/// A seed that is not a power of two still scales: 1/3 (K = 3), within
/// f32 rounding of the scaled seed-1 gradient.
#[test]
fn a_non_power_of_two_seed_scales_within_rounding() {
    let seed = 1.0f32 / 3.0;
    for doubled in [false, true] {
        let one = grads(cpu_exact(), doubled, 1.0);
        let got = grads(cpu_exact(), doubled, seed);
        for (i, (g, w)) in got.iter().zip(&one).enumerate() {
            let want: Vec<f64> = w
                .iter()
                .map(|b| f64::from(f32::from_bits(*b)) * f64::from(seed))
                .collect();
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(scale > 0.0, "param {i} has an all-zero gradient");
            for (gb, w) in g.iter().zip(&want) {
                let g = f64::from(f32::from_bits(*gb));
                assert!(
                    (g - w).abs() <= 1e-5 * scale,
                    "param {i}: {g} vs {w} (scale {scale})"
                );
            }
        }
    }
    for doubled in [false, true] {
        let host = grads(Resident::host(), doubled, seed);
        let dev = grads(Resident::new(), doubled, seed);
        assert_eq!(host, dev, "host and device paths disagree at seed 1/3");
    }
}

#[test]
fn backward_is_backward_seeded_at_one() {
    for doubled in [false, true] {
        let mut tape = Tape::new(cpu_exact());
        let g = record(&mut tape, doubled).unwrap();
        tape.backward(g.root).unwrap();
        let plain = g.params.map(|p| host_bits(&tape, p));
        assert_eq!(plain, grads(cpu_exact(), doubled, 1.0));
    }
}

/// A non-scalar root is differentiated with an explicit upstream gradient
/// via `backward_with_grad`.
#[test]
fn a_non_scalar_root_is_seeded_in_every_element() {
    let cpu = cpu_exact();
    let x0 = [0.3f32, -1.2, 2.5, 0.75];
    for seed in [1.0f32, 0.5, 3.0] {
        let mut tape = Tape::new(cpu.clone());
        let x = tape
            .leaf(Tensor::from_f32(&x0, &[2, 2], cpu.budget()).unwrap())
            .unwrap();
        let y = tape.mul(x, x).unwrap();
        let grad = fill_like(&tape, y, seed);
        tape.backward_with_grad(y, grad).unwrap();
        let got = tape
            .grad(x)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let want: Vec<f32> = x0.iter().map(|a| 2.0 * a * seed).collect();
        assert_eq!(got, want, "seed {seed}");
    }
}

#[test]
fn backward_seeded_refuses_seeds_a_training_loop_never_passes() {
    for make in [Resident::host, Resident::new] {
        let mut tape = Tape::new(make());
        let g = record(&mut tape, false).unwrap();
        tape.backward(g.root).unwrap();
        assert!(matches!(tape.grad(g.params[0]), Ok(Grad::Present(_))));
        tape.clear_grads();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            match tape.backward_seeded(g.root, bad) {
                Err(OjasError::NonFinite { .. }) => {}
                other => panic!("seed {bad}: expected NonFinite, got {other:?}"),
            }
        }
        for bad in [
            0.0f32,
            -0.0,
            -0.5,
            -1.0,
            f32::MIN_POSITIVE / 2.0,
            -f32::MIN_POSITIVE,
        ] {
            match tape.backward_seeded(g.root, bad) {
                Err(OjasError::OutOfRange { .. }) => {}
                other => panic!("seed {bad:e}: expected OutOfRange, got {other:?}"),
            }
            for p in g.params {
                assert!(
                    matches!(tape.grad(p), Ok(Grad::NotComputed)),
                    "a refused seed {bad:e} left a stale gradient"
                );
            }
        }
        // The smallest normal and a large seed are accepted.
        tape.backward_seeded(g.root, f32::MIN_POSITIVE).unwrap();
        tape.clear_grads();
        tape.backward_seeded(g.root, 1024.0).unwrap();
        assert!(matches!(tape.grad(g.params[0]), Ok(Grad::Present(_))));
    }
}

#[test]
fn a_variable_off_the_tape_is_refused_by_backward_seeded() {
    let mut tape = Tape::new(cpu_exact());
    let mut other = Tape::new(cpu_exact());
    let foreign = other
        .leaf(Tensor::from_f32(&[1.0], &[1], cpu_exact().budget()).unwrap())
        .unwrap();
    let g = record(&mut tape, false).unwrap();
    assert!(matches!(
        tape.backward_seeded(foreign, 0.5),
        Err(OjasError::OutOfRange { .. })
    ));
    for p in g.params {
        assert!(matches!(tape.grad(p), Ok(Grad::NotComputed)));
    }
}

/// A2: the moved gradient is uniquely owned, so an in-place write succeeds,
/// where a clone of the tape's handle is refused; a second take is `Grad::Taken`.
#[test]
fn take_grad_moves_a_uniquely_owned_gradient_out() {
    let mut tape = Tape::new(cpu_exact());
    let g = record(&mut tape, true).unwrap();
    tape.backward_seeded(g.root, 0.5).unwrap();
    for p in g.params {
        let want = bits(tape.grad(p).unwrap().present().unwrap());
        let mut shared = tape.grad(p).unwrap().present().cloned().unwrap();
        let n = shared.num_elements().unwrap();
        assert!(
            shared.ensure_writable_f32(n).is_err(),
            "negative control: a clone of the tape's handle must be shared"
        );
        drop(shared);

        let mut taken = tape.take_grad(p).unwrap().present().expect("gradient");
        assert_eq!(bits(&taken), want, "take_grad changed the values");
        assert!(
            matches!(tape.grad(p), Ok(Grad::Taken)),
            "the tape should report Grad::Taken"
        );
        assert!(
            matches!(tape.take_grad(p), Ok(Grad::Taken)),
            "a second take should return Grad::Taken"
        );
        taken
            .ensure_writable_f32(n)
            .expect("the taken gradient is shared");
        let halved: Vec<f32> = taken
            .to_f32_vec()
            .unwrap()
            .iter()
            .map(|v| v * 0.5)
            .collect();
        taken.write_f32(&halved).unwrap();
        // An in-place backend op on the moved tensor.
        let other =
            Tensor::from_f32(&vec![0.25; n], taken.shape(), tape.backend().budget()).unwrap();
        tape.backend()
            .clip_grad_norm(std::slice::from_mut(&mut taken), 1e-3)
            .expect("in-place clip on the taken gradient");
        tape.backend().accumulate_grad(&mut taken, &other).unwrap();
    }
    tape.clear();
    assert!(matches!(
        tape.take_grad(g.params[0]),
        Err(OjasError::OutOfRange { .. })
    ));
}

#[test]
fn take_grad_on_the_device_double_moves_a_sole_device_buffer() {
    let mut tape = Tape::new(Resident::new());
    let g = record(&mut tape, false).unwrap();
    tape.backward_seeded(g.root, 0.5).unwrap();
    for p in g.params {
        let mut shared = tape.grad(p).unwrap().present().cloned().unwrap();
        assert!(shared.device_buffer_mut().is_err(), "negative control");
        drop(shared);
        let mut taken = tape.take_grad(p).unwrap().present().unwrap();
        assert_eq!(taken.device(), Some(BackendId::Wgpu));
        taken
            .device_buffer_mut()
            .expect("the taken device gradient is shared");
        assert!(matches!(tape.take_grad(p), Ok(Grad::Taken)));
    }
}

/// A leaf that is itself the root, and a leaf reached only through a
/// reshape view, both hand out a sole owner.
#[test]
fn take_grad_is_unique_through_views_and_at_the_root() {
    let cpu = cpu_exact();
    let mut tape = Tape::new(cpu.clone());
    let x = tape
        .leaf(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], cpu.budget()).unwrap())
        .unwrap();
    let v = tape.reshape(x, &[2, 2]).unwrap();
    let seed = fill_like(&tape, v, 0.5);
    tape.backward_with_grad(v, seed).unwrap();
    let mut taken = tape.take_grad(x).unwrap().present().unwrap();
    assert_eq!(taken.to_f32_vec().unwrap(), vec![0.5; 4]);
    taken
        .ensure_writable_f32(4)
        .expect("reshape-view gradient is shared");

    tape.clear_grads();
    let seed = fill_like(&tape, x, 0.25);
    tape.backward_with_grad(x, seed).unwrap();
    let mut taken = tape.take_grad(x).unwrap().present().unwrap();
    assert_eq!(taken.to_f32_vec().unwrap(), vec![0.25; 4]);
    taken
        .ensure_writable_f32(4)
        .expect("root gradient is shared");
}

#[test]
fn take_grad_off_the_tape_is_out_of_range() {
    let mut tape = Tape::new(cpu_exact());
    let mut other = Tape::new(cpu_exact());
    let foreign = other
        .leaf(Tensor::from_f32(&[1.0], &[1], cpu_exact().budget()).unwrap())
        .unwrap();
    assert!(matches!(
        tape.take_grad(foreign),
        Err(OjasError::OutOfRange { .. })
    ));
    let g = record(&mut tape, false).unwrap();
    assert!(
        matches!(tape.take_grad(g.params[0]), Ok(Grad::NotComputed)),
        "no backward yet"
    );
    assert!(matches!(
        tape.take_grad(foreign),
        Err(OjasError::OutOfRange { .. })
    ));
}

/// An add hands its gradient to both inputs without a copy, and a fan-in
/// adds into one allocation: `h + h` charges the seed and one sum during
/// the walk (before 2026-10-07 the add's backward wrote two copies and the
/// fan-in a third tensor), with the bits of `silu'(x)` at an upstream 1.
#[test]
fn add_fan_in_shares_the_gradient_and_sums_into_one_tensor() {
    let n = 4096usize;
    let cpu = cpu_exact();
    let budget = cpu.budget().clone();
    let xv = Tensor::from_f32(&data(5, n), &[n], &budget).unwrap();
    let ones = Tensor::from_f32(&vec![1.0; n], &[n], &budget).unwrap();
    let want = bits(&cpu.silu_backward(&xv, &ones).unwrap());
    drop(ones);
    let mut tape = Tape::new(cpu.clone());
    let x = tape.leaf(xv).unwrap();
    let h = tape.silu(x).unwrap();
    let y = tape.add(h, h).unwrap();
    let seed = fill_like(&tape, y, 0.5);
    let before = budget.live_bytes().unwrap();
    budget.reset_peak();
    tape.backward_with_grad(y, seed).unwrap();
    // `seed` is already allocated before `before`, so the walk allocates only the sum tensor.
    assert_eq!(budget.peak_bytes() - before, 4 * n as u64, "walk peak");
    let mut g = tape.take_grad(x).unwrap().present().unwrap();
    assert_eq!(bits(&g), want);
    g.ensure_writable_f32(n).expect("leaf gradient is shared");
}

/// Two leaves added directly, and a leaf added to a reshape of another,
/// end the walk holding one gradient between them; each still hands out a
/// sole owner, with the seed's bits.
#[test]
fn take_grad_is_unique_when_an_add_reaches_two_leaves() {
    let cpu = cpu_exact();
    for through_reshape in [false, true] {
        let mut tape = Tape::new(cpu.clone());
        let leaf = |tape: &mut Tape<CpuBackend>, seed: u32, shape: &[usize]| {
            let v = Tensor::from_f32(&data(seed, 4), shape, cpu.budget()).unwrap();
            tape.leaf(v).unwrap()
        };
        let a = leaf(&mut tape, 6, &[2, 2]);
        let (b, other) = if through_reshape {
            let b = leaf(&mut tape, 7, &[4]);
            (b, tape.reshape(b, &[2, 2]).unwrap())
        } else {
            let b = leaf(&mut tape, 7, &[2, 2]);
            (b, b)
        };
        let s = tape.add(a, other).unwrap();
        let seed = fill_like(&tape, s, 0.5);
        tape.backward_with_grad(s, seed).unwrap();
        for (name, var) in [("a", a), ("b", b)] {
            let mut g = tape.take_grad(var).unwrap().present().unwrap();
            assert_eq!(g.to_f32_vec().unwrap(), vec![0.5; 4], "{name}");
            g.ensure_writable_f32(4)
                .unwrap_or_else(|e| panic!("{name} (reshape {through_reshape}) is shared: {e}"));
        }
    }
}

/// A fused cross-entropy at the root seeded with 1/4 scales its stored
/// gradients where they are: the walk charges exactly what the seed-1 walk
/// does (before 2026-10-07 each gradient was copied to the host, scaled and
/// rebuilt as a new charged tensor), and the bits are 1/4 of seed 1's.
#[test]
fn a_seeded_fused_loss_scales_its_gradients_without_a_charge() {
    let (rows, dim, vocab) = (6usize, 8usize, 32usize);
    let cpu = cpu_exact();
    let budget = cpu.budget().clone();
    let xv = Tensor::from_f32(&data(8, rows * dim), &[rows, dim], &budget).unwrap();
    let wv = Tensor::from_f32(&data(9, vocab * dim), &[vocab, dim], &budget).unwrap();
    let ids: Vec<u32> = (0..rows as u32).map(|i| (i * 5) % vocab as u32).collect();
    let chunk = CeChunk { rows: 4, cols: 16 };
    let walk = |seed: f32| {
        let mut tape = Tape::new(cpu.clone());
        let x = tape.leaf(xv.clone()).unwrap();
        let w = tape.leaf(wv.clone()).unwrap();
        let targets = Tensor::from_u32(&ids, &[rows], &budget).unwrap();
        let loss = tape
            .linear_cross_entropy(x, w, targets, None, chunk)
            .unwrap();
        let before = budget.live_bytes().unwrap();
        budget.reset_peak();
        tape.backward_seeded(loss, seed).unwrap();
        let peak = budget.peak_bytes() - before;
        let gx = tape.take_grad(x).unwrap().present().unwrap();
        let gw = tape.take_grad(w).unwrap().present().unwrap();
        (peak, gx.to_f32_vec().unwrap(), gw.to_f32_vec().unwrap())
    };
    let (unit_peak, gx1, gw1) = walk(1.0);
    let (peak, gx, gw) = walk(0.25);
    assert_eq!(peak, unit_peak, "seed 1/4 walk peak");
    let quarter = |v: &[f32]| v.iter().map(|x| (x * 0.25).to_bits()).collect::<Vec<_>>();
    assert_eq!(
        gx.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        quarter(&gx1)
    );
    assert_eq!(
        gw.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        quarter(&gw1)
    );
}

#[test]
fn cross_tape_handles_are_rejected_even_at_matching_indices() {
    let cpu = cpu_exact();
    let mut tape_a = Tape::new(cpu.clone());
    let mut tape_b = Tape::new(cpu.clone());
    let a = tape_a
        .leaf(Tensor::from_f32(&[1.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    let b = tape_b
        .leaf(Tensor::from_f32(&[2.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    assert_eq!(a.index(), b.index());
    assert_ne!(a, b);
    assert!(matches!(tape_a.value(b), Err(OjasError::OutOfRange { .. })));
    assert!(matches!(tape_a.grad(b), Err(OjasError::OutOfRange { .. })));
    assert!(matches!(
        tape_a.take_grad(b),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(tape_a.silu(b), Err(OjasError::OutOfRange { .. })));
    assert!(matches!(
        tape_a.backward(b),
        Err(OjasError::OutOfRange { .. })
    ));
    let ones = ones_like(&tape_b, b);
    assert!(matches!(
        tape_a.backward_with_grad(b, ones),
        Err(OjasError::OutOfRange { .. })
    ));
}

#[test]
fn post_clear_handles_are_rejected_even_after_repopulating_same_index() {
    let cpu = cpu_exact();
    let mut tape = Tape::new(cpu.clone());
    let old = tape
        .leaf(Tensor::from_f32(&[1.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    assert_eq!(old.index(), 0);
    tape.clear();
    let fresh = tape
        .leaf(Tensor::from_f32(&[2.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    assert_eq!(fresh.index(), 0);
    assert_ne!(old, fresh);
    assert!(matches!(tape.value(old), Err(OjasError::OutOfRange { .. })));
    assert!(matches!(tape.grad(old), Err(OjasError::OutOfRange { .. })));
    assert!(matches!(
        tape.take_grad(old),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(tape.silu(old), Err(OjasError::OutOfRange { .. })));
    assert!(matches!(
        tape.backward(old),
        Err(OjasError::OutOfRange { .. })
    ));
    // The fresh handle works normally.
    assert_eq!(tape.value(fresh).unwrap().to_f32_vec().unwrap(), vec![2.0]);
}

#[test]
fn grad_distinguishes_present_frozen_taken_and_not_computed() {
    let cpu = cpu_exact();
    let mut tape = Tape::new(cpu.clone());
    let live = tape
        .leaf(Tensor::from_f32(&[2.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    let frozen = tape
        .frozen_leaf(Tensor::from_f32(&[3.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    let unused = tape
        .leaf(Tensor::from_f32(&[5.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    let prod = tape.mul(live, frozen).unwrap();

    // Before backward: live and unused are NotComputed, frozen is Frozen.
    assert!(matches!(tape.grad(live), Ok(Grad::NotComputed)));
    assert!(matches!(tape.grad(unused), Ok(Grad::NotComputed)));
    assert!(matches!(tape.grad(frozen), Ok(Grad::Frozen)));
    assert!(matches!(tape.take_grad(live), Ok(Grad::NotComputed)));
    assert!(matches!(tape.take_grad(frozen), Ok(Grad::Frozen)));

    tape.backward(prod).unwrap();

    // After backward: live is Present, frozen is Frozen, unused and prod are NotComputed.
    assert!(matches!(tape.grad(live), Ok(Grad::Present(_))));
    assert!(matches!(tape.grad(frozen), Ok(Grad::Frozen)));
    assert!(matches!(tape.grad(unused), Ok(Grad::NotComputed)));
    assert!(matches!(tape.grad(prod), Ok(Grad::NotComputed)));

    // Taking live transitions it to Taken; subsequent grad and take_grad return Taken.
    let g = tape.take_grad(live).unwrap().present().unwrap();
    assert_eq!(g.to_f32_vec().unwrap(), vec![3.0]);
    assert!(matches!(tape.grad(live), Ok(Grad::Taken)));
    assert!(matches!(tape.take_grad(live), Ok(Grad::Taken)));

    // clear_grads resets Taken back to NotComputed, while Frozen remains Frozen.
    tape.clear_grads();
    assert!(matches!(tape.grad(live), Ok(Grad::NotComputed)));
    assert!(matches!(tape.grad(frozen), Ok(Grad::Frozen)));
}

#[test]
fn backward_rejects_non_scalar_roots_and_backward_with_grad_checks_shape() {
    let cpu = cpu_exact();
    let mut tape = Tape::new(cpu.clone());
    let x = tape
        .leaf(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], cpu.budget()).unwrap())
        .unwrap();
    let y = tape.silu(x).unwrap();

    assert!(matches!(tape.backward(y), Err(OjasError::Shape { .. })));
    assert!(matches!(
        tape.backward_seeded(y, 0.5),
        Err(OjasError::Shape { .. })
    ));
    let wrong_shape = Tensor::from_f32(&[1.0; 4], &[4], cpu.budget()).unwrap();
    assert!(matches!(
        tape.backward_with_grad(y, wrong_shape),
        Err(OjasError::Shape { .. })
    ));

    // Explicit upstream gradient of matching shape succeeds.
    let seed = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], cpu.budget()).unwrap();
    tape.backward_with_grad(y, seed).unwrap();
    assert!(matches!(tape.grad(x), Ok(Grad::Present(_))));
}

#[test]
fn repeated_backward_is_rejected_until_clear_grads_or_clear() {
    let cpu = cpu_exact();
    let mut tape = Tape::new(cpu.clone());
    let x = tape
        .leaf(Tensor::from_f32(&[2.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    let y = tape.mul(x, x).unwrap();

    tape.backward(y).unwrap();
    assert_eq!(
        tape.grad(x)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        vec![4.0]
    );

    // Second backward without reset is refused with Unsupported and leaves existing grad intact.
    assert!(matches!(
        tape.backward(y),
        Err(OjasError::Unsupported { .. })
    ));
    assert!(matches!(
        tape.backward_seeded(y, 0.5),
        Err(OjasError::Unsupported { .. })
    ));
    let seed = ones_like(&tape, y);
    assert!(matches!(
        tape.backward_with_grad(y, seed),
        Err(OjasError::Unsupported { .. })
    ));
    assert_eq!(
        tape.grad(x)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        vec![4.0]
    );

    // clear_grads allows a new backward pass on the same graph.
    tape.clear_grads();
    tape.backward_seeded(y, 0.5).unwrap();
    assert_eq!(
        tape.grad(x)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        vec![2.0]
    );

    // clear allows recording and differentiating a new graph.
    tape.clear();
    let x2 = tape
        .leaf(Tensor::from_f32(&[3.0], &[1], cpu.budget()).unwrap())
        .unwrap();
    let y2 = tape.mul(x2, x2).unwrap();
    tape.backward(y2).unwrap();
    assert_eq!(
        tape.grad(x2)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        vec![6.0]
    );
}
