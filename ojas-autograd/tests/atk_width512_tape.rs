//! Attack tests against lane D (card ft-0ae1027f) at the Tape: on Metal a
//! causal_sdpa at head dim 257 to 512 records its forward (the 512 kernel),
//! and `backward` fails with `UnsupportedHeadDim` naming 256
//! (`METAL_MAX_GENERAL_HEAD_DIM`); the tape stays usable after `clear`.

#![cfg(target_os = "macos")]

use ojas_autograd::{Grad, Tape};
use ojas_core::{BackendCore, Budget, OjasError, Tensor};
use ojas_metal::MetalBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};

fn vals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            2.0 * u - 1.0
        })
        .collect()
}

fn tensor(shape: &[usize], seed: u64) -> Tensor {
    let n = shape.iter().product();
    match Tensor::from_f32(&vals(n, seed), shape, &Budget::new(1 << 30)) {
        Ok(t) => t,
        Err(e) => panic!("host tensor: {e:?}"),
    }
}

/// The Metal backend, or `None` when `OJAS_ALLOW_NO_GPU=1` and none opens
/// (a missing device fails the test otherwise).
fn backend() -> Option<MetalBackend> {
    open_or_skip(
        Gpu::Metal,
        "MetalBackend::new",
        MetalBackend::new(Budget::new(1 << 30)),
    )
}

fn bits(t: &Tensor) -> Vec<u32> {
    let host = t.to_host(&Budget::new(1 << 30)).expect("download");
    host.to_f32_vec()
        .expect("decode")
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// Record q, k, v leaves and a causal_sdpa over them; returns the output.
fn record(
    tape: &mut Tape<MetalBackend>,
    (h, hkv, t, d): (usize, usize, usize, usize),
    window: Option<usize>,
) -> (ojas_autograd::Var, ojas_autograd::Var) {
    let qt = tape
        .backend()
        .upload(&tensor(&[1, h, t, d], 1))
        .expect("q upload");
    let kt = tape
        .backend()
        .upload(&tensor(&[1, hkv, t, d], 2))
        .expect("k upload");
    let vt = tape
        .backend()
        .upload(&tensor(&[1, hkv, t, d], 3))
        .expect("v upload");
    let q = tape.leaf(qt).expect("q leaf");
    let k = tape.leaf(kt).expect("k leaf");
    let v = tape.leaf(vt).expect("v leaf");
    let out = tape
        .causal_sdpa(q, k, v, window)
        .unwrap_or_else(|e| panic!("causal_sdpa {d}: the forward must record: {e:?}"));
    (q, out)
}

/// A ones seed for the non-scalar attention output `v`: #61 made
/// `Tape::backward` take only a scalar root.
fn ones_for(tape: &Tape<MetalBackend>, v: ojas_autograd::Var) -> Result<Tensor, OjasError> {
    let val = tape.value(v)?;
    Tensor::from_f32(
        &vec![1.0; val.num_elements()?],
        val.shape(),
        tape.backend().budget(),
    )
}

/// At 512 and 257 the forward records on the Metal tape and its value equals
/// the backend's own forward bit for bit; backward refuses naming 256 and
/// leaves no gradient; after clear() the tape records and differentiates a
/// 64-wide attention and records a 512 forward again.
#[test]
fn the_forward_records_the_backward_names_256_and_the_tape_survives_clear() {
    let Some(m) = backend() else {
        return;
    };
    let mut tape = Tape::new(m.clone());
    for d in [512usize, 257] {
        for window in [None, Some(3usize)] {
            tape.clear();
            let (q, out) = record(&mut tape, (2, 1, 17, d), window);
            m.sync().expect("sync after the forward");
            // Same operands straight on the backend: the same bits.
            let direct = {
                let up = |s: &[usize], seed| m.upload(&tensor(s, seed)).expect("upload");
                let (dq, dk, dv) = (
                    up(&[1, 2, 17, d], 1),
                    up(&[1, 1, 17, d], 2),
                    up(&[1, 1, 17, d], 3),
                );
                let (y, _) =
                    ojas_core::BackendModule::causal_sdpa_forward(&m, &dq, &dk, &dv, window)
                        .expect("direct forward");
                m.sync().expect("sync");
                y
            };
            let rec = tape.value(out).expect("recorded value");
            assert_eq!(
                bits(rec),
                bits(&direct),
                "d{d} window {window:?}: tape value differs"
            );
            let ones = ones_for(&tape, out).expect("seed");
            match tape.backward_with_grad(out, ones) {
                Err(OjasError::UnsupportedHeadDim { head_dim, limit }) => {
                    assert_eq!((head_dim, limit), (d as u32, 256), "d{d}: wrong refusal")
                }
                other => panic!("d{d} window {window:?}: backward must be UnsupportedHeadDim naming 256, got {other:?}"),
            }
            assert!(
                matches!(tape.grad(q), Ok(Grad::NotComputed)),
                "d{d}: a failed backward left a gradient"
            );
            m.sync().expect("sync after the refused backward");
        }
    }
    // clear() leaves the tape usable: a trainable 64-wide attention differentiates.
    tape.clear();
    let (q, out) = record(&mut tape, (2, 1, 17, 64), None);
    let ones = ones_for(&tape, out).expect("seed at 64");
    tape.backward_with_grad(out, ones)
        .expect("backward at 64 after clear");
    m.sync().expect("sync");
    let g = tape
        .grad(q)
        .expect("q is on the tape")
        .present()
        .expect("q gradient at 64");
    assert_eq!(g.shape(), &[1, 2, 17, 64]);
    assert!(
        bits(g).iter().all(|b| f32::from_bits(*b).is_finite()),
        "non-finite gradient"
    );
    // And a 512 forward records again on the same tape.
    tape.clear();
    let (_, out) = record(&mut tape, (2, 1, 17, 512), None);
    m.sync().expect("sync");
    assert_eq!(tape.value(out).expect("value").shape(), &[1, 2, 17, 512]);
}

/// 513 is refused by the forward at record time, naming 512, and the tape
/// remains usable.
#[test]
fn width_513_does_not_record_and_the_tape_stays_usable() {
    let Some(m) = backend() else {
        return;
    };
    let mut tape = Tape::new(m.clone());
    let qt = m.upload(&tensor(&[1, 1, 4, 513], 1)).expect("upload");
    let q = tape.leaf(qt).expect("leaf");
    let r = tape.causal_sdpa(q, q, q, None);
    match r {
        Err(OjasError::UnsupportedHeadDim {
            head_dim: 513,
            limit: 512,
        }) => {}
        other => panic!("513 must be UnsupportedHeadDim naming 512, got {other:?}"),
    }
    tape.clear();
    let (_, out) = record(&mut tape, (1, 1, 8, 512), None);
    m.sync().expect("sync");
    assert_eq!(tape.value(out).expect("value").shape(), &[1, 1, 8, 512]);
}
