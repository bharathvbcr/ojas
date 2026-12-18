//! Unit tests for `Tape::backward_seeded_signed`: signed normal f32 seeds
//! negate gradients bit-for-bit relative to positive seeds, while non-finite,
//! zero, and subnormal seeds are refused.

use ojas_autograd::Tape;
use ojas_core::{Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;

#[test]
fn backward_seeded_signed_negates_gradients_and_refuses_invalid_seeds() {
    let cpu = CpuBackend::new(Budget::new(1 << 24)).with_numerics(Numerics::Exact);
    let budget = cpu.budget();

    let x_t = Tensor::from_f32(&[0.5, -1.25, 2.0, 0.75], &[2, 2], budget).unwrap();
    let w_t = Tensor::from_f32(&[0.2, -0.4, 0.6, 0.1, -0.3, 0.8], &[3, 2], budget).unwrap();
    let targets = Tensor::from_u32(&[1, 2], &[2], budget).unwrap();

    let run = |seed: f32| -> Result<(Vec<f32>, Vec<f32>), OjasError> {
        let mut tape = Tape::new(&cpu);
        let x = tape.leaf(x_t.clone())?;
        let w = tape.leaf(w_t.clone())?;
        let loss = tape.linear_cross_entropy(
            x,
            w,
            targets.clone(),
            None,
            ojas_core::CeChunk { rows: 16, cols: 16 },
        )?;
        tape.backward_seeded_signed(loss, seed)?;
        let gx = tape.take_grad(x)?.present().unwrap().to_f32_vec()?;
        let gw = tape.take_grad(w)?.present().unwrap().to_f32_vec()?;
        Ok((gx, gw))
    };

    let (gx_pos, gw_pos) = run(0.375).unwrap();
    let (gx_neg, gw_neg) = run(-0.375).unwrap();

    for (&a, &b) in gx_pos.iter().zip(&gx_neg) {
        assert_eq!((-a).to_bits(), b.to_bits());
    }
    for (&a, &b) in gw_pos.iter().zip(&gw_neg) {
        assert_eq!((-a).to_bits(), b.to_bits());
    }

    assert!(matches!(run(f32::NAN), Err(OjasError::NonFinite { .. })));
    assert!(matches!(
        run(f32::NEG_INFINITY),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(run(0.0), Err(OjasError::OutOfRange { .. })));
    assert!(matches!(run(-0.0), Err(OjasError::OutOfRange { .. })));
    assert!(matches!(
        run(-f32::from_bits(1)),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        run(f32::from_bits(1)),
        Err(OjasError::OutOfRange { .. })
    ));
}
