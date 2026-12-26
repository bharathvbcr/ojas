//! The core matmul-class validators admit `Fp8E4M3` operands so a backend
//! with native FP8 compute can run them. The CPU reference has no FP8 matmul
//! lane: every such call is refused with `OjasError::Dtype`.

use ojas_core::{BackendModule, Budget, DType, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn refused<T: std::fmt::Debug>(op: &str, r: Result<T, OjasError>) {
    assert!(
        matches!(
            r,
            Err(OjasError::Dtype {
                expected: DType::F32,
                got: DType::Fp8E4M3,
                ..
            })
        ),
        "{op}: expected Dtype(F32, Fp8E4M3), got {r:?}"
    );
}

#[test]
fn cpu_refuses_fp8_matmul_class_operands() {
    let budget = Budget::new(1 << 20);
    let b = CpuBackend::new(budget.clone());
    let fp8 = |shape: &[usize]| {
        let n: usize = shape.iter().product();
        Tensor::from_fp8_bits(&vec![0x38u8; n], shape, &budget).unwrap()
    };
    let x = fp8(&[2, 4]);
    let w = fp8(&[3, 4]);
    let xf = Tensor::from_f32(&[0.5; 8], &[2, 4], &budget).unwrap();
    refused("linear_forward", b.linear_forward(&x, &w));
    refused("linear_forward (mixed)", b.linear_forward(&xf, &w));
    let q = fp8(&[1, 2, 2, 4]);
    refused(
        "causal_sdpa_forward",
        b.causal_sdpa_forward(&q, &q, &q, None),
    );
    let ids = Tensor::from_u32(&[0, 1], &[2], &budget).unwrap();
    refused("embedding_forward", b.embedding_forward(&w, &ids));
}
