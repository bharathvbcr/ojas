//! The core matmul-class validators admit `Fp8E4M3` operands so a backend
//! with native FP8 compute can run them. wgpu has no FP8 matmul lane: every
//! such call is refused with `OjasError::Dtype`, never read as f32 words.

mod common;

use common::{fresh, host_budget};
use ojas_core::{BackendCore, BackendFloat, BackendModule, DType, OjasError, Tensor};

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
fn wgpu_refuses_fp8_matmul_class_operands() {
    let g = fresh();
    let fp8 = |shape: &[usize]| {
        let n: usize = shape.iter().product();
        let host = Tensor::from_fp8_bits(&vec![0x38u8; n], shape, host_budget()).unwrap();
        g.upload(&host).unwrap()
    };
    let x = fp8(&[2, 4]);
    let w = fp8(&[3, 4]);
    refused("linear_forward", g.linear_forward(&x, &w));
    let q = fp8(&[1, 2, 2, 4]);
    refused(
        "causal_sdpa_forward",
        g.causal_sdpa_forward(&q, &q, &q, None),
    );
    let ids = g
        .upload(&Tensor::from_u32(&[0, 1], &[2], host_budget()).unwrap())
        .unwrap();
    refused("embedding_forward", g.embedding_forward(&w, &ids));
}
