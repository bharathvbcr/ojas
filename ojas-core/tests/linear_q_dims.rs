use ojas_core::shapes::{linear_q_backward_input_dims, linear_q_forward_dims};
use ojas_core::{quantize_affine, AffineSpec, Budget, DType, OjasError, Tensor};

fn budget() -> Budget {
    Budget::new(1 << 24)
}

fn t(shape: &[usize], dtype: DType) -> Tensor {
    Tensor::zeros(shape, dtype, &budget()).unwrap()
}

#[test]
fn linear_q_forward_dims_accepts_valid_q4_and_q8_shapes() {
    for (spec, words) in [(AffineSpec::q4(), 16usize), (AffineSpec::q8(), 32usize)] {
        let x = t(&[2, 3, 128], DType::F32);
        let packed = t(&[5, words], DType::U32);
        let scales = t(&[5, 2], DType::Bf16);
        let biases = t(&[5, 2], DType::Bf16);
        let d = linear_q_forward_dims(&x, &packed, &scales, &biases, spec).unwrap();
        assert_eq!(d.linear.rows, 6);
        assert_eq!(d.linear.in_features, 128);
        assert_eq!(d.linear.out_features, 5);
        assert_eq!(d.linear.out_shape, vec![2, 3, 5]);
        assert_eq!(d.affine.rows, 5);
        assert_eq!(d.affine.cols, 128);
        assert_eq!(d.affine.groups, 2);
        assert_eq!(d.affine.words, words);
    }
}

#[test]
fn linear_q_forward_dims_refuses_malformed_operands_under_own_name() {
    let x = t(&[2, 64], DType::F32);
    let packed = t(&[4, 16], DType::U32);
    let scales = t(&[4, 1], DType::Bf16);
    let biases = t(&[4, 1], DType::Bf16);

    match linear_q_forward_dims(
        &t(&[2, 64], DType::U32),
        &packed,
        &scales,
        &biases,
        AffineSpec::q8(),
    ) {
        Err(OjasError::Dtype { op, .. }) => assert_eq!(op, "linear_q_forward"),
        other => panic!("expected Dtype under linear_q_forward, got {other:?}"),
    }
    match linear_q_forward_dims(
        &t(&[2, 128], DType::F32),
        &packed,
        &scales,
        &biases,
        AffineSpec::q8(),
    ) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "linear_q_forward"),
        other => panic!("expected Shape under linear_q_forward, got {other:?}"),
    }
    match linear_q_forward_dims(&x, &packed, &scales, &biases, AffineSpec::q4()) {
        Err(OjasError::Shape { op, .. }) => assert_eq!(op, "linear_q_forward"),
        other => panic!("expected Shape for q4/q8 mismatch under linear_q_forward, got {other:?}"),
    }
}

#[test]
fn linear_q_backward_input_dims_validates_grad_shape_and_op_name() {
    let x = t(&[2, 3, 64], DType::Bf16);
    let packed = t(&[7, 8], DType::U32);
    let scales = t(&[7, 1], DType::Bf16);
    let biases = t(&[7, 1], DType::Bf16);
    let dy = t(&[2, 3, 7], DType::F32);

    let d =
        linear_q_backward_input_dims(&x, &packed, &scales, &biases, AffineSpec::q4(), &dy).unwrap();
    assert_eq!(d.linear.rows, 6);
    assert_eq!(d.linear.in_features, 64);
    assert_eq!(d.linear.out_features, 7);
    assert_eq!(d.linear.out_shape, vec![2, 3, 7]);

    let bad_dy = t(&[2, 3, 8], DType::F32);
    match linear_q_backward_input_dims(&x, &packed, &scales, &biases, AffineSpec::q4(), &bad_dy) {
        Err(OjasError::Shape { op, detail }) => {
            assert_eq!(op, "linear_q_backward_input");
            assert!(detail.contains("grad shape"), "{detail}");
        }
        other => panic!("expected Shape under linear_q_backward_input, got {other:?}"),
    }
}

#[test]
fn quantize_roundtrip_dims_smoke() {
    let b = budget();
    let w = Tensor::zeros(&[4, 64], DType::Bf16, &b).unwrap();
    let q = quantize_affine(&w, AffineSpec::q8(), &b).unwrap();
    let x = Tensor::zeros(&[3, 64], DType::F32, &b).unwrap();
    let d = linear_q_forward_dims(&x, q.packed(), q.scales(), q.biases(), q.spec()).unwrap();
    assert_eq!(d.linear.out_shape, vec![3, 4]);
}
