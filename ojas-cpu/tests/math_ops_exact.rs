#![forbid(unsafe_code)]

use ojas_core::{BackendFloat, BackendModule, Budget, DType, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;

fn backend(threads: usize) -> CpuBackend {
    CpuBackend::with_threads(Budget::new(64 * 1024 * 1024), threads)
        .expect("CpuBackend::with_threads")
        .with_numerics(Numerics::Exact)
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.f32_slice()
        .expect("f32 tensor")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn tensor_constructors_are_deterministic_and_budgeted() {
    let budget = Budget::new(1024 * 1024);

    let ones = Tensor::ones(&[3, 4], DType::F32, &budget).expect("ones");
    assert_eq!(ones.shape(), &[3, 4]);
    assert!(ones.f32_slice().expect("f32").iter().all(|&v| v == 1.0));

    let u1 = Tensor::rand_seeded(&[64], 42, 0, &budget).expect("rand_seeded");
    let u2 = Tensor::rand_seeded(&[64], 42, 0, &budget).expect("rand_seeded");
    let u3 = Tensor::rand_seeded(&[64], 43, 0, &budget).expect("rand_seeded");
    assert_eq!(bits(&u1), bits(&u2));
    assert_ne!(bits(&u1), bits(&u3));
    for &v in u1.f32_slice().expect("f32") {
        assert!((0.0..1.0).contains(&v), "rand_seeded out of [0,1): {v}");
    }

    let n1 = Tensor::randn_seeded(&[512], 7, 0, &budget).expect("randn_seeded");
    let n2 = Tensor::randn_seeded(&[512], 7, 0, &budget).expect("randn_seeded");
    let n3 = Tensor::randn_seeded(&[512], 8, 0, &budget).expect("randn_seeded");
    assert_eq!(bits(&n1), bits(&n2));
    assert_ne!(bits(&n1), bits(&n3));
    let vals = n1.f32_slice().expect("f32");
    assert!(vals.iter().all(|v| v.is_finite()));
    let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len() as f64;
    let var = vals
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / vals.len() as f64;
    assert!(mean.abs() < 0.2, "unexpected randn mean {mean}");
    assert!((0.7..1.3).contains(&var), "unexpected randn var {var}");

    let tiny = Budget::new(16);
    assert!(matches!(
        Tensor::ones(&[8], DType::F32, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        Tensor::rand_seeded(&[8], 1, 0, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
    assert!(matches!(
        Tensor::randn_seeded(&[8], 1, 0, &tiny),
        Err(OjasError::CapacityExceeded { .. })
    ));
}

#[test]
fn new_cpu_ops_are_bit_identical_across_thread_counts() {
    let b1 = backend(1);
    let b4 = backend(4);

    let shape = &[17, 23];
    let a = Tensor::randn_seeded(shape, 101, 0, b1.budget()).expect("a");
    let pos_a = Tensor::from_f32(
        &a.f32_slice()
            .expect("f32")
            .iter()
            .map(|&v| v.abs() + 0.5)
            .collect::<Vec<_>>(),
        shape,
        b1.budget(),
    )
    .expect("pos_a");
    let b = Tensor::from_f32(
        &Tensor::randn_seeded(shape, 202, 0, b1.budget())
            .expect("b")
            .f32_slice()
            .expect("f32")
            .iter()
            .map(|&v| if v >= 0.0 { v + 0.5 } else { v - 0.5 })
            .collect::<Vec<_>>(),
        shape,
        b1.budget(),
    )
    .expect("b");
    let gy = Tensor::randn_seeded(shape, 303, 0, b1.budget()).expect("gy");

    assert_eq!(
        bits(&b1.sub_forward(&a, &b).expect("sub1")),
        bits(&b4.sub_forward(&a, &b).expect("sub4"))
    );
    let (da1, db1) = b1.sub_backward(&a, &b, &gy).expect("sub_b1");
    let (da4, db4) = b4.sub_backward(&a, &b, &gy).expect("sub_b4");
    assert_eq!(bits(&da1), bits(&da4));
    assert_eq!(bits(&db1), bits(&db4));

    assert_eq!(
        bits(&b1.div_forward(&a, &b).expect("div1")),
        bits(&b4.div_forward(&a, &b).expect("div4"))
    );
    let (da1, db1) = b1.div_backward(&a, &b, &gy).expect("div_b1");
    let (da4, db4) = b4.div_backward(&a, &b, &gy).expect("div_b4");
    assert_eq!(bits(&da1), bits(&da4));
    assert_eq!(bits(&db1), bits(&db4));

    assert_eq!(
        bits(&b1.pow_forward(&pos_a, 1.5).expect("pow1")),
        bits(&b4.pow_forward(&pos_a, 1.5).expect("pow4"))
    );
    assert_eq!(
        bits(&b1.pow_backward(&pos_a, &gy, 1.5).expect("pow_b1")),
        bits(&b4.pow_backward(&pos_a, &gy, 1.5).expect("pow_b4"))
    );

    assert_eq!(
        bits(&b1.sqrt_forward(&pos_a).expect("sqrt1")),
        bits(&b4.sqrt_forward(&pos_a).expect("sqrt4"))
    );
    assert_eq!(
        bits(&b1.sqrt_backward(&pos_a, &gy).expect("sqrt_b1")),
        bits(&b4.sqrt_backward(&pos_a, &gy).expect("sqrt_b4"))
    );

    assert_eq!(
        bits(&b1.exp_forward(&a).expect("exp1")),
        bits(&b4.exp_forward(&a).expect("exp4"))
    );
    assert_eq!(
        bits(&b1.exp_backward(&a, &gy).expect("exp_b1")),
        bits(&b4.exp_backward(&a, &gy).expect("exp_b4"))
    );

    assert_eq!(
        bits(&b1.log_forward(&pos_a).expect("log1")),
        bits(&b4.log_forward(&pos_a).expect("log4"))
    );
    assert_eq!(
        bits(&b1.log_backward(&pos_a, &gy).expect("log_b1")),
        bits(&b4.log_backward(&pos_a, &gy).expect("log_b4"))
    );

    let (drop1, mask1) = b1.dropout_forward(&a, 0.3, 999, 0).expect("drop1");
    let (drop4, mask4) = b4.dropout_forward(&a, 0.3, 999, 0).expect("drop4");
    assert_eq!(bits(&drop1), bits(&drop4));
    assert_eq!(bits(&mask1), bits(&mask4));
    assert_eq!(
        bits(&b1.dropout_backward(&mask1, &gy).expect("drop_b1")),
        bits(&b4.dropout_backward(&mask4, &gy).expect("drop_b4"))
    );

    assert_eq!(
        bits(&b1.mse_loss_forward(&a, &b).expect("mse1")),
        bits(&b4.mse_loss_forward(&a, &b).expect("mse4"))
    );
    assert_eq!(
        bits(&b1.mse_loss_backward(&a, &b).expect("mse_b1")),
        bits(&b4.mse_loss_backward(&a, &b).expect("mse_b4"))
    );

    assert_eq!(
        bits(&b1.huber_loss_forward(&a, &b, 0.75).expect("hub1")),
        bits(&b4.huber_loss_forward(&a, &b, 0.75).expect("hub4"))
    );
    assert_eq!(
        bits(&b1.huber_loss_backward(&a, &b, 0.75).expect("hub_b1")),
        bits(&b4.huber_loss_backward(&a, &b, 0.75).expect("hub_b4"))
    );
}

#[test]
fn new_cpu_ops_refuse_invalid_domains_and_params() {
    let b = backend(1);
    let zeros = Tensor::zeros(&[4], DType::F32, b.budget()).expect("zeros");
    let ones = Tensor::ones(&[4], DType::F32, b.budget()).expect("ones");
    let neg = Tensor::from_f32(&[-1.0, 1.0, 2.0, 3.0], &[4], b.budget()).expect("neg");

    assert!(matches!(
        b.div_forward(&ones, &zeros),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        b.sqrt_forward(&neg),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        b.sqrt_backward(&zeros, &ones),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        b.log_forward(&zeros),
        Err(OjasError::NonFinite { .. })
    ));
    assert!(matches!(
        b.dropout_forward(&ones, 1.0, 0, 0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        b.dropout_forward(&ones, -0.1, 0, 0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        b.huber_loss_forward(&ones, &zeros, 0.0),
        Err(OjasError::OutOfRange { .. })
    ));
    assert!(matches!(
        b.huber_loss_forward(&ones, &zeros, -1.0),
        Err(OjasError::OutOfRange { .. })
    ));
}
