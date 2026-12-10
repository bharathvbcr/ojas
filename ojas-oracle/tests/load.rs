use ojas_core::backend_contract::RMS_NORM_EPS;
use ojas_core::{BackendModule, Budget, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_oracle::{parse_rms_norm, rms_norm_fixture};

#[test]
fn rms_norm_fixture_matches_cpu_reference() {
    let fixture = rms_norm_fixture().unwrap();
    assert_eq!(fixture.eps, 1e-6);
    assert_eq!(fixture.input_shape, vec![4]);
    assert_eq!(fixture.expected.len(), 4);

    let cpu = CpuBackend::new(Budget::new(1 << 20));
    let input: Vec<f32> = fixture.input.iter().copied().map(|v| v as f32).collect();
    let weight: Vec<f32> = fixture.weight.iter().copied().map(|v| v as f32).collect();
    let x = Tensor::from_f32(&input, &fixture.input_shape, cpu.budget()).unwrap();
    let w = Tensor::from_f32(&weight, &fixture.weight_shape, cpu.budget()).unwrap();
    let y = cpu.rms_norm_forward(&x, &w, RMS_NORM_EPS).unwrap();
    for (got, expect) in y.to_f32_vec().unwrap().iter().zip(&fixture.expected) {
        assert!((f64::from(*got) - expect).abs() < 1e-5, "{got} vs {expect}");
    }
}

#[test]
fn malformed_fixture_is_an_error() {
    match parse_rms_norm("{") {
        Err(_) => {}
        Ok(value) => panic!("truncated fixture parsed: {value:?}"),
    }
    match parse_rms_norm("") {
        Err(_) => {}
        Ok(_) => panic!("empty fixture parsed"),
    }
}

fn fixture_with(input: &str) -> String {
    format!(
        r#"{{"format": "ojas-oracle-fixture-v1", "op": "rms_norm", "eps": 1e-6,
        "input_shape": [2], "input": [{input}], "weight_shape": [2], "weight": [1.0, 1.0],
        "expected_shape": [2], "expected": [1.0, 1.0]}}"#
    )
}

#[test]
fn overflowing_fixture_numbers_are_errors_not_infinities() {
    assert!(parse_rms_norm(&fixture_with("0.5, 2.0")).is_ok());
    for bad in ["1e999, 2.0", "0.5, -1e400"] {
        match parse_rms_norm(&fixture_with(bad)) {
            Err(OjasError::OutOfRange { .. }) => {}
            other => panic!("{bad}: expected OutOfRange, got {other:?}"),
        }
    }
}

#[test]
fn wide_numeric_array_exceeds_the_fixture_tree_budget() {
    let n = 10_000usize;
    let nums = vec!["1"; n].join(",");
    let text = format!(
        r#"{{"format":"ojas-oracle-fixture-v1","op":"rms_norm","eps":1e-6,"input_shape":[{n}],"input":[{nums}],"weight_shape":[1],"weight":[1.0],"expected_shape":[{n}],"expected":[{nums}]}}"#
    );
    match parse_rms_norm(&text) {
        Err(OjasError::OutOfRange { detail, .. }) if detail.contains("budget") => {}
        Err(other) => panic!("expected a tree budget error, got {other}"),
        Ok(_) => panic!("parsed a {}-byte fixture without a budget", text.len()),
    }
}

#[test]
fn fixture_longer_than_four_mib_is_refused() {
    let mut text = fixture_with("0.5, 2.0");
    text.push_str(&" ".repeat(4 * 1024 * 1024));
    match parse_rms_norm(&text) {
        Err(OjasError::OutOfRange { detail, .. }) if detail.contains("4 MiB") => {}
        other => panic!("padded fixture should hit the input cap, got {other:?}"),
    }
}

#[test]
fn duplicate_keys_and_deep_nesting_are_errors() {
    let dup = fixture_with("0.5, 2.0").replacen(r#""eps": 1e-6"#, r#""eps": 1e-6, "eps": 1e-5"#, 1);
    match parse_rms_norm(&dup) {
        Err(OjasError::OutOfRange { .. }) => {}
        other => panic!("duplicate eps: expected OutOfRange, got {other:?}"),
    }
    let deep = format!("{}{}", "[".repeat(1 << 20), "]".repeat(1 << 20));
    match parse_rms_norm(&deep) {
        Err(OjasError::OutOfRange { .. }) => {}
        other => panic!("deep nesting: expected OutOfRange, got {other:?}"),
    }
}

/// The fixture reader is `ojas-io`'s strict JSON reader plus the fixture
/// policy. The policy still refuses `null` and string escapes; the shared
/// grammar now also refuses what the old fixture reader let through
/// (leading zeros, integers that do not fit exactly in f64).
#[test]
fn fixture_policy_and_strict_numbers() {
    assert!(parse_rms_norm(&fixture_with("0.5, 2.0")).is_ok());
    let refused = [
        (
            "null",
            fixture_with("0.5, 2.0").replacen("\"op\"", "\"note\": null, \"op\"", 1),
        ),
        (
            "escape",
            fixture_with("0.5, 2.0").replacen("rms_norm", "rms\\u005fnorm", 1),
        ),
        ("leading zero", fixture_with("0.5, 02.0")),
        ("plus sign", fixture_with("0.5, +2.0")),
        ("bare point", fixture_with("0.5, 2.")),
        ("inexact integer", fixture_with("0.5, 9007199254740993")),
        ("overflow", fixture_with("0.5, 1e400")),
        ("NaN", fixture_with("0.5, NaN")),
    ];
    for (what, text) in refused {
        match parse_rms_norm(&text) {
            Err(OjasError::OutOfRange { .. }) => {}
            other => panic!("{what}: expected OutOfRange, got {other:?}"),
        }
    }
    // Integers that are exact in f64 read as numbers, as before.
    let ints = parse_rms_norm(&fixture_with("1, -2")).unwrap();
    assert_eq!(ints.input, vec![1.0, -2.0]);
}
