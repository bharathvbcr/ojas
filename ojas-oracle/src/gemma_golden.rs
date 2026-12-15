//! Gemma Embedding ops golden parity verification against PyTorch.
//!
//! `fixtures/gemma_ops/golden.txt` (written by
//! `python/gemma_ops_fixture.py`) holds reference cases for:
//! 1. `gelu_tanh` forward & backward
//! 2. `seq_mean` masked sequence mean pooling
//! 3. `l2_normalize` Matryoshka prefix L2 normalization
//! 4. `rms_qkv_norm` with learned Q/K weights and weightless V
//! 5. `swa` non-causal symmetric sliding window attention (|i - j| <= W)
//!
//! [`check`] runs a backend through [`ojas_core::BackendCore::upload`] on every case and measures
//! against PyTorch references within pre-specified tolerance bounds.

use std::collections::HashMap;

use ojas_core::{AttentionOpts, Backend, Budget, OjasError, Tensor};

const GOLDEN: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/fixtures/gemma_ops/golden.txt"
));

/// The number of cases `golden.txt` actually carries, so that a case lost
/// from the fixture fails the gate instead of passing it. A floor well under
/// the real count is a check that cannot fail: at 15 against 22 cases, seven
/// could disappear unnoticed.
pub const MIN_CASES: usize = 22;

/// One fixture case.
pub struct GoldenCase {
    /// Op (`op`).
    pub op: String,
    /// Name (`name`).
    pub name: String,
    /// Params (`params`).
    pub params: Vec<String>,
    f32_tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    f64_tensors: HashMap<String, (Vec<usize>, Vec<f64>)>,
    u32_tensors: HashMap<String, (Vec<usize>, Vec<u32>)>,
}

impl GoldenCase {
    /// Executes or returns shape.
    pub fn shape(&self, key: &str) -> &[usize] {
        if let Some((shape, _)) = self.f32_tensors.get(key) {
            shape
        } else if let Some((shape, _)) = self.f64_tensors.get(key) {
            shape
        } else if let Some((shape, _)) = self.u32_tensors.get(key) {
            shape
        } else {
            panic!("tensor {key} not found in case {}", self.name);
        }
    }

    /// Executes or returns f32 values.
    pub fn f32_values(&self, key: &str) -> &[f32] {
        &self.f32_tensors[key].1
    }

    /// Executes or returns f64 values.
    pub fn f64_values(&self, key: &str) -> &[f64] {
        &self.f64_tensors[key].1
    }

    /// Executes or returns u32 values.
    pub fn u32_values(&self, key: &str) -> &[u32] {
        &self.u32_tensors[key].1
    }

    /// Executes or returns host f32.
    pub fn host_f32(&self, key: &str, budget: &Budget) -> Result<Tensor, OjasError> {
        let (shape, data) = &self.f32_tensors[key];
        Tensor::from_f32(data, shape, budget)
    }

    /// Executes or returns host u32.
    pub fn host_u32(&self, key: &str, budget: &Budget) -> Result<Tensor, OjasError> {
        let (shape, data) = &self.u32_tensors[key];
        Tensor::from_u32(data, shape, budget)
    }
}

/// The fixture cases, in file order.
pub fn parse() -> Vec<GoldenCase> {
    let mut lines = GOLDEN.lines();
    assert_eq!(lines.next(), Some("ojas-gemma-ops-golden-v1"));
    let torch = lines.next().expect("torch version line");
    assert!(torch.starts_with("torch "), "{torch}");

    let mut cases = Vec::new();
    let mut open: Option<GoldenCase> = None;

    for line in lines {
        let mut f = line.split_whitespace();
        match f.next() {
            Some("case") => {
                let op = f.next().unwrap().to_string();
                let name = f.next().unwrap().to_string();
                let params = f.map(|s| s.to_string()).collect();
                open = Some(GoldenCase {
                    op,
                    name,
                    params,
                    f32_tensors: HashMap::new(),
                    f64_tensors: HashMap::new(),
                    u32_tensors: HashMap::new(),
                });
            }
            Some("t") => {
                let key = f.next().unwrap().to_string();
                let dtype = f.next().unwrap();
                let dims = f.next().unwrap();
                let shape: Vec<usize> = if dims == "-" {
                    vec![]
                } else {
                    dims.split(',').map(|d| d.parse().unwrap()).collect()
                };

                let case = open.as_mut().expect("tensor outside a case");
                match dtype {
                    "f32" => {
                        let data: Vec<f32> = f
                            .map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap()))
                            .collect();
                        assert_eq!(
                            data.len(),
                            shape.iter().product::<usize>(),
                            "f32 size mismatch for {key} in {}",
                            case.name
                        );
                        case.f32_tensors.insert(key, (shape, data));
                    }
                    "f64" => {
                        let data: Vec<f64> = f
                            .map(|h| f64::from_bits(u64::from_str_radix(h, 16).unwrap()))
                            .collect();
                        assert_eq!(
                            data.len(),
                            shape.iter().product::<usize>(),
                            "f64 size mismatch for {key} in {}",
                            case.name
                        );
                        case.f64_tensors.insert(key, (shape, data));
                    }
                    "u32" => {
                        let data: Vec<u32> =
                            f.map(|h| u32::from_str_radix(h, 16).unwrap()).collect();
                        assert_eq!(
                            data.len(),
                            shape.iter().product::<usize>(),
                            "u32 size mismatch for {key} in {}",
                            case.name
                        );
                        case.u32_tensors.insert(key, (shape, data));
                    }
                    other => panic!("unknown dtype {other}"),
                }
            }
            Some("end") => {
                cases.push(open.take().expect("end outside a case"));
            }
            None => {}
            Some(other) => panic!("unknown line {other}"),
        }
    }
    assert!(open.is_none(), "unterminated case");
    cases
}

/// Executes or returns max abs diff.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0f64, |m, (&x, &y)| {
        f64::max(m, (f64::from(x) - f64::from(y)).abs())
    })
}

/// Executes or returns cosine similarity.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 1.0;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt())
}

/// Executes or returns l2 norm.
pub fn l2_norm(a: &[f32]) -> f64 {
    a.iter()
        .fold(0.0f64, |acc, &v| acc + f64::from(v) * f64::from(v))
        .sqrt()
}

/// Struct `OpRecord`.
pub struct OpRecord {
    /// Op (`op`).
    pub op: String,
    /// Case (`case`).
    pub case: String,
    /// Max abs (`max_abs`).
    pub max_abs: f64,
    /// Cosine (`cosine`).
    pub cosine: f64,
}

/// Struct `Report`.
pub struct Report {
    /// Cases run (`cases_run`).
    pub cases_run: usize,
    /// How many records the parsed fixture should have produced, derived by
    /// `expected_records`. `check` asserts the real count equals it, so a
    /// caller needs no hand-written number of its own.
    pub expected_records: usize,
    /// Records (`records`).
    pub records: Vec<OpRecord>,
}

/// How many `OpRecord`s `check` must produce for `cases`, derived from the
/// fixture rather than written down beside it.
///
/// `gelu_tanh` is measured forward and backward, so it contributes two; every
/// other op contributes one. An op with no arm here panics, exactly as it does
/// in `check`: the two must agree about what the fixture can contain, and the
/// failure for a new op is a red test rather than a count that quietly drops.
///
/// This exists because the Metal challenger asserted `records.len() >= 25`
/// while the real count was 26. Adding the `seq_mean over_len` case moved the
/// truth and left the floor behind, so a record could have gone missing and
/// still cleared it. A floor that has to be bumped by hand is a floor that
/// stops being tight at the first change nobody remembers to make.
pub fn expected_records(cases: &[GoldenCase]) -> usize {
    cases
        .iter()
        .map(|case| match case.op.as_str() {
            "gelu_tanh" => 2,
            "seq_mean" | "l2_normalize" | "rms_qkv_norm" | "swa" => 1,
            other => panic!("unknown op {other} in case {}", case.name),
        })
        .sum()
}

impl Report {
    /// Executes or returns print.
    pub fn print(&self, backend_name: &str) {
        eprintln!(
            "{backend_name}: Gemma golden tests: {} ops evaluated across {} cases",
            self.records.len(),
            self.cases_run
        );
        for r in &self.records {
            eprintln!(
                "  {:<14} {:<18} max_abs: {:.2e}  cosine: {:.10}",
                r.op, r.case, r.max_abs, r.cosine
            );
        }
    }
}

fn host_f32(be: &impl Backend, t: &Tensor) -> Vec<f32> {
    let host = be.download(t).expect("download to host");
    host.to_f32_vec().expect("to f32 vec")
}

/// Runs every case in `fixtures/gemma_ops/golden.txt` on `be`.
pub fn check<B: Backend>(be: &B) -> Result<Report, OjasError> {
    let cases = parse();
    assert_eq!(
        cases.len(),
        MIN_CASES,
        "golden.txt carries {} cases but MIN_CASES pins {}. If you added a \
         case, raise MIN_CASES to match; if one vanished, restore it. The \
         count is asserted exactly rather than as a floor so that it cannot \
         drift above the pin and leave the gate loose.",
        cases.len(),
        MIN_CASES
    );
    let expected_records = expected_records(&cases);

    let budget = be.budget();
    let mut records = Vec::new();

    for case in &cases {
        match case.op.as_str() {
            "gelu_tanh" => {
                let x_host = case.host_f32("x", budget)?;
                let gy_host = case.host_f32("gy", budget)?;

                let x = be.upload(&x_host)?;
                let gy = be.upload(&gy_host)?;

                // Forward
                let y = be.gelu_tanh_forward(&x)?;
                let y_got = host_f32(be, &y);
                let y_want = case.f32_values("y");

                let max_abs_y = max_abs_diff(&y_got, y_want);
                let cos_y = cosine_similarity(&y_got, y_want);

                assert!(
                    max_abs_y <= 2.0e-7 * (l2_norm(y_want) + 1.0) + 1.0e-6,
                    "gelu_tanh_fwd {} max_abs: {:e}",
                    case.name,
                    max_abs_y
                );
                assert!(
                    cos_y >= 1.0 - 1.0e-9,
                    "gelu_tanh_fwd {} cosine: {:e}",
                    case.name,
                    cos_y
                );

                records.push(OpRecord {
                    op: "gelu_tanh_fwd".into(),
                    case: case.name.clone(),
                    max_abs: max_abs_y,
                    cosine: cos_y,
                });

                // Backward
                let dx = be.gelu_tanh_backward(&x, &gy)?;
                let dx_got = host_f32(be, &dx);
                let dx_want = case.f32_values("dx");

                let max_abs_dx = max_abs_diff(&dx_got, dx_want);
                let cos_dx = cosine_similarity(&dx_got, dx_want);

                assert!(
                    max_abs_dx <= 3.0e-6 * (l2_norm(dx_want) + 1.0) + 1.0e-5,
                    "gelu_tanh_bwd {} max_abs: {:e}",
                    case.name,
                    max_abs_dx
                );

                records.push(OpRecord {
                    op: "gelu_tanh_bwd".into(),
                    case: case.name.clone(),
                    max_abs: max_abs_dx,
                    cosine: cos_dx,
                });
            }
            "seq_mean" => {
                let x_host = case.host_f32("x", budget)?;
                let key_lens_host = case.host_u32("key_lens", budget)?;

                let x = be.upload(&x_host)?;
                let key_lens = be.upload(&key_lens_host)?;

                let y = be.seq_mean_forward(&x, &key_lens)?;
                let y_got = host_f32(be, &y);
                let y_want = case.f32_values("y");

                let max_abs = max_abs_diff(&y_got, y_want);
                let cos = cosine_similarity(&y_got, y_want);

                assert!(
                    max_abs <= 2.0e-6,
                    "seq_mean {} max_abs: {:e}",
                    case.name,
                    max_abs
                );

                records.push(OpRecord {
                    op: "seq_mean".into(),
                    case: case.name.clone(),
                    max_abs,
                    cosine: cos,
                });
            }
            "l2_normalize" => {
                let x_host = case.host_f32("x", budget)?;
                let eps = f32::from_bits(u32::from_str_radix(&case.params[0], 16).unwrap());

                let x = be.upload(&x_host)?;
                let y = be.l2_normalize_forward(&x, eps)?;
                let y_got = host_f32(be, &y);
                let y_want = case.f32_values("y");

                let max_abs = max_abs_diff(&y_got, y_want);
                let cos = cosine_similarity(&y_got, y_want);

                assert!(
                    max_abs <= 1.0e-6,
                    "l2_normalize {} max_abs: {:e}",
                    case.name,
                    max_abs
                );

                // Unit norm invariant check on each row
                let rows = case.shape("x")[0];
                let dim = case.shape("x")[1];
                for r in 0..rows {
                    let row_got = &y_got[r * dim..(r + 1) * dim];
                    let row_in = &case.f32_values("x")[r * dim..(r + 1) * dim];
                    let in_norm = l2_norm(row_in);
                    let norm = l2_norm(row_got);
                    if in_norm > 1.0e-6 {
                        assert!(
                            (norm - 1.0).abs() <= 1.0e-6,
                            "l2_normalize row {r} not unit norm: got {norm}"
                        );
                        let row_cos = cosine_similarity(row_got, row_in);
                        assert!(
                            row_cos >= 1.0 - 1.0e-11,
                            "l2_normalize row {r} cosine degraded: got {row_cos}"
                        );
                    }
                }

                records.push(OpRecord {
                    op: "l2_normalize".into(),
                    case: case.name.clone(),
                    max_abs,
                    cosine: cos,
                });
            }
            "rms_qkv_norm" => {
                let q_host = case.host_f32("q", budget)?;
                let k_host = case.host_f32("k", budget)?;
                let v_host = case.host_f32("v", budget)?;
                let w_q_host = case.host_f32("w_q", budget)?;
                let w_k_host = case.host_f32("w_k", budget)?;
                let eps = f32::from_bits(u32::from_str_radix(&case.params[0], 16).unwrap());

                let q = be.upload(&q_host)?;
                let k = be.upload(&k_host)?;
                let v = be.upload(&v_host)?;
                let w_q = be.upload(&w_q_host)?;
                let w_k = be.upload(&w_k_host)?;

                let (qn, kn, vn) =
                    be.rms_qkv_norm_forward(&q, &k, &v, Some(&w_q), Some(&w_k), eps)?;

                let qn_got = host_f32(be, &qn);
                let kn_got = host_f32(be, &kn);
                let vn_got = host_f32(be, &vn);

                let qn_want = case.f32_values("q_norm");
                let kn_want = case.f32_values("k_norm");
                let vn_want = case.f32_values("v_norm");

                let max_abs_q = max_abs_diff(&qn_got, qn_want);
                let max_abs_k = max_abs_diff(&kn_got, kn_want);
                let max_abs_v = max_abs_diff(&vn_got, vn_want);

                assert!(
                    max_abs_q <= 1.0e-5,
                    "rms_qkv_norm q {} max_abs: {:e}",
                    case.name,
                    max_abs_q
                );
                assert!(
                    max_abs_k <= 1.0e-5,
                    "rms_qkv_norm k {} max_abs: {:e}",
                    case.name,
                    max_abs_k
                );
                assert!(
                    max_abs_v <= 1.0e-5,
                    "rms_qkv_norm v {} max_abs: {:e}",
                    case.name,
                    max_abs_v
                );

                records.push(OpRecord {
                    op: "rms_qkv_norm".into(),
                    case: case.name.clone(),
                    max_abs: max_abs_q.max(max_abs_k).max(max_abs_v),
                    cosine: cosine_similarity(&qn_got, qn_want),
                });
            }
            "swa" => {
                let q_host = case.host_f32("q", budget)?;
                let k_host = case.host_f32("k", budget)?;
                let v_host = case.host_f32("v", budget)?;
                let key_lens_host = case.host_u32("key_lens", budget)?;

                let radius = case.params[0].parse::<usize>().unwrap();
                let scale = f32::from_bits(u32::from_str_radix(&case.params[1], 16).unwrap());

                let q = be.upload(&q_host)?;
                let k = be.upload(&k_host)?;
                let v = be.upload(&v_host)?;
                let key_lens = be.upload(&key_lens_host)?;

                let opts = AttentionOpts {
                    causal: false,
                    radius: Some(radius),
                    scale: Some(scale),
                    key_lens: Some(&key_lens),
                    ..Default::default()
                };

                let y = be.attention_forward(&q, &k, &v, opts)?;
                let y_got = host_f32(be, &y);
                let y_want = case.f32_values("y");

                let max_abs = max_abs_diff(&y_got, y_want);
                let cos = cosine_similarity(&y_got, y_want);

                assert!(
                    max_abs <= 1.0e-4,
                    "swa {} max_abs: {:e}",
                    case.name,
                    max_abs
                );
                assert!(cos >= 1.0 - 1.0e-8, "swa {} cosine: {:e}", case.name, cos);

                records.push(OpRecord {
                    op: "swa".into(),
                    case: case.name.clone(),
                    max_abs,
                    cosine: cos,
                });
            }
            other => panic!("unknown op {other} in case {}", case.name),
        }
    }

    assert_eq!(
        records.len(),
        expected_records,
        "{} cases should have produced {expected_records} measured ops but \
         produced {}. An arm stopped recording one of its measurements, so \
         something the fixture covers is no longer being compared.",
        cases.len(),
        records.len()
    );

    Ok(Report {
        cases_run: cases.len(),
        expected_records,
        records,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case(op: &str, name: &str) -> GoldenCase {
        GoldenCase {
            op: op.into(),
            name: name.into(),
            params: Vec::new(),
            f32_tensors: HashMap::new(),
            f64_tensors: HashMap::new(),
            u32_tensors: HashMap::new(),
        }
    }

    /// The fixture's own count, re-derived here rather than copied from
    /// `expected_records`, so the two have to agree independently.
    #[test]
    fn expected_records_matches_an_independent_count_of_the_fixture() {
        let cases = parse();
        let gelu = cases.iter().filter(|c| c.op == "gelu_tanh").count();
        let rest = cases.len() - gelu;

        assert_eq!(expected_records(&cases), gelu * 2 + rest);

        // The absolute numbers, pinned. 22 cases produce 26 measured ops: four
        // gelu_tanh cases forward and backward, plus one each for the other 18.
        // Before the `seq_mean over_len` case the truth was 25, which is the
        // number the Metal challenger's floor was written against; the floor
        // stayed at 25 when the fixture moved to 26.
        assert_eq!(cases.len(), 22);
        assert_eq!(expected_records(&cases), 26);
    }

    #[test]
    fn gelu_tanh_counts_twice_and_the_other_ops_once() {
        assert_eq!(expected_records(&[case("gelu_tanh", "standard")]), 2);
        assert_eq!(expected_records(&[case("seq_mean", "ragged")]), 1);
        assert_eq!(expected_records(&[case("l2_normalize", "embed_768")]), 1);
        assert_eq!(expected_records(&[case("rms_qkv_norm", "mha")]), 1);
        assert_eq!(expected_records(&[case("swa", "basic")]), 1);
        assert_eq!(
            expected_records(&[case("gelu_tanh", "a"), case("swa", "b")]),
            3
        );
        assert_eq!(expected_records(&[]), 0);
    }

    /// An op with no arm must stop the count, not be skipped from it. `check`
    /// panics on the same input, and a silent zero here would let a new op be
    /// added to the fixture and never compared against anything.
    #[test]
    #[should_panic(expected = "unknown op mystery_op in case speculative")]
    fn an_op_with_no_arm_refuses_to_be_counted() {
        expected_records(&[case("mystery_op", "speculative")]);
    }

    /// `MIN_CASES` is asserted exactly by `check`, so it has to equal what the
    /// fixture holds. This is the half of that assertion which needs no
    /// backend, and so runs everywhere.
    #[test]
    fn min_cases_equals_what_the_fixture_holds() {
        assert_eq!(parse().len(), MIN_CASES);
    }
}
