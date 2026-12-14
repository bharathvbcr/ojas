#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "../examples/emeans_bench.rs"]
mod emeans_bench;

use ojas_cluster::{lloyd_fit, ClusterDevice, CpuMath, EmeansConfig, EmeansEngine, LloydConfig};
use ojas_core::{Budget, Tensor};

use emeans_bench::{
    build_workload, compute_spread, engine_lloyd_fit, exact_euclidean_mse_f64, format_summary_row,
    is_noisy_spread, lookup_or_eval_mse, spread_status, CachedMse, RowSummary, ShapeSpec,
    SPREAD_NOISE_THRESHOLD_PCT, STATUS_NOISY, STATUS_OK,
};

const TEST_SHAPE: ShapeSpec = ShapeSpec {
    id: "test_small",
    title: "Test small (n=256, d=16, k=8)",
    n: 256,
    d: 16,
    k: 8,
    seed: 0x2026_1213_0016_0008,
};

#[test]
fn test_spread_gate_flags_above_10_percent_as_noisy() {
    assert_eq!(SPREAD_NOISE_THRESHOLD_PCT, 10.0);

    // At or below 10.0% -> ok
    let (s_zero, pct_zero) = compute_spread(100.0, 100.0);
    assert_eq!(s_zero, 0.0);
    assert_eq!(pct_zero, 0.0);
    assert!(!is_noisy_spread(pct_zero));
    assert_eq!(spread_status(pct_zero), STATUS_OK);

    let (_, pct_ok) = compute_spread(100.0, 109.9);
    assert!(!is_noisy_spread(pct_ok));
    assert_eq!(spread_status(pct_ok), STATUS_OK);

    // Exact 10.0% boundary -> ok (must be strictly > 10.0% to flag noisy)
    assert!(!is_noisy_spread(10.0));
    assert_eq!(spread_status(10.0), STATUS_OK);

    // Above 10.0% -> noisy - not quoted (including 2026-11-10-emeans spread range 24.2%-154.3%)
    assert!(is_noisy_spread(10.01));
    assert_eq!(spread_status(10.01), STATUS_NOISY);

    let (s_24, pct_24) = compute_spread(4005.60, 4976.89);
    assert!((s_24 - 971.29).abs() < 1e-6);
    assert!(pct_24 > 24.0);
    assert!(is_noisy_spread(pct_24));
    assert_eq!(spread_status(pct_24), STATUS_NOISY);

    let (_, pct_154) = compute_spread(48.62, 123.64);
    assert!(pct_154 > 154.0);
    assert!(is_noisy_spread(pct_154));
    assert_eq!(spread_status(pct_154), STATUS_NOISY);

    // Non-finite spread is fail-closed noisy
    assert!(is_noisy_spread(f64::NAN));
    assert!(is_noisy_spread(f64::INFINITY));
    assert_eq!(spread_status(f64::INFINITY), STATUS_NOISY);

    // Verify printed summary row includes status and separates CPU vs GPU speedups
    let noisy_row = RowSummary {
        id: "emeans_t2.0_metal_f32",
        label: "e-means T=2.0 (Metal::F32)",
        iters: 2,
        c_min: 48.62,
        c_med: 63.99,
        c_max: 123.64,
        spread_ms: 75.02,
        spread_pct: pct_154,
        noisy: is_noisy_spread(pct_154),
        status: spread_status(pct_154),
        c_mse: 0.169_943,
        mse_delta_pct: -25.48,
        mse_ratio: 0.7452,
        cpu_speedup_min: 82.39,
        cpu_speedup_med: 67.62,
        gpu_speedup_min: Some(6.50),
        gpu_speedup_med: Some(5.80),
        paired_med: 75.01,
        paired_min: 37.46,
        paired_max: 82.39,
        non_empty: 1024,
        revived: 527,
        unique_hashes: 1,
    };
    let line_noisy = format_summary_row(&noisy_row, 1024);
    assert!(line_noisy.contains(STATUS_NOISY), "row: {line_noisy}");
    assert!(line_noisy.contains("82.39x"), "row: {line_noisy}");
    assert!(line_noisy.contains("6.50x"), "row: {line_noisy}");

    let clean_cpu_row = RowSummary {
        id: "emeans_t2.0_cpu_fast",
        label: "e-means T=2.0 (CpuMath::Fast)",
        iters: 2,
        c_min: 100.0,
        c_med: 102.0,
        c_max: 105.0,
        spread_ms: 5.0,
        spread_pct: 5.0,
        noisy: false,
        status: STATUS_OK,
        c_mse: 0.170_040,
        mse_delta_pct: -25.44,
        mse_ratio: 0.7456,
        cpu_speedup_min: 10.0,
        cpu_speedup_med: 9.8,
        gpu_speedup_min: None,
        gpu_speedup_med: None,
        paired_med: 9.9,
        paired_min: 9.5,
        paired_max: 10.2,
        non_empty: 1024,
        revived: 532,
        unique_hashes: 1,
    };
    let line_clean = format_summary_row(&clean_cpu_row, 1024);
    assert!(line_clean.contains("| ok "), "row: {line_clean}");
    assert!(!line_clean.contains(STATUS_NOISY), "row: {line_clean}");
    assert!(line_clean.contains("n/a"), "row: {line_clean}");
}

#[test]
fn test_shared_forgy_init_and_f64_mse_bit_identical_across_contenders() {
    let budget = Budget::new(64 * 1024 * 1024);

    // Building the same workload twice must produce bit-identical data, Forgy init, and init MSE.
    let w1 = build_workload(&TEST_SHAPE, 1, &budget).expect("build_workload w1");
    let w2 = build_workload(&TEST_SHAPE, 4, &budget).expect("build_workload w2");

    let x1_bits: Vec<u32> = w1.x_rows.iter().map(|v| v.to_bits()).collect();
    let x2_bits: Vec<u32> = w2.x_rows.iter().map(|v| v.to_bits()).collect();
    assert_eq!(x1_bits, x2_bits, "workload x_rows must be bit-identical");

    let init1_bits: Vec<u32> = w1
        .init_centroids
        .f32_slice()
        .expect("init1 f32")
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let init2_bits: Vec<u32> = w2
        .init_centroids
        .f32_slice()
        .expect("init2 f32")
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(
        init1_bits, init2_bits,
        "shared Forgy init_centroids must be bit-identical"
    );

    // Exact f64 MSE evaluator must be bit-identical across 1, 2, and 4 workers.
    let init_slice = w1.init_centroids.f32_slice().expect("init slice");
    let mse_w1 = exact_euclidean_mse_f64(
        &w1.x_rows,
        init_slice,
        TEST_SHAPE.n,
        TEST_SHAPE.d,
        TEST_SHAPE.k,
        1,
    );
    let mse_w2 = exact_euclidean_mse_f64(
        &w1.x_rows,
        init_slice,
        TEST_SHAPE.n,
        TEST_SHAPE.d,
        TEST_SHAPE.k,
        2,
    );
    let mse_w4 = exact_euclidean_mse_f64(
        &w1.x_rows,
        init_slice,
        TEST_SHAPE.n,
        TEST_SHAPE.d,
        TEST_SHAPE.k,
        4,
    );
    assert_eq!(mse_w1.to_bits(), mse_w2.to_bits());
    assert_eq!(mse_w1.to_bits(), mse_w4.to_bits());
    assert_eq!(w1.init_mse_f64.to_bits(), mse_w1.to_bits());

    // Run CPU lloyd_fit (tol=0), engine_lloyd_fit (tol=0), and e-means from the exact same
    // Forgy init_centroids and verify repeat-run bit-identity via lookup_or_eval_mse.
    let engine = EmeansEngine::new(
        ClusterDevice::Cpu {
            threads: Some(2),
            math: CpuMath::DeterministicFma,
        },
        &budget,
    )
    .expect("cpu engine");

    let mut l_cfg = LloydConfig::new(TEST_SHAPE.k);
    l_cfg.max_iters = 5;
    l_cfg.tol = 0.0;
    l_cfg.seed = TEST_SHAPE.seed;
    l_cfg.threads = Some(2);
    l_cfg.math = CpuMath::DeterministicFma;

    let mut lloyd_cache: Vec<CachedMse> = Vec::new();
    let fit_l1 = lloyd_fit(&w1.x, Some(&w1.init_centroids), &l_cfg, &budget).expect("lloyd 1");
    let fit_l2 = lloyd_fit(&w1.x, Some(&w1.init_centroids), &l_cfg, &budget).expect("lloyd 2");
    let mse_l1 = lookup_or_eval_mse(
        &TEST_SHAPE,
        "lloyd_cpu",
        "warmup",
        &w1.x_rows,
        fit_l1.centroids.f32_slice().expect("l1"),
        &fit_l1.labels,
        &fit_l1.cluster_counts,
        0,
        2,
        &mut lloyd_cache,
    );
    let mse_l2 = lookup_or_eval_mse(
        &TEST_SHAPE,
        "lloyd_cpu",
        "round=1",
        &w1.x_rows,
        fit_l2.centroids.f32_slice().expect("l2"),
        &fit_l2.labels,
        &fit_l2.cluster_counts,
        0,
        2,
        &mut lloyd_cache,
    );
    assert_eq!(lloyd_cache.len(), 1);
    assert_eq!(mse_l1.to_bits(), mse_l2.to_bits());

    let mut eng_lloyd_cache: Vec<CachedMse> = Vec::new();
    let fit_el1 = engine_lloyd_fit(
        &engine,
        &w1.x,
        &w1.init_centroids,
        TEST_SHAPE.k,
        5,
        0.0,
        TEST_SHAPE.seed,
    )
    .expect("engine_lloyd 1");
    let fit_el2 = engine_lloyd_fit(
        &engine,
        &w1.x,
        &w1.init_centroids,
        TEST_SHAPE.k,
        5,
        0.0,
        TEST_SHAPE.seed,
    )
    .expect("engine_lloyd 2");
    assert_eq!(fit_el1.iters_run, 5);
    assert_eq!(fit_el2.iters_run, 5);
    let mse_el1 = lookup_or_eval_mse(
        &TEST_SHAPE,
        "lloyd_engine",
        "warmup",
        &w1.x_rows,
        fit_el1.centroids.f32_slice().expect("el1"),
        &fit_el1.labels,
        &fit_el1.cluster_counts,
        0,
        2,
        &mut eng_lloyd_cache,
    );
    let mse_el2 = lookup_or_eval_mse(
        &TEST_SHAPE,
        "lloyd_engine",
        "round=1",
        &w1.x_rows,
        fit_el2.centroids.f32_slice().expect("el2"),
        &fit_el2.labels,
        &fit_el2.cluster_counts,
        0,
        2,
        &mut eng_lloyd_cache,
    );
    assert_eq!(eng_lloyd_cache.len(), 1);
    assert_eq!(mse_el1.to_bits(), mse_el2.to_bits());

    // engine_lloyd_fit (full-pass alpha=1, no revival) should match lloyd_fit MSE very closely.
    let rel_diff = (mse_el1 - mse_l1).abs() / mse_l1.max(1e-12);
    assert!(
        rel_diff < 1e-5,
        "engine_lloyd_fit MSE ({mse_el1}) diverged from lloyd_fit MSE ({mse_l1}): rel_diff={rel_diff}"
    );

    // e-means also consumes the exact same init_centroids and is repeat-run bit-identical.
    let mut e_cfg = EmeansConfig::new(TEST_SHAPE.k);
    e_cfg.nepochs = 2.0;
    e_cfg.seed = TEST_SHAPE.seed;
    e_cfg.capture_assignments = true;
    let fit_e1 = engine
        .fit_with_init(&w1.x, &w1.init_centroids, &e_cfg)
        .expect("emeans 1");
    let fit_e2 = engine
        .fit_with_init(&w1.x, &w1.init_centroids, &e_cfg)
        .expect("emeans 2");
    let mut e_cache: Vec<CachedMse> = Vec::new();
    let rev1: usize = fit_e1.epoch_stats.iter().map(|s| s.revived_clusters).sum();
    let rev2: usize = fit_e2.epoch_stats.iter().map(|s| s.revived_clusters).sum();
    let mse_e1 = lookup_or_eval_mse(
        &TEST_SHAPE,
        "emeans",
        "warmup",
        &w1.x_rows,
        fit_e1.centroids.f32_slice().expect("e1"),
        &fit_e1.labels,
        &fit_e1.cluster_counts,
        rev1,
        2,
        &mut e_cache,
    );
    let mse_e2 = lookup_or_eval_mse(
        &TEST_SHAPE,
        "emeans",
        "round=1",
        &w1.x_rows,
        fit_e2.centroids.f32_slice().expect("e2"),
        &fit_e2.labels,
        &fit_e2.cluster_counts,
        rev2,
        2,
        &mut e_cache,
    );
    assert_eq!(e_cache.len(), 1);
    assert_eq!(mse_e1.to_bits(), mse_e2.to_bits());
    assert!(mse_e1 < w1.init_mse_f64);
}

#[test]
fn test_matched_tol_lloyd_stops_early_on_well_separated_clusters() {
    let budget = Budget::new(32 * 1024 * 1024);
    let k = 4_usize;
    let d = 8_usize;
    let per_cluster = 32_usize;
    let n = k * per_cluster;

    // 4 well-separated clusters at +/- 10.0 along orthogonal axes.
    let mut x_rows = vec![0.0_f32; n * d];
    for c in 0..k {
        for p in 0..per_cluster {
            let row = c * per_cluster + p;
            x_rows[row * d + c] = 10.0 + (p as f32) * 1e-3;
        }
    }
    let mut init_c = vec![0.0_f32; k * d];
    for c in 0..k {
        init_c[c * d + c] = 9.5;
    }

    let x = Tensor::from_f32(&x_rows, &[n, d], &budget).expect("x");
    let init = Tensor::from_f32(&init_c, &[k, d], &budget).expect("init");

    let mut cfg_fixed = LloydConfig::new(k);
    cfg_fixed.max_iters = 25;
    cfg_fixed.tol = 0.0;
    cfg_fixed.threads = Some(1);
    cfg_fixed.math = CpuMath::DeterministicFma;
    let fit_fixed = lloyd_fit(&x, Some(&init), &cfg_fixed, &budget).expect("fixed lloyd");
    assert_eq!(fit_fixed.iter_objectives.len(), 25);

    let mut cfg_tol = cfg_fixed.clone();
    cfg_tol.tol = 1.0e-4;
    let fit_tol = lloyd_fit(&x, Some(&init), &cfg_tol, &budget).expect("tol lloyd");
    assert!(
        fit_tol.iter_objectives.len() < 25,
        "expected tol=1e-4 lloyd_fit to converge early, ran {} iters",
        fit_tol.iter_objectives.len()
    );

    let engine = EmeansEngine::new(
        ClusterDevice::Cpu {
            threads: Some(1),
            math: CpuMath::DeterministicFma,
        },
        &budget,
    )
    .expect("engine");
    let eng_fixed = engine_lloyd_fit(&engine, &x, &init, k, 25, 0.0, 42).expect("eng fixed");
    assert_eq!(eng_fixed.iters_run, 25);

    let eng_tol = engine_lloyd_fit(&engine, &x, &init, k, 25, 1.0e-4, 42).expect("eng tol");
    assert!(
        eng_tol.iters_run < 25,
        "expected tol=1e-4 engine_lloyd_fit to converge early, ran {} iters",
        eng_tol.iters_run
    );
}
