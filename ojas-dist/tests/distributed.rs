//! Integration tests for `ojas-dist`:
//! - Multi-rank `TcpCollective` primitives (`all_reduce`, `reduce_scatter`,
//!   `all_gather`, `broadcast`, `barrier`) and non-finite refusal.
//! - Multi-rank `DistributedDataParallel` gradient bucketing parity vs
//!   single-rank accumulated batch training.
//! - Multi-rank `Zero1Optimizer` optimizer state sharding parity + memory
//!   reduction verification vs single-rank accumulated batch training.

use std::sync::Arc;
use std::thread;

use ojas_core::{AdamWConfig, BackendModule, Budget, DType, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_dist::{
    CollectiveBackend, DdpConfig, DistributedDataParallel, ReduceOp, TcpCollective, Zero1Optimizer,
    Zero1Rule,
};

fn tensor(vals: &[f32], budget: &Budget) -> Tensor {
    Tensor::from_f32(vals, &[vals.len()], budget).unwrap()
}

#[test]
fn tcp_collective_all_primitives_and_non_finite_refusal() {
    let world_size = 4;
    let group: Vec<Arc<TcpCollective>> = TcpCollective::spawn_local_group(world_size)
        .unwrap()
        .into_iter()
        .map(Arc::new)
        .collect();

    let handles: Vec<_> = group
        .into_iter()
        .map(|comm| {
            thread::spawn(move || {
                let budget = Budget::new(1 << 20);
                let r = comm.rank() as f32;

                // 1. barrier
                comm.barrier().unwrap();

                // 2. all_reduce (Sum, Mean, Max, Min)
                let mut t_sum = tensor(&[r + 1.0, (r + 1.0) * 2.0, -r], &budget);
                comm.all_reduce(&mut t_sum, ReduceOp::Sum).unwrap();
                // sum of (1,2,3,4) = 10, (2,4,6,8) = 20, (0,-1,-2,-3) = -6
                assert_eq!(t_sum.to_f32_vec().unwrap(), vec![10.0, 20.0, -6.0]);

                let mut t_mean = tensor(&[r + 1.0, (r + 1.0) * 2.0, -r], &budget);
                comm.all_reduce(&mut t_mean, ReduceOp::Mean).unwrap();
                assert_eq!(t_mean.to_f32_vec().unwrap(), vec![2.5, 5.0, -1.5]);

                let mut t_max = tensor(&[r + 1.0, 10.0 - r], &budget);
                comm.all_reduce(&mut t_max, ReduceOp::Max).unwrap();
                assert_eq!(t_max.to_f32_vec().unwrap(), vec![4.0, 10.0]);

                let mut t_min = tensor(&[r + 1.0, 10.0 - r], &budget);
                comm.all_reduce(&mut t_min, ReduceOp::Min).unwrap();
                assert_eq!(t_min.to_f32_vec().unwrap(), vec![1.0, 7.0]);

                // 3. reduce_scatter (world_size=4, chunk=2 => input len 8)
                let base: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) * (r + 1.0)).collect();
                let rs_in = tensor(&base, &budget);
                let mut rs_out = Tensor::zeros(&[2], DType::F32, &budget).unwrap();
                comm.reduce_scatter(&rs_in, &mut rs_out, ReduceOp::Sum)
                    .unwrap();
                // Sum of (r+1) for r in 0..4 is 10.
                let start = comm.rank() * 2;
                let expected_rs = vec![(start as f32 + 1.0) * 10.0, (start as f32 + 2.0) * 10.0];
                assert_eq!(rs_out.to_f32_vec().unwrap(), expected_rs);

                // 4. all_gather
                let ag_in = tensor(&[r * 10.0 + 1.0, r * 10.0 + 2.0], &budget);
                let mut ag_out = Tensor::zeros(&[8], DType::F32, &budget).unwrap();
                comm.all_gather(&ag_in, &mut ag_out).unwrap();
                assert_eq!(
                    ag_out.to_f32_vec().unwrap(),
                    vec![1.0, 2.0, 11.0, 12.0, 21.0, 22.0, 31.0, 32.0]
                );

                // 5. broadcast from non-zero root (rank 2)
                let mut bc = if comm.rank() == 2 {
                    tensor(&[42.0, -7.5, 3.25], &budget)
                } else {
                    tensor(&[0.0, 0.0, 0.0], &budget)
                };
                comm.broadcast(&mut bc, 2).unwrap();
                assert_eq!(bc.to_f32_vec().unwrap(), vec![42.0, -7.5, 3.25]);

                // 6. Non-finite refusal: rank 2 injects NaN; ALL ranks refuse and keep original values.
                let orig = if comm.rank() == 2 {
                    vec![1.0, f32::NAN, 3.0]
                } else {
                    vec![1.0 + r, 2.0 + r, 3.0 + r]
                };
                let mut nf = tensor(&orig, &budget);
                let err = comm.all_reduce(&mut nf, ReduceOp::Sum).unwrap_err();
                assert!(matches!(err, OjasError::NonFinite { op: "all_reduce" }));
                let after = nf.to_f32_vec().unwrap();
                if comm.rank() != 2 {
                    assert_eq!(after, orig);
                } else {
                    assert!(after[1].is_nan());
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn ddp_multi_rank_matches_single_rank_accumulated_batch() {
    let world_size = 4;
    let shapes = [3usize, 5, 4, 2]; // 14 params total across 4 tensors
    let init_params: Vec<Vec<f32>> = vec![
        vec![0.5, -0.25, 0.75],
        vec![0.1, -0.2, 0.3, -0.4, 0.5],
        vec![-0.6, 0.2, -0.1, 0.8],
        vec![0.3, -0.7],
    ];
    // Deterministic per-step, per-rank synthetic micro-batch gradients.
    let make_grad = |step: usize, rank: usize, param_idx: usize, len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let s = (step + 1) as f32;
                let r = (rank + 1) as f32;
                let p = (param_idx + 1) as f32;
                ((i as f32 + 0.5) * 0.1 * r - 0.05 * p) / s
            })
            .collect()
    };

    let cfg = AdamWConfig::nanolab(1e-2, 0.05);
    let steps = 3;

    // Reference: single-rank accumulated (averaged) batch over the same 4 micro-batches.
    let ref_budget = Budget::new(1 << 20);
    let ref_cpu = CpuBackend::new(ref_budget.clone());
    let mut ref_params: Vec<Tensor> = init_params.iter().map(|v| tensor(v, &ref_budget)).collect();
    let mut ref_m1: Vec<Tensor> = shapes
        .iter()
        .map(|&n| Tensor::zeros(&[n], DType::F32, &ref_budget).unwrap())
        .collect();
    let mut ref_m2: Vec<Tensor> = shapes
        .iter()
        .map(|&n| Tensor::zeros(&[n], DType::F32, &ref_budget).unwrap())
        .collect();

    for step in 0..steps {
        for (p_idx, &len) in shapes.iter().enumerate() {
            let mut avg = vec![0.0f64; len];
            for rank in 0..world_size {
                let g = make_grad(step, rank, p_idx, len);
                for i in 0..len {
                    avg[i] += f64::from(g[i]);
                }
            }
            let avg_f32: Vec<f32> = avg
                .into_iter()
                .map(|v| (v / world_size as f64) as f32)
                .collect();
            let g_tensor = tensor(&avg_f32, &ref_budget);
            ref_cpu
                .adamw_step(
                    &mut ref_params[p_idx],
                    &g_tensor,
                    &mut ref_m1[p_idx],
                    &mut ref_m2[p_idx],
                    step as u64,
                    cfg,
                )
                .unwrap();
        }
    }
    let expected: Vec<Vec<f32>> = ref_params.iter().map(|t| t.to_f32_vec().unwrap()).collect();

    // Distributed DDP with bucket_cap_bytes = 24 bytes (6 f32s) to force multiple buckets.
    let group: Vec<Arc<TcpCollective>> = TcpCollective::spawn_local_group(world_size)
        .unwrap()
        .into_iter()
        .map(Arc::new)
        .collect();

    let handles: Vec<_> = group
        .into_iter()
        .map(|comm| {
            let init_params = init_params.clone();
            let expected = expected.clone();
            thread::spawn(move || {
                let budget = Budget::new(1 << 20);
                let cpu = CpuBackend::new(budget.clone());
                let ddp = DistributedDataParallel::new(
                    comm.clone(),
                    DdpConfig {
                        bucket_cap_bytes: 24,
                        reduce_op: ReduceOp::Mean,
                    },
                )
                .unwrap();

                // Verify bucket planning splits into >1 buckets.
                let buckets = DistributedDataParallel::<TcpCollective>::plan_buckets(&shapes, 24);
                assert!(buckets.len() >= 3);

                // Start rank 0 with true weights and other ranks with zeros, then broadcast.
                let mut params: Vec<Tensor> = init_params
                    .iter()
                    .map(|v| {
                        if comm.rank() == 0 {
                            tensor(v, &budget)
                        } else {
                            Tensor::zeros(&[v.len()], DType::F32, &budget).unwrap()
                        }
                    })
                    .collect();
                ddp.broadcast_parameters(&mut params, 0).unwrap();

                let mut m1: Vec<Tensor> = shapes
                    .iter()
                    .map(|&n| Tensor::zeros(&[n], DType::F32, &budget).unwrap())
                    .collect();
                let mut m2: Vec<Tensor> = shapes
                    .iter()
                    .map(|&n| Tensor::zeros(&[n], DType::F32, &budget).unwrap())
                    .collect();

                for step in 0..steps {
                    let mut grads: Vec<Tensor> = shapes
                        .iter()
                        .enumerate()
                        .map(|(p_idx, &len)| {
                            tensor(&make_grad(step, comm.rank(), p_idx, len), &budget)
                        })
                        .collect();
                    ddp.sync_gradients(&mut grads, &budget).unwrap();
                    for p_idx in 0..shapes.len() {
                        cpu.adamw_step(
                            &mut params[p_idx],
                            &grads[p_idx],
                            &mut m1[p_idx],
                            &mut m2[p_idx],
                            step as u64,
                            cfg,
                        )
                        .unwrap();
                    }
                }

                for (p_idx, p) in params.iter().enumerate() {
                    assert_eq!(
                        p.to_f32_vec().unwrap(),
                        expected[p_idx],
                        "rank {} param {p_idx} diverged from single-rank reference",
                        comm.rank()
                    );
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn zero1_multi_rank_matches_single_rank_and_shards_optimizer_state() {
    let world_size = 4;
    let shapes = [5usize, 7, 4]; // 16 params total -> exact 4 elements per rank shard
    let init_params: Vec<Vec<f32>> = vec![
        vec![0.4, -0.3, 0.2, -0.1, 0.6],
        vec![-0.5, 0.1, -0.2, 0.3, -0.4, 0.7, -0.8],
        vec![0.9, -0.6, 0.25, -0.15],
    ];
    let make_grad = |step: usize, rank: usize, param_idx: usize, len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let s = (step + 1) as f32;
                let r = (rank + 1) as f32;
                ((i as f32 + 1.0) * 0.05 * r - 0.02 * (param_idx as f32)) / s
            })
            .collect()
    };

    let cfg = AdamWConfig::nanolab(1e-2, 0.02);
    let steps = 4;

    // Single-rank reference.
    let ref_budget = Budget::new(1 << 20);
    let ref_cpu = CpuBackend::new(ref_budget.clone());
    let mut ref_params: Vec<Tensor> = init_params.iter().map(|v| tensor(v, &ref_budget)).collect();
    let mut ref_m1: Vec<Tensor> = shapes
        .iter()
        .map(|&n| Tensor::zeros(&[n], DType::F32, &ref_budget).unwrap())
        .collect();
    let mut ref_m2: Vec<Tensor> = shapes
        .iter()
        .map(|&n| Tensor::zeros(&[n], DType::F32, &ref_budget).unwrap())
        .collect();

    for step in 0..steps {
        for (p_idx, &len) in shapes.iter().enumerate() {
            let mut avg = vec![0.0f64; len];
            for rank in 0..world_size {
                let g = make_grad(step, rank, p_idx, len);
                for i in 0..len {
                    avg[i] += f64::from(g[i]);
                }
            }
            let avg_f32: Vec<f32> = avg
                .into_iter()
                .map(|v| (v / world_size as f64) as f32)
                .collect();
            let g_tensor = tensor(&avg_f32, &ref_budget);
            ref_cpu
                .adamw_step(
                    &mut ref_params[p_idx],
                    &g_tensor,
                    &mut ref_m1[p_idx],
                    &mut ref_m2[p_idx],
                    step as u64,
                    cfg,
                )
                .unwrap();
        }
    }
    let expected: Vec<Vec<f32>> = ref_params.iter().map(|t| t.to_f32_vec().unwrap()).collect();

    // Distributed ZeRO-1 across 4 ranks.
    let group: Vec<Arc<TcpCollective>> = TcpCollective::spawn_local_group(world_size)
        .unwrap()
        .into_iter()
        .map(Arc::new)
        .collect();

    let handles: Vec<_> = group
        .into_iter()
        .map(|comm| {
            let init_params = init_params.clone();
            let expected = expected.clone();
            thread::spawn(move || {
                let budget = Budget::new(1 << 20);
                let cpu = CpuBackend::new(budget.clone());
                let mut params: Vec<Tensor> =
                    init_params.iter().map(|v| tensor(v, &budget)).collect();
                let mut opt =
                    Zero1Optimizer::new(comm.clone(), &params, Zero1Rule::AdamW(cfg), &budget)
                        .unwrap();

                // Verify optimizer state is sharded to exactly 1/world_size!
                let full_state_bytes = opt.total_numel() * 4 * 2; // m1 + m2 in f32
                assert_eq!(opt.shard_len(), opt.total_numel() / world_size);
                assert_eq!(opt.local_state_bytes(), full_state_bytes / world_size);

                for step in 0..steps {
                    let grads: Vec<Tensor> = shapes
                        .iter()
                        .enumerate()
                        .map(|(p_idx, &len)| {
                            tensor(&make_grad(step, comm.rank(), p_idx, len), &budget)
                        })
                        .collect();
                    opt.step(&cpu, &mut params, &grads, None, &budget).unwrap();
                }

                assert_eq!(opt.step_count(), steps as u64);
                for (p_idx, p) in params.iter().enumerate() {
                    assert_eq!(
                        p.to_f32_vec().unwrap(),
                        expected[p_idx],
                        "ZeRO-1 rank {} param {p_idx} diverged from single-rank reference",
                        comm.rank()
                    );
                }

                // Non-finite refusal leaves params and step_count untouched on all ranks.
                let snapshot: Vec<Vec<f32>> =
                    params.iter().map(|p| p.to_f32_vec().unwrap()).collect();
                let mut bad_grads: Vec<Tensor> = shapes
                    .iter()
                    .map(|&len| Tensor::zeros(&[len], DType::F32, &budget).unwrap())
                    .collect();
                if comm.rank() == 1 {
                    bad_grads[0] = tensor(&[0.0, f32::INFINITY, 0.0, 0.0, 0.0], &budget);
                }
                let err = opt
                    .step(&cpu, &mut params, &bad_grads, None, &budget)
                    .unwrap_err();
                assert!(matches!(err, OjasError::NonFinite { .. }));
                assert_eq!(opt.step_count(), steps as u64);
                for (p_idx, p) in params.iter().enumerate() {
                    assert_eq!(p.to_f32_vec().unwrap(), snapshot[p_idx]);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}

#[cfg(feature = "nccl")]
#[test]
fn nccl_missing_library_reports_unsupported_cleanly() {
    if !ojas_dist::NcclCollective::is_available() {
        let err = ojas_dist::NcclCollective::version().unwrap_err();
        assert!(matches!(err, OjasError::Unsupported { .. }));
    }
}

#[cfg(feature = "rccl")]
#[test]
fn rccl_missing_library_reports_unsupported_cleanly() {
    if !ojas_dist::RcclCollective::is_available() {
        let err = ojas_dist::RcclCollective::version().unwrap_err();
        assert!(matches!(err, OjasError::Unsupported { .. }));
    }
}
