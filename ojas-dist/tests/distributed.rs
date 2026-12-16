//! Integration tests for ojas-dist: CpuCollective, DDP, and FSDP.

use std::thread;
use std::time::Duration;

use ojas_core::{AdamWConfig, BackendCollective, Budget, OjasError, ReduceOp, Tensor};
use ojas_cpu::CpuBackend;
use ojas_dist::{CpuCollectiveGroup, DistributedDataParallel, FullyShardedDataParallel};
use ojas_io::{decode_checkpoint, encode_checkpoint};
use ojas_nn::{AdamW, AnyModule, Linear, Optimizer, ParamStore};

#[test]
fn cpu_collective_ops_and_timeout() {
    let ws = 4usize;
    let budgets: Vec<Budget> = (0..ws).map(|_| Budget::new(1 << 20)).collect();
    let handles = CpuCollectiveGroup::new(ws, budgets, Duration::from_secs(5)).unwrap();

    thread::scope(|s| {
        for h in handles {
            s.spawn(move || {
                let r = h.rank() as f32;
                let mut t =
                    Tensor::from_f32(&[r + 1.0, (r + 1.0) * 2.0], &[2], h.budget()).unwrap();
                h.all_reduce(&mut t, ReduceOp::Sum).unwrap();
                // 1 + 2 + 3 + 4 = 10, 2 + 4 + 6 + 8 = 20
                assert_eq!(t.to_f32_vec().unwrap(), vec![10.0, 20.0]);

                let mut m = Tensor::from_f32(&[r * 4.0, r * 8.0], &[2], h.budget()).unwrap();
                h.all_reduce(&mut m, ReduceOp::Mean).unwrap();
                // mean(0, 4, 8, 12) = 6, mean(0, 8, 16, 24) = 12
                assert_eq!(m.to_f32_vec().unwrap(), vec![6.0, 12.0]);

                let mut b = Tensor::from_f32(&[r * 10.0, r * 20.0], &[2], h.budget()).unwrap();
                h.broadcast(&mut b, 2).unwrap();
                assert_eq!(b.to_f32_vec().unwrap(), vec![20.0, 40.0]);

                let shard_in = Tensor::from_f32(&[r, r + 10.0], &[2], h.budget()).unwrap();
                let gathered = h.all_gather(&shard_in).unwrap();
                assert_eq!(
                    gathered.to_f32_vec().unwrap(),
                    vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0, 3.0, 13.0]
                );

                let rs_in =
                    Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8], h.budget())
                        .unwrap();
                let scattered = h.reduce_scatter(&rs_in, ReduceOp::Mean).unwrap();
                let start = h.rank() * 2;
                assert_eq!(
                    scattered.to_f32_vec().unwrap(),
                    vec![(start + 1) as f32, (start + 2) as f32]
                );
            });
        }
    });

    // Timeout test: rank 0 enters alone with a 25ms timeout while rank 1 never arrives.
    let budgets2 = vec![Budget::new(1 << 16), Budget::new(1 << 16)];
    let handles2 = CpuCollectiveGroup::new(2, budgets2, Duration::from_millis(25)).unwrap();
    let mut t = Tensor::from_f32(&[1.0, 2.0], &[2], handles2[0].budget()).unwrap();
    let err = handles2[0].all_reduce(&mut t, ReduceOp::Sum).unwrap_err();
    assert!(
        matches!(err, OjasError::Backend { ref detail, .. } if detail.contains("timed out")),
        "expected timeout error, got {err:?}"
    );
}

#[test]
fn ddp_matches_single_rank_training_parity() {
    let budget_ref = Budget::new(1 << 24);
    let cpu_ref = CpuBackend::new(budget_ref.clone());
    let mut store_ref = ParamStore::new();
    let lin_ref = Linear::new("lin", 3, 2, true, 99, &budget_ref, &mut store_ref).unwrap();
    let mut opt_ref = AdamW::new(
        &cpu_ref,
        store_ref.trainable(),
        AdamWConfig::nanolab(0.05, 0.01),
        &budget_ref,
    )
    .unwrap();

    // Two micro-batches of 2 rows each = macro-batch of 4 rows.
    let x_all = [
        1.0f32, -0.5, 0.25, 0.5, 1.0, -0.75, -1.0, 0.25, 0.5, 0.75, -0.25, 1.0,
    ];
    let y_all = [0.5f32, -0.5, 1.0, 0.25, -0.75, 0.5, 0.25, -1.0];

    let x_full = Tensor::from_f32(&x_all, &[4, 3], &budget_ref).unwrap();
    let y_full = Tensor::from_f32(&y_all, &[4, 2], &budget_ref).unwrap();

    let mut tape_ref = ojas_autograd::Tape::new(cpu_ref.clone());
    for _ in 0..3 {
        let vx = tape_ref.frozen_leaf(x_full.clone()).unwrap();
        let vy = tape_ref.frozen_leaf(y_full.clone()).unwrap();
        let pred = lin_ref.forward_tape(&mut tape_ref, vx).unwrap();
        let loss = tape_ref.mse_loss(pred, vy).unwrap();
        tape_ref.backward(loss).unwrap();
        opt_ref.step(&mut tape_ref).unwrap();
    }
    let ref_weights: Vec<Vec<f32>> = store_ref
        .trainable()
        .iter()
        .map(|p| p.with_tensor(|t| t.to_f32_vec()).unwrap())
        .collect();

    // Now run 2-rank DDP, each rank processing half of the macro-batch.
    let ws = 2usize;
    let budgets: Vec<Budget> = (0..ws).map(|_| Budget::new(1 << 24)).collect();
    let handles = CpuCollectiveGroup::new(ws, budgets.clone(), Duration::from_secs(5)).unwrap();

    let ddp_weights: Vec<Vec<Vec<f32>>> = thread::scope(|s| {
        let mut threads = Vec::new();
        for (rank, (h, b)) in handles.into_iter().zip(budgets).enumerate() {
            threads.push(s.spawn(move || {
                let cpu = CpuBackend::new(b.clone());
                let mut store = ParamStore::new();
                // Deliberately give rank 1 a different seed to verify DDP broadcasts rank 0!
                let seed = if rank == 0 { 99 } else { 777 };
                let lin = Linear::new("lin", 3, 2, true, seed, &b, &mut store).unwrap();
                let params = store.trainable();
                let ddp = DistributedDataParallel::new(cpu.clone(), h, params.clone()).unwrap();
                let mut opt =
                    AdamW::new(&cpu, params.clone(), AdamWConfig::nanolab(0.05, 0.01), &b).unwrap();

                let x_rank =
                    Tensor::from_f32(&x_all[rank * 6..(rank + 1) * 6], &[2, 3], &b).unwrap();
                let y_rank =
                    Tensor::from_f32(&y_all[rank * 4..(rank + 1) * 4], &[2, 2], &b).unwrap();
                let mut tape = ojas_autograd::Tape::new(cpu);
                for _ in 0..3 {
                    let vx = tape.frozen_leaf(x_rank.clone()).unwrap();
                    let vy = tape.frozen_leaf(y_rank.clone()).unwrap();
                    let pred = lin.forward_tape(&mut tape, vx).unwrap();
                    let loss = tape.mse_loss(pred, vy).unwrap();
                    tape.backward(loss).unwrap();
                    let mut grads = ojas_nn::extract_grads_and_clear(&mut tape, &params).unwrap();
                    ddp.step(&mut opt, &mut grads).unwrap();
                }
                params
                    .iter()
                    .map(|p| p.with_tensor(|t| t.to_f32_vec()).unwrap())
                    .collect::<Vec<_>>()
            }));
        }
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });

    assert_eq!(
        ddp_weights[0], ddp_weights[1],
        "DDP ranks must stay bit-identical"
    );
    for (p_idx, (r_vec, d_vec)) in ref_weights.iter().zip(&ddp_weights[0]).enumerate() {
        for (i, (a, b)) in r_vec.iter().zip(d_vec).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "DDP vs single-rank mismatch at param {p_idx}[{i}]: {a} vs {b}"
            );
        }
    }
}

#[test]
fn fsdp_shards_memory_linearly_matches_single_rank_and_consolidates_checkpoint() {
    let cfg = AdamWConfig::nanolab(0.05, 0.01);
    let n = 64usize;
    let w0: Vec<f32> = (0..n).map(|i| (i as f32 - 32.0) * 0.02).collect();
    let b0: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.05).collect();

    // Measure resident bytes per rank for world_size = 1 vs 4.
    let measure_resident = |ws: usize| -> (u64, Vec<f32>, Vec<f32>) {
        let budgets: Vec<Budget> = (0..ws).map(|_| Budget::new(1 << 24)).collect();
        let handles = CpuCollectiveGroup::new(ws, budgets.clone(), Duration::from_secs(5)).unwrap();

        type RankResult = (u64, Option<(Vec<f32>, Vec<f32>)>);
        let results: Vec<RankResult> = thread::scope(|s| {
            let mut threads = Vec::new();
            for (rank, (h, b)) in handles.into_iter().zip(budgets).enumerate() {
                let w_init = w0.clone();
                let b_init = b0.clone();
                threads.push(s.spawn(move || {
                    let cpu = CpuBackend::new(b.clone());
                    let init_budget = Budget::new(1 << 20);
                    let w_t = Tensor::from_f32(&w_init, &[8, 8], &init_budget).unwrap();
                    let b_t = Tensor::from_f32(&b_init, &[16], &init_budget).unwrap();
                    let named = vec![("w".to_string(), w_t), ("b".to_string(), b_t)];
                    let mut fsdp =
                        FullyShardedDataParallel::new(cpu, h, &named, cfg, b.clone()).unwrap();
                    drop(named);

                    let resident_before = b.live_bytes().unwrap();

                    // Run 3 steps using identical synthetic gradients per rank so Mean == g.
                    let g_w: Vec<f32> = (0..n)
                        .map(|i| ((i * 3) % 11) as f32 * 0.01 - 0.05)
                        .collect();
                    let g_b: Vec<f32> = (0..16).map(|i| (i as f32) * 0.01 - 0.07).collect();
                    for _ in 0..3 {
                        fsdp.with_gathered_params(|full| {
                            assert_eq!(full[0].shape(), &[8, 8]);
                            assert_eq!(full[1].shape(), &[16]);
                            Ok(())
                        })
                        .unwrap();
                        // Gather buffers must be completely released after with_gathered_params!
                        assert_eq!(b.live_bytes().unwrap(), resident_before);

                        let gw = Tensor::from_f32(&g_w, &[8, 8], &b).unwrap();
                        let gb = Tensor::from_f32(&g_b, &[16], &b).unwrap();
                        fsdp.reduce_scatter_and_step(&[gw, gb]).unwrap();
                    }
                    assert_eq!(b.live_bytes().unwrap(), resident_before);

                    let ckpt = fsdp
                        .consolidate_checkpoint(b"{\"step\":3}".to_vec())
                        .unwrap();
                    let consolidated = if rank == 0 {
                        let ckpt = ckpt.expect("rank 0 must return consolidated checkpoint");
                        let bytes = encode_checkpoint(&ckpt).unwrap();
                        let decoded = decode_checkpoint(&bytes).unwrap();
                        assert_eq!(decoded.config, b"{\"step\":3}");
                        assert_eq!(decoded.step, 3);
                        assert_eq!(decoded.weights.len(), 2);
                        let decode_f32 = |raw: &[u8]| -> Vec<f32> {
                            raw.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes(*c))
                                .collect()
                        };
                        let wf = decode_f32(&decoded.weights[0].bytes);
                        let bf = decode_f32(&decoded.weights[1].bytes);
                        Some((wf, bf))
                    } else {
                        assert!(ckpt.is_none());
                        None
                    };
                    (resident_before, consolidated)
                }));
            }
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let (wf, bf) = results[0].1.clone().unwrap();
        (results[0].0, wf, bf)
    };

    let (res1, w1, b1) = measure_resident(1);
    let (res4, w4, b4) = measure_resident(4);

    // 4-rank FSDP uses exactly 1/4 the resident parameter+optimizer memory of 1-rank!
    assert_eq!(
        res1,
        res4 * 4,
        "FSDP memory must scale linearly as 1/world_size: {res1} vs {res4}"
    );
    assert_eq!(w1, w4, "4-rank FSDP weights must match 1-rank bit-for-bit");
    assert_eq!(b1, b4, "4-rank FSDP bias must match 1-rank bit-for-bit");
}

#[test]
fn fsdp_propagates_budget_capacity_exceeded_on_tight_gather() {
    let cfg = AdamWConfig::nanolab(1e-3, 0.0);
    let ws = 2usize;
    // 64 f32s = 256 bytes full; each shard = 128 bytes; shard+m1+m2 = 384 bytes.
    // Give budget enough for init (peak 384B <= 512B) but not enough for
    // resident 384B + gathered 256B = 640B.
    let w0 = vec![1.0f32; 64];
    let budgets = vec![Budget::new(512), Budget::new(512)];
    let handles = CpuCollectiveGroup::new(ws, budgets.clone(), Duration::from_secs(5)).unwrap();

    let errs: Vec<OjasError> = thread::scope(|s| {
        let mut threads = Vec::new();
        for (h, b) in handles.into_iter().zip(budgets) {
            let w_init = w0.clone();
            threads.push(s.spawn(move || {
                let cpu = CpuBackend::new(b.clone());
                let init_b = Budget::new(1 << 16);
                let w_t = Tensor::from_f32(&w_init, &[8, 8], &init_b).unwrap();
                let fsdp = FullyShardedDataParallel::new(cpu, h, &[("w".to_string(), w_t)], cfg, b)
                    .unwrap();
                // Tight budget: shard+m1+m2 = 384B live; all_gather allocates 256B (640B live),
                // then Tensor::from_f32 for full shape needs another 256B -> CapacityExceeded!
                fsdp.gather_all().unwrap_err()
            }));
        }
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    for err in errs {
        assert!(
            matches!(err, OjasError::CapacityExceeded { .. }),
            "expected CapacityExceeded, got {err:?}"
        );
    }
}
