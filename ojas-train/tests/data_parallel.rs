//! Integration tests for single-node multi-device data-parallel training (`ojas_train::dp`).

use std::sync::atomic::{AtomicUsize, Ordering};

use ojas_core::{BackendCore, BackendModule, Budget, Numerics, SgdConfig, Tensor};
use ojas_cpu::CpuBackend;
use ojas_device::{Device, DeviceInfo};
use ojas_train::dp::{DataParallelCoordinator, DpConfig, DpError, GradientReducer, HostAllReduce};

fn synthetic_cpu_devices(n: usize) -> Vec<DeviceInfo> {
    (0..n)
        .map(|i| DeviceInfo {
            name: format!("cpu-worker-{i}"),
            vendor: std::env::consts::ARCH.to_string(),
            backend: Device::Cpu,
        })
        .collect()
}

fn cpu_backends(n: usize, budget: &Budget) -> Vec<CpuBackend> {
    (0..n)
        .map(|_| {
            CpuBackend::with_threads(budget.clone(), 1)
                .unwrap()
                .with_numerics(Numerics::Exact)
        })
        .collect()
}

/// Computes linear regression loss `0.5 * mean((x @ w^T - y)^2)` and exact gradient `dw`
/// using `Backend` ops on `backend`.
fn linear_mse_grad(
    backend: &CpuBackend,
    w: &Tensor,
    x: &Tensor,
    y: &Tensor,
) -> Result<(Vec<Tensor>, f32), String> {
    let pred = backend
        .linear_forward(x, w)
        .map_err(|e| format!("linear_forward: {e}"))?;
    let loss_t = backend
        .mse_loss_forward(&pred, y)
        .map_err(|e| format!("mse_loss_forward: {e}"))?;
    let dpred = backend
        .mse_loss_backward(&pred, y)
        .map_err(|e| format!("mse_loss_backward: {e}"))?;
    let dw = backend
        .linear_backward_weight(x, w, &dpred)
        .map_err(|e| format!("linear_backward_weight: {e}"))?;
    let loss = backend
        .download(&loss_t)
        .map_err(|e| format!("download loss: {e}"))?
        .to_f32_vec()
        .map_err(|e| format!("loss vec: {e}"))?[0];
    Ok((vec![dw], loss))
}

#[test]
fn dp_config_from_probe_succeeds() {
    let cfg = DpConfig::from_probe().unwrap();
    assert_eq!(cfg.world_size(), 1);
    assert_eq!(cfg.devices()[0].backend, Device::Cpu);
    assert!(matches!(
        DpConfig::from_devices(vec![]),
        Err(DpError::NoDevices)
    ));
}

#[test]
fn four_worker_dp_matches_single_device_gradient_accumulation() {
    let budget = Budget::new(64 << 20);
    let world = 4;

    // Model parameter: W of shape [3, 4]
    let init_w = Tensor::from_f32(
        &[
            0.2, -0.3, 0.5, 0.1, //
            -0.4, 0.6, -0.2, 0.3, //
            0.1, 0.2, -0.5, 0.4,
        ],
        &[3, 4],
        &budget,
    )
    .unwrap();

    // 4 distinct micro-batches (batch=2, in_features=4 -> out_features=3)
    let microbatches: Vec<(Tensor, Tensor)> = (0..world)
        .map(|r| {
            let base = (r as f32 + 1.0) * 0.25;
            let x_vals: Vec<f32> = (0..8).map(|i| base + (i as f32) * 0.1 - 0.3).collect();
            let y_vals: Vec<f32> = (0..6).map(|i| base * 0.5 - (i as f32) * 0.15).collect();
            (
                Tensor::from_f32(&x_vals, &[2, 4], &budget).unwrap(),
                Tensor::from_f32(&y_vals, &[2, 3], &budget).unwrap(),
            )
        })
        .collect();

    // --- Single-device reference: accumulate gradients across the 4 micro-batches in f64 ---
    let ref_backend = CpuBackend::with_threads(budget.clone(), 1)
        .unwrap()
        .with_numerics(Numerics::Exact);
    let init_vals = init_w.to_f32_vec().unwrap();
    let mut ref_w = Tensor::from_f32(&init_vals, &[3, 4], &budget).unwrap();
    let sgd_cfg = SgdConfig::new(0.05);

    // --- 4-worker DP coordinator ---
    let dp_cfg = DpConfig::from_devices(synthetic_cpu_devices(world)).unwrap();
    let backends = cpu_backends(world, &budget);
    let reducer = HostAllReduce::new(budget.clone());
    let mut coord =
        DataParallelCoordinator::new(dp_cfg, backends, std::slice::from_ref(&init_w), reducer)
            .unwrap();
    assert_eq!(coord.world_size(), world);

    let mut dp_master_w = Tensor::from_f32(&init_vals, &[3, 4], &budget).unwrap();

    // Run 3 synchronized optimizer steps and verify exact parity after every step.
    for step in 0..3 {
        // Reference gradient accumulation
        let mut acc = vec![0.0f64; 12];
        for (x, y) in &microbatches {
            let (grads, _) = linear_mse_grad(&ref_backend, &ref_w, x, y).unwrap();
            let g_vals = grads[0].to_f32_vec().unwrap();
            for (a, &v) in acc.iter_mut().zip(g_vals.iter()) {
                *a += f64::from(v);
            }
        }
        let ref_avg: Vec<f32> = acc.into_iter().map(|s| (s / world as f64) as f32).collect();
        let ref_grad = Tensor::from_f32(&ref_avg, &[3, 4], &budget).unwrap();
        ref_backend
            .sgd_step(&mut ref_w, &ref_grad, None, step + 1, sgd_cfg)
            .unwrap();

        // DP step + update + broadcast
        let out = coord
            .step_and_update(
                &microbatches,
                |_rank, backend, params, (x, y)| linear_mse_grad(backend, &params[0], x, y),
                |avg_grads| {
                    ref_backend
                        .sgd_step(&mut dp_master_w, &avg_grads[0], None, step + 1, sgd_cfg)
                        .map_err(|source| DpError::Backend { replica: 0, source })?;
                    let updated = Tensor::from_f32(
                        &dp_master_w.to_f32_vec().unwrap(),
                        dp_master_w.shape(),
                        &budget,
                    )
                    .map_err(|source| DpError::Backend { replica: 0, source })?;
                    Ok(vec![updated])
                },
            )
            .unwrap();

        assert_eq!(out.replica_metrics.len(), world);
        assert!(
            out.replica_metrics
                .iter()
                .all(|l| l.is_finite() && *l >= 0.0)
        );

        // Averaged gradient must match single-device f64 accumulation bit-for-bit.
        let dp_grad_vals = out.avg_grads[0].to_f32_vec().unwrap();
        assert_eq!(dp_grad_vals, ref_avg, "step {step} gradient mismatch");

        // Every replica must hold the exact updated weights.
        let ref_w_vals = ref_w.to_f32_vec().unwrap();
        for rank in 0..world {
            let replica_w = coord.replica_params(rank)[0].to_f32_vec().unwrap();
            assert_eq!(
                replica_w, ref_w_vals,
                "step {step} replica {rank} weights diverged"
            );
        }
    }
}

#[test]
fn host_all_reduce_refuses_non_finite_gradients() {
    let budget = Budget::new(1 << 20);
    let reducer = HostAllReduce::new(budget.clone());
    let g0 = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
    let g1 = Tensor::from_f32(&[1.0, f32::NAN], &[2], &budget).unwrap();
    let err = reducer.reduce_mean(&[vec![g0], vec![g1]]).unwrap_err();
    assert!(matches!(
        err,
        DpError::NonFiniteGradient {
            replica: 1,
            param: 0
        }
    ));
}

struct CountingReducer {
    inner: HostAllReduce,
    calls: AtomicUsize,
}

impl GradientReducer for CountingReducer {
    fn reduce_mean(&self, per_replica_grads: &[Vec<Tensor>]) -> Result<Vec<Tensor>, DpError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.inner.reduce_mean(per_replica_grads)
    }
}

#[test]
fn custom_gradient_reducer_is_invoked() {
    let budget = Budget::new(8 << 20);
    let dp_cfg = DpConfig::from_devices(synthetic_cpu_devices(2)).unwrap();
    let backends = cpu_backends(2, &budget);
    let init = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], &budget).unwrap();
    let reducer = CountingReducer {
        inner: HostAllReduce::new(budget.clone()),
        calls: AtomicUsize::new(0),
    };
    let coord =
        DataParallelCoordinator::new(dp_cfg, backends, std::slice::from_ref(&init), reducer)
            .unwrap();

    let batches = [1.0f32, 3.0f32];
    let out = coord
        .step_microbatches(&batches, |rank, _backend, _params, &scale| {
            let g = Tensor::from_f32(&[scale, scale * 2.0, scale * 3.0], &[3], &budget)
                .map_err(|e| e.to_string())?;
            Ok((vec![g], rank))
        })
        .unwrap();

    assert_eq!(coord.reducer().calls.load(Ordering::SeqCst), 1);
    assert_eq!(out.replica_metrics, vec![0, 1]);
    assert_eq!(out.avg_grads[0].to_f32_vec().unwrap(), vec![2.0, 4.0, 6.0]);
}
