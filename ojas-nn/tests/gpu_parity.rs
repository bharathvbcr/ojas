#![forbid(unsafe_code)]

use std::sync::Arc;

use ojas_autograd::{Grad, Tape};
use ojas_core::{AdamWConfig, Backend, BackendCore, Budget, Tensor};
use ojas_cpu::CpuBackend;
use ojas_nn::{
    AdamW, Dropout, Eval, Gelu, GroupNorm, LayerNorm, Linear, LrSchedule, Module, ParamStore,
    RmsNorm, Sequential, Silu, Trainer, TrainerConfig,
};
use ojas_wgpu::WgpuBackend;

fn try_wgpu(bytes: u64) -> Option<(Budget, Arc<WgpuBackend>)> {
    let budget = Budget::new(bytes);
    match WgpuBackend::open(budget.clone()) {
        Ok(b) => Some((budget, Arc::new(b))),
        Err(_) if std::env::var("OJAS_ALLOW_NO_GPU").ok().as_deref() == Some("1") => None,
        Err(e) => panic!("WgpuBackend::open failed: {e}"),
    }
}

fn grad_tensor(g: Grad<&Tensor>) -> &Tensor {
    match g {
        Grad::Present(t) => t,
        other => panic!("expected Grad::Present, got {other:?}"),
    }
}

fn assert_close(label: &str, gpu: &[f32], cpu: &[f32], atol: f32, rtol: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{label}: length mismatch");
    for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}]: non-finite gpu value {g}");
        let diff = (g - c).abs();
        let tol = atol + rtol * c.abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: gpu={g} vs cpu={c} (diff={diff} > tol={tol})"
        );
    }
}

#[test]
fn dropout_and_group_norm_gpu_parity() {
    let Some((budget, gpu)) = try_wgpu(64 * 1024 * 1024) else {
        return;
    };
    let cpu = CpuBackend::with_threads(budget.clone(), 2).unwrap();

    // Dropout forward + backward parity (bit-identical mask/output for seeded dropout)
    let x_host = Tensor::randn_seeded(&[4, 17], 42, 0, &budget).unwrap();
    let t_host = Tensor::randn_seeded(&[4, 17], 43, 0, &budget).unwrap();
    let x_gpu = gpu.upload(&x_host).unwrap();
    let t_gpu = gpu.upload(&t_host).unwrap();
    let drop_cpu = Dropout::new(0.35, 12345, 7).unwrap();
    let drop_gpu = Dropout::new(0.35, 12345, 7).unwrap();

    let mut cpu_tape = Tape::new(cpu.clone());
    let cx = cpu_tape.leaf(x_host.clone()).unwrap();
    let ct = cpu_tape.frozen_leaf(t_host).unwrap();
    let cy = drop_cpu.forward(&mut cpu_tape, cx).unwrap();
    let closs = cpu_tape.mse_loss(cy, ct).unwrap();
    let cy_vals = cpu_tape.value(cy).unwrap().to_f32_vec().unwrap();
    cpu_tape.backward(closs).unwrap();
    let cdx = grad_tensor(cpu_tape.grad(cx).unwrap())
        .to_f32_vec()
        .unwrap();

    let mut gpu_tape = Tape::new(Arc::clone(&gpu));
    let gx = gpu_tape.leaf(x_gpu.clone()).unwrap();
    let gt = gpu_tape.frozen_leaf(t_gpu).unwrap();
    let gy = drop_gpu.forward(&mut gpu_tape, gx).unwrap();
    let gloss = gpu_tape.mse_loss(gy, gt).unwrap();
    let gy_vals = gpu
        .download(gpu_tape.value(gy).unwrap())
        .unwrap()
        .to_f32_vec()
        .unwrap();
    gpu_tape.backward(gloss).unwrap();
    let gdx = gpu
        .download(grad_tensor(gpu_tape.grad(gx).unwrap()))
        .unwrap()
        .to_f32_vec()
        .unwrap();

    // Mask parity: exact same dropped (0.0) positions, close non-zero scaled values.
    for (i, (&g, &c)) in gy_vals.iter().zip(cy_vals.iter()).enumerate() {
        assert_eq!(
            g == 0.0,
            c == 0.0,
            "dropout_forward[{i}] mask mismatch: gpu={g} cpu={c}"
        );
    }
    assert_close("dropout_forward", &gy_vals, &cy_vals, 1e-5, 1e-5);
    assert_close("dropout_backward", &gdx, &cdx, 1e-5, 1e-5);

    // Eval mode is identity.
    let mut gpu_eval = Eval::new(Arc::clone(&gpu));
    let eval_out = gpu
        .download(&drop_gpu.forward(&mut gpu_eval, x_gpu).unwrap())
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(eval_out, x_host.to_f32_vec().unwrap());

    // GroupNorm forward + backward parity (dx, dweight, dbias)
    let mut cpu_store = ParamStore::new();
    let mut gpu_store = ParamStore::new();
    let gn_cpu = GroupNorm::new("gn", 2, 4, 1e-5, &budget, &mut cpu_store).unwrap();
    let gn_gpu = GroupNorm::new("gn", 2, 4, 1e-5, &budget, &mut gpu_store).unwrap();
    gpu_store.to_device(&*gpu).unwrap();
    let img = Tensor::randn_seeded(&[2, 4, 3, 3], 77, 0, &budget).unwrap();
    let target = Tensor::randn_seeded(&[2, 4, 3, 3], 78, 0, &budget).unwrap();

    let mut cpu_tape = Tape::new(cpu);
    let cx = cpu_tape.leaf(img.clone()).unwrap();
    let ct = cpu_tape.frozen_leaf(target.clone()).unwrap();
    let cy = gn_cpu.forward(&mut cpu_tape, cx).unwrap();
    let closs = cpu_tape.mse_loss(cy, ct).unwrap();
    let cy_vals = cpu_tape.value(cy).unwrap().to_f32_vec().unwrap();
    cpu_tape.backward(closs).unwrap();

    let mut gpu_tape = Tape::new(Arc::clone(&gpu));
    let gx = gpu_tape.leaf(gpu.upload(&img).unwrap()).unwrap();
    let gt = gpu_tape.frozen_leaf(gpu.upload(&target).unwrap()).unwrap();
    let gy = gn_gpu.forward(&mut gpu_tape, gx).unwrap();
    let gloss = gpu_tape.mse_loss(gy, gt).unwrap();
    let gy_vals = gpu
        .download(gpu_tape.value(gy).unwrap())
        .unwrap()
        .to_f32_vec()
        .unwrap();
    gpu_tape.backward(gloss).unwrap();

    assert_close("group_norm_forward", &gy_vals, &cy_vals, 1e-4, 1e-4);
    assert_close(
        "group_norm_dx",
        &gpu.download(grad_tensor(gpu_tape.grad(gx).unwrap()))
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        &grad_tensor(cpu_tape.grad(cx).unwrap())
            .to_f32_vec()
            .unwrap(),
        1e-4,
        1e-4,
    );
}

#[test]
fn regression_losses_gpu_parity() {
    let Some((budget, gpu)) = try_wgpu(64 * 1024 * 1024) else {
        return;
    };
    let cpu = CpuBackend::with_threads(budget.clone(), 2).unwrap();

    let pred = Tensor::randn_seeded(&[8, 12], 101, 0, &budget).unwrap();
    let target = Tensor::randn_seeded(&[8, 12], 102, 0, &budget).unwrap();

    // MSE loss
    {
        let mut ct = Tape::new(cpu.clone());
        let cp = ct.leaf(pred.clone()).unwrap();
        let cy = ct.frozen_leaf(target.clone()).unwrap();
        let cl = ct.mse_loss(cp, cy).unwrap();
        let cl_v = ct.value(cl).unwrap().to_f32_vec().unwrap();
        ct.backward(cl).unwrap();
        let cg = grad_tensor(ct.grad(cp).unwrap()).to_f32_vec().unwrap();

        let mut gt = Tape::new(Arc::clone(&gpu));
        let gp = gt.leaf(gpu.upload(&pred).unwrap()).unwrap();
        let gy = gt.frozen_leaf(gpu.upload(&target).unwrap()).unwrap();
        let gl = gt.mse_loss(gp, gy).unwrap();
        let gl_v = gpu
            .download(gt.value(gl).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        gt.backward(gl).unwrap();
        let gg = gpu
            .download(grad_tensor(gt.grad(gp).unwrap()))
            .unwrap()
            .to_f32_vec()
            .unwrap();

        assert_close("mse_loss", &gl_v, &cl_v, 1e-5, 1e-5);
        assert_close("mse_loss_grad", &gg, &cg, 1e-5, 1e-5);
    }

    // L1 loss
    {
        let mut ct = Tape::new(cpu.clone());
        let cp = ct.leaf(pred.clone()).unwrap();
        let cy = ct.frozen_leaf(target.clone()).unwrap();
        let cl = ct.l1_loss(cp, cy).unwrap();
        let cl_v = ct.value(cl).unwrap().to_f32_vec().unwrap();
        ct.backward(cl).unwrap();
        let cg = grad_tensor(ct.grad(cp).unwrap()).to_f32_vec().unwrap();

        let mut gt = Tape::new(Arc::clone(&gpu));
        let gp = gt.leaf(gpu.upload(&pred).unwrap()).unwrap();
        let gy = gt.frozen_leaf(gpu.upload(&target).unwrap()).unwrap();
        let gl = gt.l1_loss(gp, gy).unwrap();
        let gl_v = gpu
            .download(gt.value(gl).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        gt.backward(gl).unwrap();
        let gg = gpu
            .download(grad_tensor(gt.grad(gp).unwrap()))
            .unwrap()
            .to_f32_vec()
            .unwrap();

        assert_close("l1_loss", &gl_v, &cl_v, 1e-5, 1e-5);
        assert_close("l1_loss_grad", &gg, &cg, 1e-5, 1e-5);
    }

    // Huber loss
    {
        let mut ct = Tape::new(cpu);
        let cp = ct.leaf(pred.clone()).unwrap();
        let cy = ct.frozen_leaf(target.clone()).unwrap();
        let cl = ct.huber_loss(cp, cy, 0.75).unwrap();
        let cl_v = ct.value(cl).unwrap().to_f32_vec().unwrap();
        ct.backward(cl).unwrap();
        let cg = grad_tensor(ct.grad(cp).unwrap()).to_f32_vec().unwrap();

        let mut gt = Tape::new(Arc::clone(&gpu));
        let gp = gt.leaf(gpu.upload(&pred).unwrap()).unwrap();
        let gy = gt.frozen_leaf(gpu.upload(&target).unwrap()).unwrap();
        let gl = gt.huber_loss(gp, gy, 0.75).unwrap();
        let gl_v = gpu
            .download(gt.value(gl).unwrap())
            .unwrap()
            .to_f32_vec()
            .unwrap();
        gt.backward(gl).unwrap();
        let gg = gpu
            .download(grad_tensor(gt.grad(gp).unwrap()))
            .unwrap()
            .to_f32_vec()
            .unwrap();

        assert_close("huber_loss", &gl_v, &cl_v, 1e-5, 1e-5);
        assert_close("huber_loss_grad", &gg, &cg, 1e-5, 1e-5);
    }
}

#[test]
fn regression_mlp_training_loop_gpu_parity() {
    let Some((budget, gpu)) = try_wgpu(64 * 1024 * 1024) else {
        return;
    };
    let cpu = CpuBackend::with_threads(budget.clone(), 2).unwrap();

    const BATCH: usize = 32;
    const IN_DIM: usize = 6;
    const OUT_DIM: usize = 2;
    const STEPS: u64 = 25;

    let x_host = Tensor::randn_seeded(&[BATCH, IN_DIM], 123, 0, &budget).unwrap();
    let x_vals = x_host.to_f32_vec().unwrap();
    let mut y_vals = Vec::with_capacity(BATCH * OUT_DIM);
    for row in x_vals.as_chunks::<IN_DIM>().0 {
        y_vals.push(0.5 * row[0] - 0.3 * row[1] + 0.2 * row[2] * row[2]);
        y_vals.push(-0.4 * row[3] + 0.6 * row[4] - 0.1 * row[5]);
    }
    let y_host = Tensor::from_f32(&y_vals, &[BATCH, OUT_DIM], &budget).unwrap();

    fn run_training<B: Backend + Clone>(
        backend: B,
        budget: &Budget,
        x: &Tensor,
        y: &Tensor,
    ) -> (f32, f32) {
        let mut store = ParamStore::new();
        let model = Sequential::<B>::new()
            .push(Linear::new("fc1", IN_DIM, 32, true, 10, budget, &mut store).unwrap())
            .push(LayerNorm::new("ln1", 32, 1e-5, budget, &mut store).unwrap())
            .push(Gelu)
            .push(Linear::new("fc2", 32, 16, true, 11, budget, &mut store).unwrap())
            .push(RmsNorm::new("rms2", 16, 1e-5, budget, &mut store).unwrap())
            .push(Silu)
            .push(Linear::new("out", 16, OUT_DIM, true, 12, budget, &mut store).unwrap());
        store.to_device(&backend).unwrap();

        let opt = AdamW::new(
            &backend,
            store.trainable(),
            AdamWConfig::nanolab(5e-2, 1e-4),
            budget,
        )
        .unwrap();
        let cfg = TrainerConfig {
            grad_accum_steps: 1,
            max_grad_norm: Some(5.0),
            lr_schedule: LrSchedule::LinearWarmupCosine {
                base_lr: 5e-2,
                min_lr: 5e-3,
                warmup_steps: 5,
                total_steps: STEPS,
            },
        };
        let mut trainer = Trainer::new(backend, opt, cfg).unwrap();

        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..STEPS {
            let report = trainer
                .step(&[(x, y)], |tape, (bx, by)| {
                    let x_var = tape.frozen_leaf((*bx).clone())?;
                    let y_var = tape.frozen_leaf((*by).clone())?;
                    let pred = model.forward_tape(tape, x_var)?;
                    tape.mse_loss(pred, y_var)
                })
                .unwrap();
            if step == 0 {
                first_loss = report.loss;
            }
            last_loss = report.loss;
        }
        (first_loss, last_loss)
    }

    let (cpu_first, cpu_last) = run_training(cpu, &budget, &x_host, &y_host);
    let x_gpu = gpu.upload(&x_host).unwrap();
    let y_gpu = gpu.upload(&y_host).unwrap();
    let (gpu_first, gpu_last) = run_training(gpu, &budget, &x_gpu, &y_gpu);

    assert!(
        gpu_last < gpu_first * 0.35,
        "GPU regression MLP MSE should drop significantly: start={gpu_first:.4}, end={gpu_last:.4}"
    );
    assert!(
        (gpu_first - cpu_first).abs() < 1e-3,
        "step 0 loss mismatch: gpu={gpu_first} cpu={cpu_first}"
    );
    assert!(
        (gpu_last - cpu_last).abs() < 2e-2,
        "final loss mismatch: gpu={gpu_last} cpu={cpu_last}"
    );
}
