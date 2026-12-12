use std::sync::Arc;

use ojas_autograd::{central_diff, gradients_match, CustomOp, Tape};
use ojas_core::{
    BackendId, BridgeContext, Budget, DType, OjasError, OpKind, OpRegistry, OpSpec,
    StridedDescriptor, Tensor, VendorBridge,
};
use ojas_cpu::CpuBackend;

/// Custom user op: elementwise `y = x^3`, with VJP `dx = 3 * x^2 * dy`.
struct CubeOp {
    budget: Budget,
}

impl CustomOp for CubeOp {
    fn name(&self) -> &'static str {
        "custom::cube"
    }

    fn forward(&self, inputs: &[Tensor]) -> Result<(Tensor, Vec<Tensor>), OjasError> {
        let x = &inputs[0];
        let xs = x.f32_slice()?;
        let ys: Vec<f32> = xs.iter().map(|&v| v * v * v).collect();
        let y = Tensor::from_f32(&ys, x.shape(), &self.budget)?;
        Ok((y, vec![x.clone()]))
    }

    fn backward(
        &self,
        saved: &[Tensor],
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        let x = saved[0].f32_slice()?;
        let dy = grad_output.f32_slice()?;
        let dx: Vec<f32> = x
            .iter()
            .zip(dy.iter())
            .map(|(&xv, &g)| 3.0 * xv * xv * g)
            .collect();
        let gx = Tensor::from_f32(&dx, saved[0].shape(), &self.budget)?;
        Ok(vec![Some(gx)])
    }
}

/// Minimal test vendor bridge implementing strided `BroadcastMul` on CPU.
struct TestMulBridge;

impl VendorBridge for TestMulBridge {
    fn name(&self) -> &'static str {
        "test-vendor-bridge"
    }

    fn backend_id(&self) -> BackendId {
        BackendId::Cpu
    }

    fn supports(&self, op: OpKind, dtypes: &[DType]) -> bool {
        op == OpKind::BroadcastMul && dtypes.iter().all(|&d| d == DType::F32)
    }

    fn workspace_estimate(
        &self,
        _spec: &OpSpec,
        descriptors: &[StridedDescriptor],
    ) -> Result<usize, OjasError> {
        Ok(descriptors.iter().map(|d| d.num_elements * 4).sum())
    }

    fn execute(
        &self,
        _spec: &OpSpec,
        inputs: &[Tensor],
        _descriptors: &[StridedDescriptor],
        ctx: &mut BridgeContext,
    ) -> Result<Vec<Tensor>, OjasError> {
        let a = inputs[0].f32_slice()?;
        let b = inputs[1].f32_slice()?;
        let out: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect();
        Ok(vec![Tensor::from_f32(
            &out,
            inputs[0].shape(),
            ctx.budget(),
        )?])
    }
}

#[test]
fn mixed_graph_native_bridged_and_custom_op_with_tensor_seeded_vjp() {
    let budget = Budget::new(1 << 20);
    let registry = Arc::new(OpRegistry::new());
    registry.register(Arc::new(TestMulBridge)).unwrap();

    let x_vals = [0.5f32, -1.0, 1.5, 2.0];
    let w_vals = [1.0f32, 0.5, -0.5, 2.0];
    let s_vals = [0.75f32, -1.25, 0.5, 1.5];
    let seed_vals = [0.2f32, -0.4, 0.6, 0.8];

    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape
        .leaf(Tensor::from_f32(&x_vals, &[2, 2], &budget).unwrap())
        .unwrap();
    let w = tape
        .leaf(Tensor::from_f32(&w_vals, &[2, 2], &budget).unwrap())
        .unwrap();
    let s = tape
        .leaf(Tensor::from_f32(&s_vals, &[2, 2], &budget).unwrap())
        .unwrap();

    // 1. Native ojas op: h1 = linear(x, w)
    let h1 = tape.linear(x, w).unwrap();

    // 2. Bridged vendor op: h2 = bridged_mul(h1, s)
    let h2 = tape
        .bridged_op(
            Arc::clone(&registry),
            budget.clone(),
            OpSpec::BroadcastMul,
            &[h1, s],
            |_reg, _id, b, saved, grad_out| {
                let h1_s = saved[0].f32_slice()?;
                let s_s = saved[1].f32_slice()?;
                let dy = grad_out.f32_slice()?;
                let gh1: Vec<f32> = s_s.iter().zip(dy.iter()).map(|(&sv, &g)| sv * g).collect();
                let gs: Vec<f32> = h1_s.iter().zip(dy.iter()).map(|(&hv, &g)| hv * g).collect();
                Ok(vec![
                    Some(Tensor::from_f32(&gh1, saved[0].shape(), b)?),
                    Some(Tensor::from_f32(&gs, saved[1].shape(), b)?),
                ])
            },
        )
        .unwrap();

    // 3. User CustomOp: y = cube(h2)
    let y = tape
        .apply_custom(
            Arc::new(CubeOp {
                budget: budget.clone(),
            }),
            &[h2],
        )
        .unwrap();

    // 4. Tensor-seeded VJP via backward_with_grad
    let seed = Tensor::from_f32(&seed_vals, &[2, 2], &budget).unwrap();
    tape.backward_with_grad(y, seed).unwrap();

    let gx = tape
        .grad(x)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let gw = tape
        .grad(w)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let gs = tape
        .grad(s)
        .unwrap()
        .present()
        .unwrap()
        .to_f32_vec()
        .unwrap();

    // Reference scalar objective: <seed, cube((x @ w^T) * s)>
    let eval = |p: &[f64]| -> Result<f64, OjasError> {
        let xv = &p[0..4];
        let wv = &p[4..8];
        let sv = &p[8..12];
        let mut total = 0.0f64;
        for r in 0..2 {
            for c in 0..2 {
                let lin = xv[r * 2] * wv[c * 2] + xv[r * 2 + 1] * wv[c * 2 + 1];
                let prod = lin * sv[r * 2 + c];
                let cubed = prod * prod * prod;
                total += cubed * f64::from(seed_vals[r * 2 + c]);
            }
        }
        Ok(total)
    };
    let mut point = Vec::new();
    point.extend(x_vals.iter().map(|&v| f64::from(v)));
    point.extend(w_vals.iter().map(|&v| f64::from(v)));
    point.extend(s_vals.iter().map(|&v| f64::from(v)));
    let num = central_diff(&point, 1e-5, eval).unwrap();

    let mut analytic = Vec::new();
    analytic.extend_from_slice(&gx);
    analytic.extend_from_slice(&gw);
    analytic.extend_from_slice(&gs);
    gradients_match(&analytic, &num, 1e-3, 1e-3).unwrap();
}
