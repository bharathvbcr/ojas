//! Native 2-byte `DType::Bf16` tests for pointwise, residual, RoPE, and
//! data-movement ops on `CpuBackend`, plus `Autocast` integration with a
//! `native_bf16_compute() == true` wrapper counting `to_f32` calls.

use std::sync::atomic::{AtomicUsize, Ordering};

use ojas_core::{
    AdamWConfig, Autocast, AutocastMode, BackendCapabilities, BackendCore, BackendFloat, BackendId,
    BackendInt, BackendModule, BackendOptim, Budget, DType, MuonNs5Config, OjasError,
    PerHeadGateGrad, Tensor, ValueResidualGrad,
};
use ojas_cpu::CpuBackend;

fn bf16_from_f32(cpu: &CpuBackend, values: &[f32], shape: &[usize]) -> Tensor {
    let f = Tensor::from_f32(values, shape, cpu.budget()).unwrap();
    cpu.to_bf16(&f).unwrap()
}

fn assert_bf16_bits_match_f32_ref(cpu: &CpuBackend, bf16_out: &Tensor, f32_out: &Tensor) {
    assert_eq!(bf16_out.dtype(), DType::Bf16);
    assert_eq!(bf16_out.shape(), f32_out.shape());
    let expected = cpu.to_bf16(f32_out).unwrap();
    assert_eq!(
        bf16_out.bf16_slice().unwrap(),
        expected.bf16_slice().unwrap()
    );
}

#[test]
fn bf16_pointwise_and_residual_match_widened_f32_reference() {
    let cpu = CpuBackend::new(Budget::new(64 << 20));
    let shape = &[3, 7];
    let n = 21usize;
    let x_vals: Vec<f32> = (0..n).map(|i| (i as f32 - 10.0) * 0.25).collect();
    let y_vals: Vec<f32> = (0..n).map(|i| ((i * 3) as f32 - 20.0) * 0.125).collect();
    let g_vals: Vec<f32> = (0..n).map(|i| (i as f32 - 5.0) * 0.2).collect();

    let xb = bf16_from_f32(&cpu, &x_vals, shape);
    let yb = bf16_from_f32(&cpu, &y_vals, shape);
    let gb = bf16_from_f32(&cpu, &g_vals, shape);

    let xf = cpu.to_f32(&xb).unwrap();
    let yf = cpu.to_f32(&yb).unwrap();
    let gf = cpu.to_f32(&gb).unwrap();

    // Unary activations forward & backward.
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.silu_forward(&xb).unwrap(),
        &cpu.silu_forward(&xf).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.silu_backward(&xb, &gb).unwrap(),
        &cpu.silu_backward(&xf, &gf).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.gelu_erf_forward(&xb).unwrap(),
        &cpu.gelu_erf_forward(&xf).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.gelu_erf_backward(&xb, &gb).unwrap(),
        &cpu.gelu_erf_backward(&xf, &gf).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.gelu_tanh_forward(&xb).unwrap(),
        &cpu.gelu_tanh_forward(&xf).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.gelu_tanh_backward(&xb, &gb).unwrap(),
        &cpu.gelu_tanh_backward(&xf, &gf).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.relu_forward(&xb).unwrap(),
        &cpu.relu_forward(&xf).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.relu_backward(&xb, &gb).unwrap(),
        &cpu.relu_backward(&xf, &gf).unwrap(),
    );

    // Binary mul & residual_add forward & backward.
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.mul_forward(&xb, &yb).unwrap(),
        &cpu.mul_forward(&xf, &yf).unwrap(),
    );
    let (gab, gbb) = cpu.mul_backward(&xb, &yb, &gb).unwrap();
    let (gaf, gbf) = cpu.mul_backward(&xf, &yf, &gf).unwrap();
    assert_bf16_bits_match_f32_ref(&cpu, &gab, &gaf);
    assert_bf16_bits_match_f32_ref(&cpu, &gbb, &gbf);

    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.residual_add_forward(&xb, &yb).unwrap(),
        &cpu.residual_add_forward(&xf, &yf).unwrap(),
    );
    let (gxb, gyb) = cpu.residual_add_backward(&xb, &yb, &gb).unwrap();
    let (gxf, gyf) = cpu.residual_add_backward(&xf, &yf, &gf).unwrap();
    assert_bf16_bits_match_f32_ref(&cpu, &gxb, &gxf);
    assert_bf16_bits_match_f32_ref(&cpu, &gyb, &gyf);
}

#[test]
fn bf16_rope_and_data_movement_match_widened_f32_reference() {
    let cpu = CpuBackend::new(Budget::new(64 << 20));
    // [batch=2, seq=3, heads=2, dim=8]
    let x_shape = &[2, 3, 2, 8];
    let n: usize = x_shape.iter().product();
    let x_vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
    let g_vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).cos()).collect();
    let xb = bf16_from_f32(&cpu, &x_vals, x_shape);
    let gb = bf16_from_f32(&cpu, &g_vals, x_shape);
    let xf = cpu.to_f32(&xb).unwrap();
    let gf = cpu.to_f32(&gb).unwrap();

    // Half-split RoPE: cos/sin are F32 [seq=3, dim=8].
    let cos_full = Tensor::from_f32(
        &(0..24).map(|i| (i as f32 * 0.2).cos()).collect::<Vec<_>>(),
        &[3, 8],
        cpu.budget(),
    )
    .unwrap();
    let sin_full = Tensor::from_f32(
        &(0..24).map(|i| (i as f32 * 0.2).sin()).collect::<Vec<_>>(),
        &[3, 8],
        cpu.budget(),
    )
    .unwrap();
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_half_split_forward(&xb, &cos_full, &sin_full)
            .unwrap(),
        &cpu.rope_half_split_forward(&xf, &cos_full, &sin_full)
            .unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_half_split_backward(&gb, &cos_full, &sin_full)
            .unwrap(),
        &cpu.rope_half_split_backward(&gf, &cos_full, &sin_full)
            .unwrap(),
    );

    // Partial RoPE: cos/sin [seq=3, rot_dim=4] (rotates 4 of 8 dims, passes 4 through).
    let cos_part = Tensor::from_f32(
        &(0..12).map(|i| (i as f32 * 0.3).cos()).collect::<Vec<_>>(),
        &[3, 4],
        cpu.budget(),
    )
    .unwrap();
    let sin_part = Tensor::from_f32(
        &(0..12).map(|i| (i as f32 * 0.3).sin()).collect::<Vec<_>>(),
        &[3, 4],
        cpu.budget(),
    )
    .unwrap();
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_partial_forward(&xb, &cos_part, &sin_part).unwrap(),
        &cpu.rope_partial_forward(&xf, &cos_part, &sin_part).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_partial_backward(&gb, &cos_part, &sin_part)
            .unwrap(),
        &cpu.rope_partial_backward(&gf, &cos_part, &sin_part)
            .unwrap(),
    );

    // Interleaved RoPE: [batch=2, seq=3, heads=2, dim=8] with cos/sin [seq=3, half_dim=4].
    let cos_half = Tensor::from_f32(
        &(0..12).map(|i| (i as f32 * 0.25).cos()).collect::<Vec<_>>(),
        &[3, 4],
        cpu.budget(),
    )
    .unwrap();
    let sin_half = Tensor::from_f32(
        &(0..12).map(|i| (i as f32 * 0.25).sin()).collect::<Vec<_>>(),
        &[3, 4],
        cpu.budget(),
    )
    .unwrap();
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_interleaved_forward(&xb, &cos_half, &sin_half)
            .unwrap(),
        &cpu.rope_interleaved_forward(&xf, &cos_half, &sin_half)
            .unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_interleaved_backward(&gb, &cos_half, &sin_half)
            .unwrap(),
        &cpu.rope_interleaved_backward(&gf, &cos_half, &sin_half)
            .unwrap(),
    );

    // Permute, concat, slice, slice_backward.
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.permute(&xb, &[0, 2, 1, 3]).unwrap(),
        &cpu.permute(&xf, &[0, 2, 1, 3]).unwrap(),
    );
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.concat(&[&xb, &gb], 2).unwrap(),
        &cpu.concat(&[&xf, &gf], 2).unwrap(),
    );
    let sb = cpu.slice(&xb, 3, 2, 4).unwrap();
    let sf = cpu.slice(&xf, 3, 2, 4).unwrap();
    assert_bf16_bits_match_f32_ref(&cpu, &sb, &sf);
    assert_bf16_bits_match_f32_ref(
        &cpu,
        &cpu.slice_backward(&sb, x_shape, 3, 2).unwrap(),
        &cpu.slice_backward(&sf, x_shape, 3, 2).unwrap(),
    );
}

#[test]
fn bf16_pointwise_charges_two_bytes_per_element_and_refuses_mixed_or_nonfinite() {
    let cpu = CpuBackend::new(Budget::new(1 << 20));
    let xb = bf16_from_f32(&cpu, &[1.0; 16], &[4, 4]);
    let xf = Tensor::from_f32(&[1.0; 16], &[4, 4], cpu.budget()).unwrap();

    // 2 bytes per element for native bf16 output.
    let before = cpu.budget().live_bytes().unwrap();
    let y = cpu.silu_forward(&xb).unwrap();
    assert_eq!(y.dtype(), DType::Bf16);
    assert_eq!(cpu.budget().live_bytes().unwrap() - before, 16 * 2);
    drop(y);

    // Mixed F32/Bf16 refused with OjasError::Dtype.
    assert!(matches!(
        cpu.residual_add_forward(&xb, &xf),
        Err(OjasError::Dtype {
            op: "residual_add_forward",
            expected: DType::Bf16,
            got: DType::F32
        })
    ));
    assert!(matches!(
        cpu.mul_forward(&xf, &xb),
        Err(OjasError::Dtype {
            op: "mul_forward",
            expected: DType::F32,
            got: DType::Bf16
        })
    ));

    // Non-finite bf16 input refused.
    let nan_bits = vec![0x7fc0u16; 4];
    let nan_t = Tensor::from_bf16_bits(&nan_bits, &[2, 2], cpu.budget()).unwrap();
    assert!(matches!(
        cpu.silu_forward(&nan_t),
        Err(OjasError::NonFinite {
            op: "silu_forward",
            ..
        })
    ));
    assert!(matches!(
        cpu.permute(&nan_t, &[1, 0]),
        Err(OjasError::NonFinite { op: "permute", .. })
    ));

    // Norms accept homogeneous Bf16 (2 bytes/element output) and refuse mixed F32/Bf16.
    let wb = bf16_from_f32(&cpu, &[1.0; 4], &[4]);
    let before_norm = cpu.budget().live_bytes().unwrap();
    let yn = cpu.rms_norm_forward(&xb, &wb, 1e-5).unwrap();
    assert_eq!(yn.dtype(), DType::Bf16);
    assert_eq!(cpu.budget().live_bytes().unwrap() - before_norm, 16 * 2);
    drop(yn);

    let w = Tensor::from_f32(&[1.0; 4], &[4], cpu.budget()).unwrap();
    assert!(matches!(
        cpu.rms_norm_forward(&xb, &w, 1e-5),
        Err(OjasError::Dtype {
            op: "rms_norm_forward",
            expected: DType::Bf16,
            got: DType::F32
        })
    ));

    // Losses remain strictly F32 on the raw backend.
    let targets = Tensor::zeros(&[4], DType::U32, cpu.budget()).unwrap();
    assert!(matches!(
        cpu.cross_entropy_mean_forward(&xb, &targets, None),
        Err(OjasError::Dtype {
            op: "cross_entropy_mean_forward",
            expected: DType::F32,
            got: DType::Bf16
        })
    ));
}

/// Thin wrapper over `CpuBackend` that advertises `native_bf16_compute() == true`,
/// produces `DType::Bf16` outputs from `linear_forward`, and counts `to_f32` calls.
struct NativeBf16Cpu {
    inner: CpuBackend,
    to_f32_calls: AtomicUsize,
}

impl NativeBf16Cpu {
    fn new(budget: Budget) -> Self {
        Self {
            inner: CpuBackend::new(budget),
            to_f32_calls: AtomicUsize::new(0),
        }
    }

    fn to_f32_count(&self) -> usize {
        self.to_f32_calls.load(Ordering::Relaxed)
    }

    fn reset_to_f32_count(&self) {
        self.to_f32_calls.store(0, Ordering::Relaxed);
    }
}

impl BackendCore for NativeBf16Cpu {
    fn id(&self) -> BackendId {
        self.inner.id()
    }
    fn budget(&self) -> &Budget {
        self.inner.budget()
    }
    fn capabilities(&self) -> BackendCapabilities {
        self.inner.capabilities()
    }
    fn bf16_operands(&self) -> bool {
        true
    }
    fn native_bf16_compute(&self) -> bool {
        true
    }
    fn native_f16_compute(&self) -> bool {
        true
    }
    fn upload(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.upload(tensor)
    }
    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.download(tensor)
    }
    fn to_bf16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.to_bf16(tensor)
    }
    fn to_f16(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.to_f16(tensor)
    }
    fn to_f32(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.to_f32_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.to_f32(tensor)
    }
}

impl BackendInt for NativeBf16Cpu {}

impl BackendFloat for NativeBf16Cpu {
    fn silu_forward(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.silu_forward(input)
    }
    fn silu_backward(&self, input: &Tensor, grad_output: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.silu_backward(input, grad_output)
    }
    fn mul_forward(&self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.mul_forward(a, b)
    }
    fn mul_backward(
        &self,
        a: &Tensor,
        b: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.mul_backward(a, b, grad_output)
    }
    fn residual_add_forward(&self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.residual_add_forward(x, y)
    }
    fn residual_add_backward(
        &self,
        x: &Tensor,
        y: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.residual_add_backward(x, y, grad_output)
    }
    fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        self.inner.permute(input, dims)
    }
    fn concat(&self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        self.inner.concat(inputs, axis)
    }
    fn slice(
        &self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        self.inner.slice(input, axis, start, len)
    }
    fn slice_backward(
        &self,
        grad_output: &Tensor,
        in_shape: &[usize],
        axis: usize,
        start: usize,
    ) -> Result<Tensor, OjasError> {
        self.inner
            .slice_backward(grad_output, in_shape, axis, start)
    }
}

impl BackendModule for NativeBf16Cpu {
    fn embedding_forward(&self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
        self.inner.embedding_forward(table, ids)
    }
    fn embedding_backward(
        &self,
        table: &Tensor,
        ids: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.embedding_backward(table, ids, grad_output)
    }
    fn linear_forward(&self, input: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        let out = self.inner.linear_forward(input, weight)?;
        if input.dtype() == DType::Bf16 && weight.dtype() == DType::Bf16 {
            self.inner.to_bf16(&out)
        } else {
            Ok(out)
        }
    }
    fn linear_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.linear_backward(input, weight, grad_output)
    }
    fn rms_norm_forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.inner.rms_norm_forward(input, weight, eps)
    }
    fn rms_norm_backward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        grad_output: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner
            .rms_norm_backward(input, weight, grad_output, eps)
    }
    fn rope_half_split_forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.rope_half_split_forward(x, cos, sin)
    }
    fn rope_half_split_backward(
        &self,
        grad_output: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.rope_half_split_backward(grad_output, cos, sin)
    }
    fn rms_qk_norm_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner
            .rms_qk_norm_forward(q, k, q_weight, k_weight, eps)
    }
    fn rms_qk_norm_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        q_weight: &Tensor,
        k_weight: &Tensor,
        grad_q: &Tensor,
        grad_k: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), OjasError> {
        self.inner
            .rms_qk_norm_backward(q, k, q_weight, k_weight, grad_q, grad_k, eps)
    }
    fn causal_sdpa_forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        self.inner.causal_sdpa_forward(q, k, v, window)
    }
    fn causal_sdpa_backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        output: &Tensor,
        lse: &Tensor,
        grad_output: &Tensor,
        window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Tensor), OjasError> {
        self.inner
            .causal_sdpa_backward(q, k, v, output, lse, grad_output, window)
    }
    fn per_head_sigmoid_gate_forward(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        attn: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.per_head_sigmoid_gate_forward(x, w, b, attn)
    }
    fn per_head_sigmoid_gate_backward(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        attn: &Tensor,
        grad_output: &Tensor,
    ) -> Result<PerHeadGateGrad, OjasError> {
        self.inner
            .per_head_sigmoid_gate_backward(x, w, b, attn, grad_output)
    }
    fn value_residual_blend_forward(
        &self,
        v: &Tensor,
        v0: &Tensor,
        lambda: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.inner.value_residual_blend_forward(v, v0, lambda)
    }
    fn value_residual_blend_backward(
        &self,
        v: &Tensor,
        v0: &Tensor,
        lambda: &Tensor,
        grad_output: &Tensor,
    ) -> Result<ValueResidualGrad, OjasError> {
        self.inner
            .value_residual_blend_backward(v, v0, lambda, grad_output)
    }
    fn cross_entropy_mean_forward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.inner
            .cross_entropy_mean_forward(logits, targets, ignore_index)
    }
    fn cross_entropy_mean_backward(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        self.inner
            .cross_entropy_mean_backward(logits, targets, ignore_index)
    }
}

impl BackendOptim for NativeBf16Cpu {
    fn clip_grad_norm(&self, grads: &mut [Tensor], max_norm: f32) -> Result<f32, OjasError> {
        self.inner.clip_grad_norm(grads, max_norm)
    }
    fn adamw_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        m: &mut Tensor,
        v: &mut Tensor,
        step: u64,
        cfg: AdamWConfig,
    ) -> Result<(), OjasError> {
        self.inner.adamw_step(param, grad, m, v, step, cfg)
    }
    fn muon_ns5_step(
        &self,
        param: &mut Tensor,
        grad: &Tensor,
        momentum: &mut Tensor,
        cfg: MuonNs5Config,
    ) -> Result<(), OjasError> {
        self.inner.muon_ns5_step(param, grad, momentum, cfg)
    }
}

#[test]
fn autocast_bf16_transformer_block_has_zero_to_f32_between_matmul_and_pointwise() {
    let raw = NativeBf16Cpu::new(Budget::new(64 << 20));
    let ac = Autocast::new(&raw);
    let _region = ac.autocast_region(AutocastMode::Bf16).unwrap();
    let b = raw.budget();

    // [batch=1, seq=4, dim=8]
    let x = Tensor::from_f32(
        &(0..32)
            .map(|i| (i as f32 - 16.0) * 0.05)
            .collect::<Vec<_>>(),
        &[1, 4, 8],
        b,
    )
    .unwrap();
    let norm_w = Tensor::from_f32(&[1.0; 8], &[8], b).unwrap();
    let w_gate = Tensor::from_f32(
        &(0..64)
            .map(|i| ((i as f32) * 0.11).sin() * 0.2)
            .collect::<Vec<_>>(),
        &[8, 8],
        b,
    )
    .unwrap();
    let w_up = Tensor::from_f32(
        &(0..64)
            .map(|i| ((i as f32) * 0.13).cos() * 0.2)
            .collect::<Vec<_>>(),
        &[8, 8],
        b,
    )
    .unwrap();
    let w_down = Tensor::from_f32(
        &(0..64)
            .map(|i| ((i as f32) * 0.17).sin() * 0.2)
            .collect::<Vec<_>>(),
        &[8, 8],
        b,
    )
    .unwrap();
    let cos = Tensor::from_f32(
        &(0..32).map(|i| (i as f32 * 0.1).cos()).collect::<Vec<_>>(),
        &[4, 8],
        b,
    )
    .unwrap();
    let sin = Tensor::from_f32(
        &(0..32).map(|i| (i as f32 * 0.1).sin()).collect::<Vec<_>>(),
        &[4, 8],
        b,
    )
    .unwrap();
    let targets = Tensor::from_u32(&[1, 2, 3, 4], &[4], b).unwrap();

    // 1. RMSNorm stays F32 (widens if needed).
    let normed = ac.rms_norm_forward(&x, &norm_w, 1e-5).unwrap();
    assert_eq!(normed.dtype(), DType::F32);

    // 2. Enter bf16 chain: matmuls emit Bf16; pointwise/residual/RoPE/movement stay Bf16 with ZERO to_f32 calls.
    raw.reset_to_f32_count();
    let gate = ac.linear_forward(&normed, &w_gate).unwrap();
    let up = ac.linear_forward(&normed, &w_up).unwrap();
    assert_eq!(gate.dtype(), DType::Bf16);
    assert_eq!(up.dtype(), DType::Bf16);

    let act = ac.silu_forward(&gate).unwrap();
    assert_eq!(act.dtype(), DType::Bf16);

    let gated = ac.mul_forward(&act, &up).unwrap();
    assert_eq!(gated.dtype(), DType::Bf16);

    let proj = ac.linear_forward(&gated, &w_down).unwrap();
    assert_eq!(proj.dtype(), DType::Bf16);

    // Residual add on homogeneous Bf16 tensors stays Bf16.
    let res_bf16 = ac.residual_add_forward(&proj, &gate).unwrap();
    assert_eq!(res_bf16.dtype(), DType::Bf16);

    // Permute + RoPE + Slice + Concat stay Bf16.
    let q4d = res_bf16.reshape(&[1, 4, 1, 8]).unwrap();
    let q_rot = ac.rope_half_split_forward(&q4d, &cos, &sin).unwrap();
    assert_eq!(q_rot.dtype(), DType::Bf16);
    let q_perm = ac.permute(&q_rot, &[0, 2, 1, 3]).unwrap();
    assert_eq!(q_perm.dtype(), DType::Bf16);
    let q_half = ac.slice(&q_perm, 3, 0, 4).unwrap();
    assert_eq!(q_half.dtype(), DType::Bf16);
    let q_rejoined = ac.concat(&[&q_half, &q_half], 3).unwrap();
    assert_eq!(q_rejoined.dtype(), DType::Bf16);

    // Backward through pointwise/residual/RoPE/slice on Bf16 stays Bf16 with ZERO to_f32 calls.
    let g_bf16 = q_rejoined.reshape(&[1, 4, 8]).unwrap();
    let (g_proj, g_gate_res) = ac.residual_add_backward(&proj, &gate, &g_bf16).unwrap();
    assert_eq!(g_proj.dtype(), DType::Bf16);
    assert_eq!(g_gate_res.dtype(), DType::Bf16);
    let (g_act, g_up) = ac.mul_backward(&act, &up, &g_proj).unwrap();
    assert_eq!(g_act.dtype(), DType::Bf16);
    assert_eq!(g_up.dtype(), DType::Bf16);
    let g_gate = ac.silu_backward(&gate, &g_act).unwrap();
    assert_eq!(g_gate.dtype(), DType::Bf16);
    let g_q_rot = ac.rope_half_split_backward(&q_rot, &cos, &sin).unwrap();
    assert_eq!(g_q_rot.dtype(), DType::Bf16);
    let g_slice_in = ac.slice_backward(&q_half, q_perm.shape(), 3, 0).unwrap();
    assert_eq!(g_slice_in.dtype(), DType::Bf16);

    // Verify ZERO to_f32 calls across the entire matmul -> pointwise/residual/RoPE/movement chain!
    assert_eq!(
        raw.to_f32_count(),
        0,
        "expected zero to_f32 calls between matmul and pointwise/residual/RoPE/movement ops"
    );

    // 3. Norm & loss boundaries widen Bf16 -> F32 explicitly.
    let post_norm = ac.rms_norm_forward(&res_bf16, &norm_w, 1e-5).unwrap();
    assert_eq!(post_norm.dtype(), DType::F32);
    assert!(raw.to_f32_count() >= 1);

    let before_ce = raw.to_f32_count();
    let logits_2d = res_bf16.reshape(&[4, 8]).unwrap();
    let loss = ac
        .cross_entropy_mean_forward(&logits_2d, &targets, None)
        .unwrap();
    assert_eq!(loss.dtype(), DType::F32);
    assert!(raw.to_f32_count() > before_ce);

    // 4. linear_accumulate with F32 accumulator and Bf16 product widens product -> F32 cleanly.
    let before_acc = raw.to_f32_count();
    let mut acc_f32 = Tensor::from_f32(&[0.5; 32], &[1, 4, 8], b).unwrap();
    ac.linear_accumulate(&mut acc_f32, &normed, &w_down)
        .unwrap();
    assert_eq!(acc_f32.dtype(), DType::F32);
    assert_eq!(raw.to_f32_count(), before_acc + 1);
}

fn f16_from_f32(cpu: &CpuBackend, values: &[f32], shape: &[usize]) -> Tensor {
    let f = Tensor::from_f32(values, shape, cpu.budget()).unwrap();
    cpu.to_f16(&f).unwrap()
}

fn assert_f16_bits_match_f32_ref(cpu: &CpuBackend, f16_out: &Tensor, f32_out: &Tensor) {
    assert_eq!(f16_out.dtype(), DType::F16);
    assert_eq!(f16_out.shape(), f32_out.shape());
    let expected = cpu.to_f16(f32_out).unwrap();
    assert_eq!(f16_out.f16_slice().unwrap(), expected.f16_slice().unwrap());
}

#[test]
fn f16_all_16_pointwise_rope_and_movement_ops_match_widened_f32_reference() {
    let cpu = CpuBackend::new(Budget::new(64 << 20));
    let shape = &[3, 7];
    let n = 21usize;
    let x_vals: Vec<f32> = (0..n).map(|i| (i as f32 - 10.0) * 0.25).collect();
    let y_vals: Vec<f32> = (0..n).map(|i| ((i * 3) as f32 - 20.0) * 0.125).collect();
    let g_vals: Vec<f32> = (0..n).map(|i| (i as f32 - 5.0) * 0.2).collect();

    let xh = f16_from_f32(&cpu, &x_vals, shape);
    let yh = f16_from_f32(&cpu, &y_vals, shape);
    let gh = f16_from_f32(&cpu, &g_vals, shape);

    let xf = cpu.to_f32(&xh).unwrap();
    let yf = cpu.to_f32(&yh).unwrap();
    let gf = cpu.to_f32(&gh).unwrap();

    // 6 arithmetic ops.
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.silu_backward(&xh, &gh).unwrap(),
        &cpu.silu_backward(&xf, &gf).unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.swiglu_forward(&xh, &yh).unwrap(),
        &cpu.swiglu_forward(&xf, &yf).unwrap(),
    );
    let (dgh, duh) = cpu.swiglu_backward(&xh, &yh, &gh).unwrap();
    let (dgf, duf) = cpu.swiglu_backward(&xf, &yf, &gf).unwrap();
    assert_f16_bits_match_f32_ref(&cpu, &dgh, &dgf);
    assert_f16_bits_match_f32_ref(&cpu, &duh, &duf);
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.gelu_erf_backward(&xh, &gh).unwrap(),
        &cpu.gelu_erf_backward(&xf, &gf).unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.gelu_tanh_backward(&xh, &gh).unwrap(),
        &cpu.gelu_tanh_backward(&xf, &gf).unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.relu_backward(&xh, &gh).unwrap(),
        &cpu.relu_backward(&xf, &gf).unwrap(),
    );

    // 4 data-movement ops.
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.permute(&xh, &[1, 0]).unwrap(),
        &cpu.permute(&xf, &[1, 0]).unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.concat(&[&xh, &yh], 0).unwrap(),
        &cpu.concat(&[&xf, &yf], 0).unwrap(),
    );
    let sl_h = cpu.slice(&xh, 1, 2, 3).unwrap();
    let sl_f = cpu.slice(&xf, 1, 2, 3).unwrap();
    assert_f16_bits_match_f32_ref(&cpu, &sl_h, &sl_f);
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.slice_backward(&sl_h, shape, 1, 2).unwrap(),
        &cpu.slice_backward(&sl_f, shape, 1, 2).unwrap(),
    );

    // 6 RoPE ops (cos/sin remain F32).
    let x4_shape = &[2, 3, 2, 8];
    let n4: usize = x4_shape.iter().product();
    let x4_vals: Vec<f32> = (0..n4).map(|i| ((i as f32) * 0.13).sin()).collect();
    let g4_vals: Vec<f32> = (0..n4).map(|i| ((i as f32) * 0.17).cos()).collect();
    let x4h = f16_from_f32(&cpu, &x4_vals, x4_shape);
    let g4h = f16_from_f32(&cpu, &g4_vals, x4_shape);
    let x4f = cpu.to_f32(&x4h).unwrap();
    let g4f = cpu.to_f32(&g4h).unwrap();

    let cos_full = Tensor::from_f32(
        &(0..24).map(|i| (i as f32 * 0.2).cos()).collect::<Vec<_>>(),
        &[3, 8],
        cpu.budget(),
    )
    .unwrap();
    let sin_full = Tensor::from_f32(
        &(0..24).map(|i| (i as f32 * 0.2).sin()).collect::<Vec<_>>(),
        &[3, 8],
        cpu.budget(),
    )
    .unwrap();
    let cos_half = Tensor::from_f32(
        &(0..12).map(|i| (i as f32 * 0.2).cos()).collect::<Vec<_>>(),
        &[3, 4],
        cpu.budget(),
    )
    .unwrap();
    let sin_half = Tensor::from_f32(
        &(0..12).map(|i| (i as f32 * 0.2).sin()).collect::<Vec<_>>(),
        &[3, 4],
        cpu.budget(),
    )
    .unwrap();

    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_half_split_forward(&x4h, &cos_full, &sin_full)
            .unwrap(),
        &cpu.rope_half_split_forward(&x4f, &cos_full, &sin_full)
            .unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_half_split_backward(&g4h, &cos_full, &sin_full)
            .unwrap(),
        &cpu.rope_half_split_backward(&g4f, &cos_full, &sin_full)
            .unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_partial_forward(&x4h, &cos_half, &sin_half)
            .unwrap(),
        &cpu.rope_partial_forward(&x4f, &cos_half, &sin_half)
            .unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_partial_backward(&g4h, &cos_half, &sin_half)
            .unwrap(),
        &cpu.rope_partial_backward(&g4f, &cos_half, &sin_half)
            .unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_interleaved_forward(&x4h, &cos_half, &sin_half)
            .unwrap(),
        &cpu.rope_interleaved_forward(&x4f, &cos_half, &sin_half)
            .unwrap(),
    );
    assert_f16_bits_match_f32_ref(
        &cpu,
        &cpu.rope_interleaved_backward(&g4h, &cos_half, &sin_half)
            .unwrap(),
        &cpu.rope_interleaved_backward(&g4f, &cos_half, &sin_half)
            .unwrap(),
    );

    // Non-finite F16 input (0x7e00 qNaN) and overflow (> 65504) are refused.
    let nan_h = Tensor::from_f16_bits(&[0x7e00, 0x3c00], &[2], cpu.budget()).unwrap();
    let one_h = f16_from_f32(&cpu, &[1.0, 1.0], &[2]);
    assert!(matches!(
        cpu.silu_backward(&nan_h, &one_h),
        Err(OjasError::NonFinite {
            op: "silu_backward"
        })
    ));
    let big_h = f16_from_f32(&cpu, &[1000.0, 1000.0], &[2]);
    assert!(matches!(
        cpu.swiglu_forward(&big_h, &big_h),
        Err(OjasError::NonFinite {
            op: "swiglu_forward"
        })
    ));
}

#[test]
fn autocast_f16_native_zero_to_f32_across_pointwise_rope_and_movement_ops() {
    let raw = NativeBf16Cpu::new(Budget::new(64 << 20));
    let ac = Autocast::new(&raw);
    let _guard = ac.autocast_region(AutocastMode::F16).unwrap();

    let b = raw.budget();
    let x = Tensor::from_f32(
        &(0..32).map(|i| (i as f32 - 16.0) * 0.1).collect::<Vec<_>>(),
        &[1, 4, 8],
        b,
    )
    .unwrap();
    let w_gate = Tensor::from_f32(
        &(0..64)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect::<Vec<_>>(),
        &[8, 8],
        b,
    )
    .unwrap();
    let w_up = Tensor::from_f32(
        &(0..64)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.05)
            .collect::<Vec<_>>(),
        &[8, 8],
        b,
    )
    .unwrap();
    let norm_w = Tensor::from_f32(&[1.0; 8], &[8], b).unwrap();
    let cos = Tensor::from_f32(
        &(0..32).map(|i| (i as f32 * 0.1).cos()).collect::<Vec<_>>(),
        &[4, 8],
        b,
    )
    .unwrap();
    let sin = Tensor::from_f32(
        &(0..32).map(|i| (i as f32 * 0.1).sin()).collect::<Vec<_>>(),
        &[4, 8],
        b,
    )
    .unwrap();

    let normed = ac.rms_norm_forward(&x, &norm_w, 1e-5).unwrap();
    raw.reset_to_f32_count();

    let gate = ac.linear_forward(&normed, &w_gate).unwrap();
    let up = ac.linear_forward(&normed, &w_up).unwrap();
    assert_eq!(gate.dtype(), DType::F16);
    assert_eq!(up.dtype(), DType::F16);

    let g_silu = ac.silu_backward(&gate, &up).unwrap();
    assert_eq!(g_silu.dtype(), DType::F16);
    let q4d = g_silu.reshape(&[1, 4, 1, 8]).unwrap();
    let q_rot = ac.rope_half_split_forward(&q4d, &cos, &sin).unwrap();
    assert_eq!(q_rot.dtype(), DType::F16);
    let q_bwd = ac.rope_half_split_backward(&q_rot, &cos, &sin).unwrap();
    assert_eq!(q_bwd.dtype(), DType::F16);
    let q_perm = ac.permute(&q_bwd, &[0, 2, 1, 3]).unwrap();
    assert_eq!(q_perm.dtype(), DType::F16);
    let q_half = ac.slice(&q_perm, 3, 0, 4).unwrap();
    assert_eq!(q_half.dtype(), DType::F16);
    let q_cat = ac.concat(&[&q_half, &q_half], 3).unwrap();
    assert_eq!(q_cat.dtype(), DType::F16);
    let q_sbwd = ac.slice_backward(&q_half, q_perm.shape(), 3, 0).unwrap();
    assert_eq!(q_sbwd.dtype(), DType::F16);

    assert_eq!(
        raw.to_f32_count(),
        0,
        "expected zero to_f32 calls across native F16 matmul/pointwise/RoPE/movement chain"
    );
}
