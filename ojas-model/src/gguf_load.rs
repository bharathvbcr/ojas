//! Quantized GGUF model loading and execution over [`ojas_core::Backend`].
//!
//! Validates all tensor names, shapes, and quantization schemes in a [`GgufFile`]
//! before allocating device memory, then uploads quantized weights directly into
//! [`PlacedQuantizedWeight`] and executes them via fused `linear_quant_forward`.

use ojas_core::{Backend, OjasError, PlacedQuantizedWeight, QuantScheme, Tensor};
use ojas_io::gguf_quant::{GgufError, GgufFile, GgufType};

/// A single linear layer loaded from a GGUF file onto a [`Backend`].
pub enum GgufLinear {
    /// Quantized weight executed via fused `linear_quant_forward`.
    Quantized(PlacedQuantizedWeight),
    /// Dense `F32` weight executed via `linear_forward`.
    Dense(Tensor),
}

impl GgufLinear {
    /// Load tensor `name` from `gguf` and upload it to `backend`.
    pub fn load<B: Backend>(backend: &B, gguf: &GgufFile, name: &str) -> Result<Self, GgufError> {
        let info = gguf.tensor_info(name)?;
        if info.shape.len() != 2 {
            return Err(GgufError::Shape(format!(
                "GGUF linear weight '{name}' must be 2D, got {:?}",
                info.shape
            )));
        }
        match info.ggml_type {
            GgufType::Q4K | GgufType::Q6K | GgufType::Q8_0 => {
                let qw = gguf.read_quantized_weight(name, backend.budget())?;
                let placed = qw.place(backend)?;
                Ok(Self::Quantized(placed))
            }
            GgufType::F32 | GgufType::F16 | GgufType::Bf16 => {
                let host = gguf.read_tensor_f32(name, backend.budget())?;
                let dev = backend.upload(&host)?;
                Ok(Self::Dense(dev))
            }
        }
    }

    /// Return the quantization scheme if this layer is quantized, or `None` if dense.
    pub fn scheme(&self) -> Option<QuantScheme> {
        match self {
            Self::Quantized(w) => Some(w.scheme()),
            Self::Dense(_) => None,
        }
    }

    /// Execute `x @ W^T` on `backend` using fused `linear_quant_forward` for quantized weights.
    pub fn forward<B: Backend>(&self, backend: &B, x: &Tensor) -> Result<Tensor, OjasError> {
        match self {
            Self::Quantized(w) => backend.linear_quant_forward(
                x,
                w.packed(),
                w.scales(),
                w.biases(),
                w.scheme(),
                w.rows(),
                w.cols(),
            ),
            Self::Dense(w) => backend.linear_forward(x, w),
        }
    }
}

/// A two-layer RMSNorm + SwiGLU quantized MLP loaded from a GGUF file.
///
/// Validates all required tensors (`norm.weight`, `gate.weight`, `up.weight`,
/// `down.weight`) and their matching dimensions before allocating any device memory.
pub struct GgufFeedForward<B: Backend> {
    backend: B,
    norm: Tensor,
    gate: GgufLinear,
    up: GgufLinear,
    down: GgufLinear,
    eps: f32,
}

impl<B: Backend> GgufFeedForward<B> {
    /// Validate tensor shapes and types in `gguf` before uploading anything to `backend`.
    pub fn load(backend: B, gguf: &GgufFile, eps: f32) -> Result<Self, GgufError> {
        // Phase 1: Validate all tensor metadata before allocating any device memory.
        let norm_info = gguf.tensor_info("norm.weight")?;
        let gate_info = gguf.tensor_info("gate.weight")?;
        let up_info = gguf.tensor_info("up.weight")?;
        let down_info = gguf.tensor_info("down.weight")?;

        if norm_info.shape.len() != 1 {
            return Err(GgufError::Shape(format!(
                "norm.weight must be 1D, got {:?}",
                norm_info.shape
            )));
        }
        let d_model = norm_info.shape[0];
        if gate_info.shape.len() != 2 || gate_info.shape[1] != d_model {
            return Err(GgufError::Shape(format!(
                "gate.weight {:?} incompatible with d_model {d_model}",
                gate_info.shape
            )));
        }
        let d_hidden = gate_info.shape[0];
        if up_info.shape != [d_hidden, d_model] {
            return Err(GgufError::Shape(format!(
                "up.weight {:?} != [{d_hidden}, {d_model}]",
                up_info.shape
            )));
        }
        if down_info.shape != [d_model, d_hidden] {
            return Err(GgufError::Shape(format!(
                "down.weight {:?} != [{d_model}, {d_hidden}]",
                down_info.shape
            )));
        }

        // Phase 2: Allocate and upload validated weights.
        let norm_host = gguf.read_tensor_f32("norm.weight", backend.budget())?;
        let norm = backend.upload(&norm_host)?;
        let gate = GgufLinear::load(&backend, gguf, "gate.weight")?;
        let up = GgufLinear::load(&backend, gguf, "up.weight")?;
        let down = GgufLinear::load(&backend, gguf, "down.weight")?;

        Ok(Self {
            backend,
            norm,
            gate,
            up,
            down,
            eps,
        })
    }

    /// Borrow the backend executing this feed-forward block.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Run `x + down(silu(gate(rms_norm(x))) * up(rms_norm(x)))` on `self.backend`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, OjasError> {
        let h = self.backend.rms_norm_forward(x, &self.norm, self.eps)?;
        let g = self.gate.forward(&self.backend, &h)?;
        let g = self.backend.silu_forward(&g)?;
        let u = self.up.forward(&self.backend, &h)?;
        let m = self.backend.mul_forward(&g, &u)?;
        let d = self.down.forward(&self.backend, &m)?;
        self.backend.residual_add_forward(x, &d)
    }
}
