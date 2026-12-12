//! Built-in composable neural network modules, each charging all parameter
//! and buffer allocations to an explicit [`Budget`] and initializing weights
//! deterministically from an explicit `(seed, name)` stream.

use std::sync::atomic::{AtomicU64, Ordering};

use ojas_autograd::{Tape, Var};
use ojas_core::{f32_to_bf16, stream_key, Backend, Budget, Conv2dParams, DType, OjasError, Tensor};

use crate::exec::{Eval, Executor};
use crate::module::{AnyModule, Module};
use crate::param::{ParamStore, Parameter};

fn validate_param_dtype(op: &'static str, dtype: DType) -> Result<(), OjasError> {
    match dtype {
        DType::F32 | DType::Bf16 => Ok(()),
        other => Err(OjasError::Dtype {
            op,
            expected: DType::F32,
            got: other,
        }),
    }
}

/// Helper: scale a `randn_seeded` tensor in-place on the host by `std` and
/// optionally round to `DType::Bf16` before registering it.
fn init_normal_dtype(
    shape: &[usize],
    std: f32,
    dtype: DType,
    seed: u64,
    name: &str,
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    const OP: &str = "ojas_nn::init_normal";
    validate_param_dtype(OP, dtype)?;
    if !(std.is_finite() && std > 0.0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("{name}: std {std} must be positive and finite"),
        });
    }
    let mut t = Tensor::randn_seeded(shape, seed, stream_key(name), budget)?;
    let scale = f64::from(std);
    for v in t.f32_slice_mut()? {
        *v = (f64::from(*v) * scale) as f32;
    }
    match dtype {
        DType::F32 => Ok(t),
        DType::Bf16 => {
            let bits: Vec<u16> = t.f32_slice()?.iter().map(|&v| f32_to_bf16(v)).collect();
            drop(t);
            Tensor::from_bf16_bits(&bits, shape, budget)
        }
        other => Err(OjasError::Dtype {
            op: OP,
            expected: DType::F32,
            got: other,
        }),
    }
}

/// Affine layer `y = x @ W^T + b` (or `x @ W^T` when `bias` is `None`).
#[derive(Clone, Debug)]
pub struct Linear {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
}

impl Linear {
    /// Construct a `Linear(in_features -> out_features)` layer registered in
    /// `store` under `prefix`, charging all buffers to `budget`.
    ///
    /// Weight is initialized with `N(0, 1 / sqrt(in_features))`, bias with zeros.
    pub fn new(
        prefix: &str,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_dtype(
            prefix,
            in_features,
            out_features,
            use_bias,
            DType::F32,
            seed,
            budget,
            store,
        )
    }

    /// Construct a `Linear(in_features -> out_features)` layer with explicit
    /// parameter `dtype` (`DType::F32` or `DType::Bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_dtype(
        prefix: &str,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        dtype: DType,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        validate_param_dtype("Linear::new_with_dtype", dtype)?;
        if in_features == 0 || out_features == 0 {
            return Err(OjasError::Shape {
                op: "Linear::new",
                detail: format!(
                    "in_features ({in_features}) and out_features ({out_features}) must be > 0"
                ),
            });
        }
        let std = (1.0f64 / (in_features as f64).sqrt()) as f32;
        let w_name = format!("{prefix}.weight");
        let w = init_normal_dtype(
            &[out_features, in_features],
            std,
            dtype,
            seed,
            &w_name,
            budget,
        )?;
        let weight = store.register(w_name, w)?;
        let bias = if use_bias {
            let b_name = format!("{prefix}.bias");
            let b = Tensor::zeros(&[out_features], dtype, budget)?;
            Some(store.register(b_name, b)?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }
}

impl Module for Linear {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let w = exec.param(&self.weight)?;
        if let Some(ref b) = self.bias {
            let bv = exec.param(b)?;
            exec.linear_bias(&input, &w, &bv)
        } else {
            exec.linear(&input, &w)
        }
    }
}

/// Token / discrete index lookup table `[vocab_size, embed_dim]`.
#[derive(Clone, Debug)]
pub struct Embedding {
    pub weight: Parameter,
}

impl Embedding {
    pub fn new(
        prefix: &str,
        vocab_size: usize,
        embed_dim: usize,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_dtype(
            prefix,
            vocab_size,
            embed_dim,
            DType::F32,
            seed,
            budget,
            store,
        )
    }

    /// Construct an `Embedding` table with explicit parameter `dtype`
    /// (`DType::F32` or `DType::Bf16`).
    pub fn new_with_dtype(
        prefix: &str,
        vocab_size: usize,
        embed_dim: usize,
        dtype: DType,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        validate_param_dtype("Embedding::new_with_dtype", dtype)?;
        if vocab_size == 0 || embed_dim == 0 {
            return Err(OjasError::Shape {
                op: "Embedding::new",
                detail: format!(
                    "vocab_size ({vocab_size}) and embed_dim ({embed_dim}) must be > 0"
                ),
            });
        }
        let w_name = format!("{prefix}.weight");
        let w = init_normal_dtype(&[vocab_size, embed_dim], 0.02, dtype, seed, &w_name, budget)?;
        let weight = store.register(w_name, w)?;
        Ok(Self { weight })
    }

    /// Look up `U32` token ids on any [`Executor`].
    pub fn forward_ids<E: Executor>(
        &self,
        exec: &mut E,
        ids: &Tensor,
    ) -> Result<E::Value, OjasError> {
        let ids_val = exec.constant(ids.clone())?;
        self.forward(exec, ids_val)
    }
}

impl Module for Embedding {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let got = exec.dtype_of(&input)?;
        if got != DType::U32 {
            return Err(OjasError::Dtype {
                op: "Embedding::forward",
                expected: DType::U32,
                got,
            });
        }
        let table = exec.param(&self.weight)?;
        exec.embedding(&table, &input)
    }
}

/// Layer normalization over the last axis (`[dim]`).
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub weight: Parameter,
    pub bias: Parameter,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(
        prefix: &str,
        dim: usize,
        eps: f32,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_dtype(prefix, dim, eps, DType::F32, budget, store)
    }

    /// Construct a `LayerNorm` layer with explicit parameter `dtype`
    /// (`DType::F32` or `DType::Bf16`).
    pub fn new_with_dtype(
        prefix: &str,
        dim: usize,
        eps: f32,
        dtype: DType,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        validate_param_dtype("LayerNorm::new_with_dtype", dtype)?;
        if dim == 0 {
            return Err(OjasError::Shape {
                op: "LayerNorm::new",
                detail: "dim must be > 0".to_string(),
            });
        }
        let w = Tensor::ones(&[dim], dtype, budget)?;
        let b = Tensor::zeros(&[dim], dtype, budget)?;
        let weight = store.register(format!("{prefix}.weight"), w)?;
        let bias = store.register(format!("{prefix}.bias"), b)?;
        Ok(Self { weight, bias, eps })
    }
}

impl Module for LayerNorm {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let w = exec.param(&self.weight)?;
        let b = exec.param(&self.bias)?;
        exec.layer_norm(&input, &w, &b, self.eps)
    }
}

/// RMS normalization over the last axis (`[dim]`).
#[derive(Clone, Debug)]
pub struct RmsNorm {
    pub weight: Parameter,
    pub eps: f32,
}

impl RmsNorm {
    pub fn new(
        prefix: &str,
        dim: usize,
        eps: f32,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_dtype(prefix, dim, eps, DType::F32, budget, store)
    }

    /// Construct an `RmsNorm` layer with explicit parameter `dtype`
    /// (`DType::F32` or `DType::Bf16`).
    pub fn new_with_dtype(
        prefix: &str,
        dim: usize,
        eps: f32,
        dtype: DType,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        validate_param_dtype("RmsNorm::new_with_dtype", dtype)?;
        if dim == 0 {
            return Err(OjasError::Shape {
                op: "RmsNorm::new",
                detail: "dim must be > 0".to_string(),
            });
        }
        let w = Tensor::ones(&[dim], dtype, budget)?;
        let weight = store.register(format!("{prefix}.weight"), w)?;
        Ok(Self { weight, eps })
    }
}

impl Module for RmsNorm {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let w = exec.param(&self.weight)?;
        exec.rms_norm(&input, &w, self.eps)
    }
}

/// 2D convolution over NCHW tensors `[N, C_in, H, W]`.
#[derive(Clone, Debug)]
pub struct Conv2d {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
    pub params: Conv2dParams,
}

impl Conv2d {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        params: Conv2dParams,
        use_bias: bool,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_dtype(
            prefix,
            in_channels,
            out_channels,
            kernel_size,
            params,
            use_bias,
            DType::F32,
            seed,
            budget,
            store,
        )
    }

    /// Construct a `Conv2d` layer with explicit parameter `dtype`
    /// (`DType::F32` or `DType::Bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_dtype(
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        params: Conv2dParams,
        use_bias: bool,
        dtype: DType,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        validate_param_dtype("Conv2d::new_with_dtype", dtype)?;
        if in_channels == 0
            || out_channels == 0
            || kernel_size[0] == 0
            || kernel_size[1] == 0
            || params.groups == 0
            || !in_channels.is_multiple_of(params.groups)
            || !out_channels.is_multiple_of(params.groups)
        {
            return Err(OjasError::Shape {
                op: "Conv2d::new",
                detail: format!(
                    "invalid conv2d geometry in={in_channels} out={out_channels} k={kernel_size:?} groups={}",
                    params.groups
                ),
            });
        }
        let in_per_group = in_channels / params.groups;
        let fan_in = in_per_group
            .checked_mul(kernel_size[0])
            .and_then(|v| v.checked_mul(kernel_size[1]))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Conv2d::new",
                detail: "fan_in overflow".to_string(),
            })?;
        let std = (1.0f64 / (fan_in as f64).sqrt()) as f32;
        let w_name = format!("{prefix}.weight");
        let w = init_normal_dtype(
            &[out_channels, in_per_group, kernel_size[0], kernel_size[1]],
            std,
            dtype,
            seed,
            &w_name,
            budget,
        )?;
        let weight = store.register(w_name, w)?;
        let bias = if use_bias {
            let b_name = format!("{prefix}.bias");
            let b = Tensor::zeros(&[out_channels], dtype, budget)?;
            Some(store.register(b_name, b)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            params,
        })
    }
}

impl Module for Conv2d {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let w = exec.param(&self.weight)?;
        let b = match &self.bias {
            Some(bias) => Some(exec.param(bias)?),
            None => None,
        };
        exec.conv2d(&input, &w, b.as_ref(), self.params)
    }
}

/// 2D batch normalization over NCHW tensors `[N, C, H, W]`.
///
/// Registers `weight`, `bias` as trainable parameters and `running_mean`,
/// `running_var` as non-trainable buffers in [`ParamStore`] so safetensors
/// checkpoints include all state automatically.
#[derive(Clone, Debug)]
pub struct BatchNorm2d {
    pub weight: Parameter,
    pub bias: Parameter,
    pub running_mean: Parameter,
    pub running_var: Parameter,
    pub momentum: f32,
    pub eps: f32,
}

impl BatchNorm2d {
    pub fn new(
        prefix: &str,
        num_features: usize,
        momentum: f32,
        eps: f32,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_dtype(
            prefix,
            num_features,
            momentum,
            eps,
            DType::F32,
            budget,
            store,
        )
    }

    /// Construct a `BatchNorm2d` layer with explicit affine parameter `dtype`
    /// (`DType::F32` or `DType::Bf16`). Running statistics remain `DType::F32`.
    pub fn new_with_dtype(
        prefix: &str,
        num_features: usize,
        momentum: f32,
        eps: f32,
        dtype: DType,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        validate_param_dtype("BatchNorm2d::new_with_dtype", dtype)?;
        if num_features == 0 {
            return Err(OjasError::Shape {
                op: "BatchNorm2d::new",
                detail: "num_features must be > 0".to_string(),
            });
        }
        let weight = store.register(
            format!("{prefix}.weight"),
            Tensor::ones(&[num_features], dtype, budget)?,
        )?;
        let bias = store.register(
            format!("{prefix}.bias"),
            Tensor::zeros(&[num_features], dtype, budget)?,
        )?;
        let running_mean = store.register_buffer(
            format!("{prefix}.running_mean"),
            Tensor::zeros(&[num_features], DType::F32, budget)?,
        )?;
        let running_var = store.register_buffer(
            format!("{prefix}.running_var"),
            Tensor::ones(&[num_features], DType::F32, budget)?,
        )?;
        Ok(Self {
            weight,
            bias,
            running_mean,
            running_var,
            momentum,
            eps,
        })
    }
}

impl Module for BatchNorm2d {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let w = exec.param(&self.weight)?;
        let b = exec.param(&self.bias)?;
        exec.batch_norm2d(
            &input,
            &w,
            &b,
            &self.running_mean,
            &self.running_var,
            self.momentum,
            self.eps,
        )
    }
}

/// Group normalization over NCHW tensors `[N, C, H, W]`.
#[derive(Clone, Debug)]
pub struct GroupNorm {
    pub weight: Parameter,
    pub bias: Parameter,
    pub num_groups: usize,
    pub eps: f32,
}

impl GroupNorm {
    pub fn new(
        prefix: &str,
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        Self::new_with_dtype(
            prefix,
            num_groups,
            num_channels,
            eps,
            DType::F32,
            budget,
            store,
        )
    }

    /// Construct a `GroupNorm` layer with explicit parameter `dtype`
    /// (`DType::F32` or `DType::Bf16`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_dtype(
        prefix: &str,
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        dtype: DType,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        validate_param_dtype("GroupNorm::new_with_dtype", dtype)?;
        if num_groups == 0 || num_channels == 0 || !num_channels.is_multiple_of(num_groups) {
            return Err(OjasError::Shape {
                op: "GroupNorm::new",
                detail: format!(
                    "num_channels ({num_channels}) must be a positive multiple of num_groups ({num_groups})"
                ),
            });
        }
        let weight = store.register(
            format!("{prefix}.weight"),
            Tensor::ones(&[num_channels], dtype, budget)?,
        )?;
        let bias = store.register(
            format!("{prefix}.bias"),
            Tensor::zeros(&[num_channels], dtype, budget)?,
        )?;
        Ok(Self {
            weight,
            bias,
            num_groups,
            eps,
        })
    }
}

impl Module for GroupNorm {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let w = exec.param(&self.weight)?;
        let b = exec.param(&self.bias)?;
        exec.group_norm(&input, &w, &b, self.num_groups, self.eps)
    }
}

/// Sequential container executing a list of heterogeneous modules in order on
/// either [`Tape`] or [`Eval`].
pub struct Sequential<B: Backend> {
    layers: Vec<Box<dyn AnyModule<B>>>,
}

impl<B: Backend> Default for Sequential<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Backend> Sequential<B> {
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Append any [`Module`] (built-in or user-defined) and return `self` for chaining.
    pub fn push<M: Module + 'static>(mut self, layer: M) -> Self {
        self.layers.push(Box::new(layer));
        self
    }

    /// Number of layers in this sequence.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn forward_tape(&self, tape: &mut Tape<B>, mut input: Var) -> Result<Var, OjasError> {
        for layer in &self.layers {
            input = layer.forward_tape(tape, input)?;
        }
        Ok(input)
    }

    pub fn forward_eval(&self, eval: &mut Eval<B>, mut input: Tensor) -> Result<Tensor, OjasError> {
        for layer in &self.layers {
            input = layer.forward_eval(eval, input)?;
        }
        Ok(input)
    }
}

impl<B: Backend> Sequential<B> {
    /// Run this sequential container on any [`Executor`] targeting backend `B`.
    pub fn forward<E: Executor<Backend = B>>(
        &self,
        exec: &mut E,
        input: E::Value,
    ) -> Result<E::Value, OjasError> {
        exec.forward_sequential(self, input)
    }
}

/// Elementwise ReLU activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Relu;

impl Module for Relu {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        exec.relu(&input)
    }
}

/// Elementwise SiLU activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Silu;

impl Module for Silu {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        exec.silu(&input)
    }
}

/// Elementwise exact GELU activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gelu;

impl Module for Gelu {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        exec.gelu(&input)
    }
}

/// Elementwise logistic sigmoid activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sigmoid;

impl Module for Sigmoid {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        exec.sigmoid(&input)
    }
}

/// Elementwise tanh activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tanh;

impl Module for Tanh {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        exec.tanh(&input)
    }
}

/// Deterministic seeded inverted dropout. Active on [`Tape`] (training),
/// identity on [`Eval`] (inference).
#[derive(Debug)]
pub struct Dropout {
    pub p: f32,
    pub seed: u64,
    stream: AtomicU64,
}

impl Dropout {
    pub fn new(p: f32, seed: u64, stream: u64) -> Result<Self, OjasError> {
        if !p.is_finite() {
            return Err(OjasError::NonFinite { op: "Dropout::new" });
        }
        if !(0.0..1.0).contains(&p) {
            return Err(OjasError::OutOfRange {
                op: "Dropout::new",
                detail: format!("dropout probability {p} must be in [0, 1)"),
            });
        }
        Ok(Self {
            p,
            seed,
            stream: AtomicU64::new(stream),
        })
    }
}

impl Module for Dropout {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        if !exec.is_training() || self.p == 0.0 {
            return Ok(input);
        }
        let s = self.stream.fetch_add(1, Ordering::Relaxed);
        exec.dropout(&input, self.p, self.seed, s)
    }
}

/// Flatten all axes from `start_dim` onward into a single dimension.
#[derive(Clone, Copy, Debug)]
pub struct Flatten {
    pub start_dim: usize,
}

impl Default for Flatten {
    fn default() -> Self {
        Self { start_dim: 1 }
    }
}

impl Module for Flatten {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let shape = exec.shape_of(&input)?;
        if self.start_dim >= shape.len() {
            return Ok(input);
        }
        let mut out_shape = shape[..self.start_dim].to_vec();
        let flat = shape[self.start_dim..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Flatten::forward",
                detail: "flattened dimension overflows usize".to_string(),
            })?;
        out_shape.push(flat);
        exec.reshape(&input, &out_shape)
    }
}
