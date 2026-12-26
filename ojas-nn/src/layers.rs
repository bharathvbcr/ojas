//! Built-in composable neural network modules, each charging all parameter
//! and buffer allocations to an explicit [`Budget`] and initializing weights
//! deterministically from an explicit `(seed, name)` stream.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use ojas_autograd::{Tape, Var};
use ojas_core::step::AdapterMode;
use ojas_core::{stream_key, Backend, Budget, Conv2dParams, DType, OjasError, Tensor};

use crate::exec::{Eval, Executor};
use crate::module::{AnyModule, Module};
use crate::param::{ParamStore, Parameter};

/// Helper: scale a `randn_seeded` tensor in-place on the host by `std` before
/// registering it.
fn init_normal(
    shape: &[usize],
    std: f32,
    seed: u64,
    name: &str,
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    const OP: &str = "ojas_nn::init_normal";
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
    Ok(t)
}

/// Low-rank adapter (`scale * (x @ A^T) @ B^T`) attached to a [`Linear`] layer.
///
/// Shares an [`Arc<AtomicBool>`] toggle so a parent model can switch all
/// attached adapters between [`AdapterMode::Enabled`] and
/// [`AdapterMode::Disabled`] without cloning frozen base weights.
#[derive(Clone, Debug)]
pub struct LoraAdapter {
    /// Down-projection `[rank, in_features]`.
    pub a: Parameter,
    /// Up-projection `[out_features, rank]`, zero-initialized so the initial
    /// adapter delta is identically zero.
    pub b: Parameter,
    /// Adapter rank (`>= 1`).
    pub rank: usize,
    /// Scaling numerator (`alpha > 0`).
    pub alpha: f32,
    /// Effective scale `alpha / rank as f32`.
    pub scale: f32,
    enabled: Arc<AtomicBool>,
}

impl LoraAdapter {
    /// Whether this adapter branch is currently active during forward passes.
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Enable or disable this adapter branch.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    /// Set this adapter branch from an [`AdapterMode`].
    pub fn set_adapter_mode(&self, mode: AdapterMode) {
        self.set_enabled(matches!(mode, AdapterMode::Enabled));
    }
}

/// Affine layer `y = x @ W^T + b` (or `x @ W^T` when `bias` is `None`),
/// with an optional toggleable [`LoraAdapter`].
#[derive(Clone, Debug)]
pub struct Linear {
    /// Weight (`weight`).
    pub weight: Parameter,
    /// Bias (`bias`).
    pub bias: Option<Parameter>,
    lora: Option<LoraAdapter>,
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
        let w = init_normal(&[out_features, in_features], std, seed, &w_name, budget)?;
        let weight = store.register(w_name, w)?;
        let bias = if use_bias {
            let b_name = format!("{prefix}.bias");
            let b = Tensor::zeros(&[out_features], DType::F32, budget)?;
            Some(store.register(b_name, b)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            lora: None,
        })
    }

    /// Construct a `Linear` layer directly from already-registered parameters
    /// (used by checkpoint loaders to avoid allocating throwaway weights).
    pub(crate) fn from_params(weight: Parameter, bias: Option<Parameter>) -> Self {
        Self {
            weight,
            bias,
            lora: None,
        }
    }

    /// Borrow the attached [`LoraAdapter`], if any.
    pub fn lora(&self) -> Option<&LoraAdapter> {
        self.lora.as_ref()
    }

    /// Attach a trainable [`LoraAdapter`] to this linear projection without
    /// cloning its base `weight` or `bias`.
    ///
    /// Registers `{prefix}.lora_a.weight` (`[rank, in_features]`, initialized
    /// from `N(0, 1 / sqrt(in_features))`) and `{prefix}.lora_b.weight`
    /// (`[out_features, rank]`, initialized to zeros) in `store`.
    #[allow(clippy::too_many_arguments)]
    pub fn attach_lora(
        &mut self,
        prefix: &str,
        rank: usize,
        alpha: f32,
        seed: u64,
        enabled: Arc<AtomicBool>,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<(), OjasError> {
        const OP: &str = "Linear::attach_lora";
        if self.lora.is_some() {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("{prefix}: LoRA adapter is already attached"),
            });
        }
        if rank == 0 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("{prefix}: LoRA rank must be > 0"),
            });
        }
        if !(alpha.is_finite() && alpha > 0.0) {
            return Err(OjasError::OutOfRange {
                op: OP,
                detail: format!("{prefix}: LoRA alpha ({alpha}) must be finite and > 0"),
            });
        }
        let shape = self.weight.shape();
        let &[out_features, in_features] = shape.as_slice() else {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("{prefix}: expected 2D weight, got {shape:?}"),
            });
        };
        let a_name = format!("{prefix}.lora_a.weight");
        let b_name = format!("{prefix}.lora_b.weight");
        let std = (1.0f64 / (in_features as f64).sqrt()) as f32;
        let a_tensor = init_normal(&[rank, in_features], std, seed, &a_name, budget)?;
        let b_tensor = Tensor::zeros(&[out_features, rank], DType::F32, budget)?;
        let a = store.register(a_name, a_tensor)?;
        let b = store.register(b_name, b_tensor)?;
        let scale = (f64::from(alpha) / (rank as f64)) as f32;
        self.lora = Some(LoraAdapter {
            a,
            b,
            rank,
            alpha,
            scale,
            enabled,
        });
        Ok(())
    }
}

/// Pre-bound graph values for a [`Linear`] layer so it can execute inside
/// [`Executor::checkpoint`] without recording new tape leaves.
pub(crate) struct BoundLinear<V> {
    weight: V,
    bias: Option<V>,
    lora: Option<(V, V, f32)>,
}

impl Linear {
    /// Bind this layer's parameters (weight, optional bias, and active LoRA
    /// matrices) onto `exec` before entering a checkpointed segment.
    pub(crate) fn bind<E: Executor>(
        &self,
        exec: &mut E,
    ) -> Result<BoundLinear<E::Value>, OjasError> {
        let weight = exec.param(&self.weight)?;
        let bias = match &self.bias {
            Some(b) => Some(exec.param(b)?),
            None => None,
        };
        let lora = match &self.lora {
            Some(l) if l.is_enabled() => {
                let a = exec.param(&l.a)?;
                let b = exec.param(&l.b)?;
                Some((a, b, l.scale))
            }
            _ => None,
        };
        Ok(BoundLinear { weight, bias, lora })
    }

    /// Run this layer using pre-bound parameter values from [`Self::bind`].
    pub(crate) fn forward_bound<E: Executor>(
        exec: &mut E,
        bound: &BoundLinear<E::Value>,
        input: E::Value,
    ) -> Result<E::Value, OjasError> {
        let base = if let Some(ref bv) = bound.bias {
            exec.linear_bias(&input, &bound.weight, bv)?
        } else {
            exec.linear(&input, &bound.weight)?
        };
        if let Some((ref a, ref b, scale)) = bound.lora {
            let h = exec.linear(&input, a)?;
            let delta = exec.linear(&h, b)?;
            let scaled = exec.scale(&delta, scale)?;
            return exec.add(&base, &scaled);
        }
        Ok(base)
    }
}

impl Module for Linear {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let bound = self.bind(exec)?;
        Self::forward_bound(exec, &bound, input)
    }
}

/// Token / discrete index lookup table `[vocab_size, embed_dim]`.
#[derive(Clone, Debug)]
pub struct Embedding {
    /// Weight (`weight`).
    pub weight: Parameter,
}

impl Embedding {
    /// Creates a new instance.
    pub fn new(
        prefix: &str,
        vocab_size: usize,
        embed_dim: usize,
        seed: u64,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        if vocab_size == 0 || embed_dim == 0 {
            return Err(OjasError::Shape {
                op: "Embedding::new",
                detail: format!(
                    "vocab_size ({vocab_size}) and embed_dim ({embed_dim}) must be > 0"
                ),
            });
        }
        let w_name = format!("{prefix}.weight");
        let w = init_normal(&[vocab_size, embed_dim], 0.02, seed, &w_name, budget)?;
        let weight = store.register(w_name, w)?;
        Ok(Self { weight })
    }

    /// Look up `U32` token ids on any [`Executor`].
    pub fn forward_ids<E: Executor>(
        &self,
        exec: &mut E,
        ids: &Tensor,
    ) -> Result<E::Value, OjasError> {
        let table = exec.param(&self.weight)?;
        exec.embedding(&table, ids)
    }
}

/// Layer normalization over the last axis (`[dim]`).
#[derive(Clone, Debug)]
pub struct LayerNorm {
    /// Weight (`weight`).
    pub weight: Parameter,
    /// Bias (`bias`).
    pub bias: Parameter,
    /// Eps (`eps`).
    pub eps: f32,
}

impl LayerNorm {
    /// Creates a new instance.
    pub fn new(
        prefix: &str,
        dim: usize,
        eps: f32,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        if dim == 0 {
            return Err(OjasError::Shape {
                op: "LayerNorm::new",
                detail: "dim must be > 0".to_string(),
            });
        }
        let w = Tensor::ones(&[dim], DType::F32, budget)?;
        let b = Tensor::zeros(&[dim], DType::F32, budget)?;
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
    /// Weight (`weight`).
    pub weight: Parameter,
    /// Eps (`eps`).
    pub eps: f32,
}

impl RmsNorm {
    /// Creates a new instance.
    pub fn new(
        prefix: &str,
        dim: usize,
        eps: f32,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        if dim == 0 {
            return Err(OjasError::Shape {
                op: "RmsNorm::new",
                detail: "dim must be > 0".to_string(),
            });
        }
        let w = Tensor::ones(&[dim], DType::F32, budget)?;
        let weight = store.register(format!("{prefix}.weight"), w)?;
        Ok(Self { weight, eps })
    }
}

impl RmsNorm {
    /// Bind this normalization layer's weight onto `exec` before entering a
    /// checkpointed segment.
    pub(crate) fn bind<E: Executor>(&self, exec: &mut E) -> Result<E::Value, OjasError> {
        exec.param(&self.weight)
    }

    /// Run this normalization layer using a pre-bound weight from [`Self::bind`].
    pub(crate) fn forward_bound<E: Executor>(
        &self,
        exec: &mut E,
        weight: &E::Value,
        input: E::Value,
    ) -> Result<E::Value, OjasError> {
        exec.rms_norm(&input, weight, self.eps)
    }
}

impl Module for RmsNorm {
    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let w = self.bind(exec)?;
        self.forward_bound(exec, &w, input)
    }
}

/// 2D convolution over NCHW tensors `[N, C_in, H, W]`.
#[derive(Clone, Debug)]
pub struct Conv2d {
    /// Weight (`weight`).
    pub weight: Parameter,
    /// Bias (`bias`).
    pub bias: Option<Parameter>,
    /// Params (`params`).
    pub params: Conv2dParams,
}

impl Conv2d {
    #[allow(clippy::too_many_arguments)]
    /// Creates a new instance.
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
        let w = init_normal(
            &[out_channels, in_per_group, kernel_size[0], kernel_size[1]],
            std,
            seed,
            &w_name,
            budget,
        )?;
        let weight = store.register(w_name, w)?;
        let bias = if use_bias {
            let b_name = format!("{prefix}.bias");
            let b = Tensor::zeros(&[out_channels], DType::F32, budget)?;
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
#[derive(Debug)]
pub struct BatchNorm2d {
    /// Weight (`weight`).
    pub weight: Parameter,
    /// Bias (`bias`).
    pub bias: Parameter,
    /// Running mean (`running_mean`).
    pub running_mean: Parameter,
    /// Running var (`running_var`).
    pub running_var: Parameter,
    /// Momentum (`momentum`).
    pub momentum: f32,
    /// Eps (`eps`).
    pub eps: f32,
    training: AtomicBool,
}

impl Clone for BatchNorm2d {
    fn clone(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            bias: self.bias.clone(),
            running_mean: self.running_mean.clone(),
            running_var: self.running_var.clone(),
            momentum: self.momentum,
            eps: self.eps,
            training: AtomicBool::new(self.training.load(Ordering::Relaxed)),
        }
    }
}

impl BatchNorm2d {
    /// Creates a new instance.
    pub fn new(
        prefix: &str,
        num_features: usize,
        momentum: f32,
        eps: f32,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
        if num_features == 0 {
            return Err(OjasError::Shape {
                op: "BatchNorm2d::new",
                detail: "num_features must be > 0".to_string(),
            });
        }
        let weight = store.register(
            format!("{prefix}.weight"),
            Tensor::ones(&[num_features], DType::F32, budget)?,
        )?;
        let bias = store.register(
            format!("{prefix}.bias"),
            Tensor::zeros(&[num_features], DType::F32, budget)?,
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
            training: AtomicBool::new(true),
        })
    }

    /// Whether this layer's internal mode flag is set to training.
    pub fn is_training(&self) -> bool {
        self.training.load(Ordering::Relaxed)
    }
}

impl Module for BatchNorm2d {
    fn set_training(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }

    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        let w = exec.param(&self.weight)?;
        let b = exec.param(&self.bias)?;
        let training = exec.is_training() && self.is_training();
        exec.batch_norm2d(
            &input,
            &w,
            &b,
            &self.running_mean,
            &self.running_var,
            training,
            self.momentum,
            self.eps,
        )
    }
}

/// Group normalization over NCHW tensors `[N, C, H, W]`.
#[derive(Clone, Debug)]
pub struct GroupNorm {
    /// Weight (`weight`).
    pub weight: Parameter,
    /// Bias (`bias`).
    pub bias: Parameter,
    /// Num groups (`num_groups`).
    pub num_groups: usize,
    /// Eps (`eps`).
    pub eps: f32,
}

impl GroupNorm {
    /// Creates a new instance.
    pub fn new(
        prefix: &str,
        num_groups: usize,
        num_channels: usize,
        eps: f32,
        budget: &Budget,
        store: &mut ParamStore,
    ) -> Result<Self, OjasError> {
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
            Tensor::ones(&[num_channels], DType::F32, budget)?,
        )?;
        let bias = store.register(
            format!("{prefix}.bias"),
            Tensor::zeros(&[num_channels], DType::F32, budget)?,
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

/// Evaluation executor accepted by [`Sequential::forward_eval`]: implemented
/// for both owned [`Eval<B>`] and borrowed [`Eval<&B>`].
pub trait EvalSequential<B: Backend> {
    /// Place `input` on this evaluator's backend before running the sequence.
    fn place_input(&self, input: &Tensor) -> Result<Tensor, OjasError>;
    /// Run a single type-erased layer in evaluation mode.
    fn eval_layer(&mut self, layer: &dyn AnyModule<B>, input: Tensor) -> Result<Tensor, OjasError>;
}

impl<B: Backend> EvalSequential<B> for Eval<B> {
    fn place_input(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.place(input)
    }

    fn eval_layer(&mut self, layer: &dyn AnyModule<B>, input: Tensor) -> Result<Tensor, OjasError> {
        layer.forward_eval(self, input)
    }
}

impl<B: Backend> EvalSequential<B> for Eval<&B> {
    fn place_input(&self, input: &Tensor) -> Result<Tensor, OjasError> {
        self.place(input)
    }

    fn eval_layer(&mut self, layer: &dyn AnyModule<B>, input: Tensor) -> Result<Tensor, OjasError> {
        layer.forward_eval_ref(self, input)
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
    /// Creates a new instance.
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

    /// Executes or returns is empty.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Set training mode on all child layers in this sequence.
    pub fn set_training(&self, training: bool) {
        for layer in &self.layers {
            layer.set_training(training);
        }
    }

    /// Switch all child layers into training mode.
    pub fn train(&self) {
        self.set_training(true);
    }

    /// Switch all child layers into evaluation mode.
    pub fn eval(&self) {
        self.set_training(false);
    }

    /// Executes or returns forward tape.
    pub fn forward_tape(&self, tape: &mut Tape<B>, mut input: Var) -> Result<Var, OjasError> {
        for layer in &self.layers {
            input = layer.forward_tape(tape, input)?;
        }
        Ok(input)
    }

    /// Executes or returns forward eval.
    pub fn forward_eval<E: EvalSequential<B>>(
        &self,
        eval: &mut E,
        mut input: Tensor,
    ) -> Result<Tensor, OjasError> {
        input = eval.place_input(&input)?;
        for layer in &self.layers {
            input = eval.eval_layer(&**layer, input)?;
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

/// Deterministic seeded inverted dropout. Active on [`Tape`] when this
/// layer's training flag is `true`, identity in eval mode or on [`Eval`].
#[derive(Debug)]
pub struct Dropout {
    /// P (`p`).
    pub p: f32,
    /// Seed (`seed`).
    pub seed: u64,
    stream: AtomicU64,
    training: AtomicBool,
}

impl Dropout {
    /// Creates a new instance.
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
            training: AtomicBool::new(true),
        })
    }

    /// Whether this layer's internal mode flag is set to training.
    pub fn is_training(&self) -> bool {
        self.training.load(Ordering::Relaxed)
    }
}

impl Module for Dropout {
    fn set_training(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }

    fn forward<E: Executor>(&self, exec: &mut E, input: E::Value) -> Result<E::Value, OjasError> {
        if !(exec.is_training() && self.is_training()) || self.p == 0.0 {
            return Ok(input);
        }
        let s = self.stream.fetch_add(1, Ordering::Relaxed);
        exec.dropout(&input, self.p, self.seed, s)
    }
}

/// Flatten all axes from `start_dim` onward into a single dimension.
#[derive(Clone, Copy, Debug)]
pub struct Flatten {
    /// Start dim (`start_dim`).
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
