//! Dual-mode execution: [`Executor`] implemented by [`Tape`] (training) and
//! [`Eval`] (inference).

use ojas_autograd::{Tape, Var};
use ojas_core::{
    AttentionOpts, Backend, BackendId, Conv2dParams, ConvTranspose2dParams, OjasError, Tensor,
};

use crate::layers::Sequential;
use crate::param::{stage_or_apply, Parameter};

/// Eager inference executor over any [`Backend`]. Never records gradients.
pub struct Eval<B: Backend> {
    backend: B,
}

impl<B: Backend> Eval<B> {
    /// Creates a new instance.
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Executes or returns backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Executes or returns into backend.
    pub fn into_backend(self) -> B {
        self.backend
    }

    /// Place `tensor` onto `self.backend` if it is not already resident on
    /// `self.backend`; otherwise return a cheap handle clone.
    pub fn place(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        match (self.backend.id(), tensor.device()) {
            (BackendId::Cpu, None) => Ok(tensor.clone()),
            (id, Some(dev)) if id == dev => Ok(tensor.clone()),
            _ => self.backend.upload(tensor),
        }
    }

    /// Mean cross-entropy loss over `[rows, classes]` logits and `U32` targets.
    pub fn cross_entropy(
        &mut self,
        logits: &Tensor,
        targets: &Tensor,
        ignore: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        <Self as Executor>::cross_entropy(self, logits, targets, ignore)
    }

    /// Scalar `[1]` mean squared error loss.
    pub fn mse_loss(&mut self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        <Self as Executor>::mse_loss(self, pred, target)
    }

    /// Scalar `[1]` mean absolute error loss.
    pub fn l1_loss(&mut self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        <Self as Executor>::l1_loss(self, pred, target)
    }

    /// Scalar `[1]` Huber loss.
    pub fn huber_loss(
        &mut self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        <Self as Executor>::huber_loss(self, pred, target, delta)
    }

    /// Softmax over the last axis.
    pub fn softmax(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        <Self as Executor>::softmax(self, x)
    }

    /// Column index (`U32 [rows]`) of each row's maximum value in `F32 [rows, cols]`.
    pub fn argmax(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        <Self as Executor>::argmax(self, x)
    }
}

/// Op vocabulary shared between [`Tape`] (training) and [`Eval`] (inference).
///
/// Any [`crate::Module`] written against `Executor` runs identically in both
/// modes; under `Numerics::Exact`, forward outputs are bit-identical.
pub trait Executor {
    /// Public item.
    type Value: Clone;
    /// Public item.
    type Backend: Backend;

    /// `true` when executing in training mode (`Tape` default), `false` on
    /// [`Eval`] or inside [`Tape::with_eval_mode`].
    fn is_training(&self) -> bool;

    /// Reference to the underlying compute backend.
    fn backend(&self) -> &Self::Backend;

    /// Bind a [`Parameter`] into the computation graph.
    fn param(&mut self, param: &Parameter) -> Result<Self::Value, OjasError>;

    /// Bind an input or constant tensor into the computation graph (no gradient).
    fn constant(&mut self, tensor: Tensor) -> Result<Self::Value, OjasError>;

    /// Dispatch a [`Sequential`] container on this executor.
    fn forward_sequential(
        &mut self,
        seq: &Sequential<Self::Backend>,
        input: Self::Value,
    ) -> Result<Self::Value, OjasError>;

    /// Executes or returns linear.
    fn linear(&mut self, x: &Self::Value, weight: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns linear bias.
    fn linear_bias(
        &mut self,
        x: &Self::Value,
        weight: &Self::Value,
        bias: &Self::Value,
    ) -> Result<Self::Value, OjasError>;
    /// Executes or returns embedding.
    fn embedding(&mut self, table: &Self::Value, ids: &Tensor) -> Result<Self::Value, OjasError>;
    /// Executes or returns layer norm.
    fn layer_norm(
        &mut self,
        x: &Self::Value,
        weight: &Self::Value,
        bias: &Self::Value,
        eps: f32,
    ) -> Result<Self::Value, OjasError>;
    /// Executes or returns rms norm.
    fn rms_norm(
        &mut self,
        x: &Self::Value,
        weight: &Self::Value,
        eps: f32,
    ) -> Result<Self::Value, OjasError>;
    /// Executes or returns conv2d.
    fn conv2d(
        &mut self,
        x: &Self::Value,
        weight: &Self::Value,
        bias: Option<&Self::Value>,
        params: Conv2dParams,
    ) -> Result<Self::Value, OjasError>;
    #[allow(clippy::too_many_arguments)]
    /// Executes or returns batch norm2d.
    fn batch_norm2d(
        &mut self,
        x: &Self::Value,
        weight: &Self::Value,
        bias: &Self::Value,
        running_mean: &Parameter,
        running_var: &Parameter,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<Self::Value, OjasError>;
    /// Executes or returns group norm.
    fn group_norm(
        &mut self,
        x: &Self::Value,
        weight: &Self::Value,
        bias: &Self::Value,
        groups: usize,
        eps: f32,
    ) -> Result<Self::Value, OjasError>;

    /// Executes or returns relu.
    fn relu(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns silu.
    fn silu(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Fused SwiGLU activation: `silu(gate) * up`.
    fn swiglu(&mut self, gate: &Self::Value, up: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns gelu.
    fn gelu(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns sigmoid.
    fn sigmoid(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns tanh.
    fn tanh(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns dropout.
    fn dropout(
        &mut self,
        x: &Self::Value,
        p: f32,
        seed: u64,
        stream: u64,
    ) -> Result<Self::Value, OjasError>;

    /// Executes or returns add.
    fn add(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns sub.
    fn sub(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns mul.
    fn mul(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns div.
    fn div(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns pow.
    fn pow(&mut self, x: &Self::Value, exponent: f32) -> Result<Self::Value, OjasError>;
    /// Executes or returns sqrt.
    fn sqrt(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns exp.
    fn exp(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Executes or returns log.
    fn log(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Broadcast subtraction `a - b`.
    fn broadcast_sub(&mut self, a: &Self::Value, b: &Self::Value)
        -> Result<Self::Value, OjasError>;
    /// Broadcast division `a / b`.
    fn broadcast_div(&mut self, a: &Self::Value, b: &Self::Value)
        -> Result<Self::Value, OjasError>;
    /// Element-wise absolute value.
    fn abs(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Element-wise negation.
    fn neg(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Element-wise clamp to `[min, max]`.
    fn clamp(&mut self, x: &Self::Value, min: f32, max: f32) -> Result<Self::Value, OjasError>;
    /// Max reduction along `axis`.
    fn reduce_max(&mut self, x: &Self::Value, axis: usize) -> Result<Self::Value, OjasError>;
    /// Min reduction along `axis`.
    fn reduce_min(&mut self, x: &Self::Value, axis: usize) -> Result<Self::Value, OjasError>;
    /// Log-softmax along the last axis.
    fn log_softmax(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Matrix multiplication `a @ b`.
    fn matmul(&mut self, a: &Self::Value, b: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Binary cross-entropy loss on probabilities.
    fn bce_loss(
        &mut self,
        pred: &Self::Value,
        target: &Self::Value,
    ) -> Result<Self::Value, OjasError>;
    /// Binary cross-entropy loss with logits.
    fn bce_with_logits(
        &mut self,
        logits: &Self::Value,
        target: &Self::Value,
    ) -> Result<Self::Value, OjasError>;
    /// KL divergence loss.
    fn kl_div(
        &mut self,
        log_probs: &Self::Value,
        targets: &Self::Value,
    ) -> Result<Self::Value, OjasError>;
    /// Negative log-likelihood loss.
    fn nll_loss(
        &mut self,
        log_probs: &Self::Value,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Self::Value, OjasError>;
    /// Row-wise argmax returning `U32` indices.
    fn argmax(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Detach `x` from gradient tracking.
    fn detach(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;
    /// Reshape `x` to `shape`.
    fn reshape(&mut self, x: &Self::Value, shape: &[usize]) -> Result<Self::Value, OjasError>;
    /// Permute tensor axes according to `dims`.
    fn permute(&mut self, x: &Self::Value, dims: &[usize]) -> Result<Self::Value, OjasError>;
    /// Concatenate tensors along `axis`.
    fn concat(&mut self, inputs: &[&Self::Value], axis: usize) -> Result<Self::Value, OjasError>;
    /// Slice `x` along `axis` starting at `start` with length `len`.
    fn slice(
        &mut self,
        x: &Self::Value,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Self::Value, OjasError>;
    /// Sum reduction along `axis`.
    fn reduce_sum(&mut self, x: &Self::Value, axis: usize) -> Result<Self::Value, OjasError>;
    /// Mean reduction along `axis`.
    fn reduce_mean(&mut self, x: &Self::Value, axis: usize) -> Result<Self::Value, OjasError>;
    /// Broadcast addition `a + b`.
    fn broadcast_add(&mut self, a: &Self::Value, b: &Self::Value)
        -> Result<Self::Value, OjasError>;
    /// Broadcast multiplication `a * b`.
    fn broadcast_mul(&mut self, a: &Self::Value, b: &Self::Value)
        -> Result<Self::Value, OjasError>;
    /// Scale `x` by scalar `scale`.
    fn scale(&mut self, x: &Self::Value, scale: f32) -> Result<Self::Value, OjasError>;
    /// Softmax along the last axis.
    fn softmax(&mut self, x: &Self::Value) -> Result<Self::Value, OjasError>;

    /// Apply rotary positional embedding using `cos` and `sin` tables.
    fn rope(
        &mut self,
        x: &Self::Value,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Self::Value, OjasError>;
    /// Causal scaled dot-product attention with optional sliding `window`.
    fn causal_sdpa(
        &mut self,
        q: &Self::Value,
        k: &Self::Value,
        v: &Self::Value,
        window: Option<usize>,
    ) -> Result<Self::Value, OjasError>;
    /// General scaled dot-product attention.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        q: &Self::Value,
        k: &Self::Value,
        v: &Self::Value,
        bias: Option<&Self::Value>,
        key_lens: Option<&Tensor>,
        causal: bool,
        window: Option<usize>,
    ) -> Result<Self::Value, OjasError>;
    /// Packed multi-sequence scaled dot-product attention over `[1, H, T_total, D]`
    /// with strictly increasing segment boundaries `cu_seqlens` (`0..=T_total`).
    #[allow(clippy::too_many_arguments)]
    fn attention_packed(
        &mut self,
        q: &Self::Value,
        k: &Self::Value,
        v: &Self::Value,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        cu_seqlens: Vec<u32>,
    ) -> Result<Self::Value, OjasError>;
    /// Execute `body` as an activation-checkpointed segment when recording gradients,
    /// dropping intermediate values during forward and recomputing them during backward.
    fn checkpoint<F>(&mut self, body: F) -> Result<Vec<Self::Value>, OjasError>
    where
        F: FnOnce(&mut Self) -> Result<Vec<Self::Value>, OjasError>;

    /// 2D transposed convolution.
    fn conv_transpose2d(
        &mut self,
        x: &Self::Value,
        weight: &Self::Value,
        bias: Option<&Self::Value>,
        params: ConvTranspose2dParams,
    ) -> Result<Self::Value, OjasError>;
    /// 2D max pooling.
    fn max_pool2d(
        &mut self,
        x: &Self::Value,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Self::Value, OjasError>;
    /// 2D average pooling.
    fn avg_pool2d(
        &mut self,
        x: &Self::Value,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Self::Value, OjasError>;
    /// 2D bilinear interpolation.
    fn interpolate_bilinear(
        &mut self,
        x: &Self::Value,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Self::Value, OjasError>;

    /// Executes or returns shape of.
    fn shape_of(&self, x: &Self::Value) -> Result<Vec<usize>, OjasError>;

    /// Compute mean cross-entropy loss over class logits and integer targets.
    fn cross_entropy(
        &mut self,
        logits: &Self::Value,
        targets: &Tensor,
        ignore: Option<u32>,
    ) -> Result<Self::Value, OjasError>;

    /// Compute mean squared error loss between predictions and targets.
    fn mse_loss(
        &mut self,
        pred: &Self::Value,
        target: &Self::Value,
    ) -> Result<Self::Value, OjasError>;

    /// Compute mean absolute (L1) loss between predictions and targets.
    fn l1_loss(
        &mut self,
        pred: &Self::Value,
        target: &Self::Value,
    ) -> Result<Self::Value, OjasError>;

    /// Compute Huber (smooth L1) loss with threshold `delta`.
    fn huber_loss(
        &mut self,
        pred: &Self::Value,
        target: &Self::Value,
        delta: f32,
    ) -> Result<Self::Value, OjasError>;
}

impl<B: Backend> Executor for Tape<B> {
    type Value = Var;
    type Backend = B;

    fn is_training(&self) -> bool {
        Tape::is_training(self)
    }

    fn backend(&self) -> &B {
        Tape::backend(self)
    }

    fn param(&mut self, param: &Parameter) -> Result<Var, OjasError> {
        let tensor = param.tensor();
        if param.requires_grad() && self.is_grad_enabled() {
            let var = self.leaf(tensor)?;
            param.record_var(var);
            Ok(var)
        } else {
            self.frozen_leaf(tensor)
        }
    }

    fn constant(&mut self, tensor: Tensor) -> Result<Var, OjasError> {
        self.frozen_leaf(tensor)
    }

    fn forward_sequential(&mut self, seq: &Sequential<B>, input: Var) -> Result<Var, OjasError> {
        seq.forward_tape(self, input)
    }

    fn linear(&mut self, x: &Var, weight: &Var) -> Result<Var, OjasError> {
        Tape::linear(self, *x, *weight)
    }

    fn linear_bias(&mut self, x: &Var, weight: &Var, bias: &Var) -> Result<Var, OjasError> {
        Tape::linear_bias(self, *x, *weight, *bias)
    }

    fn embedding(&mut self, table: &Var, ids: &Tensor) -> Result<Var, OjasError> {
        Tape::embedding(self, *table, ids.clone())
    }

    fn layer_norm(
        &mut self,
        x: &Var,
        weight: &Var,
        bias: &Var,
        eps: f32,
    ) -> Result<Var, OjasError> {
        Tape::layer_norm(self, *x, *weight, *bias, eps)
    }

    fn rms_norm(&mut self, x: &Var, weight: &Var, eps: f32) -> Result<Var, OjasError> {
        Tape::rms_norm(self, *x, *weight, eps)
    }

    fn conv2d(
        &mut self,
        x: &Var,
        weight: &Var,
        bias: Option<&Var>,
        params: Conv2dParams,
    ) -> Result<Var, OjasError> {
        Tape::conv2d(self, *x, *weight, bias.copied(), params)
    }

    fn batch_norm2d(
        &mut self,
        x: &Var,
        weight: &Var,
        bias: &Var,
        running_mean: &Parameter,
        running_var: &Parameter,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<Var, OjasError> {
        let rm = running_mean.effective_tensor();
        let rv = running_var.effective_tensor();
        let effective_training = training && self.is_training();
        let (out, updated) = Tape::batch_norm2d(
            self,
            *x,
            *weight,
            *bias,
            &rm,
            &rv,
            effective_training,
            momentum,
            eps,
        )?;
        if let Some(stats) = updated {
            stage_or_apply(running_mean, stats.mean);
            stage_or_apply(running_var, stats.var);
        }
        Ok(out)
    }

    fn group_norm(
        &mut self,
        x: &Var,
        weight: &Var,
        bias: &Var,
        groups: usize,
        eps: f32,
    ) -> Result<Var, OjasError> {
        Tape::group_norm(self, *x, *weight, *bias, groups, eps)
    }

    fn relu(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::relu(self, *x)
    }

    fn silu(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::silu(self, *x)
    }

    fn swiglu(&mut self, gate: &Var, up: &Var) -> Result<Var, OjasError> {
        Tape::swiglu(self, *gate, *up)
    }

    fn gelu(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::gelu_erf(self, *x)
    }

    fn sigmoid(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::sigmoid(self, *x)
    }

    fn tanh(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::tanh(self, *x)
    }

    fn dropout(&mut self, x: &Var, p: f32, seed: u64, stream: u64) -> Result<Var, OjasError> {
        if !self.is_training() {
            return Ok(*x);
        }
        Tape::dropout(self, *x, p, seed, stream)
    }

    fn add(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::add(self, *a, *b)
    }

    fn sub(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::sub(self, *a, *b)
    }

    fn mul(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::mul(self, *a, *b)
    }

    fn div(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::div(self, *a, *b)
    }

    fn pow(&mut self, x: &Var, exponent: f32) -> Result<Var, OjasError> {
        Tape::pow(self, *x, exponent)
    }

    fn sqrt(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::sqrt(self, *x)
    }

    fn exp(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::exp(self, *x)
    }

    fn log(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::log(self, *x)
    }

    fn broadcast_sub(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::broadcast_sub(self, *a, *b)
    }

    fn broadcast_div(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::broadcast_div(self, *a, *b)
    }

    fn abs(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::abs(self, *x)
    }

    fn neg(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::neg(self, *x)
    }

    fn clamp(&mut self, x: &Var, min: f32, max: f32) -> Result<Var, OjasError> {
        Tape::clamp(self, *x, min, max)
    }

    fn reduce_max(&mut self, x: &Var, axis: usize) -> Result<Var, OjasError> {
        Tape::reduce_max(self, *x, axis)
    }

    fn reduce_min(&mut self, x: &Var, axis: usize) -> Result<Var, OjasError> {
        Tape::reduce_min(self, *x, axis)
    }

    fn log_softmax(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::log_softmax(self, *x)
    }

    fn matmul(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::matmul(self, *a, *b)
    }

    fn bce_loss(&mut self, pred: &Var, target: &Var) -> Result<Var, OjasError> {
        Tape::bce_loss(self, *pred, *target)
    }

    fn bce_with_logits(&mut self, logits: &Var, target: &Var) -> Result<Var, OjasError> {
        Tape::bce_with_logits(self, *logits, *target)
    }

    fn kl_div(&mut self, log_probs: &Var, targets: &Var) -> Result<Var, OjasError> {
        Tape::kl_div(self, *log_probs, *targets)
    }

    fn nll_loss(
        &mut self,
        log_probs: &Var,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Var, OjasError> {
        Tape::nll_loss(self, *log_probs, targets.clone(), ignore_index)
    }

    fn argmax(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::argmax(self, *x)
    }

    fn detach(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::detach(self, *x)
    }

    fn reshape(&mut self, x: &Var, shape: &[usize]) -> Result<Var, OjasError> {
        Tape::reshape(self, *x, shape)
    }

    fn permute(&mut self, x: &Var, dims: &[usize]) -> Result<Var, OjasError> {
        Tape::permute(self, *x, dims)
    }

    fn concat(&mut self, inputs: &[&Var], axis: usize) -> Result<Var, OjasError> {
        let vars: Vec<Var> = inputs.iter().map(|v| **v).collect();
        Tape::concat(self, &vars, axis)
    }

    fn slice(&mut self, x: &Var, axis: usize, start: usize, len: usize) -> Result<Var, OjasError> {
        Tape::slice(self, *x, axis, start, len)
    }

    fn reduce_sum(&mut self, x: &Var, axis: usize) -> Result<Var, OjasError> {
        Tape::reduce_sum(self, *x, axis)
    }

    fn reduce_mean(&mut self, x: &Var, axis: usize) -> Result<Var, OjasError> {
        Tape::reduce_mean(self, *x, axis)
    }

    fn broadcast_add(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::broadcast_add(self, *a, *b)
    }

    fn broadcast_mul(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::broadcast_mul(self, *a, *b)
    }

    fn scale(&mut self, x: &Var, scale: f32) -> Result<Var, OjasError> {
        Tape::scale(self, *x, scale)
    }

    fn softmax(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::softmax(self, *x)
    }

    fn rope(&mut self, x: &Var, cos: &Tensor, sin: &Tensor) -> Result<Var, OjasError> {
        Tape::rope(self, *x, cos.clone(), sin.clone())
    }

    fn causal_sdpa(
        &mut self,
        q: &Var,
        k: &Var,
        v: &Var,
        window: Option<usize>,
    ) -> Result<Var, OjasError> {
        Tape::causal_sdpa(self, *q, *k, *v, window)
    }

    fn attention(
        &mut self,
        q: &Var,
        k: &Var,
        v: &Var,
        bias: Option<&Var>,
        key_lens: Option<&Tensor>,
        causal: bool,
        window: Option<usize>,
    ) -> Result<Var, OjasError> {
        Tape::attention(
            self,
            *q,
            *k,
            *v,
            bias.copied(),
            key_lens.cloned(),
            causal,
            window,
        )
    }

    fn attention_packed(
        &mut self,
        q: &Var,
        k: &Var,
        v: &Var,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        cu_seqlens: Vec<u32>,
    ) -> Result<Var, OjasError> {
        Tape::attention_packed(self, *q, *k, *v, causal, window, scale, cu_seqlens)
    }

    fn checkpoint<F>(&mut self, body: F) -> Result<Vec<Var>, OjasError>
    where
        F: FnOnce(&mut Self) -> Result<Vec<Var>, OjasError>,
    {
        Tape::checkpoint(self, body)
    }

    fn conv_transpose2d(
        &mut self,
        x: &Var,
        weight: &Var,
        bias: Option<&Var>,
        params: ConvTranspose2dParams,
    ) -> Result<Var, OjasError> {
        Tape::conv_transpose2d(self, *x, *weight, bias.copied(), params)
    }

    fn max_pool2d(
        &mut self,
        x: &Var,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Var, OjasError> {
        Tape::max_pool2d(self, *x, kernel, stride)
    }

    fn avg_pool2d(
        &mut self,
        x: &Var,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Var, OjasError> {
        Tape::avg_pool2d(self, *x, kernel, stride)
    }

    fn interpolate_bilinear(
        &mut self,
        x: &Var,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Var, OjasError> {
        Tape::interpolate_bilinear(self, *x, out_size, align_corners)
    }

    fn shape_of(&self, x: &Var) -> Result<Vec<usize>, OjasError> {
        Ok(self.value(*x)?.shape().to_vec())
    }

    fn cross_entropy(
        &mut self,
        logits: &Var,
        targets: &Tensor,
        ignore: Option<u32>,
    ) -> Result<Var, OjasError> {
        Tape::cross_entropy(self, *logits, targets.clone(), ignore)
    }

    fn mse_loss(&mut self, pred: &Var, target: &Var) -> Result<Var, OjasError> {
        Tape::mse_loss(self, *pred, *target)
    }

    fn l1_loss(&mut self, pred: &Var, target: &Var) -> Result<Var, OjasError> {
        Tape::l1_loss(self, *pred, *target)
    }

    fn huber_loss(&mut self, pred: &Var, target: &Var, delta: f32) -> Result<Var, OjasError> {
        Tape::huber_loss(self, *pred, *target, delta)
    }
}

impl<B: Backend> Executor for Eval<B> {
    type Value = Tensor;
    type Backend = B;

    fn is_training(&self) -> bool {
        false
    }

    fn backend(&self) -> &B {
        &self.backend
    }

    fn param(&mut self, param: &Parameter) -> Result<Tensor, OjasError> {
        param.with_tensor(|t| self.place(t))
    }

    fn constant(&mut self, tensor: Tensor) -> Result<Tensor, OjasError> {
        self.place(&tensor)
    }

    fn forward_sequential(
        &mut self,
        seq: &Sequential<B>,
        input: Tensor,
    ) -> Result<Tensor, OjasError> {
        seq.forward_eval(self, input)
    }

    fn linear(&mut self, x: &Tensor, weight: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        let weight = self.place(weight)?;
        self.backend.linear_forward(&x, &weight)
    }

    fn linear_bias(
        &mut self,
        x: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        let weight = self.place(weight)?;
        let bias = self.place(bias)?;
        self.backend.linear_bias_forward(&x, &weight, &bias)
    }

    fn embedding(&mut self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
        let table = self.place(table)?;
        let ids = self.place(ids)?;
        self.backend.embedding_forward(&table, &ids)
    }

    fn layer_norm(
        &mut self,
        x: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        let weight = self.place(weight)?;
        let bias = self.place(bias)?;
        self.backend.layer_norm_forward(&x, &weight, &bias, eps)
    }

    fn rms_norm(&mut self, x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        let weight = self.place(weight)?;
        self.backend.rms_norm_forward(&x, &weight, eps)
    }

    fn conv2d(
        &mut self,
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: Conv2dParams,
    ) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        let weight = self.place(weight)?;
        let bias = bias.map(|b| self.place(b)).transpose()?;
        self.backend
            .conv2d_forward(&x, &weight, bias.as_ref(), params)
    }

    fn batch_norm2d(
        &mut self,
        x: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        running_mean: &Parameter,
        running_var: &Parameter,
        _training: bool,
        _momentum: f32,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        let weight = self.place(weight)?;
        let bias = self.place(bias)?;
        let rm = running_mean.with_tensor(|t| self.place(t))?;
        let rv = running_var.with_tensor(|t| self.place(t))?;
        let out = self
            .backend
            .batch_norm_forward(&x, &weight, &bias, &rm, &rv, false, 0.0, eps)?;
        Ok(out.output)
    }

    fn group_norm(
        &mut self,
        x: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        groups: usize,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        let weight = self.place(weight)?;
        let bias = self.place(bias)?;
        self.backend
            .group_norm_forward(&x, &weight, &bias, groups, eps)
    }

    fn relu(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.relu_forward(&x)
    }

    fn silu(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.silu_forward(&x)
    }

    fn swiglu(&mut self, gate: &Tensor, up: &Tensor) -> Result<Tensor, OjasError> {
        let gate = self.place(gate)?;
        let up = self.place(up)?;
        self.backend.swiglu_forward(&gate, &up)
    }

    fn gelu(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.gelu_erf_forward(&x)
    }

    fn sigmoid(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.sigmoid_forward(&x)
    }

    fn tanh(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.tanh_forward(&x)
    }

    fn dropout(
        &mut self,
        x: &Tensor,
        _p: f32,
        _seed: u64,
        _stream: u64,
    ) -> Result<Tensor, OjasError> {
        // Dropout is identity in eval mode.
        self.place(x)
    }

    fn add(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let a = self.place(a)?;
        let b = self.place(b)?;
        self.backend.residual_add_forward(&a, &b)
    }

    fn sub(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let a = self.place(a)?;
        let b = self.place(b)?;
        self.backend.sub_forward(&a, &b)
    }

    fn mul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let a = self.place(a)?;
        let b = self.place(b)?;
        self.backend.mul_forward(&a, &b)
    }

    fn div(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        let a = self.place(a)?;
        let b = self.place(b)?;
        self.backend.div_forward(&a, &b)
    }

    fn pow(&mut self, x: &Tensor, exponent: f32) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.pow_forward(&x, exponent)
    }

    fn sqrt(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.sqrt_forward(&x)
    }

    fn exp(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.exp_forward(&x)
    }

    fn log(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        let x = self.place(x)?;
        self.backend.log_forward(&x)
    }

    fn broadcast_sub(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.broadcast_sub_forward(a, b)
    }

    fn broadcast_div(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.broadcast_div_forward(a, b)
    }

    fn abs(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.abs_forward(x)
    }

    fn neg(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.neg_forward(x)
    }

    fn clamp(&mut self, x: &Tensor, min: f32, max: f32) -> Result<Tensor, OjasError> {
        self.backend.clamp_forward(x, min, max)
    }

    fn reduce_max(&mut self, x: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.backend.reduce_max(x, axis)
    }

    fn reduce_min(&mut self, x: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.backend.reduce_min(x, axis)
    }

    fn log_softmax(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.log_softmax_forward(x)
    }

    fn matmul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.matmul_forward(a, b)
    }

    fn bce_loss(&mut self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.bce_loss_forward(pred, target)
    }

    fn bce_with_logits(&mut self, logits: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.bce_with_logits_forward(logits, target)
    }

    fn kl_div(&mut self, log_probs: &Tensor, targets: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.kl_div_forward(log_probs, targets)
    }

    fn nll_loss(
        &mut self,
        log_probs: &Tensor,
        targets: &Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let targets = self.place(targets)?;
        self.backend
            .nll_loss_forward(log_probs, &targets, ignore_index)
    }

    fn argmax(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.argmax_rows(x)
    }

    fn detach(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        Ok(x.clone())
    }

    fn reshape(&mut self, x: &Tensor, shape: &[usize]) -> Result<Tensor, OjasError> {
        self.place(x)?.reshape(shape)
    }

    fn permute(&mut self, x: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        self.backend.permute(x, dims)
    }

    fn concat(&mut self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        self.backend.concat(inputs, axis)
    }

    fn slice(
        &mut self,
        x: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        self.backend.slice(x, axis, start, len)
    }

    fn reduce_sum(&mut self, x: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.backend.reduce_sum(x, axis)
    }

    fn reduce_mean(&mut self, x: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.backend.reduce_mean(x, axis)
    }

    fn broadcast_add(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.broadcast_add_forward(a, b)
    }

    fn broadcast_mul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.broadcast_mul_forward(a, b)
    }

    fn scale(&mut self, x: &Tensor, scale: f32) -> Result<Tensor, OjasError> {
        self.backend.scale_forward(x, scale)
    }

    fn softmax(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.softmax_forward(x)
    }

    fn rope(&mut self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor, OjasError> {
        let cos = self.place(cos)?;
        let sin = self.place(sin)?;
        self.backend.rope_half_split_forward(x, &cos, &sin)
    }

    fn causal_sdpa(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        Ok(self.backend.causal_sdpa_forward(q, k, v, window)?.0)
    }

    fn attention(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        bias: Option<&Tensor>,
        key_lens: Option<&Tensor>,
        causal: bool,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let key_lens = key_lens.map(|t| self.place(t)).transpose()?;
        self.backend.attention_forward(
            q,
            k,
            v,
            AttentionOpts {
                causal,
                window,
                bias,
                mask: None,
                key_lens: key_lens.as_ref(),
                scale: None,
                radius: None,
                cu_seqlens: None,
                allow_neg_inf_bias: false,
            },
        )
    }

    fn attention_packed(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        cu_seqlens: Vec<u32>,
    ) -> Result<Tensor, OjasError> {
        self.backend.attention_forward(
            q,
            k,
            v,
            AttentionOpts {
                causal,
                window,
                bias: None,
                mask: None,
                key_lens: None,
                scale,
                radius: None,
                cu_seqlens: Some(&cu_seqlens),
                allow_neg_inf_bias: false,
            },
        )
    }

    fn checkpoint<F>(&mut self, body: F) -> Result<Vec<Tensor>, OjasError>
    where
        F: FnOnce(&mut Self) -> Result<Vec<Tensor>, OjasError>,
    {
        body(self)
    }

    fn conv_transpose2d(
        &mut self,
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        params: ConvTranspose2dParams,
    ) -> Result<Tensor, OjasError> {
        self.backend
            .conv_transpose2d_forward(x, weight, bias, params)
    }

    fn max_pool2d(
        &mut self,
        x: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.backend.max_pool2d_forward(x, kernel, stride)
    }

    fn avg_pool2d(
        &mut self,
        x: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.backend.avg_pool2d_forward(x, kernel, stride)
    }

    fn interpolate_bilinear(
        &mut self,
        x: &Tensor,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Tensor, OjasError> {
        self.backend
            .interpolate_bilinear_forward(x, out_size, align_corners)
    }

    fn shape_of(&self, x: &Tensor) -> Result<Vec<usize>, OjasError> {
        Ok(x.shape().to_vec())
    }

    fn cross_entropy(
        &mut self,
        logits: &Tensor,
        targets: &Tensor,
        ignore: Option<u32>,
    ) -> Result<Tensor, OjasError> {
        let targets = self.place(targets)?;
        self.backend
            .cross_entropy_mean_forward(logits, &targets, ignore)
    }

    fn mse_loss(&mut self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.mse_loss_forward(pred, target)
    }

    fn l1_loss(&mut self, pred: &Tensor, target: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.l1_loss_forward(pred, target)
    }

    fn huber_loss(
        &mut self,
        pred: &Tensor,
        target: &Tensor,
        delta: f32,
    ) -> Result<Tensor, OjasError> {
        self.backend.huber_loss_forward(pred, target, delta)
    }
}
