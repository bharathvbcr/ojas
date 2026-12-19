//! Reverse-mode tape. Each node stores the forward inputs and calls the
//! matching backward on `B`. The default backend is [`CpuBackend`].
//!
//! On a backend whose id is not [`BackendId::Cpu`], every tensor handed to
//! the tape is uploaded once and every value, seed and gradient stays where
//! that backend computes. Backward reads nothing back to the host.
//!
//! [`Tape::checkpoint`] keeps a segment's records but not its values, and the
//! backward walk recomputes them from those records (activation
//! checkpointing).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use ojas_core::{
    checked_product, inverse_permutation, permute_output_shape, AffineGrad, AttentionOpts,
    AutocastMode, Backend, BackendId, Budget, CeChunk, CeGrads, Conv2dParams, ConvGrad,
    ConvTranspose2dParams, GdnInputs, OjasError, OpRegistry, OpSpec, PlacedAffine, RunningStats,
    Tensor,
};
use ojas_cpu::CpuBackend;

/// User-defined or bridged differentiable operation recorded onto a [`Tape`].
///
/// Both user custom autograd functions and bridged vendor [`OpRegistry`] ops
/// implement this trait so they participate uniformly in forward recording,
/// activation checkpoint replay, and reverse-mode VJP propagation (including
/// tensor-seeded [`Tape::backward_with_grad`]).
pub trait CustomOp: Send + Sync {
    /// Human-readable operation name reported in errors and diagnostics.
    fn name(&self) -> &'static str;

    /// Compute the forward output tensor and any saved tensors required by
    /// [`CustomOp::backward`].
    fn forward(&self, inputs: &[Tensor]) -> Result<(Tensor, Vec<Tensor>), OjasError>;

    /// Compute the vector-Jacobian product for each input given `saved` (from
    /// [`CustomOp::forward`]) and upstream `grad_output`.
    ///
    /// The returned vector must have the same length as the `inputs` slice
    /// passed to `forward`; entries may be `None` for non-differentiable or
    /// unused inputs.
    fn backward(
        &self,
        saved: &[Tensor],
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError>;
}

/// Backward callback signature for [`BridgedOp`].
pub type BridgedBackwardFn = dyn Fn(
        &OpRegistry,
        BackendId,
        &Budget,
        &[Tensor],
        &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError>
    + Send
    + Sync;

/// Differentiable [`CustomOp`] adapter that dispatches its forward pass through
/// an [`OpRegistry`] vendor bridge and computes its VJP with a caller-provided
/// backward function.
pub struct BridgedOp {
    registry: Arc<OpRegistry>,
    backend_id: BackendId,
    budget: Budget,
    spec: OpSpec,
    backward_fn: Box<BridgedBackwardFn>,
}

impl BridgedOp {
    /// Create a differentiable bridged op executing `spec` on `backend_id` via `registry`.
    pub fn new<F>(
        registry: Arc<OpRegistry>,
        backend_id: BackendId,
        budget: Budget,
        spec: OpSpec,
        backward_fn: F,
    ) -> Self
    where
        F: Fn(
                &OpRegistry,
                BackendId,
                &Budget,
                &[Tensor],
                &Tensor,
            ) -> Result<Vec<Option<Tensor>>, OjasError>
            + Send
            + Sync
            + 'static,
    {
        Self {
            registry,
            backend_id,
            budget,
            spec,
            backward_fn: Box::new(backward_fn),
        }
    }
}

impl CustomOp for BridgedOp {
    fn name(&self) -> &'static str {
        self.spec.name()
    }

    fn forward(&self, inputs: &[Tensor]) -> Result<(Tensor, Vec<Tensor>), OjasError> {
        let out = self
            .registry
            .dispatch(self.backend_id, &self.budget, &self.spec, inputs)?;
        let primary = out
            .outputs
            .first()
            .cloned()
            .ok_or_else(|| OjasError::Backend {
                id: self.backend_id,
                detail: format!("{}: vendor bridge returned no outputs", self.spec.name()),
            })?;
        // Save inputs followed by all bridge outputs so backward can inspect either.
        let mut saved = Vec::with_capacity(inputs.len() + out.outputs.len());
        saved.extend_from_slice(inputs);
        saved.extend(out.outputs);
        Ok((primary, saved))
    }

    fn backward(
        &self,
        saved: &[Tensor],
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        (self.backward_fn)(
            &self.registry,
            self.backend_id,
            &self.budget,
            saved,
            grad_output,
        )
    }
}

static NEXT_TAPE_ID: AtomicU64 = AtomicU64::new(1);

/// Generational handle to a value on a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var {
    index: usize,
    tape_id: u64,
    generation: u64,
}

impl Var {
    /// Raw slot index of this variable on its tape.
    pub fn index(self) -> usize {
        self.index
    }

    /// Unique identifier of the [`Tape`] that created this variable.
    pub fn tape_id(self) -> u64 {
        self.tape_id
    }

    /// Tape generation when this variable was recorded.
    pub fn generation(self) -> u64 {
        self.generation
    }
}

/// Outcome of querying a variable's gradient on a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grad<T> {
    /// A gradient was computed and is present.
    Present(T),
    /// The variable is a frozen leaf (or view of one) and never receives a gradient.
    Frozen,
    /// The gradient was already moved out via [`Tape::take_grad`].
    Taken,
    /// No gradient has been computed for this variable (backward has not run, failed,
    /// gradients were cleared, or the variable is not a leaf reached by the backward pass).
    NotComputed,
}

impl<T> Grad<T> {
    /// Returns `Some(grad)` if `self` is [`Grad::Present`], or `None` otherwise.
    pub fn present(self) -> Option<T> {
        match self {
            Self::Present(grad) => Some(grad),
            Self::Frozen | Self::Taken | Self::NotComputed => None,
        }
    }
}

/// Result of a [`CustomFunction::forward`] call: the primary output tensor and
/// any tensors saved for the backward pass.
///
/// Saved tensors are dropped when a [`Tape::checkpoint`] segment finishes
/// recording and recomputed on replay by re-running [`CustomFunction::forward`].
#[derive(Clone, Debug)]
pub struct CustomForwardOutput {
    /// Primary output tensor recorded on the tape.
    pub output: Tensor,
    /// Tensors saved for [`CustomFunction::backward`].
    pub saved: Vec<Tensor>,
}

/// User-defined differentiable operation recorded on a [`Tape`] via
/// [`Tape::custom_op`].
///
/// Implementations must be `Send + Sync` so tape records can be cloned and
/// replayed across [`Tape::checkpoint`] segments. All tensor allocations inside
/// [`Self::forward`] and [`Self::backward`] should go through `backend` (and
/// its [`ojas_core::Budget`]) so memory accounting remains exact.
///
/// Higher-order differentiation (recording a backward pass onto another tape)
/// is out of scope.
pub trait CustomFunction: Send + Sync {
    /// Stable operation name used in diagnostics and error messages.
    fn name(&self) -> &'static str;

    /// Compute the forward output and any tensors to save for [`Self::backward`].
    fn forward(
        &self,
        backend: &dyn Backend,
        inputs: &[Tensor],
    ) -> Result<CustomForwardOutput, OjasError>;

    /// Compute vector-Jacobian products for each forward input given the saved
    /// tensors and upstream `grad_output`.
    ///
    /// The returned `Vec` must have the same length as the forward `inputs`
    /// slice. `None` indicates that no gradient flows to that input; `Some(g)`
    /// is accumulated into the corresponding input variable (or dropped if that
    /// input is frozen on the tape).
    fn backward(
        &self,
        backend: &dyn Backend,
        saved: &[Tensor],
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError>;

    /// Optional expected number of tensors returned in
    /// [`CustomForwardOutput::saved`].
    ///
    /// When `Some(n)`, [`Tape`] validates `saved.len() == n` after every
    /// forward and checkpoint replay. Defaults to `None` (unchecked count).
    fn saved_tensor_count(&self) -> Option<usize> {
        None
    }
}

/// A fused cross-entropy's seed-1 `(input, weight)` gradients, each `None`
/// when it was not asked for.
type CeGradPair = (Option<Tensor>, Option<Tensor>);

/// Options controlling [`Tape::backward_with_grad_opts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackwardOptions {
    /// When `true`, record the backward pass itself as differentiable operations
    /// on the [`Tape`], storing each leaf's gradient [`Var`] for retrieval via
    /// [`Tape::grad_var`] so higher-order derivatives (Hessian-vector products,
    /// gradient penalties) can be differentiated again.
    pub create_graph: bool,
}

/// Open, user-extensible differentiable operation that can be recorded onto a
/// [`Tape`] via [`Tape::apply_function`].
pub trait AutogradFunction<B: Backend>: Send + Sync {
    /// Static operation name used for diagnostics and error reporting.
    fn name(&self) -> &'static str;

    /// Forward computation on `backend`.
    fn forward(&self, backend: &B, inputs: &[&Tensor]) -> Result<Tensor, OjasError>;

    /// First-order reverse-mode VJP: return one optional gradient per input.
    fn backward(
        &self,
        backend: &B,
        inputs: &[&Tensor],
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError>;

    /// Higher-order reverse-mode VJP (`create_graph = true`): record
    /// differentiable backward operations onto `tape`, returning one optional
    /// gradient [`Var`] per input.
    fn backward_graph(
        &self,
        _tape: &mut Tape<B>,
        _inputs: &[Var],
        _output: Var,
        _grad_output: Var,
    ) -> Result<Vec<Option<Var>>, OjasError> {
        Err(OjasError::Unsupported {
            op: self.name(),
            detail: "custom AutogradFunction does not implement backward_graph for create_graph"
                .to_string(),
        })
    }
}

/// Cloneable wrapper around `Arc<dyn AutogradFunction<B>>` that does not
/// require `B: Clone`.
struct CustomFn<B: Backend>(Arc<dyn AutogradFunction<B>>);

impl<B: Backend> Clone for CustomFn<B> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

/// One recorded op: its input indices and whatever its backward needs.
///
/// [`Tape::run_op`] computes a record's value from its inputs, so the same
/// record is both how an op is first recorded and how a checkpointed
/// segment is recomputed. Tensors a forward returns beside its value
/// (`lse`, `scales`, `checkpoints`, `grads`) are `None` until it runs; a
/// checkpointed segment keeps its records with them dropped.
enum Rec<B: Backend> {
    Leaf,
    /// A leaf that takes no gradient ([`Tape::frozen_leaf`]).
    Frozen,
    /// Stop-gradient view of `src` ([`Tape::detach`]): shares `src`'s tensor
    /// storage without copying, takes no gradient, and blocks backward flow
    /// into `src`. Unlike [`Rec::Frozen`], it can be recomputed inside a
    /// [`Tape::checkpoint`] body.
    Detach {
        src: usize,
    },
    Embed {
        table: usize,
        ids: Tensor,
    },
    Linear {
        x: usize,
        w: usize,
    },
    /// `base + x @ w^T` ([`Tape::linear_acc`]): the value [`Rec::Linear`] of `x` and `w` followed
    /// by [`Rec::Add`] of `base` and that product gives, and the backward those two records make,
    /// with no product node between them.
    LinearAcc {
        base: usize,
        x: usize,
        w: usize,
    },
    /// `x @ dequant(q)^T` over a frozen, resident affine-quantised weight
    /// ([`Tape::linear_q`]). The record holds `q` (three shared tensors, the
    /// precedent being `Rope`'s tables); the dequantised `[out, in]` bf16
    /// weight is a transient of the forward and of the backward, never a
    /// value on the tape. There is no weight gradient: the weight is frozen.
    LinearQ {
        x: usize,
        q: PlacedAffine,
    },
    Rms {
        x: usize,
        w: usize,
        eps: f32,
    },
    Rope {
        x: usize,
        cos: Tensor,
        sin: Tensor,
    },
    /// `out` is this node: its value is the forward output the backward
    /// reads, next to the row log-sum-exp `lse` the forward returned.
    Sdpa {
        q: usize,
        k: usize,
        v: usize,
        out: usize,
        lse: Option<Tensor>,
        window: Option<usize>,
    },
    /// General attention ([`ojas_core::BackendModule::attention_forward_saving`]): `bias` is
    /// a differentiable input, `key_lens` a constant. `out` and `lse` are as
    /// [`Rec::Sdpa`]'s.
    Attn {
        q: usize,
        k: usize,
        v: usize,
        bias: Option<usize>,
        key_lens: Option<Tensor>,
        /// [`AttentionOpts::mask`]: optional rank-4 `DType::Bool` visibility mask.
        mask: Option<Tensor>,
        out: usize,
        lse: Option<Tensor>,
        causal: bool,
        window: Option<usize>,
        /// [`AttentionOpts::scale`]: `None` is `1 / sqrt(D)`.
        scale: Option<f32>,
        /// [`AttentionOpts::radius`]: a symmetric band, bidirectional only.
        radius: Option<usize>,
        /// [`AttentionOpts::cu_seqlens`]: packed segment boundaries.
        cu_seqlens: Option<Vec<u32>>,
        /// [`AttentionOpts::allow_neg_inf_bias`]: permit `-inf` bias masking.
        allow_neg_inf_bias: bool,
    },
    Gate {
        x: usize,
        w: usize,
        b: usize,
        attn: usize,
        /// Per-head sigmoid kept by a Fast forward. Exact stores nothing and
        /// recomputes the logits.
        scales: Option<Tensor>,
    },
    Vres {
        v: usize,
        v0: usize,
        lambda: usize,
    },
    /// The gated delta rule from a zero initial state. `checkpoints` is the
    /// state every 64 tokens that the forward returned, kept where the
    /// backend computes; the backward recomputes each chunk from it.
    Gdn {
        q: usize,
        k: usize,
        v: usize,
        g: usize,
        beta: usize,
        checkpoints: Option<Tensor>,
        cu_seqlens: Option<Vec<u32>>,
    },
    Silu {
        x: usize,
    },
    Swiglu {
        gate: usize,
        up: usize,
    },
    Sigmoid {
        x: usize,
    },
    /// The gated delta rule's log decay of `a` with per-head `a_log` and
    /// `dt_bias`.
    GdnDecay {
        a: usize,
        a_log: usize,
        dt_bias: usize,
    },
    /// Depthwise causal conv + SiLU from a zero state (reset at each segment
    /// boundary when `cu_seqlens` is `Some`).
    Conv1d {
        x: usize,
        w: usize,
        cu_seqlens: Option<Vec<u32>>,
    },
    /// Gated RMSNorm of `x` with gate `z` and weight `w`.
    GatedRms {
        x: usize,
        z: usize,
        w: usize,
        eps: f32,
    },
    /// Partial RoPE: the leading `cos.shape()[1]` values of each head turn.
    RopePartial {
        x: usize,
        cos: Tensor,
        sin: Tensor,
    },
    Mul {
        a: usize,
        b: usize,
    },
    Add {
        x: usize,
        y: usize,
    },
    /// 2D convolution of `x` by `w`, plus `b` when there is one.
    Conv2d {
        x: usize,
        w: usize,
        b: Option<usize>,
        params: Conv2dParams,
    },
    /// Transposed 2D convolution of `x` by `w`, plus `b` when there is one.
    ConvTranspose2d {
        x: usize,
        w: usize,
        b: Option<usize>,
        params: ConvTranspose2dParams,
    },
    MaxPool2d {
        x: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
    },
    /// Average pooling of `x` `[N, C, H, W]`.
    AvgPool2d {
        x: usize,
        kernel: [usize; 2],
        stride: [usize; 2],
    },
    /// BatchNorm2d of `x` `[N, C, H, W]` with weight `w` and bias `b` `[C]`.
    /// The running statistics are buffers, not nodes: the record owns the
    /// two input tensors (as `Rope` owns its tables) and no gradient flows to
    /// them. `saved` is the `(mean, invstd)` the forward normalised with,
    /// which the backward reads; `updated` is the training forward's new
    /// running statistics, which [`Tape::batch_norm2d`] takes out of the record
    /// and hands to the caller, so the tape never pins them. Both are `None`
    /// until the forward runs, and a checkpointed segment drops them with the
    /// rest of what a replay computes again.
    BatchNorm2d {
        x: usize,
        w: usize,
        b: usize,
        running_mean: Tensor,
        running_var: Tensor,
        training: bool,
        momentum: f32,
        eps: f32,
        saved: Option<(Tensor, Tensor)>,
        updated: Option<RunningStats>,
    },
    /// LayerNorm of `x` over the last axis with weight `w` and bias `b`.
    LayerNorm {
        x: usize,
        w: usize,
        b: usize,
        eps: f32,
    },
    /// LayerNorm of `x` across the channel axis of `[N, C, ...]`.
    ChannelLayerNorm {
        x: usize,
        w: usize,
        b: usize,
        eps: f32,
    },
    /// The exact (erf) GELU.
    Gelu {
        x: usize,
    },
    /// `x @ w^T + b`.
    LinearBias {
        x: usize,
        w: usize,
        b: usize,
    },
    /// `a + b` with numpy broadcasting.
    BroadcastAdd {
        a: usize,
        b: usize,
    },
    /// `a * b` with numpy broadcasting.
    BroadcastMul {
        a: usize,
        b: usize,
    },
    /// `x * scale` for a constant `scale`.
    Scale {
        x: usize,
        scale: f32,
    },
    /// Softmax of `x` over the last axis. `out` is this node: its value is
    /// the forward output the backward reads.
    Softmax {
        x: usize,
        out: usize,
    },
    Ce {
        logits: usize,
        targets: Tensor,
        ignore: Option<u32>,
    },
    /// Fused `linear` → `cross_entropy` (`ojas_core::BackendModule::linear_cross_entropy_mean`).
    /// `grads` holds the seed-1 `(input, weight)` gradients from the forward
    /// call, each `None` when its operand is frozen ([`Tape::fused_ce`]).
    /// Backward moves them out, so the leaf gradient it produces is not
    /// shared with this record; a later backward over the same node
    /// recomputes them through the backend from `targets`, `ignore` and
    /// `chunk`.
    LinearCe {
        x: usize,
        w: usize,
        targets: Tensor,
        ignore: Option<u32>,
        chunk: CeChunk,
        grads: Option<CeGradPair>,
    },
    /// `src` viewed as `shape`; the gradient is viewed as `src_shape` on the
    /// way back.
    Reshape {
        src: usize,
        src_shape: Vec<usize>,
        shape: Vec<usize>,
    },
    /// `src` permuted by `inverse_permutation(inverse)`; the gradient is
    /// permuted by `inverse` on the way back.
    Permute {
        src: usize,
        inverse: Vec<usize>,
    },
    /// Output `part` of checkpointed segment `seg` ([`Tape::checkpoint`]).
    /// Its value is the segment's output; nothing inside the segment is
    /// kept. Part 0 has the lowest index of the segment's outputs, so when
    /// the walk reaches it every output's gradient is final and the segment
    /// is recomputed and backpropagated.
    Checkpoint {
        seg: usize,
        part: usize,
    },
    Sub {
        a: usize,
        b: usize,
    },
    Div {
        a: usize,
        b: usize,
    },
    Pow {
        x: usize,
        exponent: f32,
    },
    Sqrt {
        x: usize,
        out: usize,
    },
    Exp {
        x: usize,
        out: usize,
    },
    Log {
        x: usize,
    },
    Softplus {
        x: usize,
    },
    SequenceLogProbs {
        logits: usize,
        targets: Tensor,
        ignore: Option<u32>,
    },
    Dropout {
        x: usize,
        p: f32,
        seed: u64,
        stream: u64,
        mask: Option<Tensor>,
    },
    MseLoss {
        pred: usize,
        target: usize,
    },
    L1Loss {
        pred: usize,
        target: usize,
    },
    HuberLoss {
        pred: usize,
        target: usize,
        delta: f32,
    },
    BroadcastSub {
        a: usize,
        b: usize,
    },
    BroadcastDiv {
        a: usize,
        b: usize,
    },
    Abs {
        x: usize,
    },
    Neg {
        x: usize,
    },
    Clamp {
        x: usize,
        min: f32,
        max: f32,
    },
    ReduceMax {
        x: usize,
        axis: usize,
    },
    ReduceMin {
        x: usize,
        axis: usize,
    },
    LogSoftmax {
        x: usize,
        out: usize,
    },
    Matmul {
        a: usize,
        b: usize,
    },
    BceLoss {
        pred: usize,
        target: usize,
    },
    BceLossWithOpts {
        pred: usize,
        target: usize,
        reduction: ojas_core::LossReduction,
        pos_weight: Option<Tensor>,
        weight: Option<Tensor>,
        mask: Option<Tensor>,
    },
    BceWithLogits {
        logits: usize,
        target: usize,
    },
    BceWithLogitsWithOpts {
        logits: usize,
        target: usize,
        reduction: ojas_core::LossReduction,
        pos_weight: Option<Tensor>,
        weight: Option<Tensor>,
        mask: Option<Tensor>,
    },
    LogSigmoid {
        x: usize,
    },
    KlDiv {
        log_probs: usize,
        targets: usize,
    },
    NllLoss {
        log_probs: usize,
        targets: Tensor,
        ignore_index: Option<u32>,
    },
    /// GroupNorm of `x` `[N, C, H, W]` into `groups` channel groups, with
    /// weight `w` and bias `b` `[C]`.
    GroupNorm {
        x: usize,
        w: usize,
        b: usize,
        groups: usize,
        eps: f32,
    },
    /// Bilinear resampling of `x` `[N, C, H, W]` to `out_size`.
    Bilinear {
        x: usize,
        out_size: [usize; 2],
        align_corners: bool,
    },
    RopeInterleaved {
        x: usize,
        cos: Tensor,
        sin: Tensor,
    },
    Concat {
        inputs: Vec<usize>,
        axis: usize,
        lens: Vec<usize>,
    },
    Slice {
        x: usize,
        axis: usize,
        start: usize,
        len: usize,
        in_shape: Vec<usize>,
    },
    Relu {
        x: usize,
    },
    /// Elementwise `tanh` ([`ojas_core::BackendFloat::tanh_forward`]). `out` is
    /// this node: its value is the forward output the backward reads, as
    /// `Softmax`'s is.
    Tanh {
        x: usize,
        out: usize,
    },
    /// The sum of `x` over `axis` ([`ojas_core::BackendFloat::reduce_sum`]).
    /// `in_shape` is `x`'s shape, which the backward spreads the gradient
    /// back to.
    ReduceSum {
        x: usize,
        axis: usize,
        in_shape: Vec<usize>,
    },
    /// The mean of `x` over `axis` ([`ojas_core::BackendFloat::reduce_mean`]).
    ReduceMean {
        x: usize,
        axis: usize,
        in_shape: Vec<usize>,
    },
    /// The tanh-approximate GELU ([`ojas_core::BackendFloat::gelu_tanh_forward`]).
    GeluTanh {
        x: usize,
    },
    /// The masked mean over time of a batch of sequences
    /// ([`ojas_core::BackendFloat::seq_mean_forward`]). `key_lens` is a `U32` constant, as
    /// `Rec::Embed`'s ids are: it takes no gradient.
    SeqMean {
        x: usize,
        key_lens: Tensor,
    },
    /// `x / max(||x||, eps)` over the last axis
    /// ([`ojas_core::BackendFloat::l2_normalize_forward`]).
    L2Norm {
        x: usize,
        eps: f32,
    },
    /// Weightless RMSNorm: [`Rec::Rms`] with a ones weight the record holds
    /// rather than a variable, as `Rec::Rope` holds its tables. The weight
    /// gradient `rms_norm_backward` returns for it is dropped, so no caller
    /// has to place a vector it will not train.
    RmsOnes {
        x: usize,
        ones: Tensor,
        eps: f32,
    },
    /// Differentiable spread of `reduce_sum_backward` (recorded during `create_graph`).
    ReduceSumSpread {
        x: usize,
        axis: usize,
        in_shape: Vec<usize>,
    },
    /// Differentiable spread of `reduce_mean_backward` (recorded during `create_graph`).
    ReduceMeanSpread {
        x: usize,
        axis: usize,
        in_shape: Vec<usize>,
    },
    /// User-defined [`AutogradFunction`] node.
    CustomFn {
        inputs: Vec<usize>,
        out: usize,
        func: CustomFn<B>,
    },
    /// User-defined or bridged [`CustomOp`] node.
    Custom {
        inputs: Vec<usize>,
        op: Arc<dyn CustomOp>,
        saved: Option<Vec<Tensor>>,
    },
    /// User-defined differentiable operation ([`Tape::custom_op`]).
    ///
    /// `saved` holds the tensors returned by [`CustomFunction::forward`] and is
    /// cleared by [`Rec::stripped`] so [`Tape::checkpoint`] recomputes them on
    /// replay.
    CustomOp {
        func: Arc<dyn CustomFunction>,
        inputs: Vec<usize>,
        saved: Option<Vec<Tensor>>,
    },
}

impl<B: Backend> Clone for Rec<B> {
    fn clone(&self) -> Self {
        match self {
            Rec::Leaf => Rec::Leaf,
            Rec::Frozen => Rec::Frozen,
            Rec::Embed { table, ids } => Rec::Embed {
                table: *table,
                ids: ids.clone(),
            },
            Rec::Linear { x, w } => Rec::Linear { x: *x, w: *w },
            Rec::LinearAcc { base, x, w } => Rec::LinearAcc {
                base: *base,
                x: *x,
                w: *w,
            },
            Rec::LinearQ { x, q } => Rec::LinearQ {
                x: *x,
                q: q.clone(),
            },
            Rec::Rms { x, w, eps } => Rec::Rms {
                x: *x,
                w: *w,
                eps: *eps,
            },
            Rec::Rope { x, cos, sin } => Rec::Rope {
                x: *x,
                cos: cos.clone(),
                sin: sin.clone(),
            },
            Rec::Sdpa {
                q,
                k,
                v,
                out,
                lse,
                window,
            } => Rec::Sdpa {
                q: *q,
                k: *k,
                v: *v,
                out: *out,
                lse: lse.clone(),
                window: *window,
            },
            Rec::Attn {
                q,
                k,
                v,
                bias,
                key_lens,
                mask,
                out,
                lse,
                causal,
                window,
                scale,
                radius,
                cu_seqlens,
                allow_neg_inf_bias,
            } => Rec::Attn {
                q: *q,
                k: *k,
                v: *v,
                bias: *bias,
                key_lens: key_lens.clone(),
                mask: mask.clone(),
                out: *out,
                lse: lse.clone(),
                causal: *causal,
                window: *window,
                scale: *scale,
                radius: *radius,
                cu_seqlens: cu_seqlens.clone(),
                allow_neg_inf_bias: *allow_neg_inf_bias,
            },
            Rec::Gate {
                x,
                w,
                b,
                attn,
                scales,
            } => Rec::Gate {
                x: *x,
                w: *w,
                b: *b,
                attn: *attn,
                scales: scales.clone(),
            },
            Rec::Vres { v, v0, lambda } => Rec::Vres {
                v: *v,
                v0: *v0,
                lambda: *lambda,
            },
            Rec::Gdn {
                q,
                k,
                v,
                g,
                beta,
                checkpoints,
                cu_seqlens,
            } => Rec::Gdn {
                q: *q,
                k: *k,
                v: *v,
                g: *g,
                beta: *beta,
                checkpoints: checkpoints.clone(),
                cu_seqlens: cu_seqlens.clone(),
            },
            Rec::Silu { x } => Rec::Silu { x: *x },
            Rec::Swiglu { gate, up } => Rec::Swiglu {
                gate: *gate,
                up: *up,
            },
            Rec::Sigmoid { x } => Rec::Sigmoid { x: *x },
            Rec::GdnDecay { a, a_log, dt_bias } => Rec::GdnDecay {
                a: *a,
                a_log: *a_log,
                dt_bias: *dt_bias,
            },
            Rec::Conv1d { x, w, cu_seqlens } => Rec::Conv1d {
                x: *x,
                w: *w,
                cu_seqlens: cu_seqlens.clone(),
            },
            Rec::GatedRms { x, z, w, eps } => Rec::GatedRms {
                x: *x,
                z: *z,
                w: *w,
                eps: *eps,
            },
            Rec::RopePartial { x, cos, sin } => Rec::RopePartial {
                x: *x,
                cos: cos.clone(),
                sin: sin.clone(),
            },
            Rec::Mul { a, b } => Rec::Mul { a: *a, b: *b },
            Rec::Add { x, y } => Rec::Add { x: *x, y: *y },
            Rec::Conv2d { x, w, b, params } => Rec::Conv2d {
                x: *x,
                w: *w,
                b: *b,
                params: *params,
            },
            Rec::ConvTranspose2d { x, w, b, params } => Rec::ConvTranspose2d {
                x: *x,
                w: *w,
                b: *b,
                params: *params,
            },
            Rec::MaxPool2d { x, kernel, stride } => Rec::MaxPool2d {
                x: *x,
                kernel: *kernel,
                stride: *stride,
            },
            Rec::AvgPool2d { x, kernel, stride } => Rec::AvgPool2d {
                x: *x,
                kernel: *kernel,
                stride: *stride,
            },
            Rec::BatchNorm2d {
                x,
                w,
                b,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
                saved,
                updated,
            } => Rec::BatchNorm2d {
                x: *x,
                w: *w,
                b: *b,
                running_mean: running_mean.clone(),
                running_var: running_var.clone(),
                training: *training,
                momentum: *momentum,
                eps: *eps,
                saved: saved.clone(),
                updated: updated.clone(),
            },
            Rec::LayerNorm { x, w, b, eps } => Rec::LayerNorm {
                x: *x,
                w: *w,
                b: *b,
                eps: *eps,
            },
            Rec::ChannelLayerNorm { x, w, b, eps } => Rec::ChannelLayerNorm {
                x: *x,
                w: *w,
                b: *b,
                eps: *eps,
            },
            Rec::Gelu { x } => Rec::Gelu { x: *x },
            Rec::LinearBias { x, w, b } => Rec::LinearBias {
                x: *x,
                w: *w,
                b: *b,
            },
            Rec::BroadcastAdd { a, b } => Rec::BroadcastAdd { a: *a, b: *b },
            Rec::BroadcastMul { a, b } => Rec::BroadcastMul { a: *a, b: *b },
            Rec::Scale { x, scale } => Rec::Scale {
                x: *x,
                scale: *scale,
            },
            Rec::Softmax { x, out } => Rec::Softmax { x: *x, out: *out },
            Rec::Ce {
                logits,
                targets,
                ignore,
            } => Rec::Ce {
                logits: *logits,
                targets: targets.clone(),
                ignore: *ignore,
            },
            Rec::LinearCe {
                x,
                w,
                targets,
                ignore,
                chunk,
                grads,
            } => Rec::LinearCe {
                x: *x,
                w: *w,
                targets: targets.clone(),
                ignore: *ignore,
                chunk: *chunk,
                grads: grads.clone(),
            },
            Rec::Reshape {
                src,
                src_shape,
                shape,
            } => Rec::Reshape {
                src: *src,
                src_shape: src_shape.clone(),
                shape: shape.clone(),
            },
            Rec::Permute { src, inverse } => Rec::Permute {
                src: *src,
                inverse: inverse.clone(),
            },
            Rec::Checkpoint { seg, part } => Rec::Checkpoint {
                seg: *seg,
                part: *part,
            },
            Rec::Sub { a, b } => Rec::Sub { a: *a, b: *b },
            Rec::Div { a, b } => Rec::Div { a: *a, b: *b },
            Rec::Pow { x, exponent } => Rec::Pow {
                x: *x,
                exponent: *exponent,
            },
            Rec::Sqrt { x, out } => Rec::Sqrt { x: *x, out: *out },
            Rec::Exp { x, out } => Rec::Exp { x: *x, out: *out },
            Rec::Log { x } => Rec::Log { x: *x },
            Rec::Softplus { x } => Rec::Softplus { x: *x },
            Rec::SequenceLogProbs {
                logits,
                targets,
                ignore,
            } => Rec::SequenceLogProbs {
                logits: *logits,
                targets: targets.clone(),
                ignore: *ignore,
            },
            Rec::Dropout {
                x,
                p,
                seed,
                stream,
                mask,
            } => Rec::Dropout {
                x: *x,
                p: *p,
                seed: *seed,
                stream: *stream,
                mask: mask.clone(),
            },
            Rec::MseLoss { pred, target } => Rec::MseLoss {
                pred: *pred,
                target: *target,
            },
            Rec::L1Loss { pred, target } => Rec::L1Loss {
                pred: *pred,
                target: *target,
            },
            Rec::HuberLoss {
                pred,
                target,
                delta,
            } => Rec::HuberLoss {
                pred: *pred,
                target: *target,
                delta: *delta,
            },
            Rec::GroupNorm {
                x,
                w,
                b,
                groups,
                eps,
            } => Rec::GroupNorm {
                x: *x,
                w: *w,
                b: *b,
                groups: *groups,
                eps: *eps,
            },
            Rec::Bilinear {
                x,
                out_size,
                align_corners,
            } => Rec::Bilinear {
                x: *x,
                out_size: *out_size,
                align_corners: *align_corners,
            },
            Rec::RopeInterleaved { x, cos, sin } => Rec::RopeInterleaved {
                x: *x,
                cos: cos.clone(),
                sin: sin.clone(),
            },
            Rec::Concat { inputs, axis, lens } => Rec::Concat {
                inputs: inputs.clone(),
                axis: *axis,
                lens: lens.clone(),
            },
            Rec::Slice {
                x,
                axis,
                start,
                len,
                in_shape,
            } => Rec::Slice {
                x: *x,
                axis: *axis,
                start: *start,
                len: *len,
                in_shape: in_shape.clone(),
            },
            Rec::Relu { x } => Rec::Relu { x: *x },
            Rec::Tanh { x, out } => Rec::Tanh { x: *x, out: *out },
            Rec::ReduceSum { x, axis, in_shape } => Rec::ReduceSum {
                x: *x,
                axis: *axis,
                in_shape: in_shape.clone(),
            },
            Rec::ReduceMean { x, axis, in_shape } => Rec::ReduceMean {
                x: *x,
                axis: *axis,
                in_shape: in_shape.clone(),
            },
            Rec::GeluTanh { x } => Rec::GeluTanh { x: *x },
            Rec::SeqMean { x, key_lens } => Rec::SeqMean {
                x: *x,
                key_lens: key_lens.clone(),
            },
            Rec::L2Norm { x, eps } => Rec::L2Norm { x: *x, eps: *eps },
            Rec::RmsOnes { x, ones, eps } => Rec::RmsOnes {
                x: *x,
                ones: ones.clone(),
                eps: *eps,
            },
            Rec::ReduceSumSpread { x, axis, in_shape } => Rec::ReduceSumSpread {
                x: *x,
                axis: *axis,
                in_shape: in_shape.clone(),
            },
            Rec::ReduceMeanSpread { x, axis, in_shape } => Rec::ReduceMeanSpread {
                x: *x,
                axis: *axis,
                in_shape: in_shape.clone(),
            },
            Rec::CustomFn { inputs, out, func } => Rec::CustomFn {
                inputs: inputs.clone(),
                out: *out,
                func: func.clone(),
            },
            Rec::Custom { inputs, op, saved } => Rec::Custom {
                inputs: inputs.clone(),
                op: Arc::clone(op),
                saved: saved.clone(),
            },
            Rec::Detach { src } => Rec::Detach { src: *src },
            Rec::BroadcastSub { a, b } => Rec::BroadcastSub { a: *a, b: *b },
            Rec::BroadcastDiv { a, b } => Rec::BroadcastDiv { a: *a, b: *b },
            Rec::Abs { x } => Rec::Abs { x: *x },
            Rec::Neg { x } => Rec::Neg { x: *x },
            Rec::Clamp { x, min, max } => Rec::Clamp {
                x: *x,
                min: *min,
                max: *max,
            },
            Rec::ReduceMax { x, axis } => Rec::ReduceMax { x: *x, axis: *axis },
            Rec::ReduceMin { x, axis } => Rec::ReduceMin { x: *x, axis: *axis },
            Rec::LogSoftmax { x, out } => Rec::LogSoftmax { x: *x, out: *out },
            Rec::Matmul { a, b } => Rec::Matmul { a: *a, b: *b },
            Rec::BceLoss { pred, target } => Rec::BceLoss {
                pred: *pred,
                target: *target,
            },
            Rec::BceLossWithOpts {
                pred,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => Rec::BceLossWithOpts {
                pred: *pred,
                target: *target,
                reduction: *reduction,
                pos_weight: pos_weight.clone(),
                weight: weight.clone(),
                mask: mask.clone(),
            },
            Rec::BceWithLogits { logits, target } => Rec::BceWithLogits {
                logits: *logits,
                target: *target,
            },
            Rec::BceWithLogitsWithOpts {
                logits,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => Rec::BceWithLogitsWithOpts {
                logits: *logits,
                target: *target,
                reduction: *reduction,
                pos_weight: pos_weight.clone(),
                weight: weight.clone(),
                mask: mask.clone(),
            },
            Rec::LogSigmoid { x } => Rec::LogSigmoid { x: *x },
            Rec::KlDiv { log_probs, targets } => Rec::KlDiv {
                log_probs: *log_probs,
                targets: *targets,
            },
            Rec::NllLoss {
                log_probs,
                targets,
                ignore_index,
            } => Rec::NllLoss {
                log_probs: *log_probs,
                targets: targets.clone(),
                ignore_index: *ignore_index,
            },
            Rec::CustomOp {
                func,
                inputs,
                saved,
            } => Rec::CustomOp {
                func: Arc::clone(func),
                inputs: inputs.clone(),
                saved: saved.clone(),
            },
        }
    }
}

impl<B: Backend> Rec<B> {
    /// The same record with every node index `i >= from` moved to
    /// `i - from + to`: a segment recorded from `from`, replayed from `to`.
    fn moved(self, from: usize, to: usize) -> Self {
        self.map_nodes(&|i: usize| if i >= from { i - from + to } else { i })
    }

    /// Whether this record names node `node` (an input, or the record's own
    /// output index where it keeps one).
    fn names(&self, node: usize) -> bool {
        let hit = std::cell::Cell::new(false);
        drop(self.clone().map_nodes(&|i: usize| {
            if i == node {
                hit.set(true);
            }
            i
        }));
        hit.get()
    }

    /// The same record with every node index `i` replaced by `m(i)`.
    fn map_nodes(self, m: &dyn Fn(usize) -> usize) -> Self {
        match self {
            Rec::Leaf => Rec::Leaf,
            Rec::Frozen => Rec::Frozen,
            Rec::Detach { src } => Rec::Detach { src: m(src) },
            Rec::Embed { table, ids } => Rec::Embed {
                table: m(table),
                ids,
            },
            Rec::Linear { x, w } => Rec::Linear { x: m(x), w: m(w) },
            Rec::LinearAcc { base, x, w } => Rec::LinearAcc {
                base: m(base),
                x: m(x),
                w: m(w),
            },
            Rec::LinearQ { x, q } => Rec::LinearQ { x: m(x), q },
            Rec::Rms { x, w, eps } => Rec::Rms {
                x: m(x),
                w: m(w),
                eps,
            },
            Rec::Rope { x, cos, sin } => Rec::Rope { x: m(x), cos, sin },
            Rec::Sdpa {
                q,
                k,
                v,
                out,
                lse,
                window,
            } => Rec::Sdpa {
                q: m(q),
                k: m(k),
                v: m(v),
                out: m(out),
                lse,
                window,
            },
            Rec::Attn {
                q,
                k,
                v,
                bias,
                key_lens,
                mask,
                out,
                lse,
                causal,
                window,
                scale,
                radius,
                cu_seqlens,
                allow_neg_inf_bias,
            } => Rec::Attn {
                q: m(q),
                k: m(k),
                v: m(v),
                bias: bias.map(m),
                key_lens,
                mask,
                out: m(out),
                lse,
                causal,
                window,
                scale,
                radius,
                cu_seqlens,
                allow_neg_inf_bias,
            },
            Rec::Gate {
                x,
                w,
                b,
                attn,
                scales,
            } => Rec::Gate {
                x: m(x),
                w: m(w),
                b: m(b),
                attn: m(attn),
                scales,
            },
            Rec::Vres { v, v0, lambda } => Rec::Vres {
                v: m(v),
                v0: m(v0),
                lambda: m(lambda),
            },
            Rec::Gdn {
                q,
                k,
                v,
                g,
                beta,
                checkpoints,
                cu_seqlens,
            } => Rec::Gdn {
                q: m(q),
                k: m(k),
                v: m(v),
                g: m(g),
                beta: m(beta),
                checkpoints,
                cu_seqlens,
            },
            Rec::Silu { x } => Rec::Silu { x: m(x) },
            Rec::Swiglu { gate, up } => Rec::Swiglu {
                gate: m(gate),
                up: m(up),
            },
            Rec::Sigmoid { x } => Rec::Sigmoid { x: m(x) },
            Rec::GdnDecay { a, a_log, dt_bias } => Rec::GdnDecay {
                a: m(a),
                a_log: m(a_log),
                dt_bias: m(dt_bias),
            },
            Rec::Conv1d { x, w, cu_seqlens } => Rec::Conv1d {
                x: m(x),
                w: m(w),
                cu_seqlens,
            },
            Rec::GatedRms { x, z, w, eps } => Rec::GatedRms {
                x: m(x),
                z: m(z),
                w: m(w),
                eps,
            },
            Rec::RopePartial { x, cos, sin } => Rec::RopePartial { x: m(x), cos, sin },
            Rec::Mul { a, b } => Rec::Mul { a: m(a), b: m(b) },
            Rec::Add { x, y } => Rec::Add { x: m(x), y: m(y) },
            Rec::Conv2d { x, w, b, params } => Rec::Conv2d {
                x: m(x),
                w: m(w),
                b: b.map(m),
                params,
            },
            Rec::ConvTranspose2d { x, w, b, params } => Rec::ConvTranspose2d {
                x: m(x),
                w: m(w),
                b: b.map(m),
                params,
            },
            Rec::MaxPool2d { x, kernel, stride } => Rec::MaxPool2d {
                x: m(x),
                kernel,
                stride,
            },
            Rec::AvgPool2d { x, kernel, stride } => Rec::AvgPool2d {
                x: m(x),
                kernel,
                stride,
            },
            Rec::BatchNorm2d {
                x,
                w,
                b,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
                saved,
                updated,
            } => Rec::BatchNorm2d {
                x: m(x),
                w: m(w),
                b: m(b),
                running_mean,
                running_var,
                training,
                momentum,
                eps,
                saved,
                updated,
            },
            Rec::LayerNorm { x, w, b, eps } => Rec::LayerNorm {
                x: m(x),
                w: m(w),
                b: m(b),
                eps,
            },
            Rec::ChannelLayerNorm { x, w, b, eps } => Rec::ChannelLayerNorm {
                x: m(x),
                w: m(w),
                b: m(b),
                eps,
            },
            Rec::Gelu { x } => Rec::Gelu { x: m(x) },
            Rec::LinearBias { x, w, b } => Rec::LinearBias {
                x: m(x),
                w: m(w),
                b: m(b),
            },
            Rec::BroadcastAdd { a, b } => Rec::BroadcastAdd { a: m(a), b: m(b) },
            Rec::BroadcastMul { a, b } => Rec::BroadcastMul { a: m(a), b: m(b) },
            Rec::Scale { x, scale } => Rec::Scale { x: m(x), scale },
            Rec::Softmax { x, out } => Rec::Softmax {
                x: m(x),
                out: m(out),
            },
            Rec::Ce {
                logits,
                targets,
                ignore,
            } => Rec::Ce {
                logits: m(logits),
                targets,
                ignore,
            },
            Rec::LinearCe {
                x,
                w,
                targets,
                ignore,
                chunk,
                grads,
            } => Rec::LinearCe {
                x: m(x),
                w: m(w),
                targets,
                ignore,
                chunk,
                grads,
            },
            Rec::Reshape {
                src,
                src_shape,
                shape,
            } => Rec::Reshape {
                src: m(src),
                src_shape,
                shape,
            },
            Rec::Permute { src, inverse } => Rec::Permute {
                src: m(src),
                inverse,
            },
            Rec::Checkpoint { seg, part } => Rec::Checkpoint { seg, part },
            Rec::GroupNorm {
                x,
                w,
                b,
                groups,
                eps,
            } => Rec::GroupNorm {
                x: m(x),
                w: m(w),
                b: m(b),
                groups,
                eps,
            },
            Rec::Bilinear {
                x,
                out_size,
                align_corners,
            } => Rec::Bilinear {
                x: m(x),
                out_size,
                align_corners,
            },
            Rec::RopeInterleaved { x, cos, sin } => Rec::RopeInterleaved { x: m(x), cos, sin },
            Rec::Concat { inputs, axis, lens } => Rec::Concat {
                inputs: inputs.into_iter().map(m).collect(),
                axis,
                lens,
            },
            Rec::Slice {
                x,
                axis,
                start,
                len,
                in_shape,
            } => Rec::Slice {
                x: m(x),
                axis,
                start,
                len,
                in_shape,
            },
            Rec::Relu { x } => Rec::Relu { x: m(x) },
            Rec::Tanh { x, out } => Rec::Tanh {
                x: m(x),
                out: m(out),
            },
            Rec::ReduceSum { x, axis, in_shape } => Rec::ReduceSum {
                x: m(x),
                axis,
                in_shape,
            },
            Rec::ReduceMean { x, axis, in_shape } => Rec::ReduceMean {
                x: m(x),
                axis,
                in_shape,
            },
            Rec::GeluTanh { x } => Rec::GeluTanh { x: m(x) },
            Rec::SeqMean { x, key_lens } => Rec::SeqMean { x: m(x), key_lens },
            Rec::L2Norm { x, eps } => Rec::L2Norm { x: m(x), eps },
            Rec::RmsOnes { x, ones, eps } => Rec::RmsOnes { x: m(x), ones, eps },
            Rec::Custom { inputs, op, saved } => Rec::Custom {
                inputs: inputs.into_iter().map(m).collect(),
                op,
                saved,
            },
            Rec::Sub { a, b } => Rec::Sub { a: m(a), b: m(b) },
            Rec::Div { a, b } => Rec::Div { a: m(a), b: m(b) },
            Rec::Pow { x, exponent } => Rec::Pow { x: m(x), exponent },
            Rec::Sqrt { x, out } => Rec::Sqrt {
                x: m(x),
                out: m(out),
            },
            Rec::Exp { x, out } => Rec::Exp {
                x: m(x),
                out: m(out),
            },
            Rec::Log { x } => Rec::Log { x: m(x) },
            Rec::Softplus { x } => Rec::Softplus { x: m(x) },
            Rec::SequenceLogProbs {
                logits,
                targets,
                ignore,
            } => Rec::SequenceLogProbs {
                logits: m(logits),
                targets,
                ignore,
            },
            Rec::Dropout {
                x,
                p,
                seed,
                stream,
                mask,
            } => Rec::Dropout {
                x: m(x),
                p,
                seed,
                stream,
                mask,
            },
            Rec::MseLoss { pred, target } => Rec::MseLoss {
                pred: m(pred),
                target: m(target),
            },
            Rec::L1Loss { pred, target } => Rec::L1Loss {
                pred: m(pred),
                target: m(target),
            },
            Rec::HuberLoss {
                pred,
                target,
                delta,
            } => Rec::HuberLoss {
                pred: m(pred),
                target: m(target),
                delta,
            },
            Rec::CustomOp {
                func,
                inputs,
                saved,
            } => Rec::CustomOp {
                func,
                inputs: inputs.into_iter().map(m).collect(),
                saved,
            },
            Rec::ReduceSumSpread { x, axis, in_shape } => Rec::ReduceSumSpread {
                x: m(x),
                axis,
                in_shape,
            },
            Rec::ReduceMeanSpread { x, axis, in_shape } => Rec::ReduceMeanSpread {
                x: m(x),
                axis,
                in_shape,
            },
            Rec::CustomFn { inputs, out, func } => Rec::CustomFn {
                inputs: inputs.into_iter().map(m).collect(),
                out: m(out),
                func,
            },
            Rec::BroadcastSub { a, b } => Rec::BroadcastSub { a: m(a), b: m(b) },
            Rec::BroadcastDiv { a, b } => Rec::BroadcastDiv { a: m(a), b: m(b) },
            Rec::Abs { x } => Rec::Abs { x: m(x) },
            Rec::Neg { x } => Rec::Neg { x: m(x) },
            Rec::Clamp { x, min, max } => Rec::Clamp { x: m(x), min, max },
            Rec::ReduceMax { x, axis } => Rec::ReduceMax { x: m(x), axis },
            Rec::ReduceMin { x, axis } => Rec::ReduceMin { x: m(x), axis },
            Rec::LogSoftmax { x, out } => Rec::LogSoftmax {
                x: m(x),
                out: m(out),
            },
            Rec::Matmul { a, b } => Rec::Matmul { a: m(a), b: m(b) },
            Rec::BceLoss { pred, target } => Rec::BceLoss {
                pred: m(pred),
                target: m(target),
            },
            Rec::BceLossWithOpts {
                pred,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => Rec::BceLossWithOpts {
                pred: m(pred),
                target: m(target),
                reduction,
                pos_weight,
                weight,
                mask,
            },
            Rec::BceWithLogits { logits, target } => Rec::BceWithLogits {
                logits: m(logits),
                target: m(target),
            },
            Rec::BceWithLogitsWithOpts {
                logits,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => Rec::BceWithLogitsWithOpts {
                logits: m(logits),
                target: m(target),
                reduction,
                pos_weight,
                weight,
                mask,
            },
            Rec::LogSigmoid { x } => Rec::LogSigmoid { x: m(x) },
            Rec::KlDiv { log_probs, targets } => Rec::KlDiv {
                log_probs: m(log_probs),
                targets: m(targets),
            },
            Rec::NllLoss {
                log_probs,
                targets,
                ignore_index,
            } => Rec::NllLoss {
                log_probs: m(log_probs),
                targets,
                ignore_index,
            },
        }
    }

    /// The record without the tensors its forward returned beside its value,
    /// which a replay computes again.
    fn stripped(mut self) -> Self {
        match &mut self {
            Rec::Sdpa { lse, .. } | Rec::Attn { lse, .. } => *lse = None,
            Rec::Gate { scales, .. } => *scales = None,
            Rec::Gdn { checkpoints, .. } => *checkpoints = None,
            Rec::LinearCe { grads, .. } => *grads = None,
            Rec::Dropout { mask, .. } => *mask = None,
            Rec::BatchNorm2d { saved, updated, .. } => {
                *saved = None;
                *updated = None;
            }
            Rec::CustomOp { saved, .. } => *saved = None,
            _ => {}
        }
        self
    }
}

/// A checkpointed segment: its records as they were made from node `start`
/// on, which of those nodes are its outputs, and the output gradients the
/// backward walk gathers until part 0 replays it.
struct Segment<B: Backend> {
    start: usize,
    ops: Vec<Rec<B>>,
    /// Offsets of the outputs from `start`.
    outputs: Vec<usize>,
    /// One slot per output.
    pending: Vec<Option<Tensor>>,
    /// The backend's autocast mode when the segment was recorded.
    autocast: AutocastMode,
}

/// Records ops and backpropagates into leaf gradients.
///
/// `B` defaults to [`CpuBackend`]. A parallel or GPU backend can be passed
/// instead. Gradients are whatever that backend returns.
pub struct Tape<B: Backend = CpuBackend> {
    backend: B,
    tape_id: u64,
    generation: u64,
    values: Vec<Tensor>,
    grads: Vec<Option<Tensor>>,
    grad_vars: Vec<Option<Var>>,
    taken: Vec<bool>,
    ops: Vec<Rec<B>>,
    segments: Vec<Segment<B>>,
    /// Set while [`Tape::checkpoint`] records a segment, where a nested
    /// checkpoint is refused.
    in_segment: bool,
    /// Per node: consumed by [`Tape::linear_acc`], so no later record or
    /// [`Tape::value`] may read it.
    consumed: Vec<bool>,
    /// The lowest node whose value [`Tape::linear_acc`] may take: the start of
    /// the segment being recorded or replayed, 0 outside one. A value below it
    /// is an input that a replay reads again.
    floor: usize,
    /// Dequantisations this tape has issued ([`Tape::dequants`]).
    dequants: u64,
    /// Set after a successful backward pass until [`Tape::clear_grads`] or
    /// [`Tape::clear`] is called.
    backward_ran: bool,
    /// Execution mode flag (`true` = training, `false` = eval).
    training: bool,
    /// Whether forward ops record backward graph state (`true`) or run
    /// eagerly as frozen nodes (`false`).
    grad_enabled: bool,
    /// Deferred side-effect commits (e.g. `BatchNorm2d` running statistics)
    /// staged during forward passes and committed only when an optimizer step
    /// succeeds.
    staged_commits: Vec<Box<dyn FnOnce() + Send>>,
}

impl<B: Backend> Tape<B> {
    /// Creates a new instance.
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            tape_id: NEXT_TAPE_ID.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            values: Vec::new(),
            grads: Vec::new(),
            grad_vars: Vec::new(),
            taken: Vec::new(),
            ops: Vec::new(),
            segments: Vec::new(),
            in_segment: false,
            consumed: Vec::new(),
            floor: 0,
            dequants: 0,
            backward_ran: false,
            training: true,
            grad_enabled: true,
            staged_commits: Vec::new(),
        }
    }

    /// Executes or returns backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Consume the tape and return its underlying backend.
    pub fn into_backend(self) -> B {
        self.backend
    }

    /// Unique identifier of this tape.
    pub fn id(&self) -> u64 {
        self.tape_id
    }

    /// Current generation counter, incremented on each [`Tape::clear`].
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether this tape is currently in training mode (`true` by default).
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Whether this tape is currently recording gradient state (`true` by default).
    pub fn is_grad_enabled(&self) -> bool {
        self.grad_enabled
    }

    /// Run `f` with `training` set to `false`, restoring the previous mode on
    /// exit or error.
    pub fn with_eval_mode<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, OjasError>,
    ) -> Result<R, OjasError> {
        let prev = self.training;
        self.training = false;
        let res = f(self);
        self.training = prev;
        res
    }

    /// Run `f` with `training` set to `true`, restoring the previous mode on
    /// exit or error.
    pub fn with_train_mode<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, OjasError>,
    ) -> Result<R, OjasError> {
        let prev = self.training;
        self.training = true;
        let res = f(self);
        self.training = prev;
        res
    }

    /// Run `f` with gradient recording disabled (`grad_enabled = false`),
    /// restoring the previous flag on exit or error.
    ///
    /// Ops executed inside `f` run their forward kernels on `self.backend` and
    /// push frozen records without retaining backward records or saved
    /// activation tensors. Existing [`Var`] handles recorded outside the scope
    /// remain valid. Refused inside a [`Tape::checkpoint`] body.
    pub fn with_no_grad<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, OjasError>,
    ) -> Result<R, OjasError> {
        if self.in_segment {
            return Err(OjasError::Unsupported {
                op: "Tape::with_no_grad",
                detail: "cannot disable gradients inside a checkpointed segment".to_string(),
            });
        }
        let prev = self.grad_enabled;
        self.grad_enabled = false;
        let res = f(self);
        self.grad_enabled = prev;
        res
    }

    /// Queue a deferred commit closure (such as a `BatchNorm2d` running-stats
    /// update) to be applied only when [`Tape::commit_staged`] is called.
    pub fn stage_commit(&mut self, commit: impl FnOnce() + Send + 'static) {
        self.staged_commits.push(Box::new(commit));
    }

    /// Apply and drain all staged commits in recording order.
    pub fn commit_staged(&mut self) {
        for commit in self.staged_commits.drain(..) {
            commit();
        }
    }

    /// Discard all staged commits without running them, freeing any captured
    /// tensors immediately.
    pub fn discard_staged(&mut self) {
        self.staged_commits.clear();
    }

    /// How many times this tape has dequantised a packed weight (one
    /// `linear_q_forward` or `linear_q_backward_input` dispatch, whose
    /// default composes `dequant_affine_bf16`) since it was made or last
    /// cleared: once per
    /// [`Tape::linear_q`] forward, once more per backward through it, and
    /// once per forward a checkpointed segment replays. Counted where the
    /// dispatch succeeds, so it is what the backend was asked to do.
    pub fn dequants(&self) -> u64 {
        self.dequants
    }

    /// Number of recorded nodes on this tape.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether no nodes are currently recorded on this tape.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Recorded forward values on this tape, in recording order.
    pub fn values(&self) -> &[Tensor] {
        &self.values
    }

    /// Drop recorded values, gradients, ops and checkpointed segments so the
    /// tape can be reused, and zero [`Tape::dequants`]. The backend stays.
    /// Any [`Var`] handles recorded before this call are invalidated.
    pub fn clear(&mut self) {
        self.dequants = 0;
        self.values.clear();
        self.grads.clear();
        self.grad_vars.clear();
        self.taken.clear();
        self.ops.clear();
        self.segments.clear();
        self.consumed.clear();
        self.values.shrink_to_fit();
        self.grads.shrink_to_fit();
        self.grad_vars.shrink_to_fit();
        self.taken.shrink_to_fit();
        self.ops.shrink_to_fit();
        self.segments.shrink_to_fit();
        self.consumed.shrink_to_fit();
        self.backward_ran = false;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Drop stored gradients and reset the backward state so another backward
    /// pass can run on the same recorded graph.
    pub fn clear_grads(&mut self) {
        self.grads.iter_mut().for_each(|slot| *slot = None);
        self.grad_vars.iter_mut().for_each(|slot| *slot = None);
        self.taken.iter_mut().for_each(|t| *t = false);
        self.backward_ran = false;
    }

    /// Record a leaf. A host tensor on a device backend is uploaded first.
    /// When gradient recording is disabled ([`Tape::with_no_grad`]), records a
    /// frozen node instead.
    pub fn leaf(&mut self, value: Tensor) -> Result<Var, OjasError> {
        let value = self.place(value)?;
        let op = if self.grad_enabled {
            Rec::Leaf
        } else {
            Rec::Frozen
        };
        Ok(self.push(value, op))
    }

    /// Record a leaf that takes no gradient: a frozen parameter.
    ///
    /// No gradient is ever stored for it, so [`Tape::grad`] and
    /// [`Tape::take_grad`] return `None` (absent, not zero), and the
    /// backward skips the work only it would have used: a [`Tape::linear`]
    /// whose weight is frozen runs [`ojas_core::BackendModule::linear_backward_input`] (no
    /// weight gradient), a [`Tape::linear`] whose input is frozen and whose weight
    /// is not runs [`ojas_core::BackendModule::linear_backward_weight`] (no input
    /// gradient), a [`Tape::linear_cross_entropy`] with a frozen head
    /// asks the backend for no head gradient, and an embedding with a frozen
    /// table runs no backward at all. A frozen leaf seen through [`Tape::reshape`] or
    /// [`Tape::permute`] is frozen too. A graph with no trainable leaf
    /// makes [`Tape::backward`] a no-op that allocates nothing.
    ///
    /// Frozen is per record, not per tensor: the same tensor recorded
    /// again with [`Tape::leaf`] is a separate trainable leaf. Like any
    /// leaf it is refused inside a [`Tape::checkpoint`] body.
    pub fn frozen_leaf(&mut self, value: Tensor) -> Result<Var, OjasError> {
        let value = self.place(value)?;
        Ok(self.push(value, Rec::Frozen))
    }

    /// Return a new variable sharing `x`'s tensor storage with no gradient flow
    /// back to `x`.
    ///
    /// The returned variable is treated as frozen (`Grad::Frozen`): backward
    /// stops at this node and does not propagate into `x`. Unlike
    /// [`Tape::frozen_leaf`], `detach` is permitted inside [`Tape::checkpoint`]
    /// bodies because its value can be recomputed from `x` during replay.
    pub fn detach(&mut self, x: Var) -> Result<Var, OjasError> {
        let src = self.index(x, "Tape::detach")?;
        self.record(Rec::Detach { src })
    }

    /// Whether node `index` is a frozen leaf, a detached node, or a reshape or
    /// permute view of one: nothing recorded would ever read its gradient.
    fn is_frozen(&self, mut index: usize) -> bool {
        loop {
            match &self.ops[index] {
                Rec::Frozen | Rec::Detach { .. } => return true,
                Rec::Reshape { src, .. } | Rec::Permute { src, .. } => index = *src,
                _ => return false,
            }
        }
    }

    /// Make `tensor` resident on the backend. The CPU path keeps the tensor
    /// exactly as given.
    fn place(&self, tensor: Tensor) -> Result<Tensor, OjasError> {
        if self.backend.id() == BackendId::Cpu {
            Ok(tensor)
        } else {
            self.backend.upload(&tensor)
        }
    }

    /// `value` repeated over `shape`, contiguous, on the backend. Built on
    /// the host and placed, so nothing is read back.
    fn fill(&self, shape: &[usize], value: f32) -> Result<Tensor, OjasError> {
        let n = shape_product("Tape::fill", shape)?;
        let host = Tensor::from_f32(&vec![value; n], shape, self.backend.budget())?;
        self.place(host)
    }

    /// `var`'s value. A variable consumed by [`Tape::linear_acc`] is refused.
    pub fn value(&self, var: Var) -> Result<&Tensor, OjasError> {
        let index = self.index(var, "Tape::value")?;
        Ok(&self.values[index])
    }

    /// Executes or returns grad.
    pub fn grad(&self, var: Var) -> Result<Grad<&Tensor>, OjasError> {
        let idx = self.index(var, "Tape::grad")?;
        if self.is_frozen(idx) {
            return Ok(Grad::Frozen);
        }
        if let Some(grad) = self.grads[idx].as_ref() {
            return Ok(Grad::Present(grad));
        }
        if self.taken[idx] {
            return Ok(Grad::Taken);
        }
        Ok(Grad::NotComputed)
    }

    /// The differentiable [`Var`] representing `var`'s gradient, produced by
    /// [`Tape::backward_with_grad_opts`] with `create_graph: true`.
    ///
    /// Downstream operations on the returned `Var` are recorded on the same
    /// tape so a subsequent backward pass computes higher-order derivatives
    /// (such as Hessian-vector products or gradient penalties).
    pub fn grad_var(&self, var: Var) -> Result<Grad<Var>, OjasError> {
        let idx = self.index(var, "Tape::grad_var")?;
        if self.is_frozen(idx) {
            return Ok(Grad::Frozen);
        }
        if let Some(gv) = self.grad_vars[idx] {
            return Ok(Grad::Present(gv));
        }
        Ok(Grad::NotComputed)
    }

    /// Execute a user-defined [`AutogradFunction`] forward pass and record an
    /// open `Rec::CustomFn` node on the tape.
    ///
    /// Works seamlessly with both first-order backward passes and higher-order
    /// `create_graph: true` passes (when the function implements
    /// [`AutogradFunction::backward_graph`]).
    pub fn apply_function(
        &mut self,
        func: Arc<dyn AutogradFunction<B>>,
        inputs: &[Var],
    ) -> Result<Var, OjasError> {
        let mut indices = Vec::with_capacity(inputs.len());
        for &v in inputs {
            indices.push(self.index(v, func.name())?);
        }
        let input_refs: Vec<&Tensor> = indices.iter().map(|&i| &self.values[i]).collect();
        let out = func.forward(&self.backend, &input_refs)?;
        let out = self.place(out)?;
        let out_idx = self.values.len();
        Ok(self.push(
            out,
            Rec::CustomFn {
                inputs: indices,
                out: out_idx,
                func: CustomFn(func),
            },
        ))
    }

    /// Move `var`'s gradient out of the tape without copying it.
    ///
    /// The tape keeps no handle to the returned tensor, so a trainer can
    /// pass it to [`ojas_core::BackendOptim::accumulate_grad`] or an in-place op and then
    /// [`Tape::clear`] the tape. The tensor is uniquely owned as long as the
    /// backend returned a separate allocation for each gradient output, as
    /// `CpuBackend` does: the one gradient the tape itself shares between
    /// two inputs (an add's) is copied for a leaf that would otherwise
    /// share it when the walk ends.
    pub fn take_grad(&mut self, var: Var) -> Result<Grad<Tensor>, OjasError> {
        let idx = self.index(var, "Tape::take_grad")?;
        if self.is_frozen(idx) {
            return Ok(Grad::Frozen);
        }
        if let Some(grad) = self.grads[idx].take() {
            self.taken[idx] = true;
            return Ok(Grad::Present(grad));
        }
        if self.taken[idx] {
            return Ok(Grad::Taken);
        }
        Ok(Grad::NotComputed)
    }

    fn index(&self, var: Var, op: &'static str) -> Result<usize, OjasError> {
        if var.tape_id != self.tape_id {
            return Err(OjasError::OutOfRange {
                op,
                detail: "variable belongs to a different tape".to_string(),
            });
        }
        if var.generation != self.generation {
            return Err(OjasError::OutOfRange {
                op,
                detail: "variable was invalidated by Tape::clear".to_string(),
            });
        }
        if var.index < self.values.len() {
            if self.consumed[var.index] {
                return Err(OjasError::Shape {
                    op,
                    detail: format!("variable {} was consumed by Tape::linear_acc", var.index),
                });
            }
            Ok(var.index)
        } else {
            Err(OjasError::OutOfRange {
                op,
                detail: "variable is not on this tape".to_string(),
            })
        }
    }

    /// Executes or returns embedding.
    pub fn embedding(&mut self, table: Var, ids: Tensor) -> Result<Var, OjasError> {
        let table = self.index(table, "Tape::embedding")?;
        let ids = self.place(ids)?;
        self.record(Rec::Embed { table, ids })
    }

    /// Executes or returns linear.
    pub fn linear(&mut self, x: Var, w: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::linear")?;
        let w = self.index(w, "Tape::linear")?;
        self.record(Rec::Linear { x, w })
    }

    /// `base + x @ w^T`, consuming `base`: the value and the gradients of [`Tape::linear`] of
    /// `x` and `w` followed by [`Tape::add`] of `base` and that product, bit for bit on any
    /// backend whose [`ojas_core::BackendFloat::linear_accumulate`] keeps its contract, with no
    /// product node on the tape. The forward is that one backend call; the backward hands the
    /// incoming gradient to `base` and then runs the linear's backward, the calls and order of
    /// the unfused pair's.
    ///
    /// After this returns, `base` is consumed: a later record that reads it, or
    /// [`Tape::value`] of it, is refused. When no record will read `base`'s value again (it is
    /// not a leaf or a checkpoint output, not `x` or `w`, not an input of the checkpointed
    /// segment being recorded, and no record from its own on names it, so the record that
    /// produced it does not read its own output in its backward) the backend is handed that value itself, so it can add into
    /// it in place; otherwise it gets a copy of the handle. `base` must be `F32` and shaped like
    /// the product ([`ojas_core::shapes::linear_accumulate_dims`]).
    pub fn linear_acc(&mut self, base: Var, x: Var, w: Var) -> Result<Var, OjasError> {
        const OP: &str = "Tape::linear_acc";
        let base = self.index(base, OP)?;
        let x = self.index(x, OP)?;
        let w = self.index(w, OP)?;
        self.record(Rec::LinearAcc { base, x, w })
    }

    /// `x @ W^T` where `W` is the dequantisation of the frozen, resident affine-quantised
    /// weight `q` (`[out, in]`, never held dequantised). Forward: `dequant_affine_bf16` of the
    /// three parts to a bf16 `[out, in]` transient, then `linear_forward` over it, the product a
    /// dense frozen [`Tape::linear`] makes; the transient is freed before this returns. Backward:
    /// the transient is made again and `linear_backward_input` runs over it, the call a frozen
    /// dense weight's backward makes, so with a base that is the dequantisation of the same `q`
    /// the values and input gradients are bit-identical to the dense frozen path. There is no
    /// weight gradient. A weight is therefore dequantised once per forward and once per backward
    /// when nothing is checkpointed, and once more per replay of a [`Tape::checkpoint`] segment
    /// that holds it.
    ///
    /// Refused before any dispatch: a `q` placed on another backend than this tape's
    /// ([`OjasError::Placement`], so a weight is uploaded once at load, never per tape), an `x`
    /// of rank below 2, and an `x` whose last extent is not `q.cols()` ([`OjasError::Shape`]). A weight
    /// from another device of the same backend is refused by that backend's operand check at the
    /// first dequantisation. A record of this kind may sit inside a [`Tape::checkpoint`] body: it
    /// is not a leaf.
    pub fn linear_q(&mut self, x: Var, q: &PlacedAffine) -> Result<Var, OjasError> {
        const OP: &str = "Tape::linear_q";
        let x = self.index(x, OP)?;
        q.require_on(OP, self.backend.id())?;
        q.check_input(OP, self.values[x].shape())?;
        self.record(Rec::LinearQ { x, q: q.clone() })
    }

    /// Executes or returns rms norm.
    pub fn rms_norm(&mut self, x: Var, w: Var, eps: f32) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::rms_norm")?;
        let w = self.index(w, "Tape::rms_norm")?;
        self.record(Rec::Rms { x, w, eps })
    }

    /// Executes or returns rms qk norm.
    pub fn rms_qk_norm(
        &mut self,
        q: Var,
        k: Var,
        q_weight: Var,
        k_weight: Var,
        eps: f32,
    ) -> Result<(Var, Var), OjasError> {
        let qn = self.rms_norm(q, q_weight, eps)?;
        let kn = self.rms_norm(k, k_weight, eps)?;
        Ok((qn, kn))
    }

    /// RMSNorm with no learned weight: [`Tape::rms_norm`] against a ones
    /// vector the record holds, so the caller places nothing and no weight
    /// gradient is formed. `x`'s last axis is the normalized one.
    pub fn rms_norm_weightless(&mut self, x: Var, eps: f32) -> Result<Var, OjasError> {
        const OP: &str = "Tape::rms_norm_weightless";
        let xi = self.index(x, OP)?;
        let ones = self.ones_for(OP, xi)?;
        self.record(Rec::RmsOnes { x: xi, ones, eps })
    }

    /// A ones vector over the last axis of node `xi`, on the backend.
    fn ones_for(&self, op: &'static str, xi: usize) -> Result<Tensor, OjasError> {
        let Some(&dim) = self.values[xi].shape().last() else {
            return Err(OjasError::OutOfRange {
                op,
                detail: "a scalar has no axis to normalize".to_string(),
            });
        };
        self.fill(&[dim], 1.0)
    }

    /// EmbeddingGemma 2's per-head Q/K/V RMSNorm
    /// ([`ojas_core::BackendModule::rms_qkv_norm_forward`]) as three [`Tape::rms_norm`]
    /// records: Q and K against their weights when they have one and
    /// weightless when they do not, and V always weightless. The gradients
    /// are [`ojas_core::BackendModule::rms_norm_backward`]'s, so this needs no backward of
    /// its own on any backend and no second RMSNorm gradient anywhere.
    ///
    /// Every variable is checked before any record is made, so a refusal
    /// leaves nothing on the tape.
    pub fn rms_qkv_norm(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        q_weight: Option<Var>,
        k_weight: Option<Var>,
        eps: f32,
    ) -> Result<(Var, Var, Var), OjasError> {
        const OP: &str = "Tape::rms_qkv_norm";
        for var in [Some(q), Some(k), Some(v), q_weight, k_weight]
            .into_iter()
            .flatten()
        {
            self.index(var, OP)?;
        }
        let qn = match q_weight {
            Some(w) => self.rms_norm(q, w, eps)?,
            None => self.rms_norm_weightless(q, eps)?,
        };
        let kn = match k_weight {
            Some(w) => self.rms_norm(k, w, eps)?,
            None => self.rms_norm_weightless(k, eps)?,
        };
        let vn = self.rms_norm_weightless(v, eps)?;
        Ok((qn, kn, vn))
    }

    /// Executes or returns rope.
    pub fn rope(&mut self, x: Var, cos: Tensor, sin: Tensor) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::rope")?;
        let cos = self.place(cos)?;
        let sin = self.place(sin)?;
        self.record(Rec::Rope { x, cos, sin })
    }

    /// Causal attention ([`ojas_core::BackendModule::causal_sdpa_forward`]): `q` `[B, H, T, D]`,
    /// `k` and `v` `[B, Hkv, T, D]`, and an optional sliding `window`. The
    /// row log-sum-exp is kept on the tape for the backward.
    ///
    /// On Metal a head dim of 257 to 512 runs the forward (the 512 kernel)
    /// and records, but the Metal backward stops at 256
    /// (`ojas_core::backend_contract::METAL_MAX_GENERAL_HEAD_DIM`): `backward` fails with
    /// `OjasError::UnsupportedHeadDim`, so training at those widths fails at
    /// the first backward. The tape itself does not check the device limit.
    pub fn causal_sdpa(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        window: Option<usize>,
    ) -> Result<Var, OjasError> {
        let q = self.index(q, "Tape::causal_sdpa")?;
        let k = self.index(k, "Tape::causal_sdpa")?;
        let v = self.index(v, "Tape::causal_sdpa")?;
        self.record(Rec::Sdpa {
            q,
            k,
            v,
            out: self.values.len(),
            lse: None,
            window,
        })
    }

    /// General attention ([`ojas_core::BackendModule::attention_forward_saving`]): bidirectional
    /// unless `causal`, `q` `[B, H, Tq, D]`, `k` and `v` `[B, Hkv, Tk, D]`,
    /// an optional additive score `bias` (a variable, so it takes a gradient
    /// unless it is frozen), optional `U32` `key_lens` `[B]`, and an optional
    /// sliding `window` with `causal`. The row log-sum-exp is kept on the
    /// tape for the backward.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        bias: Option<Var>,
        key_lens: Option<Tensor>,
        causal: bool,
        window: Option<usize>,
    ) -> Result<Var, OjasError> {
        self.attention_with(q, k, v, bias, key_lens, causal, window, None, None)
    }

    /// [`Tape::attention`] with [`AttentionOpts::scale`] and
    /// [`AttentionOpts::radius`]: `scale` multiplies the scores (`None` is
    /// `1 / sqrt(D)`; EmbeddingGemma 2 passes `Some(1.0)`), and `radius` is
    /// a symmetric sliding band `|i - j| <= radius`, which the backend
    /// accepts only for a bidirectional call with `Tq == Tk` and no window.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_with(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        bias: Option<Var>,
        key_lens: Option<Tensor>,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        radius: Option<usize>,
    ) -> Result<Var, OjasError> {
        self.attention_with_opts(
            q, k, v, bias, key_lens, causal, window, scale, radius, false,
        )
    }

    /// [`Tape::attention_with`] with an optional rank-4 `DType::Bool`
    /// visibility `mask` (`[Bm, Hm, Tqm, Tk]`, non-zero allows, `0` hides).
    /// The mask is treated as a non-differentiable constant and preserved
    /// across checkpoint recomputation.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_masked(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        bias: Option<Var>,
        key_lens: Option<Tensor>,
        mask: Option<Tensor>,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        radius: Option<usize>,
    ) -> Result<Var, OjasError> {
        self.attention_inner(
            q, k, v, bias, key_lens, mask, causal, window, scale, radius, false,
        )
    }

    /// [`Tape::attention_with`] with [`AttentionOpts::allow_neg_inf_bias`]:
    /// when `allow_neg_inf_bias` is `true`, `-inf` entries in `bias` mask out
    /// the corresponding key positions in softmax and receive `0.0` gradient
    /// while `NaN` and `+inf` still fail with [`OjasError::NonFinite`].
    #[allow(clippy::too_many_arguments)]
    pub fn attention_with_opts(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        bias: Option<Var>,
        key_lens: Option<Tensor>,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        radius: Option<usize>,
        allow_neg_inf_bias: bool,
    ) -> Result<Var, OjasError> {
        self.attention_inner(
            q,
            k,
            v,
            bias,
            key_lens,
            None,
            causal,
            window,
            scale,
            radius,
            allow_neg_inf_bias,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_inner(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        bias: Option<Var>,
        key_lens: Option<Tensor>,
        mask: Option<Tensor>,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        radius: Option<usize>,
        allow_neg_inf_bias: bool,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::attention";
        let q = self.index(q, OP)?;
        let k = self.index(k, OP)?;
        let v = self.index(v, OP)?;
        let bias = bias.map(|b| self.index(b, OP)).transpose()?;
        let key_lens = key_lens.map(|t| self.place(t)).transpose()?;
        let mask = mask.map(|t| self.place(t)).transpose()?;
        self.record(Rec::Attn {
            q,
            k,
            v,
            bias,
            key_lens,
            mask,
            out: self.values.len(),
            lse: None,
            causal,
            window,
            scale,
            radius,
            cu_seqlens: None,
            allow_neg_inf_bias,
        })
    }

    /// Packed multi-sequence causal attention over `[1, H, T_total, D]` with
    /// segment boundaries `cu_seqlens` (strictly increasing, `0..=T_total`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_packed(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        cu_seqlens: Vec<u32>,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::attention_packed";
        let q = self.index(q, OP)?;
        let k = self.index(k, OP)?;
        let v = self.index(v, OP)?;
        self.record(Rec::Attn {
            q,
            k,
            v,
            bias: None,
            key_lens: None,
            mask: None,
            out: self.values.len(),
            lse: None,
            causal,
            window,
            scale,
            radius: None,
            cu_seqlens: Some(cu_seqlens),
            allow_neg_inf_bias: false,
        })
    }

    /// Executes or returns per head gate.
    pub fn per_head_gate(&mut self, x: Var, w: Var, b: Var, attn: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::per_head_gate")?;
        let w = self.index(w, "Tape::per_head_gate")?;
        let b = self.index(b, "Tape::per_head_gate")?;
        let attn = self.index(attn, "Tape::per_head_gate")?;
        self.record(Rec::Gate {
            x,
            w,
            b,
            attn,
            scales: None,
        })
    }

    /// Executes or returns value residual.
    pub fn value_residual(&mut self, v: Var, v0: Var, lambda: Var) -> Result<Var, OjasError> {
        let v = self.index(v, "Tape::value_residual")?;
        let v0 = self.index(v0, "Tape::value_residual")?;
        let lambda = self.index(lambda, "Tape::value_residual")?;
        self.record(Rec::Vres { v, v0, lambda })
    }

    /// The gated delta rule (`ojas_core::BackendModule::chunked_gdn_forward`) from a zero
    /// initial state: `q`, `k` `[B, T, H, Dk]`, `v` `[B, T, H, Dv]`, `g` (log
    /// decay) and `beta` `[B, T, H]`. The result is the output `[B, T, H,
    /// Dv]`; the final state is dropped. The record keeps the forward's
    /// checkpoints, `B * H * ceil(T / 64) * Dk * Dv` values, for the
    /// backward.
    pub fn chunked_gdn(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        g: Var,
        beta: Var,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::chunked_gdn";
        let (q, k, v, g, beta) = (
            self.index(q, OP)?,
            self.index(k, OP)?,
            self.index(v, OP)?,
            self.index(g, OP)?,
            self.index(beta, OP)?,
        );
        self.record(Rec::Gdn {
            q,
            k,
            v,
            g,
            beta,
            checkpoints: None,
            cu_seqlens: None,
        })
    }

    /// Packed multi-sequence gated delta rule resetting state to zero at every
    /// boundary in `cu_seqlens`.
    pub fn chunked_gdn_packed(
        &mut self,
        q: Var,
        k: Var,
        v: Var,
        g: Var,
        beta: Var,
        cu_seqlens: Vec<u32>,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::chunked_gdn_packed";
        let (q, k, v, g, beta) = (
            self.index(q, OP)?,
            self.index(k, OP)?,
            self.index(v, OP)?,
            self.index(g, OP)?,
            self.index(beta, OP)?,
        );
        self.record(Rec::Gdn {
            q,
            k,
            v,
            g,
            beta,
            checkpoints: None,
            cu_seqlens: Some(cu_seqlens),
        })
    }

    /// Depthwise causal conv over time then SiLU
    /// ([`ojas_core::BackendModule::causal_conv1d_silu_forward`]): `x` `[B, T, C]`, `w`
    /// `[C, K]`, from a zero state.
    pub fn causal_conv1d_silu(&mut self, x: Var, w: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::causal_conv1d_silu")?;
        let w = self.index(w, "Tape::causal_conv1d_silu")?;
        self.record(Rec::Conv1d {
            x,
            w,
            cu_seqlens: None,
        })
    }

    /// Packed depthwise causal conv + SiLU resetting conv taps at every
    /// boundary in `cu_seqlens`.
    pub fn causal_conv1d_silu_packed(
        &mut self,
        x: Var,
        w: Var,
        cu_seqlens: Vec<u32>,
    ) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::causal_conv1d_silu_packed")?;
        let w = self.index(w, "Tape::causal_conv1d_silu_packed")?;
        self.record(Rec::Conv1d {
            x,
            w,
            cu_seqlens: Some(cu_seqlens),
        })
    }

    /// Gated RMSNorm ([`ojas_core::BackendModule::gated_rms_norm_forward`]): `x` normalized
    /// over its last axis, times `w`, times `silu(z)`.
    pub fn gated_rms_norm(&mut self, x: Var, z: Var, w: Var, eps: f32) -> Result<Var, OjasError> {
        const OP: &str = "Tape::gated_rms_norm";
        let (x, z, w) = (self.index(x, OP)?, self.index(z, OP)?, self.index(w, OP)?);
        self.record(Rec::GatedRms { x, z, w, eps })
    }

    /// Partial RoPE ([`ojas_core::BackendModule::rope_partial_forward`]): `x` `[B, T, H, D]`,
    /// `cos` and `sin` `[T, R]`; the leading `R` of each head turn. Text-only
    /// MRoPE tables come from `ojas_core::mrope_text_tables`.
    pub fn rope_partial(&mut self, x: Var, cos: Tensor, sin: Tensor) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::rope_partial")?;
        let cos = self.place(cos)?;
        let sin = self.place(sin)?;
        self.record(Rec::RopePartial { x, cos, sin })
    }

    /// Elementwise sigmoid ([`ojas_core::BackendFloat::sigmoid_forward`]).
    pub fn sigmoid(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::sigmoid")?;
        self.record(Rec::Sigmoid { x })
    }

    /// The gated delta rule's log decay ([`ojas_core::BackendModule::gdn_log_decay_forward`]):
    /// `-exp(a_log) * softplus(a + dt_bias)`, `a` `[..., H]`, `a_log` and
    /// `dt_bias` `[H]`. Its output is the `g` of [`Tape::chunked_gdn`].
    pub fn gdn_log_decay(&mut self, a: Var, a_log: Var, dt_bias: Var) -> Result<Var, OjasError> {
        const OP: &str = "Tape::gdn_log_decay";
        let (a, a_log, dt_bias) = (
            self.index(a, OP)?,
            self.index(a_log, OP)?,
            self.index(dt_bias, OP)?,
        );
        self.record(Rec::GdnDecay { a, a_log, dt_bias })
    }

    /// Executes or returns silu.
    pub fn silu(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::silu")?;
        self.record(Rec::Silu { x })
    }

    /// Fused SwiGLU activation (`silu(gate) * up`) via
    /// [`ojas_core::BackendModule::swiglu_forward`].
    pub fn swiglu(&mut self, gate: Var, up: Var) -> Result<Var, OjasError> {
        const OP: &str = "Tape::swiglu";
        let (gate, up) = (self.index(gate, OP)?, self.index(up, OP)?);
        self.record(Rec::Swiglu { gate, up })
    }

    /// 2D convolution ([`ojas_core::BackendModule::conv2d_forward`]): `x` `[N, C, H, W]`, `w`
    /// `[O, C / groups, kh, kw]` and an optional bias `b` `[O]`.
    pub fn conv2d(
        &mut self,
        x: Var,
        w: Var,
        b: Option<Var>,
        params: Conv2dParams,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::conv2d";
        let (x, w) = (self.index(x, OP)?, self.index(w, OP)?);
        let b = b.map(|b| self.index(b, OP)).transpose()?;
        self.record(Rec::Conv2d { x, w, b, params })
    }

    /// Transposed 2D convolution ([`ojas_core::BackendModule::conv_transpose2d_forward`]):
    /// `x` `[N, C, H, W]`, `w` `[C, O, kh, kw]` and an optional bias `b`
    /// `[O]`.
    pub fn conv_transpose2d(
        &mut self,
        x: Var,
        w: Var,
        b: Option<Var>,
        params: ConvTranspose2dParams,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::conv_transpose2d";
        let (x, w) = (self.index(x, OP)?, self.index(w, OP)?);
        let b = b.map(|b| self.index(b, OP)).transpose()?;
        self.record(Rec::ConvTranspose2d { x, w, b, params })
    }

    /// Max pooling ([`ojas_core::BackendModule::max_pool2d_forward`]) of `x` `[N, C, H, W]`.
    pub fn max_pool2d(
        &mut self,
        x: Var,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::max_pool2d")?;
        self.record(Rec::MaxPool2d { x, kernel, stride })
    }

    /// Average pooling ([`ojas_core::BackendModule::avg_pool2d_forward`]) of
    /// `x` `[N, C, H, W]`; global average pooling is `kernel = stride = [H, W]`.
    pub fn avg_pool2d(
        &mut self,
        x: Var,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::avg_pool2d")?;
        self.record(Rec::AvgPool2d { x, kernel, stride })
    }

    /// BatchNorm2d ([`ojas_core::BackendModule::batch_norm_forward`]) of `x`
    /// `[N, C, H, W]` with `w` and `b` `[C]`.
    ///
    /// The running statistics are not variables: the caller passes the
    /// current ones in (a host tensor on a device backend is uploaded, as a
    /// leaf is) and, in training mode, gets the updated ones back beside the
    /// output to pass to the next step. Nothing on the tape holds or mutates
    /// them, and no gradient flows to them. Eval mode (`training == false`)
    /// normalises with the given statistics as constants, updates nothing and
    /// returns `None`. The backward reads the statistics the forward saved.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm2d(
        &mut self,
        x: Var,
        w: Var,
        b: Var,
        running_mean: &Tensor,
        running_var: &Tensor,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> Result<(Var, Option<RunningStats>), OjasError> {
        const OP: &str = "Tape::batch_norm2d";
        let (x, w, b) = (self.index(x, OP)?, self.index(w, OP)?, self.index(b, OP)?);
        let rec = Rec::BatchNorm2d {
            x,
            w,
            b,
            running_mean: self.place(running_mean.clone())?,
            running_var: self.place(running_var.clone())?,
            training,
            momentum,
            eps,
            saved: None,
            updated: None,
        };
        let (value, mut rec) = self.run_op(rec)?;
        let updated = match &mut rec {
            Rec::BatchNorm2d { updated, .. } => updated.take(),
            _ => None,
        };
        let stored = if self.grad_enabled { rec } else { Rec::Frozen };
        Ok((self.push(value, stored), updated))
    }

    /// LayerNorm ([`ojas_core::BackendModule::layer_norm_forward`]) of `x` `[..., dim]` over
    /// its last axis, with `w` and `b` `[dim]`.
    pub fn layer_norm(&mut self, x: Var, w: Var, b: Var, eps: f32) -> Result<Var, OjasError> {
        const OP: &str = "Tape::layer_norm";
        let (x, w, b) = (self.index(x, OP)?, self.index(w, OP)?, self.index(b, OP)?);
        self.record(Rec::LayerNorm { x, w, b, eps })
    }

    /// LayerNorm across the channel axis ([`ojas_core::BackendModule::channel_layer_norm_forward`])
    /// of `x` `[N, C, ...]`, with `w` and `b` `[C]`.
    pub fn channel_layer_norm(
        &mut self,
        x: Var,
        w: Var,
        b: Var,
        eps: f32,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::channel_layer_norm";
        let (x, w, b) = (self.index(x, OP)?, self.index(w, OP)?, self.index(b, OP)?);
        self.record(Rec::ChannelLayerNorm { x, w, b, eps })
    }

    /// GroupNorm ([`ojas_core::BackendModule::group_norm_forward`]) of `x` `[N, C, H, W]`
    /// into `groups` channel groups, with `w` and `b` `[C]`.
    pub fn group_norm(
        &mut self,
        x: Var,
        w: Var,
        b: Var,
        groups: usize,
        eps: f32,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::group_norm";
        let (x, w, b) = (self.index(x, OP)?, self.index(w, OP)?, self.index(b, OP)?);
        self.record(Rec::GroupNorm {
            x,
            w,
            b,
            groups,
            eps,
        })
    }

    /// Bilinear resampling ([`ojas_core::BackendModule::interpolate_bilinear_forward`]) of
    /// `x` `[N, C, H, W]` to `out_size`.
    pub fn interpolate_bilinear(
        &mut self,
        x: Var,
        out_size: [usize; 2],
        align_corners: bool,
    ) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::interpolate_bilinear")?;
        self.record(Rec::Bilinear {
            x,
            out_size,
            align_corners,
        })
    }

    /// Interleaved RoPE ([`ojas_core::BackendModule::rope_interleaved_forward`]): `x` `[..., D]`
    /// rotated pairwise with `cos` and `sin`.
    pub fn rope_interleaved(&mut self, x: Var, cos: Tensor, sin: Tensor) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::rope_interleaved")?;
        let cos = self.place(cos)?;
        let sin = self.place(sin)?;
        self.record(Rec::RopeInterleaved { x, cos, sin })
    }

    /// Concatenate `inputs` along `axis` ([`ojas_core::BackendFloat::concat`]).
    pub fn concat(&mut self, inputs: &[Var], axis: usize) -> Result<Var, OjasError> {
        const OP: &str = "Tape::concat";
        if inputs.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "concat requires at least one input".to_string(),
            });
        }
        let mut indices = Vec::with_capacity(inputs.len());
        let mut lens = Vec::with_capacity(inputs.len());
        for &v in inputs {
            let i = self.index(v, OP)?;
            let shape = self.values[i].shape();
            if axis >= shape.len() {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!("axis {axis} is not below rank {}", shape.len()),
                });
            }
            lens.push(shape[axis]);
            indices.push(i);
        }
        self.record(Rec::Concat {
            inputs: indices,
            axis,
            lens,
        })
    }

    /// Narrow `x` to rows `start..start + len` along `axis` ([`ojas_core::BackendFloat::slice`]).
    pub fn slice(
        &mut self,
        x: Var,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Var, OjasError> {
        let xi = self.index(x, "Tape::slice")?;
        let in_shape = self.values[xi].shape().to_vec();
        self.record(Rec::Slice {
            x: xi,
            axis,
            start,
            len,
            in_shape,
        })
    }

    /// Elementwise `a - b` ([`ojas_core::BackendFloat::sub_forward`]).
    pub fn sub(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::sub")?;
        let b = self.index(b, "Tape::sub")?;
        self.record(Rec::Sub { a, b })
    }

    /// Elementwise `a / b` ([`ojas_core::BackendFloat::div_forward`]).
    pub fn div(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::div")?;
        let b = self.index(b, "Tape::div")?;
        self.record(Rec::Div { a, b })
    }

    /// Elementwise `x^exponent` ([`ojas_core::BackendFloat::pow_forward`]).
    pub fn pow(&mut self, x: Var, exponent: f32) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::pow")?;
        self.record(Rec::Pow { x, exponent })
    }

    /// Elementwise `sqrt(x)` ([`ojas_core::BackendFloat::sqrt_forward`]).
    pub fn sqrt(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::sqrt")?;
        self.record(Rec::Sqrt { x, out: 0 })
    }

    /// Elementwise `exp(x)` ([`ojas_core::BackendFloat::exp_forward`]).
    pub fn exp(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::exp")?;
        self.record(Rec::Exp { x, out: 0 })
    }

    /// Elementwise `ln(x)` ([`ojas_core::BackendFloat::log_forward`]).
    pub fn log(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::log")?;
        self.record(Rec::Log { x })
    }

    /// Elementwise numerically stable `ln(1 + exp(x))`
    /// ([`ojas_core::BackendFloat::softplus_forward`]).
    pub fn softplus(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::softplus")?;
        self.record(Rec::Softplus { x })
    }

    /// Sum of per-token log-probabilities of `targets` under `logits`, skipping
    /// `ignore` positions ([`ojas_core::BackendFloat::sequence_log_probs_forward`]).
    pub fn sequence_log_probs(
        &mut self,
        logits: Var,
        targets: Tensor,
        ignore: Option<u32>,
    ) -> Result<Var, OjasError> {
        let logits = self.index(logits, "Tape::sequence_log_probs")?;
        let targets = self.place(targets)?;
        self.record(Rec::SequenceLogProbs {
            logits,
            targets,
            ignore,
        })
    }

    /// Deterministic seeded inverted dropout ([`ojas_core::BackendFloat::dropout_forward`]).
    pub fn dropout(&mut self, x: Var, p: f32, seed: u64, stream: u64) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::dropout")?;
        self.record(Rec::Dropout {
            x,
            p,
            seed,
            stream,
            mask: None,
        })
    }

    /// Scalar `[1]` mean squared error ([`ojas_core::BackendModule::mse_loss_forward`]).
    pub fn mse_loss(&mut self, pred: Var, target: Var) -> Result<Var, OjasError> {
        let pred = self.index(pred, "Tape::mse_loss")?;
        let target = self.index(target, "Tape::mse_loss")?;
        self.record(Rec::MseLoss { pred, target })
    }

    /// Scalar `[1]` mean absolute error ([`ojas_core::BackendModule::l1_loss_forward`]).
    pub fn l1_loss(&mut self, pred: Var, target: Var) -> Result<Var, OjasError> {
        let pred = self.index(pred, "Tape::l1_loss")?;
        let target = self.index(target, "Tape::l1_loss")?;
        self.record(Rec::L1Loss { pred, target })
    }

    /// Scalar `[1]` Huber loss ([`ojas_core::BackendModule::huber_loss_forward`]).
    pub fn huber_loss(&mut self, pred: Var, target: Var, delta: f32) -> Result<Var, OjasError> {
        let pred = self.index(pred, "Tape::huber_loss")?;
        let target = self.index(target, "Tape::huber_loss")?;
        self.record(Rec::HuberLoss {
            pred,
            target,
            delta,
        })
    }

    /// Broadcasted `a - b` ([`ojas_core::BackendFloat::broadcast_sub_forward`]).
    pub fn broadcast_sub(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::broadcast_sub")?;
        let b = self.index(b, "Tape::broadcast_sub")?;
        self.record(Rec::BroadcastSub { a, b })
    }

    /// Broadcasted `a / b` ([`ojas_core::BackendFloat::broadcast_div_forward`]).
    pub fn broadcast_div(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::broadcast_div")?;
        let b = self.index(b, "Tape::broadcast_div")?;
        self.record(Rec::BroadcastDiv { a, b })
    }

    /// Elementwise `|x|` ([`ojas_core::BackendFloat::abs_forward`]).
    pub fn abs(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::abs")?;
        self.record(Rec::Abs { x })
    }

    /// Elementwise `-x` ([`ojas_core::BackendFloat::neg_forward`]).
    pub fn neg(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::neg")?;
        self.record(Rec::Neg { x })
    }

    /// Elementwise `clamp(x, min, max)` ([`ojas_core::BackendFloat::clamp_forward`]).
    pub fn clamp(&mut self, x: Var, min: f32, max: f32) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::clamp")?;
        self.record(Rec::Clamp { x, min, max })
    }

    /// Maximum of `x` over `axis`, removing it ([`ojas_core::BackendFloat::reduce_max`]).
    pub fn reduce_max(&mut self, x: Var, axis: usize) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::reduce_max")?;
        self.record(Rec::ReduceMax { x, axis })
    }

    /// Minimum of `x` over `axis`, removing it ([`ojas_core::BackendFloat::reduce_min`]).
    pub fn reduce_min(&mut self, x: Var, axis: usize) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::reduce_min")?;
        self.record(Rec::ReduceMin { x, axis })
    }

    /// Log-softmax over the last axis ([`ojas_core::BackendFloat::log_softmax_forward`]).
    pub fn log_softmax(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::log_softmax")?;
        self.record(Rec::LogSoftmax { x, out: 0 })
    }

    /// General and batched matrix multiplication `a @ b` ([`ojas_core::BackendModule::matmul_forward`]).
    pub fn matmul(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::matmul")?;
        let b = self.index(b, "Tape::matmul")?;
        self.record(Rec::Matmul { a, b })
    }

    /// Scalar `[1]` binary cross-entropy loss ([`ojas_core::BackendModule::bce_loss_forward`]).
    pub fn bce_loss(&mut self, pred: Var, target: Var) -> Result<Var, OjasError> {
        let pred = self.index(pred, "Tape::bce_loss")?;
        let target = self.index(target, "Tape::bce_loss")?;
        self.record(Rec::BceLoss { pred, target })
    }

    /// Configurable binary cross-entropy loss with optional `pos_weight`,
    /// per-element `weight`, `mask`, and reduction
    /// ([`ojas_core::BackendModule::bce_loss_with_opts_forward`]).
    pub fn bce_loss_with_opts(
        &mut self,
        pred: Var,
        target: Var,
        reduction: ojas_core::LossReduction,
        pos_weight: Option<Tensor>,
        weight: Option<Tensor>,
        mask: Option<Tensor>,
    ) -> Result<Var, OjasError> {
        let pred = self.index(pred, "Tape::bce_loss_with_opts")?;
        let target = self.index(target, "Tape::bce_loss_with_opts")?;
        let pos_weight = pos_weight.map(|t| self.place(t)).transpose()?;
        let weight = weight.map(|t| self.place(t)).transpose()?;
        let mask = mask.map(|t| self.place(t)).transpose()?;
        self.record(Rec::BceLossWithOpts {
            pred,
            target,
            reduction,
            pos_weight,
            weight,
            mask,
        })
    }

    /// Scalar `[1]` fused binary cross-entropy with logits ([`ojas_core::BackendModule::bce_with_logits_forward`]).
    pub fn bce_with_logits(&mut self, logits: Var, target: Var) -> Result<Var, OjasError> {
        let logits = self.index(logits, "Tape::bce_with_logits")?;
        let target = self.index(target, "Tape::bce_with_logits")?;
        self.record(Rec::BceWithLogits { logits, target })
    }

    /// Configurable fused binary cross-entropy with logits supporting optional
    /// `pos_weight`, per-element `weight`, `mask`, and reduction
    /// ([`ojas_core::BackendModule::bce_with_logits_with_opts_forward`]).
    pub fn bce_with_logits_with_opts(
        &mut self,
        logits: Var,
        target: Var,
        reduction: ojas_core::LossReduction,
        pos_weight: Option<Tensor>,
        weight: Option<Tensor>,
        mask: Option<Tensor>,
    ) -> Result<Var, OjasError> {
        let logits = self.index(logits, "Tape::bce_with_logits_with_opts")?;
        let target = self.index(target, "Tape::bce_with_logits_with_opts")?;
        let pos_weight = pos_weight.map(|t| self.place(t)).transpose()?;
        let weight = weight.map(|t| self.place(t)).transpose()?;
        let mask = mask.map(|t| self.place(t)).transpose()?;
        self.record(Rec::BceWithLogitsWithOpts {
            logits,
            target,
            reduction,
            pos_weight,
            weight,
            mask,
        })
    }

    /// Elementwise numerically stable `log(sigmoid(x))`
    /// ([`ojas_core::BackendModule::log_sigmoid_forward`]).
    pub fn log_sigmoid(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::log_sigmoid")?;
        self.record(Rec::LogSigmoid { x })
    }

    /// Scalar `[1]` Kullback-Leibler divergence loss ([`ojas_core::BackendModule::kl_div_forward`]).
    pub fn kl_div(&mut self, log_probs: Var, targets: Var) -> Result<Var, OjasError> {
        let log_probs = self.index(log_probs, "Tape::kl_div")?;
        let targets = self.index(targets, "Tape::kl_div")?;
        self.record(Rec::KlDiv { log_probs, targets })
    }

    /// Scalar `[1]` negative log-likelihood loss ([`ojas_core::BackendModule::nll_loss_forward`]).
    pub fn nll_loss(
        &mut self,
        log_probs: Var,
        targets: Tensor,
        ignore_index: Option<u32>,
    ) -> Result<Var, OjasError> {
        let log_probs = self.index(log_probs, "Tape::nll_loss")?;
        let targets = self.place(targets)?;
        self.record(Rec::NllLoss {
            log_probs,
            targets,
            ignore_index,
        })
    }

    /// The masked mean over time ([`ojas_core::BackendFloat::seq_mean_forward`]): `x`
    /// `[B, T, D]` and `U32` `key_lens` `[B]`, giving `[B, D]`. The lengths
    /// are a constant, placed on the backend like [`Tape::rope`]'s tables,
    /// and the gradient reaching `x` is
    /// `grad[b, d] / min(key_lens[b], T)` on the rows the mean read and zero
    /// past them ([`ojas_core::BackendFloat::seq_mean_backward`]).
    pub fn seq_mean(&mut self, x: Var, key_lens: Tensor) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::seq_mean")?;
        let key_lens = self.place(key_lens)?;
        self.record(Rec::SeqMean { x, key_lens })
    }

    /// `x / max(||x||, eps)` over the last axis of `x` `[rows, dim]`
    /// ([`ojas_core::BackendFloat::l2_normalize_forward`]). A Matryoshka prefix is
    /// [`Tape::slice`] first and then this, so both halves of the embedding
    /// head take a gradient. Below the clamp the gradient is
    /// `grad / eps`, the Jacobian of the linear `x / eps` the forward
    /// computed there ([`ojas_core::BackendFloat::l2_normalize_backward`]).
    pub fn l2_normalize(&mut self, x: Var, eps: f32) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::l2_normalize")?;
        self.record(Rec::L2Norm { x, eps })
    }

    /// The exact ReLU (`max(x, 0)`) ([`ojas_core::BackendFloat::relu_forward`]).
    pub fn relu(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::relu")?;
        self.record(Rec::Relu { x })
    }

    /// Elementwise `tanh` ([`ojas_core::BackendFloat::tanh_forward`]). The
    /// backward reads this node's own value: `grad * (1 - y^2)`.
    pub fn tanh(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::tanh")?;
        self.record(Rec::Tanh { x, out: 0 })
    }

    /// The sum of `x` over `axis`, removing it
    /// ([`ojas_core::BackendFloat::reduce_sum`]). The gradient is spread back
    /// along the axis.
    pub fn reduce_sum(&mut self, x: Var, axis: usize) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::reduce_sum")?;
        self.record(Rec::ReduceSum {
            x,
            axis,
            in_shape: Vec::new(),
        })
    }

    /// The mean of `x` over `axis`, removing it
    /// ([`ojas_core::BackendFloat::reduce_mean`]). The gradient is spread back
    /// along the axis and divided by its extent.
    pub fn reduce_mean(&mut self, x: Var, axis: usize) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::reduce_mean")?;
        self.record(Rec::ReduceMean {
            x,
            axis,
            in_shape: Vec::new(),
        })
    }

    /// The exact GELU ([`ojas_core::BackendFloat::gelu_erf_forward`]).
    pub fn gelu_erf(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::gelu_erf")?;
        self.record(Rec::Gelu { x })
    }

    /// The tanh-approximate GELU ([`ojas_core::BackendFloat::gelu_tanh_forward`]), torch's
    /// `F.gelu(x, approximate="tanh")`.
    pub fn gelu_tanh(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::gelu_tanh")?;
        self.record(Rec::GeluTanh { x })
    }

    /// `x @ w^T + b` ([`ojas_core::BackendModule::linear_bias_forward`]): `x` `[..., in]`, `w`
    /// `[out, in]` and `b` `[out]`.
    pub fn linear_bias(&mut self, x: Var, w: Var, b: Var) -> Result<Var, OjasError> {
        const OP: &str = "Tape::linear_bias";
        let (x, w, b) = (self.index(x, OP)?, self.index(w, OP)?, self.index(b, OP)?);
        self.record(Rec::LinearBias { x, w, b })
    }

    /// `a + b` with numpy broadcasting ([`ojas_core::BackendFloat::broadcast_add_forward`]).
    /// Each operand's gradient is summed back to its own shape.
    pub fn broadcast_add(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::broadcast_add")?;
        let b = self.index(b, "Tape::broadcast_add")?;
        self.record(Rec::BroadcastAdd { a, b })
    }

    /// `a * b` with numpy broadcasting ([`ojas_core::BackendFloat::broadcast_mul_forward`]).
    pub fn broadcast_mul(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::broadcast_mul")?;
        let b = self.index(b, "Tape::broadcast_mul")?;
        self.record(Rec::BroadcastMul { a, b })
    }

    /// `x * scale` ([`ojas_core::BackendFloat::scale_forward`]) for a finite constant
    /// `scale`; its gradient is the incoming one times `scale`.
    pub fn scale(&mut self, x: Var, scale: f32) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::scale")?;
        self.record(Rec::Scale { x, scale })
    }

    /// Softmax over the last axis ([`ojas_core::BackendFloat::softmax_forward`]).
    pub fn softmax(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::softmax")?;
        self.record(Rec::Softmax { x, out: 0 })
    }

    /// Row-wise argmax of `x` (`[rows, cols]` -> `U32` `[rows]`) via
    /// [`ojas_core::BackendInt::argmax_rows`].
    ///
    /// Argmax is non-differentiable, so the returned variable is recorded as
    /// frozen ([`Grad::Frozen`]).
    pub fn argmax(&mut self, x: Var) -> Result<Var, OjasError> {
        let idx = self.index(x, "Tape::argmax")?;
        let out = self.backend.argmax_rows(&self.values[idx])?;
        Ok(self.push(out, Rec::Frozen))
    }

    /// Executes or returns mul.
    pub fn mul(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::mul")?;
        let b = self.index(b, "Tape::mul")?;
        self.record(Rec::Mul { a, b })
    }

    /// Executes or returns add.
    pub fn add(&mut self, x: Var, y: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::add")?;
        let y = self.index(y, "Tape::add")?;
        self.record(Rec::Add { x, y })
    }

    /// View `x` as `shape`. The element count must match. Rank may change.
    /// `x` must be contiguous; no bytes are copied or read.
    pub fn reshape(&mut self, x: Var, shape: &[usize]) -> Result<Var, OjasError> {
        let src = self.index(x, "Tape::reshape")?;
        let src_shape = self.values[src].shape().to_vec();
        self.record(Rec::Reshape {
            src,
            src_shape,
            shape: shape.to_vec(),
        })
    }

    /// Reorder the axes of `x`: output axis `i` is input axis `dims[i]`, as
    /// in `torch.permute`. The result is a contiguous copy made by the
    /// backend, which is how `[B, T, H, D]` reaches `[B, H, T, D]` and back.
    /// Backward permutes the gradient by [`inverse_permutation`]`(dims)`.
    /// Invalid `dims` are refused by the backend and nothing is recorded.
    pub fn permute(&mut self, x: Var, dims: &[usize]) -> Result<Var, OjasError> {
        let src = self.index(x, "Tape::permute")?;
        // Checked here too, so `inverse_permutation` cannot index out of
        // range whatever the backend validates.
        permute_output_shape("Tape::permute", self.values[src].shape(), dims)?;
        let inverse = inverse_permutation(dims);
        self.record(Rec::Permute { src, inverse })
    }

    /// Executes or returns cross entropy.
    pub fn cross_entropy(
        &mut self,
        logits: Var,
        targets: Tensor,
        ignore: Option<u32>,
    ) -> Result<Var, OjasError> {
        let logits = self.index(logits, "Tape::cross_entropy")?;
        let targets = self.place(targets)?;
        self.record(Rec::Ce {
            logits,
            targets,
            ignore,
        })
    }

    /// Mean cross-entropy of `linear(x, w)` through the backend's fused
    /// [`ojas_core::BackendModule::linear_cross_entropy_mean`], which never holds the full
    /// `[N, V]` logits.
    ///
    /// `x` is `[N, d]`, `w` is `[V, d]` (the tied embedding), `targets` is
    /// `[N]` `U32`. The forward call asks for the gradient of each operand
    /// that is not frozen ([`Tape::frozen_leaf`]): a frozen tied head takes
    /// no `[V, d]` gradient, computed or charged. Backward only scales them
    /// by the upstream gradient (the seed of
    /// [`Tape::backward_seeded`] when the loss is the root). A backend that
    /// does not implement the op returns its error, normally
    /// [`OjasError::Unsupported`]; this method does not fall back to the
    /// unfused path, and records nothing on any error.
    pub fn linear_cross_entropy(
        &mut self,
        x: Var,
        w: Var,
        targets: Tensor,
        ignore: Option<u32>,
        chunk: CeChunk,
    ) -> Result<Var, OjasError> {
        const OP: &str = "Tape::linear_cross_entropy";
        let x = self.index(x, OP)?;
        let w = self.index(w, OP)?;
        let targets = self.place(targets)?;
        self.record(Rec::LinearCe {
            x,
            w,
            targets,
            ignore,
            chunk,
            grads: None,
        })
    }

    /// The value of [`Tape::linear_cross_entropy`] with nothing recorded:
    /// the same fused forward, asked for no gradient at all, so no `[N, d]`
    /// or `[V, d]` gradient is computed or charged, and no node is pushed
    /// (the tape's length is unchanged, a later [`Tape::backward`] never
    /// visits it). This is the report-only call, e.g. a full-vocabulary loss
    /// logged beside the objective actually trained; it is the same value
    /// bit for bit, since the forward does not depend on which gradients
    /// are asked for. Returns the scalar loss, resident on the backend. The
    /// operand and error contract is [`Tape::linear_cross_entropy`]'s.
    pub fn linear_cross_entropy_value(
        &self,
        x: Var,
        w: Var,
        targets: &Tensor,
        ignore: Option<u32>,
        chunk: CeChunk,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "Tape::linear_cross_entropy_value";
        let x = self.index(x, OP)?;
        let w = self.index(w, OP)?;
        let targets = self.place(targets.clone())?;
        let (loss, _) = self.fused_ce_asking(CeGrads::NONE, x, w, &targets, ignore, chunk)?;
        Ok(loss)
    }

    /// Record a user-defined differentiable operation on the tape.
    ///
    /// All input variables must belong to this tape and must not have been
    /// consumed by [`Tape::linear_acc`]. Forward runs immediately via
    /// [`CustomFunction::forward`]; its saved tensors are retained until
    /// backward, or stripped and recomputed if recorded inside
    /// [`Tape::checkpoint`].
    pub fn custom_op(
        &mut self,
        func: Arc<dyn CustomFunction>,
        inputs: &[Var],
    ) -> Result<Var, OjasError> {
        let op = func.name();
        let mut indices = Vec::with_capacity(inputs.len());
        for &v in inputs {
            indices.push(self.index(v, op)?);
        }
        self.record(Rec::CustomOp {
            func,
            inputs: indices,
            saved: None,
        })
    }

    /// Record `body`'s ops as one checkpointed segment: the tape keeps the
    /// outputs `body` returns and the records of every op it made, but none
    /// of their other values. When the backward walk reaches the segment it
    /// recomputes those values from the records, backpropagates through
    /// them, and drops them (activation checkpointing).
    ///
    /// The forward then holds a segment's outputs instead of every value in
    /// it, and the backward holds one segment's values at a time; each
    /// segment's forward runs twice. The records keep their inputs' indices
    /// and the small tensors they were given (token ids, RoPE tables,
    /// targets); the tensors a forward returns beside its value
    /// (attention's `lse`, the gate's `scales`, GDN state checkpoints, fused
    /// cross-entropy gradients) are dropped and recomputed.
    ///
    /// The returned variables stand for `body`'s outputs, in order; the
    /// variables `body` made are gone, so use only the returned ones. On a
    /// backend whose ops give the same bits for the same inputs (every
    /// backend under `Numerics::Exact`, and the CPU under either numerics)
    /// the gradients are equal bit for bit to recording `body` directly:
    /// the replay makes the same records in the same order, and each input
    /// receives its contributions in the order the direct walk adds them.
    ///
    /// Refused, with the tape left as it was before the call: an error from
    /// `body`, no outputs, an output `body` did not record or returns twice,
    /// a leaf recorded inside `body` (it could not be recomputed), and a
    /// checkpoint inside `body`.
    pub fn checkpoint<F>(&mut self, body: F) -> Result<Vec<Var>, OjasError>
    where
        F: FnOnce(&mut Self) -> Result<Vec<Var>, OjasError>,
    {
        const OP: &str = "Tape::checkpoint";
        if self.in_segment {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: "a checkpoint inside a checkpointed segment".to_string(),
            });
        }
        if !self.grad_enabled {
            return body(self);
        }
        let autocast = self.backend.autocast_mode()?;
        let start = self.values.len();
        self.in_segment = true;
        self.floor = start;
        let recorded = body(self);
        self.in_segment = false;
        self.floor = 0;
        let outputs = match recorded.and_then(|outs| self.segment_outputs(OP, start, &outs)) {
            Ok(outputs) => outputs,
            Err(err) => {
                self.truncate(start);
                return Err(err);
            }
        };
        let kept: Vec<Tensor> = outputs.iter().map(|&o| self.values[o].clone()).collect();
        let ops = self.ops.drain(start..).map(Rec::stripped).collect();
        self.truncate(start);
        let seg = self.segments.len();
        self.segments.push(Segment {
            start,
            ops,
            outputs: outputs.iter().map(|&o| o - start).collect(),
            pending: vec![None; kept.len()],
            autocast,
        });
        Ok(kept
            .into_iter()
            .enumerate()
            .map(|(part, value)| self.push(value, Rec::Checkpoint { seg, part }))
            .collect())
    }

    /// `outs` as indices, checked: at least one, each recorded at or after
    /// `start`, none twice, and no leaf among the records from `start`.
    fn segment_outputs(
        &self,
        op: &'static str,
        start: usize,
        outs: &[Var],
    ) -> Result<Vec<usize>, OjasError> {
        let refuse = |detail: String| OjasError::Shape { op, detail };
        if outs.is_empty() {
            return Err(refuse(
                "a segment must return at least one output".to_string(),
            ));
        }
        if self.ops[start..]
            .iter()
            .any(|r| matches!(r, Rec::Leaf | Rec::Frozen))
        {
            return Err(refuse(
                "a segment recorded a leaf; record it before the checkpoint".to_string(),
            ));
        }
        let mut seen = Vec::with_capacity(outs.len());
        for &out in outs {
            let index = self.index(out, op)?;
            if index < start {
                return Err(refuse(format!(
                    "output {index} was not recorded by the segment"
                )));
            }
            if seen.contains(&index) {
                return Err(refuse(format!("output {index} is returned twice")));
            }
            seen.push(index);
        }
        Ok(seen)
    }

    /// Run `rec`'s forward on the backend and push the value with the
    /// completed record. Nothing is pushed on an error.
    fn record(&mut self, rec: Rec<B>) -> Result<Var, OjasError> {
        if let Rec::LinearAcc { base, x, w } = rec {
            return self.record_linear_acc(base, x, w);
        }
        let (value, rec) = self.run_op(rec)?;
        if matches!(rec, Rec::LinearQ { .. }) {
            self.dequants += 1;
        }
        let stored = if self.grad_enabled { rec } else { Rec::Frozen };
        Ok(self.push(value, stored))
    }

    /// [`Tape::record`] for a [`Rec::LinearAcc`]: the forward
    /// ([`ojas_core::BackendFloat::linear_accumulate`]) is handed `base`'s own value when
    /// nothing will read that value again, so a backend can add into it in place, and a copy of
    /// the handle otherwise. Either way `base` is consumed once the record is pushed; it is also
    /// consumed when the backend returns an error after taking the value, whose contents are
    /// then unspecified. A call [`ojas_core::shapes::linear_accumulate_dims`] refuses consumes nothing.
    ///
    /// The value is taken only when `base` is at or above [`Tape::floor`] (a replay reads
    /// what is below again), is neither a leaf (a caller's tensor) nor a checkpoint output (its
    /// handle is the segment's returned value, and a replay does not recompute it), is neither
    /// `x` nor `w` (this record reads them in its backward), and no record from `base` on names
    /// it. The walk starts AT `base`, not after it: a record that reads its own output in its
    /// backward (tanh, softmax, both attentions) keeps that output's index in the record
    /// ([`Rec::names`] sees every index a record holds through the one `map_nodes`), so the
    /// producing record is found too; a handover would otherwise let it read the sum. On a LoRA
    /// site the walk covers the few records between the base product and the add.
    fn record_linear_acc(&mut self, base: usize, x: usize, w: usize) -> Result<Var, OjasError> {
        // Refused before `base` is consumed, so a malformed call leaves the tape as it was.
        ojas_core::shapes::linear_accumulate_dims(
            &self.values[base],
            &self.values[x],
            &self.values[w],
        )?;
        let rec = Rec::LinearAcc { base, x, w };
        let takeable = base >= self.floor
            && base != x
            && base != w
            && !matches!(
                self.ops[base],
                Rec::Leaf | Rec::Frozen | Rec::Detach { .. } | Rec::Checkpoint { .. }
            )
            && !self.ops[base..].iter().any(|r| r.names(base));
        if !takeable {
            let (value, rec) = self.run_op(rec)?;
            self.consumed[base] = true;
            let stored = if self.grad_enabled { rec } else { Rec::Frozen };
            return Ok(self.push(value, stored));
        }
        // `x`'s handle holds the slot while `base`'s value is out, and the
        // product's own handle replaces it before this returns: a consumed
        // node keeps its shape (`acc` compares it) and nothing reads it.
        let held = self.values[x].clone();
        let value = std::mem::replace(&mut self.values[base], held);
        let summed = linear_acc_forward(&self.backend, value, &self.values[x], &self.values[w]);
        self.consumed[base] = true;
        match summed {
            Ok(sum) => {
                self.values[base] = sum.clone();
                let stored = if self.grad_enabled { rec } else { Rec::Frozen };
                Ok(self.push(sum, stored))
            }
            Err((left, err)) => {
                self.values[base] = left;
                Err(err)
            }
        }
    }

    /// The forward of one record, whose inputs are already on the tape:
    /// its value, and the record with what that forward returned beside it.
    /// It is the only place an op's forward runs, so a replayed segment
    /// computes exactly what its first recording did.
    fn run_op(&self, rec: Rec<B>) -> Result<(Tensor, Rec<B>), OjasError> {
        let v = &self.values;
        let be = &self.backend;
        Ok(match rec {
            Rec::Leaf | Rec::Frozen | Rec::Checkpoint { .. } => {
                return Err(OjasError::Backend {
                    id: be.id(),
                    detail: "Tape: a leaf or checkpoint output has no forward to run".to_string(),
                })
            }
            Rec::Detach { src } => (v[src].clone(), rec),
            Rec::Embed { table, ids } => {
                let y = be.embedding_forward(&v[table], &ids)?;
                (y, Rec::Embed { table, ids })
            }
            Rec::Linear { x, w } => (be.linear_forward(&v[x], &v[w])?, rec),
            Rec::LinearAcc { base, x, w } => {
                let sum = linear_acc_forward(be, v[base].clone(), &v[x], &v[w])
                    .map_err(|(_, err)| err)?;
                (sum, rec)
            }
            Rec::LinearQ { x, ref q } => (
                be.linear_q_forward(&v[x], q.packed(), q.scales(), q.biases(), q.spec())?,
                rec,
            ),
            Rec::Rms { x, w, eps } => (be.rms_norm_forward(&v[x], &v[w], eps)?, rec),
            Rec::Rope { x, cos, sin } => {
                let y = be.rope_half_split_forward(&v[x], &cos, &sin)?;
                (y, Rec::Rope { x, cos, sin })
            }
            Rec::Sdpa {
                q,
                k,
                v: vi,
                window,
                ..
            } => {
                let (y, lse) = be.causal_sdpa_forward(&v[q], &v[k], &v[vi], window)?;
                let rec = Rec::Sdpa {
                    q,
                    k,
                    v: vi,
                    out: v.len(),
                    lse: Some(lse),
                    window,
                };
                (y, rec)
            }
            Rec::Attn {
                q,
                k,
                v: vi,
                bias,
                key_lens,
                mask,
                causal,
                window,
                scale,
                radius,
                cu_seqlens,
                allow_neg_inf_bias,
                ..
            } => {
                let opts = AttentionOpts {
                    causal,
                    window,
                    bias: bias.map(|b| &v[b]),
                    key_lens: key_lens.as_ref(),
                    mask: mask.as_ref(),
                    scale,
                    radius,
                    cu_seqlens: cu_seqlens.as_deref(),
                    allow_neg_inf_bias,
                };
                if !self.grad_enabled {
                    let y = be.attention_forward(&v[q], &v[k], &v[vi], opts)?;
                    (y, Rec::Frozen)
                } else {
                    let (y, lse) = be.attention_forward_saving(&v[q], &v[k], &v[vi], opts)?;
                    let rec = Rec::Attn {
                        q,
                        k,
                        v: vi,
                        bias,
                        key_lens,
                        mask,
                        out: v.len(),
                        lse: Some(lse),
                        causal,
                        window,
                        scale,
                        radius,
                        cu_seqlens,
                        allow_neg_inf_bias,
                    };
                    (y, rec)
                }
            }
            Rec::Gate { x, w, b, attn, .. } => {
                if !self.grad_enabled {
                    let y = be.per_head_sigmoid_gate_forward(&v[x], &v[w], &v[b], &v[attn])?;
                    (y, Rec::Frozen)
                } else {
                    let (y, scales) =
                        be.per_head_sigmoid_gate_forward_saving(&v[x], &v[w], &v[b], &v[attn])?;
                    let rec = Rec::Gate {
                        x,
                        w,
                        b,
                        attn,
                        scales,
                    };
                    (y, rec)
                }
            }
            Rec::Vres { v: vi, v0, lambda } => {
                let y = be.value_residual_blend_forward(&v[vi], &v[v0], &v[lambda])?;
                (y, rec)
            }
            Rec::Gdn {
                q,
                k,
                v: vi,
                g,
                beta,
                cu_seqlens,
                ..
            } => {
                let out = be.chunked_gdn_forward(GdnInputs {
                    q: &v[q],
                    k: &v[k],
                    v: &v[vi],
                    g: &v[g],
                    beta: &v[beta],
                    initial_state: None,
                    cu_seqlens: cu_seqlens.as_deref(),
                })?;
                let rec = Rec::Gdn {
                    q,
                    k,
                    v: vi,
                    g,
                    beta,
                    checkpoints: Some(out.checkpoints),
                    cu_seqlens,
                };
                (out.output, rec)
            }
            Rec::Silu { x } => (be.silu_forward(&v[x])?, rec),
            Rec::Swiglu { gate, up } => (be.swiglu_forward(&v[gate], &v[up])?, rec),
            Rec::Sigmoid { x } => (be.sigmoid_forward(&v[x])?, rec),
            Rec::GdnDecay { a, a_log, dt_bias } => (
                be.gdn_log_decay_forward(&v[a], &v[a_log], &v[dt_bias])?,
                rec,
            ),
            Rec::Conv1d {
                x,
                w,
                ref cu_seqlens,
            } => {
                let y = match cu_seqlens.as_deref() {
                    Some(cu) => be.causal_conv1d_silu_packed_forward(&v[x], &v[w], cu)?,
                    None => be.causal_conv1d_silu_forward(&v[x], &v[w])?,
                };
                (y, rec)
            }
            Rec::GatedRms { x, z, w, eps } => {
                (be.gated_rms_norm_forward(&v[x], &v[z], &v[w], eps)?, rec)
            }
            Rec::RopePartial {
                x,
                ref cos,
                ref sin,
            } => (be.rope_partial_forward(&v[x], cos, sin)?, rec),
            Rec::Conv2d { x, w, b, params } => (
                be.conv2d_forward(&v[x], &v[w], b.map(|b| &v[b]), params)?,
                rec,
            ),
            Rec::ConvTranspose2d { x, w, b, params } => (
                be.conv_transpose2d_forward(&v[x], &v[w], b.map(|b| &v[b]), params)?,
                rec,
            ),
            Rec::MaxPool2d { x, kernel, stride } => {
                (be.max_pool2d_forward(&v[x], kernel, stride)?, rec)
            }
            Rec::AvgPool2d { x, kernel, stride } => {
                (be.avg_pool2d_forward(&v[x], kernel, stride)?, rec)
            }
            Rec::BatchNorm2d {
                x,
                w,
                b,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
                ..
            } => {
                let out = be.batch_norm_forward(
                    &v[x],
                    &v[w],
                    &v[b],
                    &running_mean,
                    &running_var,
                    training,
                    momentum,
                    eps,
                )?;
                let rec = Rec::BatchNorm2d {
                    x,
                    w,
                    b,
                    running_mean,
                    running_var,
                    training,
                    momentum,
                    eps,
                    saved: Some((out.saved_mean, out.saved_invstd)),
                    updated: out.running,
                };
                (out.output, rec)
            }
            Rec::LayerNorm { x, w, b, eps } => {
                (be.layer_norm_forward(&v[x], &v[w], &v[b], eps)?, rec)
            }
            Rec::ChannelLayerNorm { x, w, b, eps } => (
                be.channel_layer_norm_forward(&v[x], &v[w], &v[b], eps)?,
                rec,
            ),
            Rec::GroupNorm {
                x,
                w,
                b,
                groups,
                eps,
            } => (
                be.group_norm_forward(&v[x], &v[w], &v[b], groups, eps)?,
                rec,
            ),
            Rec::Bilinear {
                x,
                out_size,
                align_corners,
            } => (
                be.interpolate_bilinear_forward(&v[x], out_size, align_corners)?,
                rec,
            ),
            Rec::RopeInterleaved { x, cos, sin } => {
                let y = be.rope_interleaved_forward(&v[x], &cos, &sin)?;
                (y, Rec::RopeInterleaved { x, cos, sin })
            }
            Rec::Concat { inputs, axis, .. } => {
                let refs: Vec<&Tensor> = inputs.iter().map(|&i| &v[i]).collect();
                let lens: Vec<usize> = inputs.iter().map(|&i| v[i].shape()[axis]).collect();
                let y = be.concat(&refs, axis)?;
                (y, Rec::Concat { inputs, axis, lens })
            }
            Rec::Slice {
                x,
                axis,
                start,
                len,
                ..
            } => {
                let in_shape = v[x].shape().to_vec();
                let y = be.slice(&v[x], axis, start, len)?;
                (
                    y,
                    Rec::Slice {
                        x,
                        axis,
                        start,
                        len,
                        in_shape,
                    },
                )
            }
            Rec::Relu { x } => (be.relu_forward(&v[x])?, rec),
            Rec::Tanh { x, .. } => {
                let y = be.tanh_forward(&v[x])?;
                (y, Rec::Tanh { x, out: v.len() })
            }
            Rec::Sub { a, b } => (be.sub_forward(&v[a], &v[b])?, rec),
            Rec::Div { a, b } => (be.div_forward(&v[a], &v[b])?, rec),
            Rec::Pow { x, exponent } => (be.pow_forward(&v[x], exponent)?, rec),
            Rec::Sqrt { x, .. } => {
                let y = be.sqrt_forward(&v[x])?;
                (y, Rec::Sqrt { x, out: v.len() })
            }
            Rec::Exp { x, .. } => {
                let y = be.exp_forward(&v[x])?;
                (y, Rec::Exp { x, out: v.len() })
            }
            Rec::Log { x } => (be.log_forward(&v[x])?, rec),
            Rec::Softplus { x } => (be.softplus_forward(&v[x])?, rec),
            Rec::SequenceLogProbs {
                logits,
                targets,
                ignore,
            } => {
                let y = be.sequence_log_probs_forward(&v[logits], &targets, ignore)?;
                let rec = Rec::SequenceLogProbs {
                    logits,
                    targets,
                    ignore,
                };
                (y, rec)
            }
            Rec::Dropout {
                x, p, seed, stream, ..
            } => {
                let (y, mask) = be.dropout_forward(&v[x], p, seed, stream)?;
                (
                    y,
                    Rec::Dropout {
                        x,
                        p,
                        seed,
                        stream,
                        mask: Some(mask),
                    },
                )
            }
            Rec::MseLoss { pred, target } => (be.mse_loss_forward(&v[pred], &v[target])?, rec),
            Rec::L1Loss { pred, target } => (be.l1_loss_forward(&v[pred], &v[target])?, rec),
            Rec::HuberLoss {
                pred,
                target,
                delta,
            } => (be.huber_loss_forward(&v[pred], &v[target], delta)?, rec),
            Rec::BroadcastSub { a, b } => (be.broadcast_sub_forward(&v[a], &v[b])?, rec),
            Rec::BroadcastDiv { a, b } => (be.broadcast_div_forward(&v[a], &v[b])?, rec),
            Rec::Abs { x } => (be.abs_forward(&v[x])?, rec),
            Rec::Neg { x } => (be.neg_forward(&v[x])?, rec),
            Rec::Clamp { x, min, max } => (be.clamp_forward(&v[x], min, max)?, rec),
            Rec::ReduceMax { x, axis } => (be.reduce_max(&v[x], axis)?, rec),
            Rec::ReduceMin { x, axis } => (be.reduce_min(&v[x], axis)?, rec),
            Rec::LogSoftmax { x, .. } => {
                let y = be.log_softmax_forward(&v[x])?;
                (y, Rec::LogSoftmax { x, out: v.len() })
            }
            Rec::Matmul { a, b } => (be.matmul_forward(&v[a], &v[b])?, rec),
            Rec::BceLoss { pred, target } => (be.bce_loss_forward(&v[pred], &v[target])?, rec),
            Rec::BceLossWithOpts {
                pred,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => {
                let opts = ojas_core::BceOpts {
                    reduction,
                    pos_weight: pos_weight.as_ref(),
                    weight: weight.as_ref(),
                    mask: mask.as_ref(),
                };
                let y = be.bce_loss_with_opts_forward(&v[pred], &v[target], opts)?;
                (
                    y,
                    Rec::BceLossWithOpts {
                        pred,
                        target,
                        reduction,
                        pos_weight,
                        weight,
                        mask,
                    },
                )
            }
            Rec::BceWithLogits { logits, target } => {
                (be.bce_with_logits_forward(&v[logits], &v[target])?, rec)
            }
            Rec::BceWithLogitsWithOpts {
                logits,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => {
                let opts = ojas_core::BceOpts {
                    reduction,
                    pos_weight: pos_weight.as_ref(),
                    weight: weight.as_ref(),
                    mask: mask.as_ref(),
                };
                let y = be.bce_with_logits_with_opts_forward(&v[logits], &v[target], opts)?;
                (
                    y,
                    Rec::BceWithLogitsWithOpts {
                        logits,
                        target,
                        reduction,
                        pos_weight,
                        weight,
                        mask,
                    },
                )
            }
            Rec::LogSigmoid { x } => (be.log_sigmoid_forward(&v[x])?, rec),
            Rec::KlDiv { log_probs, targets } => {
                (be.kl_div_forward(&v[log_probs], &v[targets])?, rec)
            }
            Rec::NllLoss {
                log_probs,
                targets,
                ignore_index,
            } => {
                let y = be.nll_loss_forward(&v[log_probs], &targets, ignore_index)?;
                (
                    y,
                    Rec::NllLoss {
                        log_probs,
                        targets,
                        ignore_index,
                    },
                )
            }
            Rec::ReduceSum { x, axis, .. } => {
                let y = be.reduce_sum(&v[x], axis)?;
                let in_shape = v[x].shape().to_vec();
                (y, Rec::ReduceSum { x, axis, in_shape })
            }
            Rec::ReduceMean { x, axis, .. } => {
                let y = be.reduce_mean(&v[x], axis)?;
                let in_shape = v[x].shape().to_vec();
                (y, Rec::ReduceMean { x, axis, in_shape })
            }
            Rec::Gelu { x } => (be.gelu_erf_forward(&v[x])?, rec),
            Rec::GeluTanh { x } => (be.gelu_tanh_forward(&v[x])?, rec),
            Rec::SeqMean { x, key_lens } => {
                let y = be.seq_mean_forward(&v[x], &key_lens)?;
                (y, Rec::SeqMean { x, key_lens })
            }
            Rec::L2Norm { x, eps } => (be.l2_normalize_forward(&v[x], eps)?, rec),
            Rec::RmsOnes { x, ones, eps } => {
                let y = be.rms_norm_forward(&v[x], &ones, eps)?;
                (y, Rec::RmsOnes { x, ones, eps })
            }
            Rec::Custom { inputs, op, .. } => {
                let in_tensors: Vec<Tensor> = inputs.iter().map(|&i| v[i].clone()).collect();
                let (y, saved) = op.forward(&in_tensors)?;
                (
                    y,
                    Rec::Custom {
                        inputs,
                        op,
                        saved: Some(saved),
                    },
                )
            }
            Rec::LinearBias { x, w, b } => (be.linear_bias_forward(&v[x], &v[w], &v[b])?, rec),
            Rec::BroadcastAdd { a, b } => (be.broadcast_add_forward(&v[a], &v[b])?, rec),
            Rec::BroadcastMul { a, b } => (be.broadcast_mul_forward(&v[a], &v[b])?, rec),
            Rec::Scale { x, scale } => (be.scale_forward(&v[x], scale)?, rec),
            Rec::Softmax { x, .. } => {
                let y = be.softmax_forward(&v[x])?;
                (y, Rec::Softmax { x, out: v.len() })
            }
            Rec::Mul { a, b } => (be.mul_forward(&v[a], &v[b])?, rec),
            Rec::Add { x, y } => (be.residual_add_forward(&v[x], &v[y])?, rec),
            Rec::Ce {
                logits,
                targets,
                ignore,
            } => {
                let y = be.cross_entropy_mean_forward(&v[logits], &targets, ignore)?;
                let rec = Rec::Ce {
                    logits,
                    targets,
                    ignore,
                };
                (y, rec)
            }
            Rec::LinearCe {
                x,
                w,
                targets,
                ignore,
                chunk,
                ..
            } => {
                let (loss, grads) = self.fused_ce(x, w, &targets, ignore, chunk)?;
                let rec = Rec::LinearCe {
                    x,
                    w,
                    targets,
                    ignore,
                    chunk,
                    grads: Some(grads),
                };
                (loss, rec)
            }
            Rec::Reshape { src, ref shape, .. } => (v[src].reshape(shape)?, rec),
            Rec::Permute { src, ref inverse } => {
                (be.permute(&v[src], &inverse_permutation(inverse))?, rec)
            }
            Rec::CustomOp {
                func,
                inputs,
                saved: _,
            } => {
                let in_tensors: Vec<Tensor> = inputs.iter().map(|&i| v[i].clone()).collect();
                let out = func.forward(be, &in_tensors)?;
                if let Some(expected) = func.saved_tensor_count() {
                    if out.saved.len() != expected {
                        return Err(OjasError::Backend {
                            id: be.id(),
                            detail: format!(
                                "CustomFunction `{}` returned {} saved tensors, expected {expected}",
                                func.name(),
                                out.saved.len()
                            ),
                        });
                    }
                }
                let rec = Rec::CustomOp {
                    func,
                    inputs,
                    saved: Some(out.saved),
                };
                (out.output, rec)
            }
            Rec::ReduceSumSpread {
                x,
                axis,
                ref in_shape,
            } => (be.reduce_sum_backward(&v[x], in_shape, axis)?, rec),
            Rec::ReduceMeanSpread {
                x,
                axis,
                ref in_shape,
            } => (be.reduce_mean_backward(&v[x], in_shape, axis)?, rec),
            Rec::CustomFn {
                ref inputs,
                ref func,
                ..
            } => {
                let in_refs: Vec<&Tensor> = inputs.iter().map(|&idx| &v[idx]).collect();
                let y = func.0.forward(be, &in_refs)?;
                let out = v.len();
                let rec = Rec::CustomFn {
                    inputs: inputs.clone(),
                    out,
                    func: func.clone(),
                };
                (y, rec)
            }
        })
    }

    /// One fused call asking for the gradient of each operand that is not
    /// frozen, checked against the trait contract: a scalar loss, and each
    /// gradient present exactly when it was asked for and shaped like its
    /// operand.
    fn fused_ce(
        &self,
        x: usize,
        w: usize,
        targets: &Tensor,
        ignore: Option<u32>,
        chunk: CeChunk,
    ) -> Result<(Tensor, CeGradPair), OjasError> {
        let want = if self.grad_enabled {
            CeGrads {
                input: !self.is_frozen(x),
                weight: !self.is_frozen(w),
            }
        } else {
            CeGrads::NONE
        };
        self.fused_ce_asking(want, x, w, targets, ignore, chunk)
    }

    /// [`Tape::fused_ce`] with the gradients to compute named by the caller.
    fn fused_ce_asking(
        &self,
        want: CeGrads,
        x: usize,
        w: usize,
        targets: &Tensor,
        ignore: Option<u32>,
        chunk: CeChunk,
    ) -> Result<(Tensor, CeGradPair), OjasError> {
        let (xv, wv) = (&self.values[x], &self.values[w]);
        let out = self
            .backend
            .linear_cross_entropy_mean(xv, wv, targets, ignore, chunk, want)?;
        let contract = |detail: String| OjasError::Backend {
            id: self.backend.id(),
            detail: format!("linear_cross_entropy_mean: {detail}"),
        };
        for (name, asked, got, operand) in [
            ("input", want.input, &out.grad_input, xv),
            ("weight", want.weight, &out.grad_weight, wv),
        ] {
            match got {
                Some(g) if !asked => {
                    return Err(contract(format!(
                        "returned a {name} gradient {:?} that was not asked for",
                        g.shape()
                    )))
                }
                None if asked => {
                    return Err(contract(format!(
                        "returned no {name} gradient although it was asked for"
                    )))
                }
                Some(g) if g.shape() != operand.shape() => {
                    return Err(contract(format!(
                        "{name} gradient {:?} does not match its operand {:?}",
                        g.shape(),
                        operand.shape()
                    )))
                }
                _ => {}
            }
        }
        if out.loss.num_elements()? != 1 {
            return Err(contract(format!(
                "loss shape {:?} is not a scalar",
                out.loss.shape()
            )));
        }
        Ok((out.loss, (out.grad_input, out.grad_weight)))
    }

    /// [`Tape::backward_seeded`] with seed 1 on a scalar `var`.
    pub fn backward(&mut self, var: Var) -> Result<(), OjasError> {
        self.backward_seeded(var, 1.0)
    }

    /// Record a user-defined or bridged [`CustomOp`] node over `inputs`.
    ///
    /// Runs [`CustomOp::forward`] immediately, saves its context tensors on the
    /// tape, and propagates gradients through [`CustomOp::backward`] during
    /// [`Tape::backward`], [`Tape::backward_seeded`], or
    /// [`Tape::backward_with_grad`].
    pub fn apply_custom(
        &mut self,
        op: Arc<dyn CustomOp>,
        inputs: &[Var],
    ) -> Result<Var, OjasError> {
        let op_name = op.name();
        let mut indices = Vec::with_capacity(inputs.len());
        for &var in inputs {
            indices.push(self.index(var, op_name)?);
        }
        self.record(Rec::Custom {
            inputs: indices,
            op,
            saved: None,
        })
    }

    /// Record a bridged vendor operator from [`OpRegistry`] onto the tape as a
    /// [`CustomOp`] node using `backward_fn` for its VJP.
    pub fn bridged_op<F>(
        &mut self,
        registry: Arc<OpRegistry>,
        budget: Budget,
        spec: OpSpec,
        inputs: &[Var],
        backward_fn: F,
    ) -> Result<Var, OjasError>
    where
        F: Fn(
                &OpRegistry,
                BackendId,
                &Budget,
                &[Tensor],
                &Tensor,
            ) -> Result<Vec<Option<Tensor>>, OjasError>
            + Send
            + Sync
            + 'static,
    {
        let op = Arc::new(BridgedOp::new(
            registry,
            self.backend.id(),
            budget,
            spec,
            backward_fn,
        ));
        self.apply_custom(op, inputs)
    }

    /// Run [`Tape::backward`], move the requested leaf gradients out of the
    /// tape, and call [`Tape::clear`] atomically. Each entry is the
    /// [`Grad::present`] gradient of the matching `vars` entry: `None` for a
    /// frozen leaf or a variable the walk did not reach.
    ///
    /// Clearing the tape drops its `Arc` handles to every recorded leaf
    /// parameter so the caller's parameter tensors regain unique ownership
    /// before an in-place optimizer step (e.g. [`crate::AdamW::step`]).
    /// On an error from `backward` or from a `vars` handle, the tape is
    /// cleared as well so no stale handles remain.
    pub fn backward_and_take_grads(
        &mut self,
        loss: Var,
        vars: &[Var],
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        self.backward_seeded_and_take_grads(loss, 1.0, vars)
    }

    /// [`Tape::backward_and_take_grads`] with an explicit backward seed.
    pub fn backward_seeded_and_take_grads(
        &mut self,
        loss: Var,
        seed: f32,
        vars: &[Var],
    ) -> Result<Vec<Option<Tensor>>, OjasError> {
        let res = self.backward_seeded(loss, seed).and_then(|()| {
            vars.iter()
                .map(|&v| self.take_grad(v).map(Grad::present))
                .collect::<Result<Vec<_>, _>>()
        });
        self.clear();
        res
    }

    /// Seed scalar `var` with `seed` and walk backward, so each leaf gradient
    /// is `seed` times the gradient of `var`. A training loop that averages K
    /// micro-batches passes `1 / K` (§3 of `docs/framework-design.md`).
    ///
    /// `var` must be a scalar (`num_elements() == 1`); for non-scalar roots,
    /// use [`Tape::backward_with_grad`].
    ///
    /// `seed` must be a positive normal `f32`. A NaN or infinite seed is
    /// [`OjasError::NonFinite`]. Zero, a negative value and a subnormal are
    /// [`OjasError::OutOfRange`]: `1 / K` is never any of them, a zero seed
    /// is the usual sign of an integer `1 / K`, and a subnormal seed would
    /// flush gradients toward zero rather than scale them.
    ///
    /// Calling backward a second time on the same tape without first calling
    /// [`Tape::clear_grads`] or [`Tape::clear`] is refused with
    /// [`OjasError::Unsupported`]. If a backward walk fails mid-pass, partial
    /// gradients are cleared and `backward_ran` is reset to `false`.
    pub fn backward_seeded(&mut self, var: Var, seed: f32) -> Result<(), OjasError> {
        if self.backward_ran {
            return Err(OjasError::Unsupported {
                op: "Tape::backward_seeded",
                detail: "backward already ran; call Tape::clear_grads or Tape::clear first"
                    .to_string(),
            });
        }
        check_seed(seed)?;
        let root = self.index(var, "Tape::backward")?;
        if self.values[root].num_elements()? != 1 {
            return Err(OjasError::Shape {
                op: "Tape::backward",
                detail: format!(
                    "backward root shape {:?} is not a scalar; use Tape::backward_with_grad",
                    self.values[root].shape()
                ),
            });
        }
        self.grads.iter_mut().for_each(|slot| *slot = None);
        self.taken.iter_mut().for_each(|t| *t = false);
        // No trainable leaf and no checkpointed segment (whose inputs are
        // opaque here): no gradient would be kept, so none is computed.
        if !self.ops[..=root]
            .iter()
            .any(|r| matches!(r, Rec::Leaf | Rec::Checkpoint { .. }))
        {
            self.backward_ran = true;
            return Ok(());
        }
        let shape = self.values[root].shape().to_vec();
        let grad = self.fill(&shape, seed)?;
        self.run_backward(root, grad, Some(seed))
    }

    /// Like [`Tape::backward_seeded`], but accepts any non-zero normal `f32`
    /// seed (positive or negative). Used by signed-scale objectives such as DPO
    /// where rejected completions carry a negative upstream scalar weight.
    ///
    /// `var` must be a scalar (`num_elements() == 1`). A NaN or infinite seed
    /// is [`OjasError::NonFinite`]; zero or a subnormal seed is
    /// [`OjasError::OutOfRange`].
    pub fn backward_seeded_signed(&mut self, var: Var, seed: f32) -> Result<(), OjasError> {
        if self.backward_ran {
            return Err(OjasError::Unsupported {
                op: "Tape::backward_seeded_signed",
                detail: "backward already ran; call Tape::clear_grads or Tape::clear first"
                    .to_string(),
            });
        }
        check_signed_seed(seed)?;
        let root = self.index(var, "Tape::backward_seeded_signed")?;
        if self.values[root].num_elements()? != 1 {
            return Err(OjasError::Shape {
                op: "Tape::backward_seeded_signed",
                detail: format!(
                    "backward root shape {:?} is not a scalar; use Tape::backward_with_grad",
                    self.values[root].shape()
                ),
            });
        }
        self.grads.iter_mut().for_each(|slot| *slot = None);
        self.taken.iter_mut().for_each(|t| *t = false);
        if !self.ops[..=root]
            .iter()
            .any(|r| matches!(r, Rec::Leaf | Rec::Checkpoint { .. }))
        {
            self.backward_ran = true;
            return Ok(());
        }
        let shape = self.values[root].shape().to_vec();
        let grad = self.fill(&shape, seed)?;
        self.run_backward(root, grad, Some(seed))
    }

    /// Walk backward from `var` seeded with an explicit upstream gradient
    /// `grad` whose shape matches `var`'s value (vector-Jacobian product).
    ///
    /// Calling backward a second time on the same tape without first calling
    /// [`Tape::clear_grads`] or [`Tape::clear`] is refused with
    /// [`OjasError::Unsupported`].
    pub fn backward_with_grad(&mut self, var: Var, grad: Tensor) -> Result<(), OjasError> {
        self.backward_with_grad_opts(var, grad, BackwardOptions::default())
    }

    /// Like [`Tape::backward_with_grad`], with explicit [`BackwardOptions`].
    ///
    /// When `opts.create_graph` is `true`, the backward pass is itself recorded
    /// as differentiable operations on this tape: leaf gradient [`Var`]s can be
    /// retrieved via [`Tape::grad_var`], composed into higher-order objectives
    /// (Hessian-vector products, gradient penalties), and differentiated again
    /// after calling [`Tape::clear_grads`].
    pub fn backward_with_grad_opts(
        &mut self,
        var: Var,
        grad: Tensor,
        opts: BackwardOptions,
    ) -> Result<(), OjasError> {
        const OP: &str = "Tape::backward_with_grad";
        if self.backward_ran {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: "backward already ran; call Tape::clear_grads or Tape::clear first"
                    .to_string(),
            });
        }
        let root = self.index(var, OP)?;
        if grad.shape() != self.values[root].shape() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "seed gradient shape {:?} does not match root shape {:?}",
                    grad.shape(),
                    self.values[root].shape()
                ),
            });
        }
        self.grads.iter_mut().for_each(|slot| *slot = None);
        self.grad_vars.iter_mut().for_each(|slot| *slot = None);
        self.taken.iter_mut().for_each(|t| *t = false);
        if !self.ops[..=root]
            .iter()
            .any(|r| matches!(r, Rec::Leaf | Rec::Checkpoint { .. }))
        {
            self.backward_ran = true;
            return Ok(());
        }
        let grad = self.place(grad)?;
        if opts.create_graph {
            self.run_backward_graph(root, grad)
        } else {
            self.run_backward(root, grad, None)
        }
    }

    /// Walk backward from one or more `(var, grad)` roots seeded directly with
    /// their upstream gradients, without synthesizing scalar dot-product or
    /// `linear` nodes.
    ///
    /// Each `grad` tensor's shape must match its `var`'s forward value shape.
    /// When the same `var` appears more than once, its seed gradients are
    /// summed. When one root depends on another, the reverse walk accumulates
    /// both the propagated gradient and the direct seed.
    ///
    /// Calling backward a second time on the same tape without first calling
    /// [`Tape::clear_grads`] or [`Tape::clear`] is refused with
    /// [`OjasError::Unsupported`]. Passing an empty root list is refused with
    /// [`OjasError::Shape`].
    pub fn backward_with_grads(
        &mut self,
        roots: impl IntoIterator<Item = (Var, Tensor)>,
    ) -> Result<(), OjasError> {
        const OP: &str = "Tape::backward_with_grads";
        if self.backward_ran {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: "backward already ran; call Tape::clear_grads or Tape::clear first"
                    .to_string(),
            });
        }
        let mut validated: Vec<(usize, Tensor)> = Vec::new();
        let mut top = 0usize;
        for (var, grad) in roots {
            let idx = self.index(var, OP)?;
            if grad.shape() != self.values[idx].shape() {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!(
                        "seed gradient shape {:?} does not match root shape {:?}",
                        grad.shape(),
                        self.values[idx].shape()
                    ),
                });
            }
            top = top.max(idx);
            validated.push((idx, grad));
        }
        if validated.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "backward_with_grads requires at least one root".to_string(),
            });
        }
        self.grads.iter_mut().for_each(|slot| *slot = None);
        self.grad_vars.iter_mut().for_each(|slot| *slot = None);
        self.taken.iter_mut().for_each(|t| *t = false);
        if !self.ops[..=top]
            .iter()
            .any(|r| matches!(r, Rec::Leaf | Rec::Checkpoint { .. }))
        {
            self.backward_ran = true;
            return Ok(());
        }
        let len = self.values.len();
        let walked = (|| -> Result<(), OjasError> {
            for (idx, grad) in validated {
                let placed = self.place(grad)?;
                self.acc(idx, placed)?;
            }
            self.walk(0, top, None)?;
            self.unshare_leaf_grads()
        })();
        self.truncate(len);
        for s in &mut self.segments {
            s.pending.iter_mut().for_each(|g| *g = None);
        }
        if walked.is_err() {
            self.clear_grads();
        } else {
            self.backward_ran = true;
        }
        walked
    }

    fn var_at(&self, index: usize) -> Var {
        Var {
            index,
            tape_id: self.tape_id,
            generation: self.generation,
        }
    }

    /// Accumulate a differentiable gradient `Var` into node `target` during
    /// `create_graph = true`.
    fn acc_graph(
        &mut self,
        gvars: &mut [Option<Var>],
        target: usize,
        g: Var,
    ) -> Result<(), OjasError> {
        if self.is_frozen(target) {
            return Ok(());
        }
        if let Some(prev) = gvars[target] {
            let sum = self.add(prev, g)?;
            gvars[target] = Some(sum);
        } else {
            gvars[target] = Some(g);
        }
        Ok(())
    }

    /// Differentiable reverse-mode walk (`create_graph = true`).
    fn run_backward_graph(&mut self, root: usize, grad: Tensor) -> Result<(), OjasError> {
        let seed_var = self.frozen_leaf(grad)?;
        let mut gvars: Vec<Option<Var>> = vec![None; root + 1];
        gvars[root] = Some(seed_var);

        let walked = (|| -> Result<(), OjasError> {
            for index in (0..=root).rev() {
                let Some(gv) = gvars[index] else {
                    continue;
                };
                let op = self.ops[index].clone();
                self.backward_one_graph(op, gv, &mut gvars)?;
            }
            for (i, gv_opt) in gvars.into_iter().enumerate() {
                if matches!(self.ops[i], Rec::Leaf) {
                    if let Some(gv) = gv_opt {
                        self.grad_vars[i] = Some(gv);
                        self.grads[i] = Some(self.values[gv.index].clone());
                    }
                }
            }
            Ok(())
        })();

        if walked.is_err() {
            self.clear_grads();
        } else {
            self.backward_ran = true;
        }
        walked
    }

    /// Differentiable VJP for one recorded op (`create_graph = true`).
    fn backward_one_graph(
        &mut self,
        op: Rec<B>,
        g: Var,
        gvars: &mut [Option<Var>],
    ) -> Result<(), OjasError> {
        const OP: &str = "Tape::backward_with_grad_opts";
        match op {
            Rec::Leaf | Rec::Frozen => Ok(()),
            Rec::Add { x, y } => {
                self.acc_graph(gvars, x, g)?;
                self.acc_graph(gvars, y, g)
            }
            Rec::Sub { a, b } => {
                self.acc_graph(gvars, a, g)?;
                if !self.is_frozen(b) {
                    let neg_g = self.scale(g, -1.0)?;
                    self.acc_graph(gvars, b, neg_g)?;
                }
                Ok(())
            }
            Rec::Mul { a, b } => {
                let va = self.var_at(a);
                let vb = self.var_at(b);
                if !self.is_frozen(a) {
                    let ga = self.mul(g, vb)?;
                    self.acc_graph(gvars, a, ga)?;
                }
                if !self.is_frozen(b) {
                    let gb = self.mul(g, va)?;
                    self.acc_graph(gvars, b, gb)?;
                }
                Ok(())
            }
            Rec::Div { a, b } => {
                let va = self.var_at(a);
                let vb = self.var_at(b);
                if !self.is_frozen(a) {
                    let ga = self.div(g, vb)?;
                    self.acc_graph(gvars, a, ga)?;
                }
                if !self.is_frozen(b) {
                    let ga_num = self.mul(g, va)?;
                    let neg_num = self.scale(ga_num, -1.0)?;
                    let b2 = self.mul(vb, vb)?;
                    let gb = self.div(neg_num, b2)?;
                    self.acc_graph(gvars, b, gb)?;
                }
                Ok(())
            }
            Rec::Scale { x, scale } => {
                if !self.is_frozen(x) {
                    let gx = self.scale(g, scale)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::Pow { x, exponent } => {
                if self.is_frozen(x) {
                    return Ok(());
                }
                let vx = self.var_at(x);
                let gx = if exponent == 0.0 {
                    let z =
                        self.backend
                            .fill(self.values[x].shape(), self.values[x].dtype(), 0.0)?;
                    self.frozen_leaf(z)?
                } else if exponent == 1.0 {
                    g
                } else if exponent == 2.0 {
                    let two_x = self.scale(vx, 2.0)?;
                    self.mul(two_x, g)?
                } else {
                    let base = self.pow(vx, exponent - 1.0)?;
                    let scaled = self.scale(base, exponent)?;
                    self.mul(g, scaled)?
                };
                self.acc_graph(gvars, x, gx)
            }
            Rec::Sqrt { x, out } => {
                if !self.is_frozen(x) {
                    let vo = self.var_at(out);
                    let two_y = self.scale(vo, 2.0)?;
                    let gx = self.div(g, two_y)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::Exp { x, out } => {
                if !self.is_frozen(x) {
                    let vo = self.var_at(out);
                    let gx = self.mul(g, vo)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::Log { x } => {
                if !self.is_frozen(x) {
                    let vx = self.var_at(x);
                    let gx = self.div(g, vx)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::LogSigmoid { x } => {
                if !self.is_frozen(x) {
                    let vx = self.var_at(x);
                    let neg_x = self.scale(vx, -1.0)?;
                    let sig = self.sigmoid(neg_x)?;
                    let gx = self.mul(g, sig)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::Softplus { x } => {
                if !self.is_frozen(x) {
                    let vx = self.var_at(x);
                    let sig = self.sigmoid(vx)?;
                    let gx = self.mul(g, sig)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::Tanh { x, out } => {
                if !self.is_frozen(x) {
                    let vo = self.var_at(out);
                    let y2 = self.mul(vo, vo)?;
                    let ones = self.backend.fill(
                        self.values[out].shape(),
                        self.values[out].dtype(),
                        1.0,
                    )?;
                    let ones_v = self.frozen_leaf(ones)?;
                    let deriv = self.sub(ones_v, y2)?;
                    let gx = self.mul(g, deriv)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::Sigmoid { x } => {
                if !self.is_frozen(x) {
                    let vx = self.var_at(x);
                    let s = self.sigmoid(vx)?;
                    let ones =
                        self.backend
                            .fill(self.values[x].shape(), self.values[x].dtype(), 1.0)?;
                    let ones_v = self.frozen_leaf(ones)?;
                    let one_minus_s = self.sub(ones_v, s)?;
                    let ds = self.mul(s, one_minus_s)?;
                    let gx = self.mul(g, ds)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::Silu { x } => {
                if !self.is_frozen(x) {
                    let vx = self.var_at(x);
                    let s = self.sigmoid(vx)?;
                    let ones =
                        self.backend
                            .fill(self.values[x].shape(), self.values[x].dtype(), 1.0)?;
                    let ones_v = self.frozen_leaf(ones)?;
                    let one_minus_s = self.sub(ones_v, s)?;
                    let x_one_minus_s = self.mul(vx, one_minus_s)?;
                    let one_plus = self.add(ones_v, x_one_minus_s)?;
                    let deriv = self.mul(s, one_plus)?;
                    let gx = self.mul(g, deriv)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::Swiglu { gate, up } => {
                let vg = self.var_at(gate);
                let vu = self.var_at(up);
                let s = self.sigmoid(vg)?;
                if !self.is_frozen(gate) {
                    let ones = self.backend.fill(
                        self.values[gate].shape(),
                        self.values[gate].dtype(),
                        1.0,
                    )?;
                    let ones_v = self.frozen_leaf(ones)?;
                    let one_minus_s = self.sub(ones_v, s)?;
                    let g_one_minus_s = self.mul(vg, one_minus_s)?;
                    let one_plus = self.add(ones_v, g_one_minus_s)?;
                    let deriv = self.mul(s, one_plus)?;
                    let gu = self.mul(g, vu)?;
                    let dgate = self.mul(gu, deriv)?;
                    self.acc_graph(gvars, gate, dgate)?;
                }
                if !self.is_frozen(up) {
                    let silu_g = self.mul(vg, s)?;
                    let dup = self.mul(g, silu_g)?;
                    self.acc_graph(gvars, up, dup)?;
                }
                Ok(())
            }
            Rec::Linear { x, w } => {
                let vx = self.var_at(x);
                let vw = self.var_at(w);
                if !self.is_frozen(x) {
                    // y = x @ w^T => gx = g @ w = linear(g, w^T)
                    let wt = self.permute(vw, &[1, 0])?;
                    let gx = self.linear(g, wt)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                if !self.is_frozen(w) {
                    // For 2D x [M, in], g [M, out]: gw = g^T @ x = linear(g^T, x^T)
                    let x_shape = self.values[x].shape().to_vec();
                    let g_shape = self.values[g.index].shape().to_vec();
                    let in_f = *x_shape.last().unwrap_or(&1);
                    let out_f = *g_shape.last().unwrap_or(&1);
                    let m: usize = checked_product(OP, &x_shape[..x_shape.len() - 1])?;
                    let x2d = if x_shape.len() == 2 {
                        vx
                    } else {
                        self.reshape(vx, &[m, in_f])?
                    };
                    let g2d = if g_shape.len() == 2 {
                        g
                    } else {
                        self.reshape(g, &[m, out_f])?
                    };
                    let gt = self.permute(g2d, &[1, 0])?;
                    let xt = self.permute(x2d, &[1, 0])?;
                    let gw = self.linear(gt, xt)?;
                    self.acc_graph(gvars, w, gw)?;
                }
                Ok(())
            }
            Rec::ReduceSum { x, axis, in_shape } => {
                if !self.is_frozen(x) {
                    let gx = self.record(Rec::ReduceSumSpread {
                        x: g.index,
                        axis,
                        in_shape,
                    })?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::ReduceMean { x, axis, in_shape } => {
                if !self.is_frozen(x) {
                    let gx = self.record(Rec::ReduceMeanSpread {
                        x: g.index,
                        axis,
                        in_shape,
                    })?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::ReduceSumSpread { x, axis, .. } => {
                if !self.is_frozen(x) {
                    let gx = self.reduce_sum(g, axis)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::ReduceMeanSpread { x, axis, .. } => {
                if !self.is_frozen(x) {
                    let gx = self.reduce_mean(g, axis)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::MseLoss { pred, target } => {
                let n = self.values[pred].num_elements()? as f32;
                let vp = self.var_at(pred);
                let vt = self.var_at(target);
                let diff = self.sub(vp, vt)?;
                let raw = self.scale(diff, 2.0 / n)?;
                let g_pred = self.broadcast_mul(raw, g)?;
                if !self.is_frozen(pred) {
                    self.acc_graph(gvars, pred, g_pred)?;
                }
                if !self.is_frozen(target) {
                    let g_target = self.scale(g_pred, -1.0)?;
                    self.acc_graph(gvars, target, g_target)?;
                }
                Ok(())
            }
            Rec::LogSoftmax { x, out } => {
                if !self.is_frozen(x) {
                    let vo = self.var_at(out);
                    let shape = self.values[out].shape().to_vec();
                    let rank = shape.len();
                    let sum_g = self.reduce_sum(g, rank - 1)?;
                    let mut sum_shape = shape;
                    sum_shape[rank - 1] = 1;
                    let sum_g_unsqueezed = self.reshape(sum_g, &sum_shape)?;
                    let probs = self.exp(vo)?;
                    let prod = self.broadcast_mul(probs, sum_g_unsqueezed)?;
                    let gx = self.sub(g, prod)?;
                    self.acc_graph(gvars, x, gx)?;
                }
                Ok(())
            }
            Rec::BceLoss { pred, target } => {
                if !self.is_frozen(pred) {
                    let n = self.values[pred].num_elements()? as f32;
                    let vp = self.var_at(pred);
                    let vt = self.var_at(target);
                    let ones = self.backend.fill(
                        self.values[pred].shape(),
                        self.values[pred].dtype(),
                        1.0,
                    )?;
                    let ones_v = self.frozen_leaf(ones)?;
                    let one_minus_p = self.sub(ones_v, vp)?;
                    let num = self.sub(vp, vt)?;
                    let den = self.mul(vp, one_minus_p)?;
                    let raw = self.div(num, den)?;
                    let scaled = self.scale(raw, 1.0 / n)?;
                    let gx = self.broadcast_mul(scaled, g)?;
                    self.acc_graph(gvars, pred, gx)?;
                }
                Ok(())
            }
            Rec::BceLossWithOpts {
                pred,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => {
                if !self.is_frozen(pred) {
                    let shape = self.values[pred].shape().to_vec();
                    let dtype = self.values[pred].dtype();
                    let n = self.values[pred].num_elements()? as f32;
                    let vp = self.var_at(pred);
                    let vt = self.var_at(target);
                    let ones = self.frozen_leaf(self.backend.fill(&shape, dtype, 1.0)?)?;
                    let one_minus_p = self.sub(ones, vp)?;
                    let one_minus_t = self.sub(ones, vt)?;
                    let pos_term_base = self.mul(vt, one_minus_p)?;
                    let pos_term = if let Some(pw) = pos_weight {
                        let pw_v = self.frozen_leaf(pw)?;
                        self.broadcast_mul(pos_term_base, pw_v)?
                    } else {
                        pos_term_base
                    };
                    let neg_term = self.mul(one_minus_t, vp)?;
                    let num = self.sub(neg_term, pos_term)?;
                    let den = self.mul(vp, one_minus_p)?;
                    let mut d = self.div(num, den)?;
                    if let Some(w) = weight {
                        let w_v = self.frozen_leaf(w)?;
                        d = self.mul(d, w_v)?;
                    }
                    if let Some(m) = mask {
                        let m_v = self.frozen_leaf(m)?;
                        d = self.mul(d, m_v)?;
                        if matches!(reduction, ojas_core::LossReduction::Mean) {
                            let m_flat = self.reshape(m_v, &[self.values[pred].num_elements()?])?;
                            let valid = self.reduce_sum(m_flat, 0)?;
                            let one_t = self.backend.fill(&[], dtype, 1.0)?;
                            let one_v = self.frozen_leaf(one_t)?;
                            let inv_valid = self.div(one_v, valid)?;
                            d = self.broadcast_mul(d, inv_valid)?;
                        }
                    } else if matches!(reduction, ojas_core::LossReduction::Mean) {
                        d = self.scale(d, 1.0 / n)?;
                    }
                    let gx = match reduction {
                        ojas_core::LossReduction::None => self.mul(d, g)?,
                        ojas_core::LossReduction::Mean | ojas_core::LossReduction::Sum => {
                            self.broadcast_mul(d, g)?
                        }
                    };
                    self.acc_graph(gvars, pred, gx)?;
                }
                Ok(())
            }
            Rec::BceWithLogits { logits, target } => {
                if !self.is_frozen(logits) {
                    let n = self.values[logits].num_elements()? as f32;
                    let vx = self.var_at(logits);
                    let vt = self.var_at(target);
                    let sig = self.sigmoid(vx)?;
                    let diff = self.sub(sig, vt)?;
                    let scaled = self.scale(diff, 1.0 / n)?;
                    let gx = self.broadcast_mul(scaled, g)?;
                    self.acc_graph(gvars, logits, gx)?;
                }
                Ok(())
            }
            Rec::BceWithLogitsWithOpts {
                logits,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => {
                if !self.is_frozen(logits) {
                    let shape = self.values[logits].shape().to_vec();
                    let dtype = self.values[logits].dtype();
                    let n = self.values[logits].num_elements()? as f32;
                    let vx = self.var_at(logits);
                    let vt = self.var_at(target);
                    let sig = self.sigmoid(vx)?;
                    let mut d = if let Some(pw) = pos_weight {
                        let ones = self.frozen_leaf(self.backend.fill(&shape, dtype, 1.0)?)?;
                        let pw_v = self.frozen_leaf(pw)?;
                        let pw_t = self.broadcast_mul(vt, pw_v)?;
                        let pw_minus_1_t = self.sub(pw_t, vt)?;
                        let log_weight = self.add(ones, pw_minus_1_t)?;
                        let s_lw = self.mul(sig, log_weight)?;
                        self.sub(s_lw, pw_t)?
                    } else {
                        self.sub(sig, vt)?
                    };
                    if let Some(w) = weight {
                        let w_v = self.frozen_leaf(w)?;
                        d = self.mul(d, w_v)?;
                    }
                    if let Some(m) = mask {
                        let m_v = self.frozen_leaf(m)?;
                        d = self.mul(d, m_v)?;
                        if matches!(reduction, ojas_core::LossReduction::Mean) {
                            let m_flat =
                                self.reshape(m_v, &[self.values[logits].num_elements()?])?;
                            let valid = self.reduce_sum(m_flat, 0)?;
                            let one_t = self.backend.fill(&[], dtype, 1.0)?;
                            let one_v = self.frozen_leaf(one_t)?;
                            let inv_valid = self.div(one_v, valid)?;
                            d = self.broadcast_mul(d, inv_valid)?;
                        }
                    } else if matches!(reduction, ojas_core::LossReduction::Mean) {
                        d = self.scale(d, 1.0 / n)?;
                    }
                    let gx = match reduction {
                        ojas_core::LossReduction::None => self.mul(d, g)?,
                        ojas_core::LossReduction::Mean | ojas_core::LossReduction::Sum => {
                            self.broadcast_mul(d, g)?
                        }
                    };
                    self.acc_graph(gvars, logits, gx)?;
                }
                Ok(())
            }
            Rec::KlDiv { log_probs, targets } => {
                if !self.is_frozen(log_probs) {
                    let n = self.values[log_probs].num_elements()? as f32;
                    let vq = self.var_at(targets);
                    let raw = self.scale(vq, -1.0 / n)?;
                    let gx = self.broadcast_mul(raw, g)?;
                    self.acc_graph(gvars, log_probs, gx)?;
                }
                Ok(())
            }
            Rec::NllLoss {
                log_probs,
                targets,
                ignore_index,
            } => {
                if !self.is_frozen(log_probs) {
                    let raw_t = self.backend.nll_loss_backward(
                        &self.values[log_probs],
                        &targets,
                        ignore_index,
                    )?;
                    let raw_v = self.frozen_leaf(raw_t)?;
                    let gx = self.broadcast_mul(raw_v, g)?;
                    self.acc_graph(gvars, log_probs, gx)?;
                }
                Ok(())
            }
            Rec::Reshape { src, src_shape, .. } => {
                if !self.is_frozen(src) {
                    let gx = self.reshape(g, &src_shape)?;
                    self.acc_graph(gvars, src, gx)?;
                }
                Ok(())
            }
            Rec::Permute { src, inverse } => {
                if !self.is_frozen(src) {
                    let gx = self.permute(g, &inverse)?;
                    self.acc_graph(gvars, src, gx)?;
                }
                Ok(())
            }
            Rec::CustomFn { inputs, out, func } => {
                let in_vars: Vec<Var> = inputs.iter().map(|&idx| self.var_at(idx)).collect();
                let out_var = self.var_at(out);
                let grads = func.0.backward_graph(self, &in_vars, out_var, g)?;
                if grads.len() != inputs.len() {
                    return Err(OjasError::Backend {
                        id: self.backend.id(),
                        detail: format!(
                            "{}: backward_graph returned {} grads for {} inputs",
                            func.0.name(),
                            grads.len(),
                            inputs.len()
                        ),
                    });
                }
                for (idx, g_opt) in inputs.into_iter().zip(grads) {
                    if let Some(gi) = g_opt {
                        self.acc_graph(gvars, idx, gi)?;
                    }
                }
                Ok(())
            }
            _ => Err(OjasError::Unsupported {
                op: OP,
                detail: "create_graph is not implemented for this recorded op".to_string(),
            }),
        }
    }

    fn run_backward(
        &mut self,
        root: usize,
        grad: Tensor,
        seed: Option<f32>,
    ) -> Result<(), OjasError> {
        self.grads[root] = Some(grad);
        let len = self.values.len();
        // Nothing recorded after the root feeds it, so its gradient is
        // still the seed, known here on the host: a loss at the root scales
        // by it without reading its gradient back, and a seed of exactly 1
        // hands the loss's unscaled gradient straight through.
        let walked = self
            .walk(0, root, seed.map(|s| (root, s)))
            .and_then(|()| self.unshare_leaf_grads());
        // A replay that failed part way leaves its nodes past `len`, and
        // gradients pending in segments the walk did not reach.
        self.truncate(len);
        for s in &mut self.segments {
            s.pending.iter_mut().for_each(|g| *g = None);
        }
        if walked.is_err() {
            self.clear_grads();
        } else {
            self.backward_ran = true;
        }
        walked
    }

    /// Backpropagate every node from `top` down to `bottom`, inclusive.
    /// `root` is the node whose gradient is still the walk's seed, with that
    /// seed.
    fn walk(
        &mut self,
        bottom: usize,
        top: usize,
        root: Option<(usize, f32)>,
    ) -> Result<(), OjasError> {
        for index in (bottom..=top).rev() {
            let grad = self.grads[index].take();
            if let Rec::Checkpoint { seg, part } = self.ops[index] {
                // Every consumer of a segment output was recorded after all
                // of the segment's outputs, so this gradient is final.
                self.segments[seg].pending[part] = grad;
                if part == 0 {
                    self.replay(seg)?;
                }
                continue;
            }
            let Some(grad) = grad else {
                continue;
            };
            let op = self.op_for_backward(index);
            // Leaves keep the gradient a caller reads. Every other node's
            // gradient has been pushed into its inputs, so it is dropped.
            let retain = matches!(op, Rec::Leaf);
            let seed = root.and_then(|(at, seed)| (at == index).then_some(seed));
            self.backward_one(op, &grad, seed)?;
            if retain {
                self.grads[index] = Some(grad);
            }
        }
        Ok(())
    }

    /// Give every leaf gradient an allocation of its own, as
    /// [`Tape::take_grad`] promises. [`Rec::Add`] hands one gradient to both
    /// of its inputs; once the walk is over, every handle a non-leaf held
    /// has dropped, so a gradient still shared here is one that two leaves
    /// reached (two leaves added, or one through a reshape view). Each such
    /// leaf after the first that holds it gets a copy with the same bits
    /// ([`ojas_core::BackendFloat::residual_add_backward`], the copy that op made before
    /// 2026-10-07). No other graph pays anything here.
    fn unshare_leaf_grads(&mut self) -> Result<(), OjasError> {
        let Self { backend, grads, .. } = self;
        for slot in grads.iter_mut() {
            let Some(grad) = slot else {
                continue;
            };
            if grad.shares_allocation() {
                let (copy, _) = backend.residual_add_backward(grad, grad, grad)?;
                *grad = copy;
            }
        }
        Ok(())
    }

    /// Record segment `seg` again past the end of the tape, seed its outputs
    /// with the gradients the walk gathered, backpropagate it into its
    /// inputs, and drop it. A segment none of whose outputs has a gradient
    /// is not recomputed.
    fn replay(&mut self, seg: usize) -> Result<(), OjasError> {
        let pending: Vec<Option<Tensor>> = self.segments[seg]
            .pending
            .iter_mut()
            .map(Option::take)
            .collect();
        if pending.iter().all(Option::is_none) {
            return Ok(());
        }
        let base = self.values.len();
        let start = self.segments[seg].start;
        let mode = self.segments[seg].autocast;
        // The segment replays under the autocast mode it was recorded in.
        let guard = self.backend.autocast_region(mode)?;
        self.floor = base;
        let recorded = (0..self.segments[seg].ops.len()).try_for_each(|i| {
            let rec = self.segments[seg].ops[i].clone().moved(start, base);
            self.record(rec).map(drop)
        });
        self.floor = 0;
        drop(guard);
        recorded?;
        for (k, grad) in pending.into_iter().enumerate() {
            let out = base + self.segments[seg].outputs[k];
            self.grads[out] = grad;
        }
        let top = self.values.len() - 1;
        self.walk(base, top, None)?;
        self.truncate(base);
        Ok(())
    }

    /// Drop every node from `len` on.
    fn truncate(&mut self, len: usize) {
        self.values.truncate(len);
        self.grads.truncate(len);
        self.grad_vars.truncate(len);
        self.taken.truncate(len);
        self.ops.truncate(len);
        self.consumed.truncate(len);
    }

    /// The record at `index`, for one backward step. A fused cross-entropy's
    /// stored gradients are moved out rather than shared, so the gradient
    /// it hands to a leaf has no other owner.
    fn op_for_backward(&mut self, index: usize) -> Rec<B> {
        let mut op = self.ops[index].clone();
        if let (Rec::LinearCe { grads: stored, .. }, Rec::LinearCe { grads, .. }) =
            (&mut self.ops[index], &mut op)
        {
            *grads = stored.take();
        }
        op
    }

    fn backward_one(
        &mut self,
        op: Rec<B>,
        grad: &Tensor,
        seed: Option<f32>,
    ) -> Result<(), OjasError> {
        match op {
            Rec::Leaf | Rec::Frozen | Rec::Detach { .. } => Ok(()),
            // `walk` replays segments itself and never passes one here.
            Rec::Checkpoint { .. } => Err(self.missing("a checkpoint output")),
            // The table is frozen: its gradient would be table-sized and
            // nothing else reads it (the ids take none).
            Rec::Embed { table, .. } if self.is_frozen(table) => Ok(()),
            Rec::Embed { table, ids } => {
                let gx = self
                    .backend
                    .embedding_backward(&self.values[table], &ids, grad)?;
                self.acc(table, gx)
            }
            Rec::Linear { x, w } => self.linear_grads(x, w, grad),
            // `Rec::Add`'s backward into `base`, then `Rec::Linear`'s with the
            // same gradient: the unfused pair's calls in the walk's order.
            Rec::LinearAcc { base, x, w } => {
                self.acc(base, grad.clone())?;
                self.linear_grads(x, w, grad)
            }
            Rec::LinearQ { x, q } => {
                let xv = self.values[x].clone();
                let gx = self.backend.linear_q_backward_input(
                    &xv,
                    q.packed(),
                    q.scales(),
                    q.biases(),
                    q.spec(),
                    grad,
                )?;
                self.dequants += 1;
                self.acc(x, gx)
            }
            Rec::Rms { x, w, eps } => {
                let xv = self.values[x].clone();
                let wv = self.values[w].clone();
                let (gx, gw) = self.backend.rms_norm_backward(&xv, &wv, grad, eps)?;
                self.acc(x, gx)?;
                self.acc(w, gw)
            }
            Rec::Rope { x, cos, sin } => {
                let gx = self.backend.rope_half_split_backward(grad, &cos, &sin)?;
                self.acc(x, gx)
            }
            Rec::Sdpa {
                q,
                k,
                v,
                out,
                lse,
                window,
            } => {
                let lse = lse.ok_or_else(|| self.missing("attention's lse"))?;
                let (gq, gk, gv) = self.backend.causal_sdpa_backward(
                    &self.values[q],
                    &self.values[k],
                    &self.values[v],
                    &self.values[out],
                    &lse,
                    grad,
                    window,
                )?;
                self.acc(q, gq)?;
                self.acc(k, gk)?;
                self.acc(v, gv)
            }
            Rec::Attn {
                q,
                k,
                v,
                bias,
                key_lens,
                mask,
                out,
                lse,
                causal,
                window,
                scale,
                radius,
                cu_seqlens,
                allow_neg_inf_bias,
            } => {
                let lse = lse.ok_or_else(|| self.missing("attention's lse"))?;
                let opts = AttentionOpts {
                    causal,
                    window,
                    bias: bias.map(|b| &self.values[b]),
                    key_lens: key_lens.as_ref(),
                    mask: mask.as_ref(),
                    scale,
                    radius,
                    cu_seqlens: cu_seqlens.as_deref(),
                    allow_neg_inf_bias,
                };
                let bias_grad = bias.is_some_and(|b| !self.is_frozen(b));
                let g = self.backend.attention_backward(
                    &self.values[q],
                    &self.values[k],
                    &self.values[v],
                    &self.values[out],
                    &lse,
                    grad,
                    opts,
                    bias_grad,
                )?;
                self.acc(q, g.q)?;
                self.acc(k, g.k)?;
                self.acc(v, g.v)?;
                match (bias, g.bias) {
                    (Some(b), Some(gb)) => self.acc(b, gb),
                    _ => Ok(()),
                }
            }
            Rec::Gate {
                x,
                w,
                b,
                attn,
                scales,
            } => {
                let xv = self.values[x].clone();
                let wv = self.values[w].clone();
                let bv = self.values[b].clone();
                let av = self.values[attn].clone();
                let g = if let Some(scales) = scales {
                    self.backend
                        .per_head_sigmoid_gate_backward_saved(&xv, &wv, &bv, &av, grad, &scales)?
                } else {
                    self.backend
                        .per_head_sigmoid_gate_backward(&xv, &wv, &bv, &av, grad)?
                };
                self.acc(x, g.input)?;
                self.acc(w, g.weight)?;
                self.acc(b, g.bias)?;
                self.acc(attn, g.attn_out)
            }
            Rec::Vres { v, v0, lambda } => {
                let vv = self.values[v].clone();
                let v0v = self.values[v0].clone();
                let lv = self.values[lambda].clone();
                let g = self
                    .backend
                    .value_residual_blend_backward(&vv, &v0v, &lv, grad)?;
                self.acc(v, g.value)?;
                self.acc(v0, g.value0)?;
                self.acc(lambda, g.lambda)
            }
            Rec::Gdn {
                q,
                k,
                v,
                g,
                beta,
                checkpoints,
                cu_seqlens,
            } => {
                let checkpoints = checkpoints.ok_or_else(|| self.missing("GDN checkpoints"))?;
                let (qv, kv, vv, gv, bv) = (
                    self.values[q].clone(),
                    self.values[k].clone(),
                    self.values[v].clone(),
                    self.values[g].clone(),
                    self.values[beta].clone(),
                );
                let inputs = GdnInputs {
                    q: &qv,
                    k: &kv,
                    v: &vv,
                    g: &gv,
                    beta: &bv,
                    initial_state: None,
                    cu_seqlens: cu_seqlens.as_deref(),
                };
                let gr = self
                    .backend
                    .chunked_gdn_backward(inputs, &checkpoints, grad, None)?;
                self.acc(q, gr.q)?;
                self.acc(k, gr.k)?;
                self.acc(v, gr.v)?;
                self.acc(g, gr.g)?;
                self.acc(beta, gr.beta)
            }
            Rec::Silu { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.silu_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::Swiglu { gate, up } => {
                let gv = self.values[gate].clone();
                let uv = self.values[up].clone();
                let (dg, du) = self.backend.swiglu_backward(&gv, &uv, grad)?;
                self.acc(gate, dg)?;
                self.acc(up, du)
            }
            Rec::Sigmoid { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.sigmoid_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::GdnDecay { a, a_log, dt_bias } => {
                let (av, lv, dv) = (
                    self.values[a].clone(),
                    self.values[a_log].clone(),
                    self.values[dt_bias].clone(),
                );
                let g = self.backend.gdn_log_decay_backward(&av, &lv, &dv, grad)?;
                self.acc(a, g.input)?;
                self.acc(a_log, g.a_log)?;
                self.acc(dt_bias, g.dt_bias)
            }
            Rec::Conv1d { x, w, cu_seqlens } => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let (gx, gw) = match cu_seqlens.as_deref() {
                    Some(cu) => self
                        .backend
                        .causal_conv1d_silu_packed_backward(&xv, &wv, cu, grad)?,
                    None => self.backend.causal_conv1d_silu_backward(&xv, &wv, grad)?,
                };
                self.acc(x, gx)?;
                self.acc(w, gw)
            }
            Rec::GatedRms { x, z, w, eps } => {
                let (xv, zv, wv) = (
                    self.values[x].clone(),
                    self.values[z].clone(),
                    self.values[w].clone(),
                );
                let g = self
                    .backend
                    .gated_rms_norm_backward(&xv, &zv, &wv, grad, eps)?;
                self.acc(x, g.input)?;
                self.acc(z, g.gate)?;
                self.acc(w, g.weight)
            }
            Rec::RopePartial { x, cos, sin } => {
                let gx = self.backend.rope_partial_backward(grad, &cos, &sin)?;
                self.acc(x, gx)
            }
            Rec::Mul { a, b } => {
                let av = self.values[a].clone();
                let bv = self.values[b].clone();
                let (ga, gb) = self.backend.mul_backward(&av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::Conv2d { x, w, b, params } => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let bv = b.map(|b| self.values[b].clone());
                let g = self
                    .backend
                    .conv2d_backward(&xv, &wv, bv.as_ref(), grad, params)?;
                self.conv_grads(x, w, b, g)
            }
            Rec::ConvTranspose2d { x, w, b, params } => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let bv = b.map(|b| self.values[b].clone());
                let g =
                    self.backend
                        .conv_transpose2d_backward(&xv, &wv, bv.as_ref(), grad, params)?;
                self.conv_grads(x, w, b, g)
            }
            Rec::MaxPool2d { x, kernel, stride } => {
                let xv = self.values[x].clone();
                let gx = self
                    .backend
                    .max_pool2d_backward(&xv, grad, kernel, stride)?;
                self.acc(x, gx)
            }
            Rec::AvgPool2d { x, kernel, stride } => {
                // `x` is read for its shape: the gradient depends on the
                // geometry alone.
                let xv = self.values[x].clone();
                let gx = self
                    .backend
                    .avg_pool2d_backward(&xv, grad, kernel, stride)?;
                self.acc(x, gx)
            }
            Rec::BatchNorm2d {
                x,
                w,
                b,
                training,
                ref saved,
                ..
            } => {
                let Some((mean, invstd)) = saved else {
                    return Err(OjasError::Backend {
                        id: self.backend.id(),
                        detail: "Tape: a BatchNorm2d record has no saved statistics".to_string(),
                    });
                };
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let g = self
                    .backend
                    .batch_norm_backward(&xv, &wv, mean, invstd, grad, training)?;
                self.affine_grads(x, w, b, g)
            }
            Rec::LayerNorm { x, w, b, eps } => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let bv = self.values[b].clone();
                let g = self.backend.layer_norm_backward(&xv, &wv, &bv, grad, eps)?;
                self.affine_grads(x, w, b, g)
            }
            Rec::ChannelLayerNorm { x, w, b, eps } => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let bv = self.values[b].clone();
                let g = self
                    .backend
                    .channel_layer_norm_backward(&xv, &wv, &bv, grad, eps)?;
                self.affine_grads(x, w, b, g)
            }
            Rec::GroupNorm {
                x,
                w,
                b,
                groups,
                eps,
            } => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let bv = self.values[b].clone();
                let g = self
                    .backend
                    .group_norm_backward(&xv, &wv, &bv, grad, groups, eps)?;
                self.affine_grads(x, w, b, g)
            }
            Rec::Bilinear {
                x, align_corners, ..
            } => {
                // `x` is read for its shape: the output size is `grad`'s.
                let xv = self.values[x].clone();
                let gx = self
                    .backend
                    .interpolate_bilinear_backward(&xv, grad, align_corners)?;
                self.acc(x, gx)
            }
            Rec::RopeInterleaved { x, cos, sin } => {
                let gx = self.backend.rope_interleaved_backward(grad, &cos, &sin)?;
                self.acc(x, gx)
            }
            Rec::Concat {
                ref inputs,
                axis,
                ref lens,
            } => {
                let mut offset = 0;
                for (&inp, &len) in inputs.iter().zip(lens) {
                    let gi = self.backend.slice(grad, axis, offset, len)?;
                    self.acc(inp, gi)?;
                    offset += len;
                }
                Ok(())
            }
            Rec::Slice {
                x,
                axis,
                start,
                ref in_shape,
                ..
            } => {
                let gx = self.backend.slice_backward(grad, in_shape, axis, start)?;
                self.acc(x, gx)
            }
            Rec::Relu { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.relu_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::Tanh { x, out } => {
                let yv = self.values[out].clone();
                let gx = self.backend.tanh_backward(&yv, grad)?;
                self.acc(x, gx)
            }
            Rec::Sub { a, b } => {
                let (av, bv) = (self.values[a].clone(), self.values[b].clone());
                let (ga, gb) = self.backend.sub_backward(&av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::Div { a, b } => {
                let (av, bv) = (self.values[a].clone(), self.values[b].clone());
                let (ga, gb) = self.backend.div_backward(&av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::Pow { x, exponent } => {
                let xv = self.values[x].clone();
                let gx = self.backend.pow_backward(&xv, grad, exponent)?;
                self.acc(x, gx)
            }
            Rec::Sqrt { x, out } => {
                let yv = self.values[out].clone();
                let gx = self.backend.sqrt_backward(&yv, grad)?;
                self.acc(x, gx)
            }
            Rec::Exp { x, out } => {
                let yv = self.values[out].clone();
                let gx = self.backend.exp_backward(&yv, grad)?;
                self.acc(x, gx)
            }
            Rec::Log { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.log_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::Softplus { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.softplus_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::SequenceLogProbs {
                logits,
                targets,
                ignore,
            } => {
                let xv = self.values[logits].clone();
                let gx = self
                    .backend
                    .sequence_log_probs_backward(&xv, &targets, grad, ignore)?;
                self.acc(logits, gx)
            }
            Rec::Dropout {
                x,
                p,
                seed,
                stream,
                mask,
            } => {
                let mask = match mask {
                    Some(m) => m,
                    None => {
                        self.backend
                            .dropout_forward(&self.values[x], p, seed, stream)?
                            .1
                    }
                };
                let gx = self.backend.dropout_backward(&mask, grad)?;
                self.acc(x, gx)
            }
            Rec::MseLoss { pred, target } => {
                require_scalar(grad)?;
                let raw = self
                    .backend
                    .mse_loss_backward(&self.values[pred], &self.values[target])?;
                let scaled = self.scale_loss_grad(raw, grad, seed)?;
                if !self.is_frozen(target) {
                    let g_target = self.backend.scale_forward(&scaled, -1.0)?;
                    self.acc(target, g_target)?;
                }
                self.acc(pred, scaled)
            }
            Rec::L1Loss { pred, target } => {
                require_scalar(grad)?;
                let raw = self
                    .backend
                    .l1_loss_backward(&self.values[pred], &self.values[target])?;
                let scaled = self.scale_loss_grad(raw, grad, seed)?;
                if !self.is_frozen(target) {
                    let g_target = self.backend.scale_forward(&scaled, -1.0)?;
                    self.acc(target, g_target)?;
                }
                self.acc(pred, scaled)
            }
            Rec::HuberLoss {
                pred,
                target,
                delta,
            } => {
                require_scalar(grad)?;
                let raw = self.backend.huber_loss_backward(
                    &self.values[pred],
                    &self.values[target],
                    delta,
                )?;
                let scaled = self.scale_loss_grad(raw, grad, seed)?;
                if !self.is_frozen(target) {
                    let g_target = self.backend.scale_forward(&scaled, -1.0)?;
                    self.acc(target, g_target)?;
                }
                self.acc(pred, scaled)
            }
            Rec::BroadcastSub { a, b } => {
                let (av, bv) = (self.values[a].clone(), self.values[b].clone());
                let (ga, gb) = self.backend.broadcast_sub_backward(&av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::BroadcastDiv { a, b } => {
                let (av, bv) = (self.values[a].clone(), self.values[b].clone());
                let (ga, gb) = self.backend.broadcast_div_backward(&av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::Abs { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.abs_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::Neg { x } => {
                let gx = self.backend.neg_backward(grad)?;
                self.acc(x, gx)
            }
            Rec::Clamp { x, min, max } => {
                let xv = self.values[x].clone();
                let gx = self.backend.clamp_backward(&xv, grad, min, max)?;
                self.acc(x, gx)
            }
            Rec::ReduceMax { x, axis } => {
                let xv = self.values[x].clone();
                let gx = self.backend.reduce_max_backward(&xv, grad, axis)?;
                self.acc(x, gx)
            }
            Rec::ReduceMin { x, axis } => {
                let xv = self.values[x].clone();
                let gx = self.backend.reduce_min_backward(&xv, grad, axis)?;
                self.acc(x, gx)
            }
            Rec::LogSoftmax { x, out } => {
                let yv = self.values[out].clone();
                let gx = self.backend.log_softmax_backward(&yv, grad)?;
                self.acc(x, gx)
            }
            Rec::Matmul { a, b } => {
                let (av, bv) = (self.values[a].clone(), self.values[b].clone());
                let (ga, gb) = self.backend.matmul_backward(&av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::BceLoss { pred, target } => {
                require_scalar(grad)?;
                let raw = self
                    .backend
                    .bce_loss_backward(&self.values[pred], &self.values[target])?;
                let scaled = self.scale_loss_grad(raw, grad, seed)?;
                self.acc(pred, scaled)
            }
            Rec::BceLossWithOpts {
                pred,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => {
                let opts = ojas_core::BceOpts {
                    reduction,
                    pos_weight: pos_weight.as_ref(),
                    weight: weight.as_ref(),
                    mask: mask.as_ref(),
                };
                let gx = self.backend.bce_loss_with_opts_backward(
                    &self.values[pred],
                    &self.values[target],
                    Some(grad),
                    opts,
                )?;
                self.acc(pred, gx)
            }
            Rec::BceWithLogits { logits, target } => {
                require_scalar(grad)?;
                let raw = self
                    .backend
                    .bce_with_logits_backward(&self.values[logits], &self.values[target])?;
                let scaled = self.scale_loss_grad(raw, grad, seed)?;
                self.acc(logits, scaled)
            }
            Rec::BceWithLogitsWithOpts {
                logits,
                target,
                reduction,
                pos_weight,
                weight,
                mask,
            } => {
                let opts = ojas_core::BceOpts {
                    reduction,
                    pos_weight: pos_weight.as_ref(),
                    weight: weight.as_ref(),
                    mask: mask.as_ref(),
                };
                let gx = self.backend.bce_with_logits_with_opts_backward(
                    &self.values[logits],
                    &self.values[target],
                    Some(grad),
                    opts,
                )?;
                self.acc(logits, gx)
            }
            Rec::LogSigmoid { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.log_sigmoid_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::KlDiv { log_probs, targets } => {
                require_scalar(grad)?;
                let raw = self
                    .backend
                    .kl_div_backward(&self.values[log_probs], &self.values[targets])?;
                let scaled = self.scale_loss_grad(raw, grad, seed)?;
                self.acc(log_probs, scaled)
            }
            Rec::NllLoss {
                log_probs,
                targets,
                ignore_index,
            } => {
                require_scalar(grad)?;
                let raw = self.backend.nll_loss_backward(
                    &self.values[log_probs],
                    &targets,
                    ignore_index,
                )?;
                let scaled = self.scale_loss_grad(raw, grad, seed)?;
                self.acc(log_probs, scaled)
            }
            Rec::ReduceSum {
                x,
                axis,
                ref in_shape,
            } => {
                let gx = self.backend.reduce_sum_backward(grad, in_shape, axis)?;
                self.acc(x, gx)
            }
            Rec::ReduceMean {
                x,
                axis,
                ref in_shape,
            } => {
                let gx = self.backend.reduce_mean_backward(grad, in_shape, axis)?;
                self.acc(x, gx)
            }
            Rec::Gelu { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.gelu_erf_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::GeluTanh { x } => {
                let xv = self.values[x].clone();
                let gx = self.backend.gelu_tanh_backward(&xv, grad)?;
                self.acc(x, gx)
            }
            Rec::SeqMean { x, key_lens } => {
                let xv = self.values[x].clone();
                let gx = self.backend.seq_mean_backward(&xv, &key_lens, grad)?;
                self.acc(x, gx)
            }
            Rec::L2Norm { x, eps } => {
                let xv = self.values[x].clone();
                let gx = self.backend.l2_normalize_backward(&xv, grad, eps)?;
                self.acc(x, gx)
            }
            // The ones weight is the record's own, so its gradient is
            // dropped here: nothing on the tape reads it.
            Rec::RmsOnes { x, ones, eps } => {
                let xv = self.values[x].clone();
                let (gx, _) = self.backend.rms_norm_backward(&xv, &ones, grad, eps)?;
                self.acc(x, gx)
            }
            Rec::Custom { inputs, op, saved } => {
                let saved_tensors = match saved {
                    Some(s) => s,
                    None => {
                        let in_tensors: Vec<Tensor> =
                            inputs.iter().map(|&i| self.values[i].clone()).collect();
                        op.forward(&in_tensors)?.1
                    }
                };
                let grads = op.backward(&saved_tensors, grad)?;
                if grads.len() != inputs.len() {
                    return Err(OjasError::Shape {
                        op: op.name(),
                        detail: format!(
                            "CustomOp::backward returned {} gradients for {} inputs",
                            grads.len(),
                            inputs.len()
                        ),
                    });
                }
                for (node, maybe_g) in inputs.into_iter().zip(grads) {
                    if let Some(g) = maybe_g {
                        if !self.is_frozen(node) {
                            let placed = self.place(g)?;
                            self.acc(node, placed)?;
                        }
                    }
                }
                Ok(())
            }
            // A frozen weight: no weight gradient is formed, as for
            // `Rec::Linear`. The input gradient is `linear_backward_input`'s
            // and the bias gradient (unless the bias is frozen too) is the
            // stretched operand's gradient of a broadcast add of the bias to
            // an output-shaped `grad`, the same ascending row sums
            // `linear_bias_backward` makes. Past the broadcast rank the full
            // backward runs and its weight gradient is dropped.
            Rec::LinearBias { x, w, b } if self.is_frozen(w) => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let bias_wanted = !self.is_frozen(b);
                if grad.shape().len() > ojas_core::MAX_BROADCAST_RANK && bias_wanted {
                    let bv = self.values[b].clone();
                    let g = self.backend.linear_bias_backward(&xv, &wv, &bv, grad)?;
                    self.acc(x, g.input)?;
                    return self.acc(b, g.bias);
                }
                let gx = self.backend.linear_backward_input(&xv, &wv, grad)?;
                self.acc(x, gx)?;
                if bias_wanted {
                    let bv = self.values[b].clone();
                    let (_, gb) = self.backend.broadcast_add_backward(grad, &bv, grad)?;
                    self.acc(b, gb)?;
                }
                Ok(())
            }
            // A frozen input with a trainable weight: no input gradient is formed.
            // The weight gradient is `linear_backward_weight`'s and the bias
            // gradient is made as in the frozen-weight arm above (past the
            // broadcast rank the full backward runs and its input gradient
            // is dropped).
            Rec::LinearBias { x, w, b } if self.is_frozen(x) => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let bias_wanted = !self.is_frozen(b);
                if grad.shape().len() > ojas_core::MAX_BROADCAST_RANK && bias_wanted {
                    let bv = self.values[b].clone();
                    let g = self.backend.linear_bias_backward(&xv, &wv, &bv, grad)?;
                    self.acc(w, g.weight)?;
                    return self.acc(b, g.bias);
                }
                let gw = self.backend.linear_backward_weight(&xv, &wv, grad)?;
                self.acc(w, gw)?;
                if bias_wanted {
                    let bv = self.values[b].clone();
                    let (_, gb) = self.backend.broadcast_add_backward(grad, &bv, grad)?;
                    self.acc(b, gb)?;
                }
                Ok(())
            }
            Rec::LinearBias { x, w, b } => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let bv = self.values[b].clone();
                let g = self.backend.linear_bias_backward(&xv, &wv, &bv, grad)?;
                self.affine_grads(x, w, b, g)
            }
            Rec::BroadcastAdd { a, b } => {
                let (av, bv) = (self.values[a].clone(), self.values[b].clone());
                let (ga, gb) = self.backend.broadcast_add_backward(&av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::BroadcastMul { a, b } => {
                let (av, bv) = (self.values[a].clone(), self.values[b].clone());
                let (ga, gb) = self.backend.broadcast_mul_backward(&av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::Scale { x, scale } => {
                let gx = self.backend.scale_forward(grad, scale)?;
                self.acc(x, gx)
            }
            Rec::Softmax { x, out } => {
                let yv = self.values[out].clone();
                let gx = self.backend.softmax_backward(&yv, grad)?;
                self.acc(x, gx)
            }
            Rec::Add { x, y } => {
                // Both gradients of `x + y` are `grad` itself, so both inputs
                // share its allocation whenever the compute tag matches
                // `Autocast::residual_add_backward`: no copy and no charge
                // (before 2026-10-07 `residual_add_backward` wrote two copies).
                // When `grad` is bf16-tagged outside a bf16 region or with an
                // untagged addend, delegate to `residual_add_backward` so the
                // resulting gradients carry `COMPUTE_F32` consistently.
                let keep_shared = (!grad.bf16_exact() && !grad.f16_exact())
                    || (self.backend.autocast_mode()? == AutocastMode::Bf16
                        && grad.bf16_exact()
                        && self.values[x].bf16_exact()
                        && self.values[y].bf16_exact())
                    || (self.backend.autocast_mode()? == AutocastMode::F16
                        && grad.f16_exact()
                        && self.values[x].f16_exact()
                        && self.values[y].f16_exact());
                if keep_shared {
                    self.acc(x, grad.clone())?;
                    self.acc(y, grad.clone())
                } else {
                    let (gx, gy) = self.backend.residual_add_backward(
                        &self.values[x],
                        &self.values[y],
                        grad,
                    )?;
                    self.acc(x, gx)?;
                    self.acc(y, gy)
                }
            }
            Rec::Reshape { src, src_shape, .. } => {
                let gx = grad.reshape(&src_shape)?;
                self.acc(src, gx)
            }
            Rec::Permute { src, inverse } => {
                let gx = self.backend.permute(grad, &inverse)?;
                self.acc(src, gx)
            }
            Rec::Ce {
                logits,
                targets,
                ignore,
            } => {
                require_scalar(grad)?;
                let raw = self.backend.cross_entropy_mean_backward(
                    &self.values[logits],
                    &targets,
                    ignore,
                )?;
                let scaled = self.scale_loss_grad(raw, grad, seed)?;
                self.acc(logits, scaled)
            }
            Rec::LinearCe {
                x,
                w,
                targets,
                ignore,
                chunk,
                grads,
            } => {
                require_scalar(grad)?;
                let (gx, gw) = match grads {
                    Some(grads) => grads,
                    None => self.fused_ce(x, w, &targets, ignore, chunk)?.1,
                };
                if let Some(gx) = gx {
                    let gx = self.scale_loss_grad(gx, grad, seed)?;
                    self.acc(x, gx)?;
                }
                if let Some(gw) = gw {
                    let gw = self.scale_loss_grad(gw, grad, seed)?;
                    self.acc(w, gw)?;
                }
                Ok(())
            }
            Rec::CustomOp {
                func,
                inputs,
                saved,
            } => {
                let saved = saved.ok_or_else(|| self.missing(func.name()))?;
                let input_grads = func.backward(&self.backend, &saved, grad)?;
                if input_grads.len() != inputs.len() {
                    return Err(OjasError::Backend {
                        id: self.backend.id(),
                        detail: format!(
                            "CustomFunction `{}` backward returned {} gradients for {} inputs",
                            func.name(),
                            input_grads.len(),
                            inputs.len()
                        ),
                    });
                }
                for (idx, maybe_grad) in inputs.into_iter().zip(input_grads) {
                    if let Some(g) = maybe_grad {
                        self.acc(idx, g)?;
                    }
                }
                Ok(())
            }
            Rec::ReduceSumSpread { x, axis, .. } => {
                let gx = self.backend.reduce_sum(grad, axis)?;
                self.acc(x, gx)
            }
            Rec::ReduceMeanSpread { x, axis, .. } => {
                let gx = self.backend.reduce_mean(grad, axis)?;
                self.acc(x, gx)
            }
            Rec::CustomFn { inputs, out, func } => {
                let in_vals: Vec<Tensor> =
                    inputs.iter().map(|&idx| self.values[idx].clone()).collect();
                let in_refs: Vec<&Tensor> = in_vals.iter().collect();
                let out_val = self.values[out].clone();
                let grads = func.0.backward(&self.backend, &in_refs, &out_val, grad)?;
                if grads.len() != inputs.len() {
                    return Err(OjasError::Backend {
                        id: self.backend.id(),
                        detail: format!(
                            "{}: backward returned {} grads for {} inputs",
                            func.0.name(),
                            grads.len(),
                            inputs.len()
                        ),
                    });
                }
                for (idx, g_opt) in inputs.into_iter().zip(grads) {
                    if let Some(gi) = g_opt {
                        self.acc(idx, gi)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// A record reached the backward without what its forward returned:
    /// a tape bug, never a caller's.
    fn missing(&self, what: &str) -> OjasError {
        OjasError::Backend {
            id: self.backend.id(),
            detail: format!("Tape::backward: {what} is missing from its record"),
        }
    }

    /// A loss's seed-1 gradient `raw` times the scalar upstream gradient
    /// `grad`. `raw` must be owned by the caller alone.
    ///
    /// A loss at the root knows its seed on the host (`seed`): 1 returns
    /// `raw` as is, and any other seed (a trainer's `1 / K`) is
    /// [`ojas_core::BackendOptim::scale_grad`], which the CPU does in place with no copy
    /// (before 2026-10-07 the CPU path copied `raw` out to a `Vec`, scaled
    /// it and built a new tensor, for a fused loss including the
    /// vocab-by-d_model weight gradient). A loss below the root scales by
    /// `grad`: read on the CPU, and on a device broadcast there and
    /// multiplied ([`ojas_core::backend_contract::broadcast_scalar`]), so nothing is read back.
    fn scale_loss_grad(
        &self,
        mut raw: Tensor,
        grad: &Tensor,
        seed: Option<f32>,
    ) -> Result<Tensor, OjasError> {
        let seed = match seed {
            Some(seed) => seed,
            None if self.backend.id() == BackendId::Cpu => scalar_seed(grad)?,
            None => {
                let _guard = self.backend.autocast_region(AutocastMode::Off)?;
                let full = ojas_core::backend_contract::broadcast_scalar(
                    &self.backend,
                    grad,
                    raw.shape(),
                )?;
                return self.backend.mul_forward(&raw, &full);
            }
        };
        if seed != 1.0 {
            self.backend.scale_grad(&mut raw, seed)?;
        }
        Ok(raw)
    }

    fn push(&mut self, value: Tensor, op: Rec<B>) -> Var {
        let id = self.values.len();
        self.values.push(value);
        self.grads.push(None);
        self.grad_vars.push(None);
        self.taken.push(false);
        self.ops.push(op);
        self.consumed.push(false);
        Var {
            index: id,
            tape_id: self.tape_id,
            generation: self.generation,
        }
    }

    /// The backward of `x @ w^T` into `x` and `w`, for [`Rec::Linear`] and
    /// [`Rec::LinearAcc`].
    fn linear_grads(&mut self, x: usize, w: usize, grad: &Tensor) -> Result<(), OjasError> {
        let xv = self.values[x].clone();
        let wv = self.values[w].clone();
        if self.is_frozen(w) {
            let gx = self.backend.linear_backward_input(&xv, &wv, grad)?;
            return self.acc(x, gx);
        }
        // A frozen input with a trainable weight: no input gradient is
        // formed, as for a frozen weight above. The weight gradient is
        // `linear_backward_weight`'s, the full path's `grad_weight` bit
        // for bit. (Both frozen is the branch above, which keeps the dX-only
        // call; a frozen `x` then drops its gradient in `acc`.)
        if self.is_frozen(x) {
            let gw = self.backend.linear_backward_weight(&xv, &wv, grad)?;
            return self.acc(w, gw);
        }
        let (gx, gw) = self.backend.linear_backward(&xv, &wv, grad)?;
        self.acc(x, gx)?;
        self.acc(w, gw)
    }

    /// An input, weight and bias gradient into their nodes.
    fn affine_grads(
        &mut self,
        x: usize,
        w: usize,
        b: usize,
        g: AffineGrad,
    ) -> Result<(), OjasError> {
        self.acc(x, g.input)?;
        self.acc(w, g.weight)?;
        self.acc(b, g.bias)
    }

    /// A convolution's gradients into its input, weight and bias nodes. The
    /// backend returns a bias gradient exactly when it was given the bias.
    fn conv_grads(
        &mut self,
        x: usize,
        w: usize,
        b: Option<usize>,
        g: ConvGrad,
    ) -> Result<(), OjasError> {
        self.acc(x, g.input)?;
        self.acc(w, g.weight)?;
        match (b, g.bias) {
            (Some(b), Some(gb)) => self.acc(b, gb),
            (None, None) => Ok(()),
            _ => Err(OjasError::Backend {
                id: self.backend.id(),
                detail: "conv backward's bias gradient does not match its bias".to_string(),
            }),
        }
    }

    /// Add `grad` into node `id`'s gradient. The first gradient is kept as
    /// it is. A later one is added with [`ojas_core::BackendOptim::accumulate_grad`] into
    /// whichever of the two this tape holds alone, the existing gradient
    /// unless only the incoming one is unshared, so a fan-in allocates
    /// nothing while either is solely owned; with both shared (both came
    /// from [`Rec::Add`]) the backend builds the sum in a new tensor. The
    /// sum is one rounding of `old + grad`, and addition commutes, so the
    /// bits do not depend on which side is written. Before 2026-10-07 every
    /// fan-in built a new tensor with `residual_add_forward`.
    ///
    /// A gradient whose shape is not the forward value's is
    /// [`OjasError::Backend`] and is not stored. [`ojas_core::BackendOptim::accumulate_grad`]
    /// only compares two gradients with each other, so two wrong gradients
    /// of one shape would otherwise add and stay. A frozen node still drops
    /// its gradient without consulting the shape: nothing is kept either way.
    fn acc(&mut self, id: usize, grad: Tensor) -> Result<(), OjasError> {
        if self.is_frozen(id) {
            return Ok(());
        }
        if grad.shape() != self.values[id].shape() {
            let got = grad.shape().to_vec();
            let want = self.values[id].shape().to_vec();
            return Err(OjasError::Backend {
                id: self.backend.id(),
                detail: format!(
                    "Tape::backward: gradient {got:?} does not match forward var {id} {want:?}"
                ),
            });
        }
        if let Some(old) = self.grads[id].take() {
            let (mut into, from) = if old.shares_allocation() && !grad.shares_allocation() {
                (grad, old)
            } else {
                (old, grad)
            };
            self.backend.accumulate_grad(&mut into, &from)?;
            self.grads[id] = Some(into);
        } else {
            self.grads[id] = Some(grad);
        }
        Ok(())
    }
}

/// [`ojas_core::BackendFloat::linear_accumulate`] into `acc`: the sum, or the error with what
/// is left of `acc` (its contents unspecified once the backend has taken it).
fn linear_acc_forward<B: Backend>(
    be: &B,
    mut acc: Tensor,
    x: &Tensor,
    w: &Tensor,
) -> Result<Tensor, (Tensor, OjasError)> {
    match be.linear_accumulate(&mut acc, x, w) {
        Ok(()) => Ok(acc),
        Err(err) => Err((acc, err)),
    }
}

/// `tensor` as `shape` over the same storage. Reads no bytes, so a device
/// tensor stays on its device.
fn shape_product(op: &'static str, shape: &[usize]) -> Result<usize, OjasError> {
    if shape.contains(&0) {
        return Err(OjasError::Shape {
            op,
            detail: "empty tensor".to_string(),
        });
    }
    checked_product(op, shape)
}

/// The policy in [`Tape::backward_seeded`]: a positive normal `f32`.
fn check_seed(seed: f32) -> Result<(), OjasError> {
    const OP: &str = "Tape::backward_seeded";
    if !seed.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    if !(seed.is_normal() && seed > 0.0) {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("seed {seed:e} must be a positive normal f32"),
        });
    }
    Ok(())
}

/// The policy in [`Tape::backward_seeded_signed`]: any non-zero normal `f32`.
fn check_signed_seed(seed: f32) -> Result<(), OjasError> {
    const OP: &str = "Tape::backward_seeded_signed";
    if !seed.is_finite() {
        return Err(OjasError::NonFinite { op: OP });
    }
    if !seed.is_normal() {
        return Err(OjasError::OutOfRange {
            op: OP,
            detail: format!("seed {seed:e} must be a non-zero normal f32"),
        });
    }
    Ok(())
}

/// A loss is a scalar, so the gradient flowing into it must be one too.
fn require_scalar(grad: &Tensor) -> Result<(), OjasError> {
    if grad.num_elements()? == 1 {
        Ok(())
    } else {
        Err(OjasError::Shape {
            op: "Tape::backward",
            detail: "cross-entropy seed must be a scalar".to_string(),
        })
    }
}

fn scalar_seed(grad: &Tensor) -> Result<f32, OjasError> {
    let data = grad.to_f32_vec()?;
    if data.len() != 1 {
        return Err(OjasError::Shape {
            op: "Tape::backward",
            detail: "cross-entropy seed must be a scalar".to_string(),
        });
    }
    Ok(data[0])
}

#[cfg(test)]
mod swiglu_tape_tests {
    use ojas_core::{BackendModule, Budget, Tensor};
    use ojas_cpu::CpuBackend;

    use super::Tape;

    #[test]
    fn tape_swiglu_matches_backend_forward_and_backward() {
        let budget = Budget::new(1 << 22);
        let cpu = CpuBackend::new(budget.clone());
        let gate_t =
            Tensor::from_f32(&[-1.5, -0.5, 0.25, 1.0, 2.0, -0.1], &[2, 3], &budget).unwrap();
        let up_t = Tensor::from_f32(&[0.5, -1.2, 0.8, 1.5, -0.3, 0.9], &[2, 3], &budget).unwrap();
        let seed_t =
            Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75, -1.0, 0.4], &[2, 3], &budget).unwrap();

        let mut tape = Tape::new(&cpu);
        let g = tape.leaf(gate_t.clone()).unwrap();
        let u = tape.leaf(up_t.clone()).unwrap();
        let s = tape.leaf(seed_t.clone()).unwrap();
        let y = tape.swiglu(g, u).unwrap();
        let y_val = tape.value(y).unwrap().to_f32_vec().unwrap();

        let expected_y = cpu
            .swiglu_forward(&gate_t, &up_t)
            .unwrap()
            .to_f32_vec()
            .unwrap();
        assert_eq!(y_val, expected_y);

        let weighted = tape.mul(y, s).unwrap();
        let flat = tape.reshape(weighted, &[6]).unwrap();
        let loss = tape.reduce_sum(flat, 0).unwrap();
        tape.backward(loss).unwrap();
        let (expected_dg, expected_du) = cpu.swiglu_backward(&gate_t, &up_t, &seed_t).unwrap();
        assert_eq!(
            tape.grad(g)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            expected_dg.to_f32_vec().unwrap()
        );
        assert_eq!(
            tape.grad(u)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            expected_du.to_f32_vec().unwrap()
        );
    }

    #[test]
    fn backward_with_grads_seeds_multi_root_in_exact_f32() {
        let budget = Budget::new(1 << 22);
        let cpu = CpuBackend::new(budget.clone());
        let x_t = Tensor::from_f32(&[0.5, -1.25, 0.75, 2.0, -0.5, 1.5], &[3, 2], &budget).unwrap();
        let ids_a = Tensor::from_u32(&[0, 2], &[2], &budget).unwrap();
        let ids_b = Tensor::from_u32(&[1, 2], &[2], &budget).unwrap();
        // Non-BF16-representable low mantissa bits in f32:
        let dh_a = Tensor::from_f32(
            &[1.000_122_1, -0.500_061_04, 0.250_030_52, -1.000_244_1],
            &[2, 2],
            &budget,
        )
        .unwrap();
        let dh_b = Tensor::from_f32(
            &[0.125_015_26, 0.375_045_78, 0.625_076_3, 0.875_106_8],
            &[2, 2],
            &budget,
        )
        .unwrap();

        let mut tape = Tape::new(&cpu);
        let x = tape.leaf(x_t).unwrap();
        let ha = tape.embedding(x, ids_a).unwrap();
        let hb = tape.embedding(x, ids_b).unwrap();
        tape.backward_with_grads([(ha, dh_a.clone()), (hb, dh_b.clone())])
            .unwrap();

        let gx = tape
            .grad(x)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let a = dh_a.to_f32_vec().unwrap();
        let b = dh_b.to_f32_vec().unwrap();
        // Row 0 receives dh_a[0], row 1 receives dh_b[0], row 2 receives dh_a[1] + dh_b[1].
        let expected = [a[0], a[1], b[0], b[1], a[2] + b[2], a[3] + b[3]];
        assert_eq!(
            gx.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "backward_with_grads must preserve exact f32 bits across roots"
        );
    }

    #[test]
    fn backward_with_grads_refuses_empty_shape_mismatch_and_repeat() {
        let budget = Budget::new(1 << 20);
        let cpu = CpuBackend::new(budget.clone());
        let x_t = Tensor::from_f32(&[1.0, 2.0], &[2], &budget).unwrap();
        let g_ok = Tensor::from_f32(&[0.5, -0.5], &[2], &budget).unwrap();
        let g_bad = Tensor::from_f32(&[0.5, -0.5, 1.0], &[3], &budget).unwrap();

        let mut tape = Tape::new(&cpu);
        let x = tape.leaf(x_t).unwrap();
        assert!(tape.backward_with_grads(Vec::new()).is_err());
        assert!(tape.backward_with_grads([(x, g_bad)]).is_err());
        // Duplicate root sums both gradients.
        tape.backward_with_grads([(x, g_ok.clone()), (x, g_ok.clone())])
            .unwrap();
        assert_eq!(
            tape.grad(x)
                .unwrap()
                .present()
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            vec![1.0, -1.0]
        );
        // Second backward without clear_grads is refused.
        assert!(tape.backward_with_grads([(x, g_ok)]).is_err());
    }
}
