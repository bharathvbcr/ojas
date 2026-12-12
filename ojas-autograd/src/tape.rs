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
    AutocastMode, Backend, BackendId, BinaryOp, CeChunk, CeGrads, CompareOp, Conv2dParams,
    ConvGrad, ConvTranspose2dParams, DType, GdnInputs, OjasError, PlacedAffine, ReduceOp,
    RunningStats, Tensor, UnaryOp,
};
use ojas_cpu::CpuBackend;

/// User-defined differentiable operation with custom forward and backward
/// (vector-Jacobian product) hooks.
pub trait CustomOp<B: Backend>: Send + Sync {
    /// Human-readable operation name for diagnostics and error messages.
    fn name(&self) -> &'static str;

    /// Compute the forward output tensor from the recorded input tensors.
    fn forward(&self, backend: &B, inputs: &[&Tensor]) -> Result<Tensor, OjasError>;

    /// Compute one optional gradient per forward input given the upstream
    /// `grad_output`, original `inputs`, and forward `output`.
    fn backward(
        &self,
        backend: &B,
        inputs: &[&Tensor],
        output: &Tensor,
        grad_output: &Tensor,
    ) -> Result<Vec<Option<Tensor>>, OjasError>;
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

/// A fused cross-entropy's seed-1 `(input, weight)` gradients, each `None`
/// when it was not asked for.
type CeGradPair = (Option<Tensor>, Option<Tensor>);

/// One recorded op: its input indices and whatever its backward needs.
///
/// [`Tape::run_op`] computes a record's value from its inputs, so the same
/// record is both how an op is first recorded and how a checkpointed
/// segment is recomputed. Tensors a forward returns beside its value
/// (`lse`, `scales`, `checkpoints`, `grads`) are `None` until it runs; a
/// checkpointed segment keeps its records with them dropped.
#[derive(Clone)]
enum Rec {
    Leaf,
    /// A leaf that takes no gradient ([`Tape::frozen_leaf`]).
    Frozen,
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
        out: usize,
        lse: Option<Tensor>,
        causal: bool,
        window: Option<usize>,
        /// [`AttentionOpts::scale`]: `None` is `1 / sqrt(D)`.
        scale: Option<f32>,
        /// [`AttentionOpts::radius`]: a symmetric band, bidirectional only.
        radius: Option<usize>,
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
    },
    Silu {
        x: usize,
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
    /// Depthwise causal conv + SiLU from a zero state.
    Conv1d {
        x: usize,
        w: usize,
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
    Cast {
        x: usize,
        dtype: DType,
    },
    Contiguous {
        x: usize,
    },
    CompareOp {
        a: usize,
        b: usize,
        op: CompareOp,
    },
    UnaryOp {
        x: usize,
        op: UnaryOp,
    },
    BinaryOp {
        a: usize,
        b: usize,
        op: BinaryOp,
    },
    ReduceOp {
        x: usize,
        axes: Vec<usize>,
        op: ReduceOp,
        keep_dims: bool,
        in_shape: Vec<usize>,
    },
    Matmul {
        a: usize,
        b: usize,
    },
    Custom {
        inputs: Vec<usize>,
        op_idx: usize,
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
}

impl Rec {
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
                out,
                lse,
                causal,
                window,
                scale,
                radius,
            } => Rec::Attn {
                q: m(q),
                k: m(k),
                v: m(v),
                bias: bias.map(m),
                key_lens,
                out: m(out),
                lse,
                causal,
                window,
                scale,
                radius,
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
            } => Rec::Gdn {
                q: m(q),
                k: m(k),
                v: m(v),
                g: m(g),
                beta: m(beta),
                checkpoints,
            },
            Rec::Silu { x } => Rec::Silu { x: m(x) },
            Rec::Sigmoid { x } => Rec::Sigmoid { x: m(x) },
            Rec::GdnDecay { a, a_log, dt_bias } => Rec::GdnDecay {
                a: m(a),
                a_log: m(a_log),
                dt_bias: m(dt_bias),
            },
            Rec::Conv1d { x, w } => Rec::Conv1d { x: m(x), w: m(w) },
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
            Rec::Cast { x, dtype } => Rec::Cast { x: m(x), dtype },
            Rec::Contiguous { x } => Rec::Contiguous { x: m(x) },
            Rec::CompareOp { a, b, op } => Rec::CompareOp {
                a: m(a),
                b: m(b),
                op,
            },
            Rec::UnaryOp { x, op } => Rec::UnaryOp { x: m(x), op },
            Rec::BinaryOp { a, b, op } => Rec::BinaryOp {
                a: m(a),
                b: m(b),
                op,
            },
            Rec::ReduceOp {
                x,
                axes,
                op,
                keep_dims,
                in_shape,
            } => Rec::ReduceOp {
                x: m(x),
                axes,
                op,
                keep_dims,
                in_shape,
            },
            Rec::Matmul { a, b } => Rec::Matmul { a: m(a), b: m(b) },
            Rec::Custom { inputs, op_idx } => Rec::Custom {
                inputs: inputs.into_iter().map(m).collect(),
                op_idx,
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
            _ => {}
        }
        self
    }
}

/// A checkpointed segment: its records as they were made from node `start`
/// on, which of those nodes are its outputs, and the output gradients the
/// backward walk gathers until part 0 replays it.
struct Segment {
    start: usize,
    ops: Vec<Rec>,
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
    taken: Vec<bool>,
    ops: Vec<Rec>,
    segments: Vec<Segment>,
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
    /// When `true`, backward passes retain the recorded graph so subsequent
    /// backward calls can run without calling [`Tape::clear_grads`] first.
    retain_graph: bool,
    /// Registered custom ops referenced by [`Rec::Custom::op_idx`].
    custom_ops: Vec<Arc<dyn CustomOp<B>>>,
}

impl<B: Backend> Tape<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            tape_id: NEXT_TAPE_ID.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            values: Vec::new(),
            grads: Vec::new(),
            taken: Vec::new(),
            ops: Vec::new(),
            segments: Vec::new(),
            in_segment: false,
            consumed: Vec::new(),
            floor: 0,
            dequants: 0,
            backward_ran: false,
            retain_graph: false,
            custom_ops: Vec::new(),
        }
    }

    /// Enable or disable graph-retaining mode for backward passes.
    pub fn set_retain_graph(&mut self, retain: bool) {
        self.retain_graph = retain;
    }

    /// Returns whether graph-retaining mode is enabled.
    pub fn retain_graph(&self) -> bool {
        self.retain_graph
    }

    pub fn backend(&self) -> &B {
        &self.backend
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
        self.taken.clear();
        self.ops.clear();
        self.segments.clear();
        self.consumed.clear();
        self.custom_ops.clear();
        self.values.shrink_to_fit();
        self.grads.shrink_to_fit();
        self.taken.shrink_to_fit();
        self.ops.shrink_to_fit();
        self.segments.shrink_to_fit();
        self.consumed.shrink_to_fit();
        self.custom_ops.shrink_to_fit();
        self.backward_ran = false;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Drop stored gradients and reset the backward state so another backward
    /// pass can run on the same recorded graph.
    pub fn clear_grads(&mut self) {
        self.grads.iter_mut().for_each(|slot| *slot = None);
        self.taken.iter_mut().for_each(|t| *t = false);
        self.backward_ran = false;
    }

    /// Record a leaf. A host tensor on a device backend is uploaded first.
    pub fn leaf(&mut self, value: Tensor) -> Result<Var, OjasError> {
        let value = self.place(value)?;
        Ok(self.push(value, Rec::Leaf))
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

    /// Whether node `index` is a frozen leaf or a reshape or permute view
    /// of one: nothing recorded would ever read its gradient.
    fn is_frozen(&self, mut index: usize) -> bool {
        loop {
            match &self.ops[index] {
                Rec::Frozen => return true,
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

    /// Move `var`'s gradient out of the tape without copying it.
    ///
    /// The tape keeps no handle to the returned tensor, so a trainer can
    /// pass it to [`ojas_core::BackendFloat::accumulate_grad`] or an in-place op and then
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

    pub fn embedding(&mut self, table: Var, ids: Tensor) -> Result<Var, OjasError> {
        let table = self.index(table, "Tape::embedding")?;
        let ids = self.place(ids)?;
        self.record(Rec::Embed { table, ids })
    }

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
    /// the product ([`ojas_core::linear_accumulate_dims`]).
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

    pub fn rms_norm(&mut self, x: Var, w: Var, eps: f32) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::rms_norm")?;
        let w = self.index(w, "Tape::rms_norm")?;
        self.record(Rec::Rms { x, w, eps })
    }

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
    /// (`ojas_core::METAL_MAX_GENERAL_HEAD_DIM`): `backward` fails with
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
        const OP: &str = "Tape::attention";
        let q = self.index(q, OP)?;
        let k = self.index(k, OP)?;
        let v = self.index(v, OP)?;
        let bias = bias.map(|b| self.index(b, OP)).transpose()?;
        let key_lens = key_lens.map(|t| self.place(t)).transpose()?;
        self.record(Rec::Attn {
            q,
            k,
            v,
            bias,
            key_lens,
            out: self.values.len(),
            lse: None,
            causal,
            window,
            scale,
            radius,
        })
    }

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
        })
    }

    /// Depthwise causal conv over time then SiLU
    /// ([`ojas_core::BackendModule::causal_conv1d_silu_forward`]): `x` `[B, T, C]`, `w`
    /// `[C, K]`, from a zero state.
    pub fn causal_conv1d_silu(&mut self, x: Var, w: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::causal_conv1d_silu")?;
        let w = self.index(w, "Tape::causal_conv1d_silu")?;
        self.record(Rec::Conv1d { x, w })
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

    pub fn silu(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::silu")?;
        self.record(Rec::Silu { x })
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
        Ok((self.push(value, rec), updated))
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

    /// Cast a tensor to `dtype` ([`ojas_core::BackendCore::cast`]).
    pub fn cast(&mut self, x: Var, dtype: DType) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::cast")?;
        self.record(Rec::Cast { x, dtype })
    }

    /// Materialise a contiguous copy of a tensor or strided view
    /// ([`ojas_core::BackendCore::contiguous`]).
    pub fn contiguous(&mut self, x: Var) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::contiguous")?;
        self.record(Rec::Contiguous { x })
    }

    /// Elementwise comparison returning a `DType::Bool` tensor
    /// ([`ojas_core::BackendCore::compare_op`]). Non-differentiable.
    pub fn compare_op(&mut self, a: Var, b: Var, op: CompareOp) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::compare_op")?;
        let b = self.index(b, "Tape::compare_op")?;
        self.record(Rec::CompareOp { a, b, op })
    }

    /// Primitive elementwise unary op ([`ojas_core::BackendFloat::unary_op`]).
    pub fn unary_op(&mut self, x: Var, op: UnaryOp) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::unary_op")?;
        self.record(Rec::UnaryOp { x, op })
    }

    /// Primitive elementwise binary op with NumPy broadcasting
    /// ([`ojas_core::BackendFloat::binary_op`]).
    pub fn binary_op(&mut self, a: Var, b: Var, op: BinaryOp) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::binary_op")?;
        let b = self.index(b, "Tape::binary_op")?;
        self.record(Rec::BinaryOp { a, b, op })
    }

    /// General multi-axis reduction ([`ojas_core::BackendFloat::reduce_op`]).
    pub fn reduce_op(
        &mut self,
        x: Var,
        axes: &[usize],
        op: ReduceOp,
        keep_dims: bool,
    ) -> Result<Var, OjasError> {
        let x = self.index(x, "Tape::reduce_op")?;
        self.record(Rec::ReduceOp {
            x,
            axes: axes.to_vec(),
            op,
            keep_dims,
            in_shape: Vec::new(),
        })
    }

    /// General batched matrix multiplication with NumPy batch broadcasting
    /// ([`ojas_core::BackendFloat::matmul`]).
    pub fn matmul(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::matmul")?;
        let b = self.index(b, "Tape::matmul")?;
        self.record(Rec::Matmul { a, b })
    }

    /// Swap two dimensions of `x` (convenience wrapper over [`Tape::permute`]).
    pub fn transpose(&mut self, x: Var, dim0: usize, dim1: usize) -> Result<Var, OjasError> {
        let xi = self.index(x, "Tape::transpose")?;
        let rank = self.values[xi].shape().len();
        if dim0 >= rank || dim1 >= rank {
            return Err(OjasError::OutOfRange {
                op: "Tape::transpose",
                detail: format!("transpose dims ({dim0}, {dim1}) out of range for rank {rank}"),
            });
        }
        let mut order: Vec<usize> = (0..rank).collect();
        order.swap(dim0, dim1);
        self.permute(x, &order)
    }

    /// Execute and record a user-defined differentiable [`CustomOp`].
    pub fn custom_op(
        &mut self,
        inputs: &[Var],
        op: Arc<dyn CustomOp<B>>,
    ) -> Result<Var, OjasError> {
        let mut indices = Vec::with_capacity(inputs.len());
        for &v in inputs {
            indices.push(self.index(v, "Tape::custom_op")?);
        }
        let op_idx = self.custom_ops.len();
        self.custom_ops.push(op);
        let res = self.record(Rec::Custom {
            inputs: indices,
            op_idx,
        });
        if res.is_err() {
            self.custom_ops.pop();
        }
        res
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

    pub fn mul(&mut self, a: Var, b: Var) -> Result<Var, OjasError> {
        let a = self.index(a, "Tape::mul")?;
        let b = self.index(b, "Tape::mul")?;
        self.record(Rec::Mul { a, b })
    }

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
    fn record(&mut self, rec: Rec) -> Result<Var, OjasError> {
        if let Rec::LinearAcc { base, x, w } = rec {
            return self.record_linear_acc(base, x, w);
        }
        let (value, rec) = self.run_op(rec)?;
        if matches!(rec, Rec::LinearQ { .. }) {
            self.dequants += 1;
        }
        Ok(self.push(value, rec))
    }

    /// [`Tape::record`] for a [`Rec::LinearAcc`]: the forward
    /// ([`ojas_core::BackendFloat::linear_accumulate`]) is handed `base`'s own value when
    /// nothing will read that value again, so a backend can add into it in place, and a copy of
    /// the handle otherwise. Either way `base` is consumed once the record is pushed; it is also
    /// consumed when the backend returns an error after taking the value, whose contents are
    /// then unspecified. A call [`ojas_core::linear_accumulate_dims`] refuses consumes nothing.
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
        ojas_core::linear_accumulate_dims(&self.values[base], &self.values[x], &self.values[w])?;
        let rec = Rec::LinearAcc { base, x, w };
        let takeable = base >= self.floor
            && base != x
            && base != w
            && !matches!(
                self.ops[base],
                Rec::Leaf | Rec::Frozen | Rec::Checkpoint { .. }
            )
            && !self.ops[base..].iter().any(|r| r.names(base));
        if !takeable {
            let (value, rec) = self.run_op(rec)?;
            self.consumed[base] = true;
            return Ok(self.push(value, rec));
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
                Ok(self.push(sum, rec))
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
    fn run_op(&self, rec: Rec) -> Result<(Tensor, Rec), OjasError> {
        let v = &self.values;
        let be = &self.backend;
        Ok(match rec {
            Rec::Leaf | Rec::Frozen | Rec::Checkpoint { .. } => {
                return Err(OjasError::Backend {
                    id: be.id(),
                    detail: "Tape: a leaf or checkpoint output has no forward to run".to_string(),
                })
            }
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
                causal,
                window,
                scale,
                radius,
                ..
            } => {
                let opts = AttentionOpts {
                    causal,
                    window,
                    bias: bias.map(|b| &v[b]),
                    key_lens: key_lens.as_ref(),
                    scale,
                    radius,
                };
                let (y, lse) = be.attention_forward_saving(&v[q], &v[k], &v[vi], opts)?;
                let rec = Rec::Attn {
                    q,
                    k,
                    v: vi,
                    bias,
                    key_lens,
                    out: v.len(),
                    lse: Some(lse),
                    causal,
                    window,
                    scale,
                    radius,
                };
                (y, rec)
            }
            Rec::Gate { x, w, b, attn, .. } => {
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
                ..
            } => {
                let out = be.chunked_gdn_forward(GdnInputs {
                    q: &v[q],
                    k: &v[k],
                    v: &v[vi],
                    g: &v[g],
                    beta: &v[beta],
                    initial_state: None,
                })?;
                let rec = Rec::Gdn {
                    q,
                    k,
                    v: vi,
                    g,
                    beta,
                    checkpoints: Some(out.checkpoints),
                };
                (out.output, rec)
            }
            Rec::Silu { x } => (be.silu_forward(&v[x])?, rec),
            Rec::Sigmoid { x } => (be.sigmoid_forward(&v[x])?, rec),
            Rec::GdnDecay { a, a_log, dt_bias } => (
                be.gdn_log_decay_forward(&v[a], &v[a_log], &v[dt_bias])?,
                rec,
            ),
            Rec::Conv1d { x, w } => (be.causal_conv1d_silu_forward(&v[x], &v[w])?, rec),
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
            Rec::Cast { x, dtype } => (be.cast(&v[x], dtype)?, rec),
            Rec::Contiguous { x } => (be.contiguous(&v[x])?, rec),
            Rec::CompareOp { a, b, op } => (be.compare_op(&v[a], &v[b], op)?, rec),
            Rec::UnaryOp { x, op } => (be.unary_op(&v[x], op)?, rec),
            Rec::BinaryOp { a, b, op } => (be.binary_op(&v[a], &v[b], op)?, rec),
            Rec::ReduceOp {
                x,
                axes,
                op,
                keep_dims,
                ..
            } => {
                let y = be.reduce_op(&v[x], &axes, op, keep_dims)?;
                let in_shape = v[x].shape().to_vec();
                (
                    y,
                    Rec::ReduceOp {
                        x,
                        axes,
                        op,
                        keep_dims,
                        in_shape,
                    },
                )
            }
            Rec::Matmul { a, b } => (be.matmul(&v[a], &v[b])?, rec),
            Rec::Custom { ref inputs, op_idx } => {
                let in_refs: Vec<&Tensor> = inputs.iter().map(|&idx| &v[idx]).collect();
                let y = self.custom_ops[op_idx].forward(be, &in_refs)?;
                (y, rec)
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
        let want = CeGrads {
            input: !self.is_frozen(x),
            weight: !self.is_frozen(w),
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
    /// [`Tape::backward`] while retaining the recorded graph for subsequent
    /// backward passes without calling [`Tape::clear_grads`].
    pub fn backward_retain(&mut self, var: Var) -> Result<(), OjasError> {
        let prev = self.retain_graph;
        self.retain_graph = true;
        let res = self.backward_seeded(var, 1.0);
        self.retain_graph = prev;
        res
    }

    /// [`Tape::backward_with_grad`] while retaining the recorded graph for
    /// subsequent backward passes without calling [`Tape::clear_grads`].
    pub fn backward_with_grad_retain(&mut self, var: Var, grad: Tensor) -> Result<(), OjasError> {
        let prev = self.retain_graph;
        self.retain_graph = true;
        let res = self.backward_with_grad(var, grad);
        self.retain_graph = prev;
        res
    }

    pub fn backward_seeded(&mut self, var: Var, seed: f32) -> Result<(), OjasError> {
        if self.backward_ran && !self.retain_graph {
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

    /// Walk backward from `var` seeded with an explicit upstream gradient
    /// `grad` whose shape matches `var`'s value (vector-Jacobian product).
    ///
    /// Calling backward a second time on the same tape without first calling
    /// [`Tape::clear_grads`] or [`Tape::clear`] is refused with
    /// [`OjasError::Unsupported`].
    pub fn backward_with_grad(&mut self, var: Var, grad: Tensor) -> Result<(), OjasError> {
        const OP: &str = "Tape::backward_with_grad";
        if self.backward_ran && !self.retain_graph {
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
        self.taken.iter_mut().for_each(|t| *t = false);
        if !self.ops[..=root]
            .iter()
            .any(|r| matches!(r, Rec::Leaf | Rec::Checkpoint { .. }))
        {
            self.backward_ran = true;
            return Ok(());
        }
        let grad = self.place(grad)?;
        self.run_backward(root, grad, None)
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
        } else if !self.retain_graph {
            self.backward_ran = true;
        }
        walked
    }

    /// Differentiate `output` with respect to `inputs`, recording the backward
    /// graph onto this tape as differentiable [`Var`] nodes. Calling
    /// [`Tape::backward`] or [`Tape::grad_vars`] again on the returned `Var`s
    /// computes higher-order (second-order, Hessian-vector products, etc.)
    /// derivatives.
    ///
    /// If `grad_output` is `None`, `output` must be a scalar (`num_elements() == 1`)
    /// and is seeded with `1.0`.
    pub fn grad_vars(
        &mut self,
        output: Var,
        inputs: &[Var],
        grad_output: Option<Var>,
    ) -> Result<Vec<Option<Var>>, OjasError> {
        const OP: &str = "Tape::grad_vars";
        let root = self.index(output, OP)?;
        let mut target_indices = Vec::with_capacity(inputs.len());
        for &inp in inputs {
            target_indices.push(self.index(inp, OP)?);
        }
        let seed_var = match grad_output {
            Some(g) => {
                let gi = self.index(g, OP)?;
                if self.values[gi].shape() != self.values[root].shape() {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!(
                            "grad_output shape {:?} does not match output shape {:?}",
                            self.values[gi].shape(),
                            self.values[root].shape()
                        ),
                    });
                }
                g
            }
            None => {
                if self.values[root].num_elements()? != 1 {
                    return Err(OjasError::Shape {
                        op: OP,
                        detail: format!(
                            "grad_vars root shape {:?} is not a scalar; pass grad_output",
                            self.values[root].shape()
                        ),
                    });
                }
                let ones =
                    self.backend
                        .fill(self.values[root].shape(), self.values[root].dtype(), 1.0)?;
                self.frozen_leaf(ones)?
            }
        };

        let mut gmap: Vec<Option<Var>> = vec![None; root + 1];
        gmap[root] = Some(seed_var);

        for idx in (0..=root).rev() {
            let Some(g) = gmap[idx] else {
                continue;
            };
            let op = self.ops[idx].clone();
            let v_out = self.var_of_idx(idx);
            match op {
                Rec::Leaf | Rec::Frozen | Rec::CompareOp { .. } => {}
                Rec::Add { x, y } | Rec::BroadcastAdd { a: x, b: y } => {
                    let xs = self.values[x].shape().to_vec();
                    let ys = self.values[y].shape().to_vec();
                    let gx = self.unbroadcast_var(g, &xs)?;
                    let gy = self.unbroadcast_var(g, &ys)?;
                    self.acc_var(&mut gmap, x, gx)?;
                    self.acc_var(&mut gmap, y, gy)?;
                }
                Rec::Sub { a, b } => {
                    let as_ = self.values[a].shape().to_vec();
                    let bs = self.values[b].shape().to_vec();
                    let ga = self.unbroadcast_var(g, &as_)?;
                    let neg_g = self.unary_op(g, UnaryOp::Neg)?;
                    let gb = self.unbroadcast_var(neg_g, &bs)?;
                    self.acc_var(&mut gmap, a, ga)?;
                    self.acc_var(&mut gmap, b, gb)?;
                }
                Rec::Mul { a, b } | Rec::BroadcastMul { a, b } => {
                    let va = self.var_of_idx(a);
                    let vb = self.var_of_idx(b);
                    let as_ = self.values[a].shape().to_vec();
                    let bs = self.values[b].shape().to_vec();
                    let ga = self.binary_op(g, vb, BinaryOp::Mul)?;
                    let ga = self.unbroadcast_var(ga, &as_)?;
                    let gb = self.binary_op(g, va, BinaryOp::Mul)?;
                    let gb = self.unbroadcast_var(gb, &bs)?;
                    self.acc_var(&mut gmap, a, ga)?;
                    self.acc_var(&mut gmap, b, gb)?;
                }
                Rec::Div { a, b } => {
                    let va = self.var_of_idx(a);
                    let vb = self.var_of_idx(b);
                    let as_ = self.values[a].shape().to_vec();
                    let bs = self.values[b].shape().to_vec();
                    let ga = self.binary_op(g, vb, BinaryOp::Div)?;
                    let ga = self.unbroadcast_var(ga, &as_)?;
                    let b2 = self.binary_op(vb, vb, BinaryOp::Mul)?;
                    let ga_num = self.binary_op(g, va, BinaryOp::Mul)?;
                    let gb_pos = self.binary_op(ga_num, b2, BinaryOp::Div)?;
                    let gb_neg = self.unary_op(gb_pos, UnaryOp::Neg)?;
                    let gb = self.unbroadcast_var(gb_neg, &bs)?;
                    self.acc_var(&mut gmap, a, ga)?;
                    self.acc_var(&mut gmap, b, gb)?;
                }
                Rec::Scale { x, scale } => {
                    let gx = self.scale(g, scale)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Pow { x, exponent } => {
                    let vx = self.var_of_idx(x);
                    let xp = self.pow(vx, exponent - 1.0)?;
                    let coeff = self.scale(xp, exponent)?;
                    let gx = self.binary_op(g, coeff, BinaryOp::Mul)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Sqrt { x, .. } => {
                    let two_y = self.scale(v_out, 2.0)?;
                    let gx = self.binary_op(g, two_y, BinaryOp::Div)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Exp { x, .. } => {
                    let gx = self.binary_op(g, v_out, BinaryOp::Mul)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Log { x } => {
                    let vx = self.var_of_idx(x);
                    let gx = self.binary_op(g, vx, BinaryOp::Div)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Tanh { x, .. } => {
                    let one = self.frozen_scalar_like(v_out, 1.0)?;
                    let y2 = self.binary_op(v_out, v_out, BinaryOp::Mul)?;
                    let deriv = self.binary_op(one, y2, BinaryOp::Sub)?;
                    let gx = self.binary_op(g, deriv, BinaryOp::Mul)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Sigmoid { x } => {
                    let one = self.frozen_scalar_like(v_out, 1.0)?;
                    let one_minus_y = self.binary_op(one, v_out, BinaryOp::Sub)?;
                    let deriv = self.binary_op(v_out, one_minus_y, BinaryOp::Mul)?;
                    let gx = self.binary_op(g, deriv, BinaryOp::Mul)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Relu { x } => {
                    let vx = self.var_of_idx(x);
                    let dt = self.values[x].dtype();
                    let zero = self.frozen_scalar_like(vx, 0.0)?;
                    let mask_b = self.compare_op(vx, zero, CompareOp::Gt)?;
                    let mask = self.cast(mask_b, dt)?;
                    let gx = self.binary_op(g, mask, BinaryOp::Mul)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Silu { x } => {
                    let vx = self.var_of_idx(x);
                    let s = self.unary_op(vx, UnaryOp::Sigmoid)?;
                    let one = self.frozen_scalar_like(vx, 1.0)?;
                    let one_minus_s = self.binary_op(one, s, BinaryOp::Sub)?;
                    let x_term = self.binary_op(vx, one_minus_s, BinaryOp::Mul)?;
                    let bracket = self.binary_op(one, x_term, BinaryOp::Add)?;
                    let deriv = self.binary_op(s, bracket, BinaryOp::Mul)?;
                    let gx = self.binary_op(g, deriv, BinaryOp::Mul)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::UnaryOp { x, op } => {
                    let vx = self.var_of_idx(x);
                    let gx = self.prim_unary_grad_var(vx, v_out, g, op)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::BinaryOp { a, b, op } => {
                    let va = self.var_of_idx(a);
                    let vb = self.var_of_idx(b);
                    let (ga, gb) = self.prim_binary_grad_var(va, vb, v_out, g, op)?;
                    if let Some(ga) = ga {
                        self.acc_var(&mut gmap, a, ga)?;
                    }
                    if let Some(gb) = gb {
                        self.acc_var(&mut gmap, b, gb)?;
                    }
                }
                Rec::ReduceOp {
                    x,
                    ref axes,
                    op,
                    keep_dims,
                    ref in_shape,
                } => {
                    let vx = self.var_of_idx(x);
                    let gx =
                        self.prim_reduce_grad_var(vx, v_out, g, axes, op, keep_dims, in_shape)?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::ReduceSum {
                    x,
                    axis,
                    ref in_shape,
                } => {
                    let vx = self.var_of_idx(x);
                    let gx = self.prim_reduce_grad_var(
                        vx,
                        v_out,
                        g,
                        &[axis],
                        ReduceOp::Sum,
                        false,
                        in_shape,
                    )?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::ReduceMean {
                    x,
                    axis,
                    ref in_shape,
                } => {
                    let vx = self.var_of_idx(x);
                    let gx = self.prim_reduce_grad_var(
                        vx,
                        v_out,
                        g,
                        &[axis],
                        ReduceOp::Mean,
                        false,
                        in_shape,
                    )?;
                    self.acc_var(&mut gmap, x, gx)?;
                }
                Rec::Matmul { a, b } => {
                    let va = self.var_of_idx(a);
                    let vb = self.var_of_idx(b);
                    let (ga, gb) = self.prim_matmul_grad_var(va, vb, g)?;
                    self.acc_var(&mut gmap, a, ga)?;
                    self.acc_var(&mut gmap, b, gb)?;
                }
                Rec::Linear { x, w } => {
                    let vx = self.var_of_idx(x);
                    let vw = self.var_of_idx(w);
                    let gx = self.matmul(g, vw)?;
                    self.acc_var(&mut gmap, x, gx)?;
                    if !self.is_frozen(w) {
                        let x_shape = self.values[x].shape().to_vec();
                        let g_shape = self.values[g.index].shape().to_vec();
                        let in_f = *x_shape.last().unwrap_or(&1);
                        let out_f = *g_shape.last().unwrap_or(&1);
                        let rows = self.values[x].num_elements()? / in_f;
                        let x2 = self.reshape(vx, &[rows, in_f])?;
                        let g2 = self.reshape(g, &[rows, out_f])?;
                        let g2_t = self.transpose(g2, 0, 1)?;
                        let gw = self.matmul(g2_t, x2)?;
                        self.acc_var(&mut gmap, w, gw)?;
                    }
                }
                Rec::Reshape {
                    src, ref src_shape, ..
                } => {
                    let gx = self.reshape(g, src_shape)?;
                    self.acc_var(&mut gmap, src, gx)?;
                }
                Rec::Permute { src, ref inverse } => {
                    let gx = self.permute(g, inverse)?;
                    self.acc_var(&mut gmap, src, gx)?;
                }
                Rec::Contiguous { x } => {
                    self.acc_var(&mut gmap, x, g)?;
                }
                Rec::Cast { x, .. } => {
                    let orig_dt = self.values[x].dtype();
                    if orig_dt.is_float() {
                        let gx = self.cast(g, orig_dt)?;
                        self.acc_var(&mut gmap, x, gx)?;
                    }
                }
                _ => {
                    return Err(OjasError::Unsupported {
                        op: OP,
                        detail: format!(
                            "higher-order grad_vars does not yet support tape record at index {idx}"
                        ),
                    });
                }
            }
        }

        Ok(target_indices.into_iter().map(|i| gmap[i]).collect())
    }

    fn var_of_idx(&self, index: usize) -> Var {
        Var {
            index,
            tape_id: self.tape_id,
            generation: self.generation,
        }
    }

    fn frozen_scalar_like(&mut self, like: Var, val: f64) -> Result<Var, OjasError> {
        let dt = self.values[like.index].dtype();
        let t = self.backend.fill(&[1], dt, val as f32)?;
        self.frozen_leaf(t)
    }

    fn acc_var(&mut self, gmap: &mut [Option<Var>], id: usize, grad: Var) -> Result<(), OjasError> {
        if self.is_frozen(id) {
            return Ok(());
        }
        if let Some(prev) = gmap[id] {
            let sum = self.binary_op(prev, grad, BinaryOp::Add)?;
            gmap[id] = Some(sum);
        } else {
            gmap[id] = Some(grad);
        }
        Ok(())
    }

    fn unbroadcast_var(&mut self, mut g: Var, target_shape: &[usize]) -> Result<Var, OjasError> {
        let cur_shape = self.values[g.index].shape().to_vec();
        if cur_shape == target_shape {
            return Ok(g);
        }
        let extra = cur_shape.len().saturating_sub(target_shape.len());
        let mut axes = Vec::new();
        for ax in 0..extra {
            axes.push(ax);
        }
        for (i, &t_dim) in target_shape.iter().enumerate() {
            let cur_ax = extra + i;
            if t_dim == 1 && cur_shape[cur_ax] > 1 {
                axes.push(cur_ax);
            }
        }
        if !axes.is_empty() {
            g = self.reduce_op(g, &axes, ReduceOp::Sum, true)?;
        }
        if self.values[g.index].shape() != target_shape {
            g = self.reshape(g, target_shape)?;
        }
        Ok(g)
    }

    fn prim_unary_grad_var(
        &mut self,
        vx: Var,
        vy: Var,
        g: Var,
        op: UnaryOp,
    ) -> Result<Var, OjasError> {
        let dt = self.values[vx.index].dtype();
        match op {
            UnaryOp::Neg => self.unary_op(g, UnaryOp::Neg),
            UnaryOp::Abs => {
                let zero = self.frozen_scalar_like(vx, 0.0)?;
                let pos_b = self.compare_op(vx, zero, CompareOp::Gt)?;
                let pos = self.cast(pos_b, dt)?;
                let neg_b = self.compare_op(vx, zero, CompareOp::Lt)?;
                let neg = self.cast(neg_b, dt)?;
                let sign = self.binary_op(pos, neg, BinaryOp::Sub)?;
                self.binary_op(g, sign, BinaryOp::Mul)
            }
            UnaryOp::Exp => self.binary_op(g, vy, BinaryOp::Mul),
            UnaryOp::Log => self.binary_op(g, vx, BinaryOp::Div),
            UnaryOp::Sqrt => {
                let two = self.frozen_scalar_like(vy, 2.0)?;
                let denom = self.binary_op(vy, two, BinaryOp::Mul)?;
                self.binary_op(g, denom, BinaryOp::Div)
            }
            UnaryOp::Rsqrt => {
                let half = self.frozen_scalar_like(vy, -0.5)?;
                let y2 = self.binary_op(vy, vy, BinaryOp::Mul)?;
                let y3 = self.binary_op(y2, vy, BinaryOp::Mul)?;
                let gy3 = self.binary_op(g, y3, BinaryOp::Mul)?;
                self.binary_op(gy3, half, BinaryOp::Mul)
            }
            UnaryOp::Sin => {
                let cx = self.unary_op(vx, UnaryOp::Cos)?;
                self.binary_op(g, cx, BinaryOp::Mul)
            }
            UnaryOp::Cos => {
                let sx = self.unary_op(vx, UnaryOp::Sin)?;
                let gs = self.binary_op(g, sx, BinaryOp::Mul)?;
                self.unary_op(gs, UnaryOp::Neg)
            }
            UnaryOp::Tanh => {
                let one = self.frozen_scalar_like(vy, 1.0)?;
                let y2 = self.binary_op(vy, vy, BinaryOp::Mul)?;
                let deriv = self.binary_op(one, y2, BinaryOp::Sub)?;
                self.binary_op(g, deriv, BinaryOp::Mul)
            }
            UnaryOp::Sigmoid => {
                let one = self.frozen_scalar_like(vy, 1.0)?;
                let one_minus_y = self.binary_op(one, vy, BinaryOp::Sub)?;
                let deriv = self.binary_op(vy, one_minus_y, BinaryOp::Mul)?;
                self.binary_op(g, deriv, BinaryOp::Mul)
            }
            UnaryOp::Relu => {
                let zero = self.frozen_scalar_like(vx, 0.0)?;
                let mask_b = self.compare_op(vx, zero, CompareOp::Gt)?;
                let mask = self.cast(mask_b, dt)?;
                self.binary_op(g, mask, BinaryOp::Mul)
            }
            UnaryOp::Silu => {
                let s = self.unary_op(vx, UnaryOp::Sigmoid)?;
                let one = self.frozen_scalar_like(vx, 1.0)?;
                let one_minus_s = self.binary_op(one, s, BinaryOp::Sub)?;
                let x_term = self.binary_op(vx, one_minus_s, BinaryOp::Mul)?;
                let bracket = self.binary_op(one, x_term, BinaryOp::Add)?;
                let deriv = self.binary_op(s, bracket, BinaryOp::Mul)?;
                self.binary_op(g, deriv, BinaryOp::Mul)
            }
            UnaryOp::Recip => {
                let y2 = self.binary_op(vy, vy, BinaryOp::Mul)?;
                let gy2 = self.binary_op(g, y2, BinaryOp::Mul)?;
                self.unary_op(gy2, UnaryOp::Neg)
            }
            UnaryOp::Square => {
                let two = self.frozen_scalar_like(vx, 2.0)?;
                let two_x = self.binary_op(vx, two, BinaryOp::Mul)?;
                self.binary_op(g, two_x, BinaryOp::Mul)
            }
        }
    }

    fn prim_binary_grad_var(
        &mut self,
        va: Var,
        vb: Var,
        vy: Var,
        g: Var,
        op: BinaryOp,
    ) -> Result<(Option<Var>, Option<Var>), OjasError> {
        let as_ = self.values[va.index].shape().to_vec();
        let bs = self.values[vb.index].shape().to_vec();
        let dt = self.values[va.index].dtype();
        match op {
            BinaryOp::Add => Ok((
                Some(self.unbroadcast_var(g, &as_)?),
                Some(self.unbroadcast_var(g, &bs)?),
            )),
            BinaryOp::Sub => {
                let ng = self.unary_op(g, UnaryOp::Neg)?;
                Ok((
                    Some(self.unbroadcast_var(g, &as_)?),
                    Some(self.unbroadcast_var(ng, &bs)?),
                ))
            }
            BinaryOp::Mul => {
                let ga = self.binary_op(g, vb, BinaryOp::Mul)?;
                let gb = self.binary_op(g, va, BinaryOp::Mul)?;
                Ok((
                    Some(self.unbroadcast_var(ga, &as_)?),
                    Some(self.unbroadcast_var(gb, &bs)?),
                ))
            }
            BinaryOp::Div => {
                let ga = self.binary_op(g, vb, BinaryOp::Div)?;
                let b2 = self.binary_op(vb, vb, BinaryOp::Mul)?;
                let ga_num = self.binary_op(g, va, BinaryOp::Mul)?;
                let gb_pos = self.binary_op(ga_num, b2, BinaryOp::Div)?;
                let gb = self.unary_op(gb_pos, UnaryOp::Neg)?;
                Ok((
                    Some(self.unbroadcast_var(ga, &as_)?),
                    Some(self.unbroadcast_var(gb, &bs)?),
                ))
            }
            BinaryOp::Max | BinaryOp::Min => {
                let cmp = if matches!(op, BinaryOp::Max) {
                    CompareOp::Ge
                } else {
                    CompareOp::Le
                };
                let mask_b_cmp = self.compare_op(va, vb, cmp)?;
                let mask_a = self.cast(mask_b_cmp, dt)?;
                let one = self.frozen_scalar_like(va, 1.0)?;
                let mask_b = self.binary_op(one, mask_a, BinaryOp::Sub)?;
                let ga = self.binary_op(g, mask_a, BinaryOp::Mul)?;
                let gb = self.binary_op(g, mask_b, BinaryOp::Mul)?;
                Ok((
                    Some(self.unbroadcast_var(ga, &as_)?),
                    Some(self.unbroadcast_var(gb, &bs)?),
                ))
            }
            BinaryOp::Pow => {
                let one = self.frozen_scalar_like(va, 1.0)?;
                let b_minus_1 = self.binary_op(vb, one, BinaryOp::Sub)?;
                let a_pow = self.binary_op(va, b_minus_1, BinaryOp::Pow)?;
                let b_a_pow = self.binary_op(vb, a_pow, BinaryOp::Mul)?;
                let ga = self.binary_op(g, b_a_pow, BinaryOp::Mul)?;
                let ga = self.unbroadcast_var(ga, &as_)?;
                let gb = if !self.is_frozen(vb.index) {
                    let log_a = self.unary_op(va, UnaryOp::Log)?;
                    let y_log_a = self.binary_op(vy, log_a, BinaryOp::Mul)?;
                    let gb_raw = self.binary_op(g, y_log_a, BinaryOp::Mul)?;
                    Some(self.unbroadcast_var(gb_raw, &bs)?)
                } else {
                    None
                };
                Ok((Some(ga), gb))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prim_reduce_grad_var(
        &mut self,
        vx: Var,
        vy: Var,
        g: Var,
        axes: &[usize],
        op: ReduceOp,
        keep_dims: bool,
        in_shape: &[usize],
    ) -> Result<Var, OjasError> {
        let dt = self.values[vx.index].dtype();
        let mut kd_shape = in_shape.to_vec();
        let mut reduced_count = 1usize;
        for &ax in axes {
            reduced_count *= in_shape[ax];
            kd_shape[ax] = 1;
        }
        let g_kd = if keep_dims {
            g
        } else {
            self.reshape(g, &kd_shape)?
        };
        let zeros = self.frozen_leaf(self.backend.fill(in_shape, dt, 0.0)?)?;
        let expanded = self.binary_op(zeros, g_kd, BinaryOp::Add)?;
        match op {
            ReduceOp::Sum => Ok(expanded),
            ReduceOp::Mean => {
                let inv = self.frozen_scalar_like(vx, 1.0 / reduced_count as f64)?;
                self.binary_op(expanded, inv, BinaryOp::Mul)
            }
            ReduceOp::Max => {
                let y_kd = if keep_dims {
                    vy
                } else {
                    self.reshape(vy, &kd_shape)?
                };
                let eq = self.compare_op(vx, y_kd, CompareOp::Eq)?;
                let mask = self.cast(eq, dt)?;
                let count = self.reduce_op(mask, axes, ReduceOp::Sum, true)?;
                let norm_mask = self.binary_op(mask, count, BinaryOp::Div)?;
                self.binary_op(expanded, norm_mask, BinaryOp::Mul)
            }
        }
    }

    fn prim_matmul_grad_var(&mut self, va: Var, vb: Var, g: Var) -> Result<(Var, Var), OjasError> {
        let a_shape = self.values[va.index].shape().to_vec();
        let b_shape = self.values[vb.index].shape().to_vec();
        let g_shape = self.values[g.index].shape().to_vec();
        let a_1d = a_shape.len() == 1;
        let b_1d = b_shape.len() == 1;
        let a_nd = if a_1d {
            self.reshape(va, &[1, a_shape[0]])?
        } else {
            va
        };
        let b_nd = if b_1d {
            self.reshape(vb, &[b_shape[0], 1])?
        } else {
            vb
        };
        let g_nd = match (a_1d, b_1d) {
            (true, true) => self.reshape(g, &[1, 1])?,
            (true, false) => {
                let mut s = g_shape.clone();
                let last = s.len() - 1;
                s.insert(last, 1);
                self.reshape(g, &s)?
            }
            (false, true) => {
                let mut s = g_shape.clone();
                s.push(1);
                self.reshape(g, &s)?
            }
            (false, false) => g,
        };
        let ra = self.values[a_nd.index].shape().len();
        let rb = self.values[b_nd.index].shape().len();
        let b_t = self.transpose(b_nd, rb - 2, rb - 1)?;
        let a_t = self.transpose(a_nd, ra - 2, ra - 1)?;
        let ga_full = self.matmul(g_nd, b_t)?;
        let gb_full = self.matmul(a_t, g_nd)?;
        let a_nd_shape = self.values[a_nd.index].shape().to_vec();
        let b_nd_shape = self.values[b_nd.index].shape().to_vec();
        let ga_unb = self.unbroadcast_var(ga_full, &a_nd_shape)?;
        let gb_unb = self.unbroadcast_var(gb_full, &b_nd_shape)?;
        let ga = if a_1d {
            self.reshape(ga_unb, &a_shape)?
        } else {
            ga_unb
        };
        let gb = if b_1d {
            self.reshape(gb_unb, &b_shape)?
        } else {
            gb_unb
        };
        Ok((ga, gb))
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
            self.backward_one(index, op, &grad, seed)?;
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
        self.taken.truncate(len);
        self.ops.truncate(len);
        self.consumed.truncate(len);
    }

    /// The record at `index`, for one backward step. A fused cross-entropy's
    /// stored gradients are moved out rather than shared, so the gradient
    /// it hands to a leaf has no other owner.
    fn op_for_backward(&mut self, index: usize) -> Rec {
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
        index: usize,
        op: Rec,
        grad: &Tensor,
        seed: Option<f32>,
    ) -> Result<(), OjasError> {
        match op {
            Rec::Leaf | Rec::Frozen => Ok(()),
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
                out,
                lse,
                causal,
                window,
                scale,
                radius,
            } => {
                let lse = lse.ok_or_else(|| self.missing("attention's lse"))?;
                let opts = AttentionOpts {
                    causal,
                    window,
                    bias: bias.map(|b| &self.values[b]),
                    key_lens: key_lens.as_ref(),
                    scale,
                    radius,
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
            Rec::Conv1d { x, w } => {
                let (xv, wv) = (self.values[x].clone(), self.values[w].clone());
                let (gx, gw) = self.backend.causal_conv1d_silu_backward(&xv, &wv, grad)?;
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
            Rec::Cast { x, .. } => {
                let orig_dt = self.values[x].dtype();
                if orig_dt.is_float() {
                    let gx = self.backend.cast(grad, orig_dt)?;
                    self.acc(x, gx)
                } else {
                    Ok(())
                }
            }
            Rec::Contiguous { x } => self.acc(x, grad.clone()),
            Rec::CompareOp { .. } => Ok(()),
            Rec::UnaryOp { x, op } => {
                let xv = self.values[x].clone();
                let yv = self.values[index].clone();
                let gx = prim_unary_backward(&self.backend, &xv, &yv, grad, op)?;
                self.acc(x, gx)
            }
            Rec::BinaryOp { a, b, op } => {
                let av = self.values[a].clone();
                let bv = self.values[b].clone();
                let yv = self.values[index].clone();
                let need_b = !self.is_frozen(b);
                let (ga, gb) =
                    prim_binary_backward(&self.backend, &av, &bv, &yv, grad, op, need_b)?;
                self.acc(a, ga)?;
                if let Some(gb) = gb {
                    self.acc(b, gb)?;
                }
                Ok(())
            }
            Rec::ReduceOp {
                x,
                ref axes,
                op,
                keep_dims,
                ref in_shape,
            } => {
                let xv = self.values[x].clone();
                let yv = self.values[index].clone();
                let gx = prim_reduce_backward(
                    &self.backend,
                    &xv,
                    &yv,
                    grad,
                    axes,
                    op,
                    keep_dims,
                    in_shape,
                )?;
                self.acc(x, gx)
            }
            Rec::Matmul { a, b } => {
                let av = self.values[a].clone();
                let bv = self.values[b].clone();
                let (ga, gb) = prim_matmul_backward(&self.backend, &av, &bv, grad)?;
                self.acc(a, ga)?;
                self.acc(b, gb)
            }
            Rec::Custom { ref inputs, op_idx } => {
                let op = Arc::clone(&self.custom_ops[op_idx]);
                let in_vals: Vec<Tensor> =
                    inputs.iter().map(|&idx| self.values[idx].clone()).collect();
                let in_refs: Vec<&Tensor> = in_vals.iter().collect();
                let out_val = self.values[index].clone();
                let grads = op.backward(&self.backend, &in_refs, &out_val, grad)?;
                if grads.len() != inputs.len() {
                    return Err(OjasError::Backend {
                        id: self.backend.id(),
                        detail: format!(
                            "CustomOp({}) backward returned {} grads for {} inputs",
                            op.name(),
                            grads.len(),
                            inputs.len()
                        ),
                    });
                }
                for (&inp_idx, g_opt) in inputs.iter().zip(grads) {
                    if let Some(g) = g_opt {
                        self.acc(inp_idx, g)?;
                    }
                }
                Ok(())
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
                let same_shape = self.values[x].shape() == self.values[y].shape();
                let keep_shared = same_shape
                    && (!grad.bf16_exact()
                        || (self.backend.autocast_mode()? == AutocastMode::Bf16
                            && self.values[x].bf16_exact()
                            && self.values[y].bf16_exact()));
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
    /// [`ojas_core::BackendFloat::scale_grad`], which the CPU does in place with no copy
    /// (before 2026-10-07 the CPU path copied `raw` out to a `Vec`, scaled
    /// it and built a new tensor, for a fused loss including the
    /// vocab-by-d_model weight gradient). A loss below the root scales by
    /// `grad`: read on the CPU, and on a device broadcast there and
    /// multiplied ([`ojas_core::broadcast_scalar`]), so nothing is read back.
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
                let full = ojas_core::broadcast_scalar(&self.backend, grad, raw.shape())?;
                return self.backend.mul_forward(&raw, &full);
            }
        };
        if seed != 1.0 {
            self.backend.scale_grad(&mut raw, seed)?;
        }
        Ok(raw)
    }

    fn push(&mut self, value: Tensor, op: Rec) -> Var {
        let id = self.values.len();
        self.values.push(value);
        self.grads.push(None);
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
    /// it is. A later one is added with [`ojas_core::BackendFloat::accumulate_grad`] into
    /// whichever of the two this tape holds alone, the existing gradient
    /// unless only the incoming one is unshared, so a fan-in allocates
    /// nothing while either is solely owned; with both shared (both came
    /// from [`Rec::Add`]) the backend builds the sum in a new tensor. The
    /// sum is one rounding of `old + grad`, and addition commutes, so the
    /// bits do not depend on which side is written. Before 2026-10-07 every
    /// fan-in built a new tensor with `residual_add_forward`.
    ///
    /// A gradient whose shape is not the forward value's is
    /// [`OjasError::Backend`] and is not stored. [`ojas_core::BackendFloat::accumulate_grad`]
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

fn unbroadcast_tensor<B: Backend>(
    be: &B,
    mut g: Tensor,
    target_shape: &[usize],
) -> Result<Tensor, OjasError> {
    if g.shape() == target_shape {
        return Ok(g);
    }
    let cur_shape = g.shape().to_vec();
    let extra = cur_shape.len().saturating_sub(target_shape.len());
    let mut axes = Vec::new();
    for ax in 0..extra {
        axes.push(ax);
    }
    for (i, &t_dim) in target_shape.iter().enumerate() {
        let cur_ax = extra + i;
        if t_dim == 1 && cur_shape[cur_ax] > 1 {
            axes.push(cur_ax);
        }
    }
    if !axes.is_empty() {
        g = be.reduce_op(&g, &axes, ReduceOp::Sum, true)?;
    }
    if g.shape() != target_shape {
        g = g.reshape(target_shape)?;
    }
    Ok(g)
}

fn prim_unary_backward<B: Backend>(
    be: &B,
    x: &Tensor,
    y: &Tensor,
    grad: &Tensor,
    op: UnaryOp,
) -> Result<Tensor, OjasError> {
    let dt = x.dtype();
    match op {
        UnaryOp::Neg => be.unary_op(grad, UnaryOp::Neg),
        UnaryOp::Abs => {
            let zero = be.fill(&[1], dt, 0.0)?;
            let pos = be.cast(&be.compare_op(x, &zero, CompareOp::Gt)?, dt)?;
            let neg = be.cast(&be.compare_op(x, &zero, CompareOp::Lt)?, dt)?;
            let sign = be.binary_op(&pos, &neg, BinaryOp::Sub)?;
            be.binary_op(grad, &sign, BinaryOp::Mul)
        }
        UnaryOp::Exp => be.binary_op(grad, y, BinaryOp::Mul),
        UnaryOp::Log => be.binary_op(grad, x, BinaryOp::Div),
        UnaryOp::Sqrt => {
            let two = be.fill(&[1], dt, 2.0)?;
            let denom = be.binary_op(y, &two, BinaryOp::Mul)?;
            be.binary_op(grad, &denom, BinaryOp::Div)
        }
        UnaryOp::Rsqrt => {
            let half = be.fill(&[1], dt, -0.5)?;
            let y2 = be.binary_op(y, y, BinaryOp::Mul)?;
            let y3 = be.binary_op(&y2, y, BinaryOp::Mul)?;
            let gy3 = be.binary_op(grad, &y3, BinaryOp::Mul)?;
            be.binary_op(&gy3, &half, BinaryOp::Mul)
        }
        UnaryOp::Sin => {
            let cx = be.unary_op(x, UnaryOp::Cos)?;
            be.binary_op(grad, &cx, BinaryOp::Mul)
        }
        UnaryOp::Cos => {
            let sx = be.unary_op(x, UnaryOp::Sin)?;
            let gs = be.binary_op(grad, &sx, BinaryOp::Mul)?;
            be.unary_op(&gs, UnaryOp::Neg)
        }
        UnaryOp::Tanh => {
            let one = be.fill(&[1], dt, 1.0)?;
            let y2 = be.binary_op(y, y, BinaryOp::Mul)?;
            let deriv = be.binary_op(&one, &y2, BinaryOp::Sub)?;
            be.binary_op(grad, &deriv, BinaryOp::Mul)
        }
        UnaryOp::Sigmoid => {
            let one = be.fill(&[1], dt, 1.0)?;
            let one_minus_y = be.binary_op(&one, y, BinaryOp::Sub)?;
            let deriv = be.binary_op(y, &one_minus_y, BinaryOp::Mul)?;
            be.binary_op(grad, &deriv, BinaryOp::Mul)
        }
        UnaryOp::Relu => {
            let zero = be.fill(&[1], dt, 0.0)?;
            let mask = be.cast(&be.compare_op(x, &zero, CompareOp::Gt)?, dt)?;
            be.binary_op(grad, &mask, BinaryOp::Mul)
        }
        UnaryOp::Silu => {
            let s = be.unary_op(x, UnaryOp::Sigmoid)?;
            let one = be.fill(&[1], dt, 1.0)?;
            let one_minus_s = be.binary_op(&one, &s, BinaryOp::Sub)?;
            let x_term = be.binary_op(x, &one_minus_s, BinaryOp::Mul)?;
            let bracket = be.binary_op(&one, &x_term, BinaryOp::Add)?;
            let deriv = be.binary_op(&s, &bracket, BinaryOp::Mul)?;
            be.binary_op(grad, &deriv, BinaryOp::Mul)
        }
        UnaryOp::Recip => {
            let y2 = be.binary_op(y, y, BinaryOp::Mul)?;
            let gy2 = be.binary_op(grad, &y2, BinaryOp::Mul)?;
            be.unary_op(&gy2, UnaryOp::Neg)
        }
        UnaryOp::Square => {
            let two = be.fill(&[1], dt, 2.0)?;
            let two_x = be.binary_op(x, &two, BinaryOp::Mul)?;
            be.binary_op(grad, &two_x, BinaryOp::Mul)
        }
    }
}

fn prim_binary_backward<B: Backend>(
    be: &B,
    a: &Tensor,
    b: &Tensor,
    y: &Tensor,
    grad: &Tensor,
    op: BinaryOp,
    need_b: bool,
) -> Result<(Tensor, Option<Tensor>), OjasError> {
    let dt = a.dtype();
    match op {
        BinaryOp::Add => Ok((
            unbroadcast_tensor(be, grad.clone(), a.shape())?,
            if need_b {
                Some(unbroadcast_tensor(be, grad.clone(), b.shape())?)
            } else {
                None
            },
        )),
        BinaryOp::Sub => Ok((
            unbroadcast_tensor(be, grad.clone(), a.shape())?,
            if need_b {
                let ng = be.unary_op(grad, UnaryOp::Neg)?;
                Some(unbroadcast_tensor(be, ng, b.shape())?)
            } else {
                None
            },
        )),
        BinaryOp::Mul => {
            let ga = unbroadcast_tensor(be, be.binary_op(grad, b, BinaryOp::Mul)?, a.shape())?;
            let gb = if need_b {
                Some(unbroadcast_tensor(
                    be,
                    be.binary_op(grad, a, BinaryOp::Mul)?,
                    b.shape(),
                )?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Div => {
            let ga = unbroadcast_tensor(be, be.binary_op(grad, b, BinaryOp::Div)?, a.shape())?;
            let gb = if need_b {
                let b2 = be.binary_op(b, b, BinaryOp::Mul)?;
                let ga_num = be.binary_op(grad, a, BinaryOp::Mul)?;
                let gb_pos = be.binary_op(&ga_num, &b2, BinaryOp::Div)?;
                let gb_neg = be.unary_op(&gb_pos, UnaryOp::Neg)?;
                Some(unbroadcast_tensor(be, gb_neg, b.shape())?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Max | BinaryOp::Min => {
            let cmp = if matches!(op, BinaryOp::Max) {
                CompareOp::Ge
            } else {
                CompareOp::Le
            };
            let mask_a = be.cast(&be.compare_op(a, b, cmp)?, dt)?;
            let ga =
                unbroadcast_tensor(be, be.binary_op(grad, &mask_a, BinaryOp::Mul)?, a.shape())?;
            let gb = if need_b {
                let one = be.fill(&[1], dt, 1.0)?;
                let mask_b = be.binary_op(&one, &mask_a, BinaryOp::Sub)?;
                Some(unbroadcast_tensor(
                    be,
                    be.binary_op(grad, &mask_b, BinaryOp::Mul)?,
                    b.shape(),
                )?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Pow => {
            let one = be.fill(&[1], dt, 1.0)?;
            let b_minus_1 = be.binary_op(b, &one, BinaryOp::Sub)?;
            let a_pow = be.binary_op(a, &b_minus_1, BinaryOp::Pow)?;
            let b_a_pow = be.binary_op(b, &a_pow, BinaryOp::Mul)?;
            let ga =
                unbroadcast_tensor(be, be.binary_op(grad, &b_a_pow, BinaryOp::Mul)?, a.shape())?;
            let gb = if need_b {
                let log_a = be.unary_op(a, UnaryOp::Log)?;
                let y_log_a = be.binary_op(y, &log_a, BinaryOp::Mul)?;
                Some(unbroadcast_tensor(
                    be,
                    be.binary_op(grad, &y_log_a, BinaryOp::Mul)?,
                    b.shape(),
                )?)
            } else {
                None
            };
            Ok((ga, gb))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn prim_reduce_backward<B: Backend>(
    be: &B,
    x: &Tensor,
    y: &Tensor,
    grad: &Tensor,
    axes: &[usize],
    op: ReduceOp,
    keep_dims: bool,
    in_shape: &[usize],
) -> Result<Tensor, OjasError> {
    let dt = x.dtype();
    let mut kd_shape = in_shape.to_vec();
    let mut reduced_count = 1usize;
    for &ax in axes {
        reduced_count *= in_shape[ax];
        kd_shape[ax] = 1;
    }
    let g_kd = if keep_dims {
        grad.clone()
    } else {
        grad.reshape(&kd_shape)?
    };
    let zeros = be.fill(in_shape, dt, 0.0)?;
    let expanded = be.binary_op(&zeros, &g_kd, BinaryOp::Add)?;
    match op {
        ReduceOp::Sum => Ok(expanded),
        ReduceOp::Mean => {
            let inv = be.fill(&[1], dt, (1.0 / reduced_count as f64) as f32)?;
            be.binary_op(&expanded, &inv, BinaryOp::Mul)
        }
        ReduceOp::Max => {
            let y_kd = if keep_dims {
                y.clone()
            } else {
                y.reshape(&kd_shape)?
            };
            let eq = be.compare_op(x, &y_kd, CompareOp::Eq)?;
            let mask = be.cast(&eq, dt)?;
            let count = be.reduce_op(&mask, axes, ReduceOp::Sum, true)?;
            let norm_mask = be.binary_op(&mask, &count, BinaryOp::Div)?;
            be.binary_op(&expanded, &norm_mask, BinaryOp::Mul)
        }
    }
}

fn prim_matmul_backward<B: Backend>(
    be: &B,
    a: &Tensor,
    b: &Tensor,
    grad: &Tensor,
) -> Result<(Tensor, Tensor), OjasError> {
    let a_shape = a.shape();
    let b_shape = b.shape();
    let a_1d = a_shape.len() == 1;
    let b_1d = b_shape.len() == 1;
    let a_nd = if a_1d {
        a.reshape(&[1, a_shape[0]])?
    } else {
        a.clone()
    };
    let b_nd = if b_1d {
        b.reshape(&[b_shape[0], 1])?
    } else {
        b.clone()
    };
    let g_nd = match (a_1d, b_1d) {
        (true, true) => grad.reshape(&[1, 1])?,
        (true, false) => {
            let mut s = grad.shape().to_vec();
            let last = s.len() - 1;
            s.insert(last, 1);
            grad.reshape(&s)?
        }
        (false, true) => {
            let mut s = grad.shape().to_vec();
            s.push(1);
            grad.reshape(&s)?
        }
        (false, false) => grad.clone(),
    };
    let ra = a_nd.shape().len();
    let rb = b_nd.shape().len();
    let b_t = tensor_transpose_last2(&b_nd, rb - 2, rb - 1)?;
    let a_t = tensor_transpose_last2(&a_nd, ra - 2, ra - 1)?;
    let ga_full = be.matmul(&g_nd, &b_t)?;
    let gb_full = be.matmul(&a_t, &g_nd)?;
    let ga_unb = unbroadcast_tensor(be, ga_full, a_nd.shape())?;
    let gb_unb = unbroadcast_tensor(be, gb_full, b_nd.shape())?;
    let ga = if a_1d {
        ga_unb.reshape(a_shape)?
    } else {
        ga_unb
    };
    let gb = if b_1d {
        gb_unb.reshape(b_shape)?
    } else {
        gb_unb
    };
    Ok((ga, gb))
}

fn tensor_transpose_last2(t: &Tensor, d0: usize, d1: usize) -> Result<Tensor, OjasError> {
    let mut shape = t.shape().to_vec();
    let mut strides = t.strides().to_vec();
    shape.swap(d0, d1);
    strides.swap(d0, d1);
    t.view(&shape, &strides, t.byte_offset())
}
