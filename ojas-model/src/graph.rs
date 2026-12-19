//! One op vocabulary, two executors (`docs/framework-design.md` §2).
//!
//! [`Graph`] has one method per op the nanolab block and the Qwen3.5 hybrid
//! layers ([`crate::qwen35`]) use. `Tape<B>`
//! records each op for training (`V = Var`); [`Eval`] runs it eagerly with
//! no record (`V = Tensor`). Both call the same [`Backend`] method for every
//! op, so under `Numerics::Exact` their forward values are equal bit for bit.

use ojas_autograd::{Tape, Var};
use ojas_core::{
    AttentionOpts, Backend, BackendId, CeChunk, CeGrads, GdnInputs, OjasError, PlacedAffine, Tensor,
};

use crate::spec::ModelSpec;

/// The ops the nanolab block, the Qwen3.5 hybrid layers and their heads
/// need.
///
/// Host tensors passed by reference (`ids`, `cos`, `sin`, `targets`, a KV
/// cache) are made resident on the executor's backend; a tensor already
/// there is shared, not copied.
pub trait Graph {
    /// A value in this graph: a tape variable or a tensor.
    type V: Clone;

    /// The backend every op runs on.
    fn backend_id(&self) -> BackendId;

    /// Refuse a spec this executor cannot run. A tape calls
    /// [`ModelSpec::validate_for_training`] and [`Eval`] calls
    /// [`ModelSpec::validate`]; both accept grouped-query attention.
    fn check_spec(&self, spec: &ModelSpec) -> Result<(), OjasError>;

    /// Bring a parameter into the graph. On a tape it is a leaf whose
    /// gradient [`Tape::take_grad`] returns.
    fn param(&mut self, value: &Tensor) -> Result<Self::V, OjasError>;

    /// Bring a constant or frozen parameter into the graph. On a tape it is
    /// a frozen leaf ([`Tape::frozen_leaf`]): no gradient is kept for it and
    /// a linear over it skips the weight gradient. On [`Eval`] it is
    /// [`Graph::param`].
    fn frozen(&mut self, value: &Tensor) -> Result<Self::V, OjasError>;

    /// The tensor behind `v`.
    fn tensor<'a>(&'a self, v: &'a Self::V) -> Result<&'a Tensor, OjasError>;

    /// Executes or returns embedding.
    fn embedding(&mut self, table: &Self::V, ids: &Tensor) -> Result<Self::V, OjasError>;
    /// Executes or returns linear.
    fn linear(&mut self, x: &Self::V, w: &Self::V) -> Result<Self::V, OjasError>;
    /// `x @ w^T + b` ([`ojas_core::BackendModule::linear_bias_forward`]).
    fn linear_bias(&mut self, x: &Self::V, w: &Self::V, b: &Self::V) -> Result<Self::V, OjasError>;
    /// `x @ W^T` over the frozen, resident affine-quantised weight `q` (never held dense): the
    /// dequantisation to a bf16 `[out, in]` transient and the same `linear_forward` a frozen
    /// dense [`Graph::linear`] runs. On a tape it is [`Tape::linear_q`], which dequantises again
    /// in the backward. `q` must be placed on this executor's backend
    /// ([`OjasError::Placement`] otherwise) and `x` must end in `q.cols()`
    /// ([`OjasError::Shape`]).
    fn linear_q(&mut self, x: &Self::V, q: &PlacedAffine) -> Result<Self::V, OjasError>;
    /// Executes or returns rms norm.
    fn rms_norm(&mut self, x: &Self::V, w: &Self::V, eps: f32) -> Result<Self::V, OjasError>;
    /// Executes or returns rope.
    fn rope(&mut self, x: &Self::V, cos: &Tensor, sin: &Tensor) -> Result<Self::V, OjasError>;
    /// Executes or returns permute.
    fn permute(&mut self, x: &Self::V, dims: &[usize]) -> Result<Self::V, OjasError>;
    /// Causal SDPA. Query is head-major `[B, H, T, D]`; key and value are
    /// `[B, Hkv, T, D]`, with `H` a positive multiple of `Hkv`. With a
    /// `window`, query `t` attends to keys `t - window < j <= t`
    /// ([`ojas_core::BackendModule::causal_sdpa_forward`]).
    fn sdpa(
        &mut self,
        q: &Self::V,
        k: &Self::V,
        v: &Self::V,
        window: Option<usize>,
    ) -> Result<Self::V, OjasError>;
    /// [`ojas_core::BackendModule::cached_attention_forward`]: `q` `[B, Tq, H, D]` against
    /// the `kv_len` positions written to a `[B, Tcap, Hkv, D]` ring cache,
    /// under the same `window` as [`Graph::sdpa`]. Decode uses this path.
    /// Full-sequence training uses [`Graph::sdpa`].
    fn cached_attn(
        &mut self,
        q: &Self::V,
        k_cache: &Self::V,
        v_cache: &Self::V,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Self::V, OjasError>;
    /// Calls [`ojas_core::BackendModule::cached_attention_masked_forward`]: `q`
    /// `[B, Tq, H, D]` against the `kv_len` positions written to a
    /// `[B, Tcap, Hkv, D]` ring cache, with an optional rank-4 `DType::Bool`
    /// visibility `mask` (`[Bm, Hm, Tqm, kv_len]`).
    fn cached_attn_masked(
        &mut self,
        q: &Self::V,
        k_cache: &Self::V,
        v_cache: &Self::V,
        kv_len: usize,
        window: Option<usize>,
        mask: Option<&Tensor>,
    ) -> Result<Self::V, OjasError>;
    /// Per-head sigmoid gate of `x` applied to `attn`.
    fn gate(
        &mut self,
        x: &Self::V,
        w: &Self::V,
        b: &Self::V,
        attn: &Self::V,
    ) -> Result<Self::V, OjasError>;
    /// Value residual `(1 - s) v + s v0`, `s = sigmoid(lambda)`.
    fn vres(&mut self, v: &Self::V, v0: &Self::V, lambda: &Self::V) -> Result<Self::V, OjasError>;
    /// Executes or returns silu.
    fn silu(&mut self, x: &Self::V) -> Result<Self::V, OjasError>;
    /// Executes or returns sigmoid.
    fn sigmoid(&mut self, x: &Self::V) -> Result<Self::V, OjasError>;
    /// Elementwise `tanh` ([`ojas_core::BackendFloat::tanh_forward`]).
    fn tanh(&mut self, x: &Self::V) -> Result<Self::V, OjasError>;
    /// The sum of `x` over `axis`, removing it
    /// ([`ojas_core::BackendFloat::reduce_sum`]).
    fn reduce_sum(&mut self, x: &Self::V, axis: usize) -> Result<Self::V, OjasError>;
    /// The mean of `x` over `axis`, removing it
    /// ([`ojas_core::BackendFloat::reduce_mean`]).
    fn reduce_mean(&mut self, x: &Self::V, axis: usize) -> Result<Self::V, OjasError>;
    /// Average pooling of `x` `[N, C, H, W]`
    /// ([`ojas_core::BackendModule::avg_pool2d_forward`]); global average
    /// pooling is `kernel = stride = [H, W]`.
    fn avg_pool2d(
        &mut self,
        x: &Self::V,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Self::V, OjasError>;
    /// BatchNorm2d in inference mode
    /// ([`ojas_core::BackendModule::batch_norm_forward`] with `training =
    /// false`): `running_mean` and `running_var` `[C]` are constants, nothing
    /// updates and no gradient flows to them. Training-mode BatchNorm2d
    /// returns updated running statistics and is [`Tape::batch_norm2d`] only.
    fn batch_norm2d_eval(
        &mut self,
        x: &Self::V,
        w: &Self::V,
        b: &Self::V,
        running_mean: &Tensor,
        running_var: &Tensor,
        eps: f32,
    ) -> Result<Self::V, OjasError>;
    /// [`ojas_core::BackendModule::gdn_log_decay_forward`]: `a` `[..., H]`, `a_log` and
    /// `dt_bias` `[H]`.
    fn gdn_log_decay(
        &mut self,
        a: &Self::V,
        a_log: &Self::V,
        dt_bias: &Self::V,
    ) -> Result<Self::V, OjasError>;
    /// [`ojas_core::BackendModule::causal_conv1d_silu_forward`]: `x` `[B, T, C]`, `w` `[C, K]`.
    fn conv1d_silu(&mut self, x: &Self::V, w: &Self::V) -> Result<Self::V, OjasError>;
    /// Packed [`ojas_core::BackendModule::causal_conv1d_silu_packed_forward`].
    fn conv1d_silu_packed(
        &mut self,
        x: &Self::V,
        w: &Self::V,
        cu_seqlens: &[u32],
    ) -> Result<Self::V, OjasError>;
    /// The gated delta rule from a zero state
    /// ([`ojas_core::BackendModule::chunked_gdn_forward`]): `q`, `k` `[B, T, H, Dk]`, `v`
    /// `[B, T, H, Dv]`, `g` and `beta` `[B, T, H]`. Returns `[B, T, H, Dv]`.
    fn gdn(
        &mut self,
        q: &Self::V,
        k: &Self::V,
        v: &Self::V,
        g: &Self::V,
        beta: &Self::V,
    ) -> Result<Self::V, OjasError>;
    /// Packed multi-sequence gated delta rule resetting state at `cu_seqlens`.
    fn gdn_packed(
        &mut self,
        q: &Self::V,
        k: &Self::V,
        v: &Self::V,
        g: &Self::V,
        beta: &Self::V,
        cu_seqlens: &[u32],
    ) -> Result<Self::V, OjasError>;
    /// General scaled dot-product attention
    /// ([`ojas_core::BackendModule::attention_forward`]) with optional additive
    /// `bias`, per-batch `key_lens`, causal/window/radius masking, custom
    /// `scale`, and opt-in `-inf` bias masking (`allow_neg_inf_bias`).
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        q: &Self::V,
        k: &Self::V,
        v: &Self::V,
        bias: Option<&Self::V>,
        key_lens: Option<&Tensor>,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        radius: Option<usize>,
        allow_neg_inf_bias: bool,
    ) -> Result<Self::V, OjasError>;
    /// Packed multi-sequence attention over `[1, H, T_total, D]` with `cu_seqlens`.
    #[allow(clippy::too_many_arguments)]
    fn attention_packed(
        &mut self,
        q: &Self::V,
        k: &Self::V,
        v: &Self::V,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        cu_seqlens: &[u32],
    ) -> Result<Self::V, OjasError>;
    /// General attention with an optional rank-4 `DType::Bool` visibility
    /// `mask` (`[Bm, Hm, Tqm, Tk]`), optional differentiable score `bias`,
    /// optional `U32` `key_lens`, `causal`, `window`, `scale`, and `radius`.
    #[allow(clippy::too_many_arguments)]
    fn attention_masked(
        &mut self,
        q: &Self::V,
        k: &Self::V,
        v: &Self::V,
        bias: Option<&Self::V>,
        key_lens: Option<&Tensor>,
        mask: Option<&Tensor>,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        radius: Option<usize>,
    ) -> Result<Self::V, OjasError>;
    /// Concatenate constant tensors (such as RoPE table slices) along `axis` on
    /// this graph's backend, placing host inputs if needed.
    fn concat_tensors(&mut self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError>;
    /// [`ojas_core::BackendModule::gated_rms_norm_forward`].
    fn gated_rms_norm(
        &mut self,
        x: &Self::V,
        z: &Self::V,
        w: &Self::V,
        eps: f32,
    ) -> Result<Self::V, OjasError>;
    /// [`ojas_core::BackendModule::rope_partial_forward`]: `x` `[B, T, H, D]`, `cos` and `sin`
    /// `[T, R]`.
    fn rope_partial(
        &mut self,
        x: &Self::V,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Self::V, OjasError>;
    /// Executes or returns mul.
    fn mul(&mut self, a: &Self::V, b: &Self::V) -> Result<Self::V, OjasError>;
    /// Executes or returns add.
    fn add(&mut self, x: &Self::V, y: &Self::V) -> Result<Self::V, OjasError>;
    /// `base + x @ w^T` through [`ojas_core::BackendFloat::linear_accumulate`]: the value (and,
    /// on a tape, the gradients) of [`Graph::linear`] of `x` and `w` followed by [`Graph::add`]
    /// of `base` and that product, with no product value between them. `base` is consumed.
    fn linear_acc(&mut self, base: Self::V, x: &Self::V, w: &Self::V)
        -> Result<Self::V, OjasError>;
    /// The same contiguous values under another shape. No bytes move.
    fn reshape(&mut self, x: &Self::V, shape: &[usize]) -> Result<Self::V, OjasError>;
    /// Mean cross-entropy of `x @ w^T` through the backend's fused
    /// [`ojas_core::BackendModule::linear_cross_entropy_mean`]. `x` is `[N, d]`, `w` is
    /// `[V, d]`, `targets` is `[N]` `U32`. Returns a rank-0 loss.
    fn lin_ce(
        &mut self,
        x: &Self::V,
        w: &Self::V,
        targets: &Tensor,
        ignore: Option<u32>,
        chunk: CeChunk,
    ) -> Result<Self::V, OjasError>;
    /// Run `body` as one activation-checkpointed segment and return its
    /// outputs. A tape keeps only those outputs and recomputes the rest of
    /// the segment in the backward ([`Tape::checkpoint`]); use the returned
    /// values, not the ones `body` made. [`Eval`] keeps nothing anyway and
    /// runs `body` as it is.
    fn checkpoint<F>(&mut self, body: F) -> Result<Vec<Self::V>, OjasError>
    where
        Self: Sized,
        F: FnOnce(&mut Self) -> Result<Vec<Self::V>, OjasError>;
}

impl<B: Backend> Graph for Tape<B> {
    type V = Var;

    fn backend_id(&self) -> BackendId {
        self.backend().id()
    }

    fn check_spec(&self, spec: &ModelSpec) -> Result<(), OjasError> {
        spec.validate_for_training()
    }

    fn param(&mut self, value: &Tensor) -> Result<Var, OjasError> {
        self.leaf(value.clone())
    }

    fn frozen(&mut self, value: &Tensor) -> Result<Var, OjasError> {
        self.frozen_leaf(value.clone())
    }

    fn tensor<'a>(&'a self, v: &'a Var) -> Result<&'a Tensor, OjasError> {
        self.value(*v)
    }

    fn embedding(&mut self, table: &Var, ids: &Tensor) -> Result<Var, OjasError> {
        Tape::embedding(self, *table, ids.clone())
    }

    fn linear(&mut self, x: &Var, w: &Var) -> Result<Var, OjasError> {
        Tape::linear(self, *x, *w)
    }

    fn linear_bias(&mut self, x: &Var, w: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::linear_bias(self, *x, *w, *b)
    }

    fn linear_q(&mut self, x: &Var, q: &PlacedAffine) -> Result<Var, OjasError> {
        Tape::linear_q(self, *x, q)
    }

    fn rms_norm(&mut self, x: &Var, w: &Var, eps: f32) -> Result<Var, OjasError> {
        Tape::rms_norm(self, *x, *w, eps)
    }

    fn rope(&mut self, x: &Var, cos: &Tensor, sin: &Tensor) -> Result<Var, OjasError> {
        Tape::rope(self, *x, cos.clone(), sin.clone())
    }

    fn permute(&mut self, x: &Var, dims: &[usize]) -> Result<Var, OjasError> {
        Tape::permute(self, *x, dims)
    }

    fn sdpa(&mut self, q: &Var, k: &Var, v: &Var, window: Option<usize>) -> Result<Var, OjasError> {
        Tape::causal_sdpa(self, *q, *k, *v, window)
    }

    /// Refused: cached attention is an inference op with no backward, and
    /// the tape records training graphs only. The decode path runs on
    /// [`Eval`].
    fn cached_attn(
        &mut self,
        _q: &Var,
        _k_cache: &Var,
        _v_cache: &Var,
        _kv_len: usize,
        _window: Option<usize>,
    ) -> Result<Var, OjasError> {
        Err(OjasError::Unsupported {
            op: "Graph::cached_attn",
            detail: "cached attention has no backward; record decode on Eval, not a Tape"
                .to_string(),
        })
    }

    fn cached_attn_masked(
        &mut self,
        _q: &Var,
        _k_cache: &Var,
        _v_cache: &Var,
        _kv_len: usize,
        _window: Option<usize>,
        _mask: Option<&Tensor>,
    ) -> Result<Var, OjasError> {
        Err(OjasError::Unsupported {
            op: "Graph::cached_attn_masked",
            detail: "cached masked attention has no backward; record decode on Eval, not a Tape"
                .to_string(),
        })
    }

    fn gate(&mut self, x: &Var, w: &Var, b: &Var, attn: &Var) -> Result<Var, OjasError> {
        Tape::per_head_gate(self, *x, *w, *b, *attn)
    }

    fn vres(&mut self, v: &Var, v0: &Var, lambda: &Var) -> Result<Var, OjasError> {
        Tape::value_residual(self, *v, *v0, *lambda)
    }

    fn silu(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::silu(self, *x)
    }

    fn sigmoid(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::sigmoid(self, *x)
    }

    fn tanh(&mut self, x: &Var) -> Result<Var, OjasError> {
        Tape::tanh(self, *x)
    }

    fn reduce_sum(&mut self, x: &Var, axis: usize) -> Result<Var, OjasError> {
        Tape::reduce_sum(self, *x, axis)
    }

    fn reduce_mean(&mut self, x: &Var, axis: usize) -> Result<Var, OjasError> {
        Tape::reduce_mean(self, *x, axis)
    }

    fn avg_pool2d(
        &mut self,
        x: &Var,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Var, OjasError> {
        Tape::avg_pool2d(self, *x, kernel, stride)
    }

    fn batch_norm2d_eval(
        &mut self,
        x: &Var,
        w: &Var,
        b: &Var,
        running_mean: &Tensor,
        running_var: &Tensor,
        eps: f32,
    ) -> Result<Var, OjasError> {
        Tape::batch_norm2d(self, *x, *w, *b, running_mean, running_var, false, 0.0, eps)
            .map(|(y, _)| y)
    }

    fn gdn_log_decay(&mut self, a: &Var, a_log: &Var, dt_bias: &Var) -> Result<Var, OjasError> {
        Tape::gdn_log_decay(self, *a, *a_log, *dt_bias)
    }

    fn conv1d_silu(&mut self, x: &Var, w: &Var) -> Result<Var, OjasError> {
        Tape::causal_conv1d_silu(self, *x, *w)
    }

    fn conv1d_silu_packed(
        &mut self,
        x: &Var,
        w: &Var,
        cu_seqlens: &[u32],
    ) -> Result<Var, OjasError> {
        Tape::causal_conv1d_silu_packed(self, *x, *w, cu_seqlens.to_vec())
    }

    fn gdn(&mut self, q: &Var, k: &Var, v: &Var, g: &Var, beta: &Var) -> Result<Var, OjasError> {
        Tape::chunked_gdn(self, *q, *k, *v, *g, *beta)
    }

    fn gdn_packed(
        &mut self,
        q: &Var,
        k: &Var,
        v: &Var,
        g: &Var,
        beta: &Var,
        cu_seqlens: &[u32],
    ) -> Result<Var, OjasError> {
        Tape::chunked_gdn_packed(self, *q, *k, *v, *g, *beta, cu_seqlens.to_vec())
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
        scale: Option<f32>,
        radius: Option<usize>,
        allow_neg_inf_bias: bool,
    ) -> Result<Var, OjasError> {
        Tape::attention_with_opts(
            self,
            *q,
            *k,
            *v,
            bias.copied(),
            key_lens.cloned(),
            causal,
            window,
            scale,
            radius,
            allow_neg_inf_bias,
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
        cu_seqlens: &[u32],
    ) -> Result<Var, OjasError> {
        Tape::attention_packed(self, *q, *k, *v, causal, window, scale, cu_seqlens.to_vec())
    }

    fn attention_masked(
        &mut self,
        q: &Var,
        k: &Var,
        v: &Var,
        bias: Option<&Var>,
        key_lens: Option<&Tensor>,
        mask: Option<&Tensor>,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        radius: Option<usize>,
    ) -> Result<Var, OjasError> {
        Tape::attention_masked(
            self,
            *q,
            *k,
            *v,
            bias.copied(),
            key_lens.cloned(),
            mask.cloned(),
            causal,
            window,
            scale,
            radius,
        )
    }

    fn concat_tensors(&mut self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        let be = self.backend();
        let placed: Vec<Tensor> = inputs
            .iter()
            .map(|t| {
                if be.id() == BackendId::Cpu && t.device().is_none() {
                    Ok((*t).clone())
                } else {
                    be.upload(t)
                }
            })
            .collect::<Result<_, _>>()?;
        let refs: Vec<&Tensor> = placed.iter().collect();
        be.concat(&refs, axis)
    }

    fn gated_rms_norm(&mut self, x: &Var, z: &Var, w: &Var, eps: f32) -> Result<Var, OjasError> {
        Tape::gated_rms_norm(self, *x, *z, *w, eps)
    }

    fn rope_partial(&mut self, x: &Var, cos: &Tensor, sin: &Tensor) -> Result<Var, OjasError> {
        Tape::rope_partial(self, *x, cos.clone(), sin.clone())
    }

    fn mul(&mut self, a: &Var, b: &Var) -> Result<Var, OjasError> {
        Tape::mul(self, *a, *b)
    }

    fn linear_acc(&mut self, base: Var, x: &Var, w: &Var) -> Result<Var, OjasError> {
        Tape::linear_acc(self, base, *x, *w)
    }

    fn add(&mut self, x: &Var, y: &Var) -> Result<Var, OjasError> {
        Tape::add(self, *x, *y)
    }

    fn reshape(&mut self, x: &Var, shape: &[usize]) -> Result<Var, OjasError> {
        Tape::reshape(self, *x, shape)
    }

    fn lin_ce(
        &mut self,
        x: &Var,
        w: &Var,
        targets: &Tensor,
        ignore: Option<u32>,
        chunk: CeChunk,
    ) -> Result<Var, OjasError> {
        Tape::linear_cross_entropy(self, *x, *w, targets.clone(), ignore, chunk)
    }

    fn checkpoint<F>(&mut self, body: F) -> Result<Vec<Var>, OjasError>
    where
        F: FnOnce(&mut Self) -> Result<Vec<Var>, OjasError>,
    {
        Tape::checkpoint(self, body)
    }
}

/// Eager executor: each op runs on `B` at once and nothing is recorded.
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

    /// A host tensor uploaded to the backend, or a resident one shared.
    /// The CPU path keeps the tensor exactly as given, as `Tape` does.
    fn place(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        if self.backend.id() == BackendId::Cpu && tensor.device().is_none() {
            Ok(tensor.clone())
        } else {
            self.backend.upload(tensor)
        }
    }

    /// [`ojas_core::BackendModule::kv_cache_write`]: write `src` `[B, Tn, Hkv, D]` into the
    /// uniquely owned `cache` at time positions `at..at + Tn`. On any error
    /// the cache is unchanged.
    pub fn kv_cache_write(
        &self,
        cache: &mut Tensor,
        src: &Tensor,
        at: usize,
    ) -> Result<(), OjasError> {
        self.backend.kv_cache_write(cache, src, at)
    }

    /// [`ojas_core::BackendModule::chunked_gdn_forward`] with an optional
    /// recurrent `initial_state` `[B, H, Dk, Dv]`, returning `(output,
    /// final_state)`.
    pub fn gdn_with_state(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        initial_state: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), OjasError> {
        let out = self.backend.chunked_gdn_forward(GdnInputs {
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            cu_seqlens: None,
        })?;
        Ok((out.output, out.final_state))
    }

    /// [`ojas_core::BackendFloat::concat`]: concatenate `inputs` along `axis`.
    pub fn concat(&mut self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        self.backend.concat(inputs, axis)
    }

    /// [`ojas_core::BackendFloat::slice`]: copy `start..start + len` along `axis`.
    pub fn slice(
        &mut self,
        input: &Tensor,
        axis: usize,
        start: usize,
        len: usize,
    ) -> Result<Tensor, OjasError> {
        self.backend.slice(input, axis, start, len)
    }
}

impl<B: Backend> Graph for Eval<B> {
    type V = Tensor;

    fn backend_id(&self) -> BackendId {
        self.backend.id()
    }

    fn check_spec(&self, spec: &ModelSpec) -> Result<(), OjasError> {
        spec.validate()
    }

    fn param(&mut self, value: &Tensor) -> Result<Tensor, OjasError> {
        self.place(value)
    }

    fn frozen(&mut self, value: &Tensor) -> Result<Tensor, OjasError> {
        self.place(value)
    }

    fn tensor<'a>(&'a self, v: &'a Tensor) -> Result<&'a Tensor, OjasError> {
        Ok(v)
    }

    fn embedding(&mut self, table: &Tensor, ids: &Tensor) -> Result<Tensor, OjasError> {
        let ids = self.place(ids)?;
        self.backend.embedding_forward(table, &ids)
    }

    fn linear(&mut self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.linear_forward(x, w)
    }

    fn linear_bias(&mut self, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.linear_bias_forward(x, w, b)
    }

    fn linear_q(&mut self, x: &Tensor, q: &PlacedAffine) -> Result<Tensor, OjasError> {
        const OP: &str = "Graph::linear_q";
        q.require_on(OP, self.backend.id())?;
        q.check_input(OP, x.shape())?;
        self.backend
            .linear_q_forward(x, q.packed(), q.scales(), q.biases(), q.spec())
    }

    fn rms_norm(&mut self, x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor, OjasError> {
        self.backend.rms_norm_forward(x, w, eps)
    }

    fn rope(&mut self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor, OjasError> {
        let cos = self.place(cos)?;
        let sin = self.place(sin)?;
        self.backend.rope_half_split_forward(x, &cos, &sin)
    }

    fn permute(&mut self, x: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
        self.backend.permute(x, dims)
    }

    fn sdpa(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        Ok(self.backend.causal_sdpa_forward(q, k, v, window)?.0)
    }

    fn cached_attn(
        &mut self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let k = self.place(k_cache)?;
        let v = self.place(v_cache)?;
        self.backend
            .cached_attention_forward(q, &k, &v, kv_len, window)
    }

    fn cached_attn_masked(
        &mut self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        kv_len: usize,
        window: Option<usize>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor, OjasError> {
        let k = self.place(k_cache)?;
        let v = self.place(v_cache)?;
        let mask = mask.map(|m| self.place(m)).transpose()?;
        self.backend
            .cached_attention_masked_forward(q, &k, &v, kv_len, window, mask.as_ref())
    }

    fn gate(
        &mut self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        attn: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.backend.per_head_sigmoid_gate_forward(x, w, b, attn)
    }

    fn vres(&mut self, v: &Tensor, v0: &Tensor, lambda: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.value_residual_blend_forward(v, v0, lambda)
    }

    fn silu(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.silu_forward(x)
    }

    fn sigmoid(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.sigmoid_forward(x)
    }

    fn tanh(&mut self, x: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.tanh_forward(x)
    }

    fn reduce_sum(&mut self, x: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.backend.reduce_sum(x, axis)
    }

    fn reduce_mean(&mut self, x: &Tensor, axis: usize) -> Result<Tensor, OjasError> {
        self.backend.reduce_mean(x, axis)
    }

    fn avg_pool2d(
        &mut self,
        x: &Tensor,
        kernel: [usize; 2],
        stride: [usize; 2],
    ) -> Result<Tensor, OjasError> {
        self.backend.avg_pool2d_forward(x, kernel, stride)
    }

    fn batch_norm2d_eval(
        &mut self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        running_mean: &Tensor,
        running_var: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        let (rm, rv) = (self.place(running_mean)?, self.place(running_var)?);
        self.backend
            .batch_norm_forward(x, w, b, &rm, &rv, false, 0.0, eps)
            .map(|out| out.output)
    }

    fn gdn_log_decay(
        &mut self,
        a: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
    ) -> Result<Tensor, OjasError> {
        self.backend.gdn_log_decay_forward(a, a_log, dt_bias)
    }

    fn conv1d_silu(&mut self, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.causal_conv1d_silu_forward(x, w)
    }

    fn conv1d_silu_packed(
        &mut self,
        x: &Tensor,
        w: &Tensor,
        cu_seqlens: &[u32],
    ) -> Result<Tensor, OjasError> {
        self.backend
            .causal_conv1d_silu_packed_forward(x, w, cu_seqlens)
    }

    fn gdn(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let out = self.backend.chunked_gdn_forward(GdnInputs {
            q,
            k,
            v,
            g,
            beta,
            initial_state: None,
            cu_seqlens: None,
        })?;
        Ok(out.output)
    }

    fn gdn_packed(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        cu_seqlens: &[u32],
    ) -> Result<Tensor, OjasError> {
        let out = self.backend.chunked_gdn_forward(GdnInputs {
            q,
            k,
            v,
            g,
            beta,
            initial_state: None,
            cu_seqlens: Some(cu_seqlens),
        })?;
        Ok(out.output)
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
        scale: Option<f32>,
        radius: Option<usize>,
        allow_neg_inf_bias: bool,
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
                scale,
                radius,
                cu_seqlens: None,
                allow_neg_inf_bias,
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
        cu_seqlens: &[u32],
    ) -> Result<Tensor, OjasError> {
        self.backend.attention_forward(
            q,
            k,
            v,
            AttentionOpts {
                causal,
                window,
                scale,
                cu_seqlens: Some(cu_seqlens),
                ..AttentionOpts::default()
            },
        )
    }

    fn attention_masked(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        bias: Option<&Tensor>,
        key_lens: Option<&Tensor>,
        mask: Option<&Tensor>,
        causal: bool,
        window: Option<usize>,
        scale: Option<f32>,
        radius: Option<usize>,
    ) -> Result<Tensor, OjasError> {
        let key_lens = key_lens.map(|t| self.place(t)).transpose()?;
        let mask = mask.map(|t| self.place(t)).transpose()?;
        self.backend.attention_forward(
            q,
            k,
            v,
            AttentionOpts {
                causal,
                window,
                bias,
                key_lens: key_lens.as_ref(),
                mask: mask.as_ref(),
                scale,
                radius,
                cu_seqlens: None,
                allow_neg_inf_bias: false,
            },
        )
    }

    fn concat_tensors(&mut self, inputs: &[&Tensor], axis: usize) -> Result<Tensor, OjasError> {
        let placed: Vec<Tensor> = inputs
            .iter()
            .map(|t| self.place(t))
            .collect::<Result<_, _>>()?;
        let refs: Vec<&Tensor> = placed.iter().collect();
        self.backend.concat(&refs, axis)
    }

    fn gated_rms_norm(
        &mut self,
        x: &Tensor,
        z: &Tensor,
        w: &Tensor,
        eps: f32,
    ) -> Result<Tensor, OjasError> {
        self.backend.gated_rms_norm_forward(x, z, w, eps)
    }

    fn rope_partial(
        &mut self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, OjasError> {
        let cos = self.place(cos)?;
        let sin = self.place(sin)?;
        self.backend.rope_partial_forward(x, &cos, &sin)
    }

    fn mul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.mul_forward(a, b)
    }

    fn add(&mut self, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
        self.backend.residual_add_forward(x, y)
    }

    fn linear_acc(&mut self, base: Tensor, x: &Tensor, w: &Tensor) -> Result<Tensor, OjasError> {
        let mut acc = base;
        self.backend.linear_accumulate(&mut acc, x, w)?;
        Ok(acc)
    }

    fn reshape(&mut self, x: &Tensor, shape: &[usize]) -> Result<Tensor, OjasError> {
        x.reshape(shape)
    }

    fn lin_ce(
        &mut self,
        x: &Tensor,
        w: &Tensor,
        targets: &Tensor,
        ignore: Option<u32>,
        chunk: CeChunk,
    ) -> Result<Tensor, OjasError> {
        let targets = self.place(targets)?;
        let out =
            self.backend
                .linear_cross_entropy_mean(x, w, &targets, ignore, chunk, CeGrads::NONE)?;
        if out.loss.num_elements()? != 1 {
            return Err(OjasError::Backend {
                id: self.backend.id(),
                detail: format!(
                    "linear_cross_entropy_mean: loss shape {:?} is not a scalar",
                    out.loss.shape()
                ),
            });
        }
        Ok(out.loss)
    }

    fn checkpoint<F>(&mut self, body: F) -> Result<Vec<Tensor>, OjasError>
    where
        F: FnOnce(&mut Self) -> Result<Vec<Tensor>, OjasError>,
    {
        body(self)
    }
}

#[cfg(test)]
mod mask_tests {
    use super::*;
    use ojas_core::{BackendFloat, BackendModule, Budget, DType};
    use ojas_cpu::CpuBackend;

    #[test]
    fn graph_attention_masked_and_cached_attn_masked_parity() {
        let b = Budget::new(1 << 22);
        let be = CpuBackend::new(b.clone());
        let q = Tensor::from_f32(
            &[0.2, -0.1, 0.3, 0.4, -0.5, 0.2, 0.1, -0.3],
            &[1, 1, 2, 4],
            &b,
        )
        .unwrap();
        let k = Tensor::from_f32(
            &[
                0.1, 0.2, -0.3, 0.4, 0.5, -0.1, 0.2, 0.3, -0.2, 0.4, 0.1, -0.5,
            ],
            &[1, 1, 3, 4],
            &b,
        )
        .unwrap();
        let v = Tensor::from_f32(
            &[
                0.3, -0.2, 0.1, 0.5, -0.4, 0.2, 0.3, -0.1, 0.2, 0.1, -0.3, 0.4,
            ],
            &[1, 1, 3, 4],
            &b,
        )
        .unwrap();
        let mask =
            Tensor::from_bool(&[true, false, true, false, true, true], &[1, 1, 2, 3], &b).unwrap();

        let mut eval = Eval::new(&be);
        let y_eval = eval
            .attention_masked(&q, &k, &v, None, None, Some(&mask), false, None, None, None)
            .unwrap();
        let mut tape = Tape::new(&be);
        let tq = tape.leaf(q.clone()).unwrap();
        let tk = tape.leaf(k.clone()).unwrap();
        let tv = tape.leaf(v.clone()).unwrap();
        let y_tape = Graph::attention_masked(
            &mut tape,
            &tq,
            &tk,
            &tv,
            None,
            None,
            Some(&mask),
            false,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            y_eval.f32_slice().unwrap(),
            tape.value(y_tape).unwrap().f32_slice().unwrap()
        );

        // cached_attn_masked on Eval matches CpuBackend::cached_attention_masked_forward.
        let qc = be.permute(&q, &[0, 2, 1, 3]).unwrap();
        let mut kc = Tensor::zeros(&[1, 4, 1, 4], DType::F32, &b).unwrap();
        let mut vc = Tensor::zeros(&[1, 4, 1, 4], DType::F32, &b).unwrap();
        be.kv_cache_write(&mut kc, &be.permute(&k, &[0, 2, 1, 3]).unwrap(), 0)
            .unwrap();
        be.kv_cache_write(&mut vc, &be.permute(&v, &[0, 2, 1, 3]).unwrap(), 0)
            .unwrap();
        let cy_eval = eval
            .cached_attn_masked(&qc, &kc, &vc, 3, None, Some(&mask))
            .unwrap();
        let cy_be = be
            .cached_attention_masked_forward(&qc, &kc, &vc, 3, None, Some(&mask))
            .unwrap();
        assert_eq!(cy_eval.f32_slice().unwrap(), cy_be.f32_slice().unwrap());

        // Tape refuses cached_attn_masked with Unsupported.
        let tqc = tape.leaf(qc).unwrap();
        let tkc = tape.leaf(kc).unwrap();
        let tvc = tape.leaf(vc).unwrap();
        let err = Graph::cached_attn_masked(&mut tape, &tqc, &tkc, &tvc, 3, None, Some(&mask))
            .unwrap_err();
        assert!(matches!(
            err,
            OjasError::Unsupported {
                op: "Graph::cached_attn_masked",
                ..
            }
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::{Budget, Numerics};
    use ojas_cpu::CpuBackend;

    #[test]
    fn graph_attention_eval_and_tape_with_neg_inf_bias() {
        let budget = Budget::new(64 * 1024 * 1024);
        let be = CpuBackend::with_threads(budget.clone(), 2)
            .unwrap()
            .with_numerics(Numerics::Exact);
        let (b, h, t, d) = (1, 2, 4, 4);
        let vals = |offset: f32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i as f32 + offset) * 0.37).sin()) * 0.5)
                .collect()
        };
        let q = Tensor::from_f32(&vals(1.0, b * h * t * d), &[b, h, t, d], &budget).unwrap();
        let k = Tensor::from_f32(&vals(2.0, b * h * t * d), &[b, h, t, d], &budget).unwrap();
        let v = Tensor::from_f32(&vals(3.0, b * h * t * d), &[b, h, t, d], &budget).unwrap();
        // Branched 4D mask: row 0 sees {0}, row 1 sees {0,1}, row 2 sees {0,2}, row 3 all-masked.
        let mut mask = vec![f32::NEG_INFINITY; t * t];
        mask[0] = 0.0;
        mask[t] = 0.0;
        mask[t + 1] = 0.1;
        mask[2 * t] = 0.0;
        mask[2 * t + 2] = -0.1;
        let bias = Tensor::from_f32(&mask, &[1, 1, t, t], &budget).unwrap();

        // Eval path: default rejects -inf, opt-in succeeds.
        let mut eval = Eval::new(be.clone());
        let eq = eval.param(&q).unwrap();
        let ek = eval.param(&k).unwrap();
        let ev = eval.param(&v).unwrap();
        let eb = eval.param(&bias).unwrap();
        assert!(matches!(
            eval.attention(
                &eq,
                &ek,
                &ev,
                Some(&eb),
                None,
                false,
                None,
                None,
                None,
                false
            ),
            Err(OjasError::NonFinite { .. })
        ));
        let eval_out = eval
            .attention(
                &eq,
                &ek,
                &ev,
                Some(&eb),
                None,
                false,
                None,
                None,
                None,
                true,
            )
            .unwrap();

        // Tape path: forward matches Eval bit-for-bit, backward produces finite grads and 0 dbias at -inf.
        let mut tape = Tape::new(be);
        let tq = tape.param(&q).unwrap();
        let tk = tape.param(&k).unwrap();
        let tv = tape.param(&v).unwrap();
        let tb = tape.param(&bias).unwrap();
        let tape_out = Graph::attention(
            &mut tape,
            &tq,
            &tk,
            &tv,
            Some(&tb),
            None,
            false,
            None,
            None,
            None,
            true,
        )
        .unwrap();
        assert_eq!(
            eval_out
                .f32_slice()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            tape.tensor(&tape_out)
                .unwrap()
                .f32_slice()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        let s3 = Graph::reduce_sum(&mut tape, &tape_out, 3).unwrap();
        let s2 = Graph::reduce_sum(&mut tape, &s3, 2).unwrap();
        let s1 = Graph::reduce_sum(&mut tape, &s2, 1).unwrap();
        let loss = Graph::reduce_sum(&mut tape, &s1, 0).unwrap();
        tape.backward(loss).unwrap();
        let take = |tape: &mut Tape<CpuBackend>, var: Var| -> Tensor {
            tape.take_grad(var)
                .unwrap()
                .present()
                .expect("expected gradient")
        };
        let gq = take(&mut tape, tq);
        let gk = take(&mut tape, tk);
        let gv = take(&mut tape, tv);
        let gb = take(&mut tape, tb);
        assert!(gq.f32_slice().unwrap().iter().all(|x| x.is_finite()));
        assert!(gk.f32_slice().unwrap().iter().all(|x| x.is_finite()));
        assert!(gv.f32_slice().unwrap().iter().all(|x| x.is_finite()));
        for (&m, &g) in mask.iter().zip(gb.f32_slice().unwrap().iter()) {
            assert!(g.is_finite());
            if m == f32::NEG_INFINITY {
                assert_eq!(g, 0.0);
            }
        }
    }
}
