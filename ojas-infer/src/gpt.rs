use std::path::Path;

use crate::cache::{
    append, run_pieces, run_pieces_all_logits, run_pieces_batch, Kv, KvCacheDType, Ring,
};
use crate::decode::{self, check_batch_tokens, check_token, Forward, ForwardBatch};
use crate::sample::GenerateConfig;
use crate::scheduler::token_logprob;
use ojas_core::{BackendCore, Budget, DType, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_model::{
    load_model_from_path, param_table, BlockParams, Eval, ModelParams, ModelSpec, Rope,
};

/// The decoder's shape: `ojas_model`'s [`ModelSpec`], the one definition
/// the trainer, the checkpoint and both decoders share.
pub type GptConfig = ModelSpec;

/// Every weight of the model, in `ojas_model`'s nanolab names.
pub type GptWeights = ModelParams<Tensor>;

/// One block's weights, in `ojas_model`'s nanolab names.
pub type BlockWeights = BlockParams<Tensor>;

/// Nanolab's default attention block, for inference on the host.
///
/// Per block, as `nanolab/mixers.py` `Attention.forward` and
/// `nanolab/model.py` `Block` / `SwiGLU` compute it, and as
/// [`ojas_model::block_with`] writes it once for every executor:
///
/// 1. `h = RMSNorm(x)` (eps [`ModelSpec::eps`]).
/// 2. `q, k, v = h Wq^T, h Wk^T, h Wv^T`, no bias, split into heads.
/// 3. RMS QK-norm over `head_dim` (one weight shared by every head), then
///    half-split RoPE at the token's absolute position. QK-norm comes first.
/// 4. Value residual: layer 0 keeps its `v` and publishes it as `v0`; every
///    later layer uses `(1 - s) v + s v0`, `s = sigmoid(lambda)`. The cache
///    holds the blended values.
/// 5. Causal attention, scale `1 / sqrt(head_dim)`. Query head `i` reads KV
///    head `i / (n_head / n_kv_head)` (GQA).
/// 6. Per-head gate `sigmoid(h W_g^T + b_g)` multiplied onto each head's
///    output. The gate reads the normed `h`, not the residual `x`.
/// 7. `x += y Wo^T`, then `x += down(silu(h2 W_gate^T) * (h2 W_up^T))` with
///    `h2 = RMSNorm(x)`.
///
/// The head is the tied embedding after a final RMSNorm.
///
/// [`CpuGpt::forward_tokens`] runs the same step as
/// [`crate::DeviceDecoder`] on a [`CpuBackend`], against a caller-owned
/// host [`KvCache`]: every op is the backend's, so [`Numerics::Exact`]
/// gives the backend's index-order bits and [`Numerics::Fast`] its threaded
/// kernels. The whole-sequence forward is `ojas_model::Eval` through
/// [`ojas_model::forward_logits`].
pub struct CpuGpt {
    spec: ModelSpec,
    cpu: CpuBackend,
    /// Clones of the caller's tensors: the bytes stay charged on the budget
    /// that allocated them, including the tied head.
    params: ModelParams<Tensor>,
    /// RoPE rows for positions `0..max_seq`, charged to `cpu`'s budget.
    rope: Rope,
}

/// Check `params` against `spec`'s [`param_table`]: `n_layer` blocks, and
/// one `F32` tensor of exactly the table's shape per name. Errors name the
/// parameter.
pub(crate) fn check_params(
    op: &'static str,
    spec: &ModelSpec,
    params: &ModelParams<Tensor>,
) -> Result<(), OjasError> {
    spec.validate()?;
    if params.blocks.len() != spec.n_layer {
        return Err(OjasError::Shape {
            op,
            detail: format!(
                "block count {} != n_layer {}",
                params.blocks.len(),
                spec.n_layer
            ),
        });
    }
    if params.lm_head.is_some() != !spec.tie_embeddings {
        return Err(OjasError::Shape {
            op,
            detail: if spec.tie_embeddings {
                "tied model does not take an lm_head weight".into()
            } else {
                "untied model requires an lm_head weight".into()
            },
        });
    }
    for (i, b) in params.blocks.iter().enumerate() {
        let checks = [
            ("q_bias", b.q_bias.is_some(), spec.qkv_bias),
            ("k_bias", b.k_bias.is_some(), spec.qkv_bias),
            ("v_bias", b.v_bias.is_some(), spec.qkv_bias),
            ("q_norm", b.q_norm.is_some(), spec.qk_norm),
            ("k_norm", b.k_norm.is_some(), spec.qk_norm),
            ("gate_w", b.gate_w.is_some(), spec.gated_attention),
            ("gate_b", b.gate_b.is_some(), spec.gated_attention),
            ("vr_lambda", b.vr_lambda.is_some(), spec.value_residual),
        ];
        for (field, present, expected) in checks {
            if present != expected {
                return Err(OjasError::Shape {
                    op,
                    detail: format!(
                        "block {i}: {field} presence ({present}) disagrees with spec ({expected})"
                    ),
                });
            }
        }
    }
    let table = param_table(spec)?;
    let flat = params.clone().into_flat();
    if flat.len() != table.len() {
        return Err(OjasError::Shape {
            op,
            detail: format!("parameter count {} != {}", flat.len(), table.len()),
        });
    }
    for (info, tensor) in table.iter().zip(&flat) {
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op,
                expected: DType::F32,
                got: tensor.dtype(),
            });
        }
        if tensor.shape() != info.shape.as_slice() {
            return Err(OjasError::Shape {
                op,
                detail: format!(
                    "{}: shape {:?} != {:?}",
                    info.name,
                    tensor.shape(),
                    info.shape
                ),
            });
        }
    }
    Ok(())
}

/// Per-layer keys and values. `len` is how many positions are stored, and
/// the next token goes at absolute position `len`.
///
/// Each layer has a key and a value tensor `[1, slots, n_kv_head,
/// head_dim]`, time-major, the layout `ojas_core::BackendModule::kv_cache_write` and
/// `ojas_core::BackendModule::cached_attention_forward` take. `slots` is `max_len`, or, for
/// a model with a sliding window `W` below `max_len` ([`Self::for_model`]),
/// `2W - 1`: a ring that keeps the positions the next call attends to.
/// Together the tensors are `2 * n_layer * slots * n_kv_head * head_dim`
/// f32s, charged to the [`Budget`] for this value's lifetime; a refusal
/// reports that whole request against the budget's cap and live bytes.
/// Appending when `len == max_len` returns [`OjasError::CapacityExceeded`]
/// and does not clamp or overwrite the last position.
pub struct KvCache {
    n_kv_head: usize,
    head_dim: usize,
    kv_dtype: KvCacheDType,
    kv: Kv,
    finished: Vec<bool>,
}

impl KvCache {
    /// `n_layer` layers of `n_kv_head` heads of `head_dim`, up to `max_len`
    /// positions, with no window, for batch size 1.
    pub fn new(
        n_layer: usize,
        n_kv_head: usize,
        head_dim: usize,
        max_len: usize,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        Self::new_batched_with_dtype(
            1,
            n_layer,
            n_kv_head,
            head_dim,
            max_len,
            KvCacheDType::F32,
            budget,
        )
    }

    /// Like [`Self::new`], storing KV tensors in `kv_dtype` (`F32`, `Bf16`, or `Fp8E4m3`).
    pub fn new_with_dtype(
        n_layer: usize,
        n_kv_head: usize,
        head_dim: usize,
        max_len: usize,
        kv_dtype: KvCacheDType,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        Self::new_batched_with_dtype(1, n_layer, n_kv_head, head_dim, max_len, kv_dtype, budget)
    }

    /// `n_layer` layers of `[batch_size, max_len, n_kv_head, head_dim]`
    /// caches with no window (`batch_size >= 1`).
    pub fn new_batched(
        batch_size: usize,
        n_layer: usize,
        n_kv_head: usize,
        head_dim: usize,
        max_len: usize,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        Self::new_batched_with_dtype(
            batch_size,
            n_layer,
            n_kv_head,
            head_dim,
            max_len,
            KvCacheDType::F32,
            budget,
        )
    }

    /// [`Self::new_batched`] storing KV tensors in `kv_dtype` (`F32`, `Bf16`, or `Fp8E4m3`).
    pub fn new_batched_with_dtype(
        batch_size: usize,
        n_layer: usize,
        n_kv_head: usize,
        head_dim: usize,
        max_len: usize,
        kv_dtype: KvCacheDType,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        Self::with_ring(
            batch_size,
            n_layer,
            n_kv_head,
            head_dim,
            Ring::new(None, max_len),
            kv_dtype,
            budget,
        )
    }

    /// A cache shaped for `model`, holding up to `max_len` positions: a
    /// ring of `2W - 1` slots when the model's sliding window `W` is below
    /// `max_len`, for batch size 1.
    pub fn for_model(model: &CpuGpt, max_len: usize, budget: &Budget) -> Result<Self, OjasError> {
        Self::for_model_batched_with_dtype(model, 1, max_len, KvCacheDType::F32, budget)
    }

    /// Like [`Self::for_model`], storing KV tensors in `kv_dtype`.
    pub fn for_model_with_dtype(
        model: &CpuGpt,
        max_len: usize,
        kv_dtype: KvCacheDType,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        Self::for_model_batched_with_dtype(model, 1, max_len, kv_dtype, budget)
    }

    /// A batched cache shaped for `model`, holding `batch_size` sequences of
    /// up to `max_len` positions (`batch_size >= 1`).
    pub fn for_model_batched(
        model: &CpuGpt,
        batch_size: usize,
        max_len: usize,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        Self::for_model_batched_with_dtype(model, batch_size, max_len, KvCacheDType::F32, budget)
    }

    /// Like [`Self::for_model_batched`], storing KV tensors in `kv_dtype`.
    pub fn for_model_batched_with_dtype(
        model: &CpuGpt,
        batch_size: usize,
        max_len: usize,
        kv_dtype: KvCacheDType,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let s = model.spec();
        let ring = Ring::new(s.attention_window(), max_len);
        Self::with_ring(
            batch_size,
            s.n_layer,
            s.n_kv_head,
            s.head_dim,
            ring,
            kv_dtype,
            budget,
        )
    }

    /// Storage precision of this KV cache.
    pub fn kv_dtype(&self) -> KvCacheDType {
        self.kv_dtype
    }

    /// Total logical element bytes of the stored KV tensors.
    pub fn kv_bytes(&self) -> usize {
        2 * self.kv.batch_size
            * self.kv.keys.len()
            * self.kv.ring.slots()
            * self.n_kv_head
            * self.head_dim
            * self.kv_dtype.bytes_per_element()
    }

    fn with_ring(
        batch_size: usize,
        n_layer: usize,
        n_kv_head: usize,
        head_dim: usize,
        ring: Ring,
        kv_dtype: KvCacheDType,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        if batch_size == 0 {
            return Err(OjasError::Shape {
                op: "KvCache::new",
                detail: "batch_size must be at least 1".into(),
            });
        }
        let overflow = || OjasError::OutOfRange {
            op: "KvCache::new",
            detail: "cache length overflows".into(),
        };
        let dtype = kv_dtype.dtype();
        let bytes = [
            batch_size,
            ring.slots(),
            n_kv_head,
            head_dim,
            n_layer,
            2,
            dtype.size(),
        ]
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(overflow)?;
        // The whole request is refused as one, before any layer exists.
        drop(budget.try_reserve(bytes)?);
        let kv = Kv::new([batch_size, n_layer, n_kv_head, head_dim], ring, |shape| {
            Tensor::zeros(shape, dtype, budget)
        })?;
        Ok(Self {
            n_kv_head,
            head_dim,
            kv_dtype,
            kv,
            finished: vec![false; batch_size],
        })
    }

    /// Number of sequences stored in this cache (`>= 1`).
    pub fn batch_size(&self) -> usize {
        self.kv.batch_size
    }

    /// Per-sequence finish mask (length [`Self::batch_size`]).
    pub fn finished(&self) -> &[bool] {
        &self.finished
    }

    /// Set the finish state for sequence `index`.
    pub fn set_finished(&mut self, index: usize, finished: bool) -> Result<(), OjasError> {
        let Some(slot) = self.finished.get_mut(index) else {
            return Err(OjasError::OutOfRange {
                op: "KvCache::set_finished",
                detail: format!(
                    "sequence index {index} >= batch_size {}",
                    self.kv.batch_size
                ),
            });
        };
        *slot = finished;
        Ok(())
    }

    /// Executes or returns len.
    pub fn len(&self) -> usize {
        self.kv.ring.len()
    }

    /// Most positions this cache takes.
    pub fn max_len(&self) -> usize {
        self.kv.ring.capacity()
    }

    /// Slots per layer: [`Self::max_len`], or `2W - 1` for a ring.
    pub fn slots(&self) -> usize {
        self.kv.ring.slots()
    }

    /// Executes or returns is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Positions still free.
    pub fn remaining(&self) -> usize {
        self.kv.ring.remaining()
    }

    /// Forget every position. The storage stays allocated and charged; the
    /// next token goes at position 0.
    pub fn reset(&mut self) {
        self.kv.ring.reset();
        self.finished.fill(false);
    }

    /// Keep positions `0..len` and forget the rest, so the next token goes
    /// at `len` (roll back to a prefix to regenerate from it). A `len`
    /// above [`Self::len`] is [`OjasError::OutOfRange`] and changes nothing:
    /// the slots past the current length hold nothing valid. On a ring, so
    /// is a prefix whose window the ring has since overwritten.
    pub fn truncate(&mut self, len: usize) -> Result<(), OjasError> {
        self.kv.ring.truncate(len, "KvCache::truncate")?;
        self.finished.fill(false);
        Ok(())
    }

    /// The error for a request of `extra` more positions than fit.
    pub(crate) fn refusal(&self, extra: usize) -> OjasError {
        let width = self
            .kv
            .batch_size
            .saturating_mul(self.n_kv_head)
            .saturating_mul(self.head_dim);
        self.kv.ring.refusal(width, extra)
    }
}

impl CpuGpt {
    /// Check `weights` against `cfg` ([`ModelSpec::validate`], then every
    /// parameter's dtype and shape from [`param_table`]) and keep clones.
    /// Every weight must be a host tensor. Ops run on a [`CpuBackend`] with
    /// one thread per available core ([`Self::with_backend`] picks
    /// another), under [`Numerics::Fast`]; its budget holds the RoPE table
    /// and the activations of a `max_seq`-token prefill.
    pub fn new(cfg: &GptConfig, weights: &GptWeights) -> Result<Self, OjasError> {
        const OP: &str = "CpuGpt::new";
        cfg.validate()?;
        // Per position, a few dozen rows of the widest activation; the
        // head's `[1, vocab]` row once.
        let widest = cfg.n_embd.max(cfg.hidden).max(cfg.q_width());
        let scratch = widest
            .checked_mul(cfg.max_seq)
            .and_then(|n| n.checked_mul(32 * DType::F32.size()))
            .and_then(|n| n.checked_add(cfg.vocab.checked_mul(4 * DType::F32.size())?))
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| OjasError::OutOfRange {
                op: OP,
                detail: "activation scratch overflows".into(),
            })?
            .max(1 << 20);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(64));
        let cpu = CpuBackend::with_threads(Budget::new(scratch), threads)?;
        Self::with_backend(cfg, weights, cpu)
    }

    /// [`Self::new`] on `cpu`: its threads, numerics and budget (which
    /// holds the RoPE table and the activations) are this model's.
    pub fn with_backend(
        cfg: &GptConfig,
        weights: &GptWeights,
        cpu: CpuBackend,
    ) -> Result<Self, OjasError> {
        const OP: &str = "CpuGpt::new";
        check_params(OP, cfg, weights)?;
        for tensor in weights.clone().into_flat() {
            tensor.f32_slice()?;
        }
        let rope = Rope::new(cfg, cfg.max_seq, cpu.budget())?;
        Ok(Self {
            spec: *cfg,
            cpu,
            params: weights.clone(),
            rope,
        })
    }

    /// Load a single-file or sharded safetensors checkpoint at `path` via
    /// [`load_model_from_path`] and construct a [`CpuGpt`]. When `spec` is
    /// `None`, the spec is read from `__metadata__["ojas.spec"]` or an
    /// adjacent `config.json`.
    pub fn from_checkpoint(
        path: &Path,
        spec: Option<&ModelSpec>,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let (spec, weights) = load_model_from_path(path, spec, budget)?;
        Self::new(&spec, &weights)
    }

    /// [`Self::from_checkpoint`] on a caller-supplied [`CpuBackend`].
    pub fn from_checkpoint_with_backend(
        path: &Path,
        spec: Option<&ModelSpec>,
        budget: &Budget,
        cpu: CpuBackend,
    ) -> Result<Self, OjasError> {
        let (spec, weights) = load_model_from_path(path, spec, budget)?;
        Self::with_backend(&spec, &weights, cpu)
    }

    /// Same model, with every [`CpuBackend`] op it runs under `numerics`.
    /// The default is [`CpuBackend`]'s, [`Numerics::Fast`].
    pub fn with_numerics(mut self, numerics: Numerics) -> Self {
        self.cpu = self.cpu.with_numerics(numerics);
        self
    }

    /// Arithmetic contract of the [`CpuBackend`] ops this model runs.
    pub fn numerics(&self) -> Numerics {
        self.cpu.numerics()
    }

    /// The backend every op runs on.
    pub fn backend(&self) -> &CpuBackend {
        &self.cpu
    }

    /// The model's shape.
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// Per-position key (and value) width, `n_kv_head * head_dim`.
    pub fn kv_width(&self) -> usize {
        self.spec.kv_width()
    }

    /// Executes or returns n embd.
    pub fn n_embd(&self) -> usize {
        self.spec.n_embd
    }

    /// Executes or returns n layer.
    pub fn n_layer(&self) -> usize {
        self.spec.n_layer
    }

    /// Executes or returns vocab.
    pub fn vocab(&self) -> usize {
        self.spec.vocab
    }

    /// Executes or returns max seq.
    pub fn max_seq(&self) -> usize {
        self.spec.max_seq
    }

    fn check_cache(&self, cache: &KvCache) -> Result<(), OjasError> {
        let s = &self.spec;
        if cache.n_kv_head != s.n_kv_head
            || cache.head_dim != s.head_dim
            || cache.kv.keys.len() != s.n_layer
            || cache.max_len() > s.max_seq
            || cache.kv.ring.window() != Ring::new(s.attention_window(), cache.max_len()).window()
        {
            return Err(OjasError::Shape {
                op: "CpuGpt::forward_token",
                detail: format!(
                    "cache ({} x {} heads, layers {}, max_len {}, window {:?}) does not match \
                     this model ({} x {} heads, layers {}, max_seq {}, window {:?})",
                    cache.n_kv_head,
                    cache.head_dim,
                    cache.kv.keys.len(),
                    cache.max_len(),
                    cache.kv.ring.window(),
                    s.n_kv_head,
                    s.head_dim,
                    s.n_layer,
                    s.max_seq,
                    s.attention_window(),
                ),
            });
        }
        Ok(())
    }

    /// Forward one token at absolute position `cache.len()`, appending its
    /// keys and values. The backend's ops refuse non-finite results, so the
    /// returned logits are finite. A cache longer than the model's
    /// `max_seq` is refused before any position is written; a failure
    /// part-way, the final norm and the head included, leaves
    /// `cache.len()` unchanged.
    pub fn forward_token(&self, token: u32, cache: &mut KvCache) -> Result<Vec<f32>, OjasError> {
        self.forward_tokens(&[token], cache)
    }

    /// Forward `tokens` at positions `cache.len()..` (a prompt prefill when
    /// there are several) in one pass, appending their keys and values, and
    /// return the last position's logits. Only the last position runs the
    /// final norm and the vocabulary head. All or nothing, as
    /// [`crate::DeviceDecoder::forward`]: a request past the cache's room is
    /// [`OjasError::CapacityExceeded`] before anything runs, and a failure
    /// at any token leaves `cache.len()` where it was. Slots at or past
    /// `len` are never read, so what a failed call wrote there is never
    /// seen. On a ring (a sliding window `W` below `max_len`), a call of
    /// more than `W` tokens runs as `W`-token pieces, and a failure leaves
    /// `len` after the last piece that completed.
    pub fn forward_tokens(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>, OjasError> {
        const OP: &str = "CpuGpt::forward_tokens";
        self.check_cache(cache)?;
        if cache.batch_size() != 1 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "single-sequence forward requires batch_size 1, got {}",
                    cache.batch_size()
                ),
            });
        }
        if tokens.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "no tokens".into(),
            });
        }
        for &id in tokens {
            check_token(OP, id, self.spec.vocab)?;
        }
        if tokens.len() > cache.remaining() {
            return Err(cache.refusal(tokens.len()));
        }
        let mut eval = Eval::new(self.cpu.clone());
        let (logits, last) = run_pieces(
            &mut eval,
            &self.spec,
            &self.params,
            &mut cache.kv,
            &self.rope,
            tokens,
            |eval, piece| Tensor::from_u32(piece, &[1, piece.len()], eval.backend().budget()),
        )?;
        let logits = logits.to_f32_vec()?;
        if logits.len() != self.spec.vocab {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("{} logits for vocab {}", logits.len(), self.spec.vocab),
            });
        }
        append(&mut cache.kv, last);
        Ok(logits)
    }

    /// Forward `tokens` at positions `cache.len()..` in one pass, appending
    /// their keys and values, and return one `[vocab]` logit vector for
    /// **every** input token position. All or nothing on a full cache: a
    /// request past `cache.remaining()` returns [`OjasError::CapacityExceeded`]
    /// before anything runs, and a failure leaves `cache.len()` unchanged.
    pub fn forward_all_logits(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
    ) -> Result<Vec<Vec<f32>>, OjasError> {
        const OP: &str = "CpuGpt::forward_all_logits";
        self.check_cache(cache)?;
        if cache.batch_size() != 1 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "single-sequence forward requires batch_size 1, got {}",
                    cache.batch_size()
                ),
            });
        }
        if tokens.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "no tokens".into(),
            });
        }
        for &id in tokens {
            check_token(OP, id, self.spec.vocab)?;
        }
        if tokens.len() > cache.remaining() {
            return Err(cache.refusal(tokens.len()));
        }
        let mut eval = Eval::new(self.cpu.clone());
        let (piece_logits, last) = run_pieces_all_logits(
            &mut eval,
            &self.spec,
            &self.params,
            &mut cache.kv,
            &self.rope,
            tokens,
            |eval, piece| Tensor::from_u32(piece, &[1, piece.len()], eval.backend().budget()),
        )?;
        let vocab = self.spec.vocab;
        let mut out = Vec::with_capacity(tokens.len());
        for piece_tensor in piece_logits {
            let flat = piece_tensor.to_f32_vec()?;
            if !flat.len().is_multiple_of(vocab) {
                return Err(OjasError::Shape {
                    op: OP,
                    detail: format!("{} logits is not a multiple of vocab {vocab}", flat.len()),
                });
            }
            if flat.iter().any(|v| !v.is_finite()) {
                return Err(OjasError::NonFinite { op: OP });
            }
            for row in flat.chunks_exact(vocab) {
                out.push(row.to_vec());
            }
        }
        if out.len() != tokens.len() {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("{} logit rows for {} tokens", out.len(), tokens.len()),
            });
        }
        append(&mut cache.kv, last);
        Ok(out)
    }

    /// Score all tokens of `candidate` in one forward pass starting from the
    /// current prefix in `cache` and its final-position logits
    /// `prefix_last_logits`.
    ///
    /// Returns per-token log-probabilities `[log P(c_0 | prefix),
    /// log P(c_1 | prefix, c_0), ...]` and advances `cache` by
    /// `candidate.len()`. Callers scoring multiple candidates against one
    /// prefilled prompt can call `cache.truncate(prompt.len())` between
    /// candidates without re-prefilling the prompt.
    pub fn score_candidate(
        &self,
        prefix_last_logits: &[f32],
        candidate: &[u32],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>, OjasError> {
        const OP: &str = "CpuGpt::score_candidate";
        if candidate.is_empty() {
            return Err(OjasError::Shape {
                op: OP,
                detail: "candidate must be non-empty".into(),
            });
        }
        if prefix_last_logits.len() != self.spec.vocab {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "prefix_last_logits len {} != vocab {}",
                    prefix_last_logits.len(),
                    self.spec.vocab
                ),
            });
        }
        let all_logits = self.forward_all_logits(candidate, cache)?;
        let mut logprobs = Vec::with_capacity(candidate.len());
        for (k, &tok) in candidate.iter().enumerate() {
            let row = if k == 0 {
                prefix_last_logits
            } else {
                all_logits[k - 1].as_slice()
            };
            logprobs.push(token_logprob(row, tok)?);
        }
        Ok(logprobs)
    }

    /// Batched [`Self::forward_tokens`]: forwards `batch_size` equal-length
    /// token slices at positions `cache.len()..` and returns each sequence's
    /// last-position `[vocab]` logits.
    pub fn forward_batch(
        &self,
        tokens: &[&[u32]],
        cache: &mut KvCache,
    ) -> Result<Vec<Vec<f32>>, OjasError> {
        const OP: &str = "CpuGpt::forward_batch";
        self.check_cache(cache)?;
        let batch = cache.batch_size();
        let seq_len = check_batch_tokens(OP, tokens, batch, self.spec.vocab)?;
        if seq_len > cache.remaining() {
            return Err(cache.refusal(seq_len));
        }
        let mut eval = Eval::new(self.cpu.clone());
        let (logits, last) = run_pieces_batch(
            &mut eval,
            &self.spec,
            &self.params,
            &mut cache.kv,
            &self.rope,
            tokens,
            |eval, flat, b, tn| Tensor::from_u32(flat, &[b, tn], eval.backend().budget()),
        )?;
        let flat = logits.to_f32_vec()?;
        let expected = batch * self.spec.vocab;
        if flat.len() != expected {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!("{} logits for [{batch}, {}]", flat.len(), self.spec.vocab),
            });
        }
        append(&mut cache.kv, last);
        Ok(flat
            .chunks_exact(self.spec.vocab)
            .map(|row| row.to_vec())
            .collect())
    }

    /// Greedy continuation through [`argmax_token`]: a non-finite logit is
    /// [`OjasError::NonFinite`], never token 0. Same cache contract as
    /// [`Self::generate`].
    pub fn greedy_decode(
        &self,
        prompt: &[u32],
        cache: &mut KvCache,
        new_tokens: usize,
    ) -> Result<Vec<u32>, OjasError> {
        self.check_cache(cache)?;
        if cache.batch_size() != 1 {
            return Err(OjasError::Shape {
                op: DECODE_OP,
                detail: format!(
                    "single-sequence decode requires batch_size 1, got {}",
                    cache.batch_size()
                ),
            });
        }
        let mut step = HostStep { model: self, cache };
        decode::decode(
            &mut step,
            DECODE_OP,
            prompt,
            new_tokens,
            &[],
            decode::Pick::Greedy,
        )
    }

    /// Batched greedy continuation for `cache.batch_size()` equal-length prompts.
    pub fn greedy_decode_batch(
        &self,
        prompts: &[&[u32]],
        cache: &mut KvCache,
        new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, OjasError> {
        self.check_cache(cache)?;
        let mut step = HostStep { model: self, cache };
        decode::greedy_decode_batch(&mut step, DECODE_OP, prompts, new_tokens)
    }

    /// Sampled continuation of `prompt` ([`crate::sample_token`] with a
    /// [`crate::SplitMix64`] seeded from `cfg.seed`).
    ///
    /// The prompt is forwarded from position `cache.len()`. Each emitted
    /// token except the last is forwarded, so the cache must have room for
    /// `prompt.len() + max_new_tokens - 1` more positions (`prompt.len()`
    /// when `max_new_tokens` is 0). That is checked before any forward: a
    /// request that does not fit is [`OjasError::CapacityExceeded`] and the
    /// cache is untouched. To continue later, pass the last returned token
    /// as the first token of the next prompt.
    pub fn generate(
        &self,
        prompt: &[u32],
        cache: &mut KvCache,
        cfg: &GenerateConfig,
    ) -> Result<Vec<u32>, OjasError> {
        self.check_cache(cache)?;
        if cache.batch_size() != 1 {
            return Err(OjasError::Shape {
                op: DECODE_OP,
                detail: format!(
                    "single-sequence generate requires batch_size 1, got {}",
                    cache.batch_size()
                ),
            });
        }
        let mut step = HostStep { model: self, cache };
        decode::generate(&mut step, DECODE_OP, prompt, cfg)
    }

    /// Batched sampled continuation for `cache.batch_size()` equal-length prompts,
    /// updating `cache.finished()` as sequences emit stop tokens.
    pub fn generate_batch(
        &self,
        prompts: &[&[u32]],
        cache: &mut KvCache,
        cfg: &GenerateConfig,
    ) -> Result<Vec<Vec<u32>>, OjasError> {
        self.check_cache(cache)?;
        let mut step = HostStep { model: self, cache };
        decode::generate_batch(&mut step, DECODE_OP, prompts, cfg)
    }
}

const DECODE_OP: &str = "CpuGpt::decode";

/// [`CpuGpt`] and its host cache, one [`CpuGpt::forward_tokens`] per call.
struct HostStep<'a> {
    model: &'a CpuGpt,
    cache: &'a mut KvCache,
}

impl Forward for HostStep<'_> {
    fn room(&self) -> usize {
        self.cache.remaining()
    }

    fn refusal(&self, needed: usize) -> OjasError {
        self.cache.refusal(needed)
    }

    fn vocab(&self) -> usize {
        self.model.spec.vocab
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        self.model.forward_tokens(tokens, self.cache)
    }
}

impl ForwardBatch for HostStep<'_> {
    fn batch_size(&self) -> usize {
        self.cache.batch_size()
    }

    fn room(&self) -> usize {
        self.cache.remaining()
    }

    fn refusal(&self, needed: usize) -> OjasError {
        self.cache.refusal(needed)
    }

    fn vocab(&self) -> usize {
        self.model.spec.vocab
    }

    fn finished(&self) -> &[bool] {
        self.cache.finished()
    }

    fn reset_finished(&mut self) {
        self.cache.finished.fill(false);
    }

    fn mark_finished(&mut self, index: usize) {
        if let Some(slot) = self.cache.finished.get_mut(index) {
            *slot = true;
        }
    }

    fn forward_batch(&mut self, tokens: &[&[u32]]) -> Result<Vec<Vec<f32>>, OjasError> {
        self.model.forward_batch(tokens, self.cache)
    }
}

/// Index of the largest finite logit.
///
/// Any NaN or infinity, or an empty row, is an error. An all-NaN row does not
/// return token 0.
pub fn argmax_token(logits: &[f32]) -> Result<u32, OjasError> {
    if logits.is_empty() {
        return Err(OjasError::Shape {
            op: "argmax_token",
            detail: "empty logits".into(),
        });
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(OjasError::NonFinite { op: "argmax_token" });
    }
    let mut best_i = 0usize;
    let mut best_v = logits[0];
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > best_v {
            best_i = i;
            best_v = v;
        }
    }
    u32::try_from(best_i).map_err(|_| OjasError::OutOfRange {
        op: "argmax_token",
        detail: "logit index exceeds u32".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::{BackendModule, Budget};

    fn tensor(data: &[f32], shape: &[usize], budget: &Budget) -> Tensor {
        Tensor::from_f32(data, shape, budget).unwrap()
    }

    fn tiny_cfg() -> GptConfig {
        GptConfig {
            vocab: 2,
            n_embd: 2,
            n_head: 1,
            n_kv_head: 1,
            head_dim: 2,
            n_layer: 1,
            hidden: 1,
            max_seq: 4,
            rope_base: 10000.0,
            rms_eps: 1e-6,
            tie_embeddings: true,
            window: None,
            ..GptConfig::tiny()
        }
    }

    /// d = 2, one head of width 2. `o_proj` and the MLP are zero, so the
    /// logits are `emb . RMSNorm(emb[token])` and the larger embedding row
    /// wins.
    fn tiny_weights(budget: &Budget, emb: &[f32]) -> GptWeights {
        let eye = [1.0, 0.0, 0.0, 1.0];
        GptWeights {
            tok_emb: tensor(emb, &[2, 2], budget),
            norm_f: tensor(&[1.0, 1.0], &[2], budget),
            lm_head: None,
            blocks: vec![BlockWeights {
                norm1: tensor(&[1.0, 1.0], &[2], budget),
                q_proj: tensor(&eye, &[2, 2], budget),
                k_proj: tensor(&eye, &[2, 2], budget),
                v_proj: tensor(&eye, &[2, 2], budget),
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: Some(tensor(&[1.0, 1.0], &[2], budget)),
                k_norm: Some(tensor(&[1.0, 1.0], &[2], budget)),
                gate_w: Some(tensor(&[0.0, 0.0], &[1, 2], budget)),
                gate_b: Some(tensor(&[0.0], &[1], budget)),
                vr_lambda: Some(tensor(&[0.0], &[1], budget)),
                o_proj: tensor(&[0.0; 4], &[2, 2], budget),
                norm2: tensor(&[1.0, 1.0], &[2], budget),
                ffn_gate: tensor(&[0.0, 0.0], &[1, 2], budget),
                ffn_up: tensor(&[0.0, 0.0], &[1, 2], budget),
                ffn_down: tensor(&[0.0, 0.0], &[2, 1], budget),
            }],
        }
    }

    const BIG_FIRST: [f32; 4] = [1.0, 0.0, 0.25, 0.0];

    fn tiny(budget: &Budget, emb: &[f32]) -> (CpuGpt, GptConfig) {
        let cfg = tiny_cfg();
        let model = CpuGpt::new(&cfg, &tiny_weights(budget, emb)).unwrap();
        (model, cfg)
    }

    #[test]
    fn all_nan_logits_are_an_error_not_token_zero() {
        let err = argmax_token(&[f32::NAN, f32::NAN]).unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { .. }), "{err}");
        assert!(argmax_token(&[f32::NAN, 1.0]).is_err());
        assert!(argmax_token(&[f32::INFINITY, 1.0]).is_err());
        assert!(argmax_token(&[f32::NEG_INFINITY, f32::NEG_INFINITY]).is_err());
        assert_eq!(argmax_token(&[0.25, 0.5, 0.5]).unwrap(), 1);

        let budget = Budget::new(1 << 20);
        let (model, cfg) = tiny(&budget, &[f32::NAN, 0.0, 0.0, 0.0]);
        let mut cache = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        let decoded = model.greedy_decode(&[0], &mut cache, 1);
        assert!(decoded.is_err(), "NaN model returned {decoded:?}");
        assert!(!matches!(decoded, Ok(ref ids) if ids.first() == Some(&0)));
    }

    #[test]
    fn greedy_picks_the_larger_tied_embedding_and_cache_refuses_the_next_slot() {
        let budget = Budget::new(1 << 20);
        let (model, cfg) = tiny(&budget, &BIG_FIRST);
        let mut cache = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        let logits = model.forward_token(0, &mut cache).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
        assert!(logits[0] > logits[1], "{logits:?}");
        assert_eq!(argmax_token(&logits).unwrap(), 0);
        assert_eq!(cache.len(), 1);

        // One slot holds a one-token prompt plus one new token (F17: the
        // emitted token is not forwarded). Two new tokens need a second
        // slot and are refused before any forward.
        let mut cache = KvCache::for_model(&model, 1, &budget).unwrap();
        assert_eq!(model.greedy_decode(&[0], &mut cache, 1).unwrap(), vec![0]);
        assert_eq!(cache.len(), 1);
        let mut cache = KvCache::for_model(&model, 1, &budget).unwrap();
        let err = model.greedy_decode(&[0], &mut cache, 2).unwrap_err();
        assert!(matches!(err, OjasError::CapacityExceeded { .. }), "{err}");
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn kv_cache_refuses_an_unallocatable_length_instead_of_panicking() {
        for (n_layer, width, max_len) in [
            (1, 1, usize::MAX / 2),
            (1, 1 << 20, 1 << 40),
            (usize::MAX, 1, 1),
        ] {
            let got = std::panic::catch_unwind(|| {
                let budget = Budget::new(u64::MAX);
                KvCache::new(n_layer, 1, width, max_len, &budget)
            });
            let err = got
                .unwrap_or_else(|_| panic!("KvCache::new({n_layer}, {width}, {max_len}) panicked"))
                .err()
                .unwrap_or_else(|| panic!("KvCache::new({n_layer}, {width}, {max_len}) allocated"));
            assert!(
                matches!(
                    err,
                    OjasError::CapacityExceeded { .. } | OjasError::OutOfRange { .. }
                ),
                "{err}"
            );
        }
    }

    /// `max_seq` 0 is refused by [`ModelSpec::validate`]. The spec keeps one
    /// layer with valid weights, so the refusal is `max_seq`'s: the same
    /// weights under the unchanged spec build.
    #[test]
    fn positions_past_max_seq_are_refused_and_max_seq_zero_is_invalid() {
        let budget = Budget::new(1 << 20);
        let (model, cfg) = tiny(&budget, &BIG_FIRST);
        let mut cache = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        for _ in 0..cfg.max_seq {
            model.forward_token(0, &mut cache).unwrap();
        }
        let mut long = KvCache::for_model(&model, cfg.max_seq + 1, &budget).unwrap();
        let err = model.forward_token(0, &mut long).unwrap_err();
        assert!(matches!(err, OjasError::Shape { .. }), "{err}");
        assert_eq!(long.len(), 0);

        let w = tiny_weights(&budget, &BIG_FIRST);
        assert!(CpuGpt::new(&cfg, &w).is_ok());
        let zero = GptConfig { max_seq: 0, ..cfg };
        let err = match CpuGpt::new(&zero, &w) {
            Err(err) => err,
            Ok(_) => panic!("max_seq 0 accepted"),
        };
        assert!(matches!(err, OjasError::OutOfRange { .. }), "{err}");
        assert!(format!("{err}").contains("max_seq"), "{err}");
    }

    /// Two layers, four heads, deterministic weights from a xorshift stream.
    fn seeded(budget: &Budget) -> (CpuGpt, GptConfig) {
        let cfg = GptConfig {
            vocab: 37,
            n_embd: 16,
            n_head: 4,
            n_kv_head: 4,
            head_dim: 4,
            n_layer: 2,
            hidden: 24,
            max_seq: 32,
            rope_base: 10000.0,
            rms_eps: 1e-6,
            tie_embeddings: true,
            window: None,
            ..GptConfig::tiny()
        };
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut fill = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
                })
                .collect()
        };
        let (d, h, dh) = (cfg.n_embd, cfg.hidden, cfg.head_dim);
        let ones = |v: Vec<f32>| v.iter().map(|v| v + 1.0).collect::<Vec<_>>();
        let tok_emb = tensor(&fill(cfg.vocab * d, 0.5), &[cfg.vocab, d], budget);
        let blocks = (0..cfg.n_layer)
            .map(|_| BlockWeights {
                norm1: tensor(&ones(fill(d, 0.5)), &[d], budget),
                q_proj: tensor(&fill(d * d, 1.6), &[d, d], budget),
                k_proj: tensor(&fill(d * d, 1.6), &[d, d], budget),
                v_proj: tensor(&fill(d * d, 1.6), &[d, d], budget),
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: Some(tensor(&ones(fill(dh, 0.5)), &[dh], budget)),
                k_norm: Some(tensor(&ones(fill(dh, 0.5)), &[dh], budget)),
                gate_w: Some(tensor(&fill(cfg.n_head * d, 1.0), &[cfg.n_head, d], budget)),
                gate_b: Some(tensor(&fill(cfg.n_head, 1.0), &[cfg.n_head], budget)),
                vr_lambda: Some(tensor(&fill(1, 2.0), &[1], budget)),
                o_proj: tensor(&fill(d * d, 1.6), &[d, d], budget),
                norm2: tensor(&ones(fill(d, 0.5)), &[d], budget),
                ffn_gate: tensor(&fill(h * d, 1.6), &[h, d], budget),
                ffn_up: tensor(&fill(h * d, 1.6), &[h, d], budget),
                ffn_down: tensor(&fill(d * h, 1.6), &[d, h], budget),
            })
            .collect();
        let norm_f = tensor(&ones(fill(d, 0.5)), &[d], budget);
        let w = GptWeights {
            tok_emb,
            blocks,
            norm_f,
            lm_head: None,
        };
        (CpuGpt::new(&cfg, &w).unwrap(), cfg)
    }

    #[test]
    fn backend_rms_norm_refuses_non_finite_and_f32_overflowing_rows() {
        let budget = Budget::new(1 << 24);
        let (model, _) = seeded(&budget);
        let weight = model.params.blocks[0].norm1.clone();
        let norm = |x: &[f32]| {
            let row = Tensor::from_f32(x, &[1, x.len()], &budget)?;
            model
                .backend()
                .rms_norm_forward(&row, &weight, model.spec().eps())?
                .to_f32_vec()
        };
        let ok = norm(&[0.5; 16]).unwrap();
        assert!(ok.iter().all(|v| v.is_finite()));
        let mut nan = [1.0f32; 16];
        nan[3] = f32::NAN;
        assert!(matches!(norm(&nan), Err(OjasError::NonFinite { .. })));
        // The f64 kernel this replaced normalized rows whose f32 sum of
        // squares overflows. ojas-cpu accumulates in f32 and refuses them.
        assert!(matches!(
            norm(&[1.0e19; 16]),
            Err(OjasError::NonFinite { .. })
        ));
        assert!(norm(&[1.0; 15]).is_err());
    }

    #[test]
    fn greedy_decode_leaves_the_last_token_out_of_the_cache() {
        let budget = Budget::new(1 << 20);
        let (model, cfg) = tiny(&budget, &BIG_FIRST);
        let prompt = [0u32];
        let new_tokens = 2usize;
        let slots = prompt.len() + new_tokens;
        assert!(slots <= cfg.max_seq);
        let mut cache = KvCache::for_model(&model, slots, &budget).unwrap();
        let out = model
            .greedy_decode(&prompt, &mut cache, new_tokens)
            .unwrap();
        assert_eq!(out.len(), new_tokens);
        assert_eq!(cache.len(), slots - 1);
    }

    /// F17: the last emitted token is returned, not forwarded, so `prompt +
    /// N - 1` positions are enough for `N` new tokens.
    #[test]
    fn greedy_decode_fits_prompt_plus_n_minus_one_slots() {
        let budget = Budget::new(1 << 20);
        let (model, _) = tiny(&budget, &BIG_FIRST);
        let prompt = [0u32, 1];
        let n = 3usize;
        let mut cache = KvCache::for_model(&model, prompt.len() + n - 1, &budget).unwrap();
        let out = model.greedy_decode(&prompt, &mut cache, n).unwrap();
        assert_eq!(out.len(), n);
        assert_eq!(cache.len(), prompt.len() + n - 1);
        assert_eq!(cache.remaining(), 0);
    }

    #[test]
    fn token_id_out_of_range_is_an_error() {
        let budget = Budget::new(1 << 20);
        let (model, _) = tiny(&budget, &BIG_FIRST);
        let mut cache = KvCache::for_model(&model, 4, &budget).unwrap();
        let err = model.forward_token(7, &mut cache).unwrap_err();
        assert!(matches!(err, OjasError::OutOfRange { .. }), "{err}");
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn a_cache_shaped_for_another_model_is_refused() {
        let budget = Budget::new(1 << 24);
        let (model, cfg) = tiny(&budget, &BIG_FIRST);
        let mut wrong = KvCache::new(cfg.n_layer, 1, 1, cfg.max_seq, &budget).unwrap();
        let err = model.forward_token(0, &mut wrong).unwrap_err();
        assert!(matches!(err, OjasError::Shape { .. }), "{err}");
        assert_eq!(wrong.len(), 0);
    }

    #[test]
    fn kv_cache_refusal_reports_budget_bytes_and_releases_on_drop() {
        let budget = Budget::new(100);
        let held = budget.try_reserve(40).unwrap();
        // 2 * 1 layer * 4 positions * (2 heads * 2) f32s = 128 bytes,
        // above the cap: refused as one request.
        let err = match KvCache::new(1, 2, 2, 4, &budget) {
            Err(err) => err,
            Ok(_) => panic!("cache allocated under a budget that cannot hold it"),
        };
        assert!(
            matches!(
                err,
                OjasError::CapacityExceeded {
                    requested: 128,
                    cap: 100,
                    live: 40,
                    ..
                }
            ),
            "{err}"
        );
        assert_eq!(budget.live_bytes().unwrap(), 40);
        drop(held);

        let budget = Budget::new(128);
        let cache = KvCache::new(1, 2, 2, 4, &budget).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), 128);
        drop(cache);
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    #[test]
    fn gpt_holds_views_of_weights_the_caller_already_charged() {
        // Measure what the weights cost, then build them again under a
        // budget of exactly that size.
        let probe = Budget::new(1 << 20);
        let sized = tiny_weights(&probe, &BIG_FIRST);
        let exact = probe.live_bytes().unwrap();
        drop(sized);
        let budget = Budget::new(exact);
        let cfg = tiny_cfg();
        let w = tiny_weights(&budget, &BIG_FIRST);
        let charged = budget.live_bytes().unwrap();
        assert_eq!(charged, budget.cap_bytes());
        let model = CpuGpt::new(&cfg, &w).unwrap();
        assert_eq!(budget.live_bytes().unwrap(), charged);
        drop(w);
        assert_eq!(budget.live_bytes().unwrap(), charged);
        let cache_budget = Budget::new(1 << 20);
        let mut cache = KvCache::for_model(&model, cfg.max_seq, &cache_budget).unwrap();
        let logits = model.forward_token(0, &mut cache).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()), "{logits:?}");
        drop(model);
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }

    /// The final norm and the head run after every block has written slot
    /// 0. In the tiny model `x` stays `emb[token]` (`o_proj` and the MLP are
    /// zero), so a vocabulary row of `f32::MAX` overflows the head's dot
    /// product, and a `norm_f` of `f32::MAX` overflows the final norm.
    #[test]
    fn a_failure_in_the_final_norm_or_head_leaves_the_cache_length_unchanged() {
        let budget = Budget::new(1 << 20);
        let (head, cfg) = tiny(&budget, &[1.0, 0.0, f32::MAX, f32::MAX]);
        let mut w = tiny_weights(&budget, &BIG_FIRST);
        w.norm_f = tensor(&[f32::MAX, f32::MAX], &[2], &budget);
        let norm = CpuGpt::new(&cfg, &w).unwrap();
        for model in [&head, &norm] {
            let mut cache = KvCache::for_model(model, cfg.max_seq, &budget).unwrap();
            let err = model.forward_token(0, &mut cache).unwrap_err();
            assert!(matches!(err, OjasError::NonFinite { .. }), "{err}");
            assert_eq!(cache.len(), 0);
        }
    }

    /// Token 0 runs clean (its logits are finite); token 1's embedding has a
    /// sum of squares past `f32::MAX`, so `norm1` refuses it after token 0
    /// filled slot 0. The prompt is all or nothing.
    #[test]
    fn a_failure_at_any_prompt_token_leaves_the_cache_length_unchanged() {
        let budget = Budget::new(1 << 20);
        let (model, cfg) = tiny(&budget, &[1.0, 0.0, 3.0e19, 0.0]);
        let mut cache = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        assert!(model.forward_token(0, &mut cache).is_ok());
        assert_eq!(cache.len(), 1);
        let mut cache = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        let err = model.greedy_decode(&[0, 1], &mut cache, 1).unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { .. }), "{err}");
        assert_eq!(cache.len(), 0);
        let cfg_gen = GenerateConfig {
            sampling: crate::SamplingConfig::greedy(),
            seed: 0,
            max_new_tokens: 1,
            stop_tokens: Vec::new(),
        };
        let err = model
            .generate(&[0, 0, 1], &mut cache, &cfg_gen)
            .unwrap_err();
        assert!(matches!(err, OjasError::NonFinite { .. }), "{err}");
        assert_eq!(cache.len(), 0);
        // The cache still decodes from where it was: row 1 (3e19) leads the
        // head for token 0.
        assert_eq!(model.greedy_decode(&[0], &mut cache, 1).unwrap(), vec![1]);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn kv_cache_reset_and_truncate_roll_back_to_a_prefix() {
        let budget = Budget::new(1 << 24);
        let (model, cfg) = seeded(&budget);
        let prompt = [3u32, 9, 14, 2, 30];
        let mut cache = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        let full = model.forward_tokens(&prompt, &mut cache).unwrap();
        assert_eq!(cache.len(), prompt.len());

        // Regenerate the last two positions from the 3-token prefix.
        cache.truncate(3).unwrap();
        assert_eq!(cache.len(), 3);
        assert_eq!(
            model.forward_tokens(&prompt[3..], &mut cache).unwrap(),
            full
        );

        let err = cache.truncate(prompt.len() + 1).unwrap_err();
        assert!(matches!(err, OjasError::OutOfRange { .. }), "{err}");
        assert_eq!(cache.len(), prompt.len());
        cache.truncate(prompt.len()).unwrap();
        assert_eq!(cache.len(), prompt.len());

        cache.reset();
        assert!(cache.is_empty());
        assert_eq!(cache.remaining(), cfg.max_seq);
        assert_eq!(model.forward_tokens(&prompt, &mut cache).unwrap(), full);
    }

    /// Prefill computes the vocabulary head for the last prompt token only,
    /// and its logits equal the token-by-token forward's bit for bit.
    #[test]
    fn prompt_prefill_equals_token_by_token_and_refuses_up_front() {
        let budget = Budget::new(1 << 24);
        let (model, cfg) = seeded(&budget);
        let prompt = [5u32, 0, 36, 17, 8, 8, 21];
        let mut one = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        let mut want = Vec::new();
        for &id in &prompt {
            want = model.forward_token(id, &mut one).unwrap();
        }
        let mut all = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        assert_eq!(model.forward_tokens(&prompt, &mut all).unwrap(), want);
        assert_eq!(all.len(), prompt.len());

        let mut small = KvCache::for_model(&model, prompt.len() - 1, &budget).unwrap();
        let err = model.forward_tokens(&prompt, &mut small).unwrap_err();
        assert!(matches!(err, OjasError::CapacityExceeded { .. }), "{err}");
        assert_eq!(small.len(), 0);
        assert!(matches!(
            model.forward_tokens(&[], &mut small),
            Err(OjasError::Shape { .. })
        ));
    }

    /// A weight of the wrong shape or dtype, or a missing block, is refused
    /// with the parameter's nanolab name.
    #[test]
    fn weights_off_the_param_table_are_refused_by_name() {
        let budget = Budget::new(1 << 20);
        let cfg = tiny_cfg();
        let mut w = tiny_weights(&budget, &BIG_FIRST);
        w.blocks[0].k_norm = Some(tensor(&[1.0, 1.0, 1.0], &[3], &budget));
        let err = CpuGpt::new(&cfg, &w).err().expect("wrong shape accepted");
        assert!(
            format!("{err}").contains("blocks.0.mixer.k_norm.weight"),
            "{err}"
        );
        let mut w = tiny_weights(&budget, &BIG_FIRST);
        w.blocks[0].gate_b = Some(Tensor::from_u32(&[0], &[1], &budget).unwrap());
        assert!(matches!(
            CpuGpt::new(&cfg, &w),
            Err(OjasError::Dtype { .. })
        ));
        let mut w = tiny_weights(&budget, &BIG_FIRST);
        w.blocks.clear();
        assert!(matches!(
            CpuGpt::new(&cfg, &w),
            Err(OjasError::Shape { .. })
        ));
    }

    #[test]
    fn forward_all_logits_and_score_candidate_match_unshared_single_token_runs() {
        let budget = Budget::new(4 << 20);
        let mut cfg = tiny_cfg();
        cfg.vocab = 4;
        cfg.n_embd = 4;
        cfg.n_head = 2;
        cfg.n_kv_head = 1;
        cfg.head_dim = 2;
        cfg.hidden = 4;
        cfg.max_seq = 12;

        let eye4 = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let kv_proj = [0.5, -0.25, 0.3, 0.1, -0.4, 0.6, 0.2, -0.15];
        let emb = [
            0.4, -0.2, 0.7, 0.1, -0.5, 0.8, 0.2, -0.3, 0.1, 0.3, -0.6, 0.9, -0.2, -0.4, 0.5, 0.6,
        ];
        let w = GptWeights {
            tok_emb: tensor(&emb, &[4, 4], &budget),
            norm_f: tensor(&[1.0; 4], &[4], &budget),
            lm_head: None,
            blocks: vec![BlockWeights {
                norm1: tensor(&[1.0; 4], &[4], &budget),
                q_proj: tensor(&eye4, &[4, 4], &budget),
                k_proj: tensor(&kv_proj, &[2, 4], &budget),
                v_proj: tensor(&kv_proj, &[2, 4], &budget),
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: Some(tensor(&[1.0; 2], &[2], &budget)),
                k_norm: Some(tensor(&[1.0; 2], &[2], &budget)),
                gate_w: Some(tensor(&[0.1; 8], &[2, 4], &budget)),
                gate_b: Some(tensor(&[0.0; 2], &[2], &budget)),
                vr_lambda: Some(tensor(&[0.0], &[1], &budget)),
                o_proj: tensor(&eye4, &[4, 4], &budget),
                norm2: tensor(&[1.0; 4], &[4], &budget),
                ffn_gate: tensor(&eye4, &[4, 4], &budget),
                ffn_up: tensor(&eye4, &[4, 4], &budget),
                ffn_down: tensor(&eye4, &[4, 4], &budget),
            }],
        };
        let model = CpuGpt::new(&cfg, &w).unwrap();

        let prompt = [0u32, 2, 1];
        let candidates: [&[u32]; 2] = [&[3, 0, 2], &[1, 3, 0, 2]];

        // Prefill prompt once, then score both candidates by truncating back to prompt.len().
        let mut shared_cache = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
        let prefix_logits = model.forward_tokens(&prompt, &mut shared_cache).unwrap();

        for &cand in &candidates {
            shared_cache.truncate(prompt.len()).unwrap();
            let scored = model
                .score_candidate(&prefix_logits, cand, &mut shared_cache)
                .unwrap();
            assert_eq!(shared_cache.len(), prompt.len() + cand.len());

            // Reference: unshared token-by-token run over full prompt + candidate.
            let mut ref_cache = KvCache::for_model(&model, cfg.max_seq, &budget).unwrap();
            let mut prev_logits = Vec::new();
            for &tok in &prompt {
                prev_logits = model.forward_token(tok, &mut ref_cache).unwrap();
            }
            let mut ref_logprobs = Vec::with_capacity(cand.len());
            for &tok in cand {
                ref_logprobs.push(token_logprob(&prev_logits, tok).unwrap());
                prev_logits = model.forward_token(tok, &mut ref_cache).unwrap();
            }
            assert_eq!(scored.len(), ref_logprobs.len());
            for (i, (got, want)) in scored.iter().zip(&ref_logprobs).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "candidate {cand:?} token {i}: got {got} != want {want}"
                );
            }
        }

        // Error safety: invalid inputs leave cache.len() unchanged.
        shared_cache.truncate(prompt.len()).unwrap();
        assert!(matches!(
            model.score_candidate(&prefix_logits, &[], &mut shared_cache),
            Err(OjasError::Shape { .. })
        ));
        assert!(matches!(
            model.score_candidate(&[0.0; 2], &[0], &mut shared_cache),
            Err(OjasError::Shape { .. })
        ));
        let too_long = vec![0u32; cfg.max_seq - prompt.len() + 1];
        assert!(matches!(
            model.score_candidate(&prefix_logits, &too_long, &mut shared_cache),
            Err(OjasError::CapacityExceeded { .. })
        ));
        assert_eq!(shared_cache.len(), prompt.len());
    }
}
