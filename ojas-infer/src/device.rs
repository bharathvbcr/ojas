//! Decode on any [`Backend`] with a device-resident KV cache
//! (`docs/framework-design.md` §6).
//!
//! Every layer is [`ojas_model::block_with`] on [`ojas_model::Eval`], so the
//! block is the model crate's one definition. Only its attention step is
//! this crate's: for both prefill and decode, write the new positions'
//! post-RoPE keys and blended values with `ojas_core::BackendModule::kv_cache_write`, then
//! [`Graph::cached_attn`] (`ojas_core::BackendModule::cached_attention_forward`) with
//! `kv_len = len + Tn`. With `kv_len == Tn` that is causal SDPA
//! (`ojas_core::BackendModule::cached_attention_forward`'s contract), and it folds in GQA.
//!
//! Logits are the last position's only: its hidden row is a view of the
//! `[Tn, n_embd]` hidden state, normed and projected. What is read back of
//! that `[1, vocab]` row depends on the caller: all of it
//! ([`DeviceDecoder::forward`], and [`DeviceDecoder::forward_top`] for
//! `k` > 1), its argmax ([`DeviceDecoder::forward_greedy`], 4 bytes) or its
//! one leader ([`DeviceDecoder::forward_top`] for `k` = 1, 8 bytes).
//! RoPE rows come from a table for every cache position, uploaded once by
//! `new`. The only per-call upload is the token ids, and none when the call
//! forwards the one id the previous call picked on the device.

use std::path::Path;

use ojas_core::{Backend, DType, OjasError, Tensor};
use ojas_model::{bind, load_model_from_path, Eval, ModelParams, ModelSpec, Rope};

use crate::cache::{append, run_pieces, run_pieces_batch, Kv, KvCacheDType, Ring};
use crate::decode::{self, check_batch_tokens, check_token, Forward, ForwardBatch};
use crate::gpt::check_params;
use crate::readback;
use crate::sample::{GenerateConfig, SamplingConfig, SplitMix64};

/// Zero-fill source for KV cache initialization: writes `0.0f32` directly into
/// backend storage via [`ojas_core::upload_from`] with no host staging tensor.
struct ZeroF32;

impl ojas_core::HostSource for ZeroF32 {
    fn write(&mut self, sink: &mut ojas_core::HostSink<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSink::F32(s) = sink else {
            return Err(OjasError::Dtype {
                op: "DeviceDecoder::new",
                expected: DType::F32,
                got: sink.dtype(),
            });
        };
        s.extend(std::iter::repeat_n(0.0f32, s.capacity()));
        Ok(())
    }
}

/// A nanolab GPT and its KV cache resident on `B`.
///
/// The cache is one `[1, slots, n_kv_head, head_dim]` key and value tensor
/// per layer, time-major like the host [`crate::KvCache`]: `slots` is the
/// capacity, or `2W - 1` for a model with a sliding window `W` below it
/// (a ring; see [`Self::slots`]). `len` positions are filled; the next
/// token goes at absolute position `len`. A call that would pass
/// `capacity` is [`OjasError::CapacityExceeded`] before anything runs, and
/// a call that fails part-way leaves `len` unchanged: slots at or past
/// `len` are never read, so whatever a failed call wrote there is never
/// seen. On a ring, a call of more than `W` tokens runs as `W`-token
/// pieces, and a failure leaves `len` after the last piece that completed.
pub struct DeviceDecoder<B: Backend> {
    eval: Eval<B>,
    spec: ModelSpec,
    params: ModelParams<Tensor>,
    kv: Kv,
    kv_dtype: KvCacheDType,
    /// RoPE rows for positions `0..capacity`, resident on `B` since `new`;
    /// each forward takes a view of its positions.
    rope: Rope,
    traffic: HostTraffic,
    /// The id the last [`DeviceDecoder::forward_greedy`] returned, or the one
    /// leader of the last [`DeviceDecoder::forward_top`], and its `[1, 1]`
    /// U32 tensor on `B`, for the next call to feed back.
    pending: Option<(u32, Tensor)>,
    /// The ids the last [`DeviceDecoder::forward_greedy_batch`] returned and
    /// their `[batch_size, 1]` U32 tensor on `B`.
    pending_batch: Option<(Vec<u32>, Tensor)>,
    /// Per-sequence finish mask (length `batch_size`).
    finished: Vec<bool>,
}

/// Host tensors a [`DeviceDecoder`]'s forwards hand to the backend, and the
/// device tensors they read back, since [`DeviceDecoder::new`] returned.
/// Weight and cache uploads in `new` are not counted; transfers a backend
/// makes inside an op are not seen. Bytes are the tensors' element bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostTraffic {
    /// Uploads (`uploads`).
    pub uploads: u64,
    /// Upload bytes (`upload_bytes`).
    pub upload_bytes: u64,
    /// Readbacks (`readbacks`).
    pub readbacks: u64,
    /// Readback bytes (`readback_bytes`).
    pub readback_bytes: u64,
}

impl HostTraffic {
    fn bytes(t: &Tensor) -> Result<u64, OjasError> {
        let n = t.num_elements()?.saturating_mul(t.dtype().size());
        Ok(u64::try_from(n).unwrap_or(u64::MAX))
    }

    pub(crate) fn upload(&mut self, t: &Tensor) -> Result<(), OjasError> {
        self.uploads = self.uploads.saturating_add(1);
        self.upload_bytes = self.upload_bytes.saturating_add(Self::bytes(t)?);
        Ok(())
    }

    pub(crate) fn readback(&mut self, t: &Tensor) -> Result<(), OjasError> {
        self.readbacks = self.readbacks.saturating_add(1);
        self.readback_bytes = self.readback_bytes.saturating_add(Self::bytes(t)?);
        Ok(())
    }
}

const OP: &str = "DeviceDecoder::forward";
const TOP_OP: &str = "DeviceDecoder::forward_top";
const DECODE_OP: &str = "DeviceDecoder::decode";
const STEP_OP: &str = "DeviceDecoder::step";

impl<B: Backend> DeviceDecoder<B> {
    /// Check `params` against `spec` (as [`crate::CpuGpt::new`] does),
    /// upload every parameter to `backend` and allocate a cache of
    /// `capacity` positions, `1..=spec.max_seq`, for batch size 1.
    /// Grouped-query attention is supported. Everything is charged to
    /// `backend`'s budget.
    pub fn new(
        backend: B,
        spec: &ModelSpec,
        params: &ModelParams<Tensor>,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        Self::new_batched_with_kv_dtype(backend, spec, params, 1, capacity, KvCacheDType::F32)
    }

    /// Like [`Self::new`], storing the per-layer KV cache in `kv_dtype`
    /// (`F32`, `Bf16`, or `Fp8E4m3`).
    pub fn new_with_kv_dtype(
        backend: B,
        spec: &ModelSpec,
        params: &ModelParams<Tensor>,
        capacity: usize,
        kv_dtype: KvCacheDType,
    ) -> Result<Self, OjasError> {
        Self::new_batched_with_kv_dtype(backend, spec, params, 1, capacity, kv_dtype)
    }

    /// [`Self::new`] for `batch_size >= 1` concurrent sequences sharing a
    /// static `[batch_size, slots, n_kv_head, head_dim]` KV cache.
    pub fn new_batched(
        backend: B,
        spec: &ModelSpec,
        params: &ModelParams<Tensor>,
        batch_size: usize,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        Self::new_batched_with_kv_dtype(
            backend,
            spec,
            params,
            batch_size,
            capacity,
            KvCacheDType::F32,
        )
    }

    /// [`Self::new_batched`] storing the per-layer KV cache in `kv_dtype`
    /// (`F32`, `Bf16`, or `Fp8E4m3`).
    pub fn new_batched_with_kv_dtype(
        backend: B,
        spec: &ModelSpec,
        params: &ModelParams<Tensor>,
        batch_size: usize,
        capacity: usize,
        kv_dtype: KvCacheDType,
    ) -> Result<Self, OjasError> {
        const NEW: &str = "DeviceDecoder::new";
        check_params(NEW, spec, params)?;
        if batch_size == 0 {
            return Err(OjasError::Shape {
                op: NEW,
                detail: "batch_size must be at least 1".into(),
            });
        }
        if capacity == 0 || capacity > spec.max_seq {
            return Err(OjasError::Shape {
                op: NEW,
                detail: format!("capacity {capacity} outside 1..={}", spec.max_seq),
            });
        }
        let mut eval = Eval::new(backend);
        let params = bind(&mut eval, spec, &params.clone().into_flat())?;
        let ring = Ring::new(spec.attention_window(), capacity);
        let dtype = kv_dtype.dtype();
        let kv = Kv::new(
            [batch_size, spec.n_layer, spec.n_kv_head, spec.head_dim],
            ring,
            |shape| {
                let resident = if dtype == DType::F32 {
                    let (r, _) =
                        ojas_core::upload_from(eval.backend(), shape, DType::F32, ZeroF32)?;
                    r
                } else {
                    let backend = eval.backend();
                    let host = Tensor::zeros(shape, dtype, backend.budget())?;
                    let r = backend.upload(&host)?;
                    drop(host);
                    r
                };
                Ok(resident)
            },
        )?;
        let rope = Rope::new_on(spec, capacity, eval.backend())?;
        Ok(Self {
            eval,
            spec: *spec,
            params,
            kv,
            kv_dtype,
            rope,
            traffic: HostTraffic::default(),
            pending: None,
            pending_batch: None,
            finished: vec![false; batch_size],
        })
    }

    /// Storage precision of the device-resident KV cache.
    pub fn kv_dtype(&self) -> KvCacheDType {
        self.kv_dtype
    }

    /// Total logical element bytes occupied by the device-resident KV cache.
    pub fn kv_bytes(&self) -> usize {
        2 * self.kv.batch_size
            * self.spec.n_layer
            * self.kv.ring.slots()
            * self.spec.n_kv_head
            * self.spec.head_dim
            * self.kv_dtype.bytes_per_element()
    }

    /// Load a single-file or sharded safetensors checkpoint at `path` via
    /// [`load_model_from_path`], upload its weights to `backend`, and allocate
    /// a device-resident KV cache of `capacity` positions for batch size 1.
    pub fn from_checkpoint(
        backend: B,
        path: &Path,
        spec: Option<&ModelSpec>,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        Self::from_checkpoint_batched(backend, path, spec, 1, capacity)
    }

    /// [`Self::from_checkpoint`] for `batch_size >= 1` concurrent sequences.
    pub fn from_checkpoint_batched(
        backend: B,
        path: &Path,
        spec: Option<&ModelSpec>,
        batch_size: usize,
        capacity: usize,
    ) -> Result<Self, OjasError> {
        let (spec, weights) = load_model_from_path(path, spec, backend.budget())?;
        let decoder = Self::new_batched(backend, &spec, &weights, batch_size, capacity)?;
        drop(weights);
        Ok(decoder)
    }

    /// Number of sequences in the static KV cache (`>= 1`).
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
                op: "DeviceDecoder::set_finished",
                detail: format!(
                    "sequence index {index} >= batch_size {}",
                    self.kv.batch_size
                ),
            });
        };
        *slot = finished;
        Ok(())
    }

    /// Transfers made by forwards so far, failed calls included.
    pub fn traffic(&self) -> HostTraffic {
        self.traffic
    }

    /// Executes or returns backend.
    pub fn backend(&self) -> &B {
        self.eval.backend()
    }

    /// Executes or returns spec.
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// Positions filled.
    pub fn len(&self) -> usize {
        self.kv.ring.len()
    }

    /// Executes or returns is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Executes or returns capacity.
    pub fn capacity(&self) -> usize {
        self.kv.ring.capacity()
    }

    /// Slots per layer: the capacity, or `2W - 1` for a sliding window `W`
    /// smaller than it, a ring holding the positions the next call needs.
    pub fn slots(&self) -> usize {
        self.kv.ring.slots()
    }

    /// Positions still free.
    pub fn remaining(&self) -> usize {
        self.kv.ring.remaining()
    }

    /// Forget every position. The cache keeps its memory; the next call
    /// starts at position 0.
    pub fn reset(&mut self) {
        self.kv.ring.reset();
        self.pending = None;
        self.pending_batch = None;
        self.finished.fill(false);
    }

    /// Keep positions `0..len` and forget the rest, as
    /// [`crate::KvCache::truncate`]. A `len` above [`Self::len`] is
    /// [`OjasError::OutOfRange`] and changes nothing, and so, on a ring, is
    /// a prefix whose window has been overwritten (the ring holds the last
    /// `slots` positions written).
    pub fn truncate(&mut self, len: usize) -> Result<(), OjasError> {
        self.kv.ring.truncate(len, "DeviceDecoder::truncate")?;
        self.pending = None;
        self.pending_batch = None;
        self.finished.fill(false);
        Ok(())
    }

    fn refusal(&self, needed: usize) -> OjasError {
        self.kv.ring.refusal(
            self.kv.batch_size.saturating_mul(self.spec.kv_width()),
            needed,
        )
    }

    /// Forward `tokens` against the current KV-cache prefix and return all
    /// `tokens.len()` rows of logits (`[tokens.len(), vocab]`) on the device.
    ///
    /// When `attn_bias` is `Some`, it must be a 4D additive score bias shaped
    /// `[1, 1_or_n_head, tokens.len(), self.len() + tokens.len()]` (finite
    /// values; `0.0` attends, large negative masks out) and runs general
    /// scaled dot-product attention (`BackendModule::attention_forward`) over
    /// the cached prefix K/V concatenated with the new tokens' K/V.
    ///
    /// When `keep_kv` is `true`, the new tokens' K/V entries are appended to
    /// the cache and `self.len()` advances by `tokens.len()` once synced.
    /// When `keep_kv` is `false`, `self.len()` is left at the prefix length so
    /// subsequent candidate branches can score against the exact same prefix.
    pub fn forward_scored(
        &mut self,
        tokens: &[u32],
        attn_bias: Option<&Tensor>,
        keep_kv: bool,
    ) -> Result<Tensor, OjasError> {
        const SCORE_OP: &str = "DeviceDecoder::forward_scored";
        self.pending = None;
        self.pending_batch = None;
        if self.kv.batch_size != 1 {
            return Err(OjasError::Shape {
                op: SCORE_OP,
                detail: format!(
                    "forward_scored requires batch_size 1, got {}",
                    self.kv.batch_size
                ),
            });
        }
        if tokens.is_empty() {
            return Err(OjasError::Shape {
                op: SCORE_OP,
                detail: "no tokens".into(),
            });
        }
        for &id in tokens {
            check_token(SCORE_OP, id, self.spec.vocab)?;
        }
        if tokens.len() > self.remaining() {
            return Err(self.refusal(tokens.len()));
        }
        let prefix_len = self.kv.ring.len();
        let tn = tokens.len();
        if attn_bias.is_some() && prefix_len > self.kv.ring.slots() {
            return Err(OjasError::Unsupported {
                op: SCORE_OP,
                detail: "branched attention mask is unsupported on a wrapped sliding-window ring"
                    .into(),
            });
        }

        let budget = self.eval.backend().budget().clone();
        let ids = Tensor::from_u32(tokens, &[1, tn], &budget)?;
        self.traffic.upload(&ids)?;
        let rows = self.rope.slice(prefix_len, tn)?;
        let window = self.kv.ring.window();

        let bias_dev = match attn_bias {
            Some(b) => Some(if b.device().is_some() {
                b.clone()
            } else {
                self.eval.backend().upload(b)?
            }),
            None => None,
        };

        let mut x = {
            use ojas_model::Graph;
            self.eval.embedding(&self.params.tok_emb, &ids)?
        };
        let mut v0: Option<Tensor> = None;

        const SWAP: [usize; 4] = [0, 2, 1, 3];
        for (p, (keys, values)) in self
            .params
            .blocks
            .iter()
            .zip(self.kv.keys.iter_mut().zip(self.kv.values.iter_mut()))
        {
            let attend = |g: &mut Eval<B>, q: &Tensor, k: &Tensor, v: &Tensor| {
                if let Some(bias) = bias_dev.as_ref() {
                    if keep_kv {
                        g.backend().kv_cache_write(keys, k, prefix_len)?;
                        g.backend().kv_cache_write(values, v, prefix_len)?;
                    }
                    let (k_full, v_full) = if prefix_len > 0 {
                        let k_pre = g.backend().slice(keys, 1, 0, prefix_len)?;
                        let v_pre = g.backend().slice(values, 1, 0, prefix_len)?;
                        let kf = g.backend().concat(&[&k_pre, k], 1)?;
                        let vf = g.backend().concat(&[&v_pre, v], 1)?;
                        (kf, vf)
                    } else {
                        (k.clone(), v.clone())
                    };
                    let qh = g.backend().permute(q, &SWAP)?;
                    let kh = g.backend().permute(&k_full, &SWAP)?;
                    let vh = g.backend().permute(&v_full, &SWAP)?;
                    let opts = ojas_core::AttentionOpts {
                        causal: false,
                        window,
                        bias: Some(bias),
                        ..Default::default()
                    };
                    let y = g.backend().attention_forward(&qh, &kh, &vh, opts)?;
                    g.backend().permute(&y, &SWAP)
                } else {
                    use ojas_model::Graph;
                    g.kv_cache_write(keys, k, prefix_len)?;
                    g.kv_cache_write(values, v, prefix_len)?;
                    g.cached_attn(q, keys, values, prefix_len + tn, window)
                }
            };
            let out = ojas_model::block_with(
                &mut self.eval,
                &self.spec,
                p,
                &x,
                v0.as_ref(),
                &rows,
                1,
                attend,
            )?;
            if v0.is_none() {
                v0 = Some(out.raw_v);
            }
            x = out.x;
        }

        let flat = x.reshape(&[tn, self.spec.n_embd])?;
        let logits = {
            use ojas_model::Graph;
            let h = self
                .eval
                .rms_norm(&flat, &self.params.norm_f, self.spec.eps())?;
            self.eval.linear(&h, self.params.head())?
        };
        self.eval.backend().sync()?;
        if keep_kv {
            append(&mut self.kv, tn);
        }
        Ok(logits)
    }

    /// Forward `tokens` at positions `len..len + tokens.len()` (a prefill
    /// when there are several), append their keys and values, and return
    /// the last position's logits, `[vocab]`. One read of that row, in one
    /// [`ojas_core::lend`]: on a backend that lends in place (Metal, the
    /// CPU) the row is copied once, straight from where the device wrote it
    /// into the returned vector, which this call reserves before the lend;
    /// elsewhere it is a checked download. The backend is synced before
    /// `len` advances, so a fault a backend defers to its next sync point is
    /// reported here and leaves `len` unchanged.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        let (logits, last) = self.run(tokens)?;
        let row = readback::readback_logits(
            self.eval.backend(),
            &mut self.traffic,
            &logits,
            self.spec.vocab,
            OP,
        )?;
        append(&mut self.kv, last);
        Ok(row)
    }

    /// [`Self::forward`] for greedy decoding: the argmax of the last
    /// position's logits is taken on the device (`ojas_core::BackendInt::argmax_rows`),
    /// so the one readback is the 4-byte id, not the `[vocab]` row. Ties go
    /// to the lowest id and a non-finite logit is [`OjasError::NonFinite`],
    /// as [`crate::argmax_token`]. The id's device tensor is kept: when the next
    /// call forwards exactly that id, it is fed to the embedding from the
    /// device with no upload. The same `len` contract as [`Self::forward`].
    pub fn forward_greedy(&mut self, tokens: &[u32]) -> Result<u32, OjasError> {
        let (logits, last) = self.run(tokens)?;
        let (id, next) = readback::readback_greedy(
            self.eval.backend(),
            &mut self.traffic,
            &logits,
            self.spec.vocab,
            OP,
        )?;
        append(&mut self.kv, last);
        self.pending = Some((id, next.reshape(&[1, 1])?));
        Ok(id)
    }

    /// [`Self::forward`] for sampling that needs only the `k` leaders of the
    /// last position's logits (a `top_k`, or temperature 0 as `k` = 1).
    /// Returns what `ranked_candidates` returns for that row: its finite
    /// leaders ranked by (logit desc, index asc), at most `k` (a `k` past
    /// the vocabulary keeps every finite logit), with the same refusals.
    ///
    /// With `k` = 1 the leader is selected on the device
    /// (`ojas_core::BackendInt::topk_rows`), so the readback is its value and id, 8 bytes,
    /// and its id is kept on the device for the next call, as
    /// [`Self::forward_greedy`]'s is. A `-inf` leader (an all-masked row) is
    /// refused as `ranked_candidates` refuses it. With `k` > 1 the `[vocab]`
    /// row is read back and ranked on the host: the `topk_rows` kernels make
    /// `k` passes over the row, which on Metal and wgpu cost more than the
    /// readback at every `k` > 1 measured
    /// (`bench/results/2026-10-10-decode-after/`). The same `len` contract
    /// as [`Self::forward`].
    pub fn forward_top(&mut self, tokens: &[u32], k: usize) -> Result<Vec<(u32, f32)>, OjasError> {
        let (logits, last) = self.run(tokens)?;
        let (leaders, kept) = readback::readback_top(
            self.eval.backend(),
            &mut self.traffic,
            &logits,
            self.spec.vocab,
            k,
            OP,
            TOP_OP,
        )?;
        append(&mut self.kv, last);
        if let (Some(ids), &[(id, _)]) = (kept, leaders.as_slice()) {
            self.pending = Some((id, ids.reshape(&[1, 1])?));
        }
        Ok(leaders)
    }

    /// Validate `tokens`, run every block over them (writing their keys and
    /// values at `len..`), and return the last position's `[1, vocab]`
    /// logits on the device with the last piece's length ([`run_pieces`]),
    /// which is the caller's to append.
    fn run(&mut self, tokens: &[u32]) -> Result<(Tensor, usize), OjasError> {
        // A device id from the last greedy step serves only the very next
        // call, and only if it forwards exactly that id.
        let mut pending = self.pending.take();
        self.pending_batch = None;
        if self.kv.batch_size != 1 {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "single-sequence forward requires batch_size 1, got {}",
                    self.kv.batch_size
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
        if tokens.len() > self.remaining() {
            return Err(self.refusal(tokens.len()));
        }
        let traffic = &mut self.traffic;
        run_pieces(
            &mut self.eval,
            &self.spec,
            &self.params,
            &mut self.kv,
            &self.rope,
            tokens,
            |eval, piece| match pending.take() {
                Some((id, resident)) if piece == [id] => Ok(resident),
                _ => {
                    let budget = eval.backend().budget().clone();
                    let ids = Tensor::from_u32(piece, &[1, piece.len()], &budget)?;
                    traffic.upload(&ids)?;
                    Ok(ids)
                }
            },
        )
    }

    /// Batched [`Self::run`]: validates `batch_size` equal-length slices and
    /// returns the last position's `[batch_size, vocab]` logits on the device.
    fn run_batch(&mut self, tokens: &[&[u32]]) -> Result<(Tensor, usize), OjasError> {
        let mut pending = self.pending_batch.take();
        self.pending = None;
        let batch = self.kv.batch_size;
        let seq_len = check_batch_tokens(OP, tokens, batch, self.spec.vocab)?;
        if seq_len > self.remaining() {
            return Err(self.refusal(seq_len));
        }
        let traffic = &mut self.traffic;
        run_pieces_batch(
            &mut self.eval,
            &self.spec,
            &self.params,
            &mut self.kv,
            &self.rope,
            tokens,
            |eval, flat, b, tn| match pending.take() {
                Some((ref prev, resident)) if tn == 1 && flat == prev.as_slice() => Ok(resident),
                _ => {
                    let budget = eval.backend().budget().clone();
                    let ids = Tensor::from_u32(flat, &[b, tn], &budget)?;
                    traffic.upload(&ids)?;
                    Ok(ids)
                }
            },
        )
    }

    /// Batched [`Self::forward`]: forwards `batch_size` equal-length token
    /// slices and returns each sequence's last-position `[vocab]` logits.
    pub fn forward_batch(&mut self, tokens: &[&[u32]]) -> Result<Vec<Vec<f32>>, OjasError> {
        let (logits, last) = self.run_batch(tokens)?;
        self.traffic.readback(&logits)?;
        let total = self.kv.batch_size * self.spec.vocab;
        let mut flat = Vec::new();
        flat.try_reserve_exact(total)
            .map_err(|_| OjasError::CapacityExceeded {
                requested: (total * 4) as u64,
                cap: 0,
                live: 0,
            })?;
        let flat = readback::copy_out(self.eval.backend(), OP, &logits, flat)?;
        self.eval.backend().sync()?;
        if flat.len() != total {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "{} logits for [{}, {}]",
                    flat.len(),
                    self.kv.batch_size,
                    self.spec.vocab
                ),
            });
        }
        append(&mut self.kv, last);
        Ok(flat
            .chunks_exact(self.spec.vocab)
            .map(|row| row.to_vec())
            .collect())
    }

    /// Batched [`Self::forward_greedy`]: takes `argmax_rows` on the device
    /// over `[batch_size, vocab]` and caches the `[batch_size, 1]` device id
    /// tensor for the next step.
    pub fn forward_greedy_batch(&mut self, tokens: &[&[u32]]) -> Result<Vec<u32>, OjasError> {
        let (logits, last) = self.run_batch(tokens)?;
        let next = self.eval.backend().argmax_rows(&logits)?;
        let host = readback::read_back(self.eval.backend(), &mut self.traffic, &next)?;
        self.eval.backend().sync()?;
        let ids = host.u32_slice()?;
        if ids.len() != self.kv.batch_size {
            return Err(OjasError::Shape {
                op: OP,
                detail: format!(
                    "argmax_rows returned {} ids for batch_size {}",
                    ids.len(),
                    self.kv.batch_size
                ),
            });
        }
        for &id in ids {
            check_token(OP, id, self.spec.vocab)?;
        }
        let ids = ids.to_vec();
        append(&mut self.kv, last);
        self.pending_batch = Some((ids.clone(), next.reshape(&[self.kv.batch_size, 1])?));
        Ok(ids)
    }

    /// Batched greedy continuation for `batch_size` equal-length prompts.
    pub fn greedy_decode_batch(
        &mut self,
        prompts: &[&[u32]],
        new_tokens: usize,
    ) -> Result<Vec<Vec<u32>>, OjasError> {
        decode::greedy_decode_batch(self, DECODE_OP, prompts, new_tokens)
    }

    /// Batched sampled continuation for `batch_size` equal-length prompts,
    /// updating [`Self::finished`] as sequences emit stop tokens.
    pub fn generate_batch(
        &mut self,
        prompts: &[&[u32]],
        cfg: &GenerateConfig,
    ) -> Result<Vec<Vec<u32>>, OjasError> {
        decode::generate_batch(self, DECODE_OP, prompts, cfg)
    }

    /// Greedy continuation. The prompt is one prefill call; every emitted
    /// token except the last is forwarded, so `prompt.len() + new_tokens -
    /// 1` positions must be free, checked before any forward. Each step is
    /// [`Self::forward_greedy`]: a 4-byte readback, and the id is fed back
    /// from the device. The ids equal [`crate::argmax_token`] over
    /// [`Self::forward`]'s logits.
    pub fn greedy_decode(
        &mut self,
        prompt: &[u32],
        new_tokens: usize,
    ) -> Result<Vec<u32>, OjasError> {
        decode::decode(
            self,
            DECODE_OP,
            prompt,
            new_tokens,
            &[],
            decode::Pick::Greedy,
        )
    }

    /// Sampled continuation of `prompt`, the same loop and sampler as
    /// [`crate::CpuGpt::generate`]. A setting that needs only the leaders
    /// (temperature 0, or a `top_k`) forwards through [`Self::forward_top`],
    /// so a step reads back `8k` bytes (`k` = 1 at temperature 0); otherwise
    /// through [`Self::forward`] and the `[vocab]` row.
    ///
    /// The prompt is forwarded from position [`Self::len`]. Each emitted
    /// token except the last is forwarded, so the cache must have room for
    /// `prompt.len() + max_new_tokens - 1` more positions (`prompt.len()`
    /// when `max_new_tokens` is 0), checked before any forward. The last
    /// returned token is not in the cache: to continue later, pass it as
    /// the first token of the next prompt.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        cfg: &GenerateConfig,
    ) -> Result<Vec<u32>, OjasError> {
        decode::generate(self, DECODE_OP, prompt, cfg)
    }

    /// Forward `tokens` from position [`Self::len`] and sample one next token
    /// with `cfg` and `rng`, using the same `Pick::next` path (device leader
    /// selection and pending device token reuse) as [`Self::generate`].
    ///
    /// Vocabulary bounds, `cfg`, and remaining cache capacity are validated
    /// before any forward so a failed call leaves [`Self::len`] and `rng`
    /// unchanged. The returned token is not yet in the cache; pass `&[token]`
    /// on the next call to advance one decode step.
    pub fn sample_step(
        &mut self,
        tokens: &[u32],
        cfg: &SamplingConfig,
        rng: &mut SplitMix64,
    ) -> Result<u32, OjasError> {
        decode::sample_step(self, STEP_OP, tokens, cfg, rng)
    }

    /// Forward `tokens` from position [`Self::len`] and return the greedy
    /// argmax token via [`Self::forward_greedy`], keeping the pending device
    /// token for the next call. Vocabulary bounds and remaining cache capacity
    /// are validated before any forward.
    pub fn greedy_step(&mut self, tokens: &[u32]) -> Result<u32, OjasError> {
        decode::step(self, STEP_OP, tokens, decode::Pick::Greedy)
    }
}

impl<B: Backend> Forward for DeviceDecoder<B> {
    fn room(&self) -> usize {
        self.remaining()
    }

    fn refusal(&self, needed: usize) -> OjasError {
        DeviceDecoder::refusal(self, needed)
    }

    fn vocab(&self) -> usize {
        self.spec.vocab
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Vec<f32>, OjasError> {
        DeviceDecoder::forward(self, tokens)
    }

    fn forward_greedy(&mut self, tokens: &[u32]) -> Result<u32, OjasError> {
        DeviceDecoder::forward_greedy(self, tokens)
    }

    fn forward_top(&mut self, tokens: &[u32], k: usize) -> Result<Vec<(u32, f32)>, OjasError> {
        DeviceDecoder::forward_top(self, tokens, k)
    }
}

impl<B: Backend> ForwardBatch for DeviceDecoder<B> {
    fn batch_size(&self) -> usize {
        self.kv.batch_size
    }

    fn room(&self) -> usize {
        self.remaining()
    }

    fn refusal(&self, needed: usize) -> OjasError {
        DeviceDecoder::refusal(self, needed)
    }

    fn vocab(&self) -> usize {
        self.spec.vocab
    }

    fn finished(&self) -> &[bool] {
        &self.finished
    }

    fn reset_finished(&mut self) {
        self.finished.fill(false);
    }

    fn mark_finished(&mut self, index: usize) {
        if let Some(slot) = self.finished.get_mut(index) {
            *slot = true;
        }
    }

    fn forward_batch(&mut self, tokens: &[&[u32]]) -> Result<Vec<Vec<f32>>, OjasError> {
        DeviceDecoder::forward_batch(self, tokens)
    }

    fn forward_greedy_batch(&mut self, tokens: &[&[u32]]) -> Result<Vec<u32>, OjasError> {
        DeviceDecoder::forward_greedy_batch(self, tokens)
    }
}
