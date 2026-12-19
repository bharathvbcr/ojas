//! Session-bound LoRA adapters: attach, toggle, save, detach, and forward
//! execution over [`Graph`] (both [`Eval`] and [`ojas_autograd::Tape`]).
//!
//! Adapters live on the session's device and are charged to the session's
//! [`ojas_core::Budget`]. Toggling an adapter off bypasses the low-rank branch
//! without freeing its tensors, enabling single-model DPO reference passes.

use std::path::Path;

use ojas_autograd::{Tape, Var};
use ojas_core::{AttentionOpts, Backend, BackendCore, BackendId, DType, OjasError, Tensor};
use ojas_data::CounterRng;
use ojas_io::{write_safetensors, StDtype, TensorOut};
use ojas_model::lora::{init_a, init_b, lora_linear, scale_constant, scaled_b, LoraConfig};
use ojas_model::{causal_attention, BlockParams, Eval, Graph, ModelParams, ModelSpec, Rope};

use crate::gate::Check;
use crate::load;
use crate::model::{on_model, Model};
use crate::session;
use crate::wire::{field, required, tag, Fields, Kind, Reader};

/// LoRA target bit: attention query projection (`q_proj`).
pub const LORA_TARGET_Q: u32 = 1 << 0;
/// LoRA target bit: attention key projection (`k_proj`).
pub const LORA_TARGET_K: u32 = 1 << 1;
/// LoRA target bit: attention value projection (`v_proj`).
pub const LORA_TARGET_V: u32 = 1 << 2;
/// LoRA target bit: attention output projection (`o_proj`).
pub const LORA_TARGET_O: u32 = 1 << 3;
/// LoRA target bit: SwiGLU gate projection (`ffn_gate`).
pub const LORA_TARGET_GATE: u32 = 1 << 4;
/// LoRA target bit: SwiGLU up projection (`ffn_up`).
pub const LORA_TARGET_UP: u32 = 1 << 5;
/// LoRA target bit: SwiGLU down projection (`ffn_down`).
pub const LORA_TARGET_DOWN: u32 = 1 << 6;
/// Default LoRA target mask: all four attention projections (`q, k, v, o`).
pub const LORA_TARGET_ATTN: u32 = LORA_TARGET_Q | LORA_TARGET_K | LORA_TARGET_V | LORA_TARGET_O;
/// Full LoRA target mask: all attention and FFN linear projections.
pub const LORA_TARGET_ALL: u32 =
    LORA_TARGET_ATTN | LORA_TARGET_GATE | LORA_TARGET_UP | LORA_TARGET_DOWN;

const SWAP_TIME_HEADS: [usize; 4] = [0, 2, 1, 3];

/// One LoRA adapter pair `(A, B)` resident on the session's device.
#[derive(Clone, Debug)]
pub struct LoraSiteTensors {
    /// Down-projection `[rank, in_features]`, f32.
    pub a: Tensor,
    /// Up-projection `[out_features, rank]`, f32.
    pub b: Tensor,
}

/// All optional LoRA sites for one transformer block.
#[derive(Clone, Debug)]
pub struct LayerLora {
    /// Adapter on `q_proj`.
    pub q: Option<LoraSiteTensors>,
    /// Adapter on `k_proj`.
    pub k: Option<LoraSiteTensors>,
    /// Adapter on `v_proj`.
    pub v: Option<LoraSiteTensors>,
    /// Adapter on `o_proj`.
    pub o: Option<LoraSiteTensors>,
    /// Adapter on `ffn_gate`.
    pub ffn_gate: Option<LoraSiteTensors>,
    /// Adapter on `ffn_up`.
    pub ffn_up: Option<LoraSiteTensors>,
    /// Adapter on `ffn_down`.
    pub ffn_down: Option<LoraSiteTensors>,
}

/// Active LoRA state attached to a session.
#[derive(Clone, Debug)]
pub struct LoraState {
    /// Rank, alpha, and dropout configuration.
    pub config: LoraConfig,
    /// Bitmask of targeted projections (`LORA_TARGET_*`).
    pub targets: u32,
    /// Whether the adapter is currently active in forward passes.
    pub enabled: bool,
    /// Per-layer adapters, length `spec.n_layer`.
    pub layers: Vec<LayerLora>,
}

fn init_site<B: Backend>(
    backend: &B,
    config: &LoraConfig,
    in_features: usize,
    out_features: usize,
    rng: &mut CounterRng,
) -> Result<LoraSiteTensors, OjasError> {
    config.check_shape(in_features, out_features)?;
    let budget = backend.budget().clone();
    let a_host = init_a(config, in_features, rng, &budget)?;
    let b_host = init_b(config, out_features, &budget)?;
    let a = if backend.id() == BackendId::Cpu {
        a_host
    } else {
        backend.upload(&a_host)?
    };
    let b = if backend.id() == BackendId::Cpu {
        b_host
    } else {
        backend.upload(&b_host)?
    };
    Ok(LoraSiteTensors { a, b })
}

impl LoraState {
    /// Allocate and initialize fresh LoRA tensors on `backend` for `spec`.
    pub fn init_on<B: Backend>(
        backend: &B,
        spec: &ModelSpec,
        config: LoraConfig,
        targets: u32,
        seed: u64,
    ) -> Result<Self, OjasError> {
        if targets == 0 || (targets & !LORA_TARGET_ALL) != 0 {
            return Err(OjasError::OutOfRange {
                op: "lora_attach",
                detail: format!("invalid lora_targets mask {targets:#x}"),
            });
        }
        let mut rng = CounterRng::new(seed);
        let mut layers = Vec::with_capacity(spec.n_layer);
        let d = spec.n_embd;
        let q_w = spec.q_width();
        let kv_w = spec.kv_width();
        let h = spec.hidden;

        for _ in 0..spec.n_layer {
            let mut maybe =
                |bit: u32, inn: usize, out: usize| -> Result<Option<LoraSiteTensors>, OjasError> {
                    if (targets & bit) != 0 {
                        Ok(Some(init_site(backend, &config, inn, out, &mut rng)?))
                    } else {
                        Ok(None)
                    }
                };
            layers.push(LayerLora {
                q: maybe(LORA_TARGET_Q, d, q_w)?,
                k: maybe(LORA_TARGET_K, d, kv_w)?,
                v: maybe(LORA_TARGET_V, d, kv_w)?,
                o: maybe(LORA_TARGET_O, q_w, d)?,
                ffn_gate: maybe(LORA_TARGET_GATE, d, h)?,
                ffn_up: maybe(LORA_TARGET_UP, d, h)?,
                ffn_down: maybe(LORA_TARGET_DOWN, h, d)?,
            });
        }
        Ok(Self {
            config,
            targets,
            enabled: true,
            layers,
        })
    }

    /// Number of LoRA tensors (`2 * active_sites`).
    pub fn tensor_count(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                let sites = usize::from(l.q.is_some())
                    + usize::from(l.k.is_some())
                    + usize::from(l.v.is_some())
                    + usize::from(l.o.is_some())
                    + usize::from(l.ffn_gate.is_some())
                    + usize::from(l.ffn_up.is_some())
                    + usize::from(l.ffn_down.is_some());
                sites * 2
            })
            .sum()
    }

    /// Mutable references to all LoRA tensors in canonical order for in-place optimizer steps.
    pub fn all_tensors_mut(&mut self) -> Vec<&mut Tensor> {
        let mut out = Vec::with_capacity(self.tensor_count());
        for l in &mut self.layers {
            for site in [
                &mut l.q,
                &mut l.k,
                &mut l.v,
                &mut l.o,
                &mut l.ffn_gate,
                &mut l.ffn_up,
                &mut l.ffn_down,
            ]
            .into_iter()
            .flatten()
            {
                out.push(&mut site.a);
                out.push(&mut site.b);
            }
        }
        out
    }

    /// Cloned LoRA tensors in canonical order `(layer 0..n_layer, q, k, v, o, gate, up, down, a then b)`.
    pub fn all_tensors(&self) -> Vec<Tensor> {
        let mut out = Vec::with_capacity(self.tensor_count());
        for l in &self.layers {
            for site in [&l.q, &l.k, &l.v, &l.o, &l.ffn_gate, &l.ffn_up, &l.ffn_down]
                .into_iter()
                .flatten()
            {
                out.push(site.a.clone());
                out.push(site.b.clone());
            }
        }
        out
    }

    /// Replace all LoRA tensors in canonical order (used after an optimizer step).
    pub fn replace_tensors(&mut self, tensors: Vec<Tensor>) -> Result<(), OjasError> {
        if tensors.len() != self.tensor_count() {
            return Err(OjasError::Shape {
                op: "lora",
                detail: format!(
                    "expected {} lora tensors, got {}",
                    self.tensor_count(),
                    tensors.len()
                ),
            });
        }
        let mut iter = tensors.into_iter();
        for l in &mut self.layers {
            for site in [
                &mut l.q,
                &mut l.k,
                &mut l.v,
                &mut l.o,
                &mut l.ffn_gate,
                &mut l.ffn_up,
                &mut l.ffn_down,
            ]
            .into_iter()
            .flatten()
            {
                site.a = iter.next().ok_or_else(|| OjasError::Shape {
                    op: "lora",
                    detail: "missing lora A tensor".into(),
                })?;
                site.b = iter.next().ok_or_else(|| OjasError::Shape {
                    op: "lora",
                    detail: "missing lora B tensor".into(),
                })?;
            }
        }
        Ok(())
    }

    /// Named LoRA tensors in canonical safetensors key order.
    pub fn named_tensors(&self) -> Vec<(String, &Tensor)> {
        let mut out = Vec::with_capacity(self.tensor_count());
        for (idx, l) in self.layers.iter().enumerate() {
            let entries: [(&str, Option<&LoraSiteTensors>); 7] = [
                ("q_proj", l.q.as_ref()),
                ("k_proj", l.k.as_ref()),
                ("v_proj", l.v.as_ref()),
                ("o_proj", l.o.as_ref()),
                ("ffn_gate", l.ffn_gate.as_ref()),
                ("ffn_up", l.ffn_up.as_ref()),
                ("ffn_down", l.ffn_down.as_ref()),
            ];
            for (proj, site) in entries {
                if let Some(s) = site {
                    out.push((format!("blocks.{idx}.{proj}.lora_a"), &s.a));
                    out.push((format!("blocks.{idx}.{proj}.lora_b"), &s.b));
                }
            }
        }
        out
    }

    /// Return `base_flat` with active LoRA deltas folded in (`W + (alpha/r) B A`).
    /// When disabled or `alpha == 0`, returns `base_flat` unchanged.
    pub fn merged_params<B: Backend>(
        &self,
        backend: &B,
        spec: &ModelSpec,
        base_flat: Vec<Tensor>,
    ) -> Result<Vec<Tensor>, OjasError> {
        if !self.enabled || self.config.alpha() == 0.0 {
            return Ok(base_flat);
        }
        let mut params = ModelParams::from_flat(spec, base_flat)?;
        let scale = self.config.scaling();
        for (block, lora) in params.blocks.iter_mut().zip(self.layers.iter()) {
            if let Some(s) = &lora.q {
                block.q_proj = merge_one(backend, &block.q_proj, s, scale)?;
            }
            if let Some(s) = &lora.k {
                block.k_proj = merge_one(backend, &block.k_proj, s, scale)?;
            }
            if let Some(s) = &lora.v {
                block.v_proj = merge_one(backend, &block.v_proj, s, scale)?;
            }
            if let Some(s) = &lora.o {
                block.o_proj = merge_one(backend, &block.o_proj, s, scale)?;
            }
            if let Some(s) = &lora.ffn_gate {
                block.ffn_gate = merge_one(backend, &block.ffn_gate, s, scale)?;
            }
            if let Some(s) = &lora.ffn_up {
                block.ffn_up = merge_one(backend, &block.ffn_up, s, scale)?;
            }
            if let Some(s) = &lora.ffn_down {
                block.ffn_down = merge_one(backend, &block.ffn_down, s, scale)?;
            }
        }
        Ok(params.into_flat())
    }
}

/// Fold `W + scale * (B @ A)` into a single weight tensor on `backend`.
fn merge_one<B: Backend>(
    backend: &B,
    weight: &Tensor,
    site: &LoraSiteTensors,
    scale: f32,
) -> Result<Tensor, OjasError> {
    let budget = backend.budget().clone();
    let &[out, inn] = weight.shape() else {
        return Err(OjasError::Shape {
            op: "lora::merge",
            detail: format!("weight {:?} is not 2D", weight.shape()),
        });
    };
    let rank = site.a.shape()[0];
    let a_host = match site.a.device() {
        Some(_) => backend.download(&site.a)?,
        None => site.a.clone(),
    };
    let a_vals = a_host.to_f32_vec()?;
    let mut at = vec![0.0f32; inn * rank];
    for k in 0..rank {
        for j in 0..inn {
            at[j * rank + k] = a_vals[k * inn + j];
        }
    }
    let at_host = Tensor::from_f32(&at, &[inn, rank], &budget)?;
    let at_dev = if backend.id() == BackendId::Cpu {
        at_host
    } else {
        backend.upload(&at_host)?
    };
    let delta_dev = backend.linear_forward(&site.b, &at_dev)?;
    let delta_host = match delta_dev.device() {
        Some(_) => backend.download(&delta_dev)?,
        None => delta_dev,
    };
    let w_host = match weight.device() {
        Some(_) => backend.download(weight)?,
        None => weight.clone(),
    };
    let w_vals = w_host.to_f32_vec()?;
    let d_vals = delta_host.f32_slice()?;
    let mut merged = Vec::with_capacity(out * inn);
    for (&wv, &dv) in w_vals.iter().zip(d_vals.iter()) {
        let v = wv + scale * dv;
        if !v.is_finite() {
            return Err(OjasError::NonFinite { op: "lora::merge" });
        }
        merged.push(v);
    }
    let merged_host = Tensor::from_f32(&merged, &[out, inn], &budget)?;
    if backend.id() == BackendId::Cpu {
        Ok(merged_host)
    } else {
        backend.upload(&merged_host)
    }
}

/// Apply a linear projection with an optional LoRA adapter over any [`Graph`].
fn proj_with_lora<G: Graph>(
    g: &mut G,
    x: &G::V,
    w: &G::V,
    site: Option<(&G::V, &G::V)>,
    scale: f32,
    budget: &ojas_core::Budget,
) -> Result<G::V, OjasError> {
    match site {
        Some((a, b)) => {
            let b_shape = g.tensor(b)?.shape().to_vec();
            let scale_const = if scale == 1.0 {
                None
            } else {
                Some(scale_constant(g, &b_shape, scale, budget)?)
            };
            let b_eff = scaled_b(g, b, scale, scale_const.as_ref())?;
            lora_linear(g, x, w, a, &b_eff, None)
        }
        None => g.linear(x, w),
    }
}

/// One nanolab block with optional per-projection LoRA and a caller-supplied
/// attention function.
#[allow(clippy::too_many_arguments)]
fn block_with_lora<G: Graph>(
    g: &mut G,
    spec: &ModelSpec,
    p: &BlockParams<G::V>,
    lora: Option<&LayerLoraVars<G::V>>,
    scale: f32,
    budget: &ojas_core::Budget,
    x: &G::V,
    v0: Option<&G::V>,
    rope: &Rope,
    batch: usize,
    attn: impl FnOnce(&mut G, &G::V, &G::V, &G::V) -> Result<G::V, OjasError>,
) -> Result<(G::V, G::V), OjasError> {
    let (t, dh) = (rope.len(), spec.head_dim);
    let (nh, nkv) = (spec.n_head, spec.n_kv_head);

    let h = g.rms_norm(x, &p.norm1, spec.eps())?;
    let q = proj_with_lora(
        g,
        &h,
        &p.q_proj,
        lora.and_then(|l| l.q.as_ref()).map(|(a, b)| (a, b)),
        scale,
        budget,
    )?;
    let q = g.reshape(&q, &[batch, t, nh, dh])?;
    let k = proj_with_lora(
        g,
        &h,
        &p.k_proj,
        lora.and_then(|l| l.k.as_ref()).map(|(a, b)| (a, b)),
        scale,
        budget,
    )?;
    let k = g.reshape(&k, &[batch, t, nkv, dh])?;
    let v = proj_with_lora(
        g,
        &h,
        &p.v_proj,
        lora.and_then(|l| l.v.as_ref()).map(|(a, b)| (a, b)),
        scale,
        budget,
    )?;
    let raw_v = g.reshape(&v, &[batch, t, nkv, dh])?;

    let (q, k) = if spec.qk_norm {
        let qn = p.q_norm.as_ref().ok_or_else(|| OjasError::Shape {
            op: "block_with_lora",
            detail: "spec.qk_norm is true but q_norm parameter is missing".into(),
        })?;
        let kn = p.k_norm.as_ref().ok_or_else(|| OjasError::Shape {
            op: "block_with_lora",
            detail: "spec.qk_norm is true but k_norm parameter is missing".into(),
        })?;
        (
            g.rms_norm(&q, qn, spec.eps())?,
            g.rms_norm(&k, kn, spec.eps())?,
        )
    } else {
        (q, k)
    };
    let q = g.rope(&q, &rope.cos, &rope.sin)?;
    let k = g.rope(&k, &rope.cos, &rope.sin)?;

    let v = if spec.value_residual {
        match v0 {
            Some(v0) => {
                let vr = p.vr_lambda.as_ref().ok_or_else(|| OjasError::Shape {
                    op: "block_with_lora",
                    detail: "spec.value_residual is true but vr_lambda parameter is missing".into(),
                })?;
                g.vres(&raw_v, v0, vr)?
            }
            None => raw_v.clone(),
        }
    } else {
        raw_v.clone()
    };

    let y = attn(g, &q, &k, &v)?;
    let y = if spec.gated_attention {
        let gw = p.gate_w.as_ref().ok_or_else(|| OjasError::Shape {
            op: "block_with_lora",
            detail: "spec.gated_attention is true but gate_w parameter is missing".into(),
        })?;
        let gb = p.gate_b.as_ref().ok_or_else(|| OjasError::Shape {
            op: "block_with_lora",
            detail: "spec.gated_attention is true but gate_b parameter is missing".into(),
        })?;
        g.gate(&h, gw, gb, &y)?
    } else {
        y
    };
    let y = g.reshape(&y, &[batch, t, spec.q_width()])?;
    let o = proj_with_lora(
        g,
        &y,
        &p.o_proj,
        lora.and_then(|l| l.o.as_ref()).map(|(a, b)| (a, b)),
        scale,
        budget,
    )?;
    let x = g.add(x, &o)?;

    let h2 = g.rms_norm(&x, &p.norm2, spec.eps())?;
    let a = proj_with_lora(
        g,
        &h2,
        &p.ffn_gate,
        lora.and_then(|l| l.ffn_gate.as_ref()).map(|(a, b)| (a, b)),
        scale,
        budget,
    )?;
    let a = g.silu(&a)?;
    let u = proj_with_lora(
        g,
        &h2,
        &p.ffn_up,
        lora.and_then(|l| l.ffn_up.as_ref()).map(|(a, b)| (a, b)),
        scale,
        budget,
    )?;
    let m = g.mul(&a, &u)?;
    let down = proj_with_lora(
        g,
        &m,
        &p.ffn_down,
        lora.and_then(|l| l.ffn_down.as_ref()).map(|(a, b)| (a, b)),
        scale,
        budget,
    )?;
    let x = g.add(&x, &down)?;
    Ok((x, raw_v))
}

struct LayerLoraVars<V> {
    q: Option<(V, V)>,
    k: Option<(V, V)>,
    v: Option<(V, V)>,
    o: Option<(V, V)>,
    ffn_gate: Option<(V, V)>,
    ffn_up: Option<(V, V)>,
    ffn_down: Option<(V, V)>,
}

type BoundSite<V> = Option<(V, V)>;
type BoundLora<V> = (Vec<LayerLoraVars<V>>, Vec<V>);

fn bind_lora<G: Graph>(
    g: &mut G,
    lora: &LoraState,
    trainable: bool,
) -> Result<BoundLora<G::V>, OjasError> {
    let mut layers = Vec::with_capacity(lora.layers.len());
    let mut leaves = Vec::new();
    let mut bind_one =
        |g: &mut G, site: &Option<LoraSiteTensors>| -> Result<BoundSite<G::V>, OjasError> {
            let Some(s) = site else {
                return Ok(None);
            };
            let (a, b) = if trainable {
                (g.param(&s.a)?, g.param(&s.b)?)
            } else {
                (g.frozen(&s.a)?, g.frozen(&s.b)?)
            };
            leaves.push(a.clone());
            leaves.push(b.clone());
            Ok(Some((a, b)))
        };
    for l in &lora.layers {
        layers.push(LayerLoraVars {
            q: bind_one(g, &l.q)?,
            k: bind_one(g, &l.k)?,
            v: bind_one(g, &l.v)?,
            o: bind_one(g, &l.o)?,
            ffn_gate: bind_one(g, &l.ffn_gate)?,
            ffn_up: bind_one(g, &l.ffn_up)?,
            ffn_down: bind_one(g, &l.ffn_down)?,
        });
    }
    Ok((layers, leaves))
}

/// Eager forward pass returning `[batch, seq, vocab]` logits on `backend`,
/// honoring active LoRA adapters and an optional 4D additive `attn_bias`.
pub fn forward_logits_eval<B: Backend + Clone>(
    backend: B,
    spec: &ModelSpec,
    base_flat: &[Tensor],
    lora: Option<&LoraState>,
    ids: &Tensor,
    attn_bias: Option<&Tensor>,
) -> Result<Tensor, OjasError> {
    spec.validate()?;
    let &[batch, seq] = ids.shape() else {
        return Err(OjasError::Shape {
            op: "score",
            detail: format!("ids {:?} must be [batch, seq]", ids.shape()),
        });
    };
    if batch == 0 || seq == 0 || seq > spec.max_seq {
        return Err(OjasError::Shape {
            op: "score",
            detail: format!(
                "invalid sequence shape [{batch}, {seq}] for max_seq {}",
                spec.max_seq
            ),
        });
    }
    let budget = backend.budget().clone();
    let rope = Rope::new_on(spec, seq, &backend)?;
    let active_lora = lora.filter(|l| l.enabled && l.config.alpha() != 0.0);
    let scale = active_lora.map_or(1.0, |l| l.config.scaling());
    let mut g = Eval::new(backend.clone());
    let flat_v: Vec<Tensor> = base_flat
        .iter()
        .map(|t| g.frozen(t))
        .collect::<Result<_, _>>()?;
    let params = ModelParams::from_flat(spec, flat_v)?;
    let lora_vars = match active_lora {
        Some(l) => Some(bind_lora(&mut g, l, false)?.0),
        None => None,
    };
    let bias_dev = match attn_bias {
        Some(b) if backend.id() != BackendId::Cpu && b.device().is_none() => {
            Some(backend.upload(b)?)
        }
        Some(b) => Some(b.clone()),
        None => None,
    };
    let window = spec.attention_window();

    let mut x = g.embedding(&params.tok_emb, ids)?;
    let mut v0: Option<Tensor> = None;
    for (idx, p) in params.blocks.iter().enumerate() {
        let layer_lora = lora_vars.as_ref().map(|v| &v[idx]);
        let (next, raw_v) = block_with_lora(
            &mut g,
            spec,
            p,
            layer_lora,
            scale,
            &budget,
            &x,
            v0.as_ref(),
            &rope,
            batch,
            |g, q, k, v| match bias_dev.as_ref() {
                Some(bias) => {
                    let qh = g.permute(q, &SWAP_TIME_HEADS)?;
                    let kh = g.permute(k, &SWAP_TIME_HEADS)?;
                    let vh = g.permute(v, &SWAP_TIME_HEADS)?;
                    let opts = AttentionOpts {
                        causal: false,
                        bias: Some(bias),
                        window,
                        ..Default::default()
                    };
                    let y = backend.attention_forward(&qh, &kh, &vh, opts)?;
                    g.permute(&y, &SWAP_TIME_HEADS)
                }
                None => causal_attention(g, q, k, v, window),
            },
        )?;
        if v0.is_none() {
            v0 = Some(raw_v);
        }
        x = next;
    }
    let h = g.rms_norm(&x, &params.norm_f, spec.eps())?;
    g.linear(&h, params.head())
}

/// Differentiable forward pass on `tape` returning `(logits_var, trainable_vars)`.
///
/// When `lora` is `Some(l)` and `l.enabled`, base weights are frozen leaves and
/// `trainable_vars` are the LoRA `(A, B)` leaves in canonical order. Otherwise
/// base weights are trainable leaves in `param_table` order.
pub fn forward_logits_tape<B: Backend + Clone>(
    tape: &mut Tape<B>,
    spec: &ModelSpec,
    base_flat: &[Tensor],
    lora: Option<&LoraState>,
    ids: &Tensor,
) -> Result<(Var, Vec<Var>), OjasError> {
    spec.validate_for_training()?;
    let &[batch, seq] = ids.shape() else {
        return Err(OjasError::Shape {
            op: "train",
            detail: format!("ids {:?} must be [batch, seq]", ids.shape()),
        });
    };
    if batch == 0 || seq == 0 || seq > spec.max_seq {
        return Err(OjasError::Shape {
            op: "train",
            detail: format!(
                "invalid sequence shape [{batch}, {seq}] for max_seq {}",
                spec.max_seq
            ),
        });
    }
    let budget = tape.backend().budget().clone();
    let rope = Rope::new_on(spec, seq, tape.backend())?;
    let active_lora = lora.filter(|l| l.enabled);
    let scale = active_lora.map_or(1.0, |l| l.config.scaling());
    let freeze_base = active_lora.is_some();

    let flat_v: Vec<Var> = base_flat
        .iter()
        .map(|t| {
            if freeze_base {
                tape.frozen(t)
            } else {
                tape.param(t)
            }
        })
        .collect::<Result<_, _>>()?;
    let (lora_vars, trainable) = match active_lora {
        Some(l) => {
            let (lv, leaves) = bind_lora(tape, l, true)?;
            (Some(lv), leaves)
        }
        None => (None, flat_v.clone()),
    };
    let params = ModelParams::from_flat(spec, flat_v)?;
    let window = spec.attention_window();

    let mut x = Graph::embedding(tape, &params.tok_emb, ids)?;
    let mut v0: Option<Var> = None;
    for (idx, p) in params.blocks.iter().enumerate() {
        let layer_lora = lora_vars.as_ref().map(|v| &v[idx]);
        let (next, raw_v) = block_with_lora(
            tape,
            spec,
            p,
            layer_lora,
            scale,
            &budget,
            &x,
            v0.as_ref(),
            &rope,
            batch,
            |g, q, k, v| causal_attention(g, q, k, v, window),
        )?;
        if v0.is_none() {
            v0 = Some(raw_v);
        }
        x = next;
    }
    let h = Graph::rms_norm(tape, &x, &params.norm_f, spec.eps())?;
    let logits = Graph::linear(tape, &h, params.head())?;
    Ok((logits, trainable))
}

/// `OP_LORA_ATTACH`: `id: u64`, then `{lora_rank, lora_alpha, lora_dropout?,
/// lora_targets?, seed?}`. Returns the count of attached LoRA tensors (`u32`).
pub fn attach_request(bytes: &[u8], mut check: Check) -> Result<u32, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let f = Fields::read(
        &mut r,
        &[
            field(tag::LORA_RANK, Kind::U32),
            field(tag::LORA_ALPHA, Kind::F32),
            field(tag::LORA_DROPOUT, Kind::F32),
            field(tag::LORA_TARGETS, Kind::U32),
            field(tag::SEED, Kind::U64),
        ],
    )?;
    r.finish()?;
    let rank = usize::try_from(required(f.u32(tag::LORA_RANK), tag::LORA_RANK)?)
        .map_err(|_| "lora_attach: rank exceeds usize".to_string())?;
    let alpha = required(f.f32(tag::LORA_ALPHA), tag::LORA_ALPHA)?;
    let dropout = f.f32(tag::LORA_DROPOUT).unwrap_or(0.0);
    let targets = f.u32(tag::LORA_TARGETS).unwrap_or(LORA_TARGET_ATTN);
    let seed = f.u64(tag::SEED).unwrap_or(0);
    let config = LoraConfig::new(rank, alpha, dropout)
        .map_err(|e| crate::ojas_error("lora_attach", &e.into()))?;

    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    if state.lora.is_some() {
        return Err(
            "lora_attach: this model already has a LoRA adapter attached; detach it first"
                .to_string(),
        );
    }
    let armed = state.slot.arm(check);
    let lora = on_model!(&state.engine, m => {
        let res = LoraState::init_on(&m.backend, &m.spec, config, targets, seed)
            .map_err(|e| armed.report("lora_attach", &e));
        m.finished("lora_attach", &armed, res)
    })?;
    let count = u32::try_from(lora.tensor_count())
        .map_err(|_| "lora_attach: tensor count exceeds u32".to_string())?;
    if state.decoder.take().is_some() {
        state.decoder_invalidated = true;
    }
    on_model!(&mut state.engine, m => {
        m.sample_pool = None;
        m.sample_pool_step = None;
    });
    state.lora = Some(lora);
    Ok(count)
}

/// `OP_LORA_TOGGLE`: `id: u64, enabled: u8` (`0` = off, `1` = on). Returns the
/// new enabled state (`u8`).
pub fn toggle_request(bytes: &[u8], mut check: Check) -> Result<u8, String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let flag = r.bytes(1)?[0];
    r.finish()?;
    let enabled = match flag {
        0 => false,
        1 => true,
        other => {
            return Err(format!(
                "lora_toggle: shape: enabled must be 0 or 1, got {other}"
            ));
        }
    };
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let Some(lora) = state.lora.as_mut() else {
        return Err("lora_toggle: no LoRA adapter is attached to this model".to_string());
    };
    let changed = lora.enabled != enabled;
    lora.enabled = enabled;
    if changed {
        if state.decoder.take().is_some() {
            state.decoder_invalidated = true;
        }
        on_model!(&mut state.engine, m => {
            m.sample_pool = None;
            m.sample_pool_step = None;
        });
    }
    Ok(u8::from(enabled))
}

/// Resolve a new or existing safetensors file path under `root`, rejecting `..`,
/// absolute paths, and symlink escapes.
fn resolve_save_file(root: &Path, raw: &str) -> Result<std::path::PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("lora_save: path is empty or contains NUL".to_string());
    }
    let rel = Path::new(raw);
    if rel.is_absolute() {
        return Err("lora_save: path must be relative".to_string());
    }
    let file_name = rel
        .file_name()
        .ok_or_else(|| "lora_save: path must name a file".to_string())?;
    let parent_rel = rel.parent().unwrap_or_else(|| Path::new(""));
    let parent_dir = if parent_rel.as_os_str().is_empty() {
        root.canonicalize()
            .map_err(|e| format!("lora_save: model root: {e}"))?
    } else {
        let p_str = parent_rel
            .to_str()
            .ok_or_else(|| "lora_save: path is not utf-8".to_string())?;
        load::resolve_dir_under_root(root, p_str, true)?
    };
    if let Some(s) = file_name.to_str() {
        if s == "." || s == ".." {
            return Err("lora_save: path must not contain ..".to_string());
        }
    }
    let full = parent_dir.join(file_name);
    if let Ok(meta) = full.symlink_metadata() {
        if meta.file_type().is_symlink() || meta.is_dir() {
            return Err(format!(
                "lora_save: target is a directory or symlink: {}",
                full.display()
            ));
        }
    }
    Ok(full)
}

/// `OP_LORA_SAVE`: `id: u64`, then relative output file path under model root.
pub fn save_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    let raw = r.rest_str()?;
    let target = resolve_save_file(&session::root()?, raw)?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    let Some(lora) = state.lora.as_ref() else {
        return Err("lora_save: no LoRA adapter is attached to this model".to_string());
    };
    let named = lora.named_tensors();
    let rank_s = lora.config.rank().to_string();
    let alpha_s = lora.config.alpha().to_string();
    let dropout_s = lora.config.dropout().to_string();
    let targets_s = lora.targets.to_string();
    let enabled_s = if lora.enabled { "true" } else { "false" };

    // Download all LoRA tensors to host, polling cancel before each tensor.
    let check = std::sync::Arc::new(std::sync::Mutex::new(check));
    let armed = state.slot.arm({
        let check = std::sync::Arc::clone(&check);
        Box::new(move || (check.lock().unwrap_or_else(|e| e.into_inner()))())
    });
    let poll = move || (check.lock().unwrap_or_else(|e| e.into_inner()))();
    let mut host_entries: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(named.len());
    for (name, tensor) in named {
        poll()?;
        let host = on_model!(&state.engine, m => {
            let res = match tensor.device() {
                Some(_) => m.backend.download(tensor),
                None => Ok(tensor.clone()),
            }
            .map_err(|e| armed.report("lora_save", &e));
            m.finished("lora_save", &armed, res)
        })?;
        let shape: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
        if host.dtype() != DType::F32 {
            return Err("lora_save: LoRA tensors must be f32".to_string());
        }
        let vals = host
            .f32_slice()
            .map_err(|e| crate::ojas_error("lora_save", &e))?;
        let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        host_entries.push((name, shape, raw_bytes));
    }
    poll()?;
    let items: Vec<TensorOut<'_>> = host_entries
        .iter()
        .map(|(name, shape, data)| TensorOut {
            name: name.as_str(),
            dtype: StDtype::F32,
            shape: shape.as_slice(),
            data: data.as_slice(),
        })
        .collect();
    let meta = [
        ("format", "ojas_lora_v1"),
        ("rank", rank_s.as_str()),
        ("alpha", alpha_s.as_str()),
        ("dropout", dropout_s.as_str()),
        ("targets", targets_s.as_str()),
        ("enabled", enabled_s),
    ];
    write_safetensors(&target, &items, &meta)
        .map_err(|e| format!("lora_save: {}: {}", target.display(), e))
}

/// `OP_LORA_DETACH`: `id: u64`. Releases the attached LoRA adapter and returns
/// its memory back to the session budget.
pub fn detach_request(bytes: &[u8], mut check: Check) -> Result<(), String> {
    check()?;
    let mut r = Reader::new(bytes);
    let id = r.u64()?;
    r.finish()?;
    let session = session::require(id)?;
    let mut guard = session.lock_state()?;
    let state = &mut *guard;
    if state.lora.take().is_none() {
        return Err("lora_detach: no LoRA adapter is attached to this model".to_string());
    }
    if state.decoder.take().is_some() {
        state.decoder_invalidated = true;
    }
    on_model!(&mut state.engine, m => {
        m.sample_pool = None;
        m.sample_pool_step = None;
    });
    Ok(())
}

/// Helper to build a [`Model`] forward with active LoRA merged for `DeviceDecoder`.
pub(crate) fn effective_params<B: Backend + Clone>(
    m: &Model<B>,
    lora: Option<&LoraState>,
) -> Result<Vec<Tensor>, OjasError> {
    let base = m.params()?;
    match lora {
        Some(l) if l.enabled && l.config.alpha() != 0.0 => {
            l.merged_params(&m.backend, &m.spec, base)
        }
        _ => Ok(base),
    }
}
