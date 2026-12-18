//! Qwen 3 pure dense forward pass over [`Graph`].
//!
//! Each decoder layer follows `transformers`' `Qwen3DecoderLayer`:
//! 1. `h = rms_norm(x, input_norm, eps)` (plain weight `w`, not `1 + w`).
//! 2. Ungated `q = linear(h, wq)`, `k = linear(h, wk)`, `v = linear(h, wv)`,
//!    viewed as `[B, T, H, D]`.
//! 3. Per-head RMSNorm on `q` and `k` (`q_norm`, `k_norm` of shape `[D]`).
//! 4. Full half-split RoPE on `q` and `k` over all `head_dim` dimensions.
//! 5. Causal grouped-query SDPA, output projection `wo`, residual add.
//! 6. `h2 = rms_norm(x, post_norm, eps)`, SwiGLU `down(silu(gate(h2)) * up(h2))`,
//!    residual add.
//!
//! After the final `rms_norm(x, norm, eps)`, logits and cross-entropy use
//! `lm_head` when untied (`!spec.tie_word_embeddings`) or `embed` when tied.

use ojas_core::{pow_f64, sin_cos_f64, Budget, CeChunk, DType, OjasError, Tensor};

use crate::block::ActivationCheckpoint;
use crate::graph::Graph;
use crate::qwen3::params::{Qwen3AttnParams, Qwen3LayerParams, Qwen3Params};
use crate::qwen3::spec::Qwen3Spec;

/// `[B, T, H, D]` <-> `[B, H, T, D]`.
const SWAP_TIME_HEADS: [usize; 4] = [0, 2, 1, 3];

/// Full-dimension half-split RoPE tables (`[len, head_dim]`) for Qwen 3 dense.
#[derive(Clone, Debug)]
pub struct Qwen3Tables {
    /// Cosine table `[len, head_dim]`.
    pub cos: Tensor,
    /// Sine table `[len, head_dim]`.
    pub sin: Tensor,
}

impl Qwen3Tables {
    /// Build full RoPE tables for positions `0..len` matching
    /// `Qwen3RotaryEmbedding` (`inv_i = theta^(-2i / head_dim)`,
    /// `emb = cat(freqs, freqs)`).
    pub fn new(spec: &Qwen3Spec, len: usize, budget: &Budget) -> Result<Self, OjasError> {
        spec.validate()?;
        if len == 0 {
            return Err(OjasError::Shape {
                op: "Qwen3Tables::new",
                detail: "sequence length must be positive".into(),
            });
        }
        let dim = spec.head_dim;
        let half = dim / 2;
        let _ = len.checked_mul(dim).ok_or_else(|| OjasError::OutOfRange {
            op: "Qwen3Tables::new",
            detail: "RoPE table size overflows".into(),
        })?;
        let mut cos_t = Tensor::zeros(&[len, dim], DType::F32, budget)?;
        let mut sin_t = Tensor::zeros(&[len, dim], DType::F32, budget)?;
        {
            let cos = cos_t.f32_slice_mut()?;
            let sin = sin_t.f32_slice_mut()?;
            for row in 0..len {
                let pos = row as f64;
                for i in 0..half {
                    let inv = pow_f64(spec.rope_theta, -((2 * i) as f64) / dim as f64);
                    let (s, c) = sin_cos_f64(pos * inv);
                    let at = row * dim;
                    cos[at + i] = c as f32;
                    cos[at + half + i] = c as f32;
                    sin[at + i] = s as f32;
                    sin[at + half + i] = s as f32;
                }
            }
        }
        Ok(Self {
            cos: cos_t,
            sin: sin_t,
        })
    }
}

/// Bind all Qwen 3 dense parameters as trainable leaves on `g`.
pub fn bind<G: Graph>(
    g: &mut G,
    params: &Qwen3Params<Tensor>,
) -> Result<Qwen3Params<G::V>, OjasError> {
    bind_with(g, params, false)
}

/// Bind all Qwen 3 dense parameters as frozen leaves on `g`.
pub fn bind_frozen<G: Graph>(
    g: &mut G,
    params: &Qwen3Params<Tensor>,
) -> Result<Qwen3Params<G::V>, OjasError> {
    bind_with(g, params, true)
}

fn bind_with<G: Graph>(
    g: &mut G,
    params: &Qwen3Params<Tensor>,
    frozen: bool,
) -> Result<Qwen3Params<G::V>, OjasError> {
    let mut leaf = |t: &Tensor| {
        if frozen {
            g.frozen(t)
        } else {
            g.param(t)
        }
    };
    let embed = leaf(&params.embed)?;
    let mut layers = Vec::with_capacity(params.layers.len());
    for l in &params.layers {
        layers.push(Qwen3LayerParams {
            input_norm: leaf(&l.input_norm)?,
            attn: Qwen3AttnParams {
                wq: leaf(&l.attn.wq)?,
                wk: leaf(&l.attn.wk)?,
                wv: leaf(&l.attn.wv)?,
                wo: leaf(&l.attn.wo)?,
                q_norm: leaf(&l.attn.q_norm)?,
                k_norm: leaf(&l.attn.k_norm)?,
            },
            post_norm: leaf(&l.post_norm)?,
            gate: leaf(&l.gate)?,
            up: leaf(&l.up)?,
            down: leaf(&l.down)?,
        });
    }
    let norm = leaf(&params.norm)?;
    let lm_head = match &params.lm_head {
        Some(w) => Some(leaf(w)?),
        None => None,
    };
    Ok(Qwen3Params {
        embed,
        layers,
        norm,
        lm_head,
    })
}

fn decoder_layer<G: Graph>(
    g: &mut G,
    spec: &Qwen3Spec,
    layer: &Qwen3LayerParams<G::V>,
    x: &G::V,
    b: usize,
    t: usize,
    tables: &Qwen3Tables,
) -> Result<G::V, OjasError> {
    let h = g.rms_norm(x, &layer.input_norm, spec.eps)?;
    let q_flat = g.linear(&h, &layer.attn.wq)?;
    let k_flat = g.linear(&h, &layer.attn.wk)?;
    let v_flat = g.linear(&h, &layer.attn.wv)?;

    let q = g.reshape(&q_flat, &[b, t, spec.q_heads, spec.head_dim])?;
    let k = g.reshape(&k_flat, &[b, t, spec.kv_heads, spec.head_dim])?;
    let v = g.reshape(&v_flat, &[b, t, spec.kv_heads, spec.head_dim])?;

    let q = g.rms_norm(&q, &layer.attn.q_norm, spec.eps)?;
    let k = g.rms_norm(&k, &layer.attn.k_norm, spec.eps)?;

    let q = g.rope(&q, &tables.cos, &tables.sin)?;
    let k = g.rope(&k, &tables.cos, &tables.sin)?;

    let q = g.permute(&q, &SWAP_TIME_HEADS)?;
    let k = g.permute(&k, &SWAP_TIME_HEADS)?;
    let v = g.permute(&v, &SWAP_TIME_HEADS)?;

    let attn = g.sdpa(&q, &k, &v, None)?;
    let attn = g.permute(&attn, &SWAP_TIME_HEADS)?;
    let attn = g.reshape(&attn, &[b, t, spec.q_heads * spec.head_dim])?;
    let o = g.linear(&attn, &layer.attn.wo)?;
    let x = g.add(x, &o)?;

    let h2 = g.rms_norm(&x, &layer.post_norm, spec.eps)?;
    let gate = g.linear(&h2, &layer.gate)?;
    let gate = g.silu(&gate)?;
    let up = g.linear(&h2, &layer.up)?;
    let act = g.mul(&gate, &up)?;
    let down = g.linear(&act, &layer.down)?;
    g.add(&x, &down)
}

/// Forward pass to final normalized hidden states `[B, T, hidden]`.
pub fn forward_hidden<G: Graph>(
    g: &mut G,
    spec: &Qwen3Spec,
    params: &Qwen3Params<G::V>,
    tokens: &Tensor,
    tables: &Qwen3Tables,
    act: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    spec.validate()?;
    if params.layers.len() != spec.num_layers {
        return Err(OjasError::Shape {
            op: "qwen3::forward_hidden",
            detail: format!(
                "params has {} layers, spec expects {}",
                params.layers.len(),
                spec.num_layers
            ),
        });
    }
    let shape = tokens.shape();
    if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return Err(OjasError::Shape {
            op: "qwen3::forward_hidden",
            detail: format!("tokens must be non-empty 2D [B, T], got {shape:?}"),
        });
    }
    let (b, t) = (shape[0], shape[1]);
    if let Some(max_pos) = spec.max_positions {
        if t > max_pos {
            return Err(OjasError::Shape {
                op: "qwen3::forward_hidden",
                detail: format!("sequence length {t} exceeds max_positions {max_pos}"),
            });
        }
    }
    let mut x = g.embedding(&params.embed, tokens)?;
    for layer in &params.layers {
        x = match act {
            ActivationCheckpoint::Off => decoder_layer(g, spec, layer, &x, b, t, tables)?,
            ActivationCheckpoint::Blocks => {
                let mut outs = g.checkpoint(|cg| {
                    let y = decoder_layer(cg, spec, layer, &x, b, t, tables)?;
                    Ok(vec![y])
                })?;
                outs.remove(0)
            }
        };
    }
    g.rms_norm(&x, &params.norm, spec.eps)
}

fn head_weight<'a, V>(spec: &Qwen3Spec, params: &'a Qwen3Params<V>) -> Result<&'a V, OjasError> {
    if spec.tie_word_embeddings {
        Ok(&params.embed)
    } else {
        params.lm_head.as_ref().ok_or_else(|| OjasError::Shape {
            op: "qwen3::head_weight",
            detail: "spec has tie_word_embeddings=false but params.lm_head is None".into(),
        })
    }
}

/// Forward pass to unnormalized logits `[B, T, vocab]`.
pub fn forward_logits<G: Graph>(
    g: &mut G,
    spec: &Qwen3Spec,
    params: &Qwen3Params<G::V>,
    tokens: &Tensor,
    tables: &Qwen3Tables,
    act: ActivationCheckpoint,
) -> Result<G::V, OjasError> {
    let h = forward_hidden(g, spec, params, tokens, tables, act)?;
    let w = head_weight(spec, params)?;
    g.linear(&h, w)
}

/// Forward pass to fused mean cross-entropy loss (rank-0 scalar).
#[allow(clippy::too_many_arguments)]
pub fn forward_loss<G: Graph>(
    g: &mut G,
    spec: &Qwen3Spec,
    params: &Qwen3Params<G::V>,
    tokens: &Tensor,
    targets: &Tensor,
    tables: &Qwen3Tables,
    act: ActivationCheckpoint,
    ignore: Option<u32>,
    chunk: CeChunk,
) -> Result<G::V, OjasError> {
    let shape = tokens.shape();
    if shape.len() != 2 {
        return Err(OjasError::Shape {
            op: "qwen3::forward_loss",
            detail: format!("tokens must be 2D [B, T], got {shape:?}"),
        });
    }
    let n = shape[0] * shape[1];
    let h = forward_hidden(g, spec, params, tokens, tables, act)?;
    let flat_h = g.reshape(&h, &[n, spec.hidden])?;
    let w = head_weight(spec, params)?;
    g.lin_ce(&flat_h, w, targets, ignore, chunk)
}
