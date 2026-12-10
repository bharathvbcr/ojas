//! The Qwen3.5 text tower's parameters, and the map between them and the
//! Hugging Face tensors.
//!
//! Three fused Hugging Face tensors are held as parts, so the graph needs no
//! slice op and every part is an ordinary linear or conv weight:
//!
//! - `linear_attn.in_proj_qkv.weight` `[2 Hk Dk + Hv Dv, hidden]` is the row
//!   blocks `[q | k | v]` (transformers splits its output in that order).
//!   A linear's output rows are independent, so the three linears are the
//!   fused one exactly and its gradient is theirs stacked.
//! - `linear_attn.conv1d.weight` `[C, 1, K]` is squeezed to `[C, K]` and cut
//!   into the same three channel blocks. The conv is depthwise, so each
//!   channel's output reads only its own taps: three convs are the fused one
//!   exactly.
//! - `self_attn.q_proj.weight` `[H 2D, hidden]` holds, per head `h`, the
//!   query rows `h 2D .. h 2D + D` and then the output gate rows (transformers
//!   views its output `[B, T, H, 2D]` and chunks the last axis). The parts
//!   are the query rows of every head and the gate rows of every head.
//!
//! [`fuse_grads`] is the inverse, for comparing gradients with transformers
//! and for writing them under Hugging Face names.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use ojas_core::{
    f32_to_bf16, shape_product, AffineBits, AffineGeometry, AffineQuantized, AffineSpec, Backend,
    BackendCore, Budget, DType, HostSink, HostSource, OjasError, PlacedAffine, Scratch, Tensor,
    LE_READ_CHUNK_BYTES,
};
use ojas_data::CounterRng;
use ojas_io::{
    affine_spec_from_config, bf16_to_f32, f16_to_f32, read_affine_quantized, JsonValue,
    SafeTensors, SafeTensorsStream, StDtype, StreamDigest, STREAM_CHUNK_BYTES,
};

use crate::init::fnv1a;
use crate::lora::{LoraConfig, LoraSite};

use crate::qwen35::adapters::{
    check_base_name, verify_base_file, AdapterError, BaseIdentity, QuantStorage,
};
use crate::qwen35::spec::{Qwen35Mixer, Qwen35Spec};

/// A frozen linear weight of the base: held dense (`Dense`, a tensor or a graph value) or, for a
/// resident quantised base, packed (`Quant`), where every use dequantises it to a transient
/// ([`crate::Graph::linear_q`]) and the dense `[out, in]` weight is never held.
///
/// The 13 fields of [`Qwen35Params`] the ten LoRA kinds wrap are `FrozenWeight`s in a base of type
/// `Qwen35Params<V, FrozenWeight<V>>` ([`Qwen35Params::frozen_view`] makes one from a dense base).
/// `Quant` holds a [`PlacedAffine`], so it is already resident where one backend computes and a
/// tape refuses it on any other. The type holds no gradient: a frozen weight takes none.
#[derive(Clone, Debug)]
pub enum FrozenWeight<V> {
    Dense(V),
    /// Boxed: a [`PlacedAffine`] is several hundred bytes of handles, a dense value is a handle.
    Quant(Box<PlacedAffine>),
}

/// A gated delta net layer's mixer. `W` is the type of the weights the LoRA kinds wrap (`wq`,
/// `wk`, `wv`, `wz`, `out`); it is `V` unless the base is quantised ([`FrozenWeight`]).
#[derive(Clone, Debug)]
pub struct GdnParams<V, W = V> {
    /// The `q`, `k` and `v` row blocks of `in_proj_qkv`.
    pub wq: W,
    pub wk: W,
    pub wv: W,
    /// The matching channel blocks of `conv1d.weight`, each `[C, K]`.
    pub conv_q: V,
    pub conv_k: V,
    pub conv_v: V,
    /// `in_proj_z`, the gated norm's gate.
    pub wz: W,
    /// `in_proj_a`, the log decay's input. Never wrapped: a quantised base keeps it dense.
    pub wa: V,
    /// `in_proj_b`, `beta`'s logit. Never wrapped: a quantised base keeps it dense.
    pub wb: V,
    pub a_log: V,
    pub dt_bias: V,
    /// The gated norm's weight `[Dv]`, a plain scale.
    pub norm: V,
    pub out: W,
}

/// A gated attention layer's mixer. `W` is as for [`GdnParams`].
#[derive(Clone, Debug)]
pub struct AttnParams<V, W = V> {
    /// The query rows of `q_proj`, `[H D, hidden]`.
    pub wq: W,
    /// The output gate rows of `q_proj`, `[H D, hidden]`.
    pub wgate: W,
    pub wk: W,
    pub wv: W,
    /// Per-head RMSNorm weights `[D]`, applied as `1 + w`.
    pub q_norm: V,
    pub k_norm: V,
    pub wo: W,
}

#[derive(Clone, Debug)]
pub enum MixerParams<V, W = V> {
    GatedDeltaNet(GdnParams<V, W>),
    Attention(AttnParams<V, W>),
}

#[derive(Clone, Debug)]
pub struct LayerParams<V, W = V> {
    /// `input_layernorm`, applied as `1 + w`.
    pub input_norm: V,
    pub mixer: MixerParams<V, W>,
    /// `post_attention_layernorm`, applied as `1 + w`.
    pub post_norm: V,
    pub gate: W,
    pub up: W,
    pub down: W,
}

/// The tower: tied embedding, layers, final norm (applied as `1 + w`). `V` is the type of every
/// parameter, `W` of the 13 weights the ten LoRA kinds wrap; `W = V` is the dense tower every
/// caller has always used, and `Qwen35Params<V, FrozenWeight<V>>` is a base that may hold those
/// weights quantised and resident.
#[derive(Clone, Debug)]
pub struct Qwen35Params<V, W = V> {
    pub embed: V,
    pub layers: Vec<LayerParams<V, W>>,
    pub norm: V,
}

impl<V, W> Qwen35Params<V, W> {
    /// The one traversal: `plain` of every parameter that is not wrapped and `wrapped` of every
    /// wrapped weight, in the fixed order every `try_map` shares.
    fn try_map_with<'a, V2, W2, E>(
        &'a self,
        plain: &mut impl FnMut(&'a V) -> Result<V2, E>,
        wrapped: &mut impl FnMut(&'a W) -> Result<W2, E>,
    ) -> Result<Qwen35Params<V2, W2>, E> {
        let embed = plain(&self.embed)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let input_norm = plain(&l.input_norm)?;
            let mixer = match &l.mixer {
                MixerParams::GatedDeltaNet(m) => MixerParams::GatedDeltaNet(GdnParams {
                    wq: wrapped(&m.wq)?,
                    wk: wrapped(&m.wk)?,
                    wv: wrapped(&m.wv)?,
                    conv_q: plain(&m.conv_q)?,
                    conv_k: plain(&m.conv_k)?,
                    conv_v: plain(&m.conv_v)?,
                    wz: wrapped(&m.wz)?,
                    wa: plain(&m.wa)?,
                    wb: plain(&m.wb)?,
                    a_log: plain(&m.a_log)?,
                    dt_bias: plain(&m.dt_bias)?,
                    norm: plain(&m.norm)?,
                    out: wrapped(&m.out)?,
                }),
                MixerParams::Attention(m) => MixerParams::Attention(AttnParams {
                    wq: wrapped(&m.wq)?,
                    wgate: wrapped(&m.wgate)?,
                    wk: wrapped(&m.wk)?,
                    wv: wrapped(&m.wv)?,
                    q_norm: plain(&m.q_norm)?,
                    k_norm: plain(&m.k_norm)?,
                    wo: wrapped(&m.wo)?,
                }),
            };
            layers.push(LayerParams {
                input_norm,
                mixer,
                post_norm: plain(&l.post_norm)?,
                gate: wrapped(&l.gate)?,
                up: wrapped(&l.up)?,
                down: wrapped(&l.down)?,
            });
        }
        Ok(Qwen35Params {
            embed,
            layers,
            norm: plain(&self.norm)?,
        })
    }
}

impl<V> Qwen35Params<V> {
    /// `f` of every parameter, in one fixed order (the order of
    /// [`Qwen35Params::values`]).
    pub fn try_map<'a, W, E>(
        &'a self,
        f: &mut impl FnMut(&'a V) -> Result<W, E>,
    ) -> Result<Qwen35Params<W>, E> {
        // The two closures run one after the other, never nested.
        let f = RefCell::new(f);
        self.try_map_with(&mut |v| (*f.borrow_mut())(v), &mut |v| (*f.borrow_mut())(v))
    }

    /// [`Qwen35Params::try_map`] that consumes the parameters: `f` takes each value by value, in
    /// `try_map`'s order, and the value is dropped as soon as `f` returns. A loader that maps a
    /// host tower onto a device this way holds a parameter in both places for one parameter at a
    /// time; `try_map` keeps every source alive until the whole result exists, so at its end
    /// the tower is held twice.
    ///
    /// `V: Clone` is how a value leaves the one traversal: the parameters are re-held as one
    /// slot per value (a clone of each, after which `self` is dropped), and `f` takes each slot's
    /// value. For a [`Tensor`], a shared handle, the clone copies no element, and once `self` is
    /// dropped each storage is held by its slot alone. On an error, the values `f` has not taken
    /// are dropped with the slots.
    pub fn into_try_map<W, E>(
        self,
        f: &mut impl FnMut(V) -> Result<W, E>,
    ) -> Result<Qwen35Params<W>, E>
    where
        V: Clone,
    {
        let Ok(slots) = self.try_map(&mut |v| Ok::<_, !>(Cell::new(Some(v.clone()))));
        drop(self);
        slots.try_map(&mut |slot| match slot.take() {
            Some(v) => f(v),
            // `try_map` visits each parameter once, so each slot is taken once.
            None => unreachable!("Qwen35Params::into_try_map: a slot was visited twice"),
        })
    }

    /// Every parameter, in [`Qwen35Params::try_map`]'s order.
    pub fn values(&self) -> Vec<&V> {
        let mut out = Vec::new();
        let Ok(_) = self.try_map(&mut |v| {
            out.push(v);
            Ok::<(), !>(())
        });
        out
    }

    /// A base mapped parameter by parameter into the form the base-generic forward
    /// ([`crate::qwen35::forward_loss_lora_base`]) takes: `plain` of every parameter the ten LoRA
    /// kinds do not wrap and `wrapped` of every wrapped weight, which says whether it is held
    /// dense or packed. The one place a dense base becomes a quantised one (`wrapped` quantises
    /// and places), in [`Qwen35Params::try_map`]'s order, so a tensor is quantised and its dense
    /// source can be dropped one weight at a time by a caller that owns the source.
    pub fn try_map_frozen<'a, X, E>(
        &'a self,
        plain: &mut impl FnMut(&'a V) -> Result<X, E>,
        wrapped: &mut impl FnMut(&'a V) -> Result<FrozenWeight<X>, E>,
    ) -> Result<Qwen35Params<X, FrozenWeight<X>>, E> {
        self.try_map_with(plain, wrapped)
    }

    /// The same parameters as a base whose wrapped weights are all `FrozenWeight::Dense`: the
    /// form the base-generic forward takes. A copy of handles only, since a graph value is
    /// `Clone` and a [`Tensor`] shares its storage.
    pub fn frozen_view(&self) -> Qwen35Params<V, FrozenWeight<V>>
    where
        V: Clone,
    {
        let Ok(view) = self.try_map_frozen(&mut |v| Ok::<_, !>(v.clone()), &mut |w| {
            Ok::<_, !>(FrozenWeight::Dense(w.clone()))
        });
        view
    }
}

impl<V> Qwen35Params<V, FrozenWeight<V>> {
    /// A base mapped parameter by parameter: `dense` of every dense parameter (the unwrapped ones
    /// and any `Dense` wrapped weight), `quant` of every `Quant` weight. The result keeps each
    /// wrapped weight's form, so no caller can turn a `Quant` into a dense value by accident: to
    /// bind a base to a graph, `dense` is `Graph::frozen` and `quant` checks the placement and
    /// returns the weight as it is. Order as [`Qwen35Params::try_map`].
    pub fn try_map_base<'a, X, E>(
        &'a self,
        dense: &mut impl FnMut(&'a V) -> Result<X, E>,
        quant: &mut impl FnMut(&'a PlacedAffine) -> Result<PlacedAffine, E>,
    ) -> Result<Qwen35Params<X, FrozenWeight<X>>, E> {
        let dense = RefCell::new(dense);
        self.try_map_with(&mut |v| (*dense.borrow_mut())(v), &mut |w| match w {
            FrozenWeight::Dense(v) => (*dense.borrow_mut())(v).map(FrozenWeight::Dense),
            FrozenWeight::Quant(q) => quant(q).map(|q| FrozenWeight::Quant(Box::new(q))),
        })
    }
}

/// How [`load_hf`] stores a tensor: the tied embedding follows its `table`
/// storage, the weights a `linear` reads follow `linears`, and everything
/// else (norms, convolutions, `A_log`, `dt_bias`) is `F32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HfKind {
    Table,
    Linear,
    Plain,
}

/// One Hugging Face tensor of the tower: its name, stored shape and kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub kind: HfKind,
}

/// Every Hugging Face tensor the tower reads under `prefix` (`"model."` for
/// a text-only checkpoint, `"model.language_model."` under a `text_config`),
/// in [`Qwen35Params::try_map`]'s order of the fused tensors.
pub fn hf_tensors(spec: &Qwen35Spec, prefix: &str) -> Vec<HfTensor> {
    let t = |kind: HfKind, name: String, shape: &[usize]| HfTensor {
        name,
        shape: shape.to_vec(),
        kind,
    };
    let (d, f) = (spec.hidden, spec.intermediate);
    let mut out = vec![t(
        HfKind::Table,
        format!("{prefix}embed_tokens.weight"),
        &[spec.vocab, d],
    )];
    for (i, kind) in spec.layers.iter().enumerate() {
        let l = format!("{prefix}layers.{i}.");
        out.push(t(HfKind::Plain, format!("{l}input_layernorm.weight"), &[d]));
        match kind {
            Qwen35Mixer::GatedDeltaNet => {
                let [cq, ck, cv] = spec.gdn_qkv_channels();
                let c = cq + ck + cv;
                let (h, dv) = (spec.gdn_heads, spec.gdn_value_dim);
                let m = format!("{l}linear_attn.");
                out.push(t(HfKind::Linear, format!("{m}in_proj_qkv.weight"), &[c, d]));
                out.push(t(
                    HfKind::Plain,
                    format!("{m}conv1d.weight"),
                    &[c, 1, spec.conv_width],
                ));
                out.push(t(
                    HfKind::Linear,
                    format!("{m}in_proj_z.weight"),
                    &[h * dv, d],
                ));
                out.push(t(HfKind::Linear, format!("{m}in_proj_a.weight"), &[h, d]));
                out.push(t(HfKind::Linear, format!("{m}in_proj_b.weight"), &[h, d]));
                out.push(t(HfKind::Plain, format!("{m}A_log"), &[h]));
                out.push(t(HfKind::Plain, format!("{m}dt_bias"), &[h]));
                out.push(t(HfKind::Plain, format!("{m}norm.weight"), &[dv]));
                out.push(t(
                    HfKind::Linear,
                    format!("{m}out_proj.weight"),
                    &[d, h * dv],
                ));
            }
            Qwen35Mixer::Attention => {
                let (hq, hkv, hd) = (spec.q_heads, spec.kv_heads, spec.head_dim);
                let m = format!("{l}self_attn.");
                out.push(t(
                    HfKind::Linear,
                    format!("{m}q_proj.weight"),
                    &[hq * 2 * hd, d],
                ));
                out.push(t(
                    HfKind::Linear,
                    format!("{m}k_proj.weight"),
                    &[hkv * hd, d],
                ));
                out.push(t(
                    HfKind::Linear,
                    format!("{m}v_proj.weight"),
                    &[hkv * hd, d],
                ));
                out.push(t(HfKind::Plain, format!("{m}q_norm.weight"), &[hd]));
                out.push(t(HfKind::Plain, format!("{m}k_norm.weight"), &[hd]));
                out.push(t(
                    HfKind::Linear,
                    format!("{m}o_proj.weight"),
                    &[d, hq * hd],
                ));
            }
        }
        out.push(t(
            HfKind::Plain,
            format!("{l}post_attention_layernorm.weight"),
            &[d],
        ));
        out.push(t(
            HfKind::Linear,
            format!("{l}mlp.gate_proj.weight"),
            &[f, d],
        ));
        out.push(t(HfKind::Linear, format!("{l}mlp.up_proj.weight"), &[f, d]));
        out.push(t(
            HfKind::Linear,
            format!("{l}mlp.down_proj.weight"),
            &[d, f],
        ));
    }
    out.push(t(HfKind::Plain, format!("{prefix}norm.weight"), &[d]));
    out
}

fn refuse(op: &'static str, detail: String) -> OjasError {
    OjasError::Shape { op, detail }
}

/// `rows` rows of `cols` values cut into consecutive blocks of `counts`
/// rows.
fn split_rows<T: Copy>(v: &[T], cols: usize, counts: &[usize]) -> Vec<Vec<T>> {
    let mut at = 0;
    counts
        .iter()
        .map(|&n| {
            let part = v[at * cols..(at + n) * cols].to_vec();
            at += n;
            part
        })
        .collect()
}

/// `q_proj`'s rows (per head: `d` query rows, then `d` gate rows) as
/// `(query, gate)`, each `[heads d, cols]`.
fn deinterleave<T: Copy>(v: &[T], heads: usize, d: usize, cols: usize) -> (Vec<T>, Vec<T>) {
    let block = d * cols;
    let (mut q, mut g) = (
        Vec::with_capacity(heads * block),
        Vec::with_capacity(heads * block),
    );
    for h in 0..heads {
        let at = h * 2 * block;
        q.extend_from_slice(&v[at..at + block]);
        g.extend_from_slice(&v[at + block..at + 2 * block]);
    }
    (q, g)
}

/// [`deinterleave`]'s inverse.
fn interleave(q: &[f32], g: &[f32], heads: usize, d: usize, cols: usize) -> Vec<f32> {
    let block = d * cols;
    let mut out = Vec::with_capacity(2 * heads * block);
    for h in 0..heads {
        out.extend_from_slice(&q[h * block..(h + 1) * block]);
        out.extend_from_slice(&g[h * block..(h + 1) * block]);
    }
    out
}

/// A run of whole rows of a matrix: `(first_row, n_rows)`.
type RowRun = (usize, usize);

fn row_overflow(op: &'static str, what: &str) -> OjasError {
    OjasError::OutOfRange {
        op,
        detail: format!("{what} overflows usize"),
    }
}

/// The row blocks of a fused matrix cut into consecutive blocks of `counts` rows, one run per
/// block. The one owner of this geometry for quantised matrices: a row slice never cuts a
/// quantisation group, because groups run along a row.
fn block_row_runs(
    op: &'static str,
    rows: usize,
    counts: &[usize],
) -> Result<Vec<RowRun>, OjasError> {
    let mut at = 0usize;
    let mut runs = Vec::with_capacity(counts.len());
    for &n in counts {
        if n == 0 {
            return Err(refuse(op, format!("a zero row count in {counts:?}")));
        }
        runs.push((at, n));
        at = at
            .checked_add(n)
            .ok_or_else(|| row_overflow(op, "the sum of the row counts"))?;
    }
    if at != rows {
        return Err(refuse(
            op,
            format!("row counts {counts:?} sum to {at}, the matrix has {rows} rows"),
        ));
    }
    Ok(runs)
}

/// `q_proj`'s query rows and gate rows of every head: per head, `d` query rows and then `d` gate
/// rows, so `(query runs, gate runs)` of `d` rows each, `heads` of them.
fn q_proj_row_runs(
    op: &'static str,
    rows: usize,
    heads: usize,
    d: usize,
) -> Result<(Vec<RowRun>, Vec<RowRun>), OjasError> {
    let per_head = d
        .checked_mul(2)
        .ok_or_else(|| row_overflow(op, "2 * head rows"))?;
    let total = heads
        .checked_mul(per_head)
        .ok_or_else(|| row_overflow(op, "heads * 2 * head rows"))?;
    if heads == 0 || d == 0 || total != rows {
        return Err(refuse(
            op,
            format!("{heads} heads of 2 x {d} rows is {total} rows, the matrix has {rows}"),
        ));
    }
    Ok((0..heads)
        .map(|h| ((h * per_head, d), (h * per_head + d, d)))
        .unzip())
}

/// Each element of `outputs` (a list of row runs of `q`) as an [`AffineQuantized`] of those rows
/// in order. The three parts are copied run by run, `words` and `groups` values per row, into
/// storage charged to `budget`; the room for every output is checked before the first is
/// allocated, so a budget that cannot hold them all refuses with nothing charged. Dequantising
/// the result equals taking the same rows of the dequantised `q`.
fn take_row_runs(
    op: &'static str,
    q: &AffineQuantized,
    outputs: &[Vec<RowRun>],
    budget: &Budget,
) -> Result<Vec<AffineQuantized>, OjasError> {
    let spec = q.spec();
    let AffineGeometry { groups, words } = spec.geometry(op, q.rows(), q.cols())?;
    let mut sizes = Vec::with_capacity(outputs.len());
    let mut total_rows = 0usize;
    for runs in outputs {
        let mut rows = 0usize;
        for &(first, n) in runs {
            if first.checked_add(n).is_none_or(|end| end > q.rows()) {
                return Err(refuse(
                    op,
                    format!("rows {first}..+{n} are outside the {} rows", q.rows()),
                ));
            }
            rows = rows
                .checked_add(n)
                .ok_or_else(|| row_overflow(op, "an output's rows"))?;
        }
        total_rows = total_rows
            .checked_add(rows)
            .ok_or_else(|| row_overflow(op, "the outputs' rows"))?;
        sizes.push(rows);
    }
    // 4 bytes per packed word, and 2 + 2 per group (scale and bias).
    let row_bytes = words
        .checked_mul(DType::U32.size())
        .and_then(|p| p.checked_add(groups.checked_mul(2 * DType::Bf16.size())?))
        .ok_or_else(|| row_overflow(op, "bytes per row"))?;
    let total_bytes = total_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| row_overflow(op, "output bytes"))?;
    budget.check_room(total_bytes as u64)?;

    let (packed, scales, biases) = (
        q.packed().u32_slice()?,
        q.scales().bf16_slice()?,
        q.biases().bf16_slice()?,
    );
    let mut parts = Vec::with_capacity(outputs.len());
    for (runs, rows) in outputs.iter().zip(sizes) {
        let mut out_packed = Scratch::<u32>::try_alloc(rows * words, budget)?;
        let mut out_scales = Tensor::zeros(&[rows, groups], DType::Bf16, budget)?;
        let mut out_biases = Tensor::zeros(&[rows, groups], DType::Bf16, budget)?;
        {
            let (dst_p, dst_s, dst_b) = (
                out_packed.as_mut_slice(),
                out_scales.bf16_slice_mut()?,
                out_biases.bf16_slice_mut()?,
            );
            let mut at = 0usize;
            for &(first, n) in runs {
                dst_p[at * words..(at + n) * words]
                    .copy_from_slice(&packed[first * words..(first + n) * words]);
                dst_s[at * groups..(at + n) * groups]
                    .copy_from_slice(&scales[first * groups..(first + n) * groups]);
                dst_b[at * groups..(at + n) * groups]
                    .copy_from_slice(&biases[first * groups..(first + n) * groups]);
                at += n;
            }
        }
        let out_packed = Tensor::from_scratch(out_packed, &[rows, words])?;
        parts.push(AffineQuantized::from_parts(
            spec,
            rows,
            q.cols(),
            out_packed,
            out_scales,
            out_biases,
        )?);
    }
    Ok(parts)
}

/// The consecutive row blocks of `counts` rows of a quantised matrix, each a quantised matrix of
/// its own rows: `in_proj_qkv` `[q | k | v]` to `wq`, `wk`, `wv` without dequantising the whole.
/// A refusal is [`OjasError::Shape`] for a zero count or counts that do not sum to the rows,
/// [`OjasError::OutOfRange`] for an overflow, and [`OjasError::CapacityExceeded`] when `budget`
/// cannot hold every block (nothing is charged). Dequantising a block equals the same rows of the
/// dequantised matrix, bit for bit.
pub fn split_rows_affine(
    q: &AffineQuantized,
    counts: &[usize],
    budget: &Budget,
) -> Result<Vec<AffineQuantized>, OjasError> {
    const OP: &str = "split_rows_affine";
    let runs = block_row_runs(OP, q.rows(), counts)?;
    let outputs: Vec<Vec<RowRun>> = runs.into_iter().map(|r| vec![r]).collect();
    take_row_runs(OP, q, &outputs, budget)
}

/// `q_proj`'s rows (per head: `d` query rows, then `d` gate rows) as `(query, gate)`, each a
/// quantised `[heads d, cols]` matrix, without dequantising the whole. Refusals as for
/// [`split_rows_affine`], with [`OjasError::Shape`] when `heads * 2 * d` is not the row count.
pub fn deinterleave_affine(
    q: &AffineQuantized,
    heads: usize,
    d: usize,
    budget: &Budget,
) -> Result<(AffineQuantized, AffineQuantized), OjasError> {
    const OP: &str = "deinterleave_affine";
    let (query, gate) = q_proj_row_runs(OP, q.rows(), heads, d)?;
    let mut parts = take_row_runs(OP, q, &[query, gate], budget)?.into_iter();
    match (parts.next(), parts.next()) {
        (Some(query), Some(gate)) => Ok((query, gate)),
        _ => Err(refuse(
            OP,
            "the row copy returned fewer than two parts".to_string(),
        )),
    }
}

/// Largest decode buffer [`load_hf`] reuses within one tensor's read. It is
/// uncharged: the budget check covers the tensors, and the chunk is transient.
const READ_CHUNK_BYTES: usize = LE_READ_CHUNK_BYTES;

/// Where a tensor's values land in the output tensor, as one run of `len`
/// elements starting `first` elements into the stored tensor.
type Run = (usize, usize);

/// One output tensor's values, decoded from `runs` of the stored tensor `name`
/// in order, `READ_CHUNK_BYTES` at a time, straight into storage of
/// `storage`. A BF16 checkpoint read as `Bf16` is copied as stored; any other
/// source is widened to f32 (exactly, for bf16 and f16) and, for `Bf16`
/// storage, rounded once to nearest even. No tensor-sized buffer besides the
/// output exists, and the output is charged and reserved but never
/// zero-filled: each element is written once, by the decode.
///
/// The runs must cover the output exactly: their lengths must sum to the
/// element count of `shape`, or this refuses before anything is charged or
/// read. A failed read returns its own error, and the half-decoded output is
/// dropped with its charge.
fn load_runs(
    file: &SafeTensors<'_>,
    name: &str,
    storage: DType,
    shape: &[usize],
    runs: &[Run],
    budget: &Budget,
) -> Result<Tensor, OjasError> {
    let stored = stored_float(file, name)?;
    let n = covered_runs(name, shape, runs)?;
    // `Scratch::try_extend` takes an infallible writer, so a read error is
    // kept here and returned in place of the short-length refusal it causes.
    let mut failed = None;
    let out = match storage {
        DType::F32 => {
            let scratch = Scratch::<f32>::try_extend(n, budget, |out| {
                failed = decode_runs_f32(file, name, stored, runs, out).err();
            });
            failed.map_or_else(|| Tensor::from_scratch(scratch?, shape), Err)
        }
        DType::Bf16 => {
            let scratch = Scratch::<u16>::try_extend(n, budget, |out| {
                failed = decode_runs_bf16(file, name, stored, runs, out).err();
            });
            failed.map_or_else(
                || Tensor::from_half_scratch(scratch?, DType::Bf16, shape),
                Err,
            )
        }
        other => Err(OjasError::Dtype {
            op: LOAD_OP,
            expected: DType::Bf16,
            got: other,
        }),
    }?;
    Ok(out)
}

const LOAD_OP: &str = "qwen35::load_hf";

/// The element count of `shape`, which `runs` must cover exactly (their
/// lengths sum to it), or a refusal naming `name`.
fn covered_runs(name: &str, shape: &[usize], runs: &[Run]) -> Result<usize, OjasError> {
    let n = shape_product(shape)?;
    let covered = runs
        .iter()
        .try_fold(0usize, |sum, &(_, len)| sum.checked_add(len));
    if covered != Some(n) {
        return Err(refuse(
            LOAD_OP,
            format!(
                "{name}: the runs cover {} elements, the output {shape:?} has {n}",
                covered.map_or_else(|| "more than usize::MAX".to_string(), |c| c.to_string())
            ),
        ));
    }
    Ok(n)
}

/// [`load_runs`] onto `backend`: the same runs, refusals and decode, written
/// by [`ojas_core::upload_from`] into the new tensor's storage on `backend`
/// instead of a host tensor ([`place_hf`]). The run list is checked, and the
/// stored dtype read, before the backend is called.
fn place_runs<B: BackendCore + ?Sized>(
    backend: &B,
    file: &Arc<SafeTensors<'static>>,
    name: &str,
    storage: DType,
    shape: &[usize],
    runs: &[Run],
) -> Result<Tensor, OjasError> {
    let stored = stored_float(file, name)?;
    covered_runs(name, shape, runs)?;
    if !matches!(storage, DType::F32 | DType::Bf16) {
        return Err(OjasError::Dtype {
            op: LOAD_OP,
            expected: DType::Bf16,
            got: storage,
        });
    }
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(runs.len())
        .map_err(|_| refuse(LOAD_OP, format!("{name}: refused the run list")))?;
    owned.extend_from_slice(runs);
    let source = RunsSource {
        file: Arc::clone(file),
        name: name.to_string(),
        stored,
        runs: owned,
    };
    ojas_core::upload_from(backend, shape, storage, source).map(|(t, _)| t)
}

/// One tensor's runs of a checkpoint, decoded by [`decode_runs_f32`] or
/// [`decode_runs_bf16`] into whatever storage the backend hands over: the
/// source behind [`place_runs`].
struct RunsSource {
    file: Arc<SafeTensors<'static>>,
    name: String,
    stored: StDtype,
    runs: Vec<Run>,
}

impl HostSource for RunsSource {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        match sink {
            HostSink::F32(s) => decode_runs_f32(&self.file, &self.name, self.stored, &self.runs, s),
            HostSink::Bf16(s) => {
                decode_runs_bf16(&self.file, &self.name, self.stored, &self.runs, s)
            }
            HostSink::F16(_) => Err(OjasError::Dtype {
                op: LOAD_OP,
                expected: DType::Bf16,
                got: DType::F16,
            }),
        }
    }
}

/// The stored dtype of `name`, refused unless it is one this crate decodes.
fn stored_float(file: &SafeTensors<'_>, name: &str) -> Result<StDtype, OjasError> {
    let stored = file
        .info(name)
        .map_err(|e| refuse(LOAD_OP, format!("{name}: {e}")))?
        .dtype;
    match stored {
        StDtype::F32 | StDtype::BF16 | StDtype::F16 => Ok(stored),
        other => Err(refuse(
            LOAD_OP,
            format!("{name}: {other:?} is not a floating-point tensor this crate decodes"),
        )),
    }
}

/// `runs` of `name` decoded to f32 and appended to `out`: f32 as stored,
/// bf16 and f16 widened exactly.
fn decode_runs_f32(
    file: &SafeTensors<'_>,
    name: &str,
    stored: StDtype,
    runs: &[Run],
    out: &mut impl Extend<f32>,
) -> Result<(), OjasError> {
    match stored {
        StDtype::F32 => decode_runs(file, name, 4, runs, out, |b| {
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        }),
        StDtype::BF16 => decode_runs(file, name, 2, runs, out, |b| {
            bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))
        }),
        _ => decode_runs(file, name, 2, runs, out, |b| {
            f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
        }),
    }
}

/// `runs` of `name` as bf16 bits appended to `out`: bf16 as stored, f32
/// rounded once to nearest even, f16 widened exactly and then rounded once.
fn decode_runs_bf16(
    file: &SafeTensors<'_>,
    name: &str,
    stored: StDtype,
    runs: &[Run],
    out: &mut impl Extend<u16>,
) -> Result<(), OjasError> {
    match stored {
        StDtype::F32 => decode_runs(file, name, 4, runs, out, |b| {
            f32_to_bf16(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        StDtype::BF16 => decode_runs(file, name, 2, runs, out, |b| {
            u16::from_le_bytes([b[0], b[1]])
        }),
        _ => decode_runs(file, name, 2, runs, out, |b| {
            f32_to_bf16(f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
        }),
    }
}

/// The decode loop behind [`load_runs`]: `runs` of `name`, stored `width`
/// bytes per element, read `READ_CHUNK_BYTES` at a time and appended to
/// `out` in order, one `decode` per element. The destination is any
/// [`Extend`], so the same loop can fill other storage than a host vector.
fn decode_runs<T>(
    file: &SafeTensors<'_>,
    name: &str,
    width: usize,
    runs: &[Run],
    out: &mut impl Extend<T>,
    decode: impl Fn(&[u8]) -> T,
) -> Result<(), OjasError> {
    // The decode buffer is on the heap, sized to the tensor when it is
    // smaller than a chunk: a worker thread's stack may be 512 KiB. It is
    // uncharged and transient, as [`READ_CHUNK_BYTES`] says.
    let want = runs
        .iter()
        .try_fold(0usize, |sum, &(_, len)| sum.checked_add(len))
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| refuse(LOAD_OP, format!("{name}: the runs' byte size overflows")))?;
    let chunk_len = want.min(READ_CHUNK_BYTES);
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(chunk_len)
        .map_err(|_| OjasError::CapacityExceeded {
            requested: chunk_len as u64,
            cap: 0,
            live: 0,
        })?;
    chunk.resize(chunk_len, 0u8);
    let per_chunk = chunk_len / width;
    for &(first, len) in runs {
        let mut done = 0usize;
        while done < len {
            let n = (len - done).min(per_chunk);
            let bytes = &mut chunk[..n * width];
            let offset = first
                .checked_add(done)
                .and_then(|e| e.checked_mul(width))
                .and_then(|o| u64::try_from(o).ok())
                .ok_or_else(|| refuse(LOAD_OP, format!("{name}: offset exceeds u64")))?;
            file.read_into(name, offset, bytes)
                .map_err(|e| refuse(LOAD_OP, format!("{name}: {e}")))?;
            out.extend(bytes.chunks_exact(width).map(&decode));
            done += n;
        }
    }
    Ok(())
}

/// The tower's parameters from a Hugging Face checkpoint, split as the
/// module docs say.
///
/// `linears` is the storage of every weight a `linear` reads (the gated
/// delta net and attention projections and the MLP), and `table` that of the
/// tied embedding: `F32`, widened exactly from bf16 or f16, or `Bf16`, a
/// frozen base held at 2 bytes per element. A `Bf16` weight is read from a
/// BF16 checkpoint as stored, never widened, and from an F32 or F16 one
/// rounded once to nearest even. A `Bf16` table feeds the gather and the
/// fused LM head, which read it in place
/// ([`ojas_core::BackendCore::bf16_operands`]'s tied-table lane: 1.02 GB instead
/// of 2.03 GB at 2B). Every norm weight, the convolutions, `A_log` and
/// `dt_bias` are `F32` either way: their ops do not take bf16 operands. Any
/// other `linears` or `table` dtype is [`OjasError::Dtype`].
///
/// Every name and shape of [`hf_tensors`] is checked from the header before
/// any tensor is read; a missing tensor or another shape is refused by name.
/// Tensors outside the tower (the vision tower, the MTP block) are not read.
pub fn load_hf(
    spec: &Qwen35Spec,
    file: &SafeTensors<'_>,
    prefix: &str,
    linears: DType,
    table: DType,
    budget: &Budget,
) -> Result<Qwen35Params<Tensor>, OjasError> {
    check_storages(linears, table)?;
    spec.validate()?;
    let read = |name: &str, storage: DType, shape: &[usize], runs: &[Run]| {
        load_runs(file, name, storage, shape, runs, budget)
    };
    load_tower(
        spec,
        file,
        prefix,
        linears,
        table,
        budget,
        false,
        &read,
        &mut |r| read(r.name, linears, &r.shape, r.runs),
    )
}

/// [`load_hf`] straight onto `backend`: every tensor of the tower is made with
/// [`ojas_core::upload_from`], its values decoded from the checkpoint once into the backend's own
/// memory ([`ojas_core::SourceRoute::Direct`] on the CPU and on Metal, where the decode runs on
/// the device thread into the new buffer's mapping), or, on a backend without that route, into
/// one host tensor at a time that the backend's `upload` copies
/// ([`ojas_core::SourceRoute::Staged`]). No host tower exists. The values, checks, refusals and
/// storage rules are [`load_hf`]'s, bit for bit: the same decode writes them. Every tensor is
/// charged to the backend's budget, which must hold the whole tower before any is read. On the
/// staging route the staged copy of the tensor in flight is charged to the same budget beside
/// the device tower, so such a backend also needs one tensor of headroom; a budget without it
/// passes the up-front check and is refused at the tensor that does not fit, keeping nothing of
/// the tensor in flight.
///
/// The file is shared with each tensor's source, which a backend may run on a thread of its own:
/// hence the `Arc` of a reader that owns its file ([`SafeTensors::open`] and
/// [`SafeTensors::from_file`] give one).
pub fn place_hf<B: BackendCore + ?Sized>(
    backend: &B,
    spec: &Qwen35Spec,
    file: &Arc<SafeTensors<'static>>,
    prefix: &str,
    linears: DType,
    table: DType,
) -> Result<Qwen35Params<Tensor>, OjasError> {
    check_storages(linears, table)?;
    spec.validate()?;
    let read = |name: &str, storage: DType, shape: &[usize], runs: &[Run]| {
        place_runs(backend, file, name, storage, shape, runs)
    };
    load_tower(
        spec,
        file,
        prefix,
        linears,
        table,
        backend.budget(),
        false,
        &read,
        &mut |r| read(r.name, linears, &r.shape, r.runs),
    )
}

/// `linears` and `table` are `F32` or `Bf16`, as [`load_hf`] documents; any other is
/// [`OjasError::Dtype`].
fn check_storages(linears: DType, table: DType) -> Result<(), OjasError> {
    for storage in [linears, table] {
        if !matches!(storage, DType::F32 | DType::Bf16) {
            return Err(OjasError::Dtype {
                op: "qwen35::load_hf",
                expected: DType::Bf16,
                got: storage,
            });
        }
    }
    Ok(())
}

/// A wrapped weight, as [`load_tower`] asks its reader for it: the part of a Hugging Face tensor
/// the model holds as one linear.
struct WrappedRead<'a> {
    /// The Hugging Face tensor the part is cut from.
    name: &'a str,
    /// The part's own `[out, in]`.
    shape: [usize; 2],
    /// The part as runs of the stored dense tensor's elements.
    runs: &'a [Run],
    part: Part,
}

/// Which part of its Hugging Face tensor a wrapped weight is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// The tensor itself.
    Whole,
    /// Row block `i` of `in_proj_qkv`'s `[q | k | v]`.
    Block(usize),
    /// The query rows of `q_proj`.
    Query,
    /// The output gate rows of `q_proj`.
    Gate,
}

/// Whether the Hugging Face tensor `name` is one of the ten adapted kinds' `.weight`: the weights
/// a quantised base holds packed. `in_proj_a`, `in_proj_b` and the tied table are not.
fn is_wrapped_tensor(name: &str) -> bool {
    LORA_KINDS
        .iter()
        .any(|k| name.ends_with(&format!(".{}.weight", k.suffix())))
}

/// How [`load_tower`] makes one tensor: `(name, storage, shape, runs)` to the tensor.
type ReadRuns<'a> = dyn Fn(&str, DType, &[usize], &[Run]) -> Result<Tensor, OjasError> + 'a;

/// The one implementation behind [`load_hf`], [`place_hf`] and [`load_hf_q8_pinned`]: every tensor of
/// [`hf_tensors`] is checked from the header, then read as `load_hf` documents, except the wrapped
/// weights, whose parts `wrapped` reads (a dense read for `load_hf`, a packed read for a quantised
/// base). With `packed_wrapped` the wrapped tensors are left out of the header's dtype and shape
/// check and of the charged total: they are stored `U32` and `wrapped` checks and charges them.
///
/// `read` makes every other tensor from its runs in its storage dtype: [`load_runs`] into a host
/// tensor for [`load_hf`], [`place_runs`] straight onto a backend for [`place_hf`]. `budget` is the
/// one the tensors are charged to, checked for the whole tower before any is read.
#[allow(clippy::too_many_arguments)]
fn load_tower<W, E: From<OjasError>>(
    spec: &Qwen35Spec,
    file: &SafeTensors<'_>,
    prefix: &str,
    linears: DType,
    table: DType,
    budget: &Budget,
    packed_wrapped: bool,
    read: &ReadRuns<'_>,
    wrapped: &mut impl FnMut(&WrappedRead<'_>) -> Result<W, E>,
) -> Result<Qwen35Params<Tensor, W>, E> {
    const OP: &str = "qwen35::load_hf";
    let names = hf_tensors(spec, prefix);
    let storage_of = |kind: HfKind| match kind {
        HfKind::Table => table,
        HfKind::Linear => linears,
        HfKind::Plain => DType::F32,
    };
    let mut total = 0u64;
    for want in &names {
        if packed_wrapped && is_wrapped_tensor(&want.name) {
            continue;
        }
        let info = file
            .info(&want.name)
            .map_err(|e| refuse(OP, format!("{}: {e}", want.name)))?;
        let got: Vec<usize> = info.shape.iter().map(|&n| n as usize).collect();
        if got != want.shape {
            return Err(refuse(
                OP,
                format!("{}: shape {got:?}, expected {:?}", want.name, want.shape),
            )
            .into());
        }
        if !matches!(info.dtype, StDtype::F32 | StDtype::BF16 | StDtype::F16) {
            return Err(refuse(
                OP,
                format!(
                    "{}: {:?} is not a floating-point tensor this crate decodes",
                    want.name, info.dtype
                ),
            )
            .into());
        }
        let bytes = u64::try_from(shape_product(&want.shape)?)
            .ok()
            .and_then(|n| n.checked_mul(storage_of(want.kind).size() as u64))
            .ok_or_else(|| refuse(OP, format!("{}: byte size overflows", want.name)))?;
        total = total
            .checked_add(bytes)
            .ok_or_else(|| refuse(OP, "total parameter bytes overflow".to_string()))?;
    }
    // Every tensor is decoded straight into its charged output, so the
    // charged total is the whole footprint: refuse now, before a byte is read.
    // (A staging `place_hf` also holds one staged tensor beside the tower;
    // `place_hf`'s docs say so. That tensor is refused when it is charged.)
    budget.check_room(total)?;
    let run = |name: &str, shape: &[usize], runs: &[Run]| {
        let kind = names.iter().find(|t| t.name == name).map(|t| t.kind);
        let storage = storage_of(kind.unwrap_or(HfKind::Plain));
        read(name, storage, shape, runs)
    };
    let whole = |name: String, shape: &[usize]| -> Result<Tensor, OjasError> {
        run(&name, shape, &[(0, shape_product(shape)?)])
    };
    let mut wr = |name: &str, shape: [usize; 2], runs: &[Run], part: Part| {
        wrapped(&WrappedRead {
            name,
            shape,
            runs,
            part,
        })
    };
    // The runs of a wrapped weight that is its whole tensor.
    let all = |shape: [usize; 2]| [(0usize, shape[0] * shape[1])];
    let d = spec.hidden;
    let f = spec.intermediate;
    let embed = whole(names[0].name.clone(), &[spec.vocab, d])?;
    let mut layers = Vec::with_capacity(spec.layers.len());
    for (i, kind) in spec.layers.iter().enumerate() {
        let l = format!("{prefix}layers.{i}.");
        let input_norm = whole(format!("{l}input_layernorm.weight"), &[d])?;
        let mixer = match kind {
            Qwen35Mixer::GatedDeltaNet => {
                let m = format!("{l}linear_attn.");
                let chans = spec.gdn_qkv_channels();
                let (h, dv, k) = (spec.gdn_heads, spec.gdn_value_dim, spec.conv_width);
                let w = format!("{m}in_proj_qkv.weight");
                let c = format!("{m}conv1d.weight");
                // The fused weight's row blocks are runs of the stored tensor.
                let block = |cols: usize, i: usize| -> Run {
                    let before: usize = chans[..i].iter().sum();
                    (before * cols, chans[i] * cols)
                };
                let (wz_name, out_name) = (
                    format!("{m}in_proj_z.weight"),
                    format!("{m}out_proj.weight"),
                );
                MixerParams::GatedDeltaNet(GdnParams {
                    wq: wr(&w, [chans[0], d], &[block(d, 0)], Part::Block(0))?,
                    wk: wr(&w, [chans[1], d], &[block(d, 1)], Part::Block(1))?,
                    wv: wr(&w, [chans[2], d], &[block(d, 2)], Part::Block(2))?,
                    conv_q: run(&c, &[chans[0], k], &[block(k, 0)])?,
                    conv_k: run(&c, &[chans[1], k], &[block(k, 1)])?,
                    conv_v: run(&c, &[chans[2], k], &[block(k, 2)])?,
                    wz: wr(&wz_name, [h * dv, d], &all([h * dv, d]), Part::Whole)?,
                    wa: whole(format!("{m}in_proj_a.weight"), &[h, d])?,
                    wb: whole(format!("{m}in_proj_b.weight"), &[h, d])?,
                    a_log: whole(format!("{m}A_log"), &[h])?,
                    dt_bias: whole(format!("{m}dt_bias"), &[h])?,
                    norm: whole(format!("{m}norm.weight"), &[dv])?,
                    out: wr(&out_name, [d, h * dv], &all([d, h * dv]), Part::Whole)?,
                })
            }
            Qwen35Mixer::Attention => {
                let m = format!("{l}self_attn.");
                let (hq, hkv, hd) = (spec.q_heads, spec.kv_heads, spec.head_dim);
                // Per head, `hd` query rows then `hd` gate rows.
                let q_proj = format!("{m}q_proj.weight");
                let rows = hd * d;
                let (query, gate): (Vec<Run>, Vec<Run>) = (0..hq)
                    .map(|h| ((h * 2 * rows, rows), (h * 2 * rows + rows, rows)))
                    .unzip();
                let (k_name, v_name, o_name) = (
                    format!("{m}k_proj.weight"),
                    format!("{m}v_proj.weight"),
                    format!("{m}o_proj.weight"),
                );
                MixerParams::Attention(AttnParams {
                    wq: wr(&q_proj, [hq * hd, d], &query, Part::Query)?,
                    wgate: wr(&q_proj, [hq * hd, d], &gate, Part::Gate)?,
                    wk: wr(&k_name, [hkv * hd, d], &all([hkv * hd, d]), Part::Whole)?,
                    wv: wr(&v_name, [hkv * hd, d], &all([hkv * hd, d]), Part::Whole)?,
                    q_norm: whole(format!("{m}q_norm.weight"), &[hd])?,
                    k_norm: whole(format!("{m}k_norm.weight"), &[hd])?,
                    wo: wr(&o_name, [d, hq * hd], &all([d, hq * hd]), Part::Whole)?,
                })
            }
        };
        let (gate_name, up_name, down_name) = (
            format!("{l}mlp.gate_proj.weight"),
            format!("{l}mlp.up_proj.weight"),
            format!("{l}mlp.down_proj.weight"),
        );
        layers.push(LayerParams {
            input_norm,
            mixer,
            post_norm: whole(format!("{l}post_attention_layernorm.weight"), &[d])?,
            gate: wr(&gate_name, [f, d], &all([f, d]), Part::Whole)?,
            up: wr(&up_name, [f, d], &all([f, d]), Part::Whole)?,
            down: wr(&down_name, [d, f], &all([d, f]), Part::Whole)?,
        });
    }
    let norm = whole(format!("{prefix}norm.weight"), &[d])?;
    Ok(Qwen35Params {
        embed,
        layers,
        norm,
    })
}

/// [`load_hf`] of the single-file base at `path`, only if that file is
/// `expected` ([`verify_base_file`]: the file's name and sha256, a sharded
/// name refused, one-of-one allowed). The opt-in pin of a LoRA run's frozen
/// base: `expected` is the [`BaseIdentity`] the adapter checkpoint records.
///
/// A mismatch is refused before any tensor is allocated and before the
/// budget is charged or even checked. The cost is one extra read of the whole
/// file, in bounded chunks, before the load's own reads: about 4.5 GB at 2B,
/// on the order of 10 to 20 s at the bench's SHA-256 throughput (inferred).
/// The hashed handle is the one parsed, so the bytes loaded are the bytes
/// hashed. The quantizer record is checked for shape only: the file holds no
/// record to compare it with.
///
/// Errors are [`AdapterError`]: [`AdapterError::BaseFileMismatch`],
/// [`AdapterError::BaseMismatch`], [`AdapterError::ShardedBase`],
/// [`AdapterError::InvalidField`] and [`AdapterError::Unreadable`] from the
/// pin or the header parse, [`AdapterError::Core`] from [`load_hf`].
pub fn load_hf_pinned(
    spec: &Qwen35Spec,
    path: &Path,
    expected: &BaseIdentity,
    prefix: &str,
    linears: DType,
    table: DType,
    budget: &Budget,
) -> Result<Qwen35Params<Tensor>, AdapterError> {
    let file = verify_base_file(path, expected)?;
    let st = SafeTensors::from_file(file).map_err(|e| AdapterError::Unreadable {
        file: expected.file_name.clone(),
        detail: e.detail().to_string(),
    })?;
    Ok(load_hf(spec, &st, prefix, linears, table, budget)?)
}

/// [`load_hf_pinned`] straight onto `backend` ([`place_hf`]): the same pin,
/// checked the same way before anything is allocated or charged, then every
/// tensor decoded into the backend's own memory, charged to its budget, with
/// no host tower. Errors as for [`load_hf_pinned`], [`AdapterError::Core`]
/// from [`place_hf`].
pub fn place_hf_pinned<B: BackendCore + ?Sized>(
    backend: &B,
    spec: &Qwen35Spec,
    path: &Path,
    expected: &BaseIdentity,
    prefix: &str,
    linears: DType,
    table: DType,
) -> Result<Qwen35Params<Tensor>, AdapterError> {
    let file = verify_base_file(path, expected)?;
    let st = SafeTensors::from_file(file).map_err(|e| AdapterError::Unreadable {
        file: expected.file_name.clone(),
        detail: e.detail().to_string(),
    })?;
    Ok(place_hf(
        backend,
        spec,
        &Arc::new(st),
        prefix,
        linears,
        table,
    )?)
}

/// Element batch size decoded per SIMD call before writing into a [`HostSink`].
/// 4096 `f32`s = 16 KiB on the stack, well within any worker thread's stack.
const SIMD_DECODE_BATCH: usize = 4096;

/// Width in bytes of a floating-point [`StDtype`] this crate decodes.
fn stored_float_width(stored: StDtype) -> usize {
    match stored {
        StDtype::F32 => 4,
        StDtype::BF16 | StDtype::F16 => 2,
        _ => unreachable!("stored_float validated F32/BF16/F16"),
    }
}

/// Bulk-decodes `bytes` (whose length must be a multiple of
/// `stored_float_width(stored)`) into `sink` using `ojas_simd`.
fn decode_bulk_into_sink(
    bytes: &[u8],
    stored: StDtype,
    sink: &mut HostSink<'_>,
) -> Result<(), OjasError> {
    let width = stored_float_width(stored);
    debug_assert_eq!(bytes.len() % width, 0);
    let total_elems = bytes.len() / width;
    if total_elems == 0 {
        return Ok(());
    }
    match sink {
        HostSink::F32(s) => {
            let mut scratch = [0.0f32; SIMD_DECODE_BATCH];
            let mut done = 0usize;
            while done < total_elems {
                let n = (total_elems - done).min(SIMD_DECODE_BATCH);
                let src = &bytes[done * width..(done + n) * width];
                let dst = &mut scratch[..n];
                match stored {
                    StDtype::F32 => ojas_simd::decode_f32_le_to_f32(src, dst),
                    StDtype::BF16 => ojas_simd::decode_bf16_le_to_f32(src, dst),
                    StDtype::F16 => ojas_simd::decode_f16_le_to_f32(src, dst),
                    _ => unreachable!("stored_float validated F32/BF16/F16"),
                }
                s.write_slice(dst);
                done += n;
            }
            Ok(())
        }
        HostSink::Bf16(s) => {
            let mut scratch = [0u16; SIMD_DECODE_BATCH];
            let mut done = 0usize;
            while done < total_elems {
                let n = (total_elems - done).min(SIMD_DECODE_BATCH);
                let src = &bytes[done * width..(done + n) * width];
                let dst = &mut scratch[..n];
                match stored {
                    StDtype::F32 => ojas_simd::decode_f32_le_to_bf16(src, dst),
                    StDtype::BF16 => ojas_simd::decode_bf16_le_to_u16(src, dst),
                    StDtype::F16 => ojas_simd::decode_f16_le_to_bf16(src, dst),
                    _ => unreachable!("stored_float validated F32/BF16/F16"),
                }
                s.write_slice(dst);
                done += n;
            }
            Ok(())
        }
        HostSink::F16(_) => Err(OjasError::Dtype {
            op: LOAD_OP,
            expected: DType::Bf16,
            got: DType::F16,
        }),
    }
}

/// Streams exactly `elems` elements of `stored` sequentially from `stream`,
/// handling arbitrary chunk-boundary splits (including mid-element splits),
/// and bulk-decodes them into `sink`.
fn stream_decode_into_sink(
    stream: &mut SafeTensorsStream,
    name: &str,
    stored: StDtype,
    elems: usize,
    sink: &mut HostSink<'_>,
) -> Result<(), OjasError> {
    let width = stored_float_width(stored);
    let mut rem_bytes = elems
        .checked_mul(width)
        .ok_or_else(|| refuse(LOAD_OP, format!("{name}: element byte length overflows")))?;
    let mut carry = [0u8; 4];
    let mut carry_len = 0usize;

    while rem_bytes > 0 {
        let mut chunk = stream
            .next_chunk(rem_bytes)
            .map_err(|e| refuse(LOAD_OP, format!("{name}: {e}")))?;
        if chunk.is_empty() {
            return Err(refuse(
                LOAD_OP,
                format!("{name}: unexpected EOF with {rem_bytes} bytes remaining"),
            ));
        }
        rem_bytes -= chunk.len();

        if carry_len > 0 {
            let need = width - carry_len;
            let take = need.min(chunk.len());
            carry[carry_len..carry_len + take].copy_from_slice(&chunk[..take]);
            carry_len += take;
            chunk = &chunk[take..];
            if carry_len == width {
                decode_bulk_into_sink(&carry[..width], stored, sink)?;
                carry_len = 0;
            }
        }

        let whole_bytes = (chunk.len() / width) * width;
        if whole_bytes > 0 {
            decode_bulk_into_sink(&chunk[..whole_bytes], stored, sink)?;
        }
        let tail = &chunk[whole_bytes..];
        if !tail.is_empty() {
            carry[..tail.len()].copy_from_slice(tail);
            carry_len = tail.len();
        }
    }
    debug_assert_eq!(carry_len, 0);
    Ok(())
}

/// One output tensor slot in [`Qwen35Params`], keyed by layer and role so the
/// offset-sorted streaming planner can populate slots in file order and
/// assemble [`Qwen35Params`] deterministically after EOF verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum StreamSlot {
    Embed,
    Norm,
    LayerInputNorm(usize),
    LayerPostNorm(usize),
    LayerGate(usize),
    LayerUp(usize),
    LayerDown(usize),
    GdnWq(usize),
    GdnWk(usize),
    GdnWv(usize),
    GdnConvQ(usize),
    GdnConvK(usize),
    GdnConvV(usize),
    GdnWz(usize),
    GdnWa(usize),
    GdnWb(usize),
    GdnALog(usize),
    GdnDtBias(usize),
    GdnNorm(usize),
    GdnOut(usize),
    AttnWq(usize),
    AttnWgate(usize),
    AttnWk(usize),
    AttnWv(usize),
    AttnQNorm(usize),
    AttnKNorm(usize),
    AttnWo(usize),
}

/// One file-offset-ordered work item for single-pass streaming placement.
enum PlanItem {
    /// A single contiguous byte range in the safetensors payload decoded into
    /// one output tensor slot (covers all dense tensors, `in_proj_qkv` row
    /// blocks, and `conv1d` channel blocks).
    Contiguous {
        file_begin: u64,
        file_end: u64,
        name: String,
        stored: StDtype,
        storage: DType,
        shape: Vec<usize>,
        elems: usize,
        slot: StreamSlot,
    },
    /// `self_attn.q_proj.weight`: `heads` interleaved pairs of `(head_elems
    /// query, head_elems gate)` rows spanning `[file_begin, file_end)`.
    InterleavedQProj {
        file_begin: u64,
        file_end: u64,
        name: String,
        stored: StDtype,
        storage: DType,
        shape: [usize; 2],
        heads: usize,
        head_elems: usize,
        query_slot: StreamSlot,
        gate_slot: StreamSlot,
    },
}

impl PlanItem {
    fn file_begin(&self) -> u64 {
        match self {
            PlanItem::Contiguous { file_begin, .. }
            | PlanItem::InterleavedQProj { file_begin, .. } => *file_begin,
        }
    }

    fn file_end(&self) -> u64 {
        match self {
            PlanItem::Contiguous { file_end, .. } | PlanItem::InterleavedQProj { file_end, .. } => {
                *file_end
            }
        }
    }
}

struct ContiguousStreamSource {
    stream: Arc<Mutex<SafeTensorsStream>>,
    name: String,
    stored: StDtype,
    elems: usize,
}

impl HostSource for ContiguousStreamSource {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        let mut guard = self.stream.lock().map_err(|_| {
            refuse(
                LOAD_OP,
                format!("{}: stream mutex poisoned during upload", self.name),
            )
        })?;
        stream_decode_into_sink(&mut guard, &self.name, self.stored, self.elems, sink)
    }
}

/// Streams `q_proj.weight` sequentially once: decodes each head's query rows
/// straight into `wq`'s [`HostSink`] while capturing only that tensor's raw
/// encoded gate bytes into `gate_raw` for immediate upload to `wgate`.
struct QProjQuerySource {
    stream: Arc<Mutex<SafeTensorsStream>>,
    name: String,
    stored: StDtype,
    heads: usize,
    head_elems: usize,
    gate_raw: Arc<Mutex<Vec<u8>>>,
}

impl HostSource for QProjQuerySource {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        let width = stored_float_width(self.stored);
        let head_bytes = self
            .head_elems
            .checked_mul(width)
            .ok_or_else(|| refuse(LOAD_OP, format!("{}: head byte size overflows", self.name)))?;
        let mut stream_guard = self.stream.lock().map_err(|_| {
            refuse(
                LOAD_OP,
                format!("{}: stream mutex poisoned during q_proj upload", self.name),
            )
        })?;
        let mut gate_guard = self.gate_raw.lock().map_err(|_| {
            refuse(
                LOAD_OP,
                format!("{}: gate buffer mutex poisoned", self.name),
            )
        })?;
        for h in 0..self.heads {
            stream_decode_into_sink(
                &mut stream_guard,
                &self.name,
                self.stored,
                self.head_elems,
                sink,
            )?;
            let dst_start = h * head_bytes;
            stream_guard
                .read_exact_bytes(&mut gate_guard[dst_start..dst_start + head_bytes])
                .map_err(|e| refuse(LOAD_OP, format!("{}: {e}", self.name)))?;
        }
        Ok(())
    }
}

/// Bulk-decodes raw little-endian bytes already read from `q_proj.weight`'s
/// gate runs straight into `wgate`'s [`HostSink`].
struct RawBytesSource {
    bytes: Vec<u8>,
    stored: StDtype,
}

impl HostSource for RawBytesSource {
    fn write(&mut self, sink: &mut HostSink<'_>) -> Result<(), OjasError> {
        decode_bulk_into_sink(&self.bytes, self.stored, sink)
    }
}

/// Builds the offset-sorted assembly plan for every tensor of `spec`, after
/// validating all required HF tensor headers and checking `budget` room.
fn build_streaming_plan(
    spec: &Qwen35Spec,
    stream: &SafeTensorsStream,
    prefix: &str,
    linears: DType,
    table: DType,
    budget: &Budget,
) -> Result<Vec<PlanItem>, OjasError> {
    let names = hf_tensors(spec, prefix);
    let storage_of = |kind: HfKind| match kind {
        HfKind::Table => table,
        HfKind::Linear => linears,
        HfKind::Plain => DType::F32,
    };
    let mut total = 0u64;
    for want in &names {
        let info = stream
            .info(&want.name)
            .map_err(|e| refuse(LOAD_OP, format!("{}: {e}", want.name)))?;
        let got: Vec<usize> = info.shape.iter().map(|&n| n as usize).collect();
        if got != want.shape {
            return Err(refuse(
                LOAD_OP,
                format!("{}: shape {got:?}, expected {:?}", want.name, want.shape),
            ));
        }
        if !matches!(info.dtype, StDtype::F32 | StDtype::BF16 | StDtype::F16) {
            return Err(refuse(
                LOAD_OP,
                format!(
                    "{}: {:?} is not a floating-point tensor this crate decodes",
                    want.name, info.dtype
                ),
            ));
        }
        let bytes = u64::try_from(shape_product(&want.shape)?)
            .ok()
            .and_then(|n| n.checked_mul(storage_of(want.kind).size() as u64))
            .ok_or_else(|| refuse(LOAD_OP, format!("{}: byte size overflows", want.name)))?;
        total = total
            .checked_add(bytes)
            .ok_or_else(|| refuse(LOAD_OP, "total parameter bytes overflow".to_string()))?;
    }
    budget.check_room(total)?;

    let mut plan = Vec::with_capacity(names.len() + spec.layers.len() * 4);

    let push_slice = |plan: &mut Vec<PlanItem>,
                      name: String,
                      storage: DType,
                      shape: Vec<usize>,
                      elem_offset: usize,
                      elems: usize,
                      slot: StreamSlot|
     -> Result<(), OjasError> {
        let info = stream
            .info(&name)
            .map_err(|e| refuse(LOAD_OP, format!("{name}: {e}")))?;
        let width = stored_float_width(info.dtype) as u64;
        let byte_off = u64::try_from(elem_offset)
            .ok()
            .and_then(|o| o.checked_mul(width))
            .ok_or_else(|| refuse(LOAD_OP, format!("{name}: offset overflows u64")))?;
        let byte_len = u64::try_from(elems)
            .ok()
            .and_then(|l| l.checked_mul(width))
            .ok_or_else(|| refuse(LOAD_OP, format!("{name}: byte length overflows u64")))?;
        let file_begin = info
            .begin
            .checked_add(byte_off)
            .ok_or_else(|| refuse(LOAD_OP, format!("{name}: file_begin overflows u64")))?;
        let file_end = file_begin
            .checked_add(byte_len)
            .ok_or_else(|| refuse(LOAD_OP, format!("{name}: file_end overflows u64")))?;
        if file_end > info.end {
            return Err(refuse(
                LOAD_OP,
                format!(
                    "{name}: planned slice [{file_begin}, {file_end}) exceeds tensor end {}",
                    info.end
                ),
            ));
        }
        plan.push(PlanItem::Contiguous {
            file_begin,
            file_end,
            name,
            stored: info.dtype,
            storage,
            shape,
            elems,
            slot,
        });
        Ok(())
    };

    let push_whole = |plan: &mut Vec<PlanItem>,
                      name: String,
                      storage: DType,
                      shape: &[usize],
                      slot: StreamSlot|
     -> Result<(), OjasError> {
        let elems = shape_product(shape)?;
        push_slice(plan, name, storage, shape.to_vec(), 0, elems, slot)
    };

    let d = spec.hidden;
    let f = spec.intermediate;
    push_whole(
        &mut plan,
        names[0].name.clone(),
        table,
        &[spec.vocab, d],
        StreamSlot::Embed,
    )?;

    for (i, kind) in spec.layers.iter().enumerate() {
        let l = format!("{prefix}layers.{i}.");
        push_whole(
            &mut plan,
            format!("{l}input_layernorm.weight"),
            DType::F32,
            &[d],
            StreamSlot::LayerInputNorm(i),
        )?;
        match kind {
            Qwen35Mixer::GatedDeltaNet => {
                let m = format!("{l}linear_attn.");
                let chans = spec.gdn_qkv_channels();
                let (h, dv, k) = (spec.gdn_heads, spec.gdn_value_dim, spec.conv_width);
                let w = format!("{m}in_proj_qkv.weight");
                let c = format!("{m}conv1d.weight");
                let qkv_slots = [
                    StreamSlot::GdnWq(i),
                    StreamSlot::GdnWk(i),
                    StreamSlot::GdnWv(i),
                ];
                let conv_slots = [
                    StreamSlot::GdnConvQ(i),
                    StreamSlot::GdnConvK(i),
                    StreamSlot::GdnConvV(i),
                ];
                let mut before = 0usize;
                for b in 0..3 {
                    push_slice(
                        &mut plan,
                        w.clone(),
                        linears,
                        vec![chans[b], d],
                        before * d,
                        chans[b] * d,
                        qkv_slots[b],
                    )?;
                    push_slice(
                        &mut plan,
                        c.clone(),
                        DType::F32,
                        vec![chans[b], k],
                        before * k,
                        chans[b] * k,
                        conv_slots[b],
                    )?;
                    before += chans[b];
                }
                push_whole(
                    &mut plan,
                    format!("{m}in_proj_z.weight"),
                    linears,
                    &[h * dv, d],
                    StreamSlot::GdnWz(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}in_proj_a.weight"),
                    linears,
                    &[h, d],
                    StreamSlot::GdnWa(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}in_proj_b.weight"),
                    linears,
                    &[h, d],
                    StreamSlot::GdnWb(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}A_log"),
                    DType::F32,
                    &[h],
                    StreamSlot::GdnALog(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}dt_bias"),
                    DType::F32,
                    &[h],
                    StreamSlot::GdnDtBias(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}norm.weight"),
                    DType::F32,
                    &[dv],
                    StreamSlot::GdnNorm(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}out_proj.weight"),
                    linears,
                    &[d, h * dv],
                    StreamSlot::GdnOut(i),
                )?;
            }
            Qwen35Mixer::Attention => {
                let m = format!("{l}self_attn.");
                let (hq, hkv, hd) = (spec.q_heads, spec.kv_heads, spec.head_dim);
                let q_proj = format!("{m}q_proj.weight");
                let info = stream
                    .info(&q_proj)
                    .map_err(|e| refuse(LOAD_OP, format!("{q_proj}: {e}")))?;
                plan.push(PlanItem::InterleavedQProj {
                    file_begin: info.begin,
                    file_end: info.end,
                    name: q_proj,
                    stored: info.dtype,
                    storage: linears,
                    shape: [hq * hd, d],
                    heads: hq,
                    head_elems: hd * d,
                    query_slot: StreamSlot::AttnWq(i),
                    gate_slot: StreamSlot::AttnWgate(i),
                });
                push_whole(
                    &mut plan,
                    format!("{m}k_proj.weight"),
                    linears,
                    &[hkv * hd, d],
                    StreamSlot::AttnWk(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}v_proj.weight"),
                    linears,
                    &[hkv * hd, d],
                    StreamSlot::AttnWv(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}q_norm.weight"),
                    DType::F32,
                    &[hd],
                    StreamSlot::AttnQNorm(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}k_norm.weight"),
                    DType::F32,
                    &[hd],
                    StreamSlot::AttnKNorm(i),
                )?;
                push_whole(
                    &mut plan,
                    format!("{m}o_proj.weight"),
                    linears,
                    &[d, hq * hd],
                    StreamSlot::AttnWo(i),
                )?;
            }
        }
        push_whole(
            &mut plan,
            format!("{l}post_attention_layernorm.weight"),
            DType::F32,
            &[d],
            StreamSlot::LayerPostNorm(i),
        )?;
        push_whole(
            &mut plan,
            format!("{l}mlp.gate_proj.weight"),
            linears,
            &[f, d],
            StreamSlot::LayerGate(i),
        )?;
        push_whole(
            &mut plan,
            format!("{l}mlp.up_proj.weight"),
            linears,
            &[f, d],
            StreamSlot::LayerUp(i),
        )?;
        push_whole(
            &mut plan,
            format!("{l}mlp.down_proj.weight"),
            linears,
            &[d, f],
            StreamSlot::LayerDown(i),
        )?;
    }
    push_whole(
        &mut plan,
        format!("{prefix}norm.weight"),
        DType::F32,
        &[d],
        StreamSlot::Norm,
    )?;

    plan.sort_by_key(PlanItem::file_begin);
    for pair in plan.windows(2) {
        if pair[0].file_end() > pair[1].file_begin() {
            return Err(refuse(
                LOAD_OP,
                format!(
                    "overlapping tensor plan ranges [{}, {}) and [{}, {})",
                    pair[0].file_begin(),
                    pair[0].file_end(),
                    pair[1].file_begin(),
                    pair[1].file_end()
                ),
            ));
        }
    }
    Ok(plan)
}

/// Assembles [`Qwen35Params`] from populated streaming slots after EOF
/// verification has succeeded.
fn assemble_streamed_params(
    spec: &Qwen35Spec,
    mut slots: BTreeMap<StreamSlot, Tensor>,
) -> Result<Qwen35Params<Tensor>, OjasError> {
    let mut take = |slot: StreamSlot| -> Result<Tensor, OjasError> {
        slots
            .remove(&slot)
            .ok_or_else(|| refuse(LOAD_OP, format!("missing streamed tensor slot {slot:?}")))
    };
    let embed = take(StreamSlot::Embed)?;
    let mut layers = Vec::with_capacity(spec.layers.len());
    for (i, kind) in spec.layers.iter().enumerate() {
        let input_norm = take(StreamSlot::LayerInputNorm(i))?;
        let mixer = match kind {
            Qwen35Mixer::GatedDeltaNet => MixerParams::GatedDeltaNet(GdnParams {
                wq: take(StreamSlot::GdnWq(i))?,
                wk: take(StreamSlot::GdnWk(i))?,
                wv: take(StreamSlot::GdnWv(i))?,
                conv_q: take(StreamSlot::GdnConvQ(i))?,
                conv_k: take(StreamSlot::GdnConvK(i))?,
                conv_v: take(StreamSlot::GdnConvV(i))?,
                wz: take(StreamSlot::GdnWz(i))?,
                wa: take(StreamSlot::GdnWa(i))?,
                wb: take(StreamSlot::GdnWb(i))?,
                a_log: take(StreamSlot::GdnALog(i))?,
                dt_bias: take(StreamSlot::GdnDtBias(i))?,
                norm: take(StreamSlot::GdnNorm(i))?,
                out: take(StreamSlot::GdnOut(i))?,
            }),
            Qwen35Mixer::Attention => MixerParams::Attention(AttnParams {
                wq: take(StreamSlot::AttnWq(i))?,
                wgate: take(StreamSlot::AttnWgate(i))?,
                wk: take(StreamSlot::AttnWk(i))?,
                wv: take(StreamSlot::AttnWv(i))?,
                q_norm: take(StreamSlot::AttnQNorm(i))?,
                k_norm: take(StreamSlot::AttnKNorm(i))?,
                wo: take(StreamSlot::AttnWo(i))?,
            }),
        };
        let post_norm = take(StreamSlot::LayerPostNorm(i))?;
        let gate = take(StreamSlot::LayerGate(i))?;
        let up = take(StreamSlot::LayerUp(i))?;
        let down = take(StreamSlot::LayerDown(i))?;
        layers.push(LayerParams {
            input_norm,
            mixer,
            post_norm,
            gate,
            up,
            down,
        });
    }
    let norm = take(StreamSlot::Norm)?;
    Ok(Qwen35Params {
        embed,
        layers,
        norm,
    })
}

/// Single-pass fused SHA-256 verification and streaming placement of a pinned
/// Hugging Face checkpoint onto `backend`.
///
/// Unlike [`place_hf_pinned`], which reads the entire file once to verify
/// SHA-256 before reserving any [`Budget`] and then reads it a second time to
/// decode tensors, this opt-in loader opens the regular file once, streams
/// every byte sequentially from byte 0 to EOF in multi-megabyte chunks through
/// hardware-accelerated SHA-256 while decoding and uploading text-tower tensors
/// in ascending file-offset order, skips decoding unused vision/MTP tensors
/// (while still hashing them), and verifies `FileStamp` and the final SHA-256
/// digest at EOF.
///
/// **Rollback contract:** Tensors are allocated and charged to
/// `backend.budget()` during streaming. No tensor or [`Qwen35Params`] is
/// exposed to the caller until both the full-file SHA-256 digest and the final
/// `FileStamp` check succeed. On any mismatch, `FileStamp` drift, or read
/// error, every allocated tensor is dropped (releasing all `Budget` charges)
/// before returning [`AdapterError::BaseMismatch`] or
/// [`AdapterError::Unreadable`]. Callers requiring zero-allocation refusal on
/// mismatch should retain [`place_hf_pinned`] or [`load_hf_pinned`].
pub fn place_hf_pinned_streaming<B: BackendCore + ?Sized>(
    backend: &B,
    spec: &Qwen35Spec,
    path: &Path,
    expected: &BaseIdentity,
    prefix: &str,
    linears: DType,
    table: DType,
) -> Result<Qwen35Params<Tensor>, AdapterError> {
    place_hf_pinned_streaming_with_stats(
        backend,
        spec,
        path,
        expected,
        prefix,
        linears,
        table,
        STREAM_CHUNK_BYTES,
    )
    .map(|(params, _)| params)
}

/// [`place_hf_pinned_streaming`] with a configurable sequential read chunk size
/// and returning the finalized [`StreamDigest`] (SHA-256 + sequential I/O
/// counters).
#[allow(clippy::too_many_arguments)]
pub fn place_hf_pinned_streaming_with_stats<B: BackendCore + ?Sized>(
    backend: &B,
    spec: &Qwen35Spec,
    path: &Path,
    expected: &BaseIdentity,
    prefix: &str,
    linears: DType,
    table: DType,
    chunk_bytes: usize,
) -> Result<(Qwen35Params<Tensor>, StreamDigest), AdapterError> {
    let found_name = check_base_name(path, expected)?;
    check_storages(linears, table)?;
    spec.validate()?;

    let stream = SafeTensorsStream::open_with_options(path, None, chunk_bytes).map_err(|e| {
        AdapterError::Unreadable {
            file: found_name.clone(),
            detail: e.detail().to_string(),
        }
    })?;
    let plan = build_streaming_plan(spec, &stream, prefix, linears, table, backend.budget())?;

    let stream = Arc::new(Mutex::new(stream));
    let mut slots: BTreeMap<StreamSlot, Tensor> = BTreeMap::new();

    for item in plan {
        // Advance sequentially over any unused tensor bytes (e.g. vision tower
        // or MTP block) before this item, hashing them without decoding.
        let file_begin = item.file_begin();
        {
            let mut guard = stream.lock().map_err(|_| AdapterError::Unreadable {
                file: found_name.clone(),
                detail: "stream mutex poisoned".to_string(),
            })?;
            let pos = guard.data_pos();
            if pos < file_begin {
                guard
                    .skip(file_begin - pos)
                    .map_err(|e| AdapterError::Unreadable {
                        file: found_name.clone(),
                        detail: e.detail().to_string(),
                    })?;
            }
            debug_assert_eq!(guard.data_pos(), file_begin);
        }

        match item {
            PlanItem::Contiguous {
                name,
                stored,
                storage,
                shape,
                elems,
                slot,
                ..
            } => {
                let source = ContiguousStreamSource {
                    stream: Arc::clone(&stream),
                    name,
                    stored,
                    elems,
                };
                let (tensor, _) = ojas_core::upload_from(backend, &shape, storage, source)?;
                slots.insert(slot, tensor);
            }
            PlanItem::InterleavedQProj {
                name,
                stored,
                storage,
                shape,
                heads,
                head_elems,
                query_slot,
                gate_slot,
                ..
            } => {
                let width = stored_float_width(stored);
                let gate_bytes = heads
                    .checked_mul(head_elems)
                    .and_then(|e| e.checked_mul(width))
                    .ok_or_else(|| refuse(LOAD_OP, format!("{name}: gate byte size overflows")))?;
                let mut gate_buf = Vec::new();
                gate_buf.try_reserve_exact(gate_bytes).map_err(|_| {
                    OjasError::CapacityExceeded {
                        requested: gate_bytes as u64,
                        cap: 0,
                        live: 0,
                    }
                })?;
                gate_buf.resize(gate_bytes, 0u8);
                let gate_raw = Arc::new(Mutex::new(gate_buf));
                let q_source = QProjQuerySource {
                    stream: Arc::clone(&stream),
                    name: name.clone(),
                    stored,
                    heads,
                    head_elems,
                    gate_raw: Arc::clone(&gate_raw),
                };
                let (wq, _) = ojas_core::upload_from(backend, &shape, storage, q_source)?;
                slots.insert(query_slot, wq);

                let raw = Arc::try_unwrap(gate_raw)
                    .map_err(|_| refuse(LOAD_OP, format!("{name}: gate buffer still shared")))?
                    .into_inner()
                    .map_err(|_| refuse(LOAD_OP, format!("{name}: gate buffer poisoned")))?;
                let g_source = RawBytesSource { bytes: raw, stored };
                let (wgate, _) = ojas_core::upload_from(backend, &shape, storage, g_source)?;
                slots.insert(gate_slot, wgate);
            }
        }
    }

    // Drain any trailing unused tensors to EOF, verify bytes_hashed == file_len,
    // re-check FileStamp, and finalize SHA-256.
    let stream = Arc::try_unwrap(stream)
        .map_err(|_| AdapterError::Unreadable {
            file: found_name.clone(),
            detail: "stream handle still shared after upload".to_string(),
        })?
        .into_inner()
        .map_err(|_| AdapterError::Unreadable {
            file: found_name.clone(),
            detail: "stream mutex poisoned".to_string(),
        })?;

    let digest = match stream.finish() {
        Ok(d) => d,
        Err(e) => {
            drop(slots);
            return Err(AdapterError::Unreadable {
                file: found_name,
                detail: e.detail().to_string(),
            });
        }
    };

    if digest.sha256_hex != expected.sha256 {
        // Explicitly release every allocated tensor and its Budget charge
        // before returning BaseMismatch.
        drop(slots);
        return Err(AdapterError::BaseMismatch {
            expected: expected.sha256.clone(),
            found: digest.sha256_hex,
        });
    }

    let params = assemble_streamed_params(spec, slots)?;
    Ok((params, digest))
}

/// A resident packed q8 base: the single-file MLX affine q8 checkpoint at `path`, only if it is
/// `expected` ([`verify_base_file`]), read with its ten adapted linears left packed and placed on
/// `backend` ([`ojas_core::AffineQuantized::place`]) and everything else loaded as [`load_hf`]
/// does, with `linears` and `table` the storage of the dense tensors (`in_proj_a`, `in_proj_b`
/// and the tied table) and the same `FrozenWeight::Dense` of them every dense arm holds.
///
/// Steps, each refusing before the next runs:
///
/// 1. the file's name and sha256 ([`AdapterError::BaseFileMismatch`], [`AdapterError::BaseMismatch`],
///    [`AdapterError::ShardedBase`], ...), as [`load_hf_pinned`];
/// 2. `expected.quantizer` must say [`QuantStorage::ResidentPacked`]
///    ([`AdapterError::NotResidentRecord`]), `config` (the base's `config.json`) must name an
///    affine quantisation ([`AdapterError::ResidentQuantizerDisagrees`] when it names none), q4
///    is [`AdapterError::UnsupportedResidentBits`] (it has goldens but no resident path), and
///    the record's `bits` and `group_size` must equal the config's
///    ([`AdapterError::ResidentQuantizerDisagrees`]);
/// 3. a quantised tensor outside the ten adapted kinds is
///    [`AdapterError::UnexpectedQuantised`], named: `in_proj_a`, `in_proj_b`, the table and every
///    norm, convolution, `A_log` and `dt_bias` stay dense;
/// 4. the dense tensors are read as [`load_hf`] reads them, then each of the 13 wrapped weights
///    with [`ojas_io::read_affine_quantized`] at the spec's `[out, in]`, cut into its parts
///    ([`split_rows_affine`], [`deinterleave_affine`]) and placed. A missing `.scales` or
///    `.biases`, a wrapped weight stored dense, and a wrong-shape triple are
///    [`AdapterError::Affine`] with the typed [`ojas_io::AffineLoadError`].
///
/// Memory: every packed read is charged to `budget` and a part is placed as soon as it is cut, so
/// off the CPU the host holds one fused weight at a time and none after it is placed. A budget
/// that cannot hold the dense tensors is refused before they are read.
#[allow(clippy::too_many_arguments)]
pub fn load_hf_q8_pinned<B: Backend + ?Sized>(
    spec: &Qwen35Spec,
    path: &Path,
    expected: &BaseIdentity,
    config: &JsonValue,
    prefix: &str,
    linears: DType,
    table: DType,
    budget: &Budget,
    backend: &B,
) -> Result<Qwen35Params<Tensor, FrozenWeight<Tensor>>, AdapterError> {
    let file = verify_base_file(path, expected)?;
    let st = SafeTensors::from_file(file).map_err(|e| AdapterError::Unreadable {
        file: expected.file_name.clone(),
        detail: e.detail().to_string(),
    })?;
    check_storages(linears, table)?;
    let record = match &expected.quantizer {
        Some(q) if q.storage == QuantStorage::ResidentPacked => q,
        other => {
            return Err(AdapterError::NotResidentRecord {
                found: other.as_ref().map(|q| q.storage),
            })
        }
    };
    let affine = affine_spec_from_config(config)?.ok_or_else(|| {
        AdapterError::ResidentQuantizerDisagrees {
            field: "quantization",
            record: QuantStorage::RESIDENT_PACKED.to_string(),
            config: "no quantization block".to_string(),
        }
    })?;
    if affine.bits() != AffineBits::Q8 {
        return Err(AdapterError::UnsupportedResidentBits {
            bits: affine.bits().bits(),
        });
    }
    if record.bits != Some(affine.bits().bits()) {
        return Err(AdapterError::ResidentQuantizerDisagrees {
            field: "bits",
            record: format!("{:?}", record.bits),
            config: affine.bits().bits().to_string(),
        });
    }
    if record.group_size != affine.group_size().to_string() {
        return Err(AdapterError::ResidentQuantizerDisagrees {
            field: "group_size",
            record: record.group_size.clone(),
            config: affine.group_size().to_string(),
        });
    }
    spec.validate()?;
    refuse_unexpected_quantised(spec, &st, prefix)?;
    let mut packed = PackedReader {
        spec,
        file: &st,
        affine,
        budget,
        backend,
        shapes: hf_tensors(spec, prefix)
            .into_iter()
            .map(|t| (t.name, t.shape))
            .collect(),
        cut: BTreeMap::new(),
    };
    let read = |name: &str, storage: DType, shape: &[usize], runs: &[Run]| {
        load_runs(&st, name, storage, shape, runs, budget)
    };
    load_tower(
        spec,
        &st,
        prefix,
        linears,
        table,
        budget,
        true,
        &read,
        &mut |r| packed.read(r).map(|q| FrozenWeight::Quant(Box::new(q))),
    )
}

/// D8: a tensor the tower holds dense that the file stores quantised. A `<stem>.scales` or
/// `<stem>.biases` whose `<stem>.weight` is not one of the ten adapted kinds' tensors, or a dense
/// tower tensor stored `U32`, is [`AdapterError::UnexpectedQuantised`] naming the tensor. (Real
/// `mlx_lm` output quantises `embed_tokens` and `in_proj_a`/`in_proj_b`; reading them as dense
/// would be reading packed words as floats.)
fn refuse_unexpected_quantised(
    spec: &Qwen35Spec,
    file: &SafeTensors<'_>,
    prefix: &str,
) -> Result<(), AdapterError> {
    let table = hf_tensors(spec, prefix);
    let is_adapted = |stem: &str| {
        let weight = format!("{stem}.weight");
        table
            .iter()
            .any(|t| t.name == weight && is_wrapped_tensor(&t.name))
    };
    for name in file.names() {
        let stem = name
            .strip_suffix(".scales")
            .or_else(|| name.strip_suffix(".biases"));
        if let Some(stem) = stem.filter(|s| !is_adapted(s)) {
            return Err(AdapterError::UnexpectedQuantised {
                name: format!("{stem}.weight"),
            });
        }
    }
    for t in table.iter().filter(|t| !is_wrapped_tensor(&t.name)) {
        let stored = file.info(&t.name).map(|info| info.dtype);
        if stored.is_ok_and(|d| d == StDtype::U32) {
            return Err(AdapterError::UnexpectedQuantised {
                name: t.name.clone(),
            });
        }
    }
    Ok(())
}

/// Reads the wrapped weights of a q8 base: each fused tensor once, cut into its parts, every part
/// placed as soon as it exists. The parts a request did not ask for wait in `cut` for theirs.
struct PackedReader<'a, 's, B: Backend + ?Sized> {
    spec: &'a Qwen35Spec,
    file: &'a SafeTensors<'s>,
    affine: AffineSpec,
    budget: &'a Budget,
    backend: &'a B,
    /// Stored `[out, in]` of every tensor of the tower, by Hugging Face name.
    shapes: BTreeMap<String, Vec<usize>>,
    /// Placed parts not yet asked for, by tensor name and part.
    cut: BTreeMap<(String, u8), PlacedAffine>,
}

impl<B: Backend + ?Sized> PackedReader<'_, '_, B> {
    fn read(&mut self, r: &WrappedRead<'_>) -> Result<PlacedAffine, AdapterError> {
        const OP: &str = "qwen35::load_hf_q8_pinned";
        let key = |part: Part| match part {
            Part::Whole => 0u8,
            Part::Block(i) => 1 + i as u8,
            Part::Query => 4,
            Part::Gate => 5,
        };
        if let Some(q) = self.cut.remove(&(r.name.to_string(), key(r.part))) {
            return Ok(q);
        }
        let &[rows, cols] = self
            .shapes
            .get(r.name)
            .map(Vec::as_slice)
            .ok_or_else(|| refuse(OP, format!("{}: not a tensor of the tower", r.name)))?
        else {
            return Err(refuse(OP, format!("{}: stored shape is not [out, in]", r.name)).into());
        };
        let stem = r
            .name
            .strip_suffix(".weight")
            .ok_or_else(|| refuse(OP, format!("{}: not a .weight", r.name)))?;
        let fused = read_affine_quantized(self.file, stem, self.affine, rows, cols, self.budget)?;
        // The parts of the fused tensor in order, with the key each is asked for by.
        let parts: Vec<(Part, AffineQuantized)> = match r.part {
            Part::Whole => vec![(Part::Whole, fused)],
            Part::Block(_) => {
                let counts = self.spec.gdn_qkv_channels();
                split_rows_affine(&fused, &counts, self.budget)?
                    .into_iter()
                    .enumerate()
                    .map(|(i, q)| (Part::Block(i), q))
                    .collect()
            }
            Part::Query | Part::Gate => {
                let (query, gate) = deinterleave_affine(
                    &fused,
                    self.spec.q_heads,
                    self.spec.head_dim,
                    self.budget,
                )?;
                vec![(Part::Query, query), (Part::Gate, gate)]
            }
        };
        let mut wanted = None;
        for (part, q) in parts {
            if part == r.part && [q.rows(), q.cols()] != r.shape {
                return Err(refuse(
                    OP,
                    format!(
                        "{}: part {part:?} is [{}, {}], the tower holds [{}, {}]",
                        r.name,
                        q.rows(),
                        q.cols(),
                        r.shape[0],
                        r.shape[1]
                    ),
                )
                .into());
            }
            let placed = q.place(self.backend)?;
            if part == r.part {
                wanted = Some(placed);
            } else {
                self.cut.insert((r.name.to_string(), key(part)), placed);
            }
        }
        wanted.ok_or_else(|| {
            refuse(
                OP,
                format!("{}: part {:?} was not produced", r.name, r.part),
            )
            .into()
        })
    }
}

/// One tensor under its Hugging Face name, on the host.
#[derive(Clone, Debug)]
pub struct HfValues {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// `grads` (one tensor per parameter, wherever it lives) read to the host
/// and fused back into the Hugging Face tensors of [`hf_tensors`], in that
/// order: the inverse of [`load_hf`]'s split.
pub fn fuse_grads(
    spec: &Qwen35Spec,
    grads: &Qwen35Params<Tensor>,
    prefix: &str,
    budget: &Budget,
) -> Result<Vec<HfValues>, OjasError> {
    const OP: &str = "qwen35::fuse_grads";
    if grads.layers.len() != spec.layers.len() {
        return Err(refuse(
            OP,
            format!(
                "{} layers for a spec of {}",
                grads.layers.len(),
                spec.layers.len()
            ),
        ));
    }
    let host = |t: &Tensor| t.to_host(budget)?.to_f32_vec();
    let mut values: Vec<Vec<f32>> = Vec::new();
    values.push(host(&grads.embed)?);
    for (l, kind) in grads.layers.iter().zip(&spec.layers) {
        values.push(host(&l.input_norm)?);
        match (&l.mixer, kind) {
            (MixerParams::GatedDeltaNet(m), Qwen35Mixer::GatedDeltaNet) => {
                values.push([host(&m.wq)?, host(&m.wk)?, host(&m.wv)?].concat());
                values.push([host(&m.conv_q)?, host(&m.conv_k)?, host(&m.conv_v)?].concat());
                for t in [&m.wz, &m.wa, &m.wb, &m.a_log, &m.dt_bias, &m.norm, &m.out] {
                    values.push(host(t)?);
                }
            }
            (MixerParams::Attention(m), Qwen35Mixer::Attention) => {
                let (hq, hd) = (spec.q_heads, spec.head_dim);
                values.push(interleave(
                    &host(&m.wq)?,
                    &host(&m.wgate)?,
                    hq,
                    hd,
                    spec.hidden,
                ));
                for t in [&m.wk, &m.wv, &m.q_norm, &m.k_norm, &m.wo] {
                    values.push(host(t)?);
                }
            }
            _ => return Err(refuse(OP, "a layer's mixer is not the spec's".to_string())),
        }
        for t in [&l.post_norm, &l.gate, &l.up, &l.down] {
            values.push(host(t)?);
        }
    }
    values.push(host(&grads.norm)?);
    let table = hf_tensors(spec, prefix);
    if table.len() != values.len() {
        return Err(refuse(
            OP,
            format!("{} tensors for a table of {}", values.len(), table.len()),
        ));
    }
    table
        .into_iter()
        .zip(values)
        .map(|(t, values)| {
            let n: usize = t.shape.iter().product();
            if values.len() != n {
                return Err(refuse(
                    OP,
                    format!(
                        "{}: {} values for shape {:?}",
                        t.name,
                        values.len(),
                        t.shape
                    ),
                ));
            }
            Ok(HfValues {
                name: t.name,
                shape: t.shape,
                values,
            })
        })
        .collect()
}

/// The ten linears the LoRA recipe adapts, per layer kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraKind {
    GdnQkv,
    GdnZ,
    GdnOut,
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    MlpGate,
    MlpUp,
    MlpDown,
}

/// Every [`LoraKind`], in the canonical order of [`Qwen35Lora::sites`]
/// within a layer's mixer, then the MLP.
pub const LORA_KINDS: [LoraKind; 10] = [
    LoraKind::GdnQkv,
    LoraKind::GdnZ,
    LoraKind::GdnOut,
    LoraKind::AttnQ,
    LoraKind::AttnK,
    LoraKind::AttnV,
    LoraKind::AttnO,
    LoraKind::MlpGate,
    LoraKind::MlpUp,
    LoraKind::MlpDown,
];

impl LoraKind {
    /// The Hugging Face module path under a layer, as the checkpoint's
    /// tensor index spells it (`<suffix>.weight` is the tensor).
    pub fn suffix(self) -> &'static str {
        match self {
            Self::GdnQkv => "linear_attn.in_proj_qkv",
            Self::GdnZ => "linear_attn.in_proj_z",
            Self::GdnOut => "linear_attn.out_proj",
            Self::AttnQ => "self_attn.q_proj",
            Self::AttnK => "self_attn.k_proj",
            Self::AttnV => "self_attn.v_proj",
            Self::AttnO => "self_attn.o_proj",
            Self::MlpGate => "mlp.gate_proj",
            Self::MlpUp => "mlp.up_proj",
            Self::MlpDown => "mlp.down_proj",
        }
    }

    pub fn from_suffix(suffix: &str) -> Option<Self> {
        LORA_KINDS.into_iter().find(|k| k.suffix() == suffix)
    }

    fn mixer(self) -> Option<Qwen35Mixer> {
        match self {
            Self::GdnQkv | Self::GdnZ | Self::GdnOut => Some(Qwen35Mixer::GatedDeltaNet),
            Self::AttnQ | Self::AttnK | Self::AttnV | Self::AttnO => Some(Qwen35Mixer::Attention),
            _ => None,
        }
    }
}

/// One adapted linear: where it is and the shape of its Hugging Face
/// tensor, which is one fused weight that the model holds as `out_parts`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraTarget {
    /// The Hugging Face tensor, `<prefix>layers.<i>.<suffix>.weight`.
    pub name: String,
    pub layer: usize,
    pub kind: LoraKind,
    pub in_features: usize,
    /// Output rows of each part the model holds: `[q, k, v]` of
    /// `in_proj_qkv`, `[query, gate]` of `q_proj`, else one.
    pub out_parts: Vec<usize>,
}

impl LoraTarget {
    /// The adapter's module name, the tensor name without `.weight`.
    pub fn module(&self) -> &str {
        self.name.trim_suffix(".weight")
    }

    /// The fused `B` `[out, r]` from its parts, in the fused tensor's row
    /// order (`q_proj` interleaves query and gate rows per head).
    pub fn fuse_b(&self, spec: &Qwen35Spec, parts: &[Vec<f32>], rank: usize) -> Vec<f32> {
        match self.kind {
            LoraKind::AttnQ => interleave(&parts[0], &parts[1], spec.q_heads, spec.head_dim, rank),
            _ => parts.concat(),
        }
    }

    /// [`LoraTarget::fuse_b`]'s inverse.
    pub fn split_b(&self, spec: &Qwen35Spec, fused: &[f32], rank: usize) -> Vec<Vec<f32>> {
        match self.kind {
            LoraKind::AttnQ => {
                let (q, g) = deinterleave(fused, spec.q_heads, spec.head_dim, rank);
                vec![q, g]
            }
            _ => split_rows(fused, rank, &self.out_parts),
        }
    }

    /// This target's merged export weight: the base tensor [`LoraTarget::name`]
    /// of `file` plus `config`'s scaling times the fused `B A` of `site`,
    /// summed in f32 and rounded once to nearest even to a bf16 tensor in the
    /// Hugging Face layout (`[out, in]`, `in_proj_qkv` as `[q | k | v]`,
    /// `q_proj` with query and gate rows interleaved per head). `B` is
    /// [`LoraTarget::fuse_b`] of the site's parts, exactly the inverse of the
    /// split the adapter trains under. See [`crate::lora::merged_weight_bf16`]
    /// for the arithmetic, the refusals and the charge.
    ///
    /// The base is read once into a charged tensor: as stored from a BF16
    /// file, widened exactly from an F32 or F16 one, so the sum has one
    /// rounding whatever the file's dtype (for the quantised arm the file's
    /// bf16 weight is `dequant(Q(W))`). That tensor and the fused `B` are
    /// freed before this returns. The host copies of the `B` parts are
    /// `out * r` f32, uncharged, and gone before the base is read.
    pub fn merged_bf16<B: Backend>(
        &self,
        spec: &Qwen35Spec,
        site: &LoraSite<Tensor>,
        config: &LoraConfig,
        file: &SafeTensors<'_>,
        backend: &B,
    ) -> Result<Tensor, OjasError> {
        const OP: &str = "qwen35::merged_bf16";
        let rank = config.rank();
        let out: usize = self.out_parts.iter().sum();
        if site.b.len() != self.out_parts.len() {
            return Err(refuse(
                OP,
                format!(
                    "{}: {} B parts for {} output parts",
                    self.name,
                    site.b.len(),
                    self.out_parts.len()
                ),
            ));
        }
        for (b, &rows) in site.b.iter().zip(&self.out_parts) {
            if b.shape() != [rows, rank] {
                return Err(refuse(
                    OP,
                    format!(
                        "{}: B part {:?}, expected [{rows}, {rank}]",
                        self.name,
                        b.shape()
                    ),
                ));
            }
        }
        let query_rows = spec.q_heads * spec.head_dim;
        if self.kind == LoraKind::AttnQ && self.out_parts.iter().any(|&rows| rows != query_rows) {
            return Err(refuse(
                OP,
                format!(
                    "{}: parts {:?} are not the spec's {query_rows} rows each",
                    self.name, self.out_parts
                ),
            ));
        }
        let info = file
            .info(&self.name)
            .map_err(|e| refuse(OP, format!("{}: {e}", self.name)))?;
        // A packed q8 weight is not merged (W3-D4): the shape check below would refuse it for
        // its `[out, in/4]` words, which names the wrong problem.
        let scales = format!("{}.scales", self.module());
        if info.dtype == StDtype::U32 || file.names().any(|n| n == scales) {
            return Err(OjasError::Unsupported {
                op: OP,
                detail: format!(
                    "{} is a resident packed q8 weight; the merged export is built over the \
                     fake-quant bf16 file of the same quantisation, dequant(Q(W)) + (alpha/r) B A \
                     (the qwen35_tiny_fq8 route), not over the packed one",
                    self.name
                ),
            });
        }
        let got: Vec<usize> = info.shape.iter().map(|&n| n as usize).collect();
        if got != [out, self.in_features] {
            return Err(refuse(
                OP,
                format!(
                    "{}: shape {got:?}, expected [{out}, {}]",
                    self.name, self.in_features
                ),
            ));
        }
        let storage = match info.dtype {
            StDtype::BF16 => DType::Bf16,
            _ => DType::F32,
        };
        let budget = backend.budget().clone();
        let fused_b = {
            let parts = site
                .b
                .iter()
                .map(Tensor::to_f32_vec)
                .collect::<Result<Vec<_>, _>>()?;
            Tensor::from_f32(&self.fuse_b(spec, &parts, rank), &[out, rank], &budget)?
        };
        let weight = load_runs(
            file,
            &self.name,
            storage,
            &[out, self.in_features],
            &[(0, out * self.in_features)],
            &budget,
        )?;
        Ok(crate::lora::merged_weight_bf16(
            config, &weight, &site.a, &fused_b, backend,
        )?)
    }
}

/// Every [`LoraTarget`] of `spec` for `kinds`, layer by layer in the order
/// of [`Qwen35Lora::sites`], checked against the checkpoint's tensor index:
/// each name must be present with the shape the spec gives. A selected
/// target the index lacks, or has with another shape, is refused by name;
/// nothing is read from tensor data.
pub fn lora_targets(
    spec: &Qwen35Spec,
    file: &SafeTensors<'_>,
    prefix: &str,
    kinds: &[LoraKind],
) -> Result<Vec<LoraTarget>, OjasError> {
    const OP: &str = "qwen35::lora_targets";
    spec.validate()?;
    if kinds.is_empty() {
        return Err(refuse(OP, "no LoRA target selected".to_string()));
    }
    let (d, f) = (spec.hidden, spec.intermediate);
    let [cq, ck, cv] = spec.gdn_qkv_channels();
    let (hq, hkv, hd) = (spec.q_heads, spec.kv_heads, spec.head_dim);
    let hv = spec.gdn_heads * spec.gdn_value_dim;
    let mut out = Vec::new();
    for (layer, mixer) in spec.layers.iter().enumerate() {
        for kind in LORA_KINDS {
            if !kinds.contains(&kind) || kind.mixer().is_some_and(|m| m != *mixer) {
                continue;
            }
            let (inn, parts): (usize, Vec<usize>) = match kind {
                LoraKind::GdnQkv => (d, vec![cq, ck, cv]),
                LoraKind::GdnZ => (d, vec![hv]),
                LoraKind::GdnOut => (hv, vec![d]),
                LoraKind::AttnQ => (d, vec![hq * hd, hq * hd]),
                LoraKind::AttnK | LoraKind::AttnV => (d, vec![hkv * hd]),
                LoraKind::AttnO => (hq * hd, vec![d]),
                LoraKind::MlpGate | LoraKind::MlpUp => (d, vec![f]),
                LoraKind::MlpDown => (f, vec![d]),
            };
            let name = format!("{prefix}layers.{layer}.{}.weight", kind.suffix());
            let info = file.info(&name).map_err(|e| {
                refuse(
                    OP,
                    format!("LoRA target {name} is not in the checkpoint: {e}"),
                )
            })?;
            if !matches!(
                info.dtype,
                ojas_io::StDtype::F32 | ojas_io::StDtype::BF16 | ojas_io::StDtype::F16
            ) {
                return Err(refuse(
                    OP,
                    format!(
                        "LoRA target {name} is stored as {:?}, not a float weight the loader reads",
                        info.dtype
                    ),
                ));
            }
            let got: Vec<usize> = info.shape.iter().map(|&n| n as usize).collect();
            let want = [parts.iter().sum::<usize>(), inn];
            if got != want {
                return Err(refuse(
                    OP,
                    format!("LoRA target {name}: shape {got:?}, expected {want:?}"),
                ));
            }
            out.push(LoraTarget {
                name,
                layer,
                kind,
                in_features: inn,
                out_parts: parts,
            });
        }
    }
    Ok(out)
}

/// One slot per adapted linear, `None` where a linear is not adapted. `S`
/// is whatever sits in a slot: a [`crate::lora::LoraSite`] of host tensors
/// or of graph values, or one mask per site.
#[derive(Clone, Debug)]
pub struct Qwen35Lora<S> {
    pub layers: Vec<LayerLora<S>>,
}

#[derive(Clone, Debug)]
pub struct LayerLora<S> {
    pub mixer: MixerLora<S>,
    pub gate: Option<S>,
    pub up: Option<S>,
    pub down: Option<S>,
}

#[derive(Clone, Debug)]
pub enum MixerLora<S> {
    GatedDeltaNet {
        qkv: Option<S>,
        z: Option<S>,
        out: Option<S>,
    },
    Attention {
        q: Option<S>,
        k: Option<S>,
        v: Option<S>,
        o: Option<S>,
    },
}

impl<S> Qwen35Lora<S> {
    /// Every slot empty, for `spec`.
    pub fn empty(spec: &Qwen35Spec) -> Self {
        let layers = spec
            .layers
            .iter()
            .map(|m| LayerLora {
                mixer: match m {
                    Qwen35Mixer::GatedDeltaNet => MixerLora::GatedDeltaNet {
                        qkv: None,
                        z: None,
                        out: None,
                    },
                    Qwen35Mixer::Attention => MixerLora::Attention {
                        q: None,
                        k: None,
                        v: None,
                        o: None,
                    },
                },
                gate: None,
                up: None,
                down: None,
            })
            .collect();
        Self { layers }
    }

    /// The slot of `kind` in `layer`, or `None` if that layer has no such
    /// linear.
    pub fn slot_mut(&mut self, layer: usize, kind: LoraKind) -> Option<&mut Option<S>> {
        let l = self.layers.get_mut(layer)?;
        Some(match (&mut l.mixer, kind) {
            (MixerLora::GatedDeltaNet { qkv, .. }, LoraKind::GdnQkv) => qkv,
            (MixerLora::GatedDeltaNet { z, .. }, LoraKind::GdnZ) => z,
            (MixerLora::GatedDeltaNet { out, .. }, LoraKind::GdnOut) => out,
            (MixerLora::Attention { q, .. }, LoraKind::AttnQ) => q,
            (MixerLora::Attention { k, .. }, LoraKind::AttnK) => k,
            (MixerLora::Attention { v, .. }, LoraKind::AttnV) => v,
            (MixerLora::Attention { o, .. }, LoraKind::AttnO) => o,
            (_, LoraKind::MlpGate) => &mut l.gate,
            (_, LoraKind::MlpUp) => &mut l.up,
            (_, LoraKind::MlpDown) => &mut l.down,
            _ => return None,
        })
    }

    /// [`Qwen35Lora::slot_mut`] by shared reference.
    pub fn slot(&self, layer: usize, kind: LoraKind) -> Option<&Option<S>> {
        let l = self.layers.get(layer)?;
        Some(match (&l.mixer, kind) {
            (MixerLora::GatedDeltaNet { qkv, .. }, LoraKind::GdnQkv) => qkv,
            (MixerLora::GatedDeltaNet { z, .. }, LoraKind::GdnZ) => z,
            (MixerLora::GatedDeltaNet { out, .. }, LoraKind::GdnOut) => out,
            (MixerLora::Attention { q, .. }, LoraKind::AttnQ) => q,
            (MixerLora::Attention { k, .. }, LoraKind::AttnK) => k,
            (MixerLora::Attention { v, .. }, LoraKind::AttnV) => v,
            (MixerLora::Attention { o, .. }, LoraKind::AttnO) => o,
            (_, LoraKind::MlpGate) => &l.gate,
            (_, LoraKind::MlpUp) => &l.up,
            (_, LoraKind::MlpDown) => &l.down,
            _ => return None,
        })
    }

    /// Every filled slot, layer by layer: a mixer's slots in
    /// [`LORA_KINDS`] order, then gate, up, down. This is the order of
    /// [`lora_targets`].
    pub fn sites(&self) -> Vec<&S> {
        let mut out = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                MixerLora::GatedDeltaNet { qkv, z, out: o } => out.extend([qkv, z, o]),
                MixerLora::Attention { q, k, v, o } => out.extend([q, k, v, o]),
            }
            out.extend([&l.gate, &l.up, &l.down]);
        }
        out.into_iter().flatten().collect()
    }

    /// `f` of every filled slot, in [`Qwen35Lora::sites`] order.
    pub fn try_map<T, E>(
        &self,
        f: &mut impl FnMut(&S) -> Result<T, E>,
    ) -> Result<Qwen35Lora<T>, E> {
        let mut m = |s: &Option<S>| s.as_ref().map(&mut *f).transpose();
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mixer = match &l.mixer {
                MixerLora::GatedDeltaNet { qkv, z, out } => MixerLora::GatedDeltaNet {
                    qkv: m(qkv)?,
                    z: m(z)?,
                    out: m(out)?,
                },
                MixerLora::Attention { q, k, v, o } => MixerLora::Attention {
                    q: m(q)?,
                    k: m(k)?,
                    v: m(v)?,
                    o: m(o)?,
                },
            };
            layers.push(LayerLora {
                mixer,
                gate: m(&l.gate)?,
                up: m(&l.up)?,
                down: m(&l.down)?,
            });
        }
        Ok(Qwen35Lora { layers })
    }
}

impl Qwen35Lora<LoraSite<Tensor>> {
    /// A fresh adapter over `targets`: `A` from a [`CounterRng`] seeded
    /// `seed ^ fnv1a(module)` (a site's values depend on the seed and its
    /// name only), every `B` zero.
    pub fn init(
        spec: &Qwen35Spec,
        targets: &[LoraTarget],
        config: &LoraConfig,
        seed: u64,
        budget: &Budget,
    ) -> Result<Self, OjasError> {
        let mut lora = Self::empty(spec);
        for t in targets {
            let mut rng = CounterRng::new(seed ^ fnv1a(t.module().as_bytes()));
            let site = LoraSite::init(config, t.in_features, &t.out_parts, &mut rng, budget)?;
            let slot = lora
                .slot_mut(t.layer, t.kind)
                .ok_or_else(|| refuse("qwen35::lora_init", format!("{}: no such slot", t.name)))?;
            *slot = Some(site);
        }
        Ok(lora)
    }

    /// [`LoraTarget::merged_bf16`] for every target, in `targets` order, each
    /// handed to `sink` under its Hugging Face name and then dropped by the
    /// sink or kept by it: a sink that writes and drops holds one merged
    /// weight at a time. Nothing in `self` or `file` changes.
    ///
    /// Refused before anything is read: a layer count other than the spec's,
    /// a duplicate target, a target whose slot is empty, and an adapter in a
    /// slot no target names (it would be silently left out of the export). A
    /// failure, or an error from `sink`, stops the run; tensors already
    /// handed to `sink` stay with it.
    pub fn merge_bf16<B: Backend>(
        &self,
        spec: &Qwen35Spec,
        targets: &[LoraTarget],
        config: &LoraConfig,
        file: &SafeTensors<'_>,
        backend: &B,
        sink: &mut impl FnMut(&str, Tensor) -> Result<(), OjasError>,
    ) -> Result<(), OjasError> {
        const OP: &str = "qwen35::merge_bf16";
        if self.layers.len() != spec.layers.len() {
            return Err(refuse(
                OP,
                format!(
                    "{} adapter layers for a spec of {}",
                    self.layers.len(),
                    spec.layers.len()
                ),
            ));
        }
        let mut sites = Vec::with_capacity(targets.len());
        for (i, t) in targets.iter().enumerate() {
            if targets[..i].iter().any(|u| u.name == t.name) {
                return Err(refuse(OP, format!("{} is listed twice", t.name)));
            }
            let site = self
                .slot(t.layer, t.kind)
                .and_then(Option::as_ref)
                .ok_or_else(|| refuse(OP, format!("{}: its adapter slot is empty", t.name)))?;
            sites.push(site);
        }
        if self.sites().len() != targets.len() {
            return Err(refuse(
                OP,
                format!(
                    "{} adapters for {} targets: an adapter would be left out",
                    self.sites().len(),
                    targets.len()
                ),
            ));
        }
        for (t, site) in targets.iter().zip(sites) {
            let merged = t.merged_bf16(spec, site, config, file, backend)?;
            sink(&t.name, merged)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleave_inverts_deinterleave() {
        let (heads, d, cols) = (3, 2, 5);
        let v: Vec<f32> = (0..heads * 2 * d * cols).map(|i| i as f32).collect();
        let (q, g) = deinterleave(&v, heads, d, cols);
        // Head 1's query rows start at row 2 d of the fused tensor.
        assert_eq!(q[d * cols], (2 * d * cols) as f32);
        assert_eq!(g[0], (d * cols) as f32);
        assert_eq!(interleave(&q, &g, heads, d, cols), v);
    }

    #[test]
    fn split_rows_cuts_consecutive_blocks() {
        let v: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let parts = split_rows(&v, 2, &[1, 3, 2]);
        assert_eq!(
            parts,
            vec![
                vec![0., 1.],
                vec![2., 3., 4., 5., 6., 7.],
                vec![8., 9., 10., 11.]
            ]
        );
    }

    /// One stored tensor `name` of `dtype` holding `data` as little-endian bytes.
    fn one_tensor(
        name: &str,
        dtype: StDtype,
        elements: usize,
        data: &[u8],
    ) -> SafeTensors<'static> {
        let shape = [elements as u64];
        let bytes = ojas_io::encode_safetensors(
            &[ojas_io::TensorOut {
                name,
                dtype,
                shape: &shape,
                data,
            }],
            &[],
        )
        .unwrap();
        SafeTensors::from_bytes(bytes).unwrap()
    }

    fn f32_file(name: &str, values: &[f32]) -> SafeTensors<'static> {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        one_tensor(name, StDtype::F32, values.len(), &data)
    }

    /// Before, a run list shorter than the output was zero-padded and a longer one panicked on a
    /// slice index; both are refused now, before anything is charged.
    #[test]
    fn load_runs_refuses_runs_that_do_not_cover_the_output() {
        let file = f32_file("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let budget = Budget::new(1 << 20);
        for (runs, covered) in [
            (&[(0usize, 4usize)][..], 4),
            (&[(0, 4), (2, 4)][..], 8),
            (&[][..], 0),
        ] {
            for storage in [DType::F32, DType::Bf16] {
                let err = load_runs(&file, "w", storage, &[2, 3], runs, &budget).unwrap_err();
                assert!(
                    matches!(
                        &err,
                        OjasError::Shape { op: "qwen35::load_hf", detail }
                            if detail == &format!(
                                "w: the runs cover {covered} elements, the output [2, 3] has 6"
                            )
                    ),
                    "{runs:?} as {storage:?}: {err:?}"
                );
                assert_eq!(budget.peak_bytes(), 0, "{runs:?} charged before refusing");
            }
        }
        let overflow = [(0usize, usize::MAX), (0, 1)];
        let err = load_runs(&file, "w", DType::F32, &[2, 3], &overflow, &budget).unwrap_err();
        assert!(
            matches!(&err, OjasError::Shape { detail, .. } if detail.contains("more than usize::MAX")),
            "{err:?}"
        );
    }

    /// A read that fails part way returns the read's own error, not the short-length refusal of
    /// the unfilled output, and the half-decoded output is dropped with its charge.
    #[test]
    fn load_runs_returns_a_failed_read_and_keeps_no_charge() {
        let file = f32_file("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let budget = Budget::new(1 << 20);
        // The first run reads; the second lies past the stored tensor's six elements.
        let runs = [(0usize, 2usize), (5, 2)];
        for storage in [DType::F32, DType::Bf16] {
            let err = load_runs(&file, "w", storage, &[4], &runs, &budget).unwrap_err();
            assert!(
                matches!(
                    &err,
                    OjasError::Shape { op: "qwen35::load_hf", detail }
                        if detail.starts_with("w: ") && !detail.contains("appended")
                ),
                "{storage:?}: {err:?}"
            );
            assert!(
                budget.peak_bytes() > 0,
                "the output was charged before the read"
            );
            assert_eq!(
                budget.live_bytes().unwrap(),
                0,
                "the partial output kept its charge"
            );
        }
    }

    /// Every stored dtype into both storages, in out-of-order runs that cross a read chunk, is
    /// bit for bit the ojas-io conversion of the stored element: NaN payloads, infinities, -0.0,
    /// subnormals, the largest finite and round-to-even ties included.
    #[test]
    fn load_runs_decodes_every_arm_bit_exactly_across_chunks_and_runs() {
        let f32_bits = [
            0x7fc0_0001u32,
            0x7f80_0000,
            0xff80_0000,
            0x8000_0000,
            0x0000_0001,
            0x7f7f_ffff,
            0x3f80_8000,
            0x3f81_8000,
            0x4049_0fdb,
        ];
        let bf16_bits = [
            0x7fc1u16, 0x7f80, 0xff80, 0x8000, 0x0001, 0x7f7f, 0x3f81, 0xc049,
        ];
        let f16_bits = [
            0x7e01u16, 0x7c00, 0xfc00, 0x8000, 0x0001, 0x7bff, 0x3c01, 0xc248,
        ];
        // More elements than one read chunk holds at either width.
        let n = READ_CHUNK_BYTES / 2 + 37;
        let half = n / 2 + 3;
        // The second part of the stored tensor, then the first.
        let runs = [(half, n - half), (0, half)];
        let order: Vec<usize> = (half..n).chain(0..half).collect();
        let budget = Budget::new(1 << 26);

        let stored_f32: Vec<f32> = (0..n)
            .map(|i| f32::from_bits(f32_bits[i % f32_bits.len()]))
            .collect();
        let file = f32_file("w", &stored_f32);
        let got = load_runs(&file, "w", DType::F32, &[n], &runs, &budget).unwrap();
        let want: Vec<u32> = order.iter().map(|&i| stored_f32[i].to_bits()).collect();
        let bits: Vec<u32> = got
            .f32_slice()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(bits, want, "f32 as f32");
        drop(got);
        let got = load_runs(&file, "w", DType::Bf16, &[n], &runs, &budget).unwrap();
        let want: Vec<u16> = order.iter().map(|&i| f32_to_bf16(stored_f32[i])).collect();
        assert_eq!(got.bf16_slice().unwrap(), want, "f32 as bf16");
        drop(got);

        for (dtype, table, widen) in [
            (StDtype::BF16, &bf16_bits, bf16_to_f32 as fn(u16) -> f32),
            (StDtype::F16, &f16_bits, f16_to_f32 as fn(u16) -> f32),
        ] {
            let stored: Vec<u16> = (0..n).map(|i| table[i % table.len()]).collect();
            let data: Vec<u8> = stored.iter().flat_map(|v| v.to_le_bytes()).collect();
            let file = one_tensor("w", dtype, n, &data);
            let got = load_runs(&file, "w", DType::F32, &[n], &runs, &budget).unwrap();
            let want: Vec<u32> = order.iter().map(|&i| widen(stored[i]).to_bits()).collect();
            let bits: Vec<u32> = got
                .f32_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(bits, want, "{dtype:?} as f32");
            drop(got);
            let got = load_runs(&file, "w", DType::Bf16, &[n], &runs, &budget).unwrap();
            let want: Vec<u16> = order
                .iter()
                .map(|&i| match dtype {
                    StDtype::BF16 => stored[i],
                    _ => f32_to_bf16(widen(stored[i])),
                })
                .collect();
            assert_eq!(got.bf16_slice().unwrap(), want, "{dtype:?} as bf16");
            // The output is charged once, at its own size.
            assert_eq!(budget.live_bytes().unwrap(), (n * 2) as u64);
            drop(got);
        }
        assert_eq!(budget.live_bytes().unwrap(), 0);
    }
}
