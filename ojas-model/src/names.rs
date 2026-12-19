//! Parameter names, shapes, init rule and optimizer group: the table in
//! `docs/framework-design.md` §2.
//!
//! Names are nanolab `state_dict` keys, so a torch export loads unchanged.
//! The canonical order is [`param_table`]'s; [`ModelParams::from_flat`] and
//! [`ModelParams::into_flat`] use the same order, and a unit test pins each
//! field to its name.

use ojas_core::OjasError;
use ojas_train::recipe::{optim_group, OptimGroup};

use crate::spec::ModelSpec;

/// nanolab `_init_weights` standard deviation for every `nn.Linear` and
/// `nn.Embedding` weight.
pub const INIT_STD: f32 = 0.02;

/// How a parameter is initialized (nanolab `GPT.__init__`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Init {
    /// `N(0, std^2)`.
    Normal {
        /// Std (`std`).
        std: f32,
    },
    /// `Zeros` variant (zeros).
    Zeros,
    /// `Ones` variant (ones).
    Ones,
}

/// One row of the §2 table.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamInfo {
    /// Name (`name`).
    pub name: String,
    /// Shape (`shape`).
    pub shape: Vec<usize>,
    /// Init (`init`).
    pub init: Init,
    /// `ojas_cpu::optim_group(ndim, embedding)`: the one owner of that policy.
    pub group: OptimGroup,
    /// False only for layer 0's `vr_lambda`: layer 0 has no earlier values
    /// to blend, so the parameter never receives a gradient and the
    /// optimizer skips it, as torch skips a parameter whose `.grad` is None.
    pub trains: bool,
}

impl ParamInfo {
    /// Element count. The spec's [`ModelSpec::validate`] bounds it.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// One block's parameters, in the canonical order of the fields.
///
/// Optional fields (`q_bias`, `k_bias`, `v_bias`, `q_norm`, `k_norm`,
/// `gate_w`, `gate_b`, `vr_lambda`) are `Some` when enabled in [`ModelSpec`]
/// and `None` otherwise.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockParams<V> {
    /// Norm1 (`norm1` / `input_layernorm`).
    pub norm1: V,
    /// Q proj (`q_proj`).
    pub q_proj: V,
    /// Optional Q proj bias (`q_proj.bias`, present when `spec.qkv_bias` is true).
    pub q_bias: Option<V>,
    /// K proj (`k_proj`).
    pub k_proj: V,
    /// Optional K proj bias (`k_proj.bias`, present when `spec.qkv_bias` is true).
    pub k_bias: Option<V>,
    /// V proj (`v_proj`).
    pub v_proj: V,
    /// Optional V proj bias (`v_proj.bias`, present when `spec.qkv_bias` is true).
    pub v_bias: Option<V>,
    /// O proj (`o_proj`).
    pub o_proj: V,
    /// Optional Q norm (`q_norm`, present when `spec.qk_norm` is true).
    pub q_norm: Option<V>,
    /// Optional K norm (`k_norm`, present when `spec.qk_norm` is true).
    pub k_norm: Option<V>,
    /// Optional per-head attention gate weight (`gate_w`, present when `spec.gated_attention` is true).
    pub gate_w: Option<V>,
    /// Optional per-head attention gate bias (`gate_b`, present when `spec.gated_attention` is true).
    pub gate_b: Option<V>,
    /// Optional value residual lambda (`vr_lambda`, present when `spec.value_residual` is true).
    pub vr_lambda: Option<V>,
    /// Norm2 (`norm2` / `post_attention_layernorm`).
    pub norm2: V,
    /// Ffn gate (`ffn_gate` / `mlp.gate_proj`).
    pub ffn_gate: V,
    /// Ffn up (`ffn_up` / `mlp.up_proj`).
    pub ffn_up: V,
    /// Ffn down (`ffn_down` / `mlp.down_proj`).
    pub ffn_down: V,
}

/// Fields per block for a legacy `nanolab-gpt` spec (all custom toggles on, no QKV bias).
pub const BLOCK_PARAMS: usize = 14;

/// Number of parameter tensors per transformer block for `spec`.
pub const fn block_param_count(spec: &ModelSpec) -> usize {
    9 + if spec.qkv_bias { 3 } else { 0 }
        + if spec.qk_norm { 2 } else { 0 }
        + if spec.gated_attention { 2 } else { 0 }
        + if spec.value_residual { 1 } else { 0 }
}

impl<V> BlockParams<V> {
    fn from_iter(spec: &ModelSpec, items: &mut impl Iterator<Item = V>) -> Option<Self> {
        let norm1 = items.next()?;
        let q_proj = items.next()?;
        let q_bias = if spec.qkv_bias {
            Some(items.next()?)
        } else {
            None
        };
        let k_proj = items.next()?;
        let k_bias = if spec.qkv_bias {
            Some(items.next()?)
        } else {
            None
        };
        let v_proj = items.next()?;
        let v_bias = if spec.qkv_bias {
            Some(items.next()?)
        } else {
            None
        };
        let o_proj = items.next()?;
        let (q_norm, k_norm) = if spec.qk_norm {
            (Some(items.next()?), Some(items.next()?))
        } else {
            (None, None)
        };
        let (gate_w, gate_b) = if spec.gated_attention {
            (Some(items.next()?), Some(items.next()?))
        } else {
            (None, None)
        };
        let vr_lambda = if spec.value_residual {
            Some(items.next()?)
        } else {
            None
        };
        let norm2 = items.next()?;
        let ffn_gate = items.next()?;
        let ffn_up = items.next()?;
        let ffn_down = items.next()?;
        Some(Self {
            norm1,
            q_proj,
            q_bias,
            k_proj,
            k_bias,
            v_proj,
            v_bias,
            o_proj,
            q_norm,
            k_norm,
            gate_w,
            gate_b,
            vr_lambda,
            norm2,
            ffn_gate,
            ffn_up,
            ffn_down,
        })
    }

    fn push_into(self, out: &mut Vec<V>) {
        out.push(self.norm1);
        out.push(self.q_proj);
        if let Some(b) = self.q_bias {
            out.push(b);
        }
        out.push(self.k_proj);
        if let Some(b) = self.k_bias {
            out.push(b);
        }
        out.push(self.v_proj);
        if let Some(b) = self.v_bias {
            out.push(b);
        }
        out.push(self.o_proj);
        if let Some(q) = self.q_norm {
            out.push(q);
        }
        if let Some(k) = self.k_norm {
            out.push(k);
        }
        if let Some(gw) = self.gate_w {
            out.push(gw);
        }
        if let Some(gb) = self.gate_b {
            out.push(gb);
        }
        if let Some(vr) = self.vr_lambda {
            out.push(vr);
        }
        out.push(self.norm2);
        out.push(self.ffn_gate);
        out.push(self.ffn_up);
        out.push(self.ffn_down);
    }
}

/// Every parameter of the model. When [`ModelSpec::tie_embeddings`] is true,
/// `lm_head` is `None` and `tok_emb` is also the tied head; when false,
/// `lm_head` holds the separate `[vocab, n_embd]` output projection.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelParams<V> {
    /// Tok emb (`tok_emb` / `model.embed_tokens`).
    pub tok_emb: V,
    /// Blocks (`blocks` / `model.layers`).
    pub blocks: Vec<BlockParams<V>>,
    /// Norm f (`norm_f` / `model.norm`).
    pub norm_f: V,
    /// Lm head (`lm_head`).
    pub lm_head: Option<V>,
}

impl<V> ModelParams<V> {
    /// The output head weight: `lm_head` when untied, otherwise `tok_emb`.
    pub fn head(&self) -> &V {
        self.lm_head.as_ref().unwrap_or(&self.tok_emb)
    }

    /// Build from values in [`param_table`] order. The count must be
    /// `param_count(spec)` (`2 + block_param_count(spec) * n_layer` when tied,
    /// plus 1 for `lm_head.weight` when untied).
    pub fn from_flat(spec: &ModelSpec, flat: Vec<V>) -> Result<Self, OjasError> {
        let want = param_count(spec)?;
        if flat.len() != want {
            return Err(OjasError::Shape {
                op: "ModelParams::from_flat",
                detail: format!("{} values for {want} parameters", flat.len()),
            });
        }
        let mut items = flat.into_iter();
        let missing = || OjasError::Shape {
            op: "ModelParams::from_flat",
            detail: "parameter list ended early".to_string(),
        };
        let tok_emb = items.next().ok_or_else(missing)?;
        let mut blocks = Vec::with_capacity(spec.n_layer);
        for _ in 0..spec.n_layer {
            blocks.push(BlockParams::from_iter(spec, &mut items).ok_or_else(missing)?);
        }
        let norm_f = items.next().ok_or_else(missing)?;
        let lm_head = if spec.tie_embeddings {
            None
        } else {
            Some(items.next().ok_or_else(missing)?)
        };
        Ok(Self {
            tok_emb,
            blocks,
            norm_f,
            lm_head,
        })
    }

    /// Values in [`param_table`] order.
    pub fn into_flat(self) -> Vec<V> {
        let extra = usize::from(self.lm_head.is_some());
        let mut out = Vec::with_capacity(2 + extra + BLOCK_PARAMS * self.blocks.len());
        out.push(self.tok_emb);
        for block in self.blocks {
            block.push_into(&mut out);
        }
        out.push(self.norm_f);
        if let Some(lm_head) = self.lm_head {
            out.push(lm_head);
        }
        out
    }
}

/// `2 + block_param_count(spec) * n_layer` when `tie_embeddings` is true, or
/// `3 + block_param_count(spec) * n_layer` when untied.
pub fn param_count(spec: &ModelSpec) -> Result<usize, OjasError> {
    let base = if spec.tie_embeddings { 2 } else { 3 };
    spec.n_layer
        .checked_mul(block_param_count(spec))
        .and_then(|n| n.checked_add(base))
        .ok_or_else(|| OjasError::OutOfRange {
            op: "param_count",
            detail: "parameter count overflows".to_string(),
        })
}

/// Bytes of every parameter of `spec` as `F32`, from the §2 table.
pub fn param_bytes(spec: &ModelSpec) -> Result<u64, OjasError> {
    param_table(spec)?.iter().try_fold(0u64, |total, info| {
        let elems = ojas_core::shape_product(&info.shape)? as u64;
        elems
            .checked_mul(4)
            .and_then(|b| total.checked_add(b))
            .ok_or_else(|| OjasError::OutOfRange {
                op: "param_bytes",
                detail: "parameter bytes overflow u64".to_string(),
            })
    })
}

/// The parameter table for `spec`, in canonical order.
///
/// Uses `nanolab-gpt` `state_dict` names for [`crate::ModelArch::NanolabGpt`]
/// and Hugging Face `model.*` names for `Llama`, `Qwen2`, and `Mistral`.
pub fn param_table(spec: &ModelSpec) -> Result<Vec<ParamInfo>, OjasError> {
    spec.validate()?;
    let (d, v, hidden) = (spec.n_embd, spec.vocab, spec.hidden);
    let (q, kv, dh, nh) = (spec.q_width(), spec.kv_width(), spec.head_dim, spec.n_head);
    let normal = Init::Normal { std: INIT_STD };
    let is_hf = spec.arch.is_hf();
    let out_proj_init = if is_hf { normal } else { Init::Zeros };
    let mut rows = Vec::with_capacity(param_count(spec)?);
    let mut push = |name: String, shape: Vec<usize>, init: Init, embedding: bool, trains: bool| {
        let group = optim_group(shape.len(), embedding);
        rows.push(ParamInfo {
            name,
            shape,
            init,
            group,
            trains,
        });
    };
    let emb_name = if is_hf {
        "model.embed_tokens.weight"
    } else {
        "tok_emb.weight"
    };
    push(emb_name.into(), vec![v, d], normal, true, true);
    for i in 0..spec.n_layer {
        let (p, m, ffn) = if is_hf {
            (
                format!("model.layers.{i}"),
                format!("model.layers.{i}.self_attn"),
                format!("model.layers.{i}.mlp"),
            )
        } else {
            (
                format!("blocks.{i}"),
                format!("blocks.{i}.mixer"),
                format!("blocks.{i}.ffn"),
            )
        };
        let norm1_name = if is_hf {
            format!("{p}.input_layernorm.weight")
        } else {
            format!("{p}.norm1.weight")
        };
        push(norm1_name, vec![d], Init::Ones, false, true);
        push(
            format!("{m}.q_proj.weight"),
            vec![q, d],
            normal,
            false,
            true,
        );
        if spec.qkv_bias {
            push(
                format!("{m}.q_proj.bias"),
                vec![q],
                Init::Zeros,
                false,
                true,
            );
        }
        push(
            format!("{m}.k_proj.weight"),
            vec![kv, d],
            normal,
            false,
            true,
        );
        if spec.qkv_bias {
            push(
                format!("{m}.k_proj.bias"),
                vec![kv],
                Init::Zeros,
                false,
                true,
            );
        }
        push(
            format!("{m}.v_proj.weight"),
            vec![kv, d],
            normal,
            false,
            true,
        );
        if spec.qkv_bias {
            push(
                format!("{m}.v_proj.bias"),
                vec![kv],
                Init::Zeros,
                false,
                true,
            );
        }
        // `_zero_init_output_projections` for nanolab-gpt; normal for HF.
        push(
            format!("{m}.o_proj.weight"),
            vec![d, q],
            out_proj_init,
            false,
            true,
        );
        if spec.qk_norm {
            push(
                format!("{m}.q_norm.weight"),
                vec![dh],
                Init::Ones,
                false,
                true,
            );
            push(
                format!("{m}.k_norm.weight"),
                vec![dh],
                Init::Ones,
                false,
                true,
            );
        }
        if spec.gated_attention {
            // mixers.py zeroes the gate weight, then `self.apply(_init_weights)`
            // in GPT.__init__ redraws it from N(0, 0.02) and zeroes the bias.
            push(format!("{m}.gate.weight"), vec![nh, d], normal, false, true);
            push(format!("{m}.gate.bias"), vec![nh], Init::Zeros, false, true);
        }
        if spec.value_residual {
            push(
                format!("{m}.vr_lambda"),
                vec![1],
                Init::Zeros,
                false,
                i != 0,
            );
        }
        let norm2_name = if is_hf {
            format!("{p}.post_attention_layernorm.weight")
        } else {
            format!("{p}.norm2.weight")
        };
        push(norm2_name, vec![d], Init::Ones, false, true);
        let (gate_name, up_name, down_name) = if is_hf {
            (
                format!("{ffn}.gate_proj.weight"),
                format!("{ffn}.up_proj.weight"),
                format!("{ffn}.down_proj.weight"),
            )
        } else {
            (
                format!("{ffn}.gate.weight"),
                format!("{ffn}.up.weight"),
                format!("{ffn}.down.weight"),
            )
        };
        push(gate_name, vec![hidden, d], normal, false, true);
        push(up_name, vec![hidden, d], normal, false, true);
        push(down_name, vec![d, hidden], out_proj_init, false, true);
    }
    let norm_f_name = if is_hf {
        "model.norm.weight"
    } else {
        "norm_f.weight"
    };
    push(norm_f_name.into(), vec![d], Init::Ones, false, true);
    if !spec.tie_embeddings {
        push("lm_head.weight".into(), vec![v, d], normal, true, true);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(spec: &ModelSpec) -> Vec<ParamInfo> {
        param_table(spec).unwrap()
    }

    #[test]
    fn each_field_carries_its_nanolab_name() {
        let spec = ModelSpec::tiny();
        let names: Vec<String> = table(&spec).into_iter().map(|p| p.name).collect();
        let p = ModelParams::from_flat(&spec, names.clone()).unwrap();
        assert_eq!(p.tok_emb, "tok_emb.weight");
        assert_eq!(p.norm_f, "norm_f.weight");
        let b = &p.blocks[1];
        let want = [
            (&b.norm1, "blocks.1.norm1.weight"),
            (&b.q_proj, "blocks.1.mixer.q_proj.weight"),
            (&b.k_proj, "blocks.1.mixer.k_proj.weight"),
            (&b.v_proj, "blocks.1.mixer.v_proj.weight"),
            (&b.o_proj, "blocks.1.mixer.o_proj.weight"),
            (b.q_norm.as_ref().unwrap(), "blocks.1.mixer.q_norm.weight"),
            (b.k_norm.as_ref().unwrap(), "blocks.1.mixer.k_norm.weight"),
            (b.gate_w.as_ref().unwrap(), "blocks.1.mixer.gate.weight"),
            (b.gate_b.as_ref().unwrap(), "blocks.1.mixer.gate.bias"),
            (b.vr_lambda.as_ref().unwrap(), "blocks.1.mixer.vr_lambda"),
            (&b.norm2, "blocks.1.norm2.weight"),
            (&b.ffn_gate, "blocks.1.ffn.gate.weight"),
            (&b.ffn_up, "blocks.1.ffn.up.weight"),
            (&b.ffn_down, "blocks.1.ffn.down.weight"),
        ];
        for (got, name) in want {
            assert_eq!(got, name);
        }
        assert_eq!(p.into_flat(), names);
    }

    #[test]
    fn shapes_inits_and_groups_follow_the_design_table() {
        let spec = ModelSpec::nanolab_124m();
        let rows = table(&spec);
        assert_eq!(rows.len(), 2 + 14 * 12);
        let find = |name: &str| rows.iter().find(|r| r.name == name).unwrap();
        let normal = Init::Normal { std: 0.02 };
        let cases: &[(&str, &[usize], Init, OptimGroup)] = &[
            (
                "tok_emb.weight",
                &[50304, 768],
                normal,
                OptimGroup::AdamEmbedding,
            ),
            (
                "blocks.3.norm1.weight",
                &[768],
                Init::Ones,
                OptimGroup::AdamVector,
            ),
            (
                "blocks.3.mixer.q_proj.weight",
                &[768, 768],
                normal,
                OptimGroup::MuonMatrix,
            ),
            (
                "blocks.3.mixer.o_proj.weight",
                &[768, 768],
                Init::Zeros,
                OptimGroup::MuonMatrix,
            ),
            (
                "blocks.3.mixer.q_norm.weight",
                &[64],
                Init::Ones,
                OptimGroup::AdamVector,
            ),
            (
                "blocks.3.mixer.gate.weight",
                &[12, 768],
                normal,
                OptimGroup::MuonMatrix,
            ),
            (
                "blocks.3.mixer.gate.bias",
                &[12],
                Init::Zeros,
                OptimGroup::AdamVector,
            ),
            (
                "blocks.3.mixer.vr_lambda",
                &[1],
                Init::Zeros,
                OptimGroup::AdamVector,
            ),
            (
                "blocks.3.ffn.gate.weight",
                &[2048, 768],
                normal,
                OptimGroup::MuonMatrix,
            ),
            (
                "blocks.3.ffn.up.weight",
                &[2048, 768],
                normal,
                OptimGroup::MuonMatrix,
            ),
            (
                "blocks.3.ffn.down.weight",
                &[768, 2048],
                Init::Zeros,
                OptimGroup::MuonMatrix,
            ),
            ("norm_f.weight", &[768], Init::Ones, OptimGroup::AdamVector),
        ];
        for (name, shape, init, group) in cases {
            let row = find(name);
            assert_eq!(row.shape, *shape, "{name}");
            assert_eq!(row.init, *init, "{name}");
            assert_eq!(row.group, *group, "{name}");
            assert!(row.trains, "{name}");
        }
        let total: usize = rows.iter().map(ParamInfo::numel).sum();
        // nanolab's tied 124M (pytorch-parity-plan): 50304*768 + 12 * per-layer + 768.
        let per_layer = 768 * 2 + 4 * 768 * 768 + 2 * 64 + 12 * 768 + 12 + 1 + 3 * 2048 * 768;
        assert_eq!(total, 50304 * 768 + 12 * per_layer + 768);
    }

    #[test]
    fn only_layer_zero_vr_lambda_is_frozen() {
        let rows = table(&ModelSpec::tiny());
        let frozen: Vec<&str> = rows
            .iter()
            .filter(|r| !r.trains)
            .map(|r| r.name.as_str())
            .collect();
        assert_eq!(frozen, ["blocks.0.mixer.vr_lambda"]);
    }

    #[test]
    fn from_flat_refuses_a_wrong_count() {
        let spec = ModelSpec::tiny();
        let n = param_count(&spec).unwrap();
        assert!(ModelParams::from_flat(&spec, vec![0u8; n - 1]).is_err());
        assert!(ModelParams::from_flat(&spec, vec![0u8; n + 1]).is_err());
        assert!(ModelParams::from_flat(&spec, vec![0u8; n]).is_ok());
    }

    #[test]
    fn hf_architectures_emit_hf_tensor_names_and_round_trip_flat() {
        for (spec, expected_block_params, has_qkv_bias) in [
            (ModelSpec::llama_tiny(), 9, false),
            (ModelSpec::qwen2_tiny(), 12, true),
            (ModelSpec::mistral_tiny(), 9, false),
        ] {
            assert_eq!(block_param_count(&spec), expected_block_params);
            let rows = param_table(&spec).unwrap();
            assert_eq!(rows.len(), param_count(&spec).unwrap());
            assert_eq!(rows[0].name, "model.embed_tokens.weight");
            assert_eq!(rows[1].name, "model.layers.0.input_layernorm.weight");
            let names: Vec<String> = rows.iter().map(|r| r.name.clone()).collect();
            assert_eq!(
                names
                    .iter()
                    .any(|n| n == "model.layers.0.self_attn.q_proj.bias"),
                has_qkv_bias
            );
            assert!(names
                .iter()
                .any(|n| n == "model.layers.0.mlp.gate_proj.weight"));
            assert!(names.iter().any(|n| n == "model.norm.weight"));
            assert_eq!(
                names.iter().any(|n| n == "lm_head.weight"),
                !spec.tie_embeddings
            );

            let structured = ModelParams::from_flat(&spec, names.clone()).unwrap();
            assert_eq!(structured.blocks[0].q_bias.is_some(), has_qkv_bias);
            assert!(structured.blocks[0].q_norm.is_none());
            assert!(structured.blocks[0].gate_w.is_none());
            assert!(structured.blocks[0].vr_lambda.is_none());
            assert_eq!(structured.into_flat(), names);
        }
    }
}
