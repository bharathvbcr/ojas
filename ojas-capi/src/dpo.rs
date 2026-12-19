//! Direct Preference Optimization (`OP_DPO_OPEN`, `OP_DPO_STEP`) over
//! [`ojas_train::dpo::DpoTrainer`] with LoRA adapter toggling via
//! [`ojas_model::ModelLora`].

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ojas_autograd::{Tape, Var};
use ojas_core::step::{
    check_per_entry, AdamWConfig, AdapterMode, BankMode, HiddenGrad, ParamSpec, SequenceJob,
    StepError, StepProvider, StorageDtype,
};
use ojas_core::{Backend, BackendCore, DType, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_data::{PreferencePair, PreferencePairDataset};
use ojas_model::{
    bind_frozen, forward_logits_with_lora, param_table, BlockLora, LoraConfig, LoraPair,
    LoraTargets, ModelLora, ModelParams, ModelSpec, Rope,
};
use ojas_train::dpo::{DpoConfig, DpoError, DpoStepMetrics, DpoTrainer};

use crate::gate::{Check, Gated};
use crate::model::{on_model, Model};
use crate::session;
use crate::wire::{tag, Fields, Kind, Reader};

/// Wire bitmask bits for `wire::LORA_TARGETS`.
const TARGET_Q_PROJ: u32 = 1 << 0;
const TARGET_K_PROJ: u32 = 1 << 1;
const TARGET_V_PROJ: u32 = 1 << 2;
const TARGET_O_PROJ: u32 = 1 << 3;
const TARGET_FFN_GATE: u32 = 1 << 4;
const TARGET_FFN_UP: u32 = 1 << 5;
const TARGET_FFN_DOWN: u32 = 1 << 6;
const TARGET_ALL_MASK: u32 = TARGET_Q_PROJ
    | TARGET_K_PROJ
    | TARGET_V_PROJ
    | TARGET_O_PROJ
    | TARGET_FFN_GATE
    | TARGET_FFN_UP
    | TARGET_FFN_DOWN;

/// Wire size of [`DpoStepMetrics`] returned by `OP_DPO_STEP`:
/// `step: u64, loss: f64, mean_margin: f64, mean_reward_chosen: f64,
///  mean_reward_rejected: f64, reward_accuracy: f64, grad_norm: f64,
///  ref_forward_passes: u64`.
pub const DPO_STEP_OUT_BYTES: usize = 64;

fn decode_lora_targets(mask: u32) -> Result<LoraTargets, String> {
    if mask == 0 {
        return Ok(LoraTargets::qv());
    }
    if (mask & !TARGET_ALL_MASK) != 0 {
        return Err(format!("dpo_open: unknown lora_targets bitmask {mask:#x}"));
    }
    let targets = LoraTargets {
        q_proj: (mask & TARGET_Q_PROJ) != 0,
        k_proj: (mask & TARGET_K_PROJ) != 0,
        v_proj: (mask & TARGET_V_PROJ) != 0,
        o_proj: (mask & TARGET_O_PROJ) != 0,
        ffn_gate: (mask & TARGET_FFN_GATE) != 0,
        ffn_up: (mask & TARGET_FFN_UP) != 0,
        ffn_down: (mask & TARGET_FFN_DOWN) != 0,
    };
    if !targets.any() {
        return Err("dpo_open: lora_targets must select at least one projection".to_string());
    }
    Ok(targets)
}

fn fresh_copy<B: Backend>(backend: &B, t: &Tensor) -> Result<Tensor, OjasError> {
    let host = backend.download(t)?;
    let unique = Tensor::from_f32(host.f32_slice()?, host.shape(), backend.budget())?;
    backend.upload(&unique)
}

fn upload_lora<B: Backend>(
    backend: &B,
    host_lora: ModelLora<Tensor>,
) -> Result<ModelLora<Tensor>, OjasError> {
    let upload_pair = |p: Option<LoraPair<Tensor>>| -> Result<Option<LoraPair<Tensor>>, OjasError> {
        match p {
            None => Ok(None),
            Some(pair) => Ok(Some(LoraPair {
                a: fresh_copy(backend, &pair.a)?,
                b: fresh_copy(backend, &pair.b)?,
                scale: match pair.scale {
                    Some(s) => Some(fresh_copy(backend, &s)?),
                    None => None,
                },
            })),
        }
    };
    let mut blocks = Vec::with_capacity(host_lora.blocks.len());
    for block in host_lora.blocks {
        blocks.push(BlockLora {
            q_proj: upload_pair(block.q_proj)?,
            k_proj: upload_pair(block.k_proj)?,
            v_proj: upload_pair(block.v_proj)?,
            o_proj: upload_pair(block.o_proj)?,
            ffn_gate: upload_pair(block.ffn_gate)?,
            ffn_up: upload_pair(block.ffn_up)?,
            ffn_down: upload_pair(block.ffn_down)?,
        });
    }
    Ok(ModelLora {
        config: host_lora.config,
        enabled: host_lora.enabled,
        blocks,
    })
}

fn lora_trainable_vars(bound: &ModelLora<Var>) -> Vec<Var> {
    let mut vars = Vec::new();
    for block in &bound.blocks {
        for pair in [
            &block.q_proj,
            &block.k_proj,
            &block.v_proj,
            &block.o_proj,
            &block.ffn_gate,
            &block.ffn_up,
            &block.ffn_down,
        ]
        .into_iter()
        .flatten()
        {
            vars.push(pair.a);
            vars.push(pair.b);
        }
    }
    vars
}

fn lora_trainable_tensors_mut(lora: &mut ModelLora<Tensor>) -> Vec<&mut Tensor> {
    let mut out = Vec::new();
    for block in &mut lora.blocks {
        for pair in [
            &mut block.q_proj,
            &mut block.k_proj,
            &mut block.v_proj,
            &mut block.o_proj,
            &mut block.ffn_gate,
            &mut block.ffn_up,
            &mut block.ffn_down,
        ]
        .into_iter()
        .flatten()
        {
            out.push(&mut pair.a);
            out.push(&mut pair.b);
        }
    }
    out
}

fn lora_trainable_tensors(lora: &ModelLora<Tensor>) -> Vec<&Tensor> {
    let mut out = Vec::new();
    for block in &lora.blocks {
        for pair in [
            &block.q_proj,
            &block.k_proj,
            &block.v_proj,
            &block.o_proj,
            &block.ffn_gate,
            &block.ffn_up,
            &block.ffn_down,
        ]
        .into_iter()
        .flatten()
        {
            out.push(&pair.a);
            out.push(&pair.b);
        }
    }
    out
}

fn build_targets_tensor<B: Backend>(
    backend: &B,
    seq_len: usize,
    positions: &[u32],
    targets: &[u32],
) -> Result<Tensor, OjasError> {
    let mut full = vec![u32::MAX; seq_len];
    for (&pos, &tgt) in positions.iter().zip(targets.iter()) {
        full[pos as usize] = tgt;
    }
    Tensor::from_u32(&full, &[seq_len], backend.budget())
}

fn map_ojas_err(err: OjasError) -> StepError {
    StepError::Backend(err.to_string())
}

/// [`StepProvider`] over a GPT [`Model`] with optional [`ModelLora`] adapters.
///
/// When `lora` is `Some`, base weights are frozen and `AdapterMode::Disabled`
/// skips the LoRA branches with zero duplicate base storage. When `lora` is
/// `None`, `ref_base_params` holds a frozen snapshot of the initial base
/// weights so full-model DPO can still score against the frozen reference.
pub struct GptDpoProvider<B: Backend + Clone> {
    backend: B,
    spec: ModelSpec,
    base_params: Vec<Tensor>,
    ref_base_params: Option<Vec<Tensor>>,
    lora: Option<ModelLora<Tensor>>,
    param_specs: Vec<ParamSpec>,
    grads: Vec<Option<Tensor>>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    step: u64,
    last_err: Option<OjasError>,
}

impl<B: Backend + Clone> GptDpoProvider<B> {
    fn open(
        model: &Model<B>,
        lora_enabled: bool,
        lora_cfg: Option<LoraConfig>,
        lora_targets: LoraTargets,
        seed: u64,
    ) -> Result<Self, OjasError> {
        let backend = model.backend.clone();
        let spec = model.spec;
        let current_params = model.params()?;
        let table = param_table(&spec)?;

        // Deep-copy base params onto the backend so DPO training owns its
        // buffers cleanly without aliasing shared resident storage.
        let mut base_params = Vec::with_capacity(current_params.len());
        for t in &current_params {
            base_params.push(fresh_copy(&backend, t)?);
        }

        let (ref_base_params, lora, param_specs, trainable_shapes) = if lora_enabled {
            let cfg = lora_cfg.ok_or_else(|| OjasError::OutOfRange {
                op: "dpo_open",
                detail: "lora_enabled is true but no LoraConfig was provided".into(),
            })?;
            let host_lora = ModelLora::init(&spec, cfg, lora_targets, seed, backend.budget())
                .map_err(OjasError::from)?;
            let dev_lora = upload_lora(&backend, host_lora)?;

            let mut specs = Vec::new();
            for info in &table {
                specs.push(ParamSpec::frozen(
                    &info.name,
                    &info.shape,
                    StorageDtype::F32,
                ));
            }
            let mut shapes = Vec::new();
            for (layer, block) in dev_lora.blocks.iter().enumerate() {
                let pairs: [(&str, &Option<LoraPair<Tensor>>); 7] = [
                    ("q_proj", &block.q_proj),
                    ("k_proj", &block.k_proj),
                    ("v_proj", &block.v_proj),
                    ("o_proj", &block.o_proj),
                    ("ffn_gate", &block.ffn_gate),
                    ("ffn_up", &block.ffn_up),
                    ("ffn_down", &block.ffn_down),
                ];
                for (proj, opt) in pairs {
                    if let Some(pair) = opt {
                        specs.push(ParamSpec::new(
                            format!("blocks.{layer}.{proj}.lora_A"),
                            pair.a.shape(),
                        ));
                        shapes.push(pair.a.shape().to_vec());
                        specs.push(ParamSpec::new(
                            format!("blocks.{layer}.{proj}.lora_B"),
                            pair.b.shape(),
                        ));
                        shapes.push(pair.b.shape().to_vec());
                    }
                }
            }
            (None, Some(dev_lora), specs, shapes)
        } else {
            let mut ref_params = Vec::with_capacity(current_params.len());
            for t in &current_params {
                ref_params.push(fresh_copy(&backend, t)?);
            }
            let mut specs = Vec::with_capacity(table.len());
            let mut shapes = Vec::with_capacity(table.len());
            for info in &table {
                specs.push(ParamSpec::new(&info.name, &info.shape));
                shapes.push(info.shape.clone());
            }
            (Some(ref_params), None, specs, shapes)
        };

        let n_trainable = trainable_shapes.len();
        let mut m = Vec::with_capacity(n_trainable);
        let mut v = Vec::with_capacity(n_trainable);
        for shape in &trainable_shapes {
            let m_zeros = Tensor::zeros(shape, DType::F32, backend.budget())?;
            let v_zeros = Tensor::zeros(shape, DType::F32, backend.budget())?;
            m.push(backend.upload(&m_zeros)?);
            v.push(backend.upload(&v_zeros)?);
        }

        Ok(Self {
            backend,
            spec,
            base_params,
            ref_base_params,
            lora,
            param_specs,
            grads: vec![None; n_trainable],
            m,
            v,
            step: 0,
            last_err: None,
        })
    }

    fn trainable_count(&self) -> usize {
        self.m.len()
    }

    fn record_err(&mut self, err: OjasError) -> StepError {
        let step_err = StepError::Backend(err.to_string());
        self.last_err = Some(err);
        step_err
    }
}

impl<B: Backend + Clone> StepProvider for GptDpoProvider<B> {
    fn parameters(&self) -> &[ParamSpec] {
        &self.param_specs
    }

    fn hidden_size(&self) -> usize {
        self.spec.n_embd
    }

    fn vocab_size(&self) -> usize {
        self.spec.vocab
    }

    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        job.validate(self.spec.vocab)?;
        self.accumulate_signed(job, mode, external)
    }

    fn score_forward(
        &mut self,
        job: &SequenceJob<'_>,
        adapters: AdapterMode,
    ) -> Result<f64, StepError> {
        job.validate(self.spec.vocab)?;
        let n_rows = job.rows.positions.len();
        if n_rows == 0 {
            return Ok(0.0);
        }
        let t = job.tokens.len();
        let ids = match Tensor::from_u32(job.tokens, &[1, t], self.backend.budget()) {
            Ok(v) => v,
            Err(e) => return Err(self.record_err(e)),
        };
        let rope = match Rope::rows_on(&self.spec, 0, t, &self.backend) {
            Ok(v) => v,
            Err(e) => return Err(self.record_err(e)),
        };
        let targets_t =
            match build_targets_tensor(&self.backend, t, job.rows.positions, job.rows.targets) {
                Ok(v) => v,
                Err(e) => return Err(self.record_err(e)),
            };

        let mean_ce_res: Result<f64, OjasError> = (|| {
            let mut tape = Tape::new(&self.backend);
            let (p, bound_lora) = if let Some(lora) = self.lora.as_mut() {
                let p = bind_frozen(&mut tape, &self.spec, &self.base_params)?;
                let bl = match adapters {
                    AdapterMode::Enabled => {
                        lora.set_enabled(true);
                        Some(lora.bind(&mut tape)?)
                    }
                    AdapterMode::Disabled => {
                        lora.set_enabled(false);
                        None
                    }
                };
                (p, bl)
            } else {
                let params = match adapters {
                    AdapterMode::Disabled => {
                        self.ref_base_params.as_ref().unwrap_or(&self.base_params)
                    }
                    AdapterMode::Enabled => &self.base_params,
                };
                let p = bind_frozen(&mut tape, &self.spec, params)?;
                (p, None)
            };

            let logits = forward_logits_with_lora(
                &mut tape,
                &self.spec,
                &p,
                bound_lora.as_ref(),
                &ids,
                &rope,
            )?;
            let logits_2d = tape.reshape(logits, &[t, self.spec.vocab])?;
            let loss = tape.cross_entropy(logits_2d, targets_t, Some(u32::MAX))?;
            let loss_host = self.backend.download(tape.value(loss)?)?;
            Ok(loss_host.f32_slice()?[0] as f64)
        })();

        match mean_ce_res {
            Ok(mean_ce) => Ok(mean_ce * (n_rows as f64)),
            Err(e) => Err(self.record_err(e)),
        }
    }

    fn accumulate_signed(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        job.validate_signed(self.spec.vocab)?;
        if external.is_some() || !job.hidden_at.is_empty() {
            return Err(StepError::Unsupported(
                "GptDpoProvider does not support external hidden gradients".into(),
            ));
        }
        let n_rows = job.rows.positions.len();
        if n_rows == 0 {
            if mode == BankMode::Overwrite {
                self.grads.fill(None);
            }
            return Ok(0.0);
        }

        let t = job.tokens.len();
        let res: Result<f64, OjasError> = (|| {
            let ids = Tensor::from_u32(job.tokens, &[1, t], self.backend.budget())?;
            let rope = Rope::rows_on(&self.spec, 0, t, &self.backend)?;
            let targets_t =
                build_targets_tensor(&self.backend, t, job.rows.positions, job.rows.targets)?;

            let mut tape = Tape::new(&self.backend);
            let (p, bound_lora, trainable_vars) = if let Some(lora) = self.lora.as_mut() {
                lora.set_enabled(true);
                let p = bind_frozen(&mut tape, &self.spec, &self.base_params)?;
                let bl = lora.bind(&mut tape)?;
                let vars = lora_trainable_vars(&bl);
                (p, Some(bl), vars)
            } else {
                let mut flat = Vec::with_capacity(self.base_params.len());
                for param in &self.base_params {
                    flat.push(tape.leaf(param.clone())?);
                }
                let p = ModelParams::from_flat(&self.spec, flat.clone())?;
                (p, None, flat)
            };

            let logits = forward_logits_with_lora(
                &mut tape,
                &self.spec,
                &p,
                bound_lora.as_ref(),
                &ids,
                &rope,
            )?;
            let logits_2d = tape.reshape(logits, &[t, self.spec.vocab])?;
            let loss = tape.cross_entropy(logits_2d, targets_t, Some(u32::MAX))?;
            let loss_host = self.backend.download(tape.value(loss)?)?;
            let mean_ce = loss_host.f32_slice()?[0] as f64;
            let ce_sum = mean_ce * (n_rows as f64);

            let seed = job.rows.scale * (n_rows as f32);
            if seed == 0.0 {
                if mode == BankMode::Overwrite {
                    self.grads.fill(None);
                }
                return Ok(ce_sum);
            }

            tape.backward_seeded_signed(loss, seed)?;

            for (i, &var) in trainable_vars.iter().enumerate() {
                if let Some(g) = tape.take_grad(var)?.present() {
                    match (mode, self.grads[i].as_mut()) {
                        (BankMode::Add, Some(prev)) => {
                            self.backend.accumulate_grad(prev, &g)?;
                        }
                        _ => {
                            self.grads[i] = Some(g);
                        }
                    }
                } else if mode == BankMode::Overwrite {
                    self.grads[i] = None;
                }
            }

            Ok(ce_sum)
        })();

        res.map_err(|e| self.record_err(e))
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        let mut sum = 0.0f64;
        for g in self.grads.iter().flatten() {
            let host = self.backend.download(g).map_err(map_ojas_err)?;
            for &v in host.f32_slice().map_err(map_ojas_err)? {
                let d = v as f64;
                sum += d * d;
            }
        }
        Ok(sum)
    }

    fn supports_lr_scale(&self) -> bool {
        true
    }

    fn adamw_step(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        lr_scale: &[f64],
        weight_decay: &[f64],
    ) -> Result<(), StepError> {
        let n = self.trainable_count();
        check_per_entry(n, lr_scale, weight_decay)?;
        if step != self.step + 1 {
            return Err(StepError::Contract(format!(
                "dpo adamw_step: expected step {}, got {step}",
                self.step + 1
            )));
        }
        let grad_scale = hyper.grad_scale as f32;
        if let Some(lora) = self.lora.as_mut() {
            let mut params = lora_trainable_tensors_mut(lora);
            for i in 0..n {
                let Some(grad) = self.grads[i].as_ref() else {
                    continue;
                };
                let cfg_i = AdamWConfig {
                    lr: hyper.lr * lr_scale[i],
                    beta1: hyper.beta1,
                    beta2: hyper.beta2,
                    eps: hyper.eps,
                    weight_decay: weight_decay[i],
                    grad_scale: 1.0,
                };
                self.backend
                    .adamw_step_scaled(
                        params[i],
                        grad,
                        &mut self.m[i],
                        &mut self.v[i],
                        step,
                        cfg_i,
                        grad_scale,
                    )
                    .map_err(map_ojas_err)?;
            }
        } else {
            for i in 0..n {
                let Some(grad) = self.grads[i].as_ref() else {
                    continue;
                };
                let cfg_i = AdamWConfig {
                    lr: hyper.lr * lr_scale[i],
                    beta1: hyper.beta1,
                    beta2: hyper.beta2,
                    eps: hyper.eps,
                    weight_decay: weight_decay[i],
                    grad_scale: 1.0,
                };
                self.backend
                    .adamw_step_scaled(
                        &mut self.base_params[i],
                        grad,
                        &mut self.m[i],
                        &mut self.v[i],
                        step,
                        cfg_i,
                        grad_scale,
                    )
                    .map_err(map_ojas_err)?;
            }
        }
        self.step = step;
        self.grads.fill(None);
        Ok(())
    }

    fn step_count(&self) -> u64 {
        self.step
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        let mut out = Vec::with_capacity(self.trainable_count());
        if let Some(lora) = self.lora.as_ref() {
            for t in lora_trainable_tensors(lora) {
                let host = self.backend.download(t).map_err(map_ojas_err)?;
                out.push(host.f32_slice().map_err(map_ojas_err)?.to_vec());
            }
        } else {
            for t in &self.base_params {
                let host = self.backend.download(t).map_err(map_ojas_err)?;
                out.push(host.f32_slice().map_err(map_ojas_err)?.to_vec());
            }
        }
        Ok(out)
    }

    fn describe(&self) -> String {
        if self.lora.is_some() {
            "ojas-capi::GptDpoProvider(lora)".to_string()
        } else {
            "ojas-capi::GptDpoProvider(full)".to_string()
        }
    }

    fn save_state(&mut self, _dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        Err(StepError::Unsupported(
            "GptDpoProvider checkpointing is not exposed via OP_DPO_*".into(),
        ))
    }

    fn load_state(&mut self, _dir: &Path) -> Result<(), StepError> {
        Err(StepError::Unsupported(
            "GptDpoProvider checkpointing is not exposed via OP_DPO_*".into(),
        ))
    }
}

/// Backend-dispatched DPO provider stored on [`crate::model::ModelState`].
pub enum DpoProviderEngine {
    Cpu(GptDpoProvider<Gated<CpuBackend>>),
    #[cfg(target_os = "macos")]
    Metal(GptDpoProvider<Gated<ojas_metal::MetalBackend>>),
    Wgpu(GptDpoProvider<Gated<Arc<ojas_wgpu::WgpuBackend>>>),
    External(GptDpoProvider<Gated<Arc<dyn Backend + Send + Sync>>>),
}

/// Persistent DPO trainer state retained on a GPT session.
pub struct DpoSessionState {
    pub trainer: DpoTrainer,
    pub provider: DpoProviderEngine,
    pub vocab_size: usize,
    pub lora_enabled: bool,
}

fn dpo_error(context: &str, err: DpoError) -> String {
    match err {
        DpoError::NonFinite(msg) => {
            crate::kinded(crate::ErrorKind::NonFinite, format!("{context}: {msg}"))
        }
        other => format!("{context}: {other}"),
    }
}

fn encode_dpo_metrics(m: DpoStepMetrics) -> Vec<u8> {
    let mut out = Vec::with_capacity(DPO_STEP_OUT_BYTES);
    out.extend_from_slice(&m.step.to_le_bytes());
    out.extend_from_slice(&m.loss.to_le_bytes());
    out.extend_from_slice(&m.mean_margin.to_le_bytes());
    out.extend_from_slice(&m.mean_reward_chosen.to_le_bytes());
    out.extend_from_slice(&m.mean_reward_rejected.to_le_bytes());
    out.extend_from_slice(&m.reward_accuracy.to_le_bytes());
    out.extend_from_slice(&m.grad_norm.to_le_bytes());
    out.extend_from_slice(&m.ref_forward_passes.to_le_bytes());
    out
}

const DPO_OPEN_FIELDS: &[(u32, &str, Kind)] = &[
    (tag::LORA_ENABLED, "lora_enabled", Kind::U32),
    (tag::LORA_RANK, "lora_rank", Kind::U32),
    (tag::LORA_ALPHA, "lora_alpha", Kind::F32),
    (tag::LORA_DROPOUT, "lora_dropout", Kind::F32),
    (tag::LORA_TARGETS, "lora_targets", Kind::U32),
    (tag::DPO_BETA, "dpo_beta", Kind::F64),
    (tag::LR, "lr", Kind::F64),
    (tag::WEIGHT_DECAY, "weight_decay", Kind::F64),
    (tag::SEED, "seed", Kind::U64),
];

const DPO_STEP_FIELDS: &[(u32, &str, Kind)] = &[
    (tag::CHOSEN, "chosen", Kind::U32s),
    (tag::REJECTED, "rejected", Kind::U32s),
    (tag::PROMPT_LEN, "prompt_len", Kind::U32),
];

/// `OP_DPO_OPEN`: `id: u64`, option record `{lora_enabled?, lora_rank?,
/// lora_alpha?, lora_dropout?, lora_targets?, dpo_beta?, lr?, weight_decay?,
/// seed?}` -> empty.
pub fn open_request(input: &[u8], check: Check) -> Result<(), String> {
    let mut r = Reader::new(input);
    let id = r.u64()?;
    let fields = Fields::read(&mut r, DPO_OPEN_FIELDS)?;
    r.finish()?;

    let lora_enabled = fields.u32(tag::LORA_ENABLED) != Some(0);
    let lora_rank = fields.u32(tag::LORA_RANK).unwrap_or(4) as usize;
    let lora_alpha = fields.f32(tag::LORA_ALPHA).unwrap_or(lora_rank as f32);
    let lora_dropout = fields.f32(tag::LORA_DROPOUT).unwrap_or(0.0);
    let lora_targets_mask = fields.u32(tag::LORA_TARGETS).unwrap_or(0);
    let beta = fields.f64(tag::DPO_BETA).unwrap_or(0.1);
    let lr = fields.f64(tag::LR).unwrap_or(1e-4);
    let weight_decay = fields.f64(tag::WEIGHT_DECAY).unwrap_or(0.0);
    let seed = fields.u64(tag::SEED).unwrap_or(0);

    let (lora_cfg, lora_targets) = if lora_enabled {
        let cfg = LoraConfig::new(lora_rank, lora_alpha, lora_dropout)
            .map_err(|e| format!("dpo_open: {e}"))?;
        let targets = decode_lora_targets(lora_targets_mask)?;
        (Some(cfg), targets)
    } else {
        (None, LoraTargets::qv())
    };

    let dpo_cfg = DpoConfig {
        beta,
        grad_accum_steps: 1,
        lr,
        weight_decay,
        cache_reference_logps: false,
        seed,
        ..DpoConfig::default()
    };
    let trainer = DpoTrainer::new(dpo_cfg).map_err(|e| dpo_error("dpo_open", e))?;

    let session = session::require(id)?;
    let mut state = session.lock_state()?;
    let armed = state.slot.arm(check);
    let vocab_size = state.engine.spec().vocab;

    let provider_res: Result<DpoProviderEngine, String> = match &state.engine {
        crate::model::Engine::Cpu(m) => {
            GptDpoProvider::open(m, lora_enabled, lora_cfg, lora_targets, seed)
                .map(DpoProviderEngine::Cpu)
                .map_err(|e| armed.report("dpo_open", &e))
        }
        #[cfg(target_os = "macos")]
        crate::model::Engine::Metal(m) => {
            GptDpoProvider::open(m, lora_enabled, lora_cfg, lora_targets, seed)
                .map(DpoProviderEngine::Metal)
                .map_err(|e| armed.report("dpo_open", &e))
        }
        crate::model::Engine::Wgpu(m) => {
            GptDpoProvider::open(m, lora_enabled, lora_cfg, lora_targets, seed)
                .map(DpoProviderEngine::Wgpu)
                .map_err(|e| armed.report("dpo_open", &e))
        }
        crate::model::Engine::External(m) => {
            GptDpoProvider::open(m, lora_enabled, lora_cfg, lora_targets, seed)
                .map(DpoProviderEngine::External)
                .map_err(|e| armed.report("dpo_open", &e))
        }
    };

    let res = provider_res.map(|provider| {
        state.dpo = Some(DpoSessionState {
            trainer,
            provider,
            vocab_size,
            lora_enabled,
        });
    });
    on_model!(&state.engine, m => m.finished("dpo_open", &armed, res))
}

/// `OP_DPO_STEP`: `id: u64`, option record `{chosen, rejected, prompt_len}` ->
/// 64-byte [`DpoStepMetrics`] record.
pub fn step_request(input: &[u8], check: Check) -> Result<Vec<u8>, String> {
    let mut r = Reader::new(input);
    let id = r.u64()?;
    let fields = Fields::read(&mut r, DPO_STEP_FIELDS)?;
    r.finish()?;

    let chosen = fields
        .u32s(tag::CHOSEN)
        .ok_or("dpo_step: missing chosen")?
        .to_vec();
    let rejected = fields
        .u32s(tag::REJECTED)
        .ok_or("dpo_step: missing rejected")?
        .to_vec();
    let prompt_len = fields
        .u32(tag::PROMPT_LEN)
        .ok_or("dpo_step: missing prompt_len")? as usize;

    let session = session::require(id)?;
    let mut state = session.lock_state()?;
    let armed = state.slot.arm(check);

    let dpo = state
        .dpo
        .as_mut()
        .ok_or_else(|| "dpo_step: DPO trainer is not open; call OP_DPO_OPEN first".to_string())?;

    let budget = match &dpo.provider {
        DpoProviderEngine::Cpu(p) => p.backend.budget().clone(),
        #[cfg(target_os = "macos")]
        DpoProviderEngine::Metal(p) => p.backend.budget().clone(),
        DpoProviderEngine::Wgpu(p) => p.backend.budget().clone(),
        DpoProviderEngine::External(p) => p.backend.budget().clone(),
    };
    let pair = PreferencePair::from_sequences(prompt_len, chosen, rejected);
    let mut dataset = PreferencePairDataset::new(vec![pair], dpo.vocab_size, budget)
        .map_err(|e| format!("dpo_step: {e}"))?;

    let (step_res, last_err) = match &mut dpo.provider {
        DpoProviderEngine::Cpu(p) => {
            p.last_err = None;
            (dpo.trainer.step(p, &mut dataset), p.last_err.take())
        }
        #[cfg(target_os = "macos")]
        DpoProviderEngine::Metal(p) => {
            p.last_err = None;
            (dpo.trainer.step(p, &mut dataset), p.last_err.take())
        }
        DpoProviderEngine::Wgpu(p) => {
            p.last_err = None;
            (dpo.trainer.step(p, &mut dataset), p.last_err.take())
        }
        DpoProviderEngine::External(p) => {
            p.last_err = None;
            (dpo.trainer.step(p, &mut dataset), p.last_err.take())
        }
    };
    let res = match step_res {
        Ok(metrics) => Ok(encode_dpo_metrics(metrics)),
        Err(other) => {
            if let Some(oe) = last_err {
                Err(armed.report("dpo_step", &oe))
            } else {
                Err(dpo_error("dpo_step", other))
            }
        }
    };
    on_model!(&state.engine, m => m.finished("dpo_step", &armed, res))
}
