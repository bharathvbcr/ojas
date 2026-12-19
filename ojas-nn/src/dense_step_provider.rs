//! [`StepProvider`] implementation over [`DenseCausalLm`] (Llama, Qwen2, Mistral).
//!
//! Supports both full-parameter fine-tuning and single-model LoRA fine-tuning
//! (including Direct Preference Optimization via [`StepProvider::score_forward`],
//! [`StepProvider::accumulate_signed`], and the zero-per-pair-sync on-device
//! preference-pair hook [`StepProvider::accumulate_preference_pair`] /
//! [`StepProvider::finish_preference_step`]).

use std::fs;
use std::path::{Path, PathBuf};

use ojas_autograd::Tape;
use ojas_core::step::{
    check_per_entry, AdamWConfig, AdapterMode, BankMode, HiddenGrad, ParamSpec, PreferencePairJob,
    PreferencePairReport, SequenceJob, StepError, StepProvider, StorageDtype,
};
use ojas_core::{AdamWBatchEntry, Backend, DType, OjasError, Tensor};
use ojas_io::{open_nofollow, write_safetensors, SafeTensors, StDtype, TensorOut, TensorSource};

use crate::optim::extract_grads_and_clear;
use crate::param::{ParamStore, Parameter};
use crate::transformer::{DenseCausalLm, DenseCausalLmConfig, DenseLoraConfig};

const TRAINABLE_PARAMS_FILE: &str = "trainable_params.safetensors";
const MOMENTS_FILE: &str = "moments.safetensors";
const STATE_META_FILE: &str = "state.txt";

fn core_err(err: OjasError) -> StepError {
    StepError::Backend(err.to_string())
}

fn contract(msg: impl Into<String>) -> StepError {
    StepError::Contract(msg.into())
}

fn io_err(err: impl std::fmt::Display) -> StepError {
    StepError::Io(err.to_string())
}

/// Device-resident `[1]` scalar tensors queued by [`StepProvider::accumulate_preference_pair`]
/// and read back in a single sync by [`StepProvider::finish_preference_step`].
struct PendingDpoPair {
    loss: Tensor,
    margin: Tensor,
    reward_chosen: Tensor,
    reward_rejected: Tensor,
    ref_chosen_logp: Tensor,
    ref_rejected_logp: Tensor,
    ref_forward_passes: u64,
}

/// Guard that restores `DenseCausalLm`'s [`AdapterMode`] to [`AdapterMode::Enabled`]
/// on drop so early `?` returns never leave adapters disabled.
struct AdapterModeGuard<'a> {
    model: &'a DenseCausalLm,
    prev: AdapterMode,
}

impl<'a> AdapterModeGuard<'a> {
    fn set(model: &'a DenseCausalLm, mode: AdapterMode) -> Self {
        let prev = model.adapter_mode();
        model.set_adapter_mode(mode);
        Self { model, prev }
    }
}

impl Drop for AdapterModeGuard<'_> {
    fn drop(&mut self) {
        self.model.set_adapter_mode(self.prev);
    }
}

/// Download a slice of `[1]` (or scalar) `F32` tensors via `backend.download`.
fn read_scalar_f32<B: Backend>(backend: &B, tensor: &Tensor) -> Result<f32, StepError> {
    let host = backend.download(tensor).map_err(core_err)?;
    let slice = host.f32_slice().map_err(core_err)?;
    slice
        .first()
        .copied()
        .ok_or_else(|| contract("scalar tensor has no elements"))
}

/// Reusable [`StepProvider`] over [`DenseCausalLm`] supporting Llama, Qwen2,
/// and Mistral in either full-parameter or single-model LoRA mode.
pub struct DenseLmStepProvider<B: Backend> {
    backend: B,
    model: DenseCausalLm,
    store: ParamStore,
    specs: Vec<ParamSpec>,
    trainable: Vec<Parameter>,
    trainable_names: Vec<String>,
    grad_bank: Vec<Option<Tensor>>,
    bank_populated: bool,
    moments: Vec<(Tensor, Tensor)>,
    step: u64,
    pending_dpo: Vec<PendingDpoPair>,
}

impl<B: Backend> DenseLmStepProvider<B> {
    /// Wrap an existing [`DenseCausalLm`] and its [`ParamStore`] into a
    /// [`DenseLmStepProvider`], uploading all parameters to `backend` and
    /// allocating device-resident AdamW moments for every trainable parameter.
    pub fn new(backend: B, model: DenseCausalLm, store: ParamStore) -> Result<Self, StepError> {
        for p in store.all() {
            p.to_device(&backend).map_err(core_err)?;
        }
        let mut specs = Vec::with_capacity(store.all().len());
        let mut trainable = Vec::new();
        let mut trainable_names = Vec::new();
        for p in store.all() {
            let name = p.name();
            let shape = p.shape();
            if p.requires_grad() {
                specs.push(ParamSpec::new(name.clone(), &shape));
                trainable.push(p.clone());
                trainable_names.push(name);
            } else {
                specs.push(ParamSpec::frozen(name, &shape, StorageDtype::F32));
            }
        }
        if trainable.is_empty() {
            return Err(contract(
                "DenseLmStepProvider requires at least one trainable parameter",
            ));
        }
        let mut moments = Vec::with_capacity(trainable.len());
        for p in &trainable {
            let shape = p.shape();
            let m1 = backend.fill(&shape, DType::F32, 0.0).map_err(core_err)?;
            let m2 = backend.fill(&shape, DType::F32, 0.0).map_err(core_err)?;
            moments.push((m1, m2));
        }
        let n_trainable = trainable.len();
        Ok(Self {
            backend,
            model,
            store,
            specs,
            trainable,
            trainable_names,
            grad_bank: vec![None; n_trainable],
            bank_populated: false,
            moments,
            step: 0,
            pending_dpo: Vec::new(),
        })
    }

    /// Construct a [`DenseCausalLm`] from `config`, optionally attach LoRA
    /// adapters (freezing all base weights without cloning), and wrap it in a
    /// [`DenseLmStepProvider`].
    pub fn from_config(
        backend: B,
        config: DenseCausalLmConfig,
        seed: u64,
        lora: Option<&DenseLoraConfig>,
    ) -> Result<Self, StepError> {
        let budget = backend.budget().clone();
        let mut store = ParamStore::new();
        let mut model = DenseCausalLm::new(config, seed, &budget, &mut store).map_err(core_err)?;
        if let Some(lora_cfg) = lora {
            model
                .attach_lora(lora_cfg, &budget, &mut store)
                .map_err(core_err)?;
        }
        Self::new(backend, model, store)
    }

    /// Borrow the underlying backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Borrow the underlying [`DenseCausalLm`].
    pub fn model(&self) -> &DenseCausalLm {
        &self.model
    }

    /// Borrow the model's [`ParamStore`].
    pub fn store(&self) -> &ParamStore {
        &self.store
    }

    /// Returns `true` when this provider is running with LoRA adapters attached.
    pub fn has_lora(&self) -> bool {
        self.model.has_lora()
    }

    /// Read back the current unscaled gradient bank in trainable parameter order
    /// (diagnostic/test helper).
    pub fn read_gradients(&self) -> Result<Vec<Vec<f32>>, StepError> {
        if !self.bank_populated {
            return Err(contract(
                "gradient bank is empty; call accumulate before reading gradients",
            ));
        }
        let mut out = Vec::with_capacity(self.trainable.len());
        for (i, p) in self.trainable.iter().enumerate() {
            if let Some(ref g) = self.grad_bank[i] {
                let host = self.backend.download(g).map_err(core_err)?;
                out.push(host.f32_slice().map_err(core_err)?.to_vec());
            } else {
                let numel: usize = p.shape().iter().product();
                out.push(vec![0.0f32; numel]);
            }
        }
        Ok(out)
    }

    fn clear_bound_vars(&self) {
        for p in self.store.all() {
            p.clear_bound_vars();
        }
    }

    fn clear_bank(&mut self) {
        for slot in &mut self.grad_bank {
            *slot = None;
        }
        self.bank_populated = false;
    }

    fn fold_grads(&mut self, grads: Vec<Option<Tensor>>, mode: BankMode) -> Result<(), StepError> {
        if mode == BankMode::Overwrite {
            self.clear_bank();
        }
        for (slot, grad_opt) in self.grad_bank.iter_mut().zip(grads) {
            let Some(g) = grad_opt else {
                continue;
            };
            match (mode, slot.as_mut()) {
                (BankMode::Overwrite, _) | (BankMode::Add, None) => {
                    *slot = Some(g);
                }
                (BankMode::Add, Some(acc)) => {
                    self.backend.accumulate_grad(acc, &g).map_err(core_err)?;
                }
            }
        }
        self.bank_populated = true;
        Ok(())
    }

    /// Forward-only completion log-probability sum on device as a `[1]` `F32`
    /// tensor without calling `backend.sync()` or downloading to host.
    fn score_forward_device(
        &self,
        job: &SequenceJob<'_>,
        adapters: AdapterMode,
    ) -> Result<Tensor, StepError> {
        if job.rows.positions.is_empty() {
            return self.backend.fill(&[1], DType::F32, 0.0).map_err(core_err);
        }
        let _guard = AdapterModeGuard::set(&self.model, adapters);
        let budget = self.backend.budget().clone();
        let t = job.tokens.len();
        let n = job.rows.positions.len();
        let d = self.model.config().hidden_size;

        let ids = self
            .backend
            .upload(&Tensor::from_u32(job.tokens, &[1, t], &budget).map_err(core_err)?)
            .map_err(core_err)?;
        let pos_t = self
            .backend
            .upload(&Tensor::from_u32(job.rows.positions, &[n], &budget).map_err(core_err)?)
            .map_err(core_err)?;
        let tgt_t = self
            .backend
            .upload(&Tensor::from_u32(job.rows.targets, &[n], &budget).map_err(core_err)?)
            .map_err(core_err)?;

        let mut tape = Tape::new(&self.backend);
        let res = (|| -> Result<Tensor, OjasError> {
            let h = self.model.forward_hidden(&mut tape, &ids)?;
            let h_2d = tape.reshape(h, &[t, d])?;
            let h_sel = tape.embedding(h_2d, pos_t)?;
            let logits = self.model.forward_logits_from_hidden(&mut tape, h_sel)?;
            let lps = tape.sequence_log_probs(logits, tgt_t, None)?;
            let sum_lp = tape.reduce_sum(lps, 0)?;
            let sum_lp_1d = tape.reshape(sum_lp, &[1])?;
            Ok(tape.value(sum_lp_1d)?.clone())
        })();
        drop(tape);
        self.clear_bound_vars();
        res.map_err(core_err)
    }

    /// Single-sequence backward weighted by a device-resident `[1]` `lp_weight`
    /// tensor (`objective = lp_weight * sum(sequence_log_probs)`), without
    /// calling `backend.sync()`.
    fn run_dpo_weighted_backward(
        &self,
        job: &SequenceJob<'_>,
        lp_weight: Tensor,
    ) -> Result<Vec<Option<Tensor>>, StepError> {
        if job.rows.positions.is_empty() {
            return Ok(vec![None; self.trainable.len()]);
        }
        let _guard = AdapterModeGuard::set(&self.model, AdapterMode::Enabled);
        let budget = self.backend.budget().clone();
        let t = job.tokens.len();
        let n = job.rows.positions.len();
        let d = self.model.config().hidden_size;

        let ids = self
            .backend
            .upload(&Tensor::from_u32(job.tokens, &[1, t], &budget).map_err(core_err)?)
            .map_err(core_err)?;
        let pos_t = self
            .backend
            .upload(&Tensor::from_u32(job.rows.positions, &[n], &budget).map_err(core_err)?)
            .map_err(core_err)?;
        let tgt_t = self
            .backend
            .upload(&Tensor::from_u32(job.rows.targets, &[n], &budget).map_err(core_err)?)
            .map_err(core_err)?;

        let mut tape = Tape::new(&self.backend);
        let res = (|| -> Result<Vec<Option<Tensor>>, OjasError> {
            let h = self.model.forward_hidden(&mut tape, &ids)?;
            let h_2d = tape.reshape(h, &[t, d])?;
            let h_sel = tape.embedding(h_2d, pos_t)?;
            let logits = self.model.forward_logits_from_hidden(&mut tape, h_sel)?;
            let lps = tape.sequence_log_probs(logits, tgt_t, None)?;
            let sum_lp = tape.reduce_sum(lps, 0)?;
            let sum_lp_1d = tape.reshape(sum_lp, &[1])?;
            let w_leaf = tape.frozen_leaf(lp_weight)?;
            let objective = tape.mul(w_leaf, sum_lp_1d)?;
            tape.backward(objective)?;
            extract_grads_and_clear(&mut tape, &self.trainable)
        })();
        drop(tape);
        self.clear_bound_vars();
        res.map_err(core_err)
    }

    fn accumulate_inner(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
        allow_negative_scale: bool,
    ) -> Result<f64, StepError> {
        let vocab = self.vocab_size();
        if allow_negative_scale {
            job.validate_signed(vocab)?;
        } else {
            job.validate(vocab)?;
        }
        let max_len = self.model.config().max_position_embeddings;
        if job.tokens.len() > max_len {
            return Err(contract(format!(
                "sequence length {} exceeds max_position_embeddings {max_len}",
                job.tokens.len()
            )));
        }
        if !job.hidden_at.is_empty() && external.is_none() {
            return Err(contract(
                "hidden positions were requested without a gradient callback",
            ));
        }

        let _guard = AdapterModeGuard::set(&self.model, AdapterMode::Enabled);
        let budget = self.backend.budget().clone();
        let t = job.tokens.len();
        let d = self.model.config().hidden_size;

        let ids = self
            .backend
            .upload(&Tensor::from_u32(job.tokens, &[1, t], &budget).map_err(core_err)?)
            .map_err(core_err)?;

        let mut tape = Tape::new(&self.backend);
        let h = self.model.forward_hidden(&mut tape, &ids).map_err(|e| {
            self.clear_bound_vars();
            core_err(e)
        })?;
        let h_2d = tape.reshape(h, &[t, d]).map_err(|e| {
            self.clear_bound_vars();
            core_err(e)
        })?;

        // 1. Cross-entropy sum over supervised row positions (unscaled).
        let (ce_var, ce_sum_val) = if job.rows.positions.is_empty() {
            (None, 0.0f64)
        } else {
            let n = job.rows.positions.len();
            let pos_t = self
                .backend
                .upload(&Tensor::from_u32(job.rows.positions, &[n], &budget).map_err(core_err)?)
                .map_err(core_err)?;
            let tgt_t = self
                .backend
                .upload(&Tensor::from_u32(job.rows.targets, &[n], &budget).map_err(core_err)?)
                .map_err(core_err)?;
            let h_sel = tape.embedding(h_2d, pos_t).map_err(|e| {
                self.clear_bound_vars();
                core_err(e)
            })?;
            let logits = self
                .model
                .forward_logits_from_hidden(&mut tape, h_sel)
                .map_err(|e| {
                    self.clear_bound_vars();
                    core_err(e)
                })?;
            let lps = tape.sequence_log_probs(logits, tgt_t, None).map_err(|e| {
                self.clear_bound_vars();
                core_err(e)
            })?;
            let sum_lp = tape.reduce_sum(lps, 0).map_err(|e| {
                self.clear_bound_vars();
                core_err(e)
            })?;
            let sum_lp_1d = tape.reshape(sum_lp, &[1]).map_err(|e| {
                self.clear_bound_vars();
                core_err(e)
            })?;
            let ce_sum_var = tape.scale(sum_lp_1d, -1.0).map_err(|e| {
                self.clear_bound_vars();
                core_err(e)
            })?;
            let ce_tensor = tape.value(ce_sum_var).map_err(core_err)?.clone();
            self.backend.sync().map_err(core_err)?;
            let val = f64::from(read_scalar_f32(&self.backend, &ce_tensor)?);
            (Some(ce_sum_var), val)
        };

        // 2. Optional outside loss at `job.hidden_at`.
        let ext_var = if job.hidden_at.is_empty() {
            None
        } else {
            let callback = external.ok_or_else(|| {
                contract("hidden positions were requested without a gradient callback")
            })?;
            let m = job.hidden_at.len();
            let pos_t = self
                .backend
                .upload(&Tensor::from_u32(job.hidden_at, &[m], &budget).map_err(core_err)?)
                .map_err(core_err)?;
            let hv = tape.embedding(h_2d, pos_t).map_err(|e| {
                self.clear_bound_vars();
                core_err(e)
            })?;
            let hv_tensor = tape.value(hv).map_err(core_err)?.clone();
            self.backend.sync().map_err(core_err)?;
            let host_hv = self.backend.download(&hv_tensor).map_err(core_err)?;
            let dh = callback(job.hidden_at, host_hv.f32_slice().map_err(core_err)?)?;
            if dh.len() != m * d {
                self.clear_bound_vars();
                return Err(contract(format!(
                    "outside loss returned {} values for {m} positions of width {d}",
                    dh.len()
                )));
            }
            if let Some(i) = dh.iter().position(|x| !x.is_finite()) {
                self.clear_bound_vars();
                return Err(contract(format!(
                    "outside loss gradient is {} at element {i}",
                    dh[i]
                )));
            }
            let dh_t = self
                .backend
                .upload(&Tensor::from_f32(&dh, &[1, m * d], &budget).map_err(core_err)?)
                .map_err(core_err)?;
            let w = tape.frozen_leaf(dh_t).map_err(core_err)?;
            let x = tape.reshape(hv, &[1, m * d]).map_err(core_err)?;
            let dot = tape.linear(x, w).map_err(core_err)?;
            Some(tape.reshape(dot, &[1]).map_err(core_err)?)
        };

        // 3. Build combined root and run backward when needed.
        let ce_term = match ce_var {
            Some(c) if job.rows.scale != 0.0 => {
                let s_t = self
                    .backend
                    .upload(&Tensor::from_f32(&[job.rows.scale], &[1], &budget).map_err(core_err)?)
                    .map_err(core_err)?;
                let s_leaf = tape.frozen_leaf(s_t).map_err(core_err)?;
                Some(tape.mul(s_leaf, c).map_err(core_err)?)
            }
            _ => None,
        };
        let root = match (ce_term, ext_var) {
            (Some(a), Some(b)) => Some(tape.add(a, b).map_err(core_err)?),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let grads = if let Some(r) = root {
            tape.backward(r).map_err(|e| {
                self.clear_bound_vars();
                core_err(e)
            })?;
            extract_grads_and_clear(&mut tape, &self.trainable).map_err(|e| {
                self.clear_bound_vars();
                core_err(e)
            })?
        } else {
            vec![None; self.trainable.len()]
        };
        drop(tape);
        drop(_guard);
        self.clear_bound_vars();
        self.backend.sync().map_err(core_err)?;
        self.fold_grads(grads, mode)?;
        Ok(ce_sum_val)
    }
}

impl<B: Backend> StepProvider for DenseLmStepProvider<B> {
    fn parameters(&self) -> &[ParamSpec] {
        &self.specs
    }

    fn hidden_size(&self) -> usize {
        self.model.config().hidden_size
    }

    fn vocab_size(&self) -> usize {
        self.model.config().vocab_size
    }

    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        let res = self.accumulate_inner(job, mode, external, false);
        if res.is_err() && mode == BankMode::Overwrite {
            self.clear_bank();
        }
        res
    }

    fn score_forward(
        &mut self,
        job: &SequenceJob<'_>,
        adapters: AdapterMode,
    ) -> Result<f64, StepError> {
        if adapters == AdapterMode::Disabled && !self.model.has_lora() {
            return Err(StepError::Unsupported(
                "adapter-disabled forward scoring requires LoRA adapters; full-parameter \
                 DenseCausalLm has no separate adapters to toggle"
                    .into(),
            ));
        }
        job.validate(self.vocab_size())?;
        if !job.hidden_at.is_empty() {
            return Err(contract(
                "score_forward does not accept hidden_at positions; use accumulate for outside \
                 losses",
            ));
        }
        let max_len = self.model.config().max_position_embeddings;
        if job.tokens.len() > max_len {
            return Err(contract(format!(
                "sequence length {} exceeds max_position_embeddings {max_len}",
                job.tokens.len()
            )));
        }
        let sum_lp = self.score_forward_device(job, adapters)?;
        self.backend.sync().map_err(core_err)?;
        let val = f64::from(read_scalar_f32(&self.backend, &sum_lp)?);
        Ok(-val)
    }

    fn accumulate_signed(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        let res = self.accumulate_inner(job, mode, external, true);
        if res.is_err() && mode == BankMode::Overwrite {
            self.clear_bank();
        }
        res
    }

    fn supports_device_dpo(&self) -> bool {
        self.model.has_lora()
    }

    fn accumulate_preference_pair(
        &mut self,
        pair: &PreferencePairJob<'_>,
        mode: BankMode,
    ) -> Result<(), StepError> {
        if !self.model.has_lora() {
            return Err(StepError::Unsupported(
                "on-device preference-pair accumulation requires LoRA adapters attached to \
                 DenseCausalLm"
                    .into(),
            ));
        }
        let res = (|| -> Result<(), StepError> {
            pair.validate(self.vocab_size())?;
            let max_len = self.model.config().max_position_embeddings;
            if pair.chosen.tokens.len() > max_len || pair.rejected.tokens.len() > max_len {
                return Err(contract(format!(
                    "preference pair sequence lengths ({}, {}) exceed max_position_embeddings \
                     {max_len}",
                    pair.chosen.tokens.len(),
                    pair.rejected.tokens.len()
                )));
            }
            if mode == BankMode::Overwrite {
                self.pending_dpo.clear();
            }
            let budget = self.backend.budget().clone();

            // 1. Reference log-probs on device (cache upload or AdapterMode::Disabled).
            let (ref_c_lp, ref_r_lp, ref_passes) = match pair.cached_ref_logps {
                Some((rc, rr)) => {
                    let rc_t = self
                        .backend
                        .upload(&Tensor::from_f32(&[rc as f32], &[1], &budget).map_err(core_err)?)
                        .map_err(core_err)?;
                    let rr_t = self
                        .backend
                        .upload(&Tensor::from_f32(&[rr as f32], &[1], &budget).map_err(core_err)?)
                        .map_err(core_err)?;
                    (rc_t, rr_t, 0u64)
                }
                None => {
                    let rc_t = self.score_forward_device(&pair.chosen, AdapterMode::Disabled)?;
                    let rr_t = self.score_forward_device(&pair.rejected, AdapterMode::Disabled)?;
                    (rc_t, rr_t, 2u64)
                }
            };

            // 2. Policy log-probs on device (AdapterMode::Enabled, zero sync).
            let pol_c_lp = self.score_forward_device(&pair.chosen, AdapterMode::Enabled)?;
            let pol_r_lp = self.score_forward_device(&pair.rejected, AdapterMode::Enabled)?;

            // 3. On-device DPO margin, softplus(-margin) loss, and sigmoid(-margin) weights.
            let beta_f32 = pair.beta as f32;
            let diff_c = self
                .backend
                .sub_forward(&pol_c_lp, &ref_c_lp)
                .map_err(core_err)?;
            let diff_r = self
                .backend
                .sub_forward(&pol_r_lp, &ref_r_lp)
                .map_err(core_err)?;
            let reward_chosen = self
                .backend
                .scale_forward(&diff_c, beta_f32)
                .map_err(core_err)?;
            let reward_rejected = self
                .backend
                .scale_forward(&diff_r, beta_f32)
                .map_err(core_err)?;
            let margin = self
                .backend
                .sub_forward(&reward_chosen, &reward_rejected)
                .map_err(core_err)?;
            let neg_margin = self
                .backend
                .scale_forward(&margin, -1.0)
                .map_err(core_err)?;
            let loss = self
                .backend
                .softplus_forward(&neg_margin)
                .map_err(core_err)?;
            let sig_neg_margin = self
                .backend
                .sigmoid_forward(&neg_margin)
                .map_err(core_err)?;

            // d(loss)/d(lp_c) = -beta * sigmoid(-margin) / accum
            // d(loss)/d(lp_r) = +beta * sigmoid(-margin) / accum
            let coeff = (pair.beta / (pair.accum as f64)) as f32;
            let lp_w_c = self
                .backend
                .scale_forward(&sig_neg_margin, -coeff)
                .map_err(core_err)?;
            let lp_w_r = self
                .backend
                .scale_forward(&sig_neg_margin, coeff)
                .map_err(core_err)?;

            // 4. Sequential single-sequence chosen then rejected backward (zero sync).
            let chosen_grads = self.run_dpo_weighted_backward(&pair.chosen, lp_w_c)?;
            self.fold_grads(chosen_grads, mode)?;
            let rejected_grads = self.run_dpo_weighted_backward(&pair.rejected, lp_w_r)?;
            self.fold_grads(rejected_grads, BankMode::Add)?;

            self.pending_dpo.push(PendingDpoPair {
                loss,
                margin,
                reward_chosen,
                reward_rejected,
                ref_chosen_logp: ref_c_lp,
                ref_rejected_logp: ref_r_lp,
                ref_forward_passes: ref_passes,
            });
            Ok(())
        })();
        if res.is_err() && mode == BankMode::Overwrite {
            self.clear_bank();
            self.pending_dpo.clear();
        }
        res
    }

    fn finish_preference_step(&mut self) -> Result<Vec<PreferencePairReport>, StepError> {
        if !self.model.has_lora() {
            return Err(StepError::Unsupported(
                "on-device preference-pair accumulation requires LoRA adapters attached to \
                 DenseCausalLm"
                    .into(),
            ));
        }
        let pending = std::mem::take(&mut self.pending_dpo);
        self.backend.sync().map_err(core_err)?;
        let mut reports = Vec::with_capacity(pending.len());
        for p in pending {
            reports.push(PreferencePairReport {
                loss: f64::from(read_scalar_f32(&self.backend, &p.loss)?),
                margin: f64::from(read_scalar_f32(&self.backend, &p.margin)?),
                reward_chosen: f64::from(read_scalar_f32(&self.backend, &p.reward_chosen)?),
                reward_rejected: f64::from(read_scalar_f32(&self.backend, &p.reward_rejected)?),
                ref_chosen_logp: f64::from(read_scalar_f32(&self.backend, &p.ref_chosen_logp)?),
                ref_rejected_logp: f64::from(read_scalar_f32(&self.backend, &p.ref_rejected_logp)?),
                ref_forward_passes: p.ref_forward_passes,
            });
        }
        Ok(reports)
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        if !self.bank_populated {
            return Err(contract(
                "grad_sq_norm called before any sequence was accumulated",
            ));
        }
        let present: Vec<&Tensor> = self.grad_bank.iter().flatten().collect();
        if present.is_empty() {
            return Ok(0.0);
        }
        let summaries = self
            .backend
            .scan_f32_grads(&present, true)
            .map_err(core_err)?;
        if summaries.iter().any(|s| s.non_finite) {
            return Ok(f64::NAN);
        }
        let total = summaries
            .last()
            .and_then(|s| s.running_sq)
            .unwrap_or_else(|| summaries.iter().filter_map(|s| s.sq_norm).sum());
        Ok(total)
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
        hyper.validate()?;
        check_per_entry(self.trainable.len(), lr_scale, weight_decay)?;
        if step != self.step + 1 {
            return Err(contract(format!(
                "AdamW step {step} asked of a provider at step {}; expected {}",
                self.step,
                self.step + 1
            )));
        }
        if !self.bank_populated {
            return Err(contract(
                "adamw_step called before any sequence was accumulated",
            ));
        }

        // Scan present gradients for finiteness before mutating any parameter.
        let present: Vec<&Tensor> = self.grad_bank.iter().flatten().collect();
        if !present.is_empty() {
            let summaries = self
                .backend
                .scan_f32_grads(&present, false)
                .map_err(core_err)?;
            if summaries.iter().any(|s| s.non_finite) {
                return Err(StepError::Backend(
                    "non-finite gradient detected before adamw_step".into(),
                ));
            }
        }

        // Materialize zero gradients for any trainable parameter that received None.
        let mut grads: Vec<Tensor> = Vec::with_capacity(self.trainable.len());
        for (i, p) in self.trainable.iter().enumerate() {
            if let Some(g) = self.grad_bank[i].take() {
                grads.push(g);
            } else {
                grads.push(
                    self.backend
                        .fill(&p.shape(), DType::F32, 0.0)
                        .map_err(core_err)?,
                );
            }
        }
        self.bank_populated = false;

        let mut guards: Vec<_> = self.trainable.iter().map(|p| p.lock_inner()).collect();
        let mut entries: Vec<AdamWBatchEntry<'_>> = guards
            .iter_mut()
            .zip(grads.iter())
            .zip(self.moments.iter_mut())
            .zip(lr_scale.iter())
            .zip(weight_decay.iter())
            .map(|((((guard, grad), (m1, m2)), &lrs), &wd)| AdamWBatchEntry {
                param: guard.tensor_mut(),
                grad,
                moment1: m1,
                moment2: m2,
                config: AdamWConfig {
                    lr: hyper.lr * lrs,
                    beta1: hyper.beta1,
                    beta2: hyper.beta2,
                    eps: hyper.eps,
                    weight_decay: wd,
                    grad_scale: 1.0,
                },
            })
            .collect();

        let scale = hyper.grad_scale as f32;
        self.backend
            .adamw_step_batch(&mut entries, step, scale)
            .map_err(core_err)?;
        self.backend.sync().map_err(core_err)?;
        drop(entries);
        drop(guards);
        self.step = step;
        Ok(())
    }

    fn step_count(&self) -> u64 {
        self.step
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        self.backend.sync().map_err(core_err)?;
        let mut out = Vec::with_capacity(self.trainable.len());
        for p in &self.trainable {
            let t = p.tensor();
            let host = self.backend.download(&t).map_err(core_err)?;
            out.push(host.f32_slice().map_err(core_err)?.to_vec());
        }
        Ok(out)
    }

    fn describe(&self) -> String {
        format!(
            "DenseLmStepProvider({}, {:?}, lora={})",
            self.model.config().architecture.model_type(),
            self.backend.id(),
            self.model.has_lora()
        )
    }

    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        self.backend.sync().map_err(core_err)?;
        fs::create_dir_all(dir).map_err(io_err)?;

        let params_path = dir.join(TRAINABLE_PARAMS_FILE);
        let moments_path = dir.join(MOMENTS_FILE);
        let meta_path = dir.join(STATE_META_FILE);

        // 1. Save trainable parameter tensors.
        let mut param_bytes: Vec<(String, Vec<u64>, Vec<u8>)> =
            Vec::with_capacity(self.trainable.len());
        for (name, p) in self.trainable_names.iter().zip(&self.trainable) {
            let t = p.tensor();
            let host = self.backend.download(&t).map_err(core_err)?;
            let slice = host.f32_slice().map_err(core_err)?;
            let mut bytes = Vec::with_capacity(slice.len() * 4);
            for &v in slice {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let shape_u64: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
            param_bytes.push((name.clone(), shape_u64, bytes));
        }
        let param_outs: Vec<TensorOut<'_>> = param_bytes
            .iter()
            .map(|(name, shape, bytes)| TensorOut {
                name: name.as_str(),
                dtype: StDtype::F32,
                shape: shape.as_slice(),
                data: bytes.as_slice(),
            })
            .collect();
        write_safetensors(&params_path, &param_outs, &[]).map_err(io_err)?;

        // 2. Save AdamW moments.
        let mut moment_bytes: Vec<(String, Vec<u64>, Vec<u8>)> =
            Vec::with_capacity(self.trainable.len() * 2);
        for (name, (m1, m2)) in self.trainable_names.iter().zip(&self.moments) {
            for (suffix, tensor) in [("m1", m1), ("m2", m2)] {
                let host = self.backend.download(tensor).map_err(core_err)?;
                let slice = host.f32_slice().map_err(core_err)?;
                let mut bytes = Vec::with_capacity(slice.len() * 4);
                for &v in slice {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                let shape_u64: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
                moment_bytes.push((format!("{name}.{suffix}"), shape_u64, bytes));
            }
        }
        let moment_outs: Vec<TensorOut<'_>> = moment_bytes
            .iter()
            .map(|(name, shape, bytes)| TensorOut {
                name: name.as_str(),
                dtype: StDtype::F32,
                shape: shape.as_slice(),
                data: bytes.as_slice(),
            })
            .collect();
        write_safetensors(&moments_path, &moment_outs, &[]).map_err(io_err)?;

        // 3. Save step and mode metadata.
        let meta = format!(
            "step={}\nhas_lora={}\ntrainable_count={}\n",
            self.step,
            self.model.has_lora(),
            self.trainable.len()
        );
        fs::write(&meta_path, meta).map_err(io_err)?;

        Ok(vec![params_path, moments_path, meta_path])
    }

    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        let params_path = dir.join(TRAINABLE_PARAMS_FILE);
        let moments_path = dir.join(MOMENTS_FILE);
        let meta_path = dir.join(STATE_META_FILE);

        let meta_raw = fs::read_to_string(&meta_path).map_err(io_err)?;
        let mut saved_step: Option<u64> = None;
        let mut saved_has_lora: Option<bool> = None;
        for line in meta_raw.lines() {
            if let Some(v) = line.strip_prefix("step=") {
                saved_step = Some(v.parse::<u64>().map_err(io_err)?);
            } else if let Some(v) = line.strip_prefix("has_lora=") {
                saved_has_lora = Some(v.parse::<bool>().map_err(io_err)?);
            }
        }
        let step = saved_step.ok_or_else(|| io_err("state.txt missing step"))?;
        let has_lora = saved_has_lora.ok_or_else(|| io_err("state.txt missing has_lora"))?;
        if has_lora != self.model.has_lora() {
            return Err(contract(format!(
                "checkpoint has_lora={has_lora} does not match provider has_lora={}",
                self.model.has_lora()
            )));
        }

        let budget = self.backend.budget().clone();
        let param_file = open_nofollow(&params_path).map_err(io_err)?;
        let param_st = SafeTensors::from_file(param_file).map_err(io_err)?;
        let moment_file = open_nofollow(&moments_path).map_err(io_err)?;
        let moment_st = SafeTensors::from_file(moment_file).map_err(io_err)?;

        let read_st_f32 = |st: &SafeTensors<'_>,
                           name: &str,
                           expected_shape: &[usize]|
         -> Result<Vec<f32>, StepError> {
            let expected_u64: Vec<u64> = expected_shape.iter().map(|&d| d as u64).collect();
            let info = st
                .tensor_info(name)
                .map_err(|e| contract(format!("checkpoint missing tensor {name}: {e}")))?;
            if info.shape != expected_u64 {
                return Err(contract(format!(
                    "checkpoint tensor {name} has shape {:?}, expected {expected_shape:?}",
                    info.shape
                )));
            }
            if info.dtype != StDtype::F32 {
                return Err(contract(format!(
                    "checkpoint tensor {name} has dtype {:?}, expected F32",
                    info.dtype
                )));
            }
            let bytes = st.read_bytes(name).map_err(io_err)?;
            let mut vals = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.as_chunks::<4>().0 {
                vals.push(f32::from_le_bytes(*chunk));
            }
            Ok(vals)
        };

        let mut loaded_params = Vec::with_capacity(self.trainable.len());
        let mut loaded_moments = Vec::with_capacity(self.trainable.len());
        for (name, p) in self.trainable_names.iter().zip(&self.trainable) {
            let expected_shape = p.shape();
            let p_vals = read_st_f32(&param_st, name, &expected_shape)?;
            let p_host = Tensor::from_f32(&p_vals, &expected_shape, &budget).map_err(core_err)?;
            let p_dev = self.backend.upload(&p_host).map_err(core_err)?;
            loaded_params.push(p_dev);

            let m1_name = format!("{name}.m1");
            let m2_name = format!("{name}.m2");
            let m1_vals = read_st_f32(&moment_st, &m1_name, &expected_shape)?;
            let m2_vals = read_st_f32(&moment_st, &m2_name, &expected_shape)?;
            let m1_dev = self
                .backend
                .upload(&Tensor::from_f32(&m1_vals, &expected_shape, &budget).map_err(core_err)?)
                .map_err(core_err)?;
            let m2_dev = self
                .backend
                .upload(&Tensor::from_f32(&m2_vals, &expected_shape, &budget).map_err(core_err)?)
                .map_err(core_err)?;
            loaded_moments.push((m1_dev, m2_dev));
        }

        // Commit atomically after every tensor has been validated and uploaded.
        for (p, dev) in self.trainable.iter().zip(loaded_params) {
            p.set_tensor(dev);
        }
        self.moments = loaded_moments;
        self.step = step;
        self.clear_bank();
        self.pending_dpo.clear();
        self.backend.sync().map_err(core_err)?;
        Ok(())
    }
}
