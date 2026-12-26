//! [`StepProvider`] implementation over [`DenseCausalLm`] (Llama, Qwen2, Mistral).
//!
//! Supports both full-parameter fine-tuning and single-model LoRA fine-tuning
//! (including Direct Preference Optimization via [`StepProvider::score_forward`],
//! [`StepProvider::accumulate_signed`], and the zero-per-pair-sync on-device
//! preference-pair hook [`StepProvider::accumulate_preference_pair`] /
//! [`StepProvider::finish_preference_step`]).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use ojas_autograd::{Tape, Var};
use ojas_core::step::{
    accumulate_rows, check_batch, check_batch_request, check_per_entry, AdamWConfig, AdapterMode,
    BankMode, HiddenGrad, PackedSequenceJob, ParamSpec, PreferencePairJob, PreferencePairReport,
    RowBatch, RowTargets, SequenceJob, StepError, StepProvider, StorageDtype,
};
use ojas_core::{
    AdamWBatchEntry, AutocastMode, Backend, Budget, CeChunk, DType, OjasError, Tensor,
};
use ojas_io::{open_nofollow, write_safetensors, SafeTensors, StDtype, TensorOut, TensorSource};

use crate::exec::Executor;
use crate::optim::extract_grads_and_clear;
use crate::param::{ParamStore, Parameter};
use crate::transformer::{
    ActivationCheckpoint, DenseCausalLm, DenseCausalLmConfig, DenseLoraConfig,
};

const TRAINABLE_PARAMS_FILE: &str = "trainable_params.safetensors";
const MOMENTS_FILE: &str = "moments.safetensors";
const STATE_META_FILE: &str = "state.txt";

/// Default chunking geometry for fused [`Tape::linear_cross_entropy`].
pub const DEFAULT_CE_CHUNK: CeChunk = CeChunk {
    rows: 128,
    cols: 8192,
};

/// Maximum number of dry-run probes per width in [`DenseLmStepProvider::batch_rows`].
const MAX_FIT_TRIES: usize = 40;

/// One measurement of a multi-row pass ([`StepProvider::batch_rows`]): a dry run of
/// `rows` sequences of `width` tokens under a child budget capped at the room left by
/// the pre-flight cap, and whether it fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowFit {
    /// Sequence width in tokens (`width`).
    pub width: usize,
    /// Number of sequences in the measured pass (`rows`).
    pub rows: usize,
    /// Whether the pass fit within `room_bytes` (`fits`).
    pub fits: bool,
    /// Peak bytes charged to the child budget during the dry run (`peak_bytes`).
    pub peak_bytes: u64,
    /// Child budget cap: pre-flight cap minus live bytes (`room_bytes`).
    pub room_bytes: u64,
}

/// Rebind hook producing a backend handle on the same device charged to a child [`Budget`].
pub type RebindHook<B> = Box<dyn Fn(&B, Budget) -> B>;

enum PassMode<'a, 'b> {
    Unpacked(&'a [SequenceJob<'b>]),
    Packed(&'a PackedSequenceJob<'b>),
}

impl<'a, 'b> PassMode<'a, 'b> {
    fn row(&self, r: usize) -> (&RowTargets<'b>, &'b [u32]) {
        match self {
            Self::Unpacked(jobs) => (&jobs[r].rows, jobs[r].hidden_at),
            Self::Packed(job) => (&job.rows, job.hidden_at),
        }
    }
}

enum PassErr {
    Core(OjasError),
    Step(StepError),
}

impl From<OjasError> for PassErr {
    fn from(e: OjasError) -> Self {
        Self::Core(e)
    }
}

impl From<StepError> for PassErr {
    fn from(e: StepError) -> Self {
        Self::Step(e)
    }
}

impl PassErr {
    fn into_step(self) -> StepError {
        match self {
            Self::Core(e) => core_err(e),
            Self::Step(e) => e,
        }
    }
}

/// First flat row index of row `r` in a `[rows, t]` pass, as the `u32` the
/// gather takes; refused (not wrapped) when the whole pass does not fit `u32`.
fn row_base(r: usize, t: usize) -> Result<u32, OjasError> {
    r.checked_mul(t)
        .and_then(|b| b.checked_add(t))
        .and_then(|end| u32::try_from(end).ok())
        .map(|end| end - t as u32)
        .ok_or_else(|| OjasError::OutOfRange {
            op: "DenseLmStepProvider::pass",
            detail: format!("row {r} of width {t} overflows u32 positions"),
        })
}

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
/// Qwen3, and Mistral in either full-parameter or single-model LoRA mode.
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
    autocast: AutocastMode,
    activations: ActivationCheckpoint,
    ce_chunk: CeChunk,
    rebind: Option<RebindHook<B>>,
    row_batch: RowBatch,
    pass_cap: Option<u64>,
    row_limits: BTreeMap<usize, (usize, Option<usize>)>,
    row_fits: Vec<RowFit>,
    multi_row_passes: u64,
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
                if p.dtype() != DType::F32 {
                    return Err(contract(format!(
                        "trainable parameter '{name}' is stored as {:?}; AdamW updates F32 \
                         parameters only (load F32 weights, or freeze it under LoRA)",
                        p.dtype()
                    )));
                }
                specs.push(ParamSpec::new(name.clone(), &shape));
                trainable.push(p.clone());
                trainable_names.push(name);
            } else {
                let storage = match p.dtype() {
                    DType::Bf16 => StorageDtype::Bf16,
                    _ => StorageDtype::F32,
                };
                specs.push(ParamSpec::frozen(name, &shape, storage));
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
            autocast: AutocastMode::Off,
            activations: ActivationCheckpoint::Off,
            ce_chunk: DEFAULT_CE_CHUNK,
            rebind: None,
            row_batch: RowBatch::Off,
            pass_cap: None,
            row_limits: BTreeMap::new(),
            row_fits: Vec::new(),
            multi_row_passes: 0,
        })
    }

    /// Configure [`AutocastMode`] (for example [`AutocastMode::Bf16`]) for forward
    /// and backward tape passes.
    pub fn with_autocast(mut self, mode: AutocastMode) -> Self {
        self.set_autocast(mode);
        self
    }

    /// Set the active [`AutocastMode`], clearing any cached per-width row-batch
    /// measurements.
    pub fn set_autocast(&mut self, mode: AutocastMode) {
        if mode != self.autocast {
            self.autocast = mode;
            self.row_limits.clear();
        }
    }

    /// Return the active [`AutocastMode`].
    pub fn autocast(&self) -> AutocastMode {
        self.autocast
    }

    /// Configure [`ActivationCheckpoint`] for transformer blocks.
    pub fn with_activations(mut self, activations: ActivationCheckpoint) -> Self {
        self.set_activations(activations);
        self
    }

    /// Set [`ActivationCheckpoint`] for transformer blocks, clearing any cached
    /// per-width row-batch measurements.
    pub fn set_activations(&mut self, activations: ActivationCheckpoint) {
        if activations != self.activations {
            self.activations = activations;
            self.row_limits.clear();
        }
    }

    /// Return the active [`ActivationCheckpoint`].
    pub fn activations(&self) -> ActivationCheckpoint {
        self.activations
    }

    /// Configure chunk geometry for fused [`Tape::linear_cross_entropy`].
    pub fn with_ce_chunk(mut self, chunk: CeChunk) -> Self {
        self.set_ce_chunk(chunk);
        self
    }

    /// Set chunk geometry for fused [`Tape::linear_cross_entropy`], clearing any
    /// cached per-width row-batch measurements.
    pub fn set_ce_chunk(&mut self, chunk: CeChunk) {
        if chunk != self.ce_chunk {
            self.ce_chunk = chunk;
            self.row_limits.clear();
        }
    }

    /// Return the configured [`CeChunk`].
    pub fn ce_chunk(&self) -> CeChunk {
        self.ce_chunk
    }

    /// Install a [`RebindHook`] so [`Self::preflight_dry_run`] and
    /// [`StepProvider::batch_rows`] can run dry-run passes against a child [`Budget`].
    pub fn with_rebind(mut self, rebind: impl Fn(&B, Budget) -> B + 'static) -> Self {
        self.rebind = Some(Box::new(rebind));
        self
    }

    /// Replace or clear the [`RebindHook`].
    pub fn set_rebind(&mut self, rebind: Option<RebindHook<B>>) {
        self.rebind = rebind;
    }

    /// Select the [`RowBatch`] policy for [`StepProvider::batch_rows`] and
    /// [`StepProvider::accumulate_batch`].
    pub fn set_row_batch(&mut self, row_batch: RowBatch) {
        if row_batch != self.row_batch {
            self.row_batch = row_batch;
            self.row_limits.clear();
        }
    }

    /// Return the active [`RowBatch`] policy.
    pub fn row_batch(&self) -> RowBatch {
        self.row_batch
    }

    /// Every multi-row dry run executed by [`StepProvider::batch_rows`], in order.
    pub fn row_fits(&self) -> &[RowFit] {
        &self.row_fits
    }

    /// Number of multi-row (`>= 2` sequences) passes executed by
    /// [`StepProvider::accumulate_batch`].
    pub fn multi_row_passes(&self) -> u64 {
        self.multi_row_passes
    }

    /// Run a pre-flight dry run of one sequence of `widest_tokens` tokens under a
    /// child [`Budget`] capped at `cap_bytes - external_live_bytes - live_bytes`,
    /// returning the measured total peak bytes (`live_bytes + child.peak_bytes()`).
    ///
    /// On success, records `cap_bytes - external_live_bytes` as the pass cap used by
    /// [`StepProvider::batch_rows`] dry runs. Refuses when `rebind` is not installed
    /// or when the dry run exceeds the child budget.
    pub fn preflight_dry_run(
        &mut self,
        widest_tokens: usize,
        cap_bytes: u64,
        external_live_bytes: u64,
    ) -> Result<u64, StepError> {
        self.pass_cap = None;
        self.row_limits.clear();
        if widest_tokens == 0 {
            return Err(contract("preflight_dry_run requires widest_tokens > 0"));
        }
        let max_len = self.model.config().max_position_embeddings;
        if widest_tokens > max_len {
            return Err(contract(format!(
                "preflight widest_tokens ({widest_tokens}) exceeds max_position_embeddings ({max_len})"
            )));
        }
        let rebind = self.rebind.as_ref().ok_or_else(|| {
            StepError::Unsupported(
                "preflight_dry_run requires a rebind hook to measure against a child budget".into(),
            )
        })?;
        let parent = self.backend.budget();
        let live = parent.live_bytes().map_err(core_err)?;
        let pass_cap = cap_bytes.saturating_sub(external_live_bytes);
        if live > pass_cap {
            return Err(StepError::Backend(format!(
                "preflight refused: resident live bytes ({live}) exceed effective cap ({pass_cap})"
            )));
        }
        let room = pass_cap - live;
        let child = parent.child(room);
        let scratch = rebind(&self.backend, child.clone());

        let vocab = self.vocab_size() as u32;
        let tokens: Vec<u32> = (0..widest_tokens).map(|i| (i as u32) % vocab).collect();
        let last = [(widest_tokens - 1) as u32];
        let target = [tokens[0]];
        let job = SequenceJob {
            tokens: &tokens,
            rows: RowTargets {
                positions: &last,
                targets: &target,
                scale: 1.0,
            },
            hidden_at: &last,
        };
        let mut zero =
            |_: &[u32], h: &[f32]| -> Result<Vec<f32>, StepError> { Ok(vec![0.0; h.len()]) };
        let ran =
            self.run_pass_on_backend(&scratch, PassMode::Unpacked(&[job]), Some(&mut zero), false);
        drop(scratch);
        match ran {
            Ok((_vals, grads)) => {
                drop(grads);
                self.pass_cap = Some(pass_cap);
                Ok(live.saturating_add(child.peak_bytes()))
            }
            Err(PassErr::Core(OjasError::CapacityExceeded { .. }))
            | Err(PassErr::Core(OjasError::OutOfRange {
                op: "Budget::try_reserve",
                ..
            })) => Err(StepError::Backend(format!(
                "preflight refused: dry run at {widest_tokens} tokens exceeded room {room} bytes \
                 (measured peak before refusal {} bytes, live {live} bytes, cap {pass_cap} bytes)",
                child.peak_bytes()
            ))),
            Err(other) => Err(other.into_step()),
        }
    }

    fn measure_pass(
        &mut self,
        width: usize,
        rows: usize,
        pass_cap: u64,
    ) -> Result<bool, StepError> {
        let rebind = self.rebind.as_ref().ok_or_else(|| {
            StepError::Unsupported(
                "measuring a multi-row pass requires a rebind hook to charge a child budget".into(),
            )
        })?;
        let vocab = self.vocab_size() as u32;
        let token_bufs: Vec<Vec<u32>> = (0..rows)
            .map(|r| {
                (0..width)
                    .map(|i| ((r * width + i) as u32) % vocab)
                    .collect()
            })
            .collect();
        let last = [(width - 1) as u32];
        let targets: Vec<[u32; 1]> = token_bufs.iter().map(|t| [t[0]]).collect();
        let jobs: Vec<SequenceJob<'_>> = token_bufs
            .iter()
            .zip(&targets)
            .map(|(tokens, target)| SequenceJob {
                tokens,
                rows: RowTargets {
                    positions: &last,
                    targets: target,
                    scale: 1.0,
                },
                hidden_at: &last,
            })
            .collect();

        let parent = self.backend.budget();
        let live = parent.live_bytes().map_err(core_err)?;
        let room = pass_cap.saturating_sub(live);
        let child = parent.child(room);
        let scratch = rebind(&self.backend, child.clone());
        let mut zero =
            |_: &[u32], h: &[f32]| -> Result<Vec<f32>, StepError> { Ok(vec![0.0; h.len()]) };
        let ran =
            self.run_pass_on_backend(&scratch, PassMode::Unpacked(&jobs), Some(&mut zero), false);
        drop(scratch);
        let fits = match ran {
            Ok((_vals, grads)) => {
                drop(grads);
                true
            }
            Err(PassErr::Core(OjasError::CapacityExceeded { .. }))
            | Err(PassErr::Core(OjasError::OutOfRange {
                op: "Budget::try_reserve",
                ..
            })) => false,
            Err(other) => return Err(other.into_step()),
        };
        self.row_fits.push(RowFit {
            width,
            rows,
            fits,
            peak_bytes: child.peak_bytes(),
            room_bytes: room,
        });
        Ok(fits)
    }

    fn fit_rows(
        &mut self,
        width: usize,
        want: usize,
        pass_cap: u64,
        exact: bool,
    ) -> Result<usize, StepError> {
        let (mut lo, mut hi) = self.row_limits.get(&width).copied().unwrap_or((1, None));
        let mut tries = 0usize;
        loop {
            let top = hi.map_or(want, |h| want.min(h - 1));
            if lo >= top || (exact && top < want) {
                break;
            }
            let probe = if exact || lo + 1 == top {
                top
            } else if hi.is_none() {
                want
            } else {
                lo + (top - lo).div_ceil(2)
            };
            tries += 1;
            if tries > MAX_FIT_TRIES {
                return Err(StepError::Backend(format!(
                    "the pass search at {width} tokens ran {MAX_FIT_TRIES} dry runs without \
                     settling ({lo} fit, {hi:?} did not)"
                )));
            }
            if self.measure_pass(width, probe, pass_cap)? {
                lo = probe;
            } else {
                hi = Some(probe);
            }
            if exact {
                break;
            }
        }
        self.row_limits.insert(width, (lo, hi));
        Ok(lo.min(want))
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
        let _ac = (self.autocast != AutocastMode::Off)
            .then(|| self.backend.autocast_region(self.autocast))
            .transpose()
            .map_err(core_err)?;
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
            let h = self.model.forward_hidden_with_options(
                &mut tape,
                &ids,
                None,
                ActivationCheckpoint::Off,
            )?;
            let h_2d = tape.reshape(h, &[t, d])?;
            let h_sel = tape.embedding(h_2d, pos_t)?;
            if let Some(head_param) = self.model.chunked_lm_head_weight() {
                let lm_head_v = Executor::param(&mut tape, head_param)?;
                let ce_mean =
                    tape.linear_cross_entropy_value(h_sel, lm_head_v, &tgt_t, None, self.ce_chunk)?;
                let sum_lp = self.backend.scale_forward(&ce_mean, -(n as f32))?;
                sum_lp.reshape(&[1])
            } else {
                let logits = self.model.forward_logits_from_hidden(&mut tape, h_sel)?;
                let lps = tape.sequence_log_probs(logits, tgt_t, None)?;
                let sum_lp = tape.reduce_sum(lps, 0)?;
                let sum_lp_1d = tape.reshape(sum_lp, &[1])?;
                Ok(tape.value(sum_lp_1d)?.clone())
            }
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
        let _ac = (self.autocast != AutocastMode::Off)
            .then(|| self.backend.autocast_region(self.autocast))
            .transpose()
            .map_err(core_err)?;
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
            let h =
                self.model
                    .forward_hidden_with_options(&mut tape, &ids, None, self.activations)?;
            let h_2d = tape.reshape(h, &[t, d])?;
            let h_sel = tape.embedding(h_2d, pos_t)?;
            if let Some(head_param) = self.model.chunked_lm_head_weight() {
                let lm_head_v = Executor::param(&mut tape, head_param)?;
                let ce_mean =
                    tape.linear_cross_entropy(h_sel, lm_head_v, tgt_t, None, self.ce_chunk)?;
                let ce_1d = tape.reshape(ce_mean, &[1])?;
                let ce_weight = self.backend.scale_forward(&lp_weight, -(n as f32))?;
                let w_leaf = tape.frozen_leaf(ce_weight)?;
                let objective = tape.mul(w_leaf, ce_1d)?;
                tape.backward(objective)?;
            } else {
                let logits = self.model.forward_logits_from_hidden(&mut tape, h_sel)?;
                let lps = tape.sequence_log_probs(logits, tgt_t, None)?;
                let sum_lp = tape.reduce_sum(lps, 0)?;
                let sum_lp_1d = tape.reshape(sum_lp, &[1])?;
                let w_leaf = tape.frozen_leaf(lp_weight)?;
                let objective = tape.mul(w_leaf, sum_lp_1d)?;
                tape.backward(objective)?;
            }
            extract_grads_and_clear(&mut tape, &self.trainable)
        })();
        drop(tape);
        self.clear_bound_vars();
        res.map_err(core_err)
    }

    /// Execute one unpacked `[B, T]` or packed `[1, T_total]` forward and backward
    /// pass on `backend` with zero explicit `backend.sync()` barriers.
    fn run_pass_on_backend(
        &self,
        backend: &B,
        mode: PassMode<'_, '_>,
        external: Option<&mut HiddenGrad<'_>>,
        allow_negative_scale: bool,
    ) -> Result<(Vec<f64>, Vec<Option<Tensor>>), PassErr> {
        let vocab = self.vocab_size();
        let max_len = self.model.config().max_position_embeddings;
        match mode {
            PassMode::Unpacked(jobs) => {
                let width = check_batch(jobs)?;
                if width > max_len {
                    return Err(contract(format!(
                        "sequence length {width} exceeds max_position_embeddings {max_len}"
                    ))
                    .into());
                }
                for job in jobs {
                    if allow_negative_scale {
                        job.validate_signed(vocab)?;
                    } else {
                        job.validate(vocab)?;
                    }
                }
            }
            PassMode::Packed(job) => {
                job.validate(vocab)?;
                let max_seg = job.max_segment_len();
                if max_seg > max_len {
                    return Err(contract(format!(
                        "packed segment length {max_seg} exceeds max_position_embeddings {max_len}"
                    ))
                    .into());
                }
            }
        }

        let _guard = AdapterModeGuard::set(&self.model, AdapterMode::Enabled);
        let _ac = (self.autocast != AutocastMode::Off)
            .then(|| backend.autocast_region(self.autocast))
            .transpose()?;
        let budget = backend.budget().clone();
        let d = self.model.config().hidden_size;

        let (n_rows, t, ids, cu_seqlens) = match mode {
            PassMode::Unpacked(jobs) => {
                let n_rows = jobs.len();
                let t = jobs[0].tokens.len();
                let all_tokens: Vec<u32> =
                    jobs.iter().flat_map(|j| j.tokens.iter().copied()).collect();
                let ids = backend.upload(&Tensor::from_u32(&all_tokens, &[n_rows, t], &budget)?)?;
                (n_rows, t, ids, None)
            }
            PassMode::Packed(job) => {
                let t = job.tokens.len();
                let ids = backend.upload(&Tensor::from_u32(job.tokens, &[1, t], &budget)?)?;
                (1, t, ids, Some(job.cu_seqlens))
            }
        };

        let any_hidden = (0..n_rows).any(|r| !mode.row(r).1.is_empty());
        if any_hidden && external.is_none() {
            return Err(
                contract("hidden positions were requested without a gradient callback").into(),
            );
        }

        let mut tape = Tape::new(backend);
        type PassRes = (Vec<(usize, usize, Tensor, bool)>, Vec<Option<Tensor>>);
        let pass_res: Result<PassRes, PassErr> = (|| {
            let h = self.model.forward_hidden_with_options(
                &mut tape,
                &ids,
                cu_seqlens,
                self.activations,
            )?;
            let h_2d = tape.reshape(h, &[n_rows * t, d])?;

            let any_targets = (0..n_rows).any(|r| !mode.row(r).0.positions.is_empty());
            let lm_head_var = if any_targets {
                match self.model.chunked_lm_head_weight() {
                    Some(head_param) => Some(Executor::param(&mut tape, head_param)?),
                    None => None,
                }
            } else {
                None
            };

            let mut losses: Vec<(usize, usize, Tensor, bool)> = Vec::new();
            let mut ce_roots: Vec<(Var, f32)> = Vec::new();
            for r in 0..n_rows {
                let (rows, _) = mode.row(r);
                let n = rows.positions.len();
                if n == 0 {
                    continue;
                }
                let base = row_base(r, t)?;
                let flat_pos: Vec<u32> = rows.positions.iter().map(|&p| base + p).collect();
                let pos_t = backend.upload(&Tensor::from_u32(&flat_pos, &[n], &budget)?)?;
                let tgt_t = backend.upload(&Tensor::from_u32(rows.targets, &[n], &budget)?)?;
                let h_sel = tape.embedding(h_2d, pos_t)?;

                if let Some(lm_head_v) = lm_head_var {
                    if rows.scale != 0.0 {
                        let loss_var = tape.linear_cross_entropy(
                            h_sel,
                            lm_head_v,
                            tgt_t,
                            None,
                            self.ce_chunk,
                        )?;
                        losses.push((r, n, tape.value(loss_var)?.clone(), true));
                        ce_roots.push((loss_var, rows.scale * (n as f32)));
                    } else {
                        let loss_t = tape.linear_cross_entropy_value(
                            h_sel,
                            lm_head_v,
                            &tgt_t,
                            None,
                            self.ce_chunk,
                        )?;
                        losses.push((r, n, loss_t, true));
                    }
                } else {
                    let logits = self.model.forward_logits_from_hidden(&mut tape, h_sel)?;
                    let lps = tape.sequence_log_probs(logits, tgt_t, None)?;
                    let sum_lp = tape.reduce_sum(lps, 0)?;
                    let sum_lp_1d = tape.reshape(sum_lp, &[1])?;
                    let ce_sum_var = tape.scale(sum_lp_1d, -1.0)?;
                    losses.push((r, n, tape.value(ce_sum_var)?.clone(), false));
                    if rows.scale != 0.0 {
                        ce_roots.push((ce_sum_var, rows.scale));
                    }
                }
            }

            let mut hidden_flat: Vec<u32> = Vec::new();
            for r in 0..n_rows {
                let (_, hidden_at) = mode.row(r);
                let base = row_base(r, t)?;
                hidden_flat.extend(hidden_at.iter().map(|&p| base + p));
            }
            let ext_root: Option<(Var, Tensor)> = if hidden_flat.is_empty() {
                None
            } else {
                let callback = external.ok_or_else(|| {
                    contract("hidden positions were requested without a gradient callback")
                })?;
                let m = hidden_flat.len();
                let pos_t = backend.upload(&Tensor::from_u32(&hidden_flat, &[m], &budget)?)?;
                let hv = tape.embedding(h_2d, pos_t)?;
                let hv_tensor = tape.value(hv)?.clone();
                let host_hv = backend.download(&hv_tensor)?;
                let dh = callback(&hidden_flat, host_hv.f32_slice()?)?;
                if dh.len() != m * d {
                    return Err(contract(format!(
                        "outside loss returned {} values for {m} positions of width {d}",
                        dh.len()
                    ))
                    .into());
                }
                if let Some(i) = dh.iter().position(|x| !x.is_finite()) {
                    return Err(contract(format!(
                        "outside loss gradient is {} at element {i}",
                        dh[i]
                    ))
                    .into());
                }
                let dh_t = backend.upload(&Tensor::from_f32(&dh, &[m, d], &budget)?)?;
                Some((hv, dh_t))
            };

            let mut roots: Vec<(Var, Tensor)> =
                Vec::with_capacity(ce_roots.len() + usize::from(ext_root.is_some()));
            for (var, seed) in ce_roots {
                let shape = tape.value(var)?.shape().to_vec();
                let seed_t = backend.fill(&shape, DType::F32, seed)?;
                roots.push((var, seed_t));
            }
            if let Some(ext) = ext_root {
                roots.push(ext);
            }

            let grads = if !roots.is_empty() {
                tape.backward_with_grads(roots)?;
                extract_grads_and_clear(&mut tape, &self.trainable)?
            } else {
                vec![None; self.trainable.len()]
            };
            Ok((losses, grads))
        })();
        drop(tape);
        drop(_guard);
        self.clear_bound_vars();

        let (losses, grads) = pass_res?;
        let mut values = vec![0.0f64; n_rows];
        for (r, n, loss_t, is_mean) in losses {
            let v = f64::from(read_scalar_f32(backend, &loss_t)?);
            values[r] = if is_mean { v * (n as f64) } else { v };
        }
        Ok((values, grads))
    }

    fn accumulate_inner(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
        allow_negative_scale: bool,
    ) -> Result<f64, StepError> {
        let (values, grads) = self
            .run_pass_on_backend(
                &self.backend,
                PassMode::Unpacked(std::slice::from_ref(job)),
                external,
                allow_negative_scale,
            )
            .map_err(PassErr::into_step)?;
        self.fold_grads(grads, mode)?;
        Ok(values.first().copied().unwrap_or(0.0))
    }

    /// Save trainable parameters, AdamW moments, and step metadata to `dir`,
    /// returning both the written file paths and the downloaded host `f32`
    /// trainable parameter buffers (in trainable parameter order) so wrappers
    /// can emit additional adapter metadata files without a second GPU readback.
    pub fn save_state_returning_params(
        &mut self,
        dir: &Path,
    ) -> Result<(Vec<PathBuf>, Vec<Vec<f32>>), StepError> {
        self.backend.sync().map_err(core_err)?;
        fs::create_dir_all(dir).map_err(io_err)?;

        let params_path = dir.join(TRAINABLE_PARAMS_FILE);
        let moments_path = dir.join(MOMENTS_FILE);
        let meta_path = dir.join(STATE_META_FILE);

        // 1. Download and save trainable parameter tensors once.
        let mut param_values: Vec<Vec<f32>> = Vec::with_capacity(self.trainable.len());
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
            param_values.push(slice.to_vec());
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

        Ok((vec![params_path, moments_path, meta_path], param_values))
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

    fn supports_packed(&self) -> bool {
        true
    }

    fn accumulate_packed(
        &mut self,
        job: &PackedSequenceJob<'_>,
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        let res = self
            .run_pass_on_backend(&self.backend, PassMode::Packed(job), external, false)
            .map_err(PassErr::into_step)
            .and_then(|(values, grads)| {
                self.fold_grads(grads, mode)?;
                Ok(values.first().copied().unwrap_or(0.0))
            });
        if res.is_err() && mode == BankMode::Overwrite {
            self.clear_bank();
        }
        res
    }

    fn batch_rows(&mut self, width: usize, want: usize) -> Result<usize, StepError> {
        check_batch_request(width, want)?;
        let max_len = self.model.config().max_position_embeddings;
        if width > max_len {
            return Err(contract(format!(
                "a pass of {width} tokens exceeds max_position_embeddings {max_len}"
            )));
        }
        let (count, exact) = match self.row_batch {
            RowBatch::Off => return Ok(1),
            RowBatch::Auto => (want, false),
            RowBatch::Rows(n) => (n.get().min(want), true),
        };
        if count == 1 {
            return Ok(1);
        }
        let Some(pass_cap) = self.pass_cap else {
            return Ok(count);
        };
        let fit = self.fit_rows(width, count, pass_cap, exact)?;
        if exact && fit < count {
            return Err(contract(format!(
                "row batch {}: a pass of {count} sequences of {width} tokens does not fit the \
                 pre-flight's {pass_cap} bytes (dry run: {:?}); budgets refuse, so the run is \
                 refused rather than run with fewer",
                self.row_batch.as_string(),
                self.row_fits.last()
            )));
        }
        Ok(fit)
    }

    fn accumulate_batch(
        &mut self,
        jobs: &[SequenceJob<'_>],
        mode: BankMode,
        external: Option<&mut HiddenGrad<'_>>,
    ) -> Result<Vec<f64>, StepError> {
        if let [job] = jobs {
            return self.accumulate(job, mode, external).map(|v| vec![v]);
        }
        if self.row_batch == RowBatch::Off {
            return accumulate_rows(self, jobs, mode, external);
        }
        let res = self
            .run_pass_on_backend(&self.backend, PassMode::Unpacked(jobs), external, false)
            .map_err(PassErr::into_step)
            .and_then(|(values, grads)| {
                self.fold_grads(grads, mode)?;
                self.multi_row_passes += 1;
                Ok(values)
            });
        if res.is_err() && mode == BankMode::Overwrite {
            self.clear_bank();
        }
        res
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
        drop(entries);
        drop(guards);
        // `Backend::sync` contract: a training loop syncs after its optimizer
        // calls and before it advances its step counter, so a fault a
        // deferred-fault backend (wgpu, Metal) holds for this update surfaces
        // here and the step is not counted.
        self.backend.sync().map_err(core_err)?;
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
        self.save_state_returning_params(dir)
            .map(|(files, _)| files)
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
