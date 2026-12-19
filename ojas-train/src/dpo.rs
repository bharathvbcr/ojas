//! Single-model Direct Preference Optimization (DPO) over [`StepProvider`].
//!
//! Decomposes each preference pair `(prompt, chosen, rejected)` into:
//! 1. Forward-only reference scoring with adapters disabled
//!    ([`StepProvider::score_forward`] with [`AdapterMode::Disabled`]), or a
//!    cache hit from [`PreferencePairDataset`] when reference caching is enabled.
//! 2. Forward-only policy scoring with adapters enabled
//!    ([`StepProvider::score_forward`] with [`AdapterMode::Enabled`]).
//! 3. Pure-Rust, no-libm host `f64` DPO margin, `softplus(-margin)` loss, and
//!    exact signed scalar weights (`+beta * sigmoid(-margin) / accum` for chosen,
//!    `-beta * sigmoid(-margin) / accum` for rejected).
//! 4. Sequential chosen and rejected [`StepProvider::accumulate_signed`] passes
//!    so peak activation memory stays bounded to a single sequence pass.
//! 5. Standard [`StepProvider::grad_sq_norm`] clipping, [`StepProvider::adamw_step`],
//!    and [`StepProvider::save_state_with`] / [`StepProvider::load_state_with`]
//!    checkpointing.
//!
//! Online GRPO, rollout sampling, and reward model training are explicitly out
//! of scope here.

use std::fmt;
use std::path::{Path, PathBuf};

use ojas_autograd::{Tape, Var};
use ojas_core::step::{
    AdamWConfig, AdapterMode, BankMode, CheckpointContext, PreferencePairJob, RowTargets,
    SequenceJob, StepError, StepProvider,
};
use ojas_core::{exp_f64, log1p_f64, Backend, OjasError, Tensor};
use ojas_data::{CounterRng, DatasetError, PreferencePair, PreferencePairDataset};
use ojas_io::sha256::{to_hex, Sha256};

/// Errors returned by [`DpoTrainer`], [`DpoConfig::validate`], and [`dpo_eval_pair`].
#[derive(Debug)]
pub enum DpoError {
    /// Invalid DPO trainer configuration or scalar argument.
    InvalidConfig(String),
    /// Dataset access or reference-cache update failed.
    Dataset(DatasetError),
    /// Underlying [`StepProvider`] failed or refused an unsupported operation.
    Provider(StepError),
    /// A non-finite reference log-probability, policy loss, margin, weight, or
    /// gradient norm was encountered; the step stopped before `adamw_step`.
    NonFinite(String),
}

impl fmt::Display for DpoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "dpo invalid config: {msg}"),
            Self::Dataset(err) => write!(f, "dpo dataset error: {err}"),
            Self::Provider(err) => write!(f, "dpo provider error: {err}"),
            Self::NonFinite(msg) => write!(f, "dpo non-finite value: {msg}"),
        }
    }
}

impl std::error::Error for DpoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Dataset(e) => Some(e),
            Self::Provider(e) => Some(e),
            Self::InvalidConfig(_) | Self::NonFinite(_) => None,
        }
    }
}

impl From<DatasetError> for DpoError {
    fn from(err: DatasetError) -> Self {
        Self::Dataset(err)
    }
}

impl From<StepError> for DpoError {
    fn from(err: StepError) -> Self {
        Self::Provider(err)
    }
}

/// Deterministic, no-libm `softplus(x) = ln(1 + e^x)` in `f64`, using
/// [`ojas_core::exp_f64`] and [`ojas_core::log1p_f64`].
///
/// Numerically stable across the entire finite `f64` range and bit-identical
/// across platforms (zero `libm` calls).
#[inline]
pub fn softplus_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        x + log1p_f64(exp_f64(-x))
    } else {
        log1p_f64(exp_f64(x))
    }
}

/// Deterministic, no-libm `log_sigmoid(x) = ln(sigmoid(x)) = -ln(1 + e^{-x})`
/// in `f64`, using [`ojas_core::exp_f64`] and [`ojas_core::log1p_f64`].
///
/// Numerically stable across the entire finite `f64` range and bit-identical
/// across platforms (zero `libm` calls). Matches [`ojas_core::BackendModule::log_sigmoid_forward`]
/// and [`Tape::log_sigmoid`].
#[inline]
pub fn log_sigmoid_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        -log1p_f64(exp_f64(-x))
    } else {
        x - log1p_f64(exp_f64(x))
    }
}

/// Deterministic, no-libm `sigmoid(x) = 1 / (1 + e^{-x})` in `f64`, using
/// [`ojas_core::exp_f64`].
///
/// Numerically stable across the entire finite `f64` range and bit-identical
/// across platforms (zero `libm` calls).
#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        1.0 / (1.0 + exp_f64(-x))
    } else {
        let e = exp_f64(x);
        e / (1.0 + e)
    }
}

/// Host `f64` DPO evaluation for a single preference pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpoPairEval {
    /// Policy log-probability of the chosen completion (`-ce_sum_chosen`).
    pub policy_chosen_logp: f64,
    /// Policy log-probability of the rejected completion (`-ce_sum_rejected`).
    pub policy_rejected_logp: f64,
    /// Frozen reference log-probability of the chosen completion.
    pub ref_chosen_logp: f64,
    /// Frozen reference log-probability of the rejected completion.
    pub ref_rejected_logp: f64,
    /// Implicit chosen reward `beta * (policy_chosen_logp - ref_chosen_logp)`.
    pub reward_chosen: f64,
    /// Implicit rejected reward `beta * (policy_rejected_logp - ref_rejected_logp)`.
    pub reward_rejected: f64,
    /// DPO log-ratio margin `reward_chosen - reward_rejected`.
    pub margin: f64,
    /// DPO loss `softplus(-margin) = -ln(sigmoid(margin))`.
    pub loss: f64,
    /// Exact positive row scale for the chosen completion: `+beta * sigmoid(-margin) / accum`.
    pub chosen_scale: f64,
    /// Exact negative row scale for the rejected completion: `-beta * sigmoid(-margin) / accum`.
    pub rejected_scale: f64,
}

/// Evaluate one DPO preference pair in pure-Rust no-libm `f64` arithmetic.
///
/// Given sequence completion log-probabilities `log pi(y | x) = -ce_sum(y)`:
/// - `margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))`
/// - `loss = softplus(-margin)`
/// - `chosen_scale = +beta * sigmoid(-margin) / accum`
/// - `rejected_scale = -beta * sigmoid(-margin) / accum`
///
/// Refuses non-finite inputs, `beta <= 0.0`, `accum == 0`, or non-finite outputs.
pub fn dpo_eval_pair(
    policy_chosen_logp: f64,
    policy_rejected_logp: f64,
    ref_chosen_logp: f64,
    ref_rejected_logp: f64,
    beta: f64,
    accum: usize,
) -> Result<DpoPairEval, DpoError> {
    if !(beta.is_finite() && beta > 0.0) {
        return Err(DpoError::InvalidConfig(format!(
            "beta must be finite and > 0, got {beta}"
        )));
    }
    if accum == 0 {
        return Err(DpoError::InvalidConfig(
            "grad_accum_steps must be at least 1".to_string(),
        ));
    }
    for (name, v) in [
        ("policy_chosen_logp", policy_chosen_logp),
        ("policy_rejected_logp", policy_rejected_logp),
        ("ref_chosen_logp", ref_chosen_logp),
        ("ref_rejected_logp", ref_rejected_logp),
    ] {
        if !v.is_finite() {
            return Err(DpoError::NonFinite(format!("{name} is {v}")));
        }
    }

    let reward_chosen = beta * (policy_chosen_logp - ref_chosen_logp);
    let reward_rejected = beta * (policy_rejected_logp - ref_rejected_logp);
    let margin = reward_chosen - reward_rejected;
    if !margin.is_finite() {
        return Err(DpoError::NonFinite(format!("margin is {margin}")));
    }

    let loss = -log_sigmoid_f64(margin);
    let weight = beta * sigmoid_f64(-margin) / (accum as f64);
    let chosen_scale = weight;
    let rejected_scale = -weight;
    if !loss.is_finite() || !chosen_scale.is_finite() || !rejected_scale.is_finite() {
        return Err(DpoError::NonFinite(format!(
            "loss={loss}, chosen_scale={chosen_scale}, rejected_scale={rejected_scale}"
        )));
    }

    Ok(DpoPairEval {
        policy_chosen_logp,
        policy_rejected_logp,
        ref_chosen_logp,
        ref_rejected_logp,
        reward_chosen,
        reward_rejected,
        margin,
        loss,
        chosen_scale,
        rejected_scale,
    })
}

/// Build the scalar DPO loss `-log_sigmoid(beta * ((pi_c - pi_r) - (ref_c - ref_r)))`
/// directly on an autograd [`Tape`] using [`Tape::log_sigmoid`].
///
/// `policy_chosen_logp` and `policy_rejected_logp` must be scalar (`[]`) variables
/// on `tape` representing the policy completion log-probability sums.
/// `ref_chosen_logp` and `ref_rejected_logp` are the frozen reference completion
/// log-probability sums, and `beta` must be finite and strictly positive.
pub fn dpo_margin_loss_on_tape<B: Backend>(
    tape: &mut Tape<B>,
    policy_chosen_logp: Var,
    policy_rejected_logp: Var,
    ref_chosen_logp: f32,
    ref_rejected_logp: f32,
    beta: f32,
) -> Result<Var, OjasError> {
    if !(beta.is_finite() && beta > 0.0) {
        return Err(OjasError::OutOfRange {
            op: "dpo_margin_loss_on_tape",
            detail: format!("beta must be finite and > 0, got {beta}"),
        });
    }
    let ref_margin = ref_chosen_logp - ref_rejected_logp;
    if !ref_chosen_logp.is_finite() || !ref_rejected_logp.is_finite() || !ref_margin.is_finite() {
        return Err(OjasError::NonFinite {
            op: "dpo_margin_loss_on_tape",
        });
    }
    let budget = tape.backend().budget().clone();
    let ref_margin_var = tape.frozen_leaf(Tensor::from_f32(&[ref_margin], &[], &budget)?)?;
    let policy_margin = tape.sub(policy_chosen_logp, policy_rejected_logp)?;
    let delta = tape.sub(policy_margin, ref_margin_var)?;
    let scaled_margin = tape.scale(delta, beta)?;
    let log_sig = tape.log_sigmoid(scaled_margin)?;
    tape.scale(log_sig, -1.0)
}

/// Build the scalar DPO loss directly from chosen and rejected logit tensors on
/// an autograd [`Tape`] using [`Tape::sequence_log_probs`] and [`Tape::log_sigmoid`].
///
/// For each branch, computes per-token completion log-probabilities via
/// [`Tape::sequence_log_probs`] (skipping `ignore_index` prompt positions when
/// provided), sums them via [`Tape::reduce_sum`], and applies
/// [`dpo_margin_loss_on_tape`].
#[allow(clippy::too_many_arguments)]
pub fn dpo_logits_loss_on_tape<B: Backend>(
    tape: &mut Tape<B>,
    chosen_logits: Var,
    chosen_targets: Tensor,
    rejected_logits: Var,
    rejected_targets: Tensor,
    ignore_index: Option<u32>,
    ref_chosen_logp: f32,
    ref_rejected_logp: f32,
    beta: f32,
) -> Result<Var, OjasError> {
    let chosen_tok_lp = tape.sequence_log_probs(chosen_logits, chosen_targets, ignore_index)?;
    let policy_chosen_logp = tape.reduce_sum(chosen_tok_lp, 0)?;
    let rejected_tok_lp =
        tape.sequence_log_probs(rejected_logits, rejected_targets, ignore_index)?;
    let policy_rejected_logp = tape.reduce_sum(rejected_tok_lp, 0)?;
    dpo_margin_loss_on_tape(
        tape,
        policy_chosen_logp,
        policy_rejected_logp,
        ref_chosen_logp,
        ref_rejected_logp,
        beta,
    )
}

/// Configuration for [`DpoTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct DpoConfig {
    /// KL penalty temperature `beta > 0`.
    pub beta: f64,
    /// Number of preference pairs accumulated per optimizer step (`>= 1`).
    pub grad_accum_steps: usize,
    /// AdamW learning rate (`> 0`).
    pub lr: f64,
    /// AdamW `beta1` in `[0, 1)`.
    pub beta1: f64,
    /// AdamW `beta2` in `[0, 1)`.
    pub beta2: f64,
    /// AdamW `eps` (`> 0`).
    pub eps: f64,
    /// AdamW decoupled weight decay (`>= 0`).
    pub weight_decay: f64,
    /// Optional global L2 gradient norm clipping threshold (`> 0`).
    pub max_grad_norm: Option<f64>,
    /// When `true`, cache frozen reference log-probabilities on the dataset so
    /// subsequent epochs skip redundant reference forward passes.
    pub cache_reference_logps: bool,
    /// Deterministic seed controlling epoch ordering and checkpoint context.
    pub seed: u64,
    /// When `true`, deterministically permute dataset order each epoch using `seed`.
    pub shuffle: bool,
}

impl Default for DpoConfig {
    fn default() -> Self {
        Self {
            beta: 0.1,
            grad_accum_steps: 1,
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: Some(1.0),
            cache_reference_logps: true,
            seed: 0,
            shuffle: false,
        }
    }
}

impl DpoConfig {
    /// Validate all hyperparameters before training begins.
    pub fn validate(&self) -> Result<(), DpoError> {
        if !(self.beta.is_finite() && self.beta > 0.0) {
            return Err(DpoError::InvalidConfig(format!(
                "beta must be finite and > 0, got {}",
                self.beta
            )));
        }
        if self.grad_accum_steps == 0 {
            return Err(DpoError::InvalidConfig(
                "grad_accum_steps must be at least 1".to_string(),
            ));
        }
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(DpoError::InvalidConfig(format!(
                "lr must be finite and > 0, got {}",
                self.lr
            )));
        }
        if !(self.beta1.is_finite() && (0.0..1.0).contains(&self.beta1)) {
            return Err(DpoError::InvalidConfig(format!(
                "beta1 must be in [0, 1), got {}",
                self.beta1
            )));
        }
        if !(self.beta2.is_finite() && (0.0..1.0).contains(&self.beta2)) {
            return Err(DpoError::InvalidConfig(format!(
                "beta2 must be in [0, 1), got {}",
                self.beta2
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(DpoError::InvalidConfig(format!(
                "eps must be finite and > 0, got {}",
                self.eps
            )));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(DpoError::InvalidConfig(format!(
                "weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        if let Some(max_norm) = self.max_grad_norm {
            if !(max_norm.is_finite() && max_norm > 0.0) {
                return Err(DpoError::InvalidConfig(format!(
                    "max_grad_norm must be finite and > 0, got {max_norm}"
                )));
            }
        }
        Ok(())
    }
}

/// Metrics recorded for one completed [`DpoTrainer::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpoStepMetrics {
    /// 1-based optimizer step count after `adamw_step`.
    pub step: u64,
    /// Mean DPO loss across the `grad_accum_steps` pairs in this step.
    pub loss: f64,
    /// Mean DPO margin across the pairs in this step.
    pub mean_margin: f64,
    /// Mean implicit chosen reward across the pairs in this step.
    pub mean_reward_chosen: f64,
    /// Mean implicit rejected reward across the pairs in this step.
    pub mean_reward_rejected: f64,
    /// Fraction of pairs in this step with strictly positive margin (`margin > 0`).
    pub reward_accuracy: f64,
    /// Pre-clip L2 gradient norm from [`StepProvider::grad_sq_norm`].
    pub grad_norm: f64,
    /// Gradient clipping scale passed to [`StepProvider::adamw_step`].
    pub grad_scale: f64,
    /// Number of adapter-disabled reference forward passes executed in this step
    /// (`0` when all pairs were served from cached reference log-probabilities).
    pub ref_forward_passes: u64,
}

/// Owned token/position/target slices for one causal completion sequence job.
struct CompletionBuffers {
    input_tokens: Vec<u32>,
    positions: Vec<u32>,
    targets: Vec<u32>,
}

impl CompletionBuffers {
    fn from_sequence(seq: &[u32], prompt_len: usize) -> Result<Self, DpoError> {
        if prompt_len == 0 || seq.len() <= prompt_len {
            return Err(DpoError::InvalidConfig(format!(
                "invalid preference sequence: len={}, prompt_len={prompt_len}",
                seq.len()
            )));
        }
        let input_len = seq.len() - 1;
        let input_tokens = seq[..input_len].to_vec();
        let mut positions = Vec::with_capacity(seq.len() - prompt_len);
        for p in (prompt_len - 1)..input_len {
            let p_u32 = u32::try_from(p)
                .map_err(|_| DpoError::InvalidConfig(format!("position {p} exceeds u32::MAX")))?;
            positions.push(p_u32);
        }
        let targets = seq[prompt_len..].to_vec();
        Ok(Self {
            input_tokens,
            positions,
            targets,
        })
    }

    fn as_job(&self, scale: f32) -> SequenceJob<'_> {
        SequenceJob {
            tokens: &self.input_tokens,
            rows: RowTargets {
                positions: &self.positions,
                targets: &self.targets,
                scale,
            },
            hidden_at: &[],
        }
    }
}

/// Build chosen and rejected completion jobs for `pair`.
fn pair_buffers(pair: &PreferencePair) -> Result<(CompletionBuffers, CompletionBuffers), DpoError> {
    let chosen = CompletionBuffers::from_sequence(&pair.chosen, pair.prompt_len)?;
    let rejected = CompletionBuffers::from_sequence(&pair.rejected, pair.prompt_len)?;
    Ok((chosen, rejected))
}

/// Convert a finite `f64` DPO scale into an `f32` row scale for
/// [`StepProvider::accumulate_signed`].
///
/// Exact saturation (`|scale|` below `f32::MIN_POSITIVE`, e.g. `margin > 88`)
/// flushes cleanly to `0.0` so the provider runs a zero-gradient pass instead
/// of tripping subnormal rejection; non-finite values return [`DpoError::NonFinite`].
fn quantize_dpo_scale(scale: f64, label: &str) -> Result<f32, DpoError> {
    if !scale.is_finite() {
        return Err(DpoError::NonFinite(format!("{label} is {scale}")));
    }
    let s = scale as f32;
    if !s.is_finite() {
        return Err(DpoError::NonFinite(format!(
            "{label} overflowed f32 ({scale})"
        )));
    }
    if s != 0.0 && !s.is_normal() {
        Ok(0.0)
    } else {
        Ok(s)
    }
}

/// Deterministic Fisher-Yates permutation of `0..len` driven by `CounterRng`.
fn deterministic_order(len: usize, seed: u64, epoch: u64, shuffle: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    if !shuffle || len <= 1 {
        return order;
    }
    let epoch_seed = seed ^ epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut rng = CounterRng::new(epoch_seed);
    for i in (1..len).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        order.swap(i, j);
    }
    order
}

/// Single-model Direct Preference Optimization trainer over [`StepProvider`].
#[derive(Debug, Clone)]
pub struct DpoTrainer {
    config: DpoConfig,
    epoch: u64,
    cursor: usize,
    order: Vec<usize>,
    order_len: usize,
    ref_passes_total: u64,
    consumed_hasher: Sha256,
}

impl DpoTrainer {
    /// Create a new [`DpoTrainer`] after validating `config`.
    pub fn new(config: DpoConfig) -> Result<Self, DpoError> {
        config.validate()?;
        Ok(Self {
            config,
            epoch: 0,
            cursor: 0,
            order: Vec::new(),
            order_len: 0,
            ref_passes_total: 0,
            consumed_hasher: Sha256::new(),
        })
    }

    /// Borrow the trainer's [`DpoConfig`].
    pub fn config(&self) -> &DpoConfig {
        &self.config
    }

    /// Current zero-based epoch index.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Total adapter-disabled reference forward passes executed by this trainer.
    pub fn ref_passes_total(&self) -> u64 {
        self.ref_passes_total
    }

    /// Build the [`CheckpointContext`] matching this trainer's current cursor
    /// and consumed-pair digest for `provider`.
    pub fn checkpoint_context<P: StepProvider>(&self, provider: &P) -> CheckpointContext {
        let digest = to_hex(&self.consumed_hasher.clone().finalize());
        CheckpointContext {
            optimizer_step: provider.step_count(),
            seed: self.config.seed,
            epoch: self.epoch,
            consumed_digest: digest,
        }
    }

    /// Precompute and cache frozen-reference log-probabilities for every
    /// uncached pair in `dataset` using [`StepProvider::score_forward`] with
    /// [`AdapterMode::Disabled`].
    ///
    /// Returns the number of reference forward passes executed (`2` per newly
    /// scored pair, `0` for pairs that already had cached log-probabilities).
    pub fn precompute_reference_logps<P: StepProvider>(
        &mut self,
        provider: &mut P,
        dataset: &mut PreferencePairDataset,
    ) -> Result<u64, DpoError> {
        if dataset.vocab_size() > provider.vocab_size() {
            return Err(DpoError::InvalidConfig(format!(
                "dataset vocab_size {} exceeds provider vocab_size {}",
                dataset.vocab_size(),
                provider.vocab_size()
            )));
        }
        let mut passes = 0u64;
        for idx in 0..dataset.len() {
            if dataset.pair(idx)?.ref_logps.is_some() {
                continue;
            }
            let (chosen_buf, rejected_buf) = pair_buffers(dataset.pair(idx)?)?;
            let chosen_ce =
                provider.score_forward(&chosen_buf.as_job(0.0), AdapterMode::Disabled)?;
            let rejected_ce =
                provider.score_forward(&rejected_buf.as_job(0.0), AdapterMode::Disabled)?;
            if !chosen_ce.is_finite() || !rejected_ce.is_finite() {
                return Err(DpoError::NonFinite(format!(
                    "pair {idx}: reference cross-entropy ({chosen_ce}, {rejected_ce}) is not finite"
                )));
            }
            dataset.set_ref_logps(idx, -chosen_ce, -rejected_ce)?;
            passes += 2;
        }
        self.ref_passes_total += passes;
        Ok(passes)
    }

    fn next_pair_index(&mut self, len: usize) -> usize {
        if self.order_len != len || self.order.is_empty() {
            self.order =
                deterministic_order(len, self.config.seed, self.epoch, self.config.shuffle);
            self.order_len = len;
            self.cursor = 0;
        } else if self.cursor >= len {
            self.epoch += 1;
            self.order =
                deterministic_order(len, self.config.seed, self.epoch, self.config.shuffle);
            self.cursor = 0;
        }
        let idx = self.order[self.cursor];
        self.cursor += 1;
        idx
    }

    /// Execute one DPO optimizer step over `config.grad_accum_steps` preference
    /// pairs from `dataset`, accumulating chosen (`+scale`) and rejected
    /// (`-scale`) gradients sequentially into `provider`, checking finiteness
    /// and clipping via [`StepProvider::grad_sq_norm`], and applying
    /// [`StepProvider::adamw_step`].
    pub fn step<P: StepProvider>(
        &mut self,
        provider: &mut P,
        dataset: &mut PreferencePairDataset,
    ) -> Result<DpoStepMetrics, DpoError> {
        if dataset.vocab_size() > provider.vocab_size() {
            return Err(DpoError::InvalidConfig(format!(
                "dataset vocab_size {} exceeds provider vocab_size {}",
                dataset.vocab_size(),
                provider.vocab_size()
            )));
        }

        let accum = self.config.grad_accum_steps;
        let ds_len = dataset.len();
        let mut loss_sum = 0.0f64;
        let mut margin_sum = 0.0f64;
        let mut reward_chosen_sum = 0.0f64;
        let mut reward_rejected_sum = 0.0f64;
        let mut positive_margins = 0usize;
        let mut ref_passes = 0u64;
        let mut step_indices = Vec::with_capacity(accum);

        if provider.supports_device_dpo() {
            let mut pair_meta = Vec::with_capacity(accum);
            for pair_slot in 0..accum {
                let pair_idx = self.next_pair_index(ds_len);
                step_indices.push((self.epoch, pair_idx));
                let pair = dataset.pair(pair_idx)?.clone();
                let (chosen_buf, rejected_buf) = pair_buffers(&pair)?;
                let mode = if pair_slot == 0 {
                    BankMode::Overwrite
                } else {
                    BankMode::Add
                };
                let pair_job = PreferencePairJob {
                    chosen: chosen_buf.as_job(0.0),
                    rejected: rejected_buf.as_job(0.0),
                    beta: self.config.beta,
                    accum,
                    cached_ref_logps: pair.ref_logps,
                };
                provider.accumulate_preference_pair(&pair_job, mode)?;
                pair_meta.push((pair_idx, pair.ref_logps.is_none()));
            }

            let reports = provider.finish_preference_step()?;
            if reports.len() != accum {
                return Err(DpoError::Provider(StepError::Contract(format!(
                    "finish_preference_step returned {} reports for {accum} pairs",
                    reports.len()
                ))));
            }
            for ((pair_idx, was_uncached), rep) in pair_meta.into_iter().zip(reports) {
                if !rep.loss.is_finite()
                    || !rep.margin.is_finite()
                    || !rep.reward_chosen.is_finite()
                    || !rep.reward_rejected.is_finite()
                    || !rep.ref_chosen_logp.is_finite()
                    || !rep.ref_rejected_logp.is_finite()
                {
                    return Err(DpoError::NonFinite(format!(
                        "pair {pair_idx}: non-finite device DPO report {rep:?}"
                    )));
                }
                if was_uncached && self.config.cache_reference_logps {
                    dataset.set_ref_logps(pair_idx, rep.ref_chosen_logp, rep.ref_rejected_logp)?;
                }
                ref_passes += rep.ref_forward_passes;
                loss_sum += rep.loss;
                margin_sum += rep.margin;
                reward_chosen_sum += rep.reward_chosen;
                reward_rejected_sum += rep.reward_rejected;
                if rep.margin > 0.0 {
                    positive_margins += 1;
                }
            }
        } else {
            for pair_slot in 0..accum {
                let pair_idx = self.next_pair_index(ds_len);
                step_indices.push((self.epoch, pair_idx));
                let pair = dataset.pair(pair_idx)?.clone();
                let (chosen_buf, rejected_buf) = pair_buffers(&pair)?;

                // 1. Frozen reference log-probabilities (cache hit or AdapterMode::Disabled).
                let (ref_chosen_logp, ref_rejected_logp) = if let Some(cached) = pair.ref_logps {
                    cached
                } else {
                    let ref_chosen_ce =
                        provider.score_forward(&chosen_buf.as_job(0.0), AdapterMode::Disabled)?;
                    let ref_rejected_ce =
                        provider.score_forward(&rejected_buf.as_job(0.0), AdapterMode::Disabled)?;
                    if !ref_chosen_ce.is_finite() || !ref_rejected_ce.is_finite() {
                        return Err(DpoError::NonFinite(format!(
                            "pair {pair_idx}: reference cross-entropy ({ref_chosen_ce}, {ref_rejected_ce}) is not finite"
                        )));
                    }
                    ref_passes += 2;
                    let logps = (-ref_chosen_ce, -ref_rejected_ce);
                    if self.config.cache_reference_logps {
                        dataset.set_ref_logps(pair_idx, logps.0, logps.1)?;
                    }
                    logps
                };

                // 2. Policy forward-only scoring (AdapterMode::Enabled, no backward).
                let pol_chosen_ce =
                    provider.score_forward(&chosen_buf.as_job(0.0), AdapterMode::Enabled)?;
                let pol_rejected_ce =
                    provider.score_forward(&rejected_buf.as_job(0.0), AdapterMode::Enabled)?;
                if !pol_chosen_ce.is_finite() || !pol_rejected_ce.is_finite() {
                    return Err(DpoError::NonFinite(format!(
                        "pair {pair_idx}: policy cross-entropy ({pol_chosen_ce}, {pol_rejected_ce}) is not finite"
                    )));
                }

                // 3. Exact host f64 DPO margin, loss, and signed gradient scales.
                let eval = dpo_eval_pair(
                    -pol_chosen_ce,
                    -pol_rejected_ce,
                    ref_chosen_logp,
                    ref_rejected_logp,
                    self.config.beta,
                    accum,
                )?;

                let chosen_scale = quantize_dpo_scale(eval.chosen_scale, "chosen_scale")?;
                let rejected_scale = quantize_dpo_scale(eval.rejected_scale, "rejected_scale")?;

                // 4. Sequential signed-scale gradient accumulation (one sequence graph at a time).
                let chosen_mode = if pair_slot == 0 {
                    BankMode::Overwrite
                } else {
                    BankMode::Add
                };
                let chosen_acc_ce = provider.accumulate_signed(
                    &chosen_buf.as_job(chosen_scale),
                    chosen_mode,
                    None,
                )?;
                if !chosen_acc_ce.is_finite() {
                    return Err(DpoError::NonFinite(format!(
                        "pair {pair_idx}: chosen accumulate cross-entropy is {chosen_acc_ce}"
                    )));
                }
                let rejected_acc_ce = provider.accumulate_signed(
                    &rejected_buf.as_job(rejected_scale),
                    BankMode::Add,
                    None,
                )?;
                if !rejected_acc_ce.is_finite() {
                    return Err(DpoError::NonFinite(format!(
                        "pair {pair_idx}: rejected accumulate cross-entropy is {rejected_acc_ce}"
                    )));
                }

                loss_sum += eval.loss;
                margin_sum += eval.margin;
                reward_chosen_sum += eval.reward_chosen;
                reward_rejected_sum += eval.reward_rejected;
                if eval.margin > 0.0 {
                    positive_margins += 1;
                }
            }
        }

        // 5. Gradient norm, finiteness guard, clipping, and AdamW update.
        let sq_norm = provider.grad_sq_norm()?;
        if !(sq_norm.is_finite() && sq_norm >= 0.0) {
            return Err(DpoError::NonFinite(format!(
                "gradient squared norm is {sq_norm}"
            )));
        }
        let grad_norm = sq_norm.sqrt();
        if !grad_norm.is_finite() {
            return Err(DpoError::NonFinite(format!("gradient norm is {grad_norm}")));
        }
        let grad_scale = match self.config.max_grad_norm {
            Some(max_norm) if grad_norm > max_norm => max_norm / grad_norm,
            _ => 1.0,
        };
        let hyper = AdamWConfig {
            lr: self.config.lr,
            beta1: self.config.beta1,
            beta2: self.config.beta2,
            eps: self.config.eps,
            grad_scale,
            weight_decay: 0.0,
        };

        let n_trainable = provider.parameters().iter().filter(|p| p.trainable).count();
        let lr_scale = vec![1.0f64; n_trainable];
        let weight_decay = vec![self.config.weight_decay; n_trainable];
        let next_step = provider.step_count() + 1;
        provider.adamw_step(&hyper, next_step, &lr_scale, &weight_decay)?;

        self.ref_passes_total += ref_passes;
        for (ep, idx) in step_indices {
            self.consumed_hasher.update(&ep.to_le_bytes());
            self.consumed_hasher.update(&(idx as u64).to_le_bytes());
        }

        let accum_f64 = accum as f64;
        Ok(DpoStepMetrics {
            step: next_step,
            loss: loss_sum / accum_f64,
            mean_margin: margin_sum / accum_f64,
            mean_reward_chosen: reward_chosen_sum / accum_f64,
            mean_reward_rejected: reward_rejected_sum / accum_f64,
            reward_accuracy: (positive_margins as f64) / accum_f64,
            grad_norm,
            grad_scale,
            ref_forward_passes: ref_passes,
        })
    }

    /// Run `steps` consecutive DPO optimizer steps and return their metrics.
    pub fn train_steps<P: StepProvider>(
        &mut self,
        provider: &mut P,
        dataset: &mut PreferencePairDataset,
        steps: usize,
    ) -> Result<Vec<DpoStepMetrics>, DpoError> {
        let mut metrics = Vec::with_capacity(steps);
        for _ in 0..steps {
            metrics.push(self.step(provider, dataset)?);
        }
        Ok(metrics)
    }

    /// Save adapter and optimizer checkpoint state into `dir` using the
    /// trainer's current [`CheckpointContext`].
    pub fn save_checkpoint<P: StepProvider>(
        &self,
        provider: &mut P,
        dir: &Path,
    ) -> Result<Vec<PathBuf>, DpoError> {
        let ctx = self.checkpoint_context(provider);
        Ok(provider.save_state_with(dir, &ctx)?)
    }

    /// Restore adapter and optimizer checkpoint state from `dir` against an
    /// explicit [`CheckpointContext`].
    pub fn load_checkpoint<P: StepProvider>(
        &self,
        provider: &mut P,
        dir: &Path,
        context: &CheckpointContext,
    ) -> Result<(), DpoError> {
        Ok(provider.load_state_with(dir, context)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ojas_core::step::{HiddenGrad, ParamSpec};
    use ojas_core::Budget;

    #[test]
    fn softplus_and_sigmoid_match_analytical_and_extreme_values() {
        // Zero: softplus(0) = ln(2), sigmoid(0) = 0.5
        assert!((softplus_f64(0.0) - core::f64::consts::LN_2).abs() < 1e-15);
        assert_eq!(sigmoid_f64(0.0), 0.5);

        // Symmetry: sigmoid(x) + sigmoid(-x) == 1
        for x in [-50.0, -5.0, -0.5, 0.25, 3.0, 40.0] {
            assert!((sigmoid_f64(x) + sigmoid_f64(-x) - 1.0).abs() < 1e-15);
            // softplus(x) - softplus(-x) == x
            assert!((softplus_f64(x) - softplus_f64(-x) - x).abs() < 1e-12);
        }

        // Large extremes do not overflow to NaN/Inf
        assert!((softplus_f64(1000.0) - 1000.0).abs() < 1e-12);
        assert_eq!(softplus_f64(-1000.0), 0.0);
        assert_eq!(sigmoid_f64(1000.0), 1.0);
        assert_eq!(sigmoid_f64(-1000.0), 0.0);
    }

    #[test]
    fn dpo_eval_pair_computes_exact_margin_loss_and_signed_scales() {
        let eval = dpo_eval_pair(-2.0, -4.0, -2.5, -3.5, 0.2, 4).unwrap();
        // reward_chosen = 0.2 * (-2.0 - -2.5) = 0.1
        // reward_rejected = 0.2 * (-4.0 - -3.5) = -0.1
        // margin = 0.2
        assert!((eval.reward_chosen - 0.1).abs() < 1e-15);
        assert!((eval.reward_rejected - (-0.1)).abs() < 1e-15);
        assert!((eval.margin - 0.2).abs() < 1e-15);
        let expected_loss = (1.0 + (-0.2f64).exp()).ln();
        assert!((eval.loss - expected_loss).abs() < 1e-14);
        let expected_weight = 0.2 * (1.0 / (1.0 + 0.2f64.exp())) / 4.0;
        assert!((eval.chosen_scale - expected_weight).abs() < 1e-15);
        assert!((eval.rejected_scale + expected_weight).abs() < 1e-15);
    }

    #[test]
    fn dpo_eval_pair_rejects_non_finite_and_invalid_args() {
        assert!(matches!(
            dpo_eval_pair(f64::NAN, -1.0, -1.0, -1.0, 0.1, 1),
            Err(DpoError::NonFinite(_))
        ));
        assert!(matches!(
            dpo_eval_pair(-1.0, -1.0, f64::NEG_INFINITY, -1.0, 0.1, 1),
            Err(DpoError::NonFinite(_))
        ));
        assert!(matches!(
            dpo_eval_pair(-1.0, -1.0, -1.0, -1.0, 0.0, 1),
            Err(DpoError::InvalidConfig(_))
        ));
        assert!(matches!(
            dpo_eval_pair(-1.0, -1.0, -1.0, -1.0, 0.1, 0),
            Err(DpoError::InvalidConfig(_))
        ));
    }

    /// Minimal analytic provider for unit-testing `DpoTrainer` control flow:
    /// CE_sum(seq) = base_ce + adapter_weight * sum(targets).
    struct AnalyticDpoProvider {
        specs: Vec<ParamSpec>,
        adapter: f32,
        grad: f32,
        step: u64,
        ref_calls: u64,
        pol_calls: u64,
        signed_scales: Vec<f32>,
        inject_non_finite_ref: bool,
        inject_non_finite_grad: bool,
    }

    impl AnalyticDpoProvider {
        fn new() -> Self {
            Self {
                specs: vec![ParamSpec::new("lora.a", &[1])],
                adapter: 0.25,
                grad: 0.0,
                step: 0,
                ref_calls: 0,
                pol_calls: 0,
                signed_scales: Vec::new(),
                inject_non_finite_ref: false,
                inject_non_finite_grad: false,
            }
        }

        fn ce_sum(targets: &[u32], weight: f32) -> f64 {
            let s: f64 = targets.iter().map(|&t| f64::from(t + 1)).sum();
            1.0 + f64::from(weight) * s
        }
    }

    impl StepProvider for AnalyticDpoProvider {
        fn parameters(&self) -> &[ParamSpec] {
            &self.specs
        }
        fn hidden_size(&self) -> usize {
            4
        }
        fn vocab_size(&self) -> usize {
            16
        }
        fn accumulate(
            &mut self,
            job: &SequenceJob<'_>,
            _mode: BankMode,
            _external: Option<&mut HiddenGrad<'_>>,
        ) -> Result<f64, StepError> {
            job.validate(self.vocab_size())?;
            Ok(Self::ce_sum(job.rows.targets, self.adapter))
        }
        fn score_forward(
            &mut self,
            job: &SequenceJob<'_>,
            adapters: AdapterMode,
        ) -> Result<f64, StepError> {
            job.validate(self.vocab_size())?;
            match adapters {
                AdapterMode::Disabled => {
                    self.ref_calls += 1;
                    if self.inject_non_finite_ref {
                        return Ok(f64::NAN);
                    }
                    Ok(Self::ce_sum(job.rows.targets, 0.0))
                }
                AdapterMode::Enabled => {
                    self.pol_calls += 1;
                    Ok(Self::ce_sum(job.rows.targets, self.adapter))
                }
            }
        }
        fn accumulate_signed(
            &mut self,
            job: &SequenceJob<'_>,
            mode: BankMode,
            _external: Option<&mut HiddenGrad<'_>>,
        ) -> Result<f64, StepError> {
            job.validate_signed(self.vocab_size())?;
            self.signed_scales.push(job.rows.scale);
            let s: f32 = job.rows.targets.iter().map(|&t| (t + 1) as f32).sum();
            let g = job.rows.scale * s;
            match mode {
                BankMode::Overwrite => self.grad = g,
                BankMode::Add => self.grad += g,
            }
            Ok(Self::ce_sum(job.rows.targets, self.adapter))
        }
        fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
            if self.inject_non_finite_grad {
                return Ok(f64::INFINITY);
            }
            Ok(f64::from(self.grad) * f64::from(self.grad))
        }
        fn supports_lr_scale(&self) -> bool {
            true
        }
        fn adamw_step(
            &mut self,
            hyper: &AdamWConfig,
            step: u64,
            _lr_scale: &[f64],
            _weight_decay: &[f64],
        ) -> Result<(), StepError> {
            hyper.validate()?;
            self.adapter -= (hyper.lr * hyper.grad_scale * f64::from(self.grad)) as f32;
            self.step = step;
            Ok(())
        }
        fn step_count(&self) -> u64 {
            self.step
        }
        fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
            Ok(vec![vec![self.adapter]])
        }
        fn describe(&self) -> String {
            "analytic-dpo".into()
        }
        fn save_state(&mut self, _: &Path) -> Result<Vec<PathBuf>, StepError> {
            Ok(Vec::new())
        }
        fn load_state(&mut self, _: &Path) -> Result<(), StepError> {
            Ok(())
        }
    }

    #[test]
    fn trainer_caches_reference_logps_and_uses_signed_scales() {
        let budget = Budget::new(1024 * 1024);
        let pairs = vec![
            PreferencePair::new(&[1, 2], &[3, 4], &[5, 6]),
            PreferencePair::new(&[2], &[4], &[7, 8]),
        ];
        let mut ds = PreferencePairDataset::new(pairs, 16, budget).unwrap();
        let mut provider = AnalyticDpoProvider::new();
        let cfg = DpoConfig {
            beta: 0.2,
            grad_accum_steps: 2,
            lr: 1e-2,
            cache_reference_logps: true,
            ..DpoConfig::default()
        };
        let mut trainer = DpoTrainer::new(cfg).unwrap();

        let m1 = trainer.step(&mut provider, &mut ds).unwrap();
        assert_eq!(m1.step, 1);
        assert_eq!(m1.ref_forward_passes, 4);
        assert!(ds.has_all_ref_logps());
        assert_eq!(provider.signed_scales.len(), 4);
        assert!(provider.signed_scales[0] > 0.0);
        assert!(provider.signed_scales[1] < 0.0);
        assert!(provider.signed_scales[2] > 0.0);
        assert!(provider.signed_scales[3] < 0.0);

        // Epoch 2 skips all reference forward passes via cache.
        let m2 = trainer.step(&mut provider, &mut ds).unwrap();
        assert_eq!(m2.step, 2);
        assert_eq!(m2.ref_forward_passes, 0);
        assert_eq!(provider.ref_calls, 4);
    }

    #[test]
    fn trainer_stops_before_adamw_on_non_finite_ref_or_grad_norm() {
        let budget = Budget::new(1024 * 1024);
        let mut ds =
            PreferencePairDataset::new(vec![PreferencePair::new(&[1], &[2], &[3])], 16, budget)
                .unwrap();

        let mut p1 = AnalyticDpoProvider::new();
        p1.inject_non_finite_ref = true;
        let w0 = p1.adapter;
        let mut t1 = DpoTrainer::new(DpoConfig::default()).unwrap();
        assert!(matches!(
            t1.step(&mut p1, &mut ds),
            Err(DpoError::NonFinite(_))
        ));
        assert_eq!(p1.step, 0);
        assert_eq!(p1.adapter, w0);

        let mut p2 = AnalyticDpoProvider::new();
        p2.inject_non_finite_grad = true;
        let mut t2 = DpoTrainer::new(DpoConfig::default()).unwrap();
        assert!(matches!(
            t2.step(&mut p2, &mut ds),
            Err(DpoError::NonFinite(_))
        ));
        assert_eq!(p2.step, 0);
        assert_eq!(p2.adapter, w0);
    }

    #[test]
    fn log_sigmoid_f64_matches_neg_softplus_and_backend_op() {
        use ojas_core::{BackendModule, Numerics};
        use ojas_cpu::CpuBackend;

        let xs = [-500.0, -50.0, -3.5, -1.0, 0.0, 1.0, 3.5, 50.0, 500.0];
        for &x in &xs {
            let ls = log_sigmoid_f64(x);
            let neg_sp = -softplus_f64(-x);
            assert!(ls.is_finite(), "log_sigmoid_f64({x}) must be finite");
            assert_eq!(
                ls.to_bits(),
                neg_sp.to_bits(),
                "log_sigmoid_f64({x}) must match -softplus_f64(-{x}) bit-for-bit"
            );
        }
        assert!(log_sigmoid_f64(f64::NAN).is_nan());

        let be = CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact);
        let f32_xs: Vec<f32> = [-30.0, -5.0, -0.5, 0.0, 0.5, 5.0, 30.0].to_vec();
        let t = Tensor::from_f32(&f32_xs, &[f32_xs.len()], be.budget()).unwrap();
        let out = be.log_sigmoid_forward(&t).unwrap().to_f32_vec().unwrap();
        for (&x, &y) in f32_xs.iter().zip(&out) {
            let expected = log_sigmoid_f64(f64::from(x)) as f32;
            assert!(
                (y - expected).abs() <= 1e-6,
                "x={x}: backend={y}, host={expected}"
            );
        }
    }

    #[test]
    fn dpo_tape_loss_builders_match_host_dpo_eval_pair() {
        use ojas_core::Numerics;
        use ojas_cpu::CpuBackend;

        let be = CpuBackend::new(Budget::new(1 << 20)).with_numerics(Numerics::Exact);
        let budget = be.budget().clone();

        // 1. Margin-level Tape DPO loss & gradients match dpo_eval_pair.
        let pol_c = -2.75f32;
        let pol_r = -3.50f32;
        let ref_c = -3.00f32;
        let ref_r = -3.25f32;
        let beta = 0.25f32;

        let mut tape = Tape::new(&be);
        let vc = tape
            .leaf(Tensor::from_f32(&[pol_c], &[], &budget).unwrap())
            .unwrap();
        let vr = tape
            .leaf(Tensor::from_f32(&[pol_r], &[], &budget).unwrap())
            .unwrap();
        let loss_var = dpo_margin_loss_on_tape(&mut tape, vc, vr, ref_c, ref_r, beta).unwrap();
        let tape_loss = tape.value(loss_var).unwrap().to_f32_vec().unwrap()[0];
        tape.backward(loss_var).unwrap();
        let g_c = tape
            .take_grad(vc)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];
        let g_r = tape
            .take_grad(vr)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap()[0];

        let eval = dpo_eval_pair(
            f64::from(pol_c),
            f64::from(pol_r),
            f64::from(ref_c),
            f64::from(ref_r),
            f64::from(beta),
            1,
        )
        .unwrap();
        assert!((f64::from(tape_loss) - eval.loss).abs() < 1e-6);
        // d(loss)/d(pol_c) = -beta * sigmoid(-margin) = -eval.chosen_scale
        // d(loss)/d(pol_r) = +beta * sigmoid(-margin) = -eval.rejected_scale
        assert!((f64::from(g_c) + eval.chosen_scale).abs() < 1e-6);
        assert!((f64::from(g_r) + eval.rejected_scale).abs() < 1e-6);

        // 2. Logit-level Tape DPO loss using PreferencePair prompt masking (ignore_index).
        let pair = PreferencePair::new(&[0, 1], &[2, 3], &[1, 0]);
        let (ci, ct) = pair.chosen_inputs_and_targets(u32::MAX);
        let (ri, rt) = pair.rejected_inputs_and_targets(u32::MAX);
        let vocab = 4usize;
        let chosen_logits_data: Vec<f32> = (0..(ci.len() * vocab))
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let rejected_logits_data: Vec<f32> = (0..(ri.len() * vocab))
            .map(|i| ((i as f32) * 0.23).cos())
            .collect();

        let mut tape2 = Tape::new(&be);
        let lc_var = tape2
            .leaf(Tensor::from_f32(&chosen_logits_data, &[ci.len(), vocab], &budget).unwrap())
            .unwrap();
        let lr_var = tape2
            .leaf(Tensor::from_f32(&rejected_logits_data, &[ri.len(), vocab], &budget).unwrap())
            .unwrap();
        let ct_t = Tensor::from_u32(&ct, &[ct.len()], &budget).unwrap();
        let rt_t = Tensor::from_u32(&rt, &[rt.len()], &budget).unwrap();
        let loss2 = dpo_logits_loss_on_tape(
            &mut tape2,
            lc_var,
            ct_t,
            lr_var,
            rt_t,
            Some(u32::MAX),
            ref_c,
            ref_r,
            beta,
        )
        .unwrap();
        let loss2_val = tape2.value(loss2).unwrap().to_f32_vec().unwrap()[0];
        assert!(loss2_val.is_finite() && loss2_val > 0.0);
        tape2.backward(loss2).unwrap();
        let glc = tape2
            .take_grad(lc_var)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        // Prompt target position 0 was masked with ignore_index -> zero gradient on row 0.
        assert!(glc[..vocab].iter().all(|&g| g == 0.0));
        assert!(glc[vocab..].iter().any(|&g| g != 0.0));
    }
}
