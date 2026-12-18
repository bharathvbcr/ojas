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

use ojas_core::step::{
    AdamWConfig, AdapterMode, BankMode, CheckpointContext, PreferencePairJob, RowTargets,
    SequenceJob, StepError, StepProvider,
};
use ojas_core::{exp_f64, log1p_f64};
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

    let loss = softplus_f64(-margin);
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
            let chosen_acc_ce =
                provider.accumulate_signed(&chosen_buf.as_job(chosen_scale), chosen_mode, None)?;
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

/// Hyperparameters and loop controls for unified-Tape [`DpoObjective`] and [`train_dpo`].
#[derive(Debug, Clone, PartialEq)]
pub struct TapeDpoConfig {
    /// Inverse temperature `beta > 0.0` scaling the log-odds reward margin.
    pub beta: f32,
    /// Optional SFT regularization weight `>= 0.0` added on the chosen completion.
    pub sft_weight: f32,
    /// AdamW learning rate (`> 0.0`).
    pub lr: f64,
    /// AdamW decoupled weight decay (`>= 0.0`).
    pub weight_decay: f64,
    /// AdamW first-moment decay (`0.0 <= beta1 < 1.0`).
    pub beta1: f64,
    /// AdamW second-moment decay (`0.0 <= beta2 < 1.0`).
    pub beta2: f64,
    /// AdamW denominator epsilon (`> 0.0`).
    pub eps: f64,
    /// Optional global L2 gradient-norm clip ceiling (`> 0.0`).
    pub grad_clip_norm: Option<f64>,
    /// Number of preference pairs accumulated per optimizer step (`>= 1`).
    pub grad_accum_steps: usize,
    /// Total number of optimizer steps to run (`>= 1`).
    pub max_steps: u64,
    /// Optional checkpoint save cadence in steps (`>= 1`).
    pub checkpoint_every: Option<u64>,
    /// Directory where step checkpoints (`step_<N>`) are written when
    /// `checkpoint_every` is `Some`.
    pub checkpoint_dir: Option<PathBuf>,
    /// Deterministic seed recorded into checkpoint metadata.
    pub seed: u64,
}

impl Default for TapeDpoConfig {
    fn default() -> Self {
        Self {
            beta: 0.1,
            sft_weight: 0.0,
            lr: 1e-4,
            weight_decay: 0.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            grad_clip_norm: Some(1.0),
            grad_accum_steps: 1,
            max_steps: 1,
            checkpoint_every: None,
            checkpoint_dir: None,
            seed: 0,
        }
    }
}

impl TapeDpoConfig {
    /// Validate all DPO and AdamW hyperparameters before starting training.
    pub fn validate(&self) -> Result<(), StepError> {
        if !(self.beta.is_finite() && self.beta > 0.0) {
            return Err(StepError::Contract(format!(
                "TapeDpoConfig::beta {} must be finite and > 0",
                self.beta
            )));
        }
        if !(self.sft_weight.is_finite() && self.sft_weight >= 0.0) {
            return Err(StepError::Contract(format!(
                "TapeDpoConfig::sft_weight {} must be finite and >= 0",
                self.sft_weight
            )));
        }
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(StepError::Contract(format!(
                "TapeDpoConfig::lr {} must be finite and > 0",
                self.lr
            )));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(StepError::Contract(format!(
                "TapeDpoConfig::weight_decay {} must be finite and >= 0",
                self.weight_decay
            )));
        }
        if !(self.beta1.is_finite() && (0.0..1.0).contains(&self.beta1)) {
            return Err(StepError::Contract(format!(
                "TapeDpoConfig::beta1 {} must be in [0, 1)",
                self.beta1
            )));
        }
        if !(self.beta2.is_finite() && (0.0..1.0).contains(&self.beta2)) {
            return Err(StepError::Contract(format!(
                "TapeDpoConfig::beta2 {} must be in [0, 1)",
                self.beta2
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(StepError::Contract(format!(
                "TapeDpoConfig::eps {} must be finite and > 0",
                self.eps
            )));
        }
        if let Some(clip) = self.grad_clip_norm {
            if !(clip.is_finite() && clip > 0.0) {
                return Err(StepError::Contract(format!(
                    "TapeDpoConfig::grad_clip_norm {clip} must be finite and > 0"
                )));
            }
        }
        if self.grad_accum_steps == 0 {
            return Err(StepError::Contract(
                "TapeDpoConfig::grad_accum_steps must be >= 1".into(),
            ));
        }
        if self.max_steps == 0 {
            return Err(StepError::Contract(
                "TapeDpoConfig::max_steps must be >= 1".into(),
            ));
        }
        if let Some(every) = self.checkpoint_every {
            if every == 0 {
                return Err(StepError::Contract(
                    "TapeDpoConfig::checkpoint_every must be >= 1".into(),
                ));
            }
            if self.checkpoint_dir.is_none() {
                return Err(StepError::Contract(
                    "TapeDpoConfig::checkpoint_dir must be set when checkpoint_every is Some"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

/// Tokenized `(prompt, chosen, rejected)` preference pair for [`DpoObjective`].
#[derive(Debug, Clone, PartialEq)]
pub struct DpoPairInput {
    /// Prompt token IDs (may be empty if completions include their own prefix).
    pub prompt: Vec<u32>,
    /// Preferred completion token IDs.
    pub chosen: Vec<u32>,
    /// Dispreferred completion token IDs.
    pub rejected: Vec<u32>,
    /// Optional precomputed frozen reference log-probability sum for `chosen`.
    pub ref_chosen_logp: Option<f64>,
    /// Optional precomputed frozen reference log-probability sum for `rejected`.
    pub ref_rejected_logp: Option<f64>,
}

struct PreparedSequence {
    tokens: Vec<u32>,
    positions: Vec<u32>,
    targets: Vec<u32>,
}

impl DpoPairInput {
    /// Construct a preference pair without cached reference log-probabilities.
    pub fn new(prompt: Vec<u32>, chosen: Vec<u32>, rejected: Vec<u32>) -> Self {
        Self {
            prompt,
            chosen,
            rejected,
            ref_chosen_logp: None,
            ref_rejected_logp: None,
        }
    }

    /// Construct a [`DpoPairInput`] from a validated [`PreferencePair`].
    pub fn from_preference_pair(pair: &PreferencePair) -> Self {
        Self {
            prompt: pair.prompt().to_vec(),
            chosen: pair.chosen_completion().to_vec(),
            rejected: pair.rejected_completion().to_vec(),
            ref_chosen_logp: pair.ref_logps.map(|(c, _)| c),
            ref_rejected_logp: pair.ref_logps.map(|(_, r)| r),
        }
    }

    /// Attach cached reference log-probabilities to this pair.
    pub fn with_ref_logps(mut self, ref_chosen_logp: f64, ref_rejected_logp: f64) -> Self {
        self.ref_chosen_logp = Some(ref_chosen_logp);
        self.ref_rejected_logp = Some(ref_rejected_logp);
        self
    }

    fn prepare_branch(prompt: &[u32], completion: &[u32]) -> Result<PreparedSequence, StepError> {
        if completion.is_empty() {
            return Err(StepError::Contract(
                "DPO preference pair completion must be non-empty".into(),
            ));
        }
        let total = prompt.len().saturating_add(completion.len());
        if total < 2 {
            return Err(StepError::Contract(
                "DPO preference pair prompt + completion must contain at least 2 tokens".into(),
            ));
        }
        let mut full = Vec::with_capacity(total);
        full.extend_from_slice(prompt);
        full.extend_from_slice(completion);
        let seq_len = total - 1;
        let tokens = full[..seq_len].to_vec();
        let start = prompt.len().saturating_sub(1);
        let positions: Vec<u32> = (start..seq_len)
            .map(|p| {
                u32::try_from(p).map_err(|_| {
                    StepError::Contract("DPO sequence position exceeds u32::MAX".into())
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let targets = full[start + 1..].to_vec();
        Ok(PreparedSequence {
            tokens,
            positions,
            targets,
        })
    }
}

/// Logged metrics for one completed unified-Tape [`DpoObjective::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TapeDpoStepMetrics {
    /// 1-based optimizer step number.
    pub step: u64,
    /// Mean unscaled DPO (plus optional SFT) loss across pairs in this step.
    pub loss: f64,
    /// Mean policy chosen log-probability sum.
    pub chosen_logp: f64,
    /// Mean policy rejected log-probability sum.
    pub rejected_logp: f64,
    /// Mean reference chosen log-probability sum.
    pub ref_chosen_logp: f64,
    /// Mean reference rejected log-probability sum.
    pub ref_rejected_logp: f64,
    /// Mean implicit DPO chosen reward.
    pub chosen_reward: f64,
    /// Mean implicit DPO rejected reward.
    pub rejected_reward: f64,
    /// Mean implicit DPO reward margin (`chosen_reward - rejected_reward`).
    pub reward_margin: f64,
    /// Fraction of pairs in this step where `chosen_reward > rejected_reward`.
    pub reward_accuracy: f64,
    /// Global L2 gradient norm before clipping.
    pub grad_norm: f64,
    /// Applied gradient scale factor (`<= 1.0` when clipped).
    pub grad_scale: f64,
    /// Number of preference pairs accumulated in this step.
    pub pairs_processed: usize,
}

/// Unified-Tape DPO training objective driving
/// [`StepProvider::accumulate_preference_pair`], [`StepProvider::grad_sq_norm`],
/// and [`StepProvider::adamw_step`].
#[derive(Debug, Clone)]
pub struct DpoObjective {
    config: TapeDpoConfig,
}

impl DpoObjective {
    /// Validate `config` and construct a [`DpoObjective`].
    pub fn new(config: TapeDpoConfig) -> Result<Self, StepError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Borrow the validated [`TapeDpoConfig`].
    pub fn config(&self) -> &TapeDpoConfig {
        &self.config
    }

    /// Execute one full DPO optimization step over `pairs`:
    /// accumulate pair gradients via [`StepProvider::accumulate_preference_pair`],
    /// compute global norm via [`StepProvider::grad_sq_norm`], and apply
    /// [`StepProvider::adamw_step`].
    pub fn step<P: StepProvider>(
        &self,
        provider: &mut P,
        pairs: &[DpoPairInput],
        step: u64,
    ) -> Result<TapeDpoStepMetrics, StepError> {
        if !provider.supports_preference_pair() {
            return Err(StepError::Unsupported(
                "StepProvider does not support accumulate_preference_pair".into(),
            ));
        }
        if pairs.is_empty() {
            return Err(StepError::Contract(
                "DpoObjective::step requires at least one preference pair".into(),
            ));
        }
        let loss_scale = 1.0f32 / (pairs.len() as f32);
        let mut loss_sum = 0.0f64;
        let mut chosen_lp_sum = 0.0f64;
        let mut rejected_lp_sum = 0.0f64;
        let mut ref_chosen_lp_sum = 0.0f64;
        let mut ref_rejected_lp_sum = 0.0f64;
        let mut chosen_rew_sum = 0.0f64;
        let mut rejected_rew_sum = 0.0f64;
        let mut margin_sum = 0.0f64;
        let mut accurate_count = 0usize;

        for (i, pair) in pairs.iter().enumerate() {
            let chosen = DpoPairInput::prepare_branch(&pair.prompt, &pair.chosen)?;
            let rejected = DpoPairInput::prepare_branch(&pair.prompt, &pair.rejected)?;
            let job = PreferencePairJob {
                chosen: SequenceJob {
                    tokens: &chosen.tokens,
                    rows: RowTargets {
                        positions: &chosen.positions,
                        targets: &chosen.targets,
                        scale: 1.0,
                    },
                    hidden_at: &[],
                },
                rejected: SequenceJob {
                    tokens: &rejected.tokens,
                    rows: RowTargets {
                        positions: &rejected.positions,
                        targets: &rejected.targets,
                        scale: 1.0,
                    },
                    hidden_at: &[],
                },
                beta: self.config.beta,
                loss_scale,
                sft_weight: self.config.sft_weight,
                ref_chosen_logp: pair.ref_chosen_logp,
                ref_rejected_logp: pair.ref_rejected_logp,
            };
            let mode = if i == 0 {
                BankMode::Overwrite
            } else {
                BankMode::Add
            };
            let m = provider.accumulate_preference_pair(&job, mode)?;
            loss_sum += m.loss;
            chosen_lp_sum += m.chosen_logp;
            rejected_lp_sum += m.rejected_logp;
            ref_chosen_lp_sum += m.ref_chosen_logp;
            ref_rejected_lp_sum += m.ref_rejected_logp;
            chosen_rew_sum += m.chosen_reward;
            rejected_rew_sum += m.rejected_reward;
            margin_sum += m.reward_margin;
            if m.reward_accurate {
                accurate_count += 1;
            }
        }

        let grad_sq_norm = provider.grad_sq_norm()?;
        if !grad_sq_norm.is_finite() || grad_sq_norm < 0.0 {
            return Err(StepError::Backend(format!(
                "DpoObjective::step received non-finite or negative grad_sq_norm {grad_sq_norm}"
            )));
        }
        let grad_norm = grad_sq_norm.sqrt();
        let grad_scale = match self.config.grad_clip_norm {
            Some(max_norm) if grad_norm > max_norm => max_norm / grad_norm,
            _ => 1.0,
        };

        let n_trainable = provider.parameters().iter().filter(|p| p.trainable).count();
        let hyper = AdamWConfig {
            lr: self.config.lr,
            beta1: self.config.beta1,
            beta2: self.config.beta2,
            eps: self.config.eps,
            weight_decay: self.config.weight_decay,
            grad_scale,
        };
        let lr_scale = vec![1.0f64; n_trainable];
        let weight_decay = vec![self.config.weight_decay; n_trainable];
        provider.adamw_step(&hyper, step, &lr_scale, &weight_decay)?;

        let n = pairs.len() as f64;
        Ok(TapeDpoStepMetrics {
            step,
            loss: loss_sum / n,
            chosen_logp: chosen_lp_sum / n,
            rejected_logp: rejected_lp_sum / n,
            ref_chosen_logp: ref_chosen_lp_sum / n,
            ref_rejected_logp: ref_rejected_lp_sum / n,
            chosen_reward: chosen_rew_sum / n,
            rejected_reward: rejected_rew_sum / n,
            reward_margin: margin_sum / n,
            reward_accuracy: accurate_count as f64 / n,
            grad_norm,
            grad_scale,
            pairs_processed: pairs.len(),
        })
    }
}

/// Run a multi-step unified-Tape DPO training loop over an iterator of
/// [`DpoPairInput`]s, logging [`TapeDpoStepMetrics`] to `on_step` and
/// optionally saving checkpoints via [`StepProvider::save_state_with`].
pub fn train_dpo<P, I, F>(
    provider: &mut P,
    objective: &DpoObjective,
    pairs: I,
    mut on_step: F,
) -> Result<Vec<TapeDpoStepMetrics>, StepError>
where
    P: StepProvider,
    I: IntoIterator<Item = DpoPairInput>,
    F: FnMut(&TapeDpoStepMetrics),
{
    let cfg = objective.config();
    cfg.validate()?;
    let mut iter = pairs.into_iter();
    let mut history = Vec::with_capacity(cfg.max_steps as usize);
    let mut consumed = 0u64;

    for step in 1..=cfg.max_steps {
        let mut batch = Vec::with_capacity(cfg.grad_accum_steps);
        for _ in 0..cfg.grad_accum_steps {
            match iter.next() {
                Some(pair) => batch.push(pair),
                None => break,
            }
        }
        if batch.is_empty() {
            break;
        }
        consumed += batch.len() as u64;
        let metrics = objective.step(provider, &batch, step)?;
        on_step(&metrics);
        history.push(metrics);

        if let (Some(every), Some(dir)) = (cfg.checkpoint_every, cfg.checkpoint_dir.as_ref()) {
            if step % every == 0 {
                let step_dir = dir.join(format!("step_{step}"));
                let ctx = CheckpointContext {
                    optimizer_step: step,
                    seed: cfg.seed,
                    epoch: 0,
                    consumed_digest: format!("dpo:{consumed}"),
                };
                provider.save_state_with(&step_dir, &ctx)?;
            }
        }
    }

    Ok(history)
}

#[cfg(test)]
mod tape_dpo_tests {
    use super::*;
    use crate::lappi::step::{ParamSpec, PreferencePairMetrics, StorageDtype};

    struct MockDpoProvider {
        params: Vec<ParamSpec>,
        steps: u64,
        last_scale: f64,
        saved_steps: Vec<u64>,
    }

    impl MockDpoProvider {
        fn new() -> Self {
            Self {
                params: vec![
                    ParamSpec {
                        name: "base.w".into(),
                        shape: vec![2, 2],
                        trainable: false,
                        storage: StorageDtype::F32,
                    },
                    ParamSpec {
                        name: "lora.a".into(),
                        shape: vec![2, 1],
                        trainable: true,
                        storage: StorageDtype::F32,
                    },
                ],
                steps: 0,
                last_scale: 0.0,
                saved_steps: Vec::new(),
            }
        }
    }

    impl StepProvider for MockDpoProvider {
        fn parameters(&self) -> &[ParamSpec] {
            &self.params
        }

        fn hidden_size(&self) -> usize {
            4
        }

        fn vocab_size(&self) -> usize {
            16
        }

        fn accumulate(
            &mut self,
            _job: &SequenceJob<'_>,
            _mode: BankMode,
            _external: Option<&mut crate::lappi::step::HiddenGrad<'_>>,
        ) -> Result<f64, StepError> {
            Err(StepError::Unsupported("mock".into()))
        }

        fn supports_preference_pair(&self) -> bool {
            true
        }

        fn accumulate_preference_pair(
            &mut self,
            job: &PreferencePairJob<'_>,
            _mode: BankMode,
        ) -> Result<PreferencePairMetrics, StepError> {
            job.validate(self.vocab_size())?;
            Ok(PreferencePairMetrics {
                loss: 0.5,
                chosen_logp: -2.0,
                rejected_logp: -3.5,
                ref_chosen_logp: -2.2,
                ref_rejected_logp: -3.0,
                chosen_reward: 0.02,
                rejected_reward: -0.05,
                reward_margin: 0.07,
                reward_accurate: true,
            })
        }

        fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
            Ok(4.0) // norm = 2.0
        }

        fn adamw_step(
            &mut self,
            hyper: &AdamWConfig,
            step: u64,
            lr_scale: &[f64],
            weight_decay: &[f64],
        ) -> Result<(), StepError> {
            assert_eq!(lr_scale.len(), 1);
            assert_eq!(weight_decay.len(), 1);
            assert_eq!(step, self.steps + 1);
            self.steps = step;
            self.last_scale = hyper.grad_scale;
            Ok(())
        }

        fn supports_lr_scale(&self) -> bool {
            true
        }

        fn step_count(&self) -> u64 {
            self.steps
        }

        fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
            Ok(vec![vec![0.0; 2]])
        }

        fn describe(&self) -> String {
            "mock-dpo".into()
        }

        fn save_state(&mut self, _dir: &std::path::Path) -> Result<Vec<PathBuf>, StepError> {
            Ok(Vec::new())
        }

        fn load_state(&mut self, _dir: &std::path::Path) -> Result<(), StepError> {
            Ok(())
        }

        fn save_state_with(
            &mut self,
            _dir: &std::path::Path,
            ctx: &CheckpointContext,
        ) -> Result<Vec<PathBuf>, StepError> {
            self.saved_steps.push(ctx.optimizer_step);
            Ok(Vec::new())
        }
    }

    #[test]
    fn tape_dpo_config_validates_hyperparameters() {
        assert!(TapeDpoConfig::default().validate().is_ok());
        assert!(TapeDpoConfig {
            beta: 0.0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(TapeDpoConfig {
            sft_weight: -0.1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(TapeDpoConfig {
            grad_clip_norm: Some(0.0),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(TapeDpoConfig {
            checkpoint_every: Some(1),
            checkpoint_dir: None,
            ..Default::default()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn train_dpo_accumulates_clips_logs_and_checkpoints() {
        let mut provider = MockDpoProvider::new();
        let cfg = TapeDpoConfig {
            beta: 0.1,
            grad_clip_norm: Some(1.0),
            grad_accum_steps: 2,
            max_steps: 2,
            checkpoint_every: Some(2),
            checkpoint_dir: Some(PathBuf::from("/tmp/mock-dpo-ckpt")),
            ..Default::default()
        };
        let obj = DpoObjective::new(cfg).unwrap();
        let pairs: Vec<DpoPairInput> = (0..4)
            .map(|_| DpoPairInput::new(vec![1, 2], vec![3, 4], vec![5, 6]))
            .collect();
        let mut logged = Vec::new();
        let history = train_dpo(&mut provider, &obj, pairs, |m| logged.push(*m)).unwrap();

        assert_eq!(history.len(), 2);
        assert_eq!(logged, history);
        assert_eq!(history[0].step, 1);
        assert_eq!(history[0].pairs_processed, 2);
        assert_eq!(history[0].reward_accuracy, 1.0);
        assert!((history[0].grad_norm - 2.0).abs() < 1e-12);
        assert!((history[0].grad_scale - 0.5).abs() < 1e-12);
        assert!((provider.last_scale - 0.5).abs() < 1e-12);
        assert_eq!(provider.saved_steps, vec![2]);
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
}
