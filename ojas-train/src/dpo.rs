//! Direct Preference Optimization (DPO) configuration, objective, and training
//! loop built directly over [`StepProvider::accumulate_preference_pair`].
//!
//! Each optimization step accumulates gradients across one or more preference
//! pairs using the provider's unified single-tape preference pass, measures the
//! global gradient norm via [`StepProvider::grad_sq_norm`], applies optional
//! gradient clipping and [`StepProvider::adamw_step`], and optionally writes
//! resumable checkpoints via [`StepProvider::save_state_with`].

use std::path::PathBuf;

use crate::lappi::step::{
    AdamWConfig, BankMode, CheckpointContext, PreferencePairJob, RowTargets, SequenceJob,
    StepError, StepProvider,
};

/// Hyperparameters and loop controls for [`DpoObjective`] and [`train_dpo`].
#[derive(Debug, Clone, PartialEq)]
pub struct DpoConfig {
    /// DPO inverse-temperature `beta > 0.0` (typically `0.1`).
    pub beta: f32,
    /// Optional auxiliary SFT NLL weight on the chosen completion (`>= 0.0`).
    pub sft_weight: f32,
    /// AdamW learning rate (`> 0.0`).
    pub lr: f64,
    /// Decoupled AdamW weight decay (`>= 0.0`).
    pub weight_decay: f64,
    /// AdamW first-moment decay `beta1` in `[0.0, 1.0)`.
    pub beta1: f64,
    /// AdamW second-moment decay `beta2` in `[0.0, 1.0)`.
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

impl Default for DpoConfig {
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

impl DpoConfig {
    /// Validate all DPO and AdamW hyperparameters before starting training.
    pub fn validate(&self) -> Result<(), StepError> {
        if !(self.beta.is_finite() && self.beta > 0.0) {
            return Err(StepError::Contract(format!(
                "DpoConfig::beta {} must be finite and > 0",
                self.beta
            )));
        }
        if !(self.sft_weight.is_finite() && self.sft_weight >= 0.0) {
            return Err(StepError::Contract(format!(
                "DpoConfig::sft_weight {} must be finite and >= 0",
                self.sft_weight
            )));
        }
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return Err(StepError::Contract(format!(
                "DpoConfig::lr {} must be finite and > 0",
                self.lr
            )));
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            return Err(StepError::Contract(format!(
                "DpoConfig::weight_decay {} must be finite and >= 0",
                self.weight_decay
            )));
        }
        if !(self.beta1.is_finite() && (0.0..1.0).contains(&self.beta1)) {
            return Err(StepError::Contract(format!(
                "DpoConfig::beta1 {} must be in [0, 1)",
                self.beta1
            )));
        }
        if !(self.beta2.is_finite() && (0.0..1.0).contains(&self.beta2)) {
            return Err(StepError::Contract(format!(
                "DpoConfig::beta2 {} must be in [0, 1)",
                self.beta2
            )));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Err(StepError::Contract(format!(
                "DpoConfig::eps {} must be finite and > 0",
                self.eps
            )));
        }
        if let Some(clip) = self.grad_clip_norm {
            if !(clip.is_finite() && clip > 0.0) {
                return Err(StepError::Contract(format!(
                    "DpoConfig::grad_clip_norm {clip} must be finite and > 0"
                )));
            }
        }
        if self.grad_accum_steps == 0 {
            return Err(StepError::Contract(
                "DpoConfig::grad_accum_steps must be >= 1".into(),
            ));
        }
        if self.max_steps == 0 {
            return Err(StepError::Contract(
                "DpoConfig::max_steps must be >= 1".into(),
            ));
        }
        if let Some(every) = self.checkpoint_every {
            if every == 0 {
                return Err(StepError::Contract(
                    "DpoConfig::checkpoint_every must be >= 1".into(),
                ));
            }
            if self.checkpoint_dir.is_none() {
                return Err(StepError::Contract(
                    "DpoConfig::checkpoint_dir must be set when checkpoint_every is Some".into(),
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

/// Logged metrics for one completed DPO optimization step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DpoStepMetrics {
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

/// DPO training objective driving [`StepProvider::accumulate_preference_pair`],
/// [`StepProvider::grad_sq_norm`], and [`StepProvider::adamw_step`].
#[derive(Debug, Clone)]
pub struct DpoObjective {
    config: DpoConfig,
}

impl DpoObjective {
    /// Validate `config` and construct a [`DpoObjective`].
    pub fn new(config: DpoConfig) -> Result<Self, StepError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Borrow the validated [`DpoConfig`].
    pub fn config(&self) -> &DpoConfig {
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
    ) -> Result<DpoStepMetrics, StepError> {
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
        Ok(DpoStepMetrics {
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

/// Run a multi-step DPO training loop over an iterator of [`DpoPairInput`]s,
/// logging [`DpoStepMetrics`] to `on_step` and optionally saving checkpoints
/// via [`StepProvider::save_state_with`].
pub fn train_dpo<P, I, F>(
    provider: &mut P,
    objective: &DpoObjective,
    pairs: I,
    mut on_step: F,
) -> Result<Vec<DpoStepMetrics>, StepError>
where
    P: StepProvider,
    I: IntoIterator<Item = DpoPairInput>,
    F: FnMut(&DpoStepMetrics),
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
mod tests {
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
    fn dpo_config_validates_hyperparameters() {
        assert!(DpoConfig::default().validate().is_ok());
        assert!(DpoConfig {
            beta: 0.0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(DpoConfig {
            sft_weight: -0.1,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(DpoConfig {
            grad_clip_norm: Some(0.0),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(DpoConfig {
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
        let cfg = DpoConfig {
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
