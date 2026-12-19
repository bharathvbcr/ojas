//! Integration tests for [`DenseLmStepProvider`] (Llama, Qwen2, Mistral) with
//! [`DpoTrainer`]:
//! 1. Multi-step LoRA DPO across Llama, Qwen2, and Mistral architectures
//!    decreases loss, leaves frozen base weights bit-identical, updates LoRA
//!    adapters, and reuses cached `ref_logps` on epoch 2.
//! 2. Full-parameter [`DenseLmStepProvider`] refuses [`AdapterMode::Disabled`]
//!    with [`StepError::Unsupported`] without mutating parameters or gradients.
//! 3. Checkpoint `save_state` / `load_state` produces bit-identical resumed
//!    DPO metrics and trainable parameters.
//! 4. On-device `accumulate_preference_pair` + `finish_preference_step` matches
//!    host `f64` [`dpo_eval_pair`] + `score_forward` + `accumulate_signed`
//!    loss, rewards, margin, and gradients within tight f32 tolerance.
//! 5. On-device preference-pair accumulation executes with **zero** per-pair
//!    `backend.sync()` and `backend.download()` calls during the accumulation
//!    loop, deferring readback to a single `finish_preference_step` sync.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use ojas_core::{
    forward_backend_methods, BackendCore, BackendFloat, BackendInt, BackendModule, BackendOptim,
    Budget, Numerics, OjasError, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_data::{PreferencePair, PreferencePairDataset};
use ojas_nn::{DenseCausalLmConfig, DenseLmStepProvider, DenseLoraConfig, DenseLoraTargets};
use ojas_train::dpo::{dpo_eval_pair, DpoConfig, DpoTrainer};
use ojas_train::lappi::step::{
    AdapterMode, BankMode, PreferencePairJob, RowTargets, SequenceJob, StepError, StepProvider,
};

static DIRS: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = DIRS.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("ojas-dense-dpo-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Transparent [`CpuBackend`] wrapper that counts `sync()` and `download()` calls.
struct SyncCountingBackend {
    inner: CpuBackend,
    syncs: Arc<AtomicUsize>,
    downloads: Arc<AtomicUsize>,
}

impl SyncCountingBackend {
    fn new() -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let syncs = Arc::new(AtomicUsize::new(0));
        let downloads = Arc::new(AtomicUsize::new(0));
        (
            Self {
                inner: CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact),
                syncs: Arc::clone(&syncs),
                downloads: Arc::clone(&downloads),
            },
            syncs,
            downloads,
        )
    }
}

macro_rules! all_but_sync_and_download {
    (sync, { $($item:tt)* }) => {};
    (download, { $($item:tt)* }) => {};
    ($name:ident, { $($item:tt)* }) => {
        $($item)*
    };
}

impl BackendCore for SyncCountingBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_sync_and_download, core }
    );

    fn download(&self, tensor: &Tensor) -> Result<Tensor, OjasError> {
        self.downloads.fetch_add(1, Ordering::SeqCst);
        self.inner.download(tensor)
    }

    fn sync(&self) -> Result<(), OjasError> {
        self.syncs.fetch_add(1, Ordering::SeqCst);
        self.inner.sync()
    }
}

impl BackendFloat for SyncCountingBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_sync_and_download, float }
    );
}

impl BackendInt for SyncCountingBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_sync_and_download, int }
    );
}

impl BackendModule for SyncCountingBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_sync_and_download, module }
    );
}

impl BackendOptim for SyncCountingBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_sync_and_download, optim }
    );
}

fn exact_cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact)
}

fn sample_pairs() -> Vec<PreferencePair> {
    vec![
        PreferencePair::new(&[1, 3, 5], &[7, 9, 11], &[13, 15]),
        PreferencePair::new(&[2, 4], &[8, 10], &[12, 14, 16]),
        PreferencePair::new(&[3, 6, 9], &[10, 12], &[14, 16, 18]),
    ]
}

fn lora_cfg() -> DenseLoraConfig {
    DenseLoraConfig {
        rank: 4,
        alpha: 8.0,
        targets: DenseLoraTargets::all(),
        seed: 1337,
    }
}

fn snapshot_frozen_base<B: ojas_core::Backend>(
    provider: &DenseLmStepProvider<B>,
) -> Vec<(String, Vec<u32>)> {
    provider
        .store()
        .all()
        .iter()
        .filter(|p| !p.requires_grad())
        .map(|p| {
            let bits = p
                .tensor()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            (p.name().to_owned(), bits)
        })
        .collect()
}

fn snapshot_trainable<B: ojas_core::Backend>(
    provider: &DenseLmStepProvider<B>,
) -> Vec<(String, Vec<u32>)> {
    provider
        .store()
        .all()
        .iter()
        .filter(|p| p.requires_grad())
        .map(|p| {
            let bits = p
                .tensor()
                .to_f32_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            (p.name().to_owned(), bits)
        })
        .collect()
}

fn completion_job<'a>(
    seq: &'a [u32],
    prompt_len: usize,
    positions: &'a mut Vec<u32>,
    scale: f32,
) -> SequenceJob<'a> {
    positions.clear();
    for p in (prompt_len - 1)..(seq.len() - 1) {
        positions.push(p as u32);
    }
    SequenceJob {
        tokens: &seq[..seq.len() - 1],
        rows: RowTargets {
            positions: positions.as_slice(),
            targets: &seq[prompt_len..],
            scale,
        },
        hidden_at: &[],
    }
}

#[test]
fn dense_lm_lora_dpo_llama_qwen2_mistral_trains_and_freezes_base() {
    let vocab = 32;
    let configs = [
        (
            "llama",
            DenseCausalLmConfig::llama(vocab, 16, 32, 2, 4, 2, 32, false).unwrap(),
        ),
        (
            "qwen2",
            DenseCausalLmConfig::qwen2(vocab, 16, 32, 2, 4, 2, 32, false).unwrap(),
        ),
        (
            "mistral",
            DenseCausalLmConfig::mistral(vocab, 16, 32, 2, 4, 2, 32, Some(8), false).unwrap(),
        ),
    ];

    for (arch, cfg) in configs {
        let mut provider =
            DenseLmStepProvider::from_config(exact_cpu(), cfg, 42, Some(&lora_cfg())).unwrap();
        let base_before = snapshot_frozen_base(&provider);
        let lora_before = snapshot_trainable(&provider);
        assert!(
            !base_before.is_empty(),
            "{arch}: expected frozen base parameters"
        );
        assert!(
            !lora_before.is_empty(),
            "{arch}: expected trainable LoRA parameters"
        );

        let mut ds =
            PreferencePairDataset::new(sample_pairs(), vocab, Budget::new(1 << 20)).unwrap();
        let mut trainer = DpoTrainer::new(DpoConfig {
            beta: 0.2,
            grad_accum_steps: 3,
            lr: 5e-2,
            max_grad_norm: Some(1.0),
            seed: 7,
            ..DpoConfig::default()
        })
        .unwrap();

        let metrics = trainer.train_steps(&mut provider, &mut ds, 4).unwrap();
        assert_eq!(metrics.len(), 4);
        assert!(
            metrics[3].loss < metrics[0].loss,
            "{arch}: expected DPO loss to decrease (step 0 = {}, step 3 = {})",
            metrics[0].loss,
            metrics[3].loss
        );
        // Step 0 caches ref_logps for all 3 pairs; step 1+ should perform 0 reference passes.
        assert_eq!(
            metrics[0].ref_forward_passes, 6,
            "{arch}: expected 6 ref passes on epoch 1"
        );
        assert_eq!(
            metrics[1].ref_forward_passes, 0,
            "{arch}: expected 0 ref passes on epoch 2"
        );
        assert_eq!(
            metrics[2].ref_forward_passes, 0,
            "{arch}: expected 0 ref passes on epoch 3"
        );

        let base_after = snapshot_frozen_base(&provider);
        let lora_after = snapshot_trainable(&provider);
        assert_eq!(
            base_before, base_after,
            "{arch}: frozen base weights must be bit-identical"
        );
        assert_ne!(lora_before, lora_after, "{arch}: LoRA weights must update");
    }
}

#[test]
fn dense_lm_full_param_refuses_adapter_disabled() {
    let vocab = 32;
    let cfg = DenseCausalLmConfig::llama(vocab, 16, 32, 1, 4, 2, 32, false).unwrap();
    let mut provider = DenseLmStepProvider::from_config(exact_cpu(), cfg, 11, None).unwrap();
    assert!(!provider.supports_device_dpo());

    let pair = &sample_pairs()[0];
    let mut pos = Vec::new();
    let seed_job = completion_job(&pair.chosen, pair.prompt_len, &mut pos, 0.5);
    provider
        .accumulate(&seed_job, BankMode::Overwrite, None)
        .unwrap();
    let sq_norm_before = provider.grad_sq_norm().unwrap();
    let params_before = snapshot_trainable(&provider);

    let mut pos2 = Vec::new();
    let ref_job = completion_job(&pair.chosen, pair.prompt_len, &mut pos2, 0.0);
    let err = provider
        .score_forward(&ref_job, AdapterMode::Disabled)
        .unwrap_err();
    assert!(
        matches!(err, StepError::Unsupported(_)),
        "expected StepError::Unsupported, got {err:?}"
    );

    let mut pos_c = Vec::new();
    let mut pos_r = Vec::new();
    let chosen_job = completion_job(&pair.chosen, pair.prompt_len, &mut pos_c, 0.0);
    let rejected_job = completion_job(&pair.rejected, pair.prompt_len, &mut pos_r, 0.0);
    let pair_job = PreferencePairJob {
        chosen: chosen_job,
        rejected: rejected_job,
        beta: 0.1,
        accum: 1,
        cached_ref_logps: None,
    };
    let pair_err = provider
        .accumulate_preference_pair(&pair_job, BankMode::Add)
        .unwrap_err();
    assert!(
        matches!(pair_err, StepError::Unsupported(_)),
        "expected StepError::Unsupported, got {pair_err:?}"
    );

    assert_eq!(
        provider.grad_sq_norm().unwrap().to_bits(),
        sq_norm_before.to_bits()
    );
    assert_eq!(snapshot_trainable(&provider), params_before);
}

#[test]
fn dense_lm_lora_checkpoint_save_load_exact_resume() {
    let vocab = 32;
    let cfg = DenseCausalLmConfig::qwen2(vocab, 16, 32, 2, 4, 2, 32, false).unwrap();
    let tmp = TmpDir::new("ckpt");

    let dpo_cfg = DpoConfig {
        beta: 0.15,
        grad_accum_steps: 2,
        lr: 2e-2,
        max_grad_norm: Some(1.0),
        seed: 99,
        ..DpoConfig::default()
    };

    // Uninterrupted 4-step run, saving checkpoint after step 2.
    let mut provider_a =
        DenseLmStepProvider::from_config(exact_cpu(), cfg.clone(), 123, Some(&lora_cfg())).unwrap();
    let mut ds_a = PreferencePairDataset::new(sample_pairs(), vocab, Budget::new(1 << 20)).unwrap();
    let mut trainer_a = DpoTrainer::new(dpo_cfg.clone()).unwrap();
    let first_half = trainer_a
        .train_steps(&mut provider_a, &mut ds_a, 2)
        .unwrap();
    provider_a.save_state(&tmp.0).unwrap();
    let second_half_uninterrupted = trainer_a
        .train_steps(&mut provider_a, &mut ds_a, 2)
        .unwrap();
    let final_params_a = snapshot_trainable(&provider_a);

    // Resumed run from checkpoint at step 2: same frozen base (seed 123),
    // different initial LoRA seed (999) to prove `load_state` overwrites both
    // LoRA adapter weights and AdamW moments.
    let mut alt_lora = lora_cfg();
    alt_lora.seed = 999;
    let mut provider_b =
        DenseLmStepProvider::from_config(exact_cpu(), cfg, 123, Some(&alt_lora)).unwrap();
    provider_b.load_state(&tmp.0).unwrap();
    let mut ds_b = PreferencePairDataset::new(sample_pairs(), vocab, Budget::new(1 << 20)).unwrap();
    // Advance dataset & trainer RNG state by 2 steps using the same cached ref logps.
    let mut trainer_b = DpoTrainer::new(dpo_cfg).unwrap();
    // Fast-forward trainer_b + ds_b to match step 2 by running on a scratch provider.
    let mut scratch = DenseLmStepProvider::from_config(
        exact_cpu(),
        DenseCausalLmConfig::qwen2(vocab, 16, 32, 2, 4, 2, 32, false).unwrap(),
        123,
        Some(&lora_cfg()),
    )
    .unwrap();
    let first_half_b = trainer_b.train_steps(&mut scratch, &mut ds_b, 2).unwrap();
    assert_eq!(first_half[0].loss.to_bits(), first_half_b[0].loss.to_bits());
    assert_eq!(first_half[1].loss.to_bits(), first_half_b[1].loss.to_bits());

    let second_half_resumed = trainer_b
        .train_steps(&mut provider_b, &mut ds_b, 2)
        .unwrap();
    let final_params_b = snapshot_trainable(&provider_b);

    for (a, b) in second_half_uninterrupted.iter().zip(&second_half_resumed) {
        assert_eq!(a.loss.to_bits(), b.loss.to_bits());
        assert_eq!(a.mean_margin.to_bits(), b.mean_margin.to_bits());
        assert_eq!(a.grad_norm.to_bits(), b.grad_norm.to_bits());
    }
    assert_eq!(final_params_a, final_params_b);
}

#[test]
fn dense_lm_device_dpo_matches_host_f64_reference_and_fallback() {
    let vocab = 32;
    let cfg = DenseCausalLmConfig::llama(vocab, 16, 32, 2, 4, 2, 32, false).unwrap();

    // Prime LoRA weights with 1 step so B matrices are non-zero (non-trivial policy != ref).
    let mut dev_provider =
        DenseLmStepProvider::from_config(exact_cpu(), cfg.clone(), 77, Some(&lora_cfg())).unwrap();
    let mut host_provider =
        DenseLmStepProvider::from_config(exact_cpu(), cfg, 77, Some(&lora_cfg())).unwrap();
    let mut ds_prime =
        PreferencePairDataset::new(sample_pairs(), vocab, Budget::new(1 << 20)).unwrap();
    let mut trainer_prime = DpoTrainer::new(DpoConfig {
        beta: 0.2,
        grad_accum_steps: 2,
        lr: 5e-2,
        seed: 5,
        ..DpoConfig::default()
    })
    .unwrap();
    trainer_prime
        .train_steps(&mut dev_provider, &mut ds_prime, 1)
        .unwrap();
    let tmp = TmpDir::new("parity");
    dev_provider.save_state(&tmp.0).unwrap();
    host_provider.load_state(&tmp.0).unwrap();

    let pair = &sample_pairs()[0];
    let beta = 0.25_f64;

    // 1. Host f64 reference via score_forward + dpo_eval_pair + accumulate_signed.
    let mut pos_c = Vec::new();
    let mut pos_r = Vec::new();
    let c_score = completion_job(&pair.chosen, pair.prompt_len, &mut pos_c, 0.0);
    let r_score = completion_job(&pair.rejected, pair.prompt_len, &mut pos_r, 0.0);

    let ref_c = -host_provider
        .score_forward(&c_score, AdapterMode::Disabled)
        .unwrap();
    let ref_r = -host_provider
        .score_forward(&r_score, AdapterMode::Disabled)
        .unwrap();
    let pol_c = -host_provider
        .score_forward(&c_score, AdapterMode::Enabled)
        .unwrap();
    let pol_r = -host_provider
        .score_forward(&r_score, AdapterMode::Enabled)
        .unwrap();
    let host_eval = dpo_eval_pair(pol_c, pol_r, ref_c, ref_r, beta, 1).unwrap();

    let chosen_scale = host_eval.chosen_scale as f32;
    let rejected_scale = host_eval.rejected_scale as f32;
    let c_grad = completion_job(&pair.chosen, pair.prompt_len, &mut pos_c, chosen_scale);
    let r_grad = completion_job(&pair.rejected, pair.prompt_len, &mut pos_r, rejected_scale);
    host_provider
        .accumulate_signed(&c_grad, BankMode::Overwrite, None)
        .unwrap();
    host_provider
        .accumulate_signed(&r_grad, BankMode::Add, None)
        .unwrap();
    let host_sq_norm = host_provider.grad_sq_norm().unwrap();

    // 2. On-device accumulate_preference_pair + finish_preference_step.
    let c_dev = completion_job(&pair.chosen, pair.prompt_len, &mut pos_c, 0.0);
    let r_dev = completion_job(&pair.rejected, pair.prompt_len, &mut pos_r, 0.0);
    let pair_job = PreferencePairJob {
        chosen: c_dev,
        rejected: r_dev,
        beta,
        accum: 1,
        cached_ref_logps: None,
    };
    dev_provider
        .accumulate_preference_pair(&pair_job, BankMode::Overwrite)
        .unwrap();
    let reports = dev_provider.finish_preference_step().unwrap();
    assert_eq!(reports.len(), 1);
    let r = &reports[0];
    let dev_sq_norm = dev_provider.grad_sq_norm().unwrap();

    assert!(
        (r.loss - host_eval.loss).abs() < 1e-5,
        "loss mismatch: dev={}, host={}",
        r.loss,
        host_eval.loss
    );
    assert!(
        (r.margin - host_eval.margin).abs() < 1e-5,
        "margin mismatch: dev={}, host={}",
        r.margin,
        host_eval.margin
    );
    assert!(
        (r.reward_chosen - host_eval.reward_chosen).abs() < 1e-5,
        "reward_chosen mismatch: dev={}, host={}",
        r.reward_chosen,
        host_eval.reward_chosen
    );
    assert!(
        (r.reward_rejected - host_eval.reward_rejected).abs() < 1e-5,
        "reward_rejected mismatch: dev={}, host={}",
        r.reward_rejected,
        host_eval.reward_rejected
    );
    let norm_err = (dev_sq_norm - host_sq_norm).abs();
    let norm_tol = 1e-4 + 1e-4 * host_sq_norm.abs();
    assert!(
        norm_err <= norm_tol,
        "grad_sq_norm mismatch: dev={dev_sq_norm}, host={host_sq_norm}"
    );
}

#[test]
fn dense_lm_device_dpo_zero_per_pair_sync_and_download() {
    let vocab = 32;
    let cfg = DenseCausalLmConfig::llama(vocab, 16, 32, 1, 4, 2, 32, false).unwrap();
    let (backend, syncs, downloads) = SyncCountingBackend::new();
    let mut provider =
        DenseLmStepProvider::from_config(backend, cfg, 7, Some(&lora_cfg())).unwrap();
    assert!(provider.supports_device_dpo());

    let pairs = sample_pairs();

    // Reset counters before the 3-pair accumulation loop.
    syncs.store(0, Ordering::SeqCst);
    downloads.store(0, Ordering::SeqCst);

    for (idx, pair) in pairs.iter().enumerate() {
        let mut pos_c = Vec::new();
        let mut pos_r = Vec::new();
        let job = PreferencePairJob {
            chosen: completion_job(&pair.chosen, pair.prompt_len, &mut pos_c, 0.0),
            rejected: completion_job(&pair.rejected, pair.prompt_len, &mut pos_r, 0.0),
            beta: 0.1,
            accum: pairs.len(),
            cached_ref_logps: None,
        };
        let mode = if idx == 0 {
            BankMode::Overwrite
        } else {
            BankMode::Add
        };
        provider.accumulate_preference_pair(&job, mode).unwrap();
    }

    assert_eq!(
        syncs.load(Ordering::SeqCst),
        0,
        "accumulate_preference_pair must perform zero backend.sync() calls per pair"
    );
    assert_eq!(
        downloads.load(Ordering::SeqCst),
        0,
        "accumulate_preference_pair must perform zero backend.download() calls per pair"
    );

    let reports = provider.finish_preference_step().unwrap();
    assert_eq!(reports.len(), pairs.len());
    assert_eq!(
        syncs.load(Ordering::SeqCst),
        1,
        "finish_preference_step must perform exactly one deferred sync"
    );

    // Also verify DpoTrainer::step sync count is O(1) independent of grad_accum_steps.
    let run_step_syncs = |grad_accum_steps: usize| -> usize {
        let cfg = DenseCausalLmConfig::llama(vocab, 16, 32, 1, 4, 2, 32, false).unwrap();
        let (backend, syncs, _) = SyncCountingBackend::new();
        let mut provider =
            DenseLmStepProvider::from_config(backend, cfg, 7, Some(&lora_cfg())).unwrap();
        let mut ds =
            PreferencePairDataset::new(sample_pairs(), vocab, Budget::new(1 << 20)).unwrap();
        let mut trainer = DpoTrainer::new(DpoConfig {
            beta: 0.1,
            grad_accum_steps,
            lr: 1e-2,
            max_grad_norm: Some(1.0),
            seed: 3,
            ..DpoConfig::default()
        })
        .unwrap();
        syncs.store(0, Ordering::SeqCst);
        trainer.step(&mut provider, &mut ds).unwrap();
        syncs.load(Ordering::SeqCst)
    };

    let syncs_1 = run_step_syncs(1);
    let syncs_3 = run_step_syncs(3);
    assert_eq!(
        syncs_1, syncs_3,
        "DpoTrainer::step sync count must be independent of grad_accum_steps (1 -> {syncs_1}, 3 -> {syncs_3})"
    );
}
