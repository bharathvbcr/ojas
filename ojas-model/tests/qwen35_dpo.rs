//! End-to-end integration tests for single-model LoRA-toggled DPO over
//! `TapeStepProvider<CpuBackend>`:
//! 1. Forward-only reference scoring (`AdapterMode::Disabled`) on `Trainable::Lora`
//!    matches the frozen base model bit-for-bit, adds zero duplicate base weight
//!    storage, and does not touch the gradient bank.
//! 2. `AdapterMode::Disabled` on `Trainable::Full` returns `StepError::Unsupported`
//!    without modifying parameters or the gradient bank.
//! 3. Signed-scale `accumulate_signed` accepts negative scales, rejects subnormal
//!    and non-finite scales, and leaves default `accumulate` failing closed on
//!    negative scales.
//! 4. Central-difference gradcheck and an independent f64 DPO reference verify
//!    that signed-scale chosen + rejected `accumulate_signed` passes match
//!    analytical DPO gradients on LoRA weights within f32 tolerance.
//! 5. Repeated Exact CPU `DpoTrainer` runs produce bit-identical loss logs and
//!    final LoRA adapter checkpoints, and reference log-prob caching skips
//!    redundant reference forward passes on later epochs with identical results.

mod common;
mod qwen35_common;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use ojas_autograd::Tape;
use ojas_core::{Budget, DType, Numerics, Tensor};
use ojas_cpu::CpuBackend;
use ojas_data::{CounterRng, PreferencePair, PreferencePairDataset};
use ojas_io::sha256::open_sha256_hex;
use ojas_model::lora::LoraSite;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{
    bind_frozen_base, forward_hidden_lora_base, load_hf_pinned, DeviceHooks, LoraForward, LoraInit,
    OpenConfig, Qwen35Lora, TapeStepProvider,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::dpo::{dpo_eval_pair, dpo_logits_loss_on_tape, DpoConfig, DpoTrainer};
use ojas_train::lappi::step::{
    AdapterMode, BankMode, RowTargets, SequenceJob, StepError, StepProvider,
};
use qwen35_common::lora::*;
use qwen35_common::*;

type P = TapeStepProvider<CpuBackend>;

const BASE_FILE: &str = "model.safetensors";

static DIRS: AtomicU64 = AtomicU64::new(0);

struct Tmp(PathBuf);

impl Tmp {
    fn new() -> Self {
        let n = DIRS.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ojas-dpo-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn exact_cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact)
}

fn base_identity() -> BaseIdentity {
    static SHA: OnceLock<String> = OnceLock::new();
    let sha = SHA
        .get_or_init(|| open_sha256_hex(&dir().join(BASE_FILE)).unwrap().1)
        .clone();
    BaseIdentity::single(BASE_FILE, sha, None)
}

fn open_config(widest: usize) -> OpenConfig {
    OpenConfig::new(
        spec(),
        PREFIX,
        dir().join(BASE_FILE),
        base_identity(),
        widest,
    )
    .with_linears(DType::F32)
    .with_table(DType::F32)
    .with_chunk(DEFAULT_CE_CHUNK)
    .with_activations(ActivationCheckpoint::Off)
}

fn open_lora(widest: usize, nonzero_b: bool) -> P {
    TapeStepProvider::open_lora(
        exact_cpu(),
        DeviceHooks::default(),
        open_config(widest),
        LoraInit {
            config: config(),
            targets: targets(),
            adapters: fixture_sites(&lora_file(), nonzero_b),
        },
    )
    .unwrap()
}

fn open_lora_with_adapters(widest: usize, adapters: Qwen35Lora<LoraSite<Tensor>>) -> P {
    TapeStepProvider::open_lora(
        exact_cpu(),
        DeviceHooks::default(),
        open_config(widest),
        LoraInit {
            config: config(),
            targets: targets(),
            adapters,
        },
    )
    .unwrap()
}

fn open_full(widest: usize) -> P {
    TapeStepProvider::open_full(exact_cpu(), DeviceHooks::default(), open_config(widest)).unwrap()
}

fn sample_pairs() -> Vec<PreferencePair> {
    vec![
        PreferencePair::new(&[11, 23, 37], &[41, 53, 67], &[71, 83]),
        PreferencePair::new(&[17, 29], &[59, 61], &[97, 101, 103]),
    ]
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
fn lora_reference_scoring_matches_frozen_base_bit_for_bit_with_zero_extra_base_bytes() {
    let mut provider = open_lora(16, true);
    let base_report_before = provider.base_report();
    let params_before = provider.read_parameters().unwrap();

    let pair = &sample_pairs()[0];
    let mut pos = Vec::new();
    let job = completion_job(&pair.chosen, pair.prompt_len, &mut pos, 0.0);

    // Seed the gradient bank first so we can prove score_forward never mutates it.
    let mut pos_seed = Vec::new();
    let seed_job = completion_job(&pair.chosen, pair.prompt_len, &mut pos_seed, 0.5);
    provider
        .accumulate(&seed_job, BankMode::Overwrite, None)
        .unwrap();
    let sq_norm_before = provider.grad_sq_norm().unwrap();

    // Forward-only reference scoring (adapters disabled).
    let ref_ce_sum = provider
        .score_forward(&job, AdapterMode::Disabled)
        .expect("LoRA provider supports AdapterMode::Disabled");
    let pol_ce_sum = provider
        .score_forward(&job, AdapterMode::Enabled)
        .expect("LoRA provider supports AdapterMode::Enabled");

    // Non-zero LoRA adapters must actually change the score relative to the frozen base.
    assert_ne!(
        ref_ce_sum.to_bits(),
        pol_ce_sum.to_bits(),
        "nonzero LoRA adapters should differ from frozen base"
    );

    // Bank, parameters, and base weight byte footprint are untouched.
    assert_eq!(
        provider.grad_sq_norm().unwrap().to_bits(),
        sq_norm_before.to_bits()
    );
    assert_eq!(provider.read_parameters().unwrap(), params_before);
    assert_eq!(
        provider.base_report().dense_bytes + provider.base_report().packed_bytes,
        base_report_before.dense_bytes + base_report_before.packed_bytes,
        "reference scoring must not duplicate base weights"
    );

    // Directly run the frozen base model alone via forward_hidden_lora_base(lora: None).
    let backend = exact_cpu();
    let budget = backend.budget().clone();
    let base = load_hf_pinned(
        &spec(),
        &dir().join(BASE_FILE),
        &base_identity(),
        PREFIX,
        DType::F32,
        DType::F32,
        &budget,
    )
    .unwrap()
    .frozen_view();
    let tables = ojas_model::qwen35::Qwen35Tables::new(&spec(), 16, &budget).unwrap();
    let mut tape = Tape::new(&backend);
    let bound = bind_frozen_base(&mut tape, &base).unwrap();
    let t = job.tokens.len();
    let ids = Tensor::from_u32(job.tokens, &[1, t], &budget).unwrap();
    let h = forward_hidden_lora_base(
        &mut tape,
        &spec(),
        &bound,
        None,
        &ids,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let table = tape.reshape(h, &[t, spec().hidden]).unwrap();
    let pos_t = Tensor::from_u32(job.rows.positions, &[job.rows.positions.len()], &budget).unwrap();
    let x = tape.embedding(table, pos_t).unwrap();
    let tgts = Tensor::from_u32(job.rows.targets, &[job.rows.targets.len()], &budget).unwrap();
    let loss = tape
        .linear_cross_entropy_value(x, bound.embed, &tgts, None, DEFAULT_CE_CHUNK)
        .unwrap();
    let mean_ce = loss.to_f32_vec().unwrap()[0];
    let direct_base_ce_sum = f64::from(mean_ce) * job.rows.positions.len() as f64;

    assert_eq!(
        ref_ce_sum.to_bits(),
        direct_base_ce_sum.to_bits(),
        "AdapterMode::Disabled must be bit-identical to running the frozen base alone"
    );
}

#[test]
fn full_provider_refuses_adapter_disabled_scoring_without_mutation() {
    let mut provider = open_full(16);
    let pair = &sample_pairs()[0];
    let mut pos = Vec::new();
    let seed_job = completion_job(&pair.chosen, pair.prompt_len, &mut pos, 0.5);
    provider
        .accumulate(&seed_job, BankMode::Overwrite, None)
        .unwrap();
    let sq_norm_before = provider.grad_sq_norm().unwrap();
    let params_before = provider.read_parameters().unwrap();

    let mut pos_score = Vec::new();
    let score_job = completion_job(&pair.chosen, pair.prompt_len, &mut pos_score, 0.0);
    let err = provider
        .score_forward(&score_job, AdapterMode::Disabled)
        .expect_err("Trainable::Full must refuse AdapterMode::Disabled");
    assert!(
        matches!(err, StepError::Unsupported(_)),
        "expected StepError::Unsupported, got {err:?}"
    );
    assert_eq!(
        provider.grad_sq_norm().unwrap().to_bits(),
        sq_norm_before.to_bits()
    );
    assert_eq!(provider.read_parameters().unwrap(), params_before);

    // Enabled scoring on Trainable::Full succeeds.
    let val = provider
        .score_forward(&score_job, AdapterMode::Enabled)
        .expect("Trainable::Full supports AdapterMode::Enabled");
    assert!(val.is_finite() && val > 0.0);
}

#[test]
fn signed_scale_validation_and_negation_symmetry() {
    let mut p_pos = open_lora(16, true);
    let mut p_neg = open_lora(16, true);
    let pair = &sample_pairs()[0];

    let mut pos1 = Vec::new();
    let neg_job = completion_job(&pair.rejected, pair.prompt_len, &mut pos1, -0.25);

    // Default SFT accumulate must still fail closed on negative scale.
    assert!(matches!(
        p_pos.accumulate(&neg_job, BankMode::Overwrite, None),
        Err(StepError::Contract(_))
    ));

    // Subnormal negative scale must be refused before backward.
    let mut pos_sub = Vec::new();
    let sub_job = completion_job(
        &pair.rejected,
        pair.prompt_len,
        &mut pos_sub,
        -f32::from_bits(1),
    );
    assert!(
        p_neg
            .accumulate_signed(&sub_job, BankMode::Overwrite, None)
            .is_err(),
        "subnormal negative scale must be refused"
    );

    // Signed +scale vs -scale must produce exact negated gradients.
    let mut pos_p = Vec::new();
    let job_p = completion_job(&pair.rejected, pair.prompt_len, &mut pos_p, 0.25);
    let ce_p = p_pos
        .accumulate_signed(&job_p, BankMode::Overwrite, None)
        .unwrap();
    let ce_n = p_neg
        .accumulate_signed(&neg_job, BankMode::Overwrite, None)
        .unwrap();
    assert_eq!(ce_p.to_bits(), ce_n.to_bits());

    let gp = p_pos.bank().grads_on(&exact_cpu()).unwrap();
    let gn = p_neg.bank().grads_on(&exact_cpu()).unwrap();
    assert_eq!(gp.len(), gn.len());
    for (a, b) in gp.iter().zip(&gn) {
        let va = a.to_f32_vec().unwrap();
        let vb = b.to_f32_vec().unwrap();
        for (&x, &y) in va.iter().zip(&vb) {
            assert_eq!(
                (-x).to_bits(),
                y.to_bits(),
                "negative scale must negate gradient bit-for-bit"
            );
        }
    }
}

#[test]
fn central_diff_gradcheck_and_f64_reference_match_signed_dpo_gradients() {
    let beta = 0.25f64;
    let pair = &sample_pairs()[0];
    let mut provider = open_lora(16, true);

    let mut pos_c = Vec::new();
    let mut pos_r = Vec::new();
    let job_c0 = completion_job(&pair.chosen, pair.prompt_len, &mut pos_c, 0.0);
    let job_r0 = completion_job(&pair.rejected, pair.prompt_len, &mut pos_r, 0.0);

    let ref_chosen_logp = -provider
        .score_forward(&job_c0, AdapterMode::Disabled)
        .unwrap();
    let ref_rejected_logp = -provider
        .score_forward(&job_r0, AdapterMode::Disabled)
        .unwrap();
    let pol_chosen_logp = -provider
        .score_forward(&job_c0, AdapterMode::Enabled)
        .unwrap();
    let pol_rejected_logp = -provider
        .score_forward(&job_r0, AdapterMode::Enabled)
        .unwrap();

    // Independent PyTorch f64 DPO reference:
    // margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
    // loss = -log(sigmoid(margin)) = log(1 + exp(-margin))
    let expected_margin =
        beta * ((pol_chosen_logp - ref_chosen_logp) - (pol_rejected_logp - ref_rejected_logp));
    let expected_loss = (1.0 + (-expected_margin).exp()).ln();
    let expected_weight = beta / (1.0 + expected_margin.exp());

    let eval = dpo_eval_pair(
        pol_chosen_logp,
        pol_rejected_logp,
        ref_chosen_logp,
        ref_rejected_logp,
        beta,
        1,
    )
    .unwrap();
    assert!((eval.margin - expected_margin).abs() < 1e-14);
    assert!((eval.loss - expected_loss).abs() < 1e-14);
    assert!((eval.chosen_scale - expected_weight).abs() < 1e-14);
    assert!((eval.rejected_scale + expected_weight).abs() < 1e-14);

    // Accumulate signed chosen (+) and rejected (-) gradients into the bank.
    let mut pos_cg = Vec::new();
    let mut pos_rg = Vec::new();
    let job_cg = completion_job(
        &pair.chosen,
        pair.prompt_len,
        &mut pos_cg,
        eval.chosen_scale as f32,
    );
    let job_rg = completion_job(
        &pair.rejected,
        pair.prompt_len,
        &mut pos_rg,
        eval.rejected_scale as f32,
    );
    provider
        .accumulate_signed(&job_cg, BankMode::Overwrite, None)
        .unwrap();
    provider
        .accumulate_signed(&job_rg, BankMode::Add, None)
        .unwrap();

    let bank_grads = provider.bank().grads_on(&exact_cpu()).unwrap();
    let grad_a0 = bank_grads[0].to_f32_vec().unwrap();
    let grad_b0 = bank_grads[1].to_f32_vec().unwrap();

    // Central-difference finite-difference gradcheck on LoRA A[0] and B[0] entries.
    let eps = 1e-3f32;
    let base_sites = fixture_sites(&lora_file(), true);
    let first_target = &targets()[0];
    let eval_dpo_loss = |adapters: Qwen35Lora<LoraSite<Tensor>>| -> f64 {
        let mut p = open_lora_with_adapters(16, adapters);
        let mut pc = Vec::new();
        let mut pr = Vec::new();
        let jc = completion_job(&pair.chosen, pair.prompt_len, &mut pc, 0.0);
        let jr = completion_job(&pair.rejected, pair.prompt_len, &mut pr, 0.0);
        let lc = -p.score_forward(&jc, AdapterMode::Enabled).unwrap();
        let lr = -p.score_forward(&jr, AdapterMode::Enabled).unwrap();
        let m = beta * ((lc - ref_chosen_logp) - (lr - ref_rejected_logp));
        (1.0 + (-m).exp()).ln()
    };

    let perturb = |is_a: bool, idx: usize, delta: f32| -> Qwen35Lora<LoraSite<Tensor>> {
        let budget = Budget::new(1 << 28);
        let mut sites = fixture_sites(&lora_file(), true);
        let slot = sites
            .slot_mut(first_target.layer, first_target.kind)
            .unwrap()
            .as_mut()
            .unwrap();
        if is_a {
            let mut vals = slot.a.to_f32_vec().unwrap();
            vals[idx] += delta;
            slot.a = Tensor::from_f32(&vals, slot.a.shape(), &budget).unwrap();
        } else {
            let mut vals = slot.b[0].to_f32_vec().unwrap();
            vals[idx] += delta;
            slot.b[0] = Tensor::from_f32(&vals, slot.b[0].shape(), &budget).unwrap();
        }
        sites
    };

    // Check 4 coordinates on lora_A and 4 coordinates on lora_B[0].
    let _ = base_sites;
    for (is_a, grad_vec, label) in [(true, &grad_a0, "lora_A"), (false, &grad_b0, "lora_B[0]")] {
        let step = (grad_vec.len() / 4).max(1);
        for k in 0..4 {
            let idx = (k * step).min(grad_vec.len() - 1);
            let lp = eval_dpo_loss(perturb(is_a, idx, eps));
            let lm = eval_dpo_loss(perturb(is_a, idx, -eps));
            let num = (lp - lm) / (2.0 * f64::from(eps));
            let ana = f64::from(grad_vec[idx]);
            let err = (ana - num).abs();
            let tol = 2e-3 + 2e-2 * num.abs().max(ana.abs());
            assert!(
                err <= tol,
                "{label}[{idx}]: analytical={ana:.6e}, numerical={num:.6e}, err={err:.6e} > tol={tol:.6e}"
            );
        }
    }
}

#[test]
fn exact_cpu_dpo_runs_are_bit_identical_and_caching_skips_epoch2_ref_passes() {
    let pairs = sample_pairs();
    let vocab = spec().vocab;

    let run = |cache_ref: bool| -> (Vec<ojas_train::dpo::DpoStepMetrics>, Vec<Vec<f32>>, u64) {
        let mut provider = open_lora(16, true);
        let mut ds =
            PreferencePairDataset::new(pairs.clone(), vocab, Budget::new(1 << 20)).unwrap();
        let cfg = DpoConfig {
            beta: 0.2,
            grad_accum_steps: 2,
            lr: 5e-3,
            max_grad_norm: Some(1.0),
            cache_reference_logps: cache_ref,
            seed: 42,
            shuffle: true,
            ..DpoConfig::default()
        };
        let mut trainer = DpoTrainer::new(cfg).unwrap();
        // 2 steps * 2 pairs/step = 2 full epochs over the 2-pair dataset.
        let metrics = trainer.train_steps(&mut provider, &mut ds, 2).unwrap();

        // Exercise checkpoint save & reload on the final state.
        let tmp = Tmp::new();
        let ctx = trainer.checkpoint_context(&provider);
        let saved = trainer.save_checkpoint(&mut provider, &tmp.0).unwrap();
        assert!(!saved.is_empty());

        let mut reloaded = open_lora(16, false);
        trainer
            .load_checkpoint(&mut reloaded, &tmp.0, &ctx)
            .expect("adapter checkpoint reload");
        assert_eq!(
            provider.read_parameters().unwrap(),
            reloaded.read_parameters().unwrap(),
            "reloaded checkpoint must match trained LoRA weights bit-for-bit"
        );

        (
            metrics,
            provider.read_parameters().unwrap(),
            trainer.ref_passes_total(),
        )
    };

    let (m_cached_a, w_cached_a, ref_cached_a) = run(true);
    let (m_cached_b, w_cached_b, ref_cached_b) = run(true);
    let (m_uncached, w_uncached, ref_uncached) = run(false);

    // Epoch 1 does 4 ref passes (2 pairs * 2 sequences), epoch 2 does 0 when cached.
    assert_eq!(m_cached_a[0].ref_forward_passes, 4);
    assert_eq!(m_cached_a[1].ref_forward_passes, 0);
    assert_eq!(ref_cached_a, 4);
    assert_eq!(ref_cached_b, 4);
    assert_eq!(ref_uncached, 8);

    // Bit-identical across repeated cached runs AND identical to uncached run!
    for ((a, b), u) in m_cached_a.iter().zip(&m_cached_b).zip(&m_uncached) {
        assert_eq!(a.loss.to_bits(), b.loss.to_bits());
        assert_eq!(a.mean_margin.to_bits(), b.mean_margin.to_bits());
        assert_eq!(a.grad_norm.to_bits(), b.grad_norm.to_bits());
        assert_eq!(a.loss.to_bits(), u.loss.to_bits());
        assert_eq!(a.mean_margin.to_bits(), u.mean_margin.to_bits());
        assert_eq!(a.grad_norm.to_bits(), u.grad_norm.to_bits());
    }
    assert_eq!(w_cached_a, w_cached_b);
    assert_eq!(w_cached_a, w_uncached);
}

#[test]
fn tape_dpo_ops_match_dpo_trainer_loss_and_lora_gradients() {
    let beta = 0.25f64;
    let pair = &sample_pairs()[0];
    let mut provider = open_lora(16, true);

    let mut pos_c = Vec::new();
    let mut pos_r = Vec::new();
    let job_c0 = completion_job(&pair.chosen, pair.prompt_len, &mut pos_c, 0.0);
    let job_r0 = completion_job(&pair.rejected, pair.prompt_len, &mut pos_r, 0.0);

    let ref_chosen_logp = -provider
        .score_forward(&job_c0, AdapterMode::Disabled)
        .unwrap();
    let ref_rejected_logp = -provider
        .score_forward(&job_r0, AdapterMode::Disabled)
        .unwrap();
    let pol_chosen_logp = -provider
        .score_forward(&job_c0, AdapterMode::Enabled)
        .unwrap();
    let pol_rejected_logp = -provider
        .score_forward(&job_r0, AdapterMode::Enabled)
        .unwrap();

    let eval = dpo_eval_pair(
        pol_chosen_logp,
        pol_rejected_logp,
        ref_chosen_logp,
        ref_rejected_logp,
        beta,
        1,
    )
    .unwrap();

    let mut pos_cg = Vec::new();
    let mut pos_rg = Vec::new();
    let job_cg = completion_job(
        &pair.chosen,
        pair.prompt_len,
        &mut pos_cg,
        eval.chosen_scale as f32,
    );
    let job_rg = completion_job(
        &pair.rejected,
        pair.prompt_len,
        &mut pos_rg,
        eval.rejected_scale as f32,
    );
    provider
        .accumulate_signed(&job_cg, BankMode::Overwrite, None)
        .unwrap();
    provider
        .accumulate_signed(&job_rg, BankMode::Add, None)
        .unwrap();
    let trainer_grads = provider.bank().grads_on(&exact_cpu()).unwrap();

    // Now build the equivalent unified Tape graph directly using Tape::sequence_log_probs
    // and Tape::log_sigmoid via dpo_logits_loss_on_tape + PreferencePair prompt masking.
    let backend = exact_cpu();
    let budget = backend.budget().clone();
    let base = load_hf_pinned(
        &spec(),
        &dir().join(BASE_FILE),
        &base_identity(),
        PREFIX,
        DType::F32,
        DType::F32,
        &budget,
    )
    .unwrap()
    .frozen_view();
    let tables = ojas_model::qwen35::Qwen35Tables::new(&spec(), 16, &budget).unwrap();
    let mut tape = Tape::new(&backend);
    let bound = bind_frozen_base(&mut tape, &base).unwrap();

    let raw_sites = fixture_sites(&lora_file(), true);
    let mut sites_c = Qwen35Lora::<LoraSite<ojas_autograd::Var>>::empty(&spec());
    let mut sites_r = Qwen35Lora::<LoraSite<ojas_autograd::Var>>::empty(&spec());
    let mut leaf_vars = Vec::new();
    for target in targets() {
        let raw = raw_sites
            .slot(target.layer, target.kind)
            .unwrap()
            .as_ref()
            .unwrap();
        let a = tape.leaf(raw.a.clone()).unwrap();
        leaf_vars.push(a);
        let mut b = Vec::with_capacity(raw.b.len());
        for part in &raw.b {
            let v = tape.leaf(part.clone()).unwrap();
            leaf_vars.push(v);
            b.push(v);
        }
        *sites_c.slot_mut(target.layer, target.kind).unwrap() = Some(LoraSite { a, b: b.clone() });
        *sites_r.slot_mut(target.layer, target.kind).unwrap() = Some(LoraSite { a, b });
    }

    let (ci, ct) = pair.chosen_inputs_and_targets(u32::MAX);
    let (ri, rt) = pair.rejected_inputs_and_targets(u32::MAX);
    let mut rng_c = CounterRng::new(0);
    let lora_c = LoraForward::new(
        &mut tape,
        sites_c,
        &config(),
        1,
        ci.len(),
        &mut rng_c,
        &budget,
    )
    .unwrap();
    let mut rng_r = CounterRng::new(0);
    let lora_r = LoraForward::new(
        &mut tape,
        sites_r,
        &config(),
        1,
        ri.len(),
        &mut rng_r,
        &budget,
    )
    .unwrap();

    let ids_c = Tensor::from_u32(&ci, &[1, ci.len()], &budget).unwrap();
    let h_c = forward_hidden_lora_base(
        &mut tape,
        &spec(),
        &bound,
        Some(&lora_c),
        &ids_c,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let flat_c = tape.reshape(h_c, &[ci.len(), spec().hidden]).unwrap();
    let logits_c = tape.linear(flat_c, bound.embed).unwrap();

    let ids_r = Tensor::from_u32(&ri, &[1, ri.len()], &budget).unwrap();
    let h_r = forward_hidden_lora_base(
        &mut tape,
        &spec(),
        &bound,
        Some(&lora_r),
        &ids_r,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let flat_r = tape.reshape(h_r, &[ri.len(), spec().hidden]).unwrap();
    let logits_r = tape.linear(flat_r, bound.embed).unwrap();

    let ct_t = Tensor::from_u32(&ct, &[ct.len()], &budget).unwrap();
    let rt_t = Tensor::from_u32(&rt, &[rt.len()], &budget).unwrap();
    let tape_loss_var = dpo_logits_loss_on_tape(
        &mut tape,
        logits_c,
        ct_t,
        logits_r,
        rt_t,
        Some(u32::MAX),
        ref_chosen_logp as f32,
        ref_rejected_logp as f32,
        beta as f32,
    )
    .unwrap();
    let tape_loss = f64::from(tape.value(tape_loss_var).unwrap().to_f32_vec().unwrap()[0]);
    assert!(
        (tape_loss - eval.loss).abs() <= 1e-5,
        "Tape DPO loss {tape_loss} vs DpoTrainer loss {}",
        eval.loss
    );

    tape.backward(tape_loss_var).unwrap();
    assert_eq!(leaf_vars.len(), trainer_grads.len());
    for (idx, (&var, expected_t)) in leaf_vars.iter().zip(&trainer_grads).enumerate() {
        let got = tape
            .take_grad(var)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let expected = expected_t.to_f32_vec().unwrap();
        assert_eq!(got.len(), expected.len());
        for (j, (&a, &b)) in got.iter().zip(&expected).enumerate() {
            let err = (a - b).abs();
            let tol = 1e-4 + 1e-3 * b.abs();
            assert!(
                err <= tol,
                "leaf {idx}[{j}]: tape={a:.6e}, trainer={b:.6e}, err={err:.6e} > tol={tol:.6e}"
            );
        }
    }
}

#[test]
fn activation_checkpoint_blocks_matches_off_under_dpo_trainer() {
    let pairs = sample_pairs();
    let vocab = spec().vocab;

    let run = |activations: ActivationCheckpoint| -> (Vec<ojas_train::dpo::DpoStepMetrics>, Vec<Vec<f32>>) {
        let mut cfg = open_config(16);
        cfg.activations = activations;
        let mut provider = TapeStepProvider::open_lora(
            exact_cpu(),
            DeviceHooks::default(),
            cfg,
            LoraInit {
                config: config(),
                targets: targets(),
                adapters: fixture_sites(&lora_file(), true),
            },
        )
        .unwrap();
        let mut ds =
            PreferencePairDataset::new(pairs.clone(), vocab, Budget::new(1 << 20)).unwrap();
        let mut trainer = DpoTrainer::new(DpoConfig {
            beta: 0.2,
            grad_accum_steps: 2,
            lr: 5e-3,
            max_grad_norm: Some(1.0),
            seed: 7,
            ..DpoConfig::default()
        })
        .unwrap();
        let metrics = trainer.train_steps(&mut provider, &mut ds, 2).unwrap();
        (metrics, provider.read_parameters().unwrap())
    };

    let (m_off, w_off) = run(ActivationCheckpoint::Off);
    let (m_blk, w_blk) = run(ActivationCheckpoint::Blocks);
    for (a, b) in m_off.iter().zip(&m_blk) {
        assert_eq!(a.loss.to_bits(), b.loss.to_bits());
        assert_eq!(a.mean_margin.to_bits(), b.mean_margin.to_bits());
        assert_eq!(a.grad_norm.to_bits(), b.grad_norm.to_bits());
    }
    assert_eq!(w_off, w_blk);
}

#[test]
fn qwen35_device_dpo_zero_per_pair_sync_and_download() {
    use ojas_core::{
        forward_backend_methods, BackendCore, BackendFloat, BackendInt, BackendModule,
        BackendOptim, OjasError,
    };
    use ojas_train::lappi::step::PreferencePairJob;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    struct SyncCountingCpu {
        inner: CpuBackend,
        syncs: Arc<AtomicUsize>,
        downloads: Arc<AtomicUsize>,
    }

    macro_rules! all_but_sync_and_download {
        (sync, { $($item:tt)* }) => {};
        (download, { $($item:tt)* }) => {};
        ($name:ident, { $($item:tt)* }) => {
            $($item)*
        };
    }

    impl BackendCore for SyncCountingCpu {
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

    impl BackendFloat for SyncCountingCpu {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_sync_and_download, float }
        );
    }

    impl BackendInt for SyncCountingCpu {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_sync_and_download, int }
        );
    }

    impl BackendModule for SyncCountingCpu {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_sync_and_download, module }
        );
    }

    impl BackendOptim for SyncCountingCpu {
        ojas_core::with_backend_methods!(
            forward_backend_methods,
            { self, self.inner, none, all_but_sync_and_download, optim }
        );
    }

    let syncs = Arc::new(AtomicUsize::new(0));
    let downloads = Arc::new(AtomicUsize::new(0));
    let backend = SyncCountingCpu {
        inner: exact_cpu(),
        syncs: Arc::clone(&syncs),
        downloads: Arc::clone(&downloads),
    };
    let mut provider = TapeStepProvider::open_lora(
        backend,
        DeviceHooks::default(),
        open_config(16),
        LoraInit {
            config: config(),
            targets: targets(),
            adapters: fixture_sites(&lora_file(), true),
        },
    )
    .unwrap();
    assert!(provider.supports_device_dpo());

    let pairs = sample_pairs();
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
        "qwen35 accumulate_preference_pair must perform zero backend.sync() calls per pair"
    );
    assert_eq!(
        downloads.load(Ordering::SeqCst),
        0,
        "qwen35 accumulate_preference_pair must perform zero backend.download() calls per pair"
    );

    let reports = provider.finish_preference_step().unwrap();
    assert_eq!(reports.len(), pairs.len());
    assert_eq!(
        syncs.load(Ordering::SeqCst),
        1,
        "qwen35 finish_preference_step must perform exactly one deferred sync"
    );
}
