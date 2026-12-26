#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::step::{
    AdamWConfig, BankMode, PackedSequenceJob, RowBatch, RowTargets, SequenceJob, StepError,
    StepProvider, StorageDtype,
};
use ojas_core::{Autocast, AutocastMode, Budget, CeChunk, DType};
use ojas_cpu::CpuBackend;
use ojas_io::{encode_f32_as, write_safetensors, StDtype, TensorOut};
use ojas_nn::{
    ActivationCheckpoint, DenseCausalLm, DenseCausalLmConfig, DenseLmStepProvider, DenseLoraConfig,
    ParamStore, DEFAULT_CE_CHUNK,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "ojas_nn_dense_parity_{label}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn tiny_qwen3_config(num_hidden_layers: usize) -> DenseCausalLmConfig {
    let json = format!(
        r#"{{
  "model_type": "qwen3",
  "vocab_size": 64,
  "hidden_size": 32,
  "intermediate_size": 64,
  "num_hidden_layers": {num_hidden_layers},
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 8,
  "max_position_embeddings": 128,
  "rms_norm_eps": 1e-6,
  "rope_theta": 1000000.0,
  "tie_word_embeddings": false
}}"#
    );
    DenseCausalLmConfig::from_hf_json(&json).unwrap()
}

fn make_provider(
    cfg: &DenseCausalLmConfig,
    budget: Budget,
    activations: ActivationCheckpoint,
    autocast: AutocastMode,
) -> DenseLmStepProvider<CpuBackend> {
    let backend = CpuBackend::with_threads(budget.clone(), 2).unwrap();
    let mut store = ParamStore::new();
    let model = DenseCausalLm::new(cfg.clone(), 0xD3A5_E001, &budget, &mut store).unwrap();
    let mut p = DenseLmStepProvider::new(backend, model, store).unwrap();
    p.set_activations(activations);
    p.set_autocast(autocast);
    p.set_ce_chunk(DEFAULT_CE_CHUNK);
    p
}

fn step_adamw(p: &mut DenseLmStepProvider<CpuBackend>, step: u64, wd: f64) {
    let n_trainable = p.parameters().iter().filter(|s| s.trainable).count();
    let cfg = AdamWConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: wd,
        grad_scale: 1.0,
    };
    let lr_scale = vec![1.0; n_trainable];
    let weight_decay = vec![wd; n_trainable];
    p.adamw_step(&cfg, step, &lr_scale, &weight_decay).unwrap();
}

fn write_tiny_bf16_hf_dir(dir: &Path, cfg: &DenseCausalLmConfig) {
    let config_json = format!(
        r#"{{
  "model_type": "qwen3",
  "vocab_size": {},
  "hidden_size": {},
  "intermediate_size": {},
  "num_hidden_layers": {},
  "num_attention_heads": {},
  "num_key_value_heads": {},
  "head_dim": {},
  "max_position_embeddings": {},
  "rms_norm_eps": 1e-6,
  "rope_theta": 1000000.0,
  "tie_word_embeddings": false
}}"#,
        cfg.vocab_size,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.max_position_embeddings,
    );
    fs::write(dir.join("config.json"), config_json).unwrap();

    let budget = Budget::new(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let _model = DenseCausalLm::new(cfg.clone(), 0x5EED_BF16, &budget, &mut store).unwrap();

    let mut owned_bytes: BTreeMap<String, (Vec<u64>, Vec<u8>)> = BTreeMap::new();
    for param in store.all() {
        let name = param.name();
        let host = param.tensor().to_host(&budget).unwrap();
        let vals = host.f32_slice().unwrap();
        let shape: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
        let bytes = encode_f32_as(StDtype::BF16, vals).unwrap();
        owned_bytes.insert(name, (shape, bytes));
    }

    let tensors: Vec<TensorOut<'_>> = owned_bytes
        .iter()
        .map(|(name, (shape, bytes))| TensorOut {
            name: name.as_str(),
            dtype: StDtype::BF16,
            shape: shape.as_slice(),
            data: bytes.as_slice(),
        })
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &tensors, &[]).unwrap();
}

#[test]
fn bf16_hf_load_preserves_2d_bf16_and_1d_f32_and_runs_bf16_autocast() {
    let tmp = TempDir::new("bf16_hf");
    let cfg = tiny_qwen3_config(2);
    write_tiny_bf16_hf_dir(tmp.path(), &cfg);

    let budget = Budget::new(128 * 1024 * 1024);
    let backend = Autocast::new(CpuBackend::with_threads(budget.clone(), 2).unwrap());
    let (mut model, mut store) =
        DenseCausalLm::from_hf_dir_with_dtype(tmp.path(), &backend, &budget, DType::Bf16).unwrap();

    for param in store.all() {
        let name = param.name();
        let rank = param.tensor().shape().len();
        if rank >= 2 {
            assert_eq!(
                param.dtype(),
                DType::Bf16,
                "expected 2D param {name} to stay BF16"
            );
        } else {
            assert_eq!(
                param.dtype(),
                DType::F32,
                "expected 1D param {name} to stay F32"
            );
        }
    }

    // Attach LoRA so frozen 2D base weights stay BF16 while trainable adapters are F32.
    let lora_cfg = DenseLoraConfig::new(4, 8.0, 0x5678);
    model.attach_lora(&lora_cfg, &budget, &mut store).unwrap();

    let mut provider = DenseLmStepProvider::new(backend, model, store).unwrap();
    provider.set_autocast(AutocastMode::Bf16);
    provider.set_activations(ActivationCheckpoint::Blocks);

    let bf16_frozen = provider
        .parameters()
        .iter()
        .filter(|s| !s.trainable && s.storage == StorageDtype::Bf16)
        .count();
    assert!(
        bf16_frozen > 0,
        "expected frozen 2D base weights to report StorageDtype::Bf16"
    );

    let tokens = [1u32, 5, 12, 3, 9, 2];
    let positions = [0u32, 1, 2, 3, 4];
    let targets = [5u32, 12, 3, 9, 2];
    let job = SequenceJob {
        tokens: &tokens,
        rows: RowTargets {
            positions: &positions,
            targets: &targets,
            scale: 0.2,
        },
        hidden_at: &[],
    };
    let ce = provider
        .accumulate(&job, BankMode::Overwrite, None)
        .unwrap();
    assert!(
        ce.is_finite() && ce > 0.0,
        "expected finite positive CE, got {ce}"
    );

    let gnorm_sq = provider.grad_sq_norm().unwrap();
    assert!(gnorm_sq.is_finite() && gnorm_sq > 0.0);

    let before = provider.read_parameters().unwrap();
    let n_trainable = provider.parameters().iter().filter(|s| s.trainable).count();
    let adamw_cfg = AdamWConfig {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        grad_scale: 1.0,
    };
    provider
        .adamw_step(
            &adamw_cfg,
            1,
            &vec![1.0; n_trainable],
            &vec![0.0; n_trainable],
        )
        .unwrap();
    let after = provider.read_parameters().unwrap();
    assert_ne!(
        before, after,
        "trainable LoRA parameters should update under BF16 autocast"
    );
}

#[test]
fn activation_checkpoint_blocks_matches_off_bit_for_bit_and_reduces_peak() {
    let cfg = tiny_qwen3_config(4);
    let budget_off = Budget::new(256 * 1024 * 1024);
    let budget_blk = Budget::new(256 * 1024 * 1024);

    let mut p_off = make_provider(
        &cfg,
        budget_off.clone(),
        ActivationCheckpoint::Off,
        AutocastMode::Off,
    );
    let mut p_blk = make_provider(
        &cfg,
        budget_blk.clone(),
        ActivationCheckpoint::Blocks,
        AutocastMode::Off,
    );

    let tokens: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 64).collect();
    let positions: Vec<u32> = (0..23).collect();
    let targets: Vec<u32> = tokens[1..].to_vec();
    let job = SequenceJob {
        tokens: &tokens,
        rows: RowTargets {
            positions: &positions,
            targets: &targets,
            scale: 1.0 / 23.0,
        },
        hidden_at: &[],
    };

    budget_off.reset_peak();
    let ce_off = p_off.accumulate(&job, BankMode::Overwrite, None).unwrap();
    let peak_off = budget_off.peak_bytes();

    budget_blk.reset_peak();
    let ce_blk = p_blk.accumulate(&job, BankMode::Overwrite, None).unwrap();
    let peak_blk = budget_blk.peak_bytes();

    assert_eq!(
        ce_off.to_bits(),
        ce_blk.to_bits(),
        "loss must match bit-for-bit between Off and Blocks"
    );

    let g_off = p_off.grad_sq_norm().unwrap();
    let g_blk = p_blk.grad_sq_norm().unwrap();
    assert_eq!(
        g_off.to_bits(),
        g_blk.to_bits(),
        "grad_sq_norm must match bit-for-bit between Off and Blocks"
    );

    step_adamw(&mut p_off, 1, 0.01);
    step_adamw(&mut p_blk, 1, 0.01);
    assert_eq!(
        p_off.read_parameters().unwrap(),
        p_blk.read_parameters().unwrap(),
        "updated parameters must match bit-for-bit between Off and Blocks"
    );

    assert!(
        peak_blk < peak_off,
        "expected Blocks peak ({peak_blk}) < Off peak ({peak_off})"
    );
}

#[test]
fn packed_execution_matches_independent_sequences_off_and_checkpointed() {
    let cfg = tiny_qwen3_config(2);

    let tok_a = [2u32, 9, 14, 7];
    let pos_a = [0u32, 1, 2];
    let tgt_a = [9u32, 14, 7];

    let tok_b = [5u32, 1, 33, 41, 19];
    let pos_b = [1u32, 2, 3];
    let tgt_b = [33u32, 41, 19];

    let tok_c = [60u32, 12, 8];
    let pos_c = [0u32, 1];
    let tgt_c = [12u32, 8];

    let scale = 1.0 / 8.0;

    let job_a = SequenceJob {
        tokens: &tok_a,
        rows: RowTargets {
            positions: &pos_a,
            targets: &tgt_a,
            scale,
        },
        hidden_at: &[],
    };
    let job_b = SequenceJob {
        tokens: &tok_b,
        rows: RowTargets {
            positions: &pos_b,
            targets: &tgt_b,
            scale,
        },
        hidden_at: &[],
    };
    let job_c = SequenceJob {
        tokens: &tok_c,
        rows: RowTargets {
            positions: &pos_c,
            targets: &tgt_c,
            scale,
        },
        hidden_at: &[],
    };

    let mut packed_tokens = Vec::new();
    packed_tokens.extend_from_slice(&tok_a);
    packed_tokens.extend_from_slice(&tok_b);
    packed_tokens.extend_from_slice(&tok_c);

    let mut packed_positions = Vec::new();
    packed_positions.extend_from_slice(&pos_a);
    packed_positions.extend(pos_b.iter().map(|&p| p + 4));
    packed_positions.extend(pos_c.iter().map(|&p| p + 9));

    let mut packed_targets = Vec::new();
    packed_targets.extend_from_slice(&tgt_a);
    packed_targets.extend_from_slice(&tgt_b);
    packed_targets.extend_from_slice(&tgt_c);

    let cu_seqlens = [0u32, 4, 9, 12];
    let packed = PackedSequenceJob {
        tokens: &packed_tokens,
        cu_seqlens: &cu_seqlens,
        rows: RowTargets {
            positions: &packed_positions,
            targets: &packed_targets,
            scale,
        },
        hidden_at: &[],
    };

    for activations in [ActivationCheckpoint::Off, ActivationCheckpoint::Blocks] {
        let mut p_indep = make_provider(
            &cfg,
            Budget::new(128 * 1024 * 1024),
            activations,
            AutocastMode::Off,
        );
        let mut p_packed = make_provider(
            &cfg,
            Budget::new(128 * 1024 * 1024),
            activations,
            AutocastMode::Off,
        );
        assert!(p_packed.supports_packed());

        let ce_a = p_indep
            .accumulate(&job_a, BankMode::Overwrite, None)
            .unwrap();
        let ce_b = p_indep.accumulate(&job_b, BankMode::Add, None).unwrap();
        let ce_c = p_indep.accumulate(&job_c, BankMode::Add, None).unwrap();
        let ce_indep = ce_a + ce_b + ce_c;

        let ce_packed = p_packed
            .accumulate_packed(&packed, BankMode::Overwrite, None)
            .unwrap();

        assert!(
            (ce_indep - ce_packed).abs() <= 1e-5,
            "{activations:?}: packed CE ({ce_packed}) != indep CE ({ce_indep})"
        );

        step_adamw(&mut p_indep, 1, 0.0);
        step_adamw(&mut p_packed, 1, 0.0);

        let params_indep = p_indep.read_parameters().unwrap();
        let params_packed = p_packed.read_parameters().unwrap();
        assert_eq!(params_indep.len(), params_packed.len());
        for (pi, (a, b)) in params_indep.iter().zip(params_packed.iter()).enumerate() {
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-5,
                    "{activations:?}: param {pi}[{i}] diverged: indep={x} packed={y}"
                );
            }
        }
    }
}

#[test]
fn packed_segments_are_isolated_across_cu_seqlens_boundaries() {
    let cfg = tiny_qwen3_config(2);

    // Segment 0 has completely different tokens in job1 vs job2 and no targets.
    // Segment 1 is identical in both jobs and has active targets.
    // If RoPE or causal attention leaked from segment 0 into segment 1, CE or grads would differ.
    let tok1 = [1u32, 2, 3, 4, 10, 20, 30, 40];
    let tok2 = [61u32, 55, 48, 37, 10, 20, 30, 40];
    let cu_seqlens = [0u32, 4, 8];
    let positions = [4u32, 5, 6];
    let targets = [20u32, 30, 40];
    let rows = RowTargets {
        positions: &positions,
        targets: &targets,
        scale: 1.0 / 3.0,
    };
    let job1 = PackedSequenceJob {
        tokens: &tok1,
        cu_seqlens: &cu_seqlens,
        rows,
        hidden_at: &[],
    };
    let job2 = PackedSequenceJob {
        tokens: &tok2,
        cu_seqlens: &cu_seqlens,
        rows,
        hidden_at: &[],
    };

    for activations in [ActivationCheckpoint::Off, ActivationCheckpoint::Blocks] {
        let mut p1 = make_provider(
            &cfg,
            Budget::new(128 * 1024 * 1024),
            activations,
            AutocastMode::Off,
        );
        let mut p2 = make_provider(
            &cfg,
            Budget::new(128 * 1024 * 1024),
            activations,
            AutocastMode::Off,
        );

        let ce1 = p1
            .accumulate_packed(&job1, BankMode::Overwrite, None)
            .unwrap();
        let ce2 = p2
            .accumulate_packed(&job2, BankMode::Overwrite, None)
            .unwrap();
        assert_eq!(
            ce1.to_bits(),
            ce2.to_bits(),
            "{activations:?}: segment 0 leaked into segment 1 CE"
        );

        step_adamw(&mut p1, 1, 0.0);
        step_adamw(&mut p2, 1, 0.0);
        assert_eq!(
            p1.read_parameters().unwrap(),
            p2.read_parameters().unwrap(),
            "{activations:?}: segment 0 leaked into segment 1 gradients"
        );
    }
}

#[test]
fn multi_row_batching_matches_per_row_and_respects_row_batch_policy() {
    let cfg = tiny_qwen3_config(2);
    let mut p_single = make_provider(
        &cfg,
        Budget::new(128 * 1024 * 1024),
        ActivationCheckpoint::Blocks,
        AutocastMode::Off,
    );
    let mut p_batch = make_provider(
        &cfg,
        Budget::new(128 * 1024 * 1024),
        ActivationCheckpoint::Blocks,
        AutocastMode::Off,
    );
    p_batch.set_rebind(Some(Box::new(|_b: &CpuBackend, budget| {
        CpuBackend::with_threads(budget, 2).expect("cpu rebind")
    })));

    assert_eq!(p_batch.batch_rows(8, 4).unwrap(), 1);

    p_batch.set_row_batch(RowBatch::Rows(NonZeroUsize::new(3).unwrap()));
    assert_eq!(p_batch.batch_rows(8, 8).unwrap(), 3);

    p_batch
        .preflight_dry_run(8, 64 * 1024 * 1024, 0)
        .expect("preflight should set pass_cap");
    p_batch.set_row_batch(RowBatch::Auto);
    let fitted = p_batch.batch_rows(8, 4).unwrap();
    assert!(
        fitted >= 2,
        "expected Auto to fit at least 2 rows, got {fitted}"
    );
    assert!(!p_batch.row_fits().is_empty());

    let t0 = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let p0 = [0u32, 1, 2, 3, 4, 5, 6];
    let g0 = [2u32, 3, 4, 5, 6, 7, 8];

    let t1 = [9u32, 10, 11, 12, 13, 14, 15, 16];
    let p1 = [1u32, 2, 3, 4, 5, 6];
    let g1 = [11u32, 12, 13, 14, 15, 16];

    let t2 = [20u32, 21, 22, 23, 24, 25, 26, 27];
    let p2 = [0u32, 1, 2, 4, 5, 6];
    let g2 = [21u32, 22, 23, 25, 26, 27];

    let jobs = [
        SequenceJob {
            tokens: &t0,
            rows: RowTargets {
                positions: &p0,
                targets: &g0,
                scale: 1.0 / 19.0,
            },
            hidden_at: &[],
        },
        SequenceJob {
            tokens: &t1,
            rows: RowTargets {
                positions: &p1,
                targets: &g1,
                scale: 2.0 / 19.0,
            },
            hidden_at: &[],
        },
        SequenceJob {
            tokens: &t2,
            rows: RowTargets {
                positions: &p2,
                targets: &g2,
                scale: 0.5 / 19.0,
            },
            hidden_at: &[],
        },
    ];

    let mut ce_single = Vec::new();
    for (i, job) in jobs.iter().enumerate() {
        let mode = if i == 0 {
            BankMode::Overwrite
        } else {
            BankMode::Add
        };
        ce_single.push(p_single.accumulate(job, mode, None).unwrap());
    }

    let ce_batch = p_batch
        .accumulate_batch(&jobs, BankMode::Overwrite, None)
        .unwrap();
    assert_eq!(p_batch.multi_row_passes(), 1);
    assert_eq!(ce_single.len(), ce_batch.len());
    for (i, (s, b)) in ce_single.iter().zip(ce_batch.iter()).enumerate() {
        assert!(
            (s - b).abs() <= 1e-5,
            "row {i}: batch CE ({b}) != single CE ({s})"
        );
    }

    step_adamw(&mut p_single, 1, 0.0);
    step_adamw(&mut p_batch, 1, 0.0);
    let params_s = p_single.read_parameters().unwrap();
    let params_b = p_batch.read_parameters().unwrap();
    for (pi, (a, b)) in params_s.iter().zip(params_b.iter()).enumerate() {
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= 1e-5,
                "param {pi}[{i}] diverged: single={x} batch={y}"
            );
        }
    }
}

#[test]
fn scale_zero_uses_value_path_without_mutating_grad_bank() {
    let cfg = tiny_qwen3_config(2);
    let mut p = make_provider(
        &cfg,
        Budget::new(128 * 1024 * 1024),
        ActivationCheckpoint::Blocks,
        AutocastMode::Off,
    );
    p.set_ce_chunk(CeChunk { rows: 4, cols: 32 });

    let tokens = [1u32, 4, 7, 11, 15, 22];
    let positions = [0u32, 1, 2, 3, 4];
    let targets = [4u32, 7, 11, 15, 22];
    let job = SequenceJob {
        tokens: &tokens,
        rows: RowTargets {
            positions: &positions,
            targets: &targets,
            scale: 0.0,
        },
        hidden_at: &[],
    };
    let ce = p.accumulate(&job, BankMode::Overwrite, None).unwrap();
    assert!(ce.is_finite() && ce > 0.0);
    assert_eq!(p.grad_sq_norm().unwrap(), 0.0);

    let cu_seqlens = [0u32, 3, 6];
    let p_pos = [0u32, 1, 3, 4];
    let p_tgt = [4u32, 7, 15, 22];
    let packed = PackedSequenceJob {
        tokens: &tokens,
        cu_seqlens: &cu_seqlens,
        rows: RowTargets {
            positions: &p_pos,
            targets: &p_tgt,
            scale: 0.0,
        },
        hidden_at: &[],
    };
    let ce_packed = p
        .accumulate_packed(&packed, BankMode::Overwrite, None)
        .unwrap();
    assert!(ce_packed.is_finite() && ce_packed > 0.0);
    assert_eq!(p.grad_sq_norm().unwrap(), 0.0);
}

#[test]
fn preflight_dry_run_admits_and_refuses_tight_budget() {
    let cfg = tiny_qwen3_config(2);
    let mut p = make_provider(
        &cfg,
        Budget::new(128 * 1024 * 1024),
        ActivationCheckpoint::Off,
        AutocastMode::Off,
    );
    p.set_rebind(Some(Box::new(|_b: &CpuBackend, budget| {
        CpuBackend::with_threads(budget, 2).expect("cpu rebind")
    })));

    let peak = p
        .preflight_dry_run(16, 64 * 1024 * 1024, 0)
        .expect("generous cap should pass preflight");
    assert!(peak > 0);

    let err = p
        .preflight_dry_run(16, 1024, 0)
        .expect_err("1 KiB cap must refuse preflight");
    assert!(
        matches!(err, StepError::Backend(_)),
        "expected Backend capacity error, got {err:?}"
    );
}

#[test]
fn save_state_returning_params_matches_read_parameters_and_roundtrips() {
    let tmp = TempDir::new("save_state");
    let cfg = tiny_qwen3_config(2);
    let mut p = make_provider(
        &cfg,
        Budget::new(128 * 1024 * 1024),
        ActivationCheckpoint::Off,
        AutocastMode::Off,
    );

    let tokens = [2u32, 5, 9, 14, 21];
    let positions = [0u32, 1, 2, 3];
    let targets = [5u32, 9, 14, 21];
    let job = SequenceJob {
        tokens: &tokens,
        rows: RowTargets {
            positions: &positions,
            targets: &targets,
            scale: 0.25,
        },
        hidden_at: &[],
    };
    p.accumulate(&job, BankMode::Overwrite, None).unwrap();
    step_adamw(&mut p, 1, 0.0);

    let expected = p.read_parameters().unwrap();
    let (_files, returned) = p.save_state_returning_params(tmp.path()).unwrap();
    assert_eq!(expected, returned);

    // Mutate weights with another step, then restore from saved state.
    p.accumulate(&job, BankMode::Overwrite, None).unwrap();
    step_adamw(&mut p, 2, 0.0);
    assert_ne!(p.read_parameters().unwrap(), expected);

    p.load_state(tmp.path()).unwrap();
    assert_eq!(p.read_parameters().unwrap(), expected);
}

/// A finite F32 checkpoint value above bf16's largest finite value rounds to
/// inf when the weights are stored as BF16. The loader refuses it as
/// `NonFinite` rather than storing an infinite weight; the same file loads
/// as F32.
#[test]
fn f32_checkpoint_value_that_overflows_bf16_is_refused_not_stored_as_inf() {
    let tmp = TempDir::new("f32_overflow_bf16");
    let cfg = tiny_qwen3_config(1);
    // Reuse the BF16 writer for config.json, then overwrite the weights in F32.
    write_tiny_bf16_hf_dir(tmp.path(), &cfg);

    let budget = Budget::new(64 * 1024 * 1024);
    let mut store = ParamStore::new();
    let _model = DenseCausalLm::new(cfg.clone(), 0x0F32_0F32, &budget, &mut store).unwrap();
    let mut owned: BTreeMap<String, (Vec<u64>, Vec<u8>)> = BTreeMap::new();
    for param in store.all() {
        let name = param.name();
        let host = param.tensor().to_host(&budget).unwrap();
        let mut vals = host.f32_slice().unwrap().to_vec();
        if name == "model.layers.0.mlp.up_proj.weight" {
            vals[3] = f32::MAX;
        }
        let shape: Vec<u64> = host.shape().iter().map(|&d| d as u64).collect();
        owned.insert(name, (shape, encode_f32_as(StDtype::F32, &vals).unwrap()));
    }
    let tensors: Vec<TensorOut<'_>> = owned
        .iter()
        .map(|(name, (shape, bytes))| TensorOut {
            name: name.as_str(),
            dtype: StDtype::F32,
            shape: shape.as_slice(),
            data: bytes.as_slice(),
        })
        .collect();
    write_safetensors(&tmp.path().join("model.safetensors"), &tensors, &[]).unwrap();

    let load_budget = Budget::new(128 * 1024 * 1024);
    let backend = CpuBackend::with_threads(load_budget.clone(), 2).unwrap();
    let Err(err) =
        DenseCausalLm::from_hf_dir_with_dtype(tmp.path(), &backend, &load_budget, DType::Bf16)
    else {
        panic!("an f32 value that rounds to bf16 inf must be refused");
    };
    assert!(
        matches!(err, ojas_core::OjasError::NonFinite { .. }),
        "expected NonFinite, got {err:?}"
    );
    assert_eq!(
        load_budget.live_bytes().unwrap(),
        0,
        "a refused load leaks no bytes"
    );

    DenseCausalLm::from_hf_dir_with_dtype(tmp.path(), &backend, &load_budget, DType::F32)
        .expect("the same file loads as F32");
}

/// A full fine-tune of a BF16 checkpoint cannot step: AdamW updates f32
/// parameters only. The provider refuses at construction instead of reporting
/// f32 storage and failing at the first `adamw_step`, after a whole
/// accumulation window.
#[test]
fn trainable_bf16_parameters_are_refused_at_construction() {
    let tmp = TempDir::new("trainable_bf16");
    let cfg = tiny_qwen3_config(1);
    write_tiny_bf16_hf_dir(tmp.path(), &cfg);
    let budget = Budget::new(64 * 1024 * 1024);
    let backend = CpuBackend::with_threads(budget.clone(), 2).unwrap();
    let (model, store) =
        DenseCausalLm::from_hf_dir_with_dtype(tmp.path(), &backend, &budget, DType::Bf16).unwrap();
    let Err(err) = DenseLmStepProvider::new(backend, model, store) else {
        panic!("trainable BF16 weights must be refused");
    };
    assert!(
        matches!(&err, StepError::Contract(m) if m.contains("model.embed_tokens.weight")),
        "got {err:?}"
    );
}

/// The rows [`StepProvider::batch_rows`] measured under one autocast mode or
/// CE chunk are not the answer for another: changing either measures again.
#[test]
fn changing_autocast_or_ce_chunk_remeasures_row_fits() {
    let cfg = tiny_qwen3_config(1);
    let mut p = make_provider(
        &cfg,
        Budget::new(128 * 1024 * 1024),
        ActivationCheckpoint::Off,
        AutocastMode::Off,
    );
    p.set_rebind(Some(Box::new(|_b: &CpuBackend, budget| {
        CpuBackend::with_threads(budget, 2).expect("cpu rebind")
    })));
    p.preflight_dry_run(8, 64 * 1024 * 1024, 0).unwrap();
    p.set_row_batch(RowBatch::Auto);
    assert_eq!(p.batch_rows(8, 2).unwrap(), 2);
    assert_eq!(p.batch_rows(8, 2).unwrap(), 2);
    assert_eq!(p.row_fits().len(), 1, "an unchanged policy is cached");

    p.set_ce_chunk(CeChunk { rows: 4, cols: 32 });
    assert_eq!(p.batch_rows(8, 2).unwrap(), 2);
    assert_eq!(p.row_fits().len(), 2, "a new CE chunk is measured");

    // `CpuBackend` has no bf16 region, so a fresh measurement refuses where a
    // stale cached limit would answer 2.
    p.set_autocast(AutocastMode::Bf16);
    assert!(
        p.batch_rows(8, 2).is_err(),
        "a new autocast mode is measured"
    );
}

/// The packed RoPE tables are the only bytes built for them, and both are
/// charged: a budget with room for exactly the two outputs is enough, and each
/// segment restarts at position 0.
#[test]
fn packed_rope_tables_charge_only_their_outputs_and_restart_per_segment() {
    let table_budget = Budget::new(1 << 20);
    let rope = ojas_nn::RotaryEmbedding::new(8, 16, 10_000.0, &table_budget).unwrap();
    let budget = Budget::new(2 * 7 * 8 * 4);
    let (cos, sin) = rope.cos_sin_packed(&[0, 3, 7], &budget).unwrap();
    assert_eq!(budget.peak_bytes(), 2 * 7 * 8 * 4);
    let (c, s) = rope.cos_sin_slice(0, 4, &table_budget).unwrap();
    for (packed, table) in [(&cos, &c), (&sin, &s)] {
        let (packed, table) = (packed.f32_slice().unwrap(), table.f32_slice().unwrap());
        assert_eq!(&packed[..24], &table[..24]);
        assert_eq!(&packed[24..], table);
    }
}
