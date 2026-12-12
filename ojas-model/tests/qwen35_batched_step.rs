//! Parity and refusal tests for `TapeStepProvider::accumulate_batch` on `CpuBackend`.

mod common;
mod qwen35_common;

use std::sync::OnceLock;

use ojas_core::{Budget, DType};
use ojas_cpu::CpuBackend;
use ojas_io::sha256::open_sha256_hex;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{DeviceHooks, LoraInit, OpenConfig, TapeStepProvider};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::step::{
    BankMode, RowBatch, RowTargets, SequenceJob, StepError, StepProvider,
};
use qwen35_common::lora::*;
use qwen35_common::*;

type P = TapeStepProvider<CpuBackend>;

const BASE_FILE: &str = "model.safetensors";

fn base_identity() -> BaseIdentity {
    static SHA: OnceLock<String> = OnceLock::new();
    let sha = SHA
        .get_or_init(|| open_sha256_hex(&dir().join(BASE_FILE)).unwrap().1)
        .clone();
    BaseIdentity {
        file_name: BASE_FILE.to_string(),
        sha256: sha,
        quantizer: None,
        shards: Vec::new(),
    }
}

fn open(widest: usize, nonzero_b: bool) -> P {
    let cfg = OpenConfig {
        spec: spec(),
        prefix: PREFIX.to_string(),
        base_path: dir().join(BASE_FILE),
        base_file: None,
        base_id: base_identity(),
        linears: DType::F32,
        table: DType::F32,
        widest,
        chunk: DEFAULT_CE_CHUNK,
        activations: ActivationCheckpoint::Off,
    };
    let lora = LoraInit {
        config: config(),
        targets: targets(),
        adapters: fixture_sites(&lora_file(), nonzero_b),
    };
    let mut provider = TapeStepProvider::open_lora(
        CpuBackend::new(Budget::new(u64::MAX)),
        DeviceHooks::default(),
        cfg,
        lora,
    )
    .unwrap();
    provider.set_row_batch(RowBatch::Auto);
    provider
}

fn make_tokens(seed: u32, len: usize, vocab: usize) -> Vec<u32> {
    let s = spec();
    let mut out = Vec::with_capacity(len);
    let mut x = seed.wrapping_add(1);
    while out.len() < len {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        let id = (x as usize % vocab) as u32;
        if !s.reserved_token_ids.contains(&id) {
            out.push(id);
        }
    }
    out
}

#[test]
fn accumulate_batch_b1_is_bit_identical_to_accumulate() {
    let vocab = spec().vocab;
    let seq_len = 8;
    let toks = make_tokens(10, seq_len, vocab);
    let tgts = make_tokens(20, seq_len, vocab);
    let pos: Vec<u32> = (0..seq_len as u32).collect();
    let job = SequenceJob {
        tokens: &toks,
        rows: RowTargets {
            positions: &pos,
            targets: &tgts,
            scale: 1.0 / seq_len as f32,
        },
        hidden_at: &[],
    };

    let mut p_seq = open(seq_len, true);
    let loss_seq = p_seq.accumulate(&job, BankMode::Overwrite, None).unwrap();
    let grads_seq = p_seq.read_gradients().unwrap();

    let mut p_bat = open(seq_len, true);
    let losses_bat = p_bat
        .accumulate_batch(&[job], BankMode::Overwrite, None)
        .unwrap();
    assert_eq!(losses_bat.len(), 1);
    let loss_bat = losses_bat[0];
    let grads_bat = p_bat.read_gradients().unwrap();

    assert_eq!(loss_seq.to_bits(), loss_bat.to_bits());
    assert_eq!(grads_seq.len(), grads_bat.len());
    for (i, (a, b)) in grads_seq.iter().zip(&grads_bat).enumerate() {
        let ab: Vec<u32> = a.iter().map(|x| x.to_bits()).collect();
        let bb: Vec<u32> = b.iter().map(|x| x.to_bits()).collect();
        assert_eq!(ab, bb, "B=1 gradient entry {i} differed");
    }
}

#[test]
fn accumulate_batch_b2_and_b4_match_sequential_accumulate() {
    let vocab = spec().vocab;
    let seq_len = 8;
    let pos: Vec<u32> = (0..seq_len as u32).collect();

    for batch_size in [2usize, 4usize] {
        let scale = 1.0 / (batch_size * seq_len) as f32;
        let tokens: Vec<Vec<u32>> = (0..batch_size)
            .map(|b| make_tokens(100 + b as u32 * 17, seq_len, vocab))
            .collect();
        let targets: Vec<Vec<u32>> = (0..batch_size)
            .map(|b| make_tokens(200 + b as u32 * 31, seq_len, vocab))
            .collect();
        let jobs: Vec<SequenceJob<'_>> = (0..batch_size)
            .map(|b| SequenceJob {
                tokens: &tokens[b],
                rows: RowTargets {
                    positions: &pos,
                    targets: &targets[b],
                    scale,
                },
                hidden_at: &[],
            })
            .collect();

        let mut p_seq = open(seq_len, true);
        let mut loss_seq = 0.0f64;
        for (i, job) in jobs.iter().enumerate() {
            let mode = if i == 0 {
                BankMode::Overwrite
            } else {
                BankMode::Add
            };
            loss_seq += p_seq.accumulate(job, mode, None).unwrap();
        }
        let grads_seq = p_seq.read_gradients().unwrap();

        let mut p_bat = open(seq_len, true);
        let losses_bat = p_bat
            .accumulate_batch(&jobs, BankMode::Overwrite, None)
            .unwrap();
        assert_eq!(losses_bat.len(), batch_size);
        let loss_bat: f64 = losses_bat.iter().sum();
        let grads_bat = p_bat.read_gradients().unwrap();

        let loss_diff = (loss_seq - loss_bat).abs();
        assert!(
            loss_diff <= 1e-4 * loss_seq.abs().max(1.0),
            "B={batch_size} loss mismatch: seq={loss_seq}, bat={loss_bat}, diff={loss_diff}"
        );
        assert_eq!(grads_seq.len(), grads_bat.len());
        for (entry_idx, (gs, gb)) in grads_seq.iter().zip(&grads_bat).enumerate() {
            assert_eq!(gs.len(), gb.len());
            for (k, (&a, &b)) in gs.iter().zip(gb).enumerate() {
                let diff = (a - b).abs();
                let tol = 1e-4 * a.abs().max(b.abs()).max(1.0);
                assert!(
                    diff <= tol,
                    "B={batch_size} entry {entry_idx}[{k}] grad mismatch: seq={a}, bat={b}, diff={diff}"
                );
            }
        }
    }
}

#[test]
fn accumulate_batch_refuses_invalid_batches() {
    let vocab = spec().vocab;
    let t4 = make_tokens(1, 4, vocab);
    let y4 = make_tokens(2, 4, vocab);
    let t6 = make_tokens(3, 6, vocab);
    let y6 = make_tokens(4, 6, vocab);
    let pos4 = [0u32, 1, 2, 3];
    let pos6 = [0u32, 1, 2, 3, 4, 5];

    let mut p = open(8, true);

    // Empty slice refused.
    assert!(matches!(
        p.accumulate_batch(&[], BankMode::Overwrite, None),
        Err(StepError::Contract(_))
    ));

    // Heterogeneous lengths refused.
    let j1 = SequenceJob {
        tokens: &t4,
        rows: RowTargets {
            positions: &pos4,
            targets: &y4,
            scale: 0.25,
        },
        hidden_at: &[],
    };
    let j2 = SequenceJob {
        tokens: &t6,
        rows: RowTargets {
            positions: &pos6,
            targets: &y6,
            scale: 0.25,
        },
        hidden_at: &[],
    };
    assert!(matches!(
        p.accumulate_batch(&[j1, j2], BankMode::Overwrite, None),
        Err(StepError::Contract(_))
    ));

    // Non-empty hidden_at without external callback is refused.
    let j_hidden = SequenceJob {
        tokens: &t4,
        rows: RowTargets {
            positions: &pos4,
            targets: &y4,
            scale: 0.25,
        },
        hidden_at: &[0],
    };
    assert!(matches!(
        p.accumulate_batch(&[j_hidden], BankMode::Overwrite, None),
        Err(StepError::Contract(_))
    ));
}
