use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};

use ojas_data::TokenBin;
use ojas_train::lm::{
    NextToken, PackedNextToken, PackedWindowBatch, WindowBatch, PACKED_IGNORE_TARGET,
};
use ojas_train::recipe::OptimizerRecipe;
use ojas_train::run_control::{Clock, ConsumedPrefix, WallClockCap};
use ojas_train::schedule::LrSchedule;
use ojas_train::step::{
    AdamWConfig, BankMode, HiddenGrad, PackedSequenceJob, ParamSpec, SequenceJob, StepError,
    StepProvider,
};
use ojas_train::trainer::{
    CheckpointPolicy, Hooks, NonFinitePolicy, Objective, ResumeState, TrainConfig, TrainError,
    Trainer,
};

struct FixedClock;
impl Clock for FixedClock {
    fn now_s(&self) -> f64 {
        0.0
    }
}

struct CountingProvider {
    packed_supported: bool,
    step: u64,
    weight: f32,
    grad: f32,
    packed_calls: usize,
    seq_calls: usize,
}

impl CountingProvider {
    fn new(packed_supported: bool) -> Self {
        Self {
            packed_supported,
            step: 0,
            weight: 1.0,
            grad: 0.0,
            packed_calls: 0,
            seq_calls: 0,
        }
    }
}

impl StepProvider for CountingProvider {
    fn describe(&self) -> String {
        "counting-mock".to_string()
    }

    fn parameters(&self) -> &[ParamSpec] {
        static SPECS: std::sync::OnceLock<Vec<ParamSpec>> = std::sync::OnceLock::new();
        SPECS.get_or_init(|| vec![ParamSpec::new("w", &[1])])
    }

    fn hidden_size(&self) -> usize {
        4
    }

    fn vocab_size(&self) -> usize {
        16
    }

    fn step_count(&self) -> u64 {
        self.step
    }

    fn supports_lr_scale(&self) -> bool {
        true
    }

    fn supports_packed(&self) -> bool {
        self.packed_supported
    }

    fn accumulate(
        &mut self,
        job: &SequenceJob<'_>,
        mode: BankMode,
        _ext_grad: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        self.seq_calls += 1;
        let loss_sum: f64 = job
            .rows
            .targets
            .iter()
            .map(|&t| f64::from(t % 7 + 1) * f64::from(self.weight))
            .sum();
        let g = (loss_sum as f32) * job.rows.scale;
        match mode {
            BankMode::Overwrite => self.grad = g,
            BankMode::Add => self.grad += g,
        }
        Ok(loss_sum)
    }

    fn accumulate_packed(
        &mut self,
        job: &PackedSequenceJob<'_>,
        mode: BankMode,
        _ext_grad: Option<&mut HiddenGrad<'_>>,
    ) -> Result<f64, StepError> {
        self.packed_calls += 1;
        let loss_sum: f64 = job
            .rows
            .targets
            .iter()
            .map(|&t| f64::from(t % 7 + 1) * f64::from(self.weight))
            .sum();
        let g = (loss_sum as f32) * job.rows.scale;
        match mode {
            BankMode::Overwrite => self.grad = g,
            BankMode::Add => self.grad += g,
        }
        Ok(loss_sum)
    }

    fn grad_sq_norm(&mut self) -> Result<f64, StepError> {
        Ok(f64::from(self.grad) * f64::from(self.grad))
    }

    fn adamw_step(
        &mut self,
        hyper: &AdamWConfig,
        step: u64,
        _lr_scale: &[f64],
        _weight_decay: &[f64],
    ) -> Result<(), StepError> {
        self.weight -= (hyper.lr * hyper.grad_scale * f64::from(self.grad)) as f32;
        self.step = step;
        Ok(())
    }

    fn read_parameters(&mut self) -> Result<Vec<Vec<f32>>, StepError> {
        Ok(vec![vec![self.weight]])
    }

    fn save_state(&mut self, dir: &Path) -> Result<Vec<PathBuf>, StepError> {
        let p = dir.join("state.bin");
        let mut bytes = Vec::with_capacity(12);
        bytes.extend_from_slice(&self.step.to_le_bytes());
        bytes.extend_from_slice(&self.weight.to_le_bytes());
        fs::write(&p, bytes).map_err(|e| StepError::Backend(e.to_string()))?;
        Ok(vec![p])
    }

    fn load_state(&mut self, dir: &Path) -> Result<(), StepError> {
        let bytes =
            fs::read(dir.join("state.bin")).map_err(|e| StepError::Backend(e.to_string()))?;
        self.step = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        self.weight = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
        Ok(())
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ojas-train-packed-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_packed_batches(count: u64) -> Vec<PackedWindowBatch> {
    (0..count)
        .map(|i| PackedWindowBatch {
            index: i,
            tokens: vec![1 + i as u32, 2, 3, 4, 5, 6],
            targets: vec![2, 3, 4, 5, 6, 7 + i as u32],
            cu_seqlens: vec![0, 2, 6],
        })
        .collect()
}

fn make_cfg(total_steps: u64, ckpt_dir: Option<PathBuf>) -> TrainConfig {
    let recipe = OptimizerRecipe {
        lr: 1e-2,
        matrix_lr: None,
        beta2: 0.999,
        lower_layers: None,
    };
    TrainConfig {
        schedule: LrSchedule::new(1e-2, total_steps, 1, 1e-4).unwrap(),
        cap: WallClockCap::new(60.0).unwrap(),
        grad_accum: 1,
        optimizer: recipe,
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 123,
        checkpoint: ckpt_dir.map(|dir| CheckpointPolicy { dir, every: 2 }),
        eta: None,
        on_nonfinite: NonFinitePolicy::Abort,
        tokenizer_hash: [0u8; 32],
        git_sha: [0u8; 20],
    }
}

#[test]
fn window_batch_zero_alloc_fold_matches_legacy_fold() {
    use ojas_train::trainer::ConsumedBatch;
    let b = WindowBatch {
        index: 7,
        tokens: (0..200).collect(),
        targets: (1..201).collect(),
    };
    let mut p_new = ConsumedPrefix::new();
    b.fold_into(&mut p_new).unwrap();

    let mut p_old = ConsumedPrefix::new();
    let tok_bytes: Vec<u8> = b.tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
    let tgt_bytes: Vec<u8> = b.targets.iter().flat_map(|x| x.to_le_bytes()).collect();
    p_old.fold(&[&b.index.to_be_bytes(), &tok_bytes, &tgt_bytes]);

    assert_eq!(p_new.hexdigest(), p_old.hexdigest());
    assert_eq!(p_new.n_folded(), p_old.n_folded());
}

#[test]
fn packed_dispatch_uses_single_call_and_falls_back_when_unsupported() {
    let batches = make_packed_batches(3);
    let cfg = make_cfg(3, None);

    let mut packed_prov = CountingProvider::new(true);
    let mut packed_obj = PackedNextToken::new(1).unwrap();
    let r_packed = Trainer::new(&mut packed_prov, cfg.clone())
        .train(
            &mut packed_obj,
            batches.clone().into_iter().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap();
    assert_eq!(packed_prov.packed_calls, 3);
    assert_eq!(packed_prov.seq_calls, 0);

    let mut seq_prov = CountingProvider::new(false);
    let mut seq_obj = PackedNextToken::new(1).unwrap();
    let r_seq = Trainer::new(&mut seq_prov, cfg)
        .train(
            &mut seq_obj,
            batches.into_iter().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap();
    assert_eq!(seq_prov.packed_calls, 0);
    assert_eq!(seq_prov.seq_calls, 6); // 3 batches * 2 segments

    assert_eq!(r_packed.consumed_digest, r_seq.consumed_digest);
    assert_eq!(r_packed.loss_log, r_seq.loss_log);
}

#[test]
fn o1_checkpoint_resume_skips_prefix_scan_and_matches_uninterrupted_run() {
    let dir = temp_dir("o1-resume");
    let batches = make_packed_batches(5);
    let shard = TokenBin::from_u32(vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let shard_digest = shard.validate_and_sha256(16).unwrap();

    // Full uninterrupted 5-step run
    let cfg_full = make_cfg(5, None);
    let mut prov_full = CountingProvider::new(true);
    let mut obj_full = PackedNextToken::from_token_bin(1, &shard, 16).unwrap();
    assert_eq!(obj_full.shard_digest(), Some(shard_digest.as_str()));
    let full = Trainer::new(&mut prov_full, cfg_full.clone())
        .train(
            &mut obj_full,
            batches.clone().into_iter().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap();

    // Part 1: train first 2 batches and save checkpoint at step 2
    let ckpt_dir = dir.join("ckpts");
    let cfg_part1 = make_cfg(5, Some(ckpt_dir.clone()));
    let mut prov_p1 = CountingProvider::new(true);
    let mut obj_p1 = PackedNextToken::from_token_bin(1, &shard, 16).unwrap();
    let p1 = Trainer::new(&mut prov_p1, cfg_part1)
        .train(
            &mut obj_p1,
            batches[..2].iter().cloned().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap();
    let ckpt_path = p1.final_checkpoint.unwrap();

    // Part 2: resume with an iterator starting DIRECTLY at index 2 (O(1), never yields 0 or 1!)
    let resume = ResumeState::read(&ckpt_path).unwrap();
    assert_eq!(resume.next_index, 2);
    assert_eq!(resume.shard_digest.as_deref(), Some(shard_digest.as_str()));

    let mut prov_p2 = CountingProvider::new(true);
    let mut obj_p2 = PackedNextToken::from_token_bin(1, &shard, 16).unwrap();
    let p2 = Trainer::new(&mut prov_p2, cfg_full.clone())
        .train(
            &mut obj_p2,
            batches[2..].iter().cloned().map(Ok),
            &FixedClock,
            Some(resume.clone()),
            &mut Hooks::default(),
        )
        .unwrap();

    assert_eq!(p2.consumed_digest, full.consumed_digest);
    assert_eq!(p2.consumed_n, full.consumed_n);
    assert_eq!(p2.loss_log, full.loss_log);
    assert_eq!(p2.steps, full.steps);

    // Resuming with a modified/swapped token shard must be refused before the first step.
    let swapped_shard = TokenBin::from_u32(vec![1, 2, 3, 4, 5, 6, 7, 9]);
    let mut prov_swap = CountingProvider::new(true);
    let mut obj_swap = PackedNextToken::from_token_bin(1, &swapped_shard, 16).unwrap();
    let swap_err = Trainer::new(&mut prov_swap, cfg_full.clone())
        .train(
            &mut obj_swap,
            batches[2..].iter().cloned().map(Ok),
            &FixedClock,
            Some(resume),
            &mut Hooks::default(),
        )
        .unwrap_err();
    assert!(matches!(swap_err, TrainError::Refused(_)));
    assert!(
        swap_err.to_string().contains("shard_digest"),
        "expected shard_digest mismatch error, got: {swap_err}"
    );
    assert_eq!(prov_swap.step, 0);
    assert_eq!(prov_swap.packed_calls, 0);
    assert_eq!(prov_swap.weight, 1.0);

    // Tampering with consumed_digest must be refused on resume
    let json_path = ckpt_path.join("trainer.json");
    let text = fs::read_to_string(&json_path).unwrap();
    let key = "\"consumed_digest\":\"";
    let pos = text.find(key).unwrap() + key.len();
    let mut bytes = text.into_bytes();
    bytes[pos] = if bytes[pos] == b'0' { b'1' } else { b'0' };
    fs::write(&json_path, bytes).unwrap();
    let tampered = ResumeState::read(&ckpt_path).unwrap();
    let mut prov_bad = CountingProvider::new(true);
    let mut obj_bad = PackedNextToken::from_token_bin(1, &shard, 16).unwrap();
    assert!(matches!(
        Trainer::new(&mut prov_bad, cfg_full).train(
            &mut obj_bad,
            batches[2..].iter().cloned().map(Ok),
            &FixedClock,
            Some(tampered),
            &mut Hooks::default(),
        ),
        Err(TrainError::Refused(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn packed_next_token_masks_eos_targets_scales_by_supervised_and_refuses_all_masked() {
    use ojas_train::trainer::Objective;

    // 6 total positions across 2 segments: [0..3] and [3..6], with EOS at positions 2 and 5.
    let masked_batch = PackedWindowBatch {
        index: 0,
        tokens: vec![1, 2, 0, 3, 4, 0],
        targets: vec![2, 0, PACKED_IGNORE_TARGET, 4, 0, PACKED_IGNORE_TARGET],
        cu_seqlens: vec![0, 3, 6],
    };

    // 1. Packed plan filters positions/targets and scales by 4 supervised tokens (not 6).
    let mut obj_packed = PackedNextToken::new(2).unwrap();
    let plan_packed = obj_packed.plan_packed(&masked_batch).unwrap().unwrap();
    assert_eq!(plan_packed.positions.as_deref(), Some(&[0u32, 1, 3, 4][..]));
    assert_eq!(plan_packed.targets.as_ref(), &[2u32, 0, 4, 0]);
    assert_eq!(plan_packed.row_scale, 1.0 / (4.0 * 2.0));
    assert_eq!(plan_packed.counts.supervised_tokens, 4);
    assert_eq!(plan_packed.counts.total_positions, 6);
    assert_eq!(obj_packed.close(&[12.0]).unwrap().total, 3.0);

    // 2. Fallback plan filters per-segment positions/targets identically.
    let mut obj_seq = PackedNextToken::new(2).unwrap();
    let plan_seq = obj_seq.plan(&masked_batch).unwrap();
    assert_eq!(plan_seq.sequences.len(), 2);
    assert_eq!(plan_seq.sequences[0].tokens, vec![1, 2, 0]);
    assert_eq!(plan_seq.sequences[0].positions, vec![0, 1]);
    assert_eq!(plan_seq.sequences[0].targets, vec![2, 0]);
    assert_eq!(plan_seq.sequences[1].tokens, vec![3, 4, 0]);
    assert_eq!(plan_seq.sequences[1].positions, vec![0, 1]);
    assert_eq!(plan_seq.sequences[1].targets, vec![4, 0]);
    assert_eq!(plan_seq.row_scale, 1.0 / (4.0 * 2.0));
    assert_eq!(plan_seq.counts.supervised_tokens, 4);
    assert_eq!(plan_seq.counts.total_positions, 6);
    assert_eq!(obj_seq.close(&[5.0, 7.0]).unwrap().total, 3.0);

    // 3. End-to-end train() with packed vs fallback produces identical loss and counts.
    let masked_batch_2 = PackedWindowBatch {
        index: 1,
        tokens: vec![2, 3, 0, 4, 5, 0],
        targets: vec![3, 0, PACKED_IGNORE_TARGET, 5, 0, PACKED_IGNORE_TARGET],
        cu_seqlens: vec![0, 3, 6],
    };
    let masked_batches = vec![masked_batch, masked_batch_2];
    let cfg = make_cfg(2, None);
    let mut prov_packed = CountingProvider::new(true);
    let mut train_obj_packed = PackedNextToken::new(1).unwrap();
    let r_packed = Trainer::new(&mut prov_packed, cfg.clone())
        .train(
            &mut train_obj_packed,
            masked_batches.clone().into_iter().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap();
    let mut prov_seq = CountingProvider::new(false);
    let mut train_obj_seq = PackedNextToken::new(1).unwrap();
    let r_seq = Trainer::new(&mut prov_seq, cfg)
        .train(
            &mut train_obj_seq,
            masked_batches.into_iter().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap();
    assert_eq!(r_packed.loss_log, r_seq.loss_log);
    assert_eq!(r_packed.consumed_digest, r_seq.consumed_digest);
    assert_eq!(r_packed.counts.supervised_tokens, 8);
    assert_eq!(r_packed.counts.total_positions, 12);
    assert_eq!(r_seq.counts.supervised_tokens, 8);
    assert_eq!(r_seq.counts.total_positions, 12);

    // 4. Unmasked batch preserves zero-copy borrowed targets and `positions: None`.
    let unmasked_batch = PackedWindowBatch {
        index: 1,
        tokens: vec![1, 2, 3, 4],
        targets: vec![2, 3, 4, 5],
        cu_seqlens: vec![0, 2, 4],
    };
    let mut obj_unmasked = PackedNextToken::new(1).unwrap();
    let plan_unmasked = obj_unmasked.plan_packed(&unmasked_batch).unwrap().unwrap();
    assert!(plan_unmasked.positions.is_none());
    assert!(matches!(plan_unmasked.targets, Cow::Borrowed(_)));
    assert_eq!(plan_unmasked.counts.supervised_tokens, 4);
    assert_eq!(plan_unmasked.counts.total_positions, 4);

    // 5. All-masked batch (0 supervised tokens) is refused in both plan and plan_packed.
    let all_masked = PackedWindowBatch {
        index: 2,
        tokens: vec![0, 0, 0],
        targets: vec![PACKED_IGNORE_TARGET; 3],
        cu_seqlens: vec![0, 1, 2, 3],
    };
    let mut obj_err = PackedNextToken::new(1).unwrap();
    assert!(matches!(
        obj_err.plan(&all_masked),
        Err(TrainError::Refused(_))
    ));
    assert!(matches!(
        obj_err.plan_packed(&all_masked),
        Err(TrainError::Refused(_))
    ));
}

#[test]
fn checkpointed_or_resumed_run_refuses_missing_or_empty_shard_digest() {
    let dir = temp_dir("missing-digest");
    let ckpt_dir = dir.join("ckpts");
    let batches = make_packed_batches(4);
    let cfg_ckpt = make_cfg(4, Some(ckpt_dir.clone()));

    // Missing shard_digest with CheckpointPolicy must be refused before mutating weights or writing checkpoints.
    let mut prov = CountingProvider::new(true);
    let mut obj_none = PackedNextToken::new(1).unwrap();
    let err = Trainer::new(&mut prov, cfg_ckpt.clone())
        .train(
            &mut obj_none,
            batches.clone().into_iter().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap_err();
    assert!(matches!(err, TrainError::Refused(_)));
    assert_eq!(prov.step, 0);
    assert_eq!(prov.weight, 1.0);
    assert!(!ckpt_dir.exists());

    // Empty shard_digest with CheckpointPolicy must also be refused.
    let mut prov_empty = CountingProvider::new(true);
    let mut obj_empty = PackedNextToken::new(1).unwrap().with_shard_digest("");
    let err = Trainer::new(&mut prov_empty, cfg_ckpt.clone())
        .train(
            &mut obj_empty,
            batches.clone().into_iter().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap_err();
    assert!(matches!(err, TrainError::Refused(_)));
    assert_eq!(prov_empty.step, 0);
    assert_eq!(prov_empty.weight, 1.0);
    assert!(!ckpt_dir.exists());

    // Write a valid checkpoint, then verify resuming with None or empty shard_digest is refused.
    let mut prov_ok = CountingProvider::new(true);
    let mut obj_ok = PackedNextToken::new(1)
        .unwrap()
        .with_shard_digest("c".repeat(64));
    let p1 = Trainer::new(&mut prov_ok, cfg_ckpt.clone())
        .train(
            &mut obj_ok,
            batches[..2].iter().cloned().map(Ok),
            &FixedClock,
            None,
            &mut Hooks::default(),
        )
        .unwrap();
    let resume = ResumeState::read(&p1.final_checkpoint.unwrap()).unwrap();
    let cfg_no_ckpt = make_cfg(4, None);

    for bad_obj in [
        PackedNextToken::new(1).unwrap(),
        PackedNextToken::new(1).unwrap().with_shard_digest(""),
    ] {
        let mut p_bad = CountingProvider::new(true);
        let mut o_bad = bad_obj;
        let err = Trainer::new(&mut p_bad, cfg_no_ckpt.clone())
            .train(
                &mut o_bad,
                batches[2..].iter().cloned().map(Ok),
                &FixedClock,
                Some(resume.clone()),
                &mut Hooks::default(),
            )
            .unwrap_err();
        assert!(matches!(err, TrainError::Refused(_)));
        assert_eq!(p_bad.step, 0);
        assert_eq!(p_bad.weight, 1.0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn token_shard_startup_rejects_out_of_vocab_token_ids() {
    let dir = temp_dir("bad-vocab");
    let shard_path = dir.join("bad_tokens.bin");
    let tokens: [u32; 6] = [0, 3, 7, 16, 2, 1];
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    fs::write(&shard_path, bytes).unwrap();
    let bin = TokenBin::open_headerless_u32(&shard_path).unwrap();

    let err_next = NextToken::from_token_bin(1, &bin, 16).unwrap_err();
    assert!(matches!(err_next, TrainError::Refused(_)));
    assert!(err_next.to_string().contains("token 16 at index 3"));

    let err_packed = PackedNextToken::from_token_bin(1, &bin, 16).unwrap_err();
    assert!(matches!(err_packed, TrainError::Refused(_)));
    assert!(err_packed.to_string().contains("token 16 at index 3"));

    let _ = fs::remove_dir_all(&dir);
}
