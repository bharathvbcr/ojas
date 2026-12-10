//! Starter example: first nanolab GPT training step and bit-for-bit checkpoint save/resume.

#![forbid(unsafe_code)]

fn first_train_step() {
    // snippet:start getting_started_first_train_step
    use ojas_core::{Budget, Numerics};
    use ojas_cpu::{CosineSchedule, CpuBackend, LrSchedule};
    use ojas_data::TokenBin;
    use ojas_model::{init_params, ModelSpec, TrainConfig, Trainer};

    // Write a tiny deterministic headerless u16 token stream for the starter run.
    let token_path =
        std::env::temp_dir().join(format!("ojas-example-tokens-{}.bin", std::process::id()));
    let raw_tokens: Vec<u8> = (0..20_000u32)
        .flat_map(|i| ((i * 17 + 3) as u16 % 256).to_le_bytes())
        .collect();
    std::fs::write(&token_path, raw_tokens).unwrap();

    let schedule = LrSchedule::Cosine(CosineSchedule::new(2, 40).unwrap());
    let cfg = TrainConfig::nanolab(2, 32, 2, 1337, schedule); // batch, seq, accum, data seed, schedule
    let params = init_params(&ModelSpec::tiny(), 7, &Budget::new(1 << 30)).unwrap();
    let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
    let bin = TokenBin::open_headerless(&token_path).unwrap();
    let mut trainer = Trainer::new(backend, ModelSpec::tiny(), &params, bin, cfg).unwrap();
    let report = trainer.step().unwrap();
    assert!(report.loss.is_finite());

    let _ = std::fs::remove_file(&token_path);
    // snippet:end getting_started_first_train_step
    println!(
        "first_train_step ok: step={} loss={:.4}",
        report.step, report.loss
    );
}

fn checkpoint_save_and_resume() {
    // snippet:start using_ojas_nanolab_checkpoint
    use ojas_core::{Budget, Numerics};
    use ojas_cpu::{CosineSchedule, CpuBackend, LrSchedule};
    use ojas_data::TokenBin;
    use ojas_model::{init_params, ModelSpec, TrainConfig, Trainer};

    let tmp_dir = std::env::temp_dir().join(format!("ojas-example-ckpt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let token_path = tmp_dir.join("tokens.bin");
    let ckpt_dir = tmp_dir.join("ckpt");
    let raw_tokens: Vec<u8> = (0..20_000u32)
        .flat_map(|i| ((i * 17 + 3) as u16 % 256).to_le_bytes())
        .collect();
    std::fs::write(&token_path, raw_tokens).unwrap();

    let schedule = LrSchedule::Cosine(CosineSchedule::new(2, 40).unwrap());
    let cfg = TrainConfig {
        tokenizer_hash: [1u8; 32],
        git_sha: [2u8; 20],
        ..TrainConfig::nanolab(2, 32, 1, 1337, schedule)
    };
    let params = init_params(&ModelSpec::tiny(), 5, &Budget::new(1 << 30)).unwrap();
    let exact = || CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);

    let mut first = Trainer::new(
        exact(),
        ModelSpec::tiny(),
        &params,
        TokenBin::open_headerless(&token_path).unwrap(),
        cfg,
    )
    .unwrap();
    let _ = first.step().unwrap();
    first.save(&ckpt_dir).unwrap();
    drop(first);

    let mut resumed = Trainer::resume_from(
        exact(),
        &ckpt_dir,
        TokenBin::open_headerless(&token_path).unwrap(),
        cfg,
    )
    .unwrap();
    let next = resumed.step().unwrap();
    assert_eq!(next.step, 2);
    assert!(next.loss.is_finite());

    let _ = std::fs::remove_dir_all(&tmp_dir);
    // snippet:end using_ojas_nanolab_checkpoint
    println!(
        "checkpoint_save_and_resume ok: resumed step={} loss={:.4}",
        next.step, next.loss
    );
}

fn main() {
    first_train_step();
    checkpoint_save_and_resume();
}
