//! Resume holds one host copy of each tensor, measured on the heap itself.
//!
//! The budget bound in `tests/checkpoint.rs` sees only budget-charged
//! allocations; a plain `Vec` beside each tensor would not show there. This
//! binary counts every heap byte through its global allocator, so it holds a
//! single test: nothing else allocates while it measures.

mod common;

use common::{token_bin, TempDir};
use ojas_core::{Budget, Numerics};
use ojas_cpu::CpuBackend;
use ojas_model::{
    gpt_train_config, gpt_trainer, init_params, resume_gpt_trainer, GptProviderConfig,
    GptTrainerExt, ModelSpec, TrainConfig,
};
use ojas_test_support::PeakAlloc;
use ojas_train::schedule::LrSchedule;

#[global_allocator]
static ALLOC: PeakAlloc = PeakAlloc::new();

fn exact() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact)
}

fn config() -> (GptProviderConfig, TrainConfig) {
    let schedule = LrSchedule::cosine(2, 40).unwrap();
    (
        GptProviderConfig::new(2, 32),
        gpt_train_config(2, 1337, schedule),
    )
}

#[test]
fn resume_peaks_below_one_extra_embedding() {
    // Vocab 1024 makes the embedding 256 KiB, four of the loader's
    // 64 KiB read pieces (`ojas_core::LE_READ_CHUNK_BYTES`). With the tiny
    // spec's 64 KiB embedding, one piece and a whole second copy are the
    // same size and the bound below could not tell them apart.
    let spec = ModelSpec {
        vocab: 1024,
        ..ModelSpec::tiny()
    };
    assert!(spec.vocab * spec.n_embd * 4 >= 4 * ojas_core::LE_READ_CHUNK_BYTES);
    let dir = TempDir::new();
    let (tmp, bin) = token_bin(20_000, 256);
    let params = init_params(&spec, 5, &Budget::new(1 << 30)).unwrap();
    let (p_cfg, t_cfg) = config();
    let mut t = gpt_trainer(exact(), spec, &params, bin, p_cfg, t_cfg).unwrap();
    t.step_sampled().unwrap();
    t.save(&dir.ckpt()).unwrap();
    drop(t);
    drop(params);

    // The largest tensors (the embedding and its two AdamW moments).
    let embedding = spec.vocab * spec.n_embd * 4;
    let backend = exact();
    let bin = tmp.reopen();
    let (p_cfg, t_cfg) = config();
    let base = ALLOC.live();
    ALLOC.reset_peak();
    let resumed = resume_gpt_trainer(backend, &dir.ckpt(), bin, p_cfg, t_cfg).unwrap();
    let peak = ALLOC.peak() - base;
    let kept = ALLOC.live() - base;
    let transient = peak - kept;
    eprintln!(
        "resume: kept {kept} bytes, peak {peak}, transient {transient}, embedding {embedding}"
    );
    // A second host copy of any embedding-sized tensor would add at least
    // `embedding` bytes; everything else resume allocates and frees (file
    // headers, the state file, names) is far smaller.
    assert!(
        transient < embedding / 2,
        "transient {transient} bytes against an embedding of {embedding}"
    );
    assert_eq!(resumed.step_count(), 1);
}
