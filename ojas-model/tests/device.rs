//! The tiny spec trained for 5 steps on wgpu and on Metal against
//! `CpuBackend` (Exact): every step's mean loss within 1e-4, and exactly
//! one device readback per step on the backend's own budget (G10).
//!
//! G9 on each device: 40 steps straight against 20, save, drop, resume on
//! a newly opened backend, 20 more, within the same tolerance.
//!
//! A missing device fails unless `OJAS_ALLOW_NO_GPU=1`, so it is never
//! counted as a pass. The tests take one lock, so they run one at a time.

mod common;

use std::sync::{Mutex, MutexGuard};

use common::{bits, token_bin, TempDir};
use ojas_core::{Backend, Budget, Numerics};
use ojas_cpu::CpuBackend;
use ojas_model::{
    gpt_train_config, gpt_trainer, init_params, resume_gpt_trainer, GptProviderConfig,
    GptStepProvider, GptTrainerExt, ModelSpec, MomentsRef, TrainConfig, Trainer,
};
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_train::schedule::LrSchedule;

const STEPS: usize = 5;
const TOL: f32 = 1e-4;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn config() -> (GptProviderConfig, TrainConfig) {
    let schedule = LrSchedule::cosine(2, 40).unwrap();
    (
        GptProviderConfig::new(2, 32),
        gpt_train_config(2, 1337, schedule),
    )
}

/// Per-step `(loss, total_reads, in_place_lends)` of the tiny spec on `backend`.
fn run<B: Backend>(backend: B) -> Vec<(f32, u64, u64)> {
    let spec = ModelSpec::tiny();
    let params = init_params(&spec, 5, &Budget::new(1 << 30)).unwrap();
    let (_tmp, bin) = token_bin(20_000, 256);
    let (p_cfg, t_cfg) = config();
    let mut t = gpt_trainer(backend, spec, &params, bin, p_cfg, t_cfg).unwrap();
    (0..STEPS)
        .map(|_| {
            let b = t.backend().budget().clone();
            let (r0, l0) = (b.device_readbacks().0, b.host_lends().0);
            let r = t.step_sampled().unwrap();
            let (r1, l1) = (b.device_readbacks().0, b.host_lends().0);
            (r.loss, (r1 - r0) + (l1 - l0), l1 - l0)
        })
        .collect()
}

fn check(name: &str, in_place: bool, device: &[(f32, u64, u64)]) {
    let cpu = run(CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact));
    for (step, ((dl, reads, lends), (cl, _, _))) in device.iter().zip(&cpu).enumerate() {
        eprintln!(
            "{name} step {step}: device {dl:.7} cpu {cl:.7} |d| {:.2e}",
            (dl - cl).abs()
        );
        assert!((dl - cl).abs() <= TOL, "{name} step {step}: {dl} vs {cl}");
        assert_eq!(*reads, 1, "{name} step {step}: total reads");
        assert_eq!(
            *lends,
            u64::from(in_place),
            "{name} step {step}: in-place lends"
        );
    }
}

#[test]
fn wgpu_tiny_five_steps_match_cpu() {
    let _guard = serial();
    if let Some(gpu) = open_or_skip(
        Gpu::Wgpu,
        "WgpuBackend::open",
        ojas_wgpu::WgpuBackend::open(Budget::new(1 << 30)),
    ) {
        check("wgpu", false, &run(gpu));
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_tiny_five_steps_match_cpu() {
    let _guard = serial();
    if let Some(gpu) = open_or_skip(
        Gpu::Metal,
        "MetalBackend::new",
        ojas_metal::MetalBackend::new(Budget::new(1 << 30)),
    ) {
        check("metal", true, &run(gpu));
    }
}

/// Every parameter's and moment's values, read back through the trainer's
/// backend.
fn state<B: Backend>(t: &Trainer<GptStepProvider<B>>) -> Vec<Vec<u32>> {
    let b = t.backend();
    let mut out = Vec::new();
    for (info, value) in t.provider().params() {
        out.push(bits(b, value));
        match t.moments(&info.name).unwrap() {
            MomentsRef::Muon { momentum } => out.push(bits(b, momentum)),
            MomentsRef::AdamW { m, v } => out.extend([bits(b, m), bits(b, v)]),
            MomentsRef::Frozen => {}
        }
    }
    out
}

/// G9 on one device: 40 steps straight against 20 steps, save, drop,
/// resume on a newly opened backend, and 20 more. Losses, parameters and
/// moments within `TOL`; step and cursor equal. Prints whether every bit
/// matched.
fn g9<B: Backend>(name: &str, open: impl Fn() -> B) {
    let spec = ModelSpec::tiny();
    let params = init_params(&spec, 5, &Budget::new(1 << 30)).unwrap();
    let (tmp, bin) = token_bin(20_000, 256);
    let reopen = || tmp.reopen();
    let (p_cfg, t_cfg) = config();
    let mut straight = gpt_trainer(open(), spec, &params, bin, p_cfg, t_cfg).unwrap();
    let want: Vec<f32> = (0..40)
        .map(|_| straight.step_sampled().unwrap().loss)
        .collect();

    let dir = TempDir::new();
    let (p_cfg, t_cfg) = config();
    let mut first = gpt_trainer(open(), spec, &params, reopen(), p_cfg, t_cfg).unwrap();
    let mut got: Vec<f32> = (0..20)
        .map(|_| first.step_sampled().unwrap().loss)
        .collect();
    first.save(&dir.ckpt()).unwrap();
    drop(first);
    let (p_cfg, t_cfg) = config();
    let mut resumed = resume_gpt_trainer(open(), &dir.ckpt(), reopen(), p_cfg, t_cfg).unwrap();
    got.extend((0..20).map(|_| resumed.step_sampled().unwrap().loss));

    let loss_d = ojas_test_support::close::max_abs_err(&format!("{name} G9 loss"), &got, &want);
    let loss_bitwise = got
        .iter()
        .zip(&want)
        .all(|(g, w)| g.to_bits() == w.to_bits());
    let (a, b) = (state(&resumed), state(&straight));
    assert_eq!(a.len(), b.len());
    let mut state_d = 0.0f64;
    let mut differing = 0usize;
    let mut total = 0usize;
    let widen = |words: &[u32]| -> Vec<f32> { words.iter().map(|&w| f32::from_bits(w)).collect() };
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.len(), y.len());
        total += x.len();
        differing += x.iter().zip(y).filter(|(p, q)| p != q).count();
        // A moment tensor can be exactly zero on both sides; a NaN or
        // infinity on either is refused rather than dropped by a max.
        match ojas_test_support::close::compare_zero_reference(&widen(x), &widen(y)) {
            Ok(c) => state_d = state_d.max(c.max_abs_err),
            Err(refusal) => panic!("{name} G9 state: {refusal}"),
        }
    }
    eprintln!(
        "{name} G9: loss max |d| {loss_d:.2e} (bitwise {loss_bitwise}); \
         params+moments max |d| {state_d:.2e}, {differing} of {total} elements differ"
    );
    assert!(loss_d <= f64::from(TOL), "{name} G9 loss |d| {loss_d}");
    assert!(state_d <= f64::from(TOL), "{name} G9 state |d| {state_d}");
    assert_eq!(resumed.step_count(), 40);
    assert_eq!(resumed.cursor(), straight.cursor());
}

#[test]
fn wgpu_g9_resume_matches_the_straight_run() {
    let _guard = serial();
    let open = || ojas_wgpu::WgpuBackend::open(Budget::new(1 << 30));
    if let Some(first) = open_or_skip(Gpu::Wgpu, "WgpuBackend::open", open()) {
        drop(first);
        g9("wgpu", || open().unwrap());
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_g9_resume_matches_the_straight_run() {
    let _guard = serial();
    let open = || ojas_metal::MetalBackend::new(Budget::new(1 << 30));
    if let Some(first) = open_or_skip(Gpu::Metal, "MetalBackend::new", open()) {
        drop(first);
        g9("metal", || open().unwrap());
    }
}
