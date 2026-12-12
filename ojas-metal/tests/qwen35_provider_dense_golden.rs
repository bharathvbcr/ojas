//! The dense arms of `TapeStepProvider::open_lora` are unchanged by the resident-base
//! change: the bf16 row and checkpoint stay byte-identical. Each arm below runs three optimizer steps
//! of two sequences over a dense base and saves the adapter checkpoint; the loss bits, the
//! parameter bits and the sha256 of both checkpoint files are compared with
//! `tests/fixtures/qwen35_provider_dense_golden/golden.txt`, which this same file wrote when run
//! at the base commit (a9c807b, before the resident-base change) with
//! `OJAS_WRITE_DENSE_GOLDEN=<path>`. A missing fixture fails; it is never skipped.
//!
//! Without a Metal device the Metal arm skips (one counted `OJAS-SKIP:` line) and only the CPU
//! arms are compared. ojas-cpu's GEMM is one Accelerate call on macOS, and Accelerate picks its
//! kernels by machine and OS build, so these bits repeat on the machine class and macOS build that
//! wrote them and are not promised anywhere else. The golden was written on an Apple M5 Pro
//! (Mac17,8) under macOS 27.2.1 (build 26B131). The test is therefore ignored and run by hand on
//! such a Mac:
//!
//! ```text
//! cargo test -p ojas-model --release --test qwen35_provider_dense_golden -- --ignored
//! ```
//!
//! To regenerate it for another machine or OS build, check out the base commit (a9c807b), copy
//! this file into `ojas-model/tests/`, and run the command above with
//! `OJAS_WRITE_DENSE_GOLDEN=<path>`; copy `<path>` over `golden.txt` here, then run the command
//! again without the variable on this commit. It is compiled for macOS on aarch64 and nowhere else.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;
#[path = "../../ojas-model/tests/qwen35_common/mod.rs"]
mod qwen35_common;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use ojas_core::{Backend, DType};
use ojas_io::sha256::open_sha256_hex;
use ojas_model::qwen35::adapters::{BaseIdentity, QuantStorage, QuantizerRecord};
use ojas_model::qwen35::{DeviceHooks, LoraInit, OpenConfig, TapeStepProvider};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lappi::step::{
    AdamWHyper, BankMode, CheckpointContext, RowTargets, SequenceJob, StepError, StepProvider,
};
use qwen35_common::lora::*;
use qwen35_common::*;

fn fixture() -> PathBuf {
    dir()
        .parent()
        .unwrap()
        .join("qwen35_provider_dense_golden")
        .join("golden.txt")
}

fn fq8() -> PathBuf {
    dir()
        .parent()
        .unwrap()
        .join("qwen35_tiny_fq8")
        .join("model.safetensors")
}

fn identity(path: &Path, quantizer: Option<QuantizerRecord>) -> BaseIdentity {
    BaseIdentity {
        file_name: path.file_name().unwrap().to_str().unwrap().to_string(),
        sha256: open_sha256_hex(path).unwrap().1,
        quantizer,
        shards: Vec::new(),
    }
}

fn twin_record() -> QuantizerRecord {
    QuantizerRecord {
        format: "mlx-affine".to_string(),
        group_size: "64".to_string(),
        mlx_version: "0.31.2".to_string(),
        storage: QuantStorage::FakeQuantBf16,
        bits: None,
    }
}

fn open_config(
    path: &Path,
    q: Option<QuantizerRecord>,
    storage: DType,
    a: ActivationCheckpoint,
) -> OpenConfig {
    OpenConfig {
        spec: spec(),
        prefix: PREFIX.to_string(),
        base_path: path.to_path_buf(),
        base_file: None,
        base_id: identity(path, q),
        linears: storage,
        table: storage,
        widest: 16,
        chunk: DEFAULT_CE_CHUNK,
        activations: a,
    }
}

fn init() -> LoraInit {
    LoraInit {
        config: config(),
        targets: targets(),
        adapters: fixture_sites(&lora_file(), true),
    }
}

struct Job {
    tokens: Vec<u32>,
    positions: Vec<u32>,
    targets: Vec<u32>,
    hidden: Vec<u32>,
    scale: f32,
}

fn job(t: usize, salt: usize, scale: f32, with_hidden: bool) -> Job {
    let tokens: Vec<u32> = (0..t)
        .map(|i| ((i * 37 + salt * 101 + 11) % 8320) as u32)
        .collect();
    let positions: Vec<u32> = (t / 2..t).map(|p| p as u32).collect();
    let targets = positions
        .iter()
        .map(|&p| tokens[(p as usize + 1) % t])
        .collect();
    let hidden = if with_hidden {
        vec![0, (t - 1) as u32]
    } else {
        Vec::new()
    };
    Job {
        tokens,
        positions,
        targets,
        hidden,
        scale,
    }
}

fn view(j: &Job) -> SequenceJob<'_> {
    SequenceJob {
        tokens: &j.tokens,
        rows: RowTargets {
            positions: &j.positions,
            targets: &j.targets,
            scale: j.scale,
        },
        hidden_at: &j.hidden,
    }
}

fn outside(_: &[u32], hidden: &[f32]) -> Result<Vec<f32>, StepError> {
    Ok(hidden.iter().map(|x| 0.01 * x).collect())
}

/// One arm's line: name, then per step the two loss bits, then a sha256 over the parameter bits
/// and the sha256 of each checkpoint file.
fn arm_line<B: Backend>(name: &str, mut p: TapeStepProvider<B>, scratch: &Path) -> String {
    let n = p.parameters().iter().filter(|s| s.trainable).count();
    let (lr_scale, wd) = (vec![1.0; n], vec![0.01; n]);
    let hyper = AdamWHyper {
        lr: 5e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        grad_scale: 0.5,
    };
    let mut line = name.to_string();
    for s in 0..3 {
        let (a, b) = (job(8 + s % 3, s, 1.0, true), job(12, s + 50, 0.5, false));
        let mut ext = outside;
        let la = p
            .accumulate(&view(&a), BankMode::Overwrite, Some(&mut ext))
            .unwrap();
        let lb = p.accumulate(&view(&b), BankMode::Add, None).unwrap();
        let next = p.step_count() + 1;
        p.adamw_step(&hyper, next, &lr_scale, &wd).unwrap();
        write!(line, " {:016x} {:016x}", la.to_bits(), lb.to_bits()).unwrap();
    }
    let params: Vec<u8> = p
        .read_parameters()
        .unwrap()
        .iter()
        .flatten()
        .flat_map(|x| x.to_bits().to_le_bytes())
        .collect();
    let pfile = scratch.join(format!("{name}.params"));
    std::fs::write(&pfile, &params).unwrap();
    write!(line, " params={}", open_sha256_hex(&pfile).unwrap().1).unwrap();
    let ctx = CheckpointContext {
        optimizer_step: 3,
        seed: 7,
        epoch: 0,
        consumed_digest: "ab".repeat(32),
    };
    let dir = scratch.join(name);
    let mut files = p.save_state_with(&dir, &ctx).unwrap();
    files.sort();
    for f in files {
        let fname = f.file_name().unwrap().to_str().unwrap().to_string();
        write!(line, " {fname}={}", open_sha256_hex(&f).unwrap().1).unwrap();
    }
    line
}

fn cpu_arms(scratch: &Path) -> Vec<String> {
    let base = dir().join("model.safetensors");
    let open = |c: OpenConfig| {
        TapeStepProvider::open_lora(cpu(), DeviceHooks::default(), c, init()).unwrap()
    };
    use ActivationCheckpoint::{Blocks, Off};
    vec![
        arm_line(
            "cpu-f32-off",
            open(open_config(&base, None, DType::F32, Off)),
            scratch,
        ),
        arm_line(
            "cpu-bf16-off",
            open(open_config(&base, None, DType::Bf16, Off)),
            scratch,
        ),
        arm_line(
            "cpu-bf16-blocks",
            open(open_config(&base, None, DType::Bf16, Blocks)),
            scratch,
        ),
        arm_line(
            "cpu-fq8twin-bf16-off",
            open(open_config(&fq8(), Some(twin_record()), DType::Bf16, Off)),
            scratch,
        ),
    ]
}

fn metal_arms(scratch: &Path) -> Vec<String> {
    use ojas_core::Tensor;
    use ojas_metal::MetalBackend;
    use ojas_model::preflight::{Calibration, Point};
    let Some(backend) = crate::common::metal_or_skip(ojas_core::Budget::new(2 << 30)) else {
        return Vec::new();
    };
    let hooks = DeviceHooks {
        freeze: Some(Box::new(|m: &MetalBackend, t: &Tensor| m.freeze_checked(t))),
        rebind: Some(Box::new(|m: &MetalBackend, b: ojas_core::Budget| {
            m.with_budget(b)
        })),
    };
    let base = dir().join("model.safetensors");
    let c = open_config(&base, None, DType::Bf16, ActivationCheckpoint::Off);
    let mut p = TapeStepProvider::open_lora(backend, hooks, c, init()).unwrap();
    let calibration = Calibration::from_points(
        "tiny",
        1,
        &[
            Point {
                tokens: 8,
                peak_bytes: 1 << 20,
            },
            Point {
                tokens: 16,
                peak_bytes: 2 << 20,
            },
        ],
    )
    .unwrap();
    p.preflight(&calibration, 16, &[16], 1 << 30, 0).unwrap();
    vec![arm_line("metal-bf16-off", p, scratch)]
}

#[test]
#[ignore = "bit golden of Accelerate GEMM, which repeats only on the machine class and macOS build that wrote it (Apple M5 Pro, macOS 27.2.1 26B131); run with --ignored on such a Mac"]
fn the_dense_arms_are_byte_identical_to_the_base_commit() {
    let scratch = std::env::temp_dir().join(format!("ojas-dense-golden-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::create_dir_all(&scratch).unwrap();
    let mut lines = cpu_arms(&scratch);
    lines.extend(metal_arms(&scratch));
    let _ = std::fs::remove_dir_all(&scratch);
    let got = lines.join("\n") + "\n";
    if let Some(out) = std::env::var_os("OJAS_WRITE_DENSE_GOLDEN") {
        std::fs::write(&out, &got).unwrap();
        return;
    }
    let want = std::fs::read_to_string(fixture()).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (the golden is written at the base commit a9c807b)",
            fixture().display()
        )
    });
    // A skipped Metal arm is absent from `got`; every arm that ran must match its golden line.
    let metal_ran = lines.iter().any(|l| l.starts_with("metal-"));
    let want: Vec<&str> = want
        .lines()
        .filter(|l| metal_ran || !l.starts_with("metal-"))
        .collect();
    let got: Vec<&str> = got.lines().collect();
    assert_eq!(got, want, "arms differ");
}
