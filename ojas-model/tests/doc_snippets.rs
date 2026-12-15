//! Compile and execute the Rust documentation snippets from `site/index.html`
//! and `docs/handbook/using-ojas.md` so API signature changes cannot silently
//! break the public quickstarts.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use ojas_autograd::Tape;
use ojas_core::{Budget, DType, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_model::lora::LoraConfig;
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{
    DeviceHooks, LoraInit, LoraTarget, OpenConfig, Qwen35Spec, TapeStepProvider,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_train::lm::{NextToken, WindowBatch};
use ojas_train::run_control::MonotonicClock;
use ojas_train::trainer::{Hooks, TrainConfig, Trainer};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn site_index_rust_quickstart_compiles_and_matches_expected_output() -> Result<(), OjasError> {
    // Mirror of the `rust` quickstart in `site/index.html`.
    let budget = Budget::new(64 * 1024 * 1024);
    let cpu = CpuBackend::new(budget.clone());

    let input = vec![0.5f32; 2 * 32 * 64];
    let weight = vec![0.01f32; 64 * 64];
    let x = Tensor::from_f32(&input, &[2, 32, 64], &budget)?;
    let w = Tensor::from_f32(&weight, &[64, 64], &budget)?;

    let mut tape = Tape::new(cpu);
    let x = tape.leaf(x)?;
    let w = tape.leaf(w)?;
    let y = tape.linear(x, w)?;
    let y = tape.silu(y)?;
    let loss = tape.reduce_sum(y, 2)?;
    let loss = tape.reduce_sum(loss, 1)?;
    let loss = tape.reduce_sum(loss, 0)?;
    tape.backward(loss)?;

    let dw = tape.grad(w)?.present().expect("w has a gradient");
    assert_eq!(dw.shape(), &[64, 64]);

    let small = Budget::new(1024);
    let err = Tensor::from_f32(&input, &[2, 32, 64], &small).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("16384") && msg.contains("1024"),
        "unexpected budget error: {msg}"
    );

    // Ensure site/index.html stays in sync with the typed Tape::grad + scalar backward API.
    let html =
        std::fs::read_to_string(repo_root().join("site/index.html")).expect("read site/index.html");
    assert!(
        html.contains("let Grad::Present(dw) = tape.grad(w)? else {")
            || html.contains("let dw = tape.grad(w)?.present().expect(\"w has a gradient\");"),
        "site/index.html must use typed Tape::grad(w)?"
    );
    assert!(
        html.contains("tape.backward(loss)?;"),
        "site/index.html must reduce to a scalar root before tape.backward"
    );
    assert!(
        !html.contains("tape.grad(w).expect("),
        "site/index.html still contains pre-PR#61 tape.grad(w).expect("
    );
    Ok(())
}

#[test]
fn using_ojas_autograd_snippet_runs() {
    let budget = Budget::new(1 << 20);
    let mut tape = Tape::new(CpuBackend::new(budget.clone()));
    let x = tape
        .leaf(Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], &budget).unwrap())
        .unwrap();
    let w1 = tape
        .leaf(Tensor::from_f32(&[0.5, -1.0, 2.0, 1.0, 0.5, -0.5], &[2, 3], &budget).unwrap())
        .unwrap();
    let w2 = tape
        .leaf(Tensor::from_f32(&[1.0, -1.0], &[1, 2], &budget).unwrap())
        .unwrap();
    let h = tape.linear(x, w1).unwrap();
    let y = tape.linear(h, w2).unwrap();
    tape.backward(y).unwrap();
    let grads: Vec<Option<Vec<u32>>> = [x, w1, w2]
        .iter()
        .map(|&v| {
            tape.grad(v).unwrap().present().map(|g| {
                g.to_f32_vec()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect()
            })
        })
        .collect();
    assert!(grads.iter().all(Option::is_some));

    let md = std::fs::read_to_string(repo_root().join("docs/handbook/using-ojas.md"))
        .expect("read docs/handbook/using-ojas.md");
    assert!(
        md.contains("Grad::Present") || md.contains(".present()"),
        "docs/handbook/using-ojas.md must handle typed Grad from Tape::grad"
    );
    assert!(
        md.contains("base_file: None,"),
        "docs/handbook/using-ojas.md OpenConfig snippet must include base_file: None"
    );
}

#[allow(dead_code)]
fn compile_check_using_ojas_lora_open_config(
    spec: Qwen35Spec,
    base_path: PathBuf,
    base_id: BaseIdentity,
    targets: Vec<LoraTarget>,
    adapters: ojas_model::qwen35::Qwen35Lora<ojas_model::lora::LoraSite<Tensor>>,
    batches: Vec<WindowBatch>,
    train_cfg: TrainConfig,
) {
    let backend = CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact);
    let lora_cfg = LoraConfig::new(4, 8.0, 0.0).unwrap();
    let mut provider = TapeStepProvider::open_lora(
        backend,
        DeviceHooks::default(),
        OpenConfig {
            spec,
            prefix: "model.".to_string(),
            base_path,
            base_file: None,
            base_id,
            linears: DType::F32,
            table: DType::F32,
            widest: 16,
            chunk: DEFAULT_CE_CHUNK,
            activations: ActivationCheckpoint::Off,
        },
        LoraInit {
            config: lora_cfg,
            targets,
            adapters,
        },
    )
    .unwrap();
    let mut trainer = Trainer::new(&mut provider, train_cfg);
    let _ = trainer
        .train(
            &mut NextToken::new(1).unwrap(),
            batches.into_iter().map(Ok),
            &MonotonicClock::new(),
            None,
            &mut Hooks::default(),
        )
        .unwrap();
}
