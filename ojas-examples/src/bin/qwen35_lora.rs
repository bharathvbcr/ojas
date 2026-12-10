//! Starter example: Qwen3.5 LoRA training via `TapeStepProvider` and `ojas-train`,
//! plus Metal `DeviceHooks` configuration.

#![forbid(unsafe_code)]

use std::path::PathBuf;

fn metal_device_hooks() -> ojas_model::qwen35::DeviceHooks<ojas_metal::MetalBackend> {
    // snippet:start using_ojas_qwen35_metal_hooks
    use ojas_core::{Budget, Tensor};
    use ojas_metal::MetalBackend;
    use ojas_model::qwen35::DeviceHooks;

    DeviceHooks {
        freeze: Some(Box::new(|m: &MetalBackend, t: &Tensor| m.freeze_checked(t))),
        rebind: Some(Box::new(|m: &MetalBackend, b: Budget| m.with_budget(b))),
    }
    // snippet:end using_ojas_qwen35_metal_hooks
}

fn qwen35_lora_cpu() {
    let base_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../ojas-model/tests/fixtures/qwen35_tiny/model.safetensors");
    let ckpt_dir =
        std::env::temp_dir().join(format!("ojas-example-qwen35-lora-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ckpt_dir);
    std::fs::create_dir_all(&ckpt_dir).unwrap();

    // snippet:start using_ojas_qwen35_lora_cpu
    use ojas_core::{Budget, DType, Numerics};
    use ojas_cpu::CpuBackend;
    use ojas_io::sha256::open_sha256_hex;
    use ojas_io::SafeTensors;
    use ojas_model::lora::LoraConfig;
    use ojas_model::qwen35::adapters::BaseIdentity;
    use ojas_model::qwen35::lm_objective::{NextToken, WindowBatch};
    use ojas_model::qwen35::{
        lora_targets, DeviceHooks, LoraInit, OpenConfig, Qwen35Lora, Qwen35Mixer, Qwen35Spec,
        TapeStepProvider, LORA_KINDS,
    };
    use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
    use ojas_train::lappi::recipe::OptimizerRecipe;
    use ojas_train::lappi::run_control::{MonotonicClock, WallClockCap};
    use ojas_train::lappi::schedule::LrSchedule;
    use ojas_train::lappi::trainer::{train, CheckpointPolicy, Hooks, TrainConfig, TrainError};

    let spec = Qwen35Spec {
        vocab: 8320,
        hidden: 64,
        intermediate: 128,
        layers: vec![Qwen35Mixer::GatedDeltaNet, Qwen35Mixer::Attention],
        q_heads: 2,
        kv_heads: 1,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1e4,
        gdn_heads: 2,
        gdn_key_dim: 128,
        gdn_value_dim: 128,
        conv_width: 4,
        eps: 1e-6,
        max_positions: None,
        reserved_token_ids: Vec::new(),
    };
    let budget = Budget::new(1 << 30);
    let lora_cfg = LoraConfig::new(4, 8.0, 0.0).unwrap();
    let base_file = SafeTensors::open(&base_path).unwrap();
    let targets = lora_targets(&spec, &base_file, "model.", &LORA_KINDS).unwrap();
    let adapters = Qwen35Lora::init(&spec, &targets, &lora_cfg, 11, &budget).unwrap();
    let sha256 = open_sha256_hex(&base_path).unwrap().1;

    let mut provider = TapeStepProvider::open_lora(
        CpuBackend::new(budget).with_numerics(Numerics::Exact),
        DeviceHooks::default(),
        OpenConfig {
            spec,
            prefix: "model.".to_string(),
            base_path: base_path.clone(),
            base_id: BaseIdentity {
                file_name: "model.safetensors".to_string(),
                sha256,
                quantizer: None,
            },
            linears: DType::F32,
            table: DType::F32,
            widest: 8,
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

    let batches: Vec<Result<WindowBatch, TrainError>> = (0..2u64)
        .map(|i| {
            let ids: Vec<u32> = (0..=8u64)
                .map(|k| ((i * 997 + k * 37 + 11) % 8320) as u32)
                .collect();
            WindowBatch::full(i, &ids)
        })
        .collect();
    let train_cfg = TrainConfig {
        schedule: LrSchedule::new(5e-3, 4, 1, 5e-4).unwrap(),
        cap: WallClockCap::new(3600.0).unwrap(),
        grad_accum: 2,
        optimizer: OptimizerRecipe {
            lr: 5e-3,
            beta2: 0.999,
            lower_layers: None,
        },
        max_grad_norm: 1.0,
        epoch: 0,
        epochs: 1,
        seed: 11,
        checkpoint: Some(CheckpointPolicy {
            dir: ckpt_dir.clone(),
            every: 1,
        }),
        eta: None,
    };

    let result = train(
        &mut provider,
        &mut NextToken::new(2).unwrap(),
        batches,
        &train_cfg,
        &MonotonicClock::new(),
        None,
        &mut Hooks::default(),
    )
    .unwrap();
    assert_eq!(result.steps.len(), 1);
    // snippet:end using_ojas_qwen35_lora_cpu

    let _ = std::fs::remove_dir_all(&ckpt_dir);
    println!("qwen35_lora_cpu ok: steps={}", result.steps.len());
}

fn main() {
    let hooks = metal_device_hooks();
    assert!(hooks.freeze.is_some() && hooks.rebind.is_some());
    qwen35_lora_cpu();
}
