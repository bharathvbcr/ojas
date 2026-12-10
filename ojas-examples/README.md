# ojas-examples

Runnable starter examples for ojas. Each binary compiles and runs against the workspace crates and serves as the single source of truth for the Rust snippets in `docs/handbook/getting-started.md` and `docs/handbook/using-ojas.md`.

## Binaries

| Binary | Covers | Command |
| :--- | :--- | :--- |
| `tensor_ops` | Tensor creation, `CpuBackend` linear forward, `Numerics::Exact`, and `Autocast` bf16 regions | `cargo run --release -p ojas-examples --bin tensor_ops` |
| `autograd` | Reverse-mode `Tape`, trainable vs frozen leaves, and gradients | `cargo run --release -p ojas-examples --bin autograd` |
| `nanolab_gpt` | First nanolab GPT training step and checkpoint save/resume | `cargo run --release -p ojas-examples --bin nanolab_gpt` |
| `qwen35_lora` | Qwen3.5 LoRA training with `TapeStepProvider` and `ojas-train` | `cargo run --release -p ojas-examples --bin qwen35_lora` |
| `inference` | KV-cached `CpuGpt` generation and greedy decoding | `cargo run --release -p ojas-examples --bin inference` |
| `data_loading` | `TokenBin` and deterministic `BatchSampler` epochs | `cargo run --release -p ojas-examples --bin data_loading` |
| `io_safetensors` | Encoding and parsing BF16/F16/F32 safetensors | `cargo run --release -p ojas-examples --bin io_safetensors` |
| `extras` | `ojas-cluster` CPU fitting, `ojas-simd` GEMM, and `ojas-device` resource planning | `cargo run --release -p ojas-examples --bin extras` |

## Snippet sync

Regions delimited by `// snippet:start <id>` and `// snippet:end <id>` are embedded into the handbook markdown by `scripts/sitegen/main.go`. After editing a marked region, run:

```bash
go run scripts/sitegen/main.go
```

To verify that all handbook snippets and generated reference pages are up to date:

```bash
go run scripts/sitegen/main.go -check
```
