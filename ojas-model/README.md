# ojas-model

`ojas-model` defines the **nanolab default GPT** model architecture, order-independent parameter initialization, execution graph abstractions, dual-optimizer device trainer, and checkpoint persistence.

It depends on `ojas-core`, `ojas-cpu`, `ojas-autograd`, `ojas-io`, `ojas-data`, `ojas-kernels` (`SplitMix64`), `ojas-device` (free disk space before a checkpoint save) and `ojas-train` (the `StepProvider` contract the Qwen3.5 tape tower implements) (`#![forbid(unsafe_code)]`; `ojas-model/Cargo.toml`, `src/lib.rs:20`).

---

## Architecture & Subsystems

```mermaid
flowchart TD
    accTitle: ojas-model specification, Graph execution modes, and Trainer architecture
    accDescr: Connects ModelSpec, parameter tables, and deterministic initialization into the shared Graph trait executed by either Tape for training or Eval for decoding, feeding Trainer dual optimizers and atomic checkpoint persistence.
    subgraph ModelDefinition["Model Specification & Names"]
        Spec["ModelSpec\n(nanolab_124m: 12 layers, d=768, 12x64 heads, V=50304)\n(tiny: 2 layers, d=64, 4x16 heads, V=256)"]
        Names["param_table / ModelParams\n(Nanolab state_dict keys, shapes, init rules, optim groups)"]
        Init["init_params\n(Order-independent initialization via CounterRng seeded per parameter)"]
    end

    subgraph GraphExecution["Graph Trait & Dual Execution Modes"]
        Graph["Graph Trait (op vocabulary)"]
        TapeExec["ojas_autograd::Tape<B>\n(Reverse-mode training autograd)"]
        EvalExec["Eval<B>\n(Eager forward evaluation for decoding)"]
        Block["block / forward_loss\n(RMSNorm, Q/K/V projections, QK-norm, RoPE, Causal SDPA, Gate, SwiGLU, Head CE)"]
    end

    subgraph TrainingAndPersistence["Trainer & Checkpoints"]
        Trainer["Trainer<B>\n- Dual Optimizers: Muon NS5 (2D weights) + AdamW (1D / Embeddings)\n- LR Schedules: Cosine, WSD\n- Preflight memory check_room & peak tracking\n- Poisoning state machine on non-finite updates"]
        Checkpoint["Checkpoint Persistence\n- Atomic staging and directory swap (replace_dir_with_if)\n- model.safetensors, optim.safetensors, state.ojck"]
    end

    ModelDefinition --> GraphExecution
    GraphExecution --> TrainingAndPersistence
    Graph --> TapeExec
    Graph --> EvalExec
    Block --> Graph
```

---

## Model Specification & Parameters

The default model follows the nanolab GPT-2 architecture:
* **Layers:** 12 transformer blocks.
* **Hidden Dimension:** $d_{\text{model}} = 768$.
* **Attention Heads:** 12 heads, each with $d_{\text{head}} = 64$.
* **MLP:** SwiGLU with intermediate width 2,048.
* **Vocabulary:** 50,304 tokens, tied embedding and language modeling head.
* **Attention Features:** Per-head output gating and value-residual blending.
* **Norms:** RMSNorm ($\varepsilon = 10^{-6}$) with per-head QK-norm before RoPE.

### Parameter Initialization & Groups

Parameters are drawn deterministically from a `CounterRng` seeded with `seed ^ fnv1a(name)` using Box-Muller, ensuring initialization is independent of iteration or parameter collection order.

| Parameter Name | Shape | Init Distribution | Optimizer Group |
| :--- | :--- | :--- | :--- |
| `tok_emb.weight` (tied `lm_head`) | `[50304, 768]` | $\mathcal{N}(0, 0.02)$ | AdamW ($\text{wd}=0.0$, $\text{lr}=6\times 10^{-4}$) |
| `blocks.i.norm1.weight`, `.norm2.weight`, `norm_f.weight` | `[768]` | Ones | AdamW ($\text{wd}=0.0$) |
| `blocks.i.mixer.{q,k,v}_proj.weight` | `[768, 768]` | $\mathcal{N}(0, 0.02)$ | Muon NS5 |
| `blocks.i.mixer.o_proj.weight` | `[768, 768]` | Zeros | Muon NS5 |
| `blocks.i.mixer.{q,k}_norm.weight` | `[64]` | Ones | AdamW |
| `blocks.i.mixer.gate.weight` | `[12, 768]` | $\mathcal{N}(0, 0.02)$ | Muon NS5 |
| `blocks.i.mixer.gate.bias` | `[12]` | Zeros | AdamW |
| `blocks.i.mixer.vr_lambda` | `[1]` | Zeros ($\sigma(0) = 0.5$) | AdamW |
| `blocks.i.ffn.{gate,up}.weight` | `[2048, 768]` | $\mathcal{N}(0, 0.02)$ | Muon NS5 |
| `blocks.i.ffn.down.weight` | `[768, 2048]` | Zeros | Muon NS5 |

---

## Qwen3.5 Hybrid Tower (`ojas_model::qwen35`)

The Qwen3.5 text tower (gated delta net and gated attention layers, 3:1 in the 2B) written once over the same `Graph`, so it trains on `Tape` on the CPU and natively on Metal and runs eagerly on `Eval`.

* **Spec:** `Qwen35Spec` holds the dims. ojas-qwen35's `Qwen35TextConfig::tape_spec` builds it from a Hugging Face `config.json`, which keeps one parser.
* **Weights:** `load_hf` reads a Hugging Face checkpoint under its tower prefix. The linear weights are stored as `F32` (bf16 widened exactly) or as a `Bf16` frozen base: a BF16 checkpoint is kept as stored at 2 bytes per element, and the matmul-class ops widen it per call. The tied embedding is stored `F32` or `Bf16` on its own setting: a `Bf16` table (1.02 GB instead of 2.03 GB at 2B, `bench/results/2026-10-14-bf16-tied-table/README.md:19-24`) is read in place by the gather and the fused head, a picked row or one vocabulary chunk at a time, on the CPU and Metal. The norms, the convolutions, `A_log` and `dt_bias` are always `F32`. `in_proj_qkv` and the depthwise `conv1d` are split into their `q`, `k` and `v` row blocks, and `q_proj` into its per-head query and output-gate rows, so the graph needs no slice op. `fuse_grads` is the inverse for gradients.
* **Forward:** `forward_loss` runs to the fused tied-head cross-entropy. Every `Qwen3_5RMSNorm` scales by `1 + w`, formed once per weight on the graph before any layer, so the parameter keeps Hugging Face's value and name. `ActivationCheckpoint::Blocks` makes each layer a checkpointed segment.
* **Training:** `qwen35::TapeStepProvider` (`src/qwen35/step_provider.rs`) implements `ojas_core`'s `StepProvider` over this tower on the `Tape`; `ojas-qwen35` has no training step of its own. The contract is defined in `ojas-core/src/step.rs` and re-exported by `ojas_train::lappi::step`.
* **Gates:** `tests/qwen35_fixture.rs` covers the CPU tape against transformers on tessl's tiny fixture: the loss, every parameter's gradient, checkpointed against direct bit for bit, and `Eval` against the tape. `tests/qwen35_metal_tape.rs` covers the same on Metal. `ojas-qwen35/tests/gpu_tape_2b.rs` covers the real 2B.

---

## Trainer Guarantees & Lifecycle

1. **Preflight Memory Bounds:** Before computing forward passes, `Trainer` evaluates `budget.check_room(self.preflight_bytes(rows, k))` to confirm headroom for activation tapes and optimizer scratch.
2. **Step Peak Tracking:** `Budget::reset_peak()` and `Budget::peak_bytes()` measure empirical high-water marks per step.
3. **Pre-Apply Validation:** Before updating parameters, `budget.check_room(self.optimizer_scratch)` verifies allocation capacity for moment updates while gradients remain alive, preventing OOM aborts mid-update.
4. **Poisoning State Machine:** If non-finite values or allocation failures occur during optimizer steps or synchronization, the trainer enters `TrainState::Poisoned`, refusing subsequent steps or saves until an explicit resume.
5. **Atomic Checkpointing:** `Trainer::save` writes weights and optimizer moments into a staging directory before performing an atomic rename (`replace_dir_with`), ensuring partially written checkpoints are never readable.

---

## Test Suites

- `tests/forward.rs`: `Eval` against `Tape` bit for bit, block gradcheck, RoPE table.
- `tests/trainer.rs`: Training step execution, error contract under injected faults, optimizer phase against `HybridOptimizer::step`.
- `tests/checkpoint.rs`, `tests/save_adversarial.rs`: Atomic directory swap, resume bit for bit, malformed directories refused.
- `tests/init.rs`: init statistics at real size, exact zeros and ones, order independence.
- `tests/oracle_parity.rs`, `tests/device.rs`: the `ojas-oracle` torch fixtures and the tiny spec on wgpu and Metal against `CpuBackend`.
- `tests/preflight.rs`: the Metal pre-flight calibration and dry run.
- `tests/qwen35_*.rs`, `tests/metal_hybrid_tape.rs`: the Qwen3.5 tower, loaders, LoRA, quantized bases and the `TapeStepProvider`. The `cpu_*.rs` and `gpu_tape_*.rs` suites live in `ojas-qwen35/tests/`, not here.
