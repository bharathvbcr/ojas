# ojas Specifications

7-layer specifications in the DevCouncil format (`devcouncil spec`), describing ojas as it is at `4a0d65b` plus the open work that `tasks/gp-*.md` records. ojas has no repo-local constitution; each `plan.md` judges its spec against the applicable articles of DevCouncil's `constitution.md` and marks the rest N/A. The repository's own rules are `AGENTS.md` ("Invariants a change must keep", "Claims and evidence").

## Active Specifications

| ID | Title | Scope | State | Entry |
|---|---|---|---|---|
| `001` | Backend Contract, Exact Numerics, Budgets and Fail-Closed Devices | The `Backend` trait and its refusing defaults, `Numerics::Exact` and `Fast`, `Budget`, the shared shape validators, device selection, the CPU/Metal/wgpu/HIP backends, the parity harness and oracles, and the local gates | Shipped; seven open tasks from `tasks/` (CI green, HIP backend, bf16 on CPU and wgpu, OOM error class, SIMD soundness, exact-libm items, test-suite integrity) | [`001-backend-contract-and-exact-numerics/spec.md`](001-backend-contract-and-exact-numerics/spec.md) |
| `002` | Training Stack, Checkpoints and the In-Process Go Surface | The autograd `Tape`, the nanolab GPT and `Trainer`, checkpoints and IO, the `StepProvider` contract and the Qwen3.5 Tape route, data and tokenizer, decoding, the C ABI and the Go API | Shipped on CPU, Metal and wgpu; eight open tasks from `tasks/` (Go surface items, training-semantics parity, trainer fold, Qwen3.5 2B run and above 2B, device top-k, torch goldens, GPU step throughput) | [`002-training-stack-and-go-surface/spec.md`](002-training-stack-and-go-surface/spec.md) |

## Validation

The gate is a step of `scripts/ci_local.sh`, the local entry point, which runs from the repository root:

```bash
devcouncil spec validate --all --strict
```

It needs the `devcouncil` binary on `PATH` and fails loudly without it (there is no fallback). It is not run in GitHub Actions, whose runners do not have the binary. To validate one spec with machine-readable output:

```bash
devcouncil spec validate 001-backend-contract-and-exact-numerics --strict --json --project-root "$PWD"
devcouncil spec validate 002-training-stack-and-go-surface --strict --json --project-root "$PWD"
```
