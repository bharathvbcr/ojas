# tessl Specifications

7-layer specifications in the DevCouncil format (`devcouncil spec`), describing tessl as it ships plus the open work recorded in `README.md` ("Known Gaps") and `docs/limitations-and-known-issues.md`. tessl has no repo-local constitution; its working rules are `AGENTS.md` and `docs/architecture.md`. Each `plan.md` judges the spec against the applicable articles of DevCouncil's `constitution.md` and marks the rest N/A.

## Active Specifications

| ID | Title | Scope | State | Entry |
|---|---|---|---|---|
| `001` | Metal 4 Runtime, GEMM Family and NN Kernels with a Layered Verification Ladder | `GpuRuntime`, `SharedBuf`, the GEMM family, the `nn` kernel library, quantized GEMM/GEMV, fail-closed validation, the tile audit, hosted and local gates, benchmark evidence and its provenance | Shipped; device tests need an Apple-silicon Metal 4 machine; four open tasks (runner, imported-result reruns, TensorOps off-device check, doc drift) | [`001-metal4-runtime-and-gemm-kernels/spec.md`](001-metal4-runtime-and-gemm-kernels/spec.md) |
| `002` | Mac Inference Engine, C ABI 14 and the Python and Go Bindings | Qwen3.5 inference and MLX Q4/Q8, EmbeddingGemma 2, BERT, TimesFM 3, Whisper, the versioned C ABI, `tessl_torch`, the Go binding and `tessl-embed` | Shipped; real-checkpoint parity is opt-in; four open tasks (retired-training doc drift, other Qwen3.5 sizes, TimesFM timing, Int4 prefill route) | [`002-inference-engine-and-bindings/spec.md`](002-inference-engine-and-bindings/spec.md) |

## Validation

The gate is `devcouncil spec validate --all --strict`, run from the repository root (no `--project-root .`; a relative root is rejected). It is wired into the existing local gate `scripts/ci_local.sh` as the `==> specs (check-specs ...)` step; tessl has no Makefile or justfile at the root. It needs the `devcouncil` binary on `PATH` and fails loudly without it. It is not run in GitHub Actions, whose runners do not have the binary.

To validate one spec:

```bash
devcouncil spec validate 001-metal4-runtime-and-gemm-kernels --strict --json --project-root /Users/bharath/Code/research/tessl
devcouncil spec validate 002-inference-engine-and-bindings --strict --json --project-root /Users/bharath/Code/research/tessl
```
