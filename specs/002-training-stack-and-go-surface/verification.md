# Verification Plan: 002 - Training Stack, Checkpoints and the In-Process Go Surface

## Deterministic Verification Matrix

| Check | Command | Expected Outcome | Run during authoring |
| :--- | :--- | :--- | :--- |
| Spec schema and strictness | `devcouncil spec validate --all --strict --json --project-root .` | `valid: true`, no blocking findings | yes, passed (2026-11-28) |
| Cited paths exist | `test -e` over every backticked path in `tasks.md` | all exist | yes |
| Opcode table matches the contract | read the header table of `ojas-capi/src/engine.rs` against `contracts/service.yaml` | opcodes 1 and 3-16 registered, 2 retired | yes (read, not executed) |
| Named tests exist | `rg -n 'fn <name>'` in `ojas-model/tests/`, `rg -n '^func Test'` in `go/` | every test named in `spec.md` found | yes |
| Autograd gradcheck | `cargo test -p ojas-autograd --release` | passes | no |
| Trainer, checkpoint, providers | `cargo test -p ojas-model --release -- --test-threads=1` | passes; Metal and wgpu cases need a device | no |
| Lappi loop and step contract | `cargo test -p ojas-train --release` | passes | no |
| Data, decoding, IO, C ABI | `cargo test -p ojas-data -p ojas-infer -p ojas-io -p ojas-capi --release` | passes | no |
| Go API | `cargo build -p ojas-gusset-engine`, then in `go/`: `PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -count=1 -timeout 15m ./...` | passes | no |

## Not Verified Here

- No Rust or Go test ran in this session; the host was under memory pressure.
- `ojas-qwen35` builds on macOS only, and its GPU tests (`ojas-qwen35/tests/gpu_tape_2b.rs` and others) need a Metal device and real weights.
- Whether each open acceptance criterion in the cited `tasks/gp-*.md` files is still open was checked only where `research.md` says so.
