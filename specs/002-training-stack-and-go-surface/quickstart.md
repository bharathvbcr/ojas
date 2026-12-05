# Quickstart: 002 - Training Stack, Checkpoints and the In-Process Go Surface

ojas builds only from its primary checkout with `../tessl` and `../../devtools/gusset` beside it (`scripts/check_siblings.sh`).

## Verification Commands

Validate the spec set (needs the `devcouncil` binary on `PATH`; run from the repository root):

```bash
devcouncil spec validate --all --strict
```

Focused Rust checks for this spec (run from the repository root):

```bash
cargo test -p ojas-autograd --release
cargo test -p ojas-model --release -- --test-threads=1
cargo test -p ojas-train --release
cargo test -p ojas-data --release
cargo test -p ojas-infer --release
cargo test -p ojas-io --release
cargo test -p ojas-capi --release
```

Go tests, as `README.md` "In-Process Go Client Tests" gives them: build the static library, then run the Go suite in `go/` against it. `-a` is required because Go's build cache does not see changes to `libgusset.a`; on Linux use `PKG_CONFIG_PATH="$PWD/linux"`.

```bash
cargo build -p ojas-gusset-engine
cd go && PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -count=1 -timeout 15m ./...
```

Metal and wgpu tests need a device; GPU tests that cannot open one are skipped only through `ojas-test-support` and counted by `scripts/check_skips.sh`.
