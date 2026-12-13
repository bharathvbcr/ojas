# Contributing to ojas

Thanks for helping. This file covers the checkout layout, how to build and test, what CI runs, and what a pull request needs.

## Checkout layout

ojas builds standalone from a single clone or a linked `git worktree` on Linux and macOS (`tessl` and `gusset` are pinned in `Cargo.toml` and `go/go.mod`):

```bash
git clone https://github.com/bharathvbcr/ojas.git
cd ojas
```

Run `./scripts/check_siblings.sh` (after `cargo fetch --locked` on a fresh machine) to confirm the workspace resolves cleanly. For local co-development across `ojas`, `tessl`, and `gusset`, see the optional `.cargo/config.toml` and `go.work` overrides in the README's [Quick start](README.md#quick-start), which also lists the toolchains (stable Rust at the `rust-version` in `Cargo.toml`, Go, and on macOS Xcode with the Metal toolchain).

## Build and test

```bash
cargo build --workspace
./scripts/fmt_check.sh                 # rustfmt over the ojas members only; --fix to apply
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release --no-fail-fast -- --test-threads=1
make -C go test                        # builds/stages libgusset.a and runs Go tests
```

The Go API is tested via `make -C go test` (see `go/README.md`).

`./scripts/ci_local.sh` runs the same gates as CI on your machine. On macOS it takes the maintainer's machine lock and refuses to run without it; on any other Mac set `OJAS_HEAVY_LOCK=off`, and the run says on its first and last lines that the lock was bypassed.

Reference fixtures are regenerated with Python only where a test says so (`python3 -I ojas-oracle/python/<script>.py ...`); the torch-based generators read a nanolab checkout from `OJAS_NANOLAB_ROOT`. `scripts/parity_check.sh` reads the SAM inputs from `OJAS_SAM_FIXTURES`, `OJAS_SAM_WEIGHTS` and `OJAS_SAM_GROUPNORM_FIXTURES` and names every leg it had to skip.

## What CI runs

`.github/workflows/test.yml`, on every push and pull request, with tessl and gusset checked out beside ojas:

- **linux:** fmt, clippy with `-D warnings`, and the workspace tests.
- **macos:** the workspace tests including wgpu; the `ojas-metal` tests are built but not run (CI has no Metal device).
- **go:** the Go suite on Linux and macOS.
- **HIP compile-only:** `cargo check -p ojas-hip`.
- **MSRV:** every target with the toolchain named by `rust-version`.
- **cargo-deny:** licences, advisories, bans and sources.

`.github/workflows/deploy-pages.yml` vets, tests and checks the site generator, then publishes `site/`.

## Pull requests

- Keep a pull request to one concern. Say what changed, why, and how you checked it.
- A correctness change needs a test that fails without it. A performance claim needs a committed benchmark under `bench/results/` against the strongest baseline, with the run-to-run noise reported.
- Errors are explicit: a backend that cannot run an op returns an error, never a silent CPU fallback.
- Docs follow the code. `site/` is generated from the markdown: edit the markdown and run `go run scripts/sitegen/main.go` (CI-style check: `-check`). Test counts in `README.md` and `docs/status.md` come from `docs/data/test-runs.json`; update the data, not the prose.
- No new dependency without discussing it in the pull request first.
- `AGENTS.md` has the invariants every change keeps; read it before a larger change.

## Licence

By contributing you agree that your contribution is dual-licensed under MIT or Apache-2.0, as the repository is ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)).
