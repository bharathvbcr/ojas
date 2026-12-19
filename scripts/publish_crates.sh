#!/usr/bin/env bash
# Ordered packaging and crates.io publishing helper for the 25 publishable
# crates in the ojas monorepo workspace (`gusset`, `tessl`, and 23 `ojas*`
# crates).
#
# Internal helper crates (`ojas-oracle`, `ojas-test-support`, `xtask`,
# `numcheck`, `gusset-example`) declare `publish = false` and are excluded
# from packaging and publishing.
#
# Modes:
#   --package-only   Verify every publishable crate's manifest and packaged
#                    tarball via `cargo package --workspace --no-verify` plus
#                    full offline `cargo package` on the zero-internal-dep leaf
#                    crates (`gusset`, `ojas-core`, `ojas-simd`, `ojas-kernelgen`).
#   --dry-run        Run `cargo publish --workspace --dry-run --no-verify`
#                    across all 25 publishable crates in dependency order.
#   --publish        Publish each crate in topological order, skipping versions
#                    already live on crates.io and waiting for index propagation.
#
# Usage:
#   ./scripts/publish_crates.sh --package-only [--allow-dirty] [-- <extra cargo args>]
#   ./scripts/publish_crates.sh --dry-run [--allow-dirty] [-- <extra cargo args>]
#   ./scripts/publish_crates.sh --publish [-- <extra cargo args>]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE=""
ALLOW_DIRTY=""
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --package-only|--dry-run|--publish)
      MODE="$1"
      shift
      ;;
    --allow-dirty)
      ALLOW_DIRTY="--allow-dirty"
      shift
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "usage: $0 [--package-only | --dry-run | --publish] [--allow-dirty] [-- <cargo args>]" >&2
      exit 2
      ;;
  esac
done

if [ -z "$MODE" ]; then
  echo "ERROR: specify one of --package-only, --dry-run, or --publish" >&2
  exit 2
fi

# Topological publish order for all 25 publishable crates in the monorepo.
CRATES=(
  gusset
  ojas-core
  ojas-kernelgen
  ojas-simd
  ojas-device
  ojas-io
  ojas-kernels
  ojas-data
  ojas-cpu
  ojas-autograd
  ojas-nn
  ojas-dist
  ojas-calibrate
  ojas-wgpu
  ojas-hip
  ojas-train
  ojas-infer
  ojas-model
  tessl
  ojas-metal
  ojas-cluster
  ojas-qwen35
  ojas-ml
  ojas-capi
  ojas-gusset-engine
)

# Unpublished internal workspace members (`publish = false`).
EXCLUDED_CRATES=(
  --exclude ojas-oracle
  --exclude ojas-test-support
  --exclude xtask
  --exclude numcheck
  --exclude gusset-example
)

# Leaf crates with zero internal workspace dependencies (can run full verified
# `cargo package` even before any workspace crate is published to crates.io).
LEAF_CRATES=(
  gusset
  ojas-core
  ojas-simd
  ojas-kernelgen
)

crate_version() {
  local crate="$1"
  cargo metadata --no-deps --format-version 1 \
    | python3 -c 'import json, sys; name = sys.argv[1]; pkgs = json.load(sys.stdin)["packages"]; print(next(p["version"] for p in pkgs if p["name"] == name))' "$crate"
}

echo "==> ojas crates.io release helper (mode=${MODE}, crates=${#CRATES[@]})"

case "$MODE" in
  --package-only)
    cargo package --workspace \
      "${EXCLUDED_CRATES[@]}" \
      --no-verify $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    for crate in "${LEAF_CRATES[@]}"; do
      echo "--> [$crate] cargo package (full offline verify)"
      cargo package --offline -p "$crate" $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    done
    echo "==> all ${#CRATES[@]} publishable crates packaged cleanly"
    ;;

  --dry-run)
    cargo publish --workspace \
      "${EXCLUDED_CRATES[@]}" \
      --dry-run --no-verify $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    echo "==> dry-run completed for all ${#CRATES[@]} crates"
    ;;

  --publish)
    for crate in "${CRATES[@]}"; do
      ver="$(crate_version "$crate")"
      echo "--> [$crate] checking crates.io for ${crate}==${ver}"
      if cargo info "${crate}@${ver}" >/dev/null 2>&1; then
        echo "    already published at ${ver}; skipping"
        continue
      fi
      echo "--> [$crate] publishing ${crate} ${ver}"
      cargo publish -p "$crate" "${EXTRA_ARGS[@]}"
      echo "    waiting 25s for crates.io index propagation..."
      sleep 25
    done
    echo "==> published all ${#CRATES[@]} crates"
    ;;
esac
