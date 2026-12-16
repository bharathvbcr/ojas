#!/usr/bin/env bash
# Ordered packaging and crates.io publishing helper for the 22 publishable
# crates in the ojas workspace.
#
# Internal helper crates (`ojas-test-support`, `xtask`) declare `publish = false`
# and are excluded from packaging and publishing.
#
# Modes:
#   --package-only   Verify every publishable crate's manifest and packaged
#                    tarball via `cargo package --workspace --no-verify` plus
#                    full offline `cargo package` on the zero-internal-dep leaf
#                    crates (`ojas-core`, `ojas-simd`, `ojas-kernelgen`).
#   --dry-run        Run `cargo publish --workspace --dry-run --no-verify`
#                    across all 22 publishable crates in dependency order.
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

# Topological publish order for all 22 publishable crates in the workspace.
CRATES=(
  ojas-core
  ojas-kernelgen
  ojas-simd
  ojas-cluster
  ojas-cpu
  ojas-device
  ojas-io
  ojas-kernels
  ojas-autograd
  ojas-data
  ojas-hip
  ojas-oracle
  ojas-train
  ojas-wgpu
  ojas-model
  ojas-nn
  ojas-dist
  ojas-infer
  ojas-qwen35
  ojas
  ojas-capi
  ojas-gusset-engine
)

# Leaf crates with zero internal ojas-* dependencies (can run full verified
# `cargo package` even before any ojas crate is published to crates.io).
LEAF_CRATES=(
  ojas-core
  ojas-simd
  ojas-kernelgen
)

VERSION="$(awk '/^\[package\]/{f=1;next} /^\[/{f=0} f && /^version =/{gsub(/"/, "", $3); print $3; exit}' ojas/Cargo.toml)"
if [ -z "$VERSION" ]; then
  echo "ERROR: could not read package.version from ojas/Cargo.toml" >&2
  exit 1
fi

echo "==> ojas crates.io release helper (mode=${MODE}, version=${VERSION}, crates=${#CRATES[@]})"

case "$MODE" in
  --package-only)
    cargo package --workspace \
      --exclude ojas-test-support --exclude xtask \
      --no-verify $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    for crate in "${LEAF_CRATES[@]}"; do
      echo "--> [$crate] cargo package (full offline verify)"
      cargo package --offline -p "$crate" $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    done
    echo "==> all ${#CRATES[@]} publishable crates packaged cleanly"
    ;;

  --dry-run)
    cargo publish --workspace \
      --exclude ojas-test-support --exclude xtask \
      --dry-run --no-verify $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    echo "==> dry-run completed for all ${#CRATES[@]} crates"
    ;;

  --publish)
    for crate in "${CRATES[@]}"; do
      echo "--> [$crate] checking crates.io for ${crate}==${VERSION}"
      if cargo info "${crate}@${VERSION}" >/dev/null 2>&1; then
        echo "    already published at ${VERSION}; skipping"
        continue
      fi
      echo "--> [$crate] publishing ${crate} ${VERSION}"
      cargo publish -p "$crate" "${EXTRA_ARGS[@]}"
      echo "    waiting 25s for crates.io index propagation..."
      sleep 25
    done
    echo "==> published all ${#CRATES[@]} crates at version ${VERSION}"
    ;;
esac
