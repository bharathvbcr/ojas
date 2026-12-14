#!/usr/bin/env bash
# Package, dry-run, or publish the 13 public ojas crates to crates.io in strict
# topological dependency order.
#
# Usage:
#   ./scripts/publish_crates.sh --package-only [--allow-dirty] [--no-verify]
#   ./scripts/publish_crates.sh --dry-run [--allow-dirty]
#   ./scripts/publish_crates.sh --publish
#
# Notes:
# - `--package-only` runs a multi-package `cargo package` across all 13 crates
#   (Cargo resolves intra-workspace dependencies locally) and verifies every
#   `.crate` archive is under crates.io's 10 MiB upload limit.
# - `--dry-run` runs `cargo publish --dry-run` across all 13 crates together.
# - `--publish` publishes each crate in topological order with a short delay
#   between crates so crates.io's index reflects each newly published crate.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Strict topological order for the 12 crates required by tessl plus ojas-simd.
CRATES=(
  ojas-core
  ojas-simd
  ojas-io
  ojas-device
  ojas-kernels
  ojas-cpu
  ojas-autograd
  ojas-data
  ojas-train
  ojas-oracle
  ojas-cluster
  ojas-model
  ojas-qwen35
)

MODE=""
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --package-only|--dry-run|--publish)
      MODE="$arg"
      ;;
    --allow-dirty|--no-verify)
      EXTRA_ARGS+=("$arg")
      ;;
    *)
      echo "usage: $0 (--package-only|--dry-run|--publish) [--allow-dirty] [--no-verify]" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  echo "usage: $0 (--package-only|--dry-run|--publish) [--allow-dirty] [--no-verify]" >&2
  exit 2
fi

PKG_FLAGS=()
for crate in "${CRATES[@]}"; do
  PKG_FLAGS+=(-p "$crate")
done

MAX_CRATE_BYTES=$((10 * 1024 * 1024))
SLEEP_SECS="${OJAS_PUBLISH_SLEEP_SECS:-25}"

case "$MODE" in
  --package-only)
    cargo package "${PKG_FLAGS[@]}" "${EXTRA_ARGS[@]}"
    for crate in "${CRATES[@]}"; do
      archive="target/package/${crate}-0.1.0.crate"
      size=$(stat -c '%s' "$archive" 2>/dev/null || stat -f '%z' "$archive")
      if (( size >= MAX_CRATE_BYTES )); then
        echo "ERROR: $archive is $size bytes (>= 10 MiB crates.io limit)" >&2
        exit 1
      fi
      echo "  size ok   $archive ($size bytes)"
    done
    ;;
  --dry-run)
    cargo publish --dry-run "${PKG_FLAGS[@]}" "${EXTRA_ARGS[@]}"
    ;;
  --publish)
    for crate in "${CRATES[@]}"; do
      echo "==> publishing $crate"
      cargo publish -p "$crate" "${EXTRA_ARGS[@]}"
      echo "    waiting ${SLEEP_SECS}s for crates.io index propagation..."
      sleep "$SLEEP_SECS"
    done
    ;;
esac

echo "==> done (${#CRATES[@]} crates)"
