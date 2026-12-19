#!/usr/bin/env bash
# Ordered packaging and crates.io publishing helper for the 24 publishable
# crates in the ojas workspace (`gusset` and 23 `ojas*` crates).
#
# `tessl` is packaged and published exclusively from the standalone
# `bharathvbcr/tessl` repository.
#
# Internal helper crates (`ojas-oracle`, `ojas-test-support`, `xtask`,
# `gusset-example`) declare `publish = false` and are excluded
# from packaging and publishing.
#
# Modes:
#   --package-only   Verify every publishable crate's manifest and packaged
#                    tarball via `cargo package --workspace --no-verify` plus
#                    full offline `cargo package` on the zero-internal-dep leaf
#                    crates (`gusset`, `ojas-core`, `ojas-simd`, `ojas-kernelgen`),
#                    and enforce crates.io's 10 MiB archive size limit on every
#                    packaged `.crate`.
#   --dry-run        Run `cargo publish --workspace --dry-run --no-verify`
#                    across all 24 publishable crates in dependency order.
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
    --package-only|--dry-run|--publish|--check-collisions)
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
      echo "usage: $0 [--package-only | --dry-run | --publish | --check-collisions] [--allow-dirty] [-- <cargo args>]" >&2
      exit 2
      ;;
  esac
done

if [ -z "$MODE" ]; then
  echo "ERROR: specify one of --package-only, --dry-run, --publish, or --check-collisions" >&2
  exit 2
fi

# Topological publish order for all 24 publishable crates in the ojas workspace.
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

MAX_CRATE_BYTES=$((10 * 1024 * 1024))

crate_version() {
  local crate="$1"
  cargo metadata --no-deps --format-version 1 \
    | python3 -c 'import json, sys; name = sys.argv[1]; pkgs = json.load(sys.stdin)["packages"]; print(next(p["version"] for p in pkgs if p["name"] == name))' "$crate"
}

check_crate_sizes() {
  local crate ver path size
  for crate in "${CRATES[@]}"; do
    ver="$(crate_version "$crate")"
    path="target/package/${crate}-${ver}.crate"
    if [ ! -f "$path" ]; then
      echo "ERROR: expected packaged crate archive missing: $path" >&2
      exit 1
    fi
    size="$(wc -c < "$path" | tr -d ' ')"
    echo "--> [$crate] ${path}: ${size} bytes (limit ${MAX_CRATE_BYTES} bytes)"
    if [ "$size" -gt "$MAX_CRATE_BYTES" ]; then
      echo "ERROR: ${path} is ${size} bytes, exceeding crates.io 10 MiB (${MAX_CRATE_BYTES} bytes) limit" >&2
      exit 1
    fi
  done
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
    check_crate_sizes
    echo "==> all ${#CRATES[@]} publishable crates packaged cleanly under 10 MiB"
    ;;

  --check-collisions)
    for crate in "${CRATES[@]}"; do
      ver="$(crate_version "$crate")"
      url="https://crates.io/api/v1/crates/${crate}/${ver}"
      code="$(curl -sS -o /dev/null -w '%{http_code}' -A 'ojas-release/1.0' "$url")"
      case "$code" in
        404)
          echo "--> [$crate] ok: ${crate}@${ver} not yet on crates.io"
          ;;
        200)
          echo "ERROR: ${crate}@${ver} already exists on crates.io (version collision)" >&2
          exit 1
          ;;
        *)
          echo "ERROR: unexpected HTTP ${code} querying ${url}" >&2
          exit 1
          ;;
      esac
    done
    echo "==> all ${#CRATES[@]} crates passed crates.io version-collision check"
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
