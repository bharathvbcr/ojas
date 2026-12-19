#!/usr/bin/env bash
# Ordered packaging and crates.io publishing helper for the 23 publishable
# crates in the ojas workspace (`gusset` and 22 `ojas*` crates).
#
# `tessl` and `ojas-metal` are not members of this workspace: they are
# packaged and published exclusively from the standalone `bharathvbcr/tessl`
# repository.
#
# Internal helper crates (`ojas-oracle`, `ojas-test-support`, `xtask`,
# `gusset-example`) declare `publish = false` and are excluded
# from packaging and publishing.
#
# Modes:
#   --package-only   Verify every publishable crate's manifest and packaged
#                    tarball via `cargo package --workspace --no-verify`,
#                    enforce that every `.crate` archive is strictly under
#                    10 MiB (crates.io limit), and run full offline
#                    `cargo package` on the zero-internal-dep leaf crates
#                    (`gusset`, `ojas-core`, `ojas-simd`, `ojas-kernelgen`).
#   --check-collisions
#                    Query crates.io for every crate's current version and fail
#                    if any `name@version` is already published.
#   --dry-run        Run `cargo publish --workspace --dry-run --no-verify`
#                    across all 23 publishable crates in dependency order,
#                    enforcing the 10 MiB `.crate` size gate and failing
#                    closed on unexpected crates.io version collisions.
#   --publish        Publish each crate in topological order, skipping versions
#                    already live on crates.io and waiting for index propagation.
#
# Environment overrides:
#   MAX_CRATE_BYTES        Maximum allowed compressed `.crate` size in bytes
#                          (default: 10485760 = 10 MiB).
#   ALLOW_EXISTING_CRATES  Optional comma-separated list of `name@version`
#                          entries permitted to already exist on crates.io
#                          during `--dry-run`.
#
# Usage:
#   ./scripts/publish_crates.sh --package-only [--allow-dirty] [-- <extra cargo args>]
#   ./scripts/publish_crates.sh --dry-run [--allow-dirty] [-- <extra cargo args>]
#   ./scripts/publish_crates.sh --publish [-- <extra cargo args>]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MAX_CRATE_BYTES="${MAX_CRATE_BYTES:-10485760}"
ALLOW_EXISTING_CRATES="${ALLOW_EXISTING_CRATES:-}"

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

# Topological publish order for all 23 publishable crates in the workspace.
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

crate_version() {
  local crate="$1"
  cargo metadata --no-deps --format-version 1 \
    | python3 -c 'import json, sys; name = sys.argv[1]; pkgs = json.load(sys.stdin)["packages"]; print(next(p["version"] for p in pkgs if p["name"] == name))' "$crate"
}

verify_crate_sizes() {
  echo "==> verifying compressed .crate archive sizes (< ${MAX_CRATE_BYTES} bytes / 10 MiB)"
  python3 - "$MAX_CRATE_BYTES" "${CRATES[@]}" <<'PY'
import json, pathlib, subprocess, sys

max_bytes = int(sys.argv[1])
crates = sys.argv[2:]
meta_raw = subprocess.check_output(
    ["cargo", "metadata", "--no-deps", "--format-version", "1"],
    text=True,
)
meta = json.loads(meta_raw)
target_dir = pathlib.Path(meta["target_directory"])
pkg_dir = target_dir / "package"
versions = {p["name"]: p["version"] for p in meta["packages"]}

errors = []
max_seen = 0
max_crate = ""
for name in crates:
    ver = versions.get(name)
    if not ver:
        errors.append(f"crate {name!r} not found in cargo metadata")
        continue
    archive = pkg_dir / f"{name}-{ver}.crate"
    if not archive.is_file():
        errors.append(f"expected archive missing: {archive}")
        continue
    size = archive.stat().st_size
    if size > max_seen:
        max_seen = size
        max_crate = f"{name}-{ver}.crate"
    mib = size / (1024 * 1024)
    kib = size / 1024
    if size >= max_bytes:
        errors.append(
            f"{archive.name}: {size} bytes ({mib:.2f} MiB) exceeds limit of {max_bytes} bytes"
        )
    else:
        print(f"    {archive.name}: {kib:.1f} KiB ({mib:.3f} MiB, {size} bytes)")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print(
    f"==> size gate passed: all {len(crates)} .crate archives are under "
    f"{max_bytes} bytes (largest: {max_crate} at {max_seen / (1024 * 1024):.3f} MiB)"
)
PY
}

check_dry_run_collisions() {
  local log_file="$1"
  python3 - "$log_file" "$ALLOW_EXISTING_CRATES" <<'PY'
import pathlib, re, sys

log_text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
allowed = {tok.strip() for tok in sys.argv[2].split(",") if tok.strip()}

collisions = sorted(set(re.findall(r"crate\s+([A-Za-z0-9_-]+@[^\s]+)\s+already exists on", log_text)))
unexpected = [c for c in collisions if c not in allowed]
if unexpected:
    print(
        "ERROR: unexpected crates.io version collision(s) detected during dry-run: "
        + ", ".join(unexpected),
        file=sys.stderr,
    )
    sys.exit(1)
if collisions:
    print("==> allowed existing crates.io version(s): " + ", ".join(collisions))
else:
    print("==> collision gate passed: zero crates.io version collisions detected")
PY
}

echo "==> ojas crates.io release helper (mode=${MODE}, crates=${#CRATES[@]})"

case "$MODE" in
  --package-only)
    cargo package --workspace \
      "${EXCLUDED_CRATES[@]}" \
      --no-verify $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    verify_crate_sizes
    for crate in "${LEAF_CRATES[@]}"; do
      echo "--> [$crate] cargo package (full offline verify)"
      cargo package --offline -p "$crate" $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    done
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
    dry_run_log="$(mktemp)"
    trap 'rm -f "$dry_run_log"' EXIT
    cargo publish --workspace \
      "${EXCLUDED_CRATES[@]}" \
      --dry-run --no-verify $ALLOW_DIRTY "${EXTRA_ARGS[@]}" 2>&1 | tee "$dry_run_log"
    check_dry_run_collisions "$dry_run_log"
    verify_crate_sizes
    echo "==> dry-run completed for all ${#CRATES[@]} crates"
    ;;

  --publish)
    for crate in "${CRATES[@]}"; do
      ver="$(crate_version "$crate")"
      echo "--> [$crate] checking crates.io for ${crate}==${ver}"
      if cargo info --registry crates-io "${crate}@${ver}" >/dev/null 2>&1; then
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
