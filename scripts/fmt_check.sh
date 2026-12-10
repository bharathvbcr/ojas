#!/usr/bin/env bash
# rustfmt check over the ojas workspace members only. `cargo fmt --all` also
# formats local path dependencies (tessl, gusset), so a formatting change in a
# sibling repository would fail ojas CI. The package list comes from cargo
# metadata, so a new member is covered without editing this file.
# Invoke: ./scripts/fmt_check.sh [--siblings] [--fix]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FIX=0
MANIFEST_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --fix) FIX=1 ;;
    --siblings) MANIFEST_ARGS=(--manifest-path "$ROOT/siblings/Cargo.toml") ;;
    *)
      echo "fmt_check: unknown argument '$arg' (expected --siblings or --fix)" >&2
      exit 64
      ;;
  esac
done

pkgs=()
while IFS= read -r name; do
  pkgs+=(-p "$name")
done < <(cargo metadata "${MANIFEST_ARGS[@]}" --no-deps --format-version 1 | jq -r '.packages[].name')
if [ "${#pkgs[@]}" -eq 0 ]; then
  echo "fmt_check: cargo metadata listed no workspace packages" >&2
  exit 1
fi

if [ "$FIX" -eq 1 ]; then
  cargo fmt "${MANIFEST_ARGS[@]}" "${pkgs[@]}"
else
  cargo fmt "${MANIFEST_ARGS[@]}" "${pkgs[@]}" --check
fi
