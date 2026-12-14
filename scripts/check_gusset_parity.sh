#!/usr/bin/env bash
# Verify that the Go module (go/go.mod) and the Rust workspace
# (ojas-gusset-engine/Cargo.toml, ojas-capi/Cargo.toml, Cargo.lock) pin the
# exact same gusset release version (>= 0.0.3), with no local devtools/gusset
# path dependencies or replace directives.
#
# Set OJAS_ALLOW_GUSSET_OVERRIDE=1 only in workflow_dispatch runs testing a
# custom GUSSET_REF override.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GO_MOD="$ROOT/go/go.mod"
CARGO_LOCK="$ROOT/Cargo.lock"
ENGINE_TOML="$ROOT/ojas-gusset-engine/Cargo.toml"
CAPI_TOML="$ROOT/ojas-capi/Cargo.toml"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

if [ "${OJAS_ALLOW_GUSSET_OVERRIDE:-0}" != "1" ]; then
  if grep -Eq '^[[:space:]]*replace[[:space:]]+github\.com/bharathvbcr/gusset\b' "$GO_MOD"; then
    fail "$GO_MOD must not contain a local replace for github.com/bharathvbcr/gusset"
  fi
  if grep -Eq 'devtools/gusset' "$ENGINE_TOML" "$CAPI_TOML" "$GO_MOD"; then
    fail "relative devtools/gusset paths are forbidden in Cargo manifests and go.mod"
  fi
fi

# 1. Extract Go gusset version.
go_tag="$(awk '$1 == "require" && $2 == "github.com/bharathvbcr/gusset" { print $3; exit } $1 == "github.com/bharathvbcr/gusset" { print $2; exit }' "$GO_MOD")"
[ -n "$go_tag" ] || fail "could not find github.com/bharathvbcr/gusset requirement in $GO_MOD"
go_ver="${go_tag#v}"

# 2. Enforce minimum supported gusset version (>= 0.0.3; v0.0.2 has WaitBuffer UAF).
min_ver="0.0.3"
lowest="$(printf '%s\n%s\n' "$min_ver" "$go_ver" | sort -V | head -n1)"
if [ "$lowest" != "$min_ver" ]; then
  fail "gusset version $go_ver is below minimum supported version $min_ver (see gusset SECURITY.md)"
fi

# 3. Verify Cargo.toml tag pins match go/go.mod.
for manifest in "$ENGINE_TOML" "$CAPI_TOML"; do
  cargo_tag="$(sed -nE 's/^[[:space:]]*gusset[[:space:]]*=.*tag[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$manifest" | head -n1)"
  [ -n "$cargo_tag" ] || fail "$manifest must pin gusset with tag = \"$go_tag\""
  if [ "$cargo_tag" != "$go_tag" ]; then
    fail "gusset version mismatch: $GO_MOD requires $go_tag, but $manifest pins tag $cargo_tag"
  fi
done

# 4. Verify Cargo.lock gusset package version and source tag.
lock_ver="$(awk '
  /^\[\[package\]\]/ { in_pkg = 0 }
  /^name = "gusset"$/ { in_pkg = 1; next }
  in_pkg && /^version = / { gsub(/"/, "", $3); print $3; exit }
' "$CARGO_LOCK")"
[ -n "$lock_ver" ] || fail "could not find gusset package version in $CARGO_LOCK"

if [ "$lock_ver" != "$go_ver" ]; then
  fail "gusset version mismatch: $GO_MOD requires $go_ver, but $CARGO_LOCK locks $lock_ver"
fi

if [ "${OJAS_ALLOW_GUSSET_OVERRIDE:-0}" != "1" ]; then
  lock_src="$(awk '
    /^\[\[package\]\]/ { in_pkg = 0 }
    /^name = "gusset"$/ { in_pkg = 1; next }
    in_pkg && /^source = / { gsub(/"/, "", $3); print $3; exit }
  ' "$CARGO_LOCK")"
  case "$lock_src" in
    *"?tag=${go_tag}#"*) ;;
    *) fail "$CARGO_LOCK gusset source ($lock_src) does not match tag $go_tag" ;;
  esac
  echo "gusset parity ok: go.mod=$go_tag Cargo.toml=$go_tag Cargo.lock=$lock_ver ($lock_src)"
else
  echo "gusset parity ok (override mode): go.mod=$go_tag Cargo.lock=$lock_ver"
fi
