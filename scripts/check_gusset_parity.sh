#!/usr/bin/env bash
# Verify that the vendored ffi/gusset crate, the Rust workspace dependents
# (ojas-gusset-engine/Cargo.toml, ojas-capi/Cargo.toml, Cargo.lock), and the
# Go module (go/go.mod) all agree on the exact same gusset version (>= 0.0.3)
# and point to in-repo ffi/gusset with no stale devtools/gusset paths.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GUSSET_TOML="$ROOT/ffi/gusset/crates/gusset/Cargo.toml"
GO_MOD="$ROOT/go/go.mod"
CARGO_LOCK="$ROOT/Cargo.lock"
ENGINE_TOML="$ROOT/ojas-gusset-engine/Cargo.toml"
CAPI_TOML="$ROOT/ojas-capi/Cargo.toml"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

[ -f "$GUSSET_TOML" ] || fail "vendored gusset manifest not found at $GUSSET_TOML"

if grep -Eq 'devtools/gusset' "$ENGINE_TOML" "$CAPI_TOML" "$GO_MOD"; then
  fail "stale relative devtools/gusset paths are forbidden in Cargo manifests and go.mod"
fi

# 1. Extract vendored ffi/gusset crate version.
crate_ver="$(awk '
  /^\[package\]/ { in_pkg = 1; next }
  /^\[/ { in_pkg = 0 }
  in_pkg && /^version[[:space:]]*=/ {
    gsub(/^version[[:space:]]*=[[:space:]]*"/, "")
    gsub(/".*$/, "")
    print
    exit
  }
' "$GUSSET_TOML")"
[ -n "$crate_ver" ] || fail "could not extract gusset crate version from $GUSSET_TOML"

# 2. Enforce minimum supported gusset version (>= 0.0.3; v0.0.2 has WaitBuffer UAF).
min_ver="0.0.3"
lowest="$(printf '%s\n%s\n' "$min_ver" "$crate_ver" | sort -V | head -n1)"
if [ "$lowest" != "$min_ver" ]; then
  fail "gusset version $crate_ver is below minimum supported version $min_ver (see ffi/gusset/SECURITY.md)"
fi

# 3. Verify go/go.mod requires v<crate_ver> and replaces with ../ffi/gusset.
go_tag="$(awk '$1 == "require" && $2 == "github.com/bharathvbcr/gusset" { print $3; exit } $1 == "github.com/bharathvbcr/gusset" { print $2; exit }' "$GO_MOD")"
[ -n "$go_tag" ] || fail "could not find github.com/bharathvbcr/gusset requirement in $GO_MOD"
go_ver="${go_tag#v}"
if [ "$go_ver" != "$crate_ver" ]; then
  fail "gusset version mismatch: $GUSSET_TOML is $crate_ver, but $GO_MOD requires $go_tag"
fi

if ! grep -Eq '^[[:space:]]*replace[[:space:]]+github\.com/bharathvbcr/gusset[[:space:]]*=>[[:space:]]*\.\./ffi/gusset([[:space:]]|$)' "$GO_MOD"; then
  fail "$GO_MOD must replace github.com/bharathvbcr/gusset => ../ffi/gusset"
fi

# 4. Verify Cargo.toml dependents point at ../ffi/gusset/crates/gusset with matching version.
for manifest in "$ENGINE_TOML" "$CAPI_TOML"; do
  dep_line="$(grep -E '^[[:space:]]*gusset[[:space:]]*=' "$manifest" | head -n1 || true)"
  [ -n "$dep_line" ] || fail "$manifest must declare a gusset dependency"
  case "$dep_line" in
    *'path = "../ffi/gusset/crates/gusset"'*) ;;
    *) fail "$manifest gusset dependency must point to ../ffi/gusset/crates/gusset: $dep_line" ;;
  esac
  cargo_ver="$(printf '%s\n' "$dep_line" | sed -nE 's/.*version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p')"
  if [ "$cargo_ver" != "$crate_ver" ]; then
    fail "gusset version mismatch: $GUSSET_TOML is $crate_ver, but $manifest declares version '${cargo_ver:-<missing>}'"
  fi
done

# 5. Verify Cargo.lock gusset package version matches and comes from the workspace (no external source).
lock_ver="$(awk '
  /^\[\[package\]\]/ { in_pkg = 0 }
  /^name = "gusset"$/ { in_pkg = 1; next }
  in_pkg && /^version = / { gsub(/"/, "", $3); print $3; exit }
' "$CARGO_LOCK")"
[ -n "$lock_ver" ] || fail "could not find gusset package version in $CARGO_LOCK"
if [ "$lock_ver" != "$crate_ver" ]; then
  fail "gusset version mismatch: $GUSSET_TOML is $crate_ver, but $CARGO_LOCK locks $lock_ver"
fi

lock_src="$(awk '
  /^\[\[package\]\]/ { in_pkg = 0 }
  /^name = "gusset"$/ { in_pkg = 1; next }
  in_pkg && /^source = / { gsub(/"/, "", $3); print $3; exit }
' "$CARGO_LOCK")"
if [ -n "$lock_src" ]; then
  fail "$CARGO_LOCK gusset package must be a workspace member without external source (found $lock_src)"
fi

echo "gusset parity ok: ffi/gusset=$crate_ver Cargo.toml=$crate_ver Cargo.lock=$lock_ver go.mod=$go_tag"
