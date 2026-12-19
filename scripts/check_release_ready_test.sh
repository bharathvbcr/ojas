#!/usr/bin/env bash
# Self-test for scripts/check_release_ready.sh: verifies both pass and
# fail-closed paths on a temporary git repository.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="$ROOT/scripts/check_release_ready.sh"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

make_repo() {
  local dir="$1"
  mkdir -p "$dir/crate-a"
  cat >"$dir/Cargo.toml" <<'EOF'
[workspace]
resolver = "2"
members = ["crate-a"]

[workspace.package]
version = "0.1.0"
edition = "2021"
EOF
  cat >"$dir/crate-a/Cargo.toml" <<'EOF'
[package]
name = "crate-a"
version.workspace = true
edition.workspace = true
EOF
  cat >"$dir/Cargo.lock" <<'EOF'
[[package]]
name = "crate-a"
version = "0.1.0"
EOF
  cat >"$dir/SECURITY.md" <<'EOF'
# Security Policy
Report vulnerabilities privately.
EOF
  cat >"$dir/CHANGELOG.md" <<'EOF'
# Changelog

## [Unreleased]

## [0.1.0] — 2026-12-13

### Added
- Initial release.

[Unreleased]: https://example.com/compare/v0.1.0...HEAD
[0.1.0]: https://example.com/releases/tag/v0.1.0
EOF
  git -C "$dir" init -q
  git -C "$dir" config user.email test@example.com
  git -C "$dir" config user.name test
  git -C "$dir" add -A
  git -C "$dir" commit -q -m init
}

expect_fail() {
  local label="$1"; shift
  local out
  if out="$("$@" 2>&1)"; then
    echo "FAIL ($label): expected non-zero exit, got 0 (output: $out)" >&2
    exit 1
  fi
}

# 1. Clean release-ready repo passes.
R1="$TMP/r1"
make_repo "$R1"
"$SCRIPT" --root "$R1" --tag v0.1.0 >/dev/null
body="$("$SCRIPT" --root "$R1" --extract-changelog 0.1.0)"
grep -q "Initial release." <<<"$body"

# 2. Dirty tree fails closed.
echo "dirty" >"$R1/untracked.txt"
expect_fail "dirty tree" "$SCRIPT" --root "$R1"
rm -f "$R1/untracked.txt"

# 3. Tag mismatch fails closed.
expect_fail "tag mismatch" "$SCRIPT" --root "$R1" --tag v0.2.0

# 4. Missing CHANGELOG section for target version fails closed.
R2="$TMP/r2"
make_repo "$R2"
sed -i 's/0\.1\.0/0.2.0/g' "$R2/Cargo.toml" "$R2/Cargo.lock"
git -C "$R2" commit -q -am bump
expect_fail "missing changelog version" "$SCRIPT" --root "$R2"

# 5. Draft marker DO-NOT-MERGE-BEFORE-AB: fails closed.
R3="$TMP/r3"
make_repo "$R3"
printf '\n- **DO-NOT-MERGE-BEFORE-AB: draft item**\n' >>"$R3/CHANGELOG.md"
git -C "$R3" commit -q -am draft-marker
expect_fail "DO-NOT-MERGE-BEFORE-AB marker" "$SCRIPT" --root "$R3"

# 6. Hardcoded member version (not version.workspace = true) fails closed.
R4="$TMP/r4"
make_repo "$R4"
sed -i 's/version\.workspace = true/version = "0.1.0"/' "$R4/crate-a/Cargo.toml"
git -C "$R4" commit -q -am hardcoded-version
expect_fail "hardcoded member version" "$SCRIPT" --root "$R4"

# 7. Missing SECURITY.md fails closed.
R5="$TMP/r5"
make_repo "$R5"
rm -f "$R5/SECURITY.md"
git -C "$R5" commit -q -am rm-security
expect_fail "missing SECURITY.md" "$SCRIPT" --root "$R5"

# 8. MIGRATION.md PR parity passes when all heading PRs appear in CHANGELOG.md.
R6="$TMP/r6"
make_repo "$R6"
cat >"$R6/MIGRATION.md" <<'EOF'
# Migration Guide

## Breaking API change (PR `#307`)

Details.
EOF
sed -i 's/- Initial release./- Initial release (PR `#307`)./' "$R6/CHANGELOG.md"
git -C "$R6" add -A
git -C "$R6" commit -q -m migration-parity-ok
"$SCRIPT" --root "$R6" --tag v0.1.0 >/dev/null

# 9. MIGRATION.md PR missing from CHANGELOG.md fails closed.
R7="$TMP/r7"
make_repo "$R7"
cat >"$R7/MIGRATION.md" <<'EOF'
# Migration Guide

## Missing breaking API change (PR `#307`)

Details.
EOF
git -C "$R7" add -A
git -C "$R7" commit -q -m migration-parity-missing
expect_fail "missing MIGRATION.md PR in CHANGELOG.md" "$SCRIPT" --root "$R7"

echo "check_release_ready_test: all 9 cases passed"
