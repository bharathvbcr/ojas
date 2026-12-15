#!/usr/bin/env bash
# Preflight for workspace path dependencies and layout hygiene.
#
# ojas stands alone: every member manifest declares only in-tree path
# dependencies (with explicit crates.io versions for publishable crates) and
# depends on external crates such as `gusset` by version from crates.io (or
# via a local gitignored `.cargo/config.local.toml` `[patch.crates-io]`
# override during multi-repo development).
#
# Because no member path-depends on an external sibling repository, ojas builds
# cleanly from standalone checkouts and linked git worktrees alike. This script
# enforces that invariant:
#   1. Reports checkout kind (primary checkout or linked git worktree).
#   2. Verifies every `path = "..."` dependency resolves to an existing crate
#      AND stays inside this repository (zero out-of-tree path dependencies).
#   3. Verifies `cargo metadata --locked --offline` resolves the workspace.
#
# Invoke: ./scripts/check_siblings.sh
# Exits non-zero on the first hard failure.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

# ---------------------------------------------------------------------------
# 1. Report checkout kind. Both primary checkouts and linked git worktrees
#    are supported now that ojas has zero out-of-tree path dependencies.
# ---------------------------------------------------------------------------
echo "==> checkout kind"
if [ -f .git ]; then
  echo "linked git worktree: $ROOT"
else
  echo "primary checkout: $ROOT"
fi

# ---------------------------------------------------------------------------
# 2. Every path dependency in every tracked member manifest resolves to a real
#    in-tree crate and does NOT leave this repository.
# ---------------------------------------------------------------------------
echo "==> path dependencies resolve (in-tree only)"
missing=0
checked=0
external=0

manifests="$(git ls-files '*Cargo.toml' 2>/dev/null || true)"
[ -n "$manifests" ] || fail "\`git ls-files '*Cargo.toml'\` returned nothing. Either this is not a git
       checkout or no manifest is tracked; both mean this check cannot see what
       it is meant to check. Fix that rather than ignoring it."

while IFS= read -r manifest <&3; do
  [ -n "$manifest" ] || continue
  [ -f "$manifest" ] || continue
  dir="$(dirname "$manifest")"
  # Only `path = "..."` entries that leave the member directory; a path with no
  # `..` is internal (a sub-crate or a test target) and cannot be a sibling.
  while IFS= read -r raw; do
    [ -n "$raw" ] || continue
    case "$raw" in *..*) ;; *) continue ;; esac
    target="$(cd "$dir" 2>/dev/null && cd "$raw" 2>/dev/null && pwd || true)"
    checked=$((checked + 1))
    if [ -z "$target" ] || [ ! -f "$target/Cargo.toml" ]; then
      echo "  MISSING  $manifest -> $raw" >&2
      missing=$((missing + 1))
      continue
    fi
    case "$target" in
      "$ROOT"/*|"$ROOT")
        echo "  ok       $manifest -> $raw"
        ;;
      *)
        echo "  EXTERNAL $manifest -> $raw ($target)" >&2
        external=$((external + 1))
        ;;
    esac
  done <<EOF_PATHS
$(grep -oE "path[[:space:]]*=[[:space:]]*['\"][^'\"]+['\"]" "$manifest" 2>/dev/null | sed -E "s/.*['\"]([^'\"]+)['\"].*/\1/" || true)
EOF_PATHS
done 3<<EOF_MANIFESTS
$manifests
EOF_MANIFESTS

if [ "$checked" -eq 0 ]; then
  fail "parsed 0 relative path dependencies across tracked manifests. The parser
       may have stopped matching them; fix the parser rather than ignoring this."
fi
[ "$missing" -eq 0 ] || fail "$missing of $checked path dependencies do not resolve (see above)"
[ "$external" -eq 0 ] || fail "$external of $checked path dependencies leave this repository (see above).
       Publishable ojas crates must not declare out-of-tree path dependencies;
       declare a crates.io version instead and use .cargo/config.local.toml for
       local multi-repo patching."
echo "$checked path dependencies resolve, 0 leaving this repository"

# ---------------------------------------------------------------------------
# 3. The authoritative check: cargo itself resolves the graph.
# ---------------------------------------------------------------------------
echo "==> cargo resolves the workspace (--locked --offline)"
if ! err="$(cargo metadata --locked --offline --format-version 1 2>&1 >/dev/null)"; then
  echo "$err" >&2
  fail "cargo cannot resolve this workspace. The layout checks above passed, so
       this is a manifest or lockfile problem."
fi
echo "resolved"

echo "==> siblings ok"
