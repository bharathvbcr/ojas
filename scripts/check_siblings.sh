#!/usr/bin/env bash
# Preflight for path dependencies and workspace resolution.
#
# ojas builds standalone from a single clone or a linked git worktree: external
# dependencies (`tessl` on macOS, `gusset` for C/Go FFI) resolve from pinned
# remote/registry sources rather than fixed sibling checkout paths.
#
# This script verifies:
#   1. Checkout kind (primary checkout or linked git worktree — both are supported).
#   2. Every `path = "..."` dependency declared in any tracked Cargo.toml resolves
#      to an existing crate manifest. Any optional external path dependency (for
#      example during local multi-repo development) is checked and its git state
#      is reported loudly.
#   3. `cargo metadata --locked --offline` resolves the workspace graph cleanly.
#
# Invoke: ./scripts/check_siblings.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

# ---------------------------------------------------------------------------
# 1. Report checkout kind. Both primary checkouts and linked git worktrees
#    are supported now that ojas has no fixed sibling path cycle.
# ---------------------------------------------------------------------------
echo "==> checkout kind"
if [ -f .git ]; then
  echo "linked git worktree: $ROOT"
else
  echo "primary checkout: $ROOT"
fi

# ---------------------------------------------------------------------------
# 2. Every path dependency in every tracked manifest resolves to a real crate.
# ---------------------------------------------------------------------------
echo "==> path dependencies resolve"
missing=0
checked=0
external=0
siblings=""

manifests="$(git ls-files '*Cargo.toml' 2>/dev/null || true)"
[ -n "$manifests" ] || fail "\`git ls-files '*Cargo.toml'\` returned nothing. Either this is not a git
       checkout or no manifest is tracked; both mean this check cannot see what
       it is meant to check. Fix that rather than ignoring it."

while IFS= read -r manifest <&3; do
  [ -n "$manifest" ] || continue
  [ -f "$manifest" ] || continue
  dir="$(dirname "$manifest")"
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
    echo "  ok       $manifest -> $raw"
    case "$target" in
      "$ROOT"/*|"$ROOT") ;;
      *)
        external=$((external + 1))
        repo="$(git -C "$target" rev-parse --show-toplevel 2>/dev/null || true)"
        [ -n "$repo" ] && siblings="$siblings$repo
"
        ;;
    esac
  done <<EOF_PATHS
$(grep -oE "path[[:space:]]*=[[:space:]]*['\"][^'\"]+['\"]" "$manifest" 2>/dev/null | sed -E "s/.*['\"]([^'\"]+)['\"].*/\1/" || true)
EOF_PATHS
done 3<<EOF_MANIFESTS
$manifests
EOF_MANIFESTS

[ "$missing" -eq 0 ] || fail "$missing of $checked path dependencies do not resolve (see above)"
echo "$checked path dependencies resolve, $external of them leaving this repository"

# ---------------------------------------------------------------------------
# 3. If any external sibling path dependencies exist (e.g., local override),
#    report their git state so dirty/branched checkouts are visible.
# ---------------------------------------------------------------------------
if [ "$external" -gt 0 ]; then
  echo "==> sibling checkout state"
  printf '%s' "$siblings" | sort -u | while IFS= read -r repo; do
    [ -n "$repo" ] || continue
    branch="$(git -C "$repo" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
    head="$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo '?')"
    dirty="$(git -C "$repo" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
    ahead="$(git -C "$repo" rev-list --count origin/main..HEAD 2>/dev/null || echo '?')"
    echo "  $repo"
    echo "    branch $branch at $head; $dirty uncommitted path(s); $ahead commit(s) not on origin/main"
    if [ "$branch" != "main" ] || [ "$dirty" != "0" ] || { [ "$ahead" != "0" ] && [ "$ahead" != "?" ]; }; then
      echo "    NOTE: this checkout does not match what it publishes. Cite origin/main," >&2
      echo "          or a commit, for any claim about this repository." >&2
    fi
  done
else
  echo "==> standalone workspace (no external sibling path dependencies)"
fi

# ---------------------------------------------------------------------------
# 4. The authoritative check: cargo itself resolves the graph.
# ---------------------------------------------------------------------------
echo "==> cargo resolves the workspace (--locked --offline)"
if ! err="$(cargo metadata --locked --offline --format-version 1 2>&1 >/dev/null)"; then
  echo "$err" >&2
  fail "cargo cannot resolve this workspace. The layout checks above passed, so
       this is a manifest or lockfile problem (or a missing cache entry for
       --offline; run \`cargo fetch --locked\` first)."
fi
echo "resolved"

echo "==> siblings ok"
