#!/usr/bin/env bash
# Preflight for workspace layout, path dependencies, and Cargo resolution.
#
# ojas pins tessl and gusset as Git revisions in [workspace.dependencies]
# (Cargo.toml), so a single-repository clone or linked git worktree builds
# standalone without sibling checkouts. If any tracked manifest declares a
# path dependency (internal workspace members, or an optional external path),
# this script verifies every path resolves and then checks that Cargo resolves
# the locked workspace graph cleanly.
#
# Invoke: ./scripts/check_siblings.sh
# Exits non-zero on the first hard failure. Nothing here is skippable: a check
# that cannot run must not report what a check that ran and passed reports.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

# ---------------------------------------------------------------------------
# 1. Checkout kind: primary checkout and linked git worktrees are both
#    supported now that tessl and gusset are pinned Git dependencies and
#    [patch.crates-io] maps ojas-core and ojas-io to the active checkout.
# ---------------------------------------------------------------------------
echo "==> checkout kind"
if [ -f .git ]; then
  echo "linked git worktree: $ROOT"
else
  echo "primary checkout: $ROOT"
fi

# ---------------------------------------------------------------------------
# 2. Every path dependency in every tracked manifest resolves to a real crate.
#
# Reported in full rather than stopping at the first, so a broken path is
# diagnosed completely.
# ---------------------------------------------------------------------------
echo "==> path dependencies resolve"
missing=0
checked=0
external=0
siblings=""

# Tracked files only, which is what CI checks out.
manifests="$(git ls-files '*Cargo.toml' 2>/dev/null || true)"
[ -n "$manifests" ] || fail "\`git ls-files '*Cargo.toml'\` returned nothing. Either this is not a git
       checkout or no manifest is tracked; both mean this check cannot see what
       it is meant to check. Fix that rather than ignoring it."

# Read on fd 3, one line per manifest, rather than `for manifest in $manifests`,
# so manifest paths containing spaces are read whole.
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
    echo "  ok       $manifest -> $raw"
    # Record the owning repository root of anything outside this workspace, so
    # step 3 can report its state when external path dependencies are present.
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
if [ "$external" -eq 0 ]; then
  echo "$checked in-tree path dependencies resolve (standalone checkout; no external sibling paths)"
else
  echo "$checked path dependencies resolve, $external of them leaving this repository"
fi

# ---------------------------------------------------------------------------
# 3. If any external sibling path dependencies exist, report their git state.
# ---------------------------------------------------------------------------
if [ -n "$siblings" ]; then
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
fi

# ---------------------------------------------------------------------------
# 4. The authoritative check: cargo itself resolves the graph.
#
# --locked because the promise is about the committed lockfile; --offline so a
# network failure cannot be read as a layout failure (run `cargo fetch --locked`
# first on a fresh machine).
# ---------------------------------------------------------------------------
echo "==> cargo resolves the workspace (--locked --offline)"
if ! err="$(cargo metadata --locked --offline --format-version 1 2>&1 >/dev/null)"; then
  echo "$err" >&2
  fail "cargo cannot resolve this workspace. The layout checks above passed, so
       this is a manifest or lockfile problem (or a cold cache: run
       \`cargo fetch --locked\` first)."
fi
echo "resolved"

echo "==> siblings ok"
