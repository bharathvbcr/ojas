#!/usr/bin/env bash
# Idempotent bootstrapper for the optional sibling repositories required by
# siblings/Cargo.toml (ojas-metal, ojas-qwen35, ojas-cluster, ojas-capi,
# ojas-gusset-engine) and go/:
#
#   ../tessl               (github.com/bharathvbcr/tessl)
#   ../../devtools/gusset  (github.com/bharathvbcr/gusset)
#
# Pinned commit refs are read from scripts/siblings.env and may be overridden
# via TESSL_REPO, TESSL_REF, GUSSET_REPO, GUSSET_REF.
#
# Invoke:
#   ./scripts/bootstrap_siblings.sh [--check] [--no-verify]
#
# Options:
#   --check      Verify that both sibling checkouts exist and are at the pinned
#                commits without cloning, fetching, or checking out.
#   --no-verify  Skip the trailing ./scripts/check_siblings.sh --siblings check.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PINS_FILE="$ROOT/scripts/siblings.env"

CHECK_ONLY=0
RUN_VERIFY=1

while [ "$#" -gt 0 ]; do
  case "$1" in
    --check)
      CHECK_ONLY=1
      ;;
    --no-verify)
      RUN_VERIFY=0
      ;;
    -h|--help)
      sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument '$1' (expected --check or --no-verify)" >&2
      exit 64
      ;;
  esac
  shift
done

if [ ! -r "$PINS_FILE" ]; then
  echo "ERROR: missing sibling pin file: $PINS_FILE" >&2
  exit 1
fi

# Preserve any caller-supplied overrides before sourcing defaults.
ORIG_TESSL_REPO="${TESSL_REPO-}"
ORIG_TESSL_REF="${TESSL_REF-}"
ORIG_GUSSET_REPO="${GUSSET_REPO-}"
ORIG_GUSSET_REF="${GUSSET_REF-}"

# shellcheck source=scripts/siblings.env
. "$PINS_FILE"

TESSL_REPO="${ORIG_TESSL_REPO:-$TESSL_REPO}"
TESSL_REF="${ORIG_TESSL_REF:-$TESSL_REF}"
GUSSET_REPO="${ORIG_GUSSET_REPO:-$GUSSET_REPO}"
GUSSET_REF="${ORIG_GUSSET_REF:-$GUSSET_REF}"

PARENT_DIR="$(dirname "$ROOT")"
GRANDPARENT_DIR="$(dirname "$PARENT_DIR")"
TESSL_DIR="$PARENT_DIR/tessl"
GUSSET_DIR="$GRANDPARENT_DIR/devtools/gusset"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

resolve_commit() {
  local repo="$1" ref="$2"
  git -C "$repo" rev-parse --verify "${ref}^{commit}" 2>/dev/null || true
}

sync_repo() {
  local name="$1" url="$2" ref="$3" dest="$4"
  echo "==> $name ($dest)"

  if [ "$CHECK_ONLY" -eq 1 ]; then
    [ -d "$dest/.git" ] || [ -f "$dest/.git" ] || fail "$name is missing at $dest (run ./scripts/bootstrap_siblings.sh)"
    local head want
    head="$(git -C "$dest" rev-parse HEAD 2>/dev/null || true)"
    want="$(resolve_commit "$dest" "$ref")"
    if [ -z "$want" ] || [ "$head" != "$want" ]; then
      fail "$name at $dest is at ${head:-unknown}, expected $ref (run ./scripts/bootstrap_siblings.sh)"
    fi
    echo "  ok (pinned at ${head:0:12})"
    return 0
  fi

  if [ ! -e "$dest" ]; then
    mkdir -p "$(dirname "$dest")"
    echo "  cloning $url -> $dest"
    git clone "$url" "$dest"
  elif [ ! -d "$dest/.git" ] && [ ! -f "$dest/.git" ]; then
    fail "$dest exists but is not a git repository"
  fi

  local head want dirty
  head="$(git -C "$dest" rev-parse HEAD 2>/dev/null || true)"
  want="$(resolve_commit "$dest" "$ref")"
  dirty="$(git -C "$dest" status --porcelain 2>/dev/null || true)"

  if [ -n "$want" ] && [ "$head" = "$want" ]; then
    if [ -n "$dirty" ]; then
      echo "  ok (already at ${head:0:12}, with local uncommitted changes)"
    else
      echo "  ok (already at ${head:0:12})"
    fi
    return 0
  fi

  if [ -n "$dirty" ]; then
    fail "$name at $dest has uncommitted changes and is not at $ref; commit or stash them before bootstrapping"
  fi

  if [ -z "$want" ]; then
    echo "  fetching $ref from $url"
    git -C "$dest" fetch "$url" "$ref" || git -C "$dest" fetch origin
    want="$(resolve_commit "$dest" "$ref")"
    if [ -z "$want" ]; then
      want="$(resolve_commit "$dest" "FETCH_HEAD")"
    fi
    [ -n "$want" ] || fail "could not resolve ref '$ref' in $name ($url)"
  fi

  echo "  checking out ${want:0:12} ($ref)"
  git -C "$dest" checkout --detach "$want"
}

sync_repo "tessl" "$TESSL_REPO" "$TESSL_REF" "$TESSL_DIR"
sync_repo "gusset" "$GUSSET_REPO" "$GUSSET_REF" "$GUSSET_DIR"

if [ "$RUN_VERIFY" -eq 1 ]; then
  echo "==> verifying sibling workspace layout"
  "$ROOT/scripts/check_siblings.sh" --siblings
fi

echo "==> bootstrap complete"
