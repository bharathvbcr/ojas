#!/usr/bin/env bash
# Self-test for check_siblings.sh. Builds throwaway git repos and checks that
# the guard passes when the layout is sound (including standalone checkouts and
# linked git worktrees) and fails, with the right cause named, when a path
# dependency is missing or no manifests are tracked. Offline, no cargo — the
# script's own cargo step is reached only in the passing cases, where it is
# expected to fail harmlessly on a fixture with no lockfile, so every case here
# asserts on the layout stages.
#
# Invoke: ./scripts/check_siblings_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

pass=0
fail=0

# Lay out a fixture repository. $1 is its path; the caller writes manifests.
fixture() {
  local repo="$1"
  mkdir -p "$repo/scripts"
  cp "$HERE/check_siblings.sh" "$repo/scripts/"
  git -C "$repo" init -q
  git -C "$repo" config user.email t@t
  git -C "$repo" config user.name t
}

# Run the script in $1 and assert its layout verdict. $2 is "ok" when the
# layout stages must all pass, otherwise the text that must appear on stderr.
check() {
  local repo="$1" want="$2" name="$3" out rc
  git -C "$repo" add -A >/dev/null 2>&1 || true
  set +e
  out="$("$repo/scripts/check_siblings.sh" 2>&1)"
  rc=$?
  set -e
  if [ "$want" = "ok" ]; then
    # The layout stages must have passed (reached the cargo metadata stage).
    # The cargo stage itself is allowed to fail on these lockfile-less fixtures.
    if printf '%s' "$out" | grep -q 'cargo resolves the workspace'; then
      echo "  PASS  $name"
      pass=$((pass + 1))
    else
      echo "  FAIL  $name — layout stages did not pass (rc=$rc)"
      printf '%s\n' "$out" | sed 's/^/        /'
      fail=$((fail + 1))
    fi
    return
  fi
  if [ "$rc" -eq 0 ]; then
    echo "  FAIL  $name — expected a non-zero exit, got 0"
    printf '%s\n' "$out" | sed 's/^/        /'
    fail=$((fail + 1))
  elif printf '%s' "$out" | grep -q "$want"; then
    echo "  PASS  $name"
    pass=$((pass + 1))
  else
    echo "  FAIL  $name — exited $rc but did not say: $want"
    printf '%s\n' "$out" | sed 's/^/        /'
    fail=$((fail + 1))
  fi
}

echo "==> check_siblings.sh self-test"

# 1. A sound layout with an external sibling and a path containing a space.
sound="$tmp/sound tree/repo"
mkdir -p "$tmp/sound tree/sibling"
fixture "$sound"
printf '%s\n' '[workspace]' 'members = ["a"]' > "$sound/Cargo.toml"
mkdir -p "$sound/a"
printf '%s\n' '[package]' 'name = "a"' '[dependencies]' \
  'ext = { path = "../../sibling" }' 'loc = { path = "../b" }' > "$sound/a/Cargo.toml"
mkdir -p "$sound/b"
printf '%s\n' '[package]' 'name = "b"' > "$sound/b/Cargo.toml"
printf '%s\n' '[package]' 'name = "sibling"' > "$tmp/sound tree/sibling/Cargo.toml"
check "$sound" ok "sound layout with sibling, and a path containing a space"

# 2. A dependency that leaves the repository and does not resolve. Must name
#    the manifest and the path, not merely fail.
gone="$tmp/gone"
fixture "$gone"
printf '%s\n' '[workspace]' 'members = ["a"]' > "$gone/Cargo.toml"
mkdir -p "$gone/a"
printf '%s\n' '[package]' 'name = "a"' '[dependencies]' \
  'ext = { path = "../../nowhere" }' > "$gone/a/Cargo.toml"
check "$gone" 'MISSING  a/Cargo.toml -> ../../nowhere' "an unresolvable sibling is named"

# 3. Single-quoted TOML must be parsed (`path = '...'` is as valid as `path = "..."`).
quoted="$tmp/quoted"
fixture "$quoted"
printf '%s\n' '[workspace]' 'members = ["a"]' > "$quoted/Cargo.toml"
mkdir -p "$quoted/a"
printf '%s\n' '[package]' 'name = "a"' '[dependencies]' \
  "ext = { path = '../../nowhere-quoted' }" > "$quoted/a/Cargo.toml"
check "$quoted" 'MISSING  a/Cargo.toml -> ../../nowhere-quoted' \
  "single-quoted TOML is parsed, not skipped"

# 4. A standalone checkout whose only `..` dependencies stay inside the
#    repository must pass layout checks (tessl and gusset are pinned Git deps).
standalone="$tmp/standalone"
fixture "$standalone"
printf '%s\n' '[workspace]' 'members = ["a","b"]' > "$standalone/Cargo.toml"
mkdir -p "$standalone/a" "$standalone/b"
printf '%s\n' '[package]' 'name = "a"' '[dependencies]' \
  'loc = { path = "../b" }' > "$standalone/a/Cargo.toml"
printf '%s\n' '[package]' 'name = "b"' > "$standalone/b/Cargo.toml"
check "$standalone" ok "standalone checkout with only in-tree deps passes layout"

# 5. A manifest below the first level must be read.
deep="$tmp/deep"
fixture "$deep"
printf '%s\n' '[workspace]' > "$deep/Cargo.toml"
mkdir -p "$deep/nested/crate"
printf '%s\n' '[package]' 'name = "deep"' '[dependencies]' \
  'ext = { path = "../../../nowhere-deep" }' > "$deep/nested/crate/Cargo.toml"
check "$deep" 'nested/crate/Cargo.toml' "a manifest two levels down is read"

# 6. No tracked manifest at all: the check cannot see what it is for.
empty="$tmp/empty"
fixture "$empty"
printf '%s\n' 'placeholder' > "$empty/README"
check "$empty" 'returned nothing' "no tracked manifest fails closed"

# 7. A linked git worktree is supported and passes the layout stages.
wt_base="$tmp/wtbase"
fixture "$wt_base"
printf '%s\n' '[workspace]' 'members = ["a","b"]' > "$wt_base/Cargo.toml"
mkdir -p "$wt_base/a" "$wt_base/b"
printf '%s\n' '[package]' 'name = "a"' '[dependencies]' \
  'loc = { path = "../b" }' > "$wt_base/a/Cargo.toml"
printf '%s\n' '[package]' 'name = "b"' > "$wt_base/b/Cargo.toml"
git -C "$wt_base" add -A >/dev/null 2>&1
git -C "$wt_base" commit -qm init
git -C "$wt_base" worktree add -q --detach "$tmp/wt" >/dev/null 2>&1
check "$tmp/wt" ok "a linked git worktree passes layout stages"
git -C "$wt_base" worktree remove --force "$tmp/wt" >/dev/null 2>&1 || true

# 8. A manifest whose path INSIDE the repository contains a space.
spacey="$tmp/spacey"
mkdir -p "$tmp/sibling-for-spacey"
fixture "$spacey"
printf '%s\n' '[workspace]' 'members = ["my crate"]' > "$spacey/Cargo.toml"
mkdir -p "$spacey/my crate"
printf '%s\n' '[package]' 'name = "mycrate"' '[dependencies]' \
  'ext = { path = "../../nowhere-spacey" }' > "$spacey/my crate/Cargo.toml"
check "$spacey" 'my crate/Cargo.toml' "a manifest path containing a space is read whole"

echo "==> $pass passed, $fail failed"
[ "$fail" -eq 0 ] || exit 1
