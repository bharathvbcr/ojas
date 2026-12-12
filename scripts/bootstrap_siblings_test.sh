#!/usr/bin/env bash
# Offline self-test for scripts/bootstrap_siblings.sh using throwaway local git
# repositories. Verifies fresh clone, idempotent re-run, pinned-commit update,
# --check mode, and dirty working tree refusal.
# Invoke: ./scripts/bootstrap_siblings_test.sh
set -euo pipefail

# Clear any caller-supplied sibling overrides (for example TESSL_REF/GUSSET_REF
# exported by CI workflows) so the test exercises its synthetic siblings.env.
unset TESSL_REPO TESSL_REF GUSSET_REPO GUSSET_REF

HERE="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

pass=0
fail=0

ok() {
  echo "  PASS  $1"
  pass=$((pass + 1))
}

bad() {
  echo "  FAIL  $1"
  fail=$((fail + 1))
}

make_upstream() {
  local dir="$1" pkg="$2"
  mkdir -p "$dir"
  git -C "$dir" init -q
  git -C "$dir" config user.email t@t
  git -C "$dir" config user.name t
  printf '[package]\nname = "%s"\nversion = "0.1.0"\nedition = "2021"\n' "$pkg" >"$dir/Cargo.toml"
  git -C "$dir" add -A
  git -C "$dir" commit -qm "v1"
}

echo "==> bootstrap_siblings.sh self-test"

# Build local upstream repos for tessl and gusset.
up_tessl="$tmp/upstreams/tessl"
up_gusset="$tmp/upstreams/gusset"
make_upstream "$up_tessl" "tessl"
t_rev1="$(git -C "$up_tessl" rev-parse HEAD)"
printf '\n# v2\n' >>"$up_tessl/Cargo.toml"
git -C "$up_tessl" commit -qam "v2"
t_rev2="$(git -C "$up_tessl" rev-parse HEAD)"

make_upstream "$up_gusset" "gusset-root"
mkdir -p "$up_gusset/crates/gusset"
printf '[package]\nname = "gusset"\nversion = "0.1.0"\nedition = "2021"\n' >"$up_gusset/crates/gusset/Cargo.toml"
git -C "$up_gusset" add -A
git -C "$up_gusset" commit -qm "v1-crate"
g_rev1="$(git -C "$up_gusset" rev-parse HEAD)"

# Fake ojas checkout at $tmp/work/research/ojas so ../tessl and ../../devtools/gusset resolve.
ojas="$tmp/work/research/ojas"
mkdir -p "$ojas/scripts"
cp "$HERE/bootstrap_siblings.sh" "$ojas/scripts/"
cat >"$ojas/scripts/siblings.env" <<EOF
TESSL_REPO="$up_tessl"
TESSL_REF="$t_rev1"
GUSSET_REPO="$up_gusset"
GUSSET_REF="$g_rev1"
EOF

# 1. --check fails before bootstrapping.
if "$ojas/scripts/bootstrap_siblings.sh" --check --no-verify >/dev/null 2>&1; then
  bad "1 --check before bootstrap should fail"
else
  ok "1 --check before bootstrap fails when siblings are absent"
fi

# 2. Fresh bootstrap clones both repos at pinned commits.
if "$ojas/scripts/bootstrap_siblings.sh" --no-verify >/dev/null 2>&1 \
  && [ "$(git -C "$tmp/work/research/tessl" rev-parse HEAD)" = "$t_rev1" ] \
  && [ "$(git -C "$tmp/work/devtools/gusset" rev-parse HEAD)" = "$g_rev1" ]; then
  ok "2 fresh bootstrap provisions tessl and gusset at pinned commits"
else
  bad "2 fresh bootstrap did not provision expected commits"
fi

# 3. --check passes after bootstrapping.
if "$ojas/scripts/bootstrap_siblings.sh" --check --no-verify >/dev/null 2>&1; then
  ok "3 --check passes when siblings match pins"
else
  bad "3 --check failed after bootstrap"
fi

# 4. Idempotent re-run succeeds and reports already at pinned commit.
out="$("$ojas/scripts/bootstrap_siblings.sh" --no-verify 2>&1)"
if printf '%s' "$out" | grep -q "already at ${t_rev1:0:12}"; then
  ok "4 idempotent re-run is a no-op at pinned commit"
else
  bad "4 idempotent re-run did not report already at pinned commit"
fi

# 5. Updating the pin advances a clean checkout to the new commit.
if TESSL_REF="$t_rev2" "$ojas/scripts/bootstrap_siblings.sh" --no-verify >/dev/null 2>&1 \
  && [ "$(git -C "$tmp/work/research/tessl" rev-parse HEAD)" = "$t_rev2" ]; then
  ok "5 updated pin advances clean sibling checkout"
else
  bad "5 updated pin did not advance clean sibling checkout"
fi

# 6. Dirty checkout refuses when asked to switch commits.
printf '# dirty\n' >>"$tmp/work/research/tessl/Cargo.toml"
set +e
dirty_out="$(TESSL_REF="$t_rev1" "$ojas/scripts/bootstrap_siblings.sh" --no-verify 2>&1)"
dirty_rc=$?
set -e
if [ "$dirty_rc" -ne 0 ] && printf '%s' "$dirty_out" | grep -q "uncommitted changes"; then
  ok "6 dirty sibling checkout refuses commit switch"
else
  bad "6 dirty sibling checkout did not refuse (rc=$dirty_rc)"
fi

echo "==> $pass passed, $fail failed"
[ "$fail" -eq 0 ] || exit 1
