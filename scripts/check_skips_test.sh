#!/usr/bin/env bash
# Self-test for check_skips.sh. Builds a throwaway git repo and checks the count gate
# (equal; one more; one fewer; the token mid-line; an unknown profile; a missing log; a log
# with no `test result:` line) and the guard (a stray reader is flagged; allowlisted files
# and skip.rs are not). Offline, no build.
# Invoke: ./scripts/check_skips_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
repo="$tmp/work tree"
mkdir -p "$repo/scripts" "$repo/ojas-test-support/src" "$repo/ojas-qwen35/tests" "$repo/ojas-cluster/examples" "$repo/other/src"
cp "$HERE/check_skips.sh" "$repo/scripts/"
printf 'linux 0\ndarwin-gpu 2\n' >"$repo/scripts/skip_counts.txt"

printf 'pub const ALLOW_NO_GPU: &str = "OJAS_ALLOW_NO_GPU";\nfn f() { std::env::var("OJAS_ALLOW_NO_GPU"); }\n' >"$repo/ojas-test-support/src/skip.rs"
printf 'fn f() { std::env::var_os("OJAS_ALLOW_NO_GPU"); }\n' >"$repo/ojas-qwen35/tests/gpu_tape_provider.rs"
printf 'fn f() { std::env::var("OJAS_ALLOW_NO_GPU"); }\n' >"$repo/ojas-cluster/examples/emeans_bench.rs"
printf '//! A comment naming OJAS_ALLOW_NO_GPU is not a read.\nuse ojas_test_support::skip::ALLOW_NO_GPU;\nfn f() {}\n' >"$repo/other/src/lib.rs"

cd "$repo"
git init -q
git config user.email t@example.invalid
git config user.name t
git add -A
git commit -qm base

fail() { echo "check_skips_test: FAIL: $1" >&2; exit 1; }
S=./scripts/check_skips.sh

# guard
$S guard >/dev/null 2>&1 || fail "clean tree was flagged by the guard"
for body in \
  'fn f() { std::env::var("OJAS_ALLOW_NO_GPU"); }' \
  'fn f() { std::env::var_os("OJAS_ALLOW_NO_GPU").is_some(); }' \
  'use std::env::var; fn f() { var("OJAS_ALLOW_NO_GPU"); }' \
  'const SKIP_VAR: &str = "OJAS_ALLOW_NO_GPU";' \
  'fn f() { std::env::var(ALLOW_NO_GPU); }' \
  'fn f() { std::env::var_os(skip::ALLOW_NO_GPU); }' \
  $'fn f() {\n    std::env::var(\n        ALLOW_NO_GPU,\n    );\n}' \
  $'fn f() {\n    std::env::var_os(\n        "OJAS_ALLOW_NO_GPU",\n    );\n}'; do
  printf '%s\n' "$body" >other/src/stray.rs
  git add -A
  out=$($S guard 2>&1) && fail "stray reader was accepted: $body"
  case "$out" in *"other/src/stray.rs"*) ;; *) fail "guard output did not name the stray file: $out" ;; esac
  git rm -q -f other/src/stray.rs
done
$S guard >/dev/null 2>&1 || fail "guard still failing after the stray file was removed"

# count
ok_log="$tmp/ok.log"
printf 'running 1 test\ntest a ... ok\ntest result: ok. 1 passed\n' >"$ok_log"
$S count linux "$ok_log" >/dev/null 2>&1 || fail "zero lines against 0 was rejected"

two="$tmp/two.log"
printf 'test a ... OJAS-SKIP: [metal] x: y\nok\nOJAS-SKIP: [wgpu] z: w\ntest result: ok. 2 passed\n' >"$two"
$S count darwin-gpu "$two" >/dev/null 2>&1 || fail "two lines against 2 (one mid-line) was rejected"
out=$($S count darwin-gpu "$two" 2>&1)
case "$out" in *"[metal] x: y"*"[wgpu] z: w"*) ;; *) fail "the skip lines were not printed: $out" ;; esac

$S count linux "$two" >/dev/null 2>&1 && fail "two lines against 0 (one more) was accepted"
one="$tmp/one.log"
printf 'OJAS-SKIP: [metal] x: y\ntest result: ok. 1 passed\n' >"$one"
$S count darwin-gpu "$one" >/dev/null 2>&1 && fail "one line against 2 (one fewer) was accepted"
out=$($S count darwin-gpu "$one" 2>&1) || true
case "$out" in *skip_counts.txt*) ;; *) fail "the mismatch message does not name skip_counts.txt: $out" ;; esac
two_on_one="$tmp/dup.log"
printf 'OJAS-SKIP: OJAS-SKIP: a\ntest result: ok.\n' >"$two_on_one"
$S count darwin-gpu "$two_on_one" >/dev/null 2>&1 || fail "two tokens on one line were not counted as two"

$S count nosuch "$ok_log" >/dev/null 2>&1 && fail "unknown profile was accepted"
$S count linux "$tmp/missing.log" >/dev/null 2>&1 && fail "missing log was accepted"
empty="$tmp/empty.log"
: >"$empty"
$S count linux "$empty" >/dev/null 2>&1 && fail "empty log counted 0 and passed"
nores="$tmp/nores.log"
printf 'test a ... ok\n' >"$nores"
$S count linux "$nores" >/dev/null 2>&1 && fail "log with no 'test result:' line was accepted"
$S bogus >/dev/null 2>&1 && fail "unknown subcommand was accepted"

echo "check_skips_test: ok"
