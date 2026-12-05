#!/usr/bin/env bash
# The two gates behind the counted device-skip mechanism
# (ojas-test-support/src/skip.rs).
#
# A device test that cannot run still reports `ok` to libtest. So it prints one
# line carrying `OJAS-SKIP:`, straight to the real stderr (libtest's capture would
# discard it), and CI counts those lines against scripts/skip_counts.txt.
#
#   check_skips.sh guard
#       Fails on any read of OJAS_ALLOW_NO_GPU, or any `const ALLOW_NO_GPU`, in tracked
#       Rust source outside skip.rs and the allowlist below. A second copy of the rule
#       is how `=0` and an empty value came to skip.
#   check_skips.sh count PROFILE LOG
#       Counts `OJAS-SKIP:` occurrences in LOG (a `cargo test ... 2>&1 | tee LOG`; the
#       token goes to stderr, so 2>&1 is required), prints every line holding it, and
#       compares the count with PROFILE's row in scripts/skip_counts.txt. Fails on a
#       mismatch either way, an unknown profile, an unreadable log, or a log with no
#       `test result:` line (an empty log must not count 0 and pass). A change that adds
#       or removes a skip must change skip_counts.txt in the same commit.
#
# The count is of occurrences, not of anchored lines: under --test-threads=1 the write
# can land mid-line after libtest's `test x ... `.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
COUNTS="$ROOT/scripts/skip_counts.txt"
TOKEN='OJAS-SKIP:'

# Files that may read OJAS_ALLOW_NO_GPU themselves. Each has a reason.
#   skip.rs                                    the one owner of the rule
#   ojas-qwen35/tests/gpu_tape_provider.rs     held by ft-34504bfc C7; every Metal test in it is
#                                              #[ignore], so no counted run reaches its rule
#   ojas-cluster/examples/emeans_bench.rs      an example, not a test
ALLOWLIST='ojas-test-support/src/skip.rs
ojas-qwen35/tests/gpu_tape_provider.rs
ojas-cluster/examples/emeans_bench.rs'

die() { echo "check_skips: $*" >&2; exit 1; }

guard() {
  cd "$ROOT"
  # Whole-file scans of tracked Rust, so a call split across lines is caught. A file is flagged
  # for (1) the exact string literal "OJAS_ALLOW_NO_GPU" (a std::env::var, an imported `var`, or
  # a const under any other name all carry it), or (2) an env read whose argument is the
  # const: `env::var(ALLOW_NO_GPU)`, `var_os(skip::ALLOW_NO_GPU)`.
  local hits
  hits=$(git ls-files -z -- '*.rs' | xargs -0 perl -0777 -ne 'print "$ARGV: reads OJAS_ALLOW_NO_GPU\n" if /"OJAS_ALLOW_NO_GPU"|\bvar(?:_os)?\s*\(\s*[\w:]*ALLOW_NO_GPU\b/') || die "the guard scan failed"
  local bad="" line file
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    file="${line%%:*}"
    if ! printf '%s\n' "$ALLOWLIST" | grep -qxF -- "$file"; then
      bad="$bad$line"$'\n'
    fi
  done <<<"$hits"
  if [ -n "$bad" ]; then
    printf '%s' "$bad" >&2
    die "OJAS_ALLOW_NO_GPU is read outside ojas-test-support/src/skip.rs; use ojas_test_support::skip::open_or_skip"
  fi
  echo "check_skips: OJAS_ALLOW_NO_GPU is read only by skip.rs and the allowlist"
}

count() {
  local profile="${1:-}" log="${2:-}"
  [ -n "$profile" ] && [ -n "$log" ] || die "usage: check_skips.sh count PROFILE LOG"
  [ -r "$COUNTS" ] || die "cannot read $COUNTS"
  [ -r "$log" ] && [ -f "$log" ] || die "cannot read log $log"
  local rows expected
  rows=$(awk -v p="$profile" '$0 !~ /^[[:space:]]*(#|$)/ && $1 == p { print $2 }' "$COUNTS")
  [ -n "$rows" ] || die "unknown profile '$profile' (no row in $COUNTS)"
  [ "$(printf '%s\n' "$rows" | wc -l | tr -d ' ')" = 1 ] || die "profile '$profile' has more than one row in $COUNTS"
  expected="$rows"
  case "$expected" in '' | *[!0-9]*) die "profile '$profile' has a non-numeric count '$expected' in $COUNTS" ;; esac
  grep -q 'test result:' "$log" || die "$log has no 'test result:' line; the run did not finish, so the skips were not counted"
  local actual
  actual=$( (grep -o -F -- "$TOKEN" "$log" || true) | wc -l | tr -d ' ')
  if [ "$actual" -gt 0 ]; then
    grep -n -F -- "$TOKEN" "$log" || true
  fi
  if [ "$actual" != "$expected" ]; then
    die "profile $profile: $actual $TOKEN line(s), expected $expected. A commit that adds or removes a skip must change scripts/skip_counts.txt in the same commit"
  fi
  echo "check_skips: profile $profile: $actual $TOKEN line(s), as expected"
}

case "${1:-}" in
  guard) guard ;;
  count) shift; count "$@" ;;
  *) die "usage: check_skips.sh guard | count PROFILE LOG" ;;
esac
