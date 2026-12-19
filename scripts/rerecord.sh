#!/usr/bin/env bash
# Re-record docs/data/test-runs.json from one run at one clean commit (then run
# scripts/mkruns.sh on the log directory). Runs the full workspace suite, every workspace
# member on its own, and the Go suite, each into its own log, then checks that
# no tree moved or got dirty while it ran and that no device test skipped.
# Every step runs even if an earlier one failed (--no-fail-fast throughout);
# the script exits non-zero if any step did, or if a tree moved.
#
# Environment (all optional):
#   OJAS_TESSL_DIR        tessl checkout (default: ../tessl beside this checkout)
#   OJAS_GUSSET_DIR       gusset checkout (default: ../../devtools/gusset)
#   OJAS_RERECORD_LOGDIR  where the logs go (default: ${TMPDIR:-/tmp}/ojas-rerecord);
#                         it is emptied first. The logs are not committed.
# The run is long and heavy: on a shared Mac run it under the machine lock.
set -u
O=$(cd "$(dirname "$0")/.." && pwd)
T=${OJAS_TESSL_DIR:-$O/../tessl}
G=${OJAS_GUSSET_DIR:-$O/../../devtools/gusset}
L=${OJAS_RERECORD_LOGDIR:-${TMPDIR:-/tmp}/ojas-rerecord}
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2} GOMAXPROCS=${GOMAXPROCS:-4}
cd "$O" || exit 2

state() {
  for pair in "ojas:$O" "tessl:$T" "gusset:$G"; do
    r=${pair#*:}
    echo "${pair%%:*} $(git -C "$r" rev-parse HEAD) $(cd "$r" && pwd -P)"
    git -C "$r" status --porcelain --untracked-files=no
  done
}
before=$(state)
# Every tree must be clean, and none may change while the run goes.
for r in "$O" "$T" "$G"; do
  if [ -n "$(git -C "$r" status --porcelain --untracked-files=no)" ]; then
    echo "a tracked file is modified in $r; commit first:"
    git -C "$r" status --porcelain --untracked-files=no
    exit 5
  fi
done
# The log directory is emptied first, so refuse one that holds anything but a
# previous run (steps.txt marks one).
if [ -e "$L" ] && [ -n "$(ls -A "$L")" ] && [ ! -f "$L/steps.txt" ]; then
  echo "refusing to empty $L: it is not empty and holds no previous run (no steps.txt)"
  exit 64
fi
rm -rf "$L"
mkdir -p "$L"
printf '%s\n' "$before" > "$L/trees.txt"
{ sw_vers; uname -a; sysctl -n machdep.cpu.brand_string; rustc -V; cargo -V; go version; } > "$L/host.txt" 2>&1

fail=0
step() {
  name=$1
  shift
  echo "== $name start $(date '+%F %T')" | tee -a "$L/steps.txt"
  "$@" > "$L/$name.log" 2>&1
  rc=$?
  echo "== $name exit=$rc $(date '+%F %T')" | tee -a "$L/steps.txt"
  [ "$rc" -eq 0 ] || fail=1
}

step workspace cargo test --workspace --release --no-fail-fast -- --test-threads=1
members=$(cargo metadata --no-deps --format-version 1 | jq -r '.workspace_members[]' | sed -E 's#.*/([^/@#]+)[#@].*#\1#')
printf '%s\n' "$members" > "$L/members.txt"
for c in $members; do
  step "crate-$c" cargo test -p "$c" --release --no-fail-fast -- --test-threads=1
done
step gusset-engine cargo build -p ojas-gusset-engine
case "$(uname -s)" in
  Darwin) PC_OS="darwin" ;;
  Linux)  PC_OS="linux" ;;
  *)      echo "unsupported OS $(uname -s)" >&2; exit 2 ;;
esac
PC_DIR="$O/go/.pkgconfig/${PC_OS}-debug"
step go-pkgconfig env -C "$O/go" ./gen-pkgconfig.sh --os "$PC_OS" --profile debug --out "$PC_DIR"
step go env -C "$O/go" PKG_CONFIG_PATH="$PC_DIR" go test -a -tags gusset_pkgconfig -count=1 -timeout 20m -v ./...

for f in "$L"/workspace.log "$L"/crate-*.log; do
  echo "== skips in $(basename "$f")" >> "$L/steps.txt"
  ./scripts/check_skips.sh count darwin-gpu "$f" >> "$L/steps.txt" 2>&1 || fail=1
done

after=$(state)
if [ "$before" != "$after" ]; then
  echo "a tree moved or got dirty during the run:" | tee -a "$L/steps.txt"
  diff <(printf '%s\n' "$before") <(printf '%s\n' "$after") | tee -a "$L/steps.txt"
  fail=1
fi
echo "== done fail=$fail $(date '+%F %T')" | tee -a "$L/steps.txt"
exit "$fail"
