#!/usr/bin/env bash
# Build docs/data/test-runs.json from the re-record logs (rerecord.sh). Prints
# the JSON on stdout; refuses if any log has a failure, if a crate log has no
# `test result:` line, or if the Go log has no top-level test.
# Usage: scripts/mkruns.sh LOGDIR > docs/data/test-runs.json
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 LOGDIR" >&2; exit 64; }
L=$1
# trees.txt labels each tree (rerecord.sh's state()): "<name> <sha> <path>".
sha() { awk -v n="$1" '$1 == n { print substr($2, 1, 7) }' "$L/trees.txt"; }
commit=$(sha ojas)
tessl=$(sha tessl)
gusset=$(sha gusset)
for v in "$commit" "$tessl" "$gusset"; do
  [ -n "$v" ] || { echo "trees.txt does not name ojas, tessl and gusset" >&2; exit 3; }
done
day=$(awk '/ start / { print $4; exit }' "$L/steps.txt")
mac=$(awk -F':[ \t]*' '/^ProductVersion/ { print $2 }' "$L/host.txt")
cpu=$(sed -n '/Apple M/p' "$L/host.txt" | head -1)
host="$cpu, macOS $mac, Metal and wgpu on the real GPU, no OJAS-SKIP lines"

# passed failed ignored suites, summed over a log's `test result:` lines.
counts() {
  awk '/test result: / {
         s++
         for (i = 1; i < NF; i++) {
           if ($(i + 1) ~ /^passed;/) p += $i
           if ($(i + 1) ~ /^failed;/) f += $i
           if ($(i + 1) ~ /^ignored;/) g += $i
         }
       }
       END { print p + 0, f + 0, g + 0, s + 0 }' "$1"
}

read -r wp wf wi ws < <(counts "$L/workspace.log")
[ "$ws" -gt 0 ] || { echo "workspace.log has no test result line" >&2; exit 3; }
[ "$wf" -eq 0 ] || { echo "workspace run has $wf failures" >&2; exit 3; }

crates='[]'
while read -r c; do
  read -r p f g s < <(counts "$L/crate-$c.log")
  [ "$s" -gt 0 ] || { echo "crate-$c.log has no test result line" >&2; exit 3; }
  [ "$f" -eq 0 ] || { echo "$c has $f failures" >&2; exit 3; }
  note=""
  case $c in ojas-hip) note="(feature off)" ;; esac
  crates=$(jq -c --arg n "$c" --argjson p "$p" --argjson g "$g" --arg note "$note" \
    '. + [{name: $n, passed: $p} + (if $g > 0 then {ignored: $g} else {} end) + (if $note != "" then {note: $note} else {} end)]' <<<"$crates")
done < "$L/members.txt"

gp=$(grep -c '^--- PASS' "$L/go.log" || true)
gf=$(grep -c '^--- FAIL' "$L/go.log" || true)
[ "$gp" -gt 0 ] || { echo "go.log has no passing top-level test" >&2; exit 3; }
[ "$gf" -eq 0 ] || { echo "go run has $gf failures" >&2; exit 3; }

src="Recorded $day in one run of scripts/rerecord.sh at ojas $commit with tessl $tessl and gusset $gusset; the script checked all three trees unchanged before and after, and scripts/mkruns.sh made this file from the logs, which are kept outside the repository."
jq -n \
  --arg day "$day" --arg commit "$commit" --arg host "$host" --arg src "$src" \
  --argjson wp "$wp" --argjson wf "$wf" --argjson wi "$wi" --argjson ws "$ws" \
  --argjson crates "$crates" --argjson gp "$gp" --argjson gf "$gf" '
{
  workspace: {
    recorded: $day, commit: $commit, host: $host,
    command: "cargo test --workspace --release --no-fail-fast -- --test-threads=1",
    source: $src,
    passed: $wp, failed: $wf, ignored: $wi, suites: $ws
  },
  per_crate: {
    recorded: $day, commit: $commit, host: $host,
    command: "cargo test -p <crate> --release --no-fail-fast -- --test-threads=1",
    source: $src,
    crates: $crates,
    go: {
      passed: $gp, failed: $gf,
      command: "go test -a -tags gusset_pkgconfig -count=1 -timeout 20m -v ./..."
    }
  }
}'
