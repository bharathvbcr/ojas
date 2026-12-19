#!/usr/bin/env bash
# Self-tests for ci/merge_deny.sh.

set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
merger="$repo_root/ci/merge_deny.sh"
baseline="$repo_root/ci/deny-baseline.toml"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

pass() { echo "PASS: $1"; }
fail() { echo "FAIL: $1" >&2; exit 1; }

# 1. Baseline-only merge preserves all-features = true.
out1="$tmp/baseline-only.toml"
bash "$merger" --baseline "$baseline" --output "$out1"
grep -q '^all-features = true$' "$out1" || fail "baseline-only missing all-features = true"
grep -q '^unknown-git = "deny"$' "$out1" || fail "baseline-only missing unknown-git = deny"
pass "baseline-only merge"

# 2. --all-features false overrides [graph] all-features.
out2="$tmp/no-all-features.toml"
bash "$merger" --baseline "$baseline" --all-features false --output "$out2"
grep -q '^all-features = false$' "$out2" || fail "all-features = false not applied"
! grep -q '^all-features = true$' "$out2" || fail "all-features = true still present"
pass "--all-features false applied to [graph]"

# 3. Valid additive overlay with [[licenses.exceptions]] and [[bans.skip]].
overlay_ok="$tmp/overlay-ok.toml"
cat > "$overlay_ok" <<'EOF'
# Scoped fuzz-only exception
[[licenses.exceptions]]
crate = "libfuzzer-sys"
allow = ["NCSA"]

[[bans.skip]]
crate = "example-dup@0.1.0"
EOF
out3="$tmp/merged-ok.toml"
bash "$merger" --baseline "$baseline" --overlay "$overlay_ok" --all-features true --output "$out3"
grep -q '^\[\[licenses\.exceptions\]\]$' "$out3" || fail "merged output missing [[licenses.exceptions]]"
grep -q '^crate = "libfuzzer-sys"$' "$out3" || fail "merged output missing libfuzzer-sys"
grep -q '^\[\[bans\.skip\]\]$' "$out3" || fail "merged output missing [[bans.skip]]"
pass "valid additive overlay merged"

# 4. Adversarial overlay trying to weaken [sources] must fail.
overlay_sources="$tmp/overlay-sources.toml"
cat > "$overlay_sources" <<'EOF'
[sources]
unknown-git = "allow"
EOF
if bash "$merger" --baseline "$baseline" --overlay "$overlay_sources" --output "$tmp/bad1.toml" 2>/dev/null; then
  fail "overlay overriding [sources] should have been rejected"
fi
pass "disallowed [sources] overlay rejected"

# 5. Adversarial overlay trying to weaken [advisories] must fail.
overlay_adv="$tmp/overlay-adv.toml"
cat > "$overlay_adv" <<'EOF'
[advisories]
yanked = "allow"
EOF
if bash "$merger" --baseline "$baseline" --overlay "$overlay_adv" --output "$tmp/bad2.toml" 2>/dev/null; then
  fail "overlay overriding [advisories] should have been rejected"
fi
pass "disallowed [advisories] overlay rejected"

# 6. Adversarial overlay with top-level key before any [[...]] header must fail.
overlay_top="$tmp/overlay-top.toml"
cat > "$overlay_top" <<'EOF'
unknown-git = "allow"
EOF
if bash "$merger" --baseline "$baseline" --overlay "$overlay_top" --output "$tmp/bad3.toml" 2>/dev/null; then
  fail "overlay with top-level key should have been rejected"
fi
pass "top-level key overlay rejected"

# 7. Missing overlay file must fail.
if bash "$merger" --baseline "$baseline" --overlay "$tmp/does-not-exist.toml" --output "$tmp/bad4.toml" 2>/dev/null; then
  fail "missing overlay file should have failed"
fi
pass "missing overlay file rejected"

# 8. Invalid --all-features value must fail.
if bash "$merger" --baseline "$baseline" --all-features maybe --output "$tmp/bad5.toml" 2>/dev/null; then
  fail "invalid --all-features should have failed"
fi
pass "invalid --all-features rejected"

echo "All ci/merge_deny.sh tests passed."
