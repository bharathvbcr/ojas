#!/usr/bin/env bash
# Self-test for check_bce_exact_math.sh. Builds a throwaway workspace and checks
# that clean exact BCE kernels pass (including comments mentioning .ln() or
# .clamp()), while any std libm call (.ln(), .exp(), .ln_1p()) or silent
# .clamp(...) in any checked BCE function fails and names file:line.
# Invoke: ./scripts/check_bce_exact_math_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
repo="$tmp/work tree"
mkdir -p "$repo/scripts" "$repo/ojas-cpu/src"
cp "$HERE/check_bce_exact_math.sh" "$repo/scripts/"
chmod +x "$repo/scripts/check_bce_exact_math.sh"

write_clean() {
  cat >"$repo/ojas-cpu/src/math_ops.rs" <<'T'
// Comments mentioning .ln(), .exp(), .ln_1p(), and .clamp(1e-12, 1.0) are fine.
pub(crate) fn bce_loss_forward(p: f64, t: f64) -> f64 {
    // Do not call p.ln() or p.clamp(0.0, 1.0) here.
    -(t * ln_f64(p) + (1.0 - t) * ln_f64(1.0 - p))
}
pub(crate) fn bce_loss_backward(p: f64, t: f64) -> f64 {
    (p - t) / (p * (1.0 - p))
}
pub(crate) fn bce_with_logits_forward(x: f64, t: f64) -> f64 {
    x.max(0.0) - x * t + log1p_f64(exp_f64(-x.abs()))
}
pub(crate) fn bce_with_logits_backward(x: f64, t: f64) -> f64 {
    1.0 / (1.0 + exp_f64(-x)) - t
}
pub(crate) fn kl_div_forward(x: f64) -> f64 {
    // Non-BCE functions are out of scope for this guard.
    x.ln()
}
T
  cat >"$repo/ojas-cpu/src/onednn_bridge.rs" <<'T'
fn exec_bce(p: f64, t: f64) -> f64 {
    // Never use p.clamp(1e-12, 1.0 - 1e-12) or p.ln()
    -(t * ln_f64(p) + (1.0 - t) * ln_f64(1.0 - p))
}
fn exec_kldiv(x: f64) -> f64 {
    x.exp()
}
T
}

fail() { echo "check_bce_exact_math_test: FAIL: $1" >&2; exit 1; }

cd "$repo"
write_clean
./scripts/check_bce_exact_math.sh >/dev/null 2>&1 || fail "clean tree was rejected"

expect_fail() { # label, file, perl/sed replacement, expected substring
  write_clean
  local label="$1" file="$2" needle="$3" repl="$4" expect="$5"
  awk -v needle="$needle" -v repl="$repl" '
    { idx = index($0, needle); if (idx > 0) { $0 = substr($0, 1, idx - 1) repl substr($0, idx + length(needle)) } print }
  ' "$file" >"$file.tmp" && mv "$file.tmp" "$file"
  out=$(./scripts/check_bce_exact_math.sh 2>&1) && fail "$label: violation was accepted"
  case "$out" in
    *"$expect"*) ;;
    *) fail "$label: output did not contain '$expect': $out" ;;
  esac
}

expect_fail "math_ops .ln()" "ojas-cpu/src/math_ops.rs" "ln_f64(p)" "p.ln()" "forbidden std libm call in bce_loss_forward"
expect_fail "math_ops .exp()" "ojas-cpu/src/math_ops.rs" "exp_f64(-x)" "(-x).exp()" "forbidden std libm call in bce_with_logits_backward"
expect_fail "math_ops .ln_1p()" "ojas-cpu/src/math_ops.rs" "log1p_f64(exp_f64(-x.abs()))" "exp_f64(-x.abs()).ln_1p()" "forbidden std libm call in bce_with_logits_forward"
expect_fail "math_ops .clamp()" "ojas-cpu/src/math_ops.rs" "(p - t)" "(p.clamp(1e-12, 1.0) - t)" "forbidden silent probability clamp in bce_loss_backward"
expect_fail "onednn_bridge .ln()" "ojas-cpu/src/onednn_bridge.rs" "ln_f64(p)" "p.ln()" "forbidden std libm call in exec_bce"
expect_fail "onednn_bridge .clamp()" "ojas-cpu/src/onednn_bridge.rs" "ln_f64(p)" "ln_f64(p.clamp(1e-12, 1.0 - 1e-12))" "forbidden silent probability clamp in exec_bce"
expect_fail "missing function" "ojas-cpu/src/onednn_bridge.rs" "fn exec_bce" "fn exec_other" "expected function exec_bce not found"

echo "check_bce_exact_math_test: ok"
