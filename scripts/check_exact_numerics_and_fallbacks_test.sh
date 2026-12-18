#!/usr/bin/env bash
# Self-test for check_exact_numerics_and_fallbacks.sh.
# Verifies that a clean tree passes and that introducing any forbidden pattern
# (std libm in quant_sparse/onednn_bridge, unguarded KlDivLoss under Exact,
# self.download in ojas-metal/src/backend.rs, or missing ensure_f32 on an
# AutocastClass::Reduction op) fails with a clear diagnostic.
# Invoke: ./scripts/check_exact_numerics_and_fallbacks_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
repo="$tmp/work tree"
mkdir -p "$repo/scripts" "$repo/ojas-cpu/src" "$repo/ojas-metal/src" "$repo/ojas-core/src"
cp "$HERE/check_exact_numerics_and_fallbacks.sh" "$repo/scripts/"
chmod +x "$repo/scripts/check_exact_numerics_and_fallbacks.sh"

write_clean() {
  cat >"$repo/ojas-cpu/src/quant_sparse.rs" <<'T'
pub fn cross_entropy_mean_backward_exact_margin(x: f32) -> f32 {
    // Do not call .exp(), .ln_1p(), or .ln() here.
    ojas_core::exp_exact(x) + ojas_core::log1p_exact(0.5) + ojas_core::ln_exact(1.0)
}
pub fn causal_sdpa_backward_gauge_projected(x: f32) -> f32 {
    ojas_core::exp_exact(x)
}
T
  cat >"$repo/ojas-cpu/src/onednn_bridge.rs" <<'T'
fn exec_bce(p: f64, t: f64) -> f64 {
    -(t * ln_f64(p))
}
fn exec_kldiv(log_p: f64, tv: f64) -> f64 {
    exp_f64(tv) * (tv - log_p) + tv * (ln_f64(tv) - log_p)
}
fn execute(spec: OpSpec, ctx: Ctx) {
    match spec {
        OpSpec::BceLoss { reduction } => {
            if ctx.numerics() == Numerics::Exact { return Err(Unsupported); }
            exec_bce(0.5, 1.0)
        }
        OpSpec::KlDivLoss { reduction, log_target } => {
            if ctx.numerics() == Numerics::Exact { return Err(Unsupported); } // kldiv-guard
            exec_kldiv(-0.5, 0.5)
        }
    }
}
T
  cat >"$repo/ojas-metal/src/backend.rs" <<'T'
// Comments mentioning self.download(x) are fine.
fn dequant_affine_bf16() {
    dispatch_metal();
}
fn dequant_fp8_bf16() {
    dispatch_metal_fp8();
}
#[cfg(test)]
mod tests {
    fn helper() { let _ = self.download(x); }
}
T
  cat >"$repo/ojas-core/src/autocast.rs" <<'T'
const POLICY: &[(&str, AutocastClass)] = &[
    ("kl_div_forward", AutocastClass::Reduction),
    ("nll_loss_forward", AutocastClass::Reduction),
];
impl<B: Backend> BackendModule for Autocast<B> {
    fn kl_div_forward(&self, lp: &Tensor, t: &Tensor) -> Result<Tensor, OjasError> {
        let lp = self.ensure_f32(lp)?;
        let t = self.ensure_f32(t)?;
        self.inner.kl_div_forward(&lp, &t)
    }
    fn nll_loss_forward(&self, lp: &Tensor, t: &Tensor) -> Result<Tensor, OjasError> {
        let lp = self.ensure_f32(lp)?;
        self.inner.nll_loss_forward(&lp, t)
    }
}
T
}

fail() { echo "check_exact_numerics_and_fallbacks_test: FAIL: $1" >&2; exit 1; }

cd "$repo"
write_clean
./scripts/check_exact_numerics_and_fallbacks.sh >/dev/null 2>&1 || fail "clean tree was rejected"

expect_fail() {
  write_clean
  local label="$1" file="$2" needle="$3" repl="$4" expect="$5"
  awk -v needle="$needle" -v repl="$repl" '
    { idx = index($0, needle); if (idx > 0) { $0 = substr($0, 1, idx - 1) repl substr($0, idx + length(needle)) } print }
  ' "$file" >"$file.tmp" && mv "$file.tmp" "$file"
  out=$(./scripts/check_exact_numerics_and_fallbacks.sh 2>&1) && fail "$label: violation was accepted"
  case "$out" in
    *"$expect"*) ;;
    *) fail "$label: output did not contain '$expect': $out" ;;
  esac
}

expect_fail "quant_sparse .exp()" "ojas-cpu/src/quant_sparse.rs" "ojas_core::exp_exact(x)" "x.exp()" "forbidden std libm call in cross_entropy_mean_backward_exact_margin"
expect_fail "quant_sparse .ln_1p()" "ojas-cpu/src/quant_sparse.rs" "ojas_core::log1p_exact(0.5)" "(0.5f32).ln_1p()" "forbidden std libm call in cross_entropy_mean_backward_exact_margin"
expect_fail "onednn_bridge exec_kldiv .exp()" "ojas-cpu/src/onednn_bridge.rs" "exp_f64(tv)" "tv.exp()" "forbidden std libm call in exec_kldiv"
expect_fail "onednn_bridge KlDivLoss unguarded" "ojas-cpu/src/onednn_bridge.rs" "if ctx.numerics() == Numerics::Exact { return Err(Unsupported); } // kldiv-guard" "" "missing Numerics::Exact guard"
expect_fail "metal self.download fallback" "ojas-metal/src/backend.rs" "dispatch_metal_fp8();" "let _ = self.download(data);" "forbidden self.download() host-CPU fallback"
expect_fail "autocast missing ensure_f32" "ojas-core/src/autocast.rs" "let lp = self.ensure_f32(lp)?;" "let lp = lp;" "AutocastClass::Reduction op nll_loss_forward omits ensure_f32 widening"

echo "check_exact_numerics_and_fallbacks_test: ok"
