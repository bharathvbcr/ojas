#!/usr/bin/env bash
# Static guardrail lint enforcing three non-negotiable invariants:
#   1. Exact CPU math functions in `ojas-cpu/src/quant_sparse.rs` and
#      `ojas-cpu/src/onednn_bridge.rs` must not call platform std libm
#      methods (`.ln()`, `.exp()`, `.ln_1p()`), and `OneDnnBridge::execute`
#      must guard `OpSpec::BceLoss` and `OpSpec::KlDivLoss` under
#      `Numerics::Exact`.
#   2. `ojas-metal/src/backend.rs` must not contain silent host-CPU fallback
#      `self.download(` calls in backend op implementations.
#   3. Every `AutocastClass::Reduction` op in `ojas-core/src/autocast.rs` must
#      widen floating-point operands via `ensure_f32`.
#
# Invoke: ./scripts/check_exact_numerics_and_fallbacks.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"

status=0

# 1. Check Exact CPU math functions for forbidden std libm calls.
check_cpu_fns() {
  local file="$1"
  shift
  local fns="$*"
  if [ ! -f "$file" ]; then
    echo "check_exact_numerics_and_fallbacks: missing file $file" >&2
    return 1
  fi
  awk -v file="$file" -v fn_list="$fns" '
    BEGIN {
      n = split(fn_list, arr, " ")
      for (i = 1; i <= n; i++) {
        wanted[arr[i]] = 1
        seen[arr[i]] = 0
      }
      in_fn = ""
      opened = 0
      depth = 0
      violations = 0
    }
    {
      code = $0
      sub(/\/\/.*/, "", code)
      if (in_fn == "") {
        for (name in wanted) {
          pat = "(^|[^A-Za-z0-9_])fn[[:space:]]+" name "[[:space:]]*\\("
          if (code ~ pat) {
            in_fn = name
            seen[name] = 1
            opened = 0
            depth = 0
            break
          }
        }
      }
      if (in_fn != "") {
        if (code ~ /\.(ln|exp|ln_1p)[[:space:]]*\(/) {
          printf "check_exact_numerics_and_fallbacks: %s:%d: forbidden std libm call in %s\n", file, NR, in_fn > "/dev/stderr"
          violations++
        }
        tmp = code
        n_open = gsub(/\{/, "{", tmp)
        n_close = gsub(/\}/, "}", tmp)
        if (n_open > 0) opened = 1
        depth += n_open - n_close
        if (opened && depth <= 0) {
          in_fn = ""
          opened = 0
          depth = 0
        }
      }
    }
    END {
      for (name in wanted) {
        if (!seen[name]) {
          printf "check_exact_numerics_and_fallbacks: %s: expected function %s not found\n", file, name > "/dev/stderr"
          violations++
        }
      }
      if (violations > 0) exit 1
    }
  ' "$file"
}

check_cpu_fns "ojas-cpu/src/quant_sparse.rs" \
  cross_entropy_mean_backward_exact_margin causal_sdpa_backward_gauge_projected || status=1
check_cpu_fns "ojas-cpu/src/onednn_bridge.rs" \
  exec_bce exec_kldiv || status=1

# 1b. Verify OneDnnBridge::execute guards OpSpec::BceLoss and OpSpec::KlDivLoss under Numerics::Exact.
check_onednn_exact_guard() {
  local file="ojas-cpu/src/onednn_bridge.rs"
  awk -v file="$file" '
    BEGIN {
      in_arm = ""
      opened = 0
      depth = 0
      has_guard["BceLoss"] = 0
      has_guard["KlDivLoss"] = 0
      seen["BceLoss"] = 0
      seen["KlDivLoss"] = 0
    }
    {
      code = $0
      sub(/\/\/.*/, "", code)
      if (in_arm == "") {
        if (code ~ /OpSpec::BceLoss[[:space:]]*\{/) {
          in_arm = "BceLoss"
          seen["BceLoss"] = 1
          opened = 0
          depth = 0
        } else if (code ~ /OpSpec::KlDivLoss[[:space:]]*\{/) {
          in_arm = "KlDivLoss"
          seen["KlDivLoss"] = 1
          opened = 0
          depth = 0
        }
      }
      if (in_arm != "") {
        if (code ~ /Numerics::Exact/) {
          has_guard[in_arm] = 1
        }
        # Only track braces after the fat arrow "=>" starts the arm body.
        if (!opened) {
          arrow = index(code, "=>")
          if (arrow > 0) {
            body = substr(code, arrow + 2)
            n_open = gsub(/\{/, "{", body)
            n_close = gsub(/\}/, "}", body)
            if (n_open > 0) {
              opened = 1
              depth = n_open - n_close
              if (depth <= 0) in_arm = ""
            } else if (body ~ /,[[:space:]]*$/) {
              in_arm = ""
            }
          }
        } else {
          tmp = code
          n_open = gsub(/\{/, "{", tmp)
          n_close = gsub(/\}/, "}", tmp)
          depth += n_open - n_close
          if (depth <= 0) {
            in_arm = ""
            opened = 0
            depth = 0
          }
        }
      }
    }
    END {
      violations = 0
      for (arm in seen) {
        if (!seen[arm]) {
          printf "check_exact_numerics_and_fallbacks: %s: expected OpSpec::%s arm not found\n", file, arm > "/dev/stderr"
          violations++
        } else if (!has_guard[arm]) {
          printf "check_exact_numerics_and_fallbacks: %s: OpSpec::%s missing Numerics::Exact guard\n", file, arm > "/dev/stderr"
          violations++
        }
      }
      if (violations > 0) exit 1
    }
  ' "$file"
}

check_onednn_exact_guard || status=1

# 2. Check ojas-metal/src/backend.rs for silent self.download( host-CPU fallbacks
#    when the in-tree ojas-metal crate is present (canonical copy lives in tessl).
check_metal_no_download_fallback() {
  local file="ojas-metal/src/backend.rs"
  if [ ! -f "$file" ]; then
    return 0
  fi
  awk -v file="$file" '
    BEGIN {
      in_tests = 0
      violations = 0
    }
    {
      code = $0
      sub(/\/\/.*/, "", code)
      if (code ~ /^[[:space:]]*#\[cfg\(test\)\]/) {
        in_tests = 1
      }
      if (!in_tests && code ~ /self\.download[[:space:]]*\(/) {
        printf "check_exact_numerics_and_fallbacks: %s:%d: forbidden self.download() host-CPU fallback in Metal backend\n", file, NR > "/dev/stderr"
        violations++
      }
    }
    END {
      if (violations > 0) exit 1
    }
  ' "$file"
}

check_metal_no_download_fallback || status=1

# 3. Check every AutocastClass::Reduction op in ojas-core/src/autocast.rs calls ensure_f32.
check_autocast_reductions() {
  local file="ojas-core/src/autocast.rs"
  if [ ! -f "$file" ]; then
    echo "check_exact_numerics_and_fallbacks: missing file $file" >&2
    return 1
  fi
  awk -v file="$file" '
    BEGIN {
      prev_str = ""
      in_autocast_impl = 0
      impl_depth = 0
      in_fn = ""
      fn_opened = 0
      fn_depth = 0
      violations = 0
    }
    {
      code = $0
      sub(/\/\/.*/, "", code)

      # Collect op names classified as AutocastClass::Reduction (single or two-line tuple).
      if (match(code, /"([a-z0-9_]+)"/, m)) {
        last_quoted = m[1]
      }
      if (code ~ /AutocastClass::Reduction/) {
        if (match(code, /"([a-z0-9_]+)"[[:space:]]*,[[:space:]]*AutocastClass::Reduction/, m2)) {
          reduction[m2[1]] = 1
          seen_fn[m2[1]] = 0
          has_widen[m2[1]] = 0
        } else if (prev_str != "") {
          reduction[prev_str] = 1
          seen_fn[prev_str] = 0
          has_widen[prev_str] = 0
        }
      }
      if (match(code, /"([a-z0-9_]+)"[[:space:]]*,[[:space:]]*$/, m3)) {
        prev_str = m3[1]
      } else if (code !~ /^[[:space:]]*$/) {
        prev_str = ""
      }

      # Track impl<B: Backend> ... for Autocast<B> blocks.
      if (!in_autocast_impl && code ~ /impl<B: Backend>.*for Autocast<B>/) {
        in_autocast_impl = 1
        impl_depth = 0
      }

      if (in_autocast_impl) {
        if (in_fn == "" && match(code, /(^|[^A-Za-z0-9_])fn[[:space:]]+([a-z0-9_]+)[[:space:]]*\(/, mf)) {
          fname = mf[2]
          if (fname in reduction) {
            in_fn = fname
            seen_fn[fname] = 1
            fn_opened = 0
            fn_depth = 0
          }
        }

        if (in_fn != "") {
          if (code ~ /ensure_f32[[:space:]]*\(/) {
            has_widen[in_fn] = 1
          }
          tmp_f = code
          fo = gsub(/\{/, "{", tmp_f)
          fc = gsub(/\}/, "}", tmp_f)
          if (fo > 0) fn_opened = 1
          fn_depth += fo - fc
          if (fn_opened && fn_depth <= 0) {
            in_fn = ""
            fn_opened = 0
            fn_depth = 0
          }
        }

        tmp_i = code
        io = gsub(/\{/, "{", tmp_i)
        ic = gsub(/\}/, "}", tmp_i)
        impl_depth += io - ic
        if (impl_depth <= 0 && (io > 0 || ic > 0)) {
          in_autocast_impl = 0
          impl_depth = 0
        }
      }
    }
    END {
      count = 0
      for (op in reduction) {
        count++
        if (!seen_fn[op]) {
          printf "check_exact_numerics_and_fallbacks: %s: AutocastClass::Reduction op %s not found in Autocast impl\n", file, op > "/dev/stderr"
          violations++
        } else if (!has_widen[op]) {
          printf "check_exact_numerics_and_fallbacks: %s: AutocastClass::Reduction op %s omits ensure_f32 widening\n", file, op > "/dev/stderr"
          violations++
        }
      }
      if (count == 0) {
        printf "check_exact_numerics_and_fallbacks: %s: no AutocastClass::Reduction entries found\n", file > "/dev/stderr"
        violations++
      }
      if (violations > 0) exit 1
    }
  ' "$file"
}

check_autocast_reductions || status=1

if [ "$status" -ne 0 ]; then
  exit 1
fi
echo "check_exact_numerics_and_fallbacks: ok"
