#!/usr/bin/env bash
# Exact BCE kernels must use ojas_core pure-f64 exact helpers (`ln_f64`,
# `log1p_f64`, `exp_f64`) instead of platform-dependent standard libm methods
# (`.ln()`, `.exp()`, `.ln_1p()`), and must never silently clamp probabilities
# with `.clamp(...)`.
#
# Checked functions:
#   ojas-cpu/src/math_ops.rs:
#     bce_loss_forward, bce_loss_backward,
#     bce_with_logits_forward, bce_with_logits_backward
#   ojas-cpu/src/onednn_bridge.rs:
#     exec_bce
#
# Invoke: ./scripts/check_bce_exact_math.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"

check_file() {
  local file="$1"
  shift
  local fns="$*"

  if [ ! -f "$file" ]; then
    echo "check_bce_exact_math: missing file $file" >&2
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
      raw = $0
      # Strip line comments so doc/comments mentioning .ln() or .clamp() are ignored.
      code = raw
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
          printf "check_bce_exact_math: %s:%d: forbidden std libm call in %s\n", file, NR, in_fn > "/dev/stderr"
          violations++
        }
        if (code ~ /\.clamp[[:space:]]*\(/) {
          printf "check_bce_exact_math: %s:%d: forbidden silent probability clamp in %s\n", file, NR, in_fn > "/dev/stderr"
          violations++
        }

        # Track brace nesting to find the end of the function body.
        tmp = code
        n_open = gsub(/\{/, "{", tmp)
        n_close = gsub(/\}/, "}", tmp)
        if (n_open > 0) {
          opened = 1
        }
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
          printf "check_bce_exact_math: %s: expected function %s not found\n", file, name > "/dev/stderr"
          violations++
        }
      }
      if (violations > 0) {
        exit 1
      }
    }
  ' "$file"
}

status=0
check_file "ojas-cpu/src/math_ops.rs" \
  bce_loss_forward bce_loss_backward bce_with_logits_forward bce_with_logits_backward || status=1
check_file "ojas-cpu/src/onednn_bridge.rs" \
  exec_bce || status=1

if [ "$status" -ne 0 ]; then
  exit 1
fi
echo "check_bce_exact_math: ok (no std libm calls or silent clamps in exact BCE kernels)"
