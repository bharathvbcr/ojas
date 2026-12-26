#!/usr/bin/env bash
# Interleaved A/B of two bench_ops binaries, then a per-case dump compare.
# usage: run.sh BASE_BIN AFTER_BIN ROUNDS OUT_DIR
set -euo pipefail
base=$1 after=$2 rounds=$3 out=$4
ops=${OJAS_BENCH_OPS:-linear_dec_qkvo,linear_dec_up,linear_dec_down,gdn_decay,linear_ce,linear_ce_whole_vocab,audit_rms_bwd_8192x2048,audit_rms_bwd_65536x128,audit_conv1d_silu_bwd_qwen,audit_gated_rms_bwd_qwen,conv1d,gated_rms,mul,add}
mkdir -p "$out/ab"
: > "$out/ab/load.txt"
run() { # lane bin round
  OJAS_BENCH_MODE=time OJAS_BENCH_OPS=$ops OJAS_BENCH_THREADS=4,1 "$2" --ignored --nocapture --test-threads=1 \
    | grep '^OJAS_OP' > "$out/ab/ops-$3-$1.txt"
}
for r in $(seq 1 "$rounds"); do
  echo "round $r start $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out/ab/load.txt"
  if (( r % 2 )); then run base "$base" "$r"; run after "$after" "$r"
  else run after "$after" "$r"; run base "$base" "$r"; fi
done
echo "end $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out/ab/load.txt"
tmp=$(mktemp -d)
for lane in base after; do
  bin=$base; [[ $lane == after ]] && bin=$after
  OJAS_BENCH_MODE=dump OJAS_BENCH_DIR="$tmp/$lane" OJAS_BENCH_OPS=$ops OJAS_BENCH_THREADS=4 \
    "$bin" --ignored --nocapture --test-threads=1 > /dev/null
done
total=0 differ=0
while IFS= read -r f; do
  total=$((total + 1))
  cmp -s "$tmp/base/$f" "$tmp/after/$f" || { differ=$((differ + 1)); echo "differs: $f"; }
done < <(cd "$tmp/base" && find . -type f ! -name manifest.txt | sort)
echo "$total files, $differ differ" | tee "$out/bits.txt"
rm -rf "$tmp"
