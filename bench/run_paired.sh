#!/bin/bash
# Paired A/B: ojas MetalBackend, ojas WgpuBackend and torch MPS, alternating
# the lane order every round. See bench/README.md.
#
#   bench/run_paired.sh [rounds]        (default 5)
#
# Environment (all optional):
#   BENCH_ROWS    comma-separated row-name prefixes (default: every row)
#   BENCH_ITERS   timed iterations per row (default 20, minimum 20)
#   BENCH_WARMUP  warm-up iterations per row (default 5, minimum 5)
#   OUT_DIR       output directory (default bench/out/<timestamp>)
#   PYTHON        python with torch (default /opt/homebrew/opt/python@3.14/bin/python3.14)
#   CARGO_TARGET_DIR  (default <repo>/target-lane-bench)
#   BENCH_LANES   space-separated lanes in odd-round order (default
#                 "ojas-metal ojas-wgpu torch-mps"; also ojas-cpu and
#                 ojas-cpu-host, which run only the decode rows). Even
#                 rounds run them in reverse.
#   BENCH_STRICT  1 (default, publishable strict mode: aborts if preflight GPU
#                 utilization exceeds BENCH_MAX_GPU_UTIL and passes -strict to
#                 benchreport aggregate) or 0 (non-strict diagnostic mode:
#                 allows busy hosts without marking output as quotable).
#   BENCH_MAX_GPU_UTIL       max allowed ioreg "Device Utilization %" during
#                            preflight in strict mode, 0-100 (default 10).
#   BENCH_PREFLIGHT_SAMPLES  number of preflight GPU utilization samples, 1-99
#                            (default 3).
#   BENCH_PREFLIGHT_INTERVAL seconds between preflight samples, 0-60 (default 1).
#
# The metal and wgpu lanes run their kernel rows, then the decode rows
# (ojas-infer's decode_vs_torch), into the same lane file.
#
# macOS only (Metal, MPS): it uses BSD `tail -r`, `stat -f`, `sw_vers` and `ioreg`.
#
# Exit codes: 0 every row ok in every round; 1 the aggregate failed, or a lane
# process crashed, was killed by a signal (SEGV, abort, OOM) or exited non-zero (it is recorded
# and the other lanes and rounds still run; the summary is still written), even when
# the aggregate passed; 64 bad usage (ROUNDS not an
# integer 1-999 without a leading zero, or OUT_DIR a file or not empty: the row
# writers append, so a second run into the same dir would mix the two);
# 130/143 the operator signalled this script itself (checked when the running lane ends). Any other non-zero is the aggregate's.
set -euo pipefail

REPO=$(dirname "$(dirname "$(realpath "$0")")")
ROUNDS=${1-5}
if ! [[ $ROUNDS =~ ^[1-9][0-9]{0,2}$ ]]; then
    echo "run_paired: rounds must be an integer 1-999 without a leading zero, got '$ROUNDS'" >&2
    exit 64
fi
STRICT=${BENCH_STRICT:-1}
if ! [[ $STRICT =~ ^[01]$ ]]; then
    echo "run_paired: BENCH_STRICT must be 0 or 1, got '$STRICT'" >&2
    exit 64
fi
MAX_GPU_UTIL=${BENCH_MAX_GPU_UTIL:-10}
if ! [[ $MAX_GPU_UTIL =~ ^(0|[1-9][0-9]?|100)$ ]]; then
    echo "run_paired: BENCH_MAX_GPU_UTIL must be an integer 0-100, got '$MAX_GPU_UTIL'" >&2
    exit 64
fi
PREFLIGHT_SAMPLES=${BENCH_PREFLIGHT_SAMPLES:-3}
if ! [[ $PREFLIGHT_SAMPLES =~ ^[1-9][0-9]?$ ]]; then
    echo "run_paired: BENCH_PREFLIGHT_SAMPLES must be an integer 1-99, got '$PREFLIGHT_SAMPLES'" >&2
    exit 64
fi
PREFLIGHT_INTERVAL=${BENCH_PREFLIGHT_INTERVAL:-1}
if ! [[ $PREFLIGHT_INTERVAL =~ ^(0|[1-9][0-9]?)$ ]] || [ "$PREFLIGHT_INTERVAL" -gt 60 ]; then
    echo "run_paired: BENCH_PREFLIGHT_INTERVAL must be an integer 0-60, got '$PREFLIGHT_INTERVAL'" >&2
    exit 64
fi
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT_DIR:-$REPO/bench/out/$STAMP}
PY=${PYTHON:-/opt/homebrew/opt/python@3.14/bin/python3.14}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$REPO/target-lane-bench}
export PYTHONDONTWRITEBYTECODE=1
export RIPGREP_CONFIG_PATH=
EX=$CARGO_TARGET_DIR/release/examples

case "$OUT" in
    -*)
        echo "run_paired: OUT_DIR '$OUT' starts with '-'; give a path that does not" >&2
        exit 64
        ;;
esac
if [ -e "$OUT" ] && [ ! -d "$OUT" ]; then
    echo "run_paired: OUT_DIR $OUT exists and is not a directory" >&2
    exit 64
fi
if [ -d "$OUT" ]; then
    entries=$(ls -A -- "$OUT/")
    if [ -n "$entries" ]; then
        echo "run_paired: OUT_DIR $OUT is not empty; ojas_rows.rs and torch_rows.py append, so two runs would mix; choose a new OUT_DIR" >&2
        exit 64
    fi
fi
trap 'exit 130' INT
trap 'exit 143' TERM

sample_gpu_util() {
    ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null \
        | grep -Eo '"Device Utilization %"=[0-9]+' \
        | head -1 \
        | grep -Eo '[0-9]+$' || true
}

# 0. Quiet-host preflight check before creating OUT_DIR or building.
preflight_quiet_host() {
    local i util
    for i in $(seq 1 "$PREFLIGHT_SAMPLES"); do
        util=$(sample_gpu_util)
        if [ -z "$util" ]; then
            break
        fi
        if [ "$util" -gt "$MAX_GPU_UTIL" ]; then
            if [ "$STRICT" -eq 1 ]; then
                echo "run_paired: GPU utilization ${util}% exceeds idle ceiling ${MAX_GPU_UTIL}% (sample ${i}/${PREFLIGHT_SAMPLES}); aborting publishable run (set BENCH_STRICT=0 for a non-strict diagnostic run)" >&2
                exit 1
            else
                echo "run_paired: warning: GPU utilization ${util}% exceeds ${MAX_GPU_UTIL}% (BENCH_STRICT=0 diagnostic run; output is not quotable)" >&2
                break
            fi
        fi
        if [ "$i" -lt "$PREFLIGHT_SAMPLES" ] && [ "$PREFLIGHT_INTERVAL" -gt 0 ]; then
            sleep "$PREFLIGHT_INTERVAL"
        fi
    done
    if [ "$STRICT" -eq 0 ]; then
        echo "run_paired: running in non-strict diagnostic mode (BENCH_STRICT=0; output is not quotable)" >&2
    fi
}
preflight_quiet_host

mkdir -p -- "$OUT"
echo "output: $OUT" >&2

# 1. Build first: a stale binary produces numbers that look valid.
cargo build --release --manifest-path "$REPO/Cargo.toml" -p ojas-metal -p ojas-wgpu \
    --example metal_vs_torch --example wgpu_vs_torch 2>&1 | tail -3 >&2
cargo build --release --manifest-path "$REPO/Cargo.toml" -p ojas-infer \
    --example decode_vs_torch 2>&1 | tail -3 >&2
LANES=${BENCH_LANES:-ojas-metal ojas-wgpu torch-mps}

# 2. Toolchain and machine.
{
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "git: $(git -C "$REPO" rev-parse HEAD) (dirty files: $(git -C "$REPO" status --porcelain | wc -l | tr -d ' '))"
    echo "uncommitted diff of the benchmarked crates (sha1): $(git -C "$REPO" diff -- ojas-core ojas-metal ojas-wgpu ojas-kernels ojas-device ojas-cpu ojas-model ojas-infer | shasum | cut -c1-12)"
    echo "tessl: $(git -C "$REPO/../tessl" rev-parse HEAD 2>&1) (dirty files: $(git -C "$REPO/../tessl" status --porcelain 2>&1 | wc -l | tr -d ' '))"
    echo "rustc: $(rustc -V)"
    echo "cargo: $(cargo -V)"
    echo "os: $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
    echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
    echo "memory_bytes: $(sysctl -n hw.memsize)"
    echo "metal_bin: $(stat -f '%Sm %z' "$EX/metal_vs_torch")"
    echo "wgpu_bin: $(stat -f '%Sm %z' "$EX/wgpu_vs_torch")"
    echo "decode_bin: $(stat -f '%Sm %z' "$EX/decode_vs_torch")"
    echo "rounds: $ROUNDS  iters: ${BENCH_ITERS:-20}  warmup: ${BENCH_WARMUP:-5}  rows: ${BENCH_ROWS:-all}  lanes: $LANES"
    if [ "$STRICT" -eq 1 ]; then
        echo "strict: 1  max_gpu_util: ${MAX_GPU_UTIL}%"
    else
        echo "strict: 0 (diagnostic - not quotable)  max_gpu_util: ${MAX_GPU_UTIL}%"
    fi
} > "$OUT/env.txt"
"$PY" "$REPO/bench/torch_rows.py" env --out "$OUT/env_torch.json" >&2

# 3. Torch reference outputs (the parity gate the ojas binaries apply).
"$PY" "$REPO/bench/torch_rows.py" ref --ref "$OUT/ref" 2>"$OUT/ref.log"

snapshot() { # round lane when
    local up util
    up=$(uptime | sed 's/.*load averages*: //')
    util=$(sample_gpu_util)
    printf '{"round":%s,"lane":"%s","when":"%s","time":"%s","load":"%s","gpu_util_pct":%s}\n' \
        "$1" "$2" "$3" "$(date +%H:%M:%S)" "$up" "${util:-null}" >> "$OUT/load.jsonl"
}

run_lane() { # round lane
    local f="$OUT/round$1/$2.jsonl" rc=0
    snapshot "$1" "$2" before
    local log="$OUT/round$1/$2.log"
    export OJAS_BENCH_REF="$OUT/ref" OJAS_BENCH_OUT="$f"
    case "$2" in
        ojas-metal) "$EX/metal_vs_torch" 2>>"$log" && "$EX/decode_vs_torch" metal 2>>"$log" || rc=$? ;;
        ojas-wgpu) "$EX/wgpu_vs_torch" 2>>"$log" && "$EX/decode_vs_torch" wgpu 2>>"$log" || rc=$? ;;
        ojas-cpu) "$EX/decode_vs_torch" cpu 2>>"$log" || rc=$? ;;
        ojas-cpu-host) "$EX/decode_vs_torch" cpu-host 2>>"$log" || rc=$? ;;
        torch-mps) "$PY" "$REPO/bench/torch_rows.py" time --out "$f" 2>>"$log" || rc=$? ;;
        *) echo "unknown lane $2" >&2; rc=64 ;;
    esac
    snapshot "$1" "$2" after
    if [ "$rc" -ne 0 ]; then
        crashes=$((crashes + 1))
        printf '{"runtime":"%s","row":"_process","status":"crash","exit":%s}\n' "$2" "$rc" >> "$f"
        echo "round $1 $2 exited $rc (see $OUT/round$1/$2.log)" >&2
    fi
}

# 4. Rounds, alternating which runtime goes first.
crashes=0
for r in $(seq 1 "$ROUNDS"); do
    mkdir -p "$OUT/round$r"
    if [ $((r % 2)) -eq 1 ]; then
        order="$LANES"
    else
        order=$(printf '%s\n' $LANES | tail -r | tr '\n' ' ')
    fi
    for lane in $order; do
        run_lane "$r" "$lane"
    done
    echo "round $r/$ROUNDS done ($order)" >&2
done

# 5. Per-round ratios, spread flags, ranking. The summary is always written;
# the run fails when any row is missing, crashed or not ok in some round
# (and in strict mode, also when any row exceeds 10% spread, fails parity,
# or lacks round*/<lane>.jsonl records).
status=0
if [ "$STRICT" -eq 1 ]; then
    go run "$REPO/scripts/benchreport/main.go" aggregate -strict "$OUT" > "$OUT/summary.md" || status=$?
else
    go run "$REPO/scripts/benchreport/main.go" aggregate "$OUT" > "$OUT/summary.md" || status=$?
fi
echo "summary: $OUT/summary.md" >&2
if [ "$crashes" -gt 0 ]; then
    echo "run_paired: $crashes lane run(s) crashed (see crash rows in round*/<lane>.jsonl)" >&2
    if [ "$status" -eq 0 ]; then status=1; fi
fi
exit "$status"
