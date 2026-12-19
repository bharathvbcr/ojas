#!/usr/bin/env bash
# Gated paired GEMM benchmark pipeline with inline f64 output parity, A/A
# noise-floor controls, hard 1.25x paired-spread gating, and separated
# precision-matched vs. accuracy-trading (tf32-relaxed) artifacts.
#
# Usage:
#   scripts/bench_gemm_paired.sh [OPTIONS]
#
# Options:
#   --out-dir DIR       Directory for provenance-stamped JSON artifacts
#                       (default: bench/results/gemm_paired_head)
#   --python PATH       Python interpreter with torch and/or mlx (default: python3)
#   --lanes LIST        Comparator lanes: torch,mlx | torch | mlx (default: torch,mlx)
#   --rounds N          Even outer round count >= 4 (default: 6)
#   --iters N           Inner timed iterations per shape >= 3 (default: 30)
#   --warmup N          Warmup iterations per shape (default: 10)
#   --max-spread X      Hard ratio spread gate in [1.0, 1.25] (default: 1.25)
#   --shapes CSV        Optional MxNxK comma list overriding the 8-shape ladder
#
# Exit status:
#   0  A/A controls, precision-matched A/B, and tf32-relaxed A/B all passed
#      inline f64 parity and the spread gate; artifacts are published.
#   1  Runtime or inline parity failure.
#   2  Usage error or missing release binaries.
#   3  Noise-floor refusal (A/A control or paired-round spread exceeded --max-spread).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="bench/results/gemm_paired_head"
PYTHON_BIN="python3"
LANES="torch,mlx"
ROUNDS=6
ITERS=30
WARMUP=10
MAX_SPREAD="1.25"
SHAPES_OVERRIDE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --lanes) LANES="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --max-spread) MAX_SPREAD="$2"; shift 2 ;;
    --shapes) SHAPES_OVERRIDE="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)
      echo "bench_gemm_paired.sh: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

resolve_target_dir() {
  if [ -n "${CARGO_TARGET_DIR:-}" ] && [ -x "$CARGO_TARGET_DIR/release/bench_paired" ]; then
    printf '%s\n' "$CARGO_TARGET_DIR"
    return
  fi
  if [ -x "$ROOT/target/release/bench_paired" ]; then
    printf '%s\n' "$ROOT/target"
    return
  fi
  if [ -x "$ROOT/../../target/release/bench_paired" ]; then
    (cd "$ROOT/../../target" && pwd)
    return
  fi
  if command -v cargo >/dev/null 2>&1; then
    local meta_dir
    meta_dir="$(cargo metadata -q --format-version 1 --no-deps 2>/dev/null \
      | "$PYTHON_BIN" -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])' 2>/dev/null || true)"
    if [ -n "$meta_dir" ]; then
      printf '%s\n' "$meta_dir"
      return
    fi
  fi
  printf '%s\n' "$ROOT/target"
}

TARGET_DIR="$(resolve_target_dir)"
BENCH_PAIRED="$TARGET_DIR/release/bench_paired"
BENCH_SWEEP="$TARGET_DIR/release/bench_gemm_sweep"
PY_SWEEP="$ROOT/bench/gemm_sweep_mlx.py"

for bin in "$BENCH_PAIRED" "$BENCH_SWEEP"; do
  if [ ! -x "$bin" ]; then
    echo "bench_gemm_paired.sh: missing release binary $bin" >&2
    echo "Build first with: cargo build --release -p tessl --bin bench_paired --bin bench_gemm_sweep" >&2
    exit 2
  fi
done

if [ -n "$SHAPES_OVERRIDE" ]; then
  KEYS="$SHAPES_OVERRIDE"
  TESSL_SHAPES_ENV="BENCH_SHAPES=\"$SHAPES_OVERRIDE\","
  PY_SHAPES_ENV="BENCH_SHAPES=\"$SHAPES_OVERRIDE\""
else
  KEYS="square_512,square_1024,square_2048,square_4096,qkv_proj,mlp_up,mlp_down,tall_k1024"
  TESSL_SHAPES_ENV=""
  PY_SHAPES_ENV=""
fi

mkdir -p "$OUT_DIR"

HAS_TORCH=0
HAS_MLX=0
IFS=',' read -r -a LANE_LIST <<< "$LANES"
for lane in "${LANE_LIST[@]}"; do
  case "$lane" in
    torch) HAS_TORCH=1 ;;
    mlx) HAS_MLX=1 ;;
    *)
      echo "bench_gemm_paired.sh: unknown comparator lane '$lane' (expected torch and/or mlx)" >&2
      exit 2
      ;;
  esac
done

echo "==> Step 1/3: A/A noise-floor controls (hard max spread ${MAX_SPREAD}x)"

"$BENCH_PAIRED" \
  --format rows:shape,backend,gflops \
  --evidence --clean-env \
  --rounds "$ROUNDS" \
  --max-spread "$MAX_SPREAD" \
  --keys "$KEYS" \
  --label "A/A control: tessl vs tessl (inline f64 parity)" \
  --compare tensorops-bf16_a:tensorops-bf16_b \
  --compare tensorops-f32_a:tensorops-f32_b \
  --out "$OUT_DIR/aa_tessl.json" \
  "tessl_a:${TESSL_SHAPES_ENV}BENCH_ITERS=${ITERS},BENCH_WARMUP=${WARMUP},BENCH_BACKEND_SUFFIX=_a=$BENCH_SWEEP" \
  "tessl_b:${TESSL_SHAPES_ENV}BENCH_ITERS=${ITERS},BENCH_WARMUP=${WARMUP},BENCH_BACKEND_SUFFIX=_b=$BENCH_SWEEP"

if [ "$HAS_TORCH" -eq 1 ]; then
  PY_PREFIX=""
  if [ -n "$PY_SHAPES_ENV" ]; then PY_PREFIX=":${PY_SHAPES_ENV}"; fi
  "$BENCH_PAIRED" \
    --format rows:shape,backend,gflops \
    --evidence --clean-env \
    --rounds "$ROUNDS" \
    --max-spread "$MAX_SPREAD" \
    --keys "$KEYS" \
    --label "A/A control: PyTorch MPS vs PyTorch MPS" \
    --compare mps-bf16_a:mps-bf16_b \
    --compare mps-f32_a:mps-f32_b \
    --out "$OUT_DIR/aa_torch.json" \
    "torch_a${PY_PREFIX}=$PYTHON_BIN $PY_SWEEP --lanes torch --dtypes f32,bf16 --iters $ITERS --warmup $WARMUP --variant-suffix _a" \
    "torch_b${PY_PREFIX}=$PYTHON_BIN $PY_SWEEP --lanes torch --dtypes f32,bf16 --iters $ITERS --warmup $WARMUP --variant-suffix _b"
fi

if [ "$HAS_MLX" -eq 1 ]; then
  PY_PREFIX=""
  if [ -n "$PY_SHAPES_ENV" ]; then PY_PREFIX=":${PY_SHAPES_ENV}"; fi
  "$BENCH_PAIRED" \
    --format rows:shape,backend,gflops \
    --evidence --clean-env \
    --rounds "$ROUNDS" \
    --max-spread "$MAX_SPREAD" \
    --keys "$KEYS" \
    --label "A/A control: MLX vs MLX" \
    --compare mlx-bf16_a:mlx-bf16_b \
    --compare mlx-f32_a:mlx-f32_b \
    --out "$OUT_DIR/aa_mlx.json" \
    "mlx_a${PY_PREFIX}=$PYTHON_BIN $PY_SWEEP --lanes mlx --dtypes f32,bf16 --iters $ITERS --warmup $WARMUP --variant-suffix _a" \
    "mlx_b${PY_PREFIX}=$PYTHON_BIN $PY_SWEEP --lanes mlx --dtypes f32,bf16 --iters $ITERS --warmup $WARMUP --variant-suffix _b"
fi

echo "==> Step 2/3: Precision-matched A/B comparisons (bf16 vs bf16, exact f32 vs f32)"

MATCHED_COMPARES=()
if [ "$HAS_TORCH" -eq 1 ]; then
  MATCHED_COMPARES+=(--compare tensorops-bf16:mps-bf16 --compare tensorops-f32:mps-f32)
fi
if [ "$HAS_MLX" -eq 1 ]; then
  MATCHED_COMPARES+=(--compare tensorops-bf16:mlx-bf16 --compare tensorops-f32:mlx-f32)
fi

PY_PREFIX=""
if [ -n "$PY_SHAPES_ENV" ]; then PY_PREFIX=":${PY_SHAPES_ENV}"; fi

"$BENCH_PAIRED" \
  --format rows:shape,backend,gflops \
  --evidence --clean-env \
  --rounds "$ROUNDS" \
  --max-spread "$MAX_SPREAD" \
  --keys "$KEYS" \
  --label "Precision-matched GEMM (bf16 vs bf16, exact f32 vs f32)" \
  "${MATCHED_COMPARES[@]}" \
  --out "$OUT_DIR/gemm_precision_matched.json" \
  "tessl:${TESSL_SHAPES_ENV}BENCH_ITERS=${ITERS},BENCH_WARMUP=${WARMUP}=$BENCH_SWEEP" \
  "py${PY_PREFIX}=$PYTHON_BIN $PY_SWEEP --lanes $LANES --dtypes f32,bf16 --iters $ITERS --warmup $WARMUP"

echo "==> Step 3/3: Separate accuracy-trading A/B comparisons (tf32-relaxed vs f32)"

TF32_COMPARES=()
if [ "$HAS_TORCH" -eq 1 ]; then
  TF32_COMPARES+=(--compare tensorops-tf32:mps-f32)
fi
if [ "$HAS_MLX" -eq 1 ]; then
  TF32_COMPARES+=(--compare tensorops-tf32:mlx-f32)
fi

"$BENCH_PAIRED" \
  --format rows:shape,backend,gflops \
  --evidence --clean-env \
  --rounds "$ROUNDS" \
  --max-spread "$MAX_SPREAD" \
  --keys "$KEYS" \
  --label "Accuracy-trading GEMM (tf32-relaxed vs f32)" \
  "${TF32_COMPARES[@]}" \
  --out "$OUT_DIR/gemm_tf32_relaxed.json" \
  "tessl:${TESSL_SHAPES_ENV}BENCH_ITERS=${ITERS},BENCH_WARMUP=${WARMUP}=$BENCH_SWEEP" \
  "py${PY_PREFIX}=$PYTHON_BIN $PY_SWEEP --lanes $LANES --dtypes f32 --iters $ITERS --warmup $WARMUP"

echo "All gates passed. Provenance-stamped artifacts written under $OUT_DIR/."
