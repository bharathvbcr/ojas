#!/usr/bin/env python3
"""MLX + PyTorch MPS (MPSGraph) lanes for the fused GEMM epilogue benchmark.

Measures precision-matched `gelu_pytorch_tanh(A @ B + bias)` across the same
shape ladder as `src/bin/bench_epilogue_cost.rs`, verifying numerical parity
against a float64 reference before timing and synchronizing every iteration
(`mx.eval` / `torch.mps.synchronize`).

Intended to run interleaved with `bench_epilogue_cost --rows` under
`bench_paired --format rows:shape,backend,median_ms --evidence --max-spread 1.25`:

  python3 bench/epilogue_cost_mlx.py --lanes mlx,torch --dtypes bf16,f32 --iters 30 --warmup 10
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

# (M, N, K, label) — must match SHAPES in src/bin/bench_epilogue_cost.rs.
SHAPES = [
    (512, 512, 512, "512x512x512"),
    (1024, 1024, 1024, "1024x1024x1024"),
    (2048, 2048, 512, "2048x2048x512"),
]

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_CUBIC = 0.044715


def shapes_from_env():
    """BENCH_SHAPES="MxNxK,..." — same override bench_epilogue_cost honours."""
    raw = os.environ.get("BENCH_SHAPES")
    if not raw:
        return None
    out = []
    for spec in filter(None, (x.strip() for x in raw.split(","))):
        parts = spec.split("x")
        if len(parts) != 3:
            raise SystemExit(f"BENCH_SHAPES entry must be MxNxK, got {spec!r}")
        m, n, k = (int(v.strip()) for v in parts)
        if m <= 0 or n <= 0 or k <= 0:
            raise SystemExit(f"BENCH_SHAPES entry {spec!r} has a non-positive dimension")
        out.append((m, n, k, f"{m}x{n}x{k}"))
    if not out:
        raise SystemExit("BENCH_SHAPES is set but parsed to no shapes")
    return out


def gelu_tanh_scalar(x):
    """Exact float64 `gelu_pytorch_tanh` reference."""
    inner = SQRT_2_OVER_PI * (x + GELU_CUBIC * x * x * x)
    return 0.5 * x * (1.0 + math.tanh(inner))


def parity_tolerance(dtype):
    """`(abs_tol, rel_tol)` against the float64 reference."""
    if dtype == "bf16":
        return 2e-2, 2e-2
    return 1e-3, 1e-3


def check_parity_values(lane, dtype, got_flat, ref_flat):
    """Verify every value is finite, not all-zero, and within tolerance."""
    if not got_flat or len(got_flat) != len(ref_flat):
        raise SystemExit(f"{lane}: parity length mismatch ({len(got_flat)} vs {len(ref_flat)})")
    abs_tol, rel_tol = parity_tolerance(dtype)
    max_err = 0.0
    all_zero = True
    for idx, (g, r) in enumerate(zip(got_flat, ref_flat)):
        g_f = float(g)
        r_f = float(r)
        if not math.isfinite(g_f) or not math.isfinite(r_f):
            raise SystemExit(f"{lane}: element {idx} is non-finite ({g_f} vs {r_f})")
        if g_f != 0.0:
            all_zero = False
        err = abs(g_f - r_f)
        if err > max_err:
            max_err = err
        tol = abs_tol + rel_tol * abs(r_f)
        if err > tol:
            raise SystemExit(
                f"{lane}: parity failure at element {idx}: got {g_f}, ref {r_f}, "
                f"err={err:.3e} > tol={tol:.3e}"
            )
    if all_zero:
        raise SystemExit(f"{lane}: output is all zero")
    return max_err


def _sample_ref(a_np, b_np, bias_np, sample_count=64):
    """Float64 reference at strided output coordinates `(i, j)`."""
    import numpy as np

    m, k = a_np.shape
    _, n = b_np.shape
    coords = [(0, 0), (m - 1, n - 1), (0, n - 1), (m - 1, 0)]
    for s in range(max(0, sample_count - 4)):
        coords.append(((s * 7919 + 13) % m, (s * 104729 + 7 * s + 3) % n))
    ref = []
    for i, j in coords:
        dot = float(np.dot(a_np[i].astype(np.float64), b_np[:, j].astype(np.float64)))
        ref.append(gelu_tanh_scalar(dot + float(bias_np[j])))
    return coords, ref


def bench_mlx(shapes, warmup, iters, dtype="f32"):
    import mlx.core as mx
    import numpy as np

    mdt = {"f32": mx.float32, "bf16": mx.bfloat16}[dtype]
    rows = []
    for (m, n, k, label) in shapes:
        rng = np.random.default_rng(1234)
        a_np = (rng.uniform(-1.0, 1.0, (m, k)) * 0.05).astype(np.float32)
        b_np = (rng.uniform(-1.0, 1.0, (k, n)) * 0.05).astype(np.float32)
        bias_np = (rng.uniform(-1.0, 1.0, (n,)) * 0.25).astype(np.float32)

        a = mx.array(a_np).astype(mdt)
        b = mx.array(b_np).astype(mdt)
        bias = mx.array(bias_np).astype(mdt)
        mx.eval(a, b, bias)

        def epilogue_op():
            x = mx.matmul(a, b) + bias
            inner = SQRT_2_OVER_PI * (x + GELU_CUBIC * x * x * x)
            return 0.5 * x * (1.0 + mx.tanh(inner))

        # Pre-timing parity check.
        out = epilogue_op()
        mx.eval(out)
        out_np = np.array(out.astype(mx.float32), copy=False)
        if not np.all(np.isfinite(out_np)):
            raise SystemExit(f"{label}/mlx-{dtype}: non-finite output detected")
        coords, ref = _sample_ref(a_np, b_np, bias_np)
        got = [float(out_np[i, j]) for (i, j) in coords]
        max_err = check_parity_values(f"{label}/mlx-{dtype}", dtype, got, ref)

        for _ in range(warmup):
            mx.eval(epilogue_op())
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            mx.eval(epilogue_op())
            samples.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(samples)
        rows.append(
            dict(
                shape=label,
                backend="mlx-" + dtype,
                runtime="mlx",
                precision=dtype,
                arm="fused",
                m=m,
                n=n,
                k=k,
                median_ms=med,
                best_ms=min(samples),
                parity_max_err=max_err,
            )
        )
        print(
            f"{label:<14} {'mlx-'+dtype:<24} median={med:8.3f} ms  best={min(samples):8.3f} ms  "
            f"parity_err={max_err:.2e}",
            file=sys.stderr,
        )
    return rows


def bench_torch(shapes, warmup, iters, dtype="f32"):
    import numpy as np
    import torch
    import torch.nn.functional as F

    tdt = {"f32": torch.float32, "bf16": torch.bfloat16}[dtype]
    if not torch.backends.mps.is_available():
        raise SystemExit("torch MPS unavailable; cannot run MPSGraph epilogue lane")
    dev = torch.device("mps")
    rows = []
    for (m, n, k, label) in shapes:
        rng = np.random.default_rng(1234)
        a_np = (rng.uniform(-1.0, 1.0, (m, k)) * 0.05).astype(np.float32)
        b_np = (rng.uniform(-1.0, 1.0, (k, n)) * 0.05).astype(np.float32)
        bias_np = (rng.uniform(-1.0, 1.0, (n,)) * 0.25).astype(np.float32)

        a = torch.from_numpy(a_np).to(device=dev, dtype=tdt)
        b = torch.from_numpy(b_np).to(device=dev, dtype=tdt)
        bias = torch.from_numpy(bias_np).to(device=dev, dtype=tdt)
        torch.mps.synchronize()

        def epilogue_op():
            return F.gelu(torch.matmul(a, b) + bias, approximate="tanh")

        # Pre-timing parity check.
        out = epilogue_op()
        torch.mps.synchronize()
        out_np = out.to(torch.float32).cpu().numpy()
        if not np.all(np.isfinite(out_np)):
            raise SystemExit(f"{label}/mps-{dtype}: non-finite output detected")
        coords, ref = _sample_ref(a_np, b_np, bias_np)
        got = [float(out_np[i, j]) for (i, j) in coords]
        max_err = check_parity_values(f"{label}/mps-{dtype}", dtype, got, ref)

        for _ in range(warmup):
            epilogue_op()
            torch.mps.synchronize()
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            epilogue_op()
            torch.mps.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(samples)
        rows.append(
            dict(
                shape=label,
                backend="mps-" + dtype,
                runtime="torch",
                precision=dtype,
                arm="fused",
                m=m,
                n=n,
                k=k,
                median_ms=med,
                best_ms=min(samples),
                parity_max_err=max_err,
            )
        )
        print(
            f"{label:<14} {'mps-'+dtype:<24} median={med:8.3f} ms  best={min(samples):8.3f} ms  "
            f"parity_err={max_err:.2e}",
            file=sys.stderr,
        )
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out")
    ap.add_argument("--lanes", default="mlx,torch")
    ap.add_argument("--dtypes", default="bf16,f32")
    args = ap.parse_args(argv)

    if args.iters < 1:
        raise SystemExit(f"--iters must be >= 1, got {args.iters}")
    if args.warmup < 0:
        raise SystemExit(f"--warmup must be >= 0, got {args.warmup}")

    lanes = [x.strip() for x in args.lanes.split(",") if x.strip()]
    unknown = [x for x in lanes if x not in ("mlx", "torch")]
    if not lanes or unknown:
        raise SystemExit(f"--lanes: unknown lane(s) {unknown}; expected mlx and/or torch")

    dtypes = [x.strip() for x in args.dtypes.split(",") if x.strip()]
    bad = [x for x in dtypes if x not in ("f32", "bf16")]
    if not dtypes or bad:
        raise SystemExit(f"--dtypes: unknown dtype(s) {bad}; expected f32 and/or bf16")

    shapes = shapes_from_env() or SHAPES
    rows = []
    for dt in dtypes:
        if "mlx" in lanes:
            rows += bench_mlx(shapes, args.warmup, args.iters, dt)
        if "torch" in lanes:
            rows += bench_torch(shapes, args.warmup, args.iters, dt)

    out = json.dumps(rows, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(out)
    else:
        print(out)


if __name__ == "__main__":
    main()
