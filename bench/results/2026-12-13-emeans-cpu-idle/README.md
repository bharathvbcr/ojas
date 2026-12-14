# 2026-12-13 — `ojas-cluster` `e-means` vs Fixed & Matched-Tolerance Lloyd on Linux x86_64 CPU

Interleaved A/B benchmark comparing fixed 25-iteration Lloyd's $k$-means (`tol = 0.0`), matched-tolerance Lloyd's $k$-means (`tol = 1e-4`), and scaling-law `e-means` (`canonical_v1`, `nepochs = 2.0` and `2.6`) on Linux x86_64 (`CpuMath::Fast`, AVX2+FMA) with the 10% timing-spread noise gate (`spread_pct > 10.0%` flagged as `noisy - not quoted`) and separated CPU-vs-CPU and GPU-vs-GPU speedup columns.

Raw machine-readable and human-readable log: [`emeans_linux_cpu.txt`](emeans_linux_cpu.txt).

## Reproduction Command

```sh
cargo run --release -p ojas-cluster --example emeans_bench | tee bench/results/2026-12-13-emeans-cpu-idle/emeans_linux_cpu.txt
```

To capture the same-hardware Apple Silicon Metal 4 GPU baseline (`Lloyd 25-iter (Metal::F32)`, `Lloyd tol=1e-4 (Metal::F32)`, and optional `PyTorch::MPS` alongside Metal `e-means`), run the same command on an idle Apple Silicon macOS host until `SPREAD_GATE` reports `noisy_rows=0` for both shapes.

Benchmark driver: [`ojas-cluster/examples/emeans_bench.rs`](../../../ojas-cluster/examples/emeans_bench.rs).

## Machine, Toolchain & Load Conditions

| Field | Value |
| :--- | :--- |
| CPU | Intel(R) Xeon(R) CPU @ 2.30GHz (`x86_64`) |
| GPU | None (Linux x86_64 sandbox; `metal_4_gpu: skipped`, `external_gpu_baseline: skipped`) |
| OS | Linux (`x86_64`) |
| Rustc | `rustc 1.100.1 (20ddd0171 2026-11-25)` |
| CPU Pool | `pool = 4`, `host_available_parallelism = 4`, `simd_backend = avx2-fma` |
| Memory Budget | `Budget::new(4 GiB)` (`peak_budget_bytes = 189,091,844`, `live_budget_bytes_before_drop = 0`, `live_budget_bytes_after_drop = 0`) |
| Host Load Average | `3.55 3.61 1.95` at start (4-vCPU VM), `3.87 3.72 2.24` after Shape A, `3.06 3.48 2.52` after Shape B |
| Spread Noise Gate | `spread_pct > 10.0%` flagged as `noisy - not quoted` |

> [!NOTE]
> This capture was run on a CPU-only Linux x86_64 host to validate the updated harness (matched-tolerance `Lloyd tol=1e-4`, 10% spread gate, and separated CPU/GPU speedup columns). Because no Apple Silicon Metal 4 GPU is present on this host, `gpu_sp_min` / `gpu_sp_med` are reported as `n/a`; idle Apple Silicon GPU-vs-GPU numbers remain pending a capture on an idle Mac.

---

## Shape A Results (`n = 100_000, d = 128, k = 1024`)

- **Seed:** `0x2026111001281024`, Forgy initial `MSE (f64) = 0.530833`
- **Spread gate:** `ok_rows = 4`, `noisy_rows = 0` (all contenders `0.9%–5.4%` spread)

| Contender | `iters` | `min_ms` | `median_ms` | `max_ms` | `spread_ms (%)` | `status` | `MSE (f64)` | `MSE vs Lloyd` | `cpu_sp_min` | `cpu_sp_med` | `gpu_sp_min` | `gpu_sp_med` | `non_empty` | `revived` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Lloyd 25-iter (CpuMath::Fast)` | 25 | 10121.06 | 10243.88 | 10353.79 | 232.73 (2.3%) | `ok` | 0.228053 | +0.00% (1.0000x) | 1.00x | 1.00x | n/a | n/a | 982/1024 | 0 |
| `Lloyd tol=1e-4 (CpuMath::Fast)` | 25 | 10183.10 | 10195.66 | 10277.99 | 94.89 (0.9%) | `ok` | 0.228053 | +0.00% (1.0000x) | 0.99x | 1.00x | n/a | n/a | 982/1024 | 0 |
| `e-means T=2.0 (CpuMath::Fast)` | 2 | 1013.51 | 1045.63 | 1056.15 | 42.64 (4.2%) | `ok` | 0.170040 | -25.44% (0.7456x) | 9.99x | 9.80x | n/a | n/a | 1024/1024 | 532 |
| `e-means T=2.6 (CpuMath::Fast)` | 3 | 1322.64 | 1336.35 | 1394.11 | 71.47 (5.4%) | `ok` | 0.160376 | -29.68% (0.7032x) | 7.65x | 7.67x | n/a | n/a | 1024/1024 | 588 |

---

## Shape B Results (`n = 65_536, d = 512, k = 1024`)

- **Seed:** `0x2026111005121024`, Forgy initial `MSE (f64) = 0.610870`
- **Spread gate:** `ok_rows = 3`, `noisy_rows = 1` (`e-means T=2.0` had one round-3 spike to `2622.53 ms`, `18.6%` spread, flagged `noisy - not quoted`)

| Contender | `iters` | `min_ms` | `median_ms` | `max_ms` | `spread_ms (%)` | `status` | `MSE (f64)` | `MSE vs Lloyd` | `cpu_sp_min` | `cpu_sp_med` | `gpu_sp_min` | `gpu_sp_med` | `non_empty` | `revived` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Lloyd 25-iter (CpuMath::Fast)` | 25 | 22277.57 | 22317.90 | 22996.29 | 718.72 (3.2%) | `ok` | 0.248275 | +0.00% (1.0000x) | 1.00x | 1.00x | n/a | n/a | 953/1024 | 0 |
| `Lloyd tol=1e-4 (CpuMath::Fast)` | 14 | 12439.42 | 12549.35 | 12598.91 | 159.49 (1.3%) | `ok` | 0.248275 | +0.00% (1.0000x) | 1.79x | 1.78x | n/a | n/a | 953/1024 | 0 |
| `e-means T=2.0 (CpuMath::Fast)` | 2 | 2211.96 | 2217.75 | 2622.53 | 410.57 (18.6%) | `noisy - not quoted` | 0.197876 | -20.30% (0.7970x) | 10.07x | 10.06x | n/a | n/a | 1023/1024 | 801 |
| `e-means T=2.6 (CpuMath::Fast)` | 3 | 2529.99 | 2556.30 | 2622.22 | 92.23 (3.6%) | `ok` | 0.179865 | -27.55% (0.7245x) | 8.81x | 8.73x | n/a | n/a | 1023/1024 | 654 |

---

## Verified Observations

1. **Matched-Tolerance Early Stopping (`tol = 1e-4`) Matters on Shape B:** On Shape B (`65.5k x 512, k = 1024`), `Lloyd tol=1e-4` converges in `14` passes (`12439.42 ms` `min_ms`, `1.3%` spread) with the exact same `0.248275` `f64` MSE as unconditional 25-pass Lloyd (`22277.57 ms`, `1.79x` slower). Against matched-tolerance `Lloyd tol=1e-4`, `e-means T=2.6 (CpuMath::Fast)` (`ok`, `3.6%` spread) is **4.92x faster (`min_ms`) / 4.91x faster (`median_ms`)** while achieving **27.55% lower `f64` MSE** (`0.179865` vs `0.248275`).
2. **Exact Cross-Platform Objective Parity & Repeat Bit-Identity:** Every contender recorded `unique_centroid_hashes = 1` across warmup + 5 timed rounds (`6` runs per contender) and matched the exact `f64` MSE values recorded on Apple M5 Pro (`0.530833` / `0.610870` Forgy init; `0.228053` / `0.248275` Lloyd; `0.170040` / `0.160376` and `0.197876` / `0.179865` `e-means`).
3. **10% Spread Noise Gate:** On Shape B, `e-means T=2.0` experienced a single round-3 outlier (`18.6%` spread) and was automatically flagged `noisy - not quoted` instead of being quoted as a clean speedup.
