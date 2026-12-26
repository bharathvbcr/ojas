# Reduction passes back on the pool: interleaved A/B on Linux x86_64 (2026-12-24)

**Base** is `main` at `6cd9e084`. **After** adds `scoped::reduce_into` /
`reduce_into_n`, which skip the 2 MiB small-output cut that `chunks_into_n`
applies (it runs any pass whose outputs total at most 2 MiB on the calling
thread). That cut was measured on elementwise triads; it also serialized
passes whose small output sums a large input. The passes moved to the
reduction variant are:

- fused cross-entropy row maxima, exponential sums and collapsed-row sums;
- the one-row GEMV (kept serial below `TASK_MACS` multiply-adds, where four
  threads lost to one in October);
- the conv1d and gated RMSNorm weight gradients and the GDN log-decay sums;
- the RMSNorm weight gradient and the layer, batch and group norm
  weight/bias columns;
- the axis min/max reduction and `sequence_log_probs`.

Each output value is still computed whole by one task over the pieces
`pieces()` cuts, so only which thread runs a piece changes. No bit moves:
`bits.txt` dumps every case below from both binaries at 4 threads and
compares them byte for byte.

Linux x86_64, 4 cores, no `target-cpu` flags, rustc 1.100, release, Fast
numerics. The 1-minute load was 0.0–1.3 (`ab/load.txt`). There were three
rounds; odd rounds ran base then after, even rounds after then base. Each
cell is a min-of-N inside one process after two warm-up calls, and
`summary.md` takes the minimum over the rounds. Ratios between 0.9 and 1.1
are not changes. `mul`, `add` and every 1-thread row are controls.

## Result (4 threads, after/base)

| case | ratio |
| :-- | --: |
| `gdn_decay` bwd | 0.46 |
| decode linears fwd (`linear_dec_up`, `_down`; 1.5M multiply-adds) | 0.47–0.48 |
| `gated_rms` bwd, `audit_gated_rms_bwd_qwen` | 0.61–0.65 |
| `audit_rms_bwd_8192x2048`, `_65536x128` | 0.68, 0.79 |
| `linear_ce_whole_vocab` fwd | 0.88 |
| `conv1d` bwd, `audit_conv1d_silu_bwd_qwen` | 0.88–0.89 |
| `linear_dec_qkvo` fwd (590k multiply-adds, stays serial) | 1.00 |
| controls | 0.93–1.04 |

## Reproduce

```bash
# in each tree:
cargo +1.100 test -p ojas-cpu --release --test bench_ops --no-run
bash run.sh BASE_BENCH_OPS AFTER_BENCH_OPS 3 OUT_DIR
go run scripts/benchreport/main.go cpu-ab-linux OUT_DIR/ab > summary.md   # from the repository root
```

## Files

| file | what |
| :-- | :-- |
| `run.sh` | the runner: interleaved rounds, then a per-case dump byte compare |
| `ab/` | 3 rounds of `bench_ops` per lane at 4 and 1 threads, and `load.txt` |
| `summary.md` | minimum over rounds, base against after |
| `bits.txt` | every case dumped by both binaries at 4 threads, Fast: 88 files, 0 differ |
