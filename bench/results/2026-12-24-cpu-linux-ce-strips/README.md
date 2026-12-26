# Fused cross-entropy strips: interleaved A/B on Linux x86_64 (2026-12-24)

**Base** is `3bef27af` (the reduction split). **After** adds strips to
`ojas-cpu/src/fused_ce.rs` `fused`.

When the chunk's columns are narrower than the vocabulary, every logit tile
used to be computed three times: once for the row maxima, once for the
exponential sums, and once for the gradient. A strip is
`rows * cols / V` rows of `x` against the whole vocabulary. It uses the
caller's column tiles and keeps all of its tiles across the passes, so each
tile is computed once. Those tiles together are no larger than one
`rows x cols` tile, so the charge (`tile_scratch(rows, cols)`) is unchanged.

Strips are taken only when no bit can move:

- an `F32` weight;
- under Exact, any shape;
- under Fast, only with the portable provider (`sgemm_tile`), and only when
  every strip product, and every row-block product it replaces, is a whole
  call;
- strips of at least `STRIP_MIN_ROWS` = 80 rows.

`bits.txt` dumps every case below from both binaries and compares them byte
for byte. `strips_match_the_per_pass_tiles_bitwise` compares strips with the
per-pass tiles under Exact and Fast, at 1 and 4 threads, with ignored and
collapsed rows.

Linux x86_64, 4 cores, no `target-cpu` flags, rustc 1.100, release, Fast
numerics. The 1-minute load was 1.7–2.5 (`ab/load.txt`), from another
build sharing the host. There were three rounds; odd rounds ran base then
after, even rounds after then base. Each cell is a min of 3 after two
warm-up calls, and `summary.md` takes the minimum over the rounds.

Rows below the floor run the same code as base, so their 4-thread ratios
(0.83–0.96 for `linear_ce`, `sweep_ce_r256` and `sweep_ce_r384`) show this
run's 4-thread noise. Read the 4-thread rows against that band, and lean on
the 1-thread rows.

## Result (after/base)

| case | strip rows | 1 thread fwd / bwd | 4 threads fwd / bwd |
| :-- | --: | :-- | :-- |
| `linear_ce_default_chunk` (1024 rows, the trainer's 1024 x 8192 chunk) | 166 | 0.80 / 0.81 | 0.65 / 0.67 |
| `sweep_ce_r768` | 125 | 0.87 / 0.88 | 0.71 / 0.88 |
| `sweep_ce_r512` | 83 | 1.03 / 1.01 | 0.89 / 0.92 |
| `sweep_ce_r384`, `_r256`, `linear_ce` | below 80, not taken | 0.94–1.01 | 0.83–0.96 |
| `linear_ce_whole_vocab`, `audit_fused_ce_v50304_fast` (one block, unchanged path) | — | 1.00–1.04 | 1.00–1.07 |
| `mul` (control) | — | 0.97–1.01 | 0.93–0.96 |

## The 80-row floor

`sweep-first-pass.txt` is the sweep that set it. It ran 4 threads, two
alternated rounds each, with strips at every height. Strips of 20 rows
(`linear_ce`, from the first full A/B) were 1.89 / 1.70, and the other
heights were:

| strip rows | fwd / bwd |
| --: | :-- |
| 41 | 1.04 / 1.32 |
| 62 | 0.96 / 1.12 |
| 83 | 0.76 / 0.76 |
| 125 | 0.65 / 0.86 |

Every strip product reads its whole vocabulary block of `W`. A short strip
therefore trades the two logit products it saves for more passes over `W`
than the row block made. The floor was measured here only. On macOS,
Fast uses Accelerate and takes no strips; Exact strips there are
unmeasured.

## Reproduce

```bash
# in each tree:
cargo +1.100 test -p ojas-cpu --release --test bench_ops --no-run
OJAS_BENCH_OPS=linear_ce,linear_ce_default_chunk,sweep_ce_r256,sweep_ce_r384,sweep_ce_r512,sweep_ce_r768,linear_ce_whole_vocab,audit_fused_ce_v50304_fast,mul \
  bash run.sh BASE_BENCH_OPS AFTER_BENCH_OPS 3 OUT_DIR
go run scripts/benchreport/main.go cpu-ab-linux OUT_DIR/ab > summary.md   # from the repository root
```

## Files

| file | what |
| :-- | :-- |
| `run.sh` | the runner: interleaved rounds, then a per-case dump byte compare |
| `ab/` | 3 rounds of `bench_ops` per lane at 4 and 1 threads, and `load.txt` |
| `summary.md` | minimum over rounds, base against after |
| `bits.txt` | every case dumped by both binaries at 4 threads, Fast: 62 files, 0 differ |
| `sweep-first-pass.txt` | the 4-thread strip-height sweep, strips at every height |
