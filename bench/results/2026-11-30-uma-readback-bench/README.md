# Metal readback against one host copy, and the 2B gradient set's readback share (2026-11-30)

`ojas-metal/tests/uma_readback_bench.rs`, both ignored arms, run once:
`cargo test --release -p ojas-metal --test uma_readback_bench -- --ignored --nocapture --test-threads=1`,
15 reps per arm (`OJAS_UMA_BENCH_REPS` unset), one process under `Lappi-decision/tools/mac_heavy.sh`.
The test's module docs define the arms:
- `a0` is one host-to-host copy, then the gradient scan's consumer.
- `a1` and `a1b` are `MetalBackend::download`, then the consumer; `a1b` is the A/A twin of `a1`.
- `s0` scans host copies already in memory.

The bench was written for plan item 1d (`docs/superpowers/plans/2026-11-29-uma-zero-copy-wiring.md`, P0 in
`docs/superpowers/plans/2026-11-30-lend-host-design.md`): would a single-hop readback be worth building? 1d was
withdrawn before this run, because `lend_host` replaced the step's gradient readbacks with in-place lends (343 lends, 0
readbacks per 2B step, `bench/results/2026-11-30-uma-place-open/`). No decision rests on these rows. They record that
the bench runs, and what the replaced path cost.

Environment: Apple M5 Pro, 64 GiB, macOS 27.2.1, rustc 1.100.0. ojas at `3047e79` (the working tree held only test and
doc edits outside ojas-metal), tessl at `7eae28d`. Load average before and after the bench: 14.95 and 15.50 (1 min), from
other sessions. The medians below come from a loaded machine and are not a speed claim.

Files: `rows.jsonl` (375 samples, one per arm and rep), `summary.jsonl` (min, median, max per size and arm).

## Medians (ns)

| size | bytes | a0 (one copy) | a1 (download) | a1b (A/A twin) | a1 - a0 | a1 - a1b |
| :-- | --: | --: | --: | --: | --: | --: |
| lora_entry | 131,072 | 21,834 | 36,125 | 38,584 | 14,291 | -2,459 |
| logits_row | 993,280 | 163,792 | 191,375 | 190,291 | 27,583 | 1,084 |
| 1MB | 1,048,576 | 170,208 | 203,042 | 210,000 | 32,834 | -6,958 |
| 16MB | 16,777,216 | 2,793,459 | 3,237,167 | 3,339,917 | 443,708 | -102,750 |
| grad_set | 62,521,344 | 10,523,458 | 12,390,292 | 12,416,791 | 1,866,834 | -26,499 |
| 66MB | 69,206,016 | 11,604,041 | 13,289,958 | 13,491,292 | 1,685,917 | -201,334 |
| 170MB | 178,257,920 | 28,851,667 | 33,380,125 | 33,210,833 | 4,528,458 | 169,292 |

At 1 MB and above, the download is 14 to 20% slower than one host copy, and the A/A gap is under 3.5% at every such
size, so the difference is above the noise of this run.

## The 2B LoRA gradient set, read leaf by leaf

| arm | median (ns) | min | max |
| :-- | --: | --: | --: |
| s0 (scan of host copies) | 9,166,125 | 8,735,916 | 9,506,000 |
| a0 (copy, then scan) | 10,431,958 | 10,067,917 | 10,916,709 |
| a1 (download, then scan) | 17,614,167 | 15,175,125 | 20,484,833 |
| a1b (A/A twin) | 16,813,834 | 15,092,792 | 20,708,750 |

`COUNTS` for one `a1` pass: 342 readbacks of 62,521,344 bytes, 0 read waits, 0 sync waits.

`a1 - s0` is 8.4 ms (`a1b - s0` 7.6 ms): the per-step cost of reading the gradients by download, which the step paid
until `lend_host`. Against the 2B step walls of `bench/results/2026-11-29-uma-open-crossings` (mean 1.77 to 2.09 s at
T=512, 6.01 to 7.63 s at T=2,048), that is 0.1 to 0.5% of a step. That is under the plan's 1% rule, so 1d would not have
been built on these numbers either. It is inferred, not measured, that the step walls of a loaded run and this
loaded bench combine this way.
