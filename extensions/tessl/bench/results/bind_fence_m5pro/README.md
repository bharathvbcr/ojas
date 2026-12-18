# What the `SharedBuf` fence costs a bind and a map (M5 Pro, 2026-11-30)

The w11 fence merge (`2eb2ee6`) put a fence check on every owned bind and every host map. The
"+0.45 ns per bind" quoted for it was recorded nowhere. The ojas owner review of 2026-11-30 (D1)
kept per-bind stamping and asked for a paired measurement, under a rule fixed before any number
was read: change nothing unless the plain-bind delta is above the control spread **and**, times
the binds of a Qwen3.5-2B step, above 0.1% of that step.

## What ran

- `src/bin/bench_bind_fence.rs` (the file from `c429412`, identical in `7eae28d`): 4096 binds in
  one open command buffer and 256 map/unmap pairs, on a plain pooled buffer and on one that backs
  a `SharedBuf`, each the minimum of 15 repeats, in ns.
- Three lanes in `bench_paired --format metrics --evidence --rounds 8`, interleaved per round:
  - `before`: tessl `01488db` (the merge's parent) with ojas `1100a98`, plus the bench file;
  - `after`: tessl `7eae28d` with ojas `3047e79`;
  - `control`: the `after` binary again, so `control/after` is the noise floor.
- Each arm was built from a `git archive` of its commits into its own target dir. `run.sh` is the
  driver; `bins.sha256` shows the two binaries differ. A first run with one shared target dir
  produced two identical binaries (cargo kept the first arm's build) and was discarded.
- 2026-11-30 19:15 UTC, load 14.3 (1 min) on 18 cores, under other sessions' work.

`bench_paired` published nothing (`attempt.json`: `not_published`): seven of its ratio series
spread more than its 1.10x bound, all of them in `bind_fenced`, `map_plain` or `map_fenced`, mostly
from single control rounds under load. The `bind_plain_ns` series, the one the rule reads, stayed
inside the bound in both `after/before` and `control/after`. The raw per-lane output of all 24 runs
is in `lanes/`, and `metrics.txt` lists every `METRIC` line as `round lane metric value`. The
numbers below are computed from `metrics.txt`, paired by round (n = 8).

## Results

| Metric | before | after | control | after/before, median [min, max] | control/after | after − before, ns |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `bind_plain_ns` | 3.077 | 3.550 | 3.555 | 1.154 [1.146, 1.187] | 1.002 [0.978, 1.023] | 0.473 [0.448, 0.569] |
| `bind_fenced_ns` | 3.077 | 7.843 | 7.838 | 2.556 [2.528, 2.683] | 0.997 [0.946, 1.213] | 4.776 [4.740, 5.188] |
| `map_plain_ns` | 41.664 | 45.654 | 45.656 | 1.103 [1.046, 1.207] | 1.009 [0.900, 1.237] | 4.233 [1.953, 8.629] |
| `map_fenced_ns` | 39.875 | 49.154 | 48.828 | 1.226 [1.215, 1.249] | 1.002 [0.977, 1.241] | 9.035 [8.625, 9.930] |

Lane columns are medians over the 8 rounds. Before the merge a `SharedBuf`'s buffer had no fence,
so its bind cost what a plain bind did.

- **A plain bind costs 0.47 ns more** (8 of 8 rounds slower, 1.146x to 1.187x), against a control
  spread of 0.978x to 1.023x. The quoted +0.45 ns is reproduced.
- **A fenced bind costs 4.31 ns more than a plain one** after the merge (median of the per-round
  `after` differences, [4.22, 4.65]). This comes from `bind_fenced_ns`, a series `bench_paired`
  refused for its control spread (one control round at 1.213x), so it is a recorded figure, not a
  published one.
- The map deltas are a few ns, and their control spread is wide; they are recorded, not used.

## The rule

Dispatches per 2B step come from ojas `bench/results/2026-11-30-bind-fence-dispatches` (the
`tape-provider` arm of `ojas-qwen35/tests/gpu_memory_rows.rs`, Qwen3.5-2B-Base, rank 16 LoRA,
checkpointing on): 13,055 per step at T=512 and 13,304 at T=2,048, the same in each of the three
timed steps. The fastest timed steps in those rows were 2,035.9 ms and 6,243.8 ms.

- A dispatch binds into a 31-slot argument table (`src/dispatch.rs`, `Binder::valid_index`). That
  a dispatch binds each slot at most once, so at most 31 binds, is inferred, not counted.
- Upper bound at T=512: 13,055 × 31 × 0.569 ns (the largest per-round delta) = 230 µs, which is
  **0.0113%** of the fastest step. At T=2,048: 235 µs, **0.0038%**.
- ojas binds no fenced buffer in that step, so the 4.3 ns fenced cost does not enter. The only
  fence install is `SharedBuf::new` (`src/shared_buf.rs:377`), reached only through
  `SharedAlloc::new` (`:843`), which no tessl library path calls (only `bench_bind_fence` and
  tests); no ojas library source calls it (`rg -uu` over the `src/` of `ojas-metal`,
  `ojas-model`, `ojas-qwen35` and `ojas-core`); and the 2B rows record 0 adopted upload bytes at
  open and in the first step, adoption being how a `SharedBuf` would reach an ojas tensor. The step's 343 lends add at most 343 × 9.93 ns = 3.4 µs if
  each took one fenced map.

The delta is real and above the control spread, but it is about a ninth of the 0.1% bar even
under the upper bound. **Outcome: nothing changes**; per-bind stamping stays as merged.
