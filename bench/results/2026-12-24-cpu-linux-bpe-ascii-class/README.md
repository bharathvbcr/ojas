# GPT-2 pre-tokenizer: ASCII class masks (2026-12-24)

**Base** is `f16c40dd`. **After** changes two things in `ojas-data`:

- **ASCII class masks.** `gpt2_class::is_letter`, `is_number` and
  `is_space` answer codepoints below U+0080 from a `u128` mask. The mask is
  built at compile time from the same `LETTER`, `NUMBER` and `SPACE` ranges
  that the binary search reads, so a character never reaches the search of
  about 690 ranges unless it is outside ASCII.
- **Contraction checks.** `next_piece_end` tries the seven contraction
  prefixes only when the piece starts with `'`.

The ids cannot change. `ascii_masks_match_the_range_search` checks every
`char` against the range search, and every run below prints the same
`ids_fnv`. The existing `gpt2_split` and tiktoken tests pass.

The bench is `ojas-data/tests/bpe_bench.rs` (ignored). It uses the tracked
GPT-2 vocabulary (`ojas-data/testdata/gpt2`) over its 4 MiB of generated
English-like text, which is ASCII. Each run is the fastest of 5 per row.
There were six rounds, alternating which lane ran first; `summary.md`
takes each lane's best.

Linux x86_64, rustc 1.100, release, one thread. The 1-minute load was
0.5–0.7 (in `runs.txt`). Decode does not touch the changed code; it is the
control. Text with more non-ASCII characters gains less. The FineWeb corpus
that `bench/bpe_throughput.rs` reads was not on this machine.

## Reproduce

```bash
# in each tree:
cargo +1.100 test -p ojas-data --release --test bpe_bench --no-run
OJAS_GPT2_DIR=ojas-data/testdata/gpt2 OJAS_BPE_BENCH_RUNS=5 BPE_BENCH_BIN --ignored --nocapture --test-threads=1
```

## Files

| file | what |
| :-- | :-- |
| `runs.txt` | six rounds per lane, each with the 1-minute load before it |
| `summary.md` | best per lane and row, and the id hash of every run |
