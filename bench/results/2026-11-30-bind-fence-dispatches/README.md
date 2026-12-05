# Kernel dispatches per Qwen3.5-2B step, for the bind-fence rule (2026-11-30)

Owner review D1 (`docs/superpowers/plans/2026-11-30-lend-host-design.md`, section 8) kept tessl's
per-bind fence stamping and fixed a rule before any number was read: change nothing unless the
plain-bind delta is above the control spread and, times the binds of a 2B step, above 0.1% of
that step. The per-bind cost is measured in tessl (`bench/results/bind_fence_m5pro/`: +0.47 ns
median, at most 0.569 ns in any round). These rows give the other factor.

## What ran

The `tape-provider` arm of `ojas-qwen35/tests/gpu_memory_rows.rs` at ojas `73c5cb6` plus the change
that adds `dispatches_step1`..`dispatches_step3` (`MetalBackend::dispatches` around each timed
step), with tessl `2ac2ba5`: Qwen3.5-2B-Base, bf16 linears and table, rank 16 LoRA,
28 GiB device budget, activation checkpointing on, one warmup step and three timed steps, one
process per row at T=2,048 then T=512. `run.sh` is the open-crossings driver, unchanged apart from
its header, run with `REPS=1`. `env.txt`, `runs.tsv`, the per-row logs and `rows.jsonl` are as
the driver wrote them. `env.txt`'s three dirty files were that harness change (its sha1 there
is the committed file's), this folder and a design doc no build reads.

## Results

| T | dispatches per step (steps 1, 2, 3) | step walls, ms | fastest |
| ---: | :--- | :--- | ---: |
| 512 | 13,055, 13,055, 13,055 | 2,470.6, 2,035.9, 2,058.5 | 2,035.9 |
| 2,048 | 13,304, 13,304, 13,304 | 6,312.5, 6,243.8, 6,856.0 | 6,243.8 |

The dispatch counts are exact and the same in every step. The walls are one row each under other
sessions' load (11 to 13, 1 min); they are used only as the denominator, and the fastest step is
the conservative one.

## The rule

A dispatch binds into tessl's 31-slot argument table; that it binds each slot at most once, so at
most 31 binds, is inferred, not counted.

- T=512: 13,055 × 31 × 0.569 ns = 230 µs, **0.0113%** of 2,035.9 ms.
- T=2,048: 13,304 × 31 × 0.569 ns = 235 µs, **0.0038%** of 6,243.8 ms.

The step binds no fenced buffer, so the fenced bind cost does not enter: tessl installs a fence only
in `SharedBuf::new`, reached only through `SharedAlloc::new`, which neither a tessl library path
nor an ojas library source calls (`rg -uu`), and these rows record 0 `open_upload_adopted_bytes`
and 0 `first_step_upload_adopted_bytes`. Even the upper bound is about a ninth of the 0.1% bar, so
the outcome is **no change**.
