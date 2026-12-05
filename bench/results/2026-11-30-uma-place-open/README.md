# The base placed straight onto Metal at open, Qwen3.5-2B-Base LoRA (2026-11-30)

Plan Phase 4 ("Build it"), built as `BackendCore::upload_from` plus `qwen35::place_hf_pinned`
(`docs/superpowers/plans/2026-11-30-lend-host-design.md` section 7). `TapeStepProvider`'s open now decodes every
base tensor on the Metal device thread straight into a new buffer's mapping (`UploadRoute::Sourced`): no host
tensor and no upload copy. Before (commit `064b20f`, `bench/results/2026-11-29-uma-open-crossings/`), it loaded
the whole host tower with `load_hf_pinned`, then uploaded and dropped it one tensor at a time.

Same arm, same driver (`bench/results/2026-11-29-uma-open-crossings/run.sh`), same settings: arm `tape-provider` of
`ojas-qwen35/tests/gpu_memory_rows.rs`, Qwen3.5-2B-Base, bf16 linears and table, rank-16 LoRA, 28 GiB device
budget, activation checkpointing on, one warmup step and three timed steps, three processes each at T=2,048 and
T=512, interleaved, one process per row under `Lappi-decision/tools/mac_heavy.sh`. The comparison rows are the
2026-11-29 directory's six. Its ojas and tessl differ from this run's (the fence merge, tessl `2eb2ee6`, is in this
one), so this is a before/after comparison, not a paired A/B.

## Questions and decision rules (written before any row was read)

1. **Did every base tensor take the sourced route?**
   - Reading: `open_upload_sourced_bytes`, and `open_upload_copied_bytes`.
   - Rule: `open_upload_sourced_bytes` equals the base tower's bytes, and `open_upload_copied_bytes` falls by the
     same amount from the 2026-11-29 rows (3,828,326,144 at T=2,048; 3,827,539,712 at T=512), to what the open
     still uploads from host tensors (RoPE tables, LoRA leaves). Any other result means the open did not take
     the route the code claims, and no row here is used.
   - `open_upload_adopted_bytes` must stay 0.
2. **Did the open-phase peak fall?**
   - Reading: `resident_footprint_max_bytes` (the process's lifetime-max `phys_footprint` at the end of the open)
     and `open_transient` as the 2026-11-29 README computes it.
   - The mechanism predicts a fall of at most the one host tensor 1b still held beside the device tower (the
     1.02 GB bf16 table is the largest), and the 2026-11-29 open transient was about 733 MB (inferred, not
     measured).
   - Rule: a fall is reported only if all three reps at a width sit below the lowest 2026-11-29 rep at that width
     by more than the larger of the two runs' spreads (max minus min).
3. **Did the open get slower?** The decode now writes each value through `Sink::put` on the device thread.
   - Reading: `open_ms`.
   - Rule: a slowdown is reported only if all three reps at a width are slower than the slowest 2026-11-29 rep at
     that width. The machine runs under other sessions' load, recorded per row, so a slowdown inside that bound
     is not claimed either way. A reported slowdown is a reason to measure the sink's per-element path, not to
     change it unmeasured.
4. **Nothing else moved.** `first_step_readback_bytes`, `first_step_lend_bytes` and the step losses are recorded;
   the first-step loss at each width must equal the 2026-11-29 rows' loss bit for bit, because the base values
   are `load_hf`'s bit for bit (`ojas-model/tests/qwen35_place.rs`) and nothing on the step path changed
   numerically. A different loss is traced to its cause (another session's kernel edits in the working tree, or the
   fence merge) before any row here is used.

## Results (2026-11-30, ojas `c927f8c` plus uncommitted work, tessl `2eb2ee6` plus 7 uncommitted files)

Six processes, three each at T=2,048 and T=512, interleaved (`runs.tsv`). The load before each row was 6.2 to 11.3,
lower than the 13.7 to 19.7 of the 2026-11-29 rows. Like those rows, each process writes three `ROW` lines, and the
readings below use the `ok` line. Both trees were dirty, `env.txt` records it: the ojas working tree holds this
change and other sessions' uncommitted work.

| T | rep | open footprint max | open transient | first-step footprint max | open uploads copied | open uploads sourced | step readbacks / lends | open_ms |
| --: | :-- | --: | --: | --: | --: | --: | --: | --: |
| 2,048 | r1 | 4,112,584,040 | 0 | 6,901,485,144 | 63,578,624 | 3,764,747,520 | 0 / 343 (62,521,348 B) | 12,720 |
| 2,048 | r2 | 4,139,683,224 | 0 | 6,951,980,704 | 63,578,624 | 3,764,747,520 | 0 / 343 (62,521,348 B) | 15,216 |
| 2,048 | r3 | 4,140,158,360 | 0 | 6,916,673,136 | 63,578,624 | 3,764,747,520 | 0 / 343 (62,521,348 B) | 19,309 |
| 512 | r1 | 4,139,568,536 | 0 | 6,011,145,936 | 62,792,192 | 3,764,747,520 | 0 / 343 (62,521,348 B) | 16,966 |
| 512 | r2 | 4,138,863,976 | 0 | 6,006,328,968 | 62,792,192 | 3,764,747,520 | 0 / 343 (62,521,348 B) | 13,781 |
| 512 | r3 | 4,138,732,904 | 0 | 5,959,978,656 | 62,792,192 | 3,764,747,520 | 0 / 343 (62,521,348 B) | 12,483 |

Columns as in the 2026-11-29 README. Open transient is `resident_footprint_max_bytes - resident_footprint_bytes`.
Step readbacks / lends are `first_step_readbacks` / `first_step_lends` (`first_step_lend_bytes`).

1. **Every base tensor took the sourced route (measured; rule 1 passes).**
   - `open_upload_sourced_bytes` is 3,764,747,520 in every row.
   - `open_upload_copied_bytes` fell by exactly that amount, to 63,578,624 at T=2,048 (from 3,828,326,144) and
     to 62,792,192 at T=512 (from 3,827,539,712). What is still copied at open is the RoPE tables and the LoRA
     leaves.
   - `open_upload_adopted_bytes` is 0.
2. **The open-phase peak fell (measured; rule 2 passes), by more than the stated mechanism predicted.**
   - **The fall:**
     - At T=2,048 all three reps (4.11 to 4.14 GB) sit 1,692,501,360 to 1,770,603,960 bytes below the lowest
       2026-11-29 rep (5,832,659,720). The larger spread of the two runs is 50,528,280.
     - At T=512 all three reps (4.14 GB) sit 1,729,512,864 to 1,730,348,496 bytes below the lowest (5,869,081,400).
       The larger spread is 1,392,616.
   - **The transient is gone:** 0 in every row, against about 733 MB before. The end-of-open footprint fell too,
     from 5.10 to 5.15 GB to 4.11 to 4.14 GB.
   - **The prediction was too low.** The rule's prediction was a fall of at most one host tensor (1.02 GB). The
     measured fall is about 1.7 GB, roughly 0.73 GB of transient plus about 1.0 GB of end-of-open footprint.
   - **Why it fell further (inferred, not measured):** freed host pages from the old host tower stayed in
     `phys_footprint` after the open, so the old end-of-open footprint carried them. Placing the base never makes
     them. The allocator's retention was not measured.
3. **The open did not get slower (rule 3: no slowdown reported).**
   - T=2,048: 12.7, 15.2 and 19.3 s against 14.8 to 19.0 s.
   - T=512: 12.5, 13.8 and 17.0 s against 16.6 to 18.4 s.
   - Not every rep is slower than the slowest old rep, so no slowdown is claimed. The lower load this time makes
     no speedup claimable either.
4. **Nothing else moved (rule 4 passes).**
   - `first_step_loss` is 13.481112 at T=2,048 and 13.660405 at T=512 in every row. These are the 2026-11-29
     values at the printed precision.
   - `resident_bytes` (4,000,333,824 / 3,999,547,392) and `budget_resident_bytes` (3,953,368,832 / 3,952,582,400)
     equal the 2026-11-29 rows'.
5. **Not pre-registered, reported as observed:**
   - **The process lifetime peak fell as well.** `first_step_footprint_max_bytes` at T=2,048 is 6.90 to 6.95 GB,
     against 7.78 to 8.00 GB, which is 829,014,736 to 1,100,301,128 bytes lower and beyond both runs' spreads. At
     T=512 it is 5.96 to 6.01 GB, against 6.90 to 6.96 GB. That is consistent with the end-of-open fall carrying
     into the step (inferred).
   - **The step reads its gradients and loss by lend, not readback.** `first_step_readbacks` is 0 and
     `first_step_lends` is 343 windows of 62,521,348 bytes, against 343 readbacks of the same bytes on
     2026-11-29. That is `lend_host`'s P3 self-check (`2026-11-30-lend-host-design.md`), passing at 2B.
   - **Not isolated.** Between the two runs, tessl moved from `01488db` to `2eb2ee6` (the fence merge), and both
     trees carry other sessions' uncommitted work. No row of the parent tree was run beside these.
