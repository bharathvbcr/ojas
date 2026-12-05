# Host-device crossings and the open-phase peak, Qwen3.5-2B-Base LoRA (2026-11-29)

Phase 0c of `docs/superpowers/plans/2026-11-29-uma-zero-copy-wiring.md`, run after commit `064b20f`. That commit:

- counts Metal uploads by route (`MetalBackend::upload_counts`);
- makes the AdamW moments with `fill` instead of host zeros plus an upload;
- uploads the base with `Qwen35Params::into_try_map`, so each host tensor is dropped after its upload instead of
  the whole host tower living until the device tower is complete.

Arm `tape-provider` of `ojas-qwen35/tests/gpu_memory_rows.rs`: Qwen3.5-2B-Base, bf16 linears and table, rank 16
LoRA, 28 GiB device budget, activation checkpointing on, one warmup step and three timed steps. One process per
row, under `Lappi-decision/tools/mac_heavy.sh`. `run.sh` here is the driver.

## Questions and decision rules (written before any row was read)

1. **Does the open-phase peak fall?**
   - The reading is `resident_footprint_max_bytes`: the process's lifetime-max `phys_footprint` read at the end
     of the open.
   - The comparison is the 2026-11-08 row (`bench/results/2026-11-08-clip-scale-share/provider.jsonl`): the same
     arm's open at T=2,048 on older code, 7,667,472,408 bytes, n = 1.
   - That row's ojas and tessl differ from today's, so this is a before/after comparison, not a paired A/B.
   - A fall is reported only if all three T=2,048 reps sit below 7,667,472,408 by more than the reps' own spread
     (max minus min).
   - The mechanism predicts a fall of up to the host tower minus its largest tensor: about 4 GB of bf16 minus the
     1.02 GB table (inferred, not measured).
2. **Does the process lifetime peak fall?** The reading is `first_step_footprint_max_bytes`.
   - In the 2026-11-08 row the first step set the lifetime max (7,947,211,264 bytes) above the open
     (7,667,472,408). So the rule is: no lifetime claim at T=2,048 unless this number also falls beyond the spread.
   - T=512 rows are included because a shorter step is more likely to leave the open as the lifetime max. There is
     no old-code row at T=512, so its rows are absolute numbers only.
3. **Bytes copied.** `open_upload_copied_bytes`, `open_upload_adopted_bytes`, `first_step_upload_copied_bytes` and
   `first_step_readback_bytes` are counts, not timings, and are reported as measured.
   - Self-check: `first_step_readback_bytes` must be at least the LoRA gradient set, 15,630,336 values x 4 B =
     62,521,344 B (`bench/results/2026-11-08-clip-scale-share/README.md`, 300 trainable tensors).
   - Any excess is the per-sequence loss scalar and other downloads on the step path.
   - If it is below 62,521,344, the counter or the reasoning is wrong, and no row here is used.
   - `open_upload_adopted_bytes` must be 0, because no product path builds a mapped tensor.
4. **Timings** (`open_ms`, step walls) are recorded but not compared. The machine runs under other sessions' load,
   which is recorded per row.

Two corrections to the text above, found after the run:
- The 2026-11-08 row is arm `tape-provider-clip`, not `tape-provider`. Both arms run the same `tape_provider`
  function, and `clip` is consulted only after the first step, so the open is the same code in both (verified at
  `bea420a` and `064b20f`).
- The 15,630,336 LoRA values are 300 trainable *entries* but 342 bank *leaves*. Each fused B is one leaf per output
  part (`params.rs` `out_parts`: GDN QKV 3 parts, attention Q 2). With 18 GDN and 6 attention layers that adds 42.

## Results (2026-11-30, `064b20f`, tessl `01488db`)

Six processes, three each at T=2,048 and T=512, interleaved (`runs.tsv`). Load before each row was 13.7 to 19.7,
above the plan's gate of 12; it is recorded per row. Each process writes three `ROW` lines (preflight, first step,
ok); the readings below use the `ok` line. `rows.jsonl`, `runs.tsv` and `env.txt` are here.

| T | rep | open footprint max | open transient | first-step footprint max | open uploads copied | step readbacks |
| --: | :-- | --: | --: | --: | --: | --: |
| 2,048 | r1 | 5,871,637,304 | 733,020,832 | 8,001,786,272 | 3,828,326,144 | 343 / 62,521,348 |
| 2,048 | r2 | 5,832,659,720 | 733,020,832 | 7,780,995,440 | 3,828,326,144 | 343 / 62,521,348 |
| 2,048 | r3 | 5,883,188,000 | 732,906,096 | 7,962,448,264 | 3,828,326,144 | 343 / 62,521,348 |
| 512 | r1 | 5,869,277,936 | 733,610,584 | 6,907,482,504 | 3,827,539,712 | 343 / 62,521,348 |
| 512 | r2 | 5,870,474,016 | 733,610,608 | 6,958,158,264 | 3,827,539,712 | 343 / 62,521,348 |
| 512 | r3 | 5,869,081,400 | 733,659,808 | 6,902,141,320 | 3,827,539,712 | 343 / 62,521,348 |
| 2,048 | 2026-11-08 (old code) | 7,667,472,408 | 2,551,203,616 | 7,947,211,264 | not counted | not counted |

Columns: open transient is `resident_footprint_max_bytes - resident_footprint_bytes`; first-step footprint max is
`first_step_footprint_max_bytes`; step readbacks are `first_step_readbacks / first_step_readback_bytes`. All in bytes.

1. **The open-phase peak fell (measured), and attribution to `into_try_map` is inferred.**
   - All three T=2,048 reps sit 1,784,284,408 to 1,834,812,688 bytes below the 2026-11-08 value. That is about 35
     times the reps' own spread of 50,528,280. The mean fall is 1.80 GB (23.5%).
   - The fall is entirely in the transient: 2.55 GB before, 0.73 GB now. The end-of-open footprint is unchanged
     (5.12 GB before, 5.10 to 5.15 GB now).
   - Same weights and device behaviour (measured): bit-equal `first_step_loss` (13.481112), and identical
     `resident_bytes`, `budget_resident_bytes`, `preflight_peak_bytes`, `first_step_peak_bytes` and
     `end_allocated_bytes` in both rows.
   - Not isolated: between the two rows, ojas, tessl (`e5b4f4b` to `01488db`), rustc (1.99.1 to 1.100.0) and macOS
     (27.2 to 27.2.1) all changed. The baseline is n = 1, and no row of the parent commit was run beside these.
   - The transients do not match the mechanism one-to-one. The old one is smaller than the 3.83 GB host tower, and
     the new one is smaller than the 1.02 GB table. So `phys_footprint` does not track the host tower byte for
     byte. The plan's shared-pool footprint check was not run.
2. **The process lifetime peak did not fall.** At T=2,048, `first_step_footprint_max_bytes` straddles the old value
   (+54.6 MB, -166.2 MB, +15.2 MB), so no lifetime claim. The step sets the lifetime peak at both widths. Even at
   T=512 the step peak (6.90 to 6.96 GB) sits about 1.04 to 1.09 GB above the open (5.87 GB).
3. **Bytes.**
   - The self-check passes: 62,521,348 = 62,521,344 of gradients plus one 4-byte loss scalar.
   - The 343 readbacks are 342 gradient leaves plus one loss download (verified by code reading and an exact count
     and byte match; not instrumented).
   - Nothing was adopted without a copy (0 bytes).
   - `budget_resident_bytes - open_upload_copied_bytes` = 125,042,688 = 2 x 15,630,336 x 4 at both widths: the
     AdamW moments are resident but were not uploaded (`fill`, commit 1a).
   - The step uploads the three `U32` arrays (3 x (T-1) x 4 bytes) plus one 4-byte f32 whose source is untraced.
4. **Stop rules (plan §6).**
   - Load phases: condition (a) holds (measured). The open peak is 25 to 27% below the step's lifetime max at
     T=2,048 and about 15% below at T=512; before `064b20f` it was 3.5% below. Condition (b), the open-phase Budget
     peak under 90% of the step preflight, is inferred, not measured: the harness reads no open-phase Budget peak,
     and the bound is about the tower plus the largest tensor, about 4.85 GB. So the rule fires by inference, and
     Phase 4 (load into pool mappings) is not built for this shape.
   - On 2026-11-30 the owner decided to build Phase 4 anyway. The rule's reading above stands; it is not why
     Phase 4 is built.
   - The gradient rule cannot be applied: the rows time no download loop and no scan floor. The only bound is the
     old row's whole AdamW wall, 21.3 ms (0.33% of a T=2,048 step), measured on older code.
