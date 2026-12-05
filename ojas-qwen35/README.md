# ojas-qwen35

The host-neutral half of ojas's Qwen3.5 training route: the config reader, the
tower's tensor names, the optimizer groups and the state-directory format.
**It has no training step.**

> **Record of the retirement (owner decision D5).** The tessl whole-step
> provider shell (`Qwen35Step`, its gradient bank and host AdamW) was deleted
> from this crate in f678ba7 (2026-10-31), and tessl retired its own step, host
> AdamW and 13 training C-ABI exports the same day (tessl 102b89d, ABI 13 to 14).
> The gate set in `docs/unification-plan.md` (section 3, row P6) was a paired
> Tape-vs-tessl-provider A/B at Qwen3.5-0.8B-Base, T=2,048. No such A/B is
> recorded under `bench/results/`. The nearest evidence measures the Tape alone:
> its 2B step against transformers' f32 reference
> (`2026-10-15-qwen35-2b-tape-gate`), and its memory and LoRA step cost
> (`2026-10-21-tape-provider-memory`, `2026-10-21-lora-stepcost-ab`). Neither repository still carries the provider,
> so running that A/B now means restoring it from history.

## Where the step went

ojas owns Metal training, through the Tape. A caller that ran `Qwen35Step`
now builds the tower with `Qwen35TextConfig::tape_spec()` and steps it with
`ojas_model::qwen35::TapeStepProvider`, which implements the `StepProvider`
contract (defined once in `ojas-core/src/step.rs`; `ojas-train` re-exports it
as `ojas_train::lappi::step`). tessl stays underneath as the Metal extension:
the training kernels and per-op launchers (`gdn_train`, `qwen35_bwd`,
`attn_train`, `cross_entropy`, `sq_norm`) are what `ojas-metal` dispatches.
The same tower on the Tape is measured in
`bench/results/2026-10-15-qwen35-2b-tape-gate/` and
`bench/results/2026-10-21-lora-stepcost-ab/`.

## What stays

- **`config`**: `Qwen35TextConfig` reads `config.json` and refuses, by name,
  every field the Tape tower does not implement. It cross-checks against
  tessl's own reader (`tessl::qwen35_model::Qwen35Config`) and tessl's kernel
  constants (`GDN_TRAIN_DK`, `GDN_TRAIN_BV`, `ATTN_TRAIN_HEAD_DIM`), which is
  why this crate still depends on tessl on macOS. `tape_spec()` feeds the
  Tape tower.
- **`names`**: `tower_tensors`, `Snapshot` and `check_header` list the tower's
  tensors and pre-flight a snapshot's header through ojas-io before any weight
  is read.
- **`groups`**: `OptimizerPlan` builds per-parameter learning-rate scales and
  weight decays from the caller's rules, with no built-in exclusions.
- **`state`**: the masters / `exp_avg` / `exp_avg_sq` shard format on disk
  (`plan_shards`, `write_kind`, `StateIndex`, `check_new_state_dir`). The
  provider that wrote and loaded it is gone; the format and its checked
  reader remain.

Off macOS the crate is empty: tessl builds only there.

## Tests

CPU tests (macOS, no GPU): `cpu_config`, `cpu_names`, `cpu_groups`,
`cpu_state_read`, `cpu_state_prevalidation`, `cpu_tape_spec`, `config_file_cap` (the bounded `from_file` read) and
`cpu_surface` (the retirement pin: no source file names tessl's retired
training layer, and `src/step.rs` is absent). GPU tests: `gpu_tape_provider`
and `gpu_tape_2b` exercise the Tape provider on Metal, `gpu_memory_rows` measures its peak bytes (`#[ignore]`);
`sharded_checkpoint_adversarial` covers the header pre-flight.
