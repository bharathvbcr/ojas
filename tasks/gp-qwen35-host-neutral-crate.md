---
id: "gp-qwen35-host-neutral-crate"
title: "Share the platform-neutral Qwen3.5 provider half (config, names, groups, state format, validators); bind Pending to its provider"
status: backlog
priority: 1
severity: medium
type: refactor
owner: "unassigned"
due: "none"
labels:
  - "qwen35"
  - "metal"
  - "refactor"
  - "validation"
  - "linux"
repositories:
  - "ojas"
planned_files:
  - "ojas-qwen35/Cargo.toml"
  - "ojas-qwen35/src/step.rs"
  - "ojas-qwen35/src/config.rs"
  - "ojas-qwen35/src/names.rs"
  - "ojas-model/src/qwen35/params.rs"
acceptance_criteria:
  - "The tessl-independent half (config parse and refusals, name map, optimizer groups, state header/sharding format, sequence validators) lives in a crate that builds on every target; the tessl cross-check stays macOS-only"
  - "A Pending is bound to the provider that made it (a per-provider identity checked in backward, not only weights_version, which starts at 0 everywhere, step.rs:402, :499); a failing test first passes one provider's Pending to another and must be refused before any device work, on Metal"
  - "backward validates the external gradient before consuming the Pending (or hands the Pending back on a refusal), so a malformed dh no longer forces a full forward rerun; a test proves the same Pending runs backward after a refused bad gradient"
  - "One HF tensor-name table serves ojas-model's Tape tower (params.rs:167 hf_tensors) and the providers (names.rs tower_tensors), with a comparison test that runs on Linux CI (today only the macOS-only cpu_tape_spec.rs:7 ties them)"
  - "config.json and the index file are read with a size bound before parsing (config.rs:314 and names.rs:254 read_to_string unbounded; the 16 MiB cap applies after), num_hidden_layers is bounded before the layer_types vector is built (config.rs:259-265, :463-479 can collect ~4 GiB), and rms_norm_eps is validated as f32 (config.rs:662, :825; 1e-50 becomes 0)"
---

# Task brief v1

## Title
Share the platform-neutral Qwen3.5 provider half (config, names, groups, state format, validators); bind Pending to its provider

Task: gp-qwen35-host-neutral-crate
Type: refactor
Status: backlog
Priority: 1 (High)
Severity: medium
Owner: unassigned
Due: none
Labels: qwen35, metal, refactor, validation, linux

## Repositories
- ojas

## Description
Filed by the 2026-10-09 task audit (at d431949).

- **Root cause [A]:** ojas-qwen35/Cargo.toml:14-23 makes tessl and ojas-model macOS-only dependencies, and the crate compiles to nothing elsewhere. The config parser, `Sequence`, `validate_external_grad` and the HF tensor names are unreachable from Linux.
- **Two independent HF name tables [A]:** ojas-model/src/qwen35/params.rs:167 (hf_tensors) and ojas-qwen35/src/names.rs (tower_tensors). The only test tying them (ojas-qwen35/tests/cpu_tape_spec.rs:7) is macOS-only and reads ../../tessl fixtures, so Linux CI never compares them.

Labels: [V] re-read by the writer of this pass; [A] read by an audit subagent at d431949, not re-read; [C] command output; [U] unverified (needs a run). No cargo, GPU or device run was made in this audit.

### Second audit (2026-10-09)
Second audit, 2026-10-09 at d431949: a falsification pass over the first audit, plus read-only audits of GPU kernel source, unsafe/FFI/concurrency, numerics/parsers and test-suite integrity. Labels: [V] re-read by the writer of this pass; [A] read by an audit subagent at d431949, not re-read; [C] command output; [U] unverified (needs a run). No cargo, GPU or device run was made in this audit.

- This brief now carries GitPulse board card ft-e55afcb5d52094ecb9098f46b557a269 ('Share the platform-neutral Qwen3.5 provider half...', backlog, p1). It is the same work. The card's six criteria are carried verbatim, and the HF-name-table and bounded-config-read criteria from this audit are added, so the two reconcile as one item. The card predates this brief.
- Severity lowered from high to medium [A]. A private CUDA extension exists outside this repository, and ojas never depends on it.
- New: unbounded config reads and a layer-count allocation before validation [A].

## Acceptance criteria
- [ ] The tessl-independent half (config parse and refusals, name map, optimizer groups, state header/sharding format, sequence validators) lives in a crate that builds on every target; the tessl cross-check stays macOS-only
- [ ] A Pending is bound to the provider that made it (a per-provider identity checked in backward, not only weights_version, which starts at 0 everywhere, step.rs:402, :499); a failing test first passes one provider's Pending to another and must be refused before any device work, on Metal
- [ ] backward validates the external gradient before consuming the Pending (or hands the Pending back on a refusal), so a malformed dh no longer forces a full forward rerun; a test proves the same Pending runs backward after a refused bad gradient
- [ ] One HF tensor-name table serves ojas-model's Tape tower (params.rs:167 hf_tensors) and the providers (names.rs tower_tensors), with a comparison test that runs on Linux CI (today only the macOS-only cpu_tape_spec.rs:7 ties them)
- [ ] config.json and the index file are read with a size bound before parsing (config.rs:314 and names.rs:254 read_to_string unbounded; the 16 MiB cap applies after), num_hidden_layers is bounded before the layer_types vector is built (config.rs:259-265, :463-479 can collect ~4 GiB), and rms_norm_eps is validated as f32 (config.rs:662, :825; 1e-50 becomes 0)

## Planned files
- ojas-qwen35/Cargo.toml
- ojas-qwen35/src/step.rs
- ojas-qwen35/src/config.rs
- ojas-qwen35/src/names.rs
- ojas-model/src/qwen35/params.rs
