# Tasks: 002 - Training Stack, Checkpoints and the In-Process Go Surface

## Phase 1: Autograd Tape (Shipped)
- [x] [T-001] [US2] Record ops on a reverse-mode Tape over any Backend, seeded backward included `ojas-autograd/src/tape.rs` tests: cargo test -p ojas-autograd --release
- [x] [T-002] [P] [US2] Gradcheck against f64 central differences, including a multi-head attention block `ojas-autograd/src/lib.rs` `ojas-autograd/tests/gradcheck.rs` `ojas-autograd/tests/gradcheck_random.rs` `ojas-autograd/tests/multihead.rs`
- [x] [T-003] [P] [US2] Run the Tape on Metal and wgpu and compare with the CPU tape `ojas-autograd/tests/device_tape.rs` `ojas-autograd/tests/metal_tape.rs` `ojas-autograd/tests/wgpu_tape.rs`

## Phase 2: nanolab GPT, Trainer and Checkpoints (Shipped)
- [x] [T-004] [US1] Define the nanolab GPT once (spec, names, order-independent init, block) `ojas-model/src/spec.rs` `ojas-model/src/names.rs` `ojas-model/src/init.rs` `ojas-model/src/block.rs`
- [x] [T-005] [US1] Take Muon and AdamW steps on any Backend, leaving a failed step untouched or poisoned `ojas-model/src/trainer.rs` `ojas-cpu/src/optim.rs` `ojas-model/tests/trainer.rs` tests: cargo test -p ojas-model --release --test trainer
- [x] [T-006] [P] [US1] Match the PyTorch tiny fixtures on the CPU, Metal and wgpu `ojas-model/tests/oracle_parity.rs`
- [x] [T-007] [P] [US1] Save checkpoints by atomic directory replace and resume from them `ojas-model/src/checkpoint.rs` `ojas-io/src/replace.rs` `docs/checkpoint-v1.md` `ojas-model/tests/checkpoint.rs` `ojas-model/tests/lm_trainer_resume.rs`
- [x] [T-008] [P] [US1] Read safetensors and checkpoints with bounded headers and typed IO errors `ojas-io/src/safetensors.rs` `ojas-io/src/checkpoint.rs` `ojas-io/tests/header_amplification.rs` `ojas-io/tests/replace_dir_adversarial.rs`

## Phase 3: Step-Provider Contract and Qwen3.5 (Shipped)
- [x] [T-009] [US4] Define the model-generic StepProvider contract once in the core crate and re-export it from the trainer crate `ojas-core/src/step.rs` `ojas-train/src/lappi/step.rs` `ojas-train/tests/step_contract_home.rs`
- [x] [T-010] [P] [US4] Move Lappi's training loop, schedules, recipes, host AdamW and run control into ojas `ojas-train/src/lappi/trainer.rs` `ojas-train/src/lappi/schedule.rs` `ojas-train/src/lappi/adamw.rs` `ojas-train/tests/schedules.rs` `ojas-train/tests/host_adamw_atomic.rs`
- [x] [T-011] [US4] Train Qwen3.5 on the Tape through TapeStepProvider on CPU and Metal, with exact resume on the CPU `ojas-model/src/qwen35/step_provider.rs` `ojas-model/tests/qwen35_step_provider.rs` `ojas-model/tests/qwen35_metal_tape.rs`
- [x] [T-012] [P] [US4] Keep the host-neutral Qwen3.5 config, names, groups and state format in their own crate, prevalidating state before any write `ojas-qwen35/src/config.rs` `ojas-qwen35/src/names.rs` `ojas-qwen35/src/groups.rs` `ojas-qwen35/src/state.rs` `ojas-qwen35/tests/cpu_state_prevalidation.rs`
- [x] [T-013] [P] [US4] Provide a toy image MLP provider and enforce the job contract literally `ojas-model/src/image_mlp.rs` `ojas-model/tests/image_mlp_provider.rs`
- [x] [T-014] [P] [US4] Match the Qwen3.5 hybrid layer on wgpu against the CPU tape `ojas-model/tests/wgpu_hybrid_tape.rs`

## Phase 4: Data, Tokenizer and Decoding (Shipped)
- [x] [T-015] [US5] Stream u16 and u32 token bins with a resumable, counter-based sampler `ojas-data/src/tokens.rs` `ojas-data/src/sampler.rs` `ojas-data/src/rng.rs` `ojas-data/tests/sampler.rs` `ojas-data/tests/u32_tokens.rs` tests: cargo test -p ojas-data --release
- [x] [T-016] [P] [US5] Tokenize with GPT-2 BPE, capped output and explicit lossy decoding `ojas-data/src/bpe.rs` `ojas-data/tests/pre_tokenizer_adversarial.rs`
- [x] [T-017] [P] [US5] Decode greedily or by sampling on the CPU and on any Backend with a sliding-window KV cache `ojas-infer/src/gpt.rs` `ojas-infer/src/device.rs` `ojas-infer/src/sample.rs` `ojas-infer/src/cache.rs` `ojas-infer/tests/parity.rs` `ojas-infer/tests/sampler_golden.rs`

## Phase 5: In-Process C ABI and Go API (Shipped)
- [x] [T-018] [US3] Serve load, new, train, save, resume, tokenize, sample, inspect, memory ceiling and profile through one opcode table `ojas-capi/src/engine.rs` `ojas-capi/src/session.rs` `ojas-capi/src/wire.rs` `ojas-gusset-engine/src/lib.rs`
- [x] [T-019] [US3] Choose error kinds from typed Rust errors and map them to Go sentinels `ojas-capi/src/lib.rs` `go/ffi.go` `go/api.go`
- [x] [T-020] [P] [US3] Expose the Go API and prove the train, save, resume, generate round trip on CPU, Metal and wgpu `go/api.go` `go/model_test.go` `go/api_test.go` tests: go test ./... (in go/, against libgusset.a)
- [x] [T-021] [P] [US3] Refuse DeviceCUDA and unopenable GPU devices without creating a session `go/api.go` `go/model_test.go`
- [x] [T-022] [P] [US3] Bound memory and waits from Go: memory governor, heap ceiling, out-of-memory and wait-timeout tests `go/governor_test.go` `go/heap_ceiling_test.go` `go/adversarial_oom_test.go` `go/wait_timeout_test.go`
- [x] [T-023] [P] [US3] Report system and device profiles to Go `go/profile.go` `ojas-capi/src/profile.rs` `go/profile_test.go`

## Phase 6: Open Work Recorded in tasks/
- [ ] [T-024] [US3] Add a persistent decode session and an eval-loss opcode, carry the missing TrainConfig fields, fuzz the payload parser, allocate fallibly, make the last-error channel per call, and contain a handler panic to one model `tasks/gp-capi-go-surface.md` `ojas-capi/src/engine.rs` `go/api.go`
- [ ] [T-025] [US1] Decide each training-semantics divergence from PyTorch and nanolab (uneven micro-batches, warmup 0, infinite max_norm, all-ignored batches, AdamW beta1 below 0.5 on Metal) `tasks/gp-training-semantics-parity.md` `ojas-model/src/trainer.rs` `docs/pytorch-parity-plan.md`
- [ ] [T-026] [P] [US4] Fold or retire the nanolab Trainer now that Lappi's loop lives in ojas-train `tasks/gp-ft-trainer-loop.md` `ojas-model/src/trainer.rs` `ojas-train/src/lappi/trainer.rs`
- [ ] [T-027] [P] [US4] Run the real Qwen3.5-2B forward and backward through the Metal Tape and measure save, load and long-sequence headroom (task in review) `tasks/gp-qwen35-2b-metal-tape-run.md` `ojas-qwen35/tests/gpu_tape_2b.rs`
- [ ] [T-028] [P] [US4] Support Qwen3.5 above 2B (value-head grouping, untied head, newer config keys, bf16 storage) `tasks/gp-qwen35-above-2b.md` `ojas-qwen35/src/config.rs`
- [ ] [T-029] [P] [US5] Wire device top-k into decoding so sampling stops reading back the full vocabulary per token `tasks/gp-inference-decode-path.md` `ojas-infer/src/device.rs`
- [ ] [T-030] [P] [US1] Add torch goldens for GQA, sliding window, the sampler and the GPU trainers, and the 124M acceptance run `tasks/gp-oracle-and-hardening-coverage.md` `ojas-model/tests/oracle_parity.rs`
- [ ] [T-031] [P] [US1] Close the GPU step-throughput items (wgpu AdamW, fused clip, multi-tensor optimizers) with committed benchmarks `tasks/gp-gpu-step-throughput.md` `bench/results`
