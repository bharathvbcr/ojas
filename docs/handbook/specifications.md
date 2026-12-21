# ojas specifications: the contracts in one place

_Read at ojas d405669 plus the uncommitted working tree, 2026-11-22. Claims carry file:line evidence; where code and this page disagree, the code wins._

This page summarizes each normative contract of ojas, names the code and tests that enforce it, and links the canonical document. It does not restate counts, coverage tables or benchmark numbers; those drift, so it links [op-coverage.md](../op-coverage.md), [status.md](../status.md) and [test-runs.json](../data/test-runs.json) instead. The other guide pages are [README.md](README.md), [why-ojas.md](why-ojas.md), [getting-started.md](getting-started.md), [using-ojas.md](using-ojas.md), [limitations-and-known-issues.md](limitations-and-known-issues.md) and [for-ai-agents.md](for-ai-agents.md).

Paths are relative to the ojas repository root (including `ffi/gusset`, which lives in this repository; `tessl` and `ojas-metal` live in the external `github.com/bharathvbcr/tessl` repository). Labels: a claim with a path:line was read at that line; "(inferred)" means read from code but not run; "(unverified)" means not checked. No test was run for this page (no cargo, no GPU), so "pinned by" means "a test of that name exists and asserts it", not "it passed today". Passing runs are recorded in [test-runs.json](../data/test-runs.json).

## Contract index

| # | Contract | Normative owner (code) | Canonical doc |
|---|---|---|---|
| 1 | Backend trait | `ojas-core/src/backend.rs` | [AGENTS.md](../../AGENTS.md), [backends.md](../backends.md) |
| 2 | Error model | `ojas-core/src/error.rs` | doc comments in `error.rs` |
| 3 | Numerics | `ojas-core/src/backend.rs`, `ojas-cpu` | [dtype-policy.md](../dtype-policy.md), `ojas-cpu/src/lib.rs` docs |
| 4 | Dtype policy | `ojas-core/src/dtype.rs`, `autocast.rs` | [dtype-policy.md](../dtype-policy.md) |
| 5 | Shape contract | `ojas-core/src/shapes.rs` | [shape-contract.md](../shape-contract.md) |
| 6 | Memory Budget | `ojas-core/src/budget.rs` | `budget.rs` docs ([adaptive-resources.md](../adaptive-resources.md) is an audit log) |
| 7 | Checkpoint v1 and adapter checkpoint | `ojas-core/src/checkpoint.rs`, `ojas-io`, `ojas-model/src/qwen35/adapters.rs` | [checkpoint-v1.md](../checkpoint-v1.md), [adapter-checkpoint.md](../adapter-checkpoint.md) |
| 8 | Data formats | `ojas-data/src/image.rs`, `tokens.rs` | [data-formats.md](../data-formats.md) (images only), [ojas-data/README.md](../../ojas-data/README.md) |
| 9 | IO ownership | `ojas-io` | [io-ownership.md](../io-ownership.md) |
| 10 | C ABI and Go API | `ojas-gusset-engine`, `ojas-capi`, `go/` | [ojas-capi/README.md](../../ojas-capi/README.md), [go/README.md](../../go/README.md) |
| 11 | Unsafe-code policy | per-crate lint lines | [AGENTS.md](../../AGENTS.md) "Safe Rust" |
| 12 | MSRV and toolchain | `Cargo.toml`, CI | [AGENTS.md](../../AGENTS.md) "Commands" |

Cross-cutting invariants (from [AGENTS.md](../../AGENTS.md) "Invariants a change must keep"): no silent fallback, exact means bit-identical, budgets refuse and never clamp, validate at the boundary, no generic logic in an extension. The sections below attach each to its enforcement.

---

## 1. Backend trait

**Normative statement.** A backend implements the capability traits that `Backend` aggregates. Every op that a backend has not implemented refuses with `OjasError::Unsupported` (op name, backend id, "no CPU fallback"); it never computes on the host behind the caller's back. Every wrapper that must forward the whole trait (`&B`, `Arc<B>`, the admission `Gated` wrapper, test probes; the `Autocast` wrapper in `autocast.rs` does not use the macro, and the doc comment at `ojas-core/src/backend.rs:2941-2950` does not list it) is generated from one method list, `with_backend_methods!`, so a wrapper cannot silently run a trait default in place of the wrapped backend's override.

Structure (not what older docs say, see Doc drift): the methods live in four capability traits, `BackendCore` (residency, numerics, casts, autocast region; `ojas-core/src/backend.rs:933`), `BackendFloat` (ojas-core/src/backend.rs:1196), `BackendInt` (ojas-core/src/backend.rs:1670) and `BackendModule` (ojas-core/src/backend.rs:1766). `Backend` itself has no methods of its own: `pub trait Backend: BackendFloat + BackendInt + BackendModule {}` with a blanket impl (ojas-core/src/backend.rs:2935-2939).

Defaults refuse. Example of the pattern (`ojas-core/src/backend.rs:1213-1216`, trimmed):

```rust
fn permute(&self, input: &Tensor, dims: &[usize]) -> Result<Tensor, OjasError> {
    let _ = (input, dims);
    Err(unsupported_op(self.id(), "permute"))
}
```

The shared constructor `unsupported_op` is at ojas-core/src/backend.rs:836. The exceptions are the residency and bookkeeping methods that have a real default: `numerics` defaults to `Numerics::Exact` (ojas-core/src/backend.rs:939-950) and `upload` has a host-backend default that itself refuses a host tensor on a non-CPU backend with `Unsupported` and another device's tensor with `Placement` (ojas-core/src/backend.rs:952-980).

The list, one entry per method, `op` (gate-able computation) or `pure` (accessor, never gated); `with_backend_methods!` is at ojas-core/src/backend.rs:2956 and, for example, `ojas-core/src/backend.rs:2966` reads `op fn permute(&self, input: &$crate::Tensor, dims: &[usize]) -> Result<$crate::Tensor, $crate::OjasError>;`. `BACKEND_METHODS` (ojas-core/src/backend.rs:3090) is the list of names, generated from the same macro.

**Adding a Backend method** (AGENTS.md "Adding a Backend method", re-checked against the code):

1. Add the method to the right capability trait with a refusing default (see the structure note above; AGENTS.md says "the Backend trait").
2. Add it to `with_backend_methods!`. Enforced by `the_method_list_names_every_trait_method` (ojas-core/src/backend.rs:4436), which reads the trait source and fails on a missing or stale name.
3. Add it to the harness lists in the same file: `every_call_reaches` (ojas-core/src/backend.rs:4107, final length assertion against `BACKEND_METHODS` near ojas-core/src/backend.rs:4709) and, if the default refuses, `default_framework_ops_refuse_and_sync_succeeds` (ojas-core/src/backend.rs:4713); and to the call table in `ojas-model/tests/reach/mod.rs` (`ojas-model/tests/reach/mod.rs:112` says the caller asserts the table covers `BACKEND_METHODS`).
4. Give it an autocast class. The enforced mechanism is the table `SAM_AUTOCAST_POLICY` (`ojas-core/src/autocast.rs:162`) and the test `every_backend_method_has_one_autocast_policy_and_every_sam_op_follows_it` (`ojas-cpu/tests/autocast_sam_policy.rs:592`), which fails when a `Backend` method is in neither that table nor the test's `OUTSIDE_THE_SAM_SET` list. The module doc states the four classes: matmul-class, pointwise, reduction, data movement (`ojas-core/src/autocast.rs:17-26`).
5. Put the shape validator in `ojas-core` (`shapes.rs`) and the CPU implementation in `ojas-cpu`; check it against an f64 reference or torch fixture and check the thread count does not change a bit (see section 3).
6. If the op has a gradient, add the `Tape` record and op in `ojas-autograd/src/tape.rs` and a test that the tape's gradients equal the hand-chained backward calls.

**Enforced by:** the tests above; `ojas-metal/tests/backend_contract.rs:383` (`shape_errors_match_the_cpu_classification`) for cross-backend error parity; the Go-side check that no backend falls back is the C ABI's "device 5 refused" rule (section 10).

**Canonical doc:** [AGENTS.md](../../AGENTS.md) "Invariants" and "Adding a Backend method"; [backends.md](../backends.md); [modular-extensions.md](../modular-extensions.md) for the ojas/tessl/sparsl split ("a backend extension only maps a Backend op onto its device").

---

## 2. Error model

**Normative statement.** Library code returns `OjasError` instead of panicking. The enum is `#[non_exhaustive]`; a `match` outside `ojas-core` needs a wildcard arm and must fail closed (an unknown error is never success, never weaker than the nearest known kind), per the doc comment at `ojas-core/src/error.rs:5-15`.

| Variant (`error.rs`) | Returned when | Evidence |
|---|---|---|
| `Shape { op, detail }` (`ojas-core/src/error.rs:19`) | A validator finds a rank or cross-operand mismatch. Built by `shapes::refuse` | `ojas-core/src/shapes.rs:373-378` |
| `Dtype { op, expected, got }` (`ojas-core/src/error.rs:23`) | An operand has a dtype the op does not take (for example `Bf16` on an op outside the matmul-class set) | [dtype-policy.md](../dtype-policy.md); check order in [shape-contract.md](../shape-contract.md) |
| `OutOfRange { op, detail }` (`ojas-core/src/error.rs:28`) | A count or size overflows `usize`/`u64`, a step counter is `u64::MAX`, a checkpoint prefix is wrong | `ojas-core/src/backend.rs:264-269` (`next_step`), `ojas-core/src/checkpoint.rs:31-56`; `Budget` adding past `u64::MAX` (`ojas-core/src/budget.rs:5-16` doc) |
| `NonFinite { op }` (`ojas-core/src/error.rs:32`) | A NaN or infinity reaches an op that refuses it (the CPU backend refuses non-finite operands instead of propagating them; new ops follow it) | AGENTS.md "Validate at the boundary"; `ojas-cpu/src/validate.rs:25`; GPU backends may report it at the next sync point (`ojas-capi/src/lib.rs:44-50` doc) |
| `UnsupportedHeadDim { head_dim, limit }` (`ojas-core/src/error.rs:39`) | Metal head dimension above `METAL_MAX_HEAD_DIM`; also wgpu | `ojas-core/src/backend.rs:214-226`, `ojas-wgpu/src/backend.rs:1516` |
| `CapacityExceeded { requested, cap, live }` (`ojas-core/src/error.rs:45`) | A reservation would pass the configured cap, or the allocator refused it. The cap is not lowered to fit | section 6 |
| `Poisoned` (`ojas-core/src/error.rs:50`) | A lock was poisoned: the autocast region's shared state, or a trainer left partly updated | `ojas-core/src/autocast.rs:358,494,502`; the C ABI maps it to `E_POISONED` (`ojas-capi/src/lib.rs:117`). The enum doc says no `Budget` call returns it (`ojas-core/src/error.rs:7-11`) |
| `DeviceLost { backend, detail }` (`ojas-core/src/error.rs:59`) | The device can no longer run work (wgpu device-lost callback, a faulted Metal command buffer or tessl's third consecutive event-wait timeout). Permanent: open a new backend | `ojas-wgpu/src/context.rs:1057`, `ojas-metal/src/link.rs:2183-2188` |
| `WaitTimeout { backend, waited_ms, detail }` (`ojas-core/src/error.rs:97`) | A device wait ran out of its budget; the work is slow, not faulted. Retryable: call `sync` again, never re-run an already-committed closure. A host lease on a mapped buffer whose wait timed out is one too (`FenceError::TimedOut` with its `waited_ms`, folded by `FenceError::into_ojas`, `ojas-core/src/hal.rs`): the lease took nothing, so the read can be repeated | built only by `OjasError::wait_timeout` (`ojas-core/src/error.rs:126`); Metal behaviour in [metal-deferred-faults.md](../metal-deferred-faults.md) |
| `Backend { id, detail }` (`ojas-core/src/error.rs:102`) | A backend-level or tape-level contract breach with no more specific variant | for example `ojas-autograd/src/tape.rs:1504` |
| `Unsupported { op, detail }` (`ojas-core/src/error.rs:107`) | The backend cannot run this op. There is no CPU fallback | section 1; `ojas-core/src/backend.rs:836` |
| `Placement { op, expected, found }` (`ojas-core/src/error.rs:114`) | A tensor lives on a different device than the call needs. Nothing is copied implicitly; use `Tensor::to_host` or `BackendCore::upload` | `ojas-core/src/tensor.rs:878-885` |

Cross-backend rule: a malformed call returns the same variant, op name and detail on every backend (section 5). A deferred fault (NaN or device loss on Metal and wgpu) is reported at the backend's next sync point, so a call that wants a definite answer ends with `sync`; the C ABI does this for every call (`settled`, `ojas-capi/src/lib.rs:140-150`).

**Mapping across the C ABI.** Only five variants have an in-band kind: `CapacityExceeded`, `NonFinite`, `Poisoned`, `DeviceLost`, `WaitTimeout`. Every other variant has none, and a variant this build does not know reaches Go as a plain error string, never as success (`ojas-capi/src/lib.rs:112-137`). A kind is chosen from the typed variant, never by reading message text.

**Enforced by:** `ojas-capi/src/tests.rs:1755` (`error_kinds_follow_the_ojas_error_variant`); `ojas-capi/src/lib.rs:112` (`kind_of` names every current variant so a new one is a decision); `ojas-metal/src/backend/wait_timeout_tests.rs` and `go/wait_timeout_test.go` for the retryable timeout.

---

## 3. Numerics

**Normative statement.** A backend reports one of two arithmetic contracts through `BackendCore::numerics` (`Numerics` enum, `ojas-core/src/backend.rs:41`).

- **`Numerics::Exact`.** Reductions run in ascending index order in f32, with no fused multiply-add, and the bits do not depend on the thread count (`ojas-core/src/backend.rs:27-40` doc). Parallel passes split whole rows and never split a sum; write gathers, not scatters (AGENTS.md). On the CPU `exp` is correctly rounded (`ojas-core/src/exp_exact.rs:40`) and platform-independent.
- **`Numerics::Fast`.** May fuse multiply-adds, use SIMD or a vendor BLAS, and reorder within a reduction. The bits must still not depend on the thread count, and results are compared with Exact at a stated tolerance, not bitwise.

**Exact scope of the guarantees (read this before relying on "deterministic").**

| Claim | Holds | Does not hold | Evidence |
|---|---|---|---|
| Exact on `CpuBackend`: same bits at any thread count | yes | n/a | `ojas-cpu/tests/numerics.rs:198` (`exact_bits_do_not_depend_on_thread_count_on_parallel_shapes`); digests in `ojas-cpu/tests/exact_golden.rs` |
| Exact on CPU: same bits across platforms | every digest except `ce_loss` | `ce_loss`: `ln` comes from the platform libm (glibc and Apple differ), so the loss matches across thread counts, not across platforms | `ojas-core/src/backend.rs:31-35`; `exact_golden.rs:1-43` (its `ce_loss` digest is checked only on Apple silicon) |
| Fast on CPU: same bits at any thread count | every op except a macOS GEMM of at least `FAST_WHOLE_CALL_MACS` multiply-adds, which is one Accelerate call whose order Apple does not specify | across machines and OS builds for that GEMM | `ojas-cpu/src/gemm.rs:134-137`, `ojas-cpu/src/lib.rs:15-62`; `numerics.rs:193` |
| Metal Exact | only the GEMMs of `linear_forward`, `linear_backward`, `linear_backward_input`, `linear_backward_weight`, `linear_bias_forward` and `conv2d_forward` run tessl's fixed-order kernels; every other op (softmax, attention, norms, GDN, losses, optimizers, elementwise) still runs its fast kernel while `numerics()` still reports `Exact` | bit-identity with CPU Exact when any operand, product, partial sum or result is subnormal (the Apple GPU path flushes subnormals to zero) | `ojas-metal/src/backend.rs:305-339` doc; pinned by `exact_numerics_dispatches_fixed_order_only_for_the_documented_ops` and `metal_exact_matches_cpu_exact_except_for_flushed_subnormals` (`ojas-metal/src/device.rs:7340`) |
| wgpu | reports `Fast` unconditionally | any Exact request | `ojas-wgpu/src/backend.rs:1751` |

Traps:

- The trait default is `Exact` (`ojas-core/src/backend.rs:939-950`) but `CpuBackend::new` and `with_threads` start at `Fast` (`ojas-cpu/src/backend.rs:116-131`); opt in with `with_numerics(Numerics::Exact)` (`ojas-cpu/src/backend.rs:135`). Golden tests, gradient checks and bit-identity checks select Exact explicitly.
- `GemmProvider::select` never returns MPS, MLX or Accelerate for Exact (`ojas-core/src/backend.rs:78-96`); Exact on Metal is `TesslFixedOrder`, on the other backends `CpuReference`.
- Muon's Nesterov blend and parameter update are one `mul_add` per value under both tiers, to match torch's fused `add(.., alpha=..)` (`ojas-cpu/src/lib.rs:30-32`).
- Across the C ABI, numerics is selectable only for CPU sessions (`ojas-capi/src/load.rs:313-321`; `go/api.go:180-190,213`); Metal and wgpu refuse a choice.
- No claim here covers training across machines, GPU backends other than the Metal GEMM set, or a checkpoint resumed on a different backend. Reproduction at the loop level is a data-cursor and RNG property (section 7), not a numerics one.

**Canonical doc:** doc comments at `ojas-cpu/src/lib.rs:1-62` (the Fast-versus-Exact tolerance table) and `ojas-metal/src/backend.rs:305-339`; [dtype-policy.md](../dtype-policy.md); [metal-deferred-faults.md](../metal-deferred-faults.md).

---

## 4. Dtype policy

**Normative statement.** `DType` (`#[non_exhaustive]`, `ojas-core/src/dtype.rs`) defines <!--xtask:dtype.code_list-->`F32`, `Bf16`, `F16`, `U32`, `F64`, `I8`, `I16`, `I32`, `I64`, `U8`, `Bool`, `Fp8E4M3`, and `Fp8E5M2`<!--/xtask-->. Storage and master weights are f32; `AutocastMode` (`ojas-core/src/autocast.rs`) supports <!--xtask:autocast_mode.code_list-->`Off`, `Bf16`, `F16`, and `Fp8`<!--/xtask--> for matmul-class ops. `Bf16` (and `F16` on backends that accept it) is a kernel input only on the matmul-class ops (`linear_*`, `causal_sdpa_*`, `attention_*`, `conv2d_forward`; the tied embedding table and fused-CE weight are the exception); any other op refuses it with `OjasError::Dtype`. A `Bf16` operand is widened (`bits << 16`) and accumulates in f32 unless Metal bf16 accumulation is on. An `Autocast` region rounds copies of operands (in 2-byte storage on native half-precision backends or rounded f32 storage otherwise; FP8 uses delayed per-tensor scaling and keeps pointwise outputs in f32); the optimizer, the loss sum and `accumulate_grad` stay outside it. Token ids are `u32`; `ignore_index` is `Option<u32>` (`ojas-core/src/backend.rs:2755`). Every bf16 conversion keeps a NaN's sign and top payload bits and sets the quiet bit (`ojas_core::f32_to_bf16`, `ojas-core/src/autocast.rs:89`).

Three epsilons are never interchangeable: `RMS_NORM_EPS = 1e-6` (`ojas-core/src/backend.rs:125`), `CLIP_GRAD_NORM_EPS = 1e-6` (`ojas-core/src/backend.rs:132`), `ADAMW_EPS = 1e-8` (an `f64`, `ojas-core/src/backend.rs:173`). Muon's Newton-Schulz precision is `Ns5Precision` (`ojas-core/src/backend.rs:569`), f32 by default.

Metal bf16 accumulation is opt-in: `MetalBackend::with_bf16_accumulation(true)` (`ojas-metal/src/backend.rs:350`), `set_bf16_accumulation` (`ojas-metal/src/backend.rs:356`), `bf16_accumulation` (`ojas-metal/src/backend.rs:361`). Every backend accumulates in f32 by default.

**Enforced by:** `ojas-metal/tests/bf16_accumulation.rs` (step-by-step round-to-nearest-even reference models); `ojas-oracle/src/bf16_operands.rs` (a bf16-exact operand gives the bits of its f32 twin on every backend that reports `bf16_operands()`, `ojas-core/src/backend.rs:1111`); the autocast policy test in section 1.

**Canonical doc:** [dtype-policy.md](../dtype-policy.md). Its tables are long and carry dated decisions; use it for the per-op bf16 list rather than copying it.

---

## 5. Shape contract

**Normative statement.** Every `Backend` op has one pure validator `*_dims(...)` in `ojas-core/src/shapes.rs` (81 `pub fn …_dims` there when counted on 2026-11-22; the spatial ones are in `ojas_core::spatial`). A validator reads only dtype and shape metadata and returns a dims struct. A backend calls it before it reserves budget, copies an input, checks placement or dispatches. So a malformed call returns the same variant, op name and detail on every backend, whatever the budget holds, and a malformed call charges nothing.

Check order inside each validator: each operand in argument order (dtype else `Dtype`; a zero axis else `Shape "empty tensor"`; counts that overflow `usize` else `OutOfRange`), then scalars the layout depends on (RMSNorm `eps`, else `NonFinite`), then ranks and cross-operand equalities else `Shape`, then derived output sizes. Not in the validators and left to each backend afterwards: placement and contiguity, NaN scans, token-id range and the all-ignored check, optimizer and clip scalars, device limits. Example: `linear_forward_dims` (`ojas-core/src/shapes.rs:631-635`) runs `matmul_operands` then `linear_dims`; `CpuBackend::linear_forward` calls it first (`ojas-cpu/src/backend.rs:915`).

**Enforced by (the "shape first" gates, each run under `Budget::new(0)`, under a cap that holds the inputs but not the output, and with a NaN operand):**

| Backend | Gate |
|---|---|
| CPU | `ojas-cpu/tests/shape_first.rs`, `ojas-cpu/tests/shape_first_heavy.rs` |
| Metal | `ojas-metal/tests/shape_first.rs`; classification parity `ojas-metal/tests/backend_contract.rs:383` |
| wgpu | `ojas-wgpu/tests/shape_first.rs` |

**Canonical doc:** [shape-contract.md](../shape-contract.md) (decisions D1-D17 and the operand-order table). Its per-backend line references are labelled approximate by the doc itself.

---

## 6. Memory Budget

**Normative statement.** Outputs and scratch are charged to a `Budget` before they are allocated. A request that would pass the cap is `OjasError::CapacityExceeded { requested, cap, live }`; the request is never shrunk to fit and the cap is never raised ("refuse, don't clamp"). `Budget::try_reserve` (`ojas-core/src/budget.rs:289`) returns a `Reservation` that releases on drop; a request of 0 returns a reservation and charges nothing; the call does not touch the allocator. Adding past `u64::MAX` is `OutOfRange` and never wraps the counter (`ojas-core/src/budget.rs:5-16`).

Details a caller may rely on:

- **Hierarchy.** `Budget::child(cap)` (`ojas-core/src/budget.rs:100`) charges itself and then each ancestor; a read-only check of the whole chain happens first, so a refusal moves no counter and raises no peak, and an ancestor that refuses late rolls back the levels already charged (`ojas-core/src/budget.rs:289-345` and the struct doc).
- **Preflight.** `check_room` (`ojas-core/src/budget.rs:257`) answers like `try_reserve` and charges nothing; it reads one moment, so a later charge can still be refused.
- **Trim before refusing.** On a `CapacityExceeded`, if the request could ever fit (`can_ever_fit`), `try_reserve` calls the registered `BudgetTrimHandler`s (idle pool memory) and retries once per handler; a request larger than a cap on any level is refused without trimming (`ojas-core/src/budget.rs:289-317`). This is the one place a refusal is retried; the cap itself never moves.
- **Peaks and readbacks.** `peak_bytes`, `reset_peak`, `device_readbacks` (`ojas-core/src/budget.rs:201-240`).
- **Charged containers.** `Scratch<T>` keeps a `Vec` charged for its lifetime and `try_alloc`/`try_extend` release on a short append.

**Enforced by (unit tests in the same file):** `cap_is_exact_and_refusal_does_not_charge` (`ojas-core/src/budget.rs:652`), `zero_cap_and_u64_edges` (`ojas-core/src/budget.rs:824`), `concurrent_reserve_release_never_exceeds_cap_or_leaks` (`ojas-core/src/budget.rs:867`), `child_charges_child_first_and_a_refusal_leaves_nothing` (`ojas-core/src/budget.rs:922`), `a_refused_charge_raises_no_peak_on_any_level` (`ojas-core/src/budget.rs:1163`), `a_three_level_tree_never_overcommits_and_drains_to_zero` (`ojas-core/src/budget.rs:1225`), `trim_handler_recovers_headroom_on_capacity_exceeded` (`ojas-core/src/budget.rs:1293`). Backend-level: the shape-first sweeps in section 5 check that a refused call charges nothing; `ojas-cpu/tests/redteam_linear_budget.rs` and `ojas-cpu/tests/governor.rs` exist for CPU budget behaviour (names only, contents not read).

**Process level.** The C ABI draws every session's budget from one process-wide root: `DEFAULT_MEMORY_CEILING_BYTES` is 1 GiB (`ojas-capi/src/session.rs:24`) unless the machine's hard limit is smaller, `DEFAULT_BUDGET_BYTES` per session is 1 GiB (`ojas-capi/src/load.rs:64`), and `SESSION_CAP` is 64 (`ojas-capi/src/session.rs:15`). `OP_SET_MEMORY_CEILING` is refused for 0 and while any model is open (`ojas-capi/src/engine.rs:67-70` doc). The Rust heap ceiling for tests, `ojas_set_heap_ceiling`, is separate: it makes a single allocation of at least `HEAP_CEILING_MIN_REQUEST` (1 MiB) fail so that infallible allocations on engine paths show up as aborts (`ojas-gusset-engine/src/lib.rs:36-44,105`).

**Canonical doc:** the doc comments in `budget.rs`. [adaptive-resources.md](../adaptive-resources.md) is a dated audit log of host probing and `ResourcePlan` with decisions ("defaults are unchanged"); it is evidence, not the contract. Its fixed-size inventory (finding A8) is a snapshot.

---

## 7. Checkpoint format v1 and the adapter checkpoint

### 7a. Checkpoint v1 (nanolab trainer)

**Normative statement.** A little-endian file whose first 12 bytes are the magic `OJAS0001` (`CHECKPOINT_MAGIC`, `ojas-core/src/checkpoint.rs:11`) and the u32 version 1 (`CHECKPOINT_VERSION`, `ojas-core/src/checkpoint.rs:13`; version 2 `CHECKPOINT_VERSION_V2` adds extended/FP8 dtype tags). A short prefix, wrong magic or other version is `OjasError::OutOfRange { op: "read_prefix", .. }` (`ojas-core/src/checkpoint.rs:31-56`). The body, in order: length-prefixed config bytes, 32-byte tokenizer hash, 20-byte git sha, `step` u64, data cursor (`shard` = epoch, `token_index` = ordinal of the next window within that epoch), length-prefixed `rng_state`, then four named-tensor sections (weights, Muon momentum, AdamW first and second moments), each a length-prefixed array of records (name, dtype tag, rank, shape, byte offset, payload length, payload; v1 tags `0..=3`, extended v2 tags `4..=12`: <!--xtask:dtype.tag_list-->0=F32, 1=Bf16, 2=F16, 3=U32, 4=F64, 5=I8, 6=I16, 7=I32, 8=I64, 9=U8, 10=Bool, 11=Fp8E4M3, 12=Fp8E5M2<!--/xtask-->, `DType::tag` in `ojas-core/src/dtype.rs`). The reader refuses truncation at any field boundary (`ojas_io::IoError` "truncated checkpoint", `ojas-io/src/checkpoint.rs:329,338,365,410`; there is no `OjasError` variant for it) and bytes after the last section (`ojas-io/src/checkpoint.rs:214-215`).

The trainer's `rng_state` is 16 bytes: version u32 = 1, generator u32 = 1 (4-round Feistel over SplitMix64), seed u64 (`ojas-data/src/sampler.rs:44,51,70`). Resume decodes it exactly and refuses a different length, an unknown version or generator, a seed different from the caller's `data_seed`, or an empty state. `next_step` refuses `u64::MAX` so the step cannot wrap (`ojas-core/src/backend.rs:264`). The reader accepts any u64 step (`ojas-io/src/checkpoint.rs:204`).

A trainer checkpoint directory is written to a staging sibling and swapped in whole (`ojas_io::replace_dir_with_if`, `ojas-io/src/replace.rs:320`) and `Trainer::save` (`ojas-model/src/checkpoint.rs:529`) checks free space first. Device tensors are read back one whole tensor at a time (no ranged readback exists in `Backend`); `save_fits_in_one_tensor_plus_one_readback_piece_of_host_headroom` pins the host bound (`ojas-model/tests/checkpoint.rs:432`).

**Enforced by:** `ojas-core/src/checkpoint.rs:133` (`every_truncation_and_corruption_is_refused`), `ojas-io/src/checkpoint.rs:487` (`checkpoint_round_trip_and_truncated_file`), `ojas-io/tests/read_checkpoint_open.rs`, `ojas-io/tests/replace_dir*.rs`. API: `write_checkpoint` (`ojas-io/src/checkpoint.rs:18`), `read_checkpoint` (`ojas-io/src/checkpoint.rs:55`), `checkpoint_file_len` (`ojas-io/src/checkpoint.rs:37`).

**Canonical doc:** [checkpoint-v1.md](../checkpoint-v1.md).

### 7b. Adapter checkpoint (Qwen3.5 Tape LoRA track)

**Normative statement.** Layout version 1 (`ADAPTER_LAYOUT_VERSION`, `ojas-model/src/qwen35/adapters.rs:71`) is a directory of exactly two files, `adapters.safetensors` and `moments.safetensors` (`ojas-model/src/qwen35/adapters.rs:73-75`), written to a staging sibling and swapped in whole. Entries are f32, named `<module>.lora_A.weight` / `<module>.lora_B.weight` or one of five fixed host-entry names; any other name is `AdapterError::UnknownEntryName` on save and on read (`ojas-model/src/qwen35/adapters.rs:173,691,1208`). All scalars are safetensors metadata strings under `ojas.adapter.*` (layout, step, payload FNV-1a 64 hash, pair hash binding the moments file to its adapters file, rng state, consumed digest, base sha256 and file name, LoRA rank and alpha, optional quantizer record). A non-zero LoRA dropout refuses to save (`AdapterError::Dropout`, `ojas-model/src/qwen35/adapters.rs:811`). Read refuses, before interpreting anything else, an unreadable or truncated file and any layout version other than 1; it then checks metadata and compares base identity, rank, alpha, entry names and shapes against what the resume expects. A change to a name, shape, dtype, metadata key or its meaning or to the hash is a new layout version; the optional `ojas.adapter.quant.storage` and `.bits` keys are the one extension, and absence means what layout 1 always meant.

**Enforced by:** `ojas-model/tests/qwen35_adapters.rs` (for example `resume_refuses_a_different_frozen_base` `ojas-model/tests/qwen35_adapters.rs:372`, `resume_refuses_a_different_lora_rank_or_alpha` `ojas-model/tests/qwen35_adapters.rs:533`, `resume_refuses_missing_extra_and_misshapen_entries` `ojas-model/tests/qwen35_adapters.rs:550`, `resume_refuses_an_extra_entry_in_the_moments_file` `ojas-model/tests/qwen35_adapters.rs:598`), `qwen35_adapters_adversarial.rs`, and `ojas-model/tests/qwen35_q8_refusals.rs:618` (`a_fake_quant_checkpoint_writes_exactly_the_legacy_keys`). Writer and reader: `write_adapter_checkpoint` (`ojas-model/src/qwen35/adapters.rs:809`), `read_adapter_checkpoint` (`ojas-model/src/qwen35/adapters.rs:1059`). It is not Checkpoint v1; a LoRA training run's directory also holds the loop's own `trainer.json` and `host.f32` (`ojas-train/src/lappi/trainer.rs`, per the doc; format name `qd-train-checkpoint-v2` not re-checked).

**Canonical doc:** [adapter-checkpoint.md](../adapter-checkpoint.md); the doc says "where this page and the code disagree, the code wins."

---

## 8. Data formats

**Normative statement.**

- *Image sets* (`ojas-data/src/image.rs`): MNIST idx (big-endian; images magic `0x00000803`, `MNIST_IMAGES_MAGIC` at `ojas-data/src/image.rs:22`) and CIFAR-10 binary (3073-byte records, `CIFAR10_RECORD_BYTES` at `ojas-data/src/image.rs:26`). Std-only code; PNG and JPEG are not supported. Every malformed input is a typed `ImageError` (`BadMagic`, `BadDtype`, `DimensionOverflow`, `Truncated`, `TrailingBytes`, `CountMismatch`, `Empty`, `LabelOutOfRange`, `OverBudget`; enum near `ojas-data/src/image.rs:45-59`) and none panics. Sizes are checked against the stream length and then the budget before any payload is read.
- *Token bins* (`ojas-data/src/tokens.rs`, not covered by data-formats.md): headerless little-endian `u16` or `u32` streams (a length that is not a whole number of tokens is an error, the prefix is not returned) or FineWeb files with a 256 x i32 header (`FINEWEB_HEADER_BYTES`, `ojas-data/src/tokens.rs:18`), magic 20240520 version 1 for `u16` and 20240801 version 7 or 1 for `u32` (`ojas-data/src/tokens.rs:14-17`); any other magic, a negative count, an overflow or a file length that is not exactly header plus tokens is an error. Reads are positioned; a path that is not a regular file is refused before opening (`TokenBin::open`, `from_file`).
- *Sampler and cursor*: `DataCursor { shard, token_index }` is shared by the checkpoint and the sampler; resume from a cursor is bit-identical, across epoch boundaries too (the image sampler claim is from data-formats.md, not re-run).

**Enforced by:** `ojas-data/tests/image.rs`, `ojas-data/tests/u32_tokens.rs`, `ojas-data/tests/sampler.rs`, `ojas-data/tests/sampler_alloc_count.rs` (file names; a spot check of contents was not done).

**Canonical doc:** [data-formats.md](../data-formats.md) for images; for token bins and the BPE tokenizer see [ojas-data/README.md](../../ojas-data/README.md) and [framework-design.md](../framework-design.md).

---

## 9. IO ownership

**Normative statement.** ojas owns safetensors, JSON and NPY IO and checkpoints. `ojas_io::safetensors`, `ojas_io::json` and `ojas_io::npy` are the canonical implementations; external `tessl` (`github.com/bharathvbcr/tessl`) re-exports them (`pub use ojas_io::npy;` and `pub use ojas_io::safetensors;` in `tessl`'s `src/lib.rs`) and keeps no duplicate parser. Three differences are deliberate and live in tessl, not ojas-io: a `None` payload limit is unbounded in ojas-io but means physical memory in tessl; ojas-io supports the sub-byte float dtypes on a checked path and tessl refuses them at open; ojas-io budgets the JSON tree as it builds it (8 tree bytes per input byte plus a 64 KiB floor, `ojas-io/src/json.rs:43,46`), which is stricter than tessl's old reader and stays. Files are opened once, without following a final symlink, and re-checked against the identity the path named (`ojas-io/src/open.rs`, `posread.rs`; `ojas-capi/README.md` "Security invariants" 1-3). `ojas-io` is `#![forbid(unsafe_code)]` (`ojas-io/src/lib.rs:30`).

**Enforced by:** `ojas-io/tests/tessl_rejection_corpus.rs` (tessl's rejection corpus against the shared reader), `header_amplification.rs`, `stream_writer.rs`, `replace_dir*.rs`, `safetensors_chunks_adversarial.rs`.

**Canonical doc:** [io-ownership.md](../io-ownership.md) and the tessl side `docs/io-ownership.md` in `github.com/bharathvbcr/tessl` (not read for this page).

---

## 10. C ABI and Go API

**Layers.** Go (`go/`, package `ojas`) -> gusset (`ffi/gusset`, handle, jobs, ABI check) -> `ojas-gusset-engine` (the only `staticlib`; archive `libgusset.a`, `ojas-gusset-engine/src/lib.rs:1-4`) -> `ojas-capi` (rlib, `#![forbid(unsafe_code)]`, `ojas-capi/src/lib.rs:13`, the opcode layer).

**ABI version constants.** ojas does not define a version of its own: the version is gusset's. `GUSSET_ABI_VERSION = 2` (`ffi/gusset/crates/gusset/src/ffi/mod.rs:50`); Go's `init()` compares it with `ExpectedAbiVersion = 2` plus the size and alignment of the four `#[repr(C)]` types (header 40, status 48, layout 36, stats 24 bytes; `ffi/gusset/gusset.go:164-184`) and panics on drift. The ojas-specific versions are the payload one, `PROFILE_VERSION = 1` for opcode 16 (`ojas-capi/src/profile.rs:36`) and the opcode numbers themselves: opcode 2 is retired and never reused (`ojas-capi/src/engine.rs:47`), 0 is not registered, 5 (`PANIC`) is a test hook that stays in the default engine (`ojas-capi/src/engine.rs:50-57`). Go repeats the opcode numbers in `go/ffi.go:45-59`; there is no generated shared header (unverified that a test compares the two tables; `OPCODES` is asserted installed by `engine_init_installs_once_and_a_second_call_changes_nothing`, `ojas-gusset-engine/src/lib.rs:393`).

**Opcode table** (op, payload, result): see `ojas-capi/src/engine.rs:3-26`, which is the code-side copy and matches `ojas-capi/README.md` "Opcodes". Payload codec (`ojas-capi/src/wire.rs:1-20`): fixed fields little-endian; option records are `count: u32` then `tag: u32, len: u32, value`; at most 64 fields (`MAX_FIELDS`); an unknown tag, a repeated tag, a wrong-length value, a non-UTF-8 or NUL string, and a payload with bytes left over are refused; every length is checked against the remaining bytes before anything is allocated.

**Exported C symbols** (`ojas-gusset-engine/src/lib.rs`): `ojas_set_heap_ceiling` (`ojas-gusset-engine/src/lib.rs:105`), `ojas_set_model_root` (`ojas-gusset-engine/src/lib.rs:113`), `ojas_engine_init` (`ojas-gusset-engine/src/lib.rs:160`), `ojas_engine_reset` (`ojas-gusset-engine/src/lib.rs:185`), `ojas_last_error_len` (`ojas-gusset-engine/src/lib.rs:197`), `ojas_copy_last_error` (`ojas-gusset-engine/src/lib.rs:208`), `ojas_take_last_error` (`ojas-gusset-engine/src/lib.rs:233`). Go's cgo block declares five of them (`go/ffi.go:3-20`).

**Return codes and ownership.**

| Rule | Statement | Evidence |
|---|---|---|
| Return codes | `ojas_set_model_root` and `ojas_engine_init` return 0 on success, -1 on a refused argument or failed install (the message goes to the last-error slot), -2 for a caught panic | `ojas-gusset-engine/src/lib.rs:113-150,160-182` |
| Input pointers | `ojas_set_model_root`: `ptr` readable for `len` bytes for the call (null only when `len` is 0); bytes are copied before return | `ojas-gusset-engine/src/lib.rs:108-112` doc |
| Output buffers | The caller owns `dst`; the engine copies and never stores the pointer. `ojas_take_last_error` returns the full message length even when `cap` is shorter, copies the prefix, and clears the slot only on a whole copy; it stages only the message size (reserved fallibly), 0 if that is refused | `ojas-gusset-engine/src/lib.rs:224-268` |
| Init | The first `ojas_engine_init` clears gusset's registry then installs the ojas opcodes; later calls change nothing, from any number of threads | `ojas-gusset-engine/src/lib.rs:152-159`; `install_engine`, `ojas-capi/src/engine.rs:93-107` |
| Reset | `ojas_engine_reset` drops every session; hooks stay registered | `ojas-gusset-engine/src/lib.rs:184-193` |
| Panics | Caught on the worker thread and poison the gusset handle until `Close()`; `catch_unwind` cannot catch aborts, OOM from infallible allocations or stack overflow | `ojas-capi/README.md` "Security invariants" 6 |
| Sessions | A model id is a `u64`; two calls on one id never overlap (`ErrBusy`); 64 sessions; `Free` of an unknown id is an error; `Close` joins workers (30 s join budget) and drops every model | `go/api.go:21-34,749-767`; `ojas-capi/src/session.rs:15` |
| Paths | Every path is relative to the root set by `SetModelRoot`: no `..`, no absolute path, canonical form stays under the root; 4 KiB path cap (`INLINE_PATH_MAX`) | `ojas-capi/README.md` "Security invariants" 1; `ojas-capi/src/load.rs:25` |
| Cancellation | A cancelled step before the optimizer commits nothing; a cancel after the optimizer started does not stop it, and the next result's `Step` says which happened | `go/api.go:19-47` doc |

**Error codes.** Errors cross as strings with an in-band prefix; Go maps a prefix, only at the start of the message, to a sentinel (`go/ffi.go:92-103`, `go/api.go:136-177`):

| Prefix (`ojas-capi/src/lib.rs:54-90`) | Go sentinel | Meaning |
|---|---|---|
| `ojas:E_CAPACITY:` | `ErrCapacity` | byte budget, process ceiling, the 64-model table, or context length |
| `ojas:E_DEVICE_LOST:` | `ErrDeviceLost` | device lost; also still reported when it leaves the trainer poisoned |
| `ojas:E_TIMEOUT:` | `ErrTimeout` | a device wait ran out; model usable, retry safe |
| `ojas:E_NONFINITE:` | `ErrNonFinite` | NaN or infinity before the optimizer; nothing committed |
| `ojas:E_BUSY:` | `ErrBusy` | another call holds this id |
| `ojas:E_POISONED:` | `ErrPoisoned` | trainer left partly updated; resume from a checkpoint |
| `ojas:E_PRESSURE:` | `ErrPressure` | kernel reports critical memory pressure; refused before starting, retry later (`ojas-capi/src/engine.rs:153-170`) |
| `ojas:E_TARGET:` | `ErrTarget` | SAVE named a directory that is neither empty nor an earlier checkpoint; left untouched |
| (gusset) | `context.Canceled` | the call's context ended |

**Device rules.** Metal or wgpu that cannot open is the load's error; no CPU session stands in. Device 5 (CUDA) is refused at decode (`DEVICE_CUDA`, `ojas-capi/src/load.rs:51,294`; pinned at `ojas-capi/src/tests.rs:1273`). `numerics` is CPU-only (section 3).

**Enforced by:** `ojas-capi/src/tests.rs`, `adversarial_tests.rs`, `ops_tests.rs`, `gate_adversarial.rs`, `gate_w11_adversarial.rs`; `ojas-gusset-engine/src/lib.rs:285` (`the_heap_ceiling_refuses_only_large_requests_and_take_last_error_survives_it`); Go: `go/api_test.go`, `model_test.go`, `heap_ceiling_test.go`, `wait_timeout_test.go`, `adversarial_oom_test.go`.

**Canonical docs:** [ojas-capi/README.md](../../ojas-capi/README.md), [go/README.md](../../go/README.md), [framework-design.md](../framework-design.md) section 7, and gusset's own docs for the ABI.

---

## 11. Unsafe-code policy

**Normative statement.** Library code is safe Rust. `unsafe` lives only in the crates below, and new code stays safe.

| Crate | Lint line | Evidence |
|---|---|---|
| `ojas-core`, `ojas-cpu`, `ojas-autograd`, `ojas-oracle`, `ojas-data`, `ojas-io`, `ojas-infer`, `ojas-kernels`, `ojas-wgpu`, `ojas-capi`, `ojas-model`, `ojas-train`, `ojas-cluster` (and external `ojas-metal` in `github.com/bharathvbcr/tessl`) | `#![forbid(unsafe_code)]` | first lines of each `src/lib.rs` (for example `ojas-core/src/lib.rs:9`, `ojas-capi/src/lib.rs:13`) |
| `ojas-hip` | `forbid` unless the device feature is on (`cfg_attr(not(feature = "hip"), forbid(unsafe_code))`) | `ojas-hip/src/lib.rs:16` |
| `ojas-simd`, `ojas-device`, `ojas-test-support` | `#![deny(unsafe_code)]` with `unsafe` blocks allowed where needed | `ojas-simd/src/lib.rs:69`, `ojas-device/src/lib.rs:10`, `ojas-test-support/src/lib.rs:16` |
| `ojas-gusset-engine` | no lint; contains `unsafe` (the C ABI and the `GlobalAlloc` wrapper, each with a `// SAFETY:` comment) | `ojas-gusset-engine/src/lib.rs:68-99,108-113` |
| `ojas-qwen35` | no lint, and no `unsafe` token in `src/` (`rg -c` returned no match) | `ojas-qwen35/src` |

Both profiles set `panic = "unwind"`, and the release profile also sets `overflow-checks = true` (`Cargo.toml:40-45`), so size arithmetic should be checked and refuse, not panic. The sanctioned `unsafe` in `tessl` is `SharedBuf` (`src/shared_buf.rs` in external `github.com/bharathvbcr/tessl`, an audited `unsafe impl Send + Sync` over a shared Metal buffer; described in `AGENTS.md`). `ojas-core` and `ojas-metal` must not add their own `unsafe impl Send` or `Sync` for a device buffer.

**Enforced by:** the compiler (the lint lines). There is no CI check that a new crate sets a lint (inferred: no such step in `.github/workflows/test.yml` was found by reading its step names).

**Canonical doc:** [AGENTS.md](../../AGENTS.md) "Safe Rust".

---

## 12. MSRV and toolchain policy

**Normative statement.** The MSRV is `rust-version = "1.100"` in the workspace `Cargo.toml` (`Cargo.toml:35`; set by the owner on 2026-11-12, was 1.97). Do not lower it below gusset's floor; tessl path-depends on `ojas-core` and `ojas-io`, so its floor must not sit below this one. All members inherit `rust-version.workspace`; the workspace edition is 2021 (`Cargo.toml:28`). CI's `msrv` job reads the field with `sed` and installs exactly that toolchain, then builds every target (`.github/workflows/test.yml:270-299`); `ci_local.sh` reads it the same way (`msrv_gate`, `scripts/ci_local.sh:197-216`) and a missing MSRV, nightly or gotip toolchain ends the run `ci:local INCOMPLETE` (exit 3), not pass. Other CI jobs use `rustup toolchain install stable`. Go: `go/go.mod` says `go 1.27`; CI sets `GO_VERSION: "1.27.x"` (`.github/workflows/test.yml:42`). Rust 1.100 changed Cargo's build-dir layout (no `deps/`); find test binaries with `--message-format=json`, never a `deps/` glob (AGENTS.md).

Dependency policy: `cargo deny check` against `deny.toml` (yanked and advisories denied; allowed licenses Apache-2.0, BSD-2-Clause, ISC, MIT, Unicode-3.0, Zlib; duplicates warn; all features on). Format with `./scripts/fmt_check.sh` (`--fix` to apply) to format all workspace members consistently. Because `ffi/gusset` lives inside this repository with intra-workspace relative paths and one `Cargo.lock`, a single `git clone` and linked `git worktree` checkouts build and test the `ojas` workspace natively without external sibling checkouts (`AGENTS.md:39-43`), while `tessl` (with `ojas-metal`), `sparsl`, and private `ojas-cuda` live in external repositories.

**Enforced by:** `.github/workflows/test.yml` `msrv` job; `scripts/ci_local.sh`; `scripts/fmt_check.sh`; `deny.toml`.

**Canonical doc:** [AGENTS.md](../../AGENTS.md) "Commands".

---

## Doc drift noticed

| # | Doc says | Code says |
|---|---|---|
| 3 | `AGENTS.md` "Adding a `Backend` method" step 1: add it "to the `Backend` trait" | `Backend` is an empty aggregate; methods go in `BackendCore`, `BackendFloat`, `BackendInt` or `BackendModule` (`ojas-core/src/backend.rs:2935`) |
| 4 | `AGENTS.md` step 4: "an override [in `autocast.rs`] that states its bf16 policy" | The enforced mechanism is the `SAM_AUTOCAST_POLICY` table plus `autocast_sam_policy.rs:592`, which fails on a method without a class (see section 1) |
| 5 | `README.md:128`: under Exact "identical seeds give identical bits across thread counts and machines" | True for ops except cross-entropy's loss, whose `ln` is platform libm (`ojas-core/src/backend.rs:31-35`); and Metal's `Exact` covers only the GEMM set above while still reporting `Exact` |
| 6 | `AGENTS.md` "Safe Rust" lists the lint exceptions | It omits `ojas-test-support` (`deny`, `ojas-test-support/src/lib.rs:16`). |
| 7 | `docs/checkpoint-v1.md` cites `ojas-io/src/checkpoint.rs:200` for the step read | The step read is at `ojas-io/src/checkpoint.rs:204` in the working tree (line drift from edits; behaviour as documented) |
| 8 | `docs/data-formats.md` is titled "Image data formats" | It specifies only MNIST and CIFAR-10; the token-bin and FineWeb formats are specified only in `ojas-data/src/tokens.rs` and `ojas-data/README.md` |
| 9 | `docs/adaptive-resources.md` reads as a resource-budget spec | It is a dated audit and decision log; the normative text for the Budget is the doc comments in `budget.rs` |
| 11 | Workspace `edition = "2021"` (`Cargo.toml:28`) | `ojas-train/Cargo.toml:7` sets `edition = "2024"` (not a doc claim; flagged because the toolchain policy page above would otherwise imply one edition) |

## Not verified

- Test results: no test was run. "Pinned by" means the named test exists and asserts it.
- The external `tessl` internals (`SharedBuf`, tessl-side `io-ownership.md` in `github.com/bharathvbcr/tessl`) and external `sparsl` were not read.
- That every Go opcode constant equals its Rust twin (no comparing test found).
- Image sampler determinism (data-formats.md) and the contents of the `ojas-data` and `ojas-cpu` budget tests named by file only.
- The `qd-train-checkpoint-v2` directory format of the LoRA trainer (`ojas-train/src/lappi/trainer.rs`).
- DevMap was not used: the repository was read with `rg` and `sed` directly, so absence claims (for example no `unsafe` in `ojas-qwen35`) rest on a default-config `rg -c`, not on `-uu`.
