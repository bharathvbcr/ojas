# ojas-kernelgen

`ojas-kernelgen` is a shared declarative GPU kernel code generator (`#![forbid(unsafe_code)]`, zero runtime dependencies) that compiles a single typed expression IR into four deterministic targets:

- **WGSL** (`ojas-kernels/src/wgsl/generated_math.wgsl`, plus the shared helper prelude `ojas-kernels/src/wgsl/generated_wide.wgsl`) for `WgpuBackend`
- **MSL** (via `--msl-out <path>`) for `MetalBackend` in `bharathvbcr/tessl`
- **Strict CUDA C** (`--fmad=false`, `#include`-free, deferred `NonFinite` fault-index compatible, via `--cuda-out <path>`) for `ojas-cuda`
- **Rust host mirrors** (`ojas-kernelgen/src/generated_host.rs`) for host parity validation against `CpuBackend`

## Architecture

- **`ir.rs`**: Typed expression IR (`ScalarType`, `BufferDecl`, `ParamDecl`, `UnaryOp`, `BinaryOp`, `Expr`, `Stmt`, `KernelKind`, `KernelSpec`), including a bit-exact counter-based `SplitMix64` dropout RNG node.
- **`specs.rs`**: Declarative op specifications covering the 20 shared math, dropout, and regression loss kernels (`sub`, `div`, `pow`, `sqrt`, `exp`, `log`, `dropout`, `mse_loss`, `l1_loss`, `huber_loss` forward and backward) plus 18 additional activation, broadcast, reduction, and softmax kernels.
- **`emit_wgsl.rs`**, **`emit_msl.rs`**, **`emit_cuda.rs`**, **`emit_rust.rs`**: Deterministic target emitters adhering to each backend's buffer layout, workgroup geometry, and deferred non-finite fault-reporting contract.
- **`generated_host.rs`**: Committed Rust host mirrors verified against `CpuBackend` in unit tests.
- **`generated_wide.wgsl`** (emitted by `emit_wgsl_prelude`): the one WGSL definition of the flush, `GenWideFloat` and its helpers, the wide tree sum, and the `rescale.rs` helpers. `ojas-kernels` prepends it, after `common.wgsl`, to the generated math module and to the hand-written modules that call those helpers, so `generated_math.wgsl` and the hand-written sources carry no copy; an `ojas-kernels` test fails if any other WGSL source declares one of its names.
- **`ftz.rs`**: The one subnormal-flush helper (`gen_flush_subnormal`) shared by the WGSL and MSL emitters. Those two targets back `SubnormalMode::FlushToZero` backends, in both numerics modes, so every `f32` the generated kernels load from or store to a device buffer goes through it: a subnormal becomes the zero of its sign, taken from the bits. Arithmetic between those loads and stores is left to the hardware's own flush. CUDA and the Rust host mirrors preserve subnormals and do not use it.
- **`rescale.rs`**: The bit-level helpers (`gen_rescale2`, `gen_rescale3`, `gen_quot`, `gen_half`) shared by the WGSL and MSL emitters for the max-rescaled loss reductions. wgpu compiles WGSL on Metal with fast math, which may reorder `s * (s * mean)` into the overflowing `(s * s) * mean`, factor `0.5 * p - 0.5 * t` into `0.5 * (p - t)`, or divide through a reciprocal that flushes to zero above 2^126. The helpers work on the bits or in the extended-range float, so none of those rewrites applies. The products and the halving round exactly as the written `f32` expression whenever that result is normal; the quotient divides mantissas in `[1, 2)` with the target's own `/`, so it is as accurate as that division.

## Usage

Verify committed generated artifacts match the IR with zero drift:

```sh
./scripts/check_kernelgen.sh
```

Regenerate committed WGSL and Rust host mirror files in place:

```sh
cargo run -p ojas-kernelgen -- --write
```

Emit the MSL or CUDA C kernel module to an external path (for `tessl`/`ojas-metal` or `ojas-cuda`):

```sh
cargo run -p ojas-kernelgen -- --write --msl-out ../tessl/ojas-metal/kernels/generated_math.metal
cargo run -p ojas-kernelgen -- --write --cuda-out ../ojas-cuda/src/generated_ops_kernels.cu
```
