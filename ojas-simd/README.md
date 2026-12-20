# ojas-simd

`ojas-simd` provides the **Fast-tier `f32` GEMM** (General Matrix Multiply) engine for `ojas`. It accelerates matrix operations using hardware SIMD vector extensions (ARM NEON, x86_64 AVX2+FMA) and optional hardware BLAS via Apple's Accelerate framework.

> [!NOTE]
> `ojas-cpu` represents the **Exact tier** (no FMA, strict ascending-$k$ additions for bit-identical reproducibility across diverse CPU microarchitectures). `ojas-simd` is the **Fast tier**, employing hardware FMA and SIMD vector lanes to maximize throughput.

---

## Architecture & SIMD Dispatch

```mermaid
flowchart TD
    accTitle: ojas-simd GEMM runtime dispatch across Accelerate, NEON, AVX2, and portable kernels
    accDescr: Routes matrix multiplication requests by size on macOS to Apple Accelerate BLAS for large products or to Backend detect, which selects ARM64 NEON, x86_64 AVX2 with FMA, or portable mul_add fallback kernels.
    subgraph Caller["ojas-cpu / High-Level Kernels"]
        Req["Matrix Multiplication Request\nC[m, n] = A[m, k] @ B[k, n]"]
    end

    subgraph Dispatcher["ojas-simd::sgemm_tile / sgemm_tile_with"]
        Check{"Backend::detect()"}
    end

    subgraph AccelerateCall["ojas-cpu call site (macOS, accelerate feature)"]
        Accelerate{"Fast product >= FAST_WHOLE_CALL_MACS\n(2^13 MAdds on macOS, ojas-cpu/src/gemm.rs:134)"}
    end

    subgraph ComputeEngines["SIMD Compute Kernels"]
        NEON["ARM64 NEON Kernel\n(arch::neon)"]
        AVX2["x86_64 AVX2 + FMA Kernel\n(arch::avx2)"]
        Portable["Portable Fallback\n(f32::mul_add chains)"]
        AppleBLAS["Apple Accelerate BLAS\n(cblas_sgemm, about 1.5–1.9 TFLOP/s recorded)"]
    end

    subgraph Output["Output Tensor"]
        C["Destination Matrix C[m, n]"]
    end

    Req --> Accelerate
    Accelerate -->|Large GEMM: sgemm_accelerate| AppleBLAS
    Accelerate -->|Small GEMM: sgemm_tile| Check
    Check -->|NEON available| NEON
    Check -->|AVX2 + FMA available| AVX2
    Check -->|neither| Portable

    AppleBLAS --> C
    NEON --> C
    AVX2 --> C
    Portable --> C
```

---

## Determinism Contract (`sgemm_tile`, `sgemm_tile_with`)

Each output element in `sgemm_tile` evaluates an uninterrupted fused multiply-add (FMA) chain in strictly ascending inner-product index $p$:

$$\text{acc} = \begin{cases} C[i, j] & \text{if accumulate} \\ +0.0 & \text{otherwise} \end{cases}$$
$$\text{for } p = 0 \dots k-1: \quad \text{acc} = \text{fma}(A[i, p], B[p, j], \text{acc})$$
$$C[i, j] = \text{acc}$$

```mermaid
sequenceDiagram
    accTitle: Deterministic single-rounding FMA accumulation order in sgemm_tile
    accDescr: Steps through ascending p from 0 to k-1 loading row A and column B elements into a SIMD FMA lane with single rounding per multiply-add before storing the final accumulator to output C.
    autonumber
    participant A as Row A[i, :]
    participant B as Col B[:, j]
    participant FMA as SIMD FMA Lane
    participant C as Out C[i, j]

    Note over FMA: acc = accumulate ? C[i,j] : 0.0
    loop For p = 0 to k - 1
        A->>FMA: Load A[i, p]
        B->>FMA: Load B[p, j]
        FMA->>FMA: acc = fma(A[i, p], B[p, j], acc) [single rounding]
    end
    FMA->>C: Store final acc
```

### Determinism Guarantees
* **Independent SIMD Chains:** Every SIMD lane executes an independent FMA chain without cross-lane reductions, guaranteeing that the bitwise result depends only on the corresponding row of $A$ and column of $B$.
* **Identical Results Across Tiling:** Splitting $C$ into arbitrary $M \times N$ tiles across worker threads yields bit-identical values to single-threaded sequential execution, provided the complete inner dimension $k$ is computed.
* **Cross-Architecture Equivalence:** The NEON, AVX2, and portable fallback implementations produce identical floating-point bit representations under test.

> [!WARNING]
> [`sgemm_accelerate`] delegates directly to Apple's proprietary Accelerate framework (`cblas_sgemm`). Because Accelerate utilizes dynamic multithreading heuristics and internal tree reductions, its results are **not bit-identical** across varying core counts or OS versions. Use `sgemm_tile` when bit-level determinism is required.

---

## Safety & Boundaries

> [!IMPORTANT]
> All dimension extents, leading dimensions, and buffer strides are validated using checked arithmetic before any low-level pointer access occurs. If any dimension is invalid or buffer memory is insufficient, execution halts immediately with [`SimdError`].
> 
> Unsafe operations are strictly isolated to the private `arch` submodule (`#![deny(unsafe_code)]` on the crate level).

### SimdError Taxonomy
`SimdError` is `#[non_exhaustive]` (`ojas-simd/src/lib.rs:107-199`). Its variants:
* `ExtentOverflow`: an operand's last-element index `(rows-1)*rs + (cols-1)*cs` overflows `usize`.
* `BufferTooShort`: a slice is shorter than its shape and strides require (carries `required` and `len`).
* `OverlappingOutputRows` (`m > 1 && c_rs < n`) and `OverlappingOutput`: output rows, or the spare range of an append, alias each other or an input.
* `BackendUnavailable`: `sgemm_tile_with` was asked for a `Backend` this CPU lacks.
* `UnsupportedLayout`, `DimensionTooLarge`: a layout or extent the call (for example `cblas_sgemm`'s `i32` extents) cannot take.
* `MismatchedLengths`, `OutputLength`, `LengthTooLarge`, `ReserveFailed`, `Incomplete`: length and capacity refusals of the append and band kernels.
* `NonFinite`: a lane was NaN or infinite where the kernel refuses it (`store_neg_abs_signs`).
* `RowWidth`: a gather `row` that is not a positive multiple of 64.

A zero extent is not an error: `m == 0` or `n == 0` writes nothing, and `k == 0` zeroes `C` unless `accumulate` (`ojas-simd/src/lib.rs:338-341`).

---

## Vector Operations: Accelerate (macOS) and NEON (aarch64)

The vDSP and vForce items below exist only with the `accelerate` feature on macOS (`#[cfg(all(feature = "accelerate", target_os = "macos"))]`); off macOS, enabling `accelerate` (or `--all-features`) is a safe additive no-op with no macOS framework link directives (matching `ojas-metal`). The NEON-named items exist only on aarch64 with NEON (`#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]`, `ojas-simd/src/lib.rs:866,975,1066`). `ojas-simd` exposes these primitives beyond matrix multiplication:

- **vDSP Elementwise Kernels:** [`vdsp_vmul`], [`vdsp_vadd`], and their append forms call stride-1 Apple vDSP kernels for high-throughput single-precision vector math.
- **Row Movement:** [`vdsp_mmov`] and [`vdsp_mmov_append`] copy 2D matrix rows with bitwise preservation of sign bits, subnormals, and `-0.0`.
- **vForce Vector Math:** [`vvexpf`] and [`vvexpf_inplace`] dispatch to Apple Accelerate's vectorized exponential function (`y[i] = exp(x[i])`).
- **Sign & Negative Absolute:** [`store_neg_abs_signs`] processes data in chunked vector passes: it validates lane finiteness, records element signs (`z < 0`), and stores `-|z|` in a single pass.
- **NEON Embedding Gather:** [`gather_embedding_rows`] gathers embedding rows (any `row` that is a positive multiple of 64; other widths are `RowWidth`) through ARM64 NEON pair loads/stores (`ldp`/`stnp`) into spare vector capacity, preserving subnormals, NaN payloads and `-0.0` (`ojas-simd/src/lib.rs:1043-1067`).
- **NEON Nanolab Head Pair Splitting:** [`split_nanolab_head_pairs_append`] loads 128 floats per token across adjacent heads, transposing 8×8 blocks in registers to unpack contiguous head blocks.
- **Token Band Partitioning:** [`with_nanolab_token_bands`] splits nanolab token batches across thread-safe time-row bands without allocation.
- **Edge Float Handling:** Preserves IEEE 754 invariants across vector operations, including subnormals, signed zeros, and non-finite value detection.

---

## Test Suites (40 tests under workspace)

- `tests/gemm.rs`: Multi-architecture GEMM determinism and cross-validation against references.
- `tests/embedding_gather.rs`: NEON embedding gather accuracy, duplicate IDs, and out-of-bounds refusals.
- `tests/vdsp.rs`: Apple vDSP vector addition, multiplication, and matrix row copy operations.
- `tests/vforce.rs`: Vectorized exponential accuracy and in-place transformations via vForce.
- `tests/neg_abs_signs.rs`: Vectorized negative-absolute transforms and boolean sign bit packing.
- `tests/reserved_f32.rs`: IEEE 754 edge-case compliance (subnormals, NaNs, infinities, signed zeros).
- `tests/accelerate.rs`: Integration with `cblas_sgemm` on Apple Silicon.
- `tests/errors.rs`: Checked shape validation and `SimdError` emission.
- `tests/fuzz.rs`: Random matrix dimension fuzzing.
- `tests/nanolab_bands.rs`: nanolab head-pair split and token-band partitioning.
- `tests/arch_msrv_comment.rs`: the MSRV named in `src/arch.rs` equals the package `rust-version`.

---

## Performance Profile (Apple M5 Pro)

* **NEON SIMD:** single-thread throughput is not recorded in any committed artifact. `examples/bench.rs` prints GFLOP/s per available backend at $256^3$, $512 \times 768 \times 768$ and $2048^3$.
* **Apple Accelerate:** three recorded readings, all prose in `docs/`, not `bench/results` rows: 0.41 ms at 512×768×768 (about 1.47 TFLOP/s, `docs/bench-cpu-vs-torch.md:164`, from `examples/bench.rs`), 0.31 ms at 512×768×768 (about 1.95 TFLOP/s) and 9.7 ms at 2048³ (about 1.77 TFLOP/s, `docs/bench-cpu-vs-torch.md:450-451`, taken under load). `docs/baseline.md:100-103` records 772–1112 GFLOP/s best for f32 through NumPy on Accelerate. $256^3$ has no recorded figure.
