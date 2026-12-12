# ojas-kernels

`ojas-kernels` provides hardware-agnostic kernel source strings, workgroup execution grid geometry, shader assembly utilities, and mathematical parity harnesses for GPU backends across the **ojas** stack.

It depends exclusively on `ojas-core` (`#![forbid(unsafe_code)]`) and does not link directly to Metal, WebGPU, CUDA, or HIP driver runtimes.

> [!NOTE]
> By decoupling kernel text and grid geometry calculations from backend driver types, `ojas-kernels` enables out-of-process runners, cross-compilers, and lightweight unit testing of GPU dispatch logic without requiring a physical GPU adapter.

---

## Architectural Role

```mermaid
flowchart TD
    accTitle: ojas-kernels architectural role and crate dependencies
    accDescr: Shows ojas-wgpu and RNG consumer crates depending on ojas-kernels for launch geometry, WGSL shader sources, parity test helpers, and SplitMix64, while ojas-kernels builds on ojas-core.
    subgraph Consumers["Crates that depend on it (Cargo.toml)"]
        WGPU["ojas-wgpu (WgpuBackend)"]
        Rng2["ojas-autograd, ojas-infer, ojas-data, ojas-model (SplitMix64)"]
    end

    subgraph KernelSubstrate["ojas-kernels (Pure Geometry & Shaders)"]
        Geo["geometry.rs\n- gemm_grid(m, n, max_per_dim)\n- grid_1d(n, threads, limits)\n- cover_1d(n, grid)\n- attention_tiles(head_dim, shared_bytes)\n- cached_attention_splits(rows, kv_len)\n- fold_grid(groups, max_per_dim)"]
        Src["source.rs & wgsl/\n- wgsl_module(WgslModule)\n- affine_wgsl()"]
        Harness["harness.rs\n- linear_close()\n- max_abs()\n- splitmix_f32()"]
        Rng["rng.rs\n- SplitMix64"]
    end

    subgraph Core["Base Engine"]
        OjasCore["ojas-core (Tensors, DType, Budget)"]
    end

    WGPU --> KernelSubstrate
    Rng2 --> KernelSubstrate
    KernelSubstrate --> OjasCore
```

---

## Geometry & Workgroup Tiling

Execution grid dimensions are computed dynamically based on hardware limits and operator topologies:

```mermaid
flowchart LR
    accTitle: GEMM matrix tiling and GPU workgroup grid calculation
    accDescr: Maps output matrix dimensions M and N through gemm_grid tile sizing of 64 or 128 into 3D workgroup dispatch counts for x, y, and z.
    subgraph MatrixInput["Matrix C[M, N]"]
        Dims["M rows, N cols"]
    end

    subgraph Tiling["gemm_grid(m, n, max_per_dim)"]
        TileX["x_blocks = ceil(N / tile)"]
        TileY["y_blocks = ceil(M / tile)"]
        TileZ["z_blocks = 1"]
    end

    subgraph GPUGrid["Workgroup Dispatch Grid"]
        Grid["Grid(x_blocks, y_blocks, z_blocks)\ntile = gemm_tile(M, N): 128 when M, N >= 128, else 64"]
    end

    Dims --> Tiling
    Tiling --> GPUGrid
```

### Key Geometric Invariants
* **`ATTENTION_MAX_HEAD_DIM = 256`:** This is WGSL's limit only (one `@workgroup_size` invocation per head dimension, and WebGPU guarantees 256); Metal's causal forward is built at 512 (`ojas_core::METAL_MAX_HEAD_DIM`), so the constants differ on purpose until ft-6964cdbd unifies them. The tiled attention template is instantiated for padded head widths 16, 32, 64, 128 and 256; a wider head is refused with `OjasError::UnsupportedHeadDim`. `attention_tiles` picks the forward row/key blocks and the backward block that fit the device's workgroup storage (every width fits 16 KiB), with `ATTENTION_PARTS = 4` lanes per row. `attention_module` (`source.rs`) expands thread-private array accumulators into explicit register variables (`acc0..`, `dk0..`, `dv0..`, `fdot0..`, `dpdot0..`, `sdot0..`, `ksdot0..`, `kdpdot0..`, `q_reg0..`), inverts inner dot-product loops from `(c, d4)` to `(d4, c)` so each `Q`/`dO`/`K` `vec4<f32>` slice is loaded once and reused across keys in the tile with unchanged per-key accumulation order (`d4 = 0..DP4`), and in `attn_bwd_dkv` keeps each query block's `Q` in registers (`q_reg0..`), so after the `dO` pass `b_a` is refilled from registers rather than read again from global memory.
* **`GEMM_TILE = 64`, `GEMM_BIG_TILE = 128`:** `gemm_tile` picks the 128x128 register-blocked tile (8x8 outputs per lane, double-buffered k steps) when both output sides reach 128, else the 64x64 tile. Both sum k in ascending order in explicit `vec4<f32>` register accumulators: four per lane on the 64x64 tile (`acc0..acc3`, a 4x4 block) and sixteen on the 128x128 tile (`acc0..acc15`), with no private arrays. Loads and stores take a whole `vec4` when all four elements are in bounds and fall back to per-element guards at the edges (`gemm.wgsl` `load_row`, `store_row`, `big_load_a`, `big_load_b`). Words 7-10 place A, B and C at element offsets and make C accumulate; an accumulating call starts its registers from C, so a product split along k rounds as one call would.
* **Checked Arithmetic:** `grid_1d` takes its block count with `div_ceil`, refuses a zero thread count or grid limit, and shrinks the block count so `blocks * threads` fits `u32` (the kernel grid-strides over the rest). `cover_1d` lists every index that grid-stride loop visits in `u64` with `checked_add`.

---

## Shader Catalog & Dispatch Modules

```mermaid
flowchart TD
    accTitle: WGSL shader catalog and module assembly pipeline
    accDescr: Feeds common, affine, GEMM, attention, and cached attention WGSL sources into wgsl_module, which injects shared declarations, concatenates kernel code, and returns a module ready for naga validation.
    subgraph Shaders["Shader Distribution Pipeline"]
        direction TB
        Common["common.wgsl\nParameter words, fault word, first-fault record"]
        AffineWGSL["affine.wgsl\nPointwise linear scaling: y = x * scale + bias"]
        GemmWGSL["gemm.wgsl\n64x64 and 128x128 register-blocked tiled matmul"]
        AttnWGSL["attention.wgsl\nTiled causal flash attention: online-softmax forward; dQ and dK/dV backward passes without atomics"]
        CachedWGSL["cached_attention.wgsl\nSplit-key attention against a time-major KV cache, merged in a fixed order"]
    end

    subgraph Assembly["wgsl_module(WgslModule)"]
        Header["Inject common math declarations"]
        Body["Concatenate operator kernel text"]
        Validation["Return compiled WgslModule ready for naga validation"]
    end

    Common --> Assembly
    AffineWGSL --> Assembly
    GemmWGSL --> Assembly
    AttnWGSL --> Assembly
    CachedWGSL --> Assembly
```

---

## Parity Verification Harness (`harness.rs`)

`linear_close` runs `linear_forward` on two backends from the same deterministic inputs (`splitmix_f32`), moving data with each backend's own `upload` and `download`, so a device backend runs its kernel. `ojas-wgpu/tests/parity.rs` calls it against `ojas-cpu`.

`SplitMix64` (`rng.rs`) is the workspace's one SplitMix64, with the state as an explicit counter. `splitmix_f32` draws from it, and so do `ojas-autograd`'s tiny-model initialiser, `ojas-infer`'s sampler and `ojas-data`'s `CounterRng` (a re-export), so one seed is one stream in every crate. Its tests pin the reference stream and the bits each replaced copy produced.

> [!IMPORTANT]
> `max_abs` returns `f64::INFINITY` when either side holds a non-finite value, so no tolerance accepts a NaN or infinite output.
