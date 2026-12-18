# ojas-dist

`ojas-dist` provides deterministic distributed collectives, Distributed Data Parallel (`DistributedDataParallel`), and Fully Sharded Data Parallel (`FullyShardedDataParallel`) training for the **ojas** framework.

Every collective staging buffer, gathered parameter, and sharded optimizer state is fallibly allocated and charged against an explicit `ojas_core::Budget`. The crate enforces `#![forbid(unsafe_code)]`.

---

## Core Components

| Area | Symbols | Purpose |
| :--- | :--- | :--- |
| **CPU Collectives** | `CpuCollectiveGroup`, `CpuCollective` | Multi-thread `BackendCollective` implementation with bounded wait timeouts and deterministic rank-order `f64` reductions |
| **DDP** | `DistributedDataParallel` | Broadcasts initial parameters from rank 0 and averages gradients across ranks via `all_reduce(..., ReduceOp::Mean)` |
| **FSDP** | `FullyShardedDataParallel`, `ShardedParam`, `FsdpOptimizer` | Shards parameters and optimizer state `1 / world_size` per rank, gathers parameters into `Budget`-tracked buffers on demand, and consolidates full checkpoints on rank 0 |

---

## Tests

```bash
cargo test -p ojas-dist
```
