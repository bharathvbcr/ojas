# ojas (umbrella facade crate)

`ojas` is the workspace facade crate that re-exports the core tensor engine,
CPU backend, reverse-mode autograd tape, composable neural-network modules,
model definitions, data loading, serialization, and inference crates from a
single dependency.

## Re-exported Modules

- `ojas::core` (`ojas-core`): `Tensor`, `Backend`, `Budget`, `DType`, `Numerics`, `OjasError`
- `ojas::cpu` (`ojas-cpu`): `CpuBackend` (`Exact` and `Fast` numerics tiers)
- `ojas::autograd` (`ojas-autograd`): `Tape`, `Var`, `Grad`, reverse-mode autodiff
- `ojas::nn` (`ojas-nn`): `Module`, `Linear`, `Conv2d`, `RmsNorm`, `LayerNorm`, `Sequential`, `ParamStore`, `AdamW`, `Muon`, `Sgd`, `Trainer`
- `ojas::model` (`ojas-model`): nanolab GPT, `TapeStepProvider`, LoRA, checkpoints
- `ojas::data` (`ojas-data`): token bins, seeded resumable batch sampler, BPE
- `ojas::io` (`ojas-io`): streaming safetensors, atomic checkpoint helpers
- `ojas::infer` (`ojas-infer`): KV cache and autoregressive decoding

See the workspace [README.md](../README.md) and
[docs/handbook/using-ojas.md](../docs/handbook/using-ojas.md) for architecture
and usage details.
