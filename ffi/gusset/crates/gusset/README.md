# gusset

Rust runtime crate for the in-process Rust-to-Go FFI contract (`ffi/gusset`).

Provides the panic-catching C-ABI guard (`ffi_guard_code`), bounded worker pool with explicit 8 MiB stacks and `sigaltstack`, completion ring, POSIX wake pipe, ABI layout verification, and counting allocator accounting used by `ojas-capi` and `ojas-gusset-engine`.

See [`../../README.md`](../../README.md) for full architecture, Go bindings, and verification details.
