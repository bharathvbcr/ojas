# Published GDN goldens

transformers 5.12.1's `torch_recurrent_gated_delta_rule` with
`use_qk_l2norm_in_kernel=True`, transcribed at float64 and run under torch
2.12.1 autograd (deterministic algorithms, CPU, numpy 2.5.0) for the
gradients: `B 1, H 2, Dk 128, Dv 16` at `T` in {1, 63, 64, 65, 130}, each with an
initial state and a final-state gradient. Rule: `published`.

They come from an out-of-tree generator (sha256
`99588cd127eb596e8572b1c1f73f6b7ef03e3c0e3ef833ea18858fbb99b373e0`) and live here
because `ojas_oracle::gdn` is their public reader. `SHA256SUMS` is the pin:
`ojas_oracle::gdn::verify_goldens` checks every file against it
(`ojas-oracle/tests/gdn.rs`). Do not edit or regenerate a file without updating
`SHA256SUMS`.
