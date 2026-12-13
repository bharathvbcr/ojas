#!/usr/bin/env python3
"""Enforce the Core ojas-nn GPU op tier across MetalBackend and WgpuBackend.

Every op in CORE_OJAS_NN_GPU_OPS must:
  1. Exist as a method on `ojas_core::Backend` (`ojas-core/src/backend.rs`).
  2. Appear in `METAL_SUPPORTED_OPS` (`ojas-metal/src/backend.rs`).
  3. Appear in `WGPU_SUPPORTED_OPS` (`ojas-wgpu/src/backend.rs`).

An identical tier list is enforced in `ojas-cuda/scripts/check_op_coverage.py`
against `CudaBackend`, so a new critical-path `ojas-nn` op cannot ship on CPU
without native GPU support across Metal, wgpu, and CUDA.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Machine-checked Core ojas-nn GPU op tier (89 ops).
# Deferred / outside-tier ops (conv_transpose2d, interpolate_bilinear,
# channel_layer_norm, seq_mean, l2_normalize, rms_qkv_norm_forward,
# rope_interleaved, dequant_affine_bf16) are intentionally excluded.
CORE_OJAS_NN_GPU_OPS: tuple[str, ...] = (
    # Core transfer, layout, sync
    "upload",
    "download",
    "sync",
    "fill",
    "permute",
    "concat",
    "slice",
    "slice_backward",
    # Embedding and linear
    "embedding_forward",
    "embedding_backward",
    "linear_forward",
    "linear_backward",
    "linear_backward_input",
    "linear_backward_weight",
    "linear_bias_forward",
    "linear_bias_backward",
    # Pointwise math, activations, dropout
    "mul_forward",
    "mul_backward",
    "sub_forward",
    "sub_backward",
    "div_forward",
    "div_backward",
    "pow_forward",
    "pow_backward",
    "sqrt_forward",
    "sqrt_backward",
    "exp_forward",
    "exp_backward",
    "log_forward",
    "log_backward",
    "residual_add_forward",
    "residual_add_backward",
    "scale_forward",
    "silu_forward",
    "silu_backward",
    "sigmoid_forward",
    "sigmoid_backward",
    "relu_forward",
    "relu_backward",
    "tanh_forward",
    "tanh_backward",
    "gelu_erf_forward",
    "gelu_erf_backward",
    "gelu_tanh_forward",
    "gelu_tanh_backward",
    "dropout_forward",
    "dropout_backward",
    # Broadcast and reductions
    "broadcast_add_forward",
    "broadcast_add_backward",
    "broadcast_mul_forward",
    "broadcast_mul_backward",
    "reduce_sum",
    "reduce_sum_backward",
    "reduce_mean",
    "reduce_mean_backward",
    # Normalizations
    "rms_norm_forward",
    "rms_norm_backward",
    "layer_norm_forward",
    "layer_norm_backward",
    "batch_norm_forward",
    "batch_norm_backward",
    "group_norm_forward",
    "group_norm_backward",
    # Vision
    "conv2d_forward",
    "conv2d_backward",
    "max_pool2d_forward",
    "max_pool2d_backward",
    "avg_pool2d_forward",
    "avg_pool2d_backward",
    # Softmax and losses
    "softmax_forward",
    "softmax_backward",
    "cross_entropy_mean_forward",
    "cross_entropy_mean_backward",
    "mse_loss_forward",
    "mse_loss_backward",
    "l1_loss_forward",
    "l1_loss_backward",
    "huber_loss_forward",
    "huber_loss_backward",
    # Optimizer and gradient utilities
    "clip_grad_norm",
    "adamw_step",
    "accumulate_grad",
    "scale_grad",
    # Decoding and mixed precision
    "argmax_rows",
    "topk_rows",
    "cast_bf16",
    "to_bf16",
    "to_f32",
    "autocast_region",
)


def parse_const_str_slice(path: pathlib.Path, const_name: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(rf"pub const {const_name}:\s*&\[&str\]\s*=\s*&\[(.*?)\];", text, re.S)
    if not m:
        raise RuntimeError(f"could not locate `pub const {const_name}` in {path}")
    return re.findall(r'"([^"]+)"', m.group(1))


def parse_trait_methods(path: pathlib.Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r"^\s*fn\s+([a-zA-Z0-9_]+)\s*(?:<|\()", text, re.M))


def main() -> int:
    errors: list[str] = []

    # Check duplicates in tier definition.
    if len(set(CORE_OJAS_NN_GPU_OPS)) != len(CORE_OJAS_NN_GPU_OPS):
        errors.append("CORE_OJAS_NN_GPU_OPS contains duplicate entries")

    trait_methods = parse_trait_methods(ROOT / "ojas-core/src/backend.rs")
    unknown = [op for op in CORE_OJAS_NN_GPU_OPS if op not in trait_methods]
    if unknown:
        errors.append(
            f"CORE_OJAS_NN_GPU_OPS names methods not in ojas-core/src/backend.rs: {unknown}"
        )

    for label, rel, const_name in [
        ("MetalBackend", "ojas-metal/src/backend.rs", "METAL_SUPPORTED_OPS"),
        ("WgpuBackend", "ojas-wgpu/src/backend.rs", "WGPU_SUPPORTED_OPS"),
    ]:
        supported = set(parse_const_str_slice(ROOT / rel, const_name))
        missing = [op for op in CORE_OJAS_NN_GPU_OPS if op not in supported]
        if missing:
            errors.append(
                f"{label} ({const_name} in {rel}) is missing Core ojas-nn GPU tier ops: {missing}"
            )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"gpu-op-tier OK ({len(CORE_OJAS_NN_GPU_OPS)} Core ojas-nn GPU ops verified on MetalBackend and WgpuBackend)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
