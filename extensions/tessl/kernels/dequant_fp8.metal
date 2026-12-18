// OCP FP8 E4M3FN block-scaled dequantisation to BF16:
//   out[i] = bf16_rne(flush(fp8_e4m3_to_f32(data[data_first + i]) *
//                           flush(bf16_to_f32(scales[scales_first + (i >> group_shift)]))))
//
// `st` holds two status words: `st[0]` is raised on non-finite inputs
// (FP8 NaN or non-finite BF16 scale), and `st[1]` is raised on non-finite
// outputs.
#include "fp8_e4m3.h"

kernel void dequant_fp8_e4m3_bf16(
    device const uchar *data [[buffer(0)]],
    device const ushort *scales [[buffer(1)]],
    device ushort *out [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n_elems [[buffer(4)]],
    constant uint &group_shift [[buffer(5)]],
    constant uint &data_first [[buffer(6)]],
    constant uint &scales_first [[buffer(7)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n_elems) return;
    bool bad_in = false;
    const ulong elem_idx = (ulong)i;
    const float f = tessl_fp8_e4m3_to_f32(data[(ulong)data_first + elem_idx], bad_in);
    const ulong group = elem_idx >> group_shift;
    const ushort s_bits = scales[(ulong)scales_first + group];
    if ((s_bits & 0x7f80u) == 0x7f80u) {
        bad_in = true;
    }
    const float s = tessl_flush_subnormal(tessl_bf16_bits_to_f32(s_bits));
    const float v = tessl_flush_subnormal(f * s);
    const ushort ob = tessl_f32_to_bf16_bits(v);
    if (bad_in) {
        atomic_store_explicit(&st[0u], 1u, memory_order_relaxed);
    }
    if (!isfinite(v) || (ob & 0x7f80u) == 0x7f80u) {
        atomic_store_explicit(&st[1u], 1u, memory_order_relaxed);
    }
    out[elem_idx] = ob;
}
