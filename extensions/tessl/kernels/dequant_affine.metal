// MLX-affine dequantisation: packed codes -> bf16, elementwise.
//
//   out[r, c] = bf16_rne( fma(float(scale[r, c / G]), float(q[r, c]), float(bias[r, c / G])) )
//
// Layout is MLX's, row-major: `packed` is u32 [rows, cols * BITS / 32] with the
// code of column c at bits [BITS * (c % (32 / BITS)), +BITS) of word
// c / (32 / BITS) (little-endian lanes); `scales` and `biases` are bf16
// [rows, cols / G]; `out` is bf16 [rows, cols]. Every row starts on a group
// boundary because the host refuses a `cols` that is not a multiple of G, so a
// flat index never straddles a group: the codes of one word share one scale and
// one bias (G is a multiple of the 8 codes a q4 word holds), and the group of
// flat element e is e >> group_shift.
//
// One rounding to bf16: s * q is exact (8-bit codes times an 8-bit mantissa),
// so the only roundings are the fused multiply-add's to f32 and the single
// f32 -> bf16 conversion; the two-rounding form bf16(bf16(s * q) + b) is wrong
// (qv2 FINDINGS section 3). The multiply-add IS fused on purpose: an unfused
// s * q overflows f32 where the exact product does not (scale 2^125, code 8,
// bias -bf16 max), and mx.dequantize returns the finite fused result there
// (tests/dequant_affine.rs, crafted golden). `bfloat(float)` is
// round-to-nearest-even, overflowing to +-infinity: the tests pin that on
// exact ties.
//
// Non-finite results are stored, not trapped (a sum beyond the bf16 range is
// +-infinity, as in `cast_f32_to_bf16`), and reported: a thread whose output
// holds an infinity or a NaN stores 1 to `*fault` (a store, not an OR: a
// caller's own non-zero code is overwritten with 1, and a clean dequant leaves
// the word unchanged, so each run wants a word of its own). The word is the
// caller's, is never cleared here, and is one word shared by every thread
// (unlike `i8_quantize_rows`, whose `bad` flag is per row); the caller reads it
// once, after as many dequants as it likes have stored into it. The test is on the
// exponent bits, an integer test fast math cannot fold (see `qwen35_round_stochastic`).
//
// Default (fast) math applies, as in the other kernels: the GPU flushes f32
// subnormals, so a subnormal scale, bias or result behaves as a signed zero.
// tests/dequant_affine.rs records what the device does against the IEEE host
// formula and against mlx.
#include <metal_stdlib>
using namespace metal;

// 8 bytes (q8) or 16 bytes (q4) of bf16 pairs in one vector store. The vector
// pointer type is `packed_`, so it needs only the 4-byte alignment every bf16
// pair already has.
inline void store_pairs(device bfloat *dst, thread const uint (&p)[2])
{
    *reinterpret_cast<device packed_uint2 *>(dst) = packed_uint2(p[0], p[1]);
}

inline void store_pairs(device bfloat *dst, thread const uint (&p)[4])
{
    *reinterpret_cast<device packed_uint4 *>(dst) = packed_uint4(p[0], p[1], p[2], p[3]);
}

// One word per thread: BITS = 8 -> 4 codes, 8 bytes out; BITS = 4 -> 8 codes,
// 16 bytes out.
template <int BITS>
inline void dequant_affine_word(
    device const uint *packed,
    device const bfloat *scales,
    device const bfloat *biases,
    device bfloat *out,
    device atomic_uint *fault,
    uint n_words,
    uint group_shift,
    uint gid)
{
    constexpr uint CODES = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;
    if (gid >= n_words) return;

    const ulong first = (ulong)gid * CODES;
    const ulong group = first >> group_shift;
    const float s = float(scales[group]);
    const float b = float(biases[group]);
    const uint w = packed[gid];

    uint pairs[CODES / 2];
    uint non_finite = 0u;
#pragma clang loop unroll(full)
    for (uint i = 0; i < CODES; i += 2) {
        const float q0 = float((w >> (BITS * i)) & MASK);
        const float q1 = float((w >> (BITS * (i + 1))) & MASK);
        const ushort lo = as_type<ushort>(bfloat(fma(s, q0, b)));
        const ushort hi = as_type<ushort>(bfloat(fma(s, q1, b)));
        non_finite |= ((uint)lo & 0x7f80u) == 0x7f80u;
        non_finite |= ((uint)hi & 0x7f80u) == 0x7f80u;
        pairs[i / 2] = (uint)lo | ((uint)hi << 16);
    }

    store_pairs(out + first, pairs);
    if (non_finite != 0u) {
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
    }
}

#define TESSL_DEQUANT_AFFINE_KERNEL(NAME, BITS)                     \
    kernel void NAME(                                               \
        device const uint *packed [[buffer(0)]],                    \
        device const bfloat *scales [[buffer(1)]],                  \
        device const bfloat *biases [[buffer(2)]],                  \
        device bfloat *out [[buffer(3)]],                           \
        device atomic_uint *fault [[buffer(4)]],                    \
        constant uint &n_words [[buffer(5)]],                       \
        constant uint &group_shift [[buffer(6)]],                   \
        uint gid [[thread_position_in_grid]])                       \
    {                                                               \
        dequant_affine_word<BITS>(                                  \
            packed, scales, biases, out, fault, n_words, group_shift, gid); \
    }

TESSL_DEQUANT_AFFINE_KERNEL(dequant_affine_q8_bf16, 8)
TESSL_DEQUANT_AFFINE_KERNEL(dequant_affine_q4_bf16, 4)

// Exact OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mantissa, no infinities,
// 0x7F/0xFF = NaN) to f32.
inline float fp8_e4m3_to_f32(uchar bits)
{
    const uint sign = uint(bits & 0x80u) << 24u;
    const uint exp = uint((bits >> 3u) & 0x0Fu);
    const uint man = uint(bits & 0x07u);
    if (exp == 0u) {
        if (man == 0u) {
            return as_type<float>(sign);
        }
        // Subnormal: man * 2^-9, exact in f32 (0x3B000000 == 2^-9).
        const float mag = float(man) * as_type<float>(0x3B000000u);
        return as_type<float>(sign | as_type<uint>(mag));
    }
    if (exp == 15u && man == 7u) {
        return as_type<float>(sign | 0x7FC00000u);
    }
    return as_type<float>(sign | ((exp + 120u) << 23u) | (man << 20u));
}

// OCP FP8 E4M3FN block-scaled dequantisation to bf16, elementwise:
//
//   out[r, c] = bf16_rne( fp8_e4m3_to_f32(data[r, c]) * float(scales[r, c / G]) )
//
// Uses the same fault-word protocol as dequant_affine_{q4,q8}_bf16: any NaN
// code (0x7F/0xFF), non-finite scale, or non-finite bf16 output stores 1 to
// `*fault` via integer bit-pattern checks that fast math cannot fold.
kernel void dequant_fp8_bf16(
    device const uchar *data [[buffer(0)]],
    device const bfloat *scales [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    device atomic_uint *fault [[buffer(3)]],
    constant uint &n_elems [[buffer(4)]],
    constant uint &group_shift [[buffer(5)]],
    constant uint &data_first [[buffer(6)]],
    constant uint &scales_first [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_elems) return;
    const ulong elem = (ulong)gid;
    const ulong group = elem >> group_shift;
    const uchar code = data[(ulong)data_first + elem];
    const ushort s_bits = as_type<ushort>(scales[(ulong)scales_first + group]);
    const float s = float(as_type<bfloat>(s_bits));
    const float v = fp8_e4m3_to_f32(code);
    const ushort ob = as_type<ushort>(bfloat(v * s));
    out[elem] = as_type<bfloat>(ob);
    const uint bad_code = ((uint)code & 0x7Fu) == 0x7Fu;
    const uint bad_scale = ((uint)s_bits & 0x7F80u) == 0x7F80u;
    const uint bad_out = ((uint)ob & 0x7F80u) == 0x7F80u;
    if ((bad_code | bad_scale | bad_out) != 0u) {
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
    }
}

