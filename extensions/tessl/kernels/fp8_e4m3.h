// Shared BF16 and OCP FP8 E4M3FN conversion and typed KV load helpers.
// Fast-math safe: avoids INFINITY / NAN / HUGE_VAL / MAXFLOAT and self-compares.
#ifndef TESSL_FP8_E4M3_H
#define TESSL_FP8_E4M3_H

#include <metal_stdlib>
using namespace metal;

inline float tessl_flush_subnormal(float v)
{
    const uint w = as_type<uint>(v);
    if ((w & 0x7f800000u) == 0u) {
        const uint zero_bits = w & 0x80000000u;
        return as_type<float>(zero_bits);
    }
    return v;
}

inline ushort tessl_f32_to_bf16_bits(float v)
{
    const uint bits = as_type<uint>(v);
    const uint mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) {
        return ushort((bits >> 16u) | 0x0040u);
    }
    const uint round = 0x7fffu + ((bits >> 16u) & 1u);
    return ushort((bits + round) >> 16u);
}

inline float tessl_bf16_bits_to_f32(ushort bits)
{
    const uint wide = uint(bits) << 16u;
    return as_type<float>(wide);
}

// Round one f32 to bf16 (nearest even) and widen it back. NaN keeps its sign
// and top payload bits and sets the quiet bit.
inline float tessl_bf16(float v)
{
    const uint bits = as_type<uint>(v);
    const uint mag = bits & 0x7fffffffu;
    uint outb;
    if (mag > 0x7f800000u) {
        outb = ((bits >> 16u) | 0x0040u) << 16u;
    } else {
        const uint round = 0x7fffu + ((bits >> 16u) & 1u);
        outb = ((bits + round) >> 16u) << 16u;
    }
    return as_type<float>(outb);
}

// Exact OCP FP8 E4M3FN byte to f32 (matches `ojas_core::fp8::fp8_e4m3_to_f32`).
// Sets `bad = true` when the byte is NaN (`0x7f` or `0xff`).
inline float tessl_fp8_e4m3_to_f32(uchar bits, thread bool &bad)
{
    const uint b = uint(bits);
    const uint sign = (b & 0x80u) << 24u;
    const uint exp = (b >> 3u) & 0x0fu;
    const uint man = b & 0x07u;
    if (exp == 0u) {
        if (man == 0u) {
            return as_type<float>(sign);
        }
        const float v = float(man) * as_type<float>(0x3b000000u);
        const uint out_bits = sign | as_type<uint>(v);
        return as_type<float>(out_bits);
    }
    if (exp == 15u && man == 7u) {
        bad = true;
        const uint nan_bits = sign | 0x7fc00000u;
        return as_type<float>(nan_bits);
    }
    const uint norm_bits = sign | ((exp + 120u) << 23u) | (man << 20u);
    return as_type<float>(norm_bits);
}

// Round f32 to OCP FP8 E4M3FN using round-to-nearest-even with satfinite
// clamping at +/-448.0 (matches `ojas_core::fp8::f32_to_fp8_e4m3`).
inline uchar tessl_f32_to_fp8_e4m3(float value)
{
    const uint bits = as_type<uint>(value);
    const uchar sign = uchar((bits >> 24u) & 0x80u);
    const uint abs_bits = bits & 0x7fffffffu;
    if (abs_bits >= 0x7f800000u) {
        return sign | 0x7fu;
    }
    const int e = int(abs_bits >> 23u) - 120;
    if (e >= 16) {
        return sign | 0x7eu;
    }
    if (e <= 0) {
        if (e < -3) {
            return sign;
        }
        const uint m = (abs_bits & 0x007fffffu) | 0x00800000u;
        const uint shift = uint(21 - e);
        const uint r = m >> shift;
        const uint rem = m & ((1u << shift) - 1u);
        const uint half_bit = 1u << (shift - 1u);
        const uint rounded = (rem > half_bit || (rem == half_bit && (r & 1u) == 1u)) ? (r + 1u) : r;
        return sign | uchar(rounded);
    }
    uint h = (uint(e) << 3u) | ((abs_bits >> 20u) & 0x07u);
    const uint rem = abs_bits & 0x000fffffu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (h & 1u) == 1u)) {
        h += 1u;
    }
    const uchar clamped = uchar(min(h, 0x7eu));
    return sign | clamped;
}

// Read element `idx` from a 4-byte-aligned KV buffer whose dtype is
// `0 = F32`, `1 = Bf16`, `2 = Fp8E4M3`. Sets `bad = true` on NaN/Inf.
inline float tessl_ld_kv(
    device const uchar *buf,
    ulong idx,
    uint dtype_tag,
    thread bool &bad)
{
    if (dtype_tag == 0u) {
        const float x = reinterpret_cast<device const float *>(buf)[idx];
        bad = bad || !isfinite(x);
        return x;
    }
    if (dtype_tag == 1u) {
        const ushort b = reinterpret_cast<device const ushort *>(buf)[idx];
        bad = bad || ((b & 0x7f80u) == 0x7f80u);
        return tessl_bf16_bits_to_f32(b);
    }
    return tessl_fp8_e4m3_to_f32(buf[idx], bad);
}

#endif // TESSL_FP8_E4M3_H
