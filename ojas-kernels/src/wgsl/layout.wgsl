// Layout moves. Values travel as u32 words, never through f32 arithmetic, so
// the output bits are the input bits: NaN payloads, -0.0 and subnormals
// included. The words are f32 values, and a non-finite one (exponent all
// ones) raises the launching op's fault bit like every other op's output;
// it is still moved unchanged.
//
// permute: one lane per output element. Words: 0 element count, 1 rank.
// geom holds `rank` output extents, then `rank` input strides (in elements)
// listed in output-axis order. Output element i is input element
// sum_a coord_a(i) * geom[rank + a], with coord_a the row-major digits of i.

@group(0) @binding(2) var<storage, read> src: array<u32>;
@group(0) @binding(3) var<storage, read> geom: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst: array<u32>;
@group(0) @binding(5) var<storage, read> status_in: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn permute(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let rank = pw(1u);
    var rem = i;
    var at = 0u;
    for (var a = rank; a > 0u; a = a - 1u) {
        let extent = geom[a - 1u];
        at = at + (rem % extent) * geom[rank + a - 1u];
        rem = rem / extent;
    }
    let w = src[at];
    if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
    dst[i] = w;
}

// kv_cache_write: src [B, Tn, row] into the ring dst [B, Tcap, row], time
// `at + t` in slot (at + t) % Tcap, one lane per source word. Words: 0
// element count (B * Tn * row), 1 Tn * row, 2 Tcap * row, 3 at % Tcap,
// 4 row, 5 Tcap. status_in is this call's fault word, set by a
// finiteness check of src: if it is set nothing is written and the op's bit
// is raised in the context's word, so the cache is never half-written.
@compute @workgroup_size(256, 1, 1)
fn kv_write(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    // All four mask words: the op's bit is in word `index >> 5`.
    if ((status_in[0] | status_in[1] | status_in[2] | status_in[3]) != 0u) {
        if (i == 0u) { raise(); }
        return;
    }
    let per_src = pw(1u);
    let row = pw(4u);
    let r = i % per_src;
    let slot = (pw(3u) + r / row) % pw(5u);
    dst[(i / per_src) * pw(2u) + slot * row + r % row] = src[i];
}

// bf16 storage packs two values a word, element 2j in the low half of word
// j (little-endian bytes).
//
// widen_bf16: one lane per output element, `bits << 16`, so every value is
// exact. Words: 0 element count, 1 the first element's half within src
// word 0 (0 or 1), 2 raise on a NaN or an infinity (a matmul-class operand,
// which refuses them) or not (to_f32, where a NaN is a value). The value is
// widened either way.
@compute @workgroup_size(256, 1, 1)
fn widen_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let e = pw(1u) + i;
    let w = ((src[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu) << 16u;
    if (pw(2u) != 0u && (w & 0x7f800000u) == 0x7f800000u) { raise(); }
    dst[i] = w;
}

fn f16_bits_to_f32_bits(h: u32) -> u32 {
    let sign = (h & 0x8000u) << 16u;
    let exp = (h >> 10u) & 0x1fu;
    let mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) {
            return sign;
        }
        var m = mant;
        var e: u32 = 113u;
        for (var k = 0u; k < 10u; k = k + 1u) {
            if ((m & 0x0400u) != 0u) { break; }
            m = m << 1u;
            e = e - 1u;
        }
        return sign | (e << 23u) | ((m & 0x03ffu) << 13u);
    }
    if (exp == 0x1fu) {
        if (mant == 0u) {
            return sign | 0x7f800000u;
        }
        return sign | 0x7fc00000u | (mant << 13u);
    }
    return sign | ((exp + 112u) << 23u) | (mant << 13u);
}

// widen_f16: one lane per output element, exact IEEE-754 binary16 -> binary32.
// Words: 0 element count, 1 first element's half within src word 0 (0 or 1),
// 2 raise on a NaN or an infinity (1 for compute operands, 0 for to_f32).
@compute @workgroup_size(256, 1, 1)
fn widen_f16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let e = pw(1u) + i;
    let h = (src[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu;
    let w = f16_bits_to_f32_bits(h);
    if (pw(2u) != 0u && (w & 0x7f800000u) == 0x7f800000u) { raise(); }
    dst[i] = w;
}

// narrow_bf16: src's f32 words rounded to bf16 (bf16_bits) and packed. One
// lane per output word. Word 0: element count; an odd count leaves the high
// half of the last word zero. A NaN is a value here, so this never raises.
@compute @workgroup_size(256, 1, 1)
fn narrow_bf16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = flat_group(wg, nwg) * 256u + lid.x;
    let n = pw(0u);
    let e = 2u * j;
    if (e >= n) { return; }
    var hi = 0u;
    if (e + 1u < n) { hi = bf16_bits(src[e + 1u]); }
    dst[j] = bf16_bits(src[e]) | (hi << 16u);
}

// concat_part: copies one input [outer, in_axis, inner] into
// dst [outer, out_axis, inner] at axis_offset.
// Words: 0 elems, 1 in_axis, 2 out_axis, 3 axis_offset, 4 inner.
@compute @workgroup_size(256, 1, 1)
fn concat_part(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let in_axis = pw(1u);
    let out_axis = pw(2u);
    let offset = pw(3u);
    let inner = pw(4u);
    let stride = in_axis * inner;
    let o = i / stride;
    let rem = i % stride;
    let a = rem / inner;
    let inn = rem % inner;
    let w = src[i];
    if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
    dst[(o * out_axis + offset + a) * inner + inn] = w;
}

// slice_fwd: gathers [outer, len, inner] from src [outer, in_axis, inner] at start.
// Words: 0 elems, 1 in_axis, 2 len, 3 start, 4 inner.
@compute @workgroup_size(256, 1, 1)
fn slice_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let in_axis = pw(1u);
    let len = pw(2u);
    let start = pw(3u);
    let inner = pw(4u);
    let stride = len * inner;
    let o = i / stride;
    let rem = i % stride;
    let a = rem / inner;
    let inn = rem % inner;
    let w = src[(o * in_axis + start + a) * inner + inn];
    if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
    dst[i] = w;
}

// slice_bwd: gather-only write of [outer, in_axis, inner] from src [outer, len, inner].
// Words: 0 elems, 1 in_axis, 2 len, 3 start, 4 inner.
@compute @workgroup_size(256, 1, 1)
fn slice_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let in_axis = pw(1u);
    let len = pw(2u);
    let start = pw(3u);
    let inner = pw(4u);
    let stride = in_axis * inner;
    let o = i / stride;
    let rem = i % stride;
    let a = rem / inner;
    let inn = rem % inner;
    if (a >= start && a < start + len) {
        let w = src[(o * len + (a - start)) * inner + inn];
        if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
        dst[i] = w;
    } else {
        dst[i] = 0u;
    }
}

// fill_words: fills dst[0..word_count] with value_word (and last_word at word_count - 1).
// Words: 0 word_count, 1 value_word, 2 last_word.
@compute @workgroup_size(256, 1, 1)
fn fill_words(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    let n = pw(0u);
    if (i >= n) { return; }
    dst[i] = select(pw(1u), pw(2u), i + 1u == n);
}
