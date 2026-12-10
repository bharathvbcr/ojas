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
    // All four mask words: ops 0..127 span words 0..=3.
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

// concat_copy: copies src [outer, src_axis, inner] into dst [outer, dst_axis, inner]
// at dst_offset along the concat axis.
// Words: 0 src_elems, 1 src_axis, 2 inner, 3 dst_axis, 4 dst_offset.
@compute @workgroup_size(256, 1, 1)
fn concat_copy(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let src_axis = pw(1u);
    let inner = pw(2u);
    let dst_axis = pw(3u);
    let dst_offset = pw(4u);
    let stride = src_axis * inner;
    let o = i / stride;
    let r = i % stride;
    let k = r / inner;
    let inn = r % inner;
    let w = src[i];
    if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
    dst[(o * dst_axis + (dst_offset + k)) * inner + inn] = w;
}

// slice_copy: copies rows start..start+len along axis from src [outer, axis_len, inner]
// into dst [outer, len, inner].
// Words: 0 dst_elems, 1 len, 2 inner, 3 axis_len, 4 start.
@compute @workgroup_size(256, 1, 1)
fn slice_copy(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let len = pw(1u);
    let inner = pw(2u);
    let axis_len = pw(3u);
    let start = pw(4u);
    let stride = len * inner;
    let o = i / stride;
    let r = i % stride;
    let k = r / inner;
    let inn = r % inner;
    let w = src[(o * axis_len + (start + k)) * inner + inn];
    if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
    dst[i] = w;
}

// slice_bwd: places src [outer, len, inner] at rows start..start+len of dst [outer, axis_len, inner],
// zeroing outside that range.
// Words: 0 dst_elems, 1 axis_len, 2 inner, 3 start, 4 len.
@compute @workgroup_size(256, 1, 1)
fn slice_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let axis_len = pw(1u);
    let inner = pw(2u);
    let start = pw(3u);
    let len = pw(4u);
    let stride = axis_len * inner;
    let o = i / stride;
    let r = i % stride;
    let k = r / inner;
    let inn = r % inner;
    if (k >= start && k < start + len) {
        let w = src[(o * len + (k - start)) * inner + inn];
        if ((w & 0x7f800000u) == 0x7f800000u) { raise(); }
        dst[i] = w;
    } else {
        dst[i] = 0u;
    }
}

// fill_words: writes constant word pw(1u) to dst[0..pw(0u)]. If pw(2u) != 0u
// (odd-element Bf16 tensor), the last word's high 16 bits are zeroed.
// Words: 0 word_count, 1 word_value, 2 odd_bf16.
@compute @workgroup_size(256, 1, 1)
fn fill_words(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    let n = pw(0u);
    if (i >= n) { return; }
    var w = pw(1u);
    if (pw(2u) != 0u && i + 1u == n) {
        w = w & 0xffffu;
    }
    dst[i] = w;
}
