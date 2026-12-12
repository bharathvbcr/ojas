// Spatial (2D vision + interleaved RoPE) kernels.
// Every backward pass is gather-only (zero float atomics) and every entry
// point uses at most seven data storage bindings.

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read> u0: array<u32>;
@group(0) @binding(6) var<storage, read_write> y0: array<f32>;

fn lane_index(wg: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
    return flat_group(wg, nwg) * 256u + lid.x;
}

// im2col: x0 [N, C, H, W] -> y0 [N * Oh * Ow, C * Kh * Kw].
// Words: 0 batch, 1 ch, 2 h, 3 w, 4 oh, 5 ow, 6 kh, 7 kw, 8 sh, 9 sw, 10 ph, 11 pw.
@compute @workgroup_size(256, 1, 1)
fn im2col(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let batch = pw(0u);
    let ch = pw(1u);
    let h = pw(2u);
    let w = pw(3u);
    let oh = pw(4u);
    let ow = pw(5u);
    let kh = pw(6u);
    let kw = pw(7u);
    let k_dim = ch * kh * kw;
    let total = batch * oh * ow * k_dim;
    if (idx >= total) { return; }

    let row = idx / k_dim;
    let col = idx - row * k_dim;
    let kw_i = col % kw;
    let tmp_c = col / kw;
    let kh_i = tmp_c % kh;
    let c = tmp_c / kh;

    let ow_i = row % ow;
    let tmp_r = row / ow;
    let oh_i = tmp_r % oh;
    let n = tmp_r / oh;

    let ih_s = i32(oh_i * pw(8u) + kh_i) - i32(pw(10u));
    let iw_s = i32(ow_i * pw(9u) + kw_i) - i32(pw(11u));
    var v = 0.0;
    if (ih_s >= 0 && ih_s < i32(h) && iw_s >= 0 && iw_s < i32(w)) {
        v = x0[((n * ch + c) * h + u32(ih_s)) * w + u32(iw_s)];
        report(v);
    }
    y0[idx] = v;
}

// col2im (gather-only, optional bias): x0 [N * Oh * Ow, C * Kh * Kw], x1 bias [C] -> y0 [N, C, H, W].
// Words: 0 batch, 1 ch, 2 h, 3 w, 4 oh, 5 ow, 6 kh, 7 kw, 8 sh, 9 sw, 10 ph, 11 pw, 12 has_bias.
@compute @workgroup_size(256, 1, 1)
fn col2im(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let batch = pw(0u);
    let ch = pw(1u);
    let h = pw(2u);
    let w = pw(3u);
    let total = batch * ch * h * w;
    if (idx >= total) { return; }

    let iw = idx % w;
    let t0 = idx / w;
    let ih = t0 % h;
    let t1 = t0 / h;
    let c = t1 % ch;
    let n = t1 / ch;

    let oh = pw(4u);
    let ow = pw(5u);
    let kh = pw(6u);
    let kw = pw(7u);
    let sh = pw(8u);
    let sw = pw(9u);
    let ph = pw(10u);
    let padw = pw(11u);
    let k_dim = ch * kh * kw;

    var acc = 0.0;
    if (pw(12u) != 0u) {
        acc = x1[c];
    }
    let ih_p = ih + ph;
    let iw_p = iw + padw;
    for (var khi = 0u; khi < kh; khi = khi + 1u) {
        if (ih_p < khi) { continue; }
        let num_h = ih_p - khi;
        if (num_h % sh != 0u) { continue; }
        let ohi = num_h / sh;
        if (ohi >= oh) { continue; }
        for (var kwi = 0u; kwi < kw; kwi = kwi + 1u) {
            if (iw_p < kwi) { continue; }
            let num_w = iw_p - kwi;
            if (num_w % sw != 0u) { continue; }
            let owi = num_w / sw;
            if (owi >= ow) { continue; }
            let row = (n * oh + ohi) * ow + owi;
            let col = (c * kh + khi) * kw + kwi;
            acc = acc + x0[row * k_dim + col];
        }
    }
    report(acc);
    y0[idx] = acc;
}

// Transpose [N, P, C] -> [N, C, P] with optional bias [C].
// Words: 0 batch, 1 ch, 2 spatial (P), 3 has_bias. x0 = src [N, P, C], x1 = bias [C]. y0 = dst [N, C, P].
@compute @workgroup_size(256, 1, 1)
fn nchw_from_npc(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let batch = pw(0u);
    let ch = pw(1u);
    let p = pw(2u);
    if (idx >= batch * ch * p) { return; }
    let pi = idx % p;
    let tmp = idx / p;
    let c = tmp % ch;
    let n = tmp / ch;
    var v = x0[(n * p + pi) * ch + c];
    if (pw(3u) != 0u) {
        v = v + x1[c];
    }
    report(v);
    y0[idx] = v;
}

// Transpose [N, C, P] -> [N, P, C].
// Words: 0 batch, 1 ch, 2 spatial (P). x0 = src [N, C, P]. y0 = dst [N, P, C].
@compute @workgroup_size(256, 1, 1)
fn npc_from_nchw(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let batch = pw(0u);
    let ch = pw(1u);
    let p = pw(2u);
    if (idx >= batch * ch * p) { return; }
    let c = idx % ch;
    let tmp = idx / ch;
    let pi = tmp % p;
    let n = tmp / p;
    let v = x0[(n * ch + c) * p + pi];
    report(v);
    y0[idx] = v;
}

// Channel sum partials for bias grad: x0 [N, C, S] -> y0 [C, chunks].
// Words: 0 batch, 1 ch, 2 spatial, 3 chunks. Grid: (chunks, C, 1).
@compute @workgroup_size(256, 1, 1)
fn chan_sum_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = pw(0u);
    let ch = pw(1u);
    let sp = pw(2u);
    let chunks = pw(3u);
    let chunk = wg.x;
    let c = wg.y;
    if (c >= ch || chunk >= chunks) { return; }
    let count = n * sp;
    let per = (count + chunks - 1u) / chunks;
    let lo = chunk * per;
    let hi = min(lo + per, count);
    var acc = 0.0;
    for (var idx = lo + lid.x; idx < hi; idx = idx + 256u) {
        let img = idx / sp;
        let s = idx - img * sp;
        acc = acc + x0[(img * ch + c) * sp + s];
    }
    let sum = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        y0[c * chunks + chunk] = sum;
    }
}

// Channel sum finish: x0 [C, chunks] -> y0 [C]. Words: 0 ch, 1 chunks.
@compute @workgroup_size(256, 1, 1)
fn chan_sum_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = flat_group(wg, nwg);
    if (c >= pw(0u)) { return; }
    let chunks = pw(1u);
    let base = c * chunks;
    var acc = 0.0;
    for (var k = lid.x; k < chunks; k = k + 256u) {
        acc = acc + x0[base + k];
    }
    let sum = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        report(sum);
        y0[c] = sum;
    }
}

// Depthwise conv2d forward (groups == Cin == Cout, dilation == [1, 1]).
// x0 = x [N, C, H, W], x1 = w [C, 1, Kh, Kw], x2 = bias [C]. y0 = y [N, C, Oh, Ow].
// Words: 0 batch, 1 ch, 2 h, 3 w, 4 oh, 5 ow, 6 kh, 7 kw, 8 sh, 9 sw, 10 ph, 11 pw, 12 has_bias.
@compute @workgroup_size(256, 1, 1)
fn dwconv_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let batch = pw(0u);
    let ch = pw(1u);
    let h = pw(2u);
    let w = pw(3u);
    let oh = pw(4u);
    let ow = pw(5u);
    if (idx >= batch * ch * oh * ow) { return; }

    let owi = idx % ow;
    let t0 = idx / ow;
    let ohi = t0 % oh;
    let t1 = t0 / oh;
    let c = t1 % ch;
    let n = t1 / ch;

    let kh = pw(6u);
    let kw = pw(7u);
    let sh = pw(8u);
    let sw = pw(9u);
    let ph = i32(pw(10u));
    let padw = i32(pw(11u));

    var acc = 0.0;
    if (pw(12u) != 0u) {
        acc = x2[c];
    }
    let x_base = (n * ch + c) * h * w;
    let w_base = c * kh * kw;
    for (var khi = 0u; khi < kh; khi = khi + 1u) {
        let ih = i32(ohi * sh + khi) - ph;
        if (ih < 0 || ih >= i32(h)) { continue; }
        for (var kwi = 0u; kwi < kw; kwi = kwi + 1u) {
            let iw = i32(owi * sw + kwi) - padw;
            if (iw < 0 || iw >= i32(w)) { continue; }
            acc = acc + x0[x_base + u32(ih) * w + u32(iw)] * x1[w_base + khi * kw + kwi];
        }
    }
    report(acc);
    y0[idx] = acc;
}

// Depthwise conv2d backward dx (gather-only).
// x0 = dy [N, C, Oh, Ow], x1 = w [C, 1, Kh, Kw]. y0 = dx [N, C, H, W].
// Words: 0 batch, 1 ch, 2 h, 3 w, 4 oh, 5 ow, 6 kh, 7 kw, 8 sh, 9 sw, 10 ph, 11 pw.
@compute @workgroup_size(256, 1, 1)
fn dwconv_bwd_dx(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let batch = pw(0u);
    let ch = pw(1u);
    let h = pw(2u);
    let w = pw(3u);
    if (idx >= batch * ch * h * w) { return; }

    let iw = idx % w;
    let t0 = idx / w;
    let ih = t0 % h;
    let t1 = t0 / h;
    let c = t1 % ch;
    let n = t1 / ch;

    let oh = pw(4u);
    let ow = pw(5u);
    let kh = pw(6u);
    let kw = pw(7u);
    let sh = pw(8u);
    let sw = pw(9u);
    let ph = pw(10u);
    let padw = pw(11u);

    let dy_base = (n * ch + c) * oh * ow;
    let w_base = c * kh * kw;
    let ih_p = ih + ph;
    let iw_p = iw + padw;
    var acc = 0.0;
    for (var khi = 0u; khi < kh; khi = khi + 1u) {
        if (ih_p < khi) { continue; }
        let num_h = ih_p - khi;
        if (num_h % sh != 0u) { continue; }
        let ohi = num_h / sh;
        if (ohi >= oh) { continue; }
        for (var kwi = 0u; kwi < kw; kwi = kwi + 1u) {
            if (iw_p < kwi) { continue; }
            let num_w = iw_p - kwi;
            if (num_w % sw != 0u) { continue; }
            let owi = num_w / sw;
            if (owi >= ow) { continue; }
            acc = acc + x0[dy_base + ohi * ow + owi] * x1[w_base + khi * kw + kwi];
        }
    }
    report(acc);
    y0[idx] = acc;
}

// Depthwise conv2d backward dw (gather-only, 1 workgroup per weight element (c, kh, kw)).
// x0 = x [N, C, H, W], x1 = dy [N, C, Oh, Ow]. y0 = dw [C, 1, Kh, Kw].
// Words: 0 batch, 1 ch, 2 h, 3 w, 4 oh, 5 ow, 6 kh, 7 kw, 8 sh, 9 sw, 10 ph, 11 pw.
@compute @workgroup_size(256, 1, 1)
fn dwconv_bwd_dw(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w_idx = flat_group(wg, nwg);
    let batch = pw(0u);
    let ch = pw(1u);
    let kh = pw(6u);
    let kw = pw(7u);
    if (w_idx >= ch * kh * kw) { return; }

    let kwi = w_idx % kw;
    let tmp = w_idx / kw;
    let khi = tmp % kh;
    let c = tmp / kh;

    let h = pw(2u);
    let w = pw(3u);
    let oh = pw(4u);
    let ow = pw(5u);
    let sh = pw(8u);
    let sw = pw(9u);
    let ph = i32(pw(10u));
    let padw = i32(pw(11u));
    let count = batch * oh * ow;

    var acc = 0.0;
    for (var pos = lid.x; pos < count; pos = pos + 256u) {
        let owi = pos % ow;
        let t0 = pos / ow;
        let ohi = t0 % oh;
        let n = t0 / oh;
        let ih = i32(ohi * sh + khi) - ph;
        let iw = i32(owi * sw + kwi) - padw;
        if (ih >= 0 && ih < i32(h) && iw >= 0 && iw < i32(w)) {
            let xv = x0[((n * ch + c) * h + u32(ih)) * w + u32(iw)];
            let dv = x1[((n * ch + c) * oh + ohi) * ow + owi];
            acc = acc + xv * dv;
        }
    }
    let sum = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        report(sum);
        y0[w_idx] = sum;
    }
}

// MaxPool2d forward: x0 [N, C, H, W] -> y0 [N, C, Oh, Ow].
// Words: 0 planes (N*C), 1 h, 2 w, 3 oh, 4 ow, 5 kh, 6 kw, 7 sh, 8 sw.
@compute @workgroup_size(256, 1, 1)
fn max_pool2d_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let planes = pw(0u);
    let h = pw(1u);
    let w = pw(2u);
    let oh = pw(3u);
    let ow = pw(4u);
    if (idx >= planes * oh * ow) { return; }

    let owi = idx % ow;
    let t0 = idx / ow;
    let ohi = t0 % oh;
    let plane = t0 / oh;

    let kh = pw(5u);
    let kw = pw(6u);
    let sh = pw(7u);
    let sw = pw(8u);
    let base = plane * h * w;
    let r0 = ohi * sh;
    let c0 = owi * sw;

    var best = x0[base + r0 * w + c0];
    report(best);
    for (var khi = 0u; khi < kh; khi = khi + 1u) {
        for (var kwi = 0u; kwi < kw; kwi = kwi + 1u) {
            let v = x0[base + (r0 + khi) * w + (c0 + kwi)];
            report(v);
            if (v > best) {
                best = v;
            }
        }
    }
    y0[idx] = best;
}

// MaxPool2d backward (gather-only, row-major tie-break):
// x0 = x [N, C, H, W], x1 = dy [N, C, Oh, Ow]. y0 = dx [N, C, H, W].
// Words: 0 planes (N*C), 1 h, 2 w, 3 oh, 4 ow, 5 kh, 6 kw, 7 sh, 8 sw.
@compute @workgroup_size(256, 1, 1)
fn max_pool2d_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let planes = pw(0u);
    let h = pw(1u);
    let w = pw(2u);
    if (idx >= planes * h * w) { return; }

    let iw = idx % w;
    let t0 = idx / w;
    let ih = t0 % h;
    let plane = t0 / h;

    let oh = pw(3u);
    let ow = pw(4u);
    let kh = pw(5u);
    let kw = pw(6u);
    let sh = pw(7u);
    let sw = pw(8u);

    let oh_lo = select(0u, (ih + 1u - kh + sh - 1u) / sh, ih + 1u > kh);
    let oh_hi = min(oh, ih / sh + 1u);
    let ow_lo = select(0u, (iw + 1u - kw + sw - 1u) / sw, iw + 1u > kw);
    let ow_hi = min(ow, iw / sw + 1u);

    let x_base = plane * h * w;
    let dy_base = plane * oh * ow;
    var acc = 0.0;
    for (var ohi = oh_lo; ohi < oh_hi; ohi = ohi + 1u) {
        let r0 = ohi * sh;
        for (var owi = ow_lo; owi < ow_hi; owi = owi + 1u) {
            let c0 = owi * sw;
            var best = x0[x_base + r0 * w + c0];
            var best_r = r0;
            var best_c = c0;
            for (var khi = 0u; khi < kh; khi = khi + 1u) {
                for (var kwi = 0u; kwi < kw; kwi = kwi + 1u) {
                    let r = r0 + khi;
                    let c = c0 + kwi;
                    let v = x0[x_base + r * w + c];
                    report(v);
                    if (v > best) {
                        best = v;
                        best_r = r;
                        best_c = c;
                    }
                }
            }
            if (best_r == ih && best_c == iw) {
                acc = acc + x1[dy_base + ohi * ow + owi];
            }
        }
    }
    report(acc);
    y0[idx] = acc;
}

// AvgPool2d forward: x0 [N, C, H, W] -> y0 [N, C, Oh, Ow].
// Words: 0 planes (N*C), 1 h, 2 w, 3 oh, 4 ow, 5 kh, 6 kw, 7 sh, 8 sw.
@compute @workgroup_size(256, 1, 1)
fn avg_pool2d_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let planes = pw(0u);
    let h = pw(1u);
    let w = pw(2u);
    let oh = pw(3u);
    let ow = pw(4u);
    if (idx >= planes * oh * ow) { return; }

    let owi = idx % ow;
    let t0 = idx / ow;
    let ohi = t0 % oh;
    let plane = t0 / oh;

    let kh = pw(5u);
    let kw = pw(6u);
    let sh = pw(7u);
    let sw = pw(8u);
    let base = plane * h * w;
    let r0 = ohi * sh;
    let c0 = owi * sw;

    var acc = 0.0;
    for (var khi = 0u; khi < kh; khi = khi + 1u) {
        for (var kwi = 0u; kwi < kw; kwi = kwi + 1u) {
            acc = acc + x0[base + (r0 + khi) * w + (c0 + kwi)];
        }
    }
    let v = acc / f32(kh * kw);
    report(v);
    y0[idx] = v;
}

// AvgPool2d backward (gather-only): x0 = dy [N, C, Oh, Ow] -> y0 = dx [N, C, H, W].
// Words: 0 planes (N*C), 1 h, 2 w, 3 oh, 4 ow, 5 kh, 6 kw, 7 sh, 8 sw.
@compute @workgroup_size(256, 1, 1)
fn avg_pool2d_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let planes = pw(0u);
    let h = pw(1u);
    let w = pw(2u);
    if (idx >= planes * h * w) { return; }

    let iw = idx % w;
    let t0 = idx / w;
    let ih = t0 % h;
    let plane = t0 / h;

    let oh = pw(3u);
    let ow = pw(4u);
    let kh = pw(5u);
    let kw = pw(6u);
    let sh = pw(7u);
    let sw = pw(8u);

    let oh_lo = select(0u, (ih + 1u - kh + sh - 1u) / sh, ih + 1u > kh);
    let oh_hi = min(oh, ih / sh + 1u);
    let ow_lo = select(0u, (iw + 1u - kw + sw - 1u) / sw, iw + 1u > kw);
    let ow_hi = min(ow, iw / sw + 1u);

    let dy_base = plane * oh * ow;
    var acc = 0.0;
    for (var ohi = oh_lo; ohi < oh_hi; ohi = ohi + 1u) {
        for (var owi = ow_lo; owi < ow_hi; owi = owi + 1u) {
            acc = acc + x0[dy_base + ohi * ow + owi];
        }
    }
    let v = acc / f32(kh * kw);
    report(v);
    y0[idx] = v;
}

// Bilinear interpolation forward: x0 [N, C, H, W] -> y0 [N, C, Oh, Ow].
// Words: 0 planes (N*C), 1 h, 2 w, 3 oh, 4 ow, 5 align_corners (0/1).
@compute @workgroup_size(256, 1, 1)
fn bilinear_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let planes = pw(0u);
    let h = pw(1u);
    let w = pw(2u);
    let oh = pw(3u);
    let ow = pw(4u);
    if (idx >= planes * oh * ow) { return; }

    let owi = idx % ow;
    let t0 = idx / ow;
    let ohi = t0 % oh;
    let plane = t0 / oh;
    let align = pw(5u) != 0u;

    var sy: f32;
    var sx: f32;
    if (align) {
        let scale_y = select(0.0, f32(h - 1u) / f32(oh - 1u), oh > 1u);
        let scale_x = select(0.0, f32(w - 1u) / f32(ow - 1u), ow > 1u);
        sy = scale_y * f32(ohi);
        sx = scale_x * f32(owi);
    } else {
        sy = max((f32(h) / f32(oh)) * (f32(ohi) + 0.5) - 0.5, 0.0);
        sx = max((f32(w) / f32(ow)) * (f32(owi) + 0.5) - 0.5, 0.0);
    }
    let y0i = min(u32(floor(sy)), h - 1u);
    let y1i = select(y0i, y0i + 1u, y0i + 1u < h);
    let ly = clamp(sy - f32(y0i), 0.0, 1.0);

    let x0i = min(u32(floor(sx)), w - 1u);
    let x1i = select(x0i, x0i + 1u, x0i + 1u < w);
    let lx = clamp(sx - f32(x0i), 0.0, 1.0);

    let base = plane * h * w;
    let w0 = 1.0 - lx;
    let top = w0 * x0[base + y0i * w + x0i] + lx * x0[base + y0i * w + x1i];
    let bot = w0 * x0[base + y1i * w + x0i] + lx * x0[base + y1i * w + x1i];
    let v = (1.0 - ly) * top + ly * bot;
    report(v);
    y0[idx] = v;
}

// Bilinear interpolation backward (gather-only over CSR AxisGather tables).
// x0 = dy [N, C, Oh, Ow], x1 = weights [ny + nx], u0 = [y_starts(H+1), y_idx(ny), x_starts(W+1), x_idx(nx)].
// y0 = dx [N, C, H, W].
// Words: 0 planes, 1 h, 2 w, 3 oh, 4 ow, 5 ny (y_idx len).
@compute @workgroup_size(256, 1, 1)
fn bilinear_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let planes = pw(0u);
    let h = pw(1u);
    let w = pw(2u);
    if (idx >= planes * h * w) { return; }

    let iw = idx % w;
    let t0 = idx / w;
    let ih = t0 % h;
    let plane = t0 / h;

    let oh = pw(3u);
    let ow = pw(4u);
    let ny = pw(5u);

    let y_idx_off = h + 1u;
    let x_starts_off = y_idx_off + ny;
    let x_idx_off = x_starts_off + w + 1u;

    let ys_lo = u0[ih];
    let ys_hi = u0[ih + 1u];
    let xs_lo = u0[x_starts_off + iw];
    let xs_hi = u0[x_starts_off + iw + 1u];

    let dy_base = plane * oh * ow;
    var acc = 0.0;
    for (var yi = ys_lo; yi < ys_hi; yi = yi + 1u) {
        let ohi = u0[y_idx_off + yi];
        let wy = x1[yi];
        let row_base = dy_base + ohi * ow;
        for (var xi = xs_lo; xi < xs_hi; xi = xi + 1u) {
            let owi = u0[x_idx_off + xi];
            let wx = x1[ny + xi];
            acc = acc + x0[row_base + owi] * (wy * wx);
        }
    }
    report(acc);
    y0[idx] = acc;
}

// Interleaved RoPE forward (sign = +1.0) and backward (sign = -1.0).
// x0 = x [B, T, H, D], x1 = cos [T, D/2], x2 = sin [T, D/2]. y0 = y [B, T, H, D].
// Words: 0 rows (B*T*H), 1 time (T), 2 heads (H), 3 half (D/2), 4 sign bits.
@compute @workgroup_size(256, 1, 1)
fn rope_interleaved(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = lane_index(wg, nwg, lid);
    let rows = pw(0u);
    let half = pw(3u);
    if (idx >= rows * half) { return; }

    let row = idx / half;
    let i = idx - row * half;
    let t = (row / pw(2u)) % pw(1u);

    let c = x1[t * half + i];
    let s = pf(4u) * x2[t * half + i];
    let base = row * (half * 2u) + 2u * i;
    let a = x0[base];
    let b = x0[base + 1u];
    let y_even = a * c - b * s;
    let y_odd = a * s + b * c;
    report(y_even);
    report(y_odd);
    y0[base] = y_even;
    y0[base + 1u] = y_odd;
}
