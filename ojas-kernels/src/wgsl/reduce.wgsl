// Two-stage deterministic sums. Stage one writes one partial per fixed chunk;
// stage two adds the partials in index order with one workgroup. The chunk
// size is a constant, so the association depends on the length, not the GPU.

@group(0) @binding(2) var<storage, read> x0: array<f32>;
@group(0) @binding(3) var<storage, read> x1: array<f32>;
@group(0) @binding(4) var<storage, read> x2: array<f32>;
@group(0) @binding(5) var<storage, read_write> y0: array<f32>;
@group(0) @binding(6) var<storage, read_write> yu: array<u32>;
@group(0) @binding(7) var<storage, read> u0: array<u32>;
@group(0) @binding(8) var<storage, read_write> y1: array<f32>;

const CHUNK: u32 = 4096u;

fn term(mode: u32, i: u32) -> f32 {
    if (mode == 1u) {
        // value residual: (value0 - value) * grad_output
        return (x1[i] - x0[i]) * x2[i];
    }
    return x0[i];
}

// Words: 0 n, 1 mode. y0[group] = sum of the group's chunk.
@compute @workgroup_size(256, 1, 1)
fn sum_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let group = flat_group(wg, nwg);
    let n = pw(0u);
    let mode = pw(1u);
    // Spare workgroups of a folded grid: `group` is uniform, so the barriers
    // in tree_sum stay in uniform control flow, and y0 is written only by
    // the real chunks.
    if (group >= chunks_of(n, CHUNK)) { return; }
    let start = group * CHUNK;
    var acc = 0.0;
    for (var j = 0u; j < CHUNK / 256u; j = j + 1u) {
        let i = start + j * 256u + lid.x;
        if (i < n) {
            acc = acc + term(mode, i);
        }
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        y0[group] = total;
    }
}

// Words: 0 partial count, 1 mode, 2 divisor bits.
// mode 0: y0[0] = total / divisor. mode 1: y0[0] = total * s * (1 - s) with
// s = sigmoid(x1[0]), the value-residual lambda gradient.
@compute @workgroup_size(256, 1, 1)
fn sum_finish(@builtin(local_invocation_id) lid: vec3<u32>) {
    let count = pw(0u);
    var acc = 0.0;
    for (var i = lid.x; i < count; i = i + 256u) {
        acc = acc + x0[i];
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        var out = total / pf(2u);
        if (pw(1u) == 1u) {
            let lam = x1[0];
            report(lam);
            let s = sigmoid(lam);
            out = total * s * (1.0 - s);
        }
        report(out);
        y0[0] = out;
    }
}

// Column sums of a [rows, cols] matrix, stage one. Folded grid over
// chunks * ceil(cols / 256) workgroups.
// Words: 0 rows, 1 cols, 2 rows per chunk, 3 mode.
// mode 0: x0[r, c]. mode 1: x0[r, c] * (x1[r, c] * x2[r]) (RMSNorm grad_weight).
@compute @workgroup_size(256, 1, 1)
fn col_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let group = flat_group(wg, nwg);
    let rows = pw(0u);
    let cols = pw(1u);
    let per = pw(2u);
    let col_groups = chunks_of(cols, 256u);
    let chunks = chunks_of(rows, per);
    let chunk = group / col_groups;
    let col_tile = group % col_groups;
    // Spare workgroups of a folded grid return before touching any buffer.
    if (chunk >= chunks) { return; }
    let c = col_tile * 256u + lid.x;
    if (c >= cols) { return; }
    let r0 = chunk * per;
    let r1 = min(rows, r0 + per);
    var acc = 0.0;
    for (var r = r0; r < r1; r = r + 1u) {
        let i = r * cols + c;
        if (pw(3u) == 1u) {
            acc = acc + x0[i] * (x1[i] * x2[r]);
        } else {
            acc = acc + x0[i];
        }
    }
    y0[chunk * cols + c] = acc;
}

// Stage two. Words: 0 chunks, 1 cols. One lane per column.
@compute @workgroup_size(256, 1, 1)
fn col_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = flat_group(wg, nwg) * 256u + lid.x;
    let chunks = pw(0u);
    let cols = pw(1u);
    if (c >= cols) { return; }
    var acc = 0.0;
    for (var ch = 0u; ch < chunks; ch = ch + 1u) {
        acc = acc + x0[ch * cols + c];
    }
    report(acc);
    y0[c] = acc;
}

// argmax_rows: one workgroup per row. Each lane keeps its best over a strided
// walk in rising column order (a strict > keeps the lowest tie), then a tree
// over the lanes keeps the larger value, or the lower column on a tie. A
// non-finite value raises the op's fault and takes no part.
var<workgroup> arg_v: array<f32, 256>;
var<workgroup> arg_i: array<u32, 256>;

const ARG_NONE: u32 = 0xffffffffu;

// Words: 0 rows, 1 cols. yu[row] = the column of the row's largest value.
@compute @workgroup_size(256, 1, 1)
fn argmax_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    let rows = pw(0u);
    let cols = pw(1u);
    // `row` is the same for every lane of the workgroup, so this return
    // leaves the barriers below in uniform control flow.
    if (row >= rows) {
        return;
    }
    var best = 0.0;
    var idx = ARG_NONE;
    var bad = false;
    for (var c = lid.x; c < cols; c = c + 256u) {
        let v = x0[row * cols + c];
        if (nonfinite(v)) {
            bad = true;
        } else if (idx == ARG_NONE || v > best) {
            best = v;
            idx = c;
        }
    }
    if (bad) {
        raise();
    }
    arg_v[lid.x] = best;
    arg_i[lid.x] = idx;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            let ov = arg_v[lid.x + s];
            let oi = arg_i[lid.x + s];
            let mi = arg_i[lid.x];
            if (oi != ARG_NONE && (mi == ARG_NONE || ov > arg_v[lid.x] || (ov == arg_v[lid.x] && oi < mi))) {
                arg_v[lid.x] = ov;
                arg_i[lid.x] = oi;
            }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        // A row with no finite value has raised already; 0 keeps the id a
        // valid column.
        var r = arg_i[0];
        if (r == ARG_NONE) {
            r = 0u;
        }
        yu[row] = r;
    }
}

// topk_rows: one workgroup per row and k rounds, ranked by
// `ojas_core::rank_logits`: value descending with +0.0 and -0.0 one value and
// -inf after every finite value, then column ascending. Round j takes, over the columns ranked
// strictly after round j - 1's pick (a smaller key, or the same key at a
// higher column), the largest key, then the lowest column: a strided walk per
// lane (rising columns, so a strict > keeps the lowest column of equal keys),
// then a tree over the lanes. The first round's walk raises the op's fault for
// a NaN or +inf; -inf is a value. Distinct (key, column) pairs leave cols - j
// candidates in round j, so every round picks.
var<workgroup> top_k: array<u32, 256>;
var<workgroup> top_i: array<u32, 256>;

// An f32's rank key: unsigned order of keys is `f32::total_cmp` order with
// -0.0 read as +0.0, so the two tie (the lower column wins) and -inf ranks
// below every finite value.
fn rank_key(v: f32) -> u32 {
    var b = bitcast<u32>(v);
    if (b == 0x80000000u) {
        b = 0u;
    }
    return b ^ select(0x80000000u, 0xffffffffu, (b >> 31u) != 0u);
}

// Words: 0 rows, 1 cols, 2 k. y0[row * k + j] and yu[row * k + j] are the
// row's j-th leader's value and column.
@compute @workgroup_size(256, 1, 1)
fn topk_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = flat_group(wg, nwg);
    let rows = pw(0u);
    let cols = pw(1u);
    let k = pw(2u);
    // `row` and `k` are the same for every lane of the workgroup, so this
    // return and the round loop leave the barriers in uniform control flow.
    if (row >= rows) {
        return;
    }
    let base = row * cols;
    var pk = 0u;
    var pi = ARG_NONE;
    for (var j = 0u; j < k; j = j + 1u) {
        var best_k = 0u;
        var best_i = ARG_NONE;
        var bad = false;
        for (var c = lid.x; c < cols; c = c + 256u) {
            let v = x0[base + c];
            let key = rank_key(v);
            if (j == 0u && nonfinite(v) && bitcast<u32>(v) != 0xff800000u) {
                bad = true;
            }
            let after = j == 0u || key < pk || (key == pk && c > pi);
            if (after && (best_i == ARG_NONE || key > best_k)) {
                best_k = key;
                best_i = c;
            }
        }
        if (bad) {
            raise();
        }
        top_k[lid.x] = best_k;
        top_i[lid.x] = best_i;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (lid.x < s) {
                let ck = top_k[lid.x + s];
                let oi = top_i[lid.x + s];
                let mi = top_i[lid.x];
                if (oi != ARG_NONE && (mi == ARG_NONE || ck > top_k[lid.x] || (ck == top_k[lid.x] && oi < mi))) {
                    top_k[lid.x] = ck;
                    top_i[lid.x] = oi;
                }
            }
            workgroupBarrier();
        }
        pk = top_k[0];
        pi = top_i[0];
        if (lid.x == 0u) {
            // Unreachable for 1 <= k <= cols; 0 keeps the id a valid column.
            var col = pi;
            if (col == ARG_NONE) {
                col = 0u;
            }
            y0[row * k + j] = x0[base + col];
            yu[row * k + j] = col;
        }
        // Every lane has read the pick before the next round overwrites it.
        workgroupBarrier();
    }
}

// ---- Axis reduction, broadcast backward reduction, seq_mean, and LN col sums ----

// Two-stage deterministic reduction over axis_len of [outer, axis_len, inner].
// One workgroup of 256 lanes per (output_idx, chunk).
// Words: 0 outputs (outer * inner), 1 axis_len, 2 inner, 3 chunks, 4 divisor_bits (0.0 => don't divide, i.e. partial or sum).
@compute @workgroup_size(256, 1, 1)
fn reduce_axis_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let g = flat_group(wg, nwg);
    let outputs = pw(0u);
    let axis_len = pw(1u);
    let inner = pw(2u);
    let chunks = pw(3u);
    if (g >= outputs * chunks) { return; }
    let out_idx = g / chunks;
    let ch = g % chunks;
    let o = out_idx / inner;
    let inn = out_idx % inner;
    let base = o * axis_len * inner + inn;
    let start = ch * CHUNK;
    var acc = 0.0;
    for (var j = 0u; j < CHUNK / 256u; j = j + 1u) {
        let a = start + j * 256u + lid.x;
        if (a < axis_len) {
            let v = x0[base + a * inner];
            report(v);
            acc = acc + v;
        }
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        if (chunks == 1u) {
            var out = total;
            if (pw(4u) != 0u) { out = total / pf(4u); }
            report(out);
            y0[out_idx] = out;
        } else {
            y0[g] = total;
        }
    }
}

// Stage two of reduce_axis: one workgroup per output_idx sums `chunks` partials.
// Words: 0 outputs, 1 chunks, 2 divisor_bits (0u => sum, else mean divisor).
@compute @workgroup_size(256, 1, 1)
fn reduce_axis_finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let out_idx = flat_group(wg, nwg);
    let outputs = pw(0u);
    let chunks = pw(1u);
    if (out_idx >= outputs) { return; }
    let base = out_idx * chunks;
    var acc = 0.0;
    for (var ch = lid.x; ch < chunks; ch = ch + 256u) {
        acc = acc + x0[base + ch];
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        var out = total;
        if (pw(2u) != 0u) { out = total / pf(2u); }
        report(out);
        y0[out_idx] = out;
    }
}

// Backward of reduce_sum / reduce_mean: gather [outer, axis_len, inner] from [outer, inner].
// Words: 0 elems, 1 axis_len, 2 inner, 3 divisor_bits (0u => sum, else mean divisor).
@compute @workgroup_size(256, 1, 1)
fn reduce_axis_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let axis_len = pw(1u);
    let inner = pw(2u);
    let o = i / (axis_len * inner);
    let inn = i % inner;
    let v = x0[o * inner + inn];
    report(v);
    var out = v;
    if (pw(3u) != 0u) { out = v / pf(3u); }
    report(out);
    y0[i] = out;
}

// Broadcast backward reduction over reduced axes.
// Words: 0 out_elems, 1 red_elems, 2 chunks, 3 kept_rank, 4 red_rank, 5 is_mul (0=add, 1=mul).
// u0 layout:
//   [0..kept_rank]: kept extents
//   [kept_rank..2*kept_rank]: kept strides in grad_out (x0)
//   [2*kept_rank..3*kept_rank]: kept strides in other (x1)
//   [base_r..base_r+red_rank]: red extents
//   [base_r+red_rank..base_r+2*red_rank]: red strides in grad_out (x0)
//   [base_r+2*red_rank..base_r+3*red_rank]: red strides in other (x1)
@compute @workgroup_size(256, 1, 1)
fn bcast_reduce_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let g = flat_group(wg, nwg);
    let out_elems = pw(0u);
    let red_elems = pw(1u);
    let chunks = pw(2u);
    if (g >= out_elems * chunks) { return; }
    let out_idx = g / chunks;
    let ch = g % chunks;
    let kr = pw(3u);
    let rr = pw(4u);
    let is_mul = pw(5u);

    var rem_k = out_idx;
    var base_o = 0u;
    var base_other = 0u;
    for (var a = kr; a > 0u; a = a - 1u) {
        let ax = a - 1u;
        let ext = u0[ax];
        let coord = rem_k % ext;
        rem_k = rem_k / ext;
        base_o = base_o + coord * u0[kr + ax];
        base_other = base_other + coord * u0[2u * kr + ax];
    }

    let br = 3u * kr;
    let start = ch * CHUNK;
    var acc = 0.0;
    for (var j = 0u; j < CHUNK / 256u; j = j + 1u) {
        let r = start + j * 256u + lid.x;
        if (r < red_elems) {
            var rem_r = r;
            var oi = base_o;
            var oti = base_other;
            for (var a = rr; a > 0u; a = a - 1u) {
                let ax = a - 1u;
                let ext = u0[br + ax];
                let coord = rem_r % ext;
                rem_r = rem_r / ext;
                oi = oi + coord * u0[br + rr + ax];
                oti = oti + coord * u0[br + 2u * rr + ax];
            }
            let gv = x0[oi];
            report(gv);
            if (is_mul != 0u) {
                let ov = x1[oti];
                report(ov);
                acc = acc + gv * ov;
            } else {
                acc = acc + gv;
            }
        }
    }
    let total = tree_sum(lid.x, acc);
    if (lid.x == 0u) {
        if (chunks == 1u) {
            report(total);
            y0[out_idx] = total;
        } else {
            y0[g] = total;
        }
    }
}

// seq_mean_fwd: x0 [B, T, D], u0 = key_lens [B], y0 = [B, D].
// Words: 0 batch*dim, 1 seq, 2 dim.
@compute @workgroup_size(256, 1, 1)
fn seq_mean_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let seq = pw(1u);
    let dim = pw(2u);
    let b = i / dim;
    let d = i % dim;
    let count = min(u0[b], seq);
    if (count == 0u) {
        y0[i] = 0.0;
        return;
    }
    var acc = 0.0;
    let base = b * seq * dim + d;
    for (var t = 0u; t < count; t = t + 1u) {
        acc = acc + x0[base + t * dim];
    }
    let out = acc / f32(count);
    report(out);
    y0[i] = out;
}

// seq_mean_bwd: x0 = grad [B, D], u0 = key_lens [B], y0 = dx [B, T, D].
// Words: 0 batch*seq*dim, 1 seq, 2 dim.
@compute @workgroup_size(256, 1, 1)
fn seq_mean_bwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = flat_group(wg, nwg) * 256u + lid.x;
    if (i >= pw(0u)) { return; }
    let seq = pw(1u);
    let dim = pw(2u);
    let d = i % dim;
    let bt = i / dim;
    let b = bt / seq;
    let t = bt % seq;
    let count = min(u0[b], seq);
    let g = x0[b * dim + d];
    report(g);
    if (t < count) {
        let out = g / f32(count);
        report(out);
        y0[i] = out;
    } else {
        y0[i] = 0.0;
    }
}

// LayerNorm dw and db column partial sums. Grid (cols / 256, chunks).
// x0 = grad_output [rows, cols], x1 = x [rows, cols], x2 = stats [rows * 2] (mean, rstd interleaved).
// y0 = dw_partial [chunks, cols], y1 = db_partial [chunks, cols].
// Words: 0 rows, 1 cols, 2 rows per chunk.
@compute @workgroup_size(256, 1, 1)
fn ln_col_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let rows = pw(0u);
    let cols = pw(1u);
    let per = pw(2u);
    let c = wg.x * 256u + lid.x;
    if (c >= cols) { return; }
    let r0 = wg.y * per;
    let r1 = min(rows, r0 + per);
    var acc_w = 0.0;
    var acc_b = 0.0;
    for (var r = r0; r < r1; r = r + 1u) {
        let idx = r * cols + c;
        let gy = x0[idx];
        let xhat = (x1[idx] - x2[r * 2u]) * x2[r * 2u + 1u];
        acc_w = acc_w + gy * xhat;
        acc_b = acc_b + gy;
    }
    y0[wg.y * cols + c] = acc_w;
    y1[wg.y * cols + c] = acc_b;
}
