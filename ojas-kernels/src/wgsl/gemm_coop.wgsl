// Cooperative-matrix GEMM: C[M, N] = A[M, K] @ B[K, N] with element strides,
// element offsets, accumulate mode, and inline BF16 unpacking.
//
// Words: 0 M, 1 N, 2 K, 3 a_rs, 4 a_cs, 5 b_rs, 6 b_cs, 7 a_off, 8 b_off,
// 9 c_off, 10 accumulate (1 = add to C), 11 bf16_flags (bit 0 = A is bf16,
// bit 1 = B is bf16), 12 a_bf16_first (0 or 1), 13 b_bf16_first (0 or 1).
//
// Workgroup: 128 threads = 4 simdgroups (2x2), owning a 64x64 tile of C.
// Each simdgroup owns a 32x32 sub-tile in 4x4 coop_mat8x8<f32, C> accumulators.
// K advances 32 at a time through padded f32 workgroup tiles (17,920 bytes).

@group(0) @binding(2) var<storage, read> ga: array<u32>;
@group(0) @binding(3) var<storage, read> gb: array<u32>;
@group(0) @binding(4) var<storage, read_write> gc: array<f32>;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 32u;
const SA: u32 = 36u;
const SB: u32 = 68u;

var<workgroup> tile_a: array<f32, 2304>; // 64 * 36
var<workgroup> tile_b: array<f32, 2176>; // 32 * 68

fn load_a_val(idx: u32, is_bf16: bool, first: u32) -> f32 {
    if (!is_bf16) {
        return bitcast<f32>(ga[idx]);
    }
    let h = first + idx;
    let w = ga[h >> 1u];
    let bits = select(w & 0xffffu, w >> 16u, (h & 1u) != 0u);
    let v = bitcast<f32>(bits << 16u);
    report(v);
    return v;
}

fn load_b_val(idx: u32, is_bf16: bool, first: u32) -> f32 {
    if (!is_bf16) {
        return bitcast<f32>(gb[idx]);
    }
    let h = first + idx;
    let w = gb[h >> 1u];
    let bits = select(w & 0xffffu, w >> 16u, (h & 1u) != 0u);
    let v = bitcast<f32>(bits << 16u);
    report(v);
    return v;
}

fn load_c_strip(
    base_sh: u32,
    sg_lane: u32,
    row0: u32,
    col0: u32,
    m_len: u32,
    n_len: u32,
    c_off: u32,
) {
    // 32 threads load 8x32 = 256 elements (8 elements per thread).
    for (var i = 0u; i < 8u; i = i + 1u) {
        let e = i * 32u + sg_lane;
        let r = e >> 5u;
        let c = e & 31u;
        let gr = row0 + r;
        let gcol = col0 + c;
        var v = 0.0;
        if (gr < m_len && gcol < n_len) {
            v = gc[c_off + gr * n_len + gcol];
        }
        tile_a[base_sh + e] = v;
    }
}

fn store_c_strip(
    base_sh: u32,
    sg_lane: u32,
    row0: u32,
    col0: u32,
    m_len: u32,
    n_len: u32,
    c_off: u32,
) {
    for (var i = 0u; i < 8u; i = i + 1u) {
        let e = i * 32u + sg_lane;
        let r = e >> 5u;
        let c = e & 31u;
        let gr = row0 + r;
        let gcol = col0 + c;
        if (gr < m_len && gcol < n_len) {
            let v = tile_a[base_sh + e];
            report(v);
            gc[c_off + gr * n_len + gcol] = v;
        }
    }
}

fn gemm_coop_tile(a_k_fast: bool, b_k_fast: bool, wg: vec3<u32>, lid: vec3<u32>) {
    let m_len = P.w[0u][0u];
    let n_len = P.w[0u][1u];
    let k_len = P.w[0u][2u];
    let a_rs = P.w[0u][3u];
    let a_cs = P.w[1u][0u];
    let b_rs = P.w[1u][1u];
    let b_cs = P.w[1u][2u];
    let a_off = P.w[1u][3u];
    let b_off = P.w[2u][0u];
    let c_off = P.w[2u][1u];
    let accum = P.w[2u][2u] == 1u;
    let flags = P.w[2u][3u];
    let a_bf16 = (flags & 1u) != 0u;
    let b_bf16 = (flags & 2u) != 0u;
    let a_first = P.w[3u][0u];
    let b_first = P.w[3u][1u];

    let lane = lid.x;
    let sg = lane >> 5u;
    let sg_lane = lane & 31u;
    let sg_r = (sg >> 1u) * 32u;
    let sg_c = (sg & 1u) * 32u;
    let base_sh = sg * 256u;

    let row0 = wg.y * BM;
    let col0 = wg.x * BN;

    var c00 = coop_mat8x8<f32, C>();
    var c01 = coop_mat8x8<f32, C>();
    var c02 = coop_mat8x8<f32, C>();
    var c03 = coop_mat8x8<f32, C>();
    var c10 = coop_mat8x8<f32, C>();
    var c11 = coop_mat8x8<f32, C>();
    var c12 = coop_mat8x8<f32, C>();
    var c13 = coop_mat8x8<f32, C>();
    var c20 = coop_mat8x8<f32, C>();
    var c21 = coop_mat8x8<f32, C>();
    var c22 = coop_mat8x8<f32, C>();
    var c23 = coop_mat8x8<f32, C>();
    var c30 = coop_mat8x8<f32, C>();
    var c31 = coop_mat8x8<f32, C>();
    var c32 = coop_mat8x8<f32, C>();
    var c33 = coop_mat8x8<f32, C>();

    if (accum) {
        load_c_strip(base_sh, sg_lane, row0 + sg_r, col0 + sg_c, m_len, n_len, c_off);
        workgroupBarrier();
        c00 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh], 32u);
        c01 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 8u], 32u);
        c02 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 16u], 32u);
        c03 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 24u], 32u);
        workgroupBarrier();

        load_c_strip(base_sh, sg_lane, row0 + sg_r + 8u, col0 + sg_c, m_len, n_len, c_off);
        workgroupBarrier();
        c10 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh], 32u);
        c11 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 8u], 32u);
        c12 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 16u], 32u);
        c13 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 24u], 32u);
        workgroupBarrier();

        load_c_strip(base_sh, sg_lane, row0 + sg_r + 16u, col0 + sg_c, m_len, n_len, c_off);
        workgroupBarrier();
        c20 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh], 32u);
        c21 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 8u], 32u);
        c22 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 16u], 32u);
        c23 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 24u], 32u);
        workgroupBarrier();

        load_c_strip(base_sh, sg_lane, row0 + sg_r + 24u, col0 + sg_c, m_len, n_len, c_off);
        workgroupBarrier();
        c30 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh], 32u);
        c31 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 8u], 32u);
        c32 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 16u], 32u);
        c33 = coopLoadT<coop_mat8x8<f32, C>>(&tile_a[base_sh + 24u], 32u);
        workgroupBarrier();
    }

    for (var k0 = 0u; k0 < k_len; k0 = k0 + BK) {
        // Load A[row0..row0+64, k0..k0+32] -> tile_a[64, 36]
        for (var i = 0u; i < 16u; i = i + 1u) {
            let e = i * 128u + lane;
            var r = e >> 5u;
            var k = e & 31u;
            if (!a_k_fast) {
                k = e >> 6u;
                r = e & 63u;
            }
            let gr = row0 + r;
            let gk = k0 + k;
            var v = 0.0;
            if (gr < m_len && gk < k_len) {
                v = load_a_val(a_off + gr * a_rs + gk * a_cs, a_bf16, a_first);
            }
            tile_a[r * SA + k] = v;
        }
        // Load B[k0..k0+32, col0..col0+64] -> tile_b[32, 68]
        for (var i = 0u; i < 16u; i = i + 1u) {
            let e = i * 128u + lane;
            var k = e >> 6u;
            var c = e & 63u;
            if (b_k_fast) {
                c = e >> 5u;
                k = e & 31u;
            }
            let gk = k0 + k;
            let gcol = col0 + c;
            var v = 0.0;
            if (gk < k_len && gcol < n_len) {
                v = load_b_val(b_off + gk * b_rs + gcol * b_cs, b_bf16, b_first);
            }
            tile_b[k * SB + c] = v;
        }
        workgroupBarrier();

        for (var kk = 0u; kk < BK; kk = kk + 8u) {
            let a0 = coopLoadT<coop_mat8x8<f32, A>>(&tile_a[(sg_r + 0u) * SA + kk], SA);
            let a1 = coopLoadT<coop_mat8x8<f32, A>>(&tile_a[(sg_r + 8u) * SA + kk], SA);
            let a2 = coopLoadT<coop_mat8x8<f32, A>>(&tile_a[(sg_r + 16u) * SA + kk], SA);
            let a3 = coopLoadT<coop_mat8x8<f32, A>>(&tile_a[(sg_r + 24u) * SA + kk], SA);

            let b0 = coopLoadT<coop_mat8x8<f32, B>>(&tile_b[kk * SB + sg_c + 0u], SB);
            let b1 = coopLoadT<coop_mat8x8<f32, B>>(&tile_b[kk * SB + sg_c + 8u], SB);
            let b2 = coopLoadT<coop_mat8x8<f32, B>>(&tile_b[kk * SB + sg_c + 16u], SB);
            let b3 = coopLoadT<coop_mat8x8<f32, B>>(&tile_b[kk * SB + sg_c + 24u], SB);

            c00 = coopMultiplyAdd(a0, b0, c00);
            c01 = coopMultiplyAdd(a0, b1, c01);
            c02 = coopMultiplyAdd(a0, b2, c02);
            c03 = coopMultiplyAdd(a0, b3, c03);

            c10 = coopMultiplyAdd(a1, b0, c10);
            c11 = coopMultiplyAdd(a1, b1, c11);
            c12 = coopMultiplyAdd(a1, b2, c12);
            c13 = coopMultiplyAdd(a1, b3, c13);

            c20 = coopMultiplyAdd(a2, b0, c20);
            c21 = coopMultiplyAdd(a2, b1, c21);
            c22 = coopMultiplyAdd(a2, b2, c22);
            c23 = coopMultiplyAdd(a2, b3, c23);

            c30 = coopMultiplyAdd(a3, b0, c30);
            c31 = coopMultiplyAdd(a3, b1, c31);
            c32 = coopMultiplyAdd(a3, b2, c32);
            c33 = coopMultiplyAdd(a3, b3, c33);
        }
        workgroupBarrier();
    }

    // Store C through tile_a staging (4 simdgroups x 8x32 = 1024 floats).
    coopStoreT(c00, &tile_a[base_sh], 32u);
    coopStoreT(c01, &tile_a[base_sh + 8u], 32u);
    coopStoreT(c02, &tile_a[base_sh + 16u], 32u);
    coopStoreT(c03, &tile_a[base_sh + 24u], 32u);
    workgroupBarrier();
    store_c_strip(base_sh, sg_lane, row0 + sg_r, col0 + sg_c, m_len, n_len, c_off);
    workgroupBarrier();

    coopStoreT(c10, &tile_a[base_sh], 32u);
    coopStoreT(c11, &tile_a[base_sh + 8u], 32u);
    coopStoreT(c12, &tile_a[base_sh + 16u], 32u);
    coopStoreT(c13, &tile_a[base_sh + 24u], 32u);
    workgroupBarrier();
    store_c_strip(base_sh, sg_lane, row0 + sg_r + 8u, col0 + sg_c, m_len, n_len, c_off);
    workgroupBarrier();

    coopStoreT(c20, &tile_a[base_sh], 32u);
    coopStoreT(c21, &tile_a[base_sh + 8u], 32u);
    coopStoreT(c22, &tile_a[base_sh + 16u], 32u);
    coopStoreT(c23, &tile_a[base_sh + 24u], 32u);
    workgroupBarrier();
    store_c_strip(base_sh, sg_lane, row0 + sg_r + 16u, col0 + sg_c, m_len, n_len, c_off);
    workgroupBarrier();

    coopStoreT(c30, &tile_a[base_sh], 32u);
    coopStoreT(c31, &tile_a[base_sh + 8u], 32u);
    coopStoreT(c32, &tile_a[base_sh + 16u], 32u);
    coopStoreT(c33, &tile_a[base_sh + 24u], 32u);
    workgroupBarrier();
    store_c_strip(base_sh, sg_lane, row0 + sg_r + 24u, col0 + sg_c, m_len, n_len, c_off);
}

@compute @workgroup_size(128, 1, 1)
fn gemm_coop_nt(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    gemm_coop_tile(true, true, wg, lid);
}

@compute @workgroup_size(128, 1, 1)
fn gemm_coop_nn(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    gemm_coop_tile(true, false, wg, lid);
}

@compute @workgroup_size(128, 1, 1)
fn gemm_coop_tn(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    gemm_coop_tile(false, false, wg, lid);
}
