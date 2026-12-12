// Cooperative-matrix f32 GEMM: C[M, N] = A[M, K] @ B[K, N] with element
// strides, matching `gemm.wgsl`'s parameter word layout and deferred
// non-finite fault contract.
//
// `enable wgpu_cooperative_matrix;` is prepended before `common.wgsl` by
// `wgsl_module(WgslModule::GemmCoop)`.
//
// A 128-lane workgroup (4 subgroups of 32) owns a 64x64 tile of C; each
// subgroup owns a 32x32 sub-tile in sixteen 8x8 cooperative-matrix
// accumulators (`coop_mat8x8<f32, C>`). K advances 16 at a time through a
// single 16 KiB workgroup staging buffer (`smem`), padded along the inner
// strides (SA = 20, SB = 68) to avoid shared-memory bank conflicts. When
// `pw(10u) == 1u`, C is loaded through `smem` into the accumulators before the
// K loop so accumulation starts from C. After the K loop, each subgroup stores
// its 8x8 tiles into `smem`, and all 128 lanes cooperatively check `report(v)`
// and write in-bounds elements to `gc`.

@group(0) @binding(2) var<storage, read> ga: array<f32>;
@group(0) @binding(3) var<storage, read> gb: array<f32>;
@group(0) @binding(4) var<storage, read_write> gc: array<f32>;

const COOP_SA: u32 = 20u;
const COOP_SB: u32 = 68u;
const COOP_B_OFF: u32 = 1280u;

var<workgroup> smem: array<f32, 4096>;

fn gemm_coop_tile(a_k_fast: bool, b_k_fast: bool, wg: vec3<u32>, lid: vec3<u32>) {
    let m_len = pw(0u);
    let n_len = pw(1u);
    let k_len = pw(2u);
    let a_rs = pw(3u);
    let a_cs = pw(4u);
    let b_rs = pw(5u);
    let b_cs = pw(6u);
    let a_off = pw(7u);
    let b_off = pw(8u);
    let c_off = pw(9u);
    let row0 = wg.y * 64u;
    let col0 = wg.x * 64u;
    let lane = lid.x;
    let sg = lane >> 5u;
    let sg_m = (sg >> 1u) * 32u;
    let sg_n = (sg & 1u) * 32u;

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

    if (P.w[2u][2u] == 1u) {
        for (var i = 0u; i < 32u; i = i + 1u) {
            let idx = lane + i * 128u;
            let r_loc = idx >> 6u;
            let c_loc = idx & 63u;
            let row = row0 + r_loc;
            let col = col0 + c_loc;
            var v = 0.0;
            if (row < m_len && col < n_len) {
                v = gc[c_off + row * n_len + col];
            }
            smem[idx] = v;
        }
        workgroupBarrier();
        let r0 = sg_m * 64u + sg_n;
        let r1 = (sg_m + 8u) * 64u + sg_n;
        let r2 = (sg_m + 16u) * 64u + sg_n;
        let r3 = (sg_m + 24u) * 64u + sg_n;
        c00 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r0], 64u);
        c01 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r0 + 8u], 64u);
        c02 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r0 + 16u], 64u);
        c03 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r0 + 24u], 64u);
        c10 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r1], 64u);
        c11 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r1 + 8u], 64u);
        c12 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r1 + 16u], 64u);
        c13 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r1 + 24u], 64u);
        c20 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r2], 64u);
        c21 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r2 + 8u], 64u);
        c22 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r2 + 16u], 64u);
        c23 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r2 + 24u], 64u);
        c30 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r3], 64u);
        c31 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r3 + 8u], 64u);
        c32 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r3 + 16u], 64u);
        c33 = coopLoadT<coop_mat8x8<f32, C>>(&smem[r3 + 24u], 64u);
        workgroupBarrier();
    }

    for (var k0 = 0u; k0 < k_len; k0 = k0 + 16u) {
        if (a_k_fast) {
            let ak = lane & 15u;
            let am0 = lane >> 4u;
            let gk = k0 + ak;
            for (var i = 0u; i < 8u; i = i + 1u) {
                let m_loc = am0 + i * 8u;
                let gr = row0 + m_loc;
                var v = 0.0;
                if (gr < m_len && gk < k_len) {
                    v = ga[a_off + gr * a_rs + gk * a_cs];
                }
                smem[m_loc * COOP_SA + ak] = v;
            }
        } else {
            let am = lane & 63u;
            let ak0 = lane >> 6u;
            let gr = row0 + am;
            for (var i = 0u; i < 8u; i = i + 1u) {
                let k_loc = ak0 + i * 2u;
                let gk = k0 + k_loc;
                var v = 0.0;
                if (gr < m_len && gk < k_len) {
                    v = ga[a_off + gr * a_rs + gk * a_cs];
                }
                smem[am * COOP_SA + k_loc] = v;
            }
        }

        if (b_k_fast) {
            let bk = lane & 15u;
            let bn0 = lane >> 4u;
            let gk = k0 + bk;
            for (var i = 0u; i < 8u; i = i + 1u) {
                let n_loc = bn0 + i * 8u;
                let gcol = col0 + n_loc;
                var v = 0.0;
                if (gk < k_len && gcol < n_len) {
                    v = gb[b_off + gk * b_rs + gcol * b_cs];
                }
                smem[COOP_B_OFF + bk * COOP_SB + n_loc] = v;
            }
        } else {
            let bn = lane & 63u;
            let bk0 = lane >> 6u;
            let gcol = col0 + bn;
            for (var i = 0u; i < 8u; i = i + 1u) {
                let k_loc = bk0 + i * 2u;
                let gk = k0 + k_loc;
                var v = 0.0;
                if (gk < k_len && gcol < n_len) {
                    v = gb[b_off + gk * b_rs + gcol * b_cs];
                }
                smem[COOP_B_OFF + k_loc * COOP_SB + bn] = v;
            }
        }

        workgroupBarrier();

        for (var kk = 0u; kk < 16u; kk = kk + 8u) {
            let a0 = coopLoadT<coop_mat8x8<f32, A>>(&smem[sg_m * COOP_SA + kk], COOP_SA);
            let a1 = coopLoadT<coop_mat8x8<f32, A>>(&smem[(sg_m + 8u) * COOP_SA + kk], COOP_SA);
            let a2 = coopLoadT<coop_mat8x8<f32, A>>(&smem[(sg_m + 16u) * COOP_SA + kk], COOP_SA);
            let a3 = coopLoadT<coop_mat8x8<f32, A>>(&smem[(sg_m + 24u) * COOP_SA + kk], COOP_SA);

            let b_base = COOP_B_OFF + kk * COOP_SB + sg_n;
            let b0 = coopLoadT<coop_mat8x8<f32, B>>(&smem[b_base], COOP_SB);
            let b1 = coopLoadT<coop_mat8x8<f32, B>>(&smem[b_base + 8u], COOP_SB);
            let b2 = coopLoadT<coop_mat8x8<f32, B>>(&smem[b_base + 16u], COOP_SB);
            let b3 = coopLoadT<coop_mat8x8<f32, B>>(&smem[b_base + 24u], COOP_SB);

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

    let r0 = sg_m * 64u + sg_n;
    let r1 = (sg_m + 8u) * 64u + sg_n;
    let r2 = (sg_m + 16u) * 64u + sg_n;
    let r3 = (sg_m + 24u) * 64u + sg_n;
    coopStoreT(c00, &smem[r0], 64u);
    coopStoreT(c01, &smem[r0 + 8u], 64u);
    coopStoreT(c02, &smem[r0 + 16u], 64u);
    coopStoreT(c03, &smem[r0 + 24u], 64u);
    coopStoreT(c10, &smem[r1], 64u);
    coopStoreT(c11, &smem[r1 + 8u], 64u);
    coopStoreT(c12, &smem[r1 + 16u], 64u);
    coopStoreT(c13, &smem[r1 + 24u], 64u);
    coopStoreT(c20, &smem[r2], 64u);
    coopStoreT(c21, &smem[r2 + 8u], 64u);
    coopStoreT(c22, &smem[r2 + 16u], 64u);
    coopStoreT(c23, &smem[r2 + 24u], 64u);
    coopStoreT(c30, &smem[r3], 64u);
    coopStoreT(c31, &smem[r3 + 8u], 64u);
    coopStoreT(c32, &smem[r3 + 16u], 64u);
    coopStoreT(c33, &smem[r3 + 24u], 64u);
    workgroupBarrier();

    for (var i = 0u; i < 32u; i = i + 1u) {
        let idx = lane + i * 128u;
        let r_loc = idx >> 6u;
        let c_loc = idx & 63u;
        let row = row0 + r_loc;
        let col = col0 + c_loc;
        if (row < m_len && col < n_len) {
            let v = smem[idx];
            report(v);
            gc[c_off + row * n_len + col] = v;
        }
    }
}

// x @ W^T: A is k-contiguous, B(k, n) = W[n, k] is k-contiguous.
@compute @workgroup_size(128, 1, 1)
fn gemm_nt_coop(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    gemm_coop_tile(true, true, wg, lid);
}

// gy @ W: A is k-contiguous, B is n-contiguous.
@compute @workgroup_size(128, 1, 1)
fn gemm_nn_coop(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    gemm_coop_tile(true, false, wg, lid);
}

// gy^T @ x: A(m, k) = gy[k, m] is m-contiguous, B is n-contiguous.
@compute @workgroup_size(128, 1, 1)
fn gemm_tn_coop(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    gemm_coop_tile(false, false, wg, lid);
}
