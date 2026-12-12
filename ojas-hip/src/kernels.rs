//! Native AMD HIP C++ kernel sources compiled via HIPRTC (`libhiprtc.so`)
//! for the nanolab GPT op set, `BackendInt` reductions, and finiteness checks.
//!
//! GEMM operations (`linear_forward`, `linear_backward`, `linear_accumulate`,
//! and `muon_ns5_step` matrix multiplies) dispatch to rocBLAS (`rocblas_sgemm`).

/// Complete HIPRTC C++ kernel source covering every non-GEMM op in
/// [`crate::HIP_SUPPORTED_OPS`].
#[cfg_attr(not(feature = "hip"), allow(dead_code))]
pub const HIP_KERNELS_SOURCE: &str = r#"
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" {

__device__ __forceinline__ unsigned int float_to_bf16_bits(float x) {
    unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (bits >> 16) | 0x0040u;
    }
    unsigned int rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return (bits + rounding) >> 16;
}

__device__ __forceinline__ float bf16_bits_to_float(unsigned int bits) {
    return __uint_as_float(bits << 16);
}

__device__ __forceinline__ void record_fault(unsigned int* fault, float v) {
    if (!isfinite(v)) {
        atomicOr(fault, 1u);
    }
}

__global__ void ojas_finite_check_f32(const float* x, unsigned int n, unsigned int* fault) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(x[i])) {
        atomicOr(fault, 1u);
    }
}

__global__ void ojas_cast_bf16_f32(const float* x, float* out, unsigned int n, unsigned int* fault) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        record_fault(fault, v);
        out[i] = bf16_bits_to_float(float_to_bf16_bits(v));
    }
}

__global__ void ojas_to_bf16(const float* x, uint16_t* out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = static_cast<uint16_t>(float_to_bf16_bits(x[i]));
    }
}

__global__ void ojas_to_f32(const uint16_t* x, float* out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = bf16_bits_to_float(static_cast<unsigned int>(x[i]));
    }
}

__global__ void ojas_silu_fwd(const float* x, float* out, unsigned int n, unsigned int* fault) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        record_fault(fault, v);
        float sig = 1.0f / (1.0f + expf(-v));
        float y = v * sig;
        record_fault(fault, y);
        out[i] = y;
    }
}

__global__ void ojas_silu_bwd(
    const float* x,
    const float* dy,
    float* dx,
    unsigned int n,
    unsigned int* fault
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float g = dy[i];
        record_fault(fault, v);
        record_fault(fault, g);
        float sig = 1.0f / (1.0f + expf(-v));
        float d = g * (sig * (1.0f + v * (1.0f - sig)));
        record_fault(fault, d);
        dx[i] = d;
    }
}

__global__ void ojas_mul_fwd(
    const float* a,
    const float* b,
    float* out,
    unsigned int n,
    unsigned int* fault
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float va = a[i];
        float vb = b[i];
        record_fault(fault, va);
        record_fault(fault, vb);
        float y = va * vb;
        record_fault(fault, y);
        out[i] = y;
    }
}

__global__ void ojas_mul_bwd(
    const float* a,
    const float* b,
    const float* dy,
    float* da,
    float* db,
    unsigned int n,
    unsigned int* fault
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float va = a[i];
        float vb = b[i];
        float g = dy[i];
        record_fault(fault, va);
        record_fault(fault, vb);
        record_fault(fault, g);
        float ga = g * vb;
        float gb = g * va;
        record_fault(fault, ga);
        record_fault(fault, gb);
        da[i] = ga;
        db[i] = gb;
    }
}

__global__ void ojas_add_fwd(
    const float* x,
    const float* y,
    float* out,
    unsigned int n,
    unsigned int* fault
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float vx = x[i];
        float vy = y[i];
        record_fault(fault, vx);
        record_fault(fault, vy);
        float o = vx + vy;
        record_fault(fault, o);
        out[i] = o;
    }
}

__global__ void ojas_accumulate_grad(
    float* acc,
    const float* grad,
    unsigned int n,
    unsigned int* fault
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = acc[i];
        float g = grad[i];
        record_fault(fault, a);
        record_fault(fault, g);
        float s = a + g;
        record_fault(fault, s);
        acc[i] = s;
    }
}

__global__ void ojas_scale_grad(
    float* grad,
    float scale,
    unsigned int n,
    unsigned int* fault
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = grad[i];
        record_fault(fault, g);
        float s = g * scale;
        record_fault(fault, s);
        grad[i] = s;
    }
}

__global__ void ojas_sum_sq_f32(
    const float* x,
    double* out_sum,
    unsigned int n,
    unsigned int* fault
) {
    __shared__ double smem[256];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;
    double acc = 0.0;
    if (i < n) {
        float v = x[i];
        record_fault(fault, v);
        acc = static_cast<double>(v) * static_cast<double>(v);
    }
    smem[tid] = acc;
    __syncthreads();
    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_sum[blockIdx.x] = smem[0];
    }
}

__global__ void ojas_embedding_fwd(
    const float* table,
    const uint32_t* ids,
    float* out,
    unsigned int tokens,
    unsigned int dim,
    unsigned int vocab,
    unsigned int* fault
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = tokens * dim;
    if (idx < total) {
        unsigned int t = idx / dim;
        unsigned int d = idx % dim;
        uint32_t id = ids[t];
        if (id >= vocab) {
            atomicOr(fault, 2u);
            out[idx] = 0.0f;
            return;
        }
        float v = table[static_cast<size_t>(id) * dim + d];
        record_fault(fault, v);
        out[idx] = v;
    }
}

__global__ void ojas_embedding_bwd(
    const uint32_t* ids,
    const float* dy,
    float* dtable,
    unsigned int tokens,
    unsigned int dim,
    unsigned int vocab,
    unsigned int* fault
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = vocab * dim;
    if (idx < total) {
        unsigned int v = idx / dim;
        unsigned int d = idx % dim;
        float sum = 0.0f;
        for (unsigned int t = 0; t < tokens; ++t) {
            uint32_t id = ids[t];
            if (id >= vocab) {
                atomicOr(fault, 2u);
                return;
            }
            if (id == v) {
                float g = dy[static_cast<size_t>(t) * dim + d];
                record_fault(fault, g);
                sum += g;
            }
        }
        record_fault(fault, sum);
        dtable[idx] = sum;
    }
}

__global__ void ojas_rms_norm_fwd(
    const float* x,
    const float* w,
    float* out,
    unsigned int rows,
    unsigned int dim,
    float eps,
    unsigned int* fault
) {
    unsigned int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = out + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (unsigned int d = 0; d < dim; ++d) {
        float v = xr[d];
        record_fault(fault, v);
        ss += v * v;
    }
    float inv_rms = rsqrtf(ss / static_cast<float>(dim) + eps);
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float wv = w[d];
        record_fault(fault, wv);
        float y = xr[d] * inv_rms * wv;
        record_fault(fault, y);
        yr[d] = y;
    }
}

__global__ void ojas_rms_norm_bwd_dx(
    const float* x,
    const float* w,
    const float* dy,
    float* dx,
    unsigned int rows,
    unsigned int dim,
    float eps,
    unsigned int* fault
) {
    unsigned int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * dim;
    const float* gyr = dy + static_cast<size_t>(r) * dim;
    float* dxr = dx + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    float dot = 0.0f;
    for (unsigned int d = 0; d < dim; ++d) {
        float vx = xr[d];
        float vw = w[d];
        float vg = gyr[d];
        record_fault(fault, vx);
        record_fault(fault, vw);
        record_fault(fault, vg);
        ss += vx * vx;
        dot += vg * vw * vx;
    }
    float mean_sq = ss / static_cast<float>(dim) + eps;
    float inv_rms = rsqrtf(mean_sq);
    float coeff = dot * (inv_rms * inv_rms * inv_rms) / static_cast<float>(dim);
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float val = gyr[d] * w[d] * inv_rms - xr[d] * coeff;
        record_fault(fault, val);
        dxr[d] = val;
    }
}

__global__ void ojas_rms_norm_bwd_dw(
    const float* x,
    const float* dy,
    float* dw,
    unsigned int rows,
    unsigned int dim,
    float eps,
    unsigned int* fault
) {
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float acc = 0.0f;
    for (unsigned int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float ss = 0.0f;
        for (unsigned int j = 0; j < dim; ++j) {
            ss += xr[j] * xr[j];
        }
        float inv_rms = rsqrtf(ss / static_cast<float>(dim) + eps);
        acc += dy[static_cast<size_t>(r) * dim + d] * xr[d] * inv_rms;
    }
    record_fault(fault, acc);
    dw[d] = acc;
}

__global__ void ojas_rope_half_split_fwd(
    const float* x,
    const float* cos_t,
    const float* sin_t,
    float* out,
    unsigned int rows,
    unsigned int seq,
    unsigned int dim,
    unsigned int* fault
) {
    unsigned int half = dim / 2;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * half;
    if (idx < total) {
        unsigned int r = idx / half;
        unsigned int j = idx % half;
        unsigned int t = r % seq;
        size_t base = static_cast<size_t>(r) * dim;
        float x0 = x[base + j];
        float x1 = x[base + half + j];
        float c = cos_t[static_cast<size_t>(t) * half + j];
        float s = sin_t[static_cast<size_t>(t) * half + j];
        record_fault(fault, x0);
        record_fault(fault, x1);
        record_fault(fault, c);
        record_fault(fault, s);
        out[base + j] = x0 * c - x1 * s;
        out[base + half + j] = x1 * c + x0 * s;
    }
}

__global__ void ojas_rope_half_split_bwd(
    const float* dy,
    const float* cos_t,
    const float* sin_t,
    float* dx,
    unsigned int rows,
    unsigned int seq,
    unsigned int dim,
    unsigned int* fault
) {
    unsigned int half = dim / 2;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * half;
    if (idx < total) {
        unsigned int r = idx / half;
        unsigned int j = idx % half;
        unsigned int t = r % seq;
        size_t base = static_cast<size_t>(r) * dim;
        float g0 = dy[base + j];
        float g1 = dy[base + half + j];
        float c = cos_t[static_cast<size_t>(t) * half + j];
        float s = sin_t[static_cast<size_t>(t) * half + j];
        record_fault(fault, g0);
        record_fault(fault, g1);
        record_fault(fault, c);
        record_fault(fault, s);
        dx[base + j] = g0 * c + g1 * s;
        dx[base + half + j] = g1 * c - g0 * s;
    }
}

__global__ void ojas_causal_sdpa_fwd(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse,
    unsigned int batch,
    unsigned int heads,
    unsigned int kv_heads,
    unsigned int seq,
    unsigned int head_dim,
    unsigned int window,
    unsigned int* fault
) {
    unsigned int row = blockIdx.x;
    unsigned int total_rows = batch * heads * seq;
    if (row >= total_rows) return;
    unsigned int t = row % seq;
    unsigned int bh = row / seq;
    unsigned int h = bh % heads;
    unsigned int b = bh / heads;
    unsigned int kv_h = h / (heads / kv_heads);
    float scale = rsqrtf(static_cast<float>(head_dim));
    unsigned int start = (window > 0 && t + 1 > window) ? (t + 1 - window) : 0;

    const float* qt = q + (static_cast<size_t>(bh) * seq + t) * head_dim;
    const float* kb = k + static_cast<size_t>(b * kv_heads + kv_h) * seq * head_dim;
    const float* vb = v + static_cast<size_t>(b * kv_heads + kv_h) * seq * head_dim;
    float* ot = out + (static_cast<size_t>(bh) * seq + t) * head_dim;

    float max_s = -INFINITY;
    for (unsigned int s = start; s <= t; ++s) {
        const float* ks = kb + static_cast<size_t>(s) * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qt[d] * ks[d];
        }
        float sc = dot * scale;
        record_fault(fault, sc);
        if (sc > max_s) max_s = sc;
    }
    float denom = 0.0f;
    for (unsigned int s = start; s <= t; ++s) {
        const float* ks = kb + static_cast<size_t>(s) * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qt[d] * ks[d];
        }
        denom += expf(dot * scale - max_s);
    }
    float lse_val = max_s + logf(denom);
    lse[row] = lse_val;

    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int s = start; s <= t; ++s) {
            const float* ks = kb + static_cast<size_t>(s) * head_dim;
            float dot = 0.0f;
            for (unsigned int j = 0; j < head_dim; ++j) {
                dot += qt[j] * ks[j];
            }
            float p = expf(dot * scale - lse_val);
            acc += p * vb[static_cast<size_t>(s) * head_dim + d];
        }
        record_fault(fault, acc);
        ot[d] = acc;
    }
}

__global__ void ojas_causal_sdpa_bwd_dq(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* lse,
    const float* dout,
    float* dq,
    unsigned int batch,
    unsigned int heads,
    unsigned int kv_heads,
    unsigned int seq,
    unsigned int head_dim,
    unsigned int window,
    unsigned int* fault
) {
    unsigned int row = blockIdx.x;
    unsigned int total_rows = batch * heads * seq;
    if (row >= total_rows) return;
    unsigned int t = row % seq;
    unsigned int bh = row / seq;
    unsigned int h = bh % heads;
    unsigned int b = bh / heads;
    unsigned int kv_h = h / (heads / kv_heads);
    float scale = rsqrtf(static_cast<float>(head_dim));
    unsigned int start = (window > 0 && t + 1 > window) ? (t + 1 - window) : 0;

    const float* qt = q + (static_cast<size_t>(bh) * seq + t) * head_dim;
    const float* ot = out + (static_cast<size_t>(bh) * seq + t) * head_dim;
    const float* dot_ptr = dout + (static_cast<size_t>(bh) * seq + t) * head_dim;
    const float* kb = k + static_cast<size_t>(b * kv_heads + kv_h) * seq * head_dim;
    const float* vb = v + static_cast<size_t>(b * kv_heads + kv_h) * seq * head_dim;
    float* dqt = dq + (static_cast<size_t>(bh) * seq + t) * head_dim;

    float d_val = 0.0f;
    for (unsigned int d = 0; d < head_dim; ++d) {
        d_val += ot[d] * dot_ptr[d];
    }
    float lse_val = lse[row];
    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int s = start; s <= t; ++s) {
            const float* ks = kb + static_cast<size_t>(s) * head_dim;
            const float* vs = vb + static_cast<size_t>(s) * head_dim;
            float qk = 0.0f;
            float dp = 0.0f;
            for (unsigned int j = 0; j < head_dim; ++j) {
                qk += qt[j] * ks[j];
                dp += dot_ptr[j] * vs[j];
            }
            float p = expf(qk * scale - lse_val);
            float ds = p * (dp - d_val) * scale;
            acc += ds * ks[d];
        }
        record_fault(fault, acc);
        dqt[d] = acc;
    }
}

__global__ void ojas_causal_sdpa_bwd_dkv(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* lse,
    const float* dout,
    float* dk,
    float* dv,
    unsigned int batch,
    unsigned int heads,
    unsigned int kv_heads,
    unsigned int seq,
    unsigned int head_dim,
    unsigned int window,
    unsigned int* fault
) {
    unsigned int kv_row = blockIdx.x;
    unsigned int total_kv = batch * kv_heads * seq;
    if (kv_row >= total_kv) return;
    unsigned int s = kv_row % seq;
    unsigned int bkv = kv_row / seq;
    unsigned int kv_h = bkv % kv_heads;
    unsigned int b = bkv / kv_heads;
    unsigned int group = heads / kv_heads;
    float scale = rsqrtf(static_cast<float>(head_dim));
    unsigned int end_t = (window > 0 && s + window < seq) ? (s + window) : seq;

    const float* ks = k + static_cast<size_t>(kv_row) * head_dim;
    const float* vs = v + static_cast<size_t>(kv_row) * head_dim;
    float* dks = dk + static_cast<size_t>(kv_row) * head_dim;
    float* dvs = dv + static_cast<size_t>(kv_row) * head_dim;

    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc_k = 0.0f;
        float acc_v = 0.0f;
        for (unsigned int g = 0; g < group; ++g) {
            unsigned int h = kv_h * group + g;
            unsigned int bh = b * heads + h;
            for (unsigned int t = s; t < end_t; ++t) {
                const float* qt = q + (static_cast<size_t>(bh) * seq + t) * head_dim;
                const float* ot = out + (static_cast<size_t>(bh) * seq + t) * head_dim;
                const float* dot_ptr = dout + (static_cast<size_t>(bh) * seq + t) * head_dim;
                float qk = 0.0f;
                float dp = 0.0f;
                float d_val = 0.0f;
                for (unsigned int j = 0; j < head_dim; ++j) {
                    qk += qt[j] * ks[j];
                    dp += dot_ptr[j] * vs[j];
                    d_val += ot[j] * dot_ptr[j];
                }
                float lse_val = lse[static_cast<size_t>(bh) * seq + t];
                float p = expf(qk * scale - lse_val);
                float ds = p * (dp - d_val) * scale;
                acc_k += ds * qt[d];
                acc_v += p * dot_ptr[d];
            }
        }
        record_fault(fault, acc_k);
        record_fault(fault, acc_v);
        dks[d] = acc_k;
        dvs[d] = acc_v;
    }
}

__global__ void ojas_cached_attn_fwd(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    unsigned int batch,
    unsigned int heads,
    unsigned int kv_heads,
    unsigned int max_seq,
    unsigned int kv_len,
    unsigned int head_dim,
    unsigned int window,
    unsigned int* fault
) {
    unsigned int bh = blockIdx.x;
    if (bh >= batch * heads) return;
    unsigned int h = bh % heads;
    unsigned int b = bh / heads;
    unsigned int kv_h = h / (heads / kv_heads);
    float scale = rsqrtf(static_cast<float>(head_dim));
    unsigned int start = (window > 0 && kv_len > window) ? (kv_len - window) : 0;

    const float* qt = q + static_cast<size_t>(bh) * head_dim;
    const float* kb = k_cache + static_cast<size_t>(b * kv_heads + kv_h) * max_seq * head_dim;
    const float* vb = v_cache + static_cast<size_t>(b * kv_heads + kv_h) * max_seq * head_dim;
    float* ot = out + static_cast<size_t>(bh) * head_dim;

    float max_s = -INFINITY;
    for (unsigned int s = start; s < kv_len; ++s) {
        const float* ks = kb + static_cast<size_t>(s) * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
        float sc = dot * scale;
        if (sc > max_s) max_s = sc;
    }
    float denom = 0.0f;
    for (unsigned int s = start; s < kv_len; ++s) {
        const float* ks = kb + static_cast<size_t>(s) * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
        denom += expf(dot * scale - max_s);
    }
    float lse_val = max_s + logf(denom);
    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int s = start; s < kv_len; ++s) {
            const float* ks = kb + static_cast<size_t>(s) * head_dim;
            float dot = 0.0f;
            for (unsigned int j = 0; j < head_dim; ++j) dot += qt[j] * ks[j];
            acc += expf(dot * scale - lse_val) * vb[static_cast<size_t>(s) * head_dim + d];
        }
        record_fault(fault, acc);
        ot[d] = acc;
    }
}

__global__ void ojas_kv_cache_write(
    float* cache,
    const float* src,
    unsigned int batch,
    unsigned int kv_heads,
    unsigned int max_seq,
    unsigned int src_len,
    unsigned int head_dim,
    unsigned int at,
    unsigned int* fault
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = batch * kv_heads * src_len * head_dim;
    if (idx < total) {
        unsigned int d = idx % head_dim;
        unsigned int tmp = idx / head_dim;
        unsigned int t = tmp % src_len;
        unsigned int bkv = tmp / src_len;
        float v = src[idx];
        record_fault(fault, v);
        cache[(static_cast<size_t>(bkv) * max_seq + (at + t)) * head_dim + d] = v;
    }
}

__global__ void ojas_per_head_sigmoid_gate_fwd(
    const float* input,
    const float* weight,
    const float* bias,
    const float* attn_out,
    float* out,
    unsigned int rows,
    unsigned int d_model,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int* fault
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * heads * head_dim;
    if (idx < total) {
        unsigned int d = idx % head_dim;
        unsigned int tmp = idx / head_dim;
        unsigned int h = tmp % heads;
        unsigned int r = tmp / heads;
        float score = bias[h];
        const float* xr = input + static_cast<size_t>(r) * d_model;
        const float* wh = weight + static_cast<size_t>(h) * d_model;
        for (unsigned int j = 0; j < d_model; ++j) {
            score += xr[j] * wh[j];
        }
        float sig = 1.0f / (1.0f + expf(-score));
        float y = attn_out[idx] * sig;
        record_fault(fault, y);
        out[idx] = y;
    }
}

__global__ void ojas_value_residual_blend_fwd(
    const float* value,
    const float* value0,
    const float* lambda,
    float* out,
    unsigned int rows,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int* fault
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * heads * head_dim;
    if (idx < total) {
        unsigned int tmp = idx / head_dim;
        unsigned int h = tmp % heads;
        float lam = lambda[h];
        float y = (1.0f - lam) * value[idx] + lam * value0[idx];
        record_fault(fault, y);
        out[idx] = y;
    }
}

__global__ void ojas_cross_entropy_mean_fwd(
    const float* logits,
    const uint32_t* targets,
    float* row_losses,
    uint32_t* row_valid,
    unsigned int rows,
    unsigned int vocab,
    uint32_t has_ignore,
    uint32_t ignore_index,
    unsigned int* fault
) {
    unsigned int r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tgt = targets[r];
    if (has_ignore && tgt == ignore_index) {
        row_losses[r] = 0.0f;
        row_valid[r] = 0u;
        return;
    }
    if (tgt >= vocab) {
        atomicOr(fault, 2u);
        row_losses[r] = 0.0f;
        row_valid[r] = 0u;
        return;
    }
    const float* lr = logits + static_cast<size_t>(r) * vocab;
    float max_v = -INFINITY;
    for (unsigned int v = 0; v < vocab; ++v) {
        float val = lr[v];
        record_fault(fault, val);
        if (val > max_v) max_v = val;
    }
    float sum_exp = 0.0f;
    for (unsigned int v = 0; v < vocab; ++v) {
        sum_exp += expf(lr[v] - max_v);
    }
    float lse = max_v + logf(sum_exp);
    float loss = lse - lr[tgt];
    record_fault(fault, loss);
    row_losses[r] = loss;
    row_valid[r] = 1u;
}

__global__ void ojas_cross_entropy_mean_bwd(
    const float* logits,
    const uint32_t* targets,
    float* dlogits,
    unsigned int rows,
    unsigned int vocab,
    uint32_t has_ignore,
    uint32_t ignore_index,
    float inv_valid,
    unsigned int* fault
) {
    unsigned int r = blockIdx.x;
    if (r >= rows) return;
    uint32_t tgt = targets[r];
    float* dl = dlogits + static_cast<size_t>(r) * vocab;
    if (has_ignore && tgt == ignore_index) {
        for (unsigned int v = threadIdx.x; v < vocab; v += blockDim.x) dl[v] = 0.0f;
        return;
    }
    const float* lr = logits + static_cast<size_t>(r) * vocab;
    float max_v = -INFINITY;
    for (unsigned int v = 0; v < vocab; ++v) {
        if (lr[v] > max_v) max_v = lr[v];
    }
    float sum_exp = 0.0f;
    for (unsigned int v = 0; v < vocab; ++v) {
        sum_exp += expf(lr[v] - max_v);
    }
    float lse = max_v + logf(sum_exp);
    for (unsigned int v = threadIdx.x; v < vocab; v += blockDim.x) {
        float p = expf(lr[v] - lse);
        float g = (p - (v == tgt ? 1.0f : 0.0f)) * inv_valid;
        record_fault(fault, g);
        dl[v] = g;
    }
}

__global__ void ojas_adamw_step(
    float* param,
    const float* grad,
    float* m1,
    float* m2,
    unsigned int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bc1,
    float bc2,
    float grad_scale,
    unsigned int* fault
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float p = param[i];
        float g = grad[i] * grad_scale;
        float v1 = m1[i];
        float v2 = m2[i];
        record_fault(fault, p);
        record_fault(fault, g);
        v1 = beta1 * v1 + (1.0f - beta1) * g;
        v2 = beta2 * v2 + (1.0f - beta2) * g * g;
        float m_hat = v1 / bc1;
        float v_hat = v2 / bc2;
        float p_new = p - lr * weight_decay * p - lr * (m_hat / (sqrtf(v_hat) + eps));
        record_fault(fault, p_new);
        param[i] = p_new;
        m1[i] = v1;
        m2[i] = v2;
    }
}

__global__ void ojas_argmax_rows(
    const float* x,
    uint32_t* out_ids,
    unsigned int rows,
    unsigned int cols,
    unsigned int* fault
) {
    unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = x + static_cast<size_t>(r) * cols;
    unsigned int best = 0;
    float best_v = row[0];
    record_fault(fault, best_v);
    for (unsigned int c = 1; c < cols; ++c) {
        float v = row[c];
        record_fault(fault, v);
        if (v > best_v) {
            best_v = v;
            best = c;
        }
    }
    out_ids[r] = best;
}

__global__ void ojas_topk_rows(
    const float* x,
    float* out_vals,
    uint32_t* out_ids,
    unsigned int rows,
    unsigned int cols,
    unsigned int k,
    unsigned int* fault
) {
    unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = x + static_cast<size_t>(r) * cols;
    float* ov = out_vals + static_cast<size_t>(r) * k;
    uint32_t* oi = out_ids + static_cast<size_t>(r) * k;

    for (unsigned int c = 0; c < cols; ++c) {
        float v = row[c];
        if (isnan(v) || (isinf(v) && v > 0.0f)) {
            atomicOr(fault, 1u);
        }
    }

    // Selection of top-k with tie-breaking by lowest column index.
    for (unsigned int rank = 0; rank < k; ++rank) {
        unsigned int best_c = 0;
        float best_v = -INFINITY;
        bool found = false;
        for (unsigned int c = 0; c < cols; ++c) {
            bool used = false;
            for (unsigned int prev = 0; prev < rank; ++prev) {
                if (oi[prev] == c) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            float v = row[c];
            if (!found || v > best_v) {
                found = true;
                best_v = v;
                best_c = c;
            }
        }
        ov[rank] = best_v;
        oi[rank] = best_c;
    }
}

} // extern "C"
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hip_kernel_source_defines_all_required_entry_points() {
        for name in [
            "ojas_finite_check_f32",
            "ojas_cast_bf16_f32",
            "ojas_to_bf16",
            "ojas_to_f32",
            "ojas_silu_fwd",
            "ojas_silu_bwd",
            "ojas_mul_fwd",
            "ojas_mul_bwd",
            "ojas_add_fwd",
            "ojas_accumulate_grad",
            "ojas_scale_grad",
            "ojas_sum_sq_f32",
            "ojas_embedding_fwd",
            "ojas_embedding_bwd",
            "ojas_rms_norm_fwd",
            "ojas_rms_norm_bwd_dx",
            "ojas_rms_norm_bwd_dw",
            "ojas_rope_half_split_fwd",
            "ojas_rope_half_split_bwd",
            "ojas_causal_sdpa_fwd",
            "ojas_causal_sdpa_bwd_dq",
            "ojas_causal_sdpa_bwd_dkv",
            "ojas_cached_attn_fwd",
            "ojas_kv_cache_write",
            "ojas_per_head_sigmoid_gate_fwd",
            "ojas_value_residual_blend_fwd",
            "ojas_cross_entropy_mean_fwd",
            "ojas_cross_entropy_mean_bwd",
            "ojas_adamw_step",
            "ojas_argmax_rows",
            "ojas_topk_rows",
        ] {
            assert!(
                HIP_KERNELS_SOURCE.contains(name),
                "missing HIP kernel {name}"
            );
        }
    }
}
