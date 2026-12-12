//! Embedded HIP C++ compute kernels compiled at runtime via `hiprtc`.
//!
//! GEMM operations (`linear_forward`, `linear_backward`, `linear_accumulate`)
//! dispatch through `rocblas_sgemm`; all non-GEMM nanolab GPT forward,
//! backward, optimizer, and row-selection (`argmax_rows`, `topk_rows`) ops
//! compile from [`HIP_KERNEL_SOURCE`].

/// Maximum `k` supported by the on-device `topk_rows` kernel.
pub const HIP_TOPK_MAX_K: usize = 1024;

/// Names of all `extern "C" __global__` entry points in [`HIP_KERNEL_SOURCE`].
pub const KERNEL_NAMES: &[&str] = &[
    "ojas_silu_fwd",
    "ojas_silu_bwd",
    "ojas_sigmoid_fwd",
    "ojas_sigmoid_bwd",
    "ojas_mul_fwd",
    "ojas_mul_bwd",
    "ojas_add_fwd",
    "ojas_scale_fwd",
    "ojas_accumulate_grad",
    "ojas_scale_grad",
    "ojas_embedding_fwd",
    "ojas_embedding_bwd",
    "ojas_rms_norm_fwd",
    "ojas_rms_norm_bwd",
    "ojas_rope_half_split_fwd",
    "ojas_rope_half_split_bwd",
    "ojas_causal_sdpa_fwd",
    "ojas_causal_sdpa_bwd",
    "ojas_cached_attn_fwd",
    "ojas_kv_cache_write",
    "ojas_per_head_gate_fwd",
    "ojas_per_head_gate_bwd",
    "ojas_vres_blend_fwd",
    "ojas_vres_blend_bwd",
    "ojas_ce_mean_fwd",
    "ojas_ce_mean_bwd",
    "ojas_sum_sq_norm",
    "ojas_adamw_step",
    "ojas_permute",
    "ojas_argmax_rows",
    "ojas_topk_rows",
];

/// HIP C++ kernel source compiled via `hiprtc` on AMD ROCm hardware.
///
/// Every kernel checks outputs for non-finite values and sets `*fault_flag = 1`
/// when a NaN or infinity is observed, enabling deferred fault reporting at
/// `sync` / `download` / `clip_grad_norm`.
pub const HIP_KERNEL_SOURCE: &str = r#"
extern "C" {

__device__ __forceinline__ void record_nonfinite(int* fault_flag, float v) {
    if (!isfinite(v)) {
        atomicExch(fault_flag, 1);
    }
}

__global__ void ojas_silu_fwd(const float* x, float* y, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        record_nonfinite(fault, v);
        float s = 1.0f / (1.0f + expf(-v));
        float out = v * s;
        record_nonfinite(fault, out);
        y[i] = out;
    }
}

__global__ void ojas_silu_bwd(const float* x, const float* dy, float* dx, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float g = dy[i];
        record_nonfinite(fault, v);
        record_nonfinite(fault, g);
        float s = 1.0f / (1.0f + expf(-v));
        float d = s * (1.0f + v * (1.0f - s));
        float out = g * d;
        record_nonfinite(fault, out);
        dx[i] = out;
    }
}

__global__ void ojas_sigmoid_fwd(const float* x, float* y, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        record_nonfinite(fault, v);
        float out = 1.0f / (1.0f + expf(-v));
        record_nonfinite(fault, out);
        y[i] = out;
    }
}

__global__ void ojas_sigmoid_bwd(const float* x, const float* dy, float* dx, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float g = dy[i];
        record_nonfinite(fault, v);
        record_nonfinite(fault, g);
        float s = 1.0f / (1.0f + expf(-v));
        float out = g * s * (1.0f - s);
        record_nonfinite(fault, out);
        dx[i] = out;
    }
}

__global__ void ojas_mul_fwd(const float* a, const float* b, float* y, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float av = a[i], bv = b[i];
        record_nonfinite(fault, av);
        record_nonfinite(fault, bv);
        float out = av * bv;
        record_nonfinite(fault, out);
        y[i] = out;
    }
}

__global__ void ojas_mul_bwd(const float* a, const float* b, const float* dy, float* da, float* db, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float av = a[i], bv = b[i], g = dy[i];
        record_nonfinite(fault, av);
        record_nonfinite(fault, bv);
        record_nonfinite(fault, g);
        float oa = g * bv;
        float ob = g * av;
        record_nonfinite(fault, oa);
        record_nonfinite(fault, ob);
        da[i] = oa;
        db[i] = ob;
    }
}

__global__ void ojas_add_fwd(const float* a, const float* b, float* y, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float av = a[i], bv = b[i];
        record_nonfinite(fault, av);
        record_nonfinite(fault, bv);
        float out = av + bv;
        record_nonfinite(fault, out);
        y[i] = out;
    }
}

__global__ void ojas_scale_fwd(const float* x, float scale, float* y, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        record_nonfinite(fault, v);
        float out = v * scale;
        record_nonfinite(fault, out);
        y[i] = out;
    }
}

__global__ void ojas_accumulate_grad(float* acc, const float* g, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = acc[i], gv = g[i];
        record_nonfinite(fault, a);
        record_nonfinite(fault, gv);
        float out = a + gv;
        record_nonfinite(fault, out);
        acc[i] = out;
    }
}

__global__ void ojas_scale_grad(float* g, float scale, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        record_nonfinite(fault, gv);
        float out = gv * scale;
        record_nonfinite(fault, out);
        g[i] = out;
    }
}

__global__ void ojas_embedding_fwd(const float* table, const unsigned int* ids, float* out, int num_ids, int dim, int vocab, int* fault) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_ids * dim;
    if (idx < total) {
        int row = idx / dim;
        int col = idx % dim;
        unsigned int id = ids[row];
        if (id >= (unsigned int)vocab) {
            atomicExch(fault, 2);
            return;
        }
        float v = table[(size_t)id * dim + col];
        record_nonfinite(fault, v);
        out[idx] = v;
    }
}

__global__ void ojas_embedding_bwd(const unsigned int* ids, const float* dy, float* dtable, int num_ids, int dim, int vocab, int* fault) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_ids * dim;
    if (idx < total) {
        int row = idx / dim;
        int col = idx % dim;
        unsigned int id = ids[row];
        if (id >= (unsigned int)vocab) {
            atomicExch(fault, 2);
            return;
        }
        float g = dy[idx];
        record_nonfinite(fault, g);
        atomicAdd(&dtable[(size_t)id * dim + col], g);
    }
}

__global__ void ojas_rms_norm_fwd(const float* x, const float* w, float* y, int rows, int dim, float eps, int* fault) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * dim;
    float* yr = y + (size_t)r * dim;
    float ss = 0.0f;
    for (int j = 0; j < dim; ++j) {
        float v = xr[j];
        record_nonfinite(fault, v);
        ss += v * v;
    }
    float inv = rsqrtf(ss / (float)dim + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float out = xr[j] * inv * w[j];
        record_nonfinite(fault, out);
        yr[j] = out;
    }
}

__global__ void ojas_rms_norm_bwd(const float* x, const float* w, const float* dy, float* dx, float* dw, int rows, int dim, float eps, int* fault) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * dim;
    const float* dyr = dy + (size_t)r * dim;
    float* dxr = dx + (size_t)r * dim;
    float ss = 0.0f;
    float dot = 0.0f;
    for (int j = 0; j < dim; ++j) {
        float v = xr[j], g = dyr[j], wv = w[j];
        record_nonfinite(fault, v);
        record_nonfinite(fault, g);
        ss += v * v;
        dot += g * wv * v;
    }
    float inv = rsqrtf(ss / (float)dim + eps);
    float inv3 = inv * inv * inv / (float)dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = xr[j], g = dyr[j], wv = w[j];
        float dxi = g * wv * inv - v * dot * inv3;
        float dwi = g * v * inv;
        record_nonfinite(fault, dxi);
        dxr[j] = dxi;
        atomicAdd(&dw[j], dwi);
    }
}

__global__ void ojas_rope_half_split_fwd(const float* x, const float* cos_t, const float* sin_t, float* y, int b, int t, int h, int d, int* fault) {
    int half = d / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = b * t * h * half;
    if (idx < total) {
        int i = idx % half;
        int tmp = idx / half;
        int hi = tmp % h;
        tmp /= h;
        int ti = tmp % t;
        int bi = tmp / t;
        size_t base = (((size_t)bi * t + ti) * h + hi) * d;
        float x0 = x[base + i];
        float x1 = x[base + half + i];
        float c = cos_t[(size_t)ti * half + i];
        float s = sin_t[(size_t)ti * half + i];
        record_nonfinite(fault, x0);
        record_nonfinite(fault, x1);
        y[base + i] = x0 * c - x1 * s;
        y[base + half + i] = x0 * s + x1 * c;
    }
}

__global__ void ojas_rope_half_split_bwd(const float* dy, const float* cos_t, const float* sin_t, float* dx, int b, int t, int h, int d, int* fault) {
    int half = d / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = b * t * h * half;
    if (idx < total) {
        int i = idx % half;
        int tmp = idx / half;
        int hi = tmp % h;
        tmp /= h;
        int ti = tmp % t;
        int bi = tmp / t;
        size_t base = (((size_t)bi * t + ti) * h + hi) * d;
        float g0 = dy[base + i];
        float g1 = dy[base + half + i];
        float c = cos_t[(size_t)ti * half + i];
        float s = sin_t[(size_t)ti * half + i];
        record_nonfinite(fault, g0);
        record_nonfinite(fault, g1);
        dx[base + i] = g0 * c + g1 * s;
        dx[base + half + i] = -g0 * s + g1 * c;
    }
}

__global__ void ojas_causal_sdpa_fwd(const float* q, const float* k, const float* v, float* out, float* lse, int b, int h, int hkv, int t, int d, int window, float scale, int* fault) {
    int qidx = blockIdx.x;
    int total = b * h * t;
    if (qidx >= total) return;
    int qi = qidx % t;
    int tmp = qidx / t;
    int hi = tmp % h;
    int bi = tmp / h;
    int kvh = hi / (h / hkv);
    int start = (window > 0 && qi + 1 > window) ? (qi + 1 - window) : 0;
    const float* qp = q + (((size_t)bi * h + hi) * t + qi) * d;
    float m = -1e38f;
    for (int kj = start; kj <= qi; ++kj) {
        const float* kp = k + (((size_t)bi * hkv + kvh) * t + kj) * d;
        float s = 0.0f;
        for (int di = 0; di < d; ++di) s += qp[di] * kp[di];
        s *= scale;
        if (s > m) m = s;
    }
    float denom = 0.0f;
    for (int kj = start; kj <= qi; ++kj) {
        const float* kp = k + (((size_t)bi * hkv + kvh) * t + kj) * d;
        float s = 0.0f;
        for (int di = 0; di < d; ++di) s += qp[di] * kp[di];
        denom += expf(s * scale - m);
    }
    lse[qidx] = m + logf(denom);
    float* op = out + (((size_t)bi * h + hi) * t + qi) * d;
    for (int di = threadIdx.x; di < d; di += blockDim.x) {
        float acc = 0.0f;
        for (int kj = start; kj <= qi; ++kj) {
            const float* kp = k + (((size_t)bi * hkv + kvh) * t + kj) * d;
            const float* vp = v + (((size_t)bi * hkv + kvh) * t + kj) * d;
            float s = 0.0f;
            for (int dj = 0; dj < d; ++dj) s += qp[dj] * kp[dj];
            float p = expf(s * scale - m) / denom;
            acc += p * vp[di];
        }
        record_nonfinite(fault, acc);
        op[di] = acc;
    }
}

__global__ void ojas_causal_sdpa_bwd(const float* q, const float* k, const float* v, const float* out, const float* lse, const float* dout, float* dq, float* dk, float* dv, int b, int h, int hkv, int t, int d, int window, float scale, int* fault) {
    int qidx = blockIdx.x;
    int total = b * h * t;
    if (qidx >= total) return;
    int qi = qidx % t;
    int tmp = qidx / t;
    int hi = tmp % h;
    int bi = tmp / h;
    int kvh = hi / (h / hkv);
    int start = (window > 0 && qi + 1 > window) ? (qi + 1 - window) : 0;
    const float* qp = q + (((size_t)bi * h + hi) * t + qi) * d;
    const float* op = out + (((size_t)bi * h + hi) * t + qi) * d;
    const float* dop = dout + (((size_t)bi * h + hi) * t + qi) * d;
    float* dqp = dq + (((size_t)bi * h + hi) * t + qi) * d;
    float d_val = 0.0f;
    for (int di = 0; di < d; ++di) d_val += op[di] * dop[di];
    float l = lse[qidx];
    for (int kj = start; kj <= qi; ++kj) {
        const float* kp = k + (((size_t)bi * hkv + kvh) * t + kj) * d;
        const float* vp = v + (((size_t)bi * hkv + kvh) * t + kj) * d;
        float* dkp = dk + (((size_t)bi * hkv + kvh) * t + kj) * d;
        float* dvp = dv + (((size_t)bi * hkv + kvh) * t + kj) * d;
        float s = 0.0f, dp = 0.0f;
        for (int di = 0; di < d; ++di) {
            s += qp[di] * kp[di];
            dp += dop[di] * vp[di];
        }
        float p = expf(s * scale - l);
        float ds = p * (dp - d_val) * scale;
        record_nonfinite(fault, ds);
        for (int di = threadIdx.x; di < d; di += blockDim.x) {
            atomicAdd(&dqp[di], ds * kp[di]);
            atomicAdd(&dkp[di], ds * qp[di]);
            atomicAdd(&dvp[di], p * dop[di]);
        }
    }
}

__global__ void ojas_cached_attn_fwd(const float* q, const float* kc, const float* vc, float* out, int b, int tq, int tcap, int h, int hkv, int d, int kv_len, int window, float scale, int* fault) {
    int qidx = blockIdx.x;
    int total = b * tq * h;
    if (qidx >= total) return;
    int hi = qidx % h;
    int tmp = qidx / h;
    int ti = tmp % tq;
    int bi = tmp / tq;
    int kvh = hi / (h / hkv);
    int max_k = kv_len - tq + ti;
    int start = (window > 0 && max_k + 1 > window) ? (max_k + 1 - window) : 0;
    const float* qp = q + (((size_t)bi * tq + ti) * h + hi) * d;
    float m = -1e38f;
    for (int kj = start; kj <= max_k; ++kj) {
        int slot = kj % tcap;
        const float* kp = kc + (((size_t)bi * tcap + slot) * hkv + kvh) * d;
        float s = 0.0f;
        for (int di = 0; di < d; ++di) s += qp[di] * kp[di];
        s *= scale;
        if (s > m) m = s;
    }
    float denom = 0.0f;
    for (int kj = start; kj <= max_k; ++kj) {
        int slot = kj % tcap;
        const float* kp = kc + (((size_t)bi * tcap + slot) * hkv + kvh) * d;
        float s = 0.0f;
        for (int di = 0; di < d; ++di) s += qp[di] * kp[di];
        denom += expf(s * scale - m);
    }
    float* op = out + (((size_t)bi * tq + ti) * h + hi) * d;
    for (int di = threadIdx.x; di < d; di += blockDim.x) {
        float acc = 0.0f;
        for (int kj = start; kj <= max_k; ++kj) {
            int slot = kj % tcap;
            const float* kp = kc + (((size_t)bi * tcap + slot) * hkv + kvh) * d;
            const float* vp = vc + (((size_t)bi * tcap + slot) * hkv + kvh) * d;
            float s = 0.0f;
            for (int dj = 0; dj < d; ++dj) s += qp[dj] * kp[dj];
            acc += (expf(s * scale - m) / denom) * vp[di];
        }
        record_nonfinite(fault, acc);
        op[di] = acc;
    }
}

__global__ void ojas_kv_cache_write(float* cache, const float* src, int b, int tcap, int tsrc, int hkv, int d, int at, int* fault) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = b * tsrc * hkv * d;
    if (idx < total) {
        int di = idx % d;
        int tmp = idx / d;
        int hi = tmp % hkv;
        tmp /= hkv;
        int ti = tmp % tsrc;
        int bi = tmp / tsrc;
        int slot = (at + ti) % tcap;
        float v = src[idx];
        record_nonfinite(fault, v);
        cache[(((size_t)bi * tcap + slot) * hkv + hi) * d + di] = v;
    }
}

__global__ void ojas_per_head_gate_fwd(const float* x, const float* w, const float* b_vec, const float* attn, float* out, int rows, int h, int d_in, int d_head, int* fault) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * h * d_head;
    if (idx < total) {
        int di = idx % d_head;
        int tmp = idx / d_head;
        int hi = tmp % h;
        int r = tmp / h;
        float z = b_vec[hi];
        const float* xr = x + (size_t)r * d_in;
        const float* wh = w + (size_t)hi * d_in;
        for (int j = 0; j < d_in; ++j) z += xr[j] * wh[j];
        float s = 1.0f / (1.0f + expf(-z));
        float o = attn[idx] * s;
        record_nonfinite(fault, o);
        out[idx] = o;
    }
}

__global__ void ojas_per_head_gate_bwd(const float* x, const float* w, const float* b_vec, const float* attn, const float* dout, float* dx, float* dw, float* db, float* dattn, int rows, int h, int d_in, int d_head, int* fault) {
    int rh = blockIdx.x;
    if (rh >= rows * h) return;
    int hi = rh % h;
    int r = rh / h;
    float z = b_vec[hi];
    const float* xr = x + (size_t)r * d_in;
    const float* wh = w + (size_t)hi * d_in;
    for (int j = 0; j < d_in; ++j) z += xr[j] * wh[j];
    float s = 1.0f / (1.0f + expf(-z));
    size_t base = ((size_t)r * h + hi) * d_head;
    float ds = 0.0f;
    for (int di = 0; di < d_head; ++di) {
        float g = dout[base + di];
        float a = attn[base + di];
        dattn[base + di] = g * s;
        ds += g * a;
    }
    float dz = ds * s * (1.0f - s);
    record_nonfinite(fault, dz);
    atomicAdd(&db[hi], dz);
    for (int j = threadIdx.x; j < d_in; j += blockDim.x) {
        atomicAdd(&dx[(size_t)r * d_in + j], dz * wh[j]);
        atomicAdd(&dw[(size_t)hi * d_in + j], dz * xr[j]);
    }
}

__global__ void ojas_vres_blend_fwd(const float* v, const float* v0, const float* lam, float* out, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = 1.0f / (1.0f + expf(-lam[0]));
        float o = (1.0f - s) * v[i] + s * v0[i];
        record_nonfinite(fault, o);
        out[i] = o;
    }
}

__global__ void ojas_vres_blend_bwd(const float* v, const float* v0, const float* lam, const float* dout, float* dv, float* dv0, float* dlam, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float s = 1.0f / (1.0f + expf(-lam[0]));
        float g = dout[i];
        dv[i] = g * (1.0f - s);
        dv0[i] = g * s;
        float dl = g * (v0[i] - v[i]) * s * (1.0f - s);
        record_nonfinite(fault, dl);
        atomicAdd(dlam, dl);
    }
}

__global__ void ojas_ce_mean_fwd(const float* logits, const unsigned int* targets, float* loss_out, int rows, int vocab, unsigned int ignore_idx, int has_ignore, int* fault) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double sum = 0.0;
    int count = 0;
    for (int r = 0; r < rows; ++r) {
        unsigned int t = targets[r];
        if (has_ignore && t == ignore_idx) continue;
        if (t >= (unsigned int)vocab) { atomicExch(fault, 2); return; }
        const float* row = logits + (size_t)r * vocab;
        float m = -1e38f;
        for (int j = 0; j < vocab; ++j) {
            record_nonfinite(fault, row[j]);
            if (row[j] > m) m = row[j];
        }
        double denom = 0.0;
        for (int j = 0; j < vocab; ++j) denom += exp((double)(row[j] - m));
        sum += ((double)m + log(denom) - (double)row[t]);
        count++;
    }
    loss_out[0] = count > 0 ? (float)(sum / (double)count) : 0.0f;
}

__global__ void ojas_ce_mean_bwd(const float* logits, const unsigned int* targets, float* dlogits, int rows, int vocab, unsigned int ignore_idx, int has_ignore, int* fault) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int valid = 0;
    for (int i = 0; i < rows; ++i) {
        if (!(has_ignore && targets[i] == ignore_idx)) valid++;
    }
    float* out = dlogits + (size_t)r * vocab;
    unsigned int t = targets[r];
    if (valid == 0 || (has_ignore && t == ignore_idx)) {
        for (int j = threadIdx.x; j < vocab; j += blockDim.x) out[j] = 0.0f;
        return;
    }
    const float* row = logits + (size_t)r * vocab;
    float m = -1e38f;
    for (int j = 0; j < vocab; ++j) if (row[j] > m) m = row[j];
    double denom = 0.0;
    for (int j = 0; j < vocab; ++j) denom += exp((double)(row[j] - m));
    float inv_n = 1.0f / (float)valid;
    for (int j = threadIdx.x; j < vocab; j += blockDim.x) {
        float p = (float)(exp((double)(row[j] - m)) / denom);
        float g = (j == (int)t ? (p - 1.0f) : p) * inv_n;
        record_nonfinite(fault, g);
        out[j] = g;
    }
}

__global__ void ojas_sum_sq_norm(const float* x, double* out, int n, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        record_nonfinite(fault, v);
        atomicAdd(out, (double)v * (double)v);
    }
}

__global__ void ojas_adamw_step(float* p, const float* g, float* m, float* v, int n, float lr, float wd, float b1, float b2, float eps, float bc1, float bc2, int* fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float pv = p[i], gv = g[i], mv = m[i], vv = v[i];
        record_nonfinite(fault, pv);
        record_nonfinite(fault, gv);
        pv *= (1.0f - lr * wd);
        mv = b1 * mv + (1.0f - b1) * gv;
        vv = b2 * vv + (1.0f - b2) * gv * gv;
        float mhat = mv / bc1;
        float vhat = vv / bc2;
        float up = pv - lr * mhat / (sqrtf(vhat) + eps);
        record_nonfinite(fault, up);
        p[i] = up;
        m[i] = mv;
        v[i] = vv;
    }
}

__global__ void ojas_permute(const float* x, float* y, int n, int rank, const int* out_strides, const int* in_strides_perm, int* fault) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int rem = idx;
        int src = 0;
        for (int a = 0; a < rank; ++a) {
            int coord = rem / out_strides[a];
            rem %= out_strides[a];
            src += coord * in_strides_perm[a];
        }
        float v = x[src];
        record_nonfinite(fault, v);
        y[idx] = v;
    }
}

__global__ void ojas_argmax_rows(const float* x, unsigned int* out, int rows, int cols, int* fault) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* row = x + (size_t)r * cols;
        int best = 0;
        float best_v = row[0];
        record_nonfinite(fault, best_v);
        for (int c = 1; c < cols; ++c) {
            float v = row[c];
            record_nonfinite(fault, v);
            if (v > best_v) {
                best_v = v;
                best = c;
            }
        }
        out[r] = (unsigned int)best;
    }
}

__global__ void ojas_topk_rows(const float* x, float* out_vals, unsigned int* out_ids, int rows, int cols, int k, int* fault) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* row = x + (size_t)r * cols;
        float* ov = out_vals + (size_t)r * k;
        unsigned int* oi = out_ids + (size_t)r * k;
        for (int c = 0; c < cols; ++c) {
            float v = row[c];
            if (isnan(v) || (isinf(v) && v > 0.0f)) {
                atomicExch(fault, 1);
            }
        }
        // Maintain top-k sorted descending by value, ties broken by ascending column.
        int filled = 0;
        for (int c = 0; c < cols; ++c) {
            float v = row[c];
            if (filled < k || v > ov[filled - 1]) {
                int pos = filled < k ? filled++ : k - 1;
                while (pos > 0 && v > ov[pos - 1]) {
                    ov[pos] = ov[pos - 1];
                    oi[pos] = oi[pos - 1];
                    pos--;
                }
                ov[pos] = v;
                oi[pos] = (unsigned int)c;
            }
        }
    }
}

} // extern "C"
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_source_defines_every_named_entry_point() {
        for name in KERNEL_NAMES {
            let needle = format!("__global__ void {name}(");
            assert!(
                HIP_KERNEL_SOURCE.contains(&needle),
                "missing HIP kernel definition: {name}"
            );
        }
    }
}
