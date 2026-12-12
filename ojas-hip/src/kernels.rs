//! HIP C++ kernel sources for the nanolab GPT op set and native [`ojas_core::BackendInt`]
//! reductions, compiled at runtime via `hipRTC` (`libhiprtc.so`) and paired with
//! `rocBLAS` (`librocblas.so`) for matrix multiplications.
//!
//! Every kernel takes `unsigned int* fault_word` and raises its op bit via
//! `atomicOr` when encountering a non-finite operand or result, following ojas's
//! deferred-fault contract.

/// Default 1D workgroup (block) size for elementwise and row-reduction kernels.
pub const BLOCK_SIZE: u32 = 256;

/// Maximum `k` accepted by the native `topk_rows` HIP kernel (matching Metal and wgpu).
pub const TOPK_MAX_K: usize = 1024;

/// Compute the 1D grid dimension covering `n` items with `block` threads per block.
pub fn grid_1d(n: usize, block: u32) -> Option<u32> {
    if n == 0 || block == 0 {
        return None;
    }
    let b = block as usize;
    let blocks = n.checked_add(b - 1)? / b;
    u32::try_from(blocks).ok()
}

/// Op bits stored in the device `fault_word` (`u32`) for deferred non-finite reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum FaultOp {
    SiluForward = 1 << 0,
    SiluBackward = 1 << 1,
    MulForward = 1 << 2,
    MulBackward = 1 << 3,
    ResidualAddForward = 1 << 4,
    ResidualAddBackward = 1 << 5,
    ClipGradNorm = 1 << 6,
    AccumulateGrad = 1 << 7,
    ScaleGrad = 1 << 8,
    Permute = 1 << 9,
    ArgmaxRows = 1 << 10,
    TopkRows = 1 << 11,
    EmbeddingForward = 1 << 12,
    EmbeddingBackward = 1 << 13,
    LinearForward = 1 << 14,
    LinearBackward = 1 << 15,
    RmsNormForward = 1 << 16,
    RmsNormBackward = 1 << 17,
    RopeHalfSplitForward = 1 << 18,
    RopeHalfSplitBackward = 1 << 19,
    RmsQkNormForward = 1 << 20,
    RmsQkNormBackward = 1 << 21,
    CausalSdpaForward = 1 << 22,
    CausalSdpaBackward = 1 << 23,
    CachedAttentionForward = 1 << 24,
    PerHeadSigmoidGateForward = 1 << 25,
    PerHeadSigmoidGateBackward = 1 << 26,
    ValueResidualBlendForward = 1 << 27,
    ValueResidualBlendBackward = 1 << 28,
    CrossEntropyForward = 1 << 29,
    CrossEntropyBackward = 1 << 30,
    Optimizer = 1 << 31,
}

impl FaultOp {
    /// Return the canonical `OjasError::NonFinite` op name for the lowest set bit in `mask`.
    pub fn first_op_name(mask: u32) -> Option<&'static str> {
        if mask == 0 {
            return None;
        }
        let bit = 1u32 << mask.trailing_zeros();
        Some(match bit {
            x if x == Self::SiluForward as u32 => "silu_forward",
            x if x == Self::SiluBackward as u32 => "silu_backward",
            x if x == Self::MulForward as u32 => "mul_forward",
            x if x == Self::MulBackward as u32 => "mul_backward",
            x if x == Self::ResidualAddForward as u32 => "residual_add_forward",
            x if x == Self::ResidualAddBackward as u32 => "residual_add_backward",
            x if x == Self::ClipGradNorm as u32 => "clip_grad_norm",
            x if x == Self::AccumulateGrad as u32 => "accumulate_grad",
            x if x == Self::ScaleGrad as u32 => "scale_grad",
            x if x == Self::Permute as u32 => "permute",
            x if x == Self::ArgmaxRows as u32 => "argmax_rows",
            x if x == Self::TopkRows as u32 => "topk_rows",
            x if x == Self::EmbeddingForward as u32 => "embedding_forward",
            x if x == Self::EmbeddingBackward as u32 => "embedding_backward",
            x if x == Self::LinearForward as u32 => "linear_forward",
            x if x == Self::LinearBackward as u32 => "linear_backward",
            x if x == Self::RmsNormForward as u32 => "rms_norm_forward",
            x if x == Self::RmsNormBackward as u32 => "rms_norm_backward",
            x if x == Self::RopeHalfSplitForward as u32 => "rope_half_split_forward",
            x if x == Self::RopeHalfSplitBackward as u32 => "rope_half_split_backward",
            x if x == Self::RmsQkNormForward as u32 => "rms_qk_norm_forward",
            x if x == Self::RmsQkNormBackward as u32 => "rms_qk_norm_backward",
            x if x == Self::CausalSdpaForward as u32 => "causal_sdpa_forward",
            x if x == Self::CausalSdpaBackward as u32 => "causal_sdpa_backward",
            x if x == Self::CachedAttentionForward as u32 => "cached_attention_forward",
            x if x == Self::PerHeadSigmoidGateForward as u32 => "per_head_sigmoid_gate_forward",
            x if x == Self::PerHeadSigmoidGateBackward as u32 => "per_head_sigmoid_gate_backward",
            x if x == Self::ValueResidualBlendForward as u32 => "value_residual_blend_forward",
            x if x == Self::ValueResidualBlendBackward as u32 => "value_residual_blend_backward",
            x if x == Self::CrossEntropyForward as u32 => "cross_entropy_mean_forward",
            x if x == Self::CrossEntropyBackward as u32 => "cross_entropy_mean_backward",
            _ => "optimizer_step",
        })
    }
}

/// Every kernel entry point compiled into the HIP module.
pub const HIP_KERNEL_NAMES: &[&str] = &[
    "ojas_check_finite",
    "ojas_silu_forward",
    "ojas_silu_backward",
    "ojas_mul_forward",
    "ojas_mul_backward",
    "ojas_residual_add_forward",
    "ojas_accumulate_grad",
    "ojas_scale_grad",
    "ojas_grad_norm_sq",
    "ojas_permute",
    "ojas_argmax_rows",
    "ojas_topk_rows",
    "ojas_embedding_forward",
    "ojas_embedding_backward",
    "ojas_rms_norm_forward",
    "ojas_rms_norm_backward_x",
    "ojas_rms_norm_backward_w",
    "ojas_rms_qk_norm_forward",
    "ojas_rms_qk_norm_backward",
    "ojas_rope_half_split_forward",
    "ojas_rope_half_split_backward",
    "ojas_causal_sdpa_forward",
    "ojas_causal_sdpa_backward",
    "ojas_cached_attention_forward",
    "ojas_kv_cache_write",
    "ojas_per_head_sigmoid_gate_forward",
    "ojas_per_head_sigmoid_gate_backward",
    "ojas_value_residual_blend_forward",
    "ojas_value_residual_blend_backward_v",
    "ojas_value_residual_blend_backward_lambda",
    "ojas_cross_entropy_mean_forward",
    "ojas_cross_entropy_mean_backward",
    "ojas_adamw_check_finite",
    "ojas_adamw_apply",
    "ojas_muon_momentum_update",
    "ojas_muon_ns5_poly",
    "ojas_muon_apply",
];

/// Complete HIP C++ kernel source compiled by `hipRTC` on ROCm.
pub const HIP_KERNEL_SOURCE: &str = r#"
static __device__ inline bool ojas_is_finite(float x) {
    return !isnan(x) && !isinf(x);
}

static __device__ inline void ojas_flag(unsigned int* fault_word, unsigned int bit) {
    atomicOr(fault_word, bit);
}

extern "C" __global__ void ojas_check_finite(
    const float* x,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (!ojas_is_finite(x[i])) {
            ojas_flag(fault_word, fault_bit);
        }
    }
}

extern "C" __global__ void ojas_silu_forward(
    const float* x,
    float* out,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float s = 1.0f / (1.0f + expf(-v));
        float y = v * s;
        if (!ojas_is_finite(v) || !ojas_is_finite(y)) {
            ojas_flag(fault_word, fault_bit);
        }
        out[i] = y;
    }
}

extern "C" __global__ void ojas_silu_backward(
    const float* x,
    const float* dy,
    float* dx,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float g = dy[i];
        float s = 1.0f / (1.0f + expf(-v));
        float d = g * s * (1.0f + v * (1.0f - s));
        if (!ojas_is_finite(v) || !ojas_is_finite(g) || !ojas_is_finite(d)) {
            ojas_flag(fault_word, fault_bit);
        }
        dx[i] = d;
    }
}

extern "C" __global__ void ojas_mul_forward(
    const float* a,
    const float* b,
    float* out,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float av = a[i];
        float bv = b[i];
        float y = av * bv;
        if (!ojas_is_finite(av) || !ojas_is_finite(bv) || !ojas_is_finite(y)) {
            ojas_flag(fault_word, fault_bit);
        }
        out[i] = y;
    }
}

extern "C" __global__ void ojas_mul_backward(
    const float* a,
    const float* b,
    const float* dy,
    float* da,
    float* db,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float av = a[i];
        float bv = b[i];
        float g = dy[i];
        float ga = g * bv;
        float gb = g * av;
        if (!ojas_is_finite(av) || !ojas_is_finite(bv) || !ojas_is_finite(g)
            || !ojas_is_finite(ga) || !ojas_is_finite(gb)) {
            ojas_flag(fault_word, fault_bit);
        }
        da[i] = ga;
        db[i] = gb;
    }
}

extern "C" __global__ void ojas_residual_add_forward(
    const float* x,
    const float* y,
    float* out,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xv = x[i];
        float yv = y[i];
        float s = xv + yv;
        if (!ojas_is_finite(xv) || !ojas_is_finite(yv) || !ojas_is_finite(s)) {
            ojas_flag(fault_word, fault_bit);
        }
        out[i] = s;
    }
}

extern "C" __global__ void ojas_accumulate_grad(
    float* acc,
    const float* grad,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = acc[i];
        float g = grad[i];
        float s = a + g;
        if (!ojas_is_finite(a) || !ojas_is_finite(g) || !ojas_is_finite(s)) {
            ojas_flag(fault_word, fault_bit);
        }
        acc[i] = s;
    }
}

extern "C" __global__ void ojas_scale_grad(
    float* grad,
    float scale,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = grad[i];
        float y = g * scale;
        if (!ojas_is_finite(g) || !ojas_is_finite(scale) || !ojas_is_finite(y)) {
            ojas_flag(fault_word, fault_bit);
        }
        grad[i] = y;
    }
}

extern "C" __global__ void ojas_grad_norm_sq(
    const float* x,
    float* partial_sums,
    unsigned int n,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    __shared__ float smem[256];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + tid;
    float v = 0.0f;
    if (i < n) {
        float xi = x[i];
        if (!ojas_is_finite(xi)) {
            ojas_flag(fault_word, fault_bit);
        }
        v = xi * xi;
    }
    smem[tid] = v;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial_sums[blockIdx.x] = smem[0];
    }
}

extern "C" __global__ void ojas_permute(
    const float* src,
    float* dst,
    const unsigned int* out_strides,
    const unsigned int* mapped_in_strides,
    unsigned int rank,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned int rem = i;
        unsigned int src_idx = 0;
        for (unsigned int d = 0; d < rank; ++d) {
            unsigned int coord = rem / out_strides[d];
            rem -= coord * out_strides[d];
            src_idx += coord * mapped_in_strides[d];
        }
        dst[i] = src[src_idx];
    }
}

// Native BackendInt::argmax_rows: one block per row, tie-break to lowest column.
extern "C" __global__ void ojas_argmax_rows(
    const float* x,
    unsigned int* out_ids,
    unsigned int rows,
    unsigned int cols,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    __shared__ float s_val[256];
    __shared__ unsigned int s_idx[256];
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    const float* r = x + (unsigned long long)row * cols;

    float best_v = -3.402823466e+38f;
    unsigned int best_i = cols;
    for (unsigned int c = tid; c < cols; c += blockDim.x) {
        float v = r[c];
        if (!ojas_is_finite(v)) {
            ojas_flag(fault_word, fault_bit);
        }
        if (best_i == cols || v > best_v || (v == best_v && c < best_i)) {
            best_v = v;
            best_i = c;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            unsigned int oi = s_idx[tid + stride];
            float ov = s_val[tid + stride];
            unsigned int ci = s_idx[tid];
            float cv = s_val[tid];
            if (oi != cols && (ci == cols || ov > cv || (ov == cv && oi < ci))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_ids[row] = s_idx[0];
    }
}

// Native BackendInt::topk_rows: one block per row, k <= 1024 rounds.
// Value descending (+0.0 == -0.0, -inf allowed), ties to lowest column.
extern "C" __global__ void ojas_topk_rows(
    const float* x,
    float* out_vals,
    unsigned int* out_ids,
    unsigned int rows,
    unsigned int cols,
    unsigned int k,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    __shared__ float s_val[256];
    __shared__ unsigned int s_idx[256];
    __shared__ float prev_val;
    __shared__ unsigned int prev_idx;

    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    const float* r = x + (unsigned long long)row * cols;
    float* ov_row = out_vals + (unsigned long long)row * k;
    unsigned int* oi_row = out_ids + (unsigned long long)row * k;

    for (unsigned int c = tid; c < cols; c += blockDim.x) {
        float v = r[c];
        if (isnan(v) || (isinf(v) && v > 0.0f)) {
            ojas_flag(fault_word, fault_bit);
        }
    }
    __syncthreads();

    for (unsigned int round = 0; round < k; ++round) {
        float best_v = -INFINITY;
        unsigned int best_i = cols;
        for (unsigned int c = tid; c < cols; c += blockDim.x) {
            float v = r[c];
            if (v == 0.0f) v = 0.0f; // normalize -0.0 to +0.0 for tie-breaking
            if (round > 0) {
                float pv = prev_val;
                if (v > pv || (v == pv && c <= prev_idx)) {
                    continue;
                }
            }
            if (best_i == cols || v > best_v || (v == best_v && c < best_i)) {
                best_v = v;
                best_i = c;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();

        for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                unsigned int oi = s_idx[tid + stride];
                float ov = s_val[tid + stride];
                unsigned int ci = s_idx[tid];
                float cv = s_val[tid];
                if (oi != cols && (ci == cols || ov > cv || (ov == cv && oi < ci))) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            prev_val = s_val[0];
            prev_idx = s_idx[0];
            ov_row[round] = r[prev_idx];
            oi_row[round] = prev_idx;
        }
        __syncthreads();
    }
}

extern "C" __global__ void ojas_embedding_forward(
    const float* table,
    const unsigned int* ids,
    float* out,
    unsigned int n_tokens,
    unsigned int dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = n_tokens * dim;
    if (idx < total) {
        unsigned int t = idx / dim;
        unsigned int d = idx % dim;
        unsigned int tok = ids[t];
        float v = table[(unsigned long long)tok * dim + d];
        if (!ojas_is_finite(v)) {
            ojas_flag(fault_word, fault_bit);
        }
        out[idx] = v;
    }
}

// Deterministic gather over vocabulary rows: one thread per (vocab_row, dim).
extern "C" __global__ void ojas_embedding_backward(
    const unsigned int* ids,
    const float* grad_out,
    float* grad_table,
    unsigned int vocab,
    unsigned int n_tokens,
    unsigned int dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = vocab * dim;
    if (idx < total) {
        unsigned int v_row = idx / dim;
        unsigned int d = idx % dim;
        float acc = 0.0f;
        for (unsigned int t = 0; t < n_tokens; ++t) {
            if (ids[t] == v_row) {
                float g = grad_out[(unsigned long long)t * dim + d];
                if (!ojas_is_finite(g)) {
                    ojas_flag(fault_word, fault_bit);
                }
                acc += g;
            }
        }
        if (!ojas_is_finite(acc)) {
            ojas_flag(fault_word, fault_bit);
        }
        grad_table[idx] = acc;
    }
}

extern "C" __global__ void ojas_rms_norm_forward(
    const float* x,
    const float* weight,
    float* out,
    unsigned int rows,
    unsigned int dim,
    float eps,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    __shared__ float smem[256];
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    const float* xr = x + (unsigned long long)row * dim;
    float* yr = out + (unsigned long long)row * dim;

    float sum_sq = 0.0f;
    for (unsigned int d = tid; d < dim; d += blockDim.x) {
        float v = xr[d];
        if (!ojas_is_finite(v)) ojas_flag(fault_word, fault_bit);
        sum_sq += v * v;
    }
    smem[tid] = sum_sq;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)dim + eps);
    for (unsigned int d = tid; d < dim; d += blockDim.x) {
        float w = weight[d];
        float y = xr[d] * inv_rms * w;
        if (!ojas_is_finite(w) || !ojas_is_finite(y)) ojas_flag(fault_word, fault_bit);
        yr[d] = y;
    }
}

extern "C" __global__ void ojas_rms_norm_backward_x(
    const float* x,
    const float* weight,
    const float* dy,
    float* dx,
    unsigned int rows,
    unsigned int dim,
    float eps,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    __shared__ float s_sq[256];
    __shared__ float s_dot[256];
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    const float* xr = x + (unsigned long long)row * dim;
    const float* gyr = dy + (unsigned long long)row * dim;
    float* dxr = dx + (unsigned long long)row * dim;

    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (unsigned int d = tid; d < dim; d += blockDim.x) {
        float xv = xr[d];
        float gv = gyr[d];
        float wv = weight[d];
        if (!ojas_is_finite(xv) || !ojas_is_finite(gv) || !ojas_is_finite(wv)) {
            ojas_flag(fault_word, fault_bit);
        }
        sum_sq += xv * xv;
        dot += gv * wv * xv;
    }
    s_sq[tid] = sum_sq;
    s_dot[tid] = dot;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sq[tid] += s_sq[tid + s];
            s_dot[tid] += s_dot[tid + s];
        }
        __syncthreads();
    }
    float mean_sq = s_sq[0] / (float)dim + eps;
    float inv_rms = rsqrtf(mean_sq);
    float coeff = s_dot[0] / ((float)dim * mean_sq);
    for (unsigned int d = tid; d < dim; d += blockDim.x) {
        float v = inv_rms * (gyr[d] * weight[d] - xr[d] * coeff);
        if (!ojas_is_finite(v)) ojas_flag(fault_word, fault_bit);
        dxr[d] = v;
    }
}

extern "C" __global__ void ojas_rms_norm_backward_w(
    const float* x,
    const float* dy,
    float* dw,
    unsigned int rows,
    unsigned int dim,
    float eps,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float acc = 0.0f;
    for (unsigned int r = 0; r < rows; ++r) {
        const float* xr = x + (unsigned long long)r * dim;
        float sum_sq = 0.0f;
        for (unsigned int c = 0; c < dim; ++c) {
            sum_sq += xr[c] * xr[c];
        }
        float inv_rms = rsqrtf(sum_sq / (float)dim + eps);
        acc += dy[(unsigned long long)r * dim + d] * xr[d] * inv_rms;
    }
    if (!ojas_is_finite(acc)) ojas_flag(fault_word, fault_bit);
    dw[d] = acc;
}

extern "C" __global__ void ojas_rms_qk_norm_forward(
    const float* x,
    float* out,
    unsigned int rows,
    unsigned int head_dim,
    float eps,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    __shared__ float smem[256];
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    const float* xr = x + (unsigned long long)row * head_dim;
    float* yr = out + (unsigned long long)row * head_dim;

    float sum_sq = 0.0f;
    for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
        float v = xr[d];
        if (!ojas_is_finite(v)) ojas_flag(fault_word, fault_bit);
        sum_sq += v * v;
    }
    smem[tid] = sum_sq;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)head_dim + eps);
    for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
        float y = xr[d] * inv_rms;
        if (!ojas_is_finite(y)) ojas_flag(fault_word, fault_bit);
        yr[d] = y;
    }
}

extern "C" __global__ void ojas_rms_qk_norm_backward(
    const float* x,
    const float* dy,
    float* dx,
    unsigned int rows,
    unsigned int head_dim,
    float eps,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    __shared__ float s_sq[256];
    __shared__ float s_dot[256];
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    const float* xr = x + (unsigned long long)row * head_dim;
    const float* gyr = dy + (unsigned long long)row * head_dim;
    float* dxr = dx + (unsigned long long)row * head_dim;

    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
        float xv = xr[d];
        float gv = gyr[d];
        if (!ojas_is_finite(xv) || !ojas_is_finite(gv)) ojas_flag(fault_word, fault_bit);
        sum_sq += xv * xv;
        dot += gv * xv;
    }
    s_sq[tid] = sum_sq;
    s_dot[tid] = dot;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sq[tid] += s_sq[tid + s];
            s_dot[tid] += s_dot[tid + s];
        }
        __syncthreads();
    }
    float mean_sq = s_sq[0] / (float)head_dim + eps;
    float inv_rms = rsqrtf(mean_sq);
    float coeff = s_dot[0] / ((float)head_dim * mean_sq);
    for (unsigned int d = tid; d < head_dim; d += blockDim.x) {
        float v = inv_rms * (gyr[d] - xr[d] * coeff);
        if (!ojas_is_finite(v)) ojas_flag(fault_word, fault_bit);
        dxr[d] = v;
    }
}

extern "C" __global__ void ojas_rope_half_split_forward(
    const float* x,
    const float* cos_tbl,
    const float* sin_tbl,
    float* out,
    unsigned int bh,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int half = head_dim / 2;
    unsigned int total = bh * seq_len * half;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        unsigned int d = idx % half;
        unsigned int tmp = idx / half;
        unsigned int t = tmp % seq_len;
        unsigned int h = tmp / seq_len;
        unsigned long long base = ((unsigned long long)h * seq_len + t) * head_dim;
        float x0 = x[base + d];
        float x1 = x[base + d + half];
        float c = cos_tbl[(unsigned long long)t * half + d];
        float s = sin_tbl[(unsigned long long)t * half + d];
        float y0 = x0 * c - x1 * s;
        float y1 = x0 * s + x1 * c;
        if (!ojas_is_finite(x0) || !ojas_is_finite(x1) || !ojas_is_finite(c) || !ojas_is_finite(s)
            || !ojas_is_finite(y0) || !ojas_is_finite(y1)) {
            ojas_flag(fault_word, fault_bit);
        }
        out[base + d] = y0;
        out[base + d + half] = y1;
    }
}

extern "C" __global__ void ojas_rope_half_split_backward(
    const float* dy,
    const float* cos_tbl,
    const float* sin_tbl,
    float* dx,
    unsigned int bh,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int half = head_dim / 2;
    unsigned int total = bh * seq_len * half;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        unsigned int d = idx % half;
        unsigned int tmp = idx / half;
        unsigned int t = tmp % seq_len;
        unsigned int h = tmp / seq_len;
        unsigned long long base = ((unsigned long long)h * seq_len + t) * head_dim;
        float g0 = dy[base + d];
        float g1 = dy[base + d + half];
        float c = cos_tbl[(unsigned long long)t * half + d];
        float s = sin_tbl[(unsigned long long)t * half + d];
        float d0 = g0 * c + g1 * s;
        float d1 = -g0 * s + g1 * c;
        if (!ojas_is_finite(g0) || !ojas_is_finite(g1) || !ojas_is_finite(c) || !ojas_is_finite(s)
            || !ojas_is_finite(d0) || !ojas_is_finite(d1)) {
            ojas_flag(fault_word, fault_bit);
        }
        dx[base + d] = d0;
        dx[base + d + half] = d1;
    }
}

extern "C" __global__ void ojas_causal_sdpa_forward(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse,
    unsigned int b,
    unsigned int n_head,
    unsigned int n_kv_head,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int window,
    float scale,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_rows = b * n_head * seq_len;
    if (row_idx >= total_rows) return;

    unsigned int t = row_idx % seq_len;
    unsigned int tmp = row_idx / seq_len;
    unsigned int h = tmp % n_head;
    unsigned int bi = tmp / n_head;
    unsigned int group = n_head / n_kv_head;
    unsigned int kvh = h / group;

    const float* qr = q + ((unsigned long long)(bi * n_head + h) * seq_len + t) * head_dim;
    const float* kb = k + (unsigned long long)(bi * n_kv_head + kvh) * seq_len * head_dim;
    const float* vb = v + (unsigned long long)(bi * n_kv_head + kvh) * seq_len * head_dim;
    float* orow = out + ((unsigned long long)(bi * n_head + h) * seq_len + t) * head_dim;

    unsigned int start = 0;
    if (window > 0 && t + 1 > window) {
        start = t + 1 - window;
    }

    float max_score = -3.402823466e+38f;
    for (unsigned int j = start; j <= t; ++j) {
        const float* kr = kb + (unsigned long long)j * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qr[d] * kr[d];
        }
        float sc = dot * scale;
        if (!ojas_is_finite(sc)) ojas_flag(fault_word, fault_bit);
        if (sc > max_score) max_score = sc;
    }

    float sum_exp = 0.0f;
    for (unsigned int d = 0; d < head_dim; ++d) {
        orow[d] = 0.0f;
    }
    for (unsigned int j = start; j <= t; ++j) {
        const float* kr = kb + (unsigned long long)j * head_dim;
        const float* vr = vb + (unsigned long long)j * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qr[d] * kr[d];
        }
        float w = expf(dot * scale - max_score);
        sum_exp += w;
        for (unsigned int d = 0; d < head_dim; ++d) {
            orow[d] += w * vr[d];
        }
    }
    float inv_sum = 1.0f / sum_exp;
    for (unsigned int d = 0; d < head_dim; ++d) {
        float y = orow[d] * inv_sum;
        if (!ojas_is_finite(y)) ojas_flag(fault_word, fault_bit);
        orow[d] = y;
    }
    lse[row_idx] = max_score + logf(sum_exp);
}

extern "C" __global__ void ojas_causal_sdpa_backward(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* lse,
    const float* dout,
    float* dq,
    float* dk,
    float* dv,
    unsigned int b,
    unsigned int n_head,
    unsigned int n_kv_head,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int window,
    float scale,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_rows = b * n_head * seq_len;
    if (row_idx >= total_rows) return;

    unsigned int t = row_idx % seq_len;
    unsigned int tmp = row_idx / seq_len;
    unsigned int h = tmp % n_head;
    unsigned int bi = tmp / n_head;
    unsigned int group = n_head / n_kv_head;
    unsigned int kvh = h / group;

    unsigned long long q_off = ((unsigned long long)(bi * n_head + h) * seq_len + t) * head_dim;
    const float* qr = q + q_off;
    const float* orow = out + q_off;
    const float* dorow = dout + q_off;
    float* dqr = dq + q_off;

    unsigned long long kv_base = (unsigned long long)(bi * n_kv_head + kvh) * seq_len * head_dim;
    const float* kb = k + kv_base;
    const float* vb = v + kv_base;
    float* dkb = dk + kv_base;
    float* dvb = dv + kv_base;

    float lse_t = lse[row_idx];
    float d_val = 0.0f;
    for (unsigned int d = 0; d < head_dim; ++d) {
        d_val += dorow[d] * orow[d];
        dqr[d] = 0.0f;
    }

    unsigned int start = 0;
    if (window > 0 && t + 1 > window) {
        start = t + 1 - window;
    }

    for (unsigned int j = start; j <= t; ++j) {
        const float* kr = kb + (unsigned long long)j * head_dim;
        const float* vr = vb + (unsigned long long)j * head_dim;
        float dot = 0.0f;
        float dp = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qr[d] * kr[d];
            dp += dorow[d] * vr[d];
        }
        float p = expf(dot * scale - lse_t);
        float ds = p * (dp - d_val) * scale;
        if (!ojas_is_finite(p) || !ojas_is_finite(ds)) ojas_flag(fault_word, fault_bit);
        for (unsigned int d = 0; d < head_dim; ++d) {
            dqr[d] += ds * kr[d];
            atomicAdd(&dkb[(unsigned long long)j * head_dim + d], ds * qr[d]);
            atomicAdd(&dvb[(unsigned long long)j * head_dim + d], p * dorow[d]);
        }
    }
}

extern "C" __global__ void ojas_cached_attention_forward(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    unsigned int b,
    unsigned int n_head,
    unsigned int n_kv_head,
    unsigned int q_len,
    unsigned int kv_len,
    unsigned int kv_cap,
    unsigned int head_dim,
    unsigned int pos,
    unsigned int window,
    float scale,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_rows = b * n_head * q_len;
    if (row_idx >= total_rows) return;

    unsigned int qt = row_idx % q_len;
    unsigned int tmp = row_idx / q_len;
    unsigned int h = tmp % n_head;
    unsigned int bi = tmp / n_head;
    unsigned int group = n_head / n_kv_head;
    unsigned int kvh = h / group;

    unsigned int abs_pos = pos + qt;
    unsigned int end_j = (abs_pos + 1 < kv_len) ? (abs_pos + 1) : kv_len;
    unsigned int start_j = 0;
    if (window > 0 && abs_pos + 1 > window) {
        start_j = abs_pos + 1 - window;
    }

    const float* qr = q + ((unsigned long long)(bi * n_head + h) * q_len + qt) * head_dim;
    const float* kb = k_cache + (unsigned long long)(bi * n_kv_head + kvh) * kv_cap * head_dim;
    const float* vb = v_cache + (unsigned long long)(bi * n_kv_head + kvh) * kv_cap * head_dim;
    float* orow = out + ((unsigned long long)(bi * n_head + h) * q_len + qt) * head_dim;

    float max_score = -3.402823466e+38f;
    for (unsigned int j = start_j; j < end_j; ++j) {
        const float* kr = kb + (unsigned long long)j * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) dot += qr[d] * kr[d];
        float sc = dot * scale;
        if (!ojas_is_finite(sc)) ojas_flag(fault_word, fault_bit);
        if (sc > max_score) max_score = sc;
    }

    float sum_exp = 0.0f;
    for (unsigned int d = 0; d < head_dim; ++d) orow[d] = 0.0f;
    for (unsigned int j = start_j; j < end_j; ++j) {
        const float* kr = kb + (unsigned long long)j * head_dim;
        const float* vr = vb + (unsigned long long)j * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) dot += qr[d] * kr[d];
        float w = expf(dot * scale - max_score);
        sum_exp += w;
        for (unsigned int d = 0; d < head_dim; ++d) orow[d] += w * vr[d];
    }
    float inv_sum = 1.0f / sum_exp;
    for (unsigned int d = 0; d < head_dim; ++d) {
        float y = orow[d] * inv_sum;
        if (!ojas_is_finite(y)) ojas_flag(fault_word, fault_bit);
        orow[d] = y;
    }
}

extern "C" __global__ void ojas_kv_cache_write(
    float* cache,
    const float* src,
    unsigned int b_kv,
    unsigned int cap,
    unsigned int src_len,
    unsigned int head_dim,
    unsigned int at
) {
    unsigned int total = b_kv * src_len * head_dim;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        unsigned int d = idx % head_dim;
        unsigned int tmp = idx / head_dim;
        unsigned int s = tmp % src_len;
        unsigned int h = tmp / src_len;
        unsigned long long dst_off = ((unsigned long long)h * cap + (at + s)) * head_dim + d;
        cache[dst_off] = src[idx];
    }
}

extern "C" __global__ void ojas_per_head_sigmoid_gate_forward(
    const float* gate_logits,
    const float* attn_out,
    float* out,
    unsigned int b,
    unsigned int seq_len,
    unsigned int n_head,
    unsigned int head_dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int total = b * seq_len * n_head * head_dim;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        unsigned int g_idx = idx / head_dim;
        float gl = gate_logits[g_idx];
        float g = 1.0f / (1.0f + expf(-gl));
        float a = attn_out[idx];
        float y = a * g;
        if (!ojas_is_finite(gl) || !ojas_is_finite(a) || !ojas_is_finite(y)) {
            ojas_flag(fault_word, fault_bit);
        }
        out[idx] = y;
    }
}

extern "C" __global__ void ojas_per_head_sigmoid_gate_backward(
    const float* gate_logits,
    const float* attn_out,
    const float* dout,
    float* d_attn,
    float* d_gate_logits,
    unsigned int b,
    unsigned int seq_len,
    unsigned int n_head,
    unsigned int head_dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_g = b * seq_len * n_head;
    if (g_idx >= total_g) return;
    float gl = gate_logits[g_idx];
    float g = 1.0f / (1.0f + expf(-gl));
    float dg_acc = 0.0f;
    unsigned long long base = (unsigned long long)g_idx * head_dim;
    for (unsigned int d = 0; d < head_dim; ++d) {
        float a = attn_out[base + d];
        float dy = dout[base + d];
        float da = dy * g;
        if (!ojas_is_finite(a) || !ojas_is_finite(dy) || !ojas_is_finite(da)) {
            ojas_flag(fault_word, fault_bit);
        }
        d_attn[base + d] = da;
        dg_acc += dy * a;
    }
    float dgl = dg_acc * g * (1.0f - g);
    if (!ojas_is_finite(dgl)) ojas_flag(fault_word, fault_bit);
    d_gate_logits[g_idx] = dgl;
}

extern "C" __global__ void ojas_value_residual_blend_forward(
    const float* v,
    const float* v0,
    const float* lambda,
    float* out,
    unsigned int b,
    unsigned int n_kv_head,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int total = b * n_kv_head * seq_len * head_dim;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        unsigned int tmp = idx / (seq_len * head_dim);
        unsigned int h = tmp % n_kv_head;
        float lam = lambda[h];
        float vv = v[idx];
        float v0v = v0[idx];
        float y = (1.0f - lam) * vv + lam * v0v;
        if (!ojas_is_finite(lam) || !ojas_is_finite(vv) || !ojas_is_finite(v0v) || !ojas_is_finite(y)) {
            ojas_flag(fault_word, fault_bit);
        }
        out[idx] = y;
    }
}

extern "C" __global__ void ojas_value_residual_blend_backward_v(
    const float* lambda,
    const float* dout,
    float* dv,
    float* dv0,
    unsigned int b,
    unsigned int n_kv_head,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int total = b * n_kv_head * seq_len * head_dim;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        unsigned int tmp = idx / (seq_len * head_dim);
        unsigned int h = tmp % n_kv_head;
        float lam = lambda[h];
        float g = dout[idx];
        float gv = (1.0f - lam) * g;
        float gv0 = lam * g;
        if (!ojas_is_finite(lam) || !ojas_is_finite(g) || !ojas_is_finite(gv) || !ojas_is_finite(gv0)) {
            ojas_flag(fault_word, fault_bit);
        }
        dv[idx] = gv;
        dv0[idx] = gv0;
    }
}

extern "C" __global__ void ojas_value_residual_blend_backward_lambda(
    const float* v,
    const float* v0,
    const float* dout,
    float* dlambda,
    unsigned int b,
    unsigned int n_kv_head,
    unsigned int seq_len,
    unsigned int head_dim,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n_kv_head) return;
    double acc = 0.0;
    unsigned long long span = (unsigned long long)seq_len * head_dim;
    for (unsigned int bi = 0; bi < b; ++bi) {
        unsigned long long base = (unsigned long long)(bi * n_kv_head + h) * span;
        for (unsigned long long k = 0; k < span; ++k) {
            float g = dout[base + k];
            float diff = v0[base + k] - v[base + k];
            acc += (double)g * (double)diff;
        }
    }
    float res = (float)acc;
    if (!ojas_is_finite(res)) ojas_flag(fault_word, fault_bit);
    dlambda[h] = res;
}

extern "C" __global__ void ojas_cross_entropy_mean_forward(
    const float* logits,
    const unsigned int* targets,
    float* row_losses,
    unsigned int rows,
    unsigned int vocab,
    unsigned int ignore_index,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned int tgt = targets[row];
    if (tgt == ignore_index) {
        row_losses[row] = 0.0f;
        return;
    }
    const float* r = logits + (unsigned long long)row * vocab;
    float max_v = -3.402823466e+38f;
    for (unsigned int c = 0; c < vocab; ++c) {
        float v = r[c];
        if (!ojas_is_finite(v)) ojas_flag(fault_word, fault_bit);
        if (v > max_v) max_v = v;
    }
    float sum_exp = 0.0f;
    for (unsigned int c = 0; c < vocab; ++c) {
        sum_exp += expf(r[c] - max_v);
    }
    float loss = (max_v + logf(sum_exp)) - r[tgt];
    if (!ojas_is_finite(loss)) ojas_flag(fault_word, fault_bit);
    row_losses[row] = loss;
}

extern "C" __global__ void ojas_cross_entropy_mean_backward(
    const float* logits,
    const unsigned int* targets,
    float* dlogits,
    unsigned int rows,
    unsigned int vocab,
    unsigned int ignore_index,
    float inv_valid,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned int tgt = targets[row];
    const float* r = logits + (unsigned long long)row * vocab;
    float* dr = dlogits + (unsigned long long)row * vocab;
    if (tgt == ignore_index) {
        for (unsigned int c = 0; c < vocab; ++c) dr[c] = 0.0f;
        return;
    }
    float max_v = -3.402823466e+38f;
    for (unsigned int c = 0; c < vocab; ++c) {
        float v = r[c];
        if (!ojas_is_finite(v)) ojas_flag(fault_word, fault_bit);
        if (v > max_v) max_v = v;
    }
    float sum_exp = 0.0f;
    for (unsigned int c = 0; c < vocab; ++c) {
        sum_exp += expf(r[c] - max_v);
    }
    float inv_sum = 1.0f / sum_exp;
    for (unsigned int c = 0; c < vocab; ++c) {
        float p = expf(r[c] - max_v) * inv_sum;
        float g = (p - (c == tgt ? 1.0f : 0.0f)) * inv_valid;
        if (!ojas_is_finite(g)) ojas_flag(fault_word, fault_bit);
        dr[c] = g;
    }
}

extern "C" __global__ void ojas_adamw_check_finite(
    const float* param,
    const float* grad,
    const float* m,
    const float* v,
    unsigned int n,
    unsigned int* step_fault
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (!ojas_is_finite(param[i]) || !ojas_is_finite(grad[i])
            || !ojas_is_finite(m[i]) || !ojas_is_finite(v[i])) {
            atomicOr(step_fault, 1u);
        }
    }
}

extern "C" __global__ void ojas_adamw_apply(
    float* param,
    const float* grad,
    float* m,
    float* v,
    unsigned int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_bc2,
    const unsigned int* step_fault,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (*step_fault != 0u) {
        ojas_flag(fault_word, fault_bit);
        return;
    }
    float p = param[i];
    float g = grad[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    float new_p = p * (1.0f - lr * weight_decay) - lr * (m_hat / (sqrtf(v_hat) + eps));
    if (!ojas_is_finite(mi) || !ojas_is_finite(vi) || !ojas_is_finite(new_p)) {
        ojas_flag(fault_word, fault_bit);
        return;
    }
    m[i] = mi;
    v[i] = vi;
    param[i] = new_p;
}

extern "C" __global__ void ojas_muon_momentum_update(
    float* momentum,
    const float* grad,
    float* x_out,
    unsigned int n,
    float beta,
    int nesterov,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = grad[i];
        float m = beta * momentum[i] + g;
        float x = nesterov ? (g + beta * m) : m;
        if (!ojas_is_finite(g) || !ojas_is_finite(m) || !ojas_is_finite(x)) {
            ojas_flag(fault_word, fault_bit);
        }
        momentum[i] = m;
        x_out[i] = x;
    }
}

// Compute B = b * A + c * A2 (elementwise on [r, r])
extern "C" __global__ void ojas_muon_ns5_poly(
    const float* a_mat,
    const float* a2_mat,
    float* b_mat,
    unsigned int n,
    float coeff_b,
    float coeff_c
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        b_mat[i] = coeff_b * a_mat[i] + coeff_c * a2_mat[i];
    }
}

extern "C" __global__ void ojas_muon_apply(
    float* param,
    const float* ortho,
    unsigned int n,
    float lr,
    float weight_decay,
    unsigned int* fault_word,
    unsigned int fault_bit
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float p = param[i];
        float o = ortho[i];
        float new_p = p * (1.0f - lr * weight_decay) - lr * o;
        if (!ojas_is_finite(o) || !ojas_is_finite(new_p)) {
            ojas_flag(fault_word, fault_bit);
            return;
        }
        param[i] = new_p;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_named_kernel_is_defined_in_hip_source() {
        for name in HIP_KERNEL_NAMES {
            let decl = format!("__global__ void {name}(");
            assert!(
                HIP_KERNEL_SOURCE.contains(&decl),
                "missing kernel definition for {name}"
            );
        }
    }

    #[test]
    fn grid_1d_computes_ceiling_and_refuses_zero() {
        assert_eq!(grid_1d(0, BLOCK_SIZE), None);
        assert_eq!(grid_1d(10, 0), None);
        assert_eq!(grid_1d(1, 256), Some(1));
        assert_eq!(grid_1d(256, 256), Some(1));
        assert_eq!(grid_1d(257, 256), Some(2));
    }

    #[test]
    fn fault_op_resolves_lowest_bit() {
        assert_eq!(FaultOp::first_op_name(0), None);
        assert_eq!(
            FaultOp::first_op_name(FaultOp::ArgmaxRows as u32),
            Some("argmax_rows")
        );
        assert_eq!(
            FaultOp::first_op_name(FaultOp::TopkRows as u32 | FaultOp::Optimizer as u32),
            Some("topk_rows")
        );
    }

    #[test]
    fn hip_kernel_source_syntax_checks_with_clang_if_present() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        if Command::new("clang++").arg("--version").output().is_err() {
            return;
        }
        let shim = r#"
#include <cmath>
#include <math.h>
#include <cstdint>
#define __device__
#define __global__
#define __shared__ static
struct Dim3 { unsigned int x, y, z; };
static Dim3 blockIdx, threadIdx, blockDim, gridDim;
static inline void __syncthreads() {}
static inline unsigned int atomicOr(unsigned int* p, unsigned int v) { return *p |= v; }
static inline float atomicAdd(float* p, float v) { return *p += v; }
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
using std::isnan;
using std::isinf;
"#;
        let mut child = Command::new("clang++")
            .args(["-fsyntax-only", "-std=c++17", "-Wall", "-x", "c++", "-"])
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn clang++");
        {
            let stdin = child.stdin.as_mut().unwrap();
            stdin.write_all(shim.as_bytes()).unwrap();
            stdin.write_all(HIP_KERNEL_SOURCE.as_bytes()).unwrap();
        }
        let output = child.wait_with_output().expect("wait clang++");
        assert!(
            output.status.success(),
            "HIP C++ kernel syntax check failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
