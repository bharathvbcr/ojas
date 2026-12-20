// Entry points of the general attention backward (`Backend::attention_backward`
// on Metal). The bodies, the mask and the arithmetic are in
// `attn_bwd_tiled.h`, which `ojas_backend.metal`'s causal entry points share.
// `Dr = rowsum(dO ∘ O)` is `ojas_attn_bwd_dr` there.
//
//   ojas_attn_gen_bwd_dq_dDM     dQ
//   ojas_attn_gen_bwd_dkv_dDM    dK and dV
//   ojas_attn_gen_bwd_dbias_dDM  the bias gradient, when it is asked for
//
// DM is the compiled reduction width; the real head dim D <= DM. Buffers 0-7
// are the same for the three: Q, K, V, dO, lse, Dr, bias, key lengths. A
// buffer the call does not read (no bias, no key lengths) is still bound.
#include "attn_bwd_tiled.h"

/* MPP's type matching rejects const element types; nothing here writes Q,
   K, V or dO. */
#define AGB_INPUTS(T)                                                         \
    const_cast<device T *>((device const T *)q),                              \
    const_cast<device T *>((device const T *)k),                              \
    const_cast<device T *>((device const T *)v),                              \
    const_cast<device T *>((device const T *)dout)

#define OJAS_ATTN_GEN_BWD(DM)                                                 \
kernel void ojas_attn_gen_bwd_dq_d##DM(                                       \
    device const void *q [[buffer(0)]], device const void *k [[buffer(1)]],   \
    device const void *v [[buffer(2)]], device const void *dout [[buffer(3)]], \
    device const float *lse [[buffer(4)]], device const float *dvec [[buffer(5)]], \
    device const float *bias [[buffer(6)]], device const uint *lens [[buffer(7)]], \
    device float *dq [[buffer(8)]],                                           \
    constant uint &Tq [[buffer(9)]], constant uint &Tk [[buffer(10)]],        \
    constant uint &D [[buffer(11)]], constant uint &H [[buffer(12)]],         \
    constant uint &rep [[buffer(13)]], constant uint &flags [[buffer(14)]],   \
    constant uint &W [[buffer(15)]], constant uint &R [[buffer(16)]],         \
    constant uint &bias_b [[buffer(17)]], constant uint &bias_h [[buffer(18)]], \
    constant uint &bias_q [[buffer(19)]], constant float &scale [[buffer(20)]], \
    device const uchar *mask [[buffer(21)]],                                  \
    constant uint &mask_b [[buffer(22)]], constant uint &mask_h [[buffer(23)]], \
    constant uint &mask_q [[buffer(24)]],                                     \
    uint2 tgpig [[threadgroup_position_in_grid]],                             \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    threadgroup float S[ATT_BQ * ATT_BK];                                     \
    threadgroup float dP[ATT_BQ * ATT_BK];                                    \
    threadgroup bfloat dS_bf[ATT_BQ * ATT_BK];                                \
    threadgroup float r0[ATT_BQ];                                             \
    threadgroup float r1[ATT_BQ];                                             \
    if (ATTN_BWD_FC_INPUT_DTYPE == 1u) {                                      \
        agb_dq_body<DM, bfloat>(AGB_INPUTS(bfloat), lse, dvec, bias, lens,    \
                                mask, dq, AgbMask{Tq, Tk, W, R, flags}, D, H, \
                                rep, AgbBias{bias_b, bias_h, bias_q},         \
                                AgbMask4d{mask_b, mask_h, mask_q}, scale,     \
                                tgpig, tid, S, dP, dS_bf, r0, r1);            \
    } else {                                                                  \
        agb_dq_body<DM, float>(AGB_INPUTS(float), lse, dvec, bias, lens,      \
                               mask, dq, AgbMask{Tq, Tk, W, R, flags}, D, H,  \
                               rep, AgbBias{bias_b, bias_h, bias_q},          \
                               AgbMask4d{mask_b, mask_h, mask_q}, scale,      \
                               tgpig, tid, S, dP, S, r0, r1);                 \
    }                                                                         \
}                                                                             \
kernel void ojas_attn_gen_bwd_dkv_d##DM(                                      \
    device const void *q [[buffer(0)]], device const void *k [[buffer(1)]],   \
    device const void *v [[buffer(2)]], device const void *dout [[buffer(3)]], \
    device const float *lse [[buffer(4)]], device const float *dvec [[buffer(5)]], \
    device const float *bias [[buffer(6)]], device const uint *lens [[buffer(7)]], \
    device float *dk [[buffer(8)]], device float *dv [[buffer(9)]],           \
    constant uint &Tq [[buffer(10)]], constant uint &Tk [[buffer(11)]],       \
    constant uint &D [[buffer(12)]], constant uint &H [[buffer(13)]],         \
    constant uint &rep [[buffer(14)]], constant uint &flags [[buffer(15)]],   \
    constant uint &W [[buffer(16)]], constant uint &R [[buffer(17)]],         \
    constant uint &bias_b [[buffer(18)]], constant uint &bias_h [[buffer(19)]], \
    constant uint &bias_q [[buffer(20)]], constant float &scale [[buffer(21)]], \
    device const uchar *mask [[buffer(22)]],                                  \
    constant uint &mask_b [[buffer(23)]], constant uint &mask_h [[buffer(24)]], \
    constant uint &mask_q [[buffer(25)]],                                     \
    uint2 tgpig [[threadgroup_position_in_grid]],                             \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    threadgroup float Pt[ATT_BQ * ATT_BK];                                    \
    threadgroup float dSt[ATT_BQ * ATT_BK];                                   \
    threadgroup bfloat Pt_bf[ATT_BQ * ATT_BK];                                \
    threadgroup bfloat dSt_bf[ATT_BQ * ATT_BK];                               \
    threadgroup float c0[ATT_BQ];                                             \
    threadgroup float c1[ATT_BQ];                                             \
    if (ATTN_BWD_FC_INPUT_DTYPE == 1u) {                                      \
        agb_dkv_body<DM, bfloat>(AGB_INPUTS(bfloat), lse, dvec, bias, lens,   \
                                 mask, dk, dv, AgbMask{Tq, Tk, W, R, flags},  \
                                 D, H, rep, AgbBias{bias_b, bias_h, bias_q},  \
                                 AgbMask4d{mask_b, mask_h, mask_q}, scale,    \
                                 tgpig, tid, Pt, dSt, Pt_bf, dSt_bf, c0, c1); \
    } else {                                                                  \
        agb_dkv_body<DM, float>(AGB_INPUTS(float), lse, dvec, bias, lens,     \
                                mask, dk, dv, AgbMask{Tq, Tk, W, R, flags},   \
                                D, H, rep, AgbBias{bias_b, bias_h, bias_q},   \
                                AgbMask4d{mask_b, mask_h, mask_q}, scale,     \
                                tgpig, tid, Pt, dSt, Pt, dSt, c0, c1);        \
    }                                                                         \
}                                                                             \
kernel void ojas_attn_gen_bwd_dbias_d##DM(                                    \
    device const void *q [[buffer(0)]], device const void *k [[buffer(1)]],   \
    device const void *v [[buffer(2)]], device const void *dout [[buffer(3)]], \
    device const float *lse [[buffer(4)]], device const float *dvec [[buffer(5)]], \
    device const float *bias [[buffer(6)]], device const uint *lens [[buffer(7)]], \
    device float *dbias [[buffer(8)]],                                        \
    constant uint &Tq [[buffer(9)]], constant uint &Tk [[buffer(10)]],        \
    constant uint &D [[buffer(11)]], constant uint &H [[buffer(12)]],         \
    constant uint &rep [[buffer(13)]], constant uint &flags [[buffer(14)]],   \
    constant uint &W [[buffer(15)]], constant uint &R [[buffer(16)]],         \
    constant uint &bias_b [[buffer(17)]], constant uint &bias_h [[buffer(18)]], \
    constant uint &bias_q [[buffer(19)]], constant float &scale [[buffer(20)]], \
    constant uint &B [[buffer(21)]],                                          \
    device const uchar *mask [[buffer(22)]],                                  \
    constant uint &mask_b [[buffer(23)]], constant uint &mask_h [[buffer(24)]], \
    constant uint &mask_q [[buffer(25)]],                                     \
    uint2 tgpig [[threadgroup_position_in_grid]],                             \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    threadgroup float S[ATT_BQ * ATT_BK];                                     \
    threadgroup float dP[ATT_BQ * ATT_BK];                                    \
    threadgroup float r0[ATT_BQ];                                             \
    threadgroup float r1[ATT_BQ];                                             \
    if (ATTN_BWD_FC_INPUT_DTYPE == 1u) {                                      \
        agb_dbias_body<DM, bfloat>(AGB_INPUTS(bfloat), lse, dvec, bias, lens, \
                                   mask, dbias, AgbMask{Tq, Tk, W, R, flags}, \
                                   D, B, H, rep,                              \
                                   AgbBias{bias_b, bias_h, bias_q},           \
                                   AgbMask4d{mask_b, mask_h, mask_q}, scale,  \
                                   tgpig, tid, S, dP, r0, r1);                \
    } else {                                                                  \
        agb_dbias_body<DM, float>(AGB_INPUTS(float), lse, dvec, bias, lens,   \
                                  mask, dbias, AgbMask{Tq, Tk, W, R, flags},  \
                                  D, B, H, rep,                               \
                                  AgbBias{bias_b, bias_h, bias_q},            \
                                  AgbMask4d{mask_b, mask_h, mask_q}, scale,   \
                                  tgpig, tid, S, dP, r0, r1);                 \
    }                                                                         \
}

OJAS_ATTN_GEN_BWD(16)
OJAS_ATTN_GEN_BWD(32)
OJAS_ATTN_GEN_BWD(64)
OJAS_ATTN_GEN_BWD(128)
OJAS_ATTN_GEN_BWD(256)

#define OJAS_ATTN_GEN_BWD_WIDE(DM, NSG)                                       \
kernel void ojas_attn_gen_bwd_dq_d##DM(                                       \
    device const void *q [[buffer(0)]], device const void *k [[buffer(1)]],   \
    device const void *v [[buffer(2)]], device const void *dout [[buffer(3)]], \
    device const float *lse [[buffer(4)]], device const float *dvec [[buffer(5)]], \
    device const float *bias [[buffer(6)]], device const uint *lens [[buffer(7)]], \
    device float *dq [[buffer(8)]],                                           \
    constant uint &Tq [[buffer(9)]], constant uint &Tk [[buffer(10)]],        \
    constant uint &D [[buffer(11)]], constant uint &H [[buffer(12)]],         \
    constant uint &rep [[buffer(13)]], constant uint &flags [[buffer(14)]],   \
    constant uint &W [[buffer(15)]], constant uint &R [[buffer(16)]],         \
    constant uint &bias_b [[buffer(17)]], constant uint &bias_h [[buffer(18)]], \
    constant uint &bias_q [[buffer(19)]], constant float &scale [[buffer(20)]], \
    device const uchar *mask [[buffer(21)]],                                  \
    constant uint &mask_b [[buffer(22)]], constant uint &mask_h [[buffer(23)]], \
    constant uint &mask_q [[buffer(24)]],                                     \
    uint2 tgpig [[threadgroup_position_in_grid]],                             \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    threadgroup float S[ATT_BQ * ATT_BK];                                     \
    threadgroup float dP[ATT_BQ * ATT_BK];                                    \
    threadgroup bfloat dS_bf[ATT_BQ * ATT_BK];                                \
    threadgroup float r0[ATT_BQ];                                             \
    threadgroup float r1[ATT_BQ];                                             \
    if (ATTN_BWD_FC_INPUT_DTYPE == 1u) {                                      \
        agb_dq_body<DM, bfloat, NSG>(AGB_INPUTS(bfloat), lse, dvec, bias,     \
                                     lens, mask, dq,                          \
                                     AgbMask{Tq, Tk, W, R, flags}, D, H, rep, \
                                     AgbBias{bias_b, bias_h, bias_q},         \
                                     AgbMask4d{mask_b, mask_h, mask_q},       \
                                     scale, tgpig, tid, S, dP, dS_bf, r0, r1);\
    } else {                                                                  \
        agb_dq_body<DM, float, NSG>(AGB_INPUTS(float), lse, dvec, bias, lens, \
                                    mask, dq, AgbMask{Tq, Tk, W, R, flags},   \
                                    D, H, rep,                                \
                                    AgbBias{bias_b, bias_h, bias_q},          \
                                    AgbMask4d{mask_b, mask_h, mask_q}, scale, \
                                    tgpig, tid, S, dP, S, r0, r1);            \
    }                                                                         \
}                                                                             \
kernel void ojas_attn_gen_bwd_dk_d##DM(                                       \
    device const void *q [[buffer(0)]], device const void *k [[buffer(1)]],   \
    device const void *v [[buffer(2)]], device const void *dout [[buffer(3)]], \
    device const float *lse [[buffer(4)]], device const float *dvec [[buffer(5)]], \
    device const float *bias [[buffer(6)]], device const uint *lens [[buffer(7)]], \
    device float *dk [[buffer(8)]],                                           \
    constant uint &Tq [[buffer(9)]], constant uint &Tk [[buffer(10)]],        \
    constant uint &D [[buffer(11)]], constant uint &H [[buffer(12)]],         \
    constant uint &rep [[buffer(13)]], constant uint &flags [[buffer(14)]],   \
    constant uint &W [[buffer(15)]], constant uint &R [[buffer(16)]],         \
    constant uint &bias_b [[buffer(17)]], constant uint &bias_h [[buffer(18)]], \
    constant uint &bias_q [[buffer(19)]], constant float &scale [[buffer(20)]], \
    device const uchar *mask [[buffer(21)]],                                  \
    constant uint &mask_b [[buffer(22)]], constant uint &mask_h [[buffer(23)]], \
    constant uint &mask_q [[buffer(24)]],                                     \
    uint2 tgpig [[threadgroup_position_in_grid]],                             \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    threadgroup float Pt[ATT_BQ * ATT_BK];                                    \
    threadgroup float dSt[ATT_BQ * ATT_BK];                                   \
    threadgroup bfloat dSt_bf[ATT_BQ * ATT_BK];                               \
    threadgroup float c0[ATT_BQ];                                             \
    threadgroup float c1[ATT_BQ];                                             \
    if (ATTN_BWD_FC_INPUT_DTYPE == 1u) {                                      \
        agb_dk_body<DM, bfloat, NSG>(AGB_INPUTS(bfloat), lse, dvec, bias,     \
                                     lens, mask, dk,                          \
                                     AgbMask{Tq, Tk, W, R, flags}, D, H, rep, \
                                     AgbBias{bias_b, bias_h, bias_q},         \
                                     AgbMask4d{mask_b, mask_h, mask_q},       \
                                     scale, tgpig, tid, Pt, dSt, dSt_bf,      \
                                     c0, c1);                                 \
    } else {                                                                  \
        agb_dk_body<DM, float, NSG>(AGB_INPUTS(float), lse, dvec, bias, lens, \
                                    mask, dk, AgbMask{Tq, Tk, W, R, flags},   \
                                    D, H, rep,                                \
                                    AgbBias{bias_b, bias_h, bias_q},          \
                                    AgbMask4d{mask_b, mask_h, mask_q}, scale, \
                                    tgpig, tid, Pt, dSt, dSt, c0, c1);        \
    }                                                                         \
}                                                                             \
kernel void ojas_attn_gen_bwd_dv_d##DM(                                       \
    device const void *q [[buffer(0)]], device const void *k [[buffer(1)]],   \
    device const void *v [[buffer(2)]], device const void *dout [[buffer(3)]], \
    device const float *lse [[buffer(4)]], device const float *dvec [[buffer(5)]], \
    device const float *bias [[buffer(6)]], device const uint *lens [[buffer(7)]], \
    device float *dv [[buffer(8)]],                                           \
    constant uint &Tq [[buffer(9)]], constant uint &Tk [[buffer(10)]],        \
    constant uint &D [[buffer(11)]], constant uint &H [[buffer(12)]],         \
    constant uint &rep [[buffer(13)]], constant uint &flags [[buffer(14)]],   \
    constant uint &W [[buffer(15)]], constant uint &R [[buffer(16)]],         \
    constant uint &bias_b [[buffer(17)]], constant uint &bias_h [[buffer(18)]], \
    constant uint &bias_q [[buffer(19)]], constant float &scale [[buffer(20)]], \
    device const uchar *mask [[buffer(21)]],                                  \
    constant uint &mask_b [[buffer(22)]], constant uint &mask_h [[buffer(23)]], \
    constant uint &mask_q [[buffer(24)]],                                     \
    uint2 tgpig [[threadgroup_position_in_grid]],                             \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    (void)v;                                                                  \
    (void)dvec;                                                               \
    threadgroup float Pt[ATT_BQ * ATT_BK];                                    \
    threadgroup bfloat Pt_bf[ATT_BQ * ATT_BK];                                \
    threadgroup float c0[ATT_BQ];                                             \
    if (ATTN_BWD_FC_INPUT_DTYPE == 1u) {                                      \
        agb_dv_body<DM, bfloat, NSG>(                                         \
            const_cast<device bfloat *>((device const bfloat *)q),            \
            const_cast<device bfloat *>((device const bfloat *)k),            \
            const_cast<device bfloat *>((device const bfloat *)dout),         \
            lse, bias, lens, mask, dv, AgbMask{Tq, Tk, W, R, flags}, D, H,    \
            rep, AgbBias{bias_b, bias_h, bias_q},                             \
            AgbMask4d{mask_b, mask_h, mask_q}, scale, tgpig, tid, Pt, Pt_bf,  \
            c0);                                                              \
    } else {                                                                  \
        agb_dv_body<DM, float, NSG>(                                          \
            const_cast<device float *>((device const float *)q),              \
            const_cast<device float *>((device const float *)k),              \
            const_cast<device float *>((device const float *)dout),           \
            lse, bias, lens, mask, dv, AgbMask{Tq, Tk, W, R, flags}, D, H,    \
            rep, AgbBias{bias_b, bias_h, bias_q},                             \
            AgbMask4d{mask_b, mask_h, mask_q}, scale, tgpig, tid, Pt, Pt,     \
            c0);                                                              \
    }                                                                         \
}                                                                             \
kernel void ojas_attn_gen_bwd_dbias_d##DM(                                    \
    device const void *q [[buffer(0)]], device const void *k [[buffer(1)]],   \
    device const void *v [[buffer(2)]], device const void *dout [[buffer(3)]], \
    device const float *lse [[buffer(4)]], device const float *dvec [[buffer(5)]], \
    device const float *bias [[buffer(6)]], device const uint *lens [[buffer(7)]], \
    device float *dbias [[buffer(8)]],                                        \
    constant uint &Tq [[buffer(9)]], constant uint &Tk [[buffer(10)]],        \
    constant uint &D [[buffer(11)]], constant uint &H [[buffer(12)]],         \
    constant uint &rep [[buffer(13)]], constant uint &flags [[buffer(14)]],   \
    constant uint &W [[buffer(15)]], constant uint &R [[buffer(16)]],         \
    constant uint &bias_b [[buffer(17)]], constant uint &bias_h [[buffer(18)]], \
    constant uint &bias_q [[buffer(19)]], constant float &scale [[buffer(20)]], \
    constant uint &B [[buffer(21)]],                                          \
    device const uchar *mask [[buffer(22)]],                                  \
    constant uint &mask_b [[buffer(23)]], constant uint &mask_h [[buffer(24)]], \
    constant uint &mask_q [[buffer(25)]],                                     \
    uint2 tgpig [[threadgroup_position_in_grid]],                             \
    uint tid [[thread_index_in_threadgroup]])                                 \
{                                                                             \
    threadgroup float S[ATT_BQ * ATT_BK];                                     \
    threadgroup float dP[ATT_BQ * ATT_BK];                                    \
    threadgroup float r0[ATT_BQ];                                             \
    threadgroup float r1[ATT_BQ];                                             \
    if (ATTN_BWD_FC_INPUT_DTYPE == 1u) {                                      \
        agb_dbias_body<DM, bfloat, NSG>(AGB_INPUTS(bfloat), lse, dvec, bias,  \
                                        lens, mask, dbias,                    \
                                        AgbMask{Tq, Tk, W, R, flags}, D, B,   \
                                        H, rep,                               \
                                        AgbBias{bias_b, bias_h, bias_q},      \
                                        AgbMask4d{mask_b, mask_h, mask_q},    \
                                        scale, tgpig, tid, S, dP, r0, r1);    \
    } else {                                                                  \
        agb_dbias_body<DM, float, NSG>(AGB_INPUTS(float), lse, dvec, bias,    \
                                       lens, mask, dbias,                     \
                                       AgbMask{Tq, Tk, W, R, flags}, D, B, H, \
                                       rep, AgbBias{bias_b, bias_h, bias_q},  \
                                       AgbMask4d{mask_b, mask_h, mask_q},     \
                                       scale, tgpig, tid, S, dP, r0, r1);     \
    }                                                                         \
}

OJAS_ATTN_GEN_BWD_WIDE(512, 8)
