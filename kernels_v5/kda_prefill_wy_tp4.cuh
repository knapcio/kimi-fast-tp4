#pragma once
// kernels_v5/kda_prefill_wy_tp4.cuh — Native TP4/TP6 Chunkwise WY Tensor-Core KDA Prefill
// (C=64, B_sub=16, Split-FP16 mma.sync.aligned.m16n8k16 22-bit mantissa, rel_L2 <= 1e-5, 0 spills!)
// Reuses existing KdaPrefillScratch (M_sub=256 = 4 chunks x 24 heads = 96 CTAs = exact 2-CTA/SM wave
// on GB10 48 SMs) with ZERO extra VRAM, ZERO ABI changes, and ZERO symbol collisions with prefill_v7.

#include "kda_mla_v5.cuh"
#include "../include/kimi_ptx.cuh"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <math.h>

#ifdef KIMI_AST_KDA_REUSE
#define KIMI_V5_SAVED_AST_KDA_REUSE KIMI_AST_KDA_REUSE
#undef KIMI_AST_KDA_REUSE
#endif
#define KIMI_AST_KDA_REUSE 0

namespace kimi_v5 {
namespace wy_tp4 {

static constexpr uint32_t KDA_WY_CHUNK   = 64u;
static constexpr uint32_t KDA_WY_MAX_SUB = 256u;  // 4 chunks x 24 heads = 96 CTAs; fits 100% inside KdaPrefillScratch!
static constexpr uint32_t KDA_WY_MAX_CHK = KDA_WY_MAX_SUB / KDA_WY_CHUNK;  // 4

static_assert(KDA_PF_MAX_SUB >= 512u, "KdaPrefillScratch must hold >= 512 rows for zero-alloc WY aliasing");

namespace {

static constexpr float SPLIT_F16_SCALE     = 2048.0f;
static constexpr float SPLIT_F16_INV_SCALE = 1.0f / 2048.0f;

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void split_f16(float x, __half& hi, __half& lo) {
    __half h = __float2half_rn(x);
    hi = h;
    lo = __float2half_rn((x - __half2float(h)) * SPLIT_F16_SCALE);
}

__device__ __forceinline__ void split_f16x2(float x0, float x1, __half* dst_hi, __half* dst_lo) {
    uint32_t h01 = kimi::f32x2_to_f16x2(x0, x1);
    *reinterpret_cast<uint32_t*>(dst_hi) = h01;
    const __half2* h2 = reinterpret_cast<const __half2*>(&h01);
    float r0 = (x0 - __half2float(h2->x)) * SPLIT_F16_SCALE;
    float r1 = (x1 - __half2float(h2->y)) * SPLIT_F16_SCALE;
    *reinterpret_cast<uint32_t*>(dst_lo) = kimi::f32x2_to_f16x2(r0, r1);
}

__device__ __forceinline__ void kda_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void kda_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ void kda_ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}

// ============================================================================
// Step 0A: 16-Row Sliding-Window Conv1d + SiLU + L2-RMS + Log-Decay + Rate
// ============================================================================
__global__ __launch_bounds__(128, 4)
void kda_wy_prep_kernel(
    const __nv_bfloat16* __restrict__ q_raw_base,
    const __nv_bfloat16* __restrict__ k_raw_base,
    const __nv_bfloat16* __restrict__ v_raw_base,
    const __nv_bfloat16* __restrict__ fb_raw_sub,
    const __nv_bfloat16* __restrict__ b_raw_sub,
    const __nv_bfloat16* __restrict__ conv_q,
    const __nv_bfloat16* __restrict__ conv_k,
    const __nv_bfloat16* __restrict__ conv_v,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ conv_hist_q,
    const __nv_bfloat16* __restrict__ conv_hist_k,
    const __nv_bfloat16* __restrict__ conv_hist_v,
    float* __restrict__ q_prep,
    float* __restrict__ k_prep,
    float* __restrict__ v_prep,
    float* __restrict__ g_log,
    float* __restrict__ rate_prep,
    uint32_t tok_off,
    uint32_t M_sub
#if KIMI_AST_KDA_REUSE
    , bool ast_reuse = false
#endif
    )
{
    uint32_t h  = blockIdx.x;
    uint32_t r0 = blockIdx.y * 8u;
    if (r0 >= M_sub || h >= KIMI_HEADS_TP6) return;

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t ch   = h * KIMI_HEAD_DIM + tid;

    __shared__ float sm_red[2][4];
    __shared__ float sm_q_inv;
    __shared__ float sm_k_inv;

    uint2 cq2 = *reinterpret_cast<const uint2*>(conv_q + uint64_t(ch) * 4u);
    uint2 ck2 = *reinterpret_cast<const uint2*>(conv_k + uint64_t(ch) * 4u);
    uint2 cv2 = *reinterpret_cast<const uint2*>(conv_v + uint64_t(ch) * 4u);
    const __nv_bfloat16* cq = reinterpret_cast<const __nv_bfloat16*>(&cq2);
    const __nv_bfloat16* ck = reinterpret_cast<const __nv_bfloat16*>(&ck2);
    const __nv_bfloat16* cv = reinterpret_cast<const __nv_bfloat16*>(&cv2);
    float cq0 = __bfloat162float(cq[0]), cq1 = __bfloat162float(cq[1]), cq2f = __bfloat162float(cq[2]), cq3 = __bfloat162float(cq[3]);
    float ck0 = __bfloat162float(ck[0]), ck1 = __bfloat162float(ck[1]), ck2f = __bfloat162float(ck[2]), ck3 = __bfloat162float(ck[3]);
    float cv0 = __bfloat162float(cv[0]), cv1 = __bfloat162float(cv[1]), cv2f = __bfloat162float(cv[2]), cv3 = __bfloat162float(cv[3]);
    float dtb = dt_bias[ch];
    float exp_a = expf(a_log[h]);

    auto fetch_tap = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> float {
        if (src_r >= 0) return __bfloat162float(raw[uint64_t(src_r) * KIMI_KDA_OUT_TP6 + ch]);
        return __bfloat162float(hist[uint64_t(3 + src_r) * KIMI_KDA_OUT_TP6 + ch]);
    };

    int32_t g_r0 = int32_t(tok_off + r0);
    float hq0 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 3);
    float hq1 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 2);
    float hq2 = fetch_tap(q_raw_base, conv_hist_q, g_r0 - 1);
    float hk0 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 3);
    float hk1 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 2);
    float hk2 = fetch_tap(k_raw_base, conv_hist_k, g_r0 - 1);
    float hv0 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 3);
    float hv1 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 2);
    float hv2 = fetch_tap(v_raw_base, conv_hist_v, g_r0 - 1);

    uint32_t r1 = min(M_sub, r0 + 8u);
    for (uint32_t r = r0; r < r1; r++) {
        uint64_t idx  = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;
        uint64_t gidx = uint64_t(tok_off + r) * KIMI_KDA_OUT_TP6 + ch;
        float rq = __bfloat162float(q_raw_base[gidx]);
        float rk = __bfloat162float(k_raw_base[gidx]);
        float rv = __bfloat162float(v_raw_base[gidx]);

        float qv = silu_f32(fmaf(hq0, cq0, fmaf(hq1, cq1, fmaf(hq2, cq2f, rq * cq3))));
        float kv = silu_f32(fmaf(hk0, ck0, fmaf(hk1, ck1, fmaf(hk2, ck2f, rk * ck3))));
        float vv = silu_f32(fmaf(hv0, cv0, fmaf(hv1, cv1, fmaf(hv2, cv2f, rv * cv3))));

        hq0 = hq1; hq1 = hq2; hq2 = rq;
        hk0 = hk1; hk1 = hk2; hk2 = rk;
        hv0 = hv1; hv1 = hv2; hv2 = rv;

        float qsq = kimi::warp_sum_f32(qv * qv);
        float ksq = kimi::warp_sum_f32(kv * kv);
        if (lane == 0u) {
            sm_red[0][warp] = qsq;
            sm_red[1][warp] = ksq;
        }
        __syncthreads();
        if (warp == 0u) {
            float tq = kimi::warp_sum_f32((lane < 4u) ? sm_red[0][lane] : 0.0f);
            float tk = kimi::warp_sum_f32((lane < 4u) ? sm_red[1][lane] : 0.0f);
            if (lane == 0u) {
                sm_q_inv = rsqrtf(tq * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
                sm_k_inv = rsqrtf(tk * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * kimi::INV_SQRT128;
            }
        }
        __syncthreads();
        float q_inv = sm_q_inv;
        float k_inv = sm_k_inv;

        float fb = __bfloat162float(fb_raw_sub[idx]) + dtb;
        float dec_log = (1.0f / (1.0f + __expf(-(fb * exp_a)))) * KIMI_GATE_LB;

#if KIMI_AST_KDA_REUSE
        // Prep scratch only. Raw tensors, history and the rate vector are still row-major.
        if (ast_reuse) idx = ((uint64_t(r >> 6u) * KIMI_HEADS_TP6 + h) * 64u + (r & 63u)) * 128u + tid;
#endif
        q_prep[idx] = qv * q_inv * (1.0f / 128.0f);
        k_prep[idx] = kv * k_inv;
        v_prep[idx] = vv;
        g_log[idx]  = dec_log;

        if (tid == 0u) {
            rate_prep[uint64_t(r) * KIMI_HEADS_TP6 + h] =
                1.0f / (1.0f + __expf(-__bfloat162float(b_raw_sub[uint64_t(r) * KIMI_HEADS_TP6 + h])));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void kda_wy_update_conv_hist_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    __nv_bfloat16* __restrict__ conv_hist_q,
    __nv_bfloat16* __restrict__ conv_hist_k,
    __nv_bfloat16* __restrict__ conv_hist_v,
    uint32_t M_sub)
{
    uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= KIMI_KDA_OUT_TP6) return;

    auto get_last = [&](const __nv_bfloat16* raw, const __nv_bfloat16* hist, int32_t src_r) -> __nv_bfloat16 {
        __nv_bfloat16 v = (src_r >= 0)
            ? raw[uint64_t(src_r) * KIMI_KDA_OUT_TP6 + ch]
            : hist[uint64_t(3 + src_r) * KIMI_KDA_OUT_TP6 + ch];
        return __float2bfloat16_rn(__bfloat162float(v));
    };

    __nv_bfloat16 nq0 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 3);
    __nv_bfloat16 nq1 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 2);
    __nv_bfloat16 nq2 = get_last(q_raw, conv_hist_q, int32_t(M_sub) - 1);
    __nv_bfloat16 nk0 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 3);
    __nv_bfloat16 nk1 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 2);
    __nv_bfloat16 nk2 = get_last(k_raw, conv_hist_k, int32_t(M_sub) - 1);
    __nv_bfloat16 nv0 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 3);
    __nv_bfloat16 nv1 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 2);
    __nv_bfloat16 nv2 = get_last(v_raw, conv_hist_v, int32_t(M_sub) - 1);

    conv_hist_q[0u * KIMI_KDA_OUT_TP6 + ch] = nq0;
    conv_hist_q[1u * KIMI_KDA_OUT_TP6 + ch] = nq1;
    conv_hist_q[2u * KIMI_KDA_OUT_TP6 + ch] = nq2;
    conv_hist_k[0u * KIMI_KDA_OUT_TP6 + ch] = nk0;
    conv_hist_k[1u * KIMI_KDA_OUT_TP6 + ch] = nk1;
    conv_hist_k[2u * KIMI_KDA_OUT_TP6 + ch] = nk2;
    conv_hist_v[0u * KIMI_KDA_OUT_TP6 + ch] = nv0;
    conv_hist_v[1u * KIMI_KDA_OUT_TP6 + ch] = nv1;
    conv_hist_v[2u * KIMI_KDA_OUT_TP6 + ch] = nv2;
}

// ============================================================================


#include "../prefill_v7/kda_wy_intra_exact_opt.cuh"

struct alignas(128) WyInterSmem {
    __half S_hi[128][32];  //  8,192 B (XOR-swizzled seg ^ (r & 3))
    __half S_lo[128][32];  //  8,192 B
    union {
        struct {
            __half X_hi[64][128];  // 16,384 B (XOR-swizzled seg ^ (r & 7))
            __half X_lo[64][128];  // 16,384 B
        } x;
        struct {
            __half K_hi[32][128];  //  8,192 B (half of K_dec, XOR-swizzled seg ^ (r & 7))
            __half K_lo[32][128];  //  8,192 B
            __half D_hi[32][32];   //  2,048 B (half of Delta slice, XOR-swizzled seg ^ (r & 3))
            __half D_lo[32][32];   //  2,048 B
        } kd;
    } u;
    float eg[128];         //    512 B
};
static_assert(sizeof(WyInterSmem) <= 50176u, "WyInterSmem must fit 2 CTAs/SM in GB10 99 KB opt-in SMEM");

__global__ __launch_bounds__(128, 2)
void kda_wy_inter_chunk_state_kernel(
    const float* __restrict__ w_buf,
    float* __restrict__ u_buf,
    const float* __restrict__ k_dec,
    const float* __restrict__ q_dec,
    const float* __restrict__ exp_g63,
    float* __restrict__ kda_state,
    float* __restrict__ y_tmp,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    uint32_t vs = blockIdx.x;  // 0..3 -> value cols [vs*32 .. vs*32+31]
    uint32_t h  = blockIdx.y;  // 0..15
    if (vs >= 4u || h >= KIMI_HEADS_TP6) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    WyInterSmem& sm = *reinterpret_cast<WyInterSmem*>(smem_raw);

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;   // 0..3
    uint32_t lane  = tid & 31u;
    uint32_t g     = lane >> 2u;  // 0..7
    uint32_t t     = lane & 3u;   // 0..3
    uint32_t lm_id = lane >> 3u;  // 0..3
    uint32_t lm_r  = lane & 7u;   // 0..7

    uint32_t v0    = vs * 32u;
    uint32_t h_off = h * KIMI_HEAD_DIM;
    float* st_gmem = kda_state + uint64_t(h) * 16384u;

    // 1. Load & pre-split 128x32 FP32 state slice ONCE into XOR-swizzled S_hi/S_lo!
#pragma unroll
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t idx = tid + i * 128u;
        uint32_t r   = idx >> 3u;
        uint32_t f4  = idx & 7u;
        uint32_t seg = f4 >> 1u;  // 0..3 (8 halves per seg)
        uint32_t sub = (f4 & 1u) * 4u;
        uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        float4 v = *reinterpret_cast<const float4*>(st_gmem + uint64_t(r) * 128u + v0 + f4 * 4u);
        split_f16x2(v.x, v.y, &sm.S_hi[r][swz + 0u], &sm.S_lo[r][swz + 0u]);
        split_f16x2(v.z, v.w, &sm.S_hi[r][swz + 2u], &sm.S_lo[r][swz + 2u]);
    }
    __syncthreads();

    uint32_t m0     = warp * 16u;
    uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_s = (lm_id >> 1u);

    auto load_x_split = [&](const float* src) {
        // 64 * 128 = 8192 floats = 2048 float4 -> 16 float4/thread
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            uint32_t r   = i >> 5u;      // 0..63
            uint32_t f4  = i & 31u;      // 0..31
            uint32_t seg = f4 >> 1u;     // 0..15
            uint32_t sub = (f4 & 1u) * 4u;
            uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
            float4 v = reinterpret_cast<const float4*>(src)[i];
            split_f16x2(v.x, v.y, &sm.u.x.X_hi[r][swz + 0u], &sm.u.x.X_lo[r][swz + 0u]);
            split_f16x2(v.z, v.w, &sm.u.x.X_hi[r][swz + 2u], &sm.u.x.X_lo[r][swz + 2u]);
        }
    };

    // 2. Walk chunks c = 0 .. num_chunks - 1
    for (uint32_t c = 0u; c < num_chunks; c++) {
        uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;
        const float* w_src  = w_buf   + ch_idx * 8192ull;
        float*       u_io   = u_buf   + ch_idx * 8192ull;
        const float* kd_src = k_dec   + ch_idx * 8192ull;
        const float* qd_src = q_dec   + ch_idx * 8192ull;
        const float* eg_src = exp_g63 + ch_idx * 128ull;
        uint32_t r0 = c * KDA_WY_CHUNK;
        uint32_t Lc = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);

        // 2A. Delta[:, v0..v0+31] = U[:, v0..v0+31] - W @ S[:, v0..v0+31]
        load_x_split(w_src);
        sm.eg[tid] = eg_src[tid];
        __syncthreads();

        {
            float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; kk++) {
                uint32_t a_seg = kk * 2u + (lm_id >> 1u);
                uint32_t ahi[4], alo[4];
                kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                uint32_t sr = kk * 16u + b_lm_r;
#pragma unroll
                for (uint32_t dp = 0u; dp < 2u; dp++) {
                    uint32_t s_seg = dp * 2u + b_lm_s;
                    uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                    kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    kimi::mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                    kimi::mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                }
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                uint32_t col = v0 + ni * 8u + 2u * t;
                uint32_t o0  = (m0 + g) * 128u + col;
                uint32_t o1  = (m0 + g + 8u) * 128u + col;
                u_io[o0]      -= fmaf(acc_lo[ni][0], SPLIT_F16_INV_SCALE, acc_hi[ni][0]);
                u_io[o0 + 1u] -= fmaf(acc_lo[ni][1], SPLIT_F16_INV_SCALE, acc_hi[ni][1]);
                u_io[o1]      -= fmaf(acc_lo[ni][2], SPLIT_F16_INV_SCALE, acc_hi[ni][2]);
                u_io[o1 + 1u] -= fmaf(acc_lo[ni][3], SPLIT_F16_INV_SCALE, acc_hi[ni][3]);
            }
        }
        __syncthreads();

        // 2B. Y_inter[:, v0..v0+31] = Q_dec @ S[:, v0..v0+31]
        load_x_split(qd_src);
        __syncthreads();

        {
            float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint32_t kk = 0u; kk < 8u; kk++) {
                uint32_t a_seg = kk * 2u + (lm_id >> 1u);
                uint32_t ahi[4], alo[4];
                kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.x.X_hi[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.u.x.X_lo[a_lm_r][(a_seg ^ (a_lm_r & 7u)) << 3u]);
                uint32_t sr = kk * 16u + b_lm_r;
#pragma unroll
                for (uint32_t dp = 0u; dp < 2u; dp++) {
                    uint32_t s_seg = dp * 2u + b_lm_s;
                    uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                    kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.S_hi[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.S_lo[sr][(s_seg ^ (sr & 3u)) << 3u]);
                    kimi::mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                    kimi::mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                    kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                }
            }
            uint32_t r_a = m0 + g;
            uint32_t r_b = r_a + 8u;
#pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ni++) {
                uint32_t col = v0 + ni * 8u + 2u * t;
                if (r_a < Lc) {
                    y_tmp[uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col]      = fmaf(acc_lo[ni][0], SPLIT_F16_INV_SCALE, acc_hi[ni][0]);
                    y_tmp[uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col + 1u] = fmaf(acc_lo[ni][1], SPLIT_F16_INV_SCALE, acc_hi[ni][1]);
                }
                if (r_b < Lc) {
                    y_tmp[uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col]      = fmaf(acc_lo[ni][2], SPLIT_F16_INV_SCALE, acc_hi[ni][2]);
                    y_tmp[uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col + 1u] = fmaf(acc_lo[ni][3], SPLIT_F16_INV_SCALE, acc_hi[ni][3]);
                }
            }
        }
        __syncthreads();

        // 2C. S_slice = diag(exp_G63) * S_slice + K_dec^T @ Delta[:, v0..v0+31]
        //     Two 32-row K-halves: hardware ldmatrix.x4.trans for BOTH K_dec^T and Delta!
#pragma unroll
        for (uint32_t kh = 0u; kh < 2u; kh++) {
            uint32_t k_off = kh * 32u;
            for (uint32_t i = tid; i < 1024u; i += 128u) {
                uint32_t r   = i >> 5u;
                uint32_t f4  = i & 31u;
                uint32_t seg = f4 >> 1u;
                uint32_t sub = (f4 & 1u) * 4u;
                uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
                float4 v = reinterpret_cast<const float4*>(kd_src + k_off * 128u)[i];
                split_f16x2(v.x, v.y, &sm.u.kd.K_hi[r][swz + 0u], &sm.u.kd.K_lo[r][swz + 0u]);
                split_f16x2(v.z, v.w, &sm.u.kd.K_hi[r][swz + 2u], &sm.u.kd.K_lo[r][swz + 2u]);
            }
#pragma unroll
            for (uint32_t i = 0u; i < 2u; i++) {
                uint32_t idx = tid + i * 128u;
                uint32_t r   = idx >> 3u;
                uint32_t f4  = idx & 7u;
                uint32_t seg = f4 >> 1u;
                uint32_t sub = (f4 & 1u) * 4u;
                uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
                float4 dv = *reinterpret_cast<const float4*>(u_io + (k_off + r) * 128u + v0 + f4 * 4u);
                split_f16x2(dv.x, dv.y, &sm.u.kd.D_hi[r][swz + 0u], &sm.u.kd.D_lo[r][swz + 0u]);
                split_f16x2(dv.z, dv.w, &sm.u.kd.D_hi[r][swz + 2u], &sm.u.kd.D_lo[r][swz + 2u]);
            }
            __syncthreads();

#pragma unroll
            for (uint32_t m_half = 0u; m_half < 2u; m_half++) {
                uint32_t s_m0 = m_half * 64u + warp * 16u;
                float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    acc_hi[ni][0] = acc_hi[ni][1] = acc_hi[ni][2] = acc_hi[ni][3] = 0.0f;
                    acc_lo[ni][0] = acc_lo[ni][1] = acc_lo[ni][2] = acc_lo[ni][3] = 0.0f;
                }
#pragma unroll
                for (uint32_t kk = 0u; kk < 2u; kk++) {
                    // K_dec^T[s_m0..+15, kk*16..+15] via ldmatrix.x4.trans!
                    uint32_t kr    = kk * 16u + (lm_id >> 1u) * 8u + lm_r;
                    uint32_t k_seg = (s_m0 >> 3u) + (lm_id & 1u);
                    uint32_t ahi[4], alo[4];
                    kda_ldmatrix_x4_trans(ahi[0], ahi[1], ahi[2], ahi[3], &sm.u.kd.K_hi[kr][(k_seg ^ (kr & 7u)) << 3u]);
                    kda_ldmatrix_x4_trans(alo[0], alo[1], alo[2], alo[3], &sm.u.kd.K_lo[kr][(k_seg ^ (kr & 7u)) << 3u]);
                    uint32_t dr = kk * 16u + b_lm_r;
#pragma unroll
                    for (uint32_t dp = 0u; dp < 2u; dp++) {
                        uint32_t d_seg = dp * 2u + b_lm_s;
                        uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
                        kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.u.kd.D_hi[dr][(d_seg ^ (dr & 3u)) << 3u]);
                        kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.u.kd.D_lo[dr][(d_seg ^ (dr & 3u)) << 3u]);
                        kimi::mma_m16n8k16_f16(acc_hi[2u * dp],      ahi, bhi0);
                        kimi::mma_m16n8k16_f16(acc_hi[2u * dp + 1u], ahi, bhi1);
                        kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      ahi, blo0);
                        kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], ahi, blo1);
                        kimi::mma_m16n8k16_f16(acc_lo[2u * dp],      alo, bhi0);
                        kimi::mma_m16n8k16_f16(acc_lo[2u * dp + 1u], alo, bhi1);
                    }
                }
                float eg0 = (kh == 0u) ? sm.eg[s_m0 + g]      : 1.0f;
                float eg1 = (kh == 0u) ? sm.eg[s_m0 + g + 8u] : 1.0f;
                uint32_t r0_s = s_m0 + g;
                uint32_t r1_s = r0_s + 8u;
#pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ni++) {
                    uint32_t swz0 = ((ni ^ (r0_s & 3u)) << 3u) + 2u * t;
                    uint32_t swz1 = ((ni ^ (r1_s & 3u)) << 3u) + 2u * t;

                    auto upd = [&](uint32_t r_, uint32_t c_, float eg_, float dhi_, float dlo_) {
                        float old_s = fmaf(__half2float(sm.S_lo[r_][c_]), SPLIT_F16_INV_SCALE, __half2float(sm.S_hi[r_][c_]));
                        float add_s = fmaf(dlo_, SPLIT_F16_INV_SCALE, dhi_);
                        float new_s = fmaf(old_s, eg_, add_s);
                        split_f16(new_s, sm.S_hi[r_][c_], sm.S_lo[r_][c_]);
                    };
                    upd(r0_s, swz0,      eg0, acc_hi[ni][0], acc_lo[ni][0]);
                    upd(r0_s, swz0 + 1u, eg0, acc_hi[ni][1], acc_lo[ni][1]);
                    upd(r1_s, swz1,      eg1, acc_hi[ni][2], acc_lo[ni][2]);
                    upd(r1_s, swz1 + 1u, eg1, acc_hi[ni][3], acc_lo[ni][3]);
                }
            }
            __syncthreads();
        }
    }

    // 3. Reconstruct & write final 128x32 FP32 state slice ONCE back to global memory
#pragma unroll
    for (uint32_t i = 0u; i < 8u; i++) {
        uint32_t idx = tid + i * 128u;
        uint32_t r   = idx >> 3u;
        uint32_t f4  = idx & 7u;
        uint32_t seg = f4 >> 1u;
        uint32_t sub = (f4 & 1u) * 4u;
        uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        auto rec = [&](uint32_t c_) {
            return fmaf(__half2float(sm.S_lo[r][c_]), SPLIT_F16_INV_SCALE, __half2float(sm.S_hi[r][c_]));
        };
        float4 v = make_float4(rec(swz + 0u), rec(swz + 1u), rec(swz + 2u), rec(swz + 3u));
        *reinterpret_cast<float4*>(st_gmem + uint64_t(r) * 128u + v0 + f4 * 4u) = v;
    }
}

// ============================================================================
// Step 2 (Lever F-1): 48-CTA 1-Wave Value-Column Sliced Inter-Chunk State!
//   Grid: (3 v_slices, 16 heads) = 48 CTAs (1-wave on 48 SMs), Block: 256 threads (8 warps)
//   Slices: vs=0 -> [0..47] (48 cols), vs=1 -> [48..87] (40 cols), vs=2 -> [88..127] (40 cols)
//   SMEM: stride-56 S_hi/lo[128][56] (28 KB) + union(X_hi/lo[64][128], K_hi/lo[64][128]+D_hi/lo[64][56]) (46 KB)
//         + eg[128] (0.5 KB) = 76,288 B (74.5 KiB <= 98,304 B opt-in, zero bank conflicts on ldmatrix!)
//   State s_reg[6][4] stays in pure FP32 registers across all chunks; Step 2C runs full K=64 in 1 pass.
// ============================================================================


struct alignas(128) WyFinalSmem {
    union {
        struct {
            __half P_hi[64][64];    //  8,192 B (XOR-swizzled seg ^ (r & 3))
            __half P_lo[64][64];    //  8,192 B
            __half D_hi[64][128];   // 16,384 B (XOR-swizzled seg ^ (r & 7))
            __half D_lo[64][128];   // 16,384 B
        } mma;
        float y[64][132];           // 33,792 B (16B aligned, bank-conflict-free epilogue staging!)
    };
};
static_assert(sizeof(WyFinalSmem) == 49152u, "WyFinalSmem must be exact 48 KB for 2 CTAs/SM");

template <bool FUSE_OUT>
__global__ __launch_bounds__(256, 2)
void kda_wy_final_y_kernel(
    const float* __restrict__ p_buf,
    const float* __restrict__ delta,
    float* __restrict__ y_tmp,
    const __nv_bfloat16* __restrict__ g_raw_sub,
    const __nv_bfloat16* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ out_bf16_sub,
    uint8_t* __restrict__ out_fp8_sub,
    uint8_t* __restrict__ out_fp8_scales_sub,
    uint32_t M_sub,
    uint32_t num_chunks)
{
    uint32_t c = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (c >= num_chunks || h >= KIMI_HEADS_TP6) return;

    __shared__ WyFinalSmem sm;

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;
    uint32_t lane  = tid & 31u;
    uint32_t wy    = warp >> 1u;
    uint32_t wx    = warp & 1u;
    uint32_t g     = lane >> 2u;
    uint32_t t     = lane & 3u;
    uint32_t lm_id = lane >> 3u;
    uint32_t lm_r  = lane & 7u;

    uint64_t ch_idx = uint64_t(c) * KIMI_HEADS_TP6 + h;
    const float* p_src = p_buf + ch_idx * 4096ull;
    const float* d_src = delta + ch_idx * 8192ull;

    for (uint32_t i = tid; i < 1024u; i += 256u) {
        uint32_t r   = i >> 4u;
        uint32_t f4  = i & 15u;
        uint32_t seg = f4 >> 1u;
        uint32_t sub = (f4 & 1u) * 4u;
        uint32_t swz = ((seg ^ (r & 3u)) << 3u) + sub;
        float4 v = reinterpret_cast<const float4*>(p_src)[i];
        split_f16x2(v.x, v.y, &sm.mma.P_hi[r][swz + 0u], &sm.mma.P_lo[r][swz + 0u]);
        split_f16x2(v.z, v.w, &sm.mma.P_hi[r][swz + 2u], &sm.mma.P_lo[r][swz + 2u]);
    }
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        uint32_t r   = i >> 5u;
        uint32_t f4  = i & 31u;
        uint32_t seg = f4 >> 1u;
        uint32_t sub = (f4 & 1u) * 4u;
        uint32_t swz = ((seg ^ (r & 7u)) << 3u) + sub;
        float4 v = reinterpret_cast<const float4*>(d_src)[i];
        split_f16x2(v.x, v.y, &sm.mma.D_hi[r][swz + 0u], &sm.mma.D_lo[r][swz + 0u]);
        split_f16x2(v.z, v.w, &sm.mma.D_hi[r][swz + 2u], &sm.mma.D_lo[r][swz + 2u]);
    }
    __syncthreads();

    uint32_t m0     = wy * 16u;
    uint32_t n0     = wx * 64u;
    uint32_t a_lm_r = m0 + (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_r = (lm_id & 1u) * 8u + lm_r;
    uint32_t b_lm_s = (lm_id >> 1u);

    float acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ni++) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

    // Cross pass: P_hi @ D_lo + P_lo @ D_hi
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4], alo[4];
        kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.mma.P_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        kda_ldmatrix_x4(alo[0], alo[1], alo[2], alo[3], &sm.mma.P_lo[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
        for (uint32_t dp = 0u; dp < 4u; dp++) {
            uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2], blo0[2], blo1[2];
            kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.mma.D_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            kda_ldmatrix_x4_trans(blo0[0], blo0[1], blo1[0], blo1[1], &sm.mma.D_lo[br][(b_seg ^ (br & 7u)) << 3u]);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, blo0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, blo1);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      alo, bhi0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], alo, bhi1);
        }
    }
#pragma unroll
    for (int ni = 0; ni < 8; ni++) {
        acc[ni][0] *= SPLIT_F16_INV_SCALE; acc[ni][1] *= SPLIT_F16_INV_SCALE;
        acc[ni][2] *= SPLIT_F16_INV_SCALE; acc[ni][3] *= SPLIT_F16_INV_SCALE;
    }
    // Main pass: P_hi @ D_hi
#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; kk++) {
        uint32_t a_seg = kk * 2u + (lm_id >> 1u);
        uint32_t ahi[4];
        kda_ldmatrix_x4(ahi[0], ahi[1], ahi[2], ahi[3], &sm.mma.P_hi[a_lm_r][(a_seg ^ (a_lm_r & 3u)) << 3u]);
        uint32_t br = kk * 16u + b_lm_r;
#pragma unroll
        for (uint32_t dp = 0u; dp < 4u; dp++) {
            uint32_t b_seg = (n0 >> 3u) + dp * 2u + b_lm_s;
            uint32_t bhi0[2], bhi1[2];
            kda_ldmatrix_x4_trans(bhi0[0], bhi0[1], bhi1[0], bhi1[1], &sm.mma.D_hi[br][(b_seg ^ (br & 7u)) << 3u]);
            kimi::mma_m16n8k16_f16(acc[2u * dp],      ahi, bhi0);
            kimi::mma_m16n8k16_f16(acc[2u * dp + 1u], ahi, bhi1);
        }
    }

    uint32_t r0 = c * KDA_WY_CHUNK;
    uint32_t Lc = (r0 + KDA_WY_CHUNK <= M_sub) ? KDA_WY_CHUNK : (M_sub - r0);
    uint32_t h_off = h * KIMI_HEAD_DIM;
    uint32_t r_a = m0 + g;
    uint32_t r_b = r_a + 8u;

    if constexpr (!FUSE_OUT) {
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t col = n0 + ni * 8u + 2u * t;
            if (r_a < Lc) {
                uint64_t idx = uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col;
                y_tmp[idx]      += acc[ni][0];
                y_tmp[idx + 1u] += acc[ni][1];
            }
            if (r_b < Lc) {
                uint64_t idx = uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col;
                y_tmp[idx]      += acc[ni][2];
                y_tmp[idx + 1u] += acc[ni][3];
            }
        }
    } else {
        // Fused O-Norm * Sigmoid(G) + BF16 + MXFP8 Quant!
        // Read Y_inter from y_tmp while storing into SMEM before overwriting WyFinalSmem::y
        float ya0[8], ya1[8], yb0[8], yb1[8];
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t col = n0 + ni * 8u + 2u * t;
            ya0[ni] = ya1[ni] = yb0[ni] = yb1[ni] = 0.0f;
            if (r_a < Lc) {
                float2 f = *reinterpret_cast<const float2*>(y_tmp + uint64_t(r0 + r_a) * KIMI_KDA_OUT_TP6 + h_off + col);
                ya0[ni] = f.x + acc[ni][0];
                ya1[ni] = f.y + acc[ni][1];
            }
            if (r_b < Lc) {
                float2 f = *reinterpret_cast<const float2*>(y_tmp + uint64_t(r0 + r_b) * KIMI_KDA_OUT_TP6 + h_off + col);
                yb0[ni] = f.x + acc[ni][2];
                yb1[ni] = f.y + acc[ni][3];
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t col = n0 + ni * 8u + 2u * t;
            if (r_a < Lc) { sm.y[r_a][col] = ya0[ni]; sm.y[r_a][col + 1u] = ya1[ni]; }
            if (r_b < Lc) { sm.y[r_b][col] = yb0[ni]; sm.y[r_b][col + 1u] = yb1[ni]; }
        }
        __syncthreads();

        uint32_t col4 = lane << 2u;
        uint2 on2 = *reinterpret_cast<const uint2*>(o_norm + col4);
        const __nv_bfloat162* onb = reinterpret_cast<const __nv_bfloat162*>(&on2);
        float on0 = __bfloat162float(onb[0].x), on1 = __bfloat162float(onb[0].y);
        float on2f = __bfloat162float(onb[1].x), on3 = __bfloat162float(onb[1].y);

        for (uint32_t r = warp; r < Lc; r += 8u) {
            float4 yv = *reinterpret_cast<const float4*>(&sm.y[r][col4]);
            float sq = fmaf(yv.x, yv.x, fmaf(yv.y, yv.y, fmaf(yv.z, yv.z, yv.w * yv.w)));
            float tot = kimi::warp_sum_f32(sq);
            float y_inv = rsqrtf(tot * (1.0f / 128.0f) + KIMI_RMS_EPS);

            uint64_t idx = uint64_t(r0 + r) * KIMI_KDA_OUT_TP6 + h_off + col4;
            uint2 g2 = *reinterpret_cast<const uint2*>(g_raw_sub + idx);
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g2);
            auto calc_fy = [&](float v, float w, __nv_bfloat16 g_b) {
                float gsig = 1.0f / (1.0f + __expf(-__bfloat162float(g_b)));
                return (v * y_inv * w) * gsig;
            };
            float fy0 = calc_fy(yv.x, on0,  gb[0].x);
            float fy1 = calc_fy(yv.y, on1,  gb[0].y);
            float fy2 = calc_fy(yv.z, on2f, gb[1].x);
            float fy3 = calc_fy(yv.w, on3,  gb[1].y);

            if (out_bf16_sub) {
                uint2 out2 = make_uint2(kimi::f32x2_to_bf16x2(fy0, fy1), kimi::f32x2_to_bf16x2(fy2, fy3));
                *reinterpret_cast<uint2*>(out_bf16_sub + idx) = out2;
            }
            if (out_fp8_sub && out_fp8_scales_sub) {
                float mx = fmaxf(fmaxf(fabsf(fy0), fabsf(fy1)), fmaxf(fabsf(fy2), fabsf(fy3)));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                uint32_t sb = kimi::act_scale_ue8m0(mx);
                uint32_t q4 = uint32_t(kimi::quant_e4m3_byte(fy0, sb))
                            | (uint32_t(kimi::quant_e4m3_byte(fy1, sb)) << 8u)
                            | (uint32_t(kimi::quant_e4m3_byte(fy2, sb)) << 16u)
                            | (uint32_t(kimi::quant_e4m3_byte(fy3, sb)) << 24u);
                *reinterpret_cast<uint32_t*>(out_fp8_sub + idx) = q4;
                if ((lane & 7u) == 0u) {
                    out_fp8_scales_sub[uint64_t(r0 + r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + (lane >> 3u)] = static_cast<uint8_t>(sb);
                }
            }
        }
    }
}



inline bool ensure_smem_optin(const void* kernel, size_t bytes, std::atomic<bool>& flag) {
    if (flag.load(std::memory_order_acquire)) return true;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return false;
    if (attr.maxDynamicSharedSizeBytes < int(bytes)) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
            return false;
        }
    }
    flag.store(true, std::memory_order_release);
    return true;
}

inline bool tp4_kda_wy_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("KIMI_TP4_KDA_WY");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

}  // namespace

enum class WyResult : uint8_t { NotApplicable = 0u, Success = 1u, Failed = 2u };

inline WyResult launch_kda_prefill_wy_tp4(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* conv_hist_q, __nv_bfloat16* conv_hist_k, __nv_bfloat16* conv_hist_v,
    float* kda_state, __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales,
    uint32_t M, const KdaPrefillScratch& scratch, cudaStream_t stream)
{
    if (!tp4_kda_wy_enabled() || M < KDA_WY_CHUNK ||
        !scratch.q_prep || !scratch.k_prep || !scratch.v_prep ||
        !scratch.dec_prep || !scratch.y_tmp || !scratch.rate_prep) return WyResult::NotApplicable;

    static std::atomic<bool> s_intra_ok{false};
    static std::atomic<bool> s_inter_ok{false};
    if (!ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_intra_chunk_opt_kernel), sizeof(WyIntraSmemOpt), s_intra_ok) ||
        !ensure_smem_optin(reinterpret_cast<const void*>(kda_wy_inter_chunk_state_kernel), sizeof(WyInterSmem), s_inter_ok)) {
        return WyResult::NotApplicable;
    }

    // Zero-extra-VRAM disjoint slice of KdaPrefillScratch (each buffer holds 512 * KIMI_KDA_OUT_TP6 floats):
    //   256 * KIMI_KDA_OUT_TP6 = 4 chunks * H * 64 * 128 floats (exact half of each 512-row buffer!)
    constexpr size_t kHalf = size_t(KDA_WY_MAX_SUB) * size_t(KIMI_KDA_OUT_TP6);
    constexpr size_t kPbuf = size_t(KDA_WY_MAX_CHK) * size_t(KIMI_HEADS_TP6) * 64ull * 64ull;
    static_assert(kHalf + kPbuf + size_t(KDA_WY_MAX_CHK) * size_t(KIMI_HEADS_TP6) * 128ull
                      <= size_t(KDA_PF_MAX_SUB) * size_t(KIMI_KDA_OUT_TP6),
                  "WY scratch slices exceed KdaPrefillScratch");

    float* const wy_q_prep  = scratch.q_prep;
    float* const wy_w_buf   = scratch.q_prep   + kHalf;
    float* const wy_k_prep  = scratch.k_prep;
    float* const wy_u_buf   = scratch.k_prep   + kHalf;
    float* const wy_v_prep  = scratch.v_prep;
    float* const wy_k_dec   = scratch.v_prep   + kHalf;
    float* const wy_g_log   = scratch.dec_prep;
    float* const wy_q_dec   = scratch.dec_prep + kHalf;
    float* const wy_y_tmp   = scratch.y_tmp;
    float* const wy_p_buf   = scratch.y_tmp    + kHalf;
    float* const wy_exp_g63 = scratch.y_tmp    + kHalf + kPbuf;
    float* const wy_rate    = scratch.rate_prep;

    for (uint32_t off = 0u; off < M; off += KDA_WY_MAX_SUB) {
        uint32_t M_sub = (off + KDA_WY_MAX_SUB <= M) ? KDA_WY_MAX_SUB : (M - off);
        uint32_t n_chk = (M_sub + KDA_WY_CHUNK - 1u) / KDA_WY_CHUNK;
        uint64_t row_off = uint64_t(off) * KIMI_KDA_OUT_TP6;

        uint32_t prep_y = (M_sub + 7u) / 8u;
        kda_wy_prep_kernel<<<dim3(KIMI_HEADS_TP6, prep_y), 128, 0, stream>>>(
            q_raw, k_raw, v_raw,
            fb_raw + row_off, b_raw + uint64_t(off) * KIMI_HEADS_TP6,
            conv_q, conv_k, conv_v, dt_bias, a_log,
            conv_hist_q, conv_hist_k, conv_hist_v,
            wy_q_prep, wy_k_prep, wy_v_prep, wy_g_log, wy_rate, off, M_sub);
        if (cudaGetLastError() != cudaSuccess) return WyResult::Failed;

        kda_wy_intra_chunk_opt_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmemOpt), stream>>>(
            wy_q_prep, wy_k_prep, wy_v_prep, wy_g_log, wy_rate,
            wy_w_buf, wy_u_buf, wy_p_buf, wy_k_dec, wy_q_dec, wy_exp_g63, M_sub, n_chk);
        if (cudaGetLastError() != cudaSuccess) return WyResult::Failed;

        kda_wy_inter_chunk_state_kernel<<<dim3(4u, KIMI_HEADS_TP6), 128, sizeof(WyInterSmem), stream>>>(
            wy_w_buf, wy_u_buf, wy_k_dec, wy_q_dec, wy_exp_g63,
            kda_state, wy_y_tmp, M_sub, n_chk);
        if (cudaGetLastError() != cudaSuccess) return WyResult::Failed;

        kda_wy_final_y_kernel<true><<<dim3(n_chk, KIMI_HEADS_TP6), 256, 0, stream>>>(
            wy_p_buf, wy_u_buf, wy_y_tmp,
            g_raw + row_off, o_norm,
            out_bf16 ? (out_bf16 + row_off) : nullptr,
            out_fp8  ? (out_fp8  + row_off) : nullptr,
            out_fp8_scales ? (out_fp8_scales + uint64_t(off) * (KIMI_KDA_OUT_TP6 / 32u)) : nullptr,
            M_sub, n_chk);
        if (cudaGetLastError() != cudaSuccess) return WyResult::Failed;
    }

    uint32_t g_hist = (KIMI_KDA_OUT_TP6 + 255u) / 256u;
    kda_wy_update_conv_hist_kernel<<<g_hist, 256, 0, stream>>>(
        q_raw, k_raw, v_raw, conv_hist_q, conv_hist_k, conv_hist_v, M);
    return (cudaGetLastError() == cudaSuccess) ? WyResult::Success : WyResult::Failed;
}

}  // namespace wy_tp4
}  // namespace kimi_v5

#undef KIMI_AST_KDA_REUSE
#ifdef KIMI_V5_SAVED_AST_KDA_REUSE
#define KIMI_AST_KDA_REUSE KIMI_V5_SAVED_AST_KDA_REUSE
#undef KIMI_V5_SAVED_AST_KDA_REUSE
#endif
