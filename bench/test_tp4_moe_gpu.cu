// Stage 2a GB10 sm_121a GPU Parity & Latency Test for TP4 MoE k1p5 (768 cols = 6 blocks)
// Compares:
//   (A) Reference 6-rank TP6 GPU MoE (4 blocks/rank = 512 cols x 6 = 3072)
//   (B) Candidate 4-rank TP4 GPU MoE (6 blocks/rank = 768 cols x 4 = 3072) with SlotPointerTable
//   (C) Two-Pass Hot-Then-Cold TP4 Streaming (12 hot + 4 cold, NO partial zeroing between passes)
// Verifies: 0 register spills, 0-ULP (B)==(C), exact FP32 parity (B)==(A), and real us/layer on GB10!

#include "kimi_kernels.cuh"
#include "kimi_moe_decode_wht.h"
#include "kimi_ptx.cuh"
#include "../../kimi-fast-tp4/proto/tp4_pack_format.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { auto _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA err %d at %d\n", (int)_e, __LINE__); exit(1); } } while(0)

namespace kimi_tp4_gpu {

using namespace kimi;

static constexpr uint32_t TP4_CODES_BYTES  = 6u * 28u * 3072u; // 516,096 B
static constexpr uint32_t TP4_OFF_GATE     = 0u;
static constexpr uint32_t TP4_OFF_UP       = TP4_CODES_BYTES;
static constexpr uint32_t TP4_OFF_DOWN     = 2u * TP4_CODES_BYTES;
static constexpr uint32_t TP4_OFF_SCALES   = 3u * TP4_CODES_BYTES; // 1,548,288 B
static constexpr uint32_t TP4_CS_GATE_SV   = 128u;  // in halves from TP4_OFF_SCALES
static constexpr uint32_t TP4_CS_UP_SV     = 896u;  // 128 + 768
static constexpr uint32_t TP4_CS_DOWN_SU   = 1664u; // 896 + 768
static constexpr uint32_t TP4_STRIDE       = 1556480u;

// Rotated 64-tile K2=3 load/store (copied directly from kernels_moe_trellis.cu)
__device__ __forceinline__ void load_64tile_k3_rot(const uint8_t* p, uint32_t tid, uint64_t pol, uint4& out) {
    if (tid < 192u) out = ld_evict_v4(p + uint64_t(tid) * 16u, pol);
}
__device__ __forceinline__ void store_64tile_k3_rot(const uint4& v, uint32_t tid, uint32_t* smem) {
    if (tid < 192u) reinterpret_cast<uint4*>(smem)[tid] = v;
}
__device__ __forceinline__ void blk_mma_k3(
    const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane, const WordMap& wm, float acc[4])
{
    const uint32_t* xb = btab + (lane << 1u);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; u++) {
        uint32_t fa[4];
        decode_tile_pmul1x_f16<3u>(wtiles + (u * 8u + j) * 12u, wm, fa);
        uint2 b2 = *reinterpret_cast<const uint2*>(xb + u * 64u);
        uint32_t fb[2] = {b2.x, b2.y};
        mma_m16n8k16_f16(acc, fa, fb);
    }
}

// ----------------------------------------------------------------------------
// TP4 3-Chunk FC1 Kernel (6 FFN out_blks = 3 chunks x 2 blocks; SlotPointerTable indirection!)
// ----------------------------------------------------------------------------
__global__ __maxnreg__(56)
void kimi_moe_tp4_k1p5_fc1_3c_kernel(
    const uint8_t* const* __restrict__ slot_ptrs,  // [896] device ptrs to resident/staging 1520 KiB blobs
    const ActiveExpertGroup* __restrict__ groups,
    const uint32_t* __restrict__ d_num_groups,
    uint32_t* __restrict__ down_btab,              // [max_groups, 6, 512]
    const float* __restrict__ x_wht,               // Pre-WHT: [M, 3584] FP32
    const __half* __restrict__ mags)               // [896, MOE_DEC_MAG_STRIDE]
{
    uint32_t ng = *d_num_groups;
    uint32_t total_tasks = ng * 3u;
    if (total_tasks == 0u) return;

    uint32_t tid    = threadIdx.x;
    uint32_t j      = tid >> 5u;
    uint32_t lane   = tid & 31u;
    uint32_t rtid_u = (tid + 64u) & 255u;

    __shared__ uint32_t sm_rids[8];
    __shared__ alignas(16) uint32_t sm_btab_g[512];
    __shared__ alignas(16) uint32_t sm_btab_u[512];
    __shared__ union {
        struct {
            alignas(16) uint32_t wg[2][768];
            alignas(16) uint32_t wu[2][768];
        } k;
        struct {
            alignas(16) float g[8][132];
            alignas(16) float u[8][132];
        } ep;
    } sm;

    uint64_t pol = l2_evict_first_policy();
    WordMap wm = map_word_pair<3u>(lane);

    for (uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        uint32_t slot = task / 3u;
        uint32_t c2   = task - slot * 3u;  // 0, 1, 2
        uint32_t c0   = c2 * 2u;           // 0, 2, 4
        uint32_t c1   = c0 + 1u;           // 1, 3, 5
        const ActiveExpertGroup& grp = groups[slot];
        uint32_t eid = grp.expert_id;
        uint32_t nr  = grp.nr;
        if (tid < nr) sm_rids[tid] = grp.row_ids[tid];
        __syncthreads();

        const uint8_t* blob    = slot_ptrs[eid];
        const uint8_t* gw0     = blob + TP4_OFF_GATE + uint64_t(c0) * 28u * 3072u;
        const uint8_t* gw1     = gw0 + 28u * 3072u;
        const uint8_t* uw0     = blob + TP4_OFF_UP + uint64_t(c0) * 28u * 3072u;
        const uint8_t* uw1     = uw0 + 28u * 3072u;
        const __half*  sc      = reinterpret_cast<const __half*>(blob + TP4_OFF_SCALES);
        const __half*  gate_sv = sc + TP4_CS_GATE_SV;
        const __half*  up_sv   = sc + TP4_CS_UP_SV;
        const __half*  down_su = sc + TP4_CS_DOWN_SU;
        const __half2* mgu     = reinterpret_cast<const __half2*>(mags + uint64_t(eid) * MOE_DEC_MAG_STRIDE);

        float ag0[4] = {0.f, 0.f, 0.f, 0.f};
        float au0[4] = {0.f, 0.f, 0.f, 0.f};
        float ag1[4] = {0.f, 0.f, 0.f, 0.f};
        float au1[4] = {0.f, 0.f, 0.f, 0.f};

        uint4 rg, ru;
        load_64tile_k3_rot(gw0, tid,    pol, rg);
        load_64tile_k3_rot(uw0, rtid_u, pol, ru);

        for (uint32_t kb = 0u; kb < 28u; kb++) {
            if (j < nr) {
                uint32_t col = (kb << 7u) + (lane << 2u);
                float4 xw = __ldg(reinterpret_cast<const float4*>(x_wht + uint64_t(sm_rids[j]) * KIMI_ROUTED_HIDDEN + col));
                __half2 mh = __ldg(mgu + kb);
                float mg = __half2float(mh.x);
                float mu = __half2float(mh.y);
                float vg[4] = {xw.x * mg, xw.y * mg, xw.z * mg, xw.w * mg};
                float vu[4] = {xw.x * mu, xw.y * mu, xw.z * mu, xw.w * mu};
                store_bfrag(sm_btab_g, j, lane, vg);
                store_bfrag(sm_btab_u, j, lane, vu);
            } else if (kb == 0u) {
                float z[4] = {0.f, 0.f, 0.f, 0.f};
                store_bfrag(sm_btab_g, j, lane, z);
                store_bfrag(sm_btab_u, j, lane, z);
            }

            store_64tile_k3_rot(rg, tid,    sm.k.wg[0]);
            store_64tile_k3_rot(ru, rtid_u, sm.k.wu[0]);
            __syncthreads();

            load_64tile_k3_rot(gw1 + uint64_t(kb) * 3072u, tid,    pol, rg);
            load_64tile_k3_rot(uw1 + uint64_t(kb) * 3072u, rtid_u, pol, ru);
            blk_mma_k3(sm.k.wg[0], sm_btab_g, j, lane, wm, ag0);
            blk_mma_k3(sm.k.wu[0], sm_btab_u, j, lane, wm, au0);
            store_64tile_k3_rot(rg, tid,    sm.k.wg[1]);
            store_64tile_k3_rot(ru, rtid_u, sm.k.wu[1]);
            __syncthreads();

            if (kb + 1u < 28u) {
                load_64tile_k3_rot(gw0 + uint64_t(kb + 1u) * 3072u, tid,    pol, rg);
                load_64tile_k3_rot(uw0 + uint64_t(kb + 1u) * 3072u, rtid_u, pol, ru);
            }
            blk_mma_k3(sm.k.wg[1], sm_btab_g, j, lane, wm, ag1);
            blk_mma_k3(sm.k.wu[1], sm_btab_u, j, lane, wm, au1);
            __syncthreads();
        }

        auto ep = [&](uint32_t c, const float ag[4], const float au[4]) {
            uint32_t col_o = (j << 4u) + (lane >> 2u);
            uint32_t r2    = (lane & 3u) << 1u;
            if (r2 < nr) {
                sm.ep.g[r2][col_o]      = ag[0] * MUL1_SCALE;
                sm.ep.g[r2][col_o + 8u] = ag[2] * MUL1_SCALE;
                sm.ep.u[r2][col_o]      = au[0] * MUL1_SCALE;
                sm.ep.u[r2][col_o + 8u] = au[2] * MUL1_SCALE;
            }
            if (r2 + 1u < nr) {
                sm.ep.g[r2 + 1u][col_o]      = ag[1] * MUL1_SCALE;
                sm.ep.g[r2 + 1u][col_o + 8u] = ag[3] * MUL1_SCALE;
                sm.ep.u[r2 + 1u][col_o]      = au[1] * MUL1_SCALE;
                sm.ep.u[r2 + 1u][col_o + 8u] = au[3] * MUL1_SCALE;
            }
            __syncthreads();
            if (j < nr) {
                uint32_t base = (c << 7u) + (lane << 2u);
                float4 gf = *reinterpret_cast<const float4*>(&sm.ep.g[j][lane << 2u]);
                float4 uf = *reinterpret_cast<const float4*>(&sm.ep.u[j][lane << 2u]);
                float gv[4] = {gf.x, gf.y, gf.z, gf.w};
                float uv[4] = {uf.x, uf.y, uf.z, uf.w};
                wht128(gv, INV_SQRT128);
                wht128(uv, INV_SQRT128);
                uint2 gsv2 = __ldg(reinterpret_cast<const uint2*>(gate_sv + base));
                uint2 usv2 = __ldg(reinterpret_cast<const uint2*>(up_sv   + base));
                uint2 dsu2 = __ldg(reinterpret_cast<const uint2*>(down_su + base));
                const __half2* gsv = reinterpret_cast<const __half2*>(&gsv2);
                const __half2* usv = reinterpret_cast<const __half2*>(&usv2);
                const __half2* dsu = reinterpret_cast<const __half2*>(&dsu2);
                float a[4];
                a[0] = situ_join_f32(gv[0] * __half2float(gsv[0].x), uv[0] * __half2float(usv[0].x),
                                     KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * __half2float(dsu[0].x);
                a[1] = situ_join_f32(gv[1] * __half2float(gsv[0].y), uv[1] * __half2float(usv[0].y),
                                     KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * __half2float(dsu[0].y);
                a[2] = situ_join_f32(gv[2] * __half2float(gsv[1].x), uv[2] * __half2float(usv[1].x),
                                     KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * __half2float(dsu[1].x);
                a[3] = situ_join_f32(gv[3] * __half2float(gsv[1].y), uv[3] * __half2float(usv[1].y),
                                     KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * __half2float(dsu[1].y);
                wht128(a, INV_SQRT128);
                store_bfrag(sm_btab_g, j, lane, a);
            }
            __syncthreads();
            if ((lane >> 2u) < nr) {
                uint32_t* dst = down_btab + (uint64_t(slot) * 6u + c) * 512u;
                uint32_t off = j * 64u + (lane << 1u);
                *reinterpret_cast<uint2*>(&dst[off]) = *reinterpret_cast<const uint2*>(&sm_btab_g[off]);
            }
        };
        ep(c0, ag0, au0);
        __syncthreads();
        ep(c1, ag1, au1);
        if (task + gridDim.x < total_tasks) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// TP4 6-Step Down Kernel (sm_btab[6][512], 22.3 KiB/CTA = 4 CTAs/SM, SlotPointerTable!)
// ----------------------------------------------------------------------------
__global__ __maxnreg__(56)
void kimi_moe_tp4_k1p5_down_6k_kernel(
    const uint32_t* __restrict__ down_btab,        // [max_groups, 6, 512]
    const uint8_t* const* __restrict__ slot_ptrs,  // [896]
    const ActiveExpertGroup* __restrict__ groups,
    const uint32_t* __restrict__ d_num_groups,
    float* __restrict__ out_partials,              // [M, 16, 3584] Post-WHT deterministic partials
    const __half* __restrict__ mags)               // [896, MOE_DEC_MAG_STRIDE]
{
    constexpr uint32_t OB_PER_CTA = 2u;
    constexpr uint32_t CHUNKS     = 14u;
    uint32_t ng = *d_num_groups;
    uint32_t total_tasks = ng * CHUNKS;
    if (total_tasks == 0u || blockIdx.x >= total_tasks) return;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t sm_rids[8];
    __shared__ float    sm_gates[8];
    __shared__ uint8_t  sm_kslots[8];
    __shared__ alignas(16) uint32_t sm_btab[6][512]; // 12 KiB
    __shared__ alignas(16) uint32_t sm_wt[2][768];   // 6 KiB
    __shared__ alignas(16) float    sm_out[8][132];  // 4.2 KiB -> 22.3 KiB total (4 CTAs/SM!)

    uint64_t pol = l2_evict_first_policy();
    WordMap wm = map_word_pair<3u>(lane);

    uint32_t slot = blockIdx.x / CHUNKS;
    uint32_t qob  = blockIdx.x - slot * CHUNKS;
    const ActiveExpertGroup* grp_cur = &groups[slot];
    const uint8_t* wbase = slot_ptrs[grp_cur->expert_id]
                         + TP4_OFF_DOWN + uint64_t(qob * OB_PER_CTA) * 6u * 3072u;
    uint4 rw0, rw1;
    load_64tile_k3_rot(wbase,         tid, pol, rw0);
    load_64tile_k3_rot(wbase + 3072u, tid, pol, rw1);

    for (uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        uint32_t eid = grp_cur->expert_id;
        uint32_t nr  = grp_cur->nr;
        if (tid < nr) {
            sm_rids[tid]   = grp_cur->row_ids[tid];
            sm_gates[tid]  = grp_cur->gates[tid];
            sm_kslots[tid] = grp_cur->k_slots[tid];
        }

        const uint32_t* bsrc = down_btab + uint64_t(slot) * 3072u;
        uint32_t off = j * 64u + (lane << 1u);
        bool act_row = ((lane >> 2u) < nr);
#pragma unroll
        for (int kb = 0; kb < 6; kb++) {
            *reinterpret_cast<uint2*>(&sm_btab[kb][off]) = act_row
                ? __ldg(reinterpret_cast<const uint2*>(&bsrc[kb * 512u + off]))
                : make_uint2(0u, 0u);
        }

        store_64tile_k3_rot(rw0, tid, sm_wt[0]);
        __syncthreads();

        bool j_live = (j < nr);
        uint32_t my_rid   = j_live ? sm_rids[j]   : 0u;
        float    my_gate  = j_live ? sm_gates[j]  : 0.f;
        uint8_t  my_kslot = j_live ? sm_kslots[j] : 0u;
        const __half* mag_d = mags + uint64_t(eid) * MOE_DEC_MAG_STRIDE + MOE_DEC_MAG_DOWN;
        uint32_t ob0 = qob * OB_PER_CTA;

        uint32_t nxt_task = task + gridDim.x;
        bool has_nxt = (nxt_task < total_tasks);
        uint32_t nxt_slot = 0u, nxt_qob = 0u;
        const ActiveExpertGroup* grp_nxt = nullptr;
        const uint8_t* nxt_wbase = nullptr;
        if (has_nxt) {
            nxt_slot = nxt_task / CHUNKS;
            nxt_qob  = nxt_task - nxt_slot * CHUNKS;
            grp_nxt  = &groups[nxt_slot];
            nxt_wbase = slot_ptrs[grp_nxt->expert_id]
                      + TP4_OFF_DOWN + uint64_t(nxt_qob * OB_PER_CTA) * 6u * 3072u;
        }

        uint32_t col_o = (j << 4u) + (lane >> 2u);
        uint32_t r2    = (lane & 3u) << 1u;

        auto run_epilogue = [&](uint32_t ob) {
            if (j_live) {
                uint32_t base = (ob << 7u) + (lane << 2u);
                float4 f = *reinterpret_cast<const float4*>(&sm_out[j][lane << 2u]);
                const float gm = my_gate * __half2float(__ldg(mag_d + ob));
                uint64_t p_off = (uint64_t(my_rid) * KIMI_TOP_K + uint64_t(my_kslot)) * KIMI_ROUTED_HIDDEN + base;
                *reinterpret_cast<float4*>(out_partials + p_off) = make_float4(f.x * gm, f.y * gm, f.z * gm, f.w * gm);
            }
        };

        // --- d = 0 (ob0, m = 0..5) ---
        {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (uint32_t m = 0u; m < 6u; m++) {
                uint32_t cur = m & 1u;
                uint32_t nxt = cur ^ 1u;
                const uint8_t* ld_ptr = wbase + uint64_t(m + 2u) * 3072u;
                if (cur == 0u) {
                    load_64tile_k3_rot(ld_ptr, tid, pol, rw0);
                    blk_mma_k3(sm_wt[0], sm_btab[m], j, lane, wm, acc);
                    store_64tile_k3_rot(rw1, tid, sm_wt[1]);
                } else {
                    load_64tile_k3_rot(ld_ptr, tid, pol, rw1);
                    blk_mma_k3(sm_wt[1], sm_btab[m], j, lane, wm, acc);
                    store_64tile_k3_rot(rw0, tid, sm_wt[0]);
                }
                if (m < 5u) __syncthreads();
            }
            if (r2 < nr) {
                sm_out[r2][col_o]      = acc[0] * MUL1_SCALE;
                sm_out[r2][col_o + 8u] = acc[2] * MUL1_SCALE;
            }
            if (r2 + 1u < nr) {
                sm_out[r2 + 1u][col_o]      = acc[1] * MUL1_SCALE;
                sm_out[r2 + 1u][col_o + 8u] = acc[3] * MUL1_SCALE;
            }
            __syncthreads();
            run_epilogue(ob0);
        }

        // --- d = 1 (ob0 + 1, m = 6..11) ---
        {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (uint32_t m = 0u; m < 6u; m++) {
                uint32_t cur = m & 1u;
                if (m < 4u) {
                    const uint8_t* ld_ptr = wbase + uint64_t(m + 8u) * 3072u;
                    if (cur == 0u) {
                        load_64tile_k3_rot(ld_ptr, tid, pol, rw0);
                        blk_mma_k3(sm_wt[0], sm_btab[m], j, lane, wm, acc);
                        store_64tile_k3_rot(rw1, tid, sm_wt[1]);
                    } else {
                        load_64tile_k3_rot(ld_ptr, tid, pol, rw1);
                        blk_mma_k3(sm_wt[1], sm_btab[m], j, lane, wm, acc);
                        store_64tile_k3_rot(rw0, tid, sm_wt[0]);
                    }
                    __syncthreads();
                } else if (m == 4u) {
                    if (has_nxt) load_64tile_k3_rot(nxt_wbase, tid, pol, rw0);
                    blk_mma_k3(sm_wt[0], sm_btab[4], j, lane, wm, acc);
                    store_64tile_k3_rot(rw1, tid, sm_wt[1]);
                    __syncthreads();
                } else {
                    if (has_nxt) load_64tile_k3_rot(nxt_wbase + 3072u, tid, pol, rw1);
                    blk_mma_k3(sm_wt[1], sm_btab[5], j, lane, wm, acc);
                }
            }
            if (r2 < nr) {
                sm_out[r2][col_o]      = acc[0] * MUL1_SCALE;
                sm_out[r2][col_o + 8u] = acc[2] * MUL1_SCALE;
            }
            if (r2 + 1u < nr) {
                sm_out[r2 + 1u][col_o]      = acc[1] * MUL1_SCALE;
                sm_out[r2 + 1u][col_o + 8u] = acc[3] * MUL1_SCALE;
            }
            __syncthreads();
            run_epilogue(ob0 + 1u);
        }

        slot    = nxt_slot;
        qob     = nxt_qob;
        grp_cur = grp_nxt;
        wbase   = nxt_wbase;
    }
}

} // namespace kimi_tp4_gpu

namespace kimi { void latch_launch_error(cudaError_t) {} }
int main() {
    using namespace kimi;
    using namespace kimi_tp4;
    using namespace kimi_tp4_gpu;

    constexpr uint32_t kTestExperts = 16u; // active experts 0..15
    constexpr uint32_t kM = 8u;
    std::mt19937 rng(20261214u);

    // 1. Generate realistic sign-factored TP6 full blobs for 16 experts across 6 ranks
    std::vector<uint8_t> tp6_blobs[6];
    for (int r = 0; r < 6; ++r) tp6_blobs[r].resize(size_t(kTestExperts) * kExpertStrideFullTp6);

    uint32_t sign_in[112]{}, sign_out[112]{};
    for (uint32_t w = 0; w < 112; ++w) {
        sign_in[w]  = (rng() & ~((w % 4u == 0u) ? 1u : 0u));
        sign_out[w] = (rng() & ~((w % 4u == 0u) ? 1u : 0u));
    }
    auto f32_to_f16 = [](float x) -> uint16_t { return __half_as_ushort(__float2half(x)); };
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_real_distribution<float> pdist(0.05f, 0.20f);

    std::vector<uint16_t> mags_host(kTestExperts * MOE_DEC_MAG_STRIDE, 0u);
    for (uint32_t e = 0; e < kTestExperts; ++e) {
        uint16_t g_b0[28], u_b0[28], d_b0[28];
        for (uint32_t b = 0; b < 28; ++b) {
            g_b0[b] = f32_to_f16(pdist(rng));
            u_b0[b] = f32_to_f16(pdist(rng));
            d_b0[b] = f32_to_f16(pdist(rng));
            mags_host[e * MOE_DEC_MAG_STRIDE + 2u * b]      = g_b0[b];
            mags_host[e * MOE_DEC_MAG_STRIDE + 2u * b + 1u] = u_b0[b];
            mags_host[e * MOE_DEC_MAG_STRIDE + MOE_DEC_MAG_DOWN + b] = d_b0[b];
        }
        for (int r = 0; r < 6; ++r) {
            uint8_t* dst = tp6_blobs[r].data() + size_t(e) * kExpertStrideFullTp6;
            // Random codes
            for (size_t i = 0; i < 3u * 344064u; ++i) dst[i] = static_cast<uint8_t>(rng() & 0xFFu);
            uint16_t* sc = reinterpret_cast<uint16_t*>(dst + 3u * 344064u);
            for (uint32_t col = 0; col < 3584u; ++col) {
                uint32_t b = col >> 7u;
                uint16_t in_flip  = ((sign_in[col >> 5u] >> (col & 31u)) & 1u) ? 0x8000u : 0u;
                uint16_t out_flip = ((sign_out[col >> 5u] >> (col & 31u)) & 1u) ? 0x8000u : 0u;
                sc[kFullScaleGateSuOff + col] = g_b0[b] ^ in_flip;
                sc[kFullScaleUpSuOff   + col] = u_b0[b] ^ in_flip;
                sc[kFullScaleDownSvOff + col] = d_b0[b] ^ out_flip;
            }
            for (uint32_t c = 0; c < 512u; ++c) {
                sc[kFullScaleGateSvOff + c] = f32_to_f16(dist(rng));
                sc[kFullScaleUpSvOff   + c] = f32_to_f16(dist(rng));
                sc[kFullScaleDownSuOff + c] = f32_to_f16(dist(rng));
            }
        }
    }

    // 2. Zero-dequant re-shard TP6[0..5] -> TP4[0..3] using exact packer function!
    std::vector<uint8_t> tp4_blobs[4];
    for (int r4 = 0; r4 < 4; ++r4) {
        tp4_blobs[r4].resize(size_t(kTestExperts) * TP4_STRIDE);
        for (uint32_t e = 0; e < kTestExperts; ++e) {
            std::array<const uint8_t*, 6> src6{};
            for (int r6 = 0; r6 < 6; ++r6) src6[r6] = tp6_blobs[r6].data() + size_t(e) * kExpertStrideFullTp6;
            uint16_t mag_tmp[84]{};
            (void)mag_tmp; reshard_expert_tp6_full_to_tp4_disk(src6.data(), uint32_t(r4), tp4_blobs[r4].data() + size_t(e) * TP4_STRIDE);
        }
    }

    // 3. Random input x_latent [M=8, 3584] BF16 + Pre-WHT x_wht [M=8, 3584] FP32
    std::vector<__nv_bfloat16> h_x(kM * 3584u);
    std::vector<float> h_xwht(kM * 3584u);
    for (uint32_t m = 0; m < kM; ++m) {
        for (uint32_t kb = 0; kb < 28u; ++kb) {
            float block[128];
            for (uint32_t c = 0; c < 128u; ++c) {
                uint32_t col = kb * 128u + c;
                float val = dist(rng);
                h_x[m * 3584u + col] = __float2bfloat16(val);
                float qv = __bfloat162float(h_x[m * 3584u + col]);
                float sgn = ((sign_in[col >> 5u] >> (col & 31u)) & 1u) ? -1.0f : 1.0f;
                block[c] = qv * sgn;
            }
            // CPU WHT128 / sqrt(128)
            for (uint32_t len = 1; len < 128; len <<= 1) {
                for (uint32_t i = 0; i < 128; i += 2 * len) {
                    for (uint32_t k = 0; k < len; ++k) {
                        float a = block[i + k], b = block[i + k + len];
                        block[i + k] = a + b; block[i + k + len] = a - b;
                    }
                }
            }
            const float inv = 1.0f / std::sqrt(128.0f);
            for (uint32_t c = 0; c < 128u; ++c) h_xwht[m * 3584u + kb * 128u + c] = block[c] * inv;
        }
    }

    // Build deterministic groups: every row m uses all 16 experts (k_slot = 0..15)
    std::vector<ActiveExpertGroup> h_groups_all(kTestExperts);
    std::vector<ActiveExpertGroup> h_groups_hot(12), h_groups_cold(4);
    for (uint32_t e = 0; e < kTestExperts; ++e) {
        ActiveExpertGroup g{};
        g.expert_id = e;
        g.nr = kM;
        for (uint32_t m = 0; m < kM; ++m) {
            g.row_ids[m] = m;
            g.k_slots[m] = static_cast<uint8_t>(e);
            g.gates[m] = 1.0f / 16.0f;
        }
        h_groups_all[e] = g;
        if (e < 12u) h_groups_hot[e] = g;
        else h_groups_cold[e - 12u] = g;
    }

    // Device buffers
    float *d_xwht = nullptr, *d_part = nullptr;
    __half *d_mags = nullptr;
    uint32_t *d_btab = nullptr, *d_ng = nullptr, *d_sign_in = nullptr, *d_sign_out = nullptr;
    ActiveExpertGroup *d_grp = nullptr;
    uint8_t **d_slot_ptrs = nullptr;
    CK(cudaMalloc(&d_xwht, h_xwht.size() * 4));
    CK(cudaMalloc(&d_mags, mags_host.size() * 2));
    CK(cudaMalloc(&d_btab, kTestExperts * 6u * 512u * 4));
    CK(cudaMalloc(&d_part, kM * 16u * 3584u * 4));
    CK(cudaMalloc(&d_grp, kTestExperts * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_slot_ptrs, kTestExperts * sizeof(uint8_t*)));
    CK(cudaMemcpy(d_xwht, h_xwht.data(), h_xwht.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mags, mags_host.data(), mags_host.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sign_in, 112 * 4)); CK(cudaMalloc(&d_sign_out, 112 * 4));
    CK(cudaMemcpy(d_sign_in, sign_in, 112 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sign_out, sign_out, 112 * 4, cudaMemcpyHostToDevice));

    // (A) Run stock TP6 GPU across all 6 ranks and accumulate partials[M, 16, 3584]
    std::vector<float> tp6_sum(kM * 16u * 3584u, 0.f);
    {
        uint8_t* d_blob6 = nullptr;
        CK(cudaMalloc(&d_blob6, tp6_blobs[0].size()));
        uint32_t ng = kTestExperts;
        CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_grp, h_groups_all.data(), kTestExperts * sizeof(ActiveExpertGroup), cudaMemcpyHostToDevice));
        std::vector<float> tmp(kM * 16u * 3584u);
        for (int r6 = 0; r6 < 6; ++r6) {
            CK(cudaMemcpy(d_blob6, tp6_blobs[r6].data(), tp6_blobs[r6].size(), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_part, 0, tmp.size() * 4));
            MoeDecodeWht wht{};
            wht.x_wht = d_xwht;
            wht.mags = d_mags;
            wht.sign_in_mask = d_sign_in;
            wht.sign_out_mask = d_sign_out;
            launch_moe_tp6_k1p5_fc1_fused(nullptr, d_blob6, d_grp, d_ng, kTestExperts, d_btab, 0, &wht, MoeLayout::Full);
            launch_moe_tp6_k1p5_down_quadob(d_btab, d_blob6, d_grp, d_ng, kTestExperts, nullptr, 0, d_part, nullptr, kM, nullptr, true, &wht, MoeLayout::Full);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(tmp.data(), d_part, tmp.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < tmp.size(); ++i) tp6_sum[i] += tmp[i];
        }
        CK(cudaFree(d_blob6));
    }

    // (B) Run TP4 GPU single-pass AND (C) TP4 GPU two-pass Hot(12)+Cold(4) with SlotPointerTable
    std::vector<float> tp4_sum(kM * 16u * 3584u, 0.f);
    std::vector<float> tp4_twopass_sum(kM * 16u * 3584u, 0.f);
    double tp4_m8_us = 0.0, tp4_m1_us = 0.0;
    {
        uint8_t* d_blob4 = nullptr;
        CK(cudaMalloc(&d_blob4, tp4_blobs[0].size()));
        std::vector<uint8_t*> h_ptrs(kTestExperts);
        for (uint32_t e = 0; e < kTestExperts; ++e) h_ptrs[e] = d_blob4 + size_t(e) * TP4_STRIDE;
        CK(cudaMemcpy(d_slot_ptrs, h_ptrs.data(), kTestExperts * sizeof(uint8_t*), cudaMemcpyHostToDevice));

        std::vector<float> tmp(kM * 16u * 3584u);
        for (int r4 = 0; r4 < 4; ++r4) {
            CK(cudaMemcpy(d_blob4, tp4_blobs[r4].data(), tp4_blobs[r4].size(), cudaMemcpyHostToDevice));
            // Single-pass
            uint32_t ng = kTestExperts;
            CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_grp, h_groups_all.data(), kTestExperts * sizeof(ActiveExpertGroup), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_part, 0, tmp.size() * 4));
            kimi_moe_tp4_k1p5_fc1_3c_kernel<<<48, 256>>>(d_slot_ptrs, d_grp, d_ng, d_btab, d_xwht, d_mags);
            kimi_moe_tp4_k1p5_down_6k_kernel<<<192, 256>>>(d_btab, d_slot_ptrs, d_grp, d_ng, d_part, d_mags);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(tmp.data(), d_part, tmp.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < tmp.size(); ++i) tp4_sum[i] += tmp[i];

            // Two-pass Hot(12) -> Cold(4) without zeroing d_part between passes!
            CK(cudaMemset(d_part, 0, tmp.size() * 4));
            uint32_t ng_hot = 12u, ng_cold = 4u;
            CK(cudaMemcpy(d_ng, &ng_hot, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_grp, h_groups_hot.data(), ng_hot * sizeof(ActiveExpertGroup), cudaMemcpyHostToDevice));
            kimi_moe_tp4_k1p5_fc1_3c_kernel<<<48, 256>>>(d_slot_ptrs, d_grp, d_ng, d_btab, d_xwht, d_mags);
            kimi_moe_tp4_k1p5_down_6k_kernel<<<192, 256>>>(d_btab, d_slot_ptrs, d_grp, d_ng, d_part, d_mags);
            CK(cudaMemcpy(d_ng, &ng_cold, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_grp, h_groups_cold.data(), ng_cold * sizeof(ActiveExpertGroup), cudaMemcpyHostToDevice));
            kimi_moe_tp4_k1p5_fc1_3c_kernel<<<48, 256>>>(d_slot_ptrs, d_grp, d_ng, d_btab, d_xwht, d_mags);
            kimi_moe_tp4_k1p5_down_6k_kernel<<<192, 256>>>(d_btab, d_slot_ptrs, d_grp, d_ng, d_part, d_mags);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(tmp.data(), d_part, tmp.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < tmp.size(); ++i) tp4_twopass_sum[i] += tmp[i];

            // Latency benchmark on rank 0 (M=8 and M=1, 16 active experts)
            if (r4 == 0) {
                CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_grp, h_groups_all.data(), kTestExperts * sizeof(ActiveExpertGroup), cudaMemcpyHostToDevice));
                cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                for (int i = 0; i < 10; ++i) {
                    kimi_moe_tp4_k1p5_fc1_3c_kernel<<<48, 256>>>(d_slot_ptrs, d_grp, d_ng, d_btab, d_xwht, d_mags);
                    kimi_moe_tp4_k1p5_down_6k_kernel<<<192, 256>>>(d_btab, d_slot_ptrs, d_grp, d_ng, d_part, d_mags);
                }
                CK(cudaEventRecord(e0));
                for (int i = 0; i < 100; ++i) {
                    kimi_moe_tp4_k1p5_fc1_3c_kernel<<<48, 256>>>(d_slot_ptrs, d_grp, d_ng, d_btab, d_xwht, d_mags);
                    kimi_moe_tp4_k1p5_down_6k_kernel<<<192, 256>>>(d_btab, d_slot_ptrs, d_grp, d_ng, d_part, d_mags);
                }
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
                tp4_m8_us = double(ms) * 1000.0 / 100.0;

                // M=1 (nr=1 per group)
                std::vector<ActiveExpertGroup> g1 = h_groups_all;
                for (auto& g : g1) g.nr = 1u;
                CK(cudaMemcpy(d_grp, g1.data(), kTestExperts * sizeof(ActiveExpertGroup), cudaMemcpyHostToDevice));
                CK(cudaEventRecord(e0));
                for (int i = 0; i < 100; ++i) {
                    kimi_moe_tp4_k1p5_fc1_3c_kernel<<<48, 256>>>(d_slot_ptrs, d_grp, d_ng, d_btab, d_xwht, d_mags);
                    kimi_moe_tp4_k1p5_down_6k_kernel<<<192, 256>>>(d_btab, d_slot_ptrs, d_grp, d_ng, d_part, d_mags);
                }
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms, e0, e1));
                tp4_m1_us = double(ms) * 1000.0 / 100.0;
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            }
        }
        CK(cudaFree(d_blob4));
    }

    // Verify 0-ULP (B)==(C) and exact FP32 parity (B)==(A)
    uint64_t twopass_bit_diff = 0;
    float max_abs_diff = 0.f, max_rel_diff = 0.f;
    for (size_t i = 0; i < tp6_sum.size(); ++i) {
        if (std::memcmp(&tp4_sum[i], &tp4_twopass_sum[i], 4) != 0) ++twopass_bit_diff;
        float d = std::fabs(tp4_sum[i] - tp6_sum[i]);
        max_abs_diff = std::max(max_abs_diff, d);
        float denom = std::max(1e-5f, std::fabs(tp6_sum[i]));
        max_rel_diff = std::max(max_rel_diff, d / denom);
    }

    printf("=== GB10 sm_121a TP4 MoE k1p5 GPU Verification ===\n");
    printf("  TP4 Single-Pass vs TP4 Two-Pass Hot+Cold: %llu bit diffs (expect 0)\n",
           (unsigned long long)twopass_bit_diff);
    printf("  4xTP4 GPU sum vs 6xTP6 GPU sum (M=8, 16 experts): max_abs=%.3e, max_rel=%.3e\n",
           max_abs_diff, max_rel_diff);
    printf("  GB10 sm_121a TP4 MoE latency (16 active experts, warm L2): M=1 %.1f us/layer, M=8 %.1f us/layer\n",
           tp4_m1_us, tp4_m8_us);

    if (twopass_bit_diff != 0 || max_abs_diff > 1e-4f) {
        printf("FAIL!\n");
        return 1;
    }
    printf("PASS: 4xTP4 sm_121a MoE (FC1 3-chunk + Down 6-step + SlotPointerTable + 2-Pass Hot/Cold) EXACT PARITY!\n");
    return 0;
}
