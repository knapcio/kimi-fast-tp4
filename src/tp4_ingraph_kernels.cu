// tp4_ingraph_kernels.cu — Stage 5b In-Graph Async NVMe Proxy & Hot/Cold Split Kernels
//
// Zero-spill, CUDA-Graph-capturable GPU kernels for overlapping hot expert compute
// with CPU io_uring NVMe DMA for cold experts on Grace Blackwell GB10 (sm_121a).

#include "tp4_ingraph_kernels.cuh"
#include <cuda_bf16.h>
#include <cstring>

namespace kimi {

namespace {

__device__ __forceinline__ uint64_t tp4_ld_acq_sys_u64(const volatile uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t tp4_ld_acq_sys_u32(const volatile uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void tp4_st_rel_sys_u64(volatile uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ const uint8_t* tp4_ld_relaxed_sys_ptr(const uint8_t* const* p) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return reinterpret_cast<const uint8_t*>(v);
}

__device__ __forceinline__ void tp4_fence_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

}  // namespace

__global__ __launch_bounds__(256, 1)
void tp4_split_hot_cold_and_ring_kernel(
    uint32_t layer_idx,
    const uint8_t* const* __restrict__ slot_ptrs_l,
    const ActiveExpertGroup* __restrict__ groups,
    const uint32_t* __restrict__ d_num_groups,
    ActiveExpertGroup* __restrict__ d_hot_groups,
    uint32_t* __restrict__ d_num_hot,
    ActiveExpertGroup* __restrict__ d_cold_groups,
    uint32_t* __restrict__ d_num_cold,
    Tp4ProxyDoorbell* __restrict__ doorbell,
    uint64_t* __restrict__ d_seq_counter)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    uint32_t ng = *d_num_groups;
    if (ng > kTp4MaxGroups) ng = kTp4MaxGroups;

    if (ng == 0u) {
        if (tid == 0u) {
            *d_num_hot  = 0u;
            *d_num_cold = 0u;
        }
        return;
    }

    __shared__ uint64_t sm_prev_seq;
    __shared__ uint32_t sm_hot_bm32[28];   // 28 * 32 = 896 bits (little-endian matches uint64_t[14])
    __shared__ uint32_t sm_cold_bm32[28];
    __shared__ uint32_t sm_warp_hot[8];
    __shared__ uint32_t sm_warp_cold[8];
    __shared__ uint32_t sm_total_hot;
    __shared__ uint32_t sm_total_cold;

    // 1. Wait for previous proxy request to complete before reusing doorbell or reading slot_ptrs_l.
    //    On layer 0 or normal inter-layer spacing, done_seq >= prev_seq is already satisfied (0 us wait).
    if (tid == 0u) {
        const uint64_t prev_seq = *d_seq_counter;
        sm_prev_seq = prev_seq;
        if (prev_seq > 0ull) {
            while (tp4_ld_acq_sys_u64(&doorbell->done_seq) < prev_seq) {
                __nanosleep(64u);
            }
        }
        sm_total_hot  = 0u;
        sm_total_cold = 0u;
    }
    if (tid < 28u) {
        sm_hot_bm32[tid]  = 0u;
        sm_cold_bm32[tid] = 0u;
    }
    __syncthreads();

    // 2. Deterministic order-preserving split into hot (resident) and cold (missing) groups
    for (uint32_t base = 0u; base < ng; base += 256u) {
        const uint32_t idx = base + tid;
        bool is_hot  = false;
        bool is_cold = false;
        if (idx < ng) {
            const uint32_t eid = groups[idx].expert_id;
            if (eid < KIMI_EXPERTS) {
                const uint8_t* p = tp4_ld_relaxed_sys_ptr(slot_ptrs_l + eid);
                if (p != nullptr) {
                    is_hot = true;
                    atomicOr(&sm_hot_bm32[eid >> 5u], 1u << (eid & 31u));
                } else {
                    is_cold = true;
                    atomicOr(&sm_cold_bm32[eid >> 5u], 1u << (eid & 31u));
                }
            }
        }

        const uint32_t hot_mask  = __ballot_sync(0xFFFFFFFFu, is_hot);
        const uint32_t cold_mask = __ballot_sync(0xFFFFFFFFu, is_cold);
        const uint32_t lane_lt   = (1u << lane) - 1u;
        const uint32_t my_hot_in_warp  = __popc(hot_mask  & lane_lt);
        const uint32_t my_cold_in_warp = __popc(cold_mask & lane_lt);

        if (lane == 0u) {
            sm_warp_hot[warp]  = __popc(hot_mask);
            sm_warp_cold[warp] = __popc(cold_mask);
        }
        __syncthreads();

        uint32_t warp_hot_off  = sm_total_hot;
        uint32_t warp_cold_off = sm_total_cold;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; w++) {
            if (w < warp) {
                warp_hot_off  += sm_warp_hot[w];
                warp_cold_off += sm_warp_cold[w];
            }
        }

        if (is_hot) {
            d_hot_groups[warp_hot_off + my_hot_in_warp] = groups[idx];
        } else if (is_cold) {
            d_cold_groups[warp_cold_off + my_cold_in_warp] = groups[idx];
        }

        __syncthreads();
        if (tid == 0u) {
            uint32_t ch = 0u, cc = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; w++) {
                ch += sm_warp_hot[w];
                cc += sm_warp_cold[w];
            }
            sm_total_hot  += ch;
            sm_total_cold += cc;
        }
        __syncthreads();
    }

    // 3. Thread 0 writes doorbell payload, advances monotonic seq, fences system-wide, and rings req_seq
    if (tid == 0u) {
        const uint32_t nh = sm_total_hot;
        const uint32_t nc = sm_total_cold;
        *d_num_hot  = nh;
        *d_num_cold = nc;

        doorbell->layer_idx = layer_idx;
        doorbell->num_hot   = nh;
        doorbell->num_cold  = nc;
        #pragma unroll
        for (uint32_t w = 0u; w < kTp4BitmapWords; w++) {
            const uint64_t hlo = sm_hot_bm32[2u * w];
            const uint64_t hhi = sm_hot_bm32[2u * w + 1u];
            doorbell->hot_bm[w] = hlo | (hhi << 32u);

            const uint64_t clo = sm_cold_bm32[2u * w];
            const uint64_t chi = sm_cold_bm32[2u * w + 1u];
            doorbell->cold_bm[w] = clo | (chi << 32u);
        }

        const uint64_t seq = sm_prev_seq + 1ull;
        *d_seq_counter = seq;
        __threadfence_system();
        tp4_st_rel_sys_u64(&doorbell->req_seq, seq);
    }
}

__global__ __launch_bounds__(32, 1)
void tp4_wait_cold_kernel(
    uint32_t* __restrict__ d_num_cold,
    const Tp4ProxyDoorbell* __restrict__ doorbell,
    const uint64_t* __restrict__ d_seq_counter,
    uint32_t* __restrict__ d_fault_out)
{
    if (threadIdx.x != 0u) return;
    if (*d_num_cold == 0u) return;

    const uint64_t target_seq = *d_seq_counter;
    while (tp4_ld_acq_sys_u64(&doorbell->done_seq) < target_seq) {
        __nanosleep(64u);
    }

    const uint32_t flt = tp4_ld_acq_sys_u32(&doorbell->fault);
    if (flt != 0u) {
        if (d_fault_out) *d_fault_out = flt;
        // Fail-safe: prevent subsequent cold FC1/Down from dereferencing nullptr slot_ptrs
        *d_num_cold = 0u;
    }
    tp4_fence_sys();
}

void launch_tp4_split_hot_cold_and_ring(
    uint32_t layer_idx,
    const uint8_t* const* slot_ptrs_l,
    const ActiveExpertGroup* groups,
    const uint32_t* d_num_groups,
    ActiveExpertGroup* d_hot_groups,
    uint32_t* d_num_hot,
    ActiveExpertGroup* d_cold_groups,
    uint32_t* d_num_cold,
    Tp4ProxyDoorbell* doorbell,
    uint64_t* d_seq_counter,
    cudaStream_t stream)
{
    tp4_split_hot_cold_and_ring_kernel<<<1u, 256u, 0u, stream>>>(
        layer_idx, slot_ptrs_l, groups, d_num_groups,
        d_hot_groups, d_num_hot, d_cold_groups, d_num_cold,
        doorbell, d_seq_counter);
    latch_launch_error(cudaGetLastError());
}

void launch_tp4_wait_cold(
    uint32_t* d_num_cold,
    const Tp4ProxyDoorbell* doorbell,
    const uint64_t* d_seq_counter,
    uint32_t* d_fault_out,
    cudaStream_t stream)
{
    tp4_wait_cold_kernel<<<1u, 32u, 0u, stream>>>(
        d_num_cold, doorbell, d_seq_counter, d_fault_out);
    latch_launch_error(cudaGetLastError());
}

namespace {

__device__ __forceinline__ float dot2_bf16_u32(uint32_t ax, uint32_t bx) {
    __nv_bfloat162 a2, b2;
    std::memcpy(&a2, &ax, sizeof(a2));
    std::memcpy(&b2, &bx, sizeof(b2));
    const float2 fa = __bfloat1622float2(a2);
    const float2 fb = __bfloat1622float2(b2);
    return fmaf(fa.x, fb.x, fa.y * fb.y);
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b) {
    return (dot2_bf16_u32(a.x, b.x) + dot2_bf16_u32(a.y, b.y)) +
           (dot2_bf16_u32(a.z, b.z) + dot2_bf16_u32(a.w, b.w));
}

__device__ __forceinline__ bool la_better(float va, uint32_t ea, float vb, uint32_t eb) {
    return (va > vb) || (va == vb && ea < eb);
}

}  // namespace

__global__ __launch_bounds__(256, 2)
void tp4_router_col_norm2_kernel(
    const __nv_bfloat16* __restrict__ w_router,
    uint32_t router_count,
    float* __restrict__ d_col_norm2)
{
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    if (col >= KIMI_HIDDEN) return;
    float sum2 = 0.0f;
    for (uint32_t r = 0u; r < router_count; r++) {
        const float v = __bfloat162float(w_router[size_t(r) * KIMI_HIDDEN + col]);
        sum2 = fmaf(v, v, sum2);
    }
    d_col_norm2[col] = sum2;
}

__global__ __launch_bounds__(128, 4)
void tp4_pack_router_sketch_kernel(
    const __nv_bfloat16* __restrict__ w_router,
    const uint16_t* __restrict__ d_sketch_cols,
    uint32_t router_count,
    float scale,
    __nv_bfloat16* __restrict__ d_out_w_sketch)
{
    const uint32_t r = blockIdx.x;
    const uint32_t k = threadIdx.x;
    if (r >= router_count || k >= kTp4SketchK) return;
    const uint32_t col = d_sketch_cols[k];
    const float v = __bfloat162float(w_router[size_t(r) * KIMI_HIDDEN + col]) * scale;
    d_out_w_sketch[size_t(r) * kTp4SketchK + k] = __float2bfloat16(v);
}

// Wave 6A: Ultra-fast (28-CTA parallel GEMV + last-CTA L2 top-16, 0-spill, CUDA-Graph-capturable)
// Each of 28 CTAs scores 32 experts (8 threads/expert, 128-byte coalesced LDG.E.128) in 1 pass across
// 28 SMs (~0.9 us memory read!), writes 32 floats to L2-resident d_la_scores[896], fences, and atomically
// increments d_la_done. The last CTA (zero spin-wait!) reads d_la_scores via __ldcg, extracts up to
// max_prefetch cold experts from top-16, and rings the non-blocking seqlock doorbell.
__global__ __launch_bounds__(256, 2)
void tp4_lookahead_ring_kernel(
    uint32_t target_moe_layer,
    const __nv_bfloat16* __restrict__ h_norm,
    const uint16_t* __restrict__ sketch_cols,
    const __nv_bfloat16* __restrict__ sketch_w,
    const float* __restrict__ sketch_bias,
    const uint8_t* const* __restrict__ next_slot_ptrs,
    uint32_t max_prefetch,
    Tp4ProxyDoorbell* __restrict__ doorbell,
    uint64_t* __restrict__ d_pf_seq_counter,
    float* __restrict__ d_la_scores,
    uint32_t* __restrict__ d_la_done)
{
    static_assert(KIMI_EXPERTS == 896u, "tp4_lookahead_ring_kernel assumes 896 experts");
    static_assert(kTp4SketchK == 128u, "tp4_lookahead_ring_kernel assumes K_SKETCH=128");

    if (max_prefetch == 0u) return;
    if (max_prefetch > kTp4LookaheadMaxK) max_prefetch = kTp4LookaheadMaxK;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    __shared__ __align__(16) __nv_bfloat16 sm_x[kTp4SketchK];
    __shared__ uint32_t sm_is_last;
    __shared__ float    sm_wv[8];
    __shared__ uint32_t sm_we[8];
    __shared__ uint32_t sm_win_e;
    __shared__ uint32_t sm_pf_cnt;
    __shared__ uint32_t sm_pf_eids[kTp4LookaheadMaxK];

    // 1. Gather 128 sketched channels of row-0 post-AttnRes normalized residual h_l into SMEM
    if (tid < kTp4SketchK) {
        const uint32_t col = sketch_cols[tid];
        sm_x[tid] = (col < KIMI_HIDDEN) ? h_norm[col] : __float2bfloat16(0.0f);
    }
    __syncthreads();

    // 2. Single-pass 32-expert tile per CTA (28 CTAs x 32 experts = 896 exact!)
    const uint32_t e = blockIdx.x * 32u + (tid >> 3u);
    const uint32_t g = tid & 7u;  // 8 threads per expert -> 128-byte coalesced LDG.E.128
    const uint4* sm_x_u4 = reinterpret_cast<const uint4*>(sm_x);
    const uint4* w_u4    = reinterpret_cast<const uint4*>(sketch_w + size_t(e) * kTp4SketchK);

    float acc = dot8_bf16_u4(sm_x_u4[g], w_u4[g]) + dot8_bf16_u4(sm_x_u4[g + 8u], w_u4[g + 8u]);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (g == 0u) {
        const float sig = 1.0f / (1.0f + __expf(-acc));
        const float bv  = sig + sketch_bias[e];
        d_la_scores[e] = isnan(bv) ? -1e38f : bv;
    }

    // 3. Fence CTA writes to L2 and elect the last finishing CTA (zero spin-wait!)
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t prev = atomicAdd(d_la_done, 1u);
        const uint32_t last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
        sm_is_last = last;
        if (last) {
            *d_la_done = 0u;
            sm_pf_cnt  = 0u;
        }
    }
    __syncthreads();
    if (!sm_is_last) return;

    // 4. Last CTA reads all 896 scores from L2 (__ldcg bypasses stale SM L1) into 4 scalar regs (0 spills!)
    float s0 = __ldcg(d_la_scores + tid);
    float s1 = __ldcg(d_la_scores + tid + 256u);
    float s2 = __ldcg(d_la_scores + tid + 512u);
    float s3 = (tid + 768u < KIMI_EXPERTS) ? __ldcg(d_la_scores + tid + 768u) : -1e38f;

    // 5. Deterministic top-16 extraction with early exit once max_prefetch cold experts are found
    for (uint32_t k = 0u; k < KIMI_TOP_K; k++) {
        float    bv = s0;
        uint32_t be = tid;
        if (la_better(s1, tid + 256u, bv, be)) { bv = s1; be = tid + 256u; }
        if (la_better(s2, tid + 512u, bv, be)) { bv = s2; be = tid + 512u; }
        if (la_better(s3, tid + 768u, bv, be)) { bv = s3; be = tid + 768u; }

        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            const float    ov = __shfl_xor_sync(0xFFFFFFFFu, bv, delta);
            const uint32_t oe = __shfl_xor_sync(0xFFFFFFFFu, be, delta);
            if (la_better(ov, oe, bv, be)) { bv = ov; be = oe; }
        }
        if (lane == 0u) {
            sm_wv[warp] = bv;
            sm_we[warp] = be;
        }
        __syncthreads();

        if (tid == 0u) {
            float    gv = sm_wv[0];
            uint32_t ge = sm_we[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; w++) {
                if (la_better(sm_wv[w], sm_we[w], gv, ge)) {
                    gv = sm_wv[w];
                    ge = sm_we[w];
                }
            }
            sm_win_e = ge;
            if (ge < KIMI_EXPERTS && sm_pf_cnt < max_prefetch) {
                const uint8_t* p = tp4_ld_relaxed_sys_ptr(next_slot_ptrs + ge);
                if (p == nullptr) {
                    sm_pf_eids[sm_pf_cnt++] = ge;
                }
            }
        }
        __syncthreads();

        if (sm_pf_cnt >= max_prefetch) break;

        const uint32_t we = sm_win_e;
        if (tid == we)        s0 = -1e38f;
        if (tid + 256u == we) s1 = -1e38f;
        if (tid + 512u == we) s2 = -1e38f;
        if (tid + 768u == we) s3 = -1e38f;
    }

    // 6. Non-blocking seqlock publish to separate cache line (never stalls on CPU!)
    if (tid == 0u && sm_pf_cnt > 0u) {
        const uint64_t base_seq = *d_pf_seq_counter;
        tp4_st_rel_sys_u64(&doorbell->prefetch_seq, base_seq + 1ull);
        __threadfence_system();

        doorbell->prefetch_layer = target_moe_layer;
        doorbell->prefetch_count = sm_pf_cnt;
        #pragma unroll
        for (uint32_t i = 0u; i < kTp4LookaheadMaxK; i++) {
            doorbell->prefetch_eids[i] = (i < sm_pf_cnt) ? sm_pf_eids[i] : 0u;
        }

        const uint64_t commit_seq = base_seq + 2ull;
        *d_pf_seq_counter = commit_seq;
        __threadfence_system();
        tp4_st_rel_sys_u64(&doorbell->prefetch_seq, commit_seq);
    }
}

void launch_tp4_router_col_norm2(
    const __nv_bfloat16* w_router,
    uint32_t router_count,
    float* d_col_norm2,
    cudaStream_t stream)
{
    if (!w_router || !d_col_norm2 || router_count == 0u) return;
    const uint32_t blocks = (KIMI_HIDDEN + 255u) / 256u;
    tp4_router_col_norm2_kernel<<<blocks, 256u, 0u, stream>>>(w_router, router_count, d_col_norm2);
    latch_launch_error(cudaGetLastError());
}

void launch_tp4_pack_router_sketch(
    const __nv_bfloat16* w_router,
    const uint16_t* d_sketch_cols,
    uint32_t router_count,
    float scale,
    __nv_bfloat16* d_out_w_sketch,
    cudaStream_t stream)
{
    if (!w_router || !d_sketch_cols || !d_out_w_sketch || router_count == 0u) return;
    tp4_pack_router_sketch_kernel<<<router_count, kTp4SketchK, 0u, stream>>>(
        w_router, d_sketch_cols, router_count, scale, d_out_w_sketch);
    latch_launch_error(cudaGetLastError());
}

void launch_tp4_lookahead_ring(
    uint32_t target_moe_layer,
    const __nv_bfloat16* h_norm,
    const uint16_t* d_sketch_cols_l,
    const __nv_bfloat16* d_sketch_w_l,
    const float* d_sketch_bias_l,
    const uint8_t* const* next_slot_ptrs,
    uint32_t max_prefetch,
    Tp4ProxyDoorbell* doorbell,
    uint64_t* d_pf_seq_counter,
    float* d_la_scores,
    uint32_t* d_la_done,
    cudaStream_t stream)
{
    if (max_prefetch == 0u || !h_norm || !d_sketch_cols_l || !d_sketch_w_l ||
        !d_sketch_bias_l || !next_slot_ptrs || !doorbell || !d_pf_seq_counter ||
        !d_la_scores || !d_la_done) return;
    tp4_lookahead_ring_kernel<<<28u, 256u, 0u, stream>>>(
        target_moe_layer, h_norm, d_sketch_cols_l, d_sketch_w_l, d_sketch_bias_l,
        next_slot_ptrs, max_prefetch, doorbell, d_pf_seq_counter, d_la_scores, d_la_done);
    latch_launch_error(cudaGetLastError());
}

}  // namespace kimi
