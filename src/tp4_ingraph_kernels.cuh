#pragma once
// tp4_ingraph_kernels.cuh — Stage 5b In-Graph Async NVMe Proxy & Hot/Cold Split Kernels
//
// Enables full CUDA Graph capture for TP4 NVMe-streamed MoE decode without host syncs:
//   1. tp4_split_hot_cold_and_ring_kernel: splits ActiveExpertGroup[] into resident (hot)
//      and missing (cold) lists, builds exact 896-bit bitmaps (14 x uint64_t), advances
//      device-side monotonic sequence counter, and rings the HOST_NUMA proxy doorbell.
//   2. Hot pass (fc1_6c + down_6k) executes on GPU in parallel with CPU io_uring DMA of
//      cold experts.
//   3. tp4_wait_cold_kernel: returns immediately (0 us) if *d_num_cold == 0; otherwise
//      spins with system-scope acquire on doorbell->done_seq until cold DMA completes.
//   4. Cold pass (fc1_6c + down_6k + reduce) writes disjoint (row_id, k_slot) partials,
//      yielding 0-ULP bit-exact parity with single-pass execution.

#include "../include/kimi_fast.h"
#include "../include/kimi_kernels.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace kimi {

static constexpr uint32_t kTp4MaxGroups       = 1024u;
static constexpr uint32_t kTp4BitmapWords     = 14u;   // 14 * 64 = 896 experts
static constexpr uint32_t kTp4LookaheadLayers = 91u;   // MoE target layers 1..91 (layers[2..92])
static constexpr uint32_t kTp4SketchK         = 128u;  // Top-128 input channels per layer router sketch
static constexpr uint32_t kTp4LookaheadMaxK   = 4u;    // Max lookahead cold misses prefetched per layer

// Cache-line-separated doorbell living in HOST_NUMA VMM (accessible by both GPU and CPU
// with system-scope acquire/release ordering).
struct alignas(128) Tp4ProxyDoorbell {
    // Cache line 0: GPU -> CPU request doorbell (written by GPU with st.release.sys)
    alignas(128) volatile uint64_t req_seq;

    // Cache line 1: CPU -> GPU completion doorbell (written by CPU with __ATOMIC_RELEASE)
    alignas(128) volatile uint64_t done_seq;
    volatile uint32_t fault;           // Non-zero on NVMe / ring I/O fault (written before done_seq)
    uint32_t _pad_done[3];

    // Cache line 2+: GPU -> CPU payload (written by GPU before fence.acq_rel.sys + req_seq)
    alignas(128) uint32_t layer_idx;   // 0..91 (MoE layer index = l - 1)
    uint32_t num_hot;                  // Count of hot ActiveExpertGroup entries
    uint32_t num_cold;                 // Count of cold ActiveExpertGroup entries
    uint32_t _pad_payload;
    uint64_t hot_bm[kTp4BitmapWords];  // 112 B: sorted bitmask of hot experts (0..895)
    uint64_t cold_bm[kTp4BitmapWords]; // 112 B: sorted bitmask of cold experts (0..895)

    // Cache line 4: GPU -> CPU non-blocking lookahead prefetch seqlock doorbell (Wave 6A)
    // Separate cache line from req_seq/done_seq; odd=GPU writing, even=committed snapshot.
    alignas(128) volatile uint64_t prefetch_seq;
    uint32_t prefetch_layer;                      // Target MoE layer index (1..91)
    uint32_t prefetch_count;                      // 0..kTp4LookaheadMaxK
    uint32_t prefetch_eids[kTp4LookaheadMaxK];    // Predicted cold expert IDs
    uint32_t _pad_pf[2];
};

static_assert(sizeof(Tp4ProxyDoorbell) <= 640u, "Tp4ProxyDoorbell fits in 5 cache lines");

// Per-engine device scratch buffers for CUDA-Graph-capturable two-pass hot/cold execution.
struct Tp4InGraphScratch {
    ActiveExpertGroup* d_hot_groups  = nullptr;  // [kTp4MaxGroups]
    uint32_t*          d_num_hot     = nullptr;  // [1]
    ActiveExpertGroup* d_cold_groups = nullptr;  // [kTp4MaxGroups]
    uint32_t*          d_num_cold    = nullptr;  // [1]
    uint64_t*          d_seq_counter    = nullptr;  // [1] device monotonic seq (init 0)
    uint32_t*          d_fault_out      = nullptr;  // [1] latched fault status (init 0)
    uint64_t*          d_pf_seq_counter = nullptr;  // [1] device monotonic lookahead seqlock counter (init 0)
    float*             d_la_scores      = nullptr;  // [896] L2-resident lookahead score scratch (3.5 KiB)
    uint32_t*          d_la_done        = nullptr;  // [1] multi-CTA arrival counter (init 0)

    bool alloc() {
        free();
        if (cudaMalloc(&d_hot_groups,     size_t(kTp4MaxGroups) * sizeof(ActiveExpertGroup)) != cudaSuccess) { free(); return false; }
        if (cudaMalloc(&d_num_hot,        sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
        if (cudaMalloc(&d_cold_groups,    size_t(kTp4MaxGroups) * sizeof(ActiveExpertGroup)) != cudaSuccess) { free(); return false; }
        if (cudaMalloc(&d_num_cold,       sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
        if (cudaMalloc(&d_seq_counter,    sizeof(uint64_t)) != cudaSuccess) { free(); return false; }
        if (cudaMalloc(&d_fault_out,      sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
        if (cudaMalloc(&d_pf_seq_counter, sizeof(uint64_t)) != cudaSuccess) { free(); return false; }
        if (cudaMalloc(&d_la_scores,      size_t(KIMI_EXPERTS) * sizeof(float)) != cudaSuccess) { free(); return false; }
        if (cudaMalloc(&d_la_done,        sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
        if (cudaMemset(d_num_hot,        0, sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
        if (cudaMemset(d_num_cold,       0, sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
        if (cudaMemset(d_seq_counter,    0, sizeof(uint64_t)) != cudaSuccess) { free(); return false; }
        if (cudaMemset(d_fault_out,      0, sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
        if (cudaMemset(d_pf_seq_counter, 0, sizeof(uint64_t)) != cudaSuccess) { free(); return false; }
        if (cudaMemset(d_la_scores,      0, size_t(KIMI_EXPERTS) * sizeof(float)) != cudaSuccess) { free(); return false; }
        if (cudaMemset(d_la_done,        0, sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
        return true;
    }

    void free() {
        if (d_hot_groups)     { cudaFree(d_hot_groups);     d_hot_groups     = nullptr; }
        if (d_num_hot)        { cudaFree(d_num_hot);        d_num_hot        = nullptr; }
        if (d_cold_groups)    { cudaFree(d_cold_groups);    d_cold_groups    = nullptr; }
        if (d_num_cold)       { cudaFree(d_num_cold);       d_num_cold       = nullptr; }
        if (d_seq_counter)    { cudaFree(d_seq_counter);    d_seq_counter    = nullptr; }
        if (d_fault_out)      { cudaFree(d_fault_out);      d_fault_out      = nullptr; }
        if (d_pf_seq_counter) { cudaFree(d_pf_seq_counter); d_pf_seq_counter = nullptr; }
        if (d_la_scores)      { cudaFree(d_la_scores);      d_la_scores      = nullptr; }
        if (d_la_done)        { cudaFree(d_la_done);        d_la_done        = nullptr; }
    }
};

#ifdef __CUDACC__
__global__ void tp4_split_hot_cold_and_ring_kernel(
    uint32_t layer_idx,
    const uint8_t* const* __restrict__ slot_ptrs_l,
    const ActiveExpertGroup* __restrict__ groups,
    const uint32_t* __restrict__ d_num_groups,
    ActiveExpertGroup* __restrict__ d_hot_groups,
    uint32_t* __restrict__ d_num_hot,
    ActiveExpertGroup* __restrict__ d_cold_groups,
    uint32_t* __restrict__ d_num_cold,
    Tp4ProxyDoorbell* __restrict__ doorbell,
    uint64_t* __restrict__ d_seq_counter);

__global__ void tp4_wait_cold_kernel(
    uint32_t* __restrict__ d_num_cold,
    const Tp4ProxyDoorbell* __restrict__ doorbell,
    const uint64_t* __restrict__ d_seq_counter,
    uint32_t* __restrict__ d_fault_out);
#endif

// Host launch wrappers (CUDA Graph capturable)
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
    cudaStream_t stream);

void launch_tp4_wait_cold(
    uint32_t* d_num_cold,
    const Tp4ProxyDoorbell* doorbell,
    const uint64_t* d_seq_counter,
    uint32_t* d_fault_out,
    cudaStream_t stream);

// Wave 6A: Boot-time top-128 channel router sketch builders
void launch_tp4_router_col_norm2(
    const __nv_bfloat16* w_router,
    uint32_t router_count,
    float* d_col_norm2,
    cudaStream_t stream);

void launch_tp4_pack_router_sketch(
    const __nv_bfloat16* w_router,
    const uint16_t* d_sketch_cols,
    uint32_t router_count,
    float scale,
    __nv_bfloat16* d_out_w_sketch,
    cudaStream_t stream);

// Wave 6A: Ultra-fast (< 3 us, 0-spill, CUDA-Graph-capturable) L -> L+1 lookahead sketch kernel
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
    cudaStream_t stream);

}  // namespace kimi
