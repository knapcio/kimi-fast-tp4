#pragma once
// dsa_allfit_order.cuh — KIMI_WIDE_DECODE_ROWEXACT: position order for merged DSA rows whose candidates all fit.
//
// ctx_v6_dsa_merge_ranks_topk returns each row's keys sorted by (score DESC, position ASC). When the ranks hold no
// more than keep_k candidates for a row, every key is selected and only the order differs from the steps that skip
// DSA (committed + rows <= 2048), which read the committed keys in position order and then the staged ancestors
// (positions committed + depth). The MLA kernels accumulate keys in list order, so this kernel re-sorts such rows
// by position. Rows with more candidates than keep_k keep the score order. Included by src/engine_batch.cu and
// bench/test_wide_rowexact.cu; empty unless KIMI_WIDE_DECODE_ROWEXACT=1 (StartupDigest use_prefill_v7 bit 29).
#include "kimi_kernels.cuh"

#if KIMI_WIDE_DECODE_ROWEXACT
#include <cfloat>
#include <cstdint>
#include <cuda_runtime.h>
#include "kimi_ctx_v6.h"

namespace kimi {
namespace {

constexpr uint32_t kAllFitThreads = 1024u;

// One CTA per row: [M, keep_k] merged lists, [M, ranks] per-rank counts of the merge input.
__global__ __launch_bounds__(kAllFitThreads, 1)
void dsa_allfit_position_order_kernel(uint32_t* __restrict__ slots, uint32_t* __restrict__ pos,
                                      float* __restrict__ scores, const uint32_t* __restrict__ counts,
                                      const uint32_t* __restrict__ rank_counts, uint32_t ranks, uint32_t keep_k)
{
    __shared__ uint32_t sm_pos[CTX_V6_DSA_KEEP];
    __shared__ uint32_t sm_slot[CTX_V6_DSA_KEEP];
    __shared__ float sm_score[CTX_V6_DSA_KEEP];
    __shared__ uint32_t sm_total;
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        uint32_t total = 0u;
        for (uint32_t r = 0u; r < ranks; r++) total += rank_counts[uint64_t(row) * ranks + r];
        sm_total = total;
    }
    __syncthreads();
    const uint32_t n = sm_total;
    // CTA-uniform: lists cut at keep_k keep the score order, as does a count the merge did not report.
    if (n < 2u || n > keep_k || counts[row] != n) return;
    uint32_t width = 2u;
    while (width < n) width <<= 1u;
    const uint64_t base = uint64_t(row) * keep_k;
    for (uint32_t i = tid; i < width; i += kAllFitThreads) {
        const bool live = i < n;
        sm_pos[i]   = live ? pos[base + i] : CTX_V6_INVALID_SLOT;
        sm_slot[i]  = live ? slots[base + i] : CTX_V6_INVALID_SLOT;
        sm_score[i] = live ? scores[base + i] : -FLT_MAX;
    }
    __syncthreads();
    // Bitonic sort by position, ascending (positions of one row are distinct; padding sorts last).
    for (uint32_t k = 2u; k <= width; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t i = tid; i < width; i += kAllFitThreads) {
                const uint32_t o = i ^ j;
                if (o > i) {
                    const bool up = (i & k) == 0u;
                    if ((sm_pos[i] > sm_pos[o]) == up) {
                        const uint32_t tp = sm_pos[i];  sm_pos[i]  = sm_pos[o];  sm_pos[o]  = tp;
                        const uint32_t ts = sm_slot[i]; sm_slot[i] = sm_slot[o]; sm_slot[o] = ts;
                        const float    tc = sm_score[i]; sm_score[i] = sm_score[o]; sm_score[o] = tc;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (uint32_t i = tid; i < n; i += kAllFitThreads) {
        pos[base + i]    = sm_pos[i];
        slots[base + i]  = sm_slot[i];
        scores[base + i] = sm_score[i];
    }
}

}  // namespace

// Right after ctx_v6_dsa_merge_ranks_topk on the same arrays (rank_counts: its d_rank_counts, ranks: its num_ranks).
inline cudaError_t launch_dsa_allfit_position_order(uint32_t* slots, uint32_t* pos, float* scores,
                                                    const uint32_t* counts, const uint32_t* rank_counts,
                                                    uint32_t ranks, uint32_t rows, uint32_t keep_k,
                                                    cudaStream_t stream) {
    if (rows == 0u) return cudaSuccess;
    if (keep_k == 0u || keep_k > CTX_V6_DSA_KEEP || ranks == 0u) return cudaErrorInvalidValue;
    dsa_allfit_position_order_kernel<<<rows, kAllFitThreads, 0, stream>>>(slots, pos, scores, counts, rank_counts,
                                                                          ranks, keep_k);
    return cudaPeekAtLastError();
}

}  // namespace kimi
#endif
