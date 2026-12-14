// rdma_quarter_epilogue.cuh — Private RDMA quarter-tile direct-staging epilogue helper
// shared by compressed dense GEMV dispatchers (src/z2b_dense.cu, src/kernels_turbo_w4a8.cu).
//
// Contract matches src/kernels_dense_fp8.cu (kimi_mxfp8_gemv_q4_kernel) 100%:
//   - Active iff rdma != nullptr && rdma->stage_buf != nullptr && num_segs == 1u
//     && (d_state != nullptr || explicit_m <= KIMI_MAX_DECODE_M).
//   - Row-major BF16 stores: stage_buf[uint64_t(r) * N + col] = __float2bfloat16_rn(sum).
//   - Quarter doorbell: each CTA covering [n_cta, n_cta + ROWS_CTA) inside quarter q = n_cta / q_cols
//     executes __syncthreads(), fence_sys() (fence.acq_rel.sys), atomicAdd(quarter_counters + q, 1u),
//     and the final CTA of quarter q resets quarter_counters[q] = 0u and issues
//     st.release.sys.global.u64 [proxy_doorbell + q], uint64_t(seq).
//   - Host validation guarantees ROWS_CTA divides q_cols = N / KIMI_RDMA_QUARTERS whenever
//     quarter_counters is non-null, so every quarter has an exact non-straddling CTA count.
#pragma once

#include <cstdint>

#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"

namespace kimi {

inline bool rdma_quarter_active(const RdmaQuarterHook* rdma, uint32_t num_segs,
                                const KimiStepState* d_state, uint32_t explicit_m) {
    return rdma != nullptr && rdma->stage_buf != nullptr && num_segs == 1u &&
           (d_state != nullptr || explicit_m <= KIMI_MAX_DECODE_M);
}

inline bool rdma_quarter_validate(const RdmaQuarterHook& rh, uint32_t N, uint32_t min_rows_cta = 8u) {
    if (!rh.stage_buf || (reinterpret_cast<uintptr_t>(rh.stage_buf) & 1u) != 0u) return false;
    if (rh.quarter_counters) {
        if ((reinterpret_cast<uintptr_t>(rh.quarter_counters) & 3u) != 0u) return false;
        const uint32_t unit = KIMI_RDMA_QUARTERS * min_rows_cta;
        if (N < unit || (N % unit) != 0u) return false;
    }
    if (rh.proxy_doorbell && (reinterpret_cast<uintptr_t>(rh.proxy_doorbell) & 7u) != 0u) return false;
    return true;
}

template <uint32_t ROWS_CTA>
__device__ __forceinline__ void rdma_quarter_epilogue_commit(
    const RdmaQuarterHook& rdma,
    uint32_t segs_num,
    uint32_t N,
    uint32_t n_cta)
{
    if (rdma.stage_buf != nullptr && segs_num == 1u) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t q_cols = N / KIMI_RDMA_QUARTERS;
            if (q_cols > 0u) {
                const uint32_t q = n_cta / q_cols;
                if (q < KIMI_RDMA_QUARTERS) {
                    const uint32_t ctas_per_q = (q_cols + ROWS_CTA - 1u) / ROWS_CTA;
                    fence_sys();
                    if (rdma.quarter_counters) {
                        const uint32_t done = atomicAdd(rdma.quarter_counters + q, 1u) + 1u;
                        if (done == ctas_per_q) {
                            rdma.quarter_counters[q] = 0u;
                            if (rdma.proxy_doorbell) {
                                asm volatile("st.release.sys.global.u64 [%0], %1;"
                                             :: "l"(rdma.proxy_doorbell + q), "l"(uint64_t(rdma.seq))
                                             : "memory");
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace kimi
