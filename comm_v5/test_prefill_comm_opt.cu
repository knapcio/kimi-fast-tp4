// comm_v5/test_prefill_comm_opt.cu — 6-Rank Single-GPU SimMesh Bit-Exactness & Wire-Budget Test
// for KIMI_PREFILL_COMM_OPT (3,820-row cold prefill chunk at 32K, 4 MiB peer slice).
//
// Verifies all 5 lossless prefill communication optimizations against release/v1.5.2-prep baselines:
//   [1] 16-group (128-key) certified global-floor DSA wire trim + comm_dsa_owner_merge (0 differing positions)
//   [2] Replicated-head + current-chunk skip in sharded prefix KV bulk gather (0 differing BF16 bits)
//   [3] Compact winning-only router wire ({gate, id} 8 B vs 12 B, zero receive sort) + H0/H1 slots (0 diff bits)
//   [4] Slot-aligned ping-pong split (pp_M0=1728 1-wave sp_rs_add_bf16 vs 1792 2-wave: 0 diff bits, -93 waves/chunk)
//   [5] Split-half [H0_own | H1_own] MoE Down RS + sp_ag_mxfp8(H0/H1) vs flat-M (0 diff FP32/MXFP8 bits)
// Prints actual SimMesh ring outbound bytes/calls before & after and 93-layer 3,820-row @ 32K predicted ms.
#include "kimi_comm_v5.h"
#include "comm_prefill_v5.cuh"
#include "prefill_comm_opt.h"
#include "router_rows.h"
#include "../sched_v7/sched_page.h"
#include "../prefill_v7/dsa_threshold.h"
#include "../include/kimi_fast.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                                            \
    do {                                                                                            \
        cudaError_t _e = (expr);                                                                    \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,           \
                         cudaGetErrorString(_e));                                                   \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

#define CHECK_TRUE(cond, ...)                                                                       \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: ", __FILE__, __LINE__);                         \
            std::fprintf(stderr, __VA_ARGS__);                                                      \
            std::fprintf(stderr, "\n");                                                             \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

constexpr uint32_t kRanks    = 6u;
constexpr uint32_t kPeerB    = 4u << 20u;
constexpr uint32_t kHidden   = 7168u;
constexpr uint32_t kRouted   = 3584u;
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
constexpr uint32_t kTopK     = 16u;
#endif
#if KIMI_DSA_GLOBAL_THRESHOLD
constexpr uint32_t kIdxKeep  = 2048u;
#endif

inline uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

inline uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

struct RingDelta {
    uint64_t calls = 0ull;
    uint64_t bytes = 0ull;  // Total rank-0 outbound wire bytes (5 peers, excluding self)
};

uint64_t read_tail(const CommV5DevMem& m) {
    uint64_t t = 0ull;
    CHECK_CUDA(cudaMemcpy(&t, &m.gpu_ctl->work_tail, sizeof(t), cudaMemcpyDeviceToHost));
    return t;
}

RingDelta measure_ring_delta(const CommV5DevMem& m, uint64_t t0, uint64_t t1) {
    RingDelta d{};
    for (uint64_t idx = t0; idx < t1; idx++) {
        const CommV5WorkItem& w = m.ctl->ring[idx % COMM_V5_RING_CAP];
        d.calls++;
        const uint32_t rows = (w.flags >> 16u) & 0xFFFFu;
        if (w.op == COMM_V5_OP_PREFILL_SCATTER) {
            for (uint32_t p = 0u; p < m.ranks; p++) {
                if (p == m.rank) continue;
                d.bytes += uint64_t(kimi_comm_v5_owner_row_count(p, rows, m.ranks)) * w.bytes;
            }
        } else if (w.op == COMM_V5_OP_PREFILL_GATHER) {
            const uint64_t my_b = uint64_t(kimi_comm_v5_owner_row_count(m.rank, rows, m.ranks)) * w.bytes;
            d.bytes += my_b * (m.ranks - 1u);
        } else if (w.op == COMM_V5_OP_ALLGATHER_BULK) {
            d.bytes += uint64_t(w.bytes) * (m.ranks - 1u);
        } else if (w.op == COMM_V5_OP_PREFILL_COL_SCAT) {
            for (uint32_t p = 0u; p < m.ranks; p++) {
                if (p == m.rank) continue;
                d.bytes += uint64_t(m.ctl->pf_peer_bytes[w.slot][p]);
            }
        }
    }
    return d;
}

// Local device helper matching pf_copy_local_repl_kv_kernel for Test [2]
__global__ void test_copy_repl_mla_kernel(
    const __nv_bfloat16* mla_base, uint64_t mla_stride, uint32_t max_local_pages, uint32_t world,
    const uint32_t* seq_gpages, const uint32_t* repl_lps, uint32_t repl_cnt, uint32_t prefix_len,
    __nv_bfloat16* out_mla)
{
    const uint32_t tid = threadIdx.x, sub = tid >> 7u, ltid = tid & 127u;
    for (uint32_t t = (blockIdx.x << 1u) + sub; t < repl_cnt * 256u; t += (gridDim.x << 1u)) {
        const uint32_t lp = repl_lps[t >> 8u], off = t & 255u, pos = (lp << 8u) + off;
        if (pos >= prefix_len) continue;
        const uint32_t local_p = sched_page_local_index(seq_gpages[lp], world);
        if (local_p < max_local_pages && ltid < 72u) {
            reinterpret_cast<uint4*>(out_mla + uint64_t(pos) * 576ull)[ltid] =
                reinterpret_cast<const uint4*>(mla_base + uint64_t(local_p) * mla_stride + uint64_t(off) * 576ull)[ltid];
        }
    }
}

// ============================================================================
// [Test 1] 16-group Certified Global-Floor DSA Wire Trim + Owner Merge (6 ranks)
// ============================================================================
#if KIMI_DSA_GLOBAL_THRESHOLD
static uint32_t test1_dsa_wire_trim(CommV5SimMesh* mesh, cudaStream_t* streams,
                                    RingDelta& out_base, RingDelta& out_opt)
{
    constexpr uint32_t Q = 256u;  // 1 slab representative (scales linearly to 3820 rows x 24 MLA layers)
    uint32_t seed = 0x11223344u;

    std::vector<std::vector<float>> h_sc(kRanks, std::vector<float>(size_t(Q) * kIdxKeep));
    std::vector<std::vector<uint32_t>> h_pos(kRanks, std::vector<uint32_t>(size_t(Q) * kIdxKeep));
    std::vector<float> samp16(size_t(kRanks) * Q * kimi_v7::dsa_wire_sample_count);

    for (uint32_t r = 0u; r < kRanks; r++) {
        for (uint32_t q = 0u; q < Q; q++) {
            std::vector<std::pair<float, uint32_t>> tmp(kIdxKeep);
            for (uint32_t i = 0u; i < kIdxKeep; i++) {
                float v = float(int32_t(lcg(seed) >> 8u)) / float(1u << 23u);
                uint32_t gp = (i * kRanks + r) * 2u + (q & 1u);
                tmp[i] = {v, gp};
            }
            std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            for (uint32_t i = 0u; i < kIdxKeep; i++) {
                h_sc[r][size_t(q) * kIdxKeep + i]  = tmp[i].first;
                h_pos[r][size_t(q) * kIdxKeep + i] = tmp[i].second;
            }
            for (uint32_t g = 0u; g < kimi_v7::dsa_wire_sample_count; g++) {
                samp16[(size_t(r) * Q + q) * kimi_v7::dsa_wire_sample_count + g] =
                    tmp[(g + 1u) * kimi_v7::dsa_wire_group_size - 1u].first;
            }
        }
    }

    // Compute exact 16-group certified global floor & trimmed width (identical to device kernels)
    uint32_t trim_width = 0u;
    for (uint32_t q = 0u; q < Q; q++) {
        const float fl = kimi_v7::dsa_wire_floor(
            &samp16[size_t(q) * kimi_v7::dsa_wire_sample_count], Q * kimi_v7::dsa_wire_sample_count);
        for (uint32_t r = 0u; r < kRanks; r++) {
            const uint32_t w = kimi_v7::dsa_prefix_width(&h_sc[r][size_t(q) * kIdxKeep], fl);
            if (w > trim_width) trim_width = w;
        }
    }
    CHECK_TRUE(trim_width > 0u && trim_width < 600u, "unexpected trim_width=%u", trim_width);

    auto run_scatter_merge = [&](uint32_t wire_k, std::vector<uint32_t>& out_r0_win, RingDelta& rd) {
        float* d_sc[kRanks]{};
        uint32_t* d_pos[kRanks]{};
        void* d_pairs[kRanks]{};
        uint32_t* d_own_pos[kRanks]{};
        uint32_t* d_out_pos[kRanks]{};
        for (uint32_t r = 0u; r < kRanks; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, Q, kRanks);
            std::vector<float> psc(size_t(Q) * wire_k);
            std::vector<uint32_t> ppo(size_t(Q) * wire_k);
            for (uint32_t q = 0u; q < Q; q++) {
                std::memcpy(&psc[size_t(q) * wire_k], &h_sc[r][size_t(q) * kIdxKeep], wire_k * sizeof(float));
                std::memcpy(&ppo[size_t(q) * wire_k], &h_pos[r][size_t(q) * kIdxKeep], wire_k * sizeof(uint32_t));
            }
            CHECK_CUDA(cudaMalloc(&d_sc[r], psc.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_pos[r], ppo.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_pairs[r], size_t(kRanks) * my_r * wire_k * 8u));
            CHECK_CUDA(cudaMalloc(&d_own_pos[r], size_t(my_r) * kIdxKeep * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_out_pos[r], size_t(Q) * kIdxKeep * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemcpy(d_sc[r], psc.data(), psc.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos[r], ppo.data(), ppo.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }

        const CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(mesh, 0u);
        const uint64_t t0 = read_tail(m0);
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_dsa_owner_scatter_send(&m, d_sc[r], d_pos[r], Q, wire_k, 0u, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_dsa_owner_scatter_wait(&m, d_pairs[r], Q, wire_k, 0u, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        // Host exact rank-ordered merge on owner rows (mirrors dsa_merge_ranks_topk2048_v7_kernel)
        for (uint32_t r = 0u; r < kRanks; r++) {
            const uint32_t my_r = kimi_comm_v5_owner_row_count(r, Q, kRanks);
            struct SP { float s; uint32_t p; };
            std::vector<SP> pairs(size_t(kRanks) * my_r * wire_k);
            CHECK_CUDA(cudaMemcpy(pairs.data(), d_pairs[r], pairs.size() * sizeof(SP), cudaMemcpyDeviceToHost));
            std::vector<uint32_t> merged(size_t(my_r) * kIdxKeep);
            for (uint32_t lr = 0u; lr < my_r; lr++) {
                std::vector<SP> row_all;
                row_all.reserve(size_t(kRanks) * wire_k);
                for (uint32_t rk = 0u; rk < kRanks; rk++) {
                    const SP* p = &pairs[(size_t(rk) * my_r + lr) * wire_k];
                    row_all.insert(row_all.end(), p, p + wire_k);
                }
                std::partial_sort(row_all.begin(), row_all.begin() + kIdxKeep, row_all.end(),
                                  [](const SP& a, const SP& b) {
                                      return (a.s != b.s) ? (a.s > b.s) : (a.p < b.p);
                                  });
                for (uint32_t k = 0u; k < kIdxKeep; k++) merged[size_t(lr) * kIdxKeep + k] = row_all[k].p;
            }
            CHECK_CUDA(cudaMemcpy(d_own_pos[r], merged.data(), merged.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_dsa_pos_gather_send(&m, d_own_pos[r], Q, kIdxKeep, 1u, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_dsa_pos_gather_wait(&m, d_out_pos[r], Q, kIdxKeep, 1u, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        rd = measure_ring_delta(m0, t0, read_tail(m0));

        out_r0_win.resize(size_t(Q) * kIdxKeep);
        CHECK_CUDA(cudaMemcpy(out_r0_win.data(), d_out_pos[0], out_r0_win.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t r = 1u; r < kRanks; r++) {
            std::vector<uint32_t> other(size_t(Q) * kIdxKeep);
            CHECK_CUDA(cudaMemcpy(other.data(), d_out_pos[r], other.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK_TRUE(other == out_r0_win, "Test 1 rank %u output diverged", r);
            CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "Test 1 sim error");
        }
        for (uint32_t r = 0u; r < kRanks; r++) {
            cudaFree(d_sc[r]); cudaFree(d_pos[r]); cudaFree(d_pairs[r]); cudaFree(d_own_pos[r]); cudaFree(d_out_pos[r]);
        }
    };

    std::vector<uint32_t> ref_win, opt_win;
    run_scatter_merge(kIdxKeep, ref_win, out_base);

    // Measure actual SimMesh sample-gather + width-word gather (identical to gather_dsa_words in bridge)
    const CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(mesh, 0u);
    float *d_s_in[kRanks]{}, *d_s_out[kRanks]{};
    uint32_t *d_w_in[kRanks]{}, *d_w_out[kRanks]{};
    const uint32_t s_words = kimi_v7::dsa_wire_sample_count;
    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_CUDA(cudaMalloc(&d_s_in[r], size_t(Q) * s_words * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_s_out[r], size_t(kRanks) * Q * s_words * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_w_in[r], sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_w_out[r], size_t(kRanks) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_s_in[r], &samp16[size_t(r) * Q * s_words], size_t(Q) * s_words * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w_in[r], &trim_width, sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    const uint64_t tg0 = read_tail(m0);
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_bf16_send(&m, reinterpret_cast<const __nv_bfloat16*>(d_s_in[r]),
                                             nullptr, nullptr, Q * kRanks, s_words * 2u, 0u, Q, 2u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_bf16_wait(&m, reinterpret_cast<__nv_bfloat16*>(d_s_out[r]),
                                             nullptr, nullptr, Q * kRanks, s_words * 2u, 0u, Q, 2u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_bf16_send(&m, reinterpret_cast<const __nv_bfloat16*>(d_w_in[r]),
                                             nullptr, nullptr, kRanks, 2u, 0u, 1u, 3u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_bf16_wait(&m, reinterpret_cast<__nv_bfloat16*>(d_w_out[r]),
                                             nullptr, nullptr, kRanks, 2u, 0u, 1u, 3u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    const RingDelta rd_gather = measure_ring_delta(m0, tg0, read_tail(m0));
    for (uint32_t r = 0u; r < kRanks; r++) {
        cudaFree(d_s_in[r]); cudaFree(d_s_out[r]); cudaFree(d_w_in[r]); cudaFree(d_w_out[r]);
    }

    run_scatter_merge(trim_width, opt_win, out_opt);
    CHECK_TRUE(ref_win == opt_win, "Test 1 DSA 16-group wire trim changed winning positions!");
    out_opt.bytes += rd_gather.bytes;
    out_opt.calls += rd_gather.calls;
    std::printf("[PASS 1] DSA 16-group wire trim (Q=%u): width 2048 -> %u | outbound %.2f -> %.2f MB (0 diffs across 6 ranks)\n",
                Q, trim_width, double(out_base.bytes) / 1e6, double(out_opt.bytes) / 1e6);
    return trim_width;
}
#endif

// ============================================================================
// [Test 2] Skip Replicated Head + Current Chunk in Sharded Prefix KV Bulk Gather
// ============================================================================
static void test2_prefix_kv_skip(CommV5SimMesh* mesh, cudaStream_t* streams,
                                 RingDelta& out_base, RingDelta& out_opt)
{
    constexpr uint32_t kTotalToks = 32768u;
    constexpr uint32_t kM         = 3820u;
    constexpr uint32_t kStartPos  = kTotalToks - kM;   // 28948 (partial page lp=113, off=20!)
    constexpr uint32_t kTotalLp   = kTotalToks / 256u; // 128
    constexpr uint32_t kPrefixLp  = (kStartPos + 255u) >> 8u;  // 114
    constexpr uint32_t kReplPages = 8u;                // 2048 replicated head tokens
    constexpr uint32_t kLocalCap  = 64u;
    constexpr uint64_t kPageStride = 256ull * 576ull;

    // Build canonical page table: lp < 8 replicated (SCHED_PAGE_REPL_BIT), lp >= 8 sharded round-robin
    std::vector<uint32_t> gpages(kTotalLp);
    uint32_t next_sh[kRanks] = {};
    for (uint32_t lp = 0u; lp < kTotalLp; lp++) {
        if (lp < kReplPages) {
            gpages[lp] = SCHED_PAGE_REPL_BIT | lp;
        } else {
            const uint32_t own = lp % kRanks;
            gpages[lp] = (kReplPages + next_sh[own]++) * kRanks + own;
        }
    }

    // Fill ground-truth full [32768, 576] BF16 KV and scatter into per-rank slabs
    std::vector<uint16_t> truth(size_t(kTotalToks) * 576u);
    for (size_t i = 0; i < truth.size(); i++) truth[i] = uint16_t((i * 131u + 17u) & 0xFFFFu);

    __nv_bfloat16* d_slab[kRanks]{};
    __nv_bfloat16* d_out_base[kRanks]{};
    __nv_bfloat16* d_out_opt[kRanks]{};
    uint32_t *d_gpages = nullptr, *d_all_lps = nullptr, *d_all_cnts = nullptr;
    uint32_t *d_sh_lps = nullptr, *d_sh_cnts = nullptr, *d_repl_lps = nullptr;

    std::vector<uint32_t> all_cnts(kRanks, 0u), sh_cnts(kRanks, 0u), repl_lps;
    for (uint32_t lp = 0u; lp < kTotalLp; lp++) all_cnts[sched_page_owner(gpages[lp], lp, kRanks)]++;
    for (uint32_t lp = 0u; lp < kPrefixLp; lp++) {
        if (gpages[lp] & SCHED_PAGE_REPL_BIT) repl_lps.push_back(lp);
        else sh_cnts[sched_page_owner(gpages[lp], lp, kRanks)]++;
    }
    const uint32_t all_max = *std::max_element(all_cnts.begin(), all_cnts.end());
    const uint32_t sh_max  = *std::max_element(sh_cnts.begin(), sh_cnts.end());
    std::vector<uint32_t> all_lps(size_t(kRanks) * all_max, 0u), sh_lps(size_t(kRanks) * sh_max, 0u);
    uint32_t cur_a[kRanks]{}, cur_s[kRanks]{};
    for (uint32_t lp = 0u; lp < kTotalLp; lp++) {
        const uint32_t o = sched_page_owner(gpages[lp], lp, kRanks);
        all_lps[size_t(o) * all_max + cur_a[o]++] = lp;
    }
    for (uint32_t lp = 0u; lp < kPrefixLp; lp++) {
        if (gpages[lp] & SCHED_PAGE_REPL_BIT) continue;
        const uint32_t o = sched_page_owner(gpages[lp], lp, kRanks);
        sh_lps[size_t(o) * sh_max + cur_s[o]++] = lp;
    }

    CHECK_CUDA(cudaMalloc(&d_gpages, gpages.size() * 4u));
    CHECK_CUDA(cudaMalloc(&d_all_lps, all_lps.size() * 4u));
    CHECK_CUDA(cudaMalloc(&d_all_cnts, all_cnts.size() * 4u));
    CHECK_CUDA(cudaMalloc(&d_sh_lps, sh_lps.size() * 4u));
    CHECK_CUDA(cudaMalloc(&d_sh_cnts, sh_cnts.size() * 4u));
    CHECK_CUDA(cudaMalloc(&d_repl_lps, repl_lps.size() * 4u));
    CHECK_CUDA(cudaMemcpy(d_gpages, gpages.data(), gpages.size() * 4u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_all_lps, all_lps.data(), all_lps.size() * 4u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_all_cnts, all_cnts.data(), all_cnts.size() * 4u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sh_lps, sh_lps.data(), sh_lps.size() * 4u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sh_cnts, sh_cnts.data(), sh_cnts.size() * 4u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_repl_lps, repl_lps.data(), repl_lps.size() * 4u, cudaMemcpyHostToDevice));

    for (uint32_t r = 0u; r < kRanks; r++) {
        std::vector<uint16_t> slab(size_t(kLocalCap) * kPageStride, 0u);
        for (uint32_t lp = 0u; lp < kTotalLp; lp++) {
            const uint32_t gp = gpages[lp];
            if ((gp & SCHED_PAGE_REPL_BIT) || sched_page_owner(gp, lp, kRanks) == r) {
                const uint32_t loc = sched_page_local_index(gp, kRanks);
                std::memcpy(&slab[size_t(loc) * kPageStride], &truth[size_t(lp) * kPageStride], kPageStride * 2u);
            }
        }
        CHECK_CUDA(cudaMalloc(&d_slab[r], slab.size() * 2u));
        CHECK_CUDA(cudaMemcpy(d_slab[r], slab.data(), slab.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_out_base[r], truth.size() * 2u));
        CHECK_CUDA(cudaMalloc(&d_out_opt[r], truth.size() * 2u));
        CHECK_CUDA(cudaMemset(d_out_base[r], 0, truth.size() * 2u));
        CHECK_CUDA(cudaMemset(d_out_opt[r], 0, truth.size() * 2u));
    }

    const uint32_t page_cap = kPeerB / (256u * 1152u);  // 14
    const CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(mesh, 0u);

    // Baseline: gather all 128 pages (32,768 tokens)
    const uint64_t tb0 = read_tail(m0);
    for (uint32_t off = 0u, sl = 0u; off < all_max; off += page_cap, sl++) {
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_sharded_prefix_kv_dsa_bulk_send(&m, d_slab[r], kPageStride, nullptr, 0ull, kLocalCap,
                d_gpages, d_all_lps, d_all_cnts, all_max, kTotalToks, off, page_cap, sl, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_sharded_prefix_kv_dsa_bulk_wait(&m, d_all_lps, d_all_cnts, all_max, kTotalToks,
                off, page_cap, d_out_base[r], nullptr, sl, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    out_base = measure_ring_delta(m0, tb0, read_tail(m0));

    // Opt: local copy replicated head (8 pages) + RDMA sharded prefix only (28,948) + local current chunk (3,820)
    const uint64_t to0 = read_tail(m0);
    for (uint32_t r = 0u; r < kRanks; r++) {
        test_copy_repl_mla_kernel<<<16, 256, 0, streams[r]>>>(
            d_slab[r], kPageStride, kLocalCap, kRanks, d_gpages, d_repl_lps, uint32_t(repl_lps.size()),
            kStartPos, d_out_opt[r]);
    }
    for (uint32_t off = 0u, sl = 2u; off < sh_max; off += page_cap, sl++) {
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_sharded_prefix_kv_dsa_bulk_send(&m, d_slab[r], kPageStride, nullptr, 0ull, kLocalCap,
                d_gpages, d_sh_lps, d_sh_cnts, sh_max, kStartPos, off, page_cap, sl, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_sharded_prefix_kv_dsa_bulk_wait(&m, d_sh_lps, d_sh_cnts, sh_max, kStartPos,
                off, page_cap, d_out_opt[r], nullptr, sl, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    // Current chunk tokens [kStartPos .. kTotalToks) written locally (same as launch_mla_kv_norm_append)
    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_CUDA(cudaMemcpyAsync(d_out_opt[r] + size_t(kStartPos) * 576u, &truth[size_t(kStartPos) * 576u],
                                   size_t(kM) * 576u * 2u, cudaMemcpyHostToDevice, streams[r]));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    out_opt = measure_ring_delta(m0, to0, read_tail(m0));

    std::vector<uint16_t> got_b(truth.size()), got_o(truth.size());
    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_CUDA(cudaMemcpy(got_b.data(), d_out_base[r], truth.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_o.data(), d_out_opt[r],  truth.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_TRUE(got_b == truth && got_o == truth, "Test 2 rank %u KV mismatch!", r);
        cudaFree(d_slab[r]); cudaFree(d_out_base[r]); cudaFree(d_out_opt[r]);
    }
    cudaFree(d_gpages); cudaFree(d_all_lps); cudaFree(d_all_cnts);
    cudaFree(d_sh_lps); cudaFree(d_sh_cnts); cudaFree(d_repl_lps);
    std::printf("[PASS 2] Prefix KV skip repl+chunk (32K, M=%u): 1-layer outbound %.2f -> %.2f MB (0 diffs across 6 ranks)\n",
                kM, double(out_base.bytes) / 1e6, double(out_opt.bytes) / 1e6);
}

// ============================================================================
// [Test 3] Compact Winning-Only Router Wire (8 B vs 12 B) + H0/H1 Overlapped Slots
// ============================================================================
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
static void test3_router_win_wire(CommV5SimMesh* mesh, cudaStream_t* streams,
                                  RingDelta& out_base, RingDelta& out_opt)
{
    constexpr uint32_t M = 3820u;
    const uint32_t split = kimi_comm_v5::slot_aligned_pp_m0(M, kRanks, kPeerB, kHidden);  // 1728
    CommV5DownRouterDesc desc{};
    desc.top_k = kTopK;
    desc.route_scale = 1.0f;
    for (uint32_t r = 0u; r < kRanks; r++) {
        desc.down_offs[r] = desc.total_down_cols;
        desc.down_cols[r] = (r < 4u) ? 608u : 576u;
        desc.total_down_cols += desc.down_cols[r];
    }

    auto owned_by = [&](uint32_t r, uint32_t row) -> bool {
        const uint32_t n = (row < split) ? split : (M - split);
        const uint32_t b = (row < split) ? 0u : split;
        const uint32_t beg = b + kimi_comm_v5_owner_row_begin(r, n, kRanks);
        return row >= beg && (row - beg) < kimi_comm_v5_owner_row_count(r, n, kRanks);
    };

    __nv_bfloat16* d_dn[kRanks]{};
    CommV5RouterCand* d_ca[kRanks]{};
    __nv_bfloat16 *d_lat_b[kRanks]{}, *d_lat_o[kRanks]{};
    float *d_g_b[kRanks]{}, *d_g_o[kRanks]{};
    uint32_t *d_i_b[kRanks]{}, *d_i_o[kRanks]{};
    uint32_t seed = 0x55AA1234u;
    for (uint32_t r = 0u; r < kRanks; r++) {
        std::vector<uint16_t> dn(size_t(M) * desc.down_cols[r]);
        std::vector<CommV5RouterCand> ca(size_t(M) * kTopK, {-INFINITY, 0.0f, 0xFFFFFFFFu});
        for (size_t i = 0; i < dn.size(); i++) dn[i] = uint16_t((i * 193u + r) & 0xFFFFu);
        for (uint32_t row = 0u; row < M; row++) {
            if (!owned_by(r, row)) continue;
            // Sorted owner winners (as produced by router_owner_merge_kernel)
            for (uint32_t k = 0u; k < kTopK; k++) {
                float bi = 10.0f - float(k) * 0.25f + float(lcg(seed) & 255u) * 1e-4f;
                float sg = 0.05f + float(kTopK - k) * 0.03f;
                ca[size_t(row) * kTopK + k] = {bi, sg, (row * 31u + k * 7u) % 896u};
            }
        }
        CHECK_CUDA(cudaMalloc(&d_dn[r], dn.size() * 2u));
        CHECK_CUDA(cudaMalloc(&d_ca[r], ca.size() * sizeof(CommV5RouterCand)));
        CHECK_CUDA(cudaMemcpy(d_dn[r], dn.data(), dn.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ca[r], ca.data(), ca.size() * sizeof(CommV5RouterCand), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_lat_b[r], size_t(M) * kRouted * 2u));
        CHECK_CUDA(cudaMalloc(&d_lat_o[r], size_t(M) * kRouted * 2u));
        CHECK_CUDA(cudaMalloc(&d_g_b[r], size_t(M) * kTopK * 4u));
        CHECK_CUDA(cudaMalloc(&d_g_o[r], size_t(M) * kTopK * 4u));
        CHECK_CUDA(cudaMalloc(&d_i_b[r], size_t(M) * kTopK * 4u));
        CHECK_CUDA(cudaMalloc(&d_i_o[r], size_t(M) * kTopK * 4u));
    }

    const CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(mesh, 0u);
    // Baseline: compact_router_send/wait (12 B/cand + bitonic merge on receive, 2048+1772 chunks)
    const uint64_t tb0 = read_tail(m0);
    for (uint32_t first = 0u, sl = 0u; first < M; first += 2048u, sl++) {
        const uint32_t cnt = std::min(2048u, M - first);
        auto lay = kimi_comm_v5::router_row_layout(kRanks, M, split, first, cnt);
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5::compact_router_send(m, desc, d_dn[r] + size_t(first) * desc.down_cols[r],
                                              d_ca[r] + size_t(first) * kTopK, cnt, sl, lay, streams[r]);
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t first = 0u, sl = 0u; first < M; first += 2048u, sl++) {
        const uint32_t cnt = std::min(2048u, M - first);
        auto lay = kimi_comm_v5::router_row_layout(kRanks, M, split, first, cnt);
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5::compact_router_wait(m, desc, d_lat_b[r] + size_t(first) * kRouted,
                                              d_g_b[r] + size_t(first) * kTopK, d_i_b[r] + size_t(first) * kTopK,
                                              cnt, sl, lay, streams[r]);
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    out_base = measure_ring_delta(m0, tb0, read_tail(m0));

    // Opt: compact_router_win_send/wait (8 B/cand, 0 receive sort, H0 [0..1728) + H1 [1728..3820))
    const uint64_t to0 = read_tail(m0);
    const uint32_t halves[2][2] = {{0u, split}, {split, M - split}};
    for (uint32_t h = 0u; h < 2u; h++) {
        auto lay = kimi_comm_v5::router_row_layout(kRanks, M, split, halves[h][0], halves[h][1]);
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5::compact_router_win_send(m, desc, d_dn[r] + size_t(halves[h][0]) * desc.down_cols[r],
                                                  d_ca[r] + size_t(halves[h][0]) * kTopK, halves[h][1], 2u + h, lay, streams[r]);
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t h = 0u; h < 2u; h++) {
        auto lay = kimi_comm_v5::router_row_layout(kRanks, M, split, halves[h][0], halves[h][1]);
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5::compact_router_win_wait(m, desc, d_lat_o[r] + size_t(halves[h][0]) * kRouted,
                                                  d_g_o[r] + size_t(halves[h][0]) * kTopK,
                                                  d_i_o[r] + size_t(halves[h][0]) * kTopK, halves[h][1], 2u + h, lay, streams[r]);
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    out_opt = measure_ring_delta(m0, to0, read_tail(m0));

    std::vector<uint16_t> lb(size_t(M) * kRouted), lo(size_t(M) * kRouted);
    std::vector<uint32_t> gb(size_t(M) * kTopK), go(size_t(M) * kTopK), ib(size_t(M) * kTopK), io(size_t(M) * kTopK);
    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_CUDA(cudaMemcpy(lb.data(), d_lat_b[r], lb.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(lo.data(), d_lat_o[r], lo.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gb.data(), d_g_b[r], gb.size() * 4u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(go.data(), d_g_o[r], go.size() * 4u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ib.data(), d_i_b[r], ib.size() * 4u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(io.data(), d_i_o[r], io.size() * 4u, cudaMemcpyDeviceToHost));
        CHECK_TRUE(lb == lo && gb == go && ib == io, "Test 3 rank %u down/gates/ids mismatch!", r);
        cudaFree(d_dn[r]); cudaFree(d_ca[r]); cudaFree(d_lat_b[r]); cudaFree(d_lat_o[r]);
        cudaFree(d_g_b[r]); cudaFree(d_g_o[r]); cudaFree(d_i_b[r]); cudaFree(d_i_o[r]);
    }
    std::printf("[PASS 3] Compact winning-only router + H0/H1 slots (M=%u): 1-layer outbound %.3f -> %.3f MB (0 diffs across 6 ranks)\n",
                M, double(out_base.bytes) / 1e6, double(out_opt.bytes) / 1e6);
}
#endif

// ============================================================================
// [Test 4] Slot-Aligned Ping-Pong Split (pp_M0=1728 1-wave vs 1792 2-wave sp_rs_add_bf16)
// ============================================================================
static void test4_slot_aligned_rs(CommV5SimMesh* mesh, cudaStream_t* streams,
                                  RingDelta& out_base, RingDelta& out_opt)
{
    constexpr uint32_t M = 3820u;
    const uint32_t sc_cap = kPeerB / (kHidden * 2u);  // 292
    uint32_t seed = 0x778899AAu;

    std::vector<std::vector<uint16_t>> h_in(kRanks, std::vector<uint16_t>(size_t(M) * kHidden));
    std::vector<uint16_t> h_pfx(size_t(M) * kHidden);
    for (uint32_t r = 0u; r < kRanks; r++) {
        for (size_t i = 0; i < h_in[r].size(); i++) {
            h_in[r][i] = f32_to_bf16_bits((float(int32_t(lcg(seed) >> 16u) - 32768) / 32768.0f) * 0.25f);
        }
    }
    for (size_t i = 0; i < h_pfx.size(); i++) {
        h_pfx[i] = f32_to_bf16_bits((float(int32_t(lcg(seed) >> 16u) - 32768) / 32768.0f) * 0.5f);
    }

    auto run_split = [&](uint32_t m0, std::vector<uint16_t>& full_out, RingDelta& rd) {
        const uint32_t m1 = M - m0;
        __nv_bfloat16 *d_in[kRanks]{}, *d_dst[kRanks]{};
        for (uint32_t r = 0u; r < kRanks; r++) {
            const uint32_t o0 = kimi_comm_v5_owner_row_count(r, m0, kRanks);
            const uint32_t o1 = kimi_comm_v5_owner_row_count(r, m1, kRanks);
            const uint32_t b0 = kimi_comm_v5_owner_row_begin(r, m0, kRanks);
            const uint32_t b1 = m0 + kimi_comm_v5_owner_row_begin(r, m1, kRanks);
            std::vector<uint16_t> pfx_own(size_t(o0 + o1) * kHidden);
            std::memcpy(pfx_own.data(), &h_pfx[size_t(b0) * kHidden], size_t(o0) * kHidden * 2u);
            std::memcpy(&pfx_own[size_t(o0) * kHidden], &h_pfx[size_t(b1) * kHidden], size_t(o1) * kHidden * 2u);
            CHECK_CUDA(cudaMalloc(&d_in[r], h_in[r].size() * 2u));
            CHECK_CUDA(cudaMalloc(&d_dst[r], pfx_own.size() * 2u));
            CHECK_CUDA(cudaMemcpy(d_in[r], h_in[r].data(), h_in[r].size() * 2u, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_dst[r], pfx_own.data(), pfx_own.size() * 2u, cudaMemcpyHostToDevice));
        }
        const CommV5DevMem mem0 = kimi_comm_v5_sim_dev_mem(mesh, 0u);
        const uint64_t t0 = read_tail(mem0);
        uint32_t slot = 0u;
        const uint32_t hs[2][2] = {{0u, m0}, {m0, m1}};
        for (uint32_t h = 0u; h < 2u; h++) {
            const uint32_t max_o = kimi_comm_v5_owner_row_count(0u, hs[h][1], kRanks);
            for (uint32_t off = 0u; off < max_o; off += sc_cap, slot = (slot + 1u) & 7u) {
                for (uint32_t r = 0u; r < kRanks; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                    kimi_comm_v5_prefill_sp_rs_send_bf16(&m, d_in[r] + size_t(hs[h][0]) * kHidden,
                                                         hs[h][1], kHidden, off, sc_cap, slot, streams[r]);
                }
                CHECK_CUDA(cudaDeviceSynchronize());
                for (uint32_t r = 0u; r < kRanks; r++) {
                    CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
                    const uint32_t dst_row_off = h ? kimi_comm_v5_owner_row_count(r, m0, kRanks) : 0u;
                    kimi_comm_v5_prefill_sp_rs_reduce_add_bf16(&m, d_dst[r] + size_t(dst_row_off) * kHidden,
                                                               hs[h][1], kHidden, off, sc_cap, slot, streams[r]);
                }
                CHECK_CUDA(cudaDeviceSynchronize());
            }
        }
        rd = measure_ring_delta(mem0, t0, read_tail(mem0));
        full_out.assign(size_t(M) * kHidden, 0u);
        for (uint32_t r = 0u; r < kRanks; r++) {
            const uint32_t o0 = kimi_comm_v5_owner_row_count(r, m0, kRanks);
            const uint32_t o1 = kimi_comm_v5_owner_row_count(r, m1, kRanks);
            const uint32_t b0 = kimi_comm_v5_owner_row_begin(r, m0, kRanks);
            const uint32_t b1 = m0 + kimi_comm_v5_owner_row_begin(r, m1, kRanks);
            std::vector<uint16_t> tmp(size_t(o0 + o1) * kHidden);
            CHECK_CUDA(cudaMemcpy(tmp.data(), d_dst[r], tmp.size() * 2u, cudaMemcpyDeviceToHost));
            std::memcpy(&full_out[size_t(b0) * kHidden], tmp.data(), size_t(o0) * kHidden * 2u);
            std::memcpy(&full_out[size_t(b1) * kHidden], &tmp[size_t(o0) * kHidden], size_t(o1) * kHidden * 2u);
            cudaFree(d_in[r]); cudaFree(d_dst[r]);
        }
    };

    std::vector<uint16_t> out_1792, out_1728;
    run_split(1792u, out_1792, out_base);
    run_split(kimi_comm_v5::slot_aligned_pp_m0(M, kRanks, kPeerB, kHidden), out_1728, out_opt);
    CHECK_TRUE(out_1792 == out_1728, "Test 4 slot-aligned sp_rs_add_bf16 differed!");
    CHECK_TRUE(out_base.calls == 4u && out_opt.calls == 3u, "expected 4 -> 3 waves, got %llu -> %llu",
               (unsigned long long)out_base.calls, (unsigned long long)out_opt.calls);
    std::printf("[PASS 4] Slot-aligned pp_M0=1728 sp_rs_add_bf16 (M=%u): waves/layer %llu -> %llu (-93 waves/chunk, 0 diffs)\n",
                M, (unsigned long long)out_base.calls, (unsigned long long)out_opt.calls);
}

// ============================================================================
// [Test 5] Split-Half [H0_own | H1_own] MoE Down RS + sp_ag_mxfp8(H0/H1) vs Flat-M
// ============================================================================
static void test5_split_moe_rs(CommV5SimMesh* mesh, cudaStream_t* streams,
                               RingDelta& out_base_ag, RingDelta& out_opt_ag_h0, RingDelta& out_opt_ag_h1)
{
    constexpr uint32_t M = 3820u;
    const uint32_t split = kimi_comm_v5::slot_aligned_pp_m0(M, kRanks, kPeerB, kHidden);  // 1728
    const uint32_t m1 = M - split;                                                        // 2092
    uint32_t seed = 0xDEADBEEFu;

    std::vector<std::vector<float>> h_moe(kRanks, std::vector<float>(size_t(M) * kRouted));
    for (uint32_t r = 0u; r < kRanks; r++) {
        for (size_t i = 0; i < h_moe[r].size(); i++) {
            h_moe[r][i] = (float(int32_t(lcg(seed) >> 16u) - 32768) / 32768.0f);
        }
    }

    float *d_in[kRanks]{}, *d_own_flat[kRanks]{}, *d_own_split[kRanks]{};
    uint8_t *d_ofp8[kRanks]{}, *d_osc[kRanks]{}, *d_rfp8_b[kRanks]{}, *d_rsc_b[kRanks]{};
    uint8_t *d_rfp8_o[kRanks]{}, *d_rsc_o[kRanks]{};
    const uint32_t max_flat  = kimi_comm_v5_owner_row_count(0u, M, kRanks);
    const uint32_t max_h0    = kimi_comm_v5_owner_row_count(0u, split, kRanks);
    const uint32_t max_h1    = kimi_comm_v5_owner_row_count(0u, m1, kRanks);
    const uint32_t max_split = max_h0 + max_h1;

    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_CUDA(cudaMalloc(&d_in[r], h_moe[r].size() * 4u));
        CHECK_CUDA(cudaMemcpy(d_in[r], h_moe[r].data(), h_moe[r].size() * 4u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_own_flat[r], size_t(max_flat) * kRouted * 4u));
        CHECK_CUDA(cudaMalloc(&d_own_split[r], size_t(max_split) * kRouted * 4u));
        CHECK_CUDA(cudaMalloc(&d_ofp8[r], size_t(max_split) * kRouted));
        CHECK_CUDA(cudaMalloc(&d_osc[r], size_t(max_split) * (kRouted / 32u)));
        CHECK_CUDA(cudaMalloc(&d_rfp8_b[r], size_t(M) * kRouted));
        CHECK_CUDA(cudaMalloc(&d_rsc_b[r], size_t(M) * (kRouted / 32u)));
        CHECK_CUDA(cudaMalloc(&d_rfp8_o[r], size_t(M) * kRouted));
        CHECK_CUDA(cudaMalloc(&d_rsc_o[r], size_t(M) * (kRouted / 32u)));
    }

    // 4 passes of {1024, 1024, 1024, 512} cols
    const uint32_t p_off[4] = {0u, 1024u, 2048u, 3072u};
    const uint32_t p_col[4] = {1024u, 1024u, 1024u, 512u};

    // Baseline flat-M 4-pass RS
    for (uint32_t p = 0u; p < 4u; p++) {
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_row_col_scatter_send_f32(&m, d_in[r], M, kRouted, p_off[p], p_col[p], p, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_row_col_owner_reduce_f32(&m, d_own_flat[r], M, kRouted, p_off[p], p_col[p], p, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    // Opt split-half 4-pass RS
    for (uint32_t p = 0u; p < 4u; p++) {
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_row_col_scatter_send_f32_split(&m, d_in[r], M, split, kRouted, p_off[p], p_col[p], p, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_row_col_owner_reduce_f32_split(&m, d_own_split[r], M, split, kRouted, p_off[p], p_col[p], p, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    // Reconstruct full [M, 3584] FP32 from both flat and split owners -> MUST be bit-identical!
    std::vector<uint32_t> full_flat(size_t(M) * kRouted), full_split(size_t(M) * kRouted);
    for (uint32_t r = 0u; r < kRanks; r++) {
        const uint32_t of = kimi_comm_v5_owner_row_count(r, M, kRanks);
        const uint32_t bf = kimi_comm_v5_owner_row_begin(r, M, kRanks);
        std::vector<uint32_t> tf(size_t(of) * kRouted);
        CHECK_CUDA(cudaMemcpy(tf.data(), d_own_flat[r], tf.size() * 4u, cudaMemcpyDeviceToHost));
        std::memcpy(&full_flat[size_t(bf) * kRouted], tf.data(), tf.size() * 4u);

        const uint32_t o0 = kimi_comm_v5_owner_row_count(r, split, kRanks);
        const uint32_t o1 = kimi_comm_v5_owner_row_count(r, m1, kRanks);
        const uint32_t b0 = kimi_comm_v5_owner_row_begin(r, split, kRanks);
        const uint32_t b1 = split + kimi_comm_v5_owner_row_begin(r, m1, kRanks);
        std::vector<uint32_t> ts(size_t(o0 + o1) * kRouted);
        CHECK_CUDA(cudaMemcpy(ts.data(), d_own_split[r], ts.size() * 4u, cudaMemcpyDeviceToHost));
        std::memcpy(&full_split[size_t(b0) * kRouted], ts.data(), size_t(o0) * kRouted * 4u);
        std::memcpy(&full_split[size_t(b1) * kRouted], &ts[size_t(o0) * kRouted], size_t(o1) * kRouted * 4u);
    }
    CHECK_TRUE(full_flat == full_split, "Test 5 split-half MoE RS FP32 bits differed from flat-M!");

    // Verify sp_ag_mxfp8(M) vs sp_ag_mxfp8(H0) + sp_ag_mxfp8(H1) produces identical gathered MXFP8 bytes
    std::vector<uint8_t> h_fp8_all(size_t(M) * kRouted), h_sc_all(size_t(M) * (kRouted / 32u));
    for (size_t i = 0; i < h_fp8_all.size(); i++) h_fp8_all[i] = uint8_t(full_flat[i] ^ (full_flat[i] >> 16u));
    for (size_t i = 0; i < h_sc_all.size(); i++)  h_sc_all[i]  = uint8_t(120u + (i & 15u));

    const CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(mesh, 0u);
    // Flat AG
    for (uint32_t r = 0u; r < kRanks; r++) {
        const uint32_t of = kimi_comm_v5_owner_row_count(r, M, kRanks);
        const uint32_t bf = kimi_comm_v5_owner_row_begin(r, M, kRanks);
        CHECK_CUDA(cudaMemcpy(d_ofp8[r], &h_fp8_all[size_t(bf) * kRouted], size_t(of) * kRouted, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_osc[r], &h_sc_all[size_t(bf) * (kRouted / 32u)], size_t(of) * (kRouted / 32u), cudaMemcpyHostToDevice));
    }
    const uint64_t t_ag_b = read_tail(m0);
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_mxfp8_send(&m, d_ofp8[r], d_osc[r], M, kRouted, 0u, max_flat, 5u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_mxfp8_wait(&m, d_rfp8_b[r], d_rsc_b[r], M, kRouted, 0u, max_flat, 5u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    out_base_ag = measure_ring_delta(m0, t_ag_b, read_tail(m0));

    // Split AG: H0 (exposed) + H1 (overlapped with up_proj(H0))
    for (uint32_t r = 0u; r < kRanks; r++) {
        const uint32_t o0 = kimi_comm_v5_owner_row_count(r, split, kRanks);
        const uint32_t o1 = kimi_comm_v5_owner_row_count(r, m1, kRanks);
        const uint32_t b0 = kimi_comm_v5_owner_row_begin(r, split, kRanks);
        const uint32_t b1 = split + kimi_comm_v5_owner_row_begin(r, m1, kRanks);
        CHECK_CUDA(cudaMemcpy(d_ofp8[r], &h_fp8_all[size_t(b0) * kRouted], size_t(o0) * kRouted, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ofp8[r] + size_t(o0) * kRouted, &h_fp8_all[size_t(b1) * kRouted], size_t(o1) * kRouted, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_osc[r], &h_sc_all[size_t(b0) * (kRouted / 32u)], size_t(o0) * (kRouted / 32u), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_osc[r] + size_t(o0) * (kRouted / 32u), &h_sc_all[size_t(b1) * (kRouted / 32u)], size_t(o1) * (kRouted / 32u), cudaMemcpyHostToDevice));
    }
    const uint64_t t_ag_h0 = read_tail(m0);
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_mxfp8_send(&m, d_ofp8[r], d_osc[r], split, kRouted, 0u, max_h0, 6u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_mxfp8_wait(&m, d_rfp8_o[r], d_rsc_o[r], split, kRouted, 0u, max_h0, 6u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    out_opt_ag_h0 = measure_ring_delta(m0, t_ag_h0, read_tail(m0));

    const uint64_t t_ag_h1 = read_tail(m0);
    for (uint32_t r = 0u; r < kRanks; r++) {
        const uint32_t o0 = kimi_comm_v5_owner_row_count(r, split, kRanks);
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_mxfp8_send(&m, d_ofp8[r] + size_t(o0) * kRouted,
                                              d_osc[r] + size_t(o0) * (kRouted / 32u),
                                              m1, kRouted, 0u, max_h1, 7u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    for (uint32_t r = 0u; r < kRanks; r++) {
        CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
        kimi_comm_v5_prefill_sp_ag_mxfp8_wait(&m, d_rfp8_o[r] + size_t(split) * kRouted,
                                              d_rsc_o[r] + size_t(split) * (kRouted / 32u),
                                              m1, kRouted, 0u, max_h1, 7u, streams[r]);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    out_opt_ag_h1 = measure_ring_delta(m0, t_ag_h1, read_tail(m0));

    std::vector<uint8_t> gf_b(h_fp8_all.size()), gf_o(h_fp8_all.size()), gs_b(h_sc_all.size()), gs_o(h_sc_all.size());
    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_CUDA(cudaMemcpy(gf_b.data(), d_rfp8_b[r], gf_b.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gf_o.data(), d_rfp8_o[r], gf_o.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gs_b.data(), d_rsc_b[r],  gs_b.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gs_o.data(), d_rsc_o[r],  gs_o.size(), cudaMemcpyDeviceToHost));
        CHECK_TRUE(gf_b == gf_o && gs_b == gs_o, "Test 5 rank %u routed MXFP8 mismatch!", r);
        cudaFree(d_in[r]); cudaFree(d_own_flat[r]); cudaFree(d_own_split[r]);
        cudaFree(d_ofp8[r]); cudaFree(d_osc[r]); cudaFree(d_rfp8_b[r]); cudaFree(d_rsc_b[r]);
        cudaFree(d_rfp8_o[r]); cudaFree(d_rsc_o[r]);
    }
    std::printf("[PASS 5] Split-half MoE RS + routed AG (M=%u): exposed AG %.2f -> %.2f MB (H1 %.2f MB hidden, 0 diffs)\n",
                M, double(out_base_ag.bytes) / 1e6, double(out_opt_ag_h0.bytes) / 1e6,
                double(out_opt_ag_h1.bytes) / 1e6);
}

}  // namespace

int main() {
    std::printf("=== [6-Rank Single-GPU SimMesh] KIMI_PREFILL_COMM_OPT Bit-Exactness & Wire Report ===\n");
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(kRanks, kPeerB, 1ull, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) == COMM_V5_OK,
               "sim_create failed");
    cudaStream_t streams[kRanks]{};
    for (uint32_t r = 0u; r < kRanks; r++) CHECK_CUDA(cudaStreamCreate(&streams[r]));

    RingDelta dsa_b{}, dsa_o{}, kv_b{}, kv_o{}, dr_b{}, dr_o{}, rs_b{}, rs_o{}, ag_b{}, ag_h0{}, ag_h1{};
#if KIMI_DSA_GLOBAL_THRESHOLD
    const uint32_t dsa_w = test1_dsa_wire_trim(mesh, streams, dsa_b, dsa_o);
#else
    const uint32_t dsa_w = 2048u;
    (void)dsa_b.calls; (void)dsa_o.calls;
#endif
    test2_prefix_kv_skip(mesh, streams, kv_b, kv_o);
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
    test3_router_win_wire(mesh, streams, dr_b, dr_o);
#else
    (void)dr_b.calls; (void)dr_o.calls;
#endif
    test4_slot_aligned_rs(mesh, streams, rs_b, rs_o);
    test5_split_moe_rs(mesh, streams, ag_b, ag_h0, ag_h1);

    // Full 93-layer (1 dense + 92 MoE, 69 KDA + 24 MLA) 3,820-row @ 32K summary using measured dsa_w & ring bytes
    const auto mb = kimi_comm_v5::model_prefill_chunk_comm(3820u, 32768u, kRanks, kPeerB, false, 2048u, 2048u);
    const auto mo = kimi_comm_v5::model_prefill_chunk_comm(3820u, 32768u, kRanks, kPeerB, true,  dsa_w, 2048u);

    // Dual-rail 6x Spark calibrated model (collA3.out): BW_eff = 19.81 GB/s, L0 = 21.04 us/call
    constexpr double kBwGbs = 19.81;
    constexpr double kL0Ms  = 0.02104;
    const double cut_gb      = double(mb.total_bytes() - mo.total_bytes()) / 1e9;
    const double hid_dr_gb   = double(mb.exposed_dr_bytes - mo.exposed_dr_bytes) / 1e9;
    const double hid_rt_gb   = double(mb.exposed_routed_bytes - mo.exposed_routed_bytes) / 1e9;
    const double ms_wire_cut = (cut_gb / kBwGbs) * 1e3;
    const double ms_rs_waves = double(mb.calls_sp_rs_attn - mo.calls_sp_rs_attn) * kL0Ms;
    // H0 DR overlap bounded by H1 router+down_proj compute (~0.42 ms/L x 92 = 38.6 ms vs 49 ms wire)
    const double ms_dr_ov    = std::min((hid_dr_gb / kBwGbs) * 1e3, 92.0 * 0.42);
    // H1 routed AG overlap bounded by up_proj(H0)+repack compute (~0.33 ms/L x 92 = 30.4 ms vs 30.0 ms wire)
    const double ms_rt_ov    = std::min((hid_rt_gb / kBwGbs) * 1e3, 92.0 * 0.35);
    const double ms_total    = ms_wire_cut + ms_rs_waves + ms_dr_ov + ms_rt_ov;

    std::printf("\n--- 3,820-Row Cold Prefill Chunk @ 32K (6 Ranks, 93 Layers, 4 MiB Peer Slice) ---\n");
    std::printf("  %-26s | %10s | %10s | %6s -> %6s\n", "Collective", "Before MB", "After MB", "Calls", "Calls");
    auto row = [](const char* n, uint64_t b0, uint64_t b1, uint32_t c0, uint32_t c1) {
        std::printf("  %-26s | %10.1f | %10.1f | %6u -> %6u\n", n, double(b0) / 1e6, double(b1) / 1e6, c0, c1);
    };
    row("1. sp_rs_add_bf16 (93L)",  mb.bytes_sp_rs_attn,   mo.bytes_sp_rs_attn,   mb.calls_sp_rs_attn,   mo.calls_sp_rs_attn);
    row("2. mlp_norm_ag (93L)",     mb.bytes_mlp_norm_ag,  mo.bytes_mlp_norm_ag,  mb.calls_mlp_norm_ag,  mo.calls_mlp_norm_ag);
    row("3. down+router_ag (92L)",  mb.bytes_dr_ag,        mo.bytes_dr_ag,        mb.calls_dr_ag,        mo.calls_dr_ag);
    row("4. moe_rs_4pass (92L)",    mb.bytes_moe_rs,       mo.bytes_moe_rs,       mb.calls_moe_rs,       mo.calls_moe_rs);
    row("5. routed_norm_ag (92L)",  mb.bytes_routed_ag,    mo.bytes_routed_ag,    mb.calls_routed_ag,    mo.calls_routed_ag);
    row("6. up_a2a_resid (92L)",    mb.bytes_up_a2a,       mo.bytes_up_a2a,       mb.calls_up_a2a,       mo.calls_up_a2a);
    row("7. next_attn_ag (93L)",    mb.bytes_next_attn_ag, mo.bytes_next_attn_ag, mb.calls_next_attn_ag, mo.calls_next_attn_ag);
    row("8. dsa_owner_merge (24L)", mb.bytes_dsa_merge,    mo.bytes_dsa_merge,    mb.calls_dsa_merge,    mo.calls_dsa_merge);
    row("9. mla_prefix_kv (24L)",   mb.bytes_mla_kv_bulk,  mo.bytes_mla_kv_bulk,  mb.calls_mla_kv_bulk,  mo.calls_mla_kv_bulk);
    row("TOTAL",                    mb.total_bytes(),      mo.total_bytes(),      mb.total_calls(),      mo.total_calls());
    std::printf("\n  Pure wire cut      : -%.3f GB  (%.1f ms @ %.2f GB/s)\n", cut_gb, ms_wire_cut, kBwGbs);
    std::printf("  rs_add tail waves  : -%u waves (%.1f ms @ %.2f us/call)\n",
                mb.calls_sp_rs_attn - mo.calls_sp_rs_attn, ms_rs_waves, kL0Ms * 1e3);
    std::printf("  Exposed DR hidden  : %.3f GB   (%.1f ms compute-capped overlap)\n", hid_dr_gb, ms_dr_ov);
    std::printf("  Exposed RT hidden  : %.3f GB   (%.1f ms compute-capped overlap)\n", hid_rt_gb, ms_rt_ov);
    std::printf("  Predicted total    : -%.1f ms per 3,820-row chunk at 32K (0 B extra weight RAM, bit-exact)\n", ms_total);

    for (uint32_t r = 0u; r < kRanks; r++) CHECK_CUDA(cudaStreamDestroy(streams[r]));
    kimi_comm_v5_sim_destroy(mesh);
    std::printf("PASS: test_prefill_comm_opt (all 5 stages bit-exact across 6 SimMesh ranks)\n");
    return 0;
}
