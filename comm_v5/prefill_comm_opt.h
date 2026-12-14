// comm_v5/prefill_comm_opt.h — Lossless prefill communication optimizations (KIMI_PREFILL_COMM_OPT).
//
// Compile-time switch, default 1 since v1.7.0 (-DKIMI_PREFILL_COMM_OPT=0 restores the v1.6.0 prefill wire):
//   1. DSA wire trim (16 x 128 certified floor) only where the global seed path would run with DSA pruning off; the
//      v1.6.0 dispatch (KIMI_PREFILL_DSA_THRESH) keeps every other context on its own path.
//   2. Skip replicated head pages (SCHED_PAGE_REPL_BIT) + current-chunk tokens in MLA Stage-2 prefix bulk gather.
//   3. Compact winning-only router wire ({float gate, uint32_t id}, 8 B vs 12 B, zero receive bitonic sort) +
//      overlapped H0 down_proj+router send during router(H1)+down_proj(H1).
//   4. Slot-aligned ping-pong split (pp_M0 = 1728 @ 4 MiB / 6 ranks -> 1 wave for H0 sp_rs_add_bf16, -93 waves/chunk).
//   5. Split-half [H0_own | H1_own] MoE Down RS + routed_fp8(H1) all-gather overlapped with up_proj(H0).
// All 5 stages are 100% bit-identical to baseline and require 0 B extra weight memory.
#pragma once

#include "kimi_comm_v5.h"
#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef KIMI_PREFILL_COMM_OPT
#define KIMI_PREFILL_COMM_OPT 1
#endif
static_assert(KIMI_PREFILL_COMM_OPT == 0 || KIMI_PREFILL_COMM_OPT == 1,
              "KIMI_PREFILL_COMM_OPT must be 0 or 1");

#ifdef __cplusplus
namespace kimi_comm_v5 {

inline constexpr uint32_t kPrefillBulkPageStrideCap = 4096u;

struct PrefillPrefixPageMaps {
    static constexpr size_t sharded_capacity = size_t(COMM_V5_MAX_RANKS) * kPrefillBulkPageStrideCap;
    static constexpr size_t replicated_capacity = kPrefillBulkPageStrideCap;
    static constexpr size_t bytes = (sharded_capacity + replicated_capacity) * sizeof(uint32_t);

    std::vector<uint32_t> sharded, replicated;

    void reserve() {
        sharded.reserve(sharded_capacity);
        replicated.reserve(replicated_capacity);
    }
};

// Winning-only router record packed on the row owner (8 B vs 12 B CommV5RouterCand; eliminates receive sort).
struct CompactRouterWin {
    float    gate;
    uint32_t id;
};
static_assert(sizeof(CompactRouterWin) == 8u, "CompactRouterWin must be 8 bytes");

#ifdef __CUDACC__
#define PF_COMM_OPT_HD __host__ __device__
#else
#define PF_COMM_OPT_HD
#endif

PF_COMM_OPT_HD inline uint32_t pf_owner_row_count(uint32_t owner, uint32_t total_rows, uint32_t ranks) {
    if (ranks == 0u || owner >= ranks) return 0u;
    const uint32_t base = total_rows / ranks;
    const uint32_t rem  = total_rows - base * ranks;
    return base + ((owner < rem) ? 1u : 0u);
}

// Slot-aligned ping-pong split: largest 64-aligned H0 <= M/2 whose max owner rows fit 1 sp_rs_add_bf16 slot.
// At M=3820 or 4096 with 6 ranks and 4 MiB peer slice (sc_cap = 292), returns 1728 (288 owner rows <= 292).
PF_COMM_OPT_HD inline uint32_t slot_aligned_pp_m0(uint32_t M, uint32_t sp_ranks, uint32_t prefill_peer_bytes,
                                                  uint32_t hidden = 7168u) {
    uint32_t pp_m0 = (M / 2u) & ~255u;
    if (pp_m0 == 0u) pp_m0 = M / 2u;
    if (sp_ranks < 2u || prefill_peer_bytes < hidden * 2u) return pp_m0;
    const uint32_t rs_cap = prefill_peer_bytes / (hidden * 2u);
    const uint32_t max_h0_1w = (rs_cap * sp_ranks) & ~63u;
    if (pp_m0 > max_h0_1w && max_h0_1w >= 256u && M >= max_h0_1w + 256u &&
        pf_owner_row_count(0u, max_h0_1w, sp_ranks) <= rs_cap) {
        return max_h0_1w;
    }
    return pp_m0;
}

// Total owned rows for `owner` under split-half [0..split) + [split..total) ownership.
PF_COMM_OPT_HD inline uint32_t split_owner_rows(uint32_t owner, uint32_t total_rows, uint32_t split_rows,
                                                uint32_t ranks) {
    if (split_rows == 0u || split_rows >= total_rows) {
        return pf_owner_row_count(owner, total_rows, ranks);
    }
    return pf_owner_row_count(owner, split_rows, ranks) +
           pf_owner_row_count(owner, total_rows - split_rows, ranks);
}

PF_COMM_OPT_HD inline uint32_t max_split_owner_rows(uint32_t total_rows, uint32_t split_rows, uint32_t ranks) {
    return split_owner_rows(0u, total_rows, split_rows, ranks);
}

#undef PF_COMM_OPT_HD

// Analytical per-rank outbound accounting for a 93-layer (1 dense + 92 MoE, 69 KDA + 24 MLA) cold prefill chunk.
struct PrefillCommStats {
    uint64_t bytes_sp_rs_attn   = 0ull;
    uint32_t calls_sp_rs_attn   = 0u;
    uint64_t bytes_mlp_norm_ag  = 0ull;
    uint32_t calls_mlp_norm_ag  = 0u;
    uint64_t bytes_dr_ag        = 0ull;
    uint32_t calls_dr_ag        = 0u;
    uint64_t bytes_moe_rs       = 0ull;
    uint32_t calls_moe_rs       = 0u;
    uint64_t bytes_routed_ag    = 0ull;
    uint32_t calls_routed_ag    = 0u;
    uint64_t bytes_up_a2a       = 0ull;
    uint32_t calls_up_a2a       = 0u;
    uint64_t bytes_next_attn_ag = 0ull;
    uint32_t calls_next_attn_ag = 0u;
    uint64_t bytes_dsa_merge    = 0ull;
    uint32_t calls_dsa_merge    = 0u;
    uint64_t bytes_mla_kv_bulk  = 0ull;
    uint32_t calls_mla_kv_bulk  = 0u;

    // Subset of outbound bytes sitting on the critical path (not hidden behind concurrent compute).
    uint64_t exposed_dr_bytes     = 0ull;
    uint64_t exposed_routed_bytes = 0ull;

    uint64_t total_bytes() const {
        return bytes_sp_rs_attn + bytes_mlp_norm_ag + bytes_dr_ag + bytes_moe_rs + bytes_routed_ag +
               bytes_up_a2a + bytes_next_attn_ag + bytes_dsa_merge + bytes_mla_kv_bulk;
    }
    uint32_t total_calls() const {
        return calls_sp_rs_attn + calls_mlp_norm_ag + calls_dr_ag + calls_moe_rs + calls_routed_ag +
               calls_up_a2a + calls_next_attn_ag + calls_dsa_merge + calls_mla_kv_bulk;
    }
};

// Models the original five-stage experiment, including the 16-group trim bypassed in serving at 32K.
// `dsa_wire_width`: effective per-rank scatter width (2048 baseline; e.g. measured ~512 with 16-group global floor).
inline PrefillCommStats model_prefill_chunk_comm(uint32_t M, uint32_t total_kv_len, uint32_t ranks,
                                                 uint32_t peer_bytes, bool opt_enabled,
                                                 uint32_t dsa_wire_width = 2048u,
                                                 uint32_t repl_head_tokens = 2048u) {
    constexpr uint32_t kLayers = 93u, kMoeLayers = 92u, kMlaLayers = 24u;
    constexpr uint32_t kHidden = 7168u, kRouted = 3584u, kTopK = 16u, kIdxKeep = 2048u;
    const uint32_t peers = (ranks > 1u) ? (ranks - 1u) : 0u;
    const uint32_t pp_m0 = opt_enabled ? slot_aligned_pp_m0(M, ranks, peer_bytes, kHidden)
                                       : (((M / 2u) & ~255u) ? ((M / 2u) & ~255u) : (M / 2u));
    const uint32_t pp_m1 = M - pp_m0;
    const uint32_t o0 = kimi_comm_v5_owner_row_count(0u, pp_m0, ranks);
    const uint32_t o1 = kimi_comm_v5_owner_row_count(0u, pp_m1, ranks);
    const uint32_t oM = kimi_comm_v5_owner_row_count(0u, M, ranks);
    const uint32_t non_own_m0 = pp_m0 - o0;
    const uint32_t non_own_m1 = pp_m1 - o1;
    const uint32_t non_own_M  = M - oM;

    PrefillCommStats s{};
    // 1. Attention o_proj RS (BF16, H0 + H1, 93 layers)
    const uint32_t rs_cap = peer_bytes / (kHidden * 2u);
    const uint32_t w_h0 = (o0 + rs_cap - 1u) / rs_cap;
    const uint32_t w_h1 = (o1 + rs_cap - 1u) / rs_cap;
    s.bytes_sp_rs_attn = uint64_t(kLayers) * uint64_t(non_own_m0 + non_own_m1) * kHidden * 2ull;
    s.calls_sp_rs_attn = kLayers * (w_h0 + w_h1);

    // 2. MLP norm MXFP8 AG (H0 + H1, 93 layers)
    const uint32_t mxfp8_row = kHidden + (kHidden / 32u);
    const uint32_t ag_cap = peer_bytes / mxfp8_row;
    s.bytes_mlp_norm_ag = uint64_t(kLayers) * peers * uint64_t(o0 + o1) * mxfp8_row;
    s.calls_mlp_norm_ag = kLayers * (((o0 + ag_cap - 1u) / ag_cap) + ((o1 + ag_cap - 1u) / ag_cap));

    // 3. MoE down_proj + router AG (92 MoE layers; rank 0 owns 608 down cols)
    const uint32_t router_rec_b = opt_enabled ? 8u : 12u;
    const uint64_t dr_down_b = uint64_t(M) * 608ull * 2ull;
    const uint64_t dr_rtr_b  = uint64_t(o0 + o1) * kTopK * router_rec_b;
    s.bytes_dr_ag = uint64_t(kMoeLayers) * peers * (dr_down_b + dr_rtr_b);
    s.calls_dr_ag = kMoeLayers * 2u;  // 2 chunks (2048+1772 baseline; H0+H1 overlapped opt)
    const uint64_t dr_h1_b = uint64_t(pp_m1) * 608ull * 2ull + uint64_t(o1) * kTopK * router_rec_b;
    s.exposed_dr_bytes = opt_enabled ? (uint64_t(kMoeLayers) * peers * dr_h1_b) : s.bytes_dr_ag;

    // 4. MoE routed FP32 4-pass RS (92 MoE layers)
    s.bytes_moe_rs = uint64_t(kMoeLayers) * uint64_t(non_own_M) * kRouted * 4ull;
    s.calls_moe_rs = kMoeLayers * 4u;

    // 5. Routed norm MXFP8 AG (92 MoE layers; 91 layers split H0+H1 with H1 hidden, last layer flat)
    const uint32_t rt_row = kRouted + (kRouted / 32u);
    const uint32_t split_moe_layers = opt_enabled ? (kMoeLayers - 1u) : 0u;
    const uint32_t flat_moe_layers  = kMoeLayers - split_moe_layers;
    s.bytes_routed_ag = uint64_t(split_moe_layers) * peers * uint64_t(o0 + o1) * rt_row +
                        uint64_t(flat_moe_layers)  * peers * uint64_t(oM)      * rt_row;
    s.calls_routed_ag = split_moe_layers * 2u + flat_moe_layers;
    s.exposed_routed_bytes = uint64_t(split_moe_layers) * peers * uint64_t(o0) * rt_row +
                             uint64_t(flat_moe_layers)  * peers * uint64_t(oM) * rt_row;

    // 6. up_proj A2A residual (92 MoE layers; rank 0 owns 1216 cols)
    s.bytes_up_a2a = uint64_t(kMoeLayers) * uint64_t(non_own_m0 + non_own_m1) * 1216ull * 2ull;
    s.calls_up_a2a = kMoeLayers * 2u;

    // 7. Next-layer pre-attn norm MXFP8 AG (93 layers)
    s.bytes_next_attn_ag = s.bytes_mlp_norm_ag;
    s.calls_next_attn_ag = s.calls_mlp_norm_ag;

    // 8. MLA Stage-1 DSA Top-K owner merge (24 MLA layers, 4 slabs of <=1024)
    const uint32_t slabs = (M + 1023u) / 1024u;
    const uint32_t eff_w = opt_enabled ? dsa_wire_width : kIdxKeep;
    // Scatter (score, pos) 8 B/entry + Gather winning pos 4 B/entry
    uint64_t dsa_b = uint64_t(non_own_M) * eff_w * 8ull + uint64_t(peers) * oM * kIdxKeep * 4ull;
    uint32_t dsa_c = slabs * 2u;  // scatter + gather per slab
    if (opt_enabled) {
        // 16-group (128-key) sample gather: 16 * 4 B/row + 1 u32 width word per slab
        dsa_b += uint64_t(peers) * (uint64_t(M) * 16ull * 4ull + uint64_t(slabs) * 4ull);
        dsa_c += slabs * 2u;
    }
    s.bytes_dsa_merge = uint64_t(kMlaLayers) * dsa_b;
    s.calls_dsa_merge = kMlaLayers * dsa_c;

    // 9. MLA Stage-2 prefix KV bulk AG (24 MLA layers, 1152 B/tok, exact rank-0 page ownership)
    const uint32_t start_pos = (total_kv_len > M) ? (total_kv_len - M) : 0u;
    const uint32_t repl_pages = repl_head_tokens >> 8u;
    const uint32_t tot_lp = (total_kv_len + 255u) >> 8u;
    const uint32_t pfx_lp = (start_pos + 255u) >> 8u;
    uint32_t r0_toks = 0u, max_own_pg = 0u;
    const uint32_t lp_lo = opt_enabled ? repl_pages : 0u;
    const uint32_t lp_hi = opt_enabled ? pfx_lp : tot_lp;
    const uint32_t kv_lim = opt_enabled ? start_pos : total_kv_len;
    uint32_t pg_cnt[COMM_V5_MAX_RANKS] = {};
    for (uint32_t lp = lp_lo; lp < lp_hi; lp++) {
        const uint32_t own = lp % ranks;
        pg_cnt[own]++;
        if (own == 0u) {
            const uint32_t base = lp << 8u;
            r0_toks += (kv_lim > base) ? ((kv_lim - base < 256u) ? (kv_lim - base) : 256u) : 0u;
        }
    }
    for (uint32_t r = 0u; r < ranks; r++) if (pg_cnt[r] > max_own_pg) max_own_pg = pg_cnt[r];
    const uint32_t pg_cap = peer_bytes / (256u * 1152u);  // 14 pages @ 4 MiB
    const uint32_t kv_waves = (max_own_pg > 0u) ? ((max_own_pg + pg_cap - 1u) / pg_cap) : 0u;
    s.bytes_mla_kv_bulk = uint64_t(kMlaLayers) * peers * uint64_t(r0_toks) * 1152ull;
    s.calls_mla_kv_bulk = kMlaLayers * kv_waves;
    return s;
}

}  // namespace kimi_comm_v5
#endif
