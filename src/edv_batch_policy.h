// Cross-stream union residency-aware batched Foveated-EDV policy & CPU reference.
// Shared by src/kernels_moe_trellis.cu (device) and host unit tests.
#pragma once

#include <cmath>
#include <cstdint>
#include "../include/kimi_fast.h"
#include "edv_special.h"

namespace kimi {

#ifdef __CUDACC__
#define KIMI_EDV_HD __host__ __device__ __forceinline__
#else
#define KIMI_EDV_HD inline
#endif

static constexpr uint32_t kMoeEdvDropped        = 0xFFFFFFFFu;
static constexpr uint32_t kMoeEdvDraftHotMinK   = 4u;
static constexpr uint32_t kMoeEdvUnionWords     = (KIMI_EXPERTS + 31u) / 32u;  // 896 / 32 = 28 uint32 words (896 bits)

// Smooth per-stream cap for multi-stream batches on TP4.
// All exact experts across ALL sibling streams (union_exact_bm) are FREE outside this cap.
// C=1 -> base_max_u (default 28); C=2..3 -> 24; C=4..5 -> 22; C=6..8 -> 20; C>=9 -> 18.
KIMI_EDV_HD uint32_t moe_edv_batch_stream_cap(uint32_t base_max_u, uint32_t batch_override_u, uint32_t n_streams) {
    if (n_streams < 2u) return base_max_u;
    if (batch_override_u > 0u) return batch_override_u;
    const uint32_t scaled = (n_streams <= 3u) ? 24u :
                            (n_streams <= 5u) ? 22u :
                            (n_streams <= 8u) ? 20u : 18u;
    return (scaled < base_max_u) ? scaled : base_max_u;
}

// Effective hot-only flag for a batched segment:
// - C=1 (n_streams < 2): respects global_hot_only (KIMI_TP4_EDV_DRAFT_HOT_ONLY, default 0).
// - C>=2 (n_streams >= 2): enabled if global_hot_only OR batch_hot_only (KIMI_TP4_BATCH_EDV_HOT_ONLY, default 1 on TP4).
KIMI_EDV_HD bool moe_edv_batch_hot_only_active(bool global_hot_only, bool batch_hot_only, uint32_t n_streams) {
    return global_hot_only || (batch_hot_only && n_streams >= 2u);
}

#ifndef __CUDACC__
// CPU-only exact reference of the 2-phase Cross-Stream Union Residency-Aware Batched EDV filter.
// Matches kimi_moe_edv_filter_segments_union_kernel bit-for-bit on determinism, kept sets, and gate renorm.
struct EdvBatchCpuStats {
    uint32_t total_exact_unique = 0u;
    uint32_t total_kept_unique  = 0u;
    uint32_t total_cold_exact   = 0u;
    uint32_t total_cold_draft_extra = 0u;  // cold experts NOT in union_exact_bm admitted by draft rows
    uint32_t draft_rows_checked = 0u;
    uint32_t draft_rows_min_kept = KIMI_TOP_K;
    uint32_t sibling_exact_reuses = 0u;    // draft picks kept via sibling stream exact row
};

inline float edv_cpu_sanitize_gate(float g) {
    return (std::isfinite(g) && g > 0.0f) ? g : 0.0f;
}

inline float edv_cpu_renorm_gate(float gs, float kept_sum, float orig_sum) {
    if (kept_sum <= 0.0f || orig_sum <= 0.0f || kept_sum == orig_sum) return gs;
    return gs * (orig_sum / kept_sum);
}

inline EdvBatchCpuStats edv_filter_segments_union_cpu(
    uint32_t* topk_ids,
    float* topk_gates,
    uint32_t n_rows,
    uint32_t n_streams,
    uint32_t n_seg,
    const uint32_t* row_start,
    const uint32_t* row_count,
    const uint16_t* exact_rows_arr,
    const float* path_prob,
    uint64_t batch_exact_row_mask,
    const bool* resident_bm,   // length KIMI_EXPERTS, nullptr => residency-blind (all hot)
    uint32_t base_max_u,
    uint32_t batch_override_u,
    bool renorm,
    bool global_hot_only,
    bool batch_hot_only,
    bool enable_cross_stream_union = true)
{
    EdvBatchCpuStats st{};
    uint32_t union_exact_bm[kMoeEdvUnionWords] = {};
    if (enable_cross_stream_union) {
        uint64_t emask = batch_exact_row_mask;
        if (emask == 0ull) {
            for (uint32_t s = 0u; s < n_seg; ++s) {
                const uint32_t r0 = row_start[s];
                const uint32_t m  = row_count[s];
                const uint32_t ex = exact_rows_arr ? (uint32_t(exact_rows_arr[s]) | 1u) : 1u;
                for (uint32_t r = 0u; r < m && r0 + r < 64u; ++r) {
                    if ((ex >> r) & 1u) emask |= (1ull << (r0 + r));
                }
            }
        }
        for (uint32_t r = 0u; r < n_rows && r < 64u; ++r) {
            if (!((emask >> r) & 1ull)) continue;
            for (uint32_t k = 0u; k < KIMI_TOP_K; ++k) {
                const uint32_t e = topk_ids[r * KIMI_TOP_K + k];
                if (e < KIMI_EXPERTS) {
                    union_exact_bm[e >> 5u] |= (1u << (e & 31u));
                }
            }
        }
    }

    auto in_union_exact = [&](uint32_t e) -> bool {
        return enable_cross_stream_union && e < KIMI_EXPERTS &&
               (((union_exact_bm[e >> 5u] >> (e & 31u)) & 1u) != 0u);
    };
    auto is_hot_fn = [&](uint32_t e) -> bool {
        return (!resident_bm) || (e < KIMI_EXPERTS && resident_bm[e]);
    };

    const uint32_t seg_cap = enable_cross_stream_union ? moe_edv_batch_stream_cap(base_max_u, batch_override_u, n_streams) : base_max_u;
    const bool res_active  = (resident_bm != nullptr);
    const bool hot_only    = res_active && moe_edv_batch_hot_only_active(global_hot_only, batch_hot_only, n_streams);

    constexpr uint32_t F_PINNED      = 1u << 16;
    constexpr uint32_t F_KEPT        = 1u << 17;
    constexpr uint32_t F_OWN_EXACT   = 1u << 18;
    constexpr uint32_t F_UNION_EXACT = 1u << 19;

    for (uint32_t s = 0u; s < n_seg; ++s) {
        const uint32_t r0 = row_start[s];
        const uint32_t m  = row_count[s];
        if (m < 2u || m > KIMI_MAX_DECODE_M || r0 + m > n_rows || path_prob[r0] != 1.0f) continue;

        const uint32_t exact_rows = exact_rows_arr ? (uint32_t(exact_rows_arr[s]) | 1u) : 1u;
        uint32_t* ids   = topk_ids + r0 * KIMI_TOP_K;
        float*    gates = topk_gates + r0 * KIMI_TOP_K;

        uint32_t s_first[KIMI_EXPERTS];
        uint32_t s_info[KIMI_EXPERTS];
        for (uint32_t e = 0u; e < KIMI_EXPERTS; ++e) {
            s_first[e] = kMoeEdvDropped;
            s_info[e]  = in_union_exact(e) ? (F_PINNED | F_UNION_EXACT) : 0u;
        }

        uint32_t s_id[KIMI_MAX_DECODE_M * KIMI_TOP_K];
        float    s_g[KIMI_MAX_DECODE_M * KIMI_TOP_K];
        float    s_pp[KIMI_MAX_DECODE_M];
        for (uint32_t r = 0u; r < m; ++r) {
            const float p = path_prob[r0 + r];
            s_pp[r] = (p >= 0.01f) ? (p < 1.0f ? p : 1.0f) : 0.01f;
        }

        const uint32_t n = m * KIMI_TOP_K;
        for (uint32_t tid = 0u; tid < n; ++tid) {
            const uint32_t r = tid >> 4u;
            const uint32_t e = ids[tid];
            const bool valid = (e < KIMI_EXPERTS);
            const float gs   = valid ? edv_cpu_sanitize_gate(gates[tid]) : 0.0f;
            const bool exact = (r == 0u) || ((exact_rows & (1u << r)) != 0u);
            s_id[tid] = valid ? e : kMoeEdvDropped;
            s_g[tid]  = gs;
            if (valid) {
                if (tid < s_first[e]) s_first[e] = tid;
                s_info[e] |= (1u << r) | (exact ? (F_PINNED | F_OWN_EXACT) : 0u);
            }
        }

        // Draft-row mandatory pin(s)
        for (uint32_t r = 0u; r < m; ++r) {
            const bool exact = (r == 0u) || ((exact_rows & (1u << r)) != 0u);
            if (exact) continue;
            uint32_t pin_k = 0u;
            uint32_t best_h = 0u;
            float    best_g = 0.0f;
            bool     any_pos = false;
            for (uint32_t k = 0u; k < KIMI_TOP_K; ++k) {
                const uint32_t tid = r * KIMI_TOP_K + k;
                const uint32_t e = s_id[tid];
                const bool valid = (e < KIMI_EXPERTS);
                const float gs = s_g[tid];
                const bool in_ex = valid && ((s_info[e] & (F_OWN_EXACT | F_UNION_EXACT)) != 0u);
                const bool is_h = valid && is_hot_fn(e);
                const uint32_t h = (gs > 0.0f) ? (in_ex ? 2u : (is_h ? 1u : 0u)) : 0u;
                if (gs > 0.0f) {
                    if (!any_pos || (h != best_h ? h > best_h : (gs > best_g || (gs == best_g && k < pin_k)))) {
                        any_pos = true;
                        best_h = h;
                        best_g = gs;
                        pin_k = k;
                    }
                }
            }
            uint32_t hot_pos_cnt = 0u;
            for (uint32_t k = 0u; k < KIMI_TOP_K; ++k) {
                const uint32_t tid = r * KIMI_TOP_K + k;
                const uint32_t e = s_id[tid];
                const bool valid = (e < KIMI_EXPERTS);
                const bool in_ex = valid && ((s_info[e] & (F_OWN_EXACT | F_UNION_EXACT)) != 0u);
                if (valid && (in_ex || is_hot_fn(e)) && s_g[tid] > 0.0f) hot_pos_cnt++;
            }
            if (!hot_only || hot_pos_cnt >= kMoeEdvDraftHotMinK) {
                const uint32_t e = s_id[r * KIMI_TOP_K + pin_k];
                if (e < KIMI_EXPERTS) s_info[e] |= F_PINNED;
            } else {
                // Safety floor: <4 positive (union_exact | hot) hits -> pin top min_k=4 by (in_exact=2 > hot=1 > cold=0, gs DESC, k ASC)
                for (uint32_t k = 0u; k < KIMI_TOP_K; ++k) {
                    const uint32_t tid = r * KIMI_TOP_K + k;
                    const uint32_t e = s_id[tid];
                    if (e >= KIMI_EXPERTS) continue;
                    const float gs = s_g[tid];
                    const bool in_ex = (s_info[e] & (F_OWN_EXACT | F_UNION_EXACT)) != 0u;
                    const uint32_t mt = in_ex ? 2u : (is_hot_fn(e) ? 1u : 0u);
                    uint32_t row_rank = 0u;
                    for (uint32_t j = 0u; j < KIMI_TOP_K; ++j) {
                        const uint32_t ej = s_id[r * KIMI_TOP_K + j];
                        if (ej >= KIMI_EXPERTS) continue;
                        const float gj = s_g[r * KIMI_TOP_K + j];
                        const bool exj = (s_info[ej] & (F_OWN_EXACT | F_UNION_EXACT)) != 0u;
                        const uint32_t ot = exj ? 2u : (is_hot_fn(ej) ? 1u : 0u);
                        const bool better = (ot != mt) ? (ot > mt) : (gj > gs || (gj == gs && j < k));
                        if (better) row_rank++;
                    }
                    if (row_rank < kMoeEdvDraftHotMinK) {
                        s_info[e] |= F_PINNED;
                    }
                }
            }
        }

        // Candidate scoring & charging
        struct Cand { uint32_t e; bool hot; float score; };
        Cand cands[KIMI_MAX_DECODE_M * KIMI_TOP_K];
        uint32_t ncand = 0u;
        uint32_t n_pinned = 0u;

        for (uint32_t tid = 0u; tid < n; ++tid) {
            const uint32_t e = s_id[tid];
            if (e >= KIMI_EXPERTS) continue;
            const bool is_owner = (s_first[e] == tid);
            if (!is_owner) continue;
            const uint32_t info = s_info[e];
            const bool pinned = (info & F_PINNED) != 0u;
            const bool sibling_exact_only = ((info & F_UNION_EXACT) != 0u) && ((info & F_OWN_EXACT) == 0u);
#if KIMI_TURBO_EDV_SPECIAL_GUARD
            const bool charge = !sibling_exact_only && edv_charge_pin(is_owner, pinned, info, exact_rows);
#else
            const bool charge = !sibling_exact_only && is_owner && pinned;
#endif
            if (charge) n_pinned++;
            const bool hot = is_hot_fn(e);
            if (!pinned && (!hot_only || hot)) {
                float score = 0.0f;
                for (uint32_t rr = 0u; rr < m; ++rr) {
                    if (!((info >> rr) & 1u)) continue;
                    float ge = 0.0f;
                    for (uint32_t j = 0u; j < KIMI_TOP_K; ++j) {
                        if (s_id[rr * KIMI_TOP_K + j] == e) ge = s_g[rr * KIMI_TOP_K + j];
                    }
                    score = std::fma(s_pp[rr], ge, score);
                }
                if (!(score >= 0.0f)) score = 0.0f;
                cands[ncand++] = {e, hot, score};
            }
        }

        const uint32_t budget = (seg_cap > n_pinned) ? (seg_cap - n_pinned) : 0u;
        for (uint32_t i = 0u; i < ncand; ++i) {
            uint32_t rank = 0u;
            for (uint32_t j = 0u; j < ncand && rank < budget; ++j) {
                const bool better = (cands[j].hot != cands[i].hot)
                                        ? cands[j].hot
                                        : (cands[j].score > cands[i].score ||
                                           (cands[j].score == cands[i].score && cands[j].e < cands[i].e));
                if (better) rank++;
            }
            if (rank < budget) s_info[cands[i].e] |= F_KEPT;
        }

        // Write back draft rows with renorm
        for (uint32_t r = 0u; r < m; ++r) {
            const bool exact = (r == 0u) || ((exact_rows & (1u << r)) != 0u);
            if (exact) continue;
            float orig_sum = 0.0f;
            float kept_sum = 0.0f;
            uint32_t kept_cnt = 0u;
            for (uint32_t k = 0u; k < KIMI_TOP_K; ++k) {
                const uint32_t tid = r * KIMI_TOP_K + k;
                const uint32_t e = s_id[tid];
                const float gs = s_g[tid];
                const bool keep = (e < KIMI_EXPERTS) && ((s_info[e] & (F_PINNED | F_KEPT)) != 0u);
                orig_sum += gs;
                if (keep) {
                    kept_sum += gs;
                    kept_cnt++;
                    if (((s_info[e] & F_UNION_EXACT) != 0u) && ((s_info[e] & F_OWN_EXACT) == 0u)) {
                        st.sibling_exact_reuses++;
                    }
                }
            }
            st.draft_rows_checked++;
            if (kept_cnt < st.draft_rows_min_kept) st.draft_rows_min_kept = kept_cnt;
            for (uint32_t k = 0u; k < KIMI_TOP_K; ++k) {
                const uint32_t tid = r * KIMI_TOP_K + k;
                const uint32_t e = s_id[tid];
                if (e >= KIMI_EXPERTS) continue;
                const bool keep = ((s_info[e] & (F_PINNED | F_KEPT)) != 0u);
                if (!keep) {
                    ids[tid] = kMoeEdvDropped;
                    gates[tid] = 0.0f;
                } else {
                    const float out = renorm ? edv_cpu_renorm_gate(s_g[tid], kept_sum, orig_sum) : s_g[tid];
                    gates[tid] = out;
                }
            }
        }
    }

    // Aggregate batch-wide stats
    bool seen_kept[KIMI_EXPERTS] = {};
    for (uint32_t r = 0u; r < n_rows; ++r) {
        for (uint32_t k = 0u; k < KIMI_TOP_K; ++k) {
            const uint32_t e = topk_ids[r * KIMI_TOP_K + k];
            if (e < KIMI_EXPERTS) seen_kept[e] = true;
        }
    }
    for (uint32_t e = 0u; e < KIMI_EXPERTS; ++e) {
        const bool uex = in_union_exact(e);
        const bool hot = is_hot_fn(e);
        if (uex) {
            st.total_exact_unique++;
            if (!hot) st.total_cold_exact++;
        }
        if (seen_kept[e]) {
            st.total_kept_unique++;
            if (!uex && !hot) st.total_cold_draft_extra++;
        }
    }
    return st;
}
#endif

#undef KIMI_EDV_HD

}  // namespace kimi
