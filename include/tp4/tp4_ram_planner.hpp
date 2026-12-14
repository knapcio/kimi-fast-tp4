#pragma once

#include "tp4_geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace kimi_tp4 {

// ============================================================================
// Audited TP4 Per-Rank RAM Planner (Fable 5.2 Audit + Ideas #2-#8)
// ============================================================================
// Anchored to real GB10 Spark measurements (`rank0_RDF.log.gz`: 121.69 GiB MemTotal)
// and `sim/geometry.py`. Encodes all RAM capacity knobs from TP4-STREAMING-BACKLOG.md:
//   - Idea #2: prefill_replicas=false  (+2.96 GiB  = +22 experts/layer)
//   - Idea #3: packed_prefill=false    (+1,544 MiB = +11 experts/layer)
//   - Idea #4: os_margin_gib=4.0       (+1.69 GiB  = +12 experts/layer w/ eviction valve)
//   - Idea #5: compute_nonuniform_layer_caps(train_layer_misses, total_dyn_budget)
//   - Idea #6: kda_slots tunable       (~107 MiB/slot) + 512 MiB async prefix write cap
//   - Idea #7: sharded_embed=true      (0.55 GiB vs 2.19 GiB = +12 experts/layer)
//   - Idea #8: kv_borrow_gib           (up to +4.64 GiB = +30+ experts/layer at short ctx)

namespace ram_constants {
static constexpr double   kMiB                     = 1024.0 * 1024.0;
static constexpr double   kGiB                     = 1024.0 * 1024.0 * 1024.0;
static constexpr double   kSparkLinuxMemTotalGib   = 121.69;
static constexpr double   kEmbedReplicatedBytes    = double(kVocabFull) * double(kHiddenFull) * 2.0;   // 2.1875 GiB
static constexpr double   kEmbedShardedTp4Bytes    = double(kVocabTp4)  * double(kHiddenFull) * 2.0;   // 0.546875 GiB
static constexpr double   kDenseDefaultTp6Bytes    = 7054.0 * kMiB;
static constexpr double   kDenseTurboTp6Bytes      = 6024.0 * kMiB;
static constexpr double   kDenseTp4Scale           = 1.48;
static constexpr double   kCarveoutBytes           = 1916.0 * kMiB;
static constexpr double   kSharedK2Tp6LayerBytes   = 3.0 * 8.0 * 56.0 * 4096.0 + 24576.0 * 2.0;
static constexpr double   kSharedK2Tp4Scale        = 1.5;
static constexpr double   kDsparkTp6Bytes          = 780.0 * kMiB;
static constexpr double   kDsparkTp4Scale          = 1.45;
static constexpr double   kMlaBf16BytesPerTokLayer = 1152.0;  // 576 * 2 B
static constexpr double   kMlaFp8BytesPerTokLayer  = 594.0;   // FP8 + block scales
static constexpr double   kDsaBf16BytesPerTokLayer = 256.0;   // 128 * 2 B
static constexpr uint32_t kKvReplicatedHeadTokens  = 16384u;
static constexpr double   kKdaSlotBytesTp4         = 107.0 * kMiB;
static constexpr double   kPrefillReplicasGib      = 2.96;    // Idea #2: ~22 experts/layer
static constexpr double   kPackedPrefillBytes      = 1544.0 * kMiB;  // Idea #3: 1,544 MiB (~11 experts/layer)
static constexpr double   kWorkspaceBaseGib        = 4.8 - (kPackedPrefillBytes / kGiB);  // 3.2921875 GiB
static constexpr double   kCudaRdmaRuntimeGib      = 3.0;
}  // namespace ram_constants

struct Tp4RamPlanConfig {
    double   mem_total_gib         = ram_constants::kSparkLinuxMemTotalGib;  // 121.69 GiB
    bool     turbo                 = false;   // W4/W6 dense arenas vs Default Z2B
    bool     use_carveout          = true;    // 1,916 MiB GB10 display carve-out
    bool     sharded_embed         = false;   // Idea #7: 0.55 GiB vs 2.19 GiB
    bool     prefill_replicas      = false;   // Idea #2: OFF on TP4 (+22 exp/layer)
    bool     packed_prefill        = false;   // Idea #3: OFF on TP4 (+11 exp/layer)
    uint32_t kv_tokens             = 524288u; // 512K context window
    bool     kv_fp8                = false;   // BF16 MLA+DSA (lossless default)
    uint32_t kda_slots             = 22u;     // Idea #6: tunable KDA recurrent state slots
    double   workspace_base_gib    = ram_constants::kWorkspaceBaseGib;
    double   cuda_rdma_runtime_gib = ram_constants::kCudaRdmaRuntimeGib;
    double   os_margin_gib         = 4.0;     // Idea #4: 4.0 GiB w/ lockstep eviction valve
    double   kv_borrow_gib         = 0.0;     // Idea #8: unused KV-pool RAM loaned to experts
    double   prefix_write_cap_mib  = 512.0;   // Idea #6: byte-capped async prefix write queue
    uint32_t num_moe_layers        = kNumMoeLayers;
    uint32_t num_mla_layers        = kNumMlaLayers;
    uint32_t num_experts           = kNumExperts;
};

struct Tp4RamPlan {
    double   mem_total_gib             = 0.0;
    double   embed_gib                 = 0.0;
    double   dense_gib                 = 0.0;
    double   shared_k2_gib             = 0.0;
    double   dspark_gib                = 0.0;
    double   kv_pool_gib               = 0.0;
    double   kv_borrowed_gib           = 0.0;
    double   kda_slots_gib             = 0.0;
    double   prefill_replicas_gib      = 0.0;
    double   packed_prefill_gib        = 0.0;
    double   workspace_and_runtime_gib = 0.0;
    double   os_margin_gib             = 0.0;
    double   prefix_write_cap_gib      = 0.0;
    double   total_non_moe_gib         = 0.0;
    double   available_for_moe_gib     = 0.0;
    double   moe_full_rank_gib         = 0.0;
    double   nvme_cold_gib_per_rank    = 0.0;
    uint32_t avg_resident_cap          = 0u;
    uint32_t cold_experts              = 0u;
    uint64_t total_resident_slots      = 0ull;
    double   resident_fraction         = 0.0;
};

inline Tp4RamPlan compute_tp4_ram_plan(const Tp4RamPlanConfig& cfg = Tp4RamPlanConfig{}) {
    using namespace ram_constants;
    if (cfg.num_moe_layers == 0u || cfg.num_experts == 0u) {
        throw std::invalid_argument("compute_tp4_ram_plan requires non-zero layers and experts");
    }

    Tp4RamPlan p{};
    p.mem_total_gib = std::max(0.0, cfg.mem_total_gib);

    // 1. SEC_EMBED: full replicated 2.1875 GiB vs TP4 row-sharded 0.546875 GiB (#7)
    p.embed_gib = (cfg.sharded_embed ? kEmbedShardedTp4Bytes : kEmbedReplicatedBytes) / kGiB;

    // 2. Dense arenas (TP6 scaled 1.48x) minus GB10 display carve-out
    const double dense_raw =
        (cfg.turbo ? kDenseTurboTp6Bytes : kDenseDefaultTp6Bytes) * kDenseTp4Scale;
    const double carveout = cfg.use_carveout ? kCarveoutBytes : 0.0;
    p.dense_gib = std::max(0.0, dense_raw - carveout) / kGiB;

    // 3. Shared K2 (exact 6/4 = 1.5x)
    p.shared_k2_gib =
        (double(cfg.num_moe_layers) * kSharedK2Tp6LayerBytes * kSharedK2Tp4Scale) / kGiB;

    // 4. DSpark (~1.45x TP6)
    p.dspark_gib = (kDsparkTp6Bytes * kDsparkTp4Scale) / kGiB;

    // 5. MLA + DSA KV pool (sharded across 4 ranks + 16K replicated head pages)
    const double mla_bpt = cfg.kv_fp8 ? kMlaFp8BytesPerTokLayer : kMlaBf16BytesPerTokLayer;
    const double total_bpt_layer = mla_bpt + kDsaBf16BytesPerTokLayer;
    const double kv_sharded_bytes =
        double(cfg.kv_tokens) * double(cfg.num_mla_layers) * total_bpt_layer / double(kWorldSize);
    const double kv_repl_head_bytes =
        double(kKvReplicatedHeadTokens) * double(cfg.num_mla_layers) * total_bpt_layer;
    p.kv_pool_gib = (kv_sharded_bytes + kv_repl_head_bytes) / kGiB;

    // Idea #8: borrowed KV pages (clamped to [0, kv_pool_gib])
    p.kv_borrowed_gib = std::clamp(cfg.kv_borrow_gib, 0.0, p.kv_pool_gib);

    // 6. KDA recurrent state slots (#6)
    p.kda_slots_gib = (double(cfg.kda_slots) * kKdaSlotBytesTp4) / kGiB;

    // 7. Optional TP4 workspace toggles (#2 prefill replicas, #3 packed-prefill)
    p.prefill_replicas_gib = cfg.prefill_replicas ? kPrefillReplicasGib : 0.0;
    p.packed_prefill_gib   = cfg.packed_prefill ? (kPackedPrefillBytes / kGiB) : 0.0;
    p.workspace_and_runtime_gib =
        std::max(0.0, cfg.workspace_base_gib) +
        std::max(0.0, cfg.cuda_rdma_runtime_gib) +
        p.prefill_replicas_gib +
        p.packed_prefill_gib;

    // 8. OS / watchdog safety margin (#4: 4.0 GiB w/ eviction valve vs 5.69 GiB static)
    p.os_margin_gib        = std::max(0.0, cfg.os_margin_gib);
    p.prefix_write_cap_gib = std::max(0.0, cfg.prefix_write_cap_mib) / 1024.0;

    // Net non-MoE memory footprint (borrowed KV pages return directly to MoE pool;
    // prefix_write_cap_gib is reserved for the byte-capped async prefix write queue)
    p.total_non_moe_gib =
        p.embed_gib +
        p.dense_gib +
        p.shared_k2_gib +
        p.dspark_gib +
        (p.kv_pool_gib - p.kv_borrowed_gib) +
        p.kda_slots_gib +
        p.workspace_and_runtime_gib +
        p.os_margin_gib +
        p.prefix_write_cap_gib;

    p.available_for_moe_gib = std::max(0.0, p.mem_total_gib - p.total_non_moe_gib);

    const double bytes_per_expert_all_layers =
        double(cfg.num_moe_layers) * double(kExpertAlignedBytesTp4);
    p.moe_full_rank_gib = (double(cfg.num_experts) * bytes_per_expert_all_layers) / kGiB;

    const double raw_experts =
        std::floor((p.available_for_moe_gib * kGiB) / bytes_per_expert_all_layers);
    const uint32_t resident = static_cast<uint32_t>(
        std::min<double>(double(cfg.num_experts), std::max<double>(0.0, raw_experts)));

    p.avg_resident_cap       = resident;
    p.cold_experts           = cfg.num_experts - resident;
    p.total_resident_slots   = uint64_t(resident) * uint64_t(cfg.num_moe_layers);
    p.resident_fraction      = double(resident) / double(cfg.num_experts);
    p.nvme_cold_gib_per_rank = (double(p.cold_experts) * bytes_per_expert_all_layers) / kGiB;
    return p;
}

// ============================================================================
// Idea #5: Non-Uniform Per-Layer Dynamic Pool Allocator (`cap[L]`)
// ============================================================================
// Bounded Hamilton (largest-remainder) apportionment proportional to
// `train_layer_misses[L]`. Deterministic tie-breaking (weight DESC, layer ASC),
// exact budget conservation (unless saturated by per-layer upper bounds), and
// graceful uniform fallback when all misses are zero.
inline std::vector<uint32_t> compute_nonuniform_layer_caps_bounded(
    const std::vector<double>& train_layer_misses,
    uint32_t total_dyn_budget,
    const std::vector<uint32_t>& min_caps,
    const std::vector<uint32_t>& max_caps)
{
    const size_t n = train_layer_misses.size();
    if (n == 0u) return {};
    if (min_caps.size() != n || max_caps.size() != n) {
        throw std::invalid_argument("min_caps and max_caps must match train_layer_misses size");
    }

    std::vector<double> weights(n, 0.0);
    uint64_t sum_lo = 0ull;
    uint64_t sum_hi = 0ull;
    for (size_t i = 0u; i < n; ++i) {
        if (std::isnan(train_layer_misses[i]) || std::isinf(train_layer_misses[i])) {
            throw std::invalid_argument("train_layer_misses contains NaN or Inf");
        }
        if (min_caps[i] > max_caps[i]) {
            throw std::invalid_argument("min_caps[i] exceeds max_caps[i]");
        }
        weights[i] = std::max(0.0, train_layer_misses[i]);
        sum_lo += min_caps[i];
        sum_hi += max_caps[i];
    }

    // Degenerate case: total budget below sum of minimum caps -> allocate proportionally up to min_caps
    if (uint64_t(total_dyn_budget) <= sum_lo) {
        std::vector<uint32_t> zeros(n, 0u);
        if (sum_lo == 0ull || total_dyn_budget == 0u) return zeros;
        return compute_nonuniform_layer_caps_bounded(train_layer_misses, total_dyn_budget, zeros, min_caps);
    }

    // Saturated case: budget covers every layer's upper bound
    if (uint64_t(total_dyn_budget) >= sum_hi) {
        return max_caps;
    }

    std::vector<uint32_t> caps = min_caps;
    uint32_t rem = static_cast<uint32_t>(uint64_t(total_dyn_budget) - sum_lo);
    std::vector<uint8_t> active(n, 0u);
    for (size_t i = 0u; i < n; ++i) {
        active[i] = (caps[i] < max_caps[i]) ? 1u : 0u;
    }

    while (rem > 0u) {
        double w_sum = 0.0;
        size_t active_cnt = 0u;
        for (size_t i = 0u; i < n; ++i) {
            if (!active[i]) continue;
            w_sum += weights[i];
            ++active_cnt;
        }
        if (active_cnt == 0u) break;
        const bool uniform_fallback = (w_sum <= 0.0);
        const double denom = uniform_fallback ? double(active_cnt) : w_sum;

        bool saturated_any = false;
        std::vector<double> ideal(n, 0.0);
        for (size_t i = 0u; i < n; ++i) {
            if (!active[i]) continue;
            const double wi = uniform_fallback ? 1.0 : weights[i];
            ideal[i] = (double(rem) * wi) / denom;
            const uint32_t room = max_caps[i] - caps[i];
            if (ideal[i] >= double(room)) {
                caps[i] = max_caps[i];
                rem -= room;
                active[i] = 0u;
                saturated_any = true;
            }
        }
        if (saturated_any) continue;

        struct RemOrder {
            size_t idx;
            double frac;
            double weight;
        };
        std::vector<RemOrder> order;
        order.reserve(active_cnt);
        for (size_t i = 0u; i < n; ++i) {
            if (!active[i]) continue;
            const uint32_t add = static_cast<uint32_t>(std::floor(ideal[i]));
            caps[i] += add;
            rem -= add;
            const double wi = uniform_fallback ? 1.0 : weights[i];
            order.push_back({i, ideal[i] - double(add), wi});
        }

        std::sort(order.begin(), order.end(), [](const RemOrder& a, const RemOrder& b) {
            if (a.frac != b.frac) return a.frac > b.frac;
            if (a.weight != b.weight) return a.weight > b.weight;
            return a.idx < b.idx;
        });

        for (const auto& item : order) {
            if (rem == 0u) break;
            if (caps[item.idx] < max_caps[item.idx]) {
                ++caps[item.idx];
                --rem;
            }
        }
        break;
    }

    return caps;
}

inline std::vector<uint32_t> compute_nonuniform_layer_caps(
    const std::vector<double>& train_layer_misses,
    uint32_t total_dyn_budget,
    uint32_t min_cap_per_layer = kTopK,
    uint32_t max_cap_per_layer = kNumExperts)
{
    const size_t n = train_layer_misses.size();
    if (n == 0u) return {};
    // Enforce floor >= kTopK (16u), clamped only if max_cap_per_layer < kTopK or
    // total_dyn_budget cannot satisfy sum(lo).
    const uint32_t enforced_min = std::max(min_cap_per_layer, kTopK);
    const uint32_t capped_min = std::min(enforced_min, max_cap_per_layer);
    uint32_t effective_min = capped_min;
    if (uint64_t(total_dyn_budget) < uint64_t(n) * uint64_t(capped_min)) {
        effective_min = static_cast<uint32_t>(total_dyn_budget / n);
    }
    std::vector<uint32_t> lo(n, effective_min);
    std::vector<uint32_t> hi(n, max_cap_per_layer);
    return compute_nonuniform_layer_caps_bounded(train_layer_misses, total_dyn_budget, lo, hi);
}

inline std::vector<uint32_t> compute_nonuniform_layer_caps(
    const std::vector<double>& train_layer_misses,
    uint32_t total_dyn_budget,
    const std::vector<uint32_t>& pinned_per_layer,
    uint32_t min_cap_per_layer = kTopK,
    uint32_t num_experts = kNumExperts)
{
    const size_t n = train_layer_misses.size();
    if (pinned_per_layer.size() != n) {
        throw std::invalid_argument("pinned_per_layer size must match train_layer_misses size");
    }
    if (n == 0u) return {};
    // Enforce floor >= kTopK (16u), clamped only when layer pinned >= num_experts - kTopK
    // or total_dyn_budget < sum(lo).
    const uint32_t enforced_min = std::max(min_cap_per_layer, kTopK);
    std::vector<uint32_t> lo(n);
    std::vector<uint32_t> hi(n);
    uint64_t sum_lo = 0ull;
    for (size_t i = 0u; i < n; ++i) {
        if (pinned_per_layer[i] > num_experts) {
            throw std::invalid_argument("pinned_per_layer[i] exceeds num_experts");
        }
        hi[i] = num_experts - pinned_per_layer[i];
        lo[i] = std::min(enforced_min, hi[i]);
        sum_lo += lo[i];
    }
    if (uint64_t(total_dyn_budget) < sum_lo) {
        const uint32_t fallback_min = static_cast<uint32_t>(total_dyn_budget / n);
        for (size_t i = 0u; i < n; ++i) {
            lo[i] = std::min(fallback_min, hi[i]);
        }
    }
    return compute_nonuniform_layer_caps_bounded(train_layer_misses, total_dyn_budget, lo, hi);
}

inline std::vector<uint32_t> compute_nonuniform_layer_caps(
    const std::vector<uint64_t>& train_layer_misses,
    uint32_t total_dyn_budget,
    uint32_t min_cap_per_layer = kTopK,
    uint32_t max_cap_per_layer = kNumExperts)
{
    std::vector<double> d(train_layer_misses.size());
    for (size_t i = 0u; i < train_layer_misses.size(); ++i) {
        d[i] = static_cast<double>(train_layer_misses[i]);
    }
    return compute_nonuniform_layer_caps(d, total_dyn_budget, min_cap_per_layer, max_cap_per_layer);
}

}  // namespace kimi_tp4
