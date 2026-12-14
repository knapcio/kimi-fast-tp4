// Host unit test for plan_moe_prefill_superbatches() & plan_moe_prefill_hot_first() (no GPU required)
#include "moe_prefill_full.cuh"
#include <cassert>
#include <cstdio>
#include <unordered_set>
#include <vector>

using kimi_v5::MoePrefillHotColdPlan;
using kimi_v5::MoePrefillSuperBatch;
using kimi_v5::MoePrefillTile;
using kimi_v5::plan_moe_prefill_hot_first;
using kimi_v5::plan_moe_prefill_superbatches;

struct MockResidency {
    bool hot[KIMI_EXPERTS]{};
};

static bool mock_is_resident(void* ctx, uint32_t eid) {
    auto* r = static_cast<const MockResidency*>(ctx);
    return eid < KIMI_EXPERTS && r->hot[eid];
}

static void verify_partition(const std::vector<MoePrefillTile>& tiles,
                             const MockResidency* res,
                             uint32_t cold_cap,
                             uint32_t expected_max_sbs,
                             const char* label) {
    MoePrefillSuperBatch sbs[KIMI_EXPERTS + 1u]{};
    const uint32_t ns = plan_moe_prefill_superbatches(
        tiles.data(), uint32_t(tiles.size()),
        res ? &mock_is_resident : nullptr,
        const_cast<MockResidency*>(res),
        cold_cap, sbs);

    if (tiles.empty()) {
        assert(ns == 0u);
        std::printf("[PASS] sb/%s: 0 tiles -> 0 superbatches\n", label);
        return;
    }

    assert(ns >= 1u && ns <= expected_max_sbs);
    assert(sbs[0].t_lo == 0u);
    assert(sbs[ns - 1u].t_hi == uint32_t(tiles.size()));

    std::unordered_set<uint32_t> seen_experts_global;
    uint32_t total_cold_reads = 0u;

    for (uint32_t b = 0u; b < ns; ++b) {
        assert(sbs[b].t_lo < sbs[b].t_hi);
        if (b > 0u) assert(sbs[b].t_lo == sbs[b - 1u].t_hi);

        std::unordered_set<uint32_t> sb_experts;
        uint32_t sb_cold = 0u;
        for (uint32_t t = sbs[b].t_lo; t < sbs[b].t_hi; ++t) {
            const uint32_t eid = tiles[t].expert_id;
            if (sb_experts.insert(eid).second) {
                assert(seen_experts_global.insert(eid).second);
                const bool is_cold = res ? !res->hot[eid] : true;
                if (is_cold) {
                    sb_cold++;
                    total_cold_reads++;
                }
            }
        }
        assert(sb_cold <= cold_cap);
    }

    std::printf("[PASS] sb/%s: tiles=%zu -> %u superbatches (vs %zu 64-tile batches), cold_reads=%u, 0 straddles\n",
                label, tiles.size(), ns, (tiles.size() + 63u) / 64u, total_cold_reads);
}

static void verify_hot_first(const std::vector<MoePrefillTile>& tiles,
                             const MockResidency* res,
                             uint32_t cold_cap,
                             uint32_t expected_max_cold_sbs,
                             const char* label) {
    const uint32_t nt = uint32_t(tiles.size());
    std::vector<MoePrefillTile> reordered(nt ? nt : 1u);
    std::vector<uint32_t> remap(nt ? nt : 1u, 0xFFFFFFFFu);
    MoePrefillSuperBatch cold_sbs[KIMI_EXPERTS + 1u]{};

    const MoePrefillHotColdPlan plan = plan_moe_prefill_hot_first(
        tiles.empty() ? nullptr : tiles.data(), nt,
        res ? &mock_is_resident : nullptr,
        const_cast<MockResidency*>(res),
        cold_cap, reordered.data(), remap.data(), cold_sbs);

    // 1. 100% tile conservation
    assert(plan.n_hot + plan.n_cold == nt);

    if (nt == 0u) {
        assert(plan.n_hot == 0u && plan.n_cold == 0u && plan.num_cold_sb == 0u);
        std::printf("[PASS] hot_first/%s: 0 tiles -> 0 hot, 0 cold, 0 cold_sbs\n", label);
        return;
    }

    // 2. Exact bijection orig_t -> new_t and exact tile metadata preservation
    std::vector<uint8_t> seen_new(nt, 0u);
    for (uint32_t orig_t = 0u; orig_t < nt; ++orig_t) {
        const uint32_t new_t = remap[orig_t];
        assert(new_t < nt);
        assert(seen_new[new_t] == 0u);
        seen_new[new_t] = 1u;
        assert(reordered[new_t].expert_id == tiles[orig_t].expert_id);
        assert(reordered[new_t].start_off == tiles[orig_t].start_off);
        assert(reordered[new_t].nr        == tiles[orig_t].nr);
    }

    // 3. Hot prefix [0..n_hot): all resident, ascending expert_id order
    for (uint32_t t = 0u; t < plan.n_hot; ++t) {
        const uint32_t eid = reordered[t].expert_id;
        assert(res != nullptr && res->hot[eid]);
        if (t > 0u) assert(reordered[t - 1u].expert_id <= eid);
    }

    // 4. Cold suffix [n_hot..nt): all non-resident, ascending expert_id order
    for (uint32_t t = plan.n_hot; t < nt; ++t) {
        const uint32_t eid = reordered[t].expert_id;
        assert(res == nullptr || !res->hot[eid]);
        if (t > plan.n_hot) assert(reordered[t - 1u].expert_id <= eid);
    }

    // 5. 0-cold fast path check
    if (plan.n_cold == 0u) {
        assert(plan.num_cold_sb == 0u);
        for (uint32_t t = 0u; t < nt; ++t) assert(remap[t] == t);
        std::printf("[PASS] hot_first/%s: tiles=%u (100%% hot fast path -> 0 cold_sbs, identity remap)\n",
                    label, nt);
        return;
    }

    // 6. Cold superbatches cover [n_hot..nt) contiguously on exact expert-ID boundaries (0 straddles!)
    assert(plan.num_cold_sb >= 1u && plan.num_cold_sb <= expected_max_cold_sbs);
    assert(cold_sbs[0].t_lo == plan.n_hot);
    assert(cold_sbs[plan.num_cold_sb - 1u].t_hi == nt);

    std::unordered_set<uint32_t> seen_cold_global;
    uint32_t total_cold_experts = 0u;
    for (uint32_t b = 0u; b < plan.num_cold_sb; ++b) {
        assert(cold_sbs[b].t_lo < cold_sbs[b].t_hi);
        if (b > 0u) assert(cold_sbs[b].t_lo == cold_sbs[b - 1u].t_hi);
        std::unordered_set<uint32_t> sb_experts;
        for (uint32_t t = cold_sbs[b].t_lo; t < cold_sbs[b].t_hi; ++t) {
            const uint32_t eid = reordered[t].expert_id;
            assert(res == nullptr || !res->hot[eid]);
            if (sb_experts.insert(eid).second) {
                assert(seen_cold_global.insert(eid).second);  // 0 straddles!
                total_cold_experts++;
            }
        }
        assert(sb_experts.size() <= cold_cap);
    }

    // 7. Verify scatter-reduce batch coverage: every original tile maps into exactly ONE GPU batch
    //    across [0..n_hot) in 64-tile chunks + cold_sbs[0..num_cold_sb) in 64-tile chunks!
    std::vector<uint32_t> orig_hits(nt, 0u);
    auto mark_range = [&](uint32_t lo, uint32_t hi) {
        for (uint32_t t0 = lo; t0 < hi; t0 += kimi_v5::MOE_PF_BATCH_TILES) {
            const uint32_t t1 = (t0 + kimi_v5::MOE_PF_BATCH_TILES <= hi) ? (t0 + kimi_v5::MOE_PF_BATCH_TILES) : hi;
            for (uint32_t orig_t = 0u; orig_t < nt; ++orig_t) {
                const uint32_t nt_idx = remap[orig_t];
                if (nt_idx >= t0 && nt_idx < t1) orig_hits[orig_t]++;
            }
        }
    };
    if (plan.n_hot > 0u) mark_range(0u, plan.n_hot);
    for (uint32_t b = 0u; b < plan.num_cold_sb; ++b) mark_range(cold_sbs[b].t_lo, cold_sbs[b].t_hi);
    for (uint32_t orig_t = 0u; orig_t < nt; ++orig_t) assert(orig_hits[orig_t] == 1u);

    std::printf("[PASS] hot_first/%s: tiles=%u (hot=%u, cold=%u) -> %u cold_sbs, cold_experts=%u, 0 straddles\n",
                label, nt, plan.n_hot, plan.n_cold, plan.num_cold_sb, total_cold_experts);
}

int main() {
    // 1. Empty tiles
    verify_partition({}, nullptr, 64u, 0u, "empty");
    verify_hot_first({}, nullptr, 64u, 0u, "empty");

    // Build realistic M=4096 sorted tile layout: 896 unique experts, ~1,350 tiles (1..3 tiles per expert)
    std::vector<MoePrefillTile> tiles;
    uint32_t off = 0u;
    for (uint32_t e = 0u; e < KIMI_EXPERTS; ++e) {
        const uint32_t nt = (e % 7u == 0u) ? 3u : ((e % 3u == 0u) ? 2u : 1u);
        for (uint32_t k = 0u; k < nt; ++k) {
            tiles.push_back(MoePrefillTile{e, off, 64u});
            off += 64u;
        }
    }

    // 2. TP4 cap=675/896 (75.3% resident, 221 cold experts -> <= ceil(221/64)=4 cold superbatches!)
    MockResidency res675{};
    for (uint32_t e = 0u; e < KIMI_EXPERTS; ++e) {
        res675.hot[e] = ((e * 17u) % KIMI_EXPERTS) < 675u;
    }
    verify_partition(tiles, &res675, 64u, 4u, "tp4_cap675_M4096");
    verify_hot_first(tiles, &res675, 64u, 4u, "tp4_cap675_M4096");

    // 3. TP4 cap=680/896 (75.9% resident, 216 cold experts) across bank capacities 64, 80, 96, 108, 128
    MockResidency res680{};
    for (uint32_t e = 0u; e < KIMI_EXPERTS; ++e) {
        res680.hot[e] = ((e * 29u) % KIMI_EXPERTS) < 680u;
    }
    verify_hot_first(tiles, &res680, 64u, 4u, "tp4_cap680_M4096_slot64");
    verify_partition(tiles, &res680, 108u, 2u, "tp4_cap680_M4096_slot108");
    verify_hot_first(tiles, &res680, 108u, 2u, "tp4_cap680_M4096_slot108");
    verify_hot_first(tiles, &res680, 80u, 3u, "tp4_cap680_M4096_slot80");
    verify_hot_first(tiles, &res680, 96u, 3u, "tp4_cap680_M4096_slot96");
    verify_hot_first(tiles, &res680, 128u, 2u, "tp4_cap680_M4096_slot128");
    verify_partition(tiles, &res675, 108u, 3u, "tp4_cap675_M4096_slot108");
    verify_hot_first(tiles, &res675, 108u, 3u, "tp4_cap675_M4096_slot108");

    // 4. 100% resident -> 0-cold fast path!
    MockResidency res_all{};
    for (uint32_t e = 0u; e < KIMI_EXPERTS; ++e) res_all.hot[e] = true;
    verify_partition(tiles, &res_all, 64u, 1u, "all_hot_single_sb");
    verify_hot_first(tiles, &res_all, 64u, 0u, "all_hot_0cold_fastpath");

    // 5. 0% resident (896 cold experts) -> exactly 14 cold superbatches of 64 experts each, 0 straddles!
    MockResidency res_none{};
    verify_partition(tiles, &res_none, 64u, 14u, "all_cold_14_sb");
    verify_hot_first(tiles, &res_none, 64u, 14u, "all_cold_14_sb");

    // 6. Fallback (is_resident_cb == nullptr) -> 14 cold superbatches on expert boundaries, 0 straddles!
    verify_partition(tiles, nullptr, 64u, 14u, "null_cb_fallback");
    verify_hot_first(tiles, nullptr, 64u, 14u, "null_cb_fallback");

    // 7. Heavy overflow expert (10 tiles = 640 tokens) straddling boundary -> kept atomic in one superbatch
    std::vector<MoePrefillTile> heavy;
    uint32_t hoff = 0u;
    for (uint32_t e = 0u; e < 90u; ++e) {
        const uint32_t nt = (e == 63u || e == 64u) ? 10u : 2u;
        for (uint32_t k = 0u; k < nt; ++k) {
            heavy.push_back(MoePrefillTile{e, hoff, 64u});
            hoff += 64u;
        }
    }
    MockResidency res_heavy{};
    for (uint32_t e = 0u; e < 90u; ++e) res_heavy.hot[e] = (e % 4u == 0u);  // 23 hot, 67 cold -> 2 cold SBs
    verify_partition(heavy, &res_none, 64u, 2u, "heavy_overflow_atomic");
    verify_hot_first(heavy, &res_heavy, 64u, 2u, "heavy_overflow_atomic");

    std::printf("ALL MOE_PREFILL_SUPERBATCH & HOT_FIRST HOST TESTS PASSED!\n");
    return 0;
}
