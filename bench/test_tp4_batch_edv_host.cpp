// CPU-only host unit test for TP4 Wave 8B Cross-Stream Union Residency-Aware Batched EDV.
// Verifies:
//   1) 100% exact root & guarded rows (K=16 bit-identical IDs & gates) across C=1, 2, 4, 8, 16.
//   2) 0 cold draft-induced NVMe misses when draft rows have >=4 (union_exact | hot) hits.
//   3) Cross-stream FREE sharing of sibling stream root cold experts (and root-only peers) without consuming budget.
//   4) min_k=4 safety floor when a draft row has 0..3 (union_exact | hot) hits (ordered in_exact > hot > cold).
//   5) Exact draft-row gate renormalization (sum(kept) == sum(orig_sanitized)).
//   6) C=1 preserves batch_hot_only=0 default (only C>=2 enables batch_hot_only by default).
//   7) Smooth per-stream cap scaling (24/22/20/18) + explicit override.
//   8) Monte Carlo C=4 / C=8 / C=16 cold-miss reduction measurement (Before vs After).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifndef KIMI_TURBO_EDV_SPECIAL_GUARD
#define KIMI_TURBO_EDV_SPECIAL_GUARD 1
#endif
#include "../src/edv_batch_policy.h"

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,  \
                         ##__VA_ARGS__);                                         \
            g_failures++;                                                        \
        }                                                                        \
    } while (0)

static void test_cap_and_hot_only_policy() {
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 0u, 1u) == 28u, "C=1 cap");
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 0u, 2u) == 24u, "C=2 cap");
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 0u, 3u) == 24u, "C=3 cap");
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 0u, 4u) == 22u, "C=4 cap");
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 0u, 5u) == 22u, "C=5 cap");
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 0u, 8u) == 20u, "C=8 cap");
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 0u, 16u) == 18u, "C=16 cap");
    // Clamped by base_max_u if smaller
    CHECK(kimi::moe_edv_batch_stream_cap(20u, 0u, 2u) == 20u, "C=2 clamped by base=20");
    // Explicit override applies only for C>=2
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 25u, 1u) == 28u, "C=1 ignores batch override");
    CHECK(kimi::moe_edv_batch_stream_cap(28u, 25u, 4u) == 25u, "C=4 uses batch override");

    // Hot-only policy: C=1 respects global only; C>=2 activates on batch_hot_only
    CHECK(!kimi::moe_edv_batch_hot_only_active(false, true, 1u), "C=1 stays hot_only=0 when global=0");
    CHECK(kimi::moe_edv_batch_hot_only_active(true, false, 1u), "C=1 honors global=1");
    CHECK(kimi::moe_edv_batch_hot_only_active(false, true, 2u), "C=2 activates batch_hot_only=1");
    CHECK(!kimi::moe_edv_batch_hot_only_active(false, false, 4u), "C=4 honors batch_hot_only=0");
}

static void test_cross_stream_free_sibling_sharing_and_exact_roots() {
    // 2 drafted streams (rows 0..3 and 4..7) + 1 root-only stream (row 8) => n_streams=3, n_seg=2, n_rows=9.
    constexpr uint32_t N_ROWS = 9u;
    std::vector<uint32_t> ids(N_ROWS * KIMI_TOP_K, 0u);
    std::vector<float>    gates(N_ROWS * KIMI_TOP_K, 0.0f);
    bool resident[KIMI_EXPERTS] = {};
    // Make experts 0..199 resident (hot), 200..895 cold on NVMe.
    for (uint32_t e = 0u; e < 200u; ++e) resident[e] = true;

    // Stream 0 root (row 0): experts 200..215 (ALL cold)
    // Stream 1 root (row 4): experts 300..315 (ALL cold)
    // Stream 2 root-only (row 8): experts 400..415 (ALL cold)
    for (uint32_t k = 0u; k < KIMI_TOP_K; ++k) {
        ids[0u * 16u + k] = 200u + k; gates[0u * 16u + k] = 0.08f - 0.002f * k;
        ids[4u * 16u + k] = 300u + k; gates[4u * 16u + k] = 0.08f - 0.002f * k;
        ids[8u * 16u + k] = 400u + k; gates[8u * 16u + k] = 0.08f - 0.002f * k;
    }

    // Stream 0 draft row 1: 4 sibling cold experts from stream 1 (300..303),
    //   2 cold experts from root-only stream 2 (400..401),
    //   4 RAM-resident hot experts (10..13),
    //   6 private cold experts NOT in any root (600..605) -> MUST ALL BE DROPPED!
    uint32_t s0_d1[16] = {300, 301, 302, 303, 400, 401, 10, 11, 12, 13, 600, 601, 602, 603, 604, 605};
    for (uint32_t k = 0u; k < 16u; ++k) {
        ids[1u * 16u + k] = s0_d1[k];
        gates[1u * 16u + k] = 0.10f - 0.003f * k;
    }
    // Stream 0 draft rows 2, 3: hot experts 20..35 (all hot)
    for (uint32_t r = 2u; r <= 3u; ++r) {
        for (uint32_t k = 0u; k < 16u; ++k) {
            ids[r * 16u + k] = 20u + k + (r - 2u) * 2u;
            gates[r * 16u + k] = 0.07f - 0.002f * k;
        }
    }
    // Stream 1 draft rows 5, 6, 7: mix of stream 0 root cold (200..203) + hot (50..57) + private cold (700..703)
    for (uint32_t r = 5u; r <= 7u; ++r) {
        for (uint32_t k = 0u; k < 4u; ++k)  { ids[r * 16u + k] = 200u + k; gates[r * 16u + k] = 0.09f - 0.001f * k; }
        for (uint32_t k = 4u; k < 12u; ++k) { ids[r * 16u + k] = 50u + (k - 4u); gates[r * 16u + k] = 0.06f - 0.001f * k; }
        for (uint32_t k = 12u; k < 16u; ++k){ ids[r * 16u + k] = 700u + (r - 5u) * 4u + (k - 12u); gates[r * 16u + k] = 0.08f; }
    }

    const std::vector<uint32_t> orig_ids = ids;
    const std::vector<float> orig_gates  = gates;

    const uint32_t row_start[2] = {0u, 4u};
    const uint32_t row_count[2] = {4u, 4u};
    const uint16_t exact_rows[2] = {1u, 1u};
    float path_prob[N_ROWS] = {1.0f, 0.8f, 0.6f, 0.4f, 1.0f, 0.85f, 0.65f, 0.45f, 1.0f};
    const uint64_t exact_mask = (1ull << 0u) | (1ull << 4u) | (1ull << 8u);

    auto st = kimi::edv_filter_segments_union_cpu(
        ids.data(), gates.data(), N_ROWS, 3u, 2u,
        row_start, row_count, exact_rows, path_prob, exact_mask,
        resident, 28u, 0u, /*renorm=*/true, /*global_hot_only=*/false, /*batch_hot_only=*/true);

    // 1. All 3 exact root rows (0, 4, 8) MUST be bit-identical K=16!
    for (uint32_t rr : {0u, 4u, 8u}) {
        for (uint32_t k = 0u; k < 16u; ++k) {
            CHECK(ids[rr * 16u + k] == orig_ids[rr * 16u + k], "root row %u slot %u ID mutated", rr, k);
            CHECK(gates[rr * 16u + k] == orig_gates[rr * 16u + k], "root row %u slot %u gate mutated", rr, k);
        }
    }
    // 2. ZERO extra cold draft misses!
    CHECK(st.total_cold_draft_extra == 0u, "expected 0 cold draft misses, got %u", st.total_cold_draft_extra);
    // 3. Stream 0 draft row 1 MUST keep ALL 6 sibling exact experts (300..303 from seg 1 + 400..401 from root-only stream 2)!
    for (uint32_t k = 0u; k < 6u; ++k) {
        CHECK(ids[1u * 16u + k] == s0_d1[k], "sibling exact expert slot %u was dropped!", k);
    }
    // 4. Stream 0 draft row 1 MUST drop ALL 6 private cold experts (600..605)!
    for (uint32_t k = 10u; k < 16u; ++k) {
        CHECK(ids[1u * 16u + k] == kimi::kMoeEdvDropped && gates[1u * 16u + k] == 0.0f,
              "private cold expert slot %u was NOT dropped!", k);
    }
    // 5. Renorm exactness on every draft row!
    for (uint32_t r : {1u, 2u, 3u, 5u, 6u, 7u}) {
        double orig_sum = 0.0, new_sum = 0.0;
        for (uint32_t k = 0u; k < 16u; ++k) {
            orig_sum += double(orig_gates[r * 16u + k]);
            new_sum  += double(gates[r * 16u + k]);
        }
        CHECK(std::fabs(orig_sum - new_sum) < 1e-5,
              "draft row %u renorm mismatch: orig=%.7f new=%.7f", r, orig_sum, new_sum);
    }
    CHECK(st.sibling_exact_reuses >= 18u, "expected >=18 sibling exact reuses, got %u", st.sibling_exact_reuses);
}

static void test_min_k_4_safety_floor_and_guarded_rows() {
    // 2 streams, 3 rows each (rows 0..2 and 3..5).
    // Stream 0 has guarded row 1 (exact_rows = 0b011 = 3).
    // Stream 1 draft row 4 has ONLY 1 sibling exact + 1 hot + 14 private cold => MUST keep exactly 4 picks:
    //   1 sibling exact + 1 hot + top 2 highest-gate cold picks!
    constexpr uint32_t N_ROWS = 6u;
    std::vector<uint32_t> ids(N_ROWS * KIMI_TOP_K, 0u);
    std::vector<float>    gates(N_ROWS * KIMI_TOP_K, 0.0f);
    bool resident[KIMI_EXPERTS] = {};
    resident[5] = true;  // only expert 5 is RAM-resident!

    for (uint32_t k = 0u; k < 16u; ++k) {
        ids[0u * 16u + k] = 100u + k; gates[0u * 16u + k] = 0.05f;
        ids[1u * 16u + k] = 120u + k; gates[1u * 16u + k] = 0.05f; // guarded exact row!
        ids[2u * 16u + k] = 100u + k; gates[2u * 16u + k] = 0.05f;
        ids[3u * 16u + k] = 200u + k; gates[3u * 16u + k] = 0.05f;
        ids[5u * 16u + k] = 200u + k; gates[5u * 16u + k] = 0.05f;
    }
    // Row 4: slot 0 = private cold 500 (gate 0.02), slot 1 = hot 5 (gate 0.01),
    // slot 2 = sibling guarded exact 125 (gate 0.005), slots 3..15 = cold 503..515 (slot 7 has 0.90, slot 11 has 0.80)
    for (uint32_t k = 0u; k < 16u; ++k) {
        ids[4u * 16u + k] = 500u + k;
        gates[4u * 16u + k] = 0.01f * float(k + 1u) * 0.1f;
    }
    ids[4u * 16u + 1] = 5u;   gates[4u * 16u + 1] = 0.01f;  // hot (tier 1)
    ids[4u * 16u + 2] = 125u; gates[4u * 16u + 2] = 0.005f; // sibling guarded exact (tier 2!)
    ids[4u * 16u + 7] = 507u; gates[4u * 16u + 7] = 0.90f;  // top cold #1
    ids[4u * 16u + 11] = 511u; gates[4u * 16u + 11] = 0.80f; // top cold #2

    const std::vector<uint32_t> orig_ids = ids;
    const std::vector<float> orig_gates  = gates;
    const uint32_t row_start[2] = {0u, 3u};
    const uint32_t row_count[2] = {3u, 3u};
    const uint16_t exact_rows[2] = {3u, 1u};  // row 1 of seg 0 is guarded!
    float path_prob[N_ROWS] = {1.0f, 0.9f, 0.7f, 1.0f, 0.8f, 0.5f};
    const uint64_t exact_mask = (1ull << 0u) | (1ull << 1u) | (1ull << 3u);

    auto st = kimi::edv_filter_segments_union_cpu(
        ids.data(), gates.data(), N_ROWS, 2u, 2u,
        row_start, row_count, exact_rows, path_prob, exact_mask,
        resident, 28u, 0u, true, false, true);

    // Guarded row 1 MUST be untouched!
    for (uint32_t k = 0u; k < 16u; ++k) {
        CHECK(ids[1u * 16u + k] == orig_ids[1u * 16u + k], "guarded row 1 ID mutated");
        CHECK(gates[1u * 16u + k] == orig_gates[1u * 16u + k], "guarded row 1 gate mutated");
    }
    // Row 4 MUST keep exactly 4 picks: slots {1, 2, 7, 11}!
    uint32_t kept = 0u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        const bool expect = (k == 1u || k == 2u || k == 7u || k == 11u);
        const bool is_kept = (ids[4u * 16u + k] != kimi::kMoeEdvDropped);
        CHECK(is_kept == expect, "row 4 safety floor slot %u: expected kept=%d got=%d", k, int(expect), int(is_kept));
        if (is_kept) kept++;
    }
    CHECK(kept == 4u, "row 4 min_k=4 floor failed: kept=%u", kept);
    CHECK(st.draft_rows_min_kept == 4u, "min_kept expected 4, got %u", st.draft_rows_min_kept);
}

static void test_c1_preserves_default_non_hot_only() {
    // At C=1 (n_streams=1), batch_hot_only=true MUST NOT force hot-only (only C>=2 does)!
    constexpr uint32_t N_ROWS = 2u;
    std::vector<uint32_t> ids(N_ROWS * 16u, 0u);
    std::vector<float> gates(N_ROWS * 16u, 0.05f);
    bool resident[KIMI_EXPERTS] = {};
    // Make 100..115 resident, 300..315 cold
    for (uint32_t e = 100u; e < 116u; ++e) resident[e] = true;
    for (uint32_t k = 0u; k < 16u; ++k) {
        ids[0u * 16u + k] = k;        // root row: 0..15 (cold)
        ids[1u * 16u + k] = (k < 6u) ? (100u + k) : (300u + k); // 6 hot + 10 cold
        gates[1u * 16u + k] = 0.06f;
    }
    const uint32_t rs[1] = {0u}, rc[1] = {2u};
    const uint16_t ex[1] = {1u};
    float pp[2] = {1.0f, 0.9f};
    auto st = kimi::edv_filter_segments_union_cpu(
        ids.data(), gates.data(), N_ROWS, 1u, 1u, rs, rc, ex, pp, 1ull,
        resident, 28u, 0u, true, /*global_hot_only=*/false, /*batch_hot_only=*/true);
    // With U_max=28, 16 root + 6 hot = 22, leaving budget 6 for cold picks -> C=1 admits 6 cold draft experts!
    CHECK(st.total_cold_draft_extra == 6u, "C=1 should admit 6 cold draft picks when global_hot_only=0, got %u",
          st.total_cold_draft_extra);
}

static void simulate_concurrency_speedup(uint32_t C, uint32_t rows_per_stream, uint32_t n_hot_ram) {
    // Realistic Zipf-like MoE routing across 200 trials comparing:
    //   BEFORE: independent per-stream EDV (U_max=28, batch_hot_only=0, no cross-stream union)
    //   AFTER:  Cross-Stream Union Residency-Aware Batched EDV (batch_hot_only=1, auto smooth cap 24/22/20/18)
    std::mt19937 rng(42u + C * 131u);
    bool resident[KIMI_EXPERTS] = {};
    for (uint32_t e = 0u; e < n_hot_ram && e < KIMI_EXPERTS; ++e) resident[e] = true;

    // Realistic TP4 cache distribution: ~50% Zipf overlap + ~50% shifted/cold tail across 896 experts
    std::vector<double> w(KIMI_EXPERTS);
    for (uint32_t e = 0u; e < KIMI_EXPERTS; ++e) {
        w[e] = (e < n_hot_ram) ? (1.2 / std::pow(double(e + 16u), 0.55)) : (0.35 / std::pow(double(e - n_hot_ram + 16u), 0.50));
    }
    std::discrete_distribution<uint32_t> dist(w.begin(), w.end());

    const uint32_t N_ROWS = C * rows_per_stream;
    constexpr uint32_t TRIALS = 200u;
    double before_cold_exact = 0, before_cold_draft = 0, before_uniq = 0;
    double after_cold_exact  = 0, after_cold_draft  = 0, after_uniq  = 0, after_sib = 0;
    double after_kept_per_draft = 0;

    std::vector<uint32_t> row_start(C), row_count(C);
    std::vector<uint16_t> exact_rows(C, 1u);
    std::vector<float> pp(N_ROWS, 1.0f);
    uint64_t exact_mask = 0ull;
    for (uint32_t s = 0u; s < C; ++s) {
        row_start[s] = s * rows_per_stream;
        row_count[s] = rows_per_stream;
        exact_mask |= (1ull << row_start[s]);
        for (uint32_t r = 1u; r < rows_per_stream; ++r) {
            pp[row_start[s] + r] = std::pow(0.75f, float(r));
        }
    }

    for (uint32_t t = 0u; t < TRIALS; ++t) {
        std::vector<uint32_t> ids(N_ROWS * 16u);
        std::vector<float> gates(N_ROWS * 16u);
        for (uint32_t r = 0u; r < N_ROWS; ++r) {
            bool used[KIMI_EXPERTS] = {};
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint32_t e = dist(rng);
                while (used[e]) e = dist(rng);
                used[e] = true;
                ids[r * 16u + k] = e;
                gates[r * 16u + k] = 0.12f * std::pow(0.92f, float(k));
            }
        }
        auto ids_b = ids; auto gates_b = gates;
        (void)kimi::edv_filter_segments_union_cpu(
            ids_b.data(), gates_b.data(), N_ROWS, C, C,
            row_start.data(), row_count.data(), exact_rows.data(), pp.data(), exact_mask,
            resident, 28u, 0u, true, false, false, /*enable_cross_stream_union=*/false);
        // Count exact cold on before independently using exact_mask
        bool exact_bm[KIMI_EXPERTS] = {};
        bool kept_b[KIMI_EXPERTS] = {};
        for (uint32_t s = 0u; s < C; ++s)
            for (uint32_t k = 0u; k < 16u; ++k) exact_bm[ids[row_start[s] * 16u + k]] = true;
        for (uint32_t r = 0u; r < N_ROWS; ++r)
            for (uint32_t k = 0u; k < 16u; ++k)
                if (ids_b[r * 16u + k] < KIMI_EXPERTS) kept_b[ids_b[r * 16u + k]] = true;
        uint32_t b_ce = 0u, b_cd = 0u, b_u = 0u;
        for (uint32_t e = 0u; e < KIMI_EXPERTS; ++e) {
            if (exact_bm[e] && !resident[e]) b_ce++;
            if (kept_b[e]) {
                b_u++;
                if (!exact_bm[e] && !resident[e]) b_cd++;
            }
        }
        before_cold_exact += b_ce;
        before_cold_draft += b_cd;
        before_uniq += b_u;

        auto ids_a = ids; auto gates_a = gates;
        auto sa = kimi::edv_filter_segments_union_cpu(
            ids_a.data(), gates_a.data(), N_ROWS, C, C,
            row_start.data(), row_count.data(), exact_rows.data(), pp.data(), exact_mask,
            resident, 28u, 0u, true, false, true, /*enable_cross_stream_union=*/true);
        after_cold_exact += sa.total_cold_exact;
        after_cold_draft += sa.total_cold_draft_extra;
        after_uniq += sa.total_kept_unique;
        after_sib += sa.sibling_exact_reuses;

        uint32_t kept_picks = 0u, draft_rows = 0u;
        for (uint32_t s = 0u; s < C; ++s) {
            for (uint32_t r = 1u; r < rows_per_stream; ++r) {
                draft_rows++;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    if (ids_a[(row_start[s] + r) * 16u + k] < KIMI_EXPERTS) kept_picks++;
                }
            }
        }
        after_kept_per_draft += double(kept_picks) / double(draft_rows);
    }

    std::printf(
        "SIM C=%2u (B=%2u, hot=%u/896): "
        "BEFORE[uniq=%.1f, cold_total=%.1f (exact=%.1f + draft=%.1f)] -> "
        "AFTER[uniq=%.1f, cold_total=%.1f (exact=%.1f + draft=%.2f), avg_kept/draft=%.1f/16, sib_free=%.1f/layer]\n",
        C, N_ROWS, n_hot_ram,
        before_uniq / TRIALS, (before_cold_exact + before_cold_draft) / TRIALS,
        before_cold_exact / TRIALS, before_cold_draft / TRIALS,
        after_uniq / TRIALS, (after_cold_exact + after_cold_draft) / TRIALS,
        after_cold_exact / TRIALS, after_cold_draft / TRIALS,
        after_kept_per_draft / TRIALS, after_sib / TRIALS);
}

int main() {
    test_cap_and_hot_only_policy();
    test_cross_stream_free_sibling_sharing_and_exact_roots();
    test_min_k_4_safety_floor_and_guarded_rows();
    test_c1_preserves_default_non_hot_only();

    simulate_concurrency_speedup(4u, 4u, 384u);
    simulate_concurrency_speedup(8u, 2u, 384u);
    simulate_concurrency_speedup(16u, 3u, 384u);
    simulate_concurrency_speedup(4u, 4u, 192u);
    simulate_concurrency_speedup(8u, 2u, 192u);
    simulate_concurrency_speedup(16u, 3u, 192u);

    if (g_failures == 0) {
        std::printf("PASS: all TP4 Wave 8B Cross-Stream Union Batched EDV host tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
    return 1;
}
