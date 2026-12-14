// bench/test_prefill_comm_opt_host.cpp — Host unit test for KIMI_PREFILL_COMM_OPT (no GPU).
#include "../comm_v5/prefill_comm_opt.h"
#include "../prefill_v7/dsa_threshold.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                           \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#if KIMI_DSA_GLOBAL_THRESHOLD
uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}
#endif

void test_prefix_page_map_reservation() {
    kimi_comm_v5::PrefillPrefixPageMaps maps;
    maps.reserve();
    constexpr size_t page_limit = 4096u;
    const size_t reserved = (maps.sharded.capacity() + maps.replicated.capacity()) * sizeof(uint32_t);
    // Cover a maximally skewed six-rank table and an all-replicated prefix on separate chunks.
    CHECK(maps.sharded.capacity() == 6u * page_limit && maps.replicated.capacity() == page_limit &&
              reserved == maps.bytes && reserved == 112u * 1024u, "prefix page maps reserve %zu bytes", reserved);
}

void test_slot_aligned_pp_m0() {
    constexpr uint32_t peer_4m = 4u << 20u;
    // M = 3820 and M = 4096 at 4 MiB / 6 ranks: rs_cap = 292 -> pp_M0 = 1728 (288 <= 292 -> 1 wave!)
    const uint32_t m0_3820 = kimi_comm_v5::slot_aligned_pp_m0(3820u, 6u, peer_4m);
    const uint32_t m0_4096 = kimi_comm_v5::slot_aligned_pp_m0(4096u, 6u, peer_4m);
    CHECK(m0_3820 == 1728u && (m0_3820 % 64u) == 0u, "M=3820 pp_M0=%u want 1728", m0_3820);
    CHECK(m0_4096 == 1728u && (m0_4096 % 64u) == 0u, "M=4096 pp_M0=%u want 1728", m0_4096);
    CHECK(kimi_comm_v5_owner_row_count(0u, m0_3820, 6u) == 288u, "288 owner rows fits 292 slot cap");
    // Smaller M (e.g. 2048): baseline pp_M0=1024 already fits 1 wave (171 <= 292), unchanged
    CHECK(kimi_comm_v5::slot_aligned_pp_m0(2048u, 6u, peer_4m) == 1024u, "M=2048 unchanged");
    // 8 MiB peer slice: rs_cap = 585 -> M=4096 pp_M0=2048 already fits 1 wave (342 <= 585), unchanged
    CHECK(kimi_comm_v5::slot_aligned_pp_m0(4096u, 6u, 8u << 20u) == 2048u, "8 MiB M=4096 unchanged");
}

void test_split_owner_rows() {
    for (uint32_t M : {512u, 1023u, 3820u, 4096u}) {
        const uint32_t split = kimi_comm_v5::slot_aligned_pp_m0(M, 6u, 4u << 20u);
        uint32_t sum = 0u;
        uint32_t max_o = 0u;
        for (uint32_t r = 0u; r < 6u; r++) {
            const uint32_t cnt = kimi_comm_v5::split_owner_rows(r, M, split, 6u);
            sum += cnt;
            if (cnt > max_o) max_o = cnt;
        }
        CHECK(sum == M, "split_owner_rows sum %u != M %u", sum, M);
        CHECK(max_o == kimi_comm_v5::max_split_owner_rows(M, split, 6u), "rank 0 holds max split owner rows");
    }
}

#if KIMI_DSA_GLOBAL_THRESHOLD
void test_dsa_wire16_certified_exact() {
    constexpr uint32_t R = kimi_v7::dsa_threshold_ranks;       // 6
    constexpr uint32_t K = 2048u;
    constexpr uint32_t S = kimi_v7::dsa_wire_sample_count;     // 16
    constexpr uint32_t G = kimi_v7::dsa_wire_group_size;       // 128
    uint32_t seed = 0xC0FFEE11u;

    uint64_t width_sum_8 = 0, width_sum_16 = 0;
    constexpr uint32_t kTrials = 400u;
    std::vector<float> scores(R * K);
    std::vector<float> samp8(R * kimi_v7::dsa_sample_count);
    std::vector<float> samp16(R * S);
    std::vector<float> pooled;
    pooled.reserve(R * K);

    for (uint32_t t = 0u; t < kTrials; t++) {
        pooled.clear();
        const uint32_t mode = t % 4u;  // 0: uniform, 1: heavy-skew rank 0, 2: ties, 3: short causal (<2048 total)
        for (uint32_t r = 0u; r < R; r++) {
            uint32_t valid = K;
            if (mode == 3u) valid = (lcg(seed) % 400u);
            for (uint32_t i = 0u; i < K; i++) {
                float v = -FLT_MAX;
                if (i < valid) {
                    uint32_t u = lcg(seed) >> 8u;
                    if (mode == 2u) v = float(int32_t(u % 17u) - 8);  // heavy ties
                    else if (mode == 1u && r == 0u) v = 2.0f + float(u) / float(1u << 24u);
                    else v = float(u) / float(1u << 24u);
                }
                scores[r * K + i] = v;
            }
            std::sort(scores.begin() + r * K, scores.begin() + (r + 1u) * K, std::greater<float>());
            for (uint32_t i = 0u; i < K; i++) pooled.push_back(scores[r * K + i]);
            for (uint32_t g = 0u; g < kimi_v7::dsa_sample_count; g++) {
                samp8[r * kimi_v7::dsa_sample_count + g] = scores[r * K + (g + 1u) * kimi_v7::dsa_group_size - 1u];
            }
            for (uint32_t g = 0u; g < S; g++) {
                samp16[r * S + g] = scores[r * K + (g + 1u) * G - 1u];
            }
        }
        std::nth_element(pooled.begin(), pooled.begin() + (K - 1u), pooled.end(), std::greater<float>());
        const float exact_kth = pooled[K - 1u];
        const float fl8  = kimi_v7::dsa_seed_floor(samp8.data(), kimi_v7::dsa_sample_count);
        const float fl16 = kimi_v7::dsa_wire_floor(samp16.data(), S);
        // Mathematical certification: certified floor MUST be <= exact global 2048th score!
        CHECK(fl16 <= exact_kth, "trial %u: fl16=%.6f > exact_kth=%.6f", t, fl16, exact_kth);
        CHECK(fl8  <= exact_kth, "trial %u: fl8=%.6f > exact_kth=%.6f", t, fl8, exact_kth);
        uint32_t max_w8 = 0u, max_w16 = 0u;
        for (uint32_t r = 0u; r < R; r++) {
            const uint32_t w8  = kimi_v7::dsa_prefix_width(&scores[r * K], fl8);
            const uint32_t w16 = kimi_v7::dsa_prefix_width(&scores[r * K], fl16);
            // Every score >= exact_kth (including all ties) must lie inside [0, w16)!
            for (uint32_t i = w16; i < K; i++) {
                CHECK(scores[r * K + i] < exact_kth, "missed global winner at r=%u i=%u", r, i);
            }
            if (w8 > max_w8) max_w8 = w8;
            if (w16 > max_w16) max_w16 = w16;
        }
        if (mode == 0u) {
            width_sum_8 += max_w8;
            width_sum_16 += max_w16;
        }
    }
    const double avg8  = double(width_sum_8) / double(kTrials / 4u);
    const double avg16 = double(width_sum_16) / double(kTrials / 4u);
    std::printf("[HOST] DSA wire width (uniform, K=2048): 8-group avg=%.1f, 16-group avg=%.1f (%.2fx cut vs 2048)\n",
                avg8, avg16, 2048.0 / avg16);
    CHECK(avg16 < avg8 && avg16 < 520.0, "16-group floor should trim width below 520 (got %.1f)", avg16);
}
#endif

void test_chunk_comm_accounting() {
    const auto base = kimi_comm_v5::model_prefill_chunk_comm(3820u, 32768u, 6u, 4u << 20u, false, 2048u, 2048u);
    const auto opt  = kimi_comm_v5::model_prefill_chunk_comm(3820u, 32768u, 6u, 4u << 20u, true,  512u,  2048u);
    const double saved_gb = double(base.total_bytes() - opt.total_bytes()) / 1e9;
    const double hid_dr_gb = double(base.exposed_dr_bytes - opt.exposed_dr_bytes) / 1e9;
    const double hid_rt_gb = double(base.exposed_routed_bytes - opt.exposed_routed_bytes) / 1e9;
    std::printf("[HOST] 3820-row @ 32K (6 ranks, 4 MiB peer):\n");
    std::printf("  total outbound bytes : %.3f GB -> %.3f GB (delta -%.3f GB)\n",
                double(base.total_bytes()) / 1e9, double(opt.total_bytes()) / 1e9, saved_gb);
    std::printf("  sp_rs_attn calls     : %u -> %u (-%u tail waves)\n",
                base.calls_sp_rs_attn, opt.calls_sp_rs_attn, base.calls_sp_rs_attn - opt.calls_sp_rs_attn);
    std::printf("  exposed DR hidden    : %.3f GB | exposed routed AG hidden: %.3f GB\n", hid_dr_gb, hid_rt_gb);
    CHECK(base.total_bytes() > opt.total_bytes() + 1000000000ull, "expected >1.0 GB wire byte cut");
    CHECK(base.calls_sp_rs_attn - opt.calls_sp_rs_attn == 93u, "expected exactly 93 fewer sp_rs_attn waves");
    CHECK(hid_dr_gb > 0.90 && hid_rt_gb > 0.55, "expected >0.9 GB DR + >0.55 GB routed hidden");
}

}  // namespace

int main() {
    test_prefix_page_map_reservation();
    test_slot_aligned_pp_m0();
    test_split_owner_rows();
#if KIMI_DSA_GLOBAL_THRESHOLD
    test_dsa_wire16_certified_exact();
#endif
    test_chunk_comm_accounting();
    std::printf("PASS: test_prefill_comm_opt_host\n");
    return 0;
}
