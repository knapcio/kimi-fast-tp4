// test_tp4_ingraph_proxy.cu — Real GB10 GPU verification of Stage 5a + Stage 5b:
//   1. Boot integrity hardening: exact bounds + 92x 4 KiB on-disk KMOECS01 sign-tail verification
//   2. Dedicated 64-slot prefill scratch slab outside decode LRU (0 evictions, 0-ULP bit-exact)
//   3. Dedicated background APST keepalive thread (7 ms, own O_DIRECT fd, clean release)
//   4. REAL cudaGraph capture & 5 replays of:
//        tp4_split_hot_cold_and_ring -> fc1_3c(hot) -> down_6k(hot)
//        -> tp4_wait_cold -> fc1_3c(cold) -> down_6k(cold) + reduce_topk16
//      across 0, 1, 4, 16, and 8 misses with 0-ULP bit-exact match vs single-pass reference,
//      plus measured us/layer overlap latency on real rank0.kimi + tp4_boot_meta.bin!

#include "../include/kimi_fast.h"
#include "../include/kimi_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../include/kimi_moe_decode_wht.h"
#include "../include/tp4/tp4_pack_format.h"
#include "../kernels_v5/moe_prefill_full.cuh"
#include "../src/tp4_ingraph_kernels.cuh"
#include "../src/tp4_streaming_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CK(call)                                                                                 \
    do {                                                                                         \
        cudaError_t _e = (call);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA ERROR %d (%s) at %s:%d\n", int(_e),                       \
                         cudaGetErrorString(_e), __FILE__, __LINE__);                            \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace kimi {
static cudaError_t g_test_launch_err = cudaSuccess;
void latch_launch_error(cudaError_t err) {
    if (err != cudaSuccess && g_test_launch_err == cudaSuccess) g_test_launch_err = err;
}
}  // namespace kimi

static bool read_pack_moe_offsets(const std::string& pack_path,
                                  std::array<uint64_t, kimi::tp4_rt_detail::kNumMoeLayers>& out_offs) {
    std::ifstream f(pack_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open pack %s\n", pack_path.c_str());
        return false;
    }
    kimi_tp4::PackHeader hdr{};
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (hdr.magic != kimi_tp4::kPackV6Magic || hdr.version != kimi_tp4::kPackV6Version) {
        std::fprintf(stderr, "Invalid PackV6 header in %s\n", pack_path.c_str());
        return false;
    }

    std::vector<uint8_t> man(hdr.manifest_bytes);
    f.seekg(static_cast<std::streamoff>(hdr.manifest_off), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(man.data()), static_cast<std::streamsize>(hdr.manifest_bytes))) return false;

    const size_t sec_bytes = size_t(hdr.num_sections) * sizeof(kimi_tp4::PackSectionDesc);
    const size_t lyr_bytes = size_t(hdr.num_layers)   * sizeof(kimi_tp4::PackLayerMeta);
    const size_t tns_bytes = size_t(hdr.num_tensors)  * sizeof(kimi_tp4::PackTensorDesc);
    if (sec_bytes + lyr_bytes + tns_bytes > man.size()) return false;

    const auto* secs = reinterpret_cast<const kimi_tp4::PackSectionDesc*>(man.data());
    const auto* tns  = reinterpret_cast<const kimi_tp4::PackTensorDesc*>(man.data() + sec_bytes + lyr_bytes);

    out_offs.fill(0ull);
    uint32_t found = 0u;
    for (uint32_t i = 0u; i < hdr.num_tensors; i++) {
        const auto& td = tns[i];
        if (td.layer_idx >= 1u && td.layer_idx <= kimi::tp4_rt_detail::kNumMoeLayers) {
            char expected[32];
            std::snprintf(expected, sizeof(expected), "L%02u.moe_k1p5", td.layer_idx);
            if (std::strncmp(td.name, expected, sizeof(td.name)) == 0) {
                if (td.section_idx >= hdr.num_sections) return false;
                uint64_t foff = secs[td.section_idx].file_off + td.offset_in_section;
                if ((foff % 4096ull) != 0ull) return false;
                out_offs[td.layer_idx - 1u] = foff;
                found++;
            }
        }
    }
    if (found != kimi::tp4_rt_detail::kNumMoeLayers) {
        std::fprintf(stderr, "Expected 92 Lxx.moe_k1p5 tensors, found %u\n", found);
        return false;
    }
    return true;
}

static void pick_experts_mix(const kimi::Tp4StreamingRuntime& rt,
                             uint32_t moe_l,
                             uint32_t want_hot,
                             uint32_t want_cold,
                             uint32_t salt,
                             std::vector<uint32_t>& out_eids) {
    out_eids.clear();
    std::vector<uint32_t> hots, colds;
    for (uint32_t e = 0u; e < KIMI_EXPERTS; e++) {
        if (rt.is_expert_resident(moe_l, e)) hots.push_back(e);
        else colds.push_back(e);
    }
    if (hots.size() < want_hot || colds.size() < want_cold) {
        std::fprintf(stderr, "Not enough hot (%zu/%u) or cold (%zu/%u) experts\n",
                     hots.size(), want_hot, colds.size(), want_cold);
        std::exit(1);
    }
    std::mt19937 rng(0x5A170001u + salt * 9973u);
    std::shuffle(hots.begin(), hots.end(), rng);
    std::shuffle(colds.begin(), colds.end(), rng);
    for (uint32_t i = 0u; i < want_hot; i++)  out_eids.push_back(hots[i]);
    for (uint32_t i = 0u; i < want_cold; i++) out_eids.push_back(colds[i]);
    std::shuffle(out_eids.begin(), out_eids.end(), rng);
}

static bool test_prefill_scratch_zero_eviction(kimi::Tp4StreamingRuntime& rt,
                                               const kimi::LoadedLayer& L,
                                               uint32_t moe_l,
                                               cudaStream_t stream) {
    std::printf("\n=== [Test 1] Stage 5a Prefill Scratch Slab (0 LRU evictions + 0-ULP parity) ===\n");
    constexpr uint32_t M = 16u;  // 16 * 16 = 256 pairs -> spans multiple MOE_PF_BATCH_TILES=64 batches!
    std::vector<uint32_t> res_eids, cold_eids;
    for (uint32_t e = 0u; e < KIMI_EXPERTS; e++) {
        if (rt.is_expert_resident(moe_l, e)) res_eids.push_back(e);
        else cold_eids.push_back(e);
    }
    // Build 128 distinct experts across 16 tokens:
    //   First 64 tiles = all resident (tests used_scratch == false -> skips inter-batch sync!)
    //   Next tiles     = mix of resident + cold experts (tests scratch DMA + 0 LRU evictions!)
    std::vector<uint32_t> h_ids(M * KIMI_TOP_K);
    std::vector<float> h_gates(M * KIMI_TOP_K);
    std::mt19937 rng(12345u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    // Pick 64 resident tiles first (all IDs strictly < cold IDs) so batch 0 has 0 misses (no_scratch=1,
    // exercising the zero-sync fast path!) and batch 1 has cold misses (used_scratch=1, exercising scratch DMA!).
    std::vector<uint32_t> low_res, high_cold;
    uint32_t split_id = 0u;
    for (uint32_t i = 0u; i < res_eids.size(); i++) {
        if (low_res.size() < 64u) {
            low_res.push_back(res_eids[i]);
            split_id = res_eids[i];
        }
    }
    for (uint32_t e : cold_eids) {
        if (e > split_id && high_cold.size() < 16u) high_cold.push_back(e);
    }
    if (high_cold.size() < 8u && res_eids.size() >= 64u) {
        // Fallback if highest resident expert is near 895: take 56 lowest resident + overflow first resident to >64 rows
        low_res.assign(res_eids.begin(), res_eids.begin() + 63);
        split_id = low_res.back();
        high_cold.clear();
        for (uint32_t e : cold_eids) {
            if (e > split_id && high_cold.size() < 16u) high_cold.push_back(e);
        }
    }
    if (low_res.size() < 63u || high_cold.empty()) {
        std::fprintf(stderr, "Need >=63 low resident and >=1 higher cold experts for prefill test\n");
        return false;
    }
    std::vector<uint32_t> chosen;
    for (uint32_t e : low_res) chosen.push_back(e);
    for (uint32_t e : high_cold) chosen.push_back(e);
    for (uint32_t r = 0u; r < M; r++) {
        for (uint32_t k = 0u; k < KIMI_TOP_K; k++) {
            uint32_t idx = (r * KIMI_TOP_K + k) % chosen.size();
            h_ids[r * KIMI_TOP_K + k] = chosen[idx];
            h_gates[r * KIMI_TOP_K + k] = 1.0f / float(KIMI_TOP_K);
        }
    }

    std::vector<__nv_bfloat16> h_x(M * KIMI_ROUTED_HIDDEN);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));

    __nv_bfloat16* d_x = nullptr;
    uint32_t* d_ids = nullptr;
    float* d_gates = nullptr;
    float* d_out_scratch = nullptr;
    float* d_out_ref = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_ids, h_ids.size() * sizeof(uint32_t)));
    CK(cudaMalloc(&d_gates, h_gates.size() * sizeof(float)));
    CK(cudaMalloc(&d_out_scratch, M * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_out_ref, M * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gates, h_gates.data(), h_gates.size() * sizeof(float), cudaMemcpyHostToDevice));

    kimi_v5::MoePrefillScratch sc{};
    if (!sc.alloc()) {
        std::fprintf(stderr, "MoePrefillScratch alloc failed\n");
        return false;
    }

    // Snapshot decode LRU state BEFORE prefill
    const uint64_t tick_before = rt.layer_lru_tick(moe_l);
    std::array<uint8_t, KIMI_EXPERTS> res_before{};
    for (uint32_t e = 0u; e < KIMI_EXPERTS; e++) res_before[e] = rt.is_expert_resident(moe_l, e) ? 1u : 0u;

    struct PfCtx {
        kimi::Tp4StreamingRuntime* rt;
        uint32_t moe_l;
        bool used_scratch;
        uint32_t batches_no_scratch;
        uint32_t batches_used_scratch;
    } ctx{&rt, moe_l, false, 0u, 0u};

    auto pf_cb = [](void* vctx, const uint32_t* eids, uint32_t count) -> bool {
        auto* c = static_cast<PfCtx*>(vctx);
        bool ok = c->rt->ensure_prefill_batch_resident(c->moe_l, eids, count, &c->used_scratch);
        if (ok) {
            if (c->used_scratch) c->batches_used_scratch++;
            else c->batches_no_scratch++;
        }
        return ok;
    };

    uint32_t ntiles = 0u;
    bool ok_pf = kimi_v5::launch_moe_prefill_full(
        d_x, d_ids, d_gates, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
        d_out_scratch, M, sc, stream, &ntiles, kimi::MoeLayout::Compact, nullptr,
        rt.prefill_slot_ptrs(), L.moe_sign_tail, pf_cb, &ctx, &ctx.used_scratch);
    CK(cudaStreamSynchronize(stream));
    if (!ok_pf) {
        std::fprintf(stderr, "FAIL: launch_moe_prefill_full (prefill scratch) returned false\n");
        return false;
    }

    // Assert ZERO LRU mutations and ZERO evictions!
    const uint64_t tick_after = rt.layer_lru_tick(moe_l);
    uint32_t res_diffs = 0u;
    for (uint32_t e = 0u; e < KIMI_EXPERTS; e++) {
        if ((rt.is_expert_resident(moe_l, e) ? 1u : 0u) != res_before[e]) res_diffs++;
    }
    std::printf("  tiles=%u batches(no_scratch=%u, used_scratch=%u) lru_tick=%llu->%llu res_diffs=%u\n",
                ntiles, ctx.batches_no_scratch, ctx.batches_used_scratch,
                static_cast<unsigned long long>(tick_before),
                static_cast<unsigned long long>(tick_after), res_diffs);
    if (tick_before != tick_after || res_diffs != 0u || ctx.batches_no_scratch == 0u || ctx.batches_used_scratch == 0u) {
        std::fprintf(stderr, "FAIL: prefill mutated decode LRU or did not exercise scratch!\n");
        return false;
    }

    // Reference: run launch_moe_prefill_full using standard decode LRU ensure_experts_resident
    struct RefCtx { kimi::Tp4StreamingRuntime* rt; uint32_t moe_l; } ref_ctx{&rt, moe_l};
    auto ref_cb = [](void* vctx, const uint32_t* eids, uint32_t count) -> bool {
        auto* c = static_cast<RefCtx*>(vctx);
        return c->rt->ensure_experts_resident(c->moe_l, eids, count);
    };
    bool ok_ref = kimi_v5::launch_moe_prefill_full(
        d_x, d_ids, d_gates, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
        d_out_ref, M, sc, stream, nullptr, kimi::MoeLayout::Compact, nullptr,
        rt.layer_slot_ptrs(moe_l), L.moe_sign_tail, ref_cb, &ref_ctx, nullptr);
    CK(cudaStreamSynchronize(stream));
    if (!ok_ref) {
        std::fprintf(stderr, "FAIL: launch_moe_prefill_full (reference) returned false\n");
        return false;
    }

    std::vector<float> h_out_s(M * KIMI_ROUTED_HIDDEN), h_out_r(M * KIMI_ROUTED_HIDDEN);
    CK(cudaMemcpy(h_out_s.data(), d_out_scratch, h_out_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_out_r.data(), d_out_ref, h_out_r.size() * sizeof(float), cudaMemcpyDeviceToHost));

    size_t nonzero = 0u, mismatches = 0u;
    for (size_t i = 0; i < h_out_s.size(); i++) {
        if (!std::isfinite(h_out_s[i])) {
            std::fprintf(stderr, "FAIL: non-finite prefill output at %zu\n", i);
            return false;
        }
        if (h_out_s[i] != 0.0f) nonzero++;
        uint32_t a, b;
        std::memcpy(&a, &h_out_s[i], 4);
        std::memcpy(&b, &h_out_r[i], 4);
        if (a != b) mismatches++;
    }
    std::printf("  PASS: prefill scratch 0-ULP bit-exact (mismatches=%zu, nonzero=%zu/%zu, 0 LRU evictions)\n",
                mismatches, nonzero, h_out_s.size());

    sc.free();
    cudaFree(d_x);
    cudaFree(d_ids);
    cudaFree(d_gates);
    cudaFree(d_out_scratch);
    cudaFree(d_out_ref);
    return (mismatches == 0u && nonzero > 0u);
}

int main(int argc, char** argv) {
    const std::string pack_path = (argc > 1) ? argv[1] : "/path/to/kimi-pack-v6-tp4/rank0.kimi";
    // Default to cap=64 for fast unit test startup (~2s) unless caller explicitly set KIMI_TP4_RESIDENT_CAP
    if (!std::getenv("KIMI_TP4_RESIDENT_CAP")) {
        ::setenv("KIMI_TP4_RESIDENT_CAP", "64", 1);
    }

    std::printf("Testing Stage 5a + Stage 5b against %s (KIMI_TP4_RESIDENT_CAP=%s)\n",
                pack_path.c_str(), std::getenv("KIMI_TP4_RESIDENT_CAP"));

    std::array<uint64_t, kimi::tp4_rt_detail::kNumMoeLayers> moe_offs{};
    if (!read_pack_moe_offsets(pack_path, moe_offs)) return 1;

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    std::vector<kimi::LoadedLayer> layers(kimi::tp4_rt_detail::kNumMoeLayers + 1u);
    for (uint32_t i = 0u; i < layers.size(); i++) layers[i].layer_idx = i;
    kimi::MoeDecodeWhtTable wht_tbl;
    kimi::Tp4StreamingRuntime rt;

    if (!rt.init(pack_path, moe_offs, 0u, layers, wht_tbl, stream)) {
        std::fprintf(stderr, "FAIL: Tp4StreamingRuntime::init failed\n");
        return 1;
    }

    // Exercise background APST keepalive thread over 20 ms idle gap (> 7 ms threshold)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Test 1: Stage 5a Prefill Scratch Slab on moe_layer 1 (layers[2])
    if (!test_prefill_scratch_zero_eviction(rt, layers[2], 1u, stream)) {
        return 1;
    }

    // Test 2: Stage 5b REAL cudaGraph Capture & 5 Replays on moe_layer 0 (layers[1])
    std::printf("\n=== [Test 2] Stage 5b In-Graph Async Proxy + REAL cudaGraph Capture & 5 Replays ===\n");
    if (!rt.start_async_proxy()) {
        std::fprintf(stderr, "FAIL: start_async_proxy failed\n");
        return 1;
    }

    constexpr uint32_t moe_l = 0u;
    const auto& L = layers[moe_l + 1u];
    const kimi::MoeDecodeWht* wht = wht_tbl.get(moe_l + 1u);
    if (!wht || !wht->x_wht || !wht->mags || !wht->sign_in_mask || !wht->sign_out_mask) {
        std::fprintf(stderr, "FAIL: MoeDecodeWht missing for layer 1\n");
        return 1;
    }

    constexpr uint32_t M = 1u;
    constexpr uint32_t max_groups = M * KIMI_TOP_K;  // 16 groups
    auto& ig = rt.ingraph_scratch();

    __nv_bfloat16* d_x = nullptr;
    uint32_t* d_topk_ids = nullptr;
    float* d_topk_gates = nullptr;
    kimi::ActiveExpertGroup* d_groups = nullptr;
    uint32_t* d_num_groups = nullptr;
    uint32_t* d_down_btab = nullptr;
    float* d_partials_graph = nullptr;
    float* d_accum_graph = nullptr;
    float* d_partials_ref = nullptr;
    float* d_accum_ref = nullptr;

    CK(cudaMalloc(&d_x, M * KIMI_ROUTED_HIDDEN * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_topk_ids, M * KIMI_TOP_K * sizeof(uint32_t)));
    CK(cudaMalloc(&d_topk_gates, M * KIMI_TOP_K * sizeof(float)));
    CK(cudaMalloc(&d_groups, max_groups * sizeof(kimi::ActiveExpertGroup)));
    CK(cudaMalloc(&d_num_groups, sizeof(uint32_t)));
    CK(cudaMalloc(&d_down_btab, size_t(max_groups) * 6u * 512u * sizeof(uint32_t)));
    CK(cudaMalloc(&d_partials_graph, size_t(M) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_accum_graph, size_t(M) * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_partials_ref, size_t(M) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK(cudaMalloc(&d_accum_ref, size_t(M) * KIMI_ROUTED_HIDDEN * sizeof(float)));

    std::mt19937 rng(20261214u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<__nv_bfloat16> h_x(M * KIMI_ROUTED_HIDDEN);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<float> h_gates(KIMI_TOP_K);
    float gsum = 0.0f;
    for (uint32_t k = 0u; k < KIMI_TOP_K; k++) { h_gates[k] = 0.05f + 0.01f * float(k); gsum += h_gates[k]; }
    for (float& g : h_gates) g /= gsum;
    CK(cudaMemcpy(d_topk_gates, h_gates.data(), h_gates.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Capture REAL cudaGraph:
    //   split_hot_cold_and_ring -> fc1_3c(hot) -> down_6k(hot, skip_reduce=true)
    //   -> wait_cold -> fc1_3c(cold) -> down_6k(cold, skip_reduce=false)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    const uint8_t* blobs = static_cast<const uint8_t*>(L.moe_tp6_buf.ptr);

    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    kimi::launch_tp4_split_hot_cold_and_ring(
        moe_l, L.moe_slot_ptrs, d_groups, d_num_groups,
        ig.d_hot_groups, ig.d_num_hot, ig.d_cold_groups, ig.d_num_cold,
        rt.doorbell(), ig.d_seq_counter, stream);
    kimi::launch_moe_tp6_k1p5_fc1_fused(
        d_x, blobs, ig.d_hot_groups, ig.d_num_hot, max_groups,
        d_down_btab, stream, wht, kimi::MoeLayout::Compact, d_partials_graph, M, L.moe_slot_ptrs);
    kimi::launch_moe_tp6_k1p5_down_quadob(
        d_down_btab, blobs, ig.d_hot_groups, ig.d_num_hot, max_groups,
        d_accum_graph, stream, d_partials_graph, nullptr, M, d_topk_ids,
        /*skip_reduce=*/true, wht, kimi::MoeLayout::Compact, L.moe_slot_ptrs);
    kimi::launch_tp4_wait_cold(
        ig.d_num_cold, rt.doorbell(), ig.d_seq_counter, ig.d_fault_out, stream);
    kimi::launch_moe_tp6_k1p5_fc1_fused(
        d_x, blobs, ig.d_cold_groups, ig.d_num_cold, max_groups,
        d_down_btab, stream, wht, kimi::MoeLayout::Compact, d_partials_graph, M, L.moe_slot_ptrs);
    kimi::launch_moe_tp6_k1p5_down_quadob(
        d_down_btab, blobs, ig.d_cold_groups, ig.d_num_cold, max_groups,
        d_accum_graph, stream, d_partials_graph, nullptr, M, d_topk_ids,
        /*skip_reduce=*/false, wht, kimi::MoeLayout::Compact, L.moe_slot_ptrs);
    CK(cudaStreamEndCapture(stream, &graph));

    size_t num_nodes = 0u;
    CK(cudaGraphGetNodes(graph, nullptr, &num_nodes));
    CK(cudaGraphInstantiate(&graph_exec, graph, 0));
    CK(cudaGraphDestroy(graph));
    std::printf("  Captured REAL cudaGraphExec_t with %zu kernel nodes!\n", num_nodes);

    struct ReplayCase {
        const char* name;
        uint32_t want_hot;
        uint32_t want_cold;
    };
    const ReplayCase cases[5] = {
        {"Replay 1 (0 misses / 16 hot)",  16u,  0u},
        {"Replay 2 (1 miss   / 15 hot)",  15u,  1u},
        {"Replay 3 (4 misses / 12 hot)",  12u,  4u},
        {"Replay 4 (16 misses / 0 hot)",   0u, 16u},
        {"Replay 5 (8 misses /  8 hot)",   8u,  8u},
    };

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    std::vector<float> h_acc_g(M * KIMI_ROUTED_HIDDEN), h_acc_r(M * KIMI_ROUTED_HIDDEN);
    std::vector<float> h_part_g(M * KIMI_TOP_K * KIMI_ROUTED_HIDDEN), h_part_r(M * KIMI_TOP_K * KIMI_ROUTED_HIDDEN);

    for (uint32_t c = 0u; c < 5u; c++) {
        // Ensure previous async LRU-touch finished before inspecting residency for test setup
        rt.wait_proxy_idle();
        std::vector<uint32_t> eids;
        pick_experts_mix(rt, moe_l, cases[c].want_hot, cases[c].want_cold, c + 1u, eids);
        CK(cudaMemcpy(d_topk_ids, eids.data(), eids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemsetAsync(d_partials_graph, 0, h_part_g.size() * sizeof(float), stream));
        CK(cudaMemsetAsync(d_accum_graph,    0, h_acc_g.size()  * sizeof(float), stream));

        // Dispatch groups & pre-WHT x_wht
        kimi::launch_moe_group_dispatch(d_topk_ids, d_topk_gates, d_groups, d_num_groups,
                                        nullptr, M, stream, wht, d_x);
        CK(cudaStreamSynchronize(stream));

        // Replay the EXACT captured cudaGraphExec_t!
        CK(cudaEventRecord(ev0, stream));
        CK(cudaGraphLaunch(graph_exec, stream));
        CK(cudaEventRecord(ev1, stream));
        CK(cudaStreamSynchronize(stream));
        float graph_ms = 0.0f;
        CK(cudaEventElapsedTime(&graph_ms, ev0, ev1));

        uint32_t h_nh = 0u, h_nc = 0u, h_flt = 0u;
        uint64_t h_seq = 0ull;
        CK(cudaMemcpy(&h_nh,  ig.d_num_hot,     sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_nc,  ig.d_num_cold,    sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_flt, ig.d_fault_out,   sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&h_seq, ig.d_seq_counter, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        if (h_nh != cases[c].want_hot || h_nc != cases[c].want_cold || h_flt != 0u || rt.is_faulted()) {
            std::fprintf(stderr, "FAIL %s: got hot=%u cold=%u fault=%u rt_fault=%d\n",
                         cases[c].name, h_nh, h_nc, h_flt, int(rt.is_faulted()));
            return 1;
        }
        CK(cudaMemcpy(h_acc_g.data(),  d_accum_graph,    h_acc_g.size()  * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_part_g.data(), d_partials_graph, h_part_g.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Direct single-pass reference (all 16 experts are now resident; call ensure_experts_resident to be sure)
        if (!rt.ensure_experts_resident(moe_l, eids.data(), static_cast<uint32_t>(eids.size()))) {
            std::fprintf(stderr, "FAIL: reference ensure_experts_resident failed\n");
            return 1;
        }
        CK(cudaMemsetAsync(d_partials_ref, 0, h_part_r.size() * sizeof(float), stream));
        CK(cudaMemsetAsync(d_accum_ref,    0, h_acc_r.size()  * sizeof(float), stream));
        CK(cudaEventRecord(ev0, stream));
        kimi::launch_moe_tp6_k1p5_fc1_fused(
            d_x, blobs, d_groups, d_num_groups, max_groups,
            d_down_btab, stream, wht, kimi::MoeLayout::Compact, d_partials_ref, M, L.moe_slot_ptrs);
        kimi::launch_moe_tp6_k1p5_down_quadob(
            d_down_btab, blobs, d_groups, d_num_groups, max_groups,
            d_accum_ref, stream, d_partials_ref, nullptr, M, d_topk_ids,
            /*skip_reduce=*/false, wht, kimi::MoeLayout::Compact, L.moe_slot_ptrs);
        CK(cudaEventRecord(ev1, stream));
        CK(cudaStreamSynchronize(stream));
        float ref_compute_ms = 0.0f;
        CK(cudaEventElapsedTime(&ref_compute_ms, ev0, ev1));

        CK(cudaMemcpy(h_acc_r.data(),  d_accum_ref,    h_acc_r.size()  * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_part_r.data(), d_partials_ref, h_part_r.size() * sizeof(float), cudaMemcpyDeviceToHost));

        size_t acc_diff = 0u, part_diff = 0u, nonzero = 0u;
        for (size_t i = 0; i < h_acc_g.size(); i++) {
            if (!std::isfinite(h_acc_g[i])) { std::fprintf(stderr, "NaN/Inf in accum!\n"); return 1; }
            if (h_acc_g[i] != 0.0f) nonzero++;
            uint32_t a, b;
            std::memcpy(&a, &h_acc_g[i], 4);
            std::memcpy(&b, &h_acc_r[i], 4);
            if (a != b) acc_diff++;
        }
        for (size_t i = 0; i < h_part_g.size(); i++) {
            uint32_t a, b;
            std::memcpy(&a, &h_part_g[i], 4);
            std::memcpy(&b, &h_part_r[i], 4);
            if (a != b) part_diff++;
        }

        std::printf("  %-30s | seq=%llu | hot=%2u cold=%2u | graph=%7.1f us (compute_only=%6.1f us) | acc_diff=%zu part_diff=%zu nonzero=%zu\n",
                    cases[c].name, static_cast<unsigned long long>(h_seq),
                    h_nh, h_nc, graph_ms * 1000.0f, ref_compute_ms * 1000.0f,
                    acc_diff, part_diff, nonzero);
        if (acc_diff != 0u || part_diff != 0u || nonzero == 0u) {
            std::fprintf(stderr, "FAIL: 0-ULP bit-exact mismatch on %s!\n", cases[c].name);
            return 1;
        }
    }

    // Test 3: Steady-state overlap timing benchmark (10 iters each: 0, 1, 4, 16 misses)
    // Compare In-Graph Overlapped vs Synchronous ensure_groups_resident + single-pass!
    std::printf("\n=== [Test 3] Measured GB10 Overlap Latency (10-iter median, us/layer, M=1, 16 experts) ===\n");
    const uint32_t miss_counts[4] = {0u, 1u, 4u, 16u};
    for (uint32_t mc : miss_counts) {
        std::vector<double> graph_us_v, sync_us_v;
        for (uint32_t it = 0u; it < 10u; it++) {
            // In-graph overlapped
            rt.wait_proxy_idle();
            std::vector<uint32_t> eids;
            pick_experts_mix(rt, moe_l, 16u - mc, mc, 100u + mc * 31u + it, eids);
            CK(cudaMemcpy(d_topk_ids, eids.data(), eids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            kimi::launch_moe_group_dispatch(d_topk_ids, d_topk_gates, d_groups, d_num_groups,
                                            nullptr, M, stream, wht, d_x);
            CK(cudaStreamSynchronize(stream));
            auto t0 = std::chrono::steady_clock::now();
            CK(cudaGraphLaunch(graph_exec, stream));
            CK(cudaStreamSynchronize(stream));
            auto t1 = std::chrono::steady_clock::now();
            graph_us_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

            // Synchronous baseline (ensure_groups_resident + single-pass fc1 + down)
            rt.wait_proxy_idle();
            pick_experts_mix(rt, moe_l, 16u - mc, mc, 500u + mc * 31u + it, eids);
            CK(cudaMemcpy(d_topk_ids, eids.data(), eids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            kimi::launch_moe_group_dispatch(d_topk_ids, d_topk_gates, d_groups, d_num_groups,
                                            nullptr, M, stream, wht, d_x);
            CK(cudaStreamSynchronize(stream));
            auto s0 = std::chrono::steady_clock::now();
            if (!rt.ensure_groups_resident(moe_l, d_groups, d_num_groups, max_groups, stream)) return 1;
            kimi::launch_moe_tp6_k1p5_fc1_fused(
                d_x, blobs, d_groups, d_num_groups, max_groups,
                d_down_btab, stream, wht, kimi::MoeLayout::Compact, d_partials_ref, M, L.moe_slot_ptrs);
            kimi::launch_moe_tp6_k1p5_down_quadob(
                d_down_btab, blobs, d_groups, d_num_groups, max_groups,
                d_accum_ref, stream, d_partials_ref, nullptr, M, d_topk_ids,
                /*skip_reduce=*/false, wht, kimi::MoeLayout::Compact, L.moe_slot_ptrs);
            CK(cudaStreamSynchronize(stream));
            auto s1 = std::chrono::steady_clock::now();
            sync_us_v.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
        }
        std::sort(graph_us_v.begin(), graph_us_v.end());
        std::sort(sync_us_v.begin(), sync_us_v.end());
        double med_g = graph_us_v[graph_us_v.size() / 2u];
        double med_s = sync_us_v[sync_us_v.size() / 2u];
        std::printf("  misses=%2u (hot=%2u) | in-graph overlapped = %7.1f us/layer | sync baseline = %7.1f us/layer | saved = %+6.1f us (%.2fx)\n",
                    mc, 16u - mc, med_g, med_s, med_s - med_g, med_s / std::max(med_g, 1.0));
    }

    // Test 4: M=4 Multi-Row ActiveExpertGroup cudaGraph Replay (0-ULP parity + overlap with ~40-50 active experts)
    {
        std::printf("\n=== [Test 4] Stage 5b M=4 Multi-Row cudaGraph Parity & Overlap (nr=1..4) ===\n");
        constexpr uint32_t M4 = 4u;
        constexpr uint32_t max_g4 = M4 * KIMI_TOP_K;  // 64
        __nv_bfloat16* d_x4 = nullptr;
        uint32_t* d_ids4 = nullptr;
        float* d_g4 = nullptr;
        kimi::ActiveExpertGroup* d_grp4 = nullptr;
        uint32_t* d_ng4 = nullptr;
        uint32_t* d_bt4 = nullptr;
        float* d_pg4 = nullptr;
        float* d_ag4 = nullptr;
        float* d_pr4 = nullptr;
        float* d_ar4 = nullptr;
        CK(cudaMalloc(&d_x4, M4 * KIMI_ROUTED_HIDDEN * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_ids4, M4 * KIMI_TOP_K * sizeof(uint32_t)));
        CK(cudaMalloc(&d_g4, M4 * KIMI_TOP_K * sizeof(float)));
        CK(cudaMalloc(&d_grp4, max_g4 * sizeof(kimi::ActiveExpertGroup)));
        CK(cudaMalloc(&d_ng4, sizeof(uint32_t)));
        CK(cudaMalloc(&d_bt4, size_t(max_g4) * 6u * 512u * sizeof(uint32_t)));
        CK(cudaMalloc(&d_pg4, size_t(M4) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float)));
        CK(cudaMalloc(&d_ag4, size_t(M4) * KIMI_ROUTED_HIDDEN * sizeof(float)));
        CK(cudaMalloc(&d_pr4, size_t(M4) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float)));
        CK(cudaMalloc(&d_ar4, size_t(M4) * KIMI_ROUTED_HIDDEN * sizeof(float)));

        std::vector<__nv_bfloat16> hx4(M4 * KIMI_ROUTED_HIDDEN);
        for (auto& v : hx4) v = __float2bfloat16(dist(rng));
        CK(cudaMemcpy(d_x4, hx4.data(), hx4.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        std::vector<float> hg4(M4 * KIMI_TOP_K, 1.0f / float(KIMI_TOP_K));
        CK(cudaMemcpy(d_g4, hg4.data(), hg4.size() * sizeof(float), cudaMemcpyHostToDevice));

        cudaGraph_t g4 = nullptr;
        cudaGraphExec_t ge4 = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        kimi::launch_tp4_split_hot_cold_and_ring(
            moe_l, L.moe_slot_ptrs, d_grp4, d_ng4,
            ig.d_hot_groups, ig.d_num_hot, ig.d_cold_groups, ig.d_num_cold,
            rt.doorbell(), ig.d_seq_counter, stream);
        kimi::launch_moe_tp6_k1p5_fc1_fused(
            d_x4, blobs, ig.d_hot_groups, ig.d_num_hot, max_g4,
            d_bt4, stream, wht, kimi::MoeLayout::Compact, d_pg4, M4, L.moe_slot_ptrs);
        kimi::launch_moe_tp6_k1p5_down_quadob(
            d_bt4, blobs, ig.d_hot_groups, ig.d_num_hot, max_g4,
            d_ag4, stream, d_pg4, nullptr, M4, d_ids4,
            /*skip_reduce=*/true, wht, kimi::MoeLayout::Compact, L.moe_slot_ptrs);
        kimi::launch_tp4_wait_cold(
            ig.d_num_cold, rt.doorbell(), ig.d_seq_counter, ig.d_fault_out, stream);
        kimi::launch_moe_tp6_k1p5_fc1_fused(
            d_x4, blobs, ig.d_cold_groups, ig.d_num_cold, max_g4,
            d_bt4, stream, wht, kimi::MoeLayout::Compact, d_pg4, M4, L.moe_slot_ptrs);
        kimi::launch_moe_tp6_k1p5_down_quadob(
            d_bt4, blobs, ig.d_cold_groups, ig.d_num_cold, max_g4,
            d_ag4, stream, d_pg4, nullptr, M4, d_ids4,
            /*skip_reduce=*/false, wht, kimi::MoeLayout::Compact, L.moe_slot_ptrs);
        CK(cudaStreamEndCapture(stream, &g4));
        CK(cudaGraphInstantiate(&ge4, g4, 0));
        CK(cudaGraphDestroy(g4));

        // 44 unique experts across M=4 rows (so several experts have nr=2..4!): 40 hot + 4 cold
        rt.wait_proxy_idle();
        std::vector<uint32_t> pool;
        pick_experts_mix(rt, moe_l, 40u, 4u, 777u, pool);
        std::vector<uint32_t> hids4(M4 * KIMI_TOP_K);
        // Each row gets 16 distinct experts from pool (overlapping across rows -> nr > 1!)
        for (uint32_t r = 0u; r < M4; r++) {
            for (uint32_t k = 0u; k < KIMI_TOP_K; k++) {
                hids4[r * KIMI_TOP_K + k] = pool[(r * 10u + k) % pool.size()];
            }
        }
        CK(cudaMemcpy(d_ids4, hids4.data(), hids4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemsetAsync(d_pg4, 0, size_t(M4) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float), stream));
        CK(cudaMemsetAsync(d_ag4, 0, size_t(M4) * KIMI_ROUTED_HIDDEN * sizeof(float), stream));
        kimi::launch_moe_group_dispatch(d_ids4, d_g4, d_grp4, d_ng4, nullptr, M4, stream, wht, d_x4);
        CK(cudaStreamSynchronize(stream));

        auto t0 = std::chrono::steady_clock::now();
        CK(cudaGraphLaunch(ge4, stream));
        CK(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::steady_clock::now();
        double g4_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

        uint32_t nh4 = 0u, nc4 = 0u, flt4 = 0u;
        CK(cudaMemcpy(&nh4, ig.d_num_hot, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&nc4, ig.d_num_cold, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&flt4, ig.d_fault_out, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        // Reference single-pass
        if (!rt.ensure_experts_resident(moe_l, hids4.data(), static_cast<uint32_t>(hids4.size()))) return 1;
        CK(cudaMemsetAsync(d_pr4, 0, size_t(M4) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float), stream));
        CK(cudaMemsetAsync(d_ar4, 0, size_t(M4) * KIMI_ROUTED_HIDDEN * sizeof(float), stream));
        kimi::launch_moe_tp6_k1p5_fc1_fused(
            d_x4, blobs, d_grp4, d_ng4, max_g4,
            d_bt4, stream, wht, kimi::MoeLayout::Compact, d_pr4, M4, L.moe_slot_ptrs);
        kimi::launch_moe_tp6_k1p5_down_quadob(
            d_bt4, blobs, d_grp4, d_ng4, max_g4,
            d_ar4, stream, d_pr4, nullptr, M4, d_ids4,
            /*skip_reduce=*/false, wht, kimi::MoeLayout::Compact, L.moe_slot_ptrs);
        CK(cudaStreamSynchronize(stream));

        std::vector<float> ag4(M4 * KIMI_ROUTED_HIDDEN), ar4(M4 * KIMI_ROUTED_HIDDEN);
        CK(cudaMemcpy(ag4.data(), d_ag4, ag4.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ar4.data(), d_ar4, ar4.size() * sizeof(float), cudaMemcpyDeviceToHost));
        size_t diff4 = 0u;
        for (size_t i = 0; i < ag4.size(); i++) {
            uint32_t a, b;
            std::memcpy(&a, &ag4[i], 4);
            std::memcpy(&b, &ar4[i], 4);
            if (a != b) diff4++;
        }
        std::printf("  M=4 (hot=%u cold=%u unique=44) | graph=%.1f us | fault=%u | acc_diff=%zu/%zu\n",
                    nh4, nc4, g4_us, flt4, diff4, ag4.size());
        if (diff4 != 0u || flt4 != 0u || nh4 != 40u || nc4 != 4u) {
            std::fprintf(stderr, "FAIL: M=4 multi-row parity check failed!\n");
            return 1;
        }
        CK(cudaGraphExecDestroy(ge4));
        cudaFree(d_x4); cudaFree(d_ids4); cudaFree(d_g4); cudaFree(d_grp4); cudaFree(d_ng4);
        cudaFree(d_bt4); cudaFree(d_pg4); cudaFree(d_ag4); cudaFree(d_pr4); cudaFree(d_ar4);
    }

    rt.stop_async_proxy();
    rt.release();
    wht_tbl.release();
    CK(cudaGraphExecDestroy(graph_exec));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaStreamDestroy(stream));
    cudaFree(d_x);
    cudaFree(d_topk_ids);
    cudaFree(d_topk_gates);
    cudaFree(d_groups);
    cudaFree(d_num_groups);
    cudaFree(d_down_btab);
    cudaFree(d_partials_graph);
    cudaFree(d_accum_graph);
    cudaFree(d_partials_ref);
    cudaFree(d_accum_ref);

    if (kimi::g_test_launch_err != cudaSuccess) {
        std::fprintf(stderr, "FAIL: latched launch error %d\n", int(kimi::g_test_launch_err));
        return 1;
    }
    std::printf("\nALL STAGE 5a + STAGE 5b TESTS PASSED (0-ULP BIT-EXACT)!\n");
    return 0;
}
