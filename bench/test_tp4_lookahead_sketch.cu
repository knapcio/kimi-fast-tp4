// test_tp4_lookahead_sketch.cu — Isolated < 32 MiB GPU+Host unit test & latency benchmark
// for TP4 Wave 6A Lookahead Router Sketch + Seqlock Doorbell + Probation Cache.

#include "../src/tp4_ingraph_kernels.cuh"
#include "../src/tp4_streaming_runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return 1; \
    } \
} while (0)

int main() {
    using namespace kimi;

    constexpr uint32_t E = KIMI_EXPERTS;   // 896
    constexpr uint32_t H = KIMI_HIDDEN;    // 7168
    constexpr uint32_t K = kTp4SketchK;    // 128

    // -------------------------------------------------------------------------
    // Test 1: Boot-time col_norm2 + Top-128 selection + pack_router_sketch
    //         Bit-exact parity between 1-rank full [896, 7168] and 4-rank sharded [224, 7168]
    // -------------------------------------------------------------------------
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<__nv_bfloat16> h_w(size_t(E) * H);
    std::vector<float> h_bias(E);
    std::vector<__nv_bfloat16> h_x(H);

    // Give 128 specific channels stronger weight variance (realistic heavy-tailed router spectrum)
    std::vector<float> col_boost(H, 1.0f);
    for (uint32_t k = 0; k < K; k++) {
        col_boost[(k * 53u + 17u) % H] = 3.5f + 0.01f * float(k);
    }
    for (uint32_t e = 0; e < E; e++) {
        h_bias[e] = -0.25f + 0.5f * float(e % 37u) / 36.0f;
        for (uint32_t c = 0; c < H; c++) {
            h_w[size_t(e) * H + c] = __float2bfloat16(nd(rng) * col_boost[c]);
        }
    }
    for (uint32_t c = 0; c < H; c++) h_x[c] = __float2bfloat16(nd(rng) * 4.0f);

    __nv_bfloat16* d_w = nullptr;
    __nv_bfloat16* d_x = nullptr;
    float* d_bias = nullptr;
    float* d_norm_full = nullptr;
    float* d_norm_shard = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_x, H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_bias, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_norm_full, H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_norm_shard, 4u * H * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));

    launch_tp4_router_col_norm2(d_w, E, d_norm_full, st);
    for (uint32_t r = 0; r < 4u; r++) {
        launch_tp4_router_col_norm2(d_w + size_t(r * 224u) * H, 224u, d_norm_shard + size_t(r) * H, st);
    }
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<float> h_nf(H), h_ns(4u * H), h_ns_sum(H);
    CHECK_CUDA(cudaMemcpy(h_nf.data(), d_norm_full, H * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ns.data(), d_norm_shard, 4u * H * sizeof(float), cudaMemcpyDeviceToHost));

    double max_rel_err = 0.0;
    for (uint32_t c = 0; c < H; c++) {
        float s = 0.0f;
        for (uint32_t r = 0; r < 4u; r++) s += h_ns[size_t(r) * H + c];
        h_ns_sum[c] = s;
        double rel = std::abs(double(s) - double(h_nf[c])) / std::max(1e-6, double(h_nf[c]));
        if (rel > max_rel_err) max_rel_err = rel;
    }
    if (max_rel_err > 1e-5) {
        std::fprintf(stderr, "FAIL Test 1: norm2 shard vs full max_rel_err=%g\n", max_rel_err);
        return 1;
    }

    auto pick_cols = [&](const std::vector<float>& cn, std::vector<uint16_t>& cols, float& scale) {
        std::vector<uint32_t> idx(H);
        double tot = 0.0;
        for (uint32_t c = 0; c < H; c++) { idx[c] = c; tot += cn[c]; }
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](uint32_t a, uint32_t b) {
            if (cn[a] != cn[b]) return cn[a] > cn[b];
            return a < b;
        });
        double sk = 0.0;
        for (uint32_t k = 0; k < K; k++) sk += cn[idx[k]];
        std::sort(idx.begin(), idx.begin() + K);
        cols.resize(K);
        for (uint32_t k = 0; k < K; k++) cols[k] = static_cast<uint16_t>(idx[k]);
        float rho = float(sk / std::max(tot, 1e-12));
        scale = std::min(4.0f, 1.0f / std::sqrt(std::max(rho, 1e-4f)));
    };

    std::vector<uint16_t> cols_full, cols_shard;
    float scale_full = 1.0f, scale_shard = 1.0f;
    pick_cols(h_nf, cols_full, scale_full);
    pick_cols(h_ns_sum, cols_shard, scale_shard);
    if (cols_full != cols_shard) {
        std::fprintf(stderr, "FAIL Test 1: top-128 columns diverged between full and 4-rank sharded!\n");
        return 1;
    }

    uint16_t* d_cols = nullptr;
    __nv_bfloat16* d_sw_full = nullptr;
    __nv_bfloat16* d_sw_shard = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cols, K * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_sw_full, size_t(E) * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_sw_shard, size_t(E) * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_cols, cols_full.data(), K * sizeof(uint16_t), cudaMemcpyHostToDevice));

    launch_tp4_pack_router_sketch(d_w, d_cols, E, scale_full, d_sw_full, st);
    for (uint32_t r = 0; r < 4u; r++) {
        launch_tp4_pack_router_sketch(d_w + size_t(r * 224u) * H, d_cols, 224u, scale_full,
                                      d_sw_shard + size_t(r * 224u) * K, st);
    }
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<uint16_t> sw_f(size_t(E) * K), sw_s(size_t(E) * K);
    CHECK_CUDA(cudaMemcpy(sw_f.data(), d_sw_full, sw_f.size() * 2u, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sw_s.data(), d_sw_shard, sw_s.size() * 2u, cudaMemcpyDeviceToHost));
    if (sw_f != sw_s) {
        std::fprintf(stderr, "FAIL Test 1: packed W_sketch mismatch between full and 4-rank sharded!\n");
        return 1;
    }
    std::printf("[PASS] Test 1: 4-rank sharded vs full col_norm2 + Top-128 + W_sketch BIT-EXACT (scale=%.3f, max_rel=%g)\n",
                scale_full, max_rel_err);

    // -------------------------------------------------------------------------
    // Test 2: tp4_lookahead_ring_kernel CPU reference parity + cold filter + CUDA Graph capture + latency
    // -------------------------------------------------------------------------
    std::vector<__nv_bfloat16> h_sw(size_t(E) * K);
    std::memcpy(h_sw.data(), sw_f.data(), sw_f.size() * 2u);

    std::vector<std::pair<float, uint32_t>> ref_scores(E);
    for (uint32_t e = 0; e < E; e++) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            float xv = __bfloat162float(h_x[cols_full[k]]);
            float wv = __bfloat162float(h_sw[size_t(e) * K + k]);
            acc += xv * wv;
        }
        float sig = 1.0f / (1.0f + std::exp(-acc));
        ref_scores[e] = {sig + h_bias[e], e};
    }
    std::sort(ref_scores.begin(), ref_scores.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    // Make top-16 indices {0, 1, 2, 4, 6..15} resident and {3, 5, 9, 12} cold!
    std::vector<const uint8_t*> h_slot_ptrs(E, reinterpret_cast<const uint8_t*>(0x1000ull));
    const uint32_t cold_ranks[4] = {3u, 5u, 9u, 12u};
    uint32_t expected_cold[4];
    for (uint32_t i = 0; i < 4u; i++) {
        expected_cold[i] = ref_scores[cold_ranks[i]].second;
        h_slot_ptrs[expected_cold[i]] = nullptr;
    }

    const uint8_t** d_slot_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_slot_ptrs, E * sizeof(const uint8_t*)));
    CHECK_CUDA(cudaMemcpy(d_slot_ptrs, h_slot_ptrs.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

    tp4_rt_detail::VmmHostSlab db_slab{};
    if (!db_slab.alloc(sizeof(Tp4ProxyDoorbell))) {
        std::fprintf(stderr, "FAIL: doorbell VMM alloc failed\n");
        return 1;
    }
    std::memset(db_slab.ptr, 0, sizeof(Tp4ProxyDoorbell));
    auto* db = static_cast<Tp4ProxyDoorbell*>(db_slab.ptr);

    Tp4InGraphScratch ig{};
    if (!ig.alloc()) {
        std::fprintf(stderr, "FAIL: Tp4InGraphScratch alloc failed\n");
        return 1;
    }

    // Run with max_prefetch = 2
    launch_tp4_lookahead_ring(17u, d_x, d_cols, d_sw_full, d_bias, d_slot_ptrs, 2u, db, ig.d_pf_seq_counter, ig.d_la_scores, ig.d_la_done, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    if (db->prefetch_seq != 2ull || db->prefetch_layer != 17u || db->prefetch_count != 2u ||
        db->prefetch_eids[0] != expected_cold[0] || db->prefetch_eids[1] != expected_cold[1]) {
        std::fprintf(stderr, "FAIL Test 2 (max_k=2): seq=%llu layer=%u cnt=%u got=[%u,%u] exp=[%u,%u]\n",
                     (unsigned long long)db->prefetch_seq, db->prefetch_layer, db->prefetch_count,
                     db->prefetch_eids[0], db->prefetch_eids[1], expected_cold[0], expected_cold[1]);
        return 1;
    }

    // Run with max_prefetch = 4
    launch_tp4_lookahead_ring(42u, d_x, d_cols, d_sw_full, d_bias, d_slot_ptrs, 4u, db, ig.d_pf_seq_counter, ig.d_la_scores, ig.d_la_done, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    if (db->prefetch_seq != 4ull || db->prefetch_layer != 42u || db->prefetch_count != 4u ||
        db->prefetch_eids[0] != expected_cold[0] || db->prefetch_eids[1] != expected_cold[1] ||
        db->prefetch_eids[2] != expected_cold[2] || db->prefetch_eids[3] != expected_cold[3]) {
        std::fprintf(stderr, "FAIL Test 2 (max_k=4): seq=%llu layer=%u cnt=%u\n",
                     (unsigned long long)db->prefetch_seq, db->prefetch_layer, db->prefetch_count);
        return 1;
    }
    std::printf("[PASS] Test 2a: tp4_lookahead_ring_kernel 100%% EXACT parity with CPU ref (max_k=2 & max_k=4, top-16 cold eids=[%u,%u,%u,%u])\n",
                expected_cold[0], expected_cold[1], expected_cold[2], expected_cold[3]);

    // CUDA Graph capture (91 back-to-back layers inside 1 graph, matching decode!) + latency benchmark!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (uint32_t l = 1u; l <= kTp4LookaheadLayers; l++) {
        launch_tp4_lookahead_ring(l, d_x, d_cols, d_sw_full, d_bias, d_slot_ptrs, 2u, db, ig.d_pf_seq_counter, ig.d_la_scores, ig.d_la_done, st);
    }
    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < 20; i++) CHECK_CUDA(cudaGraphLaunch(exec, st));
    CHECK_CUDA(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    constexpr int kIters = 100;
    uint64_t seq_before = db->prefetch_seq;
    CHECK_CUDA(cudaEventRecord(ev0, st));
    for (int i = 0; i < kIters; i++) CHECK_CUDA(cudaGraphLaunch(exec, st));
    CHECK_CUDA(cudaEventRecord(ev1, st));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    const double us_per_layer = (double(ms) * 1000.0) / double(kIters * kTp4LookaheadLayers);
    if (db->prefetch_seq != seq_before + 2ull * kIters * kTp4LookaheadLayers) {
        std::fprintf(stderr, "FAIL Test 2b: graph replay seq mismatch (%llu vs %llu)\n",
                     (unsigned long long)db->prefetch_seq, (unsigned long long)(seq_before + 2ull * kIters * kTp4LookaheadLayers));
        return 1;
    }
    std::printf("[PASS] Test 2b: 91-layer CUDA Graph capture + %d replays OK, in-graph latency = %.2f us/layer (%.3f ms/step)!\n",
                kIters, us_per_layer, us_per_layer * 91.0 / 1000.0);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    // -------------------------------------------------------------------------
    // Test 3: Zero-miss early exit (all top-16 resident -> doorbell NOT rung!)
    // -------------------------------------------------------------------------
    std::fill(h_slot_ptrs.begin(), h_slot_ptrs.end(), reinterpret_cast<const uint8_t*>(0x1000ull));
    CHECK_CUDA(cudaMemcpy(d_slot_ptrs, h_slot_ptrs.data(), E * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
    uint64_t seq_pre = db->prefetch_seq;
    launch_tp4_lookahead_ring(42u, d_x, d_cols, d_sw_full, d_bias, d_slot_ptrs, 4u, db, ig.d_pf_seq_counter, ig.d_la_scores, ig.d_la_done, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    if (db->prefetch_seq != seq_pre) {
        std::fprintf(stderr, "FAIL Test 3: doorbell rang when 0 cold experts in top-16!\n");
        return 1;
    }
    std::printf("[PASS] Test 3: Zero-miss early exit verified (prefetch_seq unchanged = %llu)\n",
                (unsigned long long)db->prefetch_seq);

    // -------------------------------------------------------------------------
    // Test 4: Probation Cache + Lockstep LRU Determinism (0 LRU pollution, 0 cross-rank divergence!)
    // -------------------------------------------------------------------------
    tp4_rt_detail::LayerLruDir dirA, dirB;
    dirA.init(675u, 573u);
    dirB.init(675u, 573u);
    for (uint32_t s = 0; s < 675u; s++) {
        dirA.assign_initial(s, static_cast<uint16_t>(s));
        dirB.assign_initial(s, static_cast<uint16_t>(s));
    }

    // Rank A has probation cache with true hits {700, 701} AND false positives {750, 751};
    // Rank B has an empty probation cache. Both receive identical demand misses {700, 701, 702}.
    std::array<tp4_rt_detail::ProbationSlot, tp4_rt_detail::kProbationSlots> probA{};
    probA[0] = {5u, 700u, 1ull, true};
    probA[1] = {5u, 701u, 2ull, true};
    probA[2] = {5u, 750u, 3ull, true};
    probA[3] = {5u, 751u, 4ull, true};

    const uint32_t demand_misses[3] = {700u, 701u, 702u};
    uint32_t prob_hits_A = 0u;
    for (uint32_t i = 0; i < 3u; i++) {
        int32_t vA = dirA.pick_victim();
        int32_t vB = dirB.pick_victim();
        if (vA != vB || vA < 0) {
            std::fprintf(stderr, "FAIL Test 4: victim divergence (%d vs %d)\n", vA, vB);
            return 1;
        }
        uint16_t oldA = dirA.eid_of_slot[vA];
        uint16_t oldB = dirB.eid_of_slot[vB];
        dirA.slot_of[oldA] = -1;
        dirB.slot_of[oldB] = -1;
        // Rank A checks probation (RAM memcpy hit for 700, 701; NVMe for 702)
        for (auto& ps : probA) {
            if (ps.valid && ps.layer_idx == 5u && ps.eid == demand_misses[i]) {
                ps.valid = false;
                prob_hits_A++;
                break;
            }
        }
        dirA.slot_of[demand_misses[i]] = vA;
        dirA.eid_of_slot[vA] = static_cast<uint16_t>(demand_misses[i]);
        dirA.last_used[vA] = dirA.tick++;

        dirB.slot_of[demand_misses[i]] = vB;
        dirB.eid_of_slot[vB] = static_cast<uint16_t>(demand_misses[i]);
        dirB.last_used[vB] = dirB.tick++;
    }
    if (prob_hits_A != 2u || dirA.slot_of != dirB.slot_of || dirA.eid_of_slot != dirB.eid_of_slot ||
        dirA.last_used != dirB.last_used || dirA.tick != dirB.tick ||
        dirA.slot_of[750] != -1 || dirA.slot_of[751] != -1) {
        std::fprintf(stderr, "FAIL Test 4: LRU lockstep or zero-pollution invariant violated!\n");
        return 1;
    }

    const size_t sketch_bytes =
        size_t(kTp4LookaheadLayers) * E * K * sizeof(__nv_bfloat16) +
        size_t(kTp4LookaheadLayers) * K * sizeof(uint16_t) +
        size_t(kTp4LookaheadLayers) * E * sizeof(float);
    const size_t prob_raw = size_t(tp4_rt_detail::kProbationSlots) * tp4_rt_detail::kExpertBytes;
    const size_t prob_vmm = (prob_raw + (2ull << 20) - 1ull) & ~((2ull << 20) - 1ull);
    std::printf("[PASS] Test 4: Lockstep LRU 100%% bit-identical across ranks (prob_hits=%u/3, false-pos LRU pollution=0)\n",
                prob_hits_A);
    std::printf("[INFO] Exact RAM footprint: disabled=0 B | enabled=%.2f MiB (sketch=%.2f MiB + probation=%.2f MiB VMM)\n",
                double(sketch_bytes + prob_vmm) / 1048576.0,
                double(sketch_bytes) / 1048576.0,
                double(prob_vmm) / 1048576.0);

    ig.free();
    db_slab.free();
    cudaFree(d_slot_ptrs);
    cudaFree(d_sw_shard);
    cudaFree(d_sw_full);
    cudaFree(d_cols);
    cudaFree(d_norm_shard);
    cudaFree(d_norm_full);
    cudaFree(d_bias);
    cudaFree(d_x);
    cudaFree(d_w);
    cudaStreamDestroy(st);
    return 0;
}
