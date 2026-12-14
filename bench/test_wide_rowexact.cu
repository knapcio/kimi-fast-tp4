// test_wide_rowexact.cu — one sequence's rows through a wide step (17..64 rows) and through narrow steps (16 rows,
// then 1 row), the MLA layer ops of the six-rank sharded decode in layer order, compared byte for byte per op.
// Synthetic weights and KV; no model files.
//
// Each case is one MLA layer for one sequence: C committed keys, B chain rows (row r at position C + r). Both
// pipelines issue the launch forms of production:
//   wide   (Recorder::record_mla, B rows): launch_mla_absorb_q(B rows) -> every row's DSA list from the six ranks'
//          top-2048 lists, ctx_v6_dsa_merge_ranks_topk in 16-row chunks -> ctx_v6_mla_attend_gathered_batched in
//          16-row sub-slices (attend_wide_gathered_mla), staged rows 0..B-1 -> launch_mla_unabsorb_v_coalesced_state.
//   narrow (steps of N rows, rows before the step committed): committed + N > 2048 runs the C=1 sharded pass
//          (merge + gathered attention + kimi_v5::launch_mla_unabsorb_v_coalesced); otherwise the static graph
//          (launch_mla_dsa_decode over [committed] + staged ancestors, launch_mla_unabsorb_v_coalesced_state).
// Ops: absorb (q_abs, q_pe), attention (latent out), unabsorb (BF16 out, E4M3 out, UE8M0 scales). Each pipeline
// feeds its own outputs forward. The DSA scores are synthetic (one value per row and key position, the same in
// both pipelines); the ranks own 256-token pages round-robin, rank 0 holds the staged rows.
// KIMI_WIDE_DECODE_ROWEXACT=1 also runs src/dsa_allfit_order.cuh after every merge, as the engine does.
//
// Cases with C + B > 2048 > C + row (the band below 2048) differ without the switch: there the wide step runs DSA
// and narrow steps do not (or only some), and an all-fit DSA row reads its keys in score order. Cases with
// C >= 2048 run DSA in every step and must match in both builds.
//
//   ./build/test_wide_rowexact          exit 0: every row of every op identical; 1: prints the first differing op
#include "kimi_kernels.cuh"
#include "kimi_ctx_v6.h"
#include "kda_mla_v5.cuh"
#include "../src/dsa_allfit_order.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace kimi;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
#define CKF(x) do { KimiFastStatus s_ = (x); if (s_ != KIMI_FAST_OK) { \
    std::fprintf(stderr, "%s:%d status %d\n", __FILE__, __LINE__, int(s_)); std::exit(2); } } while (0)

namespace {

constexpr uint32_t H = KIMI_HEADS_TP6;                       // 16
constexpr uint32_t LAT = KIMI_KV_LATENT;                     // 512
constexpr uint32_t ROPE = KIMI_ROPE_DIM;                     // 64
constexpr uint32_t KVD = LAT + ROPE;                         // 576
constexpr uint32_t QB = H * (KIMI_NOPE_DIM + ROPE);          // 3072
constexpr uint32_t OUT = KIMI_KDA_OUT_TP6;                   // 2048
constexpr uint32_t KEEP = KIMI_IDX_KEEP;                     // 2048
constexpr uint32_t RANKS = KIMI_TP_RANKS;                    // 6
constexpr uint32_t TILE = CTX_V6_MAX_TREE_M;                 // 16
constexpr uint32_t MAX_B = KIMI_MAX_VERIFY_ROWS;             // 64
constexpr uint32_t MAX_KEYS = 4096u;                         // committed + rows of the largest case

std::mt19937 rng(20261211u);

template <class T> T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

std::vector<__nv_bfloat16> rand_bf16(size_t n, float scale) {
    std::uniform_real_distribution<float> u(-scale, scale);
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16(u(rng));
    return v;
}

template <class T> void upload(T* d, const std::vector<T>& h) {
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}

// DSA score of key position `pos` for chain row `row`: fixed per (row, pos), so both pipelines rank alike.
float dsa_score(uint32_t row, uint32_t pos) {
    uint32_t h = row * 0x9E3779B1u ^ (pos + 0x7F4A7C15u) * 0x85EBCA77u;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return float(h >> 8) * (1.0f / 16777216.0f) - 0.5f;
}

struct Layer {
    __nv_bfloat16* qb = dalloc<__nv_bfloat16>(size_t(MAX_B) * QB);       // q_b GEMV output per row
    __nv_bfloat16* kv_b = dalloc<__nv_bfloat16>(size_t(H) * 256u * LAT); // [16, 256, 512] (W_uk rows 0..127)
    __nv_bfloat162* wuv = dalloc<__nv_bfloat162>(size_t(H) * 256u * 128u);
    __nv_bfloat16* g = dalloc<__nv_bfloat16>(size_t(MAX_B) * OUT);
    __nv_bfloat16* kv = dalloc<__nv_bfloat16>(size_t(MAX_KEYS) * KVD);   // every position's MLA KV row
    Layer() {
        upload(qb, rand_bf16(size_t(MAX_B) * QB, 1.0f));
        upload(kv_b, rand_bf16(size_t(H) * 256u * LAT, 0.06f));
        std::vector<__nv_bfloat16> w = rand_bf16(size_t(H) * 256u * 256u, 0.06f);
        CK(cudaMemcpy(wuv, w.data(), w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        upload(g, rand_bf16(size_t(MAX_B) * OUT, 2.0f));
        upload(kv, rand_bf16(size_t(MAX_KEYS) * KVD, 1.0f));
    }
    ~Layer() { for (void* p : {(void*)qb, (void*)kv_b, (void*)wuv, (void*)g, (void*)kv}) cudaFree(p); }
};

// Per-pipeline outputs of the three ops, [MAX_B] rows each.
struct Outputs {
    __nv_bfloat16* q_abs = dalloc<__nv_bfloat16>(size_t(MAX_B) * H * LAT);
    __nv_bfloat16* q_pe = dalloc<__nv_bfloat16>(size_t(MAX_B) * H * ROPE);
    __nv_bfloat16* lat = dalloc<__nv_bfloat16>(size_t(MAX_B) * H * LAT);
    __nv_bfloat16* attn = dalloc<__nv_bfloat16>(size_t(MAX_B) * OUT);
    uint8_t* attn_q = dalloc<uint8_t>(size_t(MAX_B) * OUT);
    uint8_t* attn_s = dalloc<uint8_t>(size_t(MAX_B) * (OUT / 32u));
    void clear() {
        CK(cudaMemset(q_abs, 0xA5, size_t(MAX_B) * H * LAT * 2u));
        CK(cudaMemset(q_pe, 0xA5, size_t(MAX_B) * H * ROPE * 2u));
        CK(cudaMemset(lat, 0xA5, size_t(MAX_B) * H * LAT * 2u));
        CK(cudaMemset(attn, 0xA5, size_t(MAX_B) * OUT * 2u));
        CK(cudaMemset(attn_q, 0xA5, size_t(MAX_B) * OUT));
        CK(cudaMemset(attn_s, 0xA5, size_t(MAX_B) * (OUT / 32u)));
    }
    ~Outputs() { for (void* p : {(void*)q_abs, (void*)q_pe, (void*)lat, (void*)attn, (void*)attn_q, (void*)attn_s}) cudaFree(p); }
};

// DSA lists and attention scratch shared by both pipelines (used one step at a time).
struct Dsa {
    float* rk_scores = dalloc<float>(size_t(TILE) * RANKS * KEEP);
    uint32_t* rk_pos = dalloc<uint32_t>(size_t(TILE) * RANKS * KEEP);
    uint32_t* rk_slots = dalloc<uint32_t>(size_t(TILE) * RANKS * KEEP);
    uint32_t* rk_counts = dalloc<uint32_t>(size_t(TILE) * RANKS);
    uint32_t* glb_slots = dalloc<uint32_t>(size_t(MAX_B) * KEEP);
    uint32_t* glb_pos = dalloc<uint32_t>(size_t(MAX_B) * KEEP);
    float* glb_scores = dalloc<float>(size_t(MAX_B) * KEEP);
    uint32_t* glb_counts = dalloc<uint32_t>(MAX_B);
    CtxV6BatchGatheredSeqDesc* desc = dalloc<CtxV6BatchGatheredSeqDesc>(1);
    uint32_t* row_seq = dalloc<uint32_t>(TILE);   // every row belongs to sequence 0
    KimiStepState* state = dalloc<KimiStepState>(1);
    float* part_acc = dalloc<float>(size_t(TILE) * 8u * H * LAT);
    float* part_ml = dalloc<float>(size_t(TILE) * 8u * H * 2u);
    CtxV6MlaScratch scratch{};
    Dsa() { CKF(ctx_v6_mla_scratch_init(CTX_V6_MAX_M, &scratch)); }
    ~Dsa() {
        ctx_v6_mla_scratch_free(&scratch);
        for (void* p : {(void*)rk_scores, (void*)rk_pos, (void*)rk_slots, (void*)rk_counts, (void*)glb_slots,
                        (void*)glb_pos, (void*)glb_scores, (void*)glb_counts, (void*)desc, (void*)row_seq,
                        (void*)state, (void*)part_acc, (void*)part_ml})
            cudaFree(p);
    }

    // Rows [r0, r0 + n) of the chain (n <= 16) with `committed` keys in the paged KV and rows from `staged0` on
    // staged: each rank's top-keep_k list in (score DESC, position ASC) order, then the global merge into
    // glb_*[r0..]. Committed slots are positions (the gathered rows are indexed by position here), staged slots
    // STAGED_BIT | (row - staged0).
    void select(uint32_t r0, uint32_t n, uint32_t committed, uint32_t staged0, uint32_t C, cudaStream_t st) {
        struct Key { float s; uint32_t pos, slot; };
        std::vector<float> hs(size_t(n) * RANKS * KEEP, -FLT_MAX);
        std::vector<uint32_t> hp(hs.size(), CTX_V6_INVALID_SLOT), hl(hs.size(), CTX_V6_INVALID_SLOT);
        std::vector<uint32_t> hc(size_t(n) * RANKS, 0u);
        std::vector<Key> lists[RANKS];
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t row = r0 + i;
            for (auto& l : lists) l.clear();
            for (uint32_t pos = 0; pos < committed; ++pos)
                lists[(pos / 256u) % RANKS].push_back({dsa_score(row, pos), pos, pos});
            for (uint32_t s = staged0; s <= row; ++s)
                lists[0].push_back({dsa_score(row, C + s), C + s, CTX_V6_STAGED_BIT | (s - staged0)});
            for (uint32_t r = 0; r < RANKS; ++r) {
                auto& l = lists[r];
                std::sort(l.begin(), l.end(), [](const Key& a, const Key& b) {
                    return a.s > b.s || (a.s == b.s && a.pos < b.pos);
                });
                const uint32_t cnt = std::min<uint32_t>(uint32_t(l.size()), KEEP);
                hc[size_t(i) * RANKS + r] = cnt;
                const size_t base = (size_t(i) * RANKS + r) * KEEP;
                for (uint32_t k = 0; k < cnt; ++k) { hs[base + k] = l[k].s; hp[base + k] = l[k].pos; hl[base + k] = l[k].slot; }
            }
        }
        CK(cudaMemcpyAsync(rk_scores, hs.data(), hs.size() * 4u, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(rk_pos, hp.data(), hp.size() * 4u, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(rk_slots, hl.data(), hl.size() * 4u, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(rk_counts, hc.data(), hc.size() * 4u, cudaMemcpyHostToDevice, st));
        CKF(ctx_v6_dsa_merge_ranks_topk(rk_scores, rk_pos, rk_slots, rk_counts, n, RANKS, KEEP,
                                        glb_slots + size_t(r0) * KEEP, glb_pos + size_t(r0) * KEEP,
                                        glb_scores + size_t(r0) * KEEP, glb_counts + r0, st));
#if KIMI_WIDE_DECODE_ROWEXACT
        CK(launch_dsa_allfit_position_order(glb_slots + size_t(r0) * KEEP, glb_pos + size_t(r0) * KEEP,
                                            glb_scores + size_t(r0) * KEEP, glb_counts + r0, rk_counts, RANKS, n,
                                            KEEP, st));
#endif
        CK(cudaStreamSynchronize(st));  // the host lists are freed on return
    }

    // Gathered attention of rows [r0, r0 + n) over the merged lists (staged rows from `stage`, `staged` of them).
    void attend(const Layer& L, Outputs& o, uint32_t r0, uint32_t n, uint32_t committed,
                const __nv_bfloat16* stage, uint32_t staged, cudaStream_t st) {
        CtxV6BatchGatheredSeqDesc d{};
        d.d_kv_base = L.kv;
        d.d_stage_mla = stage;
        d.d_topk_slots = glb_slots + size_t(r0) * KEEP;
        d.d_topk_counts = glb_counts + r0;
        d.row_start = 0u;
        d.row_count = n;
        d.committed_kv_len = committed;
        d.staged_mla_count = staged;
        d.keep_k = KEEP;
        d.mode = CTX_V6_GATH_UNIQUE_INDEXED;
        CK(cudaMemcpyAsync(desc, &d, sizeof(d), cudaMemcpyHostToDevice, st));
        CKF(ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16, desc, row_seq, 1u, n, KEEP,
            &scratch, o.q_abs + size_t(r0) * H * LAT, o.q_pe + size_t(r0) * H * ROPE, o.lat + size_t(r0) * H * LAT,
            st));
        CK(cudaStreamSynchronize(st));  // `d` lives on the host stack
    }
};

// Wide step: B rows, rows 0..B-1 staged on top of C committed keys (C + B > 2048: the step runs DSA).
void run_wide(const Layer& L, Dsa& D, Outputs& o, uint32_t C, uint32_t B, cudaStream_t st) {
    launch_mla_absorb_q(L.qb, L.kv_b, o.q_abs, o.q_pe, nullptr, B, st);
    const __nv_bfloat16* stage = L.kv + size_t(C) * KVD;
    for (uint32_t r0 = 0; r0 < B; r0 += TILE) D.select(r0, std::min(TILE, B - r0), C, 0u, C, st);
    for (uint32_t r0 = 0; r0 < B; r0 += TILE) D.attend(L, o, r0, std::min(TILE, B - r0), C, stage, B, st);
    launch_mla_unabsorb_v_coalesced_state(o.lat, L.wuv, L.g, o.attn, o.attn_q, o.attn_s, nullptr, B, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
}

// Narrow steps of `step` rows; the rows of earlier steps are committed (their KV rows sit at their positions).
void run_narrow(const Layer& L, Dsa& D, Outputs& o, uint32_t C, uint32_t B, uint32_t step, cudaStream_t st,
                uint32_t& dsa_steps) {
    dsa_steps = 0u;
    for (uint32_t r0 = 0; r0 < B; r0 += step) {
        const uint32_t m = std::min(step, B - r0);
        const uint32_t kv_len = C + r0;
        KimiStepState s{};
        s.active_rows = m;
        s.kv_len = kv_len;
        for (uint32_t i = 0; i < m; ++i) {
            s.positions[i] = kv_len + i;
            s.tree_parent[i] = int32_t(i) - 1;
            s.ancestor_mask[i] = (2u << i) - 1u;
        }
        CK(cudaMemcpyAsync(D.state, &s, sizeof(s), cudaMemcpyHostToDevice, st));
        const size_t qo = size_t(r0) * H;
        const __nv_bfloat16* stage = L.kv + size_t(kv_len) * KVD;
        if (kv_len + m > KEEP) {
            // C=1 sharded pass (run_dynamic_ctx_v6_sharded_pass_ex): explicit M everywhere.
            ++dsa_steps;
            launch_mla_absorb_q(L.qb + size_t(r0) * QB, L.kv_b, o.q_abs + qo * LAT, o.q_pe + qo * ROPE, D.state, m, st);
            D.select(r0, m, kv_len, r0, C, st);
            D.attend(L, o, r0, m, kv_len, stage, m, st);
            kimi_v5::launch_mla_unabsorb_v_coalesced(o.lat + qo * LAT, L.wuv, L.g + size_t(r0) * OUT,
                o.attn + size_t(r0) * OUT, o.attn_q + size_t(r0) * OUT, o.attn_s + size_t(r0) * (OUT / 32u), m, st);
        } else {
            // Static graph (record_pass): the 16-row bucket, active rows from the step state.
            launch_mla_absorb_q(L.qb + size_t(r0) * QB, L.kv_b, o.q_abs + qo * LAT, o.q_pe + qo * ROPE, D.state,
                                KIMI_MAX_DECODE_M, st);
            launch_mla_dsa_decode(o.q_abs + qo * LAT, o.q_pe + qo * ROPE, L.kv, nullptr, nullptr, MAX_KEYS, KEEP,
                                  o.lat + qo * LAT, D.state, KIMI_MAX_DECODE_M, st, D.part_acc, D.part_ml, stage);
            launch_mla_unabsorb_v_coalesced_state(o.lat + qo * LAT, L.wuv, L.g + size_t(r0) * OUT,
                o.attn + size_t(r0) * OUT, o.attn_q + size_t(r0) * OUT, o.attn_s + size_t(r0) * (OUT / 32u),
                D.state, KIMI_MAX_DECODE_M, st);
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
    }
}

struct Op {
    const char* name;
    const void* (*ptr)(const Outputs&);
    size_t row_bytes;
};
const Op kOps[] = {
    {"absorb q_abs", [](const Outputs& o) -> const void* { return o.q_abs; }, size_t(H) * LAT * 2u},
    {"absorb q_pe", [](const Outputs& o) -> const void* { return o.q_pe; }, size_t(H) * ROPE * 2u},
    {"attention latent", [](const Outputs& o) -> const void* { return o.lat; }, size_t(H) * LAT * 2u},
    {"unabsorb bf16", [](const Outputs& o) -> const void* { return o.attn; }, size_t(OUT) * 2u},
    {"unabsorb e4m3", [](const Outputs& o) -> const void* { return o.attn_q; }, size_t(OUT)},
    {"unabsorb ue8m0", [](const Outputs& o) -> const void* { return o.attn_s; }, size_t(OUT / 32u)},
};

std::string g_first;

// Returns true when every op matches on every row; prints per op the first differing row and the count.
bool compare(const Outputs& a, const Outputs& b, uint32_t B, uint32_t C, const char* label) {
    bool ok = true;
    for (const Op& op : kOps) {
        std::vector<uint8_t> ha(op.row_bytes * B), hb(op.row_bytes * B);
        CK(cudaMemcpy(ha.data(), op.ptr(a), ha.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), op.ptr(b), hb.size(), cudaMemcpyDeviceToHost));
        uint32_t first = B, bad = 0;
        for (uint32_t r = 0; r < B; ++r) {
            if (std::memcmp(ha.data() + op.row_bytes * r, hb.data() + op.row_bytes * r, op.row_bytes) != 0) {
                if (first == B) first = r;
                ++bad;
            }
        }
        if (bad) {
            std::printf("    DIFF %-17s %s: %u of %u rows differ, first row %u (position C+%u = %u)\n", op.name, label,
                        bad, B, first, first, C + first);
            if (g_first.empty()) {
                char buf[192];
                std::snprintf(buf, sizeof(buf), "layer MLA, op %s, C=%u row %u (%s)", op.name, C, first, label);
                g_first = buf;
            }
            ok = false;
        }
    }
    return ok;
}

}  // namespace

int main() {
    // One-GPU harness settings, before the first CUDA call (as the six-rank one-GPU tests).
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 1);
    std::printf("=== Wide vs narrow MLA layer, per op and row (KIMI_WIDE_DECODE_ROWEXACT=%d) ===\n",
                KIMI_WIDE_DECODE_ROWEXACT);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Layer L;
    Dsa D;
    Outputs wide, narrow16, narrow1;
    CK(cudaDeviceSynchronize());
    struct Case { uint32_t C, B; };
    // Band below 2048 (wide DSA, narrow steps without DSA for the first rows), then contexts where every step runs
    // DSA (rows past keep_k candidates keep only the top 2048).
    const Case cases[] = {{1985u, 64u}, {2000u, 48u}, {2024u, 32u}, {2040u, 24u}, {2047u, 17u},
                          {2048u, 64u}, {2100u, 40u}, {2600u, 64u}, {4000u, 64u}};
    uint32_t failed = 0;
    for (const Case& c : cases) {
        if (c.C + c.B > MAX_KEYS || c.C + c.B <= KEEP) continue;
        wide.clear(); narrow16.clear(); narrow1.clear();
        uint32_t dsa16 = 0, dsa1 = 0;
        run_wide(L, D, wide, c.C, c.B, st);
        run_narrow(L, D, narrow16, c.C, c.B, KIMI_MAX_DECODE_M, st, dsa16);
        run_narrow(L, D, narrow1, c.C, c.B, 1u, st, dsa1);
        const uint32_t steps16 = (c.B + KIMI_MAX_DECODE_M - 1u) / KIMI_MAX_DECODE_M;
        char l16[64], l1[64], l161[64];
        std::snprintf(l16, sizeof(l16), "wide vs narrow M=16 (%u/%u DSA steps)", dsa16, steps16);
        std::snprintf(l1, sizeof(l1), "wide vs narrow M=1 (%u/%u DSA steps)", dsa1, c.B);
        std::snprintf(l161, sizeof(l161), "narrow M=16 vs narrow M=1");
        std::printf("  C=%u B=%u (all-fit rows: %u)\n", c.C, c.B, c.C < KEEP ? std::min(c.B, KEEP - c.C) : 0u);
        const bool ok = compare(wide, narrow16, c.B, c.C, l16) & compare(wide, narrow1, c.B, c.C, l1) &
                        compare(narrow16, narrow1, c.B, c.C, l161);
        std::printf("  [%s] C=%u B=%u\n", ok ? "PASS" : "FAIL", c.C, c.B);
        failed += ok ? 0u : 1u;
    }
    CK(cudaStreamDestroy(st));
    if (failed) {
        std::printf("=== FAIL: %u case(s) differ; first difference: %s ===\n", failed, g_first.c_str());
        return 1;
    }
    std::printf("=== PASS: every row identical in wide and narrow steps, every op ===\n");
    return 0;
}
