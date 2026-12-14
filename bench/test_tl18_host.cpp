// Exercise the production planner and dispatch calls with a host stream recorder.
#include "tl18.h"
#include "kimi_fast.h"
#include "startup_digest.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef NDEBUG
#error "Run with assertions"
#endif

namespace kimi {
using cudaStream_t = unsigned;
struct Fp8Seg { const uint8_t *w, *s; unsigned out, N; };
struct W6Seg { const uint8_t *w6, *s6; unsigned out, N; };
struct LoadedLayer { unsigned kv_b_bf16 = 1, q_norm = 2, wuk_stride_rows = 128; };
struct KimiEngine {
    struct { unsigned world_size = 6; } cfg;
    bool turbo = true, rdma_enabled = true, tp6_sharded_moe_dense = true, weights_v7_repacked = false;
    unsigned stream_main = 1, stream_side = 2, ev_split = 3, ev_join = 4, d_state = 5, moe_partials = 6;
    unsigned norm_fp8 = 7, norm_sc = 8, mla_qr_fp8 = 9, mla_qr_sc = 10;
    unsigned mla_qa_out = 11, mla_qb_out = 16, mla_q_nope = 18, mla_q_rope = 19;
};

constexpr int cudaSuccess = 0, kTurboProfileHybrid = 2, kTurboKeyW6 = 2;
int profile = kTurboProfileHybrid, corrupt = -1;
int turbo_profile() { return profile; }
alignas(16) uint8_t buf[512];
int turbo_resolve(const uint8_t* w, const uint8_t* s, unsigned, unsigned k,
                  const uint8_t** dst, const uint8_t** scales) {
    const auto i = w - buf;
    assert(i >= 0 && i < 7 && s == w + 8 && k == (i < 5 ? 7168u : 1536u));
    if (i == corrupt) return -1;
    if (i == 3 || i == 4) return 0;
    *dst = buf + 32 + i * 16;
    *scales = *dst + 128;
    return kTurboKeyW6;
}
int turbo_w6a8_gemv_default_cfg(unsigned n, unsigned k, unsigned m) {
    assert(m == 16 && ((n == 4160 && k == 7168) || (n == 7168 && k == 1536)));
    return k == 7168 ? 2 : 0;
}
int turbo_w6a8_gemv_cfg_wk(int cfg) { return cfg == 2 ? 16 : 8; }

std::string log_calls;
unsigned rows = 0, fail = 0;
int launch_w6a8_gemv_multi_err(unsigned x, unsigned s, const W6Seg* a, unsigned n, unsigned k,
                              unsigned state, unsigned m, unsigned st, int cfg) {
    assert(state == 5 && m == rows && n == (a->out == 11 ? 2u : 1u));
    for (unsigned i = 0; i < n; ++i) {
        const unsigned j = a[i].out - 11;
        assert(j < 7 && j != 3 && j != 4);
        assert(a[i].w6 == buf + 32 + j * 16 && a[i].s6 == a[i].w6 + 128);
        assert(x == (j < 5 ? 7u : 9u) && s == x + 1);
        assert(k == (j < 5 ? 7168u : 1536u) && cfg == (j < 5 ? 2 : 0));
        assert(st == (j == 2 || j == 5 ? 2u : 1u));
        log_calls += char('0' + j);
        if (fail == a[i].out) return -1;
    }
    return cudaSuccess;
}
bool launch_mxfp8_gemv_multi(unsigned x, unsigned s, const Fp8Seg* a, unsigned n, unsigned k,
                            unsigned state, unsigned m, void*, unsigned st, bool packed) {
    assert(x == 7 && s == 8 && n == 2 && a[0].out == 14 && a[1].out == 15 && k == 7168 &&
           state == 5 && m == rows && st == 1 && !packed);
    log_calls += "34";
    return true;
}
void launch_rms_norm_quant(unsigned qa, unsigned norm, void*, unsigned x, unsigned s, unsigned k,
                           unsigned state, unsigned m, unsigned st) {
    assert(qa == 11 && norm == 2 && x == 9 && s == 10 && k == 1536 && state == 5 && m == rows && st == 1);
    log_calls += 'N';
}
void launch_mla_absorb_q(unsigned qb, unsigned w, unsigned nope, unsigned rope, unsigned state,
                         unsigned m, unsigned st, unsigned stride) {
    assert(qb == 16 && w == 1 && nope == 18 && rope == 19 && state == 5 && m == rows && st == 2 && stride == 128);
    log_calls += 'A';
}
int cudaStreamWaitEvent(unsigned st, unsigned ev, int) {
    assert((st == 2 && ev == 3) || (st == 1 && ev == 4));
    log_calls += st == 2 ? 'F' : 'J';
    return cudaSuccess;
}
int cudaEventRecord(unsigned ev, unsigned st) {
    assert(ev == 4 && st == 2);
    log_calls += 'R';
    return cudaSuccess;
}
#include "tl18.cuh"

void test() {
    constexpr unsigned widths[] = {1536,576,2048,128,32,3072,4096};
    Fp8Seg a[7];
    for (unsigned i = 0; i < 7; ++i) a[i] = {buf+i, buf+8+i, i+11, widths[i]};
    tl18::Plan p;
    KimiEngine e;
    LoadedLayer l;
    auto ready = [&](bool graph=true, bool decode=true, bool remote=true, unsigned n=5){
        return p.prepare(e, l, rows, 1, graph, decode, remote, a, n, a+5);
    };
    for (rows = 0; rows <= 17; ++rows) {
        assert(ready() == (rows > 0 && rows <= 16));
        if (!rows || rows > 16) continue;
        log_calls.clear();
        assert(p.early(e, l, rows, a, 1));
        assert(log_calls == "0134N6");
        assert(p.late(e, l, rows, 1));
        assert(log_calls == "0134N6F5A2RJ");
    }
    rows = 4;
    for (fail = 13; fail <= 16; fail += 3) {
        log_calls.clear();
        assert(!p.late(e, l, rows, 1));
        assert(log_calls == (fail == 13 ? "F5A2RJ" : "F5RJ"));
    }
    fail = 0;
    assert(!ready(false) && !ready(true,false) && !ready(true,true,false) && !ready(true,true,true,4));
    for (corrupt = 0; corrupt < 7; ++corrupt) assert(!ready());
    corrupt = -1;
    for (auto& f : a) { ++f.N; assert(!ready()); --f.N; }
    for (auto f : {&KimiEngine::turbo, &KimiEngine::rdma_enabled, &KimiEngine::tp6_sharded_moe_dense,
                   &KimiEngine::weights_v7_repacked}) {
        e.*f = !(e.*f);
        assert(!ready());
        e = {};
    }
    e.stream_side = 1; assert(!ready()); e = {};
    e.ev_split = 4; assert(!ready()); e = {};
    e.cfg.world_size = 2; assert(!ready()); e = {};
    profile = 1; assert(!ready());
    const StartupDigestCacheKey k{0u,6u,5u,16u,0u};
    assert(!tl18::chunk_vote(false));
    for (unsigned chunk : {256u, 1536u, 4096u}) {
        StartupDigest mine{};
        mine.pf_v7_chunk_m = chunk | (3u << 29u) | tl18::chunk_vote(true);
        startup_prefill_trials(mine, 7u, true);
        assert(mine.pf_v7_chunk_m == (chunk | (7u << 29u) | (KIMI_TL18 << 27u)));
        auto other = mine;
        other.pf_v7_chunk_m ^= (1u << 27u);
        assert(!startup_records_match(mine, other));
        const auto first = startup_digest_fingerprint_input(mine, k);
        const auto second = startup_digest_fingerprint_input(other, k);
        assert(std::memcmp(&first, &second, startup_digest_fingerprint_bytes(mine)) != 0);
    }
}
}  // namespace kimi

int main() {
    kimi::test();
    std::printf("TL18 mode=%d PASS 16 row counts, dispatch, cfg, fallback, join on error, startup and cache keys\n",
                KIMI_TL18);
}
