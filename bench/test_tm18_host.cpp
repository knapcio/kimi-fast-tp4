// Turbo C1 merge trial, scheduler replay and a fault-injected state comparison.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "kimi_fast.h"
#include "startup_digest.h"
#include "../sched_v7/prefill_plan.h"
#include "../sched_v7/sched_page.h"
#define KIMI_PREFILL_ONE_PASS 1
#include "tm18.h"

#ifdef NDEBUG
#error "Run with assertions"
#endif

#if KIMI_PREFILL_ONE_PASS_FORCE_REDO == 1
namespace kimi {
using __nv_bfloat16 = uint16_t;
constexpr unsigned SCHED_KDA_STATE_FLOATS = 2, SCHED_KDA_CONV_ELEMS = 4;
constexpr unsigned SCHED_INVALID_SLOT = ~0u, SCHED_PAGE_TOKENS = 256;
constexpr int SCHED_OK = 0, cudaSuccess = 0, cudaMemcpyDeviceToHost = 1;
struct SchedPhysicalPlan {
    unsigned world_size = 6, gpu_kv_pages_allocated = 1;
    unsigned kda_slot_bytes = 16*KIMI_NUM_KDA_LAYERS, kda_slab_bytes = 2*kda_slot_bytes;
    unsigned local_mla_page_bytes = KIMI_NUM_MLA_LAYERS*256*576*2;
    unsigned local_dsa_page_bytes = KIMI_NUM_MLA_LAYERS*256*KIMI_IDX_DIM*2;
};
static __nv_bfloat16 mla[KIMI_NUM_MLA_LAYERS*256*576], dsa[KIMI_NUM_MLA_LAYERS*256*KIMI_IDX_DIM];
static __nv_bfloat16 hist[8*KIMI_NUM_KDA_LAYERS];
static float states[4*KIMI_NUM_KDA_LAYERS];
void sched_v7_get_physical_plan(int, SchedPhysicalPlan*) {}
auto sched_v7_get_mla_kv_slab(int) { return mla; }
auto sched_v7_get_dsa_kv_slab(int) { return dsa; }
auto sched_v7_get_kda_state_slab(int) { return states; }
auto sched_v7_get_kda_conv_slab(int) { return hist; }
int sched_v7_get_seq_pages_host(int, unsigned, unsigned* pages, unsigned n, unsigned* np) {
    for (unsigned i=0; i<n; ++i) pages[i] = i%6;
    *np = n;
    return SCHED_OK;
}
int cudaMemcpy(void* dst, const void* src, size_t count, int) {
    std::memcpy(dst, src, count);
    return cudaSuccess;
}
int cudaStreamSynchronize(int) { return cudaSuccess; }
struct KimiEngine {
    struct { unsigned rank; } cfg;
    int sched{}, stream_main{};
    std::vector<unsigned> ctx_pools = std::vector<unsigned>(KIMI_NUM_MLA_LAYERS);
    std::vector<float*> kda_states;
    std::vector<__nv_bfloat16*> conv_hist;
    tm18::Stats tm18_stats;
};
struct BatchSeqMeta {
    tm18::Probe tm18_probe;
    unsigned seq_id{}, prefill_pos = 73728;
};
struct PrefillKdaCkpts { unsigned n = 2, rows[2] = {512,768}, slots[2] = {0,1}; };
}  // namespace kimi
#include "tm18_check.h"

void shadow() {
    using namespace kimi;
    KimiEngine e{};
    BatchSeqMeta m;
    for (unsigned i = 0; i < KIMI_NUM_KDA_LAYERS; ++i) {
        e.kda_states.push_back(states+2*i);
        e.conv_hist.push_back(hist+4*i);
    }
    // Rank 3 owns the 11-row tail. Bytes past it are neither valid nor compared.
    e.cfg.rank = 3;
    assert(tm18::remember(e, m, {}, 779, 19));
    assert(!tm18::remember(e, m, {}, 779, 19));
    assert(!tm18::verify(e, m, 256, 19));
    states[0] = 1;
    assert(!tm18::verify(e, m, 512, 19));
    states[0] = 0;
    assert(tm18::verify(e, m, 512, 19));
    m.prefill_pos += 512;
    hist[15] = 1;
    assert(!tm18::verify(e, m, 256, 19));
    hist[15] = 0;
    assert(tm18::verify(e, m, 256, 19));
    m.prefill_pos += 256;
    mla[11*576] = 1;
    mla[11*576-1] = 1;
    assert(!tm18::verify(e, m, 11, 19));
    mla[11*576-1] = 0;
    dsa[11*KIMI_IDX_DIM-1] = 1;
    assert(!tm18::verify(e, m, 11, 19));
    dsa[11*KIMI_IDX_DIM-1] = 0;
    assert(tm18::verify(e, m, 11, 19));
    assert(e.tm18_stats.checked == 1 && !m.tm18_probe.active());
    assert(e.tm18_stats.bytes == 3*16*KIMI_NUM_KDA_LAYERS+11*(576+128)*2*KIMI_NUM_MLA_LAYERS);
}
#endif

int main(int argc, char**) {
    using namespace kimi;
    const SchedV7C1MergeLimits lim{2048u, 65536u, 262144u};
    if (argc > 1) {
        unsigned prompt, hit;
        while (std::scanf("%u %u", &prompt, &hit) == 2) {
            const bool trial = tm18::candidate(hit, hit, prompt, 4096);
            const auto plan = sched_v7_c1_prefill_pass(hit, prompt, prompt, 4096, false, trial ? &lim : nullptr);
            std::printf("%u %u %u %u\n", prompt, hit, plan.len, plan.n_ckpt);
        }
        return 0;
    }
    for (unsigned i=0; i<16; ++i) {
        uint32_t t[]{i&1, (i>>1)&1, (i>>2)&1, (i>>3)&1};
        assert(tm18::certified(t) == (i == 15));
    }
    assert(!tm18::candidate(0,0,1000,4096));
    assert(!tm18::candidate(73729,73729,74800,4096));
    assert(!tm18::candidate(73728,72000,74800,4096));
    for (unsigned s : {2048u,32768u,65280u,73728u,102400u,261120u}) {
        for (unsigned n=1; n<=4097; ++n) {
            const bool trial = tm18::candidate(s, s, s+n, 4096);
            assert(trial == (n > 256 && n <= 1536));
            auto p = sched_v7_c1_prefill_pass(s, s+n, s+n, 4096, false, trial ? &lim : nullptr);
            if (!p.n_ckpt) continue;
            assert(p.n_ckpt <= 2 && p.len == n && trial);
            unsigned pos = s;
            for (unsigned i=0; i<=p.n_ckpt; ++i) {
                pos += sched_v7_c1_prefill_chunk(pos, s+n, s+n, 4096, false);
                assert(pos == (i == p.n_ckpt ? s+n : p.ckpt[i]));
            }
        }
    }
    const StartupDigestCacheKey k{0u,6u,5u,16u,0u};
    StartupDigest old{};
    old.pf_v7_chunk_m = 4096u | (0xfu << 27u);
    startup_prefill_trials(old, 7u, true);
    auto trial = old;
    trial.pf_v7_chunk_m |= tm18::vote(true);
    assert(!tm18::vote(false) && !startup_records_match(trial, old));
    const auto a = startup_digest_fingerprint_input(old, k), b = startup_digest_fingerprint_input(trial, k);
    assert(std::memcmp(&a, &b, startup_digest_fingerprint_bytes(old)) != 0);
#if KIMI_PREFILL_ONE_PASS_FORCE_REDO == 1
    shadow();
#endif
    std::puts("TM18 host PASS");
}
