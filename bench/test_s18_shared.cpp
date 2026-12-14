// CPU eligibility and startup isolation tests for the four S18 combinations.
#include "../src/s18_shared.h"
#include "../src/startup_digest.h"
#include <cassert>
#include <cstdio>
#include <cstring>

#ifdef NDEBUG
#error "Run with assertions"
#endif

namespace {
struct Engine {
    struct { unsigned world_size = 6; } cfg;
    int opt_decode_split_shared = 1;
    bool tp6_sharded_moe_dense = true, rdma_enabled = true;
    bool turbo = false, cms_bf16 = false, weights_v7_repacked = false;
    int d_state = 1, stream_side = 2, stream_main = 1, ev_split = 1, ev_join = 1;
    int norm_bf16 = 1, shared_part = 1, shared_bt = 1, shared_out = 1, ms_pack_in_f32 = 1;
};
struct Layer {
    int shared_gate_k2 = 1, shared_down_k2 = 1, shared_up_k2 = 1, shared_scales = 1;
};

void check(const Engine& e, const Layer& l, unsigned m, bool short_greedy, bool expected) {
    const auto p = kimi::s18::plan(e, l, m, short_greedy);
    assert(p.early == (expected && (KIMI_S18_SHARED & 1)));
    assert(p.skip_prefetch == (expected && (KIMI_S18_SHARED & 2)));
}

void votes() {
    using namespace kimi;
    const StartupDigestCacheKey k{0u,6u,5u,16u,0u};
    StartupDigest mine{};
    const auto mask = s18::vote(3u);
    assert(mask == ((1u << 31u) | (1u << 7u)));
    mine.sam_ready = ~mask | s18::vote(KIMI_S18_SHARED);
    for (unsigned mode = 0; mode < 4; ++mode) {
        StartupDigest other = mine;
        other.sam_ready = ~mask | s18::vote(mode);
        assert(startup_records_match(mine, other) == (mode == KIMI_S18_SHARED));
        const auto a = startup_digest_fingerprint_input(mine, k);
        const auto b = startup_digest_fingerprint_input(other, k);
        assert((std::memcmp(&a, &b, startup_digest_fingerprint_bytes(mine)) == 0) ==
               (mode == KIMI_S18_SHARED));
    }
}
}  // namespace

int main() {
    votes();
    for (unsigned m = 0; m <= 16; ++m) {
        check({}, {}, m, true, m == 4 || m == 6 || m == 8);
        check({}, {}, m, false, false);
    }
    for (auto field : {&Engine::tp6_sharded_moe_dense, &Engine::rdma_enabled, &Engine::turbo,
                       &Engine::cms_bf16, &Engine::weights_v7_repacked}) {
        Engine e;
        e.*field = !(e.*field);
        check(e, {}, 4, true, false);
    }
    for (auto field : {&Engine::d_state, &Engine::stream_side, &Engine::ev_split, &Engine::ev_join,
                       &Engine::norm_bf16, &Engine::shared_part, &Engine::shared_bt,
                       &Engine::shared_out, &Engine::ms_pack_in_f32}) {
        Engine e;
        e.*field = 0;
        check(e, {}, 4, true, false);
    }
    for (auto field : {&Layer::shared_gate_k2, &Layer::shared_down_k2, &Layer::shared_up_k2, &Layer::shared_scales}) {
        Layer l;
        l.*field = 0;
        check({}, l, 4, true, false);
    }
    Engine e;
    e.stream_side = e.stream_main;
    check(e, {}, 4, true, false);
    e = {};
    e.cfg.world_size = 4;
    check(e, {}, 4, true, false);
    e = {};
    e.opt_decode_split_shared = -1;
    check(e, {}, 4, true, false);
    std::printf("S18 mode %d eligibility and startup/cache separation OK\n", KIMI_S18_SHARED);
}
