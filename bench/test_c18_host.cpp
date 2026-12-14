#include "c18_credit.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>

#define DSPARK_HIDDEN 7168
#include "ast_resident_head.h"

struct Engine {
    bool turbo = false;
    bool sharded_kv = true;
    bool use_prefill_v7 = true;
    struct { bool initialized = false; bool dev_ptr = false; } pf_ws;
    bool state_dev_ptr = true;
    struct { constexpr unsigned size() const { return 69; } } kda_states;
    uint64_t wide_kda_extra_per_layer = 64 * (388 * 16 * 4 + 3 * 2048 * 2)
                                        - (1048576 + 16 * 388 * 16 * 4 + 17 * 3 * 3 * 2048 * 2);
};

static void test_arena() {
    using kimi::c18::ArenaPlan;
    constexpr uint64_t m = 1u << 20;
    constexpr uint64_t due = 4096 * m;
    constexpr uint64_t transport = 435 * m;
    constexpr uint64_t unused = 124 * m + 800000;
    const auto p = ArenaPlan::make(due, 120 * m, 128, transport, unused);
    assert(p.credit == 124 * m && p.limit == 122 * m + transport);
    assert(ArenaPlan::make(due, 280 * m, 1, transport, unused).credit == 0);
    assert(ArenaPlan::make(due, 120 * m, 1, due, unused).credit == 0);
    assert(ArenaPlan::make(due, 120 * m, 1, UINT64_MAX, unused).credit == 0);
    assert(ArenaPlan::make(due, 120 * m, 1, transport, 0).credit == 0);
    assert(ArenaPlan::make(due, 120 * m, 1, transport, UINT64_MAX).credit == 0);
    assert(ArenaPlan::make(due, UINT64_MAX, 1, transport, unused).credit == 0);
    assert(ArenaPlan::make(due, 120 * m, UINT64_MAX, transport, unused).credit == 0);
    for (unsigned i = 1; i < 300; i++) {
        const auto device = i * m - 1;
        const auto plan = ArenaPlan::make(due, device, 1, transport, unused);
        if (!plan.credit) { assert(!plan.limit); continue; }
        assert(plan.limit >= device + transport);
        assert(plan.credit <= unused && plan.credit % (2 * m) == 0);
        assert(plan.credit + plan.limit + 32 * m + 2 * m == 280 * m + transport);
    }
}

int main() {
    test_arena();
    constexpr uint64_t legacy = 210ull << 20;
    Engine e;
    const uint64_t wide = e.kda_states.size() * e.wide_kda_extra_per_layer;
    const kimi::c18::Charges c{legacy, wide};
    assert(wide == 20914176);
    constexpr uint64_t future = 4ull << 30;
    for (unsigned vocab : {27312u, 27296u}) {
        const uint64_t head = uint64_t(vocab) * (7168u / 32u) * 18u;
        const uint64_t lazy = future + head + legacy + wide;
        const auto due = kimi::dspark::remaining_at_vote(lazy, head, head);
        assert(c.outstanding(e, true, false, due) == future);
        assert(c.outstanding(e, true, false, lazy) == future + head);
        assert(c.outstanding(e, false, false, due) == due);
        assert(c.outstanding(e, true, true, due) == due);
        for (auto flag : {&e.turbo, &e.sharded_kv, &e.use_prefill_v7, &e.pf_ws.initialized,
                          &e.pf_ws.dev_ptr, &e.state_dev_ptr}) {
            *flag = !*flag;
            assert(c.outstanding(e, true, false, due) == due);
            *flag = !*flag;
        }
        auto inconsistent = c;
        ++inconsistent.wide;
        assert(inconsistent.outstanding(e, true, false, due) == due);
        inconsistent = c;
        inconsistent.legacy = 400ull << 20;
        assert(inconsistent.outstanding(e, true, false, due) == due);
    }
    assert(c.outstanding(e, true, false, legacy - 1) == legacy - 1);
    assert(c.outstanding(e, true, false, legacy + wide - 1) == legacy + wide - 1);
    assert(c.outstanding(e, true, false, legacy + wide) == 0);
    assert(c.outstanding(e, true, false, UINT64_MAX) == UINT64_MAX - legacy - wide);
    std::puts("C18 host vote credit PASS");
}
