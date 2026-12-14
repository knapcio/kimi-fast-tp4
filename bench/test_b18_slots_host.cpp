// CPU-only grouping checks. Use both KIMI_B18_SLOTS builds with the host stubs.
#include "../src/batch_draft_groups.h"
#include <cassert>
#include <cstdio>
#include <random>

static_assert(DSPARK_MULTI_MAX_SLOTS == 8 && DSPARK_MULTI_KV_SLOTS == 16);
static_assert(DSPARK_BATCH_LAUNCH_SLOTS == (KIMI_B18_SLOTS ? 16 : 8));
static_assert(DSPARK_MAX_TREE_NODES == 16 && DSPARK_BATCH_TAP_LIMIT == 64);

int main() {
    DSparkBatchSeqReq r[16]{};
    unsigned kind[16]{};
    auto next = [&](unsigned start, unsigned count) {
        return kimi::b18::draft_end(r, start, count, [&](unsigned i) {return kind[start] == kind[i];});
    };
    for (auto& x : r) x.draft_len = 1;
    assert(next(0, 16) == DSPARK_BATCH_LAUNCH_SLOTS);
    for (auto& x : r) x.draft_len = 2;
    assert(next(0, 16) == 8 && next(8, 16) == 16);
    for (auto& x : r) { x.draft_len = 1; x.n_pending_taps = 8; }
    assert(next(0, 16) == 8 && next(8, 16) == 16);
    kind[4] = 1;
    assert(next(0, 16) == 4 && next(4, 16) == 5);
    r[0].n_pending_taps = 9;
    assert(next(0, 16) == 0);
    r[0].n_pending_taps = 0;
    for (unsigned invalid : {0u, 17u, ~0u}) {
        r[0].draft_len = invalid;
        assert(next(0, 16) == 0);
    }
    std::mt19937 gen(170);
    for (unsigned sample = 0; sample < 50000; ++sample) {
        unsigned n = 1 + gen() % 16;
        for (unsigned i = 0; i < n; ++i) {
            kind[i] = (sample & 1) && (gen() % 4 == 0);
            r[i].draft_len = 1 + gen() % (1 + sample % 7);
            r[i].n_pending_taps = gen() % 9;
        }
        unsigned groups = 0;
        for (unsigned start = 0; start < n;) {
            unsigned end = next(start, n);
            assert(start < end && end <= n && end - start <= DSPARK_BATCH_LAUNCH_SLOTS);
            unsigned rows = 0, taps = 0;
            for (unsigned j = start; j < end; ++j) {
                rows += r[j].draft_len;
                taps += r[j].n_pending_taps;
                assert(kind[j] == kind[start]);
            }
            assert(rows <= 16 && taps <= 64);
            assert(end == n || kind[end] != kind[start] || end - start == DSPARK_BATCH_LAUNCH_SLOTS ||
                   rows + r[end].draft_len > 16 || taps + r[end].n_pending_taps > 64);
            start = end;
            ++groups;
        }
        assert(groups <= n);
    }
    std::printf("PASS 50000 groups, launch cap %u\n", DSPARK_BATCH_LAUNCH_SLOTS);
}
