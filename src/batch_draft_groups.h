#pragma once
#include "../dspark_tree/kimi_dspark_tree.h"

namespace kimi::b18 {
// draft_len is the number of backbone rows, excluding the verify root. A
// launch must use one tap format and fit both independent metadata arrays.
template<class SameFormat>
inline uint32_t draft_end(const DSparkBatchSeqReq* requests, uint32_t start,
                          uint32_t count, SameFormat same_format) {
    uint32_t rows = 0, taps = 0, end = start;
    while (end < count && end - start < DSPARK_BATCH_LAUNCH_SLOTS) {
        const auto& r = requests[end];
        if (!r.draft_len || r.draft_len > DSPARK_MAX_TREE_NODES - rows ||
            r.n_pending_taps > DSPARK_MULTI_MAX_TAPS_PER_SLOT ||
            r.n_pending_taps > DSPARK_BATCH_TAP_LIMIT - taps || !same_format(end)) break;
        rows += r.draft_len;
        taps += r.n_pending_taps;
        ++end;
    }
    return end;
}
}  // namespace kimi::b18
