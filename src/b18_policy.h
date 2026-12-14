// Experimental C=2..16 verification policies. No device code or dynamic storage.
#pragma once
#include <cstdint>
#include <type_traits>

#ifndef KIMI_B18_POLICY
#define KIMI_B18_POLICY 0
#endif
// Scope policy 3 to batches with at least four decoders. 1 leaves Turbo
// unchanged. 2 enables the same gate for standard and Turbo engines.
#ifndef KIMI_B18_C4
#define KIMI_B18_C4 0
#endif
#if KIMI_B18_C4 && KIMI_B18_POLICY != 3
#error "KIMI_B18_C4 requires KIMI_B18_POLICY=3"
#endif
namespace kimi::b18 {
constexpr auto mode = (KIMI_B18_POLICY);
static_assert(std::is_integral_v<decltype(mode)> && !std::is_same_v<decltype(mode), const bool> &&
              mode >= 0 && mode <= 6, "KIMI_B18_POLICY must be an integer in [0,6]");
constexpr auto scope = (KIMI_B18_C4);
static_assert(std::is_integral_v<decltype(scope)> && !std::is_same_v<decltype(scope), const bool> &&
              scope >= 0 && scope <= 2, "KIMI_B18_C4 must be an integer in [0,2]");
constexpr bool enabled(bool turbo) { return mode && !(scope == 1 && turbo); }
constexpr bool active(uint32_t decoders, bool turbo) {
    return enabled(turbo) && decoders >= (scope ? 4u : 2u);
}
// The high nibble of the first batch_spec_cfg byte is wire-only. Codes
// 9..14 are the original policy trials. Code 15 is the scoped policy.
constexpr uint32_t startup_tag(bool turbo) {
    return enabled(turbo) ? ((scope ? 15u : 8u + mode) << 4u) : 0u;
}

#if KIMI_B18_POLICY
// 1/2 build K=2/3 respectively. 3/4/5/6 build identical proposals, then
// keep a scored prefix budget, an adaptive budget, a tighter budget or a
// round-robin control. A sequence with no proposal still costs one row.
constexpr uint32_t proposals(uint32_t c) {
    return mode == 1 ? 2 : mode == 2 ? 3 : c <= 2 ? 6 : c <= 4 ? 5 : 3;
}
constexpr uint32_t fixed_budget(uint32_t c) {
    if (mode == 1 || mode == 2) return c <= 8 ? 16 : 48;
    return c <= 2 ? 10 : c <= 4 ? 12 : c <= 8 ? 16 : mode == 5 ? 28 : 32;
}

// Provisional prices in microseconds, interpolated from the historical
// C=2..16 v1.5.2 steady-state panel. These are not same-C hardware fits.
// All short batches use the graph bucket price even when underfilled.
constexpr uint32_t price(uint32_t b) {
    return b <= 8 ? 95000 : b <= 10 ? 108055 : b <= 12 ? 130700 :
           b <= 16 ? 157470 : 157470 + (b-16)*5800;
}

constexpr uint32_t unit = 65536;
inline uint32_t score(float p) {
    return p >= 0.0f && p <= 1.0f ? uint32_t(p*float(unit)) : 0u;
}

template<class Tree>
inline void trim(Tree& tree, uint32_t& sam, uint32_t keep) {
    if (tree.num_nodes > keep) {
        tree.num_nodes = keep;
        tree.expected_accepted = 0.0f;
        for (uint32_t j = 1; j < keep; ++j) tree.expected_accepted += tree.path_prob[j];
    }
    sam &= tree.num_nodes > 1 ? (1u << tree.num_nodes) - 1u : 0u;
}

// q ranges over drafted streams. c also includes root-only peers.
// An eligible next row can only follow the complete prefix before it.
// Sweep once, retaining the best prefix of the global allocation order.
template<class Tree>
inline void waterfill(uint32_t c, uint32_t count, const uint32_t* ids, Tree* trees,
                      uint32_t* sam, uint64_t epoch) {
    if (!count || count > c || c < 2 || c > 16) return;
    uint32_t widths[16], best[16];
    for (uint32_t q = 0; q < count; ++q) widths[q] = best[q] = 1u;
    const uint32_t limit = mode == 4 ? (c <= 8 ? 16 : 48) : fixed_budget(c);
    // Wide decode has a different execution path. Stay above 16 rows
    // whenever enough eligible proposals exist for a wide batch.
    const uint32_t floor = c <= 8 ? 8 : 17;
    uint32_t utility = unit*c, best_u = utility, best_cost = price(c);
    const uint32_t first = uint32_t(epoch % count);
    for (uint32_t rows = c; rows < limit;) {
        uint32_t winner = count, mass = 0;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t q = (k + first) % count;
            const uint32_t next = widths[q];
            if (next >= trees[q].num_nodes) continue;
            const uint32_t p = score(trees[q].path_prob[next]);
            // Ties prefer a shallower prefix, then rotate across requests.
            const bool better = mode == 1 || mode == 2 || mode == 6
                ? winner == count || next < widths[winner]
                : winner == count || p > mass || (p == mass && next < widths[winner]);
            if (better) { winner = q; mass = p; }
        }
        if (winner == count) break;
        ++widths[winner];
        ++rows;
        utility += mass;
        const uint32_t cost = price(rows);
        if (mode != 4 || rows <= floor || uint64_t(utility)*best_cost > uint64_t(best_u)*cost) {
            for (uint32_t q = 0; q < count; ++q) best[q] = widths[q];
            best_u = utility;
            best_cost = cost;
        }
    }
    for (uint32_t q = 0; q < count; ++q) trim(trees[q], sam[ids[q]], best[q]);
}
#endif
} // namespace kimi::b18
