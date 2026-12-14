#pragma once
#include <cstdint>

#ifndef KIMI_L18_FINCH
#define KIMI_L18_FINCH 0
#endif
#if KIMI_L18_FINCH && (KIMI_L18_FINCH != 1 || KIMI_AST_JET != 6 || KIMI_AST_WEFT != 15)
#error "Long C1 FINCH requires the JET6/WEFT15 build"
#endif
namespace kimi::l18 {
constexpr uint32_t vote = 1u << 28;
// Only fields fixed for an engine or represented in C1ShardedPass's graph key.
// The active rows here are exact, unlike the padded short graph.
constexpr bool eligible(uint32_t rows, uint32_t world, bool graph, bool head,
                        bool suffix, bool sharded, bool rdma, bool turbo,
                        bool cms, bool repacked) {
    return rows && rows <= 8 && world == 6 && graph && head && !suffix &&
           sharded && rdma && !turbo && !cms && !repacked;
}
constexpr bool allowed_rows(uint32_t rows, bool long_c1) {
    return long_c1 ? (rows && rows <= 8) : (rows == 4 || rows == 6 || rows == 8);
}
} // namespace kimi::l18
