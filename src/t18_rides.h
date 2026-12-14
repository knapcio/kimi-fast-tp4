#pragma once
#include <cstdint>

#ifndef KIMI_T18_RIDES
#define KIMI_T18_RIDES 0
#endif
static_assert(KIMI_T18_RIDES >= 0 && KIMI_T18_RIDES <= 2);
#if KIMI_T18_RIDES && KIMI_AST_RIDES != 4
#error "Turbo RIDES needs the RIDES4 collective and dependent AttnRes"
#endif
#if KIMI_T18_RIDES == 2 && !KIMI_C1_SHORT_UNFUSED_CHECK
#error "The T18 comparison uses the per-engine short check counters"
#endif

namespace kimi::t18 {
// Two spare bits of the startup copy. Keep the factual chunk size intact.
constexpr uint32_t vote(unsigned mode) { return mode << 29u; }

constexpr bool shape(uint32_t cap, uint32_t n, uint32_t nr, uint32_t world, int wk) {
    return (cap == 4 || cap == 6 || cap == 8) && (n == 576 || n == 608) &&
           (nr == 148 || nr == 150) && world == 6 && wk == 8;
}

#ifdef __CUDACC__
#define T18_HD __host__ __device__
#else
#define T18_HD
#endif
T18_HD constexpr uint32_t panel(unsigned warp, unsigned i) { return 14u * warp + i; }
T18_HD constexpr uint32_t tile_offset(unsigned col_tile, unsigned warp, unsigned i) {
    return (112u * col_tile + panel(warp, i)) * 384u;
}
T18_HD constexpr uint32_t a_offset(unsigned lane) {
    return 16u * (lane & 1u) + 8u * ((lane >> 1u) & 1u);
}
T18_HD constexpr uint32_t expert(unsigned block, unsigned warp) { return 2u * block + (warp & 1u); }
T18_HD constexpr uint32_t split(unsigned warp) { return warp >> 1u; }
T18_HD constexpr uint32_t router_k(unsigned sk, unsigned i, unsigned lane) {
    return (sk * 7u + i) * 256u + 8u * lane;
}
#undef T18_HD
}  // namespace kimi::t18
