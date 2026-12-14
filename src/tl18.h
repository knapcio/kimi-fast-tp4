#pragma once
#include <cstdint>

#ifndef KIMI_TL18
#define KIMI_TL18 0
#endif
static_assert(KIMI_TL18 == 0 || KIMI_TL18 == 1, "KIMI_TL18 must be 0 or 1");

namespace kimi::tl18 {
// Only the startup digest copy, never the chunk size used by the engine.
constexpr uint32_t chunk_vote(bool turbo) {
    return KIMI_TL18 && turbo ? (1u << 27u) : 0u;
}
}  // namespace kimi::tl18
