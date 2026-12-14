#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace kimi::vision {
// Each grid in the agreed plan frames one contiguous FP32 tensor. An EOF in
// any tensor discards the entire request-scoped stream.
template<class Byte, class IO>
bool transfer_frame(Byte* data, size_t bytes, IO io) {
    for (size_t offset = 0; offset < bytes;) {
        const size_t chunk = std::min<size_t>(bytes - offset, 256u << 10);
        const auto n = io(data + offset, chunk);
        if (n <= 0 || size_t(n) > chunk) return false;
        offset += size_t(n);
    }
    return true;
}
}  // namespace kimi::vision
