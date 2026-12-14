#pragma once
#include "kimi_glp.h"
#include <cmath>
#include <cstring>

// Match CUDA's FP32 FMA order and reduce the lane-zero subtree of each XOR shuffle.
namespace glp_test {
inline float f32(uint16_t word) {
    uint32_t bits = uint32_t(word) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
inline uint16_t bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(f));
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
inline float reduce(float* v) {
    for (unsigned stride = 16; stride; stride /= 2)
        for (unsigned i = 0; i < stride; ++i) v[i] += v[i + stride];
    return v[0];
}
inline void project(uint16_t* row, const float* d, float alpha) {
    if (alpha == 0) return;
    float partial[32]{};
    for (unsigned w = 0; w < 14; ++w) {
        float lanes[32]{};
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned base = w * 256 + lane * 8; base < KIMI_HIDDEN; base += KIMI_HIDDEN / 2)
                for (unsigned i = base; i < base + 8; ++i)
                    lanes[lane] = std::fma(f32(row[i]), d[i], lanes[lane]);
        partial[w] = reduce(lanes);
    }
    const float scale = alpha * reduce(partial);
    if (scale != 0)
        for (unsigned i = 0; i < KIMI_HIDDEN; ++i)
            row[i] = bf16(std::fma(-scale, d[i], f32(row[i])));
}
}  // namespace glp_test
