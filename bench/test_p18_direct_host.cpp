// CPU model for P18's DP4A -> FP32 FMA -> E4M3 path. No CUDA runtime.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static float __fmul_rn(float a, float b) { return a * b; }
static float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
static uint32_t __dp4a(uint32_t x, uint32_t y, uint32_t z) {
    for (unsigned j = 0; j < 32; j += 8) z += ((x >> j) & 255) * ((y >> j) & 255);
    return z;
}
static uint32_t pf_bfe_u32(uint32_t x, unsigned shift, unsigned width) {
    return (x >> shift) & ((1u << width) - 1);
}
namespace kimi {
struct WordMap { uint32_t i0, i1, sh; };
constexpr uint32_t PMUL1X_1 = 0x13755EC1u, PMUL1X_2 = 0xF8D9B559u;
static uint32_t prmt(uint32_t x, uint32_t y, unsigned sel) {
    uint64_t pair = (uint64_t(y) << 32) | x;
    uint32_t packed = 0;
    for (unsigned j = 0; j < 4; ++j, sel >>= 4) {
        assert((sel & 15u) < 8);
        packed |= ((pair >> ((sel & 7u) * 8)) & 255u) << (j * 8);
    }
    return packed;
}
static uint32_t shf_l(uint32_t lo, uint32_t hi, unsigned sh) {
    return sh ? (hi << sh) | (lo >> (32 - sh)) : hi;
}
} // namespace kimi

static unsigned fp8(float f) {
    const unsigned sign = std::signbit(f) ? 128u : 0u;
    f = std::fabs(f);
    if (f < 0x1p-6f) return sign | unsigned(std::nearbyint(f * 512.f));
    const unsigned u = __float_as_uint(f);
    const unsigned mant = ((u & 0x7fffffu) + 0x7ffffu + ((u >> 20) & 1u)) >> 20;
    return sign | std::min(126u, ((u >> 23) - 120u) * 8u + mant);
}
static uint32_t pf_cvt_e4m3x2(float lo, float hi) { return fp8(lo) | (fp8(hi) << 8); }
#define __device__
#define __forceinline__ inline
#include "../prefill_v7/p18_fp8_direct.cuh"
#undef __forceinline__
#undef __device__

// Independent scalar equivalent of decoding exact integers in half then multiplying by wsf.
static uint32_t reference_pair(uint32_t word, float wsf) {
    const uint32_t x = word * kimi::PMUL1X_1, y = word * kimi::PMUL1X_2;
    const auto sum = [](uint32_t a) { return int((a >> 8) & 255) + int(a & 255); };
    const int lo = sum(x) + sum(y >> 16) - 510;
    const int hi = sum(x >> 16) + sum(y) - 510;
    return pf_cvt_e4m3x2(lo * wsf, hi * wsf);
}

int main() {
    assert(fp8(0x1p-10f) == 0 && fp8(-0x1p-10f) == 128 && fp8(3 * 0x1p-10f) == 2);
    assert(fp8(448.f) == 126 && fp8(1.f) == 56 && fp8(1.0625f) == 56 && fp8(1.1875f) == 58);
    uint32_t bytes[1021] = {};
    for (int i = 1; i <= 1020; ++i) bytes[i] = bytes[i-1] + (1u << (8 * ((i - 1) / 255)));
    unsigned count = 0;
    for (unsigned h = 0; h < 65536; ++h) {
        const int e = (h >> 10) & 31;
        if (e == 31) continue;
        const float alpha = std::ldexp(float((h & 1023) + (e ? 1024 : 0)), e ? e - 25 : -24);
        const float m = 510.f * alpha * (1.f / 448.f);
        const int ea = m ? int(std::ceil(std::log2(double(m)))) : 0;
        const float wsf = std::ldexp(h & 32768 ? -alpha : alpha, -ea);
        const auto scale = p18_scale(wsf);
        for (int n = -510; n <= 510; ++n) {
            const float actual = p18_scaled_sum(bytes[n+510], scale);
            if (wsf != 0.f) assert(__float_as_uint(actual) == __float_as_uint(n * alpha * std::ldexp(1.f, -ea)));
            assert((fp8(actual) ^ (scale.sign & 255u)) == fp8(n * wsf));
            ++count;
        }
    }
    uint32_t seed = 0x832750u;
    for (float wsf : {0.f, -0.f, 0.5859375f, -0.8125f}) {
        const auto scale = p18_scale(wsf);
        for (uint32_t w = 0; w < (1u << 20); ++w)
            assert((p18_pair(w, scale) ^ (scale.sign & 65535u)) == reference_pair(w, wsf));
        for (unsigned i = 0; i < 2048; ++i) {
            uint32_t tw[12];
            for (auto& t : tw) t = seed = seed * 1664525u + 1013904223u;
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned b = (3 * (4 * lane + 1) + 384 - 20) % 384;
                const kimi::WordMap wm{b / 32, (b / 32 + 1) % 12, b % 32};
                const uint64_t pair = (uint64_t(tw[wm.i0]) << 32) | tw[wm.i1];
                uint32_t x, y;
                p18_tile(tw, wm, scale, x, y);
                const auto ref = [&](unsigned k) {
                    return reference_pair((pair >> (44 - wm.sh - k * 3)) & 0xfffffu, wsf);
                };
                assert(x == (ref(0) | (ref(1) << 16)));
                assert(y == (ref(2) | (ref(3) << 16)));
            }
        }
    }
    std::printf("PASS P18 direct: %u finite scale/sum cases, 4 x 2^20 codewords, 262144 lane fragments\n", count);
}
