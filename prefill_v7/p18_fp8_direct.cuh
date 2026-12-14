#pragma once
// Included next to pf_cvt_e4m3x2 inside the FP8 FC1 implementation.
// dp4a sums four bytes, so n = sum - 510 belongs to [-510,510]. At
// B = 2^23+1024 every B+n has unit spacing in binary32. B*a is exact:
// a is a power-of-two rescaling of a half, and 8193*2047 < 2^24.
// Fusing the cancellation is mandatory: rounding (B+n)*a first loses bits.
struct P18Scale {
    float a, neg_base;
    uint32_t sign;
};

__device__ __forceinline__ P18Scale p18_scale(float wsf) {
    // Restore the sign after packing, including when n is exactly zero.
    // For a zero scale choose 2^-20 so even 510*a rounds to zero in E4M3
    // while n<0 still gives a negative zero.
    const float a = wsf == 0.f ? 0x1p-20f : fabsf(wsf);
    return {a, __fmul_rn(-8389632.f, a), (__float_as_uint(wsf) >> 31u) * 0x80808080u};
}

__device__ __forceinline__ float p18_scaled_sum(uint32_t bytes, const P18Scale& s) {
    // 0x4b000202 = bits(B)-510. Keep the DP4A and FMA in registers.
    const uint32_t value = __dp4a(bytes, 0x01010101u, 0x4b000202u);
    return __fmaf_rn(__uint_as_float(value), s.a, s.neg_base);
}

__device__ __forceinline__ uint32_t p18_pair(uint32_t word, const P18Scale& s) {
    const uint32_t x = word * kimi::PMUL1X_1;
    const uint32_t y = word * kimi::PMUL1X_2;
    const float lo = p18_scaled_sum(kimi::prmt(x, y, 0x7610u), s);
    const float hi = p18_scaled_sum(kimi::prmt(x, y, 0x5432u), s);
    return pf_cvt_e4m3x2(lo, hi);
}

__device__ __forceinline__ void p18_tile(const uint32_t* tw, const kimi::WordMap& wm, const P18Scale& s,
                                          uint32_t& x, uint32_t& y) {
    const uint32_t hi = kimi::shf_l(tw[wm.i1], tw[wm.i0], wm.sh);
    x = s.sign ^ (p18_pair(hi >> 12u, s) |
                  (p18_pair(pf_bfe_u32(hi, 9u, 20u), s) << 16u));
    y = s.sign ^ (p18_pair(pf_bfe_u32(hi, 6u, 20u), s) |
                  (p18_pair(pf_bfe_u32(hi, 3u, 20u), s) << 16u));
}
