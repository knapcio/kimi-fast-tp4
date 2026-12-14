// Exercise the actual kernel body lane by lane with CPU load and MMA probes.
// The two passes prime the emulated CTA arrays and then check every operand.
// This tests indexing and ordering, not GPU synchronization or MMA arithmetic.
#include "../src/startup_digest.h"
#include "../src/t18_rides.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef NDEBUG
#error "Run with assertions"
#endif
namespace kimi {
namespace {
constexpr unsigned KIMI_HIDDEN = 7168, KIMI_TOP_K = 16, KIMI_EXPERTS = 896;
constexpr unsigned kW6TileBytes = 384, kW6HiOffset = 256;
struct uint4 { uint32_t x, y, z, w; };
struct uint2 { uint32_t x, y; };
using __nv_bfloat16 = uint16_t;
struct __nv_bfloat162 { uint16_t x, y; };
struct Fp8Seg { const uint8_t *w, *s; uint16_t* out; unsigned N; };
struct KimiStepState { uint32_t active_rows; };
struct Index { unsigned x; } threadIdx, blockIdx;
static float __bfloat162float(uint16_t x) { return float(int(x % 7u)-3); }
static uint16_t __float2bfloat16_rn(float x) { return uint16_t(x); }
static uint64_t l2_evict_first_policy() { return 0; }
static uint2 make_uint2(unsigned x, unsigned y) { return {x,y}; }
template <typename T> T read(const void* p) { T v; std::memcpy(&v,p,sizeof(v)); return v; }
template <typename T> T __ldg(const T* p) { return read<T>(p); }
static uint4 ld_evict_v4(const void* p, uint64_t) { return read<uint4>(p); }
static uint2 ld_evict_lo(const void* p, uint64_t) { return read<uint2>(p); }
static uint32_t ld_evict_hi(const void* p, uint64_t) { return read<uint32_t>(p); }
static void cp_async16(void* d, const void* p) { std::memcpy(d,p,16); }
static void cp_async_commit() {}
template <int> void cp_async_wait() {}
static void __syncthreads() {}
static unsigned waits, call, reductions, tile, live;
static uint64_t operands, partials;
static bool verify;
static void pdl_wait() { ++waits; }
static std::vector<uint8_t> weights(608u*7168*3/4), scales(608u*224), xq(8u*7168), xs(8u*224);
static std::vector<uint16_t> wr(150u*7168), x(8u*7168);
static float warp_sum_f32(float value) {
    static float v[16][32];
    auto& a = v[reductions++];
    const auto lane = threadIdx.x % 32;
    a[lane] = value;
    if (lane != 0) return 0;
    for (unsigned step = 16; step; step /= 2)
        for (unsigned i = 0; i < step; ++i) a[i] += a[i+step];
    return a[0];
}

// Leave each loaded plane observable at the MMA boundary.
static void w6_to_b(uint2 lo, uint32_t hi, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    a = lo.x; b = hi; c = lo.y; d = hi;
}
static void mma_a8w6_m16n8k32(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                               unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned half = call % 2, kb = warp*28+call++;
    const unsigned row = lane/4;
    if (verify) {
        assert(waits == 1 && call <= 28);
        const auto* w = weights.data() + tile*43008u + kb/2*384u;
        assert(b0 == read<uint32_t>(w + lane*8 + half*4));
        assert(b1 == read<uint32_t>(w + 256 + lane*4));
        assert(sb == scales[(tile*8+row)*224 + kb]);
        const unsigned off[] = {0,16,8,24};
        const auto* a = xq.data() + row*7168 + kb*32 + off[lane%4];
        assert(a0 == (row < live ? read<uint32_t>(a) : 0));
        assert(a2 == (row < live ? read<uint32_t>(a+4) : 0));
        assert(!a1 && !a3);
        assert(sa == ((row < live && !(lane%2)) ? xs[row*224+kb] : 127u));
        ++operands;
    }
    c[0] = float(warp + row*8 + lane%4*2);
    c[1] = c[0]+1;
}
#define __global__
#define __launch_bounds__(...)
#define __shared__ static
#include "../src/t18_rides.cuh"
#undef __shared__
#undef __launch_bounds__
#undef __global__

template<unsigned cap>
void trial(unsigned n, unsigned nr, unsigned m, const std::vector<float>& ref) {
    std::vector<uint16_t> y(8*n, 65535u);
    std::vector<float> logits(8*896, -1e8f);
    Fp8Seg dp{weights.data(), scales.data(), y.data(), n};
    KimiStepState state{m};
    live = m;
    const unsigned rb = (nr+1)/2;
    for (unsigned b = 0; b < rb + n/8; ++b) {
        tile = b-rb;
        blockIdx.x = b;
        for (unsigned pass = unsigned(b < rb); pass < 2; ++pass) {
            verify = pass != 0;
            for (int tid = 255; tid >= 0; --tid) {
                threadIdx.x = unsigned(tid);
                waits = call = reductions = 0;
                t18_project<cap>(xq.data(), xs.data(), dp, x.data(), wr.data(), logits.data(), nr, &state);
                assert(waits == 1);
                if (b >= rb) assert(call == (m && m <= cap ? 28u : 0u));
            }
        }
    }
    for (unsigned r = 0; r < 8; ++r) {
        const bool active = r < m && m <= cap;
        for (unsigned j = 0; j < n; ++j)
            assert(y[r*n+j] == (active ? 28u + 8*(8*r+j%8) : 65535u));
        for (unsigned j = 0; j < 896; ++j) {
            const bool valid = active && j%224 < nr;
            assert(logits[r*896+j] == (valid ? ref[r*896+j] : -1e8f));
            partials += valid;
        }
    }
}

void run() {
    unsigned seed = 41;
    auto fill = [&](auto& data) {
        for (auto& v : data) { seed = seed * 1664525u + 1013904223u; v = seed >> 16; }
    };
    fill(wr); fill(x); fill(weights); fill(scales); fill(xq); fill(xs);
    std::vector<float> ref(8*896, 0);
    for (unsigned r = 0; r < 8; ++r)
        for (unsigned e = 0; e < 150; ++e)
            for (unsigned k = 0; k < 7168; ++k)
                ref[r*896 + k/1792*224 + e] += __bfloat162float(x[r*7168+k])*__bfloat162float(wr[e*7168+k]);
    for (unsigned n : {576u,608u}) for (unsigned nr : {148u,150u}) {
        for (unsigned m = 0; m <= 5; ++m) trial<4>(n,nr,m,ref);
        for (unsigned m = 0; m <= 7; ++m) trial<6>(n,nr,m,ref);
        for (unsigned m = 0; m <= 9; ++m) trial<8>(n,nr,m,ref);
    }
    assert(operands == 4ull*18*74*256*28 && partials == 4ull*(10+21+36)*149*4);
    std::printf("96 shapes, %llu MMA operand tuples and %llu router partials passed\n",
                (unsigned long long)operands, (unsigned long long)partials);
}
void startup() {
    const StartupDigestCacheKey k{0u,6u,5u,16u,0u};
    for (unsigned mode = 0; mode <= 2; ++mode) for (unsigned p = 0; p < 8; ++p) {
        StartupDigest a{};
        a.pf_v7_chunk_m = 4096;
        startup_prefill_trials(a,p,true);
        a.pf_v7_chunk_m |= t18::vote(mode);
        assert((a.pf_v7_chunk_m & 8191u) == 4096u);
        for (unsigned other = 0; other <= 2; ++other) {
            auto b = a;
            b.pf_v7_chunk_m = (a.pf_v7_chunk_m & ~t18::vote(3u)) | t18::vote(other);
            assert(startup_records_match(a,b) == (mode == other));
            const auto x1 = startup_digest_fingerprint_input(a,k), x2 = startup_digest_fingerprint_input(b,k);
            assert(!std::memcmp(&x1,&x2,startup_digest_fingerprint_bytes(a)) == (mode == other));
        }
    }
    assert(t18::shape(4,608,148,6,8) && t18::shape(6,576,150,6,8) && t18::shape(8,576,148,6,8));
    assert(!t18::shape(6,576,148,6,4) && !t18::shape(6,576,148,6,16));
    assert(!t18::shape(6,600,148,6,8) && !t18::shape(6,576,152,6,8));
    assert(!t18::shape(7,576,148,6,8) && !t18::shape(6,576,148,4,8));
}
}  // namespace
}  // namespace kimi
int main() { kimi::startup(); kimi::run(); }
