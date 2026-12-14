// z2b_dense.cu — Default-mode lossless Z2B-MXFP8 dense weights: registry, launch hooks, decode scratch, boot check.
//
//   * Registry: compressed tensors keep their original MXFP8 pointers as lookup keys (the MXFP8 slabs are
//     released at boot), so every call site keeps passing LoadedLayer pointers.
//   * Decode GEMV hook: Z2B segments run on launch_z2b_mxfp8_gemv_multi (0 ULP vs the MXFP8 kernel), the
//     remaining segments on the MXFP8 kernel. Explicit 17..64 rows (wide verification) use the multi-tile Z2B
//     kernel, which decodes every weight fragment once for all row tiles.
//   * Prefill GEMM hook (M < 256): a GEMM that decodes the Z2B panels into its SMEM B tiles (no MXFP8 copy).
//   * Repack hook: prefill_v7 repacks decode Z2B straight into the repacked layout (no MXFP8 copy).
//   * Materialize hook: the remaining prefill / wide-GEMM consumers of L1 tiles get an exact MXFP8 copy (tiles +
//     UE8M0 scales) decoded into a per-stream scratch.
//   * Prefetch hook: decode L2 prefetches of a Z2B key are pointed at its panel records.
// Format and kernels: include/kimi_z2b_mxfp8.h, src/kernels_z2b_mxfp8.cu. Hooks: include/kimi_z2b_hooks.cuh.
#include "kimi_kernels.cuh"
#include "kimi_ptx.cuh"
#include "kimi_z2b_hooks.cuh"
#include "kimi_z2b_mxfp8_cuda.h"
#include "rdma_quarter_epilogue.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace kimi {

namespace {

using kimi_z2b::Z2bView;

constexpr uint32_t kMaxSplitSegs = 64u;  // segments one launch_mxfp8_gemv_multi call may split
constexpr uint32_t kMaxMatSegs   = 8u;   // segments one materialize call may decode
constexpr size_t   kMinScratch   = kZ2bDecodeScratchBytes;
constexpr uint32_t kFusedGemmMaxM = 256u;  // prefill_gemm hook: rows below this run the fused Z2B GEMM

inline size_t align256(size_t v) { return (v + 255ull) & ~size_t(255); }

// Bytes of the exact MXFP8 copy (L1 tiles, then UE8M0 scales) of `rows` rows.
inline size_t l1_copy_bytes(uint32_t rows, uint32_t K) {
    return align256(size_t(rows) * K) + align256((size_t(rows) * K) >> 5u);
}

struct Entry {
    uintptr_t kw;
    uintptr_t ks;
    Z2bView   v;
};

// Readers (launch hooks) take the shared lock; claim, register and unregister take it exclusively. The Z2B blobs
// an entry points to belong to the owner and outlive its entries.
struct Registry {
    std::shared_mutex  mu;
    const void*        owner = nullptr;
    std::vector<Entry> entries;  // sorted by kw, non-overlapping
};

Registry& registry() {
    static Registry r;
    return r;
}

struct StreamScratch {
    cudaStream_t st;
    uint8_t*     ptr;
    size_t       cap;
};

// Guards the scratch list. Never held while acquiring the registry lock (lock order: registry, then scratch).
std::mutex& scratch_mutex() {
    static std::mutex m;
    return m;
}

std::vector<StreamScratch>& scratches() {
    static std::vector<StreamScratch> v;
    return v;
}

struct DeviceBuf {
    uint8_t* p = nullptr;
    DeviceBuf() = default;
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    ~DeviceBuf() { if (p) cudaFree(p); }
    uint8_t* release() { uint8_t* r = p; p = nullptr; return r; }
};

bool capturing(cudaStream_t st) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone;
}

// Scratch of `st` with at least `need` bytes, allocated or grown outside capture. On allocation failure the CUDA
// error stays set so the caller's failure path reports it.
uint8_t* scratch_for_stream(cudaStream_t st, size_t need) {
    std::lock_guard<std::mutex> lk(scratch_mutex());
    auto& list = scratches();
    StreamScratch* sc = nullptr;
    for (auto& e : list) {
        if (e.st == st) { sc = &e; break; }
    }
    if (sc && sc->cap >= need) return sc->ptr;
    if (capturing(st)) return nullptr;  // a graph must never record a pointer that a later growth frees
    if (!sc) list.reserve(list.size() + 1u);  // the push_back below cannot throw after the allocation
    if (sc && sc->ptr) {
        if (cudaStreamSynchronize(st) != cudaSuccess) return nullptr;  // queued kernels may still read it
        cudaFree(sc->ptr);
        sc->ptr = nullptr;
        sc->cap = 0u;
    }
    const size_t cap = std::max(need, kMinScratch);
    DeviceBuf buf;
    if (cudaMalloc(&buf.p, cap) != cudaSuccess) {
        buf.p = nullptr;
        std::fprintf(stderr, "[z2b] decode scratch cudaMalloc(%zu B) on stream %p failed: %s\n",
                     cap, static_cast<void*>(st), cudaGetErrorString(cudaPeekAtLastError()));
        return nullptr;
    }
    if (sc) {
        sc->ptr = buf.release();
        sc->cap = cap;
        return sc->ptr;
    }
    list.push_back({st, buf.p, cap});
    return buf.release();
}

// Entry containing address p, or nullptr. Caller holds registry().mu.
const Entry* find_locked(const Registry& reg, uintptr_t p) {
    const auto& r = reg.entries;
    auto it = std::upper_bound(r.begin(), r.end(), p, [](uintptr_t v, const Entry& e) { return v < e.kw; });
    if (it == r.begin()) return nullptr;
    --it;
    return (p < it->kw + uint64_t(it->v.N) * it->v.K) ? &*it : nullptr;
}

// Caller holds registry().mu (shared or exclusive).
int resolve_locked(const Registry& reg, const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, Z2bView* out) {
    if (reg.entries.empty() || !w) return 0;
    const Entry* e = find_locked(reg, reinterpret_cast<uintptr_t>(w));
    if (!e) return 0;
    const uint64_t off = reinterpret_cast<uintptr_t>(w) - e->kw;
    if (K != e->v.K || (off % (8ull * K)) != 0ull || rows == 0u || (rows & 7u) != 0u) return -1;
    const uint64_t r0 = off / K;
    if (r0 + rows > e->v.N) return -1;
    if (reinterpret_cast<uintptr_t>(s) != e->ks + r0 * (K >> 5u)) return -1;
    *out = kimi_z2b::z2b_subview(e->v, uint32_t(r0), rows);
    return 1;
}

bool materialize_impl(const uint8_t** w, const uint8_t** s, const uint32_t* rows, uint32_t count, uint32_t K,
                      cudaStream_t stream) {
    if (count == 0u) return true;
    if (count > kMaxMatSegs) {
        std::fprintf(stderr, "[z2b] materialize: %u segments > %u\n", count, kMaxMatSegs);
        return false;
    }
    Z2bView v[kMaxMatSegs];
    int kind[kMaxMatSegs] = {};
    size_t need = 0u;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        for (uint32_t i = 0u; i < count; i++) {
            kind[i] = resolve_locked(reg, w[i], s[i], rows[i], K, &v[i]);
            if (kind[i] < 0) {
                std::fprintf(stderr, "[z2b] materialize: misaligned Z2B key w=%p s=%p rows=%u K=%u\n",
                             static_cast<const void*>(w[i]), static_cast<const void*>(s[i]), rows[i], K);
                return false;
            }
            if (kind[i] > 0) need += l1_copy_bytes(rows[i], K);
        }
    }
    if (need == 0u) return true;
    if (capturing(stream)) {
        std::fprintf(stderr, "[z2b] materialize: the Z2B -> MXFP8 decode cannot be recorded into a CUDA graph "
                     "(stream %p is capturing)\n", static_cast<void*>(stream));
        return false;
    }
    uint8_t* base = scratch_for_stream(stream, need);
    if (!base) return false;
    size_t off = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        if (kind[i] == 0) continue;
        uint8_t* wd = base + off;
        uint8_t* sd = wd + align256(size_t(rows[i]) * K);
        if (!launch_z2b_mxfp8_decode_l1(v[i], wd, sd, stream) || cudaGetLastError() != cudaSuccess) return false;
        w[i] = wd;
        s[i] = sd;
        off += l1_copy_bytes(rows[i], K);
    }
    return true;
}

void prefetch_impl(const void** p, uint32_t* bytes) {
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    if (reg.entries.empty()) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(*p);
    const Entry* e = find_locked(reg, a);
    if (!e) return;
    // Panel records keep the L1 (row tile, panel) order at 384 of every 512 bytes.
    const uint64_t span = uint64_t(e->v.N) * e->v.K * 3u / 4u;
    const uint64_t off = (a - e->kw) * 3u / 4u;
    *p = reinterpret_cast<const uint8_t*>(e->v.panels) + off;
    *bytes = uint32_t(std::min<uint64_t>(uint64_t(*bytes) * 3u / 4u, span - off));
}

Z2bSplit split_fail(cudaError_t err, const char* what, uint32_t N, uint32_t K, uint32_t m) {
    latch_launch_error(err != cudaSuccess ? err : cudaErrorInvalidValue);
    std::fprintf(stderr, "[z2b] decode GEMV not launched: %s (N=%u K=%u M=%u, %s)\n", what, N, K, m,
                 cudaGetErrorString(err));
    return Z2bSplit::kFailed;
}

// ============================================================================
// Direct-to-wire RDMA quarter-staging Z2B GEMV (M = 1..16, single segment).
// Uses the exact Z2B lane decode, WK = 4 split-K slices, m16n8k32 MMA order,
// and SMEM reduction order of launch_z2b_mxfp8_gemv_multi (0-ULP bit-identical),
// writing BF16 outputs directly into rdma.stage_buf and firing the quarter
// fence_sys() + atomicAdd + st.release.sys.global.u64 doorbell epilogue.
// ============================================================================
constexpr uint32_t kZ2bRdmaFullMask = 0xFFFFFFFFu;
constexpr uint32_t kZ2bRdmaRW       = kimi_z2b::Z2B_RING_WORDS;
constexpr uint32_t kZ2bRdmaWW       = kimi_z2b::Z2B_WIN_WORDS;
constexpr uint32_t kZ2bRdmaNWin     = kimi_z2b::Z2B_RING_WINDOWS;
constexpr uint32_t kZ2bRdmaWBits    = kimi_z2b::Z2B_WIN_BITS;
constexpr uint32_t kZ2bRdmaKU       = kimi_z2b::Z2B_BATCH;
constexpr uint32_t kZ2bRdmaPW       = kimi_z2b::Z2B_PANEL_WORDS;
constexpr uint32_t kZ2bRdmaNoSkip   = 0xFFFFFFFFu;

__device__ __forceinline__ uint2 z2b_rdma_ld_v2(const void* p, uint64_t pol) {
    uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(pol));
#else
    v = *reinterpret_cast<const uint2*>(p);
#endif
    return v;
}

__device__ __forceinline__ uint32_t z2b_rdma_ld_u32(const void* p, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(pol));
#else
    v = *reinterpret_cast<const uint32_t*>(p);
#endif
    return v;
}

template <bool REG>
struct Z2bRdmaEsc {
    uint32_t*       sm;
    const uint32_t* g;
    uint32_t        n, win;
    uint32_t        pf0, pf1;

    __device__ __forceinline__ uint32_t fetch(uint32_t w, uint32_t lane, uint64_t pol) const {
        const uint32_t idx = w * kZ2bRdmaWW + lane;
        return (idx < n) ? z2b_rdma_ld_u32(g + idx, pol) : 0u;
    }

    __device__ __forceinline__ void begin(uint32_t* ring, const uint32_t* words, uint32_t b0, uint32_t b1,
                                          uint32_t lane, uint64_t pol) {
        sm = ring;
        g = words + b0;
        n = b1 - b0;
        win = 0u;
        uint32_t w0[kZ2bRdmaNWin];
#pragma unroll
        for (uint32_t w = 0u; w < kZ2bRdmaNWin; w++) w0[w] = fetch(w, lane, pol);
        pf0 = fetch(kZ2bRdmaNWin, lane, pol);
        pf1 = fetch(kZ2bRdmaNWin + 1u, lane, pol);
#pragma unroll
        for (uint32_t w = 0u; w < kZ2bRdmaNWin; w++) sm[w * kZ2bRdmaWW + lane] = w0[w];
        __syncwarp();
    }

    __device__ __forceinline__ void bits64(uint32_t pos, uint32_t& lo, uint32_t& hi) const {
        kimi_z2b::z2b_ring_bits64(sm, pos, lo, hi);
    }

    __device__ __forceinline__ void advance(uint32_t cur, uint32_t lane, uint64_t pol) {
        if (cur / kZ2bRdmaWBits <= win) return;
        __syncwarp();
        do {
            sm[(win & (kZ2bRdmaNWin - 1u)) * kZ2bRdmaWW + lane] = pf0;
            pf0 = pf1;
            pf1 = fetch(win + kZ2bRdmaNWin + 2u, lane, pol);
            win++;
        } while (cur / kZ2bRdmaWBits > win);
        __syncwarp();
    }
};

template <>
struct Z2bRdmaEsc<true> {
    uint32_t r0, r1;

    __device__ __forceinline__ void begin(uint32_t*, const uint32_t* words, uint32_t b0, uint32_t b1,
                                          uint32_t lane, uint64_t pol) {
        const uint32_t* g = words + b0;
        const uint32_t n = b1 - b0;
        r0 = (lane < n) ? z2b_rdma_ld_u32(g + lane, pol) : 0u;
        r1 = (lane + 32u < n) ? z2b_rdma_ld_u32(g + lane + 32u, pol) : 0u;
    }

    __device__ __forceinline__ void bits64(uint32_t pos, uint32_t& lo, uint32_t& hi) const {
        const uint32_t q = pos >> 5;
        uint32_t w[3];
#pragma unroll
        for (uint32_t j = 0u; j < 3u; j++) {
            const uint32_t k = q + j;
            const uint32_t a = __shfl_sync(kZ2bRdmaFullMask, r0, int(k & 31u));
            const uint32_t b = __shfl_sync(kZ2bRdmaFullMask, r1, int(k & 31u));
            w[j] = (k & 32u) ? b : a;
        }
        lo = kimi_z2b::z2b_funnel_r(w[0], w[1], pos & 31u);
        hi = kimi_z2b::z2b_funnel_r(w[1], w[2], pos & 31u);
    }

    __device__ __forceinline__ void advance(uint32_t, uint32_t, uint64_t) {}
};

__device__ __forceinline__ uint32_t z2b_rdma_warp_excl_count(uint32_t v, uint32_t lt_mask, uint32_t& total) {
    uint32_t ex = 0u, tot = 0u;
#pragma unroll
    for (uint32_t b = 0u; b < 5u; b++) {
        const uint32_t m = __ballot_sync(kZ2bRdmaFullMask, (v >> b) & 1u);
        ex += uint32_t(__popc(m & lt_mask)) << b;
        tot += uint32_t(__popc(m)) << b;
    }
    total = tot;
    return ex;
}

template <bool REG>
__device__ __forceinline__ void z2b_rdma_decode_batch(Z2bRdmaEsc<REG>& es, uint32_t& cur,
                                                      const uint2 (&x)[kZ2bRdmaKU],
                                                      const uint32_t (&cc)[kZ2bRdmaKU], uint32_t p, uint32_t pend,
                                                      uint32_t pskip, uint32_t skip_bits, uint32_t t0, uint32_t lane,
                                                      uint64_t pol, kimi_z2b::Z2bWords4 (&w)[kZ2bRdmaKU]) {
    const uint32_t lt = (1u << lane) - 1u;
    uint32_t pos[kZ2bRdmaKU];
#pragma unroll
    for (uint32_t u = 0u; u < kZ2bRdmaKU; u++) {
        uint32_t tot;
        const uint32_t pre = z2b_rdma_warp_excl_count((p + u < pend) ? kimi_z2b::z2b_esc_count(cc[u]) : 0u, lt, tot);
        if (p + u == pskip) cur = skip_bits;
        pos[u] = cur + 4u * pre;
        cur += 4u * tot;
    }
#pragma unroll
    for (uint32_t u = 0u; u < kZ2bRdmaKU; u++) {
        if (p + u < pend) {
            uint32_t lo, hi;
            es.bits64(pos[u], lo, hi);
            w[u] = kimi_z2b::z2b_lane_decode(x[u].x, x[u].y, cc[u], lo, hi, t0);
        }
    }
    es.advance(cur, lane, pol);
}

__device__ __forceinline__ bool z2b_rdma_boot_weft(const Z2bView& v) {
#if KIMI_AST_WEFT
    return v.weft != 0u;
#else
    (void)v;
    return false;
#endif
}

__device__ __forceinline__ kimi_z2b::Z2bWords4 z2b_rdma_original_lane(kimi_z2b::Z2bWords4 w, uint32_t lane) {
    const bool hi = (lane & 2u) != 0u;
    const uint32_t a = __shfl_xor_sync(kZ2bRdmaFullMask, hi ? w.x : w.z, 2);
    const uint32_t b = __shfl_xor_sync(kZ2bRdmaFullMask, hi ? w.y : w.w, 2);
    if (hi) {
        w.x = a;
        w.y = b;
    } else {
        w.z = a;
        w.w = b;
    }
    return w;
}

__device__ __forceinline__ void z2b_rdma_load_planes(const uint32_t* pan, uint32_t p, uint32_t pend, uint32_t lane,
                                                     uint64_t pol, uint2 (&x)[kZ2bRdmaKU],
                                                     uint32_t (&cc)[kZ2bRdmaKU], bool woven) {
#pragma unroll
    for (uint32_t u = 0u; u < kZ2bRdmaKU; u++) {
        x[u] = make_uint2(0u, 0u);
        cc[u] = 0u;
        if (p + u < pend) {
            if (woven) {
                const uint32_t pp = p + u;
                const uint32_t* pair = pan + size_t(pp & ~1u) * kZ2bRdmaPW;
                x[u] = z2b_rdma_ld_v2(pair + 4u * lane + 2u * (pp & 1u), pol);
                cc[u] = z2b_rdma_ld_u32(pair + 128u + 2u * lane + (pp & 1u), pol);
            } else {
                const uint32_t* rec = pan + size_t(p + u) * kZ2bRdmaPW;
                x[u] = z2b_rdma_ld_v2(rec + 2u * lane, pol);
                cc[u] = z2b_rdma_ld_u32(rec + kimi_z2b::Z2B_P1_WORD + lane, pol);
            }
        }
    }
}

struct Z2bRdmaMma {
    const uint8_t* arow0;
    const uint8_t* arow1;
    const uint8_t* srowa;
    const uint8_t* srow;
    uint32_t       sbase;
    uint32_t       t;
    bool           live0, live1, slive, sc4;

    __device__ __forceinline__ void panel(float (&c)[4], const kimi_z2b::Z2bWords4& w, uint32_t p) const {
        const uint32_t kb0 = 2u * p;
        const uint32_t kb1 = kb0 + 1u;
        const uint2 a0_0 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb0 * 32u)) : make_uint2(0u, 0u);
        const uint2 a0_1 = live0 ? __ldg(reinterpret_cast<const uint2*>(arow0 + kb1 * 32u)) : make_uint2(0u, 0u);
        const uint2 a1_0 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb0 * 32u)) : make_uint2(0u, 0u);
        const uint2 a1_1 = live1 ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb1 * 32u)) : make_uint2(0u, 0u);
        const uint32_t sfap = slive ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srowa + kb0))) : 0x7F7Fu;
        const uint32_t sfa0 = sfap & 0xFFu;
        const uint32_t sfa1 = sfap >> 8u;
        uint32_t sfb0, sfb1;
        if (sc4) {
            const uint32_t d = __ldg(srow + p);
            sfb0 = sbase + (d & 15u);
            sfb1 = sbase + (d >> 4u);
        } else {
            const uint32_t sfbp = uint32_t(__ldg(reinterpret_cast<const uint16_t*>(srow + kb0)));
            sfb0 = sfbp & 0xFFu;
            sfb1 = sfbp >> 8u;
        }
        const bool lo = (t < 2u);
        const uint32_t s0 = lo ? w.z : w.x;
        const uint32_t s1 = lo ? w.w : w.y;
        const uint32_t q0 = __shfl_xor_sync(kZ2bRdmaFullMask, s0, 2);
        const uint32_t q1 = __shfl_xor_sync(kZ2bRdmaFullMask, s1, 2);
        mma_mxfp8_m16n8k32(c, a0_0.x, a1_0.x, a0_0.y, a1_0.y, lo ? w.x : q0, lo ? w.y : q1, sfa0, sfb0);
        mma_mxfp8_m16n8k32(c, a0_1.x, a1_1.x, a0_1.y, a1_1.y, lo ? q0 : w.z, lo ? q1 : w.w, sfa1, sfb1);
    }
};

struct Z2bRdmaWalk {
    bool            woven;
    const uint32_t* pan;
    const uint32_t* esc;
    const uint32_t* boff;
    uint32_t*       ring;
    uint32_t        pa, pb, pskip, g0, g1;
    uint32_t        t0, lane;
    uint64_t        pol;

    template <bool REG, bool STAGE>
    __device__ __forceinline__ void run(const Z2bRdmaMma& mm, float (&c)[4], uint4* stage) const {
        if (pa >= pb) {
            if constexpr (!STAGE) pdl_wait();
            return;
        }
        uint2 xa[kZ2bRdmaKU], xb[kZ2bRdmaKU];
        uint32_t ca[kZ2bRdmaKU], cb[kZ2bRdmaKU];
        z2b_rdma_load_planes(pan, pa, pb, lane, pol, xa, ca, woven);
        z2b_rdma_load_planes(pan, pa + kZ2bRdmaKU, pb, lane, pol, xb, cb, woven);
        const uint32_t b0 = __ldg(boff + g0), b1 = __ldg(boff + g1);
        const uint32_t skip_bits = (pskip != kZ2bRdmaNoSkip) ? 32u * (__ldg(boff + g0 + 1u) - b0) : 0u;
        Z2bRdmaEsc<REG> es;
        es.begin(ring, esc, b0, b1, lane, pol);
        if constexpr (!STAGE) pdl_wait();
        uint32_t cur = 0u;
        auto batch = [&](const uint2 (&x)[kZ2bRdmaKU], const uint32_t (&cc)[kZ2bRdmaKU], uint32_t p) {
            kimi_z2b::Z2bWords4 w[kZ2bRdmaKU];
            z2b_rdma_decode_batch<REG>(es, cur, x, cc, p, pb, pskip, skip_bits, t0, lane, pol, w);
            if (woven) {
#pragma unroll
                for (uint32_t j = 0u; j < kZ2bRdmaKU; j++) {
                    if (p + j < pb) w[j] = z2b_rdma_original_lane(w[j], lane);
                }
            }
#pragma unroll
            for (uint32_t u = 0u; u < kZ2bRdmaKU; u++) {
                if (p + u >= pb) break;
                if constexpr (STAGE) {
                    stage[size_t(p + u - pa) * 32u + lane] = make_uint4(w[u].x, w[u].y, w[u].z, w[u].w);
                } else {
                    mm.panel(c, w[u], p + u);
                }
            }
        };
        for (uint32_t p = pa; p < pb; p += 2u * kZ2bRdmaKU) {
            batch(xa, ca, p);
            if (p + 2u * kZ2bRdmaKU < pb) z2b_rdma_load_planes(pan, p + 2u * kZ2bRdmaKU, pb, lane, pol, xa, ca, woven);
            if (p + kZ2bRdmaKU < pb) batch(xb, cb, p + kZ2bRdmaKU);
            if (p + 3u * kZ2bRdmaKU < pb) z2b_rdma_load_planes(pan, p + 3u * kZ2bRdmaKU, pb, lane, pol, xb, cb, woven);
        }
    }
};

__device__ __forceinline__ void z2b_rdma_mma_staged(const Z2bRdmaMma& mm, float (&c)[4], const uint4* stage,
                                                    uint32_t pa, uint32_t pb, uint32_t lane) {
#pragma unroll 2
    for (uint32_t p = pa; p < pb; p++) {
        const uint4 v = stage[size_t(p - pa) * 32u + lane];
        mm.panel(c, kimi_z2b::Z2bWords4{v.x, v.y, v.z, v.w}, p);
    }
}

template <int WN, int KS, bool REG, int OCC>
__global__ __launch_bounds__(WN * KS * 32, OCC)
void kimi_z2b_gemv_rdma_stage_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Z2bView w,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    RdmaQuarterHook rdma)
{
    static_assert(KS == 4 || KS == 8, "KS is 4 or 8");
    constexpr int WK = 4;
    constexpr int ROWS_CTA = WN * 8;
    constexpr uint32_t NRING = REG ? 1u : uint32_t(WN * KS);

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;

    __shared__ float sm_red[WK][16][ROWS_CTA + 4];
    __shared__ uint32_t sm_ring[NRING][REG ? 1u : kZ2bRdmaRW];
    extern __shared__ uint4 sm_stage[];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t wi_k = warp / WN;
    const uint32_t slice = (KS == 8) ? (wi_k >> 1u) : wi_k;
    const uint32_t half = (KS == 8) ? (wi_k & 1u) : 0u;

    const uint32_t N = w.N;
    const uint32_t n_cta = blockIdx.x * ROWS_CTA;
    if (n_cta >= N) return;

    const uint32_t n0 = n_cta + wi_n * 8u;
    const uint32_t nr = (n0 < N) ? n0 : 0u;
    const uint32_t r8 = nr >> 3u;
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    uint32_t s0, s1;
    kimi_z2b::z2b_slice_panels(P, slice, s0, s1);
    const uint32_t mid = kimi_z2b::z2b_half_mid(s0, s1);

    Z2bRdmaMma mm;
    const uint32_t srow_n = min(nr + g, N - 1u);
    mm.sc4 = (w.scale4 != 0u);
    mm.srow = w.scale + uint64_t(srow_n) * (mm.sc4 ? P : KB);
    mm.sbase = mm.sc4 ? uint32_t(__ldg(w.rbase + srow_n)) : 0u;
    const uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    mm.t = t;
    mm.live0 = (g < M);
    mm.live1 = (g + 8u < M);
    const bool odd = (lane & 1u) != 0u;
    mm.arow0 = xq + uint64_t(mm.live0 ? g : 0u) * K + off;
    mm.arow1 = xq + uint64_t(mm.live1 ? (g + 8u) : 0u) * K + off;
    mm.srowa = xs + uint64_t(odd ? (mm.live1 ? g + 8u : 0u) : (mm.live0 ? g : 0u)) * KB;
    mm.slive = odd ? mm.live1 : mm.live0;

    Z2bRdmaWalk wk;
    wk.woven = z2b_rdma_boot_weft(w);
    wk.pan = w.panels + size_t(r8) * P * kZ2bRdmaPW;
    wk.esc = w.esc;
    wk.boff = w.b;
    wk.ring = sm_ring[REG ? 0u : warp];
    wk.t0 = w.t0;
    wk.lane = lane;
    wk.pol = l2_evict_first_policy();
    const uint32_t gs = r8 * kimi_z2b::Z2B_GPR + 2u * slice;
    uint4* stage = sm_stage + size_t(wi_n * WK + slice) * kimi_z2b::z2b_stage_panels(P) * 32u;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (KS == 4) {
        wk.pa = s0; wk.pb = s1; wk.pskip = mid; wk.g0 = gs; wk.g1 = gs + 2u;
        wk.template run<REG, false>(mm, c, stage);
    } else if (half == 0u) {
        wk.pa = s0; wk.pb = mid; wk.pskip = kZ2bRdmaNoSkip; wk.g0 = gs; wk.g1 = gs + 1u;
        wk.template run<REG, false>(mm, c, stage);
    } else {
        wk.pa = mid; wk.pb = s1; wk.pskip = kZ2bRdmaNoSkip; wk.g0 = gs + 1u; wk.g1 = gs + 2u;
        wk.template run<REG, true>(mm, c, stage);
    }
    if constexpr (KS == 8) {
        if (half != 0u) pdl_wait();
        __syncthreads();
        if (half == 0u) z2b_rdma_mma_staged(mm, c, stage, mid, s1, lane);
    }

    const uint32_t col_base = wi_n * 8u + 2u * t;
    if (half == 0u) {
        if (mm.live0) {
            sm_red[slice][g][col_base]           = c[0];
            sm_red[slice][g][col_base + 1u]      = c[1];
        }
        if (mm.live1) {
            sm_red[slice][g + 8u][col_base]      = c[2];
            sm_red[slice][g + 8u][col_base + 1u] = c[3];
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    const uint32_t total_out = M * ROWS_CTA;
    __nv_bfloat16* dst = rdma.stage_buf;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        const uint32_t r = idx / ROWS_CTA;
        const uint32_t lc = idx - r * ROWS_CTA;
        const uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
            dst[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
        }
    }
    rdma_quarter_epilogue_commit<uint32_t(ROWS_CTA)>(rdma, 1u, N, n_cta);
}

template <int WN, int KS, bool REG, int OCC>
cudaError_t launch_z2b_rdma_chunk(const uint8_t* xq, const uint8_t* xs, const Z2bView& w, uint32_t K,
                                  const KimiStepState* d_state, uint32_t explicit_m, const RdmaQuarterHook& rh,
                                  cudaStream_t stream) {
    constexpr uint32_t ROWS_CTA = uint32_t(WN * 8);
    const uint32_t grid = (w.N + ROWS_CTA - 1u) / ROWS_CTA;
    const size_t smem = (KS == 8) ? (size_t(WN) * 4u * kimi_z2b::z2b_stage_panels(K >> 6u) * 32u * sizeof(uint4)) : 0u;
    return launch_pdl(dim3(grid), dim3(WN * KS * 32u), smem, stream,
                      kimi_z2b_gemv_rdma_stage_kernel<WN, KS, REG, OCC>,
                      xq, xs, w, K, d_state, explicit_m, rh);
}

cudaError_t launch_z2b_rdma_stage(const uint8_t* xq, const uint8_t* xs, const Z2bView& w, uint32_t K,
                                  const KimiStepState* d_state, uint32_t explicit_m, const RdmaQuarterHook& rh,
                                  cudaStream_t stream) {
    auto mis = [](const void* p, uintptr_t m) { return (reinterpret_cast<uintptr_t>(p) & m) != 0u; };
    if (!xq || !xs || !kimi_z2b::z2b_shape_ok(w.N, K) || w.K != K || !w.panels || !w.esc || !w.b || !w.scale ||
        (!w.rbase && w.scale4) || mis(xq, 7u) || mis(xs, 1u) || mis(w.panels, 7u) || mis(w.esc, 3u) ||
        mis(w.b, 3u) || mis(w.scale, 1u) || (!d_state && (explicit_m == 0u || explicit_m > KIMI_MAX_DECODE_M)) ||
        (d_state && explicit_m > KIMI_MAX_DECODE_M) || !rdma_quarter_validate(rh, w.N, 8u)) {
        return cudaErrorInvalidValue;
    }
    const Z2bSeg tmp{w, rh.stage_buf};
    Z2bGemvPlan pl = z2b_gemv_plan(&tmp, 1u, K);
    // Guarantee ROWS_CTA (= pl.wn * 8) divides q_cols = N / KIMI_RDMA_QUARTERS evenly when quarter
    // counters are active (e.g. TP6 w_up_proj N = 1184 has q_cols = 296 = 37 * 8, not divisible by 16).
    if (pl.wn == 2u && rh.quarter_counters && (w.N % (KIMI_RDMA_QUARTERS * 16u)) != 0u) {
        pl.wn = 1u;
        pl.ks = 4u;
        pl.reg = (w.max_slice_words <= kimi_z2b::Z2B_REG_WORDS);
    }
    if (pl.ks == 8u) {
        return pl.reg ? launch_z2b_rdma_chunk<1, 8, true, 2>(xq, xs, w, K, d_state, explicit_m, rh, stream)
                      : launch_z2b_rdma_chunk<1, 8, false, 2>(xq, xs, w, K, d_state, explicit_m, rh, stream);
    }
    if (pl.wn == 1u) {
        return pl.reg ? launch_z2b_rdma_chunk<1, 4, true, 4>(xq, xs, w, K, d_state, explicit_m, rh, stream)
                      : launch_z2b_rdma_chunk<1, 4, false, 4>(xq, xs, w, K, d_state, explicit_m, rh, stream);
    }
    return pl.reg ? launch_z2b_rdma_chunk<2, 4, true, 2>(xq, xs, w, K, d_state, explicit_m, rh, stream)
                  : launch_z2b_rdma_chunk<2, 4, false, 2>(xq, xs, w, K, d_state, explicit_m, rh, stream);
}

// Up to 16 rows (or d_state-driven rows), or explicit 17..64 rows (wide verification, multi-tile kernel): every
// row gets exactly the MXFP8 kernel's result.
cudaError_t launch_z2b_rows(const uint8_t* xq, const uint8_t* xs, const Z2bSeg* zs, uint32_t nz, uint32_t K,
                            const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    if (!launch_z2b_mxfp8_gemv_multi(xq, xs, zs, nz, K, d_state, explicit_m, stream)) return cudaErrorInvalidValue;
    return cudaGetLastError();
}

Z2bSplit split_gemv_impl(const uint8_t* xq, const uint8_t* xs, const Fp8Seg* segs, uint32_t num_segs, uint32_t K,
                         const KimiStepState* d_state, uint32_t explicit_m, const RdmaQuarterHook* rdma,
                         cudaStream_t stream) {
    Z2bSeg zs[kMaxSplitSegs];
    Fp8Seg f8[kMaxSplitSegs];
    uint32_t nz = 0u, n8 = 0u;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (reg.entries.empty()) return Z2bSplit::kNotZ2b;
        for (uint32_t i = 0u; i < num_segs; i++) {
            Z2bView v{};
            const int kind = resolve_locked(reg, segs[i].w, segs[i].s, segs[i].N, K, &v);
            if (kind < 0) return split_fail(cudaErrorInvalidValue, "misaligned Z2B key", segs[i].N, K, explicit_m);
            if (kind > 0 && num_segs > kMaxSplitSegs) {
                return split_fail(cudaErrorInvalidValue, "too many segments", segs[i].N, K, explicit_m);
            }
            if (num_segs > kMaxSplitSegs) continue;
            if (kind > 0) zs[nz++] = Z2bSeg{v, segs[i].out};
            else          f8[n8++] = segs[i];
        }
    }
    if (nz == 0u) return Z2bSplit::kNotZ2b;
    if (rdma_quarter_active(rdma, num_segs, d_state, explicit_m)) {
        const cudaError_t err = launch_z2b_rdma_stage(xq, xs, zs[0].w, K, d_state, explicit_m, *rdma, stream);
        if (err != cudaSuccess) {
            return split_fail(err, "Z2B RDMA direct-stage launch failed", zs[0].w.N, K, explicit_m);
        }
        return Z2bSplit::kLaunched;
    }
    // Unsupported M (> 16) with rdma->stage_buf falls back to non-staged wide output, matching MXFP8 reference.
    if (rdma && rdma->stage_buf && num_segs == 1u && !d_state && explicit_m > KIMI_MAX_DECODE_M && !zs[0].out) {
        return split_fail(cudaErrorInvalidValue, "wide decode (M > 16) requires non-null output buffer",
                          zs[0].w.N, K, explicit_m);
    }
    const cudaError_t err = launch_z2b_rows(xq, xs, zs, nz, K, d_state, explicit_m, stream);
    if (err != cudaSuccess) return split_fail(err, "Z2B GEMV launch failed", zs[0].w.N, K, explicit_m);
    // Any MXFP8 remainder only occurs when num_segs > 1u (where RDMA quarter staging is inactive).
    if (n8 > 0u && !launch_mxfp8_gemv_multi(xq, xs, f8, n8, K, d_state, explicit_m, nullptr, stream, false)) {
        return split_fail(cudaErrorInvalidValue, "MXFP8 remainder launch failed", f8[0].N, K, explicit_m);
    }
    return Z2bSplit::kLaunched;
}

// Fused prefill GEMM below kFusedGemmMaxM rows: the weights are read once, compressed, and decoded into SMEM. At
// 256 rows and above the prefill paths repack (repack_v7_impl) or fall back to the scratch decode.
Z2bSplit prefill_gemm_impl(const uint8_t* xq, const uint8_t* xs, const L1GemmTarget* t, uint32_t count, uint32_t M,
                           uint32_t K, cudaStream_t stream) {
    if (M == 0u || M >= kFusedGemmMaxM || count == 0u || count > kZ2bGemmMaxSegs || !t) return Z2bSplit::kNotZ2b;
    // The fused GEMM reads each activation scale pair as one uint16; byte-aligned scales keep the caller's
    // scratch-decode path (its previous behavior) instead of failing.
    if ((reinterpret_cast<uintptr_t>(xs) & 1u) != 0u) return Z2bSplit::kNotZ2b;
    Z2bGemmSeg zs[kZ2bGemmMaxSegs];
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (reg.entries.empty()) return Z2bSplit::kNotZ2b;
        for (uint32_t i = 0u; i < count; i++) {
            const int kind = resolve_locked(reg, t[i].w, t[i].s, t[i].rows, K, &zs[i].w);
            if (kind == 0) return Z2bSplit::kNotZ2b;  // MXFP8 (or mixed): the caller's path handles every target
            if (kind < 0) {
                latch_launch_error(cudaErrorInvalidValue);
                std::fprintf(stderr, "[z2b] prefill GEMM: misaligned Z2B key w=%p rows=%u K=%u\n",
                             static_cast<const void*>(t[i].w), t[i].rows, K);
                return Z2bSplit::kFailed;
            }
            zs[i].out = t[i].out;
            zs[i].ld = t[i].ld;
        }
    }
    if (!launch_z2b_mxfp8_prefill_gemm(xq, xs, zs, count, M, K, stream)) {
        latch_launch_error(cudaErrorInvalidValue);
        return Z2bSplit::kFailed;
    }
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
        latch_launch_error(err);
        return Z2bSplit::kFailed;
    }
    return Z2bSplit::kLaunched;
}

int repack_v7_impl(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, uint2* d_w, uint16_t* d_s,
                   cudaStream_t stream) {
    Z2bView v{};
    int kind;
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        kind = resolve_locked(reg, w, s, rows, K, &v);
    }
    if (kind == 0) return 0;
    if (kind < 0) {
        latch_launch_error(cudaErrorInvalidValue);
        std::fprintf(stderr, "[z2b] repack: misaligned Z2B key w=%p rows=%u K=%u\n", static_cast<const void*>(w), rows,
                     K);
        return -1;
    }
    if (!launch_z2b_mxfp8_decode_v7(v, d_w, d_s, stream)) {  // rejects a destination that is not 16 B aligned
        latch_launch_error(cudaErrorInvalidValue);
        return -1;
    }
    if (const cudaError_t err = cudaPeekAtLastError(); err != cudaSuccess) {
        latch_launch_error(err);
        return -1;
    }
    return 1;
}

void install_hooks() {
    Z2bHooks& h = z2b_hooks();
    h.materialize.store(&materialize_impl, std::memory_order_release);
    h.split_gemv.store(&split_gemv_impl, std::memory_order_release);
    h.prefetch.store(&prefetch_impl, std::memory_order_release);
    h.prefill_gemm.store(&prefill_gemm_impl, std::memory_order_release);
    h.repack_v7.store(&repack_v7_impl, std::memory_order_release);
}

void clear_hooks() {
    Z2bHooks& h = z2b_hooks();
    h.repack_v7.store(nullptr, std::memory_order_release);
    h.prefill_gemm.store(nullptr, std::memory_order_release);
    h.prefetch.store(nullptr, std::memory_order_release);
    h.split_gemv.store(nullptr, std::memory_order_release);
    h.materialize.store(nullptr, std::memory_order_release);
}

// Byte-exact comparison of n bytes; a and b are 16 B aligned and n % 16 == 0 on the vector path.
__global__ __launch_bounds__(256)
void z2b_cmp_u4_kernel(const uint4* __restrict__ a, const uint4* __restrict__ b, uint64_t n4, uint32_t* bad) {
    uint32_t diff = 0u;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint4 x = a[i], y = b[i];
        diff |= (x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w);
    }
    if (diff) atomicOr(bad, 1u);
}

__global__ __launch_bounds__(256)
void z2b_cmp_u8_kernel(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, uint64_t n, uint32_t* bad) {
    uint32_t diff = 0u;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        diff |= uint32_t(a[i] ^ b[i]);
    }
    if (diff) atomicOr(bad, 1u);
}

bool launch_cmp(const uint8_t* a, const uint8_t* b, uint64_t n, uint32_t* bad, cudaStream_t st) {
    if (n == 0u) return true;
    const bool vec = ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | n) & 15u) == 0u;
    const uint64_t items = vec ? n / 16u : n;
    const uint32_t grid = uint32_t(std::min<uint64_t>((items + 255u) / 256u, 1024u));
    if (vec) {
        z2b_cmp_u4_kernel<<<grid, 256, 0, st>>>(reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b),
                                                items, bad);
    } else {
        z2b_cmp_u8_kernel<<<grid, 256, 0, st>>>(a, b, n, bad);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

// ============================================================================
// Public API
// ============================================================================
bool z2b_active() {
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    return reg.owner != nullptr;
}

int z2b_resolve(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, Z2bView* out) {
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    return resolve_locked(reg, w, s, rows, K, out);
}

size_t z2b_l1_decode_bytes(const uint8_t* const* w, const uint8_t* const* s, const uint32_t* rows, uint32_t count,
                           uint32_t K) {
    if (count == 0u) return 0u;
    if (!w || !s || !rows) return kZ2bDecodeBytesInvalid;
    Registry& reg = registry();
    std::shared_lock<std::shared_mutex> lk(reg.mu);
    uint64_t need = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        Z2bView v{};
        const int kind = resolve_locked(reg, w[i], s[i], rows[i], K, &v);
        if (kind == 0) continue;                       // plain MXFP8: nothing to decode
        if (kind < 0) return kZ2bDecodeBytesInvalid;   // misaligned / mismatched key: never size from caller dims
        // Size from the registry's validated view (N rows of K), 64-bit and overflow-checked.
        if (!kimi_z2b::z2b_shape_ok(v.N, v.K)) return kZ2bDecodeBytesInvalid;
        const uint64_t tiles = uint64_t(v.N) * uint64_t(v.K);  // < 2^64: both factors are 32-bit
        const uint64_t bytes = align256(size_t(tiles)) + align256(size_t(tiles >> 5u));
        if (bytes < tiles || need > UINT64_MAX - bytes) return kZ2bDecodeBytesInvalid;
        need += bytes;
    }
    return (need >= uint64_t(kZ2bDecodeBytesInvalid)) ? kZ2bDecodeBytesInvalid : size_t(need);
}

bool z2b_claim(const void* owner) {
    if (!owner) return false;
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (reg.owner && reg.owner != owner) {
        std::fprintf(stderr, "[z2b] another engine owns the Z2B registry in this process; keeping MXFP8 weights\n");
        return false;
    }
    reg.owner = owner;
    install_hooks();
    return true;
}

bool z2b_register(const void* owner, const uint8_t* key_w, const uint8_t* key_s, const Z2bView& v) {
    if (!owner || !key_w || !key_s || !v.panels || !v.esc || !v.b || !v.scale || (v.scale4 && !v.rbase) ||
        !kimi_z2b::z2b_shape_ok(v.N, v.K)) {
        return false;
    }
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (reg.owner != owner) return false;
    auto& r = reg.entries;
    const uintptr_t kw = reinterpret_cast<uintptr_t>(key_w);
    const uint64_t span = uint64_t(v.N) * v.K;
    for (const auto& e : r) {
        if (kw < e.kw + uint64_t(e.v.N) * e.v.K && e.kw < kw + span) return false;  // overlapping keys
    }
    const Entry entry{kw, reinterpret_cast<uintptr_t>(key_s), v};
    r.insert(std::upper_bound(r.begin(), r.end(), kw, [](uintptr_t x, const Entry& e) { return x < e.kw; }),
             entry);  // may throw bad_alloc before anything changed; callers treat that as a failed boot
    return true;
}

uint8_t* z2b_scratch(const void* owner, cudaStream_t stream, size_t bytes) {
    {
        Registry& reg = registry();
        std::shared_lock<std::shared_mutex> lk(reg.mu);
        if (!owner || reg.owner != owner) return nullptr;
    }
    return scratch_for_stream(stream, bytes);
}

bool z2b_reserve_scratch(const void* owner, cudaStream_t stream, size_t bytes) {
    return z2b_scratch(owner, stream, bytes) != nullptr;
}

void z2b_unregister_all(const void* owner) {
    Registry& reg = registry();
    std::unique_lock<std::shared_mutex> lk(reg.mu);
    if (!owner || reg.owner != owner) return;  // never tear down another engine's registry
    clear_hooks();
    reg.entries.clear();
    reg.entries.shrink_to_fit();
    reg.owner = nullptr;
    std::lock_guard<std::mutex> slk(scratch_mutex());
    if (!scratches().empty()) cudaDeviceSynchronize();  // queued decodes / consumers may still use the scratch
    for (auto& sc : scratches()) {
        if (sc.ptr) cudaFree(sc.ptr);
    }
    scratches().clear();
}

bool launch_z2b_verify_l1(const Z2bView& v, const uint8_t* raw_w, const uint8_t* raw_s, uint8_t* scratch,
                          size_t scratch_bytes, uint32_t* d_bad, cudaStream_t stream) {
    if (!raw_w || !raw_s || !scratch || !d_bad || !kimi_z2b::z2b_shape_ok(v.N, v.K)) return false;
    const uint32_t K = v.K;
    uint32_t chunk = uint32_t(std::min<uint64_t>(v.N, scratch_bytes / (uint64_t(K) + (K >> 5u) + 512u))) & ~7u;
    if (chunk == 0u) return false;
    while (chunk > 8u && l1_copy_bytes(chunk, K) > scratch_bytes) chunk -= 8u;
    if (l1_copy_bytes(chunk, K) > scratch_bytes) return false;
    for (uint32_t r0 = 0u; r0 < v.N; r0 += chunk) {
        const uint32_t rows = std::min(chunk, v.N - r0);
        uint8_t* wd = scratch;
        uint8_t* sd = scratch + align256(size_t(rows) * K);
        if (!launch_z2b_mxfp8_decode_l1(kimi_z2b::z2b_subview(v, r0, rows), wd, sd, stream) ||
            cudaGetLastError() != cudaSuccess ||
            !launch_cmp(wd, raw_w + uint64_t(r0) * K, uint64_t(rows) * K, d_bad, stream) ||
            !launch_cmp(sd, raw_s + uint64_t(r0) * (K >> 5u), uint64_t(rows) * (K >> 5u), d_bad, stream)) {
            return false;
        }
    }
    return true;
}

}  // namespace kimi
