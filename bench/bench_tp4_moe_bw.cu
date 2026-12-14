// bench_tp4_moe_bw.cu — Fable #1 Diagnostic Microbench for GB10 TP4 MoE & Shared-K2 Effective Bandwidth
//
// Isolates why TP4 MoE runs at ~175.8 GB/s vs ~236 GB/s dense on GB10:
//   (a) Contiguous cudaMalloc slab (1 allocation, 256 experts = 398.5 MiB, L2-cold)
//   (b) Monolithic VMM HOST_NUMA slab (1 CUmemGenericAllocationHandle, 2 MiB gran)
//   (c) Scattered VMM HOST_NUMA slabs (64 separate 2 MiB-aligned handles, identical to tp4_rt!)
// Measures exact production kernels:
//   - kimi_moe_tp4_k1p5_fc1_3c_kernel (via launch_moe_tp6_k1p5_fc1_fused under -DKIMI_TP4=1)
//   - kimi_moe_tp4_k1p5_down_6k_kernel (via launch_moe_tp6_k1p5_down_quadob under -DKIMI_TP4=1)
//   - launch_shared_k2_mlp (TP4 FFN=1536, 8.31 MB / 33.03M params per layer, 32 layers = 266 MiB L2-cold)
//   - Pure vectorized uint4 read-only stream baseline on the exact same memory layouts!

#include "../include/kimi_fast.h"
#include "../include/kimi_kernels.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if !defined(KIMI_TP4) || !KIMI_TP4
#error "bench_tp4_moe_bw.cu must be compiled with -DKIMI_TP4=1"
#endif

namespace {

#define CK_RT(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA RT error %d (%s) at %s:%d\n", int(_e), cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

#define CK_DRV(x) do { \
    CUresult _r = (x); \
    if (_r != CUDA_SUCCESS) { \
        const char* _s = nullptr; \
        cuGetErrorString(_r, &_s); \
        std::fprintf(stderr, "CUDA DRV error %d (%s) at %s:%d\n", int(_r), _s ? _s : "?", __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

// Exact TP4 MoE k1p5 geometry (6 superblocks = 768 cols/rank, CompactExpertScales)
static constexpr uint32_t kCodesPerMat      = 6u * 28u * 3072u;           // 516,096 B
static constexpr uint32_t kScalesBytes      = 4864u;                      // 256 B hdr + 3 * 768 * 2 B
static constexpr uint32_t kExpertRawBytes   = 3u * kCodesPerMat + kScalesBytes; // 1,553,152 B
static constexpr uint32_t kExpertStride     = KIMI_EXPERT_STRIDE_BYTES;   // 1,556,480 B (4 KiB aligned)
static constexpr uint32_t kFc1ReadBytes     = 2u * kCodesPerMat + kScalesBytes; // 1,037,056 B
static constexpr uint32_t kDownReadBytes    = 1u * kCodesPerMat + kScalesBytes; // 520,960 B

// Exact TP4 shared_k2 geometry (12 blocks = 1536 FFN_TP4, 56 hidden blocks = 7168)
static constexpr uint32_t kShBlks           = KIMI_SHARED_FFN_TP6 / 128u; // 12
static constexpr uint32_t kShMatBytes       = kShBlks * 56u * 64u * 64u;  // 2,752,512 B
static constexpr uint32_t kShScaleElems     = 3u * KIMI_HIDDEN + 3u * KIMI_SHARED_FFN_TP6; // 26,112
static constexpr uint32_t kShScaleBytes     = kShScaleElems * 2u;         // 52,224 B
static constexpr uint32_t kShLayerRawBytes  = 3u * kShMatBytes + kShScaleBytes; // 8,309,760 B
static constexpr uint32_t kShLayerStride    = (kShLayerRawBytes + 4095u) & ~4095u;
static constexpr double   kShLayerParams    = 3.0 * double(KIMI_HIDDEN) * double(KIMI_SHARED_FFN_TP6); // 33,030,144

struct VmmSlab {
    void*    ptr         = nullptr;
    size_t   alloc_bytes = 0;
    uint64_t handle      = 0;

    bool alloc_host_numa(size_t req_bytes) {
        free();
        CUmemAllocationProp prop{};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        prop.location.id   = 0;
        size_t gran = 0;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            return false;
        }
        size_t aligned = ((req_bytes + gran - 1u) / gran) * gran;
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, aligned, &prop, 0) != CUDA_SUCCESS) return false;
        CUdeviceptr va = 0;
        if (cuMemAddressReserve(&va, aligned, gran, 0, 0) != CUDA_SUCCESS) {
            cuMemRelease(h);
            return false;
        }
        if (cuMemMap(va, aligned, 0, h, 0) != CUDA_SUCCESS) {
            cuMemAddressFree(va, aligned);
            cuMemRelease(h);
            return false;
        }
        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id   = 0;
        acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(va, aligned, &acc, 1) != CUDA_SUCCESS) {
            cuMemUnmap(va, aligned);
            cuMemAddressFree(va, aligned);
            cuMemRelease(h);
            return false;
        }
        ptr         = reinterpret_cast<void*>(va);
        alloc_bytes = aligned;
        handle      = static_cast<uint64_t>(h);
        return true;
    }

    void free() {
        if (ptr && alloc_bytes) {
            cuMemUnmap(reinterpret_cast<CUdeviceptr>(ptr), alloc_bytes);
            cuMemAddressFree(reinterpret_cast<CUdeviceptr>(ptr), alloc_bytes);
        }
        if (handle) cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle));
        ptr = nullptr;
        alloc_bytes = 0;
        handle = 0;
    }

    ~VmmSlab() { free(); }
};

// Pure read-only DRAM bandwidth ceiling kernel using SlotPointerTable indirection (exact same pointer pattern!)
__global__ void stream_read_slots_kernel(
    const uint8_t* const* __restrict__ slot_ptrs,
    uint32_t first_eid,
    uint32_t num_experts,
    uint32_t bytes_per_expert,
    uint32_t* __restrict__ sink)
{
    const uint32_t vecs_per_exp = bytes_per_expert >> 4u;
    const uint64_t total_vecs   = uint64_t(num_experts) * vecs_per_exp;
    uint32_t acc = 0u;
    for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs;
         idx += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t e   = static_cast<uint32_t>(idx / vecs_per_exp);
        const uint32_t off = static_cast<uint32_t>(idx - uint64_t(e) * vecs_per_exp);
        const uint4* p     = reinterpret_cast<const uint4*>(slot_ptrs[first_eid + e]);
        uint4 v            = __ldg(p + off);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if ((threadIdx.x & 31u) == 0u && acc == 0xDEADBEEFu) {
        sink[blockIdx.x] = acc;
    }
}

// Fill expert blob on GPU with clean non-zero codes + finite 1.0 FP16 scales
__global__ void init_expert_blobs_kernel(
    uint8_t* const* __restrict__ slot_ptrs,
    uint32_t num_experts)
{
    uint32_t e = blockIdx.y;
    if (e >= num_experts) return;
    uint8_t* base = slot_ptrs[e];
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t n_u32 = kExpertRawBytes >> 2u;
    uint32_t* p32 = reinterpret_cast<uint32_t*>(base);
    const uint32_t scale_u32_start = (3u * kCodesPerMat) >> 2u;
    const uint32_t h1_pair = 0x3C003C00u; // {1.0h, 1.0h}
    for (uint32_t i = tid; i < n_u32; i += stride) {
        if (i < scale_u32_start) {
            p32[i] = 0xA55A1234u ^ (e * 0x9E3779B9u + i);
        } else {
            p32[i] = h1_pair;
        }
    }
}

__global__ void init_shared_layers_kernel(
    uint8_t* __restrict__ base,
    uint32_t num_layers)
{
    uint32_t l = blockIdx.y;
    if (l >= num_layers) return;
    uint8_t* lp = base + uint64_t(l) * kShLayerStride;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t n_u32 = kShLayerRawBytes >> 2u;
    const uint32_t scale_u32_start = (3u * kShMatBytes) >> 2u;
    uint32_t* p32 = reinterpret_cast<uint32_t*>(lp);
    for (uint32_t i = tid; i < n_u32; i += stride) {
        if (i < scale_u32_start) {
            p32[i] = 0x5A3C9612u ^ (l * 0x9E3779B9u + i);
        } else {
            p32[i] = 0x3C003C00u; // {1.0h, 1.0h}
        }
    }
}

__global__ void init_f32_kernel(float* p, uint32_t n, float val) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = val * (1.0f + 0.001f * float(i & 31u));
}

__global__ void init_bf16_kernel(__nv_bfloat16* p, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = __float2bfloat16(0.1f * (1.0f + 0.01f * float(i & 31u)));
}

__global__ void init_f16_kernel(__half* p, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = __float2half(1.0f);
}

static double median_us(std::vector<float>& ms_samples) {
    std::sort(ms_samples.begin(), ms_samples.end());
    size_t n = ms_samples.size();
    double m = (n & 1u) ? double(ms_samples[n / 2u])
                        : 0.5 * (double(ms_samples[n / 2u - 1u]) + double(ms_samples[n / 2u]));
    return m * 1000.0;
}

struct MoeResult {
    double stream_gbps   = 0.0;
    double fc1_us        = 0.0;
    double fc1_gbps      = 0.0;
    double down_us       = 0.0;
    double down_gbps     = 0.0;
    double total_us      = 0.0;
    double total_gbps    = 0.0;
    double aligned_gbps  = 0.0;
};

static MoeResult run_moe_suite(
    const char* label,
    const uint8_t* const* d_slot_ptrs,
    uint32_t num_pools,
    uint32_t ng,
    uint32_t M,
    uint32_t nr_per_group,
    kimi::ActiveExpertGroup* d_groups,
    uint32_t* d_ng,
    uint32_t* d_down_btab,
    float* d_moe_partials,
    float* d_out_accum,
    const kimi::MoeDecodeWht& wht,
    uint32_t* d_sink,
    cudaStream_t st,
    int warmup,
    int iters)
{
    // Build `num_pools` disjoint active expert groups (pool p uses eids [p*64 .. p*64 + ng))
    std::vector<kimi::ActiveExpertGroup> h_groups(size_t(num_pools) * ng);
    for (uint32_t p = 0u; p < num_pools; p++) {
        for (uint32_t g = 0u; g < ng; g++) {
            auto& grp = h_groups[size_t(p) * ng + g];
            std::memset(&grp, 0, sizeof(grp));
            grp.expert_id = p * 64u + g;
            grp.nr = nr_per_group;
            for (uint32_t r = 0u; r < nr_per_group; r++) {
                grp.row_ids[r] = (g + r) % M;
                grp.gates[r]   = 1.0f / 16.0f;
                grp.k_slots[r] = static_cast<uint8_t>((g + r) & 15u);
            }
        }
    }
    CK_RT(cudaMemcpyAsync(d_groups, h_groups.data(), h_groups.size() * sizeof(kimi::ActiveExpertGroup),
                          cudaMemcpyHostToDevice, st));
    CK_RT(cudaMemcpyAsync(d_ng, &ng, sizeof(uint32_t), cudaMemcpyHostToDevice, st));
    CK_RT(cudaStreamSynchronize(st));

    cudaEvent_t ev0, ev1;
    CK_RT(cudaEventCreate(&ev0));
    CK_RT(cudaEventCreate(&ev1));

    MoeResult res{};
    std::vector<float> times;
    times.reserve(iters);

    // 1. Pure stream read baseline (exact same slot_ptrs!)
    for (int i = 0; i < warmup; i++) {
        uint32_t p = uint32_t(i) % num_pools;
        stream_read_slots_kernel<<<192u, 256u, 0, st>>>(d_slot_ptrs, p * 64u, ng, kExpertRawBytes, d_sink);
    }
    CK_RT(cudaStreamSynchronize(st));
    times.clear();
    for (int i = 0; i < iters; i++) {
        uint32_t p = uint32_t(i) % num_pools;
        CK_RT(cudaEventRecord(ev0, st));
        stream_read_slots_kernel<<<192u, 256u, 0, st>>>(d_slot_ptrs, p * 64u, ng, kExpertRawBytes, d_sink);
        CK_RT(cudaEventRecord(ev1, st));
        CK_RT(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms);
    }
    double stream_us = median_us(times);
    res.stream_gbps = (double(ng) * double(kExpertRawBytes)) / (stream_us * 1e3);

    // 2. FC1 only (kimi_moe_tp4_k1p5_fc1_3c_kernel)
    for (int i = 0; i < warmup; i++) {
        uint32_t p = uint32_t(i) % num_pools;
        kimi::launch_moe_tp6_k1p5_fc1_fused(
            nullptr, nullptr, d_groups + size_t(p) * ng, d_ng, ng,
            d_down_btab, st, &wht, kimi::MoeLayout::Compact, d_moe_partials, M, d_slot_ptrs);
    }
    CK_RT(cudaStreamSynchronize(st));
    times.clear();
    for (int i = 0; i < iters; i++) {
        uint32_t p = uint32_t(i) % num_pools;
        CK_RT(cudaEventRecord(ev0, st));
        kimi::launch_moe_tp6_k1p5_fc1_fused(
            nullptr, nullptr, d_groups + size_t(p) * ng, d_ng, ng,
            d_down_btab, st, &wht, kimi::MoeLayout::Compact, d_moe_partials, M, d_slot_ptrs);
        CK_RT(cudaEventRecord(ev1, st));
        CK_RT(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms);
    }
    res.fc1_us   = median_us(times);
    res.fc1_gbps = (double(ng) * double(kFc1ReadBytes)) / (res.fc1_us * 1e3);

    // 3. Down only (kimi_moe_tp4_k1p5_down_6k_kernel, skip_reduce=true)
    for (int i = 0; i < warmup; i++) {
        uint32_t p = uint32_t(i) % num_pools;
        kimi::launch_moe_tp6_k1p5_down_quadob(
            d_down_btab, nullptr, d_groups + size_t(p) * ng, d_ng, ng,
            d_out_accum, st, d_moe_partials, nullptr, M, nullptr, true,
            &wht, kimi::MoeLayout::Compact, d_slot_ptrs);
    }
    CK_RT(cudaStreamSynchronize(st));
    times.clear();
    for (int i = 0; i < iters; i++) {
        uint32_t p = uint32_t(i) % num_pools;
        CK_RT(cudaEventRecord(ev0, st));
        kimi::launch_moe_tp6_k1p5_down_quadob(
            d_down_btab, nullptr, d_groups + size_t(p) * ng, d_ng, ng,
            d_out_accum, st, d_moe_partials, nullptr, M, nullptr, true,
            &wht, kimi::MoeLayout::Compact, d_slot_ptrs);
        CK_RT(cudaEventRecord(ev1, st));
        CK_RT(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms);
    }
    res.down_us   = median_us(times);
    res.down_gbps = (double(ng) * double(kDownReadBytes)) / (res.down_us * 1e3);

    // 4. Back-to-back FC1 + Down (exact layer MoE compute)
    for (int i = 0; i < warmup; i++) {
        uint32_t p = uint32_t(i) % num_pools;
        kimi::launch_moe_tp6_k1p5_fc1_fused(
            nullptr, nullptr, d_groups + size_t(p) * ng, d_ng, ng,
            d_down_btab, st, &wht, kimi::MoeLayout::Compact, d_moe_partials, M, d_slot_ptrs);
        kimi::launch_moe_tp6_k1p5_down_quadob(
            d_down_btab, nullptr, d_groups + size_t(p) * ng, d_ng, ng,
            d_out_accum, st, d_moe_partials, nullptr, M, nullptr, true,
            &wht, kimi::MoeLayout::Compact, d_slot_ptrs);
    }
    CK_RT(cudaStreamSynchronize(st));
    times.clear();
    for (int i = 0; i < iters; i++) {
        uint32_t p = uint32_t(i) % num_pools;
        CK_RT(cudaEventRecord(ev0, st));
        kimi::launch_moe_tp6_k1p5_fc1_fused(
            nullptr, nullptr, d_groups + size_t(p) * ng, d_ng, ng,
            d_down_btab, st, &wht, kimi::MoeLayout::Compact, d_moe_partials, M, d_slot_ptrs);
        kimi::launch_moe_tp6_k1p5_down_quadob(
            d_down_btab, nullptr, d_groups + size_t(p) * ng, d_ng, ng,
            d_out_accum, st, d_moe_partials, nullptr, M, nullptr, true,
            &wht, kimi::MoeLayout::Compact, d_slot_ptrs);
        CK_RT(cudaEventRecord(ev1, st));
        CK_RT(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms);
    }
    res.total_us     = median_us(times);
    res.total_gbps   = (double(ng) * double(kExpertRawBytes)) / (res.total_us * 1e3);
    res.aligned_gbps = (double(ng) * double(kExpertStride))   / (res.total_us * 1e3);

    CK_RT(cudaEventDestroy(ev0));
    CK_RT(cudaEventDestroy(ev1));

    std::printf("  %-22s ng=%2u (M=%2u,nr=%u) | stream=%6.1f GB/s | FC1=%6.1f us (%5.1f GB/s) | Down=%6.1f us (%5.1f GB/s) | Total=%6.1f us (%5.1f GB/s raw, %4.1f%% of stream)\n",
                label, ng, M, nr_per_group, res.stream_gbps,
                res.fc1_us, res.fc1_gbps, res.down_us, res.down_gbps,
                res.total_us, res.total_gbps, 100.0 * res.total_gbps / std::max(res.stream_gbps, 1e-6));
    return res;
}

static void run_shared_k2_suite(
    const char* label,
    const uint8_t* layers_base,
    uint32_t num_layers,
    const __nv_bfloat16* d_x_ffn,
    uint32_t* d_sh_btab,
    float* d_sh_part,
    float* d_sh_out,
    cudaStream_t st,
    int warmup,
    int iters)
{
    cudaEvent_t ev0, ev1;
    CK_RT(cudaEventCreate(&ev0));
    CK_RT(cudaEventCreate(&ev1));

    const uint32_t m_list[] = {1u, 4u, 8u, 12u};
    for (uint32_t M : m_list) {
        for (int i = 0; i < warmup; i++) {
            uint32_t l = uint32_t(i) % num_layers;
            const uint8_t* lp = layers_base + uint64_t(l) * kShLayerStride;
            kimi::launch_shared_k2_mlp(
                d_x_ffn, lp, lp + kShMatBytes, lp + 2u * kShMatBytes,
                reinterpret_cast<const __half*>(lp + 3u * kShMatBytes),
                d_sh_btab, d_sh_out, nullptr, M, st, d_sh_part);
        }
        CK_RT(cudaStreamSynchronize(st));
        std::vector<float> times;
        times.reserve(iters);
        for (int i = 0; i < iters; i++) {
            uint32_t l = uint32_t(i) % num_layers;
            const uint8_t* lp = layers_base + uint64_t(l) * kShLayerStride;
            CK_RT(cudaEventRecord(ev0, st));
            kimi::launch_shared_k2_mlp(
                d_x_ffn, lp, lp + kShMatBytes, lp + 2u * kShMatBytes,
                reinterpret_cast<const __half*>(lp + 3u * kShMatBytes),
                d_sh_btab, d_sh_out, nullptr, M, st, d_sh_part);
            CK_RT(cudaEventRecord(ev1, st));
            CK_RT(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK_RT(cudaEventElapsedTime(&ms, ev0, ev1));
            times.push_back(ms);
        }
        double us = median_us(times);
        double gbps = double(kShLayerRawBytes) / (us * 1e3);
        double gpps = kShLayerParams / (us * 1e3);
        std::printf("  %-22s M=%2u | %6.2f us/layer | %6.1f GB/s | %6.1f Gparams/s (92L = %.2f ms)\n",
                    label, M, us, gbps, gpps, (us * 92.0) / 1000.0);
    }

    CK_RT(cudaEventDestroy(ev0));
    CK_RT(cudaEventDestroy(ev1));
}

}  // namespace

int main(int argc, char** argv) {
    int warmup = 12;
    int iters  = 48;
    if (argc >= 2) iters = std::max(8, std::atoi(argv[1]));

    CK_DRV(cuInit(0));
    CK_RT(cudaSetDevice(0));

    cudaDeviceProp prop{};
    CK_RT(cudaGetDeviceProperties(&prop, 0));
    std::printf("============================================================================================================\n");
    std::printf("TP4 MoE & Shared-K2 Effective Bandwidth Diagnostic (Fable #1) — %s (SMs=%d, L2=%.1f MiB)\n",
                prop.name, prop.multiProcessorCount, double(prop.l2CacheSize) / 1048576.0);
    std::printf("Expert payload: %u B raw (%.3f MiB) / %u B aligned | Shared-K2 TP4: %u B (%.3f MiB, %.2fM params)\n",
                kExpertRawBytes, double(kExpertRawBytes) / 1048576.0, kExpertStride,
                kShLayerRawBytes, double(kShLayerRawBytes) / 1048576.0, kShLayerParams / 1e6);
    std::printf("============================================================================================================\n");

    cudaStream_t st = nullptr;
    CK_RT(cudaStreamCreate(&st));

    // Allocate 4 disjoint pools x 64 experts = 256 experts (398.5 MiB > 16x GB10 24 MiB L2!)
    static constexpr uint32_t kPools = 4u;
    static constexpr uint32_t kTotalExperts = kPools * 64u;
    const size_t total_moe_bytes = size_t(kTotalExperts) * kExpertStride;

    // Shared scratch buffers
    kimi::ActiveExpertGroup* d_groups = nullptr;
    uint32_t* d_ng = nullptr;
    uint32_t* d_down_btab = nullptr;
    float*    d_moe_partials = nullptr;
    float*    d_out_accum = nullptr;
    float*    d_x_wht = nullptr;
    __half*   d_mags = nullptr;
    uint32_t* d_sink = nullptr;
    uint8_t** d_slot_ptrs_contig = nullptr;
    uint8_t** d_slot_ptrs_vmm_mono = nullptr;
    uint8_t** d_slot_ptrs_vmm_scat = nullptr;

    CK_RT(cudaMalloc(&d_groups, size_t(kPools) * 64u * sizeof(kimi::ActiveExpertGroup)));
    CK_RT(cudaMalloc(&d_ng, sizeof(uint32_t)));
    CK_RT(cudaMalloc(&d_down_btab, 64ull * 6ull * 512ull * sizeof(uint32_t)));
    CK_RT(cudaMalloc(&d_moe_partials, 16ull * 16ull * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK_RT(cudaMalloc(&d_out_accum, 16ull * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK_RT(cudaMalloc(&d_x_wht, 16ull * KIMI_ROUTED_HIDDEN * sizeof(float)));
    CK_RT(cudaMalloc(&d_mags, size_t(KIMI_EXPERTS) * kimi::MOE_DEC_MAG_STRIDE * sizeof(__half)));
    CK_RT(cudaMalloc(&d_sink, 256u * sizeof(uint32_t)));
    CK_RT(cudaMalloc(&d_slot_ptrs_contig, size_t(KIMI_EXPERTS) * sizeof(uint8_t*)));
    CK_RT(cudaMalloc(&d_slot_ptrs_vmm_mono, size_t(KIMI_EXPERTS) * sizeof(uint8_t*)));
    CK_RT(cudaMalloc(&d_slot_ptrs_vmm_scat, size_t(KIMI_EXPERTS) * sizeof(uint8_t*)));

    init_f32_kernel<<<(16u * KIMI_ROUTED_HIDDEN + 255u) / 256u, 256u, 0, st>>>(d_x_wht, 16u * KIMI_ROUTED_HIDDEN, 0.25f);
    init_f16_kernel<<<(KIMI_EXPERTS * kimi::MOE_DEC_MAG_STRIDE + 255u) / 256u, 256u, 0, st>>>(
        d_mags, KIMI_EXPERTS * kimi::MOE_DEC_MAG_STRIDE);

    kimi::MoeDecodeWht wht{};
    wht.mags  = d_mags;
    wht.x_wht = d_x_wht;

    // ------------------------------------------------------------------------
    // Layout (a): Contiguous cudaMalloc slab
    // ------------------------------------------------------------------------
    uint8_t* d_contig = nullptr;
    CK_RT(cudaMalloc(&d_contig, total_moe_bytes));
    std::vector<uint8_t*> h_ptrs(KIMI_EXPERTS, d_contig);
    for (uint32_t e = 0u; e < kTotalExperts; e++) h_ptrs[e] = d_contig + size_t(e) * kExpertStride;
    CK_RT(cudaMemcpy(d_slot_ptrs_contig, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    init_expert_blobs_kernel<<<dim3(64u, kTotalExperts), 256u, 0, st>>>(d_slot_ptrs_contig, kTotalExperts);
    CK_RT(cudaStreamSynchronize(st));

    // ------------------------------------------------------------------------
    // Layout (b): Monolithic VMM HOST_NUMA slab
    // ------------------------------------------------------------------------
    VmmSlab vmm_mono;
    if (!vmm_mono.alloc_host_numa(total_moe_bytes)) {
        std::fprintf(stderr, "Failed to allocate monolithic HOST_NUMA VMM slab (%.1f MiB)\n",
                     double(total_moe_bytes) / 1048576.0);
        return 1;
    }
    for (uint32_t e = 0u; e < kTotalExperts; e++) {
        h_ptrs[e] = static_cast<uint8_t*>(vmm_mono.ptr) + size_t(e) * kExpertStride;
    }
    CK_RT(cudaMemcpy(d_slot_ptrs_vmm_mono, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    init_expert_blobs_kernel<<<dim3(64u, kTotalExperts), 256u, 0, st>>>(d_slot_ptrs_vmm_mono, kTotalExperts);
    CK_RT(cudaStreamSynchronize(st));

    // ------------------------------------------------------------------------
    // Layout (c): Scattered VMM HOST_NUMA slabs (64 separate 2 MiB-aligned handles, 4 experts/slab = 8 MiB/slab)
    //             Stride across slabs so consecutive experts hit distinct VMM handles (exact tp4_rt worst-case TLB!)
    // ------------------------------------------------------------------------
    static constexpr uint32_t kNumScatSlabs = 64u;
    static constexpr uint32_t kExpPerSlab   = kTotalExperts / kNumScatSlabs; // 4
    std::vector<VmmSlab> scat_slabs(kNumScatSlabs);
    for (uint32_t s = 0u; s < kNumScatSlabs; s++) {
        if (!scat_slabs[s].alloc_host_numa(size_t(kExpPerSlab) * kExpertStride)) {
            std::fprintf(stderr, "Failed to allocate scattered VMM slab %u\n", s);
            return 1;
        }
    }
    for (uint32_t e = 0u; e < kTotalExperts; e++) {
        uint32_t slab_idx = (e * 17u) % kNumScatSlabs; // pseudo-random scatter across all 64 VMM handles
        uint32_t in_slab  = e / kNumScatSlabs;
        h_ptrs[e] = static_cast<uint8_t*>(scat_slabs[slab_idx].ptr) + size_t(in_slab) * kExpertStride;
    }
    CK_RT(cudaMemcpy(d_slot_ptrs_vmm_scat, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    init_expert_blobs_kernel<<<dim3(64u, kTotalExperts), 256u, 0, st>>>(d_slot_ptrs_vmm_scat, kTotalExperts);
    CK_RT(cudaStreamSynchronize(st));

    // ------------------------------------------------------------------------
    // Run Routed MoE Suite across ng = {16, 32, 64}
    // ------------------------------------------------------------------------
    std::printf("\n[1] TP4 Routed MoE k1p5 (FC1-3c + Down-6k, 4 pools x 64 experts = %.1f MiB L2-cold)\n",
                double(total_moe_bytes) / 1048576.0);
    struct Case { uint32_t ng, M, nr; };
    const Case cases[] = {{16u, 1u, 1u}, {32u, 4u, 2u}, {64u, 8u, 2u}};
    MoeResult r_contig_64{}, r_mono_64{}, r_scat_64{};
    for (const auto& c : cases) {
        auto rc = run_moe_suite("(a) cudaMalloc contig", d_slot_ptrs_contig, kPools, c.ng, c.M, c.nr,
                                d_groups, d_ng, d_down_btab, d_moe_partials, d_out_accum, wht, d_sink, st, warmup, iters);
        auto rm = run_moe_suite("(b) VMM HOST_NUMA mono", d_slot_ptrs_vmm_mono, kPools, c.ng, c.M, c.nr,
                                d_groups, d_ng, d_down_btab, d_moe_partials, d_out_accum, wht, d_sink, st, warmup, iters);
        auto rs = run_moe_suite("(c) VMM HOST_NUMA scat", d_slot_ptrs_vmm_scat, kPools, c.ng, c.M, c.nr,
                                d_groups, d_ng, d_down_btab, d_moe_partials, d_out_accum, wht, d_sink, st, warmup, iters);
        if (c.ng == 64u) { r_contig_64 = rc; r_mono_64 = rm; r_scat_64 = rs; }
        std::printf("\n");
    }

    // Free MoE slabs before allocating shared_k2 slabs to keep peak RAM tiny (< 500 MiB)
    CK_RT(cudaFree(d_contig));
    vmm_mono.free();
    scat_slabs.clear();

    // ------------------------------------------------------------------------
    // Run Shared-K2 TP4 Suite (32 layers = 266 MiB L2-cold)
    // ------------------------------------------------------------------------
    static constexpr uint32_t kShLayers = 32u;
    const size_t total_sh_bytes = size_t(kShLayers) * kShLayerStride;
    __nv_bfloat16* d_x_ffn = nullptr;
    uint32_t* d_sh_btab = nullptr;
    float*    d_sh_part = nullptr;
    float*    d_sh_out  = nullptr;
    uint8_t*  d_sh_contig = nullptr;
    VmmSlab   vmm_sh;

    CK_RT(cudaMalloc(&d_x_ffn, 16ull * KIMI_HIDDEN * sizeof(__nv_bfloat16)));
    CK_RT(cudaMalloc(&d_sh_btab, size_t(kShBlks) * 512u * sizeof(uint32_t)));
    CK_RT(cudaMalloc(&d_sh_part, 7ull * (2ull * kShBlks * 1024ull) * sizeof(float)));
    CK_RT(cudaMalloc(&d_sh_out, 16ull * KIMI_HIDDEN * sizeof(float)));
    CK_RT(cudaMalloc(&d_sh_contig, total_sh_bytes));
    if (!vmm_sh.alloc_host_numa(total_sh_bytes)) {
        std::fprintf(stderr, "Failed to allocate shared_k2 HOST_NUMA VMM slab\n");
        return 1;
    }

    init_bf16_kernel<<<(16u * KIMI_HIDDEN + 255u) / 256u, 256u, 0, st>>>(d_x_ffn, 16u * KIMI_HIDDEN);
    init_shared_layers_kernel<<<dim3(64u, kShLayers), 256u, 0, st>>>(d_sh_contig, kShLayers);
    init_shared_layers_kernel<<<dim3(64u, kShLayers), 256u, 0, st>>>(static_cast<uint8_t*>(vmm_sh.ptr), kShLayers);
    CK_RT(cudaStreamSynchronize(st));

    std::printf("[2] TP4 Shared-K2 MLP (FFN=1536, 32 layers = %.1f MiB L2-cold)\n",
                double(total_sh_bytes) / 1048576.0);
    run_shared_k2_suite("(a) shared cudaMalloc", d_sh_contig, kShLayers, d_x_ffn, d_sh_btab, d_sh_part, d_sh_out, st, warmup, iters);
    run_shared_k2_suite("(b) shared VMM NUMA", static_cast<const uint8_t*>(vmm_sh.ptr), kShLayers, d_x_ffn, d_sh_btab, d_sh_part, d_sh_out, st, warmup, iters);

    // ------------------------------------------------------------------------
    // Fable #1 Root-Cause Summary (at ng=64)
    // ------------------------------------------------------------------------
    std::printf("\n============================================================================================================\n");
    std::printf("DIAGNOSTIC VERDICT (ng=64 routed MoE):\n");
    std::printf("  Peak uint4 stream (cudaMalloc)  : %6.1f GB/s\n", r_contig_64.stream_gbps);
    std::printf("  MoE FC1+Down (a) cudaMalloc     : %6.1f GB/s  (gap vs stream: %+.1f GB/s -> kernel/dequant/ALU/sched)\n",
                r_contig_64.total_gbps, r_contig_64.total_gbps - r_contig_64.stream_gbps);
    std::printf("  MoE FC1+Down (b) VMM monolithic : %6.1f GB/s  (gap vs (a):    %+.1f GB/s -> HOST_NUMA VMM vs cudaMalloc)\n",
                r_mono_64.total_gbps, r_mono_64.total_gbps - r_contig_64.total_gbps);
    std::printf("  MoE FC1+Down (c) VMM scattered  : %6.1f GB/s  (gap vs (b):    %+.1f GB/s -> multi-slab TLB/scatter)\n",
                r_scat_64.total_gbps, r_scat_64.total_gbps - r_mono_64.total_gbps);
    std::printf("============================================================================================================\n");

    CK_RT(cudaFree(d_sh_contig));
    CK_RT(cudaFree(d_sh_out));
    CK_RT(cudaFree(d_sh_part));
    CK_RT(cudaFree(d_sh_btab));
    CK_RT(cudaFree(d_x_ffn));
    CK_RT(cudaFree(d_slot_ptrs_vmm_scat));
    CK_RT(cudaFree(d_slot_ptrs_vmm_mono));
    CK_RT(cudaFree(d_slot_ptrs_contig));
    CK_RT(cudaFree(d_sink));
    CK_RT(cudaFree(d_mags));
    CK_RT(cudaFree(d_x_wht));
    CK_RT(cudaFree(d_out_accum));
    CK_RT(cudaFree(d_moe_partials));
    CK_RT(cudaFree(d_down_btab));
    CK_RT(cudaFree(d_ng));
    CK_RT(cudaFree(d_groups));
    CK_RT(cudaStreamDestroy(st));
    return 0;
}
