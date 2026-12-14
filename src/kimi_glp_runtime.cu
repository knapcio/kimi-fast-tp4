#include "kimi_glp_runtime.h"
#include <cstdio>

namespace kimi_glp {
namespace {
constexpr unsigned threads = 448;
static_assert(KIMI_HIDDEN == threads * 16);

__device__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, i));
    return x;
}

// One complete residual row per CTA. FP32 tree pinned by test_glp_math.
// Normal stream ordering also works across graph replays with different live counts.
__global__ void project_kernel(__nv_bfloat16* rows, const float* d, float alpha, const KimiStepState* state) {
    if (alpha == 0.f || (state && blockIdx.x >= state->active_rows)) return;
    auto* row = rows + size_t(blockIdx.x) * KIMI_HIDDEN;
    unsigned t = threadIdx.x, lane = t & 31, warp = t / 32;
    __shared__ float partial[threads / 32];
    float sum = 0.f;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        unsigned i = (t + (j / 8) * threads) * 8 + j % 8;
        sum = __fmaf_rn(__bfloat162float(row[i]), d[i], sum);
    }
    sum = warp_sum(sum);
    if (!lane) partial[warp] = sum;
    __syncthreads();
    if (!warp) {
        float total = warp_sum(lane < threads / 32 ? partial[lane] : 0.f);
        if (!lane) partial[0] = __fmul_rn(alpha, total);
    }
    __syncthreads();
    float scale = partial[0];
    if (scale == 0.f) return;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        unsigned i = (t + (j / 8) * threads) * 8 + j % 8;
        row[i] = __float2bfloat16_rn(__fmaf_rn(-scale, d[i], __bfloat162float(row[i])));
    }
}
}  // namespace

void project(__nv_bfloat16* rows, const float* d, float alpha, uint32_t count,
             const KimiStepState* state, cudaStream_t stream) {
    if (count) project_kernel<<<count, threads, 0, stream>>>(rows, d, alpha, state);
}

void Runtime::apply(uint32_t layer, __nv_bfloat16* rows, uint32_t count,
                    const KimiStepState* state, cudaStream_t stream) const {
    if (host.steered[layer])
        project(rows, device + size_t(layer) * KIMI_HIDDEN, host.alpha[layer], count, state, stream);
}

KimiFastStatus Runtime::load(const KimiFastGlpOptions& o, uint32_t layers, const KimiFastConfig& cfg) {
    GlpError err;
    if (!glp_load_file(o.path, {layers, KIMI_HIDDEN, bool(o.flags & 1), o.alpha}, host, err)) {
        std::fprintf(stderr, "[glp r%u] %s: %s\n", cfg.rank, glp_errc_name(err.code), err.msg.c_str());
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (!glp_base_matches(host, o.base_ack)) {
        std::fprintf(stderr, "[glp r%u] --glp-base must match file metadata (including revision if supplied)\n", cfg.rank);
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    size_t bytes = host.dirs.size() * sizeof(float);
    if (cudaMalloc(&device, bytes) != cudaSuccess) return KIMI_FAST_ERR_OOM;
    if (cudaMemcpy(device, host.dirs.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return KIMI_FAST_ERR_CUDA;
    std::vector<float>().swap(host.dirs);
    std::fprintf(stderr, "[glp r%u] file base %s@%s, pack %s (operator acknowledged, transfer unverified), "
                 "layers %u, alpha base %.9g, stack %s\n", cfg.rank, host.base_model.c_str(),
                 host.base_revision.c_str(), cfg.pack_path, host.steered_count(), host.alpha_base,
                 glp_hex(host.stack_sha256, 32).c_str());
    for (auto& warning : host.warnings) std::fprintf(stderr, "[glp r%u] %s\n", cfg.rank, warning.c_str());
    return KIMI_FAST_OK;
}
}  // namespace kimi_glp
