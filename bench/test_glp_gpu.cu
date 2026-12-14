#include "../src/kimi_glp_runtime.h"
#include "glp_reference.h"
#include <cstdio>
#include <random>
#define CUDA(x) do { auto err = (x); if (err != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(err)); return 1; } } while (0)

int main() {
    constexpr unsigned B = 64, N = B * KIMI_HIDDEN;
    std::mt19937 rng(31);
    std::vector<uint16_t> rows(N), result(N);
    std::vector<float> d(KIMI_HIDDEN);
    for (auto& x : rows) x = glp_test::bf16(float(int(rng() % 4096) - 2048) / 512);
    for (auto& x : d) x = (rng() & 1 ? 1.f : -1.f) / std::sqrt(float(KIMI_HIDDEN));
    rows[0] = 0x8000; rows[1] = 1;
    __nv_bfloat16* device;
    KimiStepState *state, host{};
    float* dir;
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA(cudaMalloc(&device, 2 * N));
    CUDA(cudaMalloc(&dir, 4 * KIMI_HIDDEN));
    CUDA(cudaMalloc(&state, sizeof(host)));
    for (float alpha : {1.f, .375f, 0.f}) {
        if (alpha == 0) {
            std::fill(rows.begin(), rows.end(), 0x7f7f);
            for (auto& x : d) x = std::abs(x);
        }
        CUDA(cudaMemcpy(dir, d.data(), 4 * KIMI_HIDDEN, cudaMemcpyHostToDevice));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        kimi_glp::project(device, dir, alpha, B, state, stream);
        CUDA(cudaStreamEndCapture(stream, &graph));
        CUDA(cudaGraphInstantiate(&exec, graph, 0));
        auto expected = rows;
        for (unsigned m = 1; m <= B; ++m) {
            glp_test::project(expected.data() + (m - 1) * KIMI_HIDDEN, d.data(), alpha);
            host.active_rows = m;
            CUDA(cudaMemcpy(device, rows.data(), 2 * N, cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(state, &host, sizeof(host), cudaMemcpyHostToDevice));
            CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaStreamSynchronize(stream));
            CUDA(cudaMemcpy(result.data(), device, 2 * N, cudaMemcpyDeviceToHost));
            if (result != expected) {
                std::fprintf(stderr, "mismatch at alpha=%g, live=%u\n", alpha, m);
                return 1;
            }
        }
        CUDA(cudaGraphExecDestroy(exec));
        CUDA(cudaGraphDestroy(graph));
    }
    CUDA(cudaFree(device)); CUDA(cudaFree(dir)); CUDA(cudaFree(state));
    CUDA(cudaStreamDestroy(stream));
    std::puts("[PASS] GLP CUDA graph vs FP32 tree, 192 replays including padding");
}
