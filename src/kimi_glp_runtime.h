#pragma once
#include "kimi_glp.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace kimi_glp {

// Engine-owned. No graph can outlive the direction table. Null on normal boots.
struct Runtime {
    GlpVector host;
    float* device = nullptr;
    Runtime() = default;
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    ~Runtime() { if (device) cudaFree(device); }
    KimiFastStatus load(const KimiFastGlpOptions&, uint32_t layers, const KimiFastConfig&);
    void apply(uint32_t layer, __nv_bfloat16* rows, uint32_t count,
               const KimiStepState* state, cudaStream_t stream) const;
};

// Only a dedicated cold, single-prompt v7 forward populates this. Last row
// belongs to one SP rank. For replicated rows only rank zero records it.
struct Capture {
    __nv_bfloat16* last = nullptr;
    bool seen[KIMI_NUM_LAYERS]{};
    uint32_t rank = 0;
};

void project(__nv_bfloat16* rows, const float* direction, float alpha, uint32_t count,
             const KimiStepState* state, cudaStream_t stream);
}  // namespace kimi_glp
