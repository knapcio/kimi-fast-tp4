#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "l18_finch.h"
#ifndef KIMI_AST_JET_MASK
#define KIMI_AST_JET_MASK 15
#endif
constexpr unsigned kAstJetMode = (KIMI_AST_JET == 1) ? 6u : unsigned(KIMI_AST_JET);
static_assert(kAstJetMode==6u || kAstJetMode==2u, "JET supports 1(=6), 6, or 2");
static_assert(KIMI_AST_JET_MASK>=1 && KIMI_AST_JET_MASK<=15, "JET mask must fit four bits");

namespace kimi {
// Recording is synchronous on one host thread. Match both stream and state so
// neither an unrelated launch nor a nested reference can inherit this choice.
struct AstJetTag {
    cudaStream_t stream{};
    const void* state{};
    uint32_t rows{};
    bool long_c1{};
};
inline AstJetTag& ast_jet_tag() {
    static thread_local AstJetTag current{};
    return current;
}
struct AstJetScope {
    AstJetTag saved;
    explicit AstJetScope(AstJetTag next={}):saved(ast_jet_tag()) { ast_jet_tag()=next; }
    ~AstJetScope() { ast_jet_tag()=saved; }
    AstJetScope(const AstJetScope&)=delete;
    AstJetScope& operator=(const AstJetScope&)=delete;
};
} // namespace kimi
