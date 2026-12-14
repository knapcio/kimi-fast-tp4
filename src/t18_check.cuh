// Device compare arm only. The routed MoE workspace belongs to this layer
// after c_attn and before c_dr. The reference never touches live outputs.
namespace t18 {
struct Ref {
    __nv_bfloat16 x[8*KIMI_HIDDEN], down[8*608];
    uint8_t q[8*KIMI_HIDDEN], s[8*224];
    float logits[8*KIMI_EXPERTS];
    RouterCand top[8*KIMI_TOP_K];
};
static_assert(sizeof(Ref) <= 16ull * 16 * KIMI_ROUTED_HIDDEN * sizeof(float));
static_assert(sizeof(RouterCand) == 12);

__global__ void compare(const Ref* ref, const __nv_bfloat16* x, const uint8_t* q, const uint8_t* s,
                        const __nv_bfloat16* down, const RouterCand* top, const float* logits,
                        unsigned n, unsigned nr, unsigned cap, const KimiStepState* state,
                        unsigned long long* counts) {
    const unsigned row = blockIdx.x;
    const unsigned m = state->active_rows;
    if (m > cap) {
        if (!row && !threadIdx.x) atomicAdd(counts+1, 1ull);
        return;
    }
    if (row >= m) return;
    unsigned tested = 0, failed = 0;
    auto bytes = [&](const void* a, const void* b, unsigned size) {
        for (unsigned j = threadIdx.x; j < size; j += blockDim.x) {
            ++tested;
            failed += static_cast<const uint8_t*>(a)[j] != static_cast<const uint8_t*>(b)[j];
        }
    };
    bytes(ref->x + row*KIMI_HIDDEN, x + row*KIMI_HIDDEN, KIMI_HIDDEN*2u);
    bytes(ref->q + row*KIMI_HIDDEN, q + row*KIMI_HIDDEN, KIMI_HIDDEN);
    bytes(ref->s + row*224u, s + row*224u, 224u);
    bytes(ref->down + row*n, down + row*n, n*2u);
    bytes(ref->top + row*16u, top + row*16u, 16u*sizeof(RouterCand));
    for (unsigned sk = 0; sk < 4; ++sk) {
        const unsigned off = row*KIMI_EXPERTS + sk*224u;
        bytes(ref->logits + off, logits + off, nr*sizeof(float));
    }
    atomicAdd(counts, static_cast<unsigned long long>(tested));
    if (failed) atomicAdd(counts+1, static_cast<unsigned long long>(failed));
}

static void check(KimiEngine& e, const LoadedLayer& l, const AttnResPtrs& ap, uint32_t m, cudaStream_t st) {
    auto* ref = reinterpret_cast<Ref*>(e.moe_partials);
    auto err = launch_attn_res_norm(ap, l.mlp_res_norm, l.mlp_res_proj, l.post_attn_ln,
                                    ref->x, ref->q, ref->s, e.d_state, m, st);
    if (err != cudaSuccess) { latch_launch_error(err); return; }
    launch_router_bf16_local_topk16(ref->x, l.w_router, l.router_bias, l.router_offset,
                                   l.router_count, ref->top, ref->logits, e.d_state, m, st);
    Fp8Seg dp{l.w_down_proj, l.s_down_proj, ref->down, l.down_count};
    if (!launch_mxfp8_gemv_multi(ref->q, ref->s, &dp, 1u, KIMI_HIDDEN, e.d_state, m, nullptr, st, false)) {
        latch_launch_error(cudaErrorLaunchFailure);
        return;
    }
    compare<<<m,256,0,st>>>(ref, e.norm_bf16, e.norm_fp8, e.norm_sc, e.down_lat_local,
                            e.router_local_cands, e.router_scr, l.down_count, l.router_count,
                            m, e.d_state, e.short_counts);
    latch_launch_error(cudaPeekAtLastError());
}
}  // namespace t18
