// Diagnostic build only. Replay both unsplit calls on the live inputs after
// joining the graph branches and before attention consumes the projections.
namespace tl18 {
struct alignas(16) Ref {
    __nv_bfloat16 qa[16*1536], kva[16*576], g[16*2048], wk[16*128], w[16*32];
    __nv_bfloat16 qb[16*3072], idx[16*4096], nope[16*16*512], rope[16*16*64];
    uint8_t q[16*1536], s[16*48];
};
static_assert(sizeof(Ref) <= 16ull * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * sizeof(float));

__global__ void compare(const Ref* ref, const __nv_bfloat16* qa, const __nv_bfloat16* kva,
                        const __nv_bfloat16* g, const __nv_bfloat16* wk, const __nv_bfloat16* w,
                        const __nv_bfloat16* qb, const __nv_bfloat16* idx,
                        const __nv_bfloat16* nope, const __nv_bfloat16* rope,
                        const uint8_t* q, const uint8_t* s, unsigned cap, const KimiStepState* state,
                        unsigned long long* counts) {
    const unsigned row = blockIdx.x;
    const unsigned m = state->active_rows;
    if (!m || m > cap) {
        if (!row && !threadIdx.x) atomicAdd(counts+1, 1ull);
        return;
    }
    if (row >= m) return;
    unsigned tested = 0, failed = 0;
    auto bytes = [&](const void* a, const void* b, unsigned size) {
        for (unsigned j = threadIdx.x; j < size; j += blockDim.x) {
            ++tested;
            const unsigned pos = row * size + j;
            failed += static_cast<const uint8_t*>(a)[pos] != static_cast<const uint8_t*>(b)[pos];
        }
    };
    bytes(ref->qa, qa, 3072u);
    bytes(ref->kva, kva, 1152u);
    bytes(ref->g, g, 4096u);
    bytes(ref->wk, wk, 256u);
    bytes(ref->w, w, 64u);
    bytes(ref->qb, qb, 6144u);
    bytes(ref->idx, idx, 8192u);
    bytes(ref->nope, nope, 16384u);
    bytes(ref->rope, rope, 2048u);
    bytes(ref->q, q, 1536u);
    bytes(ref->s, s, 48u);
    atomicAdd(counts, static_cast<unsigned long long>(tested));
    if (failed) atomicAdd(counts+1, static_cast<unsigned long long>(failed));
}

static bool check(KimiEngine& e, const LoadedLayer& l, unsigned m, cudaStream_t st,
                  const Fp8Seg* in, const Fp8Seg* query) {
    // Layer MoE scratch is idle until after attention.
    auto* r = reinterpret_cast<Ref*>(e.moe_partials);
    Fp8Seg a[]{in[0], in[1], in[2], in[3], in[4]}, b[]{query[0], query[1]};
    a[0].out = r->qa;
    a[1].out = r->kva;
    a[2].out = r->g;
    a[3].out = r->wk;
    a[4].out = r->w;
    b[0].out = r->qb;
    b[1].out = r->idx;
    if (!launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, a, 5u, KIMI_HIDDEN, e.d_state, m, nullptr,
                                  st, false)) return false;
    launch_rms_norm_quant(r->qa, l.q_norm, nullptr, r->q, r->s, 1536u, e.d_state, m, st);
    if (!launch_mxfp8_gemv_multi(r->q, r->s, b, 2u, 1536u, e.d_state, m, nullptr, st, false)) return false;
    launch_mla_absorb_q(r->qb, l.kv_b_bf16, r->nope, r->rope, e.d_state, m, st, l.wuk_stride_rows);
    compare<<<m,256,0,st>>>(r, e.mla_qa_out, e.mla_kva_out, e.qkvg_out, e.dsa_k_out, e.dsa_w_out,
                             e.mla_qb_out, e.dsa_q_out, e.mla_q_nope, e.mla_q_rope,
                             e.mla_qr_fp8, e.mla_qr_sc, m, e.d_state, e.short_counts);
    return cudaPeekAtLastError() == cudaSuccess;
}
}  // namespace tl18
