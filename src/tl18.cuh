// Included in namespace kimi. Captured C1 graph only. Keep the two original
// reduction shapes when moving Qb, absorption and G behind the DSA fork.
namespace tl18 {
struct Plan {
    W6Seg input[3]{}, query[2]{};
    int in_cfg = -1, q_cfg = -1;

    static bool resolve(const Fp8Seg& src, unsigned k, W6Seg& dst) {
        dst.out = src.out;
        dst.N = src.N;
        return src.w && src.s && dst.out &&
            turbo_resolve(src.w, src.s, src.N, k, &dst.w6, &dst.s6) == kTurboKeyW6 &&
            dst.w6 && dst.s6 && !(reinterpret_cast<uintptr_t>(dst.w6) & 7u) &&
            !(reinterpret_cast<uintptr_t>(dst.s6) & 1u);
    }

    bool prepare(const KimiEngine& e, const LoadedLayer& l, unsigned m, cudaStream_t st,
                 bool graph, bool decode, bool remote, const Fp8Seg* in, unsigned n, const Fp8Seg* q) {
        if (!graph || !decode || !remote || !e.turbo || !e.rdma_enabled || !e.tp6_sharded_moe_dense ||
            e.cfg.world_size != 6u || e.weights_v7_repacked || !e.d_state || !m || m > 16u ||
            !st || st != e.stream_main || !e.stream_side || st == e.stream_side || !e.ev_split ||
            !e.ev_join || e.ev_split == e.ev_join || !e.moe_partials || !l.kv_b_bf16 ||
            turbo_profile() != kTurboProfileHybrid || n != 5u ||
            in[0].N != 1536u || in[1].N != 576u || in[2].N != 2048u ||
            in[3].N != 128u || in[4].N != 32u || q[0].N != 3072u || q[1].N != 4096u) return false;
        // The raw MXFP8 remainder must still be dispatched as one pair.
        for (unsigned i = 3; i < 5; ++i) {
            const uint8_t *w = nullptr, *s = nullptr;
            if (!in[i].w || !in[i].s || !in[i].out ||
                turbo_resolve(in[i].w, in[i].s, in[i].N, KIMI_HIDDEN, &w, &s) != 0) return false;
        }
        for (unsigned i = 0; i < 3; ++i) if (!resolve(in[i], KIMI_HIDDEN, input[i])) return false;
        for (unsigned i = 0; i < 2; ++i) if (!resolve(q[i], 1536u, query[i])) return false;
        // Auto-selecting from the split 2112/2048 columns would change WK16 to WK8.
        in_cfg = turbo_w6a8_gemv_default_cfg(4160u, KIMI_HIDDEN, KIMI_MAX_DECODE_M);
        q_cfg = turbo_w6a8_gemv_default_cfg(7168u, 1536u, KIMI_MAX_DECODE_M);
        return turbo_w6a8_gemv_cfg_wk(in_cfg) == 16 && turbo_w6a8_gemv_cfg_wk(q_cfg) == 8;
    }

    bool early(KimiEngine& e, const LoadedLayer& l, unsigned m, const Fp8Seg* in, cudaStream_t st) const {
        if (launch_w6a8_gemv_multi_err(e.norm_fp8, e.norm_sc, input, 2u, KIMI_HIDDEN, e.d_state, m, st,
                                        in_cfg) != cudaSuccess ||
            !launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, in + 3, 2u, KIMI_HIDDEN, e.d_state, m,
                                      nullptr, st, false)) return false;
        launch_rms_norm_quant(e.mla_qa_out, l.q_norm, nullptr, e.mla_qr_fp8, e.mla_qr_sc, 1536u, e.d_state, m, st);
        return launch_w6a8_gemv_multi_err(e.mla_qr_fp8, e.mla_qr_sc, query + 1, 1u, 1536u, e.d_state, m,
                                           st, q_cfg) == cudaSuccess;
    }

    bool late(KimiEngine& e, const LoadedLayer& l, unsigned m, cudaStream_t st) const {
        const auto side = e.stream_side;
        if (cudaStreamWaitEvent(side, e.ev_split, 0) != cudaSuccess) return false;
        bool ok = launch_w6a8_gemv_multi_err(e.mla_qr_fp8, e.mla_qr_sc, query, 1u, 1536u, e.d_state, m,
                                              side, q_cfg) == cudaSuccess;
        if (ok) {
            launch_mla_absorb_q(e.mla_qb_out, l.kv_b_bf16, e.mla_q_nope, e.mla_q_rope, e.d_state, m, side,
                                l.wuk_stride_rows);
            ok = launch_w6a8_gemv_multi_err(e.norm_fp8, e.norm_sc, input + 2, 1u, KIMI_HIDDEN, e.d_state, m,
                                             side, in_cfg) == cudaSuccess;
        }
        // Rejoin a captured side stream even if a projection failed.
        return cudaEventRecord(e.ev_join, side) == cudaSuccess &&
               cudaStreamWaitEvent(st, e.ev_join, 0) == cudaSuccess && ok;
    }
};
}  // namespace tl18
