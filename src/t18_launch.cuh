namespace t18 {
cudaError_t project(const uint8_t* xq, const uint8_t* xs, Fp8Seg dp, const __nv_bfloat16* x,
                    const __nv_bfloat16* wr, float* logits, uint32_t nr, const KimiStepState* state,
                    uint32_t cap, cudaStream_t st);
cudaError_t norm(const AttnResPtrs& ap, const __nv_bfloat16* rn, const __nv_bfloat16* rp,
          const __nv_bfloat16* on, __nv_bfloat16* x, uint8_t* q, uint8_t* s,
          const KimiStepState* state, uint32_t cap, cudaStream_t st);
void top(const float* logits, const float* bias, uint32_t offset, uint32_t count,
         RouterCand* dst, const KimiStepState* state, uint32_t cap, cudaStream_t st);

static bool resolve(KimiEngine& e, const LoadedLayer& l, uint32_t cap, Fp8Seg& dp) {
    if (!e.cms_bf16 || turbo_profile() != kTurboProfileHybrid || !e.norm_bf16 ||
        !e.norm_fp8 || !e.norm_sc || !e.moe_partials) return false;
    const int cfg = turbo_w6a8_gemv_default_cfg(l.down_count, KIMI_HIDDEN, KIMI_MAX_DECODE_M);
    if (!shape(cap, l.down_count, l.router_count, e.cfg.world_size, turbo_w6a8_gemv_cfg_wk(cfg))) return false;
    // The W6 registry can relocate the payload. Resolve both pointers, even
    // when the original key itself looks like a suitably aligned address.
    dp.N = l.down_count;
    dp.out = e.down_lat_local;
    return turbo_resolve(l.w_down_proj, l.s_down_proj, dp.N, KIMI_HIDDEN, &dp.w, &dp.s) == kTurboKeyW6 &&
        dp.w && dp.s && !(uintptr_t(dp.w) & 7u) && !(uintptr_t(dp.s) & 15u) && !(uintptr_t(l.w_router) & 15u);
}

static void run(KimiEngine& e, const LoadedLayer& l, const AttnResPtrs& ap,
                uint32_t cap, cudaStream_t st, Fp8Seg dp) {
    if (norm(ap, l.mlp_res_norm, l.mlp_res_proj, l.post_attn_ln,
         e.norm_bf16, e.norm_fp8, e.norm_sc, e.d_state, cap, st) != cudaSuccess) return;
    const auto rc = project(e.norm_fp8, e.norm_sc, dp, e.norm_bf16, l.w_router,
                            e.router_scr, l.router_count, e.d_state, cap, st);
    if (rc != cudaSuccess) { latch_launch_error(rc); return; }
    top(e.router_scr, l.router_bias, l.router_offset, l.router_count, e.router_local_cands,
        e.d_state, cap, st);
#if KIMI_T18_RIDES == 2
    check(e, l, ap, cap, st);
#endif
}
}  // namespace t18
