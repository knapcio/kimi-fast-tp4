// A warp owns a complete ESC slice. Three zero lookahead words after the
// last code cover all legal (incl. empty) 64-bit lane requests.
constexpr uint32_t AST_JET_LIMIT=1024u, AST_JET_STORAGE=AST_JET_LIMIT+8u;
template<unsigned MODE> struct AstJetEsc {
    uint32_t* sm;
    __device__ __forceinline__ void begin(uint32_t* storage,const uint32_t* words,
                uint32_t b0,uint32_t b1,uint32_t lane,uint64_t pol) {
        const uint32_t* g=words+b0;
        const uint32_t n=b1-b0;
        if constexpr(MODE==2) {
            // Both the global and shared transfer addresses become 16-B aligned.
            // Neither head nor tail is rounded outwards, including in subviews.
            const uint32_t shift=(uintptr_t(g)>>2u)&3u;
            sm=storage+shift;
            const uint32_t start=min(n,(4u-shift)&3u);
            const uint32_t stop=start+((n-start)&~3u);
#pragma unroll
            for(uint32_t j=0;j<8u;j++) {
                const uint32_t i=start+4u*(32u*j+lane);
                if(i<stop) cp_async16(sm+i,g+i);
            }
            cp_async_commit();
            if(lane<start) sm[lane]=z2b_ld_u32(g+lane,pol);
            if(lane<n-stop) sm[stop+lane]=z2b_ld_u32(g+stop+lane,pol);
            if(lane<3u) sm[n+lane]=0u;
            cp_async_wait<0>();
        } else if constexpr(MODE==3) {
            sm=storage;
            for(uint32_t base=0;base<n;base+=256u) {
#pragma unroll
                for(uint32_t j=0;j<8u;j++) {
                    const uint32_t i=base+32u*j+lane;
                    if(i<n) {
                        auto dst=uint32_t(__cvta_generic_to_shared(sm+i));
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                            ::"r"(dst),"l"(g+i):"memory");
                    }
                }
                cp_async_commit();
            }
            if(lane<3u) sm[n+lane]=0u;
            cp_async_wait<0>();
        } else {
            sm=storage;
            for(uint32_t base=0;base<n;base+=256u) {
                uint32_t v[8];
#pragma unroll
                for(uint32_t j=0;j<8u;j++) {
                    const uint32_t i=base+32u*j+lane;
                    v[j]=(i<n)?z2b_ld_u32(g+i,pol):0u;
                }
#pragma unroll
                for(uint32_t j=0;j<8u;j++) {
                    const uint32_t i=base+32u*j+lane;
                    if(i<n) sm[i]=v[j];
                }
            }
            if(lane<3u) sm[n+lane]=0u;
        }
        __syncwarp();
    }
    __device__ __forceinline__ void bits64(uint32_t pos,uint32_t& lo,uint32_t& hi) const {
        const uint32_t i=pos>>5u;
        const uint32_t a=sm[i], b=sm[i+1u], c=sm[i+2u];
        lo=kimi_z2b::z2b_funnel_r(a,b,pos&31u);
        hi=kimi_z2b::z2b_funnel_r(b,c,pos&31u);
    }
    __device__ __forceinline__ void advance(uint32_t,uint32_t,uint64_t) {}
};

// Both lanes of the packed sum are bounded by 512. Consequently no carry
// between panels is possible, even for an all-ESC batch.
template<bool REDUX>
__device__ __forceinline__ void ast_jet_positions(
    const uint32_t (&cc)[2],uint32_t p,uint32_t end,uint32_t skip,uint32_t bits,
    uint32_t lane,uint32_t& cur,uint32_t (&pos)[2]) {
    const uint32_t a=p<end?kimi_z2b::z2b_esc_count(cc[0]):0u;
    const uint32_t b=p+1u<end?kimi_z2b::z2b_esc_count(cc[1]):0u;
    const uint32_t v=a|(b<<16u);
    uint32_t sum=v;
#pragma unroll
    for(unsigned d=1u;d<=16u;d*=2u) {
        const uint32_t t=__shfl_up_sync(Z2B_FULL_MASK,sum,d);
        if(lane>=d) sum+=t;
    }
    const uint32_t pre=sum-v;
    const uint32_t total=REDUX?__reduce_add_sync(Z2B_FULL_MASK,v):__shfl_sync(Z2B_FULL_MASK,sum,31);
    if(p==skip)cur=bits;
    pos[0]=cur+4u*(pre&65535u);
    cur+=4u*(total&65535u);
    if(p+1u==skip)cur=bits;
    pos[1]=cur+4u*(pre>>16u);
    cur+=4u*(total>>16u);
}

template<unsigned ARM,class E>
__device__ __forceinline__ void ast_jet_decode(E& es, uint32_t& cur, const uint2 (&x)[Z2B_KU],
                                                 const uint32_t (&cc)[Z2B_KU], uint32_t p, uint32_t pend,
                                                 uint32_t pskip, uint32_t skip_bits, uint32_t t0, uint32_t lane,
                                                 uint64_t pol, Z2bWords4 (&w)[Z2B_KU]) {
    static_assert(Z2B_KU==2);
    uint32_t pos[Z2B_KU];
    if constexpr(ARM==1||ARM==3||ARM>=5) {
        ast_jet_positions<ARM==7>(cc,p,pend,pskip,skip_bits,lane,cur,pos);
    } else {
    const uint32_t lt = (1u << lane) - 1u;
#pragma unroll
    for (uint32_t u = 0; u < Z2B_KU; u++) {
        uint32_t tot;
        const uint32_t pre = z2b_warp_excl_count((p + u < pend) ? kimi_z2b::z2b_esc_count(cc[u]) : 0u, lt, tot);
        if (p + u == pskip) cur = skip_bits;
        pos[u] = cur + 4u * pre;
        cur += 4u * tot;
    }
    }
#pragma unroll
    for (uint32_t u = 0; u < Z2B_KU; u++) {
        if (p + u < pend) {
            uint32_t lo, hi;
            es.bits64(pos[u], lo, hi);
            w[u] = kimi_z2b::z2b_lane_decode(x[u].x, x[u].y, cc[u], lo, hi, t0);
        }
    }
    es.advance(cur, lane, pol);
}

template<unsigned ARM> struct AstJetWalk {
    const uint32_t* pan;   // row tile's first panel record
    const uint32_t* esc;
    const uint32_t* boff;
    uint32_t*       ring;
    uint32_t        pa, pb, pskip, g0, g1;
    uint32_t        t0, lane;
    uint64_t        pol;

    template <bool REG, bool STAGE, bool USE_PDL = true, class Acc>
    __device__ __forceinline__ void run(const Z2bMma& mm, Acc& c, uint4* stage) const {
        if (pa >= pb) {
            if constexpr (!STAGE && USE_PDL) pdl_wait();
            return;  // warp-uniform
        }
        uint2 xa[Z2B_KU], xb[Z2B_KU];
        uint32_t ca[Z2B_KU], cb[Z2B_KU];
        // Start-up: both plane batches, then the range offsets, then every escape window in flight.
        // All startup reads touch only immutable Z2B weights, so they overlap the predecessor before pdl_wait().
        z2b_load_planes(pan, pa, pb, lane, pol, xa, ca);
        z2b_load_planes(pan, pa + Z2B_KU, pb, lane, pol, xb, cb);
        const uint32_t b0 = __ldg(boff + g0), b1 = __ldg(boff + g1);
        const uint32_t skip_bits = (pskip != Z2B_NO_SKIP) ? 32u * (__ldg(boff + g0 + 1u) - b0) : 0u;
        static_assert(!REG && !STAGE);
        constexpr unsigned MODE=ARM<=1?0u:(ARM<=3?1u:(ARM==6?3u:2u));
        using Esc=typename std::conditional<MODE==0u,Z2bEsc<false>,AstJetEsc<MODE>>::type;
        Esc es;
        es.begin(ring, esc, b0, b1, lane, pol);
        if constexpr (!STAGE && USE_PDL) pdl_wait();
        uint32_t cur = 0u;
        auto batch = [&](const uint2 (&x)[Z2B_KU], const uint32_t (&cc)[Z2B_KU], uint32_t p) {
            Z2bWords4 w[Z2B_KU];
            ast_jet_decode<ARM>(es, cur, x, cc, p, pb, pskip, skip_bits, t0, lane, pol, w);
#pragma unroll
            for (uint32_t u = 0; u < Z2B_KU; u++) {
                if (p + u >= pb) break;
                if (STAGE) {
                    stage[size_t(p + u - pa) * 32u + lane] = make_uint4(w[u].x, w[u].y, w[u].z, w[u].w);
                } else {
                    mm.panel(c, w[u], p + u);
                }
            }
        };
        // Each buffer is reloaded right after it is consumed: KU..2KU panels stay in flight.
        for (uint32_t p = pa; p < pb; p += 2u * Z2B_KU) {
            batch(xa, ca, p);
            if (p + 2u * Z2B_KU < pb) z2b_load_planes(pan, p + 2u * Z2B_KU, pb, lane, pol, xa, ca);
            if (p + Z2B_KU < pb) batch(xb, cb, p + Z2B_KU);
            if (p + 3u * Z2B_KU < pb) z2b_load_planes(pan, p + 3u * Z2B_KU, pb, lane, pol, xb, cb);
        }
    }
};

template<unsigned ARM>
__global__ __launch_bounds__(256,2)
void ast_jet_gemv(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Z2bSegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    constexpr int WN=2, KS=4;
    constexpr bool REG=false;
    static_assert(ARM>=1 && ARM<=7);
    static_assert(KS == 4 || KS == 8, "KS is 4 (one warp per slice) or 8 (warp pair per slice)");
    constexpr int WK = 4;
    constexpr int ROWS_CTA = WN * 8;
    constexpr uint32_t NRING = REG ? 1u : uint32_t(WN * KS);

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if (M > KIMI_MAX_DECODE_M) M = KIMI_MAX_DECODE_M;

    __shared__ float sm_red[WK][16][ROWS_CTA + 4];
    __shared__ alignas(16) uint32_t sm_ring[NRING][ARM==1?Z2B_RW:AST_JET_STORAGE];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t wi_k = warp / WN;
    const uint32_t slice = (KS == 8) ? (wi_k >> 1u) : wi_k;
    const uint32_t half = (KS == 8) ? (wi_k & 1u) : 0u;

    const uint32_t r_cta = blockIdx.x * ROWS_CTA;
    uint32_t si = 0u;
    while (si + 1u < segs.num && r_cta >= segs.row0[si + 1u]) si++;
    // Fields are read individually (no reference into the dynamically indexed parameter pack).
    const uint32_t N = segs.s[si].w.N;
    const uint32_t n_cta = r_cta - segs.row0[si];
    if (n_cta >= N) return;  // uniform per CTA
    __nv_bfloat16* Y = segs.s[si].out;

    const uint32_t n0 = n_cta + wi_n * 8u;
    const uint32_t nr = (n0 < N) ? n0 : 0u;
    const uint32_t r8 = nr >> 3u;
    const uint32_t KB = K >> 5u;
    const uint32_t P  = K >> 6u;
    uint32_t s0, s1;
    kimi_z2b::z2b_slice_panels(P, slice, s0, s1);
    const uint32_t mid = kimi_z2b::z2b_half_mid(s0, s1);

    // UE8M0 weight scales of output row nr + g: 4-bit deltas D[N][P] over row_base, or raw S[N][K/32].
    Z2bMma mm;
    const uint32_t srow_n = min(nr + g, N - 1u);
    mm.sc4 = (segs.s[si].w.scale4 != 0u);
    mm.srow = segs.s[si].w.scale + uint64_t(srow_n) * (mm.sc4 ? P : KB);
    mm.sbase = mm.sc4 ? uint32_t(__ldg(segs.s[si].w.rbase + srow_n)) : 0u;
    const uint32_t off = 16u * (t & 1u) + 8u * (t >> 1u);
    mm.t = t;
    mm.live0 = (g < M);
    mm.live1 = (g + 8u < M);
    const bool odd = (lane & 1u) != 0u;
    mm.arow0 = xq + uint64_t(mm.live0 ? g : 0u) * K + off;
    mm.arow1 = xq + uint64_t(mm.live1 ? (g + 8u) : 0u) * K + off;
    mm.srowa = xs + uint64_t(odd ? (mm.live1 ? g + 8u : 0u) : (mm.live0 ? g : 0u)) * KB;
    mm.slive = odd ? mm.live1 : mm.live0;

    AstJetWalk<ARM> wk;
    wk.pan = segs.s[si].w.panels + size_t(r8) * P * Z2B_PW;
    wk.esc = segs.s[si].w.esc;
    wk.boff = segs.s[si].w.b;
    wk.ring = sm_ring[REG ? 0u : warp];
    wk.t0 = segs.s[si].w.t0;
    wk.lane = lane;
    wk.pol = l2_evict_first_policy();
    const uint32_t gs = r8 * kimi_z2b::Z2B_GPR + 2u * slice;  // slice's first half-group
    uint4* stage=nullptr;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    wk.pa=s0; wk.pb=s1; wk.pskip=mid; wk.g0=gs; wk.g1=gs+2u;
    wk.template run<false,false>(mm,c,stage);

    // Identical split-K partial store and WK-ordered reduction as the raw kernel.
    const uint32_t col_base = wi_n * 8u + 2u * t;
    if (half == 0u) {
        if (mm.live0) {
            sm_red[slice][g][col_base]      = c[0];
            sm_red[slice][g][col_base + 1u] = c[1];
        }
        if (mm.live1) {
            sm_red[slice][g + 8u][col_base]      = c[2];
            sm_red[slice][g + 8u][col_base + 1u] = c[3];
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    const uint32_t total_out = M * ROWS_CTA;
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        const uint32_t r = idx / ROWS_CTA;
        const uint32_t lc = idx - r * ROWS_CTA;
        const uint32_t col = n_cta + lc;
        if (col < N) {
            float sum = sm_red[0][r][lc];
#pragma unroll
            for (int k = 1; k < WK; k++) sum += sm_red[k][r][lc];
            Y[uint64_t(r) * N + col] = __float2bfloat16_rn(sum);
        }
    }
}

template<unsigned ARM>
cudaError_t ast_jet_launch(const uint8_t* xq, const uint8_t* xs, const Z2bSeg* segs, uint32_t num_segs,
                           uint32_t K, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    constexpr uint32_t ROWS_CTA=16u;
    if(!xq || !xs || !segs || !num_segs || num_segs>Z2B_GEMV_MAX_SEGS || !d_state ||
       !explicit_m || explicit_m>8u || (K!=7168u && K!=3584u && K!=3072u && K!=2048u) ||
       z2b_mis(xq,7u) || z2b_mis(xs,1u)) return cudaErrorInvalidValue;
    for(uint32_t i=0u;i<num_segs;++i) {
        const auto& t=segs[i];
        if(!z2b_view_ok(t.w) || t.w.K!=K || !t.out || z2b_mis(t.out,1u) ||
           t.w.N>32768u || (ARM>1u && t.w.max_slice_words>AST_JET_LIMIT))
            return cudaErrorInvalidValue;
    }
    Z2bSegPack sp{};
    sp.num = num_segs;
    sp.row0[0] = 0u;
    for (uint32_t i = 0u; i < num_segs; i++) {
        sp.s[i] = Z2bSegDev{segs[i].w, segs[i].out};
        uint32_t next_r = sp.row0[i] + segs[i].w.N;
        if (i + 1u < num_segs) next_r = ((next_r + ROWS_CTA - 1u) / ROWS_CTA) * ROWS_CTA;
        sp.row0[i + 1u] = next_r;
    }
    const uint32_t total_n = sp.row0[num_segs];
    if (!total_n) return cudaErrorInvalidValue;
    const uint32_t grid = (total_n + ROWS_CTA - 1u) / ROWS_CTA;
    return launch_pdl(dim3(grid),dim3(256u),0u,stream,ast_jet_gemv<ARM>,
                      xq,xs,sp,K,d_state,explicit_m);
}

// Validation of pointers, shapes and alignment is still performed by the public dispatcher.
static bool ast_jet_match(const Z2bSeg* segs,uint32_t n,uint32_t K,const KimiStepState* state,
                           uint32_t rows,cudaStream_t stream,const Z2bGemvPlan* force) {
    const AstJetTag tag=ast_jet_tag();
    if(force || !state || !stream || stream!=tag.stream || state!=tag.state || rows!=tag.rows ||
       !l18::allowed_rows(rows, KIMI_L18_FINCH && tag.long_c1) || !n || n>Z2B_GEMV_MAX_SEGS) return false;
    uint32_t total=0;
    for(uint32_t i=0;i<n;++i) {
        const auto& w=segs[i].w;
        if(w.max_slice_words>AST_JET_LIMIT || w.N>12288u) return false;
#if KIMI_AST_WEFT
        if(!w.weft || z2b_mis(w.panels,15u) || z2b_mis(w.scale,3u)) return false;
#endif
        total+=w.N;
    }
    // The usual Z2B registry may split off raw FA, B or WK tensors.
    constexpr uint32_t kQkvg = 4u * KIMI_KDA_OUT_TP6;
    const uint32_t bit=K==7168u && (total==kQkvg || total==kQkvg+KIMI_HEADS_TP6 ||
                                    total==kQkvg+128u || total==kQkvg+128u+KIMI_HEADS_TP6) ? 1u :
                       K==7168u && (total==2112u+KIMI_KDA_OUT_TP6 || total==2240u+KIMI_KDA_OUT_TP6) ? 2u :
                       K==3584u && (total==1184u || total==1216u || total==1792u) ? 4u :
                       K==KIMI_KDA_OUT_TP6 && total==7168u ? 8u : 0u;
#if KIMI_AST_GLINT
    const bool separate_gate=K==7168u && (total==KIMI_KDA_OUT_TP6 || total==KIMI_KDA_OUT_TP6+128u) && (KIMI_AST_JET_MASK&2u);
    if(!separate_gate && !(bit & KIMI_AST_JET_MASK)) return false;
#else
    if(!(bit & KIMI_AST_JET_MASK)) return false;
#endif
    const auto pl=z2b_gemv_plan(segs,n,K);
    return pl.wn==2u && pl.ks==4u && !pl.reg;
}
