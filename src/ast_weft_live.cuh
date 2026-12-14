// A pair of adjacent fields with selector 3 becomes 4 then 5. More generally
// for any 4-slot word the inclusive number of escapes at an escape slot is
// 1..4. Adding that count turns 3 into the index of its byte within the
// second PRMT source. The other selectors remain indices 0..2 in the first.
__device__ __forceinline__ uint32_t ast_prism_sel(uint32_t c,uint32_t flags){
    const uint32_t f=flags&0x1111u;
    return (c&0x3333u)+((f*7u)&(f*0x1111u));
}
__device__ __forceinline__ uint32_t ast_prism_pair(uint32_t c,uint32_t flags){
    const uint32_t f=flags&0x11111111u;
    const uint32_t sum=f*0x11111111u;
    const uint32_t local=sum-((sum>>12)&15u)*0x11110000u;
    return (c&0x33333333u)+((f*7u)&local);
}
template<unsigned D>
__device__ __forceinline__ Z2bWords4 ast_prism_lane(uint32_t px,uint32_t py,uint32_t c,
    uint32_t lo,uint32_t hi,uint32_t t0){
    static_assert(D>=1u && D<=7u);
    const uint32_t esc=kimi_z2b::z2b_esc_mask(c);
    // Word-major order is 0,16,2,18. The prefix for a word fits in four bits.
    const uint32_t before[4]={0u,0x1111u,0x11111111u,0x11115555u};
    uint32_t pair[2]={},base=0u,out[4];
    if constexpr(D==6u || D==7u){
        pair[0]=ast_prism_pair(c,esc);
        pair[1]=ast_prism_pair(c>>2u,esc>>2u);
    }
#pragma unroll
    for(uint32_t m=0;m<4u;m++){
        const uint32_t sh=kimi_z2b::z2b_word_shift(m);
        const uint32_t f=(esc>>sh)&0x1111u;
        uint32_t sel;
        if constexpr(D==6u || D==7u) sel=pair[m>>1u]>>(16u*(m&1u));
        else sel=ast_prism_sel(c>>sh,f);
        if constexpr(D==3u || D==4u || D==6u)base=__popc(esc&before[m]);
        uint32_t v;
        if constexpr(D>=4u){
            // Only the low 16 bits of v are used. For base >= 8 the offset
            // inside hi is at most 16. The second operand cannot affect them.
            v=m?__funnelshift_r((m>=2u && base>=8u)?hi:lo,hi,4u*base):lo;
        }else v=kimi_z2b::z2b_shr64(lo,hi,4u*base);
        uint32_t spread;
        if constexpr(D==1u) spread=kimi_z2b::z2b_spread4(v);
        else spread=__byte_perm(v,v>>4u,0x5140u)&0x0F0F0F0Fu;
        const uint32_t exps=__byte_perm(t0,spread,sel);
        const uint32_t n=(m<2u?px:py)>>(4u*(m&1u));
        out[m]=kimi_z2b::z2b_word(n,exps);
        if constexpr(D!=3u && D!=4u && D!=6u)base+=((f*0x1111u)>>12u)&15u;
    }
    return {out[0],out[1],out[2],out[3]};
}

// WEFT. Adjacent pairs share one 128-bit mantissa load and one 64-bit
// selector load. The ESC stream and its half-group boundaries stay as-is.
struct AstWeftPair {
    uint2 x[2];
    uint32_t cc[2];
    __device__ __forceinline__ void load(const uint32_t* pan,uint32_t p,uint32_t lane,uint64_t pol){
        const auto* r=pan+size_t(p)*Z2B_PW;
        const uint4 a=ld_evict_v4(r+lane*4u,pol);
        const uint2 b=z2b_ld_v2(r+128u+2u*lane,pol);
        x[0]=make_uint2(a.x,a.y);x[1]=make_uint2(a.z,a.w);cc[0]=b.x;cc[1]=b.y;
    }
    template<bool PRISM>
    __device__ __forceinline__ void decode(const AstJetEsc<3>& es,uint32_t& cur,
        uint32_t p,uint32_t skip,uint32_t bits,uint32_t lane,uint32_t t0,Z2bWords4 (&w)[2])const{
        uint32_t pos[2];
        ast_jet_positions<false>(cc,p,p+2u,skip,bits,lane,cur,pos);
#pragma unroll
        for(unsigned j=0;j<2;j++){
            uint32_t lo,hi;
            es.bits64(pos[j],lo,hi);
            if constexpr(PRISM)w[j]=ast_prism_lane<4>(x[j].x,x[j].y,cc[j],lo,hi,t0);
            else w[j]=kimi_z2b::z2b_lane_decode(x[j].x,x[j].y,cc[j],lo,hi,t0);
        }
    }
};

struct AstWeftMma {
    const uint8_t *a,*sa,*sb;
    bool live,scale_live,delta;
    uint32_t base;
    __device__ __forceinline__ void setup(const uint8_t* x,const uint8_t* xs,const uint8_t* s,const uint8_t* rb,
        uint32_t r,uint32_t K,uint32_t M,uint32_t lane,bool sc4){
        uint32_t g=lane>>2u,t=lane&3u;
        uint32_t p=K>>6u;
        live=g<M;scale_live=live&&!(lane&1u);delta=sc4;
        a=x+size_t(live?g:0u)*K+16u*(t&1u)+8u*(t>>1u);
        sa=xs+size_t(scale_live?g:0u)*(2u*p);
        sb=s+size_t(r+g)*p*(sc4?1u:2u);
        base=sc4?__ldg(rb+r+g):0u;
    }
    __device__ __forceinline__ void pair(float (&c)[4],const Z2bWords4 (&w)[2],uint32_t p)const{
        const uint32_t scales_a=scale_live?__ldg(reinterpret_cast<const uint32_t*>(sa+2u*p)):0x7f7f7f7fu;
        const uint32_t scales_b=delta?__ldg(reinterpret_cast<const uint16_t*>(sb+p)):
                                   __ldg(reinterpret_cast<const uint32_t*>(sb+2u*p));
#pragma unroll
        for(unsigned j=0;j<4;j++){
            const uint2 v=live?__ldg(reinterpret_cast<const uint2*>(a+p*64u+j*32u)):make_uint2(0u,0u);
            const uint32_t sa_j=(scales_a>>(8u*j))&255u;
            const uint32_t sb_j=delta?base+((scales_b>>(4u*j))&15u):((scales_b>>(8u*j))&255u);
            uint32_t bx=(j&1u)?w[j>>1].z:w[j>>1].x,by=(j&1u)?w[j>>1].w:w[j>>1].y;
            mma_mxfp8_m16n8k32(c,v.x,0u,v.y,0u,bx,by,sa_j,sb_j);
        }
    }
};

template<unsigned U,bool PRISM>
__device__ __forceinline__ void ast_weft_walk(const uint32_t* pan,const uint32_t* b,const uint32_t* esc,
    uint32_t gs,uint32_t* sm,uint32_t s0,uint32_t mid,uint32_t s1,uint32_t t0,
    uint32_t lane,const AstWeftMma& mm,float (&c)[4]){
    AstWeftPair vec[U];
    const uint64_t pol=l2_evict_first_policy();
    const uint32_t b0=__ldg(b+gs),b1=__ldg(b+gs+2u),bits=32u*(__ldg(b+gs+1u)-b0);
#pragma unroll
    for(unsigned i=0;i<U;i++)vec[i].load(pan,s0+2u*i,lane,pol);
    AstJetEsc<3> es;
    es.begin(sm,esc,b0,b1,lane,pol);
    pdl_wait();
    uint32_t cur=0;
    for(uint32_t p=s0;p<s1;p+=2u*U){
#pragma unroll
        for(unsigned i=0;i<U;i++){
            const uint32_t q=p+2u*i;
            if(q<s1){
                Z2bWords4 w[2];
                vec[i].template decode<PRISM>(es,cur,q,mid,bits,lane,t0,w);
                if(q+2u*U<s1)vec[i].load(pan,q+2u*U,lane,pol);
                mm.pair(c,w,q);
            }
        }
    }
}

template<unsigned WN,unsigned OCC,unsigned U,bool PRISM>
__global__ __launch_bounds__(WN*128,OCC)
void ast_weft_gemv(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Z2bSegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    static_assert((WN==1 || WN==2)&&U>=1&&U<=4);
    constexpr int KS=4;
    constexpr int WK = 4;
    constexpr int ROWS_CTA = WN * 8;
    constexpr uint32_t NRING = WN*KS;

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if(M>explicit_m || M>8u){asm volatile("trap;");return;}

    __shared__ float sm_red[WK][8][ROWS_CTA + 4];
    __shared__ alignas(16) uint32_t sm_ring[NRING][OCC==4?648u:1032u];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t wi_k = warp / WN;
    const uint32_t slice=wi_k;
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
    const uint32_t P  = K >> 6u;
    uint32_t s0, s1;
    kimi_z2b::z2b_slice_panels(P, slice, s0, s1);
    const uint32_t mid = kimi_z2b::z2b_half_mid(s0, s1);

    AstWeftMma mm;
    mm.setup(xq,xs,segs.s[si].w.scale,segs.s[si].w.rbase,nr,K,M,lane,segs.s[si].w.scale4!=0u);
    const auto* pan=segs.s[si].w.panels+size_t(r8)*P*Z2B_PW;
    const uint32_t gs=r8*kimi_z2b::Z2B_GPR+2u*slice;
    float c[4]={};
    ast_weft_walk<U,PRISM>(pan,segs.s[si].w.b,segs.s[si].w.esc,gs,sm_ring[warp],
        s0,mid,s1,segs.s[si].w.t0,lane,mm,c);
    const uint32_t col_base=8u*wi_n+2u*t;
    if(mm.live){
        sm_red[slice][g][col_base]=c[0];
        sm_red[slice][g][col_base+1u]=c[1];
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

template<unsigned WN,unsigned OCC,unsigned U,bool PRISM>
cudaError_t ast_weft_launch(const uint8_t* xq, const uint8_t* xs, const Z2bSeg* segs, uint32_t num_segs,
                           uint32_t K, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    constexpr uint32_t ROWS_CTA=WN*8u;
    if(!xq || !xs || !segs || !num_segs || num_segs>Z2B_GEMV_MAX_SEGS || !d_state ||
       !explicit_m || explicit_m>8u || (K!=7168u && K!=3584u && K!=3072u && K!=2048u) ||
       z2b_mis(xq,7u) || z2b_mis(xs,3u)) return cudaErrorInvalidValue;
    for(uint32_t i=0u;i<num_segs;++i) {
        const auto& t=segs[i];
        if(!z2b_view_ok(t.w) || t.w.K!=K || !t.out || z2b_mis(t.out,1u) ||
           !t.w.weft || t.w.N>32768u || t.w.max_slice_words>(OCC==4?640u:1024u) || z2b_mis(t.w.panels,15u) || z2b_mis(t.w.scale,3u))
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
    return launch_pdl(dim3(grid),dim3(WN*128u),0u,stream,ast_weft_gemv<WN,OCC,U,PRISM>,
                      xq,xs,sp,K,d_state,explicit_m);
}

// FINCH. Identical panel pairs, selector order, MMA and slice reduction.
// Never round past the end of the ESC view, even on unaligned tails.
template<unsigned E> struct AstFinchEsc : AstJetEsc<E> {
    using AstJetEsc<E>::sm;
    __device__ __forceinline__ void load(uint32_t* buf,const uint32_t* words,
        uint32_t b0,uint32_t b1,uint32_t lane,uint64_t pol){
        if constexpr(E<=3) {
            AstJetEsc<E>::begin(buf,words,b0,b1,lane,pol);
        } else {
            const unsigned origin=b0&~3u;
            const unsigned span=b1-origin;
            sm=buf+(b0-origin);
            constexpr bool Fill=(E==5 || E==6);
            const unsigned done=Fill?((span+3u)&~3u):span;
            constexpr unsigned N=(E<=5)?4u:6u;
            for(unsigned base=0;base<span;base+=128u*N){
#pragma unroll
                for(unsigned j=0;j<N;j++){
                    const unsigned i=base+lane*4u+j*128u;
                    if(i+4u<=span){
                        const auto dst=uint32_t(__cvta_generic_to_shared(buf+i));
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
                            "r"(dst),"l"(words+origin+i):"memory");
                    } else if constexpr(Fill){
                        if(i<span){
                            const auto dst=uint32_t(__cvta_generic_to_shared(buf+i));
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
                                "r"(dst),"l"(words+origin+i),"r"(4u*(span-i)):"memory");
                        }
                    }
                }
                cp_async_commit();
            }
            if(lane<3u){
                if constexpr(!Fill){
                    const unsigned i=(span&~3u)+lane;
                    if(i<span)buf[i]=__ldg(words+origin+i);
                }
                buf[done+lane]=0u;
            }
        }
    }
    __device__ __forceinline__ void join(){
        if constexpr(E>=4){cp_async_wait<0>();__syncwarp();}
    }
};
template<bool REDUX>
__device__ __forceinline__ void ast_finch_scan(
    const uint32_t (&cc)[2],uint32_t p,uint32_t skip,uint32_t bits,
    uint32_t& cur,uint32_t (&pos)[2]){
    const uint32_t v=kimi_z2b::z2b_esc_count(cc[0])|(kimi_z2b::z2b_esc_count(cc[1])<<16u);
    uint32_t sum=v;
#pragma unroll
    for(unsigned d=1u;d<=16u;d*=2u) {
        asm("{ .reg .pred p; .reg .b32 t;\n"
            "  shfl.sync.up.b32 t|p, %0, %1, 0, 0xffffffff;\n"
            "  @p add.u32 %0, %0, t; }" : "+r"(sum) : "r"(d));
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

struct AstFinchPair {
    uint2 x[2];
    uint32_t cc[2];
    __device__ __forceinline__ void load(const uint32_t* pan,uint32_t p,uint32_t lane,uint64_t pol){
        const auto* r=pan+size_t(p)*Z2B_PW;
        const uint4 a=ld_evict_v4(r+lane*4u,pol);
        const uint2 b=z2b_ld_v2(r+128u+2u*lane,pol);
        x[0]=make_uint2(a.x,a.y);x[1]=make_uint2(a.z,a.w);cc[0]=b.x;cc[1]=b.y;
    }
    template<unsigned D,bool RED,unsigned E,bool PTX>
    __device__ __forceinline__ void decode(const AstFinchEsc<E>& es,uint32_t& cur,
        uint32_t p,uint32_t skip,uint32_t bits,uint32_t lane,uint32_t t0,Z2bWords4 (&w)[2])const{
        uint32_t pos[2];
        if constexpr(PTX)ast_finch_scan<RED>(cc,p,skip,bits,cur,pos);
        else ast_jet_positions<RED>(cc,p,p+2u,skip,bits,lane,cur,pos);
#pragma unroll
        for(unsigned j=0;j<2;j++){
            uint32_t lo,hi;
            es.bits64(pos[j],lo,hi);
            if constexpr(D)w[j]=ast_prism_lane<D>(x[j].x,x[j].y,cc[j],lo,hi,t0);
            else w[j]=kimi_z2b::z2b_lane_decode(x[j].x,x[j].y,cc[j],lo,hi,t0);
        }
    }
};

struct AstFinchMma {
    const uint8_t *a,*sa,*sb;
    bool live,scale_live,delta;
    uint32_t base;
    __device__ __forceinline__ void setup(const uint8_t* x,const uint8_t* xs,const uint8_t* s,const uint8_t* rb,
        uint32_t r,uint32_t K,uint32_t M,uint32_t lane,bool sc4){
        uint32_t g=lane>>2u,t=lane&3u;
        uint32_t p=K>>6u;
        live=g<M;scale_live=live&&!(lane&1u);delta=sc4;
        a=x+size_t(live?g:0u)*K+16u*(t&1u)+8u*(t>>1u);
        sa=xs+size_t(scale_live?g:0u)*(2u*p);
        // WEFT changes the panel pairs only. Synthetic FINCH also transposed
        // the scales, while the actual loader keeps them in row-major order.
        sb=s+size_t(r+g)*p*(sc4?1u:2u);
        base=sc4?__ldg(rb+r+g):0u;
    }
    __device__ __forceinline__ void pair(float (&c)[4],const Z2bWords4 (&w)[2],uint32_t p)const{
        const uint32_t scales_a=scale_live?__ldg(reinterpret_cast<const uint32_t*>(sa+2u*p)):0x7f7f7f7fu;
        const uint32_t scales_b=delta?__ldg(reinterpret_cast<const uint16_t*>(sb+p)):
                                   __ldg(reinterpret_cast<const uint32_t*>(sb+2u*p));
#pragma unroll
        for(unsigned j=0;j<4;j++){
            const uint2 v=live?__ldg(reinterpret_cast<const uint2*>(a+p*64u+j*32u)):make_uint2(0u,0u);
            const uint32_t sa_j=(scales_a>>(8u*j))&255u;
            const uint32_t sb_j=delta?base+((scales_b>>(4u*j))&15u):((scales_b>>(8u*j))&255u);
            uint32_t bx=(j&1u)?w[j>>1].z:w[j>>1].x,by=(j&1u)?w[j>>1].w:w[j>>1].y;
            mma_mxfp8_m16n8k32(c,v.x,0u,v.y,0u,bx,by,sa_j,sb_j);
        }
    }
};

template<unsigned U,unsigned D,bool RED,unsigned E,unsigned FK,bool PTX,unsigned EARLY,class Mma>
__device__ __forceinline__ void ast_finch_walk(const uint32_t* pan,const uint32_t* b,const uint32_t* esc,
    uint32_t gs,uint32_t* sm,uint32_t s0,uint32_t mid,uint32_t s1,uint32_t t0,
    uint32_t lane,const Mma& mm,float (&c)[4]){
    AstFinchPair vec[U];
    const uint64_t pol=l2_evict_first_policy();
    const uint32_t b0=__ldg(b+gs),b1=__ldg(b+gs+2u),bits=32u*(__ldg(b+gs+1u)-b0);
    AstFinchEsc<E> es;
    if constexpr(EARLY!=0)es.load(sm,esc,b0,b1,lane,pol);
#pragma unroll
    for(unsigned i=0;i<U;i++)vec[i].load(pan,s0+2u*i,lane,pol);
    if constexpr(EARLY==0)es.load(sm,esc,b0,b1,lane,pol);
    if constexpr(EARLY!=2)es.join();
    pdl_wait();
    if constexpr(EARLY==2)es.join();
    uint32_t cur=0;
    const uint32_t len=FK?FK/256u:s1-s0;
    for(uint32_t z=0;z<len;z+=2u*U){
#pragma unroll
        for(unsigned i=0;i<U;i++){
            const uint32_t wpos=z+2u*i,q=s0+wpos;
            if((FK && (FK/256u)%(2u*U)==0u)||wpos<len){
                Z2bWords4 w[2];
                vec[i].template decode<D,RED,E,PTX>(es,cur,q,mid,bits,lane,t0,w);
                if(wpos+2u*U<len)vec[i].load(pan,q+2u*U,lane,pol);
                mm.pair(c,w,q);
            }
        }
    }
}

template<unsigned OCC,unsigned U,unsigned D,bool RED,unsigned E,unsigned FK,bool PTX,unsigned EARLY,unsigned STRIDE>
__global__ __launch_bounds__(128,OCC)
void ast_finch_gemv(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Z2bSegPack segs,
    uint32_t K,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m)
{
    constexpr unsigned WN=1;
    static_assert(STRIDE>=648 && U>=1 && U<=4);
    if constexpr(FK)K=FK;
    constexpr int KS=4;
    constexpr int WK = 4;
    constexpr int ROWS_CTA = WN * 8;
    constexpr uint32_t NRING = WN*KS;

    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    if(M>explicit_m || M>8u){asm volatile("trap;");return;}

    __shared__ float sm_red[WK][8][ROWS_CTA + 4];
    __shared__ alignas(16) uint32_t sm_ring[NRING][STRIDE];

    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const uint32_t wi_n = warp % WN;
    const uint32_t wi_k = warp / WN;
    const uint32_t slice=wi_k;
    const uint32_t r_cta = blockIdx.x * ROWS_CTA;
    uint32_t si = 0u;
    if constexpr(FK!=2048 && FK!=3072 && FK!=3584)while (si + 1u < segs.num && r_cta >= segs.row0[si + 1u]) si++;
    // Fields are read individually (no reference into the dynamically indexed parameter pack).
    const uint32_t N = segs.s[si].w.N;
    const uint32_t n_cta=(FK==2048 || FK==3072 || FK==3584)?r_cta:r_cta-segs.row0[si];
    if (n_cta >= N) return;  // uniform per CTA
    __nv_bfloat16* Y = segs.s[si].out;

    const uint32_t n0 = n_cta + wi_n * 8u;
    const uint32_t nr = (n0 < N) ? n0 : 0u;
    const uint32_t r8 = nr >> 3u;
    const uint32_t P  = K >> 6u;
    uint32_t s0, s1;
    kimi_z2b::z2b_slice_panels(P, slice, s0, s1);
    const uint32_t mid = kimi_z2b::z2b_half_mid(s0, s1);

    AstFinchMma mm;
    mm.setup(xq,xs,segs.s[si].w.scale,segs.s[si].w.rbase,nr,K,M,lane,segs.s[si].w.scale4!=0u);
    const auto* pan=segs.s[si].w.panels+size_t(r8)*P*Z2B_PW;
    const uint32_t gs=r8*kimi_z2b::Z2B_GPR+2u*slice;
    float c[4]={};
    ast_finch_walk<U,D,RED,E,FK,PTX,EARLY>(pan,segs.s[si].w.b,segs.s[si].w.esc,gs,sm_ring[warp],
        s0,mid,s1,segs.s[si].w.t0,lane,mm,c);
    const uint32_t col_base=8u*wi_n+2u*t;
    if(mm.live){
        sm_red[slice][g][col_base]=c[0];
        sm_red[slice][g][col_base+1u]=c[1];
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

template<unsigned OCC,unsigned U,unsigned D,bool RED,unsigned E,unsigned FK,bool PTX,unsigned EARLY,unsigned STRIDE>
cudaError_t ast_finch_launch(const uint8_t* xq, const uint8_t* xs, const Z2bSeg* segs, uint32_t num_segs,
                           uint32_t K, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream) {
    constexpr uint32_t ROWS_CTA=8u;
    if((FK && K!=FK)||((FK==2048||FK==3072||FK==3584)&&num_segs!=1u))return cudaErrorInvalidValue;
    if(!xq || !xs || !segs || !num_segs || num_segs>Z2B_GEMV_MAX_SEGS || !d_state ||
       !explicit_m || explicit_m>8u || (K!=7168u && K!=3584u && K!=3072u && K!=2048u) ||
       z2b_mis(xq,7u) || z2b_mis(xs,3u)) return cudaErrorInvalidValue;
    for(uint32_t i=0u;i<num_segs;++i) {
        const auto& t=segs[i];
        if((E>=4u && z2b_mis(t.w.esc,15u)) || !z2b_view_ok(t.w) || t.w.K!=K || !t.out || z2b_mis(t.out,1u) ||
           !t.w.weft || t.w.N>32768u || t.w.max_slice_words>640u || z2b_mis(t.w.panels,15u) || z2b_mis(t.w.scale,3u))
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
    return launch_pdl(dim3(grid),dim3(128u),0u,stream,ast_finch_gemv<OCC,U,D,RED,E,FK,PTX,EARLY,STRIDE>,
                      xq,xs,sp,K,d_state,explicit_m);
}

constexpr unsigned kAstWeftMode = (KIMI_AST_WEFT == 1) ? 15u : unsigned(KIMI_AST_WEFT);
static_assert(kAstJetMode==6u && (kAstWeftMode==3u || kAstWeftMode==4u ||
              kAstWeftMode==11u || kAstWeftMode==12u ||
              (kAstWeftMode>=13u && kAstWeftMode<=15u)));
static cudaError_t ast_weft_dispatch(const uint8_t* xq, const uint8_t* xs,
                                      const Z2bSeg* segs,uint32_t n,uint32_t k,
                                      const KimiStepState* state,uint32_t m,cudaStream_t st) {
    constexpr bool prism=kAstWeftMode>=13u || (kAstWeftMode%2u)==0u;
    constexpr unsigned u=kAstWeftMode>=11u?1u:2u;
    unsigned words=0;
    for(unsigned i=0;i<n;++i) words=words<segs[i].w.max_slice_words?segs[i].w.max_slice_words:words;
    // The old reader still covers long slices, misaligned escape bases and split packs.
    bool aligned=true;
    for(unsigned i=0;i<n;++i)aligned &= !z2b_mis(segs[i].w.esc,15u);
    if(aligned && words<=640u) {
        if constexpr(kAstWeftMode==13u)
            return ast_finch_launch<4,1,4,1,7,0,1,0,648>(xq,xs,segs,n,k,state,m,st);
        if constexpr(kAstWeftMode==14u)
            return ast_finch_launch<4,1,4,1,4,0,0,0,648>(xq,xs,segs,n,k,state,m,st);
        if constexpr(kAstWeftMode==15u) {
            if(k==7168u)return ast_finch_launch<4,2,4,1,4,7168,1,0,648>(xq,xs,segs,n,k,state,m,st);
            if(n==1u && k==3584u)return ast_finch_launch<4,2,4,1,4,3584,1,0,648>(xq,xs,segs,n,k,state,m,st);
            if(n==1u && k==3072u)return ast_finch_launch<4,2,4,1,4,3072,1,0,648>(xq,xs,segs,n,k,state,m,st);
            if(n==1u && k==2048u)return ast_finch_launch<4,2,4,1,4,2048,1,0,648>(xq,xs,segs,n,k,state,m,st);
        }
    }
    // The prefetch loop uses only the actual slice length. Both paths have room
    // for the final three padding words. K/256 is even for these three K.
    if(words>640u) return ast_weft_launch<1u,2u,u,prism>(xq,xs,segs,n,k,state,m,st);
    return ast_weft_launch<1u,4u,u,prism>(xq,xs,segs,n,k,state,m,st);
}
