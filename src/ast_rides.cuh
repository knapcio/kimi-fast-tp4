#ifndef KIMI_AST_RIDES_OCC
#define KIMI_AST_RIDES_OCC 4
#endif
// Specialization for the raw TP6 down projection and the local BF16 router.
// Exact split-K order is preserved for both, including the router's 4 x 224 output stride.
// The only reads preceding pdl_wait() are immutable packed weights and scales.
template<int NC, int SH>
__global__ __launch_bounds__(128,SH>=8 ? KIMI_AST_RIDES_OCC : 3)
void ast_rides(
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, Fp8Seg dp,
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wr,
    float* __restrict__ out_logits, uint32_t nr, const KimiStepState* __restrict__ state)
{
    static_assert(KIMI_HIDDEN==7168u && KIMI_EXPERTS==896u && (SH==0 || SH==8));
    constexpr uint32_t K=7168u, P=112u, KB=224u;
    const uint32_t tile=blockIdx.x, tid=threadIdx.x, warp=tid>>5u, lane=tid&31u;
    const uint32_t ndown=dp.N/8u;
    const uint64_t pol=l2_evict_first_policy();
    __shared__ uint4 sm_w[(SH?SH:1)*128];
    if(tile>=ndown) {
        // Each warp computes two consecutive split-K results of one expert.
        // At SH=8 the second split owns the same SRAM as the disjoint Down CTAs.
        const uint32_t e=(tile-ndown)*2u+(warp&1u), sk0=(warp&2u);
        if(e>=nr) { pdl_wait(); return; }
        constexpr unsigned rw=SH?7u:14u;
        uint4 w[rw];
        if constexpr(SH!=0) {
#pragma unroll
            for(uint32_t j=7u;j<14u;++j)
                cp_async16(sm_w+(j-7u)*128u+tid,wr+uint64_t(e)*K+(sk0*7u+j)*256u+lane*8u);
            cp_async_commit();
        }
#pragma unroll
        for(uint32_t j=0u;j<rw;++j)
            w[j]=ld_evict_v4(wr+uint64_t(e)*K+(sk0*7u+j)*256u+lane*8u,pol);
        pdl_wait();
        if constexpr(SH!=0) cp_async_wait<0>(); // same-thread read only
        const uint32_t m=state->active_rows;
        if(!m) return;
#pragma unroll
        for(uint32_t sk=0u;sk<2u;++sk) {
            float acc[NC]={};
#pragma unroll
            for(uint32_t j=0u;j<7u;++j) {
                const uint32_t k=((sk0+sk)*7u+j)*256u+lane*8u;
                uint4 wv;
                if constexpr(SH!=0) wv=sk?sm_w[j*128u+tid]:w[j];
                else wv=w[sk*7u+j];
                const auto* w2=reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
                for(uint32_t r=0u;r<NC;++r) {
                    const uint4 xv=*reinterpret_cast<const uint4*>(x+(r<m?r:0u)*K+k);
                    const auto* x2=reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for(int i=0;i<4;i++) {
                        acc[r]=fmaf(__bfloat162float(x2[i].x),__bfloat162float(w2[i].x),acc[r]);
                        acc[r]=fmaf(__bfloat162float(x2[i].y),__bfloat162float(w2[i].y),acc[r]);
                    }
                }
            }
#pragma unroll
            for(uint32_t r=0u;r<NC;++r) {
                const float v=warp_sum_f32(acc[r]);
                if(!lane && r<m) out_logits[r*KIMI_EXPERTS+(sk0+sk)*224u+e]=v;
            }
        }
        return;
    }
    const uint32_t g=lane>>2u, t=lane&3u, p0=warp*28u;
    __shared__ uint4 sm_s[112];
    __shared__ float sm_red[4][8][12];
    const uint8_t *base=dp.w+(tile*P+p0)*512u+lane*16u;
    if(tid<112u) cp_async16(sm_s+tid,dp.s+tile*8u*KB+tid*16u);
#pragma unroll
    for(int u=0;u<SH;++u) cp_async16(sm_w+u*128+tid,base+(u+28-SH)*512);
    cp_async_commit();
    uint4 reg[28-SH];
#pragma unroll
    for(int u=0;u<28-SH;++u) reg[u]=ld_evict_v4(base+u*512,pol);
    pdl_wait();
    const uint32_t m=state->active_rows;
    cp_async_wait<0>();
    __syncthreads();
    if(!m) return;
    const uint8_t *aq=xq+(g<m?g:0u)*K+16u*(t&1u)+8u*(t>>1u);
    const uint8_t *as=xs+(g<m?g:0u)*KB;
    const uint16_t *bs=reinterpret_cast<const uint16_t*>(sm_s)+g*P;
    float c[4]={};
#pragma unroll
    for(int u=0;u<28;++u) {
        const uint32_t p=p0+u;
        uint4 w;
        if(u<28-SH) w=reg[u]; else w=sm_w[(u-28+SH)*128+tid];
        const bool lo=t<2u;
        const uint32_t sx=__shfl_xor_sync(0xffffffffu,lo?w.z:w.x,2);
        const uint32_t sy=__shfl_xor_sync(0xffffffffu,lo?w.w:w.y,2);
        const uint2 a0=*reinterpret_cast<const uint2*>(aq+p*64u);
        const uint2 a1=*reinterpret_cast<const uint2*>(aq+p*64u+32u);
        const uint32_t sa=(lane&1u)?0x7f7fu:uint32_t(reinterpret_cast<const uint16_t*>(as)[p]);
        const uint32_t sb=bs[p];
        mma_mxfp8_m16n8k32(c,a0.x,0u,a0.y,0u,lo?w.x:sx,lo?w.y:sy,sa&255u,sb&255u);
        mma_mxfp8_m16n8k32(c,a1.x,0u,a1.y,0u,lo?sx:w.z,lo?sy:w.w,sa>>8u,sb>>8u);
    }
    sm_red[warp][g][t*2u]=c[0];
    sm_red[warp][g][t*2u+1u]=c[1];
    __syncthreads();
    if(tid<m*8u) {
        const uint32_t r=tid>>3u,j=tid&7u;
        float sum=sm_red[0][r][j];
#pragma unroll
        for(int s=1;s<4;++s) sum+=sm_red[s][r][j];
        dp.out[r*dp.N+tile*8u+j]=__float2bfloat16_rn(sum);
    }
}

template<int SH>
static cudaError_t ast_launch_rides(
    const uint8_t* xq, const uint8_t* xs, Fp8Seg dp,
    const __nv_bfloat16* x, const __nv_bfloat16* wr, const float* bias,
    uint32_t offset,uint32_t nr, RouterCand* top,float* scratch,
    const KimiStepState* state, uint32_t m, cudaStream_t stream)
{
    auto fn=m==4u?ast_rides<4,SH>:(m==6u?ast_rides<6,SH>:ast_rides<8,SH>);
    cudaError_t err=launch_pdl(dim3(dp.N/8u+(nr+1u)/2u),dim3(128u),0u,stream,
        fn,xq,xs,dp,x,wr,scratch,nr,state);
    if(err!=cudaSuccess) return err;
    kimi_router_local_topk16_kernel<<<m,256,0,stream>>>(scratch,bias,offset,nr,top,state,m);
    return cudaPeekAtLastError();
}
