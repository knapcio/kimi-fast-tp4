#pragma once
// Included once after WEFT15, inside namespace kimi. A 16-row activation tile
// needs both halves of operand A. Reuse exactly the FINCH panel reconstruction.
struct B18FinchMma {
    const uint8_t *a0, *a1, *sa, *sb;
    bool lo, hi, slive, delta;
    unsigned base;
    __device__ __forceinline__ void setup(const uint8_t* x, const uint8_t* scales,
        const uint8_t* s, const uint8_t* rb, unsigned r, unsigned k, unsigned m, unsigned lane, bool sc4) {
        const unsigned g = lane >> 2u, t = lane & 3u, p = k / 64;
        const unsigned off = 16u * (t & 1u) + 8u * (t >> 1u);
        lo = g < m;
        hi = g + 8u < m;
        const unsigned row = g + (lane & 1u) * 8u;
        slive = row < m;
        delta = sc4;
        a0 = x + (lo ? g : 0u) * k + off;
        a1 = x + (hi ? g + 8u : 0u) * k + off;
        sa = scales + (slive ? row : 0u) * 2u * p;
        sb = s + size_t(r + g) * p * (sc4 ? 1u : 2u);
        base = sc4 ? __ldg(rb + r + g) : 0u;
    }
    __device__ __forceinline__ void pair(float (&c)[4], const Z2bWords4 (&w)[2], unsigned p) const {
        const unsigned scales = slive ? __ldg(reinterpret_cast<const uint32_t*>(sa + 2u*p)) : 0x7f7f7f7fu;
        const unsigned weights = delta ? __ldg(reinterpret_cast<const uint16_t*>(sb + p))
                                       : __ldg(reinterpret_cast<const uint32_t*>(sb + 2u*p));
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned off = p*64u + j*32u;
            const uint2 v = lo ? __ldg(reinterpret_cast<const uint2*>(a0 + off)) : make_uint2(0u,0u);
            const uint2 z = hi ? __ldg(reinterpret_cast<const uint2*>(a1 + off)) : make_uint2(0u,0u);
            const unsigned sbj = delta ? base + ((weights >> (4u*j)) & 15u) : ((weights >> (8u*j)) & 255u);
            const auto& b = w[j >> 1];
            mma_mxfp8_m16n8k32(c,v.x,z.x,v.y,z.y,(j&1) ? b.z : b.x,(j&1) ? b.w : b.y,
                                (scales >> (8u*j)) & 255u,sbj);
        }
    }
};

template<unsigned K>
__global__ __launch_bounds__(128,4)
void b18_finch_gemv(const uint8_t* x, const uint8_t* xs, Z2bSegPack pack,
                    const KimiStepState* state, unsigned cap) {
    constexpr unsigned P = K / 64u;
    static_assert(K == 2048 || K == 3584 || K == 7168);
    const unsigned m = state->active_rows;
    if (!m) return;
    if (m > cap || m > 16u) { asm volatile("trap;"); return; }
    __shared__ float sum[4][16][12];
    __shared__ alignas(16) uint32_t ring[4][648];
    const unsigned tile = blockIdx.x * 8u;
    unsigned i = 0u;
    if constexpr (K == 7168) while (i+1u < pack.num && tile >= pack.row0[i+1u]) ++i;
    const unsigned n = pack.s[i].w.N, r = tile - pack.row0[i];
    if (r >= n) return;
    const unsigned slice = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    unsigned begin, end;
    kimi_z2b::z2b_slice_panels(P, slice, begin, end);
    const unsigned mid = kimi_z2b::z2b_half_mid(begin,end);
    B18FinchMma mm;
    mm.setup(x,xs,pack.s[i].w.scale,pack.s[i].w.rbase,r,K,m,lane,pack.s[i].w.scale4 != 0u);
    const unsigned gs = (r/8u)*kimi_z2b::Z2B_GPR + 2u*slice;
    float c[4] = {};
    ast_finch_walk<2,4,true,4,K,true,0>(pack.s[i].w.panels + size_t(r/8u)*P*Z2B_PW,
        pack.s[i].w.b,pack.s[i].w.esc,gs,ring[slice],begin,mid,end,pack.s[i].w.t0,lane,mm,c);
    if (mm.lo) {
        sum[slice][g][2*t] = c[0];
        sum[slice][g][2*t+1] = c[1];
    }
    if (mm.hi) {
        sum[slice][g+8][2*t] = c[2];
        sum[slice][g+8][2*t+1] = c[3];
    }
    __syncthreads();
    pdl_launch_dependents();
    const unsigned row = threadIdx.x / 8u, col = threadIdx.x & 7u;
    if (row < m) {
        float v = sum[0][row][col];
#pragma unroll
        for (unsigned j = 1; j < 4; ++j) v += sum[j][row][col];
        pack.s[i].out[size_t(row)*n+r+col] = __float2bfloat16_rn(v);
    }
}

// Input validation has already run in launch_z2b_mxfp8_gemv_multi.
// All unsupported pack and alignment cases stay with the ordinary launcher.
static bool b18_finch_pack(Z2bSegPack& pack, const Z2bSeg* segs, unsigned count, unsigned k) {
    if (!count || count > Z2B_GEMV_MAX_SEGS || (k != 7168 && count != 1)) return false;
    pack.num = count;
    for (unsigned i = 0; i < count; ++i) {
        const auto& w = segs[i].w;
        if (!w.weft || !w.N || w.N > 8192u || (w.N & 7u) || w.max_slice_words > 640u ||
            z2b_mis(w.panels,15u) || z2b_mis(w.scale,3u) || z2b_mis(w.esc,15u)) return false;
        pack.s[i] = Z2bSegDev{w, segs[i].out};
        pack.row0[i+1u] = pack.row0[i] + w.N;
    }
    const unsigned n = pack.row0[count];
    const unsigned mask = k == 7168 && (n==8192 || n==8208 || n==8320 || n==8336) ? 1u :
                          k == 7168 && (n==4160 || n==4288) ? 2u :
                          k == 3584 && (n==1184 || n==1216) ? 4u :
                          k == 2048 && n==7168 ? 8u : 0u;
    const auto plan = z2b_gemv_plan(segs,count,k);
    return (mask & KIMI_AST_JET_MASK) && plan.wn == 2 && plan.ks == 4 && !plan.reg;
}
