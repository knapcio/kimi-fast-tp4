// Included in kernels_turbo_w6a8.cu, inside kimi's anonymous namespace.
// Use the original W6 unpack and MMA instructions, with the original eight
// partials. The router has its own four partials at stride 224. No inputs
// produced by the preceding normalization may be read before pdl_wait().
static_assert(kW6TileBytes == 384u && kW6HiOffset == 256u && KIMI_HIDDEN == 7168u);
static_assert(KIMI_EXPERTS == 896u && KIMI_TOP_K == 16u);

template<unsigned CAP>
__global__ __launch_bounds__(256, 2)
void t18_project(const uint8_t* xq, const uint8_t* xs, Fp8Seg dp,
                 const __nv_bfloat16* x, const __nv_bfloat16* wr,
                 float* logits, uint32_t nr, const KimiStepState* state) {
    constexpr unsigned K = 7168, KB = 224;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned blocks = (nr + 1u) / 2u;
    const uint64_t pol = l2_evict_first_policy();
    if (blockIdx.x < blocks) {
        const unsigned e = t18::expert(blockIdx.x, warp);
        if (e >= nr) { pdl_wait(); return; }
        // A single router split per warp bounds the live weights to 28
        // registers. Keep the activation row loop rolled across the bucket.
        const unsigned sk = t18::split(warp);
        uint4 w[7];
#pragma unroll
        for (unsigned j = 0; j < 7; ++j)
            w[j] = ld_evict_v4(wr + e*K + t18::router_k(sk, j, lane), pol);
        pdl_wait();
        const unsigned m = state->active_rows;
        if (!m || m > CAP) return;
#pragma unroll 1
        for (unsigned r = 0; r < m; ++r) {
            float acc = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 7; ++j) {
                const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&w[j]);
                const unsigned k = t18::router_k(sk, j, lane);
                const uint4 xv = *reinterpret_cast<const uint4*>(x + r*K + k);
                const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc = fmaf(__bfloat162float(xp[q].x), __bfloat162float(wp[q].x), acc);
                    acc = fmaf(__bfloat162float(xp[q].y), __bfloat162float(wp[q].y), acc);
                }
            }
            const float v = warp_sum_f32(acc);
            if (!lane) logits[r*KIMI_EXPERTS + sk*224u + e] = v;
        }
        return;
    }

    const unsigned tile = blockIdx.x - blocks;
    const unsigned g = lane >> 2, t = lane & 3;
    __shared__ uint4 scales[112];
    __shared__ float partial[8][CAP][12];
    if (tid < 112u) cp_async16(scales + tid, dp.s + tile*8u*KB + tid*16u);
    cp_async_commit();
    uint2 lo[14];
    uint32_t hi[14];
#pragma unroll
    for (unsigned i = 0; i < 14; ++i) {
        const auto* p = dp.w + t18::tile_offset(tile, warp, i);
        lo[i] = ld_evict_lo(p + lane*8u, pol);
        hi[i] = ld_evict_hi(p + kW6HiOffset + lane*4u, pol);
    }
    pdl_wait();
    const unsigned m = state->active_rows;
    cp_async_wait<0>();
    __syncthreads();
    if (!m || m > CAP) return;
    const auto* sb = reinterpret_cast<const uint16_t*>(scales) + g*112u;
    float c[4] = {};
#pragma unroll
    for (unsigned i = 0; i < 14; ++i) {
        const unsigned p = t18::panel(warp, i);
        const auto* a = xq + (g < m ? g : 0u)*K + 64u*p + t18::a_offset(lane);
        const uint2 a0 = g < m ? __ldg(reinterpret_cast<const uint2*>(a)) : make_uint2(0,0);
        const uint2 a1 = g < m ? __ldg(reinterpret_cast<const uint2*>(a+32)) : make_uint2(0,0);
        const uint32_t sa = (lane & 1u) || g >= m ? 0x7f7fu :
            uint32_t(__ldg(reinterpret_cast<const uint16_t*>(xs + g*KB + p*2u)));
        uint32_t b0, b1, b2, b3;
        w6_to_b(lo[i], hi[i], b0, b1, b2, b3);
        mma_a8w6_m16n8k32(c, a0.x, 0, a0.y, 0, b0, b1, sa & 255u, sb[p] & 255u);
        mma_a8w6_m16n8k32(c, a1.x, 0, a1.y, 0, b2, b3, sa >> 8u, sb[p] >> 8u);
    }
    if (g < m) {
        partial[warp][g][t*2] = c[0];
        partial[warp][g][t*2+1] = c[1];
    }
    __syncthreads();
    if (tid < m*8u) {
        const unsigned r = tid / 8u, j = tid % 8u;
        float sum = partial[0][r][j];
#pragma unroll
        for (unsigned k = 1; k < 8; ++k) sum += partial[k][r][j];
        dp.out[r*dp.N + tile*8u + j] = __float2bfloat16_rn(sum);
    }
}
