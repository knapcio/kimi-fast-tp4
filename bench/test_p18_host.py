"""Run the actual FC1 dispatch on a CPU. Trace MMA operands, not Tensor Core results."""
from pathlib import Path
import subprocess
import tempfile

src = (Path(__file__).resolve().parents[1] / "prefill_v7/moe_prefill_v7.cu").read_text()
start = src.index("template <uint32_t NT, uint32_t CAP>\n__device__ __forceinline__ void pf_mma_fp8_sub")
dispatch = src[start:src.index("struct alignas(16) MoeFc1Fp8Bm80Smem", start)]
start = src.index("constexpr uint32_t pf_fp8_perm_off")
perm = src[start:src.index("\n}", start)+2]

driver = r"""
#include <cassert>
#include <array>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#define __device__
#define __forceinline__ inline
namespace kimi {
struct WordMap {};
using Call = std::array<unsigned,9>;
std::vector<Call> calls;
void mma_mxfp8_m16n8k32(float *a, unsigned x, unsigned y, unsigned z, unsigned w,
        unsigned u, unsigned v, unsigned e, unsigned f) {
    calls.push_back({unsigned(a[0]),x,y,z,w,u,v,e,f});
    a[1] += 1;
}
}
void pf_decode_tile_k1p5(const unsigned *p, const kimi::WordMap&, unsigned *f) {
    for(int i=0;i<4;i++) f[i]=p[i]^p[i+4]^p[i+8];
}
unsigned pf_e4m3x4(unsigned a, unsigned b, float) { return a*17u+b; }
// Emulate non-transposed m8n8.b16 loads with the addresses supplied by
// *other* lanes. Record the actual pointers before gathering any words.
namespace warp {
struct Load { const uint8_t* addr; unsigned matrices; };
std::array<std::vector<Load>,32> loads;
unsigned lane, pc;
bool record;
const uint8_t *begin, *end;
void load(const uint8_t* addr, unsigned n, unsigned* out) {
    assert(addr >= begin && addr + 16 <= end && (addr-begin)%16 == 0);
    if(record) {
        loads[lane].push_back({addr,n});
        for(unsigned i=0;i<n;++i) out[i]=0;
    } else {
        const auto self=loads[lane].at(pc);
        assert(self.addr==addr && self.matrices==n);
        for(unsigned i=0;i<n;++i) {
            const auto src=loads[i*8+lane/4].at(pc);
            assert(src.matrices==n);
            memcpy(out+i,src.addr+4*(lane%4),4);
        }
    }
    ++pc;
}
}
void ldmatrix_x2_b16(unsigned& a, unsigned& b, const uint8_t* p) {
    unsigned v[2]; warp::load(p,2,v); a=v[0]; b=v[1];
}
void ldmatrix_x4_b16(unsigned& a, unsigned& b, unsigned& c, unsigned& d, const uint8_t* p) {
    unsigned v[4]; warp::load(p,4,v); a=v[0]; b=v[1]; c=v[2]; d=v[3];
}
""" + perm
for mode in (0, 2, 6):
    driver += f"\nnamespace arm{mode} {{\n#define KIMI_P18_FP8 {mode}\n" + dispatch + "\n#undef KIMI_P18_FP8\n}\n"
driver += r"""
int main() {
    std::mt19937 rng(170);
    unsigned w[8*8*12];
    for(auto &x:w) x=rng();
    for(unsigned n=1;n<=80;n++) {
        unsigned tiles=(n+7)/8;
        std::vector<unsigned> rows(tiles*8*32), scales(tiles*8);
        for(auto &x:rows) x=rng();
        for(auto &x:scales) x=rng();
        auto data=reinterpret_cast<const uint8_t*>(rows.data());
        warp::begin=data;
        warp::end=data+rows.size()*sizeof(unsigned);
        for(unsigned j=0;j<8;j++) {
          warp::record=true;
          for(unsigned lane=0;lane<32;lane++) {
            warp::lane=lane;
            warp::pc=0;
            warp::loads[lane].clear();
            float dummy[10][4]={};
            kimi::calls.clear();
            arm6::pf_mma_fp8_dispatch<10>(tiles,w,data,scales.data(),1,123,j,lane,{},dummy);
            assert(warp::pc==4*((tiles+1)/2));
          }
          warp::record=false;
          for(unsigned lane=0;lane<32;lane++) {
            float a[10][4]={}, b[10][4]={};
            for(unsigned i=0;i<10;i++) a[i][0]=b[i][0]=float(i);
            kimi::calls.clear();
            arm0::pf_mma_fp8_dispatch<10>(tiles,w,data,scales.data(),1,123,j,lane,{},a);
            auto expected=kimi::calls;
            kimi::calls.clear();
            arm2::pf_mma_fp8_dispatch<10>(tiles,w,data,scales.data(),1,123,j,lane,{},b);
            assert(kimi::calls==expected && expected.size()==4*tiles);
            assert(!memcmp(a,b,sizeof(a)));
            for(unsigned i=0;i<10;i++) assert(a[i][1]==(i<tiles?4:0));
            float c[10][4]={};
            for(unsigned i=0;i<10;i++) c[i][0]=float(i);
            warp::lane=lane;
            warp::pc=0;
            kimi::calls.clear();
            arm6::pf_mma_fp8_dispatch<10>(tiles,w,data,scales.data(),1,123,j,lane,{},c);
            assert(warp::pc==warp::loads[lane].size());
            assert(kimi::calls==expected && !memcmp(a,c,sizeof a));
          }
        }
    }
    // Model the FP16 store/reload boundary and the common E4M3 permutation.
    bool seen[128]={};
    for(unsigned i=0;i<128;i++) {
        auto off=pf_fp8_perm_off(i);
        assert(off<128 && off/32==i/32 && !seen[off]);
        seen[off]=true;
    }
    for(unsigned i=0;i<65536;i+=128) {
        uint16_t staged[128], ref[128], fused[128];
        for(unsigned j=0;j<128;j+=4) {
            uint16_t bits[4];
            for(unsigned k=0;k<4;k++) bits[k]=uint16_t(i+j+k);
            memcpy(staged+j,bits,sizeof bits);
            for(unsigned k=0;k<4;k++) fused[pf_fp8_perm_off(j+k)]=bits[k];
        }
        for(unsigned j=0;j<128;j++) ref[pf_fp8_perm_off(j)]=staged[j];
        assert(!memcmp(ref,fused,sizeof ref));
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp)/"test"
    subprocess.run(["clang++", "-std=c++17", "-O1", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all", "-x", "c++", "-", "-o", str(exe)],
                   input=driver, text=True, check=True)
    subprocess.run([exe], check=True)
print("P18 PASS: 20480 operand traces per arm (2 and 6), 65536 FP16 bit patterns, ASan/UBSan")
