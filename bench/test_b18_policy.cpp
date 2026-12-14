// Build on a host with the CUDA stand-ins. See bench/replay_b18.py.
#include "../src/b18_policy.h"
#include "../dspark_tree/kimi_dspark_tree.h"
#include "../src/startup_digest.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <limits>
#include <iostream>
#include <random>
#include <vector>

#if defined(NDEBUG) || !KIMI_B18_POLICY
#error "Run with assertions and a selected policy"
#endif

namespace {
using namespace kimi;
void votes() {
    StartupDigest d{};
    d.batch_spec_cfg = 8u | (64u<<8u) | (1024u<<16u);
    StartupDigestCacheKey k{0u,6u,5u,16u,0u};
    for (bool turbo : {false,true}) {
        // Also carry independent prefill, short and long decode trial votes.
        d.pf_v7_chunk_m = 4096u | (turbo ? 0x29900000u : 0x10000000u);
        auto mine=d;
        mine.batch_spec_cfg |= b18::startup_tag(turbo);
        const bool stock = turbo && KIMI_B18_C4 == 1;
        const auto expected = stock ? 0u : KIMI_B18_C4 ? 7u : uint32_t(b18::mode);
        for (uint32_t m=0; m<=7; ++m) {
            auto other=d;
            if (m) other.batch_spec_cfg |= (8u+m)<<4u;
            assert(startup_records_match(mine, other) == (m == expected));
            const auto a=startup_digest_fingerprint_input(mine,k);
            const auto b=startup_digest_fingerprint_input(other,k);
            assert(!std::memcmp(&a,&b,startup_digest_fingerprint_bytes(mine)));
            assert(a.pf_v7_chunk_m == d.pf_v7_chunk_m);
        }
        for (uint32_t c=1; c<=16; ++c)
            assert(b18::active(c,turbo) == (!stock && c >= (KIMI_B18_C4 ? 4u : 2u)));
    }
}

std::vector<uint32_t> verify(const DSparkDraftTree& t, const uint32_t* target) {
    uint32_t tokens[16], path[16], n=0, next=0;
    assert(dspark_tree_verify_lossless(nullptr,target,1024,&t,DSPARK_VERIFY_GREEDY,0.0f,1.0f,0,0,0,
                                       tokens,path,&n,&next)==KIMI_FAST_OK);
    std::vector<uint32_t> out(tokens,tokens+n);
    out.push_back(next);
    return out;
}

void randomized() {
    std::mt19937 rand(77335);
    for (uint32_t c=2; c<=16; ++c) {
        for (uint32_t epoch=0; epoch<500; ++epoch) {
            DSparkDraftTree trees[16]{}, before[16]{};
            uint32_t ids[16]{}, sam[64]{}, old[64]{};
            uint32_t n=rand()%(c+1), possible=c;
            for (uint32_t q=0; q<n; ++q) {
                unsigned sid=ids[q]=(17*q+epoch)%64;
                auto& t=trees[q];
                const uint32_t pos=rand()%2048;
                const auto cap=std::min({b18::proposals(c),256-(pos%256),2048-pos,1u+uint32_t(rand()%8)});
                t.num_nodes=cap;
                possible+=cap-1;
                t.parents[0]=-1;
                t.path_prob[0]=1;
                for (uint32_t j=1; j<cap; ++j) {
                    t.tokens[j]=j;
                    t.parents[j]=int(rand()%j);
                    t.path_prob[j]=t.path_prob[t.parents[j]]*float(rand()%1025)/1024;
                    t.expected_accepted+=t.path_prob[j];
                }
                old[sid]=sam[sid]=rand()&((1u<<cap)-2u);
                before[q]=t;
            }
            b18::waterfill(c,n,ids,trees,sam,epoch);
            uint32_t actual=c;
            for (uint32_t q=0; q<n; ++q) {
                const auto& t=trees[q];
                const uint32_t sid=ids[q];
                assert(t.num_nodes>=1 && t.num_nodes<=before[q].num_nodes);
                actual+=t.num_nodes-1;
                assert(sam[sid]==(old[sid]&((1u<<t.num_nodes)-1u)));
                float sum=0;
                for (uint32_t j=1; j<t.num_nodes; ++j) {
                    assert(t.parents[j]==before[q].parents[j] && t.tokens[j]==before[q].tokens[j]);
                    sum+=t.path_prob[j];
                }
                assert(sum==t.expected_accepted);
                // Walk the exact target through each possible leaf, including rejected branches.
                for (uint32_t j=0; j<before[q].num_nodes; ++j) {
                    uint32_t targets[16]{};
                    targets[j]=101u;
                    for (uint32_t k=j; k; k=before[q].parents[k]) targets[before[q].parents[k]]=k;
                    const auto full=verify(before[q],targets), part=verify(t,targets);
                    assert(part.size()<=full.size() && std::equal(part.begin(),part.end(),full.begin()));
                }
            }
            if (b18::mode!=4) assert(actual==std::min(possible,b18::fixed_budget(c)));
            else {
                assert(actual<=std::min(possible,c<=8?16u:48u));
                assert(actual>=std::min(possible,c<=8?8u:17u));
            }
        }
    }
}

void boundary() {
    using namespace b18;
    assert(score(std::numeric_limits<float>::quiet_NaN())==0);
    assert(score(std::numeric_limits<float>::infinity())==0);
    if (mode!=4) return;
    for (float mass : {0.0f,1.0f}) {
        DSparkDraftTree t[16]{};
        uint32_t ids[16], masks[16]{};
        for (uint32_t i=0; i<16; ++i) {
            ids[i]=i;
            t[i].num_nodes=3;
            t[i].path_prob[1]=t[i].path_prob[2]=mass;
        }
        waterfill(16,16,ids,t,masks,1);
        unsigned rows=0;
        for (auto& x:t) rows+=x.num_nodes;
        assert(rows==(mass==0.0f?17u:48u));
    }
}
// Read C=1 forecasts and verified prefix masks for eight archived requests.
// The chooser sees only path scores. Read the masks *after* allocation.
void replay() {
    struct Forecast { uint32_t n, mask; float mass[12]; };
    Forecast panel[8][159];
    for (auto& seq:panel) for (auto& row:seq) {
        std::cin >> row.n >> row.mask;
        assert(std::cin && row.n>=1 && row.n<=12 && (row.mask&1u) && row.mask<(1u<<row.n));
        for (uint32_t j=0; j<row.n; ++j) std::cin >> row.mass[j];
        assert(std::cin);
    }
    for (uint32_t c:{2u,4u,8u,12u,16u}) {
        uint32_t accepted=0, rows=0, steps=0, lo=64, hi=0;
        for (uint32_t seed=0; seed<12; ++seed) {
            uint32_t ids[16], request[16], pos[16], masks[16]{};
            std::mt19937 rand(seed+300u);
            for (uint32_t i=0; i<c; ++i) {
                ids[i]=i;
                request[i]=rand()%8;
                pos[i]=rand()%159;
            }
            for (uint32_t step=0; step<384; ++step) {
                DSparkDraftTree t[16]{};
                for (uint32_t i=0; i<c; ++i) {
                    const auto& row=panel[request[i]][pos[i]];
                    t[i].num_nodes=std::min(row.n,b18::proposals(c));
                    std::copy_n(row.mass,t[i].num_nodes,t[i].path_prob);
                }
                b18::waterfill(c,c,ids,t,masks,step);
                uint32_t b=0;
                for (uint32_t i=0; i<c; ++i) {
                    const uint32_t k=t[i].num_nodes;
                    const uint32_t n=__builtin_popcount(panel[request[i]][pos[i]].mask & ((1u<<k)-1u));
                    pos[i]+=n;
                    assert(pos[i]<=159);
                    if (pos[i]==159) { pos[i]=0; request[i]=(request[i]+1)%8; }
                    b+=k;
                    accepted+=n;
                }
                lo=std::min(lo,b);
                hi=std::max(hi,b);
                ++steps;
                rows+=b;
            }
        }
        std::printf("mode=%d C=%u rows=%.3f [%u,%u] tok/step=%.3f\n",
                    int(b18::mode),c,double(rows)/steps,lo,hi,double(accepted)/steps);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc==2 && !std::strcmp(argv[1],"--replay")) { replay(); return 0; }
    votes();
    randomized();
    boundary();
    std::printf("mode=%d 7500 batches PASS\n",int(kimi::b18::mode));
}
