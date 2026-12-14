"""Compare the actual budget, publication and plan gates for stock, BR3 and both C4 scopes."""
from pathlib import Path
import os
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[1]
def extract(file, begin, end):
    text = (root / file).read_text()
    i = text.index(begin)
    return text[i:text.index(end, i)]

engine = "src/engine_batch.cu"
sched = "sched_v7/batch_sched.cpp"
history = extract("sched_v7/sched_v7.h", "typedef struct SchedDraftHistory", "// Global router IDs")
cost = extract(sched, "const uint32_t* next_mask(", '\n}\n\nextern "C"')
stock = extract(sched, "void sched_v7_waterfill(", "SchedAdaptivePlan sched_v7_adaptive_tree_budget")
budget = extract(engine, "uint32_t k_alloc[DSPARK_MULTI_KV_SLOTS]", "#if KIMI_SPEC_STEP_LOG")
publish = extract(engine, "const bool shared = engine.active_seq_count() >= 2u;", "#if KIMI_BATCH_OVERDRAFT_LOG")
gate = extract(engine, "det_plan_sync = det_pre_sync ||", "// Serving drafts")
driver = r"""
#include "b18_policy.h"
#include "kimi_fast.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
using namespace kimi;
[[maybe_unused]] constexpr unsigned DSPARK_MULTI_KV_SLOTS=16, DSPARK_MAX_TREE_NODES=16;
constexpr unsigned SCHED_MAX_TREE_PER_SEQ=16, SCHED_MAX_SEQS=64;
using ExpertMask = std::array<uint32_t,(KIMI_EXPERTS+31)/32>;
""" + history + cost + stock + r"""
struct KimiEngine {
    struct Seq { float temp; unsigned dspark_pending_n; } batch_seqs[64]{};
    static constexpr unsigned batch_spec_max_rows=64;
    unsigned sched{},n{};
    unsigned active_seq_count() const { return n; }
    void* turbo{};
};
struct Tree {
    uint32_t num_nodes{}, parents[16]{},tokens[16]{};
    float path_prob[16]{}, expected_accepted{};
};
uint32_t sched_v7_current_epoch(uint32_t x) { return x; }
void clamp_tree_rows(Tree& t,uint32_t cap) { t.num_nodes=std::min(t.num_nodes,cap); }
int main() {
    std::mt19937 rand(18);
    for (unsigned turbo=0;turbo<2;turbo++) for (unsigned n_dec=1;n_dec<=16;n_dec++)
    for (unsigned trial=0;trial<100;trial++) {
        KimiEngine engine{};
        engine.turbo=turbo?&engine:nullptr;
        engine.n=n_dec;
        engine.sched=trial;
        [[maybe_unused]] const uint32_t n_active=n_dec;
        const bool wide_spec=n_dec>8;
        const auto btot_lim=wide_spec ? 64u : 16u;
        SchedDraftCandidate candidates[16]{};
        for(unsigned i=0;i<n_dec;i++) {
            auto& c=candidates[i];
            c.seq_id=(i*17+trial)%64;
            const auto max=wide_spec?3u:8u;
            c.max_rows=trial%5==0?max:1+rand()%max;
            c.history.acceptance_q8=trial?rand()%256:0;
            c.history.experts_q4=rand()%256;
            if(trial%4==2 && !i) engine.batch_seqs[c.seq_id].temp=1.f;
        }
""" + budget + r"""
        struct {
            uint32_t seq_tree_nodes[64]{},*seq_parents_ptrs[64]{},*seq_tokens_ptrs[64]{};
        } inputs;
        Tree batch_trees[16]{};
        struct Request { unsigned anchor_pos{}; } dreqs[16];
        uint32_t req_rows[16]{},req_sids[16]{},seq_sam_mask[64]{},num_spec_reqs=0;
        int32_t seq_tree_idx[64];
        std::fill_n(seq_tree_idx,64,-1);
        for(unsigned i=0;i<n_dec;i++) {
            printf("%u,",k_alloc[i]);
            if(k_alloc[i]<2) continue;
            const auto q=num_spec_reqs++;
            req_rows[q]=k_alloc[i];
            req_sids[q]=candidates[i].seq_id;
            batch_trees[q].num_nodes=k_alloc[i];
            for(unsigned j=1;j<k_alloc[i];++j) batch_trees[q].path_prob[j]=float((q+j)%10)/10;
        }
        auto fuse_copy_draft=[&](unsigned q,unsigned sid,unsigned rows,unsigned,bool) {
            // Observe publication order too, including the stock single-pass path.
            if(q) printf("p%d,",seq_tree_idx[req_sids[q-1]]);
            seq_sam_mask[sid]=((1u<<rows)-2u);
        };
""" + publish + r"""
        for(unsigned q=0;q<num_spec_reqs;q++) {
            const auto sid=req_sids[q];
            printf("%d/%u/%u,",seq_tree_idx[sid],inputs.seq_tree_nodes[sid],seq_sam_mask[sid]);
            if(inputs.seq_tree_nodes[sid]) {
                assert(inputs.seq_parents_ptrs[sid]==batch_trees[q].parents);
                assert(inputs.seq_tokens_ptrs[sid]==batch_trees[q].tokens);
            }
        }
        for(unsigned flags=0;flags<8;flags++) {
            const bool det_pre_sync=flags&1,reclaimed_retired=flags&2;
            const unsigned n_pf=flags>>2;
            bool det_plan_sync;
""" + gate + r"""
            printf("%d",int(det_plan_sync));
        }
        putchar('\n');
    }
}
"""

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp)/"policy.cpp"
    src.write_text(driver)
    exe = Path(tmp)/"policy"
    def run(policy, scope):
        sp.run([os.environ.get("CXX","c++"), "-std=c++17","-Wall","-Wextra","-Werror","-O1",
                "-fsanitize=address,undefined","-fno-sanitize-recover=all",
                "-Iinclude","-Isrc",f"-DKIMI_B18_POLICY={policy}",f"-DKIMI_B18_C4={scope}",
                str(src),"-o",str(exe)],cwd=root,check=True)
        return sp.check_output([str(exe)]).splitlines()
    reference,br3=run(0,0),run(3,0)
    assert len(reference)==len(br3)==3200
    assert reference[100].startswith(b"5,5,") and br3[100].startswith(b"6,6,")
    for scope in (1,2):
        results=run(3,scope)
        assert len(results)==len(reference)
        for i,actual in enumerate(results):
            turbo,c=divmod(i//100,16)
            active=c+1>=4 and (not turbo or scope==2)
            expected=br3 if active else reference
            if actual!=expected[i]:
                raise RuntimeError((scope,turbo,c+1,i%100,actual,expected[i]))
        print(f"PASS C4={scope}, 3200 batches and 25600 plan gates matched")
