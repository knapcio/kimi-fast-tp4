// test_step_trace_host.cpp — host checks of the rank-0 step trace (src/kimi_trace.h, KIMI_STEP_TRACE):
//   1. f16 encoding (exact values, round to nearest even, subnormals, overflow);
//   2. a synthetic run written through the real writer (header, REQ, narrow / SAM / wide / batched / prefill STEP
//      records, enough steps to pass several buffers through the writer thread) reads back byte for byte;
//   3. the cost of assembling one C=1 step (capture of a 12-node tree + one STEP record), the per-step overhead the
//      engine adds on rank 0.
// Usage: test_step_trace <out.ktrace>; scripts/step_trace_dump.py --check <out.ktrace> --expect-steps N then reads the
// same file (make test-host runs both).
#include "../src/kimi_trace.h"
#include "kimi_dspark_tree.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if !KIMI_STEP_TRACE
#error "test_step_trace_host needs -DKIMI_STEP_TRACE=1"
#endif

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

using namespace kimi;

void test_f16() {
    std::printf("[TEST] trace: f16 encoding\n");
    const struct {
        float v;
        uint16_t h;
    } cases[] = {{0.0f, 0x0000}, {-0.0f, 0x8000}, {1.0f, 0x3C00}, {0.5f, 0x3800}, {-2.0f, 0xC000},
                 {0.1f, 0x2E66}, {0.9962f, 0x3BF8}, {65504.0f, 0x7BFF}, {65520.0f, 0x7C00}, {1e9f, 0x7C00},
                 {6.103515625e-05f, 0x0400}, {5.960464477539063e-08f, 0x0001}, {2.0e-08f, 0x0000},
                 {1.0f + 1.0f / 2048.0f, 0x3C00} /* tie to even */, {1.0f + 3.0f / 2048.0f, 0x3C02} /* tie up */};
    for (const auto& c : cases)
        CHECK(trace::f16(c.v) == c.h, "f16(%.9g) = 0x%04x, expected 0x%04x", double(c.v), trace::f16(c.v), c.h);
    CHECK((trace::f16(std::nanf("")) & 0x7C00u) == 0x7C00u && (trace::f16(std::nanf("")) & 0x3FFu) != 0u, "NaN");
}

DSparkDraftTree make_tree(uint32_t n, uint32_t salt) {
    DSparkDraftTree t{};
    t.num_nodes = n;
    float p = 1.0f;
    for (uint32_t i = 0; i < n; ++i) {
        t.tokens[i] = 1000u + 7u * i + salt;
        t.parents[i] = i == 0 ? -1 : int32_t((i - 1u) / 2u);
        t.depths[i] = i == 0 ? 0u : t.depths[t.parents[i]] + 1u;
        t.draft_prob[i] = i == 0 ? 1.0f : 0.9f - 0.05f * float(i % 5u);
        p = i == 0 ? 1.0f : p * 0.93f;
        t.path_prob[i] = p;
        t.parent_margin[i] = float(i % 7u) * 1.5f;
        t.parent_cal_prob[i] = i % 4u == 3u ? -1.0f : 0.8f;
    }
    t.step_conf[0] = 0.91f;
    t.step_conf[1] = 0.85f;
    t.step_conf[2] = -1.0f;
    return t;
}

struct Expect {
    uint16_t type;
    uint32_t seq;
    uint8_t path, n_cand, n_out;
    uint32_t first_token;
};

int write_run(const char* path, uint32_t steps, std::vector<Expect>& expect, double& ns_per_step) {
    if (!trace::open_file(path)) {
        std::printf("  [FAIL] cannot open %s\n", path);
        return 1;
    }
    trace::FileHeader h{};
    h.policy_hash = 0x0123456789ABCDEFull;
    h.build_id = 0xFEDCBA9876543210ull;
    h.switches = trace::kSwPolicyFile;
    h.world_size = 6;
    h.spec_budget_B = 16;
    h.spec_width_W = 4;
    h.spec_depth_D = 7;
    trace::start(h);
    auto& s = trace::state();
    trace::write_req(3, 0, 1200, 512, 0, 256, 0.0f, trace::token_hash(nullptr, 0));
    expect.push_back({trace::kTypeReq, 3, 0, 0, 0, 0});
    const DSparkDraftTree tree = make_tree(12, 0);
    uint64_t assemble_ns = 0;
    for (uint32_t i = 0; i < steps; ++i) {
        const uint8_t kind = uint8_t(i % 5u);
        const auto t0 = std::chrono::steady_clock::now();
        trace::StepRecord r{};
        r.step = i;
        r.t_us = 1000u + 90000ull * i;
        r.step_us = 90000u;
        r.seq = kind == 4 ? 5u : 3u;
        r.kv = 1200u + i;
        r.n_seqs = kind == 4 ? 2 : 1;
        r.band = 0xFF;
        r.dynk_level = 0xFF;
        uint32_t toks[64];
        uint32_t n_out = 3;
        const trace::Candidate* cand = nullptr;
        uint32_t n_cand = 0;
        trace::Capture& c = s.c1;
        if (kind == 0 || kind == 1) {  // narrow / SAM: the engine's capture path
            c = trace::Capture{};
            c.valid = true;
            c.path = kind == 0 ? trace::kPathNarrow : trace::kPathSam;
            c.horizon_rows = 6;
            trace::capture_tree(c, tree, 6);
            r.path = c.path;
            r.rows = 6;
            r.n_acc = 2;
            r.horizon_rows = c.horizon_rows;
            std::memcpy(r.step_conf, c.step_conf, sizeof(r.step_conf));
            cand = c.cand;
            n_cand = c.n_cand;
        } else if (kind == 2) {  // wide copy
            r.path = trace::kPathWide;
            r.rows = 40;
            r.wide_bet = 40;
            r.wide_match = 30;
            r.wide_src = 1;
            n_out = 37;
        } else if (kind == 3) {  // prefill slice, no token
            r.path = trace::kPathPrefill;
            n_out = 0;
        } else {  // batched decode, verified tree
            trace::Capture& b = s.batched[5];
            b = trace::Capture{};
            trace::capture_tree(b, make_tree(5, 1), 5);
            r.path = trace::kPathBatched;
            cand = b.cand;
            n_cand = b.n_cand;
        }
        for (uint32_t k = 0; k < n_out; ++k) toks[k] = 50000u + i + k;
        trace::write_step(r, cand, n_cand, toks, n_out);
        s.writer.commit();
        assemble_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count());
        expect.push_back({trace::kTypeStep, r.seq, r.path, uint8_t(n_cand), uint8_t(n_out), n_out ? toks[0] : 0u});
    }
    trace::write_req(3, 1, 1200, 512, 900, 256, 0.0f, 0);
    expect.push_back({trace::kTypeReq, 3, 0, 0, 0, 0});
    ns_per_step = double(assemble_ns) / double(steps);
    trace::close(stdout, "  ");
    return 0;
}

int read_back(const char* path, const std::vector<Expect>& expect) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return 1;
    std::vector<unsigned char> buf;
    unsigned char tmp[65536];
    size_t n;
    while ((n = std::fread(tmp, 1, sizeof(tmp), f)) > 0) buf.insert(buf.end(), tmp, tmp + n);
    std::fclose(f);
    CHECK(buf.size() >= sizeof(trace::FileHeader), "short file");
    trace::FileHeader h{};
    std::memcpy(&h, buf.data(), sizeof(h));
    CHECK(std::memcmp(h.magic, "KIMITRC1", 8) == 0 && h.version == trace::kVersion && h.header_bytes == 64u &&
              h.policy_hash == 0x0123456789ABCDEFull && h.build_id == 0xFEDCBA9876543210ull && h.spec_budget_B == 16u,
          "header");
    size_t pos = h.header_bytes, idx = 0;
    const DSparkDraftTree tree = make_tree(12, 0);
    while (pos + 4 <= buf.size()) {
        uint16_t type = 0, bytes = 0;
        std::memcpy(&type, &buf[pos], 2);
        std::memcpy(&bytes, &buf[pos + 2], 2);
        CHECK(bytes >= 4 && pos + bytes <= buf.size(), "record %zu frame", idx);
        if (bytes < 4 || pos + bytes > buf.size()) return 1;
        CHECK(idx < expect.size() && type == expect[idx].type, "record %zu type %u", idx, type);
        if (type == trace::kTypeStep) {
            trace::StepRecord r{};
            std::memcpy(&r, &buf[pos], sizeof(r));
            const Expect& e = expect[idx];
            CHECK(r.seq == e.seq && r.path == e.path && r.n_cand == e.n_cand && r.n_out == e.n_out &&
                      bytes == sizeof(r) + 16u * r.n_cand + 4u * r.n_out,
                  "step record %zu fields", idx);
            if (r.n_out) {
                uint32_t t0 = 0;
                std::memcpy(&t0, &buf[pos + sizeof(r) + 16u * r.n_cand], 4);
                CHECK(t0 == e.first_token, "record %zu first token", idx);
            }
            if (r.path == trace::kPathNarrow && r.n_cand == 12) {
                trace::Candidate c[12];
                std::memcpy(c, &buf[pos + sizeof(r)], sizeof(c));
                for (uint32_t i = 0; i < 12u; ++i) {
                    CHECK(c[i].token == tree.tokens[i] && c[i].parent == (i ? int8_t((i - 1) / 2) : int8_t(-1)) &&
                              c[i].depth == tree.depths[i] && c[i].path_prob == trace::f16(tree.path_prob[i]) &&
                              (c[i].flags & 1u) == (i < 6u ? 1u : 0u) &&
                              c[i].cal_prob == (i % 4u == 3u ? 0xFFFFu : trace::f16(0.8f)),
                          "candidate %u of record %zu", i, idx);
                }
                CHECK(r.step_conf[0] == trace::f16(0.91f) && r.step_conf[2] == 0xFFFFu, "step_conf");
            }
        }
        pos += bytes;
        ++idx;
    }
    CHECK(pos == buf.size() && idx == expect.size(), "read %zu of %zu records, %zu of %zu bytes", idx, expect.size(),
          pos, buf.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "test_step_trace.ktrace";
    const uint32_t steps = argc > 2 ? uint32_t(std::atoi(argv[2])) : 20000u;
    test_f16();
    std::printf("[TEST] trace: %u synthetic steps through the writer thread -> %s\n", steps, path);
    std::vector<Expect> expect;
    double ns = 0.0;
    if (write_run(path, steps, expect, ns) || read_back(path, expect)) g_fail++;
    std::printf("  assembling a step's record(s): %.0f ns per step (capture + record + buffer hand-off)\n", ns);
    if (g_fail) {
        std::printf("[FAIL] test_step_trace_host: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_step_trace_host\n");
    return 0;
}
