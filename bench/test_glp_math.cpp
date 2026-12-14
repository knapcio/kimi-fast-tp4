#include "glp_reference.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace glp_test;
int main() {
    kimi_glp::GlpVector v;
    const std::string zeros(64, '0');
    auto cold = kimi_glp::cache_directory("/kv", false, v, 42);
    auto turbo = kimi_glp::cache_directory("/kv", true, v, 42);
    assert(cold == "/kv/glp-v1-" + zeros + "/42");
    assert(turbo == "/kv/glp-turbo-v1-" + zeros + "/42");
    assert(cold != kimi_glp::cache_directory("/kv", false, v, 43));
    v.stack_sha256[31] = 1;
    assert(cold != kimi_glp::cache_directory("/kv", false, v, 42));
    assert(turbo != kimi_glp::cache_directory("/kv", true, v, 42));
    v.base_model = "a/b";
    v.base_revision = "123";
    assert(glp_base_matches(v, "a/b") && glp_base_matches(v, "a/b@123"));
    assert(!glp_base_matches(v, "a/b@124") && !glp_base_matches(v, "a/c"));

    const std::string manifests = std::string(80, '0') + "abcdef1234567890";
    assert(kimi_glp::matches_manifest(manifests, 5, 0xabcdef1234567890ull));
    assert(!kimi_glp::matches_manifest(manifests, 4, 0xabcdef1234567890ull));
    assert(!kimi_glp::matches_manifest("abcdef", 0, 0));
    // Enumerate all row counts, including half splits whose rank-local
    // ownership differs from a single split (e.g. 512 on six ranks).
    for (unsigned n = 1; n <= 8192; ++n) {
        unsigned half = n >= 512 ? (n / 2) & ~255u : 0;
        unsigned owners = 0, total = 0;
        for (unsigned r = 0; r < 6; ++r) {
            unsigned tail = n - half;
            unsigned begin = half + r * (tail / 6) + std::min(r, tail % 6);
            unsigned n0 = half / 6 + (r < half % 6);
            unsigned n1 = tail / 6 + (r < tail % 6);
            total += n0 + n1;
            unsigned i = kimi_glp::last_local(n, begin, n1);
            if (i < n1) { assert(begin + i == n - 1); ++owners; }
            if (n == 512 && r == 2) assert(n0 + n1 == 86);
            if (n == 512 && r == 4) assert(n0 + n1 == 84);
        }
        assert(owners == 1 && total == n);
    }
    std::vector<uint16_t> h(KIMI_HIDDEN, 0x7f7f);
    std::vector<float> d(KIMI_HIDDEN, 1.f / std::sqrt(float(KIMI_HIDDEN)));
    auto old = h;
    project(h.data(), d.data(), 0);
    assert(h == old);
    std::fill(h.begin(), h.end(), 0x8000);
    old = h;
    project(h.data(), d.data(), 1);
    assert(h == old);
    std::fill(d.begin(), d.end(), 0);
    std::fill_n(d.begin(), 4, .5f);
    h[0] = h[2] = bf16(1); h[1] = bf16(0x1p-30f); h[3] = bf16(2);
    project(h.data(), d.data(), 1);
    assert(h[0] == 0 && h[1] == bf16(-1) && h[3] == bf16(1));
    std::mt19937 rng(31);
    for (unsigned pass = 0; pass < 64; ++pass) {
        std::fill(d.begin(), d.end(), 0);
        const unsigned k = pass == 0 ? KIMI_HIDDEN - 1 : rng() % KIMI_HIDDEN;
        d[k] = 1;
        for (auto& x : h) x = bf16(float(1 + rng() % 128));
        old = h;
        project(h.data(), d.data(), 1);
        old[k] = 0;
        assert(h == old);
    }
    std::puts("[PASS] GLP reference, base, 8192 TP6 splits, cancellation, signed zeros, identity and basis");
}
