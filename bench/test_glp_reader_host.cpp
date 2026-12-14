// bench/test_glp_reader_host.cpp — GLP steering-vector reader test (no GPU).
//
//   1. SHA-256: known-answer vectors, incremental updates at random split points against one-shot hashes,
//   2. a synthetic GLP file shaped like the published Kimi-K3 vector (direction.1..92 of 93 layers, width 7168,
//      alpha 1.0) parses to 92 steered layers, and direction.N lands in engine layer N byte for byte; a small file
//      with tensors out of layer order matches content and stack digests computed independently,
//   3. layer-map pins (direction.0, direction.3 alone, direction.92, the one-layer-shift producer bug), exact
//      metadata types, alpha factors and bounds, locale-independent scale parsing,
//   4. corrupted variants are each refused with a specific error, every truncated prefix is refused as truncated,
//      random header mutations never crash, and adversarial metadata never makes the reader allocate more than
//      the documented bound (global operator new is counted).
//
// Usage: test_glp_reader_host                    synthetic tests (CI)
//        test_glp_reader_host --k3-glp92 FILE    also checks the published Kimi-K3 GLP-92 file
//        test_glp_reader_host --inspect FILE [--alpha A]
//                                                validates any GLP file and prints what would be applied
#include "kimi_glp.h"

#include <clocale>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

// Counting allocator: the allocation-bound tests measure the reader's peak heap use.
namespace {
size_t g_heap_cur = 0, g_heap_peak = 0;
void* counted_alloc(size_t n) {
    void* p = std::malloc(n + 16u);
    if (!p) throw std::bad_alloc();
    *static_cast<size_t*>(p) = n;
    g_heap_cur += n;
    if (g_heap_cur > g_heap_peak) g_heap_peak = g_heap_cur;
    return static_cast<char*>(p) + 16;
}
void counted_free(void* p) noexcept {
    if (!p) return;
    char* b = static_cast<char*>(p) - 16;
    g_heap_cur -= *reinterpret_cast<size_t*>(b);
    std::free(b);
}
}  // namespace
void* operator new(size_t n) { return counted_alloc(n); }
void* operator new[](size_t n) { return counted_alloc(n); }
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    try { return counted_alloc(n); } catch (...) { return nullptr; }
}
void* operator new[](size_t n, const std::nothrow_t&) noexcept {
    try { return counted_alloc(n); } catch (...) { return nullptr; }
}
void operator delete(void* p, const std::nothrow_t&) noexcept { counted_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { counted_free(p); }
void operator delete(void* p) noexcept { counted_free(p); }
void operator delete[](void* p) noexcept { counted_free(p); }
void operator delete(void* p, size_t) noexcept { counted_free(p); }
void operator delete[](void* p, size_t) noexcept { counted_free(p); }

using namespace kimi_glp;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);      \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
            g_fail++;                                                 \
        }                                                             \
    } while (0)

constexpr uint32_t T_U32 = 4, T_I32 = 5, T_F32 = 6, T_BOOL = 7, T_STRING = 8, T_ARRAY = 9, T_U64 = 10, T_F64 = 12;
constexpr uint32_t HID = KIMI_HIDDEN, NL = KIMI_NUM_LAYERS;
constexpr size_t   MiB = size_t(1) << 20;

void put_u32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; i++) b.push_back(uint8_t(v >> (8 * i))); }
void put_u64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; i++) b.push_back(uint8_t(v >> (8 * i))); }
void put_str(std::vector<uint8_t>& b, const std::string& s) { put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

// Minimal GGUF v3 writer with knobs for every corruption the tests need.
struct Gguf {
    struct Kv { std::string key; uint32_t type; std::vector<uint8_t> payload; };
    struct Tn {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type = 0;
        std::vector<uint8_t> data;
        bool fixed_off = false;
        uint64_t off = 0;
    };
    uint32_t magic = 0x46554747u, version = 3;
    bool counts_override = false;
    uint64_t n_tensors = 0, n_kv = 0;
    uint64_t alignment = 32;
    std::vector<Kv> kvs;
    std::vector<Tn> tensors;
    std::vector<uint8_t> trailing;
    uint8_t pad_byte = 0;

    void erase(const std::string& k) {
        for (size_t i = 0; i < kvs.size(); i++) {
            if (kvs[i].key == k) { kvs.erase(kvs.begin() + long(i)); return; }
        }
    }
    void set(const std::string& k, uint32_t type, std::vector<uint8_t> payload) {
        for (Kv& kv : kvs) {
            if (kv.key == k) { kv.type = type; kv.payload = std::move(payload); return; }
        }
        kvs.push_back({k, type, std::move(payload)});
    }
    void set_str(const std::string& k, const std::string& v) { std::vector<uint8_t> p; put_str(p, v); set(k, T_STRING, p); }
    void set_u32(const std::string& k, uint32_t v) { std::vector<uint8_t> p; put_u32(p, v); set(k, T_U32, p); }
    void set_f32(const std::string& k, float v) { uint32_t b; std::memcpy(&b, &v, 4); std::vector<uint8_t> p; put_u32(p, b); set(k, T_F32, p); }
    void set_bool(const std::string& k, uint8_t v) { set(k, T_BOOL, {v}); }

    std::vector<uint8_t> build() const {
        std::vector<uint8_t> b;
        put_u32(b, magic);
        put_u32(b, version);
        put_u64(b, counts_override ? n_tensors : tensors.size());
        put_u64(b, counts_override ? n_kv : kvs.size());
        for (const Kv& kv : kvs) {
            put_str(b, kv.key);
            put_u32(b, kv.type);
            b.insert(b.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t off = 0;
        std::vector<uint64_t> offs;
        for (const Tn& t : tensors) {
            const uint64_t o = t.fixed_off ? t.off : off;
            offs.push_back(o);
            off = (o + t.data.size() + alignment - 1) / alignment * alignment;
            put_str(b, t.name);
            put_u32(b, uint32_t(t.dims.size()));
            for (uint64_t d : t.dims) put_u64(b, d);
            put_u32(b, t.type);
            put_u64(b, o);
        }
        while (b.size() % alignment) b.push_back(pad_byte);
        const size_t base = b.size();
        for (size_t i = 0; i < tensors.size(); i++) {
            if (offs[i] > (1ull << 30)) continue;  // absurd offsets: header only
            if (b.size() < base + offs[i]) b.resize(base + offs[i], pad_byte);
            if (b.size() > base + offs[i]) b.resize(base + offs[i]);
            b.insert(b.end(), tensors[i].data.begin(), tensors[i].data.end());
            while ((b.size() - base) % alignment) b.push_back(pad_byte);
        }
        b.insert(b.end(), trailing.begin(), trailing.end());
        return b;
    }
};

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint64_t rng() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }

// Unit direction for layer L with a dominant marker at a layer-specific column, so a misplaced row is visible.
uint32_t marker_col(uint32_t layer) { return (layer * 977u + 13u) % HID; }

std::vector<float> make_dir(uint32_t layer) {
    std::vector<double> v(HID);
    uint64_t s = 0xD1B54A32D192ED03ull ^ (uint64_t(layer) * 0x9E3779B97F4A7C15ull);
    for (uint32_t c = 0; c < HID; c++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        v[c] = (double(s >> 11) / double(1ull << 53)) - 0.5;
    }
    v[marker_col(layer)] += 40.0;
    double ss = 0.0;
    for (double x : v) ss += x * x;
    std::vector<float> f(HID);
    for (uint32_t c = 0; c < HID; c++) f[c] = float(v[c] / std::sqrt(ss));
    return f;
}

std::vector<uint8_t> bytes_of(const std::vector<float>& f) {
    std::vector<uint8_t> b(f.size() * 4);
    std::memcpy(b.data(), f.data(), b.size());
    return b;
}

uint32_t layer_of(const std::string& name) { return uint32_t(std::strtoul(name.c_str() + 10, nullptr, 10)); }

// glp.content_sha256 over the direction tensors in ascending layer order.
void rehash(Gguf& g) {
    std::vector<const Gguf::Tn*> ts;
    for (const Gguf::Tn& t : g.tensors) ts.push_back(&t);
    for (size_t i = 0; i < ts.size(); i++) {
        for (size_t j = i + 1; j < ts.size(); j++) {
            if (layer_of(ts[j]->name) < layer_of(ts[i]->name)) std::swap(ts[i], ts[j]);
        }
    }
    GlpSha256 h;
    for (const Gguf::Tn* t : ts) h.update(t->data.data(), t->data.size());
    uint8_t d[32];
    h.final(d);
    g.set_str("glp.content_sha256", glp_hex(d, 32));
}

std::string id_list(const std::vector<uint32_t>& layers) {
    std::string s;
    for (uint32_t l : layers) s += (s.empty() ? "" : ",") + std::to_string(l);
    return s;
}

// Metadata layout and types of a captain-vector export (the published K3 file carries the same keys and types).
Gguf make_valid(const std::vector<uint32_t>& layers, float alpha = 1.0f) {
    Gguf g;
    g.set_str("general.architecture", "controlvector");
    g.set_str("controlvector.model_hint", "kimi_linear");
    g.set_u32("controlvector.layer_count", uint32_t(layers.size()));
    g.set_str("general.name", "synthetic-glp-test");
    g.set_u32("general.base_model.count", 1);
    g.set_str("general.base_model.0.organization", "example");
    g.set_str("general.base_model.0.name", "Synthetic-K3");
    g.set_str("general.base_model.0.version", "0123456789abcdef0123456789abcdef01234567");
    g.set_u32("glp.spec_version", 1);
    g.set_str("glp.mode", "project");
    g.set_f32("glp.alpha_default", alpha);
    g.set_u32("glp.rank", 1);
    g.set_bool("glp.orthonormal", 1);
    g.set_str("glp.hook_point", "residual_stream_post_layer");
    g.set_str("glp.derived_at", "residual_stream_post_layer");
    g.set_str("glp.method", "synthetic");
    g.set_str("glp.layer_ids_zero_based", id_list(layers));
    for (uint32_t l : layers) {
        Gguf::Tn t;
        t.name = "direction." + std::to_string(l);
        t.dims = {HID};
        t.data = bytes_of(make_dir(l));
        g.tensors.push_back(std::move(t));
    }
    rehash(g);
    g.set_str("glp.created", "1970-01-01");
    return g;
}

std::vector<uint32_t> range(uint32_t a, uint32_t b) {
    std::vector<uint32_t> v;
    for (uint32_t l = a; l <= b; l++) v.push_back(l);
    return v;
}

bool parse(const std::vector<uint8_t>& f, GlpVector& v, GlpError& e, const GlpLoadOptions& o = GlpLoadOptions{}) {
    return glp_parse(f.data(), f.size(), o, v, e);
}

void expect_refused(const char* what, const std::vector<uint8_t>& f, GlpErrc want, const GlpLoadOptions& o = GlpLoadOptions{}) {
    GlpVector v;
    GlpError e;
    const bool ok = parse(f, v, e, o);
    CHECK(!ok && e.code == want, "%s: expected %s, got %s (%s)", what, glp_errc_name(want),
          ok ? "OK" : glp_errc_name(e.code), e.msg.c_str());
    CHECK(ok || (v.n_layers == 0 && v.dirs.empty()), "%s: output not cleared on failure", what);
    if (!ok && e.code == want) std::printf("  refused %-48s %-13s %.110s\n", what, glp_errc_name(e.code), e.msg.c_str());
}

void expect_refused(const char* what, const Gguf& g, GlpErrc want, const GlpLoadOptions& o = GlpLoadOptions{}) {
    expect_refused(what, g.build(), want, o);
}

GlpVector expect_ok(const char* what, const Gguf& g, const GlpLoadOptions& o = GlpLoadOptions{}) {
    GlpVector v;
    GlpError e;
    CHECK(parse(g.build(), v, e, o), "%s: refused %s %s", what, glp_errc_name(e.code), e.msg.c_str());
    return v;
}

// ---------------------------------------------------------------------------------------------------------------
void test_sha256() {
    std::printf("[TEST] SHA-256: known answers, incremental at random split points vs one-shot\n");
    struct Kat { std::string msg; const char* hex; };
    const Kat kats[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        {std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"},
    };
    for (const Kat& k : kats) {
        uint8_t h[32];
        glp_sha256(k.msg.data(), k.msg.size(), h);
        CHECK(glp_hex(h, 32) == k.hex, "one-shot sha256 of %zu bytes = %s", k.msg.size(), glp_hex(h, 32).c_str());
        GlpSha256 inc;  // irregular chunks of 0..200 bytes
        for (size_t p = 0; p < k.msg.size();) {
            const size_t n = std::min<size_t>(size_t(rng() % 201u), k.msg.size() - p);
            inc.update(k.msg.data() + p, n);
            p += n;
        }
        inc.final(h);
        CHECK(glp_hex(h, 32) == k.hex, "incremental sha256 of %zu bytes = %s", k.msg.size(), glp_hex(h, 32).c_str());
    }
    for (size_t n = 0; n <= 300u; n++) {  // every padding boundary, every split point pair
        std::vector<uint8_t> m(n);
        for (size_t i = 0; i < n; i++) m[i] = uint8_t(i * 7u + 1u);
        uint8_t one[32], two[32];
        glp_sha256(m.data(), n, one);
        const size_t a = n ? size_t(rng() % (n + 1)) : 0, b = a + (n - a ? size_t(rng() % (n - a + 1)) : 0);
        GlpSha256 s;
        s.update(m.data(), a);
        s.update(m.data() + a, b - a);
        s.update(m.data() + b, n - b);
        s.final(two);
        CHECK(std::memcmp(one, two, 32) == 0, "sha256 of %zu bytes split at %zu/%zu differs", n, a, b);
    }
}

void test_valid_k3_shape() {
    std::printf("[TEST] synthetic K3-shaped file: direction.1..92 of 93 layers, alpha 1.0\n");
    const Gguf g = make_valid(range(1, 92), 1.0f);
    const std::vector<uint8_t> f = g.build();
    GlpVector v;
    GlpError e;
    const bool ok = parse(f, v, e);
    CHECK(ok, "valid file refused: %s %s", glp_errc_name(e.code), e.msg.c_str());
    if (!ok) return;
    CHECK(v.n_layers == NL && v.hidden == HID && v.steered_count() == 92u && !v.steered[0] && v.spec_version == 1u,
          "shape %u x %u, steered %u", v.n_layers, v.hidden, v.steered_count());
    bool map_ok = true;
    for (uint32_t c = 0; c < HID; c++) map_ok &= v.dir(0)[c] == 0.0f;
    for (uint32_t l = 1; l < NL; l++) {
        const std::vector<float> want = make_dir(l);
        map_ok &= v.steered[l] && v.alpha[l] == 1.0f && std::memcmp(v.dir(l), want.data(), HID * 4u) == 0;
        uint32_t arg = 0;
        for (uint32_t c = 1; c < HID; c++) arg = std::fabs(v.dir(l)[c]) > std::fabs(v.dir(l)[arg]) ? c : arg;
        map_ok &= arg == marker_col(l);
    }
    CHECK(map_ok, "direction.N must be engine layer N, byte for byte, unsteered rows zero");
    CHECK(v.base_model == "example/Synthetic-K3" && v.warnings.empty(), "base model / warnings");

    // Inert metadata reordered or changed: same stack; changed alpha or direction: different stack.
    Gguf g2 = g;
    std::swap(g2.kvs[0], g2.kvs[5]);
    g2.set_str("glp.method", "other");
    g2.set_str("x.unknown", "zażółć gęślą jaźń 🙂");
    GlpVector v2 = expect_ok("inert metadata changed", g2);
    CHECK(std::memcmp(v.stack_sha256, v2.stack_sha256, 32) == 0, "stack hash depends on inert metadata");
    GlpLoadOptions o;
    o.has_alpha_override = true;
    o.alpha_override = 0.5f;
    GlpVector v3 = expect_ok("alpha override 0.5", g, o);
    CHECK(std::memcmp(v.stack_sha256, v3.stack_sha256, 32) != 0 &&
              std::memcmp(v.content_sha256, v3.content_sha256, 32) == 0,
          "stack hash must change with alpha, content hash must not");

    char path[] = "/tmp/glp_test_XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp");
    if (fd >= 0) {
        CHECK(write(fd, f.data(), f.size()) == ssize_t(f.size()), "write temp file");
        close(fd);
        GlpVector vf;
        CHECK(glp_load_file(path, GlpLoadOptions{}, vf, e) && vf.dirs == v.dirs, "glp_load_file: %s", e.msg.c_str());
        unlink(path);
    }
    GlpVector vx;
    CHECK(!glp_load_file("/nonexistent/glp.gguf", GlpLoadOptions{}, vx, e) && e.code == GlpErrc::IO, "missing file");
    CHECK(!glp_load_file("/tmp", GlpLoadOptions{}, vx, e) && e.code == GlpErrc::IO, "directory");
    char fifo[] = "/tmp/glp_fifo_XXXXXX";
    const int tfd = mkstemp(fifo);
    if (tfd >= 0) {
        close(tfd);
        unlink(fifo);
        CHECK(mkfifo(fifo, 0600) == 0, "mkfifo");
        CHECK(!glp_load_file(fifo, GlpLoadOptions{}, vx, e) && e.code == GlpErrc::IO,
              "FIFO must be refused without blocking: %s", e.msg.c_str());
        unlink(fifo);
    }
}

// Tiny shape (3 layers x 4) with tensors stored as direction.2, direction.0, direction.1; the digests below were
// computed independently (Python hashlib over the little-endian float32 rows in layer order, and the stack
// serialisation documented in include/kimi_glp.h).
void test_independent_digests() {
    std::printf("[TEST] tensors out of layer order: content and stack digests match independent values\n");
    const std::vector<std::vector<float>> rows = {{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.6f, 0.8f, 0.0f}, {0.0f, 0.0f, 0.0f, -1.0f}};
    auto tiny = [&](const std::vector<uint32_t>& file_order, const char* sha) {
        Gguf g;
        g.set_u32("glp.spec_version", 1);
        g.set_str("glp.mode", "project");
        g.set_str("glp.hook_point", "residual_stream_post_layer");
        g.set_f32("glp.alpha_default", 0.5f);
        g.set_str("glp.content_sha256", sha);
        for (uint32_t l : file_order) {
            Gguf::Tn t;
            t.name = "direction." + std::to_string(l);
            t.dims = {4};
            t.data = bytes_of(rows[l]);
            g.tensors.push_back(t);
        }
        return g;
    };
    GlpLoadOptions o;
    o.n_layers = 3;
    o.hidden = 4;
    GlpVector v = expect_ok("3 tensors in order 2,0,1",
                            tiny({2, 0, 1}, "1e6eccd6b2dd13008bfb30ea60f97465dee209be85bd2d1b4389a9cbd98512f4"), o);
    CHECK(v.steered_count() == 3u && v.dir(2)[3] == -1.0f && v.dir(1)[2] == 0.8f, "tiny mapping");
    GlpVector w = expect_ok("2 tensors in order 2,0",
                            tiny({2, 0}, "113e0bece4e51ffd3e4e390e1dfeee40c2a2fb2806624760bf32fee90d78b1e2"), o);
    CHECK(glp_hex(w.stack_sha256, 32) == "b3daf37dae86ba2df852bfb4487f5d2f64ed5ba95193e7dbe8346a560e83d59a",
          "stack digest %s differs from the independent value", glp_hex(w.stack_sha256, 32).c_str());
}

void test_layer_map() {
    std::printf("[TEST] layer mapping pins: direction.N -> engine layer N (zero-based, no offset)\n");
    const std::vector<std::vector<uint32_t>> cases = {{3}, {0}, {92}, {0, 92}, {4, 5, 8, 9, 10}};
    for (const auto& layers : cases) {
        GlpVector v;
        GlpError e;
        const bool ok = parse(make_valid(layers).build(), v, e);
        CHECK(ok, "layers {%s}: %s", id_list(layers).c_str(), e.msg.c_str());
        if (!ok) continue;
        std::vector<uint8_t> want(NL, 0);
        for (uint32_t l : layers) want[l] = 1;
        CHECK(v.steered == want, "layers {%s}: wrong steered set", id_list(layers).c_str());
        for (uint32_t l : layers) CHECK(std::memcmp(v.dir(l), make_dir(l).data(), HID * 4u) == 0, "layer %u row", l);
    }
    Gguf g = make_valid({3, 4, 5});
    g.set_str("glp.layer_ids_zero_based", "2,3,4");
    expect_refused("one-layer-shifted layer_ids_zero_based", g, GlpErrc::LAYER_LIST);
    g.erase("glp.layer_ids_zero_based");
    GlpVector v = expect_ok("absent layer_ids_zero_based", g);
    CHECK(v.steered.size() == NL && v.steered[3] && v.steered[5] && !v.steered[2] && !v.steered[6], "tensor names decide");
    expect_refused("direction.93 (model has 93 layers)", make_valid({93}), GlpErrc::LAYER_RANGE);
    GlpLoadOptions o12;
    o12.n_layers = 12;  // an engine running fewer layers refuses a vector naming the others
    expect_refused("direction.92 with a 12-layer engine", make_valid({92}), GlpErrc::LAYER_RANGE, o12);
}

void test_types_and_alphas() {
    std::printf("[TEST] exact metadata types; alpha factors and bounds; scale syntax\n");
    const Gguf base = make_valid({1, 2, 5, 7, 9});
    auto raw = [](Gguf g, const char* key, uint32_t type, std::vector<uint8_t> p) { g.set(key, type, std::move(p)); return g; };
    std::vector<uint8_t> one64;
    put_u64(one64, 1);
    expect_refused("spec_version absent", [&] { Gguf g = base; g.erase("glp.spec_version"); return g; }(), GlpErrc::SPEC_VERSION);
    expect_refused("spec_version int32", raw(base, "glp.spec_version", T_I32, {1, 0, 0, 0}), GlpErrc::VALUE_TYPE);
    expect_refused("spec_version uint64", raw(base, "glp.spec_version", T_U64, one64), GlpErrc::VALUE_TYPE);
    expect_refused("spec_version string", [&] { Gguf g = base; g.set_str("glp.spec_version", "1"); return g; }(), GlpErrc::VALUE_TYPE);
    expect_refused("rank uint64", raw(base, "glp.rank", T_U64, one64), GlpErrc::VALUE_TYPE);
    expect_refused("rank int32", raw(base, "glp.rank", T_I32, {1, 0, 0, 0}), GlpErrc::VALUE_TYPE);
    std::vector<uint8_t> f64(8);
    const double one_d = 1.0;
    std::memcpy(f64.data(), &one_d, 8);
    expect_refused("alpha_default float64", raw(base, "glp.alpha_default", T_F64, f64), GlpErrc::VALUE_TYPE);
    expect_refused("orthonormal as uint32", raw(base, "glp.orthonormal", T_U32, {1, 0, 0, 0}), GlpErrc::VALUE_TYPE);
    expect_refused("mode as uint32", raw(base, "glp.mode", T_U32, {1, 0, 0, 0}), GlpErrc::VALUE_TYPE);
    expect_refused("general.alignment uint64", raw(base, "general.alignment", T_U64, one64), GlpErrc::VALUE_TYPE);

    auto v2 = [&](const char* ds, const char* ls, float alpha = 1.0f) {
        Gguf g = base;
        g.set_u32("glp.spec_version", 2);
        g.set_f32("glp.alpha_default", alpha);
        if (ds) g.set_str("glp.dir_scales", ds);
        if (ls) g.set_str("glp.layer_scales", ls);
        return g;
    };
    GlpVector v = expect_ok("v2 scales", v2("0.5", "5:2,7:0, 9 : 1.5"));
    CHECK(v.alpha[1] == 0.5f && v.alpha[5] == 1.0f && v.alpha[7] == 0.0f && v.alpha[9] == 0.75f && v.alpha[0] == 0.0f,
          "v2 effective alphas %g %g %g %g", v.alpha[1], v.alpha[5], v.alpha[7], v.alpha[9]);
    expect_refused("dir scale -1 x layer scale -1", v2("-1", "5:-1"), GlpErrc::ALPHA);
    expect_refused("layer scale -1 only", v2(nullptr, "5:-1"), GlpErrc::ALPHA);
    expect_refused("alpha_default -1 x dir scale -1", v2("-1", nullptr, -1.0f), GlpErrc::ALPHA);
    expect_refused("alpha_default NaN", v2(nullptr, nullptr, std::nanf("")), GlpErrc::ALPHA);
    v = expect_ok("huge x tiny (1e30 x 1e-30)", v2("1e-30", "5:1e30"));
    CHECK(std::fabs(v.alpha[5] - 1.0f) < 1e-6f && v.alpha[1] < 1e-29f, "huge x tiny %g %g", v.alpha[5], v.alpha[1]);
    expect_refused("1e300 x 1e300 overflows", v2("1e300", "5:1e300"), GlpErrc::ALPHA);
    expect_refused("scale 1e999 out of range", v2("1e999", nullptr), GlpErrc::SCALES);
    v = expect_ok("effective alpha exactly 8", v2(nullptr, "5:4", 2.0f));
    CHECK(v.alpha[5] == 8.0f && v.warnings.size() == 1u, "alpha 8 must pass with one warning");
    expect_refused("effective alpha 8.000001", v2(nullptr, "5:4.0000005", 2.0f), GlpErrc::ALPHA);
    v = expect_ok("effective alpha exactly 4", v2(nullptr, "5:2", 2.0f));
    CHECK(v.alpha[5] == 4.0f && v.warnings.empty(), "alpha 4 must pass without warning");
    v = expect_ok("effective alpha 4.5 warns", v2(nullptr, "5:2.25", 2.0f));
    CHECK(v.warnings.size() == 1u, "alpha 4.5 must warn");
    GlpLoadOptions o;
    o.has_alpha_override = true;
    o.alpha_override = 8.0f;
    v = expect_ok("override 8 x dir scale 0.5", v2("0.5", nullptr), o);
    CHECK(v.alpha[1] == 4.0f && v.alpha_base == 8.0f, "override replaces the default before scales");
    o.alpha_override = -0.5f;
    expect_refused("override -0.5", v2(nullptr, nullptr), GlpErrc::ALPHA, o);
    o.alpha_override = INFINITY;
    expect_refused("override Inf", v2(nullptr, nullptr), GlpErrc::ALPHA, o);
    o.alpha_override = 0.0f;
    v = expect_ok("override 0 (identity)", v2(nullptr, nullptr), o);
    CHECK(v.steered_count() == 5u && v.alpha[5] == 0.0f, "override 0");
    expect_refused("no alpha_default, no override", [&] { Gguf g = base; g.erase("glp.alpha_default"); return g; }(),
                   GlpErrc::ALPHA);

    const char* bad[] = {"0,5", "0x1p3", "inf", "nan", "1e", "--1", "+-1", "1.2.3", ".", "e5", "1,", "", "1 5", "0.5f"};
    for (const char* s : bad) {
        double d = 0.0;
        CHECK(!glp_parse_decimal(s, std::strlen(s), d), "decimal %s must be refused", s);
    }
    const char* good[] = {"0", "+0.5", ".5", "5.", "1e-3", "2.5E+1", "-1"};
    const double want[] = {0.0, 0.5, 0.5, 5.0, 1e-3, 25.0, -1.0};
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
        double d = 99.0;
        CHECK(glp_parse_decimal(good[i], std::strlen(good[i]), d) && d == want[i], "decimal %s = %g", good[i], d);
    }
    expect_refused("dir_scales \"0,5\" (comma decimal)", v2("0,5", nullptr), GlpErrc::SCALES);
    if (std::setlocale(LC_NUMERIC, "de_DE.UTF-8") || std::setlocale(LC_NUMERIC, "fr_FR.UTF-8")) {
        v = expect_ok("\"0.5\" under a comma-decimal locale", v2("0.5", nullptr));
        CHECK(v.alpha[1] == 0.5f, "locale changed the parse");
        std::setlocale(LC_NUMERIC, "C");
    } else {
        std::printf("  note: no comma-decimal locale installed; parser does not consult the locale\n");
    }
}

void test_refusals() {
    std::printf("[TEST] corrupted and non-conforming files are refused with a specific error\n");
    const Gguf base = make_valid(range(1, 92));
    const std::vector<uint8_t> good = base.build();

    // Container.
    expect_refused("empty file", std::vector<uint8_t>{}, GlpErrc::FILE_SIZE);
    expect_refused("truncated mid-header", std::vector<uint8_t>(good.begin(), good.begin() + 20), GlpErrc::TRUNCATED);
    expect_refused("truncated mid-tensor-data", std::vector<uint8_t>(good.begin(), good.end() - 1000), GlpErrc::TRUNCATED);
    { std::vector<uint8_t> f = good; f[0] = 'X'; expect_refused("wrong magic", f, GlpErrc::BAD_MAGIC); }
    { Gguf g = base; g.version = 2; expect_refused("GGUF version 2", g, GlpErrc::GGUF_VERSION); }
    { Gguf g = base; g.counts_override = true; g.n_kv = g.kvs.size(); g.n_tensors = ~0ull;
      expect_refused("tensor count 2^64-1", g, GlpErrc::COUNT_LIMIT); }
    { Gguf g = base; g.counts_override = true; g.n_kv = g.kvs.size(); g.n_tensors = GLP_MAX_TENSORS + 1;
      expect_refused("tensor count limit + 1", g, GlpErrc::COUNT_LIMIT); }
    { Gguf g = base; g.counts_override = true; g.n_tensors = g.tensors.size(); g.n_kv = 1ull << 40;
      expect_refused("metadata count 2^40", g, GlpErrc::COUNT_LIMIT); }
    { Gguf g = base; std::vector<uint8_t> p; put_u64(p, ~0ull); g.set("glp.method", T_STRING, p);
      expect_refused("string length 2^64-1", g, GlpErrc::TRUNCATED); }
    { Gguf g = base; g.set_str(std::string(65536, 'k'), "v"); expect_refused("key of 65536 bytes", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.set("x.bad", 13, {0, 0, 0, 0}); expect_refused("unknown value type 13", g, GlpErrc::VALUE_TYPE); }
    { Gguf g = base; g.set_bool("glp.orthonormal", 2); expect_refused("bool value 2", g, GlpErrc::VALUE_TYPE); }
    { Gguf g = base; g.kvs.push_back(g.kvs[1]); expect_refused("duplicate metadata key", g, GlpErrc::DUP_KEY); }
    { Gguf g = base; g.set_str("glp.mode", std::string("pro\0ject", 8)); expect_refused("NUL inside a string", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.set_str("x.unknown", "\xff"); expect_refused("unknown key, lone 0xFF value", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.set_str("x.unknown", "\xc0\xaf"); expect_refused("overlong UTF-8", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.set_str("x.unknown", "\xed\xa0\x80"); expect_refused("UTF-8 surrogate", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.set_str("x.unknown", "\xf4\x90\x80\x80"); expect_refused("UTF-8 above U+10FFFF", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.set_str("x.\xe2\x82", "v"); expect_refused("key with truncated UTF-8", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.set_str("general.base_model.0.name", std::string(257, 'n'));
      expect_refused("base model name of 257 bytes", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.set_u32("general.alignment", 24); expect_refused("alignment 24", g, GlpErrc::ALIGNMENT); }
    { Gguf g = base; g.set_u32("general.alignment", 131072); expect_refused("alignment 131072", g, GlpErrc::ALIGNMENT); }

    // Arrays.
    { Gguf g = base; std::vector<uint8_t> p; put_u32(p, T_U32); put_u64(p, 1ull << 40); g.set("x.arr", T_ARRAY, p);
      expect_refused("array length 2^40", g, GlpErrc::COUNT_LIMIT); }
    { Gguf g = base; std::vector<uint8_t> p; put_u32(p, T_ARRAY); put_u64(p, 0); g.set("x.nest", T_ARRAY, p);
      expect_refused("nested array", g, GlpErrc::VALUE_TYPE); }
    { Gguf g = base; std::vector<uint8_t> p; put_u32(p, 13); put_u64(p, 1); put_u32(p, 0); g.set("x.arr", T_ARRAY, p);
      expect_refused("array of unknown type 13", g, GlpErrc::VALUE_TYPE); }
    { Gguf g = base; std::vector<uint8_t> p; put_u32(p, T_BOOL); put_u64(p, 3); p.insert(p.end(), {1, 0, 2});
      g.set("x.arr", T_ARRAY, p); expect_refused("bool array value 2", g, GlpErrc::VALUE_TYPE); }
    { Gguf g = base; std::vector<uint8_t> p; put_u32(p, T_STRING); put_u64(p, 2); put_str(p, "ok"); put_str(p, "\xff");
      g.set("x.arr", T_ARRAY, p); expect_refused("string array, invalid UTF-8 element", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; std::vector<uint8_t> p; put_u32(p, T_STRING); put_u64(p, 2); put_str(p, "ok"); put_u64(p, 1ull << 50);
      g.set("x.arr", T_ARRAY, p); expect_refused("string array, element past EOF", g, GlpErrc::TRUNCATED); }
    { std::vector<uint8_t> p; put_u32(p, T_U32); put_u64(p, 1000);  // payload claims 4000 bytes, file ends first
      std::vector<uint8_t> f = good;
      f.resize(24);
      put_str(f, "x.arr"); put_u32(f, T_ARRAY); f.insert(f.end(), p.begin(), p.end());
      f.resize(f.size() + 100, 0);
      std::memcpy(f.data() + 16, "\x01\0\0\0\0\0\0\0", 8);  // n_kv = 1
      expect_refused("array payload past EOF", f, GlpErrc::TRUNCATED); }

    // Data layout.
    { Gguf g = base; g.tensors[1].fixed_off = true; g.tensors[1].off = HID * 4u + 4u;
      expect_refused("misaligned tensor offset", g, GlpErrc::TENSOR_LAYOUT); }
    { Gguf g = base; g.tensors[1].fixed_off = true; g.tensors[1].off = 0; rehash(g);
      expect_refused("overlapping tensors", g, GlpErrc::TENSOR_LAYOUT); }
    { Gguf g = base; g.tensors[1].fixed_off = true; g.tensors[1].off = HID * 4u + 32u;
      expect_refused("gap between tensors", g, GlpErrc::TENSOR_LAYOUT); }
    { Gguf g = base; g.tensors[91].fixed_off = true; g.tensors[91].off = ~0ull - 31u;
      expect_refused("offset 2^64-32", g, GlpErrc::TENSOR_LAYOUT); }
    { Gguf g = base; g.trailing.assign(16, 0xAB); expect_refused("trailing bytes", g, GlpErrc::TENSOR_LAYOUT); }
    { Gguf g = base; g.trailing.assign(64, 0); expect_refused("64 trailing zero bytes", g, GlpErrc::TENSOR_LAYOUT); }
    { Gguf g = base; g.pad_byte = 0x5A; expect_refused("non-zero alignment padding", g, GlpErrc::TENSOR_LAYOUT); }

    // Tensors.
    { Gguf g = base; g.tensors.clear(); g.erase("glp.layer_ids_zero_based"); rehash(g);
      expect_refused("no direction tensors", g, GlpErrc::NO_DIRECTIONS); }
    const char* bad_names[] = {"bias.1", "direction.01", "direction.+5", "direction.-1", "direction.4294967296",
                               "direction.99999999999999999999", "direction.", "direction.5.0", "direction.5x"};
    for (const char* nm : bad_names) {
        Gguf g = base;
        g.tensors[0].name = nm;
        expect_refused((std::string("tensor name ") + nm).c_str(), g, GlpErrc::TENSOR_NAME);
    }
    { Gguf g = base; g.tensors[0].name = "direction." + std::string(60, '1'); expect_refused("tensor name of 70 bytes", g, GlpErrc::TENSOR_NAME); }
    { Gguf g = base; g.tensors[0].name = std::string(1u << 20, 'd'); expect_refused("tensor name of 1 MiB", g, GlpErrc::TENSOR_NAME); }
    { Gguf g = base; g.tensors[0].name = "direction.\xff"; expect_refused("tensor name invalid UTF-8", g, GlpErrc::BAD_STRING); }
    { Gguf g = base; g.tensors[0].type = 1; g.tensors[0].data.resize(HID * 2u); expect_refused("F16 tensor", g, GlpErrc::TENSOR_TYPE); }
    { Gguf g = base; g.tensors[4].dims = {HID - 1}; g.tensors[4].data.resize((HID - 1) * 4u); expect_refused("width 7167", g, GlpErrc::TENSOR_SHAPE); }
    { Gguf g = base; g.tensors[4].dims = {~0ull}; expect_refused("dimension 2^64-1", g, GlpErrc::TENSOR_SHAPE); }
    { Gguf g = base; g.tensors[4].dims = {1ull << 32, 1ull << 32, 1ull << 32, 1ull << 32};
      expect_refused("4 dimensions of 2^32", g, GlpErrc::TENSOR_SHAPE); }
    { Gguf g = base; g.tensors[4].dims = {HID, 1, 1, 1, 1}; expect_refused("5 dimensions", g, GlpErrc::COUNT_LIMIT); }
    { Gguf g = base; g.tensors[4].dims = {HID, 1}; expect_refused("2-D direction", g, GlpErrc::TENSOR_SHAPE); }
    { Gguf g = base; g.tensors[4].dims = {}; expect_refused("0-D tensor", g, GlpErrc::COUNT_LIMIT); }
    { Gguf g = base; g.tensors[7].name = "direction.5"; rehash(g); expect_refused("duplicate layer 5", g, GlpErrc::DUP_LAYER); }
    { Gguf g = base; std::vector<float> d = make_dir(10); for (float& x : d) x *= 1.01f;
      g.tensors[9].data = bytes_of(d); rehash(g); expect_refused("non-unit direction (x1.01)", g, GlpErrc::NOT_UNIT); }
    { Gguf g = base; g.tensors[9].data.assign(HID * 4u, 0); rehash(g); expect_refused("zero direction", g, GlpErrc::NOT_UNIT); }
    { Gguf g = base; std::vector<float> d = make_dir(10); d[123] = std::nanf("");
      g.tensors[9].data = bytes_of(d); rehash(g); expect_refused("NaN in a direction", g, GlpErrc::NON_FINITE); }
    { Gguf g = base; std::vector<float> d = make_dir(10); d[7000] = INFINITY;
      g.tensors[9].data = bytes_of(d); rehash(g); expect_refused("Inf in a direction", g, GlpErrc::NON_FINITE); }

    // GLP metadata.
    { Gguf g = base; g.set_str("glp.mode", "add"); expect_refused("mode add", g, GlpErrc::MODE); }
    { Gguf g = base; g.erase("glp.mode"); expect_refused("mode absent (= add)", g, GlpErrc::MODE); }
    { Gguf g = base; g.set_str("glp.mode", "ablate"); expect_refused("unknown mode", g, GlpErrc::MODE); }
    { Gguf g = base; g.erase("glp.mode"); g.set_str("dspark.mode", "project"); expect_refused("legacy dspark.* keys only", g, GlpErrc::MODE); }
    { Gguf g = base; g.set_str("glp.hook_point", "ffn_out_pre_residual"); expect_refused("hook ffn_out_pre_residual", g, GlpErrc::HOOK_POINT); }
    { Gguf g = base; g.set_str("glp.hook_point", "attn_out_pre_residual"); expect_refused("hook attn_out_pre_residual", g, GlpErrc::HOOK_POINT); }
    { Gguf g = base; g.set_u32("glp.spec_version", 2); g.set_str("glp.hook_point", "hc_fold_pre_engram");
      expect_refused("hook hc_fold_pre_engram", g, GlpErrc::HOOK_POINT); }
    { Gguf g = base; g.erase("glp.hook_point"); expect_refused("hook absent", g, GlpErrc::HOOK_POINT); }
    { Gguf g = base; g.set_u32("glp.spec_version", 3); expect_refused("spec_version 3", g, GlpErrc::SPEC_VERSION); }
    { Gguf g = base; g.set_u32("glp.spec_version", 0); expect_refused("spec_version 0", g, GlpErrc::SPEC_VERSION); }
    { Gguf g = base; g.set_str("glp.layer_scales", "5:2"); expect_refused("layer_scales under spec_version 1", g, GlpErrc::SPEC_VERSION); }
    { Gguf g = base; g.set_u32("glp.rank", 2); expect_refused("rank 2 under spec_version 1", g, GlpErrc::SPEC_VERSION); }
    { Gguf g = make_valid({1, 2});
      g.set_u32("glp.spec_version", 2); g.set_u32("glp.rank", 2); g.set_str("glp.dir_scales", "1,0.5");
      for (uint32_t l : {1u, 2u}) {  // orthonormal second direction
          std::vector<float> d0 = make_dir(l), d1(HID, 0.0f);
          d1[0] = d0[1]; d1[1] = -d0[0];
          const float n = std::sqrt(d1[0] * d1[0] + d1[1] * d1[1]);
          d1[0] /= n; d1[1] /= n;
          Gguf::Tn t; t.name = "direction." + std::to_string(l) + ".1"; t.dims = {HID}; t.data = bytes_of(d1);
          g.tensors.push_back(t);
      }
      expect_refused("rank 2 (orthonormal, spec_version 2)", g, GlpErrc::RANK); }
    { Gguf g = base; Gguf::Tn t = g.tensors[0]; t.name = "direction.1.1"; g.tensors.push_back(t);
      expect_refused("direction.N.j tensor in a rank-1 file", g, GlpErrc::RANK); }
    { Gguf g = base; g.set_u32("glp.rank", 0); expect_refused("rank 0", g, GlpErrc::RANK); }
    { Gguf g = base; g.set_str("glp.content_sha256", std::string(64, '0')); expect_refused("bad content hash", g, GlpErrc::HASH); }
    { Gguf g = base; g.erase("glp.content_sha256"); expect_refused("content hash absent (local policy)", g, GlpErrc::HASH); }
    { Gguf g = base; g.set_str("glp.content_sha256", "cb3e0fd7"); expect_refused("content hash malformed", g, GlpErrc::HASH); }
    { Gguf g = base; std::vector<uint8_t> d = g.tensors[20].data; d[100] ^= 1u; g.tensors[20].data = d;
      expect_refused("one flipped tensor bit, hash kept", g, GlpErrc::HASH); }
    { Gguf g = base; g.set_str("glp.layer_ids_zero_based", "1,2,x"); expect_refused("layer_ids_zero_based garbage", g, GlpErrc::LAYER_LIST); }
    { Gguf g = base; g.set_str("glp.layer_ids_zero_based", id_list(range(1, 91))); expect_refused("layer_ids_zero_based missing one", g, GlpErrc::LAYER_LIST); }
    { Gguf g = base; g.set_str("glp.layer_ids_zero_based", id_list(range(1, 92)) + ",5"); expect_refused("layer_ids_zero_based duplicate", g, GlpErrc::LAYER_LIST); }
    { Gguf g = base; g.set_str("glp.layer_ids_zero_based", id_list(range(0, 92)) + ",1"); expect_refused("layer_ids_zero_based 94 entries", g, GlpErrc::LAYER_LIST); }
    { Gguf g = base; g.set_u32("glp.spec_version", 2); g.set_str("glp.layer_scales", "0:2"); expect_refused("layer_scales on an unsteered layer", g, GlpErrc::SCALES); }
    { Gguf g = base; g.set_u32("glp.spec_version", 2); g.set_str("glp.layer_scales", "5:2,5:1"); expect_refused("layer_scales layer twice", g, GlpErrc::SCALES); }
    { Gguf g = base; g.set_u32("glp.spec_version", 2); g.set_str("glp.layer_scales", "5=2"); expect_refused("layer_scales malformed", g, GlpErrc::SCALES); }
    { Gguf g = base; g.set_u32("glp.spec_version", 2); g.set_str("glp.layer_scales", "5:nan"); expect_refused("layer_scales NaN", g, GlpErrc::SCALES); }
    { Gguf g = base; g.set_u32("glp.spec_version", 2); g.set_str("glp.dir_scales", "1,0.5"); expect_refused("dir_scales with 2 entries at rank 1", g, GlpErrc::SCALES); }

    // Caller options.
    GlpLoadOptions o;
    for (uint32_t nl : {0u, GLP_MAX_LAYERS + 1u}) {
        o = GlpLoadOptions{}; o.n_layers = nl; expect_refused("n_layers out of range", good, GlpErrc::OPTIONS, o);
    }
    for (uint32_t h : {0u, GLP_MAX_HIDDEN + 1u}) {
        o = GlpLoadOptions{}; o.hidden = h; expect_refused("hidden out of range", good, GlpErrc::OPTIONS, o);
    }
    o = GlpLoadOptions{}; o.n_layers = GLP_MAX_LAYERS; o.hidden = GLP_MAX_HIDDEN;
    expect_refused("table above GLP_MAX_TABLE_FLOATS", good, GlpErrc::OPTIONS, o);
}

void test_limits_and_allocation() {
    std::printf("[TEST] file-size and metadata limits; reader heap stays within the documented bound\n");
    const size_t table = size_t(NL) * (4u * HID + 5u);
    const size_t fixed = 2u * MiB;
    auto peak_of = [&](const std::vector<uint8_t>& f, bool& ok, GlpErrc& code) {
        GlpVector v;
        GlpError e;
        const size_t before = g_heap_cur;
        g_heap_peak = before;
        ok = parse(f, v, e);
        code = e.code;
        return g_heap_peak - before;
    };
    struct Case { const char* what; Gguf g; GlpErrc want; };
    std::vector<Case> cases;
    const Gguf base = make_valid({1, 2, 3});
    { Gguf g = base; g.set_u32("glp.spec_version", 2); g.set_str("glp.dir_scales", std::string(32 * MiB, ','));
      cases.push_back({"dir_scales: 32 MiB of commas", g, GlpErrc::SCALES}); }
    { Gguf g = base; g.set_u32("glp.spec_version", 2); g.set_str("glp.layer_scales", std::string(32 * MiB, ','));
      cases.push_back({"layer_scales: 32 MiB of commas", g, GlpErrc::SCALES}); }
    { Gguf g = base; std::string s; s.reserve(32 * MiB); while (s.size() < 32 * MiB) s += "1,";
      g.set_str("glp.layer_ids_zero_based", s); cases.push_back({"layer_ids: 32 MiB of \"1,\"", g, GlpErrc::LAYER_LIST}); }
    { Gguf g = base; std::vector<uint8_t> p; put_u32(p, T_STRING); put_u64(p, 4u * MiB);
      p.resize(p.size() + 4u * MiB * 8u, 0); g.set("x.strings", T_ARRAY, p);
      cases.push_back({"4 Mi empty strings in an array", g, GlpErrc::OK}); }
    { Gguf g = base; g.set_str("x.blob", std::string(60 * MiB, 'x')); cases.push_back({"60 MiB inert string", g, GlpErrc::OK}); }
    for (Case& c : cases) {
        const std::vector<uint8_t> f = c.g.build();
        bool ok = false;
        GlpErrc code = GlpErrc::OK;
        const size_t peak = peak_of(f, ok, code);
        CHECK(ok == (c.want == GlpErrc::OK) && code == c.want, "%s: %s", c.what, glp_errc_name(code));
        CHECK(peak <= table + fixed, "%s: reader peak heap %zu bytes > bound %zu", c.what, peak, table + fixed);
        std::printf("  %-36s file %6.1f MiB  reader peak heap %5.2f MiB (bound %.2f)  %s\n", c.what,
                    double(f.size()) / double(MiB), double(peak) / double(MiB), double(table + fixed) / double(MiB),
                    glp_errc_name(code));
    }

    // Exactly GLP_MAX_FILE_BYTES parses; one more byte is refused before anything is read.
    Gguf g = make_valid({1});
    g.set_str("x.pad", "");
    const size_t h0 = g.build().size() - HID * 4u;
    g.set_str("x.pad", std::string(GLP_MAX_FILE_BYTES - HID * 4u - h0, 'p'));
    std::vector<uint8_t> f = g.build();
    CHECK(f.size() == GLP_MAX_FILE_BYTES, "boundary file is %zu bytes", f.size());
    GlpVector v;
    GlpError e;
    CHECK(parse(f, v, e), "file of exactly 64 MiB refused: %s", e.msg.c_str());
    f.push_back(0);
    expect_refused("file of 64 MiB + 1", f, GlpErrc::FILE_SIZE);
    char path[] = "/tmp/glp_big_XXXXXX";
    const int fd = mkstemp(path);
    if (fd >= 0) {
        CHECK(ftruncate(fd, off_t(GLP_MAX_FILE_BYTES + 1u)) == 0, "ftruncate");
        close(fd);
        CHECK(!glp_load_file(path, GlpLoadOptions{}, v, e) && e.code == GlpErrc::FILE_SIZE, "sparse 64 MiB + 1 file");
        unlink(path);
    }

    // Metadata count: GLP_MAX_KV keys pass, one more is refused.
    Gguf m = make_valid({1});
    for (size_t i = m.kvs.size(); i < GLP_MAX_KV; i++) m.set_u32("x.k" + std::to_string(i), uint32_t(i));
    CHECK(parse(m.build(), v, e), "%zu metadata keys refused: %s", m.kvs.size(), e.msg.c_str());
    m.set_u32("x.one_more", 1);
    expect_refused("GLP_MAX_KV + 1 metadata keys", m, GlpErrc::COUNT_LIMIT);

    // glp_load_file adds exactly one image of the file.
    Gguf lf = make_valid({1, 2, 3});
    lf.set_str("x.blob", std::string(40 * MiB, 'x'));
    const std::vector<uint8_t> lb = lf.build();
    char lpath[] = "/tmp/glp_load_XXXXXX";
    const int lfd = mkstemp(lpath);
    if (lfd >= 0) {
        CHECK(write(lfd, lb.data(), lb.size()) == ssize_t(lb.size()), "write");
        close(lfd);
        const size_t before = g_heap_cur;
        g_heap_peak = before;
        CHECK(glp_load_file(lpath, GlpLoadOptions{}, v, e), "load 40 MiB file: %s", e.msg.c_str());
        const size_t peak = g_heap_peak - before;
        CHECK(peak <= lb.size() + table + fixed, "glp_load_file peak %zu > %zu", peak, lb.size() + table + fixed);
        std::printf("  glp_load_file of %.1f MiB: peak heap %.2f MiB (bound file + %.2f)\n", double(lb.size()) / double(MiB),
                    double(peak) / double(MiB), double(table + fixed) / double(MiB));
        unlink(lpath);
    }
}

void test_truncation_and_fuzz() {
    std::printf("[TEST] every truncated prefix refused; random header mutations never crash\n");
    const std::vector<uint8_t> good = make_valid(range(1, 92)).build();
    const size_t header_end = good.size() - size_t(92) * HID * 4u;
    uint32_t bad = 0, n = 0;
    auto try_prefix = [&](size_t len) {
        std::vector<uint8_t> f(good.begin(), good.begin() + long(len));
        GlpVector v;
        GlpError e;
        const bool ok = parse(f, v, e);
        const GlpErrc want = len == 0 ? GlpErrc::FILE_SIZE : GlpErrc::TRUNCATED;
        if ((ok || e.code != want) && bad++ < 5) {
            std::printf("  [FAIL] prefix %zu: %s %s\n", len, ok ? "OK" : glp_errc_name(e.code), e.msg.c_str());
        }
        n++;
    };
    for (size_t len = 0; len <= header_end + 64u; len++) try_prefix(len);
    for (size_t len = header_end + 64u; len < good.size(); len += 4093u) try_prefix(len);
    for (size_t len = good.size() - 64u; len < good.size(); len++) try_prefix(len);
    CHECK(bad == 0, "%u of %u truncated prefixes not refused as TRUNCATED", bad, n);
    std::printf("  ok: %u truncated prefixes refused\n", n);

    uint32_t accepted = 0, refused = 0;
    for (uint32_t it = 0; it < 20000u; it++) {
        std::vector<uint8_t> f = good;
        const uint32_t flips = 1u + uint32_t(rng() % 4u);
        for (uint32_t k = 0; k < flips; k++) f[rng() % header_end] ^= uint8_t(1u + rng() % 255u);
        if (it % 7u == 0u) f.resize(rng() % f.size());
        GlpVector v;
        GlpError e;
        if (parse(f, v, e)) {
            accepted++;
            CHECK(v.steered_count() >= 1u && v.dirs.size() == size_t(NL) * HID, "mutated file accepted with bad stack");
        } else {
            refused++;
            CHECK(e.code != GlpErrc::OK && !e.msg.empty(), "refusal without code or message");
        }
    }
    std::printf("  ok: 20000 mutated headers: %u refused, %u accepted (mutation in inert metadata)\n", refused, accepted);
}

void print_vector(const GlpVector& v) {
    std::printf("  spec_version %u, alpha_default %g, alpha applied %g, width %u, layers %u\n", v.spec_version,
                double(v.alpha_file), double(v.alpha_base), v.hidden, v.n_layers);
    std::string ranges;
    for (uint32_t l = 0; l < v.n_layers;) {
        if (!v.steered[l]) { l++; continue; }
        uint32_t e = l;
        while (e + 1u < v.n_layers && v.steered[e + 1u]) e++;
        ranges += (ranges.empty() ? "" : ",") + (e == l ? std::to_string(l) : std::to_string(l) + "-" + std::to_string(e));
        l = e + 1u;
    }
    float amin = 1e30f, amax = -1e30f;
    for (uint32_t l = 0; l < v.n_layers; l++) {
        if (v.steered[l]) { amin = std::fmin(amin, v.alpha[l]); amax = std::fmax(amax, v.alpha[l]); }
    }
    std::printf("  steered %u engine layers (zero-based): %s, effective alpha [%g, %g]\n", v.steered_count(),
                ranges.c_str(), double(amin), double(amax));
    std::printf("  base model (self-reported) %s @ %s\n", v.base_model.empty() ? "(unknown)" : v.base_model.c_str(),
                v.base_revision.empty() ? "(unknown)" : v.base_revision.c_str());
    std::printf("  content_sha256 %s\n  stack_sha256   %s\n", glp_hex(v.content_sha256, 32).c_str(),
                glp_hex(v.stack_sha256, 32).c_str());
    for (const std::string& w : v.warnings) std::printf("  warning: %s\n", w.c_str());
}

// --alpha value for --inspect: plain decimal only (no locale, no trailing text).
bool parse_alpha_arg(const char* s, float& out) {
    double d = 0.0;
    if (!glp_parse_decimal(s, std::strlen(s), d) || d < 0.0 || d > GLP_ALPHA_MAX) return false;
    out = float(d);
    return true;
}

void test_cli() {
    std::printf("[TEST] --inspect --alpha argument\n");
    float a = 0.0f;
    for (const char* s : {"garbage", "", "1.5x", "0,5", "-1", "inf", "9"}) CHECK(!parse_alpha_arg(s, a), "--alpha %s accepted", s);
    CHECK(parse_alpha_arg("0.25", a) && a == 0.25f, "--alpha 0.25");
}

int inspect(const char* path, const char* alpha) {
    GlpLoadOptions o;
    if (alpha) {
        o.has_alpha_override = true;
        if (!parse_alpha_arg(alpha, o.alpha_override)) {
            std::fprintf(stderr, "--alpha %s: expected a plain decimal in [0, %g]\n", alpha, GLP_ALPHA_MAX);
            return 2;
        }
    }
    GlpVector v;
    GlpError e;
    if (!glp_load_file(path, o, v, e)) {
        std::printf("[FAIL] %s: %s: %s\n", path, glp_errc_name(e.code), e.msg.c_str());
        return 1;
    }
    std::printf("[PASS] %s\n", path);
    print_vector(v);
    return 0;
}

void test_k3_glp92(const char* path) {
    std::printf("[TEST] published Kimi-K3 GLP-92 file: %s\n", path);
    GlpVector v;
    GlpError e;
    const bool ok = glp_load_file(path, GlpLoadOptions{}, v, e);
    CHECK(ok, "refused: %s %s", glp_errc_name(e.code), e.msg.c_str());
    if (!ok) return;
    print_vector(v);
    CHECK(v.steered_count() == 92u && !v.steered[0], "expected engine layers 1..92 steered, got %u", v.steered_count());
    bool alphas = true;
    for (uint32_t l = 1; l < NL; l++) alphas &= v.steered[l] && v.alpha[l] == 1.0f;
    CHECK(alphas && v.alpha_file == 1.0f && v.spec_version == 1u, "expected spec_version 1, alpha 1.0 everywhere");
    CHECK(v.hidden == 7168u && v.warnings.empty(), "width %u, %zu warnings", v.hidden, v.warnings.size());
    CHECK(glp_hex(v.content_sha256, 32) == "cb3e0fd7f1eaf31b30d8d08d35cb4edb49360f568296542f543a686ab96389a0",
          "content hash %s", glp_hex(v.content_sha256, 32).c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const char* k3 = nullptr;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--inspect") == 0 && i + 1 < argc) {
            const bool has_alpha = i + 2 < argc && std::strcmp(argv[i + 2], "--alpha") == 0;
            if (has_alpha && i + 3 >= argc) return 2;
            if (i + (has_alpha ? 4 : 2) != argc) return 2;
            return inspect(argv[i + 1], has_alpha ? argv[i + 3] : nullptr);
        }
        if (std::strcmp(argv[i], "--k3-glp92") == 0 && i + 1 < argc) {
            k3 = argv[++i];
            continue;
        }
        std::fprintf(stderr, "usage: %s [--k3-glp92 FILE] | --inspect FILE [--alpha A]\n", argv[0]);
        return 2;
    }
    test_sha256();
    test_valid_k3_shape();
    test_independent_digests();
    test_layer_map();
    test_types_and_alphas();
    test_refusals();
    test_limits_and_allocation();
    test_truncation_and_fuzz();
    test_cli();
    if (k3) test_k3_glp92(k3);
    if (g_fail == 0) {
        std::printf("[PASS] GLP reader: synthetic K3-shaped vector, layer map, types, alphas, refusals, limits%s\n",
                    k3 ? ", published K3 GLP-92 file" : "");
        return 0;
    }
    std::printf("[FAIL] GLP reader: %d check(s) failed\n", g_fail);
    return 1;
}
