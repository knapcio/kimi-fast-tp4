// kimi_glp.cpp — GLP steering-vector reader: strict GGUF v3 parse plus the GLP reader-conformance gates.
// Format, accepted profile, mapping and memory bound: include/kimi_glp.h.
#include "kimi_glp.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string_view>
#include <system_error>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "kimi_glp reads GGUF (little-endian) with plain loads: little-endian host required"
#endif

namespace kimi_glp {

// ---------------------------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

}  // namespace

GlpSha256::GlpSha256()
    : h{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
      buf{}, used(0), total(0) {}

void GlpSha256::block(const uint8_t* p) {
    uint32_t w[64];
    for (uint32_t t = 0; t < 16u; t++) {
        w[t] = (uint32_t(p[4 * t]) << 24) | (uint32_t(p[4 * t + 1]) << 16) | (uint32_t(p[4 * t + 2]) << 8) |
               uint32_t(p[4 * t + 3]);
    }
    for (uint32_t t = 16; t < 64u; t++) {
        const uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
        const uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
        w[t] = w[t - 16] + s0 + w[t - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (uint32_t t = 0; t < 64u; t++) {
        const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K256[t] + w[t];
        const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

void GlpSha256::update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total += len;
    while (len > 0) {
        if (used == 0 && len >= 64u) {
            block(p);
            p += 64; len -= 64;
            continue;
        }
        const size_t take = std::min<size_t>(64u - used, len);
        std::memcpy(buf + used, p, take);
        used += uint32_t(take); p += take; len -= take;
        if (used == 64u) { block(buf); used = 0; }
    }
}

void GlpSha256::final(uint8_t out[32]) {
    const uint64_t bits = total * 8u;
    const uint8_t pad80 = 0x80u, zero = 0u;
    update(&pad80, 1);
    while (used != 56u) update(&zero, 1);
    uint8_t len_be[8];
    for (int i = 0; i < 8; i++) len_be[i] = uint8_t(bits >> (56 - 8 * i));
    update(len_be, 8);
    for (int i = 0; i < 8; i++) {
        out[4 * i]     = uint8_t(h[i] >> 24);
        out[4 * i + 1] = uint8_t(h[i] >> 16);
        out[4 * i + 2] = uint8_t(h[i] >> 8);
        out[4 * i + 3] = uint8_t(h[i]);
    }
}

namespace {

// ---------------------------------------------------------------------------------------------------------------
// GGUF container
// ---------------------------------------------------------------------------------------------------------------
enum GgufType : uint32_t {
    T_U8 = 0, T_I8 = 1, T_U16 = 2, T_I16 = 3, T_U32 = 4, T_I32 = 5, T_F32 = 6, T_BOOL = 7,
    T_STRING = 8, T_ARRAY = 9, T_U64 = 10, T_I64 = 11, T_F64 = 12,
};
constexpr uint32_t GGML_TYPE_F32 = 0u;

// Byte size of a fixed-size scalar type, 0 for string / array / unknown.
uint32_t scalar_size(uint32_t t) {
    switch (t) {
        case T_U8: case T_I8: case T_BOOL: return 1u;
        case T_U16: case T_I16: return 2u;
        case T_U32: case T_I32: case T_F32: return 4u;
        case T_U64: case T_I64: case T_F64: return 8u;
        default: return 0u;
    }
}

const char* type_name(uint32_t t) {
    static const char* names[] = {"uint8", "int8", "uint16", "int16", "uint32", "int32", "float32", "bool",
                                  "string", "array", "uint64", "int64", "float64"};
    return t <= T_F64 ? names[t] : "unknown";
}

// A byte range of the file; strings are never copied while parsing.
struct Span {
    uint64_t off = 0;
    uint64_t len = 0;
};

struct KvValue {
    uint32_t type = 0;
    Span     str;               // T_STRING
    uint64_t raw = 0;           // fixed-size scalars, little-endian bits
    uint32_t arr_type = 0;      // T_ARRAY
    uint64_t arr_count = 0;
};

struct TensorInfo {
    Span     name;
    uint32_t n_dims = 0;
    uint64_t dims[GLP_MAX_DIMS] = {};
    uint32_t type = 0;
    uint64_t offset = 0;
    uint32_t layer = 0;
    uint64_t abs_off = 0;
};

using KvMap = std::map<std::string_view, KvValue>;

bool fail(GlpError& err, GlpErrc code, std::string msg) {
    err.code = code;
    err.msg  = std::move(msg);
    return false;
}

std::string quoted(std::string_view s) {
    std::string out = "\"";
    for (char c : s.substr(0, 80)) out += (c >= 0x20 && c < 0x7f) ? c : '?';
    if (s.size() > 80u) out += "...";
    return out + "\"";
}

// RFC 3629 UTF-8 (no overlong forms, no surrogates, at most U+10FFFF); NUL is refused as local policy.
bool valid_utf8(const uint8_t* p, uint64_t n) {
    uint64_t i = 0;
    while (i < n) {
        const uint8_t c = p[i];
        if (c == 0u) return false;
        if (c < 0x80u) { i++; continue; }
        uint32_t extra = 0, cp = 0;
        if (c >= 0xC2u && c <= 0xDFu)      { extra = 1; cp = c & 0x1Fu; }
        else if (c >= 0xE0u && c <= 0xEFu) { extra = 2; cp = c & 0x0Fu; }
        else if (c >= 0xF0u && c <= 0xF4u) { extra = 3; cp = c & 0x07u; }
        else return false;
        if (n - i - 1u < extra) return false;
        for (uint32_t k = 1; k <= extra; k++) {
            const uint8_t b = p[i + k];
            if ((b & 0xC0u) != 0x80u) return false;
            cp = (cp << 6) | (b & 0x3Fu);
        }
        if (extra == 2u && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) return false;
        if (extra == 3u && (cp < 0x10000u || cp > 0x10FFFFu)) return false;
        i += extra + 1u;
    }
    return true;
}

struct Reader {
    const uint8_t* p;
    uint64_t n;
    uint64_t off;
    GlpError& err;

    bool need(uint64_t len, const char* what) {
        if (len > n - off) {
            return fail(err, GlpErrc::TRUNCATED, std::string("file truncated while reading ") + what + " at byte " +
                                                     std::to_string(off) + " of " + std::to_string(n));
        }
        return true;
    }
    template <class T>
    bool get(T& v, const char* what) {
        if (!need(sizeof(T), what)) return false;
        std::memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return true;
    }
    // A GGUF string: length checked against max_len (code over) before the file bounds, then UTF-8.
    bool str(Span& s, const char* what, uint64_t max_len, GlpErrc over) {
        if (!get(s.len, what)) return false;
        if (s.len > max_len) {
            return fail(err, over, std::string(what) + " of " + std::to_string(s.len) + " bytes exceeds " +
                                       std::to_string(max_len));
        }
        if (!need(s.len, what)) return false;
        s.off = off;
        off += s.len;
        if (!valid_utf8(p + s.off, s.len)) {
            return fail(err, GlpErrc::BAD_STRING, std::string("invalid UTF-8 or NUL in ") + what + " at byte " +
                                                      std::to_string(s.off));
        }
        return true;
    }
    std::string_view view(const Span& s) const {
        return std::string_view(reinterpret_cast<const char*>(p + s.off), size_t(s.len));
    }
};

bool read_kv(Reader& r, KvMap& kv) {
    Span key;
    if (!r.str(key, "metadata key", GLP_MAX_KEY_BYTES, GlpErrc::BAD_STRING)) return false;
    if (key.len == 0u) return fail(r.err, GlpErrc::BAD_STRING, "empty metadata key");
    const std::string_view k = r.view(key);
    KvValue v;
    if (!r.get(v.type, "metadata value type")) return false;
    if (v.type == T_STRING) {
        if (!r.str(v.str, "metadata string", UINT64_MAX, GlpErrc::TRUNCATED)) return false;
    } else if (v.type == T_ARRAY) {
        if (!r.get(v.arr_type, "array element type") || !r.get(v.arr_count, "array length")) return false;
        if (v.arr_type == T_ARRAY) return fail(r.err, GlpErrc::VALUE_TYPE, "nested array in key " + quoted(k));
        if (v.arr_count > GLP_MAX_FILE_BYTES) {
            return fail(r.err, GlpErrc::COUNT_LIMIT, "array length " + std::to_string(v.arr_count) + " in key " +
                                                         quoted(k));
        }
        const uint32_t es = scalar_size(v.arr_type);
        if (v.arr_type == T_STRING) {
            for (uint64_t i = 0; i < v.arr_count; i++) {
                Span s;
                if (!r.str(s, "array string", UINT64_MAX, GlpErrc::TRUNCATED)) return false;
            }
        } else if (es != 0u) {
            if (!r.need(v.arr_count * es, "array payload")) return false;
            if (v.arr_type == T_BOOL) {
                for (uint64_t i = 0; i < v.arr_count; i++) {
                    if (r.p[r.off + i] > 1u) return fail(r.err, GlpErrc::VALUE_TYPE, "bool array value in " + quoted(k));
                }
            }
            r.off += v.arr_count * es;
        } else {
            return fail(r.err, GlpErrc::VALUE_TYPE, "unknown GGUF array element type " + std::to_string(v.arr_type) +
                                                        " in key " + quoted(k));
        }
    } else {
        const uint32_t es = scalar_size(v.type);
        if (es == 0u) {
            return fail(r.err, GlpErrc::VALUE_TYPE, "unknown GGUF value type " + std::to_string(v.type) +
                                                        " for key " + quoted(k));
        }
        if (!r.need(es, "metadata value")) return false;
        std::memcpy(&v.raw, r.p + r.off, es);
        r.off += es;
        if (v.type == T_BOOL && v.raw > 1u) {
            return fail(r.err, GlpErrc::VALUE_TYPE, "bool value " + std::to_string(v.raw) + " for key " + quoted(k));
        }
    }
    if (!kv.emplace(k, v).second) return fail(r.err, GlpErrc::DUP_KEY, "duplicate metadata key " + quoted(k));
    return true;
}

struct Container {
    const uint8_t* data = nullptr;
    uint64_t size = 0;
    KvMap kv;
    std::vector<TensorInfo> ti;
    uint64_t header_end = 0;
    uint64_t alignment  = 32;

    std::string_view view(const Span& s) const {
        return std::string_view(reinterpret_cast<const char*>(data + s.off), size_t(s.len));
    }
};

bool read_container(Container& c, GlpError& err) {
    Reader r{c.data, c.size, 0, err};
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.get(magic, "magic")) return false;
    if (magic != 0x46554747u) return fail(err, GlpErrc::BAD_MAGIC, "not a GGUF file (bad magic)");
    if (!r.get(version, "GGUF version")) return false;
    if (version != 3u) {
        return fail(err, GlpErrc::GGUF_VERSION, "GGUF version " + std::to_string(version) + ", expected 3");
    }
    if (!r.get(n_tensors, "tensor count") || !r.get(n_kv, "metadata count")) return false;
    if (n_tensors > GLP_MAX_TENSORS) {
        return fail(err, GlpErrc::COUNT_LIMIT, "tensor count " + std::to_string(n_tensors) + " exceeds " +
                                                   std::to_string(GLP_MAX_TENSORS));
    }
    if (n_kv > GLP_MAX_KV) {
        return fail(err, GlpErrc::COUNT_LIMIT, "metadata count " + std::to_string(n_kv) + " exceeds " +
                                                   std::to_string(GLP_MAX_KV));
    }
    for (uint64_t k = 0; k < n_kv; k++) {
        if (!read_kv(r, c.kv)) return false;
    }
    c.ti.resize(static_cast<size_t>(n_tensors));
    for (TensorInfo& t : c.ti) {
        if (!r.str(t.name, "tensor name", GLP_MAX_NAME_BYTES, GlpErrc::TENSOR_NAME) ||
            !r.get(t.n_dims, "tensor dimension count")) {
            return false;
        }
        if (t.n_dims == 0u || t.n_dims > GLP_MAX_DIMS) {
            return fail(err, GlpErrc::COUNT_LIMIT, "tensor " + quoted(c.view(t.name)) + " has " +
                                                       std::to_string(t.n_dims) + " dimensions");
        }
        for (uint32_t d = 0; d < t.n_dims; d++) {
            if (!r.get(t.dims[d], "tensor dimension")) return false;
        }
        if (!r.get(t.type, "tensor type") || !r.get(t.offset, "tensor offset")) return false;
    }
    c.header_end = r.off;
    auto it = c.kv.find("general.alignment");
    if (it != c.kv.end()) {
        if (it->second.type != T_U32) {
            return fail(err, GlpErrc::VALUE_TYPE, std::string("general.alignment has type ") +
                                                      type_name(it->second.type) + ", expected uint32");
        }
        c.alignment = it->second.raw;
        if (c.alignment < 8u || c.alignment > 65536u || (c.alignment & (c.alignment - 1u)) != 0u) {
            return fail(err, GlpErrc::ALIGNMENT, "general.alignment " + std::to_string(c.alignment) +
                                                     " is not a power of two in [8, 65536]");
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Typed metadata access: the type must be exactly the one the specification names.
// ---------------------------------------------------------------------------------------------------------------
const KvValue* typed(const Container& c, const char* key, uint32_t type, bool& present, GlpError& err) {
    present = false;
    auto it = c.kv.find(key);
    if (it == c.kv.end()) return nullptr;
    if (it->second.type != type) {
        fail(err, GlpErrc::VALUE_TYPE, std::string(key) + " has type " + type_name(it->second.type) + ", expected " +
                                           type_name(type));
        return nullptr;
    }
    present = true;
    return &it->second;
}

bool get_str(const Container& c, const char* key, bool& present, std::string_view& out, GlpError& err) {
    const KvValue* v = typed(c, key, T_STRING, present, err);
    if (v) out = c.view(v->str);
    return present || err.code == GlpErrc::OK;
}

bool get_u32(const Container& c, const char* key, bool& present, uint32_t& out, GlpError& err) {
    const KvValue* v = typed(c, key, T_U32, present, err);
    if (v) out = uint32_t(v->raw);
    return present || err.code == GlpErrc::OK;
}

bool get_f32(const Container& c, const char* key, bool& present, float& out, GlpError& err) {
    const KvValue* v = typed(c, key, T_F32, present, err);
    if (v) {
        const uint32_t bits = uint32_t(v->raw);
        std::memcpy(&out, &bits, 4);
    }
    return present || err.code == GlpErrc::OK;
}

// A string the output keeps: bounded copy.
bool get_kept(const Container& c, const char* key, std::string& out, GlpError& err) {
    bool present = false;
    std::string_view s;
    if (!get_str(c, key, present, s, err)) return false;
    if (!present) return true;
    if (s.size() > GLP_MAX_KEPT_BYTES) {
        return fail(err, GlpErrc::BAD_STRING, std::string(key) + " is " + std::to_string(s.size()) +
                                                  " bytes, more than " + std::to_string(GLP_MAX_KEPT_BYTES));
    }
    out.assign(s.data(), s.size());
    return true;
}

// Strict decimal: no sign, no leading zeros (except "0"), at most 9 digits.
bool parse_index(std::string_view s, uint32_t& out) {
    if (s.empty() || s.size() > 9u) return false;
    if (s[0] == '0' && s.size() > 1u) return false;
    uint32_t v = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        v = v * 10u + uint32_t(ch - '0');
    }
    out = v;
    return true;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

enum class ListRc { OK, TOO_MANY, ENTRY };

// Calls fn on each comma-separated entry (spaces and tabs trimmed) without allocating; stops as soon as a
// (max_entries + 1)-th entry starts or fn returns false.
template <class F>
ListRc for_each_entry(std::string_view s, size_t max_entries, F&& fn) {
    size_t count = 0, b = 0;
    for (;;) {
        if (++count > max_entries) return ListRc::TOO_MANY;
        const size_t e = s.find(',', b);
        if (!fn(trim(s.substr(b, e == std::string_view::npos ? std::string_view::npos : e - b)))) return ListRc::ENTRY;
        if (e == std::string_view::npos) return ListRc::OK;
        b = e + 1u;
    }
}

int hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) / a * a; }

bool all_zero(const uint8_t* p, uint64_t len) {
    for (uint64_t k = 0; k < len; k++) {
        if (p[k] != 0u) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// GLP gates
// ---------------------------------------------------------------------------------------------------------------
bool check_mode(const Container& c, GlpError& err) {
    bool has = false;
    std::string_view mode;
    if (!get_str(c, "glp.mode", has, mode, err)) return false;
    if (!has) {
        for (const auto& e : c.kv) {
            if (e.first.substr(0, 7) == "dspark.") {
                return fail(err, GlpErrc::MODE, "no glp.mode but legacy dspark.* keys: a pre-GLP internal build, "
                                                "re-export it with glp.* metadata");
            }
        }
        return fail(err, GlpErrc::MODE, "no glp.mode: an absent mode means \"add\" (additive control vector); "
                                        "kimi-fast applies only projective (\"project\") vectors");
    }
    if (mode == "add") {
        return fail(err, GlpErrc::MODE, "glp.mode = \"add\": additive control vectors are not supported; kimi-fast "
                                        "applies only projective (\"project\") vectors and never falls back to add");
    }
    if (mode != "project") {
        return fail(err, GlpErrc::MODE, "glp.mode = " + quoted(mode) + " is not implemented (only \"project\")");
    }
    return true;
}

bool check_version_hook_rank(const Container& c, uint32_t& version, GlpError& err) {
    bool has = false;
    if (!get_u32(c, "glp.spec_version", has, version, err)) return false;
    if (!has) return fail(err, GlpErrc::SPEC_VERSION, "glp.spec_version is missing (required)");
    if (version != 1u && version != 2u) {
        return fail(err, GlpErrc::SPEC_VERSION, "glp.spec_version " + std::to_string(version) +
                                                    " is not implemented (this reader implements 1 and 2)");
    }
    std::string_view hook;
    if (!get_str(c, "glp.hook_point", has, hook, err)) return false;
    if (!has) {
        return fail(err, GlpErrc::HOOK_POINT, std::string("glp.hook_point is missing; kimi-fast applies only at ") +
                                                  GLP_HOOK_POST_LAYER);
    }
    if (hook != GLP_HOOK_POST_LAYER) {
        return fail(err, GlpErrc::HOOK_POINT, "glp.hook_point = " + quoted(hook) + ": kimi-fast applies only at " +
                                                  GLP_HOOK_POST_LAYER + " and refuses to apply a vector at another site");
    }
    uint32_t rank = 1;
    if (!get_u32(c, "glp.rank", has, rank, err)) return false;
    if (has && rank == 0u) return fail(err, GlpErrc::RANK, "glp.rank = 0");
    if (has && rank > 1u && version < 2u) {
        return fail(err, GlpErrc::SPEC_VERSION, "glp.rank " + std::to_string(rank) + " requires glp.spec_version 2");
    }
    if (has && rank > 1u) {
        return fail(err, GlpErrc::RANK, "glp.rank = " + std::to_string(rank) +
                                            ": rank-k vectors are refused (rank 1 only; direction 0 alone is not "
                                            "the edit the file describes)");
    }
    bool ortho = false;
    if (!typed(c, "glp.orthonormal", T_BOOL, ortho, err) && err.code != GlpErrc::OK) return false;
    if (version < 2u && (c.kv.count("glp.dir_scales") || c.kv.count("glp.layer_scales"))) {
        return fail(err, GlpErrc::SPEC_VERSION, "glp.dir_scales / glp.layer_scales require glp.spec_version 2");
    }
    return true;
}

bool parse_tensor_name(std::string_view name, uint32_t& layer, bool& rank_k) {
    constexpr std::string_view prefix = "direction.";
    rank_k = false;
    if (name.substr(0, prefix.size()) != prefix) return false;
    name.remove_prefix(prefix.size());
    const size_t dot = name.find('.');
    if (!parse_index(name.substr(0, dot), layer)) return false;
    if (dot != std::string_view::npos) {
        uint32_t j = 0;
        if (!parse_index(name.substr(dot + 1u), j) || j == 0u) return false;
        rank_k = true;
    }
    return true;
}

bool check_tensors(const GlpLoadOptions& opt, Container& c, std::vector<int32_t>& by_layer, GlpError& err) {
    std::vector<TensorInfo>& ti = c.ti;
    if (ti.empty()) return fail(err, GlpErrc::NO_DIRECTIONS, "no direction.<N> tensors");
    by_layer.assign(opt.n_layers, -1);
    for (size_t k = 0; k < ti.size(); k++) {
        TensorInfo& t = ti[k];
        const std::string_view name = c.view(t.name);
        bool rank_k = false;
        if (!parse_tensor_name(name, t.layer, rank_k)) {
            return fail(err, GlpErrc::TENSOR_NAME, "unexpected tensor " + quoted(name) + " (only direction.<N>)");
        }
        if (rank_k) return fail(err, GlpErrc::RANK, "rank-k tensor " + quoted(name) + " (rank 1 only)");
        if (t.type != GGML_TYPE_F32) {
            return fail(err, GlpErrc::TENSOR_TYPE, "tensor " + quoted(name) + " has ggml type " +
                                                       std::to_string(t.type) + ", expected F32 (0)");
        }
        if (t.n_dims != 1u || t.dims[0] != opt.hidden) {
            std::string shape;
            for (uint32_t d = 0; d < t.n_dims; d++) shape += (d ? "," : "") + std::to_string(t.dims[d]);
            return fail(err, GlpErrc::TENSOR_SHAPE, "tensor " + quoted(name) + " has shape [" + shape +
                                                        "], expected [" + std::to_string(opt.hidden) + "]");
        }
        if (t.layer >= opt.n_layers) {
            return fail(err, GlpErrc::LAYER_RANGE, "tensor " + quoted(name) + ": layer " + std::to_string(t.layer) +
                                                       " outside the model's " + std::to_string(opt.n_layers) +
                                                       " layers (0.." + std::to_string(opt.n_layers - 1u) + ")");
        }
        if (by_layer[t.layer] >= 0) {
            return fail(err, GlpErrc::DUP_LAYER, "layer " + std::to_string(t.layer) + " appears twice");
        }
        by_layer[t.layer] = int32_t(k);
    }

    // Every byte accounted for: aligned, contiguous in offset order, zero padding, nothing trailing.
    const uint64_t size = c.size, alignment = c.alignment;
    const uint64_t data_start = align_up(c.header_end, alignment);
    if (data_start > size) return fail(err, GlpErrc::TRUNCATED, "file truncated before the tensor data section");
    if (!all_zero(c.data + c.header_end, data_start - c.header_end)) {
        return fail(err, GlpErrc::TENSOR_LAYOUT, "non-zero bytes in the header alignment padding");
    }
    const uint64_t row_bytes = uint64_t(opt.hidden) * 4u;
    std::vector<uint32_t> order(ti.size());
    for (size_t k = 0; k < order.size(); k++) order[k] = uint32_t(k);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return ti[a].offset < ti[b].offset; });
    uint64_t expect = 0;
    for (uint32_t k : order) {
        TensorInfo& t = ti[k];
        const std::string_view name = c.view(t.name);
        if (t.offset % alignment != 0u) {
            return fail(err, GlpErrc::TENSOR_LAYOUT, "tensor " + quoted(name) + " offset " + std::to_string(t.offset) +
                                                         " is not aligned to " + std::to_string(alignment));
        }
        if (t.offset != expect) {
            return fail(err, GlpErrc::TENSOR_LAYOUT, "tensor " + quoted(name) + " offset " + std::to_string(t.offset) +
                                                         (t.offset < expect ? " overlaps the previous tensor"
                                                                            : " leaves a gap in the data section"));
        }
        if (t.offset > size - data_start || row_bytes > size - data_start - t.offset) {
            return fail(err, GlpErrc::TRUNCATED, "file truncated inside tensor " + quoted(name));
        }
        t.abs_off = data_start + t.offset;
        const uint64_t end = t.offset + row_bytes;
        const uint64_t pad_end = std::min<uint64_t>(align_up(end, alignment), size - data_start);
        if (!all_zero(c.data + data_start + end, pad_end - end)) {
            return fail(err, GlpErrc::TENSOR_LAYOUT, "non-zero bytes in the padding after tensor " + quoted(name));
        }
        expect = align_up(end, alignment);
    }
    if (size - data_start > expect) {
        return fail(err, GlpErrc::TENSOR_LAYOUT, std::to_string(size - data_start - expect) +
                                                     " trailing bytes after the tensor data");
    }

    std::vector<float> row(opt.hidden);
    for (const TensorInfo& t : ti) {
        std::memcpy(row.data(), c.data + t.abs_off, row_bytes);
        double ss = 0.0;
        for (uint32_t i = 0; i < opt.hidden; i++) {
            if (!std::isfinite(row[i])) {
                return fail(err, GlpErrc::NON_FINITE, "tensor " + quoted(c.view(t.name)) + " element " +
                                                          std::to_string(i) + " is not finite");
            }
            ss += double(row[i]) * double(row[i]);
        }
        const double norm = std::sqrt(ss);
        if (!(std::fabs(norm - 1.0) <= GLP_UNIT_NORM_TOL)) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), " has norm %.6f, expected 1 +- %g", norm, GLP_UNIT_NORM_TOL);
            return fail(err, GlpErrc::NOT_UNIT, "tensor " + quoted(c.view(t.name)) + buf);
        }
    }
    return true;
}

bool check_content(const GlpLoadOptions& opt, const Container& c, const std::vector<int32_t>& by_layer,
                   uint8_t actual[32], GlpError& err) {
    const uint64_t row_bytes = uint64_t(opt.hidden) * 4u;
    bool has = false;
    std::string_view sha;
    if (!get_str(c, "glp.content_sha256", has, sha, err)) return false;
    if (!has) {
        return fail(err, GlpErrc::HASH, "glp.content_sha256 is missing: kimi-fast requires it by local policy "
                                        "(the specification lists it as provenance)");
    }
    if (sha.size() != 64u) return fail(err, GlpErrc::HASH, "glp.content_sha256 is not 64 hex digits");
    uint8_t declared[32];
    for (size_t k = 0; k < 32u; k++) {
        const int hi = hex_val(sha[2 * k]), lo = hex_val(sha[2 * k + 1]);
        if (hi < 0 || lo < 0) return fail(err, GlpErrc::HASH, "glp.content_sha256 is not 64 hex digits");
        declared[k] = uint8_t(hi << 4 | lo);
    }
    // SHA-256 over the raw tensor bytes in ascending layer order.
    GlpSha256 ch;
    for (uint32_t l = 0; l < opt.n_layers; l++) {
        if (by_layer[l] >= 0) ch.update(c.data + c.ti[size_t(by_layer[l])].abs_off, size_t(row_bytes));
    }
    ch.final(actual);
    if (std::memcmp(actual, declared, 32u) != 0) {
        return fail(err, GlpErrc::HASH, "glp.content_sha256 " + std::string(sha.substr(0, 16)) +
                                            "... does not match the tensor bytes (" + glp_hex(actual, 8) + "...)");
    }

    // glp.layer_ids_zero_based must name exactly the tensor layers.
    std::string_view ids;
    if (!get_str(c, "glp.layer_ids_zero_based", has, ids, err)) return false;
    if (!has) return true;
    std::vector<uint8_t> seen(opt.n_layers, 0u);
    bool dup = false;
    const ListRc rc = for_each_entry(ids, opt.n_layers, [&](std::string_view e) {
        uint32_t l = 0;
        if (!parse_index(e, l) || l >= opt.n_layers) return false;
        dup |= seen[l] != 0u;
        seen[l] = 1u;
        return true;
    });
    if (rc == ListRc::TOO_MANY) {
        return fail(err, GlpErrc::LAYER_LIST, "glp.layer_ids_zero_based lists more than " +
                                                  std::to_string(opt.n_layers) + " layers");
    }
    if (rc == ListRc::ENTRY || dup) {
        return fail(err, GlpErrc::LAYER_LIST, "glp.layer_ids_zero_based is not a list of distinct layer ids below " +
                                                  std::to_string(opt.n_layers) + ": " + quoted(ids));
    }
    for (uint32_t l = 0; l < opt.n_layers; l++) {
        if ((seen[l] != 0u) != (by_layer[l] >= 0)) {
            return fail(err, GlpErrc::LAYER_LIST, "glp.layer_ids_zero_based and the direction.<N> tensors disagree "
                                                      "at layer " + std::to_string(l) + "; the file would steer "
                                                      "other layers than its producer recorded");
        }
    }
    return true;
}

bool scale_factor(std::string_view e, const char* key, double& out, GlpError& err) {
    if (e.size() > GLP_MAX_NUMBER_BYTES || !glp_parse_decimal(e.data(), e.size(), out)) {
        return fail(err, GlpErrc::SCALES, std::string(key) + " value " + quoted(e) +
                                              " is not a plain finite decimal");
    }
    if (out < 0.0) return fail(err, GlpErrc::ALPHA, std::string(key) + " value " + quoted(e) + " is negative");
    return true;
}

struct Alphas {
    bool   has_file = false;
    float  file = 0.0f;
    double base = 0.0, dir_scale = 1.0;
    std::vector<double> layer_scale;
};

// Every factor finite and >= 0; the caller bounds the product.
bool read_alphas(const Container& c, const GlpLoadOptions& opt, const std::vector<int32_t>& by_layer, Alphas& a,
                 GlpError& err) {
    if (!get_f32(c, "glp.alpha_default", a.has_file, a.file, err)) return false;
    if (a.has_file && !(std::isfinite(a.file) && a.file >= 0.0f)) {
        return fail(err, GlpErrc::ALPHA, "glp.alpha_default " + std::to_string(a.file) + " is not finite and >= 0");
    }
    a.base = a.file;
    if (opt.has_alpha_override) {
        if (!(std::isfinite(opt.alpha_override) && opt.alpha_override >= 0.0f)) {
            return fail(err, GlpErrc::ALPHA, "alpha override is not finite and >= 0");
        }
        a.base = opt.alpha_override;
    } else if (!a.has_file) {
        return fail(err, GlpErrc::ALPHA, "glp.alpha_default is missing and no alpha override was given");
    }

    bool has = false;
    std::string_view ds;
    if (!get_str(c, "glp.dir_scales", has, ds, err)) return false;
    if (has) {
        const ListRc rc = for_each_entry(ds, 1u, [&](std::string_view e) {
            return scale_factor(e, "glp.dir_scales", a.dir_scale, err);
        });
        if (rc == ListRc::TOO_MANY) {
            return fail(err, GlpErrc::SCALES, "glp.dir_scales must hold exactly one value for rank 1");
        }
        if (rc == ListRc::ENTRY) return false;
    }

    a.layer_scale.assign(opt.n_layers, 1.0);
    std::string_view ls;
    if (!get_str(c, "glp.layer_scales", has, ls, err)) return false;
    if (!has) return true;
    size_t steered = 0;
    for (int32_t k : by_layer) steered += k >= 0 ? 1u : 0u;
    std::vector<uint8_t> seen(opt.n_layers, 0u);
    const ListRc rc = for_each_entry(ls, steered, [&](std::string_view e) {
        const size_t colon = e.find(':');
        uint32_t l = 0;
        if (colon == std::string_view::npos || !parse_index(trim(e.substr(0, colon)), l)) {
            return fail(err, GlpErrc::SCALES, "glp.layer_scales entry " + quoted(e) + " is not L:m");
        }
        if (l >= opt.n_layers || by_layer[l] < 0) {
            return fail(err, GlpErrc::SCALES, "glp.layer_scales names layer " + std::to_string(l) +
                                                  ", which has no direction");
        }
        if (seen[l]) return fail(err, GlpErrc::SCALES, "glp.layer_scales names layer " + std::to_string(l) + " twice");
        seen[l] = 1u;
        return scale_factor(trim(e.substr(colon + 1u)), "glp.layer_scales", a.layer_scale[l], err);
    });
    if (rc == ListRc::TOO_MANY) {
        return fail(err, GlpErrc::SCALES, "glp.layer_scales has more entries than the " + std::to_string(steered) +
                                              " steered layers");
    }
    return rc == ListRc::OK;
}

void stack_hash(const GlpVector& v, uint8_t out[32]) {
    static const char tag[] = "KIMI-GLP-STACK";
    const uint32_t hook_len = uint32_t(std::strlen(GLP_HOOK_POST_LAYER));
    GlpSha256 sh;
    sh.update(tag, sizeof(tag) - 1u);
    sh.update(&GLP_STACK_FORMAT, 4);
    sh.update(&hook_len, 4);
    sh.update(GLP_HOOK_POST_LAYER, hook_len);
    sh.update(&v.n_layers, 4);
    sh.update(&v.hidden, 4);
    for (uint32_t l = 0; l < v.n_layers; l++) {
        uint32_t abits = 0;
        std::memcpy(&abits, &v.alpha[l], 4);
        sh.update(&v.steered[l], 1);
        sh.update(&abits, 4);
        sh.update(v.dir(l), size_t(v.hidden) * 4u);
    }
    sh.final(out);
}

}  // namespace

const char* glp_errc_name(GlpErrc e) {
    switch (e) {
        case GlpErrc::OK: return "OK";
        case GlpErrc::IO: return "IO";
        case GlpErrc::OPTIONS: return "OPTIONS";
        case GlpErrc::FILE_SIZE: return "FILE_SIZE";
        case GlpErrc::TRUNCATED: return "TRUNCATED";
        case GlpErrc::BAD_MAGIC: return "BAD_MAGIC";
        case GlpErrc::GGUF_VERSION: return "GGUF_VERSION";
        case GlpErrc::COUNT_LIMIT: return "COUNT_LIMIT";
        case GlpErrc::VALUE_TYPE: return "VALUE_TYPE";
        case GlpErrc::BAD_STRING: return "BAD_STRING";
        case GlpErrc::DUP_KEY: return "DUP_KEY";
        case GlpErrc::ALIGNMENT: return "ALIGNMENT";
        case GlpErrc::TENSOR_LAYOUT: return "TENSOR_LAYOUT";
        case GlpErrc::TENSOR_NAME: return "TENSOR_NAME";
        case GlpErrc::TENSOR_TYPE: return "TENSOR_TYPE";
        case GlpErrc::TENSOR_SHAPE: return "TENSOR_SHAPE";
        case GlpErrc::NON_FINITE: return "NON_FINITE";
        case GlpErrc::NOT_UNIT: return "NOT_UNIT";
        case GlpErrc::LAYER_RANGE: return "LAYER_RANGE";
        case GlpErrc::DUP_LAYER: return "DUP_LAYER";
        case GlpErrc::NO_DIRECTIONS: return "NO_DIRECTIONS";
        case GlpErrc::LAYER_LIST: return "LAYER_LIST";
        case GlpErrc::MODE: return "MODE";
        case GlpErrc::SPEC_VERSION: return "SPEC_VERSION";
        case GlpErrc::HOOK_POINT: return "HOOK_POINT";
        case GlpErrc::RANK: return "RANK";
        case GlpErrc::HASH: return "HASH";
        case GlpErrc::ALPHA: return "ALPHA";
        case GlpErrc::SCALES: return "SCALES";
    }
    return "UNKNOWN";
}

uint32_t GlpVector::steered_count() const {
    uint32_t n = 0;
    for (uint8_t s : steered) n += s ? 1u : 0u;
    return n;
}

void glp_sha256(const void* data, size_t len, uint8_t out[32]) {
    GlpSha256 s;
    s.update(data, len);
    s.final(out);
}

std::string glp_hex(const uint8_t* bytes, size_t len) {
    static const char digits[] = "0123456789abcdef";
    std::string s(len * 2u, '0');
    for (size_t k = 0; k < len; k++) {
        s[2 * k]     = digits[bytes[k] >> 4];
        s[2 * k + 1] = digits[bytes[k] & 15u];
    }
    return s;
}

bool glp_parse_decimal(const char* s, size_t len, double& out) {
    if (!s || len == 0u || len > GLP_MAX_NUMBER_BYTES) return false;
    size_t i = 0;
    if (s[0] == '+' || s[0] == '-') i++;
    const size_t num_begin = (s[0] == '+') ? 1u : 0u;  // std::from_chars takes '-' but not '+'
    size_t digits = 0;
    while (i < len && s[i] >= '0' && s[i] <= '9') { i++; digits++; }
    if (i < len && s[i] == '.') {
        i++;
        while (i < len && s[i] >= '0' && s[i] <= '9') { i++; digits++; }
    }
    if (digits == 0u) return false;
    if (i < len && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        if (i < len && (s[i] == '+' || s[i] == '-')) i++;
        size_t exp_digits = 0;
        while (i < len && s[i] >= '0' && s[i] <= '9') { i++; exp_digits++; }
        if (exp_digits == 0u) return false;
    }
    if (i != len) return false;
    double v = 0.0;
    const auto res = std::from_chars(s + num_begin, s + len, v, std::chars_format::general);
    if (res.ec != std::errc() || res.ptr != s + len || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool glp_parse(const uint8_t* data, size_t size, const GlpLoadOptions& opt, GlpVector& out, GlpError& err) {
    out = GlpVector{};
    err = GlpError{};
    if (opt.n_layers == 0u || opt.n_layers > GLP_MAX_LAYERS || opt.hidden == 0u || opt.hidden > GLP_MAX_HIDDEN ||
        uint64_t(opt.n_layers) * opt.hidden > GLP_MAX_TABLE_FLOATS) {
        return fail(err, GlpErrc::OPTIONS, "model shape " + std::to_string(opt.n_layers) + " x " +
                                               std::to_string(opt.hidden) + " outside the reader's limits");
    }
    if (!data || size == 0u || uint64_t(size) > GLP_MAX_FILE_BYTES) {
        return fail(err, GlpErrc::FILE_SIZE, "file size " + std::to_string(size) + " outside (0, " +
                                                 std::to_string(GLP_MAX_FILE_BYTES) + "]");
    }

    Container c;
    c.data = data;
    c.size = size;
    if (!read_container(c, err)) return false;

    // Mode first (the one field a reader may not ignore), then version, hook point, rank.
    uint32_t spec_version = 0;
    if (!check_mode(c, err) || !check_version_hook_rank(c, spec_version, err)) return false;

    std::vector<int32_t> by_layer;
    uint8_t actual[32];
    Alphas al;
    if (!check_tensors(opt, c, by_layer, err) || !check_content(opt, c, by_layer, actual, err) ||
        !read_alphas(c, opt, by_layer, al, err)) {
        return false;
    }

    GlpVector v;
    v.n_layers     = opt.n_layers;
    v.hidden       = opt.hidden;
    v.spec_version = spec_version;
    v.alpha_file   = al.has_file ? al.file : 0.0f;
    v.alpha_base   = float(al.base);
    v.steered.assign(opt.n_layers, 0u);
    v.alpha.assign(opt.n_layers, 0.0f);
    v.dirs.assign(size_t(opt.n_layers) * opt.hidden, 0.0f);
    double a_max = 0.0;
    uint32_t n_warn = 0;
    for (uint32_t l = 0; l < opt.n_layers; l++) {
        if (by_layer[l] < 0) continue;
        double a = al.base * al.dir_scale * al.layer_scale[l];
        if (!std::isfinite(a) || a > GLP_ALPHA_MAX) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "effective alpha %.6g at layer %u is outside [0, %g]", a, l, GLP_ALPHA_MAX);
            return fail(err, GlpErrc::ALPHA, buf);
        }
        if (a == 0.0) a = 0.0;  // one zero bit pattern
        a_max = std::max(a_max, a);
        n_warn += a > GLP_ALPHA_WARN ? 1u : 0u;
        v.steered[l] = 1u;
        v.alpha[l]   = float(a);
        std::memcpy(v.dirs.data() + size_t(l) * opt.hidden, c.data + c.ti[size_t(by_layer[l])].abs_off,
                    size_t(opt.hidden) * 4u);
    }
    std::memcpy(v.content_sha256, actual, 32u);
    stack_hash(v, v.stack_sha256);

    std::string org, name;
    if (!get_kept(c, "general.base_model.0.organization", org, err) ||
        !get_kept(c, "general.base_model.0.name", name, err) ||
        !get_kept(c, "general.base_model.0.version", v.base_revision, err) ||
        !get_kept(c, "kimi.pack_manifests", v.manifests, err) ||
        !get_kept(c, "glp.derived_at", v.derived_at, err)) {
        return false;
    }
    if (!name.empty()) v.base_model = org.empty() ? name : org + "/" + name;
    if (n_warn > 0u) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "effective alpha above %g on %u layers (max %g)", GLP_ALPHA_WARN, n_warn, a_max);
        v.warnings.push_back(buf);
    }
    if (!v.derived_at.empty() && v.derived_at != GLP_HOOK_POST_LAYER) {
        v.warnings.push_back("transferred vector: glp.derived_at = " + quoted(v.derived_at) + ", applied at " +
                             GLP_HOOK_POST_LAYER);
    }
    out = std::move(v);
    return true;
}

bool glp_load_file(const char* path, const GlpLoadOptions& opt, GlpVector& out, GlpError& err) {
    out = GlpVector{};
    err = GlpError{};
    if (!path || !*path) return fail(err, GlpErrc::IO, "no GLP file path");
    // O_NONBLOCK: opening a FIFO or a device must not block before the regular-file check.
    const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (fd < 0) return fail(err, GlpErrc::IO, std::string("cannot open ") + path + ": " + std::strerror(errno));
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return fail(err, GlpErrc::IO, std::string(path) + " is not a regular file");
    }
    if (st.st_size <= 0 || uint64_t(st.st_size) > GLP_MAX_FILE_BYTES) {
        ::close(fd);
        return fail(err, GlpErrc::FILE_SIZE, std::string(path) + ": size " + std::to_string(st.st_size) +
                                                 " outside (0, " + std::to_string(GLP_MAX_FILE_BYTES) + "]");
    }
    std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
    size_t got = 0;
    while (got < buf.size()) {
        const ssize_t n = ::read(fd, buf.data() + got, buf.size() - got);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        got += size_t(n);
    }
    uint8_t extra = 0;
    ssize_t more = 0;
    do {
        more = ::read(fd, &extra, 1);
    } while (more < 0 && errno == EINTR);
    ::close(fd);
    if (got != buf.size() || more != 0) {
        return fail(err, GlpErrc::IO, std::string(path) + ": size changed while reading (expected " +
                                          std::to_string(st.st_size) + " bytes)");
    }
    return glp_parse(buf.data(), buf.size(), opt, out, err);
}

}  // namespace kimi_glp
