// kimi_glp.h — GLP (GGUF Layer Projection) steering-vector reader.
//
// A GLP file is a GGUF v3 container of per-layer unit directions d_L (tensors "direction.<N>", F32, 1-D,
// n_embd wide) plus "glp.*" metadata. In "project" mode the vector is applied after layer L to every token
// row of the post-layer residual stream:  h <- h - alpha_L * (h . d_L) * d_L.
// Format and reader rules: the GLP specification of the weightless project (github.com/msuiche/weightless,
// docs/spec/GLP.md). This reader is an independent implementation of that specification.
//
// Layer mapping: tensor "direction.N" steers the output of layer N, where N is the zero-based decoder layer
// index, identical to the engine's layer index l in 0..n_layers-1 (no offset). glp.layer_ids_zero_based, when
// present, must list exactly the same ids. direction.0 is accepted because the only hook this reader accepts is
// residual_stream_post_layer, where the specification defines direction.0 as the output of layer 0.
//
// Accepted profile (anything else refuses the whole file):
//   glp.spec_version  required  uint32   1 or 2
//   glp.mode          required  string   "project"
//   glp.hook_point    required  string   "residual_stream_post_layer"
//   glp.rank          optional  uint32   1 (rank-k files are refused)
//   glp.orthonormal   optional  bool
//   glp.alpha_default optional  float32  finite, >= 0; required unless the caller overrides alpha
//   glp.dir_scales    optional  string   spec_version 2, exactly one plain decimal, finite, >= 0
//   glp.layer_scales  optional  string   spec_version 2, "L:m" entries on steered layers, m finite, >= 0
//   glp.layer_ids_zero_based optional string, must equal the tensor layer set
//   glp.content_sha256 REQUIRED string   64 hex digits; required by local policy (the specification lists it as
//                                        provenance): every file kimi-fast serves must carry a verifiable hash
//   general.alignment optional  uint32   power of two in [8, 65536]
// The effective alpha base * dir_scale * layer_scale must be <= GLP_ALPHA_MAX; above GLP_ALPHA_WARN it is a
// warning. Scale strings are parsed without the process locale.
//
// Container policy (the file is untrusted): every length, count and offset is bounds-checked; every byte must be
// accounted for (header, F32 tensors packed in offset order at the alignment, zero padding, nothing trailing);
// every string (keys, values, array elements, tensor names) must be valid UTF-8 without NUL bytes.
//
// Memory: glp_parse never copies metadata strings beyond the fixed per-key caps below and never splits a list
// into substrings. Its heap use is at most the output table (n_layers * (4 * hidden + 5) bytes) plus 2 MiB for
// the metadata index (<= GLP_MAX_KV entries), the tensor table (<= GLP_MAX_TENSORS entries), one row of scratch
// and the per-key copies. glp_load_file adds exactly one image of the file (<= GLP_MAX_FILE_BYTES).
//
// stack_sha256 fingerprints what would be applied: a tag, a format version, the hook point, the shape and, per
// layer, the steered flag, the effective alpha bits and the direction bytes. Directions at an effective alpha of
// 0 and the sign of zero elements still contribute, although they do not change activations.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

#include "kimi_fast.h"

namespace kimi_glp {

static constexpr const char* GLP_HOOK_POST_LAYER = "residual_stream_post_layer";
static constexpr uint32_t GLP_STACK_FORMAT       = 1u;
static constexpr uint64_t GLP_MAX_FILE_BYTES     = 64ull << 20;   // a full rank-1 stack is ~2.7 MB
static constexpr uint64_t GLP_MAX_KV             = 4096u;
static constexpr uint64_t GLP_MAX_TENSORS        = 4096u;
static constexpr uint32_t GLP_MAX_DIMS           = 4u;            // GGML_MAX_DIMS
static constexpr uint64_t GLP_MAX_KEY_BYTES      = 65535u;        // GGUF key length limit
static constexpr uint64_t GLP_MAX_NAME_BYTES     = 64u;           // tensor name
static constexpr uint64_t GLP_MAX_KEPT_BYTES     = 256u;          // base model fields, derived_at
static constexpr uint64_t GLP_MAX_NUMBER_BYTES   = 64u;           // one scale value
static constexpr uint32_t GLP_MAX_LAYERS         = 1024u;         // caller shape limits
static constexpr uint32_t GLP_MAX_HIDDEN         = 65536u;
static constexpr uint64_t GLP_MAX_TABLE_FLOATS   = 1ull << 24;    // n_layers * hidden (64 MiB of fp32)
static constexpr double   GLP_UNIT_NORM_TOL      = 1e-3;          // | ||d||_2 - 1 | in float64
static constexpr double   GLP_ALPHA_MAX          = 8.0;           // effective alpha refused above
static constexpr double   GLP_ALPHA_WARN         = 4.0;           // effective alpha warned above

enum class GlpErrc : uint32_t {
    OK = 0,
    IO,               // cannot open / read the file, or not a regular file
    OPTIONS,          // caller shape outside [1, GLP_MAX_LAYERS] x [1, GLP_MAX_HIDDEN] or table too large
    FILE_SIZE,        // empty or larger than GLP_MAX_FILE_BYTES
    TRUNCATED,        // a field or payload runs past the end of the file
    BAD_MAGIC,        // not "GGUF"
    GGUF_VERSION,     // GGUF container version other than 3
    COUNT_LIMIT,      // tensor / metadata / array / dimension count out of bounds
    VALUE_TYPE,       // unknown GGUF value type, nested array, bool not 0/1, wrong type for a known key
    BAD_STRING,       // empty or over-long key, invalid UTF-8, NUL, kept string over its cap
    DUP_KEY,          // a metadata key appears twice
    ALIGNMENT,        // general.alignment not a power of two in [8, 65536]
    TENSOR_LAYOUT,    // tensor data offset misaligned, overlapping, out of the file, gaps or trailing bytes
    TENSOR_NAME,      // tensor that is not direction.<N> (N plain decimal, no sign, no leading zero)
    TENSOR_TYPE,      // tensor that is not F32
    TENSOR_SHAPE,     // tensor that is not 1-D of the model's hidden width
    NON_FINITE,       // NaN / Inf in a direction
    NOT_UNIT,         // direction norm outside 1 +- GLP_UNIT_NORM_TOL
    LAYER_RANGE,      // layer id >= model layer count
    DUP_LAYER,        // two tensors for the same layer
    NO_DIRECTIONS,    // no direction tensors at all
    LAYER_LIST,       // glp.layer_ids_zero_based malformed or disagreeing with the tensor names
    MODE,             // glp.mode absent (= add), "add", or unknown
    SPEC_VERSION,     // glp.spec_version absent or not implemented, or keys that need a higher version
    HOOK_POINT,       // glp.hook_point absent or not residual_stream_post_layer
    RANK,             // glp.rank != 1, or rank-k tensors (direction.N.j)
    HASH,             // glp.content_sha256 absent, malformed or not recomputing from the tensor bytes
    ALPHA,            // a factor negative / non-finite / absent, or effective alpha above GLP_ALPHA_MAX
    SCALES,           // glp.dir_scales / glp.layer_scales malformed or out of range
};

const char* glp_errc_name(GlpErrc e);

struct GlpError {
    GlpErrc     code = GlpErrc::OK;
    std::string msg;
};

struct GlpLoadOptions {
    uint32_t n_layers = KIMI_NUM_LAYERS;  // the engine passes its resolved layer count
    uint32_t hidden   = KIMI_HIDDEN;
    bool     has_alpha_override = false;
    float    alpha_override     = 0.0f;   // replaces glp.alpha_default; dir and layer scales still apply
};

// The applied stack, dense and indexed by the engine's zero-based layer index.
struct GlpVector {
    uint32_t n_layers = 0;
    uint32_t hidden   = 0;
    uint32_t spec_version = 0;
    float    alpha_file = 0.0f;           // glp.alpha_default (0 when absent and overridden)
    float    alpha_base = 0.0f;           // alpha_file or the override
    std::vector<uint8_t> steered;         // [n_layers] 1 = steered
    std::vector<float>   alpha;           // [n_layers] effective alpha, 0 for unsteered layers
    std::vector<float>   dirs;            // [n_layers * hidden] fp32 unit rows, zero rows for unsteered layers
    uint8_t  content_sha256[32] = {};     // glp.content_sha256, verified
    uint8_t  stack_sha256[32]   = {};     // see the header comment
    std::string base_model;               // general.base_model.0.organization "/" name (self-reported)
    std::string base_revision;            // general.base_model.0.version (self-reported)
    std::string manifests;                // optional ordered TP6 pack manifest ids from the lab
    std::string derived_at;               // glp.derived_at, empty when absent
    std::vector<std::string> warnings;

    uint32_t steered_count() const;
    const float* dir(uint32_t layer) const { return dirs.data() + uint64_t(layer) * hidden; }
};

inline bool glp_base_matches(const GlpVector& v, const std::string& ack) {
    if (v.base_model.find('/') == std::string::npos || v.base_model.find('@') != std::string::npos) return false;
    return ack == v.base_model || (!v.base_revision.empty() && ack == v.base_model + "@" + v.base_revision);
}

// 16 lowercase hex characters per rank, in rank order. Zero indicates
// a safetensors load with no pack fingerprint.
inline bool matches_manifest(const std::string& list, uint32_t rank, uint64_t value) {
    if (list.empty()) return true;  // external files have no kimi-fast metadata
    if (rank >= KIMI_TP_RANKS || list.size() != 16 * KIMI_TP_RANKS ||
        list.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
    for (unsigned i = 0; i < 16; ++i, value >>= 4)
        if (list[16 * rank + 15 - i] != "0123456789abcdef"[value & 15]) return false;
    return true;
}

// Return a packed local index, or the end of the local span for a non-owner.
inline uint32_t last_local(uint32_t total, uint32_t begin, uint32_t count) {
    return count && total == begin + count ? count - 1 : count;
}

// Parses and validates an in-memory GLP file. On failure returns false, fills err and leaves out empty.
bool glp_parse(const uint8_t* data, size_t size, const GlpLoadOptions& opt, GlpVector& out, GlpError& err);
// Opens without blocking (FIFOs and devices are refused before any read) and parses a regular file.
bool glp_load_file(const char* path, const GlpLoadOptions& opt, GlpVector& out, GlpError& err);

// Locale-independent parse of one plain decimal: [+-] digits [. digits] [(e|E) [+-] digits], at least one digit
// in the mantissa, no surrounding text, finite in double. Used for scale strings and command-line alphas.
bool glp_parse_decimal(const char* s, size_t len, double& out);

// FIPS 180-4 SHA-256, incremental and one-shot.
struct GlpSha256 {
    uint32_t h[8];
    uint8_t  buf[64];
    uint32_t used;
    uint64_t total;

    GlpSha256();
    void update(const void* data, size_t len);
    void final(uint8_t out[32]);

private:
    void block(const uint8_t* p);
};
void glp_sha256(const void* data, size_t len, uint8_t out[32]);
std::string glp_hex(const uint8_t* bytes, size_t len);

inline std::string cache_directory(const std::string& root, bool turbo, const GlpVector& vector, uint64_t manifest) {
    return root + (turbo ? "/glp-turbo-v1-" : "/glp-v1-") +
           glp_hex(vector.stack_sha256, sizeof(vector.stack_sha256)) + "/" + std::to_string(manifest);
}

}  // namespace kimi_glp
