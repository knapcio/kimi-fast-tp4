#pragma once
// kimi_policy.h — run-time decision-policy parameters (KIMI_POLICY_FILE, host only, header-only so host tests and the
// engine share one implementation).
//
// One flat text file, KIMI_FAST_POLICY=<path> (kimi-serve --policy-file sets it), loaded once at boot on every rank:
//
//     # comment
//     horizon.row_ms = 7.5
//     dynk.break.2 = 220
//
// Every key is <section>.<field>[.<index>]; unknown keys, repeated keys, malformed numbers and values outside a
// field's range are boot errors, then the cross-field checks run (validate()). A key that is not given keeps its
// compiled value, which is today's constant, so a build without a file (or with an empty one) decides exactly as the
// build without KIMI_POLICY_FILE. Rank 0 echoes every value and the 64-bit FNV-1a hash of the record; the record
// (fixed layout, little endian, no padding) is compared byte for byte after the startup digest, and a mismatch names
// the differing knobs. The policy-file revision of the decision-policy version (+20 in its low byte,
// sched_v7/sched_policy_version.h; bit 31 is the v1.6.1 turbo control policy) makes mixed builds fail at the digest.
//
// Lossless knobs only change verify shape (horizon) or, under --turbo, the already-lossy draft routing level (dynk),
// so the record stays out of the NVMe prefix-cache fingerprint.
#include "../include/kimi_policy_switch.h"
#include "../include/kimi_decode_dynk.h"
#include "../spec_boost_v7/spec_horizon.hpp"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the policy record is defined little endian"
#endif

namespace kimi::policy {

constexpr uint64_t kRecordMagic = 0x31304C50494D494Bull;  // "KIMIPL01" in memory order
constexpr uint32_t kRecordVersion = 2u;  // 2: the horizon band section

// C=1 verify horizon (spec_boost_v7/spec_horizon.hpp, KimiEngine::choose_verify_budget). Defaults: the compiled
// KIMI_HORIZON_* cost pairs, SpecHorizonPolicy{} and the engine's 0.35 / 0.80 confidence gates.
struct HorizonParams {
    float    step_ms       = spec_boost::kHorizonStepMs;       // step cost at default_rows launched rows
    float    row_ms        = spec_boost::kHorizonRowMs;        // marginal cost per launched row
    float    turbo_step_ms = spec_boost::kHorizonTurboStepMs;  // --turbo Foveated-EDV pair
    float    turbo_row_ms  = spec_boost::kHorizonTurboRowMs;
    uint32_t default_rows  = 6u;
    uint32_t low_conf_rows = 4u;
    uint32_t min_rows      = 3u;
    uint32_t max_rows      = 12u;   // deep-extension ceiling (<= 16, the largest C=1 verify bucket)
    float    low_conf      = 0.35f;  // KimiEngine::spec_dyn_m4_conf
    float    deep_conf     = 0.80f;  // KimiEngine::spec_dyn_m8_conf
    float    exit_ref_p    = spec_boost::kHorizonExitRefP;   // survival gates at the 7.0 / 94.6 reference ratio,
    float    entry_ref_p   = spec_boost::kHorizonEntryRefP;  // scaled by each cost pair's row / step ratio
    float    floor_ref_p   = spec_boost::kHorizonFloorRefP;
};

// C=1 verify horizon priced by context band (survey AD-3 + AD-4; acts with KIMI_HORIZON_CTX_BANDS, the keys are refused
// without it). Band b covers kv_len in [edge[b - 1], edge[b]) (edge[-1] = 0, edge[3] = infinity). Each band prices a
// verify like the single pair: step_ms at default_rows launched rows plus row_ms per launched row, and ms[b][r - 1] > 0
// replaces the cost of r launched rows by a measured value (1..16; static buckets launch 1, 4, 6, 8, 10, 12 or 16).
// The survival gates scale with each band's row / step ratio. --turbo keeps its own pair (no bands).
// Defaults (survey section 2, v1.5.0 logs, ms = a + b * launched rows): < 2K 56.9 + 4.51 r, 2-8K 71.4 + 6.17 r, 8-32K
// interpolated 73.95 + 7.085 r, >= 32K 76.5 + 8.0 r, with the measured 8-row cells (< 2K 95.1, >= 32K 146.6) whose
// excess over the line is carried to 9..16 rows (the fit is convex at 8 rows; nothing above 8 was measured). Replace
// them with the calibration arm's table.
constexpr uint32_t kBands = 4u, kBandRows = 16u;
struct HorizonBandParams {
    uint32_t enable        = KIMI_HORIZON_CTX_BANDS;  // horizon.bands
    uint32_t j_only        = 0u;      // horizon.j_only: maximise tok / T without the fixed gates (spec_horizon_rows_j)
    float    extend_margin = 0.02f;   // horizon.extend_margin: J margin for rows above default_rows (j_only)
    uint32_t edge[kBands - 1u] = {2048u, 8192u, 32768u};  // horizon.band_edge.0..2
    float    step_ms[kBands] = {83.96f, 108.42f, 116.46f, 124.5f};  // horizon.band.B.step_ms (cost at default_rows)
    float    row_ms[kBands]  = {4.51f, 6.17f, 7.085f, 8.0f};        // horizon.band.B.row_ms
    float    ms[kBands][kBandRows] = {                              // horizon.band.B.ms.R (0 = linear)
        {0, 0, 0, 0, 0, 0, 0, 95.1f, 99.61f, 104.12f, 108.63f, 113.14f, 117.65f, 122.16f, 126.67f, 131.18f},
        {},
        {},
        {0, 0, 0, 0, 0, 0, 0, 146.6f, 154.6f, 162.6f, 170.6f, 178.6f, 186.6f, 194.6f, 202.6f, 210.6f},
    };
};

// --turbo adaptive decode dynamic K (include/kimi_decode_dynk.h). EMA values are in hundredths of accepted draft
// tokens (bonus excluded), as the compiled breakpoints.
struct DynkParams {
    uint32_t start_level = decode_dynk::kInitialLevel;
    uint32_t initial_ema = uint32_t(decode_dynk::kInitialEma / (decode_dynk::kScale / 100));
    uint32_t half_life   = decode_dynk::kHalfLifeSteps;
    uint32_t breaks[5]   = {uint32_t(decode_dynk::kBreaks[0]), uint32_t(decode_dynk::kBreaks[1]),
                            uint32_t(decode_dynk::kBreaks[2]), uint32_t(decode_dynk::kBreaks[3]),
                            uint32_t(decode_dynk::kBreaks[4])};
    uint32_t hysteresis  = uint32_t(decode_dynk::kHysteresis);
};

// Reserved for the wide-copy bet chosen by expected throughput (survey brief 1, AD-1 + AD-2: survival priors per
// band, T_wide cost table, J margin, history length). That branch owns the section: it replaces these words with its
// fields (keys `wide.*`, which this build refuses) without moving any other knob. Zero = not built in.
struct WideBetParams {
    uint32_t reserved[16] = {};
};

// Build switches that change how the knobs act (not a knob; part of the record so mixed builds disagree).
constexpr uint32_t kCompiledPolicyFile = 1u << 0, kCompiledHorizonBands = 1u << 1;
constexpr uint32_t compiled_switches() {
    return (KIMI_POLICY_FILE ? kCompiledPolicyFile : 0u) | (KIMI_HORIZON_CTX_BANDS ? kCompiledHorizonBands : 0u);
}

struct PolicyParams {
    uint32_t      compiled = compiled_switches();
    HorizonParams horizon;
    HorizonBandParams bands;
    DynkParams    dynk;
    WideBetParams wide;
    uint32_t      pad = 0u;  // keeps the record a multiple of 8 bytes; always 0
};

// The startup record: header + the parameter words. No padding anywhere, so memcmp and the hash see only values.
struct PolicyRecord {
    uint64_t     magic   = kRecordMagic;
    uint32_t     version = kRecordVersion;
    uint32_t     bytes   = uint32_t(sizeof(PolicyParams));
    PolicyParams params;
};
static_assert(sizeof(PolicyParams) % 8u == 0u && sizeof(PolicyRecord) == 16u + sizeof(PolicyParams),
              "the policy record must have no padding (add an explicit reserved word)");

// ---- Field table: one entry per knob word; parse, echo, diff and the docs all come from it. ----
enum class Kind : uint8_t { U32, F32 };
struct Field {
    std::string name;
    Kind kind;
    uint32_t offset;  // in PolicyParams
    double lo, hi;    // inclusive range of the value
    bool needs_bands = false;  // acts (and parses) only with KIMI_HORIZON_CTX_BANDS; still in every record
};

inline const std::vector<Field>& fields() {
    static const std::vector<Field> table = [] {
        std::vector<Field> t;
        bool bands = false;
        const auto f32 = [&t, &bands](std::string n, size_t off, double lo, double hi) {
            t.push_back({std::move(n), Kind::F32, uint32_t(off), lo, hi, bands});
        };
        const auto u32 = [&t, &bands](std::string n, size_t off, double lo, double hi) {
            t.push_back({std::move(n), Kind::U32, uint32_t(off), lo, hi, bands});
        };
        constexpr size_t H = offsetof(PolicyParams, horizon), D = offsetof(PolicyParams, dynk);
        constexpr size_t BD = offsetof(PolicyParams, bands);
        f32("horizon.step_ms", H + offsetof(HorizonParams, step_ms), 20.0, 500.0);
        f32("horizon.row_ms", H + offsetof(HorizonParams, row_ms), 0.5, 50.0);
        f32("horizon.turbo_step_ms", H + offsetof(HorizonParams, turbo_step_ms), 20.0, 500.0);
        f32("horizon.turbo_row_ms", H + offsetof(HorizonParams, turbo_row_ms), 0.5, 50.0);
        u32("horizon.default_rows", H + offsetof(HorizonParams, default_rows), 2, 16);
        u32("horizon.low_conf_rows", H + offsetof(HorizonParams, low_conf_rows), 1, 16);
        u32("horizon.min_rows", H + offsetof(HorizonParams, min_rows), 1, 16);
        u32("horizon.max_rows", H + offsetof(HorizonParams, max_rows), 2, 16);
        f32("horizon.low_conf", H + offsetof(HorizonParams, low_conf), 0.0, 1.0);
        f32("horizon.deep_conf", H + offsetof(HorizonParams, deep_conf), 0.0, 1.0);
        f32("horizon.exit_ref_p", H + offsetof(HorizonParams, exit_ref_p), 0.0, 1.0);
        f32("horizon.entry_ref_p", H + offsetof(HorizonParams, entry_ref_p), 0.0, 1.0);
        f32("horizon.floor_ref_p", H + offsetof(HorizonParams, floor_ref_p), 0.0, 1.0);
        bands = true;
        u32("horizon.bands", BD + offsetof(HorizonBandParams, enable), 0, 1);
        u32("horizon.j_only", BD + offsetof(HorizonBandParams, j_only), 0, 1);
        f32("horizon.extend_margin", BD + offsetof(HorizonBandParams, extend_margin), 0.0, 0.5);
        for (uint32_t i = 0; i + 1u < kBands; ++i)
            u32("horizon.band_edge." + std::to_string(i), BD + offsetof(HorizonBandParams, edge) + 4u * i, 1,
                1u << 24);
        for (uint32_t b = 0; b < kBands; ++b) {
            const std::string band = "horizon.band." + std::to_string(b);
            f32(band + ".step_ms", BD + offsetof(HorizonBandParams, step_ms) + 4u * b, 20.0, 500.0);
            f32(band + ".row_ms", BD + offsetof(HorizonBandParams, row_ms) + 4u * b, 0.5, 50.0);
            for (uint32_t r = 1; r <= kBandRows; ++r)
                f32(band + ".ms." + std::to_string(r),
                    BD + offsetof(HorizonBandParams, ms) + 4u * (b * kBandRows + r - 1u), 0.0, 2000.0);
        }
        bands = false;
        u32("dynk.start_level", D + offsetof(DynkParams, start_level), 0, decode_dynk::kLevels - 1u);
        u32("dynk.initial_ema", D + offsetof(DynkParams, initial_ema), 0, 1600);
        u32("dynk.half_life", D + offsetof(DynkParams, half_life), 1, 1024);
        for (uint32_t i = 0; i < 5u; ++i)
            u32("dynk.break." + std::to_string(i), D + offsetof(DynkParams, breaks) + 4u * i, 1, 1600);
        u32("dynk.hysteresis", D + offsetof(DynkParams, hysteresis), 0, 100);
        return t;
    }();
    return table;
}

inline uint32_t word_at(const PolicyParams& p, uint32_t offset) {
    uint32_t w = 0u;
    std::memcpy(&w, reinterpret_cast<const unsigned char*>(&p) + offset, 4u);
    return w;
}
inline double value_at(const PolicyParams& p, const Field& f) {
    const uint32_t w = word_at(p, f.offset);
    if (f.kind == Kind::U32) return double(w);
    float v = 0.0f;
    std::memcpy(&v, &w, 4u);
    return double(v);
}
inline std::string format_value(const PolicyParams& p, const Field& f) {
    char buf[48];
    if (f.kind == Kind::U32) std::snprintf(buf, sizeof(buf), "%u", word_at(p, f.offset));
    else std::snprintf(buf, sizeof(buf), "%.9g", value_at(p, f));
    return buf;
}

inline PolicyRecord make_record(const PolicyParams& p) {
    PolicyRecord r{};
    r.params = p;
    return r;
}
// 64-bit FNV-1a of the record bytes (the value echoed at boot and written into the step trace header).
inline uint64_t hash(const PolicyParams& p) {
    const PolicyRecord r = make_record(p);
    const auto* b = reinterpret_cast<const unsigned char*>(&r);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof(r); ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

// Cross-field checks after every field is in range. Returns an empty string when valid.
inline std::string validate(const PolicyParams& p) {
    const HorizonParams& h = p.horizon;
    if (!spec_boost::spec_horizon_cost_sane(h.step_ms, h.row_ms))
        return "horizon.step_ms / horizon.row_ms: the step must stay positive down to one row (step > 5 * row)";
    if (!spec_boost::spec_horizon_cost_sane(h.turbo_step_ms, h.turbo_row_ms))
        return "horizon.turbo_step_ms / horizon.turbo_row_ms: the step must stay positive (step > 5 * row)";
    if (h.max_rows < h.default_rows) return "horizon.max_rows must be >= horizon.default_rows";
    if (h.low_conf_rows > h.default_rows || h.min_rows > h.default_rows)
        return "horizon.low_conf_rows and horizon.min_rows must be <= horizon.default_rows";
    const HorizonBandParams& bp = p.bands;
    for (uint32_t i = 0; i + 2u < kBands; ++i)
        if (bp.edge[i + 1u] <= bp.edge[i]) return "horizon.band_edge.* must increase";
    for (uint32_t b = 0; b < kBands; ++b) {
        if (!spec_boost::spec_horizon_cost_sane(bp.step_ms[b], bp.row_ms[b]))
            return "horizon.band." + std::to_string(b) + ".step_ms / .row_ms: the step must stay positive (step > 5 * row)";
        // The resolved cost must not fall as launched rows grow (else a wider launch looks cheaper).
        float prev = 0.0f;
        for (uint32_t r = 1; r <= kBandRows; ++r) {
            const float v = bp.ms[b][r - 1u];
            if (v != 0.0f && v < 5.0f) return "horizon.band." + std::to_string(b) + ".ms." + std::to_string(r) +
                                              ": a measured cost is 0 (linear) or >= 5 ms";
            const float c = v > 0.0f ? v : bp.step_ms[b] + (float(r) - float(h.default_rows)) * bp.row_ms[b];
            if (c < prev) return "horizon.band." + std::to_string(b) + ": cost falls from " + std::to_string(r - 1u) +
                                 " to " + std::to_string(r) + " launched rows";
            prev = c;
        }
    }
    const DynkParams& d = p.dynk;
    if (decode_dynk::kFixedLevel >= 0 && d.start_level != decode_dynk::kInitialLevel)
        return "dynk.start_level: this build fixes the level (KIMI_TURBO_DECODE_DYNK_FIXED_LEVEL)";
    for (uint32_t i = 0; i + 1u < 5u; ++i) {
        if (d.breaks[i + 1u] <= d.breaks[i] + 2u * d.hysteresis)
            return "dynk.break.* must increase by more than 2 * dynk.hysteresis (else levels oscillate)";
    }
    if (d.breaks[0] <= d.hysteresis) return "dynk.break.0 must exceed dynk.hysteresis";
    for (uint32_t w : p.wide.reserved)
        if (w) return "wide.*: reserved for the wide-copy bet section, must be zero in this build";
    if (!KIMI_HORIZON_CTX_BANDS && (bp.enable || bp.j_only))
        return "horizon.bands / horizon.j_only need a build with -DKIMI_HORIZON_CTX_BANDS=1";
    return {};
}

// Parses `text` over `p` (keys not given keep their value). On error returns false with "line N: ..." in *err.
inline bool parse(const std::string& text, PolicyParams& p, std::string* err) {
    const auto fail = [err](size_t line, const std::string& msg) {
        if (err) *err = "line " + std::to_string(line) + ": " + msg;
        return false;
    };
    std::vector<bool> seen(fields().size(), false);
    size_t pos = 0, line_no = 0;
    while (pos <= text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(pos, end - pos);
        pos = end + 1u;
        ++line_no;
        if (const size_t hash_pos = line.find('#'); hash_pos != std::string::npos) line.erase(hash_pos);
        const auto trim = [](std::string s) {
            const char* ws = " \t\r";
            const size_t b = s.find_first_not_of(ws);
            if (b == std::string::npos) return std::string();
            return s.substr(b, s.find_last_not_of(ws) - b + 1u);
        };
        line = trim(line);
        if (line.empty()) continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) return fail(line_no, "expected <key>=<value>");
        const std::string key = trim(line.substr(0, eq)), val = trim(line.substr(eq + 1u));
        if (key.rfind("wide.", 0) == 0)
            return fail(line_no, key + ": the wide-copy bet section is reserved (not built into this library)");
        size_t idx = 0;
        while (idx < fields().size() && fields()[idx].name != key) ++idx;
        if (idx == fields().size()) return fail(line_no, "unknown key '" + key + "'");
        if (fields()[idx].needs_bands && !KIMI_HORIZON_CTX_BANDS)
            return fail(line_no, key + ": the band-aware horizon is not built in (-DKIMI_HORIZON_CTX_BANDS=1)");
        if (seen[idx]) return fail(line_no, "key '" + key + "' given twice");
        seen[idx] = true;
        const Field& f = fields()[idx];
        if (val.empty()) return fail(line_no, key + ": empty value");
        char* stop = nullptr;
        errno = 0;
        uint32_t word = 0u;
        double v = 0.0;
        if (f.kind == Kind::U32) {
            if (val[0] == '-' || val[0] == '+') return fail(line_no, key + ": expected an unsigned integer");
            const unsigned long long u = std::strtoull(val.c_str(), &stop, 10);
            if (errno || *stop || u > 0xFFFFFFFFull) return fail(line_no, key + ": expected an unsigned integer");
            word = uint32_t(u);
            v = double(u);
        } else {
            const float x = std::strtof(val.c_str(), &stop);  // correctly rounded, as a compiled float literal
            if (errno || *stop || !std::isfinite(x)) return fail(line_no, key + ": expected a finite number");
            std::memcpy(&word, &x, 4u);
            v = double(x);
        }
        if (!(v >= f.lo && v <= f.hi)) {
            char range[96];
            std::snprintf(range, sizeof(range), ": %s outside [%g, %g]", val.c_str(), f.lo, f.hi);
            return fail(line_no, key + range);
        }
        std::memcpy(reinterpret_cast<unsigned char*>(&p) + f.offset, &word, 4u);
    }
    if (const std::string v = validate(p); !v.empty()) {
        if (err) *err = v;
        return false;
    }
    return true;
}

inline bool load_file(const char* path, PolicyParams& p, std::string* err) {
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        if (err) *err = std::string("cannot open: ") + std::strerror(errno);
        return false;
    }
    std::string text;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        text.append(buf, n);
        if (text.size() > (1u << 20)) {
            std::fclose(f);
            if (err) *err = "larger than 1 MiB";
            return false;
        }
    }
    const bool read_ok = !std::ferror(f);
    std::fclose(f);
    if (!read_ok) {
        if (err) *err = "read error";
        return false;
    }
    return parse(text, p, err);
}

// Echo: one "<prefix> key=value" line per knob, then the hash.
inline void echo(FILE* out, const char* prefix, const PolicyParams& p, const char* source) {
    std::fprintf(out, "%s policy source=%s compiled=0x%x\n", prefix, source, p.compiled);
    for (const Field& f : fields()) {
        const bool off = f.needs_bands && !KIMI_HORIZON_CTX_BANDS;  // in the record, not a knob of this build
        std::fprintf(out, "%s   %s%s=%s\n", prefix, off ? "# (not built in) " : "", f.name.c_str(),
                     format_value(p, f).c_str());
    }
    std::fprintf(out, "%s policy hash=0x%016llx\n", prefix, (unsigned long long)hash(p));
}

// Mismatch report for the startup exchange: every differing knob by name (and the non-knob words by offset).
inline uint32_t print_diff(FILE* out, const char* prefix, const PolicyRecord& local, const PolicyRecord& root) {
    uint32_t n = 0;
    if (local.magic != root.magic || local.version != root.version || local.bytes != root.bytes) {
        std::fprintf(out, "%s  policy record layout: local %016llx v%u %uB, rank 0 %016llx v%u %uB\n", prefix,
                     (unsigned long long)local.magic, local.version, local.bytes, (unsigned long long)root.magic,
                     root.version, root.bytes);
        return 1u;
    }
    if (local.params.compiled != root.params.compiled) {
        std::fprintf(out, "%s  compiled switches: local=0x%x rank0=0x%x\n", prefix, local.params.compiled,
                     root.params.compiled);
        ++n;
    }
    for (const Field& f : fields()) {
        if (word_at(local.params, f.offset) == word_at(root.params, f.offset)) continue;
        std::fprintf(out, "%s  %s: local=%s rank0=%s\n", prefix, f.name.c_str(), format_value(local.params, f).c_str(),
                     format_value(root.params, f).c_str());
        ++n;
    }
    for (uint32_t i = 0; i < 16u; ++i) {
        if (local.params.wide.reserved[i] != root.params.wide.reserved[i]) {
            std::fprintf(out, "%s  wide.reserved[%u]: local=%u rank0=%u\n", prefix, i, local.params.wide.reserved[i],
                         root.params.wide.reserved[i]);
            ++n;
        }
    }
    return n;
}

// ---- The process-wide active parameters (set once at boot, before serving; read by the decision points). ----
struct Active {
    PolicyParams params;
    spec_boost::SpecHorizonPolicy horizon_default;  // ready-built horizon policies of params.horizon
    spec_boost::SpecHorizonPolicy horizon_turbo;
    spec_boost::SpecHorizonPolicy horizon_band[kBands];  // KIMI_HORIZON_CTX_BANDS with horizon.bands=1
    bool from_file = false;
};

// The horizon policy of a cost pair under these parameters: SpecHorizonPolicy with the gates scaled by
// (row / step) / (7.0 / 94.6), exactly spec_horizon_policy_for_cost when the reference gates are the compiled ones.
inline spec_boost::SpecHorizonPolicy horizon_policy_for(const HorizonParams& h, float step_ms, float row_ms) {
    spec_boost::SpecHorizonPolicy p{};
    p.step_ms = step_ms;
    p.row_ms  = row_ms;
    const float scale = (row_ms / step_ms) / spec_boost::kHorizonGateRefRel;
    p.exit_path_p   = h.exit_ref_p * scale;
    p.deep_entry_p  = h.entry_ref_p * scale;
    p.deep_floor_p  = h.floor_ref_p * scale;
    p.default_rows  = h.default_rows;
    p.low_conf_rows = h.low_conf_rows;
    p.min_rows      = h.min_rows;
    p.max_rows      = h.max_rows;
    p.low_conf      = h.low_conf;
    p.deep_conf     = h.deep_conf;
    return p;
}

// Builds the policies in place: the band policies point at a.params.bands.ms, so Active is never copied.
inline void build_active(Active& a, const PolicyParams& p, bool from_file) {
    a.params = p;
    a.horizon_default = horizon_policy_for(p.horizon, p.horizon.step_ms, p.horizon.row_ms);
    a.horizon_turbo   = horizon_policy_for(p.horizon, p.horizon.turbo_step_ms, p.horizon.turbo_row_ms);
    for (uint32_t b = 0; b < kBands; ++b) {
        a.horizon_band[b] = horizon_policy_for(p.horizon, p.bands.step_ms[b], p.bands.row_ms[b]);
#if KIMI_HORIZON_CTX_BANDS
        a.horizon_band[b].launch_ms = a.params.bands.ms[b];
#endif
    }
#if KIMI_HORIZON_CTX_BANDS
    for (spec_boost::SpecHorizonPolicy* hp : {&a.horizon_default, &a.horizon_turbo, &a.horizon_band[0],
                                              &a.horizon_band[1], &a.horizon_band[2], &a.horizon_band[3]}) {
        hp->j_only = p.bands.j_only != 0u;
        hp->extend_margin = p.bands.extend_margin;
    }
#endif
    a.from_file = from_file;
}

inline Active& active_storage() {
    static Active a;
    static const bool built = (build_active(a, PolicyParams{}, false), true);
    (void)built;
    return a;
}
inline const Active& active() { return active_storage(); }

// Installs `p` for the process: the horizon policies and the dynamic K tuning (before any sequence is admitted).
inline void apply(const PolicyParams& p, bool from_file) {
    build_active(active_storage(), p, from_file);
#if KIMI_POLICY_FILE
    decode_dynk::Tuning& t = decode_dynk::tuning();
    constexpr int hundredth = decode_dynk::kScale / 100;
    t.initial_level = p.dynk.start_level;
    t.initial_ema   = int(p.dynk.initial_ema) * hundredth;
    t.weight        = int(std::lround(decode_dynk::kScale * (1.0 - std::exp2(-1.0 / double(p.dynk.half_life)))));
    for (uint32_t i = 0; i < 5u; ++i) t.breaks[i] = int(p.dynk.breaks[i]);
    t.hysteresis    = int(p.dynk.hysteresis);
#endif
}

// Cost band of a C=1 step: 0..3 with KIMI_HORIZON_CTX_BANDS and horizon.bands=1 (not under --turbo), else 0xFF.
inline uint8_t horizon_band([[maybe_unused]] bool turbo_edv, [[maybe_unused]] uint32_t kv_len) {
#if KIMI_HORIZON_CTX_BANDS
    const HorizonBandParams& bp = active().params.bands;
    if (!bp.enable || turbo_edv) return 0xFF;
    uint8_t b = 0;
    while (b + 1u < kBands && kv_len >= bp.edge[b]) ++b;
    return b;
#else
    return 0xFF;
#endif
}

// C=1 verify horizon policy for this step (KimiEngine::choose_verify_budget sets static_buckets).
inline spec_boost::SpecHorizonPolicy horizon_policy(bool turbo_edv, uint8_t band) {
    if (band < kBands) return active().horizon_band[band];
    return turbo_edv ? active().horizon_turbo : active().horizon_default;
}

}  // namespace kimi::policy
