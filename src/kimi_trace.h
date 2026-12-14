#pragma once
// kimi_trace.h — rank-0 per-step trace for offline replay (KIMI_STEP_TRACE, host only, header-only).
//
// Enabled at run time by KIMI_FAST_TRACE=<path> (kimi-serve --step-trace sets it) on rank 0; other ranks never open
// it and no decision reads it. The engine thread assembles fixed little-endian records into a 256 KiB buffer; full
// buffers go to a writer thread (fwrite), so the step path does no I/O. If more than 64 MiB wait for the disk, new
// buffers are dropped and counted (reported at close). scripts/step_trace_dump.py reads the format.
//
// File = FileHeader (64 B), then records. Every record starts with {u16 type, u16 bytes} (bytes = whole record), so a
// reader skips types it does not know.
//   STEP (type 1): one per sequence per batch step (kimi_fast_batch_step / _wide), StepRecord (72 B), then n_cand
//     Candidate (16 B each), then n_out committed token ids (u32). C=1 narrow steps carry the drafter's candidate tree
//     BEFORE the horizon trim (the replay can price any narrower or, within the candidates, wider verify); batched
//     decode steps carry the verified per-sequence tree; SAM-bypass trees carry the SAM tree before the trim; wide
//     steps carry the copy proposal fields. The committed tokens decide offline which candidate path would have been
//     accepted (T = 0, default mode).
//   REQ (type 2): ReqRecord (48 B) at acquire (event 0) and release (event 1) of a sequence slot.
#include "../include/kimi_policy_switch.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the step trace is defined little endian"
#endif

namespace kimi::trace {

constexpr uint32_t kVersion = 1u;
constexpr uint32_t kMaxCand = 16u;  // DSPARK_MAX_TREE_NODES
constexpr uint32_t kMaxOut  = 64u;  // KIMI_MAX_VERIFY_ROWS (wide copy)

struct FileHeader {
    char     magic[8];        // "KIMITRC1"
    uint32_t version;         // kVersion
    uint32_t header_bytes;    // sizeof(FileHeader)
    uint64_t policy_hash;     // kimi::policy::hash of the active parameters; 0 without KIMI_POLICY_FILE
    uint64_t build_id;        // FNV-1a 64 of this rank's StartupDigest (build switches and boot configuration)
    uint64_t start_unix_us;   // wall clock at open
    uint32_t switches;        // kSw* below
    uint32_t world_size;
    uint32_t spec_budget_B, spec_width_W, spec_depth_D;  // drafter limits (KIMI_FAST_SPEC_*)
    uint32_t reserved;
};
static_assert(sizeof(FileHeader) == 64u, "trace file header layout");
constexpr uint32_t kSwPolicyFile = 1u << 0, kSwHorizonBands = 1u << 1, kSwTurbo = 1u << 2, kSwPolicyFromFile = 1u << 3;

enum RecordType : uint16_t { kTypeStep = 1, kTypeReq = 2 };
// StepRecord.path
enum Path : uint8_t { kPathPlain = 0, kPathNarrow = 1, kPathSam = 2, kPathWide = 3, kPathBatched = 4, kPathPrefill = 5 };
// StepRecord.flags
constexpr uint8_t kFlagStaticBuckets = 1u << 0;  // C=1 static graph buckets (kv < KIMI_IDX_KEEP)
constexpr uint8_t kFlagConfHead      = 1u << 1;  // the horizon had the confidence head
constexpr uint8_t kFlagFinished      = 1u << 2;  // KIMI_BATCH_RES_FINISHED
constexpr uint8_t kFlagTurboEdv      = 1u << 3;  // horizon priced with the --turbo pair
constexpr uint8_t kFlagDeepChain     = 1u << 4;  // the verified tree is a deep-chain continuation
constexpr uint8_t kFlagStatusError   = 1u << 5;  // per-sequence status < 0
constexpr uint8_t kFlagRateTable     = 1u << 6;  // chosen/default J use the short C1 row table

struct StepRecord {
    uint16_t type;           // kTypeStep
    uint16_t bytes;          // 72 + 16 * n_cand + 4 * n_out
    uint32_t step;           // rank-0 batch-step counter since open
    uint64_t t_us;           // steady clock at the end of the step call (consecutive values give step intervals)
    uint32_t step_us;        // wall time of the step call on rank 0
    uint32_t seq;            // sequence slot
    uint32_t kv;             // committed KV position before the step (context length)
    uint8_t  path;           // Path
    uint8_t  n_seqs;         // sequences in this batch step (C)
    uint8_t  rows;           // verify rows of this sequence (final tree incl. recycled / SAM rows; wide: bet rows)
    uint8_t  n_cand;         // Candidate entries that follow
    uint8_t  n_out;          // committed tokens of this step (accepted drafts + bonus)
    uint8_t  n_acc;          // accepted draft tokens (bonus excluded)
    uint8_t  horizon_rows;   // rows the horizon chose before recycling / SAM fusion (0 = no horizon call)
    uint8_t  band;           // horizon cost band (0xFF = single cost pair)
    uint8_t  dynk_level;     // --turbo dynamic K level used for this step (0xFF = off)
    uint8_t  flags;          // kFlag*
    uint8_t  recycled;       // rows recycled from the previous tree
    uint8_t  sam_nodes;      // rows SAM fusion added
    uint32_t sam_mask;       // final-tree rows introduced by SAM (bit i = row i)
    float    j_chosen;       // modelled tokens per ms of the chosen horizon (0 = not priced)
    float    j_default;      // the same for default_rows
    uint16_t step_conf[3];   // f16 confidence head, depths 1..3 (0xFFFF = none)
    uint8_t  wide_src;       // CopyBet::Source (0 none, 1 index, 2 SAM)
    uint8_t  wide_held;      // the gate held the proposal
    uint16_t wide_match;     // proposal match length
    uint16_t wide_bet;       // proposal rows before the gate
    uint32_t reserved[2];
};
static_assert(sizeof(StepRecord) == 72u, "trace step record layout");

struct Candidate {
    uint32_t token;
    int8_t   parent;         // -1 for the root
    uint8_t  depth;
    uint8_t  flags;          // bit 0: inside the horizon's verified prefix (index < horizon_rows; batched: verified)
    uint8_t  reserved;
    uint16_t path_prob;      // f16 survival probability root..node
    uint16_t draft_prob;     // f16 drafter conditional probability
    uint16_t parent_margin;  // f16 top-2 logit margin at this node as a parent (0xFFFF = not expanded)
    uint16_t cal_prob;       // f16 IRLS-calibrated P(accept top-1 | this node as parent) (0xFFFF = not expanded)
};
static_assert(sizeof(Candidate) == 16u, "trace candidate layout");

struct ReqRecord {
    uint16_t type;           // kTypeReq
    uint16_t bytes;          // 48
    uint32_t seq;
    uint64_t t_us;
    uint8_t  event;          // 0 acquire, 1 release
    uint8_t  reserved0[3];
    uint32_t prompt_tokens;
    uint32_t cached_tokens;  // prefix-cache hit at acquire
    uint32_t generated;      // tokens generated at release
    uint32_t max_tokens;
    float    temperature;
    uint32_t prompt_hash;    // FNV-1a 32 of the prompt token ids (request identity across arms)
    uint32_t reserved1;
};
static_assert(sizeof(ReqRecord) == 48u, "trace request record layout");

// IEEE half, round to nearest even (host only, no CUDA headers).
inline uint16_t f16(float v) {
    uint32_t x = 0u;
    std::memcpy(&x, &v, 4u);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t man = x & 0x7FFFFFu;
    if (exp == 0xFFu) return uint16_t(sign | 0x7C00u | (man ? 0x200u : 0u));
    const int e = int(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        man |= 0x800000u;
        const uint32_t shift = uint32_t(14 - e);
        uint32_t h = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = (uint32_t(e) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(sign | h);
}

inline uint64_t now_us() {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

// Single producer (the engine thread), one writer thread.
class Writer {
public:
    static constexpr size_t kBufferBytes = 256u << 10;
    static constexpr size_t kMaxQueuedBytes = 64u << 20;

    // Opens (truncates) the file early so a bad path fails the boot before any collective; start() writes the header
    // and starts the writer thread once the header is known.
    bool open_file(const char* path) {
        file_ = std::fopen(path, "wb");
        return file_ != nullptr;
    }
    void start(const FileHeader& header) {
        cur_.reserve(kBufferBytes + 4096u);
        append(&header, sizeof(header));
        last_handoff_ = std::chrono::steady_clock::now();
        thread_ = std::thread([this] { run(); });
    }
    bool is_open() const { return file_ != nullptr; }

    void append(const void* data, size_t n) {
        const auto* b = static_cast<const unsigned char*>(data);
        cur_.insert(cur_.end(), b, b + n);
        bytes_ += n;
    }
    // Call after each complete record set (end of a step): hands the buffer to the writer thread when it is full or
    // two seconds old, so a killed process loses at most that much.
    void commit() {
        if (cur_.size() < kBufferBytes) {
            if (cur_.empty()) return;
            const auto now = std::chrono::steady_clock::now();
            if (now - last_handoff_ < std::chrono::seconds(2)) return;
        }
        last_handoff_ = std::chrono::steady_clock::now();
        std::vector<unsigned char> next;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (queued_ + cur_.size() > kMaxQueuedBytes) {
                dropped_ += cur_.size();
                cur_.clear();
                return;
            }
            queued_ += cur_.size();
            queue_.push_back(std::move(cur_));
            if (!free_.empty()) {
                next = std::move(free_.back());
                free_.pop_back();
            }
        }
        cv_.notify_one();
        next.clear();
        next.reserve(kBufferBytes + 4096u);
        cur_ = std::move(next);
    }
    // Flushes everything and closes; returns false on a write error.
    bool close(uint64_t* out_bytes = nullptr, uint64_t* out_dropped = nullptr) {
        if (!file_) return true;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!cur_.empty()) {
                queued_ += cur_.size();
                queue_.push_back(std::move(cur_));
            }
            stop_ = true;
        }
        cv_.notify_one();
        if (thread_.joinable()) thread_.join();
        const bool ok = !write_error_ && std::fclose(file_) == 0;
        file_ = nullptr;
        if (out_bytes) *out_bytes = bytes_;
        if (out_dropped) *out_dropped = dropped_;
        return ok;
    }
    ~Writer() { close(); }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_) break;
                continue;
            }
            std::vector<unsigned char> buf = std::move(queue_.front());
            queue_.pop_front();
            lk.unlock();
            if (!write_error_ && std::fwrite(buf.data(), 1, buf.size(), file_) != buf.size()) write_error_ = true;
            lk.lock();
            queued_ -= buf.size();
            if (free_.size() < 4u) free_.push_back(std::move(buf));
        }
        if (!write_error_ && std::fflush(file_) != 0) write_error_ = true;
    }

    FILE* file_ = nullptr;
    std::chrono::steady_clock::time_point last_handoff_{};
    std::vector<unsigned char> cur_;
    std::deque<std::vector<unsigned char>> queue_;
    std::vector<std::vector<unsigned char>> free_;
    size_t queued_ = 0;
    uint64_t bytes_ = 0, dropped_ = 0;
    bool stop_ = false;
    std::atomic<bool> write_error_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
};

// Rank-0 capture of one step's decisions, filled by the decision points and consumed when the step's records are
// written. Engine thread only.
struct Capture {
    bool     valid = false;
    uint32_t seq = 0xFFFFFFFFu;
    uint8_t  path = kPathPlain, horizon_rows = 0, band = 0xFF, flags = 0, n_cand = 0, rows = 0, n_acc = 0;
    uint8_t  recycled = 0, sam_nodes = 0;
    uint32_t sam_mask = 0;
    float    j_chosen = 0.0f, j_default = 0.0f;
    uint16_t step_conf[3] = {0xFFFF, 0xFFFF, 0xFFFF};
    Candidate cand[kMaxCand]{};
};

constexpr uint32_t kMaxSeqs = 64u;  // SCHED_MAX_SEQS

struct State {
    Writer writer;
    bool on = false;
    uint32_t step = 0;
    uint64_t step_t0 = 0;
    uint64_t records = 0;
    uint64_t append_ns = 0;  // time spent assembling records (cost report at close)
    Capture c1;                       // C=1 horizon decision (narrow or SAM bypass) of the current step
    Capture batched[kMaxSeqs];        // batched decode trees, per sequence slot
    uint32_t batched_stamp[kMaxSeqs] = {};  // step + 1 when batched[sid] belongs to the current step
    // Per sequence slot, taken at the start of the current step.
    uint32_t kv_before[kMaxSeqs] = {};
    uint8_t  dynk_before[kMaxSeqs] = {};
    uint8_t  wide_src[kMaxSeqs] = {}, wide_held[kMaxSeqs] = {};
    uint16_t wide_rows[kMaxSeqs] = {}, wide_bet[kMaxSeqs] = {}, wide_match[kMaxSeqs] = {};
};

inline State& state() {
    static State s;
    return s;
}
inline bool active() { return state().on; }

// FNV-1a 32 of token ids (REQ prompt_hash).
inline uint32_t token_hash(const uint32_t* t, uint32_t n) {
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t k = 0; k < 4u; ++k) h = (h ^ ((t[i] >> (8u * k)) & 0xFFu)) * 16777619u;
    }
    return h;
}

// Copies the tree's candidates (fields of DSparkDraftTree; a template so this header needs no drafter include).
template <class Tree>
inline void capture_tree(Capture& c, const Tree& t, uint32_t verified_prefix) {
    const uint32_t n = t.num_nodes < kMaxCand ? t.num_nodes : kMaxCand;
    c.n_cand = uint8_t(n);
    for (uint32_t i = 0; i < n; ++i) {
        Candidate& d = c.cand[i];
        d.token = t.tokens[i];
        d.parent = int8_t(t.parents[i] < 0 ? -1 : t.parents[i]);
        d.depth = uint8_t(t.depths[i]);
        d.flags = i < verified_prefix ? 1u : 0u;
        d.reserved = 0u;
        d.path_prob = f16(t.path_prob[i]);
        d.draft_prob = f16(t.draft_prob[i]);
        d.parent_margin = t.parent_cal_prob[i] < 0.0f ? uint16_t(0xFFFF) : f16(t.parent_margin[i]);
        d.cal_prob = t.parent_cal_prob[i] < 0.0f ? uint16_t(0xFFFF) : f16(t.parent_cal_prob[i]);
    }
    for (uint32_t k = 0; k < 3u; ++k) {
        const float v = t.step_conf[k];
        c.step_conf[k] = (v >= 0.0f && v <= 1.0f) ? f16(v) : uint16_t(0xFFFF);
    }
}

// Appends one STEP record. `tokens` = this step's committed tokens.
inline void write_step(const StepRecord& base, const Candidate* cand, uint32_t n_cand, const uint32_t* tokens,
                       uint32_t n_out) {
    State& s = state();
    StepRecord r = base;
    if (n_cand > kMaxCand) n_cand = kMaxCand;
    if (n_out > kMaxOut) n_out = kMaxOut;
    r.type = kTypeStep;
    r.n_cand = uint8_t(n_cand);
    r.n_out = uint8_t(n_out);
    r.bytes = uint16_t(sizeof(StepRecord) + n_cand * sizeof(Candidate) + n_out * 4u);
    s.writer.append(&r, sizeof(r));
    if (n_cand) s.writer.append(cand, n_cand * sizeof(Candidate));
    if (n_out) s.writer.append(tokens, n_out * 4u);
    ++s.records;
}

inline void write_req(uint32_t seq, uint8_t event, uint32_t prompt_tokens, uint32_t cached, uint32_t generated,
                      uint32_t max_tokens, float temperature, uint32_t prompt_hash) {
    State& s = state();
    ReqRecord r{};
    r.type = kTypeReq;
    r.bytes = uint16_t(sizeof(ReqRecord));
    r.seq = seq;
    r.t_us = now_us();
    r.event = event;
    r.prompt_tokens = prompt_tokens;
    r.cached_tokens = cached;
    r.generated = generated;
    r.max_tokens = max_tokens;
    r.temperature = temperature;
    r.prompt_hash = prompt_hash;
    s.writer.append(&r, sizeof(r));
    s.writer.commit();
    ++s.records;
}

// Boot, rank 0: open the file (before any collective), then start once the header is known.
inline bool open_file(const char* path) { return state().writer.open_file(path); }
inline void start(const FileHeader& header_in) {
    State& s = state();
    if (s.on || !s.writer.is_open()) return;
    FileHeader h = header_in;
    std::memcpy(h.magic, "KIMITRC1", 8);
    h.version = kVersion;
    h.header_bytes = uint32_t(sizeof(FileHeader));
    s.writer.start(h);
    s.on = true;
}

inline void close(FILE* log, const char* prefix) {
    State& s = state();
    if (!s.writer.is_open()) return;
    s.on = false;
    uint64_t bytes = 0, dropped = 0;
    const bool ok = s.writer.close(&bytes, &dropped);
    if (log) {
        std::fprintf(log, "%s step trace closed: %llu records, %llu bytes, %llu dropped, %u steps, "
                     "%.2f us per step assembling records%s\n", prefix, (unsigned long long)s.records,
                     (unsigned long long)bytes, (unsigned long long)dropped, s.step,
                     s.step ? double(s.append_ns) / 1000.0 / double(s.step) : 0.0, ok ? "" : " (WRITE ERROR)");
    }
}

}  // namespace kimi::trace
