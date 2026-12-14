#pragma once

#include "tp4_expert_cache.hpp"
#include "tp4_geometry.h"
#include "tp4_kernel_refs.hpp"
#include "tp4_nvme_linux_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/uio.h>
#if defined(KIMI_TP4_HAS_LIBURING)
#include <liburing.h>
#else
#include <csignal>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif
#endif

namespace kimi_tp4 {

// ============================================================================
// Workstream 2: High-Performance TP4 NVMe Engine (Ideas #10 - #16)
// ============================================================================
// Portable C++20 header-only implementation targeting Linux ARM64 (DGX Spark
// GB10 + Samsung MZALC4T0HBL1-00B07 NVMe) with zero-dependency raw Linux
// io_uring (<linux/io_uring.h>, no liburing-dev required) and clean macOS
// fallbacks for local testing:
//   - Idea #10: Sysfs queue probe & bio-split IOPOLL safety guard
//   - Idea #11: io_uring IORING_SETUP_IOPOLL + nvme.poll_queues support
//   - Idea #12: MDTS-aligned single-expert reads (12 x 128 KiB at k=1 when
//               max_hw_sectors_kb <= 128; 1 x 1520 KiB READ_FIXED at k >= 2)
//   - Idea #13: IORING_REGISTER_BUFFERS (1 GiB slabs) + IORING_OP_READ_FIXED
//   - Idea #14: Early CPU NVMe submit directly from comm_v5 c_dr RDMA CQE
//   - Idea #15: Compute-from-staging + zero-copy SlotPointerTable swap
//   - Idea #16: 10 ms anti-sleep keepalive (tightened from 25 ms after real
//               GB10 APST cliff measurement), decode write-pause gate, FIEMAP

// ============================================================================
// Idea #10: Sysfs Queue Probe & Safe Bio-Split IOPOLL Guard
// ============================================================================

struct NvmeQueueLimits {
    std::string dev_name;
    uint32_t    max_sectors_kb    = 0u;   // /sys/block/<dev>/queue/max_sectors_kb
    uint32_t    max_hw_sectors_kb = 0u;   // /sys/block/<dev>/queue/max_hw_sectors_kb
    uint32_t    max_segments      = 0u;   // /sys/block/<dev>/queue/max_segments
    uint32_t    io_poll           = 0u;   // /sys/block/<dev>/queue/io_poll (0 or 1)
    std::string scheduler;                // /sys/block/<dev>/queue/scheduler
    bool        probed_from_sysfs = false;
};

namespace detail {

inline std::string trim_ascii(const std::string& s) {
    size_t b = 0u;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1u] == ' ' || s[e - 1u] == '\t' || s[e - 1u] == '\r' || s[e - 1u] == '\n')) --e;
    return s.substr(b, e - b);
}

inline bool read_sysfs_u32(const std::string& path, uint32_t* out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string line;
    if (!std::getline(ifs, line)) return false;
    line = trim_ascii(line);
    if (line.empty()) return false;
    char* endp = nullptr;
    errno = 0;
    unsigned long v = std::strtoul(line.c_str(), &endp, 10);
    if (errno != 0 || endp == line.c_str() || *endp != '\0' || v > 0xFFFFFFFFul) return false;
    *out = static_cast<uint32_t>(v);
    return true;
}

inline bool read_sysfs_string(const std::string& path, std::string* out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string line;
    if (!std::getline(ifs, line)) return false;
    *out = trim_ascii(line);
    return true;
}

inline int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

#if defined(__linux__) && !defined(KIMI_TP4_HAS_LIBURING)

// Zero-dependency raw Linux io_uring syscall wrappers (<linux/io_uring.h>,
// NO liburing-dev package required on stock DGX OS kernel 6.17.0-1032-nvidia).
inline int sys_io_uring_setup(uint32_t entries, struct io_uring_params* p) {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p));
}

inline int sys_io_uring_enter(int fd,
                              uint32_t to_submit,
                              uint32_t min_complete,
                              uint32_t flags,
                              sigset_t* sig) {
    return static_cast<int>(
        ::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, sig, _NSIG / 8));
}

inline int sys_io_uring_register(int fd, uint32_t opcode, const void* arg, uint32_t nr_args) {
    return static_cast<int>(::syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}

// Minimal raw Linux io_uring ring wrapper with explicit ARM64 acquire/release
// barriers (__atomic_load_n / __atomic_store_n).
struct RawLinuxIoUring {
    int                    ring_fd         = -1;
    bool                   bufs_registered = false;
    struct io_uring_params params{};
    void*                  sq_ptr          = nullptr;
    void*                  cq_ptr          = nullptr;
    struct io_uring_sqe*   sqes            = nullptr;
    size_t                 sq_ring_sz      = 0u;
    size_t                 cq_ring_sz      = 0u;
    size_t                 sqes_sz         = 0u;
    uint32_t*              sq_head         = nullptr;
    uint32_t*              sq_tail         = nullptr;
    uint32_t               sq_mask         = 0u;
    uint32_t*              sq_array        = nullptr;
    uint32_t*              cq_head         = nullptr;
    uint32_t*              cq_tail         = nullptr;
    uint32_t               cq_mask         = 0u;
    struct io_uring_cqe*   cqes            = nullptr;

    RawLinuxIoUring() = default;
    ~RawLinuxIoUring() { close_ring(); }

    RawLinuxIoUring(const RawLinuxIoUring&)            = delete;
    RawLinuxIoUring& operator=(const RawLinuxIoUring&) = delete;

    uint32_t sq_entries() const { return params.sq_entries; }

    bool init(uint32_t entries, uint32_t flags = 0u) {
        close_ring();
        std::memset(&params, 0, sizeof(params));
        params.flags = flags;
        ring_fd      = sys_io_uring_setup(entries, &params);
        if (ring_fd < 0) return false;

        sq_ring_sz = params.sq_off.array +
                     static_cast<size_t>(params.sq_entries) * sizeof(uint32_t);
        cq_ring_sz = params.cq_off.cqes +
                     static_cast<size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);
        if ((params.features & IORING_FEAT_SINGLE_MMAP) != 0u) {
            if (cq_ring_sz > sq_ring_sz) sq_ring_sz = cq_ring_sz;
            cq_ring_sz = sq_ring_sz;
        }

        sq_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) {
            sq_ptr = nullptr;
            close_ring();
            return false;
        }

        if ((params.features & IORING_FEAT_SINGLE_MMAP) != 0u) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) {
                cq_ptr = nullptr;
                close_ring();
                return false;
            }
        }

        sqes_sz = static_cast<size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
        sqes    = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) {
            sqes = nullptr;
            close_ring();
            return false;
        }

        auto* sqb = static_cast<uint8_t*>(sq_ptr);
        auto* cqb = static_cast<uint8_t*>(cq_ptr);
        sq_head   = reinterpret_cast<uint32_t*>(sqb + params.sq_off.head);
        sq_tail   = reinterpret_cast<uint32_t*>(sqb + params.sq_off.tail);
        sq_mask   = *reinterpret_cast<uint32_t*>(sqb + params.sq_off.ring_mask);
        sq_array  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.array);

        cq_head   = reinterpret_cast<uint32_t*>(cqb + params.cq_off.head);
        cq_tail   = reinterpret_cast<uint32_t*>(cqb + params.cq_off.tail);
        cq_mask   = *reinterpret_cast<uint32_t*>(cqb + params.cq_off.ring_mask);
        cqes      = reinterpret_cast<struct io_uring_cqe*>(cqb + params.cq_off.cqes);
        return true;
    }

    void close_ring() {
        unregister_buffers();
        if (sqes) {
            ::munmap(sqes, sqes_sz);
            sqes = nullptr;
        }
        if (cq_ptr && cq_ptr != sq_ptr) {
            ::munmap(cq_ptr, cq_ring_sz);
        }
        cq_ptr = nullptr;
        if (sq_ptr) {
            ::munmap(sq_ptr, sq_ring_sz);
            sq_ptr = nullptr;
        }
        if (ring_fd >= 0) {
            ::close(ring_fd);
            ring_fd = -1;
        }
        sq_ring_sz = 0u;
        cq_ring_sz = 0u;
        sqes_sz    = 0u;
        sq_head    = nullptr;
        sq_tail    = nullptr;
        sq_mask    = 0u;
        sq_array   = nullptr;
        cq_head    = nullptr;
        cq_tail    = nullptr;
        cq_mask    = 0u;
        cqes       = nullptr;
        std::memset(&params, 0, sizeof(params));
    }

    bool register_buffers(const struct iovec* iovs, uint32_t nr) {
        if (ring_fd < 0 || !iovs || nr == 0u) return false;
        unregister_buffers();
        const int rc = sys_io_uring_register(ring_fd, IORING_REGISTER_BUFFERS, iovs, nr);
        if (rc < 0) return false;
        bufs_registered = true;
        return true;
    }

    void unregister_buffers() {
        if (bufs_registered && ring_fd >= 0) {
            (void)sys_io_uring_register(ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0u);
            bufs_registered = false;
        }
    }
};

#endif  // defined(__linux__) && !defined(KIMI_TP4_HAS_LIBURING)

}  // namespace detail

// Parses <sys_block_root>/<dev_name>/queue/{max_sectors_kb,max_hw_sectors_kb,max_segments,io_poll,scheduler}.
// Exposed so unit tests on both macOS and Linux can verify real sysfs file parsing.
inline NvmeQueueLimits probe_nvme_queue_limits_from_root(const std::string& sys_block_root,
                                                         const std::string& dev_name) {
    NvmeQueueLimits lim;
    lim.dev_name = dev_name;
    if (dev_name.empty() || dev_name.find('/') != std::string::npos ||
        dev_name.find("..") != std::string::npos) {
        return lim;
    }
    const std::string qdir = sys_block_root + "/" + dev_name + "/queue/";
    bool ok_ms   = detail::read_sysfs_u32(qdir + "max_sectors_kb", &lim.max_sectors_kb);
    bool ok_mhw  = detail::read_sysfs_u32(qdir + "max_hw_sectors_kb", &lim.max_hw_sectors_kb);
    bool ok_mseg = detail::read_sysfs_u32(qdir + "max_segments", &lim.max_segments);
    bool ok_pol  = detail::read_sysfs_u32(qdir + "io_poll", &lim.io_poll);
    bool ok_sch  = detail::read_sysfs_string(qdir + "scheduler", &lim.scheduler);
    lim.probed_from_sysfs = (ok_ms || ok_mhw || ok_mseg || ok_pol || ok_sch);
    return lim;
}

inline NvmeQueueLimits probe_nvme_queue_limits(const std::string& dev_name) {
#if defined(__linux__)
    return probe_nvme_queue_limits_from_root("/sys/block", dev_name);
#else
    NvmeQueueLimits lim;
    lim.dev_name          = dev_name;
    lim.max_sectors_kb    = 2048u;  // Synthetic macOS default (2 MiB)
    lim.max_hw_sectors_kb = 2048u;
    lim.max_segments      = 128u;   // Linux NVMe blk-mq typical default (128 x 4 KiB = 512 KiB)
    lim.io_poll           = 0u;     // Linux blk-mq io_poll unavailable on macOS
    lim.scheduler         = "none";
    lim.probed_from_sysfs = false;
    return lim;
#endif
}

// Enforces Fable's catch: Linux kernel block/blk-merge.c strips REQ_POLLED on split bios,
// AND splits any bio exceeding either queue/max_sectors_kb OR queue/max_segments (4 KiB
// scatter-gather segments). Moreover, IORING_SETUP_IOPOLL strictly requires O_DIRECT.
// Example: 1520 KiB = 380 pages > 128 max_segments (splits!), whereas 380 KiB = 95 pages <= 128!
inline bool can_use_iopoll_without_bio_split(const NvmeQueueLimits& lim,
                                             uint32_t read_bytes,
                                             bool use_o_direct = true) {
    if (!use_o_direct) return false;
    if (read_bytes == 0u) return false;
    if (lim.io_poll != 1u) return false;
    const uint64_t max_bio_bytes = static_cast<uint64_t>(lim.max_sectors_kb) * 1024ull;
    if (max_bio_bytes < static_cast<uint64_t>(read_bytes)) return false;
    const uint64_t pages_needed = (static_cast<uint64_t>(read_bytes) + 4095ull) / 4096ull;
    return pages_needed <= static_cast<uint64_t>(lim.max_segments);
}

// Helper: checks if hardware SMMU/NVMe limit allows raising max_sectors_kb to cover read_bytes.
inline bool hw_allows_unsplit_read(const NvmeQueueLimits& lim, uint32_t read_bytes) {
    if (read_bytes == 0u) return false;
    return static_cast<uint64_t>(lim.max_hw_sectors_kb) * 1024ull >= static_cast<uint64_t>(read_bytes);
}

// ============================================================================
// Idea #12: MDTS-Aligned Striped Single-Expert Read (12 x 128 KiB at k=1)
//           vs Single 1520 KiB READ_FIXED at k >= 2
// ============================================================================
// Real GB10 hardware measurements on Spark_01..Spark_04 (SAMSUNG MZALC4T0HBL1-00B07,
// kernel 6.17.0-1032-nvidia, 2026-12-14) revealed max_hw_sectors_kb = 128 (128 KiB
// MDTS, max_segments = 33):
//   - n_experts == 1: 12 x 128 KiB (11 x 128 KiB + 1 x 112 KiB) MDTS-aligned
//     READ_FIXED achieves 322.9-474.2 us mean (300 us p50 on 3/4 Sparks), beating
//     pread by -63 to -297 us and beating 4 x 380 KiB (434.4 us)!
//   - n_experts >= 2: 1 x 1520 KiB READ_FIXED per expert wins (6.5-9.7 GB/s;
//     beats unfixed READ by -100 to -200 us and avoids 12x SQE/CQE overhead).
//   - 4 x 380 KiB is kept ONLY as an explicit option for tests: real GB10 hardware
//     proved 12x128K beats 4x380K because 380 KiB is NOT a multiple of 128 KiB MDTS
//     (slower at k=1: 434.4 us, k=2: 597 us, k=4: 868 us).

static constexpr uint32_t kMdtsStripeBytes      = 128u * 1024u;  // 131,072 B (GB10 MDTS)
static constexpr uint32_t kMdtsStripeCountTp4   =
    (kExpertAlignedBytesTp4 + kMdtsStripeBytes - 1u) / kMdtsStripeBytes;  // 12 (11x128K + 1x112K)
static constexpr uint32_t kExpertStripeCount    = 4u;
static constexpr uint32_t kExpertStripeBytesTp4 = kExpertAlignedBytesTp4 / kExpertStripeCount;

static_assert(kExpertAlignedBytesTp4 == 1556480u, "k1p5 TP4 expert blob must be 1520 KiB");
static_assert(kMdtsStripeBytes == 131072u, "GB10 MDTS stripe must be 128 KiB");
static_assert(kMdtsStripeCountTp4 == 12u, "1520 KiB / 128 KiB must produce 12 stripes");
static_assert((kMdtsStripeBytes % kOdirectAlign) == 0u, "MDTS stripe must be 4 KiB aligned");
static_assert(((kExpertAlignedBytesTp4 % kMdtsStripeBytes) % kOdirectAlign) == 0u,
              "MDTS tail stripe (112 KiB) must be 4 KiB aligned");
static_assert(kExpertStripeBytesTp4 == 389120u, "380 KiB stripe must be 389,120 B");
static_assert((kExpertStripeBytesTp4 % kOdirectAlign) == 0u, "stripe must be 4 KiB aligned");
static_assert(kExpertStripeCount * kExpertStripeBytesTp4 == kExpertAlignedBytesTp4,
              "4 x 380 KiB must equal 1520 KiB");

enum class ExpertReadMode : uint8_t {
    kSingle1520k    = 0u,  // 1 x 1520 KiB READ_FIXED (optimal for n_experts >= 2)
    // Explicit option for tests only — real GB10 hardware proved 12x128K beats 4x380K!
    kStriped4x380k  = 1u,
    kStriped12x128k = 2u,  // 11 x 128 KiB + 1 x 112 KiB MDTS-aligned (optimal for n_experts == 1)
    kAutoMdts       = 3u,  // Default: 12x128K if n_experts==1 && max_hw_sectors_kb<=128, else 1x1520K
};

struct NvmeReadStrategy {
    uint32_t max_hw_sectors_kb     = 128u;  // Measured GB10 default (SAMSUNG MZALC4T0)
    uint32_t mdts_stripe_bytes     = kMdtsStripeBytes;
    bool     enable_mdts_single_k1 = true;

    static NvmeReadStrategy from_queue_limits(const NvmeQueueLimits& lim) {
        NvmeReadStrategy s{};
        if (lim.max_hw_sectors_kb > 0u) {
            s.max_hw_sectors_kb = lim.max_hw_sectors_kb;
        }
        return s;
    }

    // Defaults to 12 x 128 KiB (kMdtsStripeBytes) when n_experts == 1 and
    // max_hw_sectors_kb <= 128, and 1 x 1520 KiB READ_FIXED when n_experts >= 2.
    ExpertReadMode select_mode(uint32_t n_experts) const {
        if (enable_mdts_single_k1 && n_experts == 1u && max_hw_sectors_kb <= 128u) {
            return ExpertReadMode::kStriped12x128k;
        }
        return ExpertReadMode::kSingle1520k;
    }
};

inline uint32_t expected_ops_per_expert(uint32_t expert_bytes, ExpertReadMode mode) {
    if (mode == ExpertReadMode::kStriped12x128k || mode == ExpertReadMode::kAutoMdts) {
        return (expert_bytes + kMdtsStripeBytes - 1u) / kMdtsStripeBytes;
    }
    if (mode == ExpertReadMode::kStriped4x380k && expert_bytes >= kExpertStripeCount * kOdirectAlign) {
        return kExpertStripeCount;
    }
    return 1u;
}

inline void append_expert_read_ops(std::vector<NvmeReadRequest>& out,
                                   uint64_t file_off,
                                   void* dst_buf,
                                   uint32_t expert_bytes,
                                   ExpertReadMode mode) {
    if (!dst_buf || expert_bytes == 0u || (expert_bytes % kOdirectAlign) != 0u ||
        (file_off % kOdirectAlign) != 0u) {
        throw std::invalid_argument("build_expert_read_ops: null buffer or unaligned offset/length");
    }
    auto* base = static_cast<uint8_t*>(dst_buf);
    if (mode == ExpertReadMode::kSingle1520k) {
        out.push_back(NvmeReadRequest{file_off, base, expert_bytes});
        return;
    }

    if (mode == ExpertReadMode::kStriped12x128k || mode == ExpertReadMode::kAutoMdts) {
        // Split into MDTS-aligned 128 KiB sub-reads (11 x 128 KiB + 1 x 112 KiB = 1520 KiB).
        uint32_t byte_cursor = 0u;
        while (byte_cursor < expert_bytes) {
            const uint32_t len = std::min(kMdtsStripeBytes, expert_bytes - byte_cursor);
            out.push_back(NvmeReadRequest{file_off + byte_cursor, base + byte_cursor, len});
            byte_cursor += len;
        }
        return;
    }

    // Explicit test-only kStriped4x380k path (real GB10 hardware proved 12x128K beats 4x380K!).
    if (expert_bytes < kExpertStripeCount * kOdirectAlign) {
        out.push_back(NvmeReadRequest{file_off, base, expert_bytes});
        return;
    }
    const uint32_t total_pages = expert_bytes / kOdirectAlign;
    const uint32_t base_pages  = total_pages / kExpertStripeCount;
    const uint32_t rem_pages   = total_pages % kExpertStripeCount;
    uint32_t byte_cursor = 0u;
    for (uint32_t s = 0u; s < kExpertStripeCount; ++s) {
        const uint32_t pages = base_pages + (s < rem_pages ? 1u : 0u);
        const uint32_t len   = pages * kOdirectAlign;
        out.push_back(NvmeReadRequest{file_off + byte_cursor, base + byte_cursor, len});
        byte_cursor += len;
    }
}

inline void append_expert_read_ops(std::vector<NvmeReadRequest>& out,
                                   uint64_t file_off,
                                   void* dst_buf,
                                   uint32_t expert_bytes,
                                   uint32_t n_experts,
                                   const NvmeReadStrategy& strategy = NvmeReadStrategy{}) {
    append_expert_read_ops(out, file_off, dst_buf, expert_bytes, strategy.select_mode(n_experts));
}

inline std::vector<NvmeReadRequest> build_expert_read_ops(uint64_t file_off,
                                                          void* dst_buf,
                                                          uint32_t expert_bytes,
                                                          ExpertReadMode mode) {
    std::vector<NvmeReadRequest> ops;
    ops.reserve(expected_ops_per_expert(expert_bytes, mode));
    append_expert_read_ops(ops, file_off, dst_buf, expert_bytes, mode);
    return ops;
}

// ============================================================================
// Ideas #11 & #13: NvmeIoEngine (IOPOLL + 1 GiB Registered Slabs + READ_FIXED)
// ============================================================================

struct ArenaSlab {
    uintptr_t base_addr  = 0u;
    uint64_t  byte_len   = 0u;
    uint32_t  slab_index = 0u;
};

struct SlabLookupResult {
    bool     found      = false;
    uint32_t slab_index = 0u;
    uint64_t slab_off   = 0u;
};

struct NvmeIoStats {
    uint64_t total_batches        = 0u;
    uint64_t total_ops            = 0u;
    uint64_t total_bytes          = 0u;
    uint64_t fixed_reads          = 0u;  // Dispatched via IORING_OP_READ_FIXED
    uint64_t fixed_eligible_reads = 0u;  // Matched a single registered slab (all platforms)
    uint64_t unfixed_reads        = 0u;  // Outside arena or straddling slab boundary
    bool     uring_active         = false;
    bool     raw_uring_active     = false;  // True when using zero-dep raw <linux/io_uring.h> backend
    bool     iopoll_active        = false;
    bool     fixed_buffers_active = false;
};

class NvmeIoEngine {
public:
    static constexpr uint32_t kMaxUringChunk = 256u;

    NvmeIoEngine() = default;
    ~NvmeIoEngine() { close(); }

    NvmeIoEngine(const NvmeIoEngine&)            = delete;
    NvmeIoEngine& operator=(const NvmeIoEngine&) = delete;

    // Optional: attach queue limits (e.g. from probe_nvme_queue_limits) before open()
    // so IOPOLL is automatically guarded against bio-split stripping (max_sectors_kb + max_segments).
    void set_queue_limits(const NvmeQueueLimits& limits) {
        std::lock_guard<std::mutex> lk(io_mu_);
        queue_limits_     = limits;
        has_queue_limits_ = true;
    }

    NvmeQueueLimits queue_limits() const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return queue_limits_;
    }

    // Opens the NVMe file/block device and optionally initializes io_uring.
    // Set single_owner_thread_only=true ONLY when all read_batch() calls (including keepalive)
    // execute on a single dedicated owner thread; otherwise leave false so IORING_SETUP_SINGLE_ISSUER
    // is omitted and multi-thread callers protected by io_mu_ never fail with -EEXIST.
    bool open(const std::string& path,
              bool use_o_direct = true,
              bool request_iopoll = false,
              uint32_t ring_depth = 128u,
              uint32_t expected_io_bytes = kExpertAlignedBytesTp4,
              bool single_owner_thread_only = false) {
        std::lock_guard<std::mutex> lk(io_mu_);
        close_fd_and_ring_only_locked();

        ring_depth_ = std::max(16u, ring_depth);
        int flags   = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
        if (use_o_direct) flags |= O_DIRECT;
#endif
        fd_ = ::open(path.c_str(), flags);
        if (fd_ < 0) return false;

        // IOPOLL strictly requires O_DIRECT + bio-split guard (max_sectors_kb & max_segments).
        bool allow_iopoll = request_iopoll && use_o_direct;
        if (allow_iopoll && has_queue_limits_) {
            allow_iopoll = can_use_iopoll_without_bio_split(
                queue_limits_, expected_io_bytes, use_o_direct);
        }

#if defined(__linux__) && defined(KIMI_TP4_HAS_LIBURING)
        // IMPORTANT: On Linux, io_uring_queue_init_params(IORING_SETUP_IOPOLL) SUCCEEDS even
        // when nvme.poll_queues=0 or queue/io_poll=0 because ring creation does not inspect
        // the target block device. Sysfs queue/io_poll + /sys/module/nvme/parameters/poll_queues
        // MUST therefore be checked BEFORE enabling IORING_SETUP_IOPOLL!
        if (allow_iopoll) {
            uint32_t poll_queues = 0u;
            if (detail::read_sysfs_u32("/sys/module/nvme/parameters/poll_queues", &poll_queues) &&
                poll_queues == 0u) {
                allow_iopoll = false;
            }
        }

        auto init_ring = [&](bool with_iopoll) -> bool {
            struct io_uring_params p{};
            if (with_iopoll) p.flags |= IORING_SETUP_IOPOLL;
            // Only enable SINGLE_ISSUER | DEFER_TASKRUN when strictly one thread owns the ring;
            // otherwise multi-thread callers (e.g. keepalive + proxy) fail with -EEXIST.
            if (single_owner_thread_only) {
                p.flags |= IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
            }
            if (io_uring_queue_init_params(ring_depth_, &ring_, &p) == 0) {
                uring_ready_            = true;
                next_req_id_            = 0u;
                stats_.uring_active     = true;
                stats_.raw_uring_active = false;
                stats_.iopoll_active    = with_iopoll;
                return true;
            }
            return false;
        };
        if (!init_ring(allow_iopoll) && allow_iopoll) {
            // Fallback to IRQ-driven io_uring if kernel/seccomp rejects IOPOLL flags
            (void)init_ring(false);
        }
        if (uring_ready_ && !slabs_.empty()) {
            // Check buffer registration return value honestly: do not silently ignore
            // IORING_REGISTER_BUFFERS failure (e.g. RLIMIT_MEMLOCK or unmapped range).
            if (!register_slabs_with_uring_locked()) {
                close_fd_and_ring_only_locked();
                return false;
            }
        }
#elif defined(__linux__)
        // Zero-dependency raw Linux io_uring (<linux/io_uring.h> + syscall(__NR_io_uring_*)):
        // works out-of-the-box on stock DGX OS kernel 6.17.0-1032-nvidia without liburing-dev!
        if (allow_iopoll) {
            uint32_t poll_queues = 0u;
            if (detail::read_sysfs_u32("/sys/module/nvme/parameters/poll_queues", &poll_queues) &&
                poll_queues == 0u) {
                allow_iopoll = false;
            }
        }

        auto init_raw_ring = [&](bool with_iopoll) -> bool {
            uint32_t rflags = 0u;
            if (with_iopoll) rflags |= IORING_SETUP_IOPOLL;
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
            if (single_owner_thread_only) {
                rflags |= IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
            }
#else
            (void)single_owner_thread_only;
#endif
            if (raw_ring_.init(ring_depth_, rflags)) {
                uring_ready_            = true;
                next_req_id_            = 0u;
                stats_.uring_active     = true;
                stats_.raw_uring_active = true;
                stats_.iopoll_active    = with_iopoll;
                return true;
            }
            return false;
        };
        if (!init_raw_ring(allow_iopoll) && allow_iopoll) {
            (void)init_raw_ring(false);
        }
        if (uring_ready_ && !slabs_.empty()) {
            if (!register_slabs_with_uring_locked()) {
                close_fd_and_ring_only_locked();
                return false;
            }
        }
#else
        (void)use_o_direct;
        (void)allow_iopoll;
        (void)single_owner_thread_only;
#endif
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lk(io_mu_);
        close_fd_and_ring_only_locked();
        unregister_arena_slabs_locked();
    }

    bool is_open() const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return fd_ >= 0;
    }

    int fd() const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return fd_;
    }

    uint32_t ring_depth() const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return ring_depth_;
    }

    // Idea #13: Split [base, base + total_bytes) into fixed slabs (default 1 GiB each)
    // and register them with io_uring (IORING_REGISTER_BUFFERS) on Linux (liburing or raw).
    // Tracks exact (slab_idx, slab_off) lookup on ALL platforms.
    bool register_arena_slabs(void* base,
                              uint64_t total_bytes,
                              uint64_t slab_bytes = (1ull << 30)) {
        if (!base || total_bytes == 0u || slab_bytes == 0u) return false;
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
        if (UINTPTR_MAX - base_addr < total_bytes) return false;

        std::lock_guard<std::mutex> lk(io_mu_);
        unregister_arena_slabs_locked();

        arena_base_        = base_addr;
        arena_total_bytes_ = total_bytes;
        slab_bytes_        = slab_bytes;

        const uint64_t num_slabs = (total_bytes + slab_bytes - 1ull) / slab_bytes;
        slabs_.reserve(static_cast<size_t>(num_slabs));
        uint64_t off = 0u;
        for (uint64_t i = 0u; i < num_slabs; ++i) {
            const uint64_t len = std::min(slab_bytes, total_bytes - off);
            slabs_.push_back(ArenaSlab{
                base_addr + static_cast<uintptr_t>(off),
                len,
                static_cast<uint32_t>(i),
            });
            off += len;
        }

#if defined(__linux__)
        if (uring_ready_) {
            if (!register_slabs_with_uring_locked()) {
                slabs_.clear();
                arena_base_        = 0u;
                arena_total_bytes_ = 0u;
                slab_bytes_        = 0u;
                return false;
            }
            return true;
        }
#endif
        return true;
    }

    void unregister_arena_slabs() {
        std::lock_guard<std::mutex> lk(io_mu_);
        unregister_arena_slabs_locked();
    }

    std::vector<ArenaSlab> slabs() const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return slabs_;
    }

    uint64_t slab_bytes() const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return slab_bytes_;
    }

    // Exact (slab_idx, slab_off) lookup. Returns found=false if [ptr, ptr+len) lies outside
    // the arena OR straddles a slab boundary (IORING_OP_READ_FIXED requires single iovec).
    SlabLookupResult lookup_registered_buffer(const void* ptr, uint64_t len) const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return lookup_registered_buffer_locked(ptr, len);
    }

    bool read_batch(const NvmeReadRequest* reqs, uint32_t count) {
        std::lock_guard<std::mutex> lk(io_mu_);
        if (fd_ < 0) return false;
        if (count == 0u) return true;
        if (!reqs) return false;

        uint64_t batch_bytes = 0u;

#if defined(__linux__) && defined(KIMI_TP4_HAS_LIBURING)
        if (uring_ready_) {
            bool     ok     = true;
            uint32_t offset = 0u;
            while (offset < count && ok) {
                const uint32_t chunk = std::min({count - offset, ring_depth_, kMaxUringChunk});
                std::array<uint32_t, kMaxUringChunk> expected_lens{};
                std::array<uint8_t, kMaxUringChunk>  seen{};
                const uint64_t base_req_id = next_req_id_ + 1u;
                uint32_t       prepared    = 0u;

                for (uint32_t i = 0u; i < chunk; ++i) {
                    const auto&          r   = reqs[offset + i];
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
                    if (!sqe) {
                        ok = false;
                        break;
                    }
                    const SlabLookupResult lu = lookup_registered_buffer_locked(r.dst_buf, r.byte_len);
                    if (lu.found) ++stats_.fixed_eligible_reads;
                    if (fixed_buffers_registered_ && lu.found) {
                        io_uring_prep_read_fixed(sqe, fd_, r.dst_buf, r.byte_len, r.file_offset,
                                                 static_cast<int>(lu.slab_index));
                        ++stats_.fixed_reads;
                    } else {
                        io_uring_prep_read(sqe, fd_, r.dst_buf, r.byte_len, r.file_offset);
                        ++stats_.unfixed_reads;
                    }
                    const uint64_t req_id = base_req_id + i;
                    io_uring_sqe_set_data64(sqe, req_id);
                    expected_lens[i] = r.byte_len;
                    batch_bytes += r.byte_len;
                    ++prepared;
                }
                next_req_id_ += prepared;

                if (prepared == 0u) {
                    ok = false;
                    break;
                }

                int submitted = 0;
                do {
                    submitted = io_uring_submit(&ring_);
                } while (submitted == -EINTR || submitted == -EAGAIN);

                if (submitted < static_cast<int>(prepared)) {
                    ok = false;
                }

                // CRITICAL: Always reap ALL `submitted` CQEs before returning (retrying on
                // -EINTR / -EAGAIN) so kernel DMA is never left writing into caller buffers!
                const uint32_t to_reap = (submitted > 0) ? static_cast<uint32_t>(submitted) : 0u;
                for (uint32_t reaped = 0u; reaped < to_reap; ++reaped) {
                    struct io_uring_cqe* cqe = nullptr;
                    int                  rc  = 0;
                    do {
                        rc = io_uring_wait_cqe(&ring_, &cqe);
                    } while (rc == -EINTR || rc == -EAGAIN);
                    if (rc < 0 || !cqe) {
                        ok = false;
                        if (rc < 0) break;
                        continue;
                    }
                    const uint64_t cqe_id  = io_uring_cqe_get_data64(cqe);
                    const int32_t  cqe_res = cqe->res;
                    io_uring_cqe_seen(&ring_, cqe);

                    if (cqe_id < base_req_id || (cqe_id - base_req_id) >= prepared) {
                        ok = false;
                    } else {
                        const uint32_t idx = static_cast<uint32_t>(cqe_id - base_req_id);
                        if (seen[idx] != 0u || cqe_res < 0 ||
                            static_cast<uint32_t>(cqe_res) != expected_lens[idx]) {
                            ok = false;
                        }
                        seen[idx] = 1u;
                    }
                }

                // If partial submit left unsubmitted SQEs referencing caller buffers in the SQ,
                // tear down the ring after draining all in-flight CQEs so stale SQEs never fire.
                if (submitted < static_cast<int>(prepared)) {
                    if (fixed_buffers_registered_) {
                        (void)io_uring_unregister_buffers(&ring_);
                        fixed_buffers_registered_ = false;
                    }
                    io_uring_queue_exit(&ring_);
                    uring_ready_                = false;
                    stats_.uring_active         = false;
                    stats_.raw_uring_active     = false;
                    stats_.iopoll_active        = false;
                    stats_.fixed_buffers_active = false;
                    break;
                }

                offset += prepared;
            }
            if (ok) {
                host_to_gpu_dma_fence();
                record_io_stats_locked(count, batch_bytes);
            }
            return ok;
        }
#elif defined(__linux__)
        // Zero-dependency raw Linux io_uring backend (<linux/io_uring.h> + syscalls):
        // preserves all Fable P0 invariants (unique monotonic user_data, full CQE drain,
        // ARM64 acquire/release barriers, ring teardown on partial submit).
        if (uring_ready_) {
            bool     ok     = true;
            uint32_t offset = 0u;
            while (offset < count && ok) {
                const uint32_t sq_cap = raw_ring_.sq_entries();
                const uint32_t chunk  = std::min({count - offset, sq_cap, kMaxUringChunk});
                std::array<uint32_t, kMaxUringChunk> expected_lens{};
                std::array<uint8_t, kMaxUringChunk>  seen{};
                const uint64_t base_req_id = next_req_id_ + 1u;
                uint32_t       prepared    = 0u;

                uint32_t       tail = *raw_ring_.sq_tail;
                const uint32_t head = __atomic_load_n(raw_ring_.sq_head, __ATOMIC_ACQUIRE);

                for (uint32_t i = 0u; i < chunk; ++i) {
                    if (tail - head >= sq_cap) {
                        ok = false;
                        break;
                    }
                    const uint32_t       idx = tail & raw_ring_.sq_mask;
                    raw_ring_.sq_array[idx]  = idx;
                    struct io_uring_sqe* sqe = &raw_ring_.sqes[idx];
                    std::memset(sqe, 0, sizeof(*sqe));

                    const auto&            r  = reqs[offset + i];
                    const SlabLookupResult lu = lookup_registered_buffer_locked(r.dst_buf, r.byte_len);
                    if (lu.found) ++stats_.fixed_eligible_reads;
                    if (fixed_buffers_registered_ && lu.found && lu.slab_index <= 0xFFFFu) {
                        sqe->opcode    = IORING_OP_READ_FIXED;
                        sqe->buf_index = static_cast<uint16_t>(lu.slab_index);
                        ++stats_.fixed_reads;
                    } else {
                        sqe->opcode = IORING_OP_READ;
                        ++stats_.unfixed_reads;
                    }
                    sqe->fd        = fd_;
                    sqe->off       = r.file_offset;
                    sqe->addr      = reinterpret_cast<uint64_t>(r.dst_buf);
                    sqe->len       = r.byte_len;
                    sqe->user_data = base_req_id + i;

                    expected_lens[i] = r.byte_len;
                    batch_bytes += r.byte_len;
                    ++tail;
                    ++prepared;
                }
                next_req_id_ += prepared;

                if (prepared == 0u) {
                    ok = false;
                    break;
                }

                // Publish all prepared SQEs to kernel with ARM64 release barrier
                __atomic_store_n(raw_ring_.sq_tail, tail, __ATOMIC_RELEASE);

                uint32_t total_submitted = 0u;
                int      enter_rc        = 0;
                do {
                    enter_rc = detail::sys_io_uring_enter(
                        raw_ring_.ring_fd, prepared, prepared, IORING_ENTER_GETEVENTS, nullptr);
                } while (enter_rc < 0 && (errno == EINTR || errno == EAGAIN));

                if (enter_rc < 0) {
                    ok = false;
                } else {
                    total_submitted = std::min(static_cast<uint32_t>(enter_rc), prepared);
                    if (total_submitted < prepared) {
                        ok = false;
                    }
                }

                // CRITICAL: Always drain ALL `total_submitted` CQEs before returning (retrying on
                // EINTR / EAGAIN) so kernel DMA is never left writing into caller buffers!
                uint32_t reaped = 0u;
                while (reaped < total_submitted) {
                    uint32_t cq_head = *raw_ring_.cq_head;
                    uint32_t cq_tail = __atomic_load_n(raw_ring_.cq_tail, __ATOMIC_ACQUIRE);
                    if (cq_head == cq_tail) {
                        const uint32_t need = total_submitted - reaped;
                        int            wrc  = 0;
                        do {
                            wrc = detail::sys_io_uring_enter(
                                raw_ring_.ring_fd, 0u, need, IORING_ENTER_GETEVENTS, nullptr);
                        } while (wrc < 0 && (errno == EINTR || errno == EAGAIN));
                        if (wrc < 0) {
                            ok = false;
                            break;
                        }
                        cq_tail = __atomic_load_n(raw_ring_.cq_tail, __ATOMIC_ACQUIRE);
                        if (cq_head == cq_tail) {
                            ok = false;
                            break;
                        }
                    }

                    while (cq_head != cq_tail && reaped < total_submitted) {
                        const struct io_uring_cqe& cqe =
                            raw_ring_.cqes[cq_head & raw_ring_.cq_mask];
                        const uint64_t cqe_id  = cqe.user_data;
                        const int32_t  cqe_res = cqe.res;
                        ++cq_head;
                        ++reaped;

                        if (cqe_id < base_req_id || (cqe_id - base_req_id) >= prepared) {
                            ok = false;
                        } else {
                            const uint32_t idx = static_cast<uint32_t>(cqe_id - base_req_id);
                            if (seen[idx] != 0u || cqe_res < 0 ||
                                static_cast<uint32_t>(cqe_res) != expected_lens[idx]) {
                                ok = false;
                            }
                            seen[idx] = 1u;
                        }
                    }
                    __atomic_store_n(raw_ring_.cq_head, cq_head, __ATOMIC_RELEASE);
                }
                if (reaped != total_submitted) {
                    ok = false;
                }

                // If partial submit left unsubmitted SQEs referencing caller buffers in the SQ,
                // tear down the ring after draining all in-flight CQEs so stale SQEs never fire.
                if (total_submitted < prepared) {
                    raw_ring_.close_ring();
                    uring_ready_                = false;
                    fixed_buffers_registered_   = false;
                    stats_.uring_active         = false;
                    stats_.raw_uring_active     = false;
                    stats_.iopoll_active        = false;
                    stats_.fixed_buffers_active = false;
                    break;
                }

                offset += prepared;
            }
            if (ok) {
                host_to_gpu_dma_fence();
                record_io_stats_locked(count, batch_bytes);
            }
            return ok;
        }
#endif
        // Portable pread fallback (macOS or Linux without liburing)
        for (uint32_t i = 0u; i < count; ++i) {
            const auto&            r  = reqs[i];
            const SlabLookupResult lu = lookup_registered_buffer_locked(r.dst_buf, r.byte_len);
            if (lu.found) {
                ++stats_.fixed_eligible_reads;
            } else {
                ++stats_.unfixed_reads;
            }
            uint32_t done = 0u;
            auto* dst     = static_cast<uint8_t*>(r.dst_buf);
            while (done < r.byte_len) {
                const ssize_t n = ::pread(fd_, dst + done, r.byte_len - done,
                                          static_cast<off_t>(r.file_offset + done));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (n == 0) return false;  // Unexpected EOF
                done += static_cast<uint32_t>(n);
            }
            batch_bytes += r.byte_len;
        }
        host_to_gpu_dma_fence();
        record_io_stats_locked(count, batch_bytes);
        return true;
    }

    NvmeReadStrategy read_strategy() const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return has_queue_limits_ ? NvmeReadStrategy::from_queue_limits(queue_limits_)
                                 : NvmeReadStrategy{};
    }

    ExpertReadMode resolve_read_mode(uint32_t n_experts, ExpertReadMode requested) const {
        if (requested != ExpertReadMode::kAutoMdts) return requested;
        return read_strategy().select_mode(n_experts);
    }

    bool read_expert(uint64_t file_off,
                     void* dst_buf,
                     uint32_t expert_bytes = kExpertAlignedBytesTp4,
                     ExpertReadMode mode = ExpertReadMode::kAutoMdts) {
        const ExpertReadMode eff_mode = resolve_read_mode(1u, mode);
        auto ops = build_expert_read_ops(file_off, dst_buf, expert_bytes, eff_mode);
        return read_batch(ops.data(), static_cast<uint32_t>(ops.size()));
    }

    bool read_experts_batch(const uint64_t* file_offs,
                            void* const* dst_bufs,
                            uint32_t count,
                            uint32_t expert_bytes = kExpertAlignedBytesTp4,
                            ExpertReadMode mode = ExpertReadMode::kAutoMdts) {
        if (count == 0u) return true;
        if (!file_offs || !dst_bufs) return false;
        const ExpertReadMode eff_mode = resolve_read_mode(count, mode);
        std::vector<NvmeReadRequest> ops;
        ops.reserve(static_cast<size_t>(count) * expected_ops_per_expert(expert_bytes, eff_mode));
        for (uint32_t i = 0u; i < count; ++i) {
            append_expert_read_ops(ops, file_offs[i], dst_bufs[i], expert_bytes, eff_mode);
        }
        return read_batch(ops.data(), static_cast<uint32_t>(ops.size()));
    }

    NvmeIoStats stats() const {
        std::lock_guard<std::mutex> lk(io_mu_);
        return stats_;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(io_mu_);
        stats_.total_batches        = 0u;
        stats_.total_ops            = 0u;
        stats_.total_bytes          = 0u;
        stats_.fixed_reads          = 0u;
        stats_.fixed_eligible_reads = 0u;
        stats_.unfixed_reads        = 0u;
    }

    int64_t last_io_steady_ns() const { return last_io_ns_.load(std::memory_order_acquire); }

private:
    SlabLookupResult lookup_registered_buffer_locked(const void* ptr, uint64_t len) const {
        SlabLookupResult res{};
        if (!ptr || len == 0u || slabs_.empty() || slab_bytes_ == 0u) return res;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        if (addr < arena_base_) return res;
        const uint64_t rel = static_cast<uint64_t>(addr - arena_base_);
        if (rel >= arena_total_bytes_ || len > (arena_total_bytes_ - rel)) return res;

        const uint64_t slab_idx = rel / slab_bytes_;
        const uint64_t slab_off = rel % slab_bytes_;
        if (slab_idx >= slabs_.size()) return res;
        // Reject reads that cross a slab boundary
        if (len > (slabs_[static_cast<size_t>(slab_idx)].byte_len - slab_off)) return res;

        res.found      = true;
        res.slab_index = static_cast<uint32_t>(slab_idx);
        res.slab_off   = slab_off;
        return res;
    }

    void record_io_stats_locked(uint32_t op_count, uint64_t bytes) {
        ++stats_.total_batches;
        stats_.total_ops   += op_count;
        stats_.total_bytes += bytes;
        last_io_ns_.store(detail::steady_now_ns(), std::memory_order_release);
    }

    void unregister_arena_slabs_locked() {
#if defined(__linux__) && defined(KIMI_TP4_HAS_LIBURING)
        if (uring_ready_ && fixed_buffers_registered_) {
            (void)io_uring_unregister_buffers(&ring_);
            fixed_buffers_registered_   = false;
            stats_.fixed_buffers_active = false;
        }
#elif defined(__linux__)
        if (uring_ready_ && fixed_buffers_registered_) {
            raw_ring_.unregister_buffers();
            fixed_buffers_registered_   = false;
            stats_.fixed_buffers_active = false;
        }
#endif
        slabs_.clear();
        arena_base_        = 0u;
        arena_total_bytes_ = 0u;
        slab_bytes_        = 0u;
    }

    void close_fd_and_ring_only_locked() {
#if defined(__linux__) && defined(KIMI_TP4_HAS_LIBURING)
        if (uring_ready_) {
            if (fixed_buffers_registered_) {
                (void)io_uring_unregister_buffers(&ring_);
                fixed_buffers_registered_ = false;
            }
            io_uring_queue_exit(&ring_);
            uring_ready_ = false;
            next_req_id_ = 0u;
        }
#elif defined(__linux__)
        if (uring_ready_) {
            raw_ring_.close_ring();
            fixed_buffers_registered_ = false;
            uring_ready_              = false;
            next_req_id_              = 0u;
        }
#endif
        stats_.uring_active         = false;
        stats_.raw_uring_active     = false;
        stats_.iopoll_active        = false;
        stats_.fixed_buffers_active = false;
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

#if defined(__linux__) && defined(KIMI_TP4_HAS_LIBURING)
    bool register_slabs_with_uring_locked() {
        if (!uring_ready_ || slabs_.empty()) return false;
        if (fixed_buffers_registered_) {
            (void)io_uring_unregister_buffers(&ring_);
            fixed_buffers_registered_   = false;
            stats_.fixed_buffers_active = false;
        }
        std::vector<struct iovec> iovs(slabs_.size());
        for (size_t i = 0u; i < slabs_.size(); ++i) {
            iovs[i].iov_base = reinterpret_cast<void*>(slabs_[i].base_addr);
            iovs[i].iov_len  = static_cast<size_t>(slabs_[i].byte_len);
        }
        const int rc = io_uring_register_buffers(&ring_, iovs.data(),
                                                 static_cast<unsigned>(iovs.size()));
        fixed_buffers_registered_   = (rc == 0);
        stats_.fixed_buffers_active = fixed_buffers_registered_;
        return fixed_buffers_registered_;
    }
#elif defined(__linux__)
    bool register_slabs_with_uring_locked() {
        if (!uring_ready_ || slabs_.empty()) return false;
        if (fixed_buffers_registered_) {
            raw_ring_.unregister_buffers();
            fixed_buffers_registered_   = false;
            stats_.fixed_buffers_active = false;
        }
        std::vector<struct iovec> iovs(slabs_.size());
        for (size_t i = 0u; i < slabs_.size(); ++i) {
            iovs[i].iov_base = reinterpret_cast<void*>(slabs_[i].base_addr);
            iovs[i].iov_len  = static_cast<size_t>(slabs_[i].byte_len);
        }
        fixed_buffers_registered_ = raw_ring_.register_buffers(
            iovs.data(), static_cast<uint32_t>(iovs.size()));
        stats_.fixed_buffers_active = fixed_buffers_registered_;
        return fixed_buffers_registered_;
    }
#endif

    mutable std::mutex io_mu_;
    int                fd_               = -1;
    uint32_t           ring_depth_       = 128u;
    NvmeQueueLimits    queue_limits_{};
    bool               has_queue_limits_ = false;

    uintptr_t              arena_base_        = 0u;
    uint64_t               arena_total_bytes_ = 0u;
    uint64_t               slab_bytes_        = 0u;
    std::vector<ArenaSlab> slabs_;

    NvmeIoStats          stats_{};
    std::atomic<int64_t> last_io_ns_{0};

#if defined(__linux__) && defined(KIMI_TP4_HAS_LIBURING)
    struct io_uring ring_{};
    bool            uring_ready_              = false;
    bool            fixed_buffers_registered_ = false;
    uint64_t        next_req_id_              = 0u;
#elif defined(__linux__)
    detail::RawLinuxIoUring raw_ring_{};
    bool                    uring_ready_              = false;
    bool                    fixed_buffers_registered_ = false;
    uint64_t                next_req_id_              = 0u;
#endif
};

// ============================================================================
// Idea #15: Compute-From-Staging + Zero-Copy Slot-Pointer Swap
// ============================================================================
// Maintains `expert_ptrs[num_layers][num_experts]` plus a ring of free staging
// slots. Cold MoE computes directly from the staging slot pointer, then either:
//   (a) promote_via_copy_async()   — safe bring-up: copy staging -> RAM slot
//   (b) promote_via_pointer_swap() — zero-copy: atomically swap staging buffer
//       into expert_ptrs and recycle the victim's old buffer into the staging ring!

class SlotPointerTable {
public:
    using CopyFn = std::function<void(void* dst, const void* src, size_t nbytes)>;

    SlotPointerTable(uint32_t num_layers,
                     uint32_t num_experts,
                     uint32_t slot_bytes,
                     const std::vector<void*>& initial_staging_ptrs)
        : num_layers_(num_layers),
          num_experts_(num_experts),
          slot_bytes_(slot_bytes),
          expert_ptrs_(std::make_unique<std::atomic<void*>[]>(
              static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts))),
          staging_slot_ptrs_(initial_staging_ptrs),
          staging_checked_out_(initial_staging_ptrs.size(), 0u),
          free_ring_(initial_staging_ptrs.size(), -1) {
        if (num_layers == 0u || num_experts == 0u || slot_bytes == 0u) {
            throw std::invalid_argument("SlotPointerTable: invalid geometry");
        }
        const size_t total = static_cast<size_t>(num_layers_) * static_cast<size_t>(num_experts_);
        for (size_t i = 0u; i < total; ++i) {
            expert_ptrs_[i].store(nullptr, std::memory_order_relaxed);
        }
        std::unordered_set<void*> seen;
        for (size_t i = 0u; i < initial_staging_ptrs.size(); ++i) {
            if (!initial_staging_ptrs[i] || !seen.insert(initial_staging_ptrs[i]).second) {
                throw std::invalid_argument("SlotPointerTable: null or duplicate staging ptr");
            }
            free_ring_[i] = static_cast<int32_t>(i);
        }
        ring_head_  = 0u;
        ring_tail_  = 0u;
        free_count_ = initial_staging_ptrs.size();
    }

    uint32_t num_layers() const { return num_layers_; }
    uint32_t num_experts() const { return num_experts_; }
    uint32_t slot_bytes() const { return slot_bytes_; }
    size_t   num_staging_slots() const { return staging_slot_ptrs_.size(); }

    void set_l2_coherency_proven(bool proven) {
        l2_coherency_proven_.store(proven, std::memory_order_release);
    }
    bool l2_coherency_proven() const {
        return l2_coherency_proven_.load(std::memory_order_acquire);
    }

    // Bind initial resident expert slot pointer at boot (pinned or pre-warmed dynamic).
    void bind_resident_slot(uint32_t layer, uint16_t expert, void* ptr) {
        validate_coords(layer, expert);
        expert_ptrs_[index_of(layer, expert)].store(ptr, std::memory_order_release);
    }

    // Lock-free read of an expert's current pointer (nullptr if not resident).
    void* expert_ptr(uint32_t layer, uint16_t expert) const {
        if (layer >= num_layers_ || expert >= num_experts_) return nullptr;
        return expert_ptrs_[index_of(layer, expert)].load(std::memory_order_acquire);
    }

    size_t free_staging_count() const {
        std::lock_guard<std::mutex> lk(staging_mu_);
        return free_count_;
    }

    bool acquire_staging_slot(int32_t* out_slot_id, void** out_ptr) {
        if (!out_slot_id || !out_ptr) return false;
        std::lock_guard<std::mutex> lk(staging_mu_);
        if (free_count_ == 0u || staging_slot_ptrs_.empty()) return false;
        const int32_t slot_id = free_ring_[ring_head_];
        ring_head_            = (ring_head_ + 1u) % free_ring_.size();
        --free_count_;
        staging_checked_out_[static_cast<size_t>(slot_id)] = 1u;
        *out_slot_id = slot_id;
        *out_ptr     = staging_slot_ptrs_[static_cast<size_t>(slot_id)];
        return true;
    }

    void* staging_ptr(int32_t slot_id) const {
        std::lock_guard<std::mutex> lk(staging_mu_);
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= staging_slot_ptrs_.size()) return nullptr;
        return staging_slot_ptrs_[static_cast<size_t>(slot_id)];
    }

    // Release staging slot without promoting (e.g. staging-only burst or stale speculative read).
    bool release_staging_slot(int32_t slot_id) {
        std::lock_guard<std::mutex> lk(staging_mu_);
        return return_staging_slot_locked(slot_id, nullptr);
    }

    // Mode (a): Safe bring-up promotion.
    // Cold MoE computes directly from staging_ptr; afterwards, asynchronously copy
    // staging -> dst_ram_ptr, evict victim (if any), publish admitted_expert -> dst_ram_ptr,
    // and return the staging slot (with its original buffer) to the free ring.
    bool promote_via_copy_async(uint32_t layer,
                                uint16_t admitted_expert,
                                int32_t victim_expert,
                                void* dst_ram_ptr,
                                int32_t staging_slot_id,
                                const CopyFn& copy_fn = nullptr) {
        if (layer >= num_layers_ || admitted_expert >= num_experts_ || !dst_ram_ptr) return false;
        if (victim_expert >= static_cast<int32_t>(num_experts_)) return false;

        void* stg_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            if (!is_checked_out_locked(staging_slot_id)) return false;
            stg_ptr = staging_slot_ptrs_[static_cast<size_t>(staging_slot_id)];
        }
        if (!stg_ptr || stg_ptr == dst_ram_ptr) return false;

        // Prevent leaking an existing pointer already bound to admitted_expert
        auto& adm_cell = expert_ptrs_[index_of(layer, admitted_expert)];
        if (adm_cell.load(std::memory_order_acquire) != nullptr) return false;

        if (victim_expert >= 0) {
            auto& vic_cell    = expert_ptrs_[index_of(layer, static_cast<uint16_t>(victim_expert))];
            void* expected    = dst_ram_ptr;
            if (!vic_cell.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel)) {
                return false;
            }
        }

        if (copy_fn) {
            copy_fn(dst_ram_ptr, stg_ptr, slot_bytes_);
        } else {
            std::memcpy(dst_ram_ptr, stg_ptr, slot_bytes_);
        }
        host_to_gpu_dma_fence();

        adm_cell.store(dst_ram_ptr, std::memory_order_release);

        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            if (!return_staging_slot_locked(staging_slot_id, nullptr)) return false;
        }
        copy_promotions_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // Mode (b): Zero-copy atomic pointer swap (requires GB10 L2 coherency proof!).
    // Cold MoE already computed from staging_ptr. Atomically binds admitted_expert -> staging_ptr
    // and recycles victim's old buffer (or free_ram_ptr if filling an empty dynamic slot) back
    // into the staging slot ring as its new backing buffer. Zero bytes copied!
    // Rejects pointer swap when is_kv_loaned == true to prevent #15(b) vs #8 KV-loan aliasing!
    bool promote_via_pointer_swap(uint32_t layer,
                                  uint16_t admitted_expert,
                                  int32_t victim_expert,
                                  void* free_ram_ptr,
                                  int32_t staging_slot_id,
                                  bool is_kv_loaned = false) {
        if (is_kv_loaned) return false;
        if (!l2_coherency_proven_.load(std::memory_order_acquire)) return false;
        if (layer >= num_layers_ || admitted_expert >= num_experts_) return false;
        if (victim_expert >= static_cast<int32_t>(num_experts_)) return false;

        void* stg_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            if (!is_checked_out_locked(staging_slot_id)) return false;
            stg_ptr = staging_slot_ptrs_[static_cast<size_t>(staging_slot_id)];
        }
        if (!stg_ptr) return false;

        auto& adm_cell = expert_ptrs_[index_of(layer, admitted_expert)];
        if (adm_cell.load(std::memory_order_acquire) != nullptr) return false;

        void* recycled_ptr = nullptr;
        if (victim_expert >= 0) {
            auto& vic_cell = expert_ptrs_[index_of(layer, static_cast<uint16_t>(victim_expert))];
            recycled_ptr   = vic_cell.exchange(nullptr, std::memory_order_acq_rel);
            if (!recycled_ptr) return false;
        } else {
            if (!free_ram_ptr) return false;
            recycled_ptr = free_ram_ptr;
        }
        if (recycled_ptr == stg_ptr) return false;

        host_to_gpu_dma_fence();
        adm_cell.store(stg_ptr, std::memory_order_release);

        {
            std::lock_guard<std::mutex> lk(staging_mu_);
            if (!return_staging_slot_locked(staging_slot_id, recycled_ptr)) return false;
        }
        swap_promotions_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    uint64_t copy_promotions() const { return copy_promotions_.load(std::memory_order_relaxed); }
    uint64_t swap_promotions() const { return swap_promotions_.load(std::memory_order_relaxed); }

    // Diagnostic invariant proof: verifies ZERO aliased pointers, ZERO leaked buffers,
    // and exact staging ring accounting across expert_ptrs_ + staging_slot_ptrs_ + free_ram_ptrs.
    bool verify_no_leaks_or_aliasing(const std::vector<void*>& unattached_free_ram_ptrs,
                                     size_t expected_total_unique_ptrs) const {
        std::lock_guard<std::mutex> lk(staging_mu_);
        std::unordered_set<void*> seen;
        seen.reserve(expected_total_unique_ptrs);

        const size_t total_cells = static_cast<size_t>(num_layers_) * static_cast<size_t>(num_experts_);
        for (size_t i = 0u; i < total_cells; ++i) {
            void* p = expert_ptrs_[i].load(std::memory_order_acquire);
            if (p != nullptr) {
                if (!seen.insert(p).second) return false;  // Aliased expert pointer!
            }
        }
        size_t checked_out_count = 0u;
        for (size_t i = 0u; i < staging_slot_ptrs_.size(); ++i) {
            void* p = staging_slot_ptrs_[i];
            if (!p || !seen.insert(p).second) return false;  // Null or aliased staging pointer!
            if (staging_checked_out_[i]) ++checked_out_count;
        }
        if (checked_out_count + free_count_ != staging_slot_ptrs_.size()) return false;

        // Verify free ring has no duplicate or checked-out slot IDs
        std::unordered_set<int32_t> free_ids;
        for (size_t i = 0u; i < free_count_; ++i) {
            const int32_t sid = free_ring_[(ring_head_ + i) % free_ring_.size()];
            if (sid < 0 || static_cast<size_t>(sid) >= staging_slot_ptrs_.size()) return false;
            if (staging_checked_out_[static_cast<size_t>(sid)] != 0u) return false;
            if (!free_ids.insert(sid).second) return false;
        }

        for (void* p : unattached_free_ram_ptrs) {
            if (!p || !seen.insert(p).second) return false;  // Aliased free RAM buffer!
        }
        return seen.size() == expected_total_unique_ptrs;
    }

private:
    size_t index_of(uint32_t layer, uint16_t expert) const {
        return static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) +
               static_cast<size_t>(expert);
    }

    void validate_coords(uint32_t layer, uint16_t expert) const {
        if (layer >= num_layers_ || expert >= num_experts_) {
            throw std::out_of_range("SlotPointerTable: layer or expert out of range");
        }
    }

    bool is_checked_out_locked(int32_t slot_id) const {
        return slot_id >= 0 && static_cast<size_t>(slot_id) < staging_checked_out_.size() &&
               staging_checked_out_[static_cast<size_t>(slot_id)] == 1u;
    }

    bool return_staging_slot_locked(int32_t slot_id, void* replacement_ptr) {
        if (!is_checked_out_locked(slot_id)) return false;
        if (free_count_ >= free_ring_.size()) return false;
        if (replacement_ptr != nullptr) {
            staging_slot_ptrs_[static_cast<size_t>(slot_id)] = replacement_ptr;
        }
        staging_checked_out_[static_cast<size_t>(slot_id)] = 0u;
        free_ring_[ring_tail_]                             = slot_id;
        ring_tail_                                         = (ring_tail_ + 1u) % free_ring_.size();
        ++free_count_;
        return true;
    }

    uint32_t num_layers_;
    uint32_t num_experts_;
    uint32_t slot_bytes_;

    std::unique_ptr<std::atomic<void*>[]> expert_ptrs_;

    mutable std::mutex   staging_mu_;
    std::vector<void*>   staging_slot_ptrs_;
    std::vector<uint8_t> staging_checked_out_;
    std::vector<int32_t> free_ring_;
    size_t               ring_head_  = 0u;
    size_t               ring_tail_  = 0u;
    size_t               free_count_ = 0u;

    std::atomic<bool>     l2_coherency_proven_{false};
    std::atomic<uint64_t> copy_promotions_{0u};
    std::atomic<uint64_t> swap_promotions_{0u};
};

// ============================================================================
// Idea #14: Early CPU NVMe Submit Directly From comm_v5 c_dr RDMA CQE
// ============================================================================

struct CpuResidencyBitmap {
    static constexpr uint32_t kLayers = kNumMoeLayers;                  // 92
    static constexpr uint32_t kWords  = (kNumExperts + 63u) / 64u;      // 14 (14 * 64 = 896)

    static_assert(kLayers == 92u, "Expected 92 MoE layers");
    static_assert(kWords == 14u && kWords * 64u == kNumExperts, "Expected 14 x 64 = 896 bits/layer");

    std::atomic<uint64_t> bits[kLayers][kWords];

    CpuResidencyBitmap() { clear_all(); }

    void clear_all() {
        for (uint32_t l = 0u; l < kLayers; ++l) {
            clear_layer(l);
        }
    }

    void clear_layer(uint32_t layer) {
        if (layer >= kLayers) return;
        for (uint32_t w = 0u; w < kWords; ++w) {
            bits[layer][w].store(0ull, std::memory_order_release);
        }
    }

    void set_resident(uint32_t layer, uint16_t expert_id) {
        if (layer >= kLayers || expert_id >= kNumExperts) return;
        const uint32_t w = expert_id >> 6u;
        const uint64_t m = 1ull << (expert_id & 63u);
        bits[layer][w].fetch_or(m, std::memory_order_release);
    }

    void clear_resident(uint32_t layer, uint16_t expert_id) {
        if (layer >= kLayers || expert_id >= kNumExperts) return;
        const uint32_t w = expert_id >> 6u;
        const uint64_t m = 1ull << (expert_id & 63u);
        bits[layer][w].fetch_and(~m, std::memory_order_release);
    }

    bool is_resident(uint32_t layer, uint16_t expert_id) const {
        if (layer >= kLayers || expert_id >= kNumExperts) return false;
        const uint32_t w = expert_id >> 6u;
        const uint64_t m = 1ull << (expert_id & 63u);
        return (bits[layer][w].load(std::memory_order_acquire) & m) != 0ull;
    }

    // Apply a committed GPU directory batch: clear victims first, then set admitted experts.
    void apply_commit(uint32_t layer,
                      const std::vector<uint16_t>& admitted,
                      const std::vector<uint16_t>& evicted) {
        if (layer >= kLayers) return;
        for (uint16_t v : evicted) clear_resident(layer, v);
        for (uint16_t a : admitted) set_resident(layer, a);
    }

    void apply_directory_commit(uint32_t layer, const HybridExpertDirectory::Reservation& res) {
        if (layer >= kLayers) return;
        for (const auto& adm : res.pending_admissions) {
            if (adm.ram_slot == HybridExpertDirectory::kNotResident) continue;
            if (adm.victim_expert_id >= 0) {
                clear_resident(layer, static_cast<uint16_t>(adm.victim_expert_id));
            }
            set_resident(layer, adm.expert_id);
        }
    }

    void sync_from_directory(uint32_t layer, const HybridExpertDirectory& dir) {
        if (layer >= kLayers) return;
        for (uint32_t w = 0u; w < kWords; ++w) {
            uint64_t word = 0ull;
            for (uint32_t b = 0u; b < 64u; ++b) {
                const uint16_t e = static_cast<uint16_t>(w * 64u + b);
                if (dir.is_resident(e)) word |= (1ull << b);
            }
            bits[layer][w].store(word, std::memory_order_release);
        }
    }

    uint32_t popcount_layer(uint32_t layer) const {
        if (layer >= kLayers) return 0u;
        uint32_t cnt = 0u;
        for (uint32_t w = 0u; w < kWords; ++w) {
            uint64_t v = bits[layer][w].load(std::memory_order_acquire);
            cnt += static_cast<uint32_t>(__builtin_popcountll(v));
        }
        return cnt;
    }
};

struct EarlyHintEntry {
    uint16_t expert_id    = 0u;
    int32_t  staging_slot = -1;
    void*    staging_ptr  = nullptr;
    bool     read_ok      = false;
};

// Pure non-blocking CPU plan built on the comm_v5 RDMA CQE thread (never locks
// SlotPointerTable or NvmeIoEngine and never performs blocking I/O). Enqueue this
// lightweight plan to the dedicated NVMe proxy owner thread for dispatch.
struct EarlyHintPlan {
    uint64_t                                   batch_id  = 0u;
    uint32_t                                   layer_idx = 0u;
    uint32_t                                   num_rows  = 0u;
    std::vector<std::array<RouterCand, kTopK>> merged_topk;     // [num_rows][16]
    std::vector<uint16_t>                      unique_active;   // sorted unique U
    std::vector<uint16_t>                      predicted_cold;  // sorted unique U_cold
};

// Move-only RAII owner of early-staged NVMe slots. Automatically releases all
// unconsumed staging slots back to owner_ on scope exit, cancel, or exception
// so early speculative reads can NEVER leak staging slots!
struct EarlyHintBatch {
    uint64_t                                   batch_id  = 0u;
    uint32_t                                   layer_idx = 0u;
    uint32_t                                   num_rows  = 0u;
    std::vector<std::array<RouterCand, kTopK>> merged_topk;     // [num_rows][16]
    std::vector<uint16_t>                      unique_active;   // sorted unique U
    std::vector<uint16_t>                      predicted_cold;  // sorted unique U_cold
    std::vector<EarlyHintEntry>                staged;          // submitted NVMe staging reads
    bool                                       all_reads_ok = true;
    SlotPointerTable*                          owner_       = nullptr;

    EarlyHintBatch() = default;
    explicit EarlyHintBatch(SlotPointerTable* owner) : owner_(owner) {}

    ~EarlyHintBatch() { release_all_staged(); }

    EarlyHintBatch(const EarlyHintBatch&)            = delete;
    EarlyHintBatch& operator=(const EarlyHintBatch&) = delete;

    EarlyHintBatch(EarlyHintBatch&& other) noexcept
        : batch_id(other.batch_id),
          layer_idx(other.layer_idx),
          num_rows(other.num_rows),
          merged_topk(std::move(other.merged_topk)),
          unique_active(std::move(other.unique_active)),
          predicted_cold(std::move(other.predicted_cold)),
          staged(std::move(other.staged)),
          all_reads_ok(other.all_reads_ok),
          owner_(other.owner_) {
        other.owner_ = nullptr;
        other.staged.clear();
    }

    EarlyHintBatch& operator=(EarlyHintBatch&& other) noexcept {
        if (this != &other) {
            release_all_staged();
            batch_id       = other.batch_id;
            layer_idx      = other.layer_idx;
            num_rows       = other.num_rows;
            merged_topk    = std::move(other.merged_topk);
            unique_active  = std::move(other.unique_active);
            predicted_cold = std::move(other.predicted_cold);
            staged         = std::move(other.staged);
            all_reads_ok   = other.all_reads_ok;
            owner_         = other.owner_;
            other.owner_   = nullptr;
            other.staged.clear();
        }
        return *this;
    }

    void release_all_staged() noexcept {
        if (!owner_) return;
        for (auto& e : staged) {
            if (e.staging_slot >= 0) {
                (void)owner_->release_staging_slot(e.staging_slot);
                e.staging_slot = -1;
                e.staging_ptr  = nullptr;
                e.read_ok      = false;
            }
        }
    }
};

struct EarlyHintValidation {
    std::vector<EarlyHintEntry> matched_hits;      // Ownership transferred from EarlyHintBatch!
    std::vector<uint16_t>       missing_cold;      // Must still be read by GPU doorbell path
    std::vector<uint16_t>       stale_discarded;   // Fetched early, turned out hot on GPU (released)
};

class EarlyCdrSubmitter {
public:
    using ExpertOffsetFn = std::function<uint64_t(uint32_t layer_idx, uint16_t expert_id)>;

    EarlyCdrSubmitter(NvmeIoEngine* engine,
                      const CpuResidencyBitmap* bitmap,
                      SlotPointerTable* slot_table,
                      ExpertOffsetFn offset_fn,
                      uint32_t expert_bytes = kExpertAlignedBytesTp4,
                      ExpertReadMode read_mode = ExpertReadMode::kAutoMdts,
                      uint32_t max_cold_submit = kMaxColdPerLayer)
        : engine_(engine),
          bitmap_(bitmap),
          slot_table_(slot_table),
          offset_fn_(std::move(offset_fn)),
          expert_bytes_(expert_bytes),
          read_mode_(read_mode),
          max_cold_submit_(max_cold_submit) {}

    // Stage (a) — COMM THREAD (pure non-blocking CPU; NEVER blocks RDMA collectives!):
    //   1. Exact deterministic 4-rank Top-16 merge for each of M rows
    //   2. Deduplicates active experts U in sorted ascending order
    //   3. Filters U through lock-free CpuResidencyBitmap to get U_cold
    // Enqueue the returned EarlyHintPlan to the NVMe proxy thread.
    EarlyHintPlan build_early_hint_on_comm_thread(
        uint32_t layer_idx,
        const std::array<std::array<RouterCand, kTopK>, kWorldSize>* rows_c_dr,
        uint32_t num_rows) {
        if (layer_idx >= kNumMoeLayers) {
            throw std::out_of_range("EarlyCdrSubmitter: layer_idx out of range");
        }
        if (num_rows > 0u && !rows_c_dr) {
            throw std::invalid_argument("EarlyCdrSubmitter: null rows_c_dr");
        }

        EarlyHintPlan plan;
        plan.batch_id  = next_batch_id_.fetch_add(1u, std::memory_order_relaxed) + 1u;
        plan.layer_idx = layer_idx;
        plan.num_rows  = num_rows;
        plan.merged_topk.resize(num_rows);

        // 1 & 2. Exact 4-rank Top-16 merge per row + 896-bit dedup mask
        std::array<uint64_t, CpuResidencyBitmap::kWords> active_mask{};
        for (uint32_t m = 0u; m < num_rows; ++m) {
            plan.merged_topk[m] = merge_tp4_router_topk16(rows_c_dr[m]);
            for (uint32_t k = 0u; k < kTopK; ++k) {
                const uint32_t eid = plan.merged_topk[m][k].id;
                if (eid >= kNumExperts) {
                    throw std::out_of_range("EarlyCdrSubmitter: merged expert id >= kNumExperts");
                }
                active_mask[eid >> 6u] |= (1ull << (eid & 63u));
            }
        }

        // 3. Extract sorted unique U and filter via lock-free CpuResidencyBitmap -> U_cold
        for (uint32_t w = 0u; w < CpuResidencyBitmap::kWords; ++w) {
            uint64_t word = active_mask[w];
            while (word != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(word));
                const uint16_t eid = static_cast<uint16_t>(w * 64u + bit);
                plan.unique_active.push_back(eid);
                if (bitmap_ && !bitmap_->is_resident(layer_idx, eid)) {
                    plan.predicted_cold.push_back(eid);
                }
                word &= (word - 1ull);
            }
        }
        return plan;
    }

    EarlyHintPlan build_early_hint_on_comm_thread(
        uint32_t layer_idx,
        const std::vector<std::array<std::array<RouterCand, kTopK>, kWorldSize>>& rows_c_dr) {
        return build_early_hint_on_comm_thread(layer_idx, rows_c_dr.data(),
                                               static_cast<uint32_t>(rows_c_dr.size()));
    }

    // Stage (b) — NVME PROXY OWNER THREAD:
    // Acquires staging slots and dispatches one batched NVMe read for the queued plan.
    // Returns a move-only RAII EarlyHintBatch that auto-releases unconsumed slots on drop.
    EarlyHintBatch dispatch_early_hint_on_proxy(EarlyHintPlan plan) {
        EarlyHintBatch batch(slot_table_);
        batch.batch_id       = plan.batch_id;
        batch.layer_idx      = plan.layer_idx;
        batch.num_rows       = plan.num_rows;
        batch.merged_topk    = std::move(plan.merged_topk);
        batch.unique_active  = std::move(plan.unique_active);
        batch.predicted_cold = std::move(plan.predicted_cold);

        if (batch.predicted_cold.empty() || !engine_ || !slot_table_ || !offset_fn_) {
            return batch;
        }

        const uint32_t to_submit = std::min(
            static_cast<uint32_t>(batch.predicted_cold.size()), max_cold_submit_);
        const ExpertReadMode eff_mode = engine_->resolve_read_mode(to_submit, read_mode_);
        std::vector<NvmeReadRequest> ops;
        ops.reserve(static_cast<size_t>(to_submit) *
                    expected_ops_per_expert(expert_bytes_, eff_mode));
        batch.staged.reserve(to_submit);

        for (uint32_t i = 0u; i < to_submit; ++i) {
            const uint16_t eid = batch.predicted_cold[i];
            int32_t slot_id    = -1;
            void*   stg_ptr    = nullptr;
            if (!slot_table_->acquire_staging_slot(&slot_id, &stg_ptr)) {
                break;  // Staging ring full; GPU fallback handles the remainder
            }
            // Push BEFORE calling offset_fn_ / append_expert_read_ops so RAII releases
            // slot_id automatically if either throws!
            batch.staged.push_back(EarlyHintEntry{eid, slot_id, stg_ptr, false});
            const uint64_t foff = offset_fn_(batch.layer_idx, eid);
            append_expert_read_ops(ops, foff, stg_ptr, expert_bytes_, eff_mode);
        }

        if (ops.empty()) return batch;

        const bool ok      = engine_->read_batch(ops.data(), static_cast<uint32_t>(ops.size()));
        batch.all_reads_ok = ok;
        if (ok) {
            for (auto& e : batch.staged) e.read_ok = true;
        } else {
            // Release staging slots cleanly so I/O failure never leaks slots
            batch.release_all_staged();
        }
        return batch;
    }

    // SYNCHRONOUS SINGLE-THREAD TEST HELPER ONLY — NEVER call directly from comm_v5!
    // Production code MUST call build_early_hint_on_comm_thread() on the comm thread,
    // enqueue the plan, and execute dispatch_early_hint_on_proxy() on the NVMe proxy thread.
    EarlyHintBatch on_cdr_cqe_and_submit(
        uint32_t layer_idx,
        const std::array<std::array<RouterCand, kTopK>, kWorldSize>* rows_c_dr,
        uint32_t num_rows) {
        return dispatch_early_hint_on_proxy(
            build_early_hint_on_comm_thread(layer_idx, rows_c_dr, num_rows));
    }

    EarlyHintBatch on_cdr_cqe_and_submit(
        uint32_t layer_idx,
        const std::vector<std::array<std::array<RouterCand, kTopK>, kWorldSize>>& rows_c_dr) {
        return dispatch_early_hint_on_proxy(
            build_early_hint_on_comm_thread(layer_idx, rows_c_dr));
    }

    // GPU-side reconciliation upon arrival: matches early-staged experts against the
    // authoritative GPU cold list, transfers ownership of matched staging slots to
    // out.matched_hits (clearing them from `hint` so ~EarlyHintBatch() will not double-release),
    // identifies any missing cold reads, and releases stale speculative slots immediately.
    static EarlyHintValidation validate_against_gpu_cold(
        EarlyHintBatch& hint,
        const std::vector<uint16_t>& gpu_actual_cold,
        SlotPointerTable* slot_table = nullptr) {
        EarlyHintValidation out;
        SlotPointerTable*   tbl = slot_table ? slot_table : hint.owner_;

        std::array<uint64_t, CpuResidencyBitmap::kWords> actual_mask{};
        for (uint16_t eid : gpu_actual_cold) {
            if (eid < kNumExperts) actual_mask[eid >> 6u] |= (1ull << (eid & 63u));
        }

        std::array<uint64_t, CpuResidencyBitmap::kWords> matched_mask{};
        for (auto& entry : hint.staged) {
            const bool needed =
                (entry.expert_id < kNumExperts) &&
                ((actual_mask[entry.expert_id >> 6u] & (1ull << (entry.expert_id & 63u))) != 0ull);
            if (needed && entry.read_ok && entry.staging_slot >= 0) {
                out.matched_hits.push_back(entry);
                matched_mask[entry.expert_id >> 6u] |= (1ull << (entry.expert_id & 63u));
                // Ownership transferred to out.matched_hits; clear from hint so RAII won't release it
                entry.staging_slot = -1;
                entry.staging_ptr  = nullptr;
            } else {
                if (entry.staging_slot >= 0 && tbl) {
                    (void)tbl->release_staging_slot(entry.staging_slot);
                    entry.staging_slot = -1;
                    entry.staging_ptr  = nullptr;
                }
                if (!needed) out.stale_discarded.push_back(entry.expert_id);
            }
        }

        for (uint16_t eid : gpu_actual_cold) {
            if (eid >= kNumExperts) continue;
            const bool covered =
                (matched_mask[eid >> 6u] & (1ull << (eid & 63u))) != 0ull;
            if (!covered) out.missing_cold.push_back(eid);
        }
        return out;
    }

private:
    NvmeIoEngine*             engine_;
    const CpuResidencyBitmap* bitmap_;
    SlotPointerTable*         slot_table_;
    ExpertOffsetFn            offset_fn_;
    uint32_t                  expert_bytes_;
    ExpertReadMode            read_mode_;
    uint32_t                  max_cold_submit_;
    std::atomic<uint64_t>     next_batch_id_{0u};
};

// ============================================================================
// Idea #16: NVMe Anti-Sleep 10 ms Keepalive + Decode Write-Pause Gate + FIEMAP
// ============================================================================
// Real GB10 APST idle-wakeup measurements across Spark_01..Spark_04 (SAMSUNG
// MZALC4T0HBL1-00B07, power/control=auto, 2026-12-14) revealed a two-stage cliff:
//   -   5 ms idle ->   557 us
//   -  25 ms idle ->   875-1284 us (~1069 us midpoint, +500-950 us stage-1 cliff!)
//   - 120 ms idle -> 10033-10414 us (+10.0 ms stage-2 cliff!)
// Default keepalive is therefore tightened from 25 ms to 10 ms (8-10 ms window).

class NvmeKeepaliveGuard {
public:
    static constexpr uint32_t kDefaultKeepaliveIntervalMs = 10u;

    using ClockNsFn = std::function<int64_t()>;

    explicit NvmeKeepaliveGuard(uint32_t keepalive_interval_ms = kDefaultKeepaliveIntervalMs,
                                uint64_t keepalive_offset = 0u,
                                ClockNsFn clock_fn = nullptr)
        : interval_ns_(static_cast<int64_t>(keepalive_interval_ms) * 1000000ll),
          keepalive_offset_(keepalive_offset),
          using_custom_clock_(static_cast<bool>(clock_fn)),
          clock_fn_(clock_fn ? std::move(clock_fn) : ClockNsFn(detail::steady_now_ns)) {
        if ((keepalive_offset_ % kOdirectAlign) != 0u) {
            throw std::invalid_argument("NvmeKeepaliveGuard: keepalive_offset must be 4 KiB aligned");
        }
        void* buf = nullptr;
        if (::posix_memalign(&buf, kOdirectAlign, kOdirectAlign) != 0 || !buf) {
            throw std::bad_alloc();
        }
        std::memset(buf, 0, kOdirectAlign);
        scratch_buf_ = buf;
    }

    ~NvmeKeepaliveGuard() {
        if (scratch_buf_) {
            std::free(scratch_buf_);
            scratch_buf_ = nullptr;
        }
    }

    NvmeKeepaliveGuard(const NvmeKeepaliveGuard&)            = delete;
    NvmeKeepaliveGuard& operator=(const NvmeKeepaliveGuard&) = delete;

    struct RequestScope {
        explicit RequestScope(NvmeKeepaliveGuard& g) : guard_(g) { guard_.begin_request(); }
        ~RequestScope() { guard_.end_request(); }
        RequestScope(const RequestScope&)            = delete;
        RequestScope& operator=(const RequestScope&) = delete;

    private:
        NvmeKeepaliveGuard& guard_;
    };

    void begin_request() {
        const uint32_t prev = active_requests_.fetch_add(1u, std::memory_order_acq_rel);
        if (prev == 0u && last_activity_ns_.load(std::memory_order_acquire) == 0) {
            last_activity_ns_.store(clock_fn_(), std::memory_order_release);
        }
    }

    void end_request() {
        uint32_t cur = active_requests_.load(std::memory_order_acquire);
        while (cur > 0u &&
               !active_requests_.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {
        }
    }

    uint32_t active_requests() const { return active_requests_.load(std::memory_order_acquire); }

    void record_io_activity() { last_activity_ns_.store(clock_fn_(), std::memory_order_release); }

    uint32_t keepalive_interval_ms() const {
        return static_cast<uint32_t>(interval_ns_ / 1000000ll);
    }

    uint64_t keepalive_fires() const { return keepalive_fires_.load(std::memory_order_acquire); }

    int64_t elapsed_since_last_io_ns(const NvmeIoEngine* engine = nullptr) const {
        int64_t last = last_activity_ns_.load(std::memory_order_acquire);
        if (engine && !using_custom_clock_) {
            last = std::max(last, engine->last_io_steady_ns());
        }
        if (last == 0) return 0;
        const int64_t now = clock_fn_();
        return (now > last) ? (now - last) : 0;
    }

    // Fires a tiny 4 KiB keepalive read if a request is active AND elapsed >= interval_ms.
    // Returns true iff a keepalive read was actually issued and succeeded.
    bool maybe_fire_keepalive(NvmeIoEngine& engine) {
        if (active_requests_.load(std::memory_order_acquire) == 0u) return false;
        const int64_t now  = clock_fn_();
        int64_t       last = last_activity_ns_.load(std::memory_order_acquire);
        if (!using_custom_clock_) {
            last = std::max(last, engine.last_io_steady_ns());
        }
        if (last == 0) {
            last_activity_ns_.store(now, std::memory_order_release);
            return false;
        }
        if (now - last < interval_ns_) return false;

        NvmeReadRequest req{keepalive_offset_, scratch_buf_, kOdirectAlign};
        const bool ok = engine.read_batch(&req, 1u);
        if (ok) {
            last_activity_ns_.store(clock_fn_(), std::memory_order_release);
            keepalive_fires_.fetch_add(1u, std::memory_order_release);
        }
        return ok;
    }

private:
    int64_t               interval_ns_;
    uint64_t              keepalive_offset_;
    bool                  using_custom_clock_;
    ClockNsFn             clock_fn_;
    void*                 scratch_buf_ = nullptr;
    std::atomic<uint32_t> active_requests_{0u};
    std::atomic<int64_t>  last_activity_ns_{0};
    std::atomic<uint64_t> keepalive_fires_{0u};
};

// Atomic active-decode gate pausing background prefix-cache writes (nvme_cache_v8)
// while latency-sensitive decode steps are executing.
class DecodeWritePauseGate {
public:
    struct DecodeScope {
        explicit DecodeScope(DecodeWritePauseGate& g) : gate_(g) { gate_.enter_decode(); }
        ~DecodeScope() { gate_.exit_decode(); }
        DecodeScope(const DecodeScope&)            = delete;
        DecodeScope& operator=(const DecodeScope&) = delete;

    private:
        DecodeWritePauseGate& gate_;
    };

    void enter_decode() {
        active_decodes_.fetch_add(1u, std::memory_order_acq_rel);
        total_decode_entries_.fetch_add(1u, std::memory_order_relaxed);
    }

    void exit_decode() {
        uint32_t cur = active_decodes_.load(std::memory_order_acquire);
        while (cur > 0u &&
               !active_decodes_.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {
        }
        if (cur == 1u) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }

    bool writes_allowed() const {
        return !shutdown_.load(std::memory_order_acquire) &&
               active_decodes_.load(std::memory_order_acquire) == 0u;
    }

    uint32_t active_decodes() const { return active_decodes_.load(std::memory_order_acquire); }
    uint64_t total_decode_entries() const {
        return total_decode_entries_.load(std::memory_order_relaxed);
    }
    uint64_t paused_waits() const { return paused_waits_.load(std::memory_order_relaxed); }

    // Blocks a background writer until active_decodes() == 0 (or timeout / shutdown).
    // Returns true if writes are permitted now; false on timeout or shutdown.
    bool wait_until_writes_allowed(uint32_t timeout_ms) {
        if (writes_allowed()) return true;
        if (shutdown_.load(std::memory_order_acquire)) return false;

        paused_waits_.fetch_add(1u, std::memory_order_relaxed);
        std::unique_lock<std::mutex> lk(mu_);
        const bool ready = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [this]() {
            return shutdown_.load(std::memory_order_acquire) ||
                   active_decodes_.load(std::memory_order_acquire) == 0u;
        });
        return ready && !shutdown_.load(std::memory_order_acquire) &&
               active_decodes_.load(std::memory_order_acquire) == 0u;
    }

    void shutdown() {
        shutdown_.store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    }

private:
    std::atomic<uint32_t>   active_decodes_{0u};
    std::atomic<bool>       shutdown_{false};
    std::atomic<uint64_t>   total_decode_entries_{0u};
    std::atomic<uint64_t>   paused_waits_{0u};
    std::mutex              mu_;
    std::condition_variable cv_;
};

// Idea #16: FIEMAP physical-discontinuity check at boot to detect fragmented TP4 packs.
// Ext4 caps individual fiemap_extent entries at 128 MiB (32,768 x 4 KiB blocks), so a
// completely contiguous 500 GiB pack has ~4,000 raw extents but 0 physical discontinuities
// (1 contiguous physical run). We count physical discontinuities where:
//   prev.fe_physical + prev.fe_length != cur.fe_physical
// (or a logical hole prev.fe_logical + prev.fe_length != cur.fe_logical).

struct FileExtentSpan {
    uint64_t logical  = 0u;
    uint64_t physical = 0u;
    uint64_t length   = 0u;
};

inline int64_t count_physical_discontinuities(const FileExtentSpan* extents, size_t count) {
    if (!extents || count <= 1u) return 0;
    int64_t discontinuities = 0;
    for (size_t i = 1u; i < count; ++i) {
        const auto& prev            = extents[i - 1u];
        const auto& cur             = extents[i];
        const bool  phys_contiguous = (prev.physical + prev.length == cur.physical);
        const bool  log_contiguous  = (prev.logical + prev.length == cur.logical);
        if (!phys_contiguous || !log_contiguous) {
            ++discontinuities;
        }
    }
    return discontinuities;
}

inline int64_t count_physical_discontinuities(const std::vector<FileExtentSpan>& extents) {
    return count_physical_discontinuities(extents.data(), extents.size());
}

// Returns number of contiguous physical runs: 0 for empty, 1 + discontinuities otherwise.
inline int64_t count_physical_runs(const FileExtentSpan* extents, size_t count) {
    if (!extents || count == 0u) return 0;
    return 1 + count_physical_discontinuities(extents, count);
}

inline int64_t count_physical_runs(const std::vector<FileExtentSpan>& extents) {
    return count_physical_runs(extents.data(), extents.size());
}

inline bool is_extent_list_fragmented(const std::vector<FileExtentSpan>& extents,
                                      int64_t max_allowed_physical_runs = 4) {
    const int64_t runs = count_physical_runs(extents);
    return runs > max_allowed_physical_runs;
}

// On Linux, queries FS_IOC_FIEMAP across the entire file and returns the number of
// contiguous physical runs (1 + physical discontinuities, >= 0), or -1 on error.
// On macOS, validates fd via fstat and returns 1 (or 0 if empty) as a portable fallback.
inline int64_t check_file_extent_count(int fd) {
    if (fd < 0) return -1;
    struct stat st{};
    if (::fstat(fd, &st) != 0) return -1;
    if (st.st_size == 0) return 0;
#if defined(__linux__)
    constexpr uint32_t kBatchExtents = 64u;
    const size_t       buf_bytes     = sizeof(struct fiemap) + kBatchExtents * sizeof(struct fiemap_extent);
    std::vector<uint64_t> aligned_storage((buf_bytes + sizeof(uint64_t) - 1u) / sizeof(uint64_t), 0u);
    auto* fm = reinterpret_cast<struct fiemap*>(aligned_storage.data());

    uint64_t       next_start    = 0u;
    int64_t        physical_runs = 0;
    bool           has_prev      = false;
    FileExtentSpan prev{};
    bool           done          = false;
    while (!done) {
        std::memset(fm, 0, buf_bytes);
        fm->fm_start        = next_start;
        fm->fm_length       = FIEMAP_MAX_OFFSET - next_start;
        fm->fm_flags        = FIEMAP_FLAG_SYNC;
        fm->fm_extent_count = kBatchExtents;
        if (::ioctl(fd, FS_IOC_FIEMAP, fm) < 0) {
            return -1;
        }
        if (fm->fm_mapped_extents == 0u) break;
        for (uint32_t i = 0u; i < fm->fm_mapped_extents; ++i) {
            const auto& e = fm->fm_extents[i];
            if (!has_prev) {
                physical_runs = 1;
                has_prev      = true;
            } else {
                const bool phys_contiguous = (prev.physical + prev.length == e.fe_physical);
                const bool log_contiguous  = (prev.logical + prev.length == e.fe_logical);
                if (!phys_contiguous || !log_contiguous) {
                    ++physical_runs;
                }
            }
            prev = FileExtentSpan{e.fe_logical, e.fe_physical, e.fe_length};
        }
        const auto& last = fm->fm_extents[fm->fm_mapped_extents - 1u];
        if ((last.fe_flags & FIEMAP_EXTENT_LAST) != 0u) {
            done = true;
        } else {
            const uint64_t advance = last.fe_logical + last.fe_length;
            if (advance <= next_start) break;  // Guard against degenerate filesystem loop
            next_start = advance;
        }
    }
    return physical_runs;
#else
    return 1;
#endif
}

inline bool is_pack_fragmented(int fd, int64_t max_allowed_physical_runs = 4) {
    const int64_t runs = check_file_extent_count(fd);
    return runs < 0 || runs > max_allowed_physical_runs;
}

}  // namespace kimi_tp4
