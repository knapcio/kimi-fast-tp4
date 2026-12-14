#pragma once
// tp4_streaming_runtime.hpp — Native GB10 4-Spark TP4 NVMe Expert Streaming Runtime
//
// Zero external dependencies (raw Linux kernel io_uring syscalls + CUDA Driver VMM HOST_NUMA):
//   - 92 per-layer split HOST_NUMA VMM slabs (512 + rem <= 760 MiB < 1 GiB each, buf_index = 2*l, 2*l+1)
//     registered via IORING_REGISTER_BUFFERS with nonuniform per-layer capacity (Wave 10A)
//   - Double-buffered 2x64-slot HOST_NUMA VMM prefill scratch slabs (buf_index = 184, 185) outside decode LRU
//   - Optional 8-slot HOST_NUMA VMM probation cache (buf_index = 186) when KIMI_TP4_LOOKAHEAD > 0
//   - Direct-to-VMM O_DIRECT IORING_OP_READ_FIXED (zero staging copy, zero cudaMemcpy!)
//   - Calibrated GB10 NVMe striping: 12x128 KiB for k=1, 6x256 KiB for k=2, 1x1520 KiB for k>=3
//   - Registered fixed file (IORING_REGISTER_FILES) + bounded userspace CQ polling (8 ms -> GETEVENTS fallback)
//   - Optional zero-overhead online expert-frequency counter & KTP4HOT1 hotset exporter (KIMI_TP4_DUMP_HOTSET)
//   - Dedicated background APST keepalive thread (7 ms threshold, own O_DIRECT fd)
//   - Boot integrity hardening: exact bounds + 92x 4 KiB on-disk KMOECS01 sign-tail verification
//   - In-graph async NVMe proxy thread + HOST_NUMA doorbell for full CUDA Graph decode capture
//   - Deterministic lockstep LRU directory (identical evictions across all 4 TP4 ranks!)

#include "../include/kimi_fast.h"
#include "../include/kimi_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../include/kimi_moe_decode_wht.h"
#include "../include/tp4/tp4_pack_format.h"
#include "tp4_ingraph_kernels.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kimi {

namespace tp4_rt_detail {

static constexpr uint32_t kNumMoeLayers        = 92u;
static constexpr uint32_t kNumExperts          = 896u;
static constexpr uint64_t kExpertBytes         = 1556480ull;  // 1520 KiB (4 KiB O_DIRECT aligned)
static constexpr uint64_t kSlotStride          = kExpertBytes;
static constexpr uint32_t kSlabSplitSlots      = 512u;        // 512 * 1,556,480 = 796,917,760 B < 1 GiB io_uring limit
static constexpr uint32_t kLayerSlabBufCount   = 2u * kNumMoeLayers;  // 184 fixed buffer slots (2*l, 2*l+1)
static constexpr uint64_t kMdtsStripe          = 131072ull;   // 128 KiB (matches GB10 max_hw_sectors_kb=128)
static constexpr uint64_t kMdtsStripe2         = 262144ull;   // 256 KiB (6x256 KiB/miss for k=2 -> 12 SQEs)
static constexpr uint32_t kSignTailBytes       = 4096u;
static constexpr uint32_t kRingEntries         = 128u;
static constexpr uint32_t kPrefillScratchSlots = 108u;        // 108 * 1,556,480 B = 160.3 MiB <= 1 GiB (2 banks)
static constexpr uint32_t kPrefillScratchBanks = 2u;          // Double-buffered async prefill DMA (A/B)
static_assert(kPrefillScratchSlots <= kRingEntries, "Prefill scratch slots must fit single io_uring submission");
static_assert(uint64_t(kPrefillScratchSlots) * kExpertBytes <= (1ull << 30), "Prefill scratch bank must fit <= 1 GiB IORING_REGISTER_BUFFERS limit");
static constexpr uint16_t kPrefillBufIdxBase   = static_cast<uint16_t>(kLayerSlabBufCount);  // 184, 185
static constexpr uint32_t kProbationSlots      = 8u;          // 8 * 1520 KiB = 12.0 MiB VMM probation RAM cache
static constexpr uint16_t kProbationBufIdx     = static_cast<uint16_t>(kLayerSlabBufCount + kPrefillScratchBanks);  // 186
static constexpr uint32_t kCalibratedBaseCap   = 680u;
static constexpr uint32_t kDefaultNonunifPin   = 200u;

static_assert(uint64_t(kSlabSplitSlots) * kExpertBytes < (1ull << 30),
              "slab0 must stay strictly below 1 GiB io_uring registered-buffer limit");
static_assert(uint64_t(kNumExperts - kSlabSplitSlots) * kExpertBytes < (1ull << 30),
              "slab1 must stay strictly below 1 GiB io_uring registered-buffer limit");

// Wave 10A built-in calibrated 92-layer demand curve (min_cap=512, max_cap=855, avg=680, sum=62,560)
static constexpr uint16_t kCalibratedLayerCaps680[kNumMoeLayers] = {
    855, 837, 703, 674, 793, 844, 768, 805, 746, 802, 820, 554, 816, 794, 778, 784,
    782, 749, 734, 778, 822, 790, 742, 820, 828, 798, 798, 819, 726, 762, 782, 797,
    816, 774, 772, 785, 674, 643, 706, 726, 734, 599, 626, 620, 568, 512, 556, 682,
    574, 588, 603, 586, 512, 512, 512, 512, 512, 512, 526, 622, 716, 715, 737, 659,
    666, 694, 592, 675, 669, 695, 706, 630, 515, 600, 670, 552, 561, 602, 614, 662,
    576, 682, 647, 596, 586, 574, 596, 551, 636, 582, 642, 698
};

static inline void compute_layer_caps(uint32_t avg_cap,
                                      bool nonuniform,
                                      std::array<uint32_t, kNumMoeLayers>& out_caps,
                                      uint32_t& out_min_cap,
                                      uint32_t& out_max_cap) {
    const uint32_t clamped_avg = std::min<uint32_t>(std::max<uint32_t>(avg_cap, 1u), kNumExperts);
    if (!nonuniform) {
        out_caps.fill(clamped_avg);
        out_min_cap = clamped_avg;
        out_max_cap = clamped_avg;
        return;
    }

    const int32_t min_floor = static_cast<int32_t>((clamped_avg >= kSlabSplitSlots) ? kSlabSplitSlots : clamped_avg);
    const int32_t max_ceil  = static_cast<int32_t>(kNumExperts);
    const int32_t shift     = static_cast<int32_t>(clamped_avg) - static_cast<int32_t>(kCalibratedBaseCap);

    int64_t sum = 0;
    for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
        int32_t v = static_cast<int32_t>(kCalibratedLayerCaps680[l]) + shift;
        if (v < min_floor) v = min_floor;
        if (v > max_ceil)  v = max_ceil;
        out_caps[l] = static_cast<uint32_t>(v);
        sum += v;
    }

    const int64_t target = int64_t(kNumMoeLayers) * int64_t(clamped_avg);
    int64_t rem = target - sum;
    if (rem != 0) {
        std::array<uint32_t, kNumMoeLayers> prio{};
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) prio[l] = l;
        if (rem > 0) {
            std::sort(prio.begin(), prio.end(), [](uint32_t a, uint32_t b) {
                if (kCalibratedLayerCaps680[a] != kCalibratedLayerCaps680[b]) {
                    return kCalibratedLayerCaps680[a] > kCalibratedLayerCaps680[b];
                }
                return a < b;
            });
            while (rem > 0) {
                bool progressed = false;
                for (uint32_t l : prio) {
                    if (rem == 0) break;
                    if (out_caps[l] < static_cast<uint32_t>(max_ceil)) {
                        out_caps[l]++;
                        rem--;
                        progressed = true;
                    }
                }
                if (!progressed) break;
            }
        } else {
            std::sort(prio.begin(), prio.end(), [](uint32_t a, uint32_t b) {
                if (kCalibratedLayerCaps680[a] != kCalibratedLayerCaps680[b]) {
                    return kCalibratedLayerCaps680[a] < kCalibratedLayerCaps680[b];
                }
                return a < b;
            });
            while (rem < 0) {
                bool progressed = false;
                for (uint32_t l : prio) {
                    if (rem == 0) break;
                    if (out_caps[l] > static_cast<uint32_t>(min_floor)) {
                        out_caps[l]--;
                        rem++;
                        progressed = true;
                    }
                }
                if (!progressed) break;
            }
        }
    }

    uint32_t mn = kNumExperts;
    uint32_t mx = 0u;
    for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
        if (out_caps[l] < mn) mn = out_caps[l];
        if (out_caps[l] > mx) mx = out_caps[l];
    }
    out_min_cap = mn;
    out_max_cap = mx;
}

static inline void compute_layer_pins(const std::array<uint32_t, kNumMoeLayers>& layer_caps,
                                      uint32_t avg_cap,
                                      bool nonuniform,
                                      bool has_explicit_pin,
                                      uint32_t explicit_pin_req,
                                      std::array<uint32_t, kNumMoeLayers>& out_pins,
                                      uint32_t& out_min_pin,
                                      uint32_t& out_max_pin) {
    uint32_t pin_req = 0u;
    if (has_explicit_pin) {
        pin_req = explicit_pin_req;
    } else if (nonuniform) {
        pin_req = kDefaultNonunifPin;
    } else {
        pin_req = (avg_cap > 64u) ? std::min<uint32_t>(avg_cap - 48u, (avg_cap * 85u) / 100u) : 0u;
    }

    uint32_t mn = kNumExperts;
    uint32_t mx = 0u;
    for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
        const uint32_t max_safe = (layer_caps[l] > 32u) ? (layer_caps[l] - 32u) : 0u;
        const uint32_t p = std::min<uint32_t>(pin_req, max_safe);
        out_pins[l] = p;
        if (p < mn) mn = p;
        if (p > mx) mx = p;
    }
    out_min_pin = mn;
    out_max_pin = mx;
}

static inline uint64_t compute_residency_digest(
    uint32_t avg_cap,
    uint32_t pin,
    bool nonuniform,
    const std::array<uint32_t, kNumMoeLayers>& layer_caps,
    const std::array<uint32_t, kNumMoeLayers>& layer_pins,
    uint64_t boot_meta_xxh64,
    const std::vector<std::array<uint16_t, kNumExperts>>& order) {
    constexpr uint64_t kFnvPrime = 1099511628211ull;
    uint64_t ch = 14695981039346656037ull ^ (uint64_t(avg_cap) << 32) ^ uint64_t(pin) ^ boot_meta_xxh64;
    ch ^= (nonuniform ? 1ull : 0ull);
    ch *= kFnvPrime;
    for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
        ch ^= uint64_t(layer_caps[l]);
        ch *= kFnvPrime;
        ch ^= uint64_t(layer_pins[l]);
        ch *= kFnvPrime;
        const uint32_t lcap = std::min<uint32_t>(layer_caps[l], kNumExperts);
        for (uint32_t s = 0u; s < lcap; s++) {
            ch ^= uint64_t(order[l][s]);
            ch *= kFnvPrime;
        }
    }
    return ch;
}

static constexpr uint32_t slot_buf_index_for(uint32_t l, uint32_t s) {
    return (s < kSlabSplitSlots) ? (2u * l) : (2u * l + 1u);
}

static inline uint8_t* slot_ptr_from_bases(uint8_t* slab0_base, uint8_t* slab1_base, uint32_t s) {
    return (s < kSlabSplitSlots)
               ? (slab0_base + size_t(s) * kSlotStride)
               : (slab1_base + size_t(s - kSlabSplitSlots) * kSlotStride);
}

struct ProbationSlot {
    uint32_t layer_idx = 0xFFFFFFFFu;
    uint32_t eid       = 0xFFFFFFFFu;
    uint64_t tick      = 0ull;
    bool     valid     = false;
};
static constexpr uint64_t kHotsetMagic         = 0x31544F483450544Bull;  // "KTP4HOT1"
static constexpr uint64_t kApstKeepaliveNs     = 7000000ull;             // 7 ms (< 25 ms APST cliff)
static constexpr uint64_t kProxySpinBudgetNs   = 2000000ull;             // Spin 2 ms before 50 us idle sleep
static constexpr uint64_t kCqSpinBudgetNs      = 8000000ull;             // 8 ms bounded CQ spin before GETEVENTS fallback
static constexpr uint64_t kAsyncCqSpinBudgetNs = 2000000ull;             // 2 ms bounded CQ spin for async prefill wait

static inline uint64_t steady_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

static inline void cpu_relax() {
#if defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

struct VmmHostSlab {
    void*    ptr         = nullptr;
    size_t   bytes       = 0;
    size_t   alloc_bytes = 0;
    CUmemGenericAllocationHandle handle = 0;

    bool alloc(size_t req_bytes) {
        free();
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int numa_id = -1;
        cuDeviceGetAttribute(&numa_id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev);
        if (numa_id < 0) numa_id = 0;

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        prop.location.id = numa_id;

        size_t gran = 0;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            gran = 2ull << 20;
        }
        size_t aligned = (req_bytes + gran - 1ull) & ~(gran - 1ull);

        CUdeviceptr dptr = 0;
        if (cuMemAddressReserve(&dptr, aligned, gran, 0, 0) != CUDA_SUCCESS) return false;
        if (cuMemCreate(&handle, aligned, &prop, 0) != CUDA_SUCCESS) {
            cuMemAddressFree(dptr, aligned);
            handle = 0;
            return false;
        }
        if (cuMemMap(dptr, aligned, 0, handle, 0) != CUDA_SUCCESS) {
            cuMemRelease(handle);
            cuMemAddressFree(dptr, aligned);
            handle = 0;
            return false;
        }
        CUmemAccessDesc access[2]{};
        access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[0].location.id   = dev;
        access[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        access[1].location.id   = numa_id;
        access[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(dptr, aligned, access, 2) != CUDA_SUCCESS) {
            cuMemUnmap(dptr, aligned);
            cuMemRelease(handle);
            cuMemAddressFree(dptr, aligned);
            handle = 0;
            return false;
        }
        ptr = reinterpret_cast<void*>(dptr);
        bytes = req_bytes;
        alloc_bytes = aligned;
        return true;
    }

    void free() {
        if (ptr) {
            CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
            cuMemUnmap(dptr, alloc_bytes);
            if (handle) cuMemRelease(handle);
            cuMemAddressFree(dptr, alloc_bytes);
            ptr = nullptr;
            bytes = 0;
            alloc_bytes = 0;
            handle = 0;
        }
    }
    ~VmmHostSlab() { free(); }
};

class RawUring {
public:
    RawUring() = default;
    ~RawUring() { close_ring(); }
    RawUring(const RawUring&) = delete;
    RawUring& operator=(const RawUring&) = delete;

    bool init(uint32_t entries, const std::vector<struct iovec>& bufs, int fixed_fd = -1) {
        close_ring();
        // Keep flags=0 (100% cross-thread safe across main/prefill & proxy threads; verified faster than
        // SINGLE_ISSUER|DEFER_TASKRUN, COOP_TASKRUN, and SQPOLL on GB10 kernel 6.17 when paired with
        // IORING_REGISTER_FILES + bounded userspace CQ polling).
        struct io_uring_params p{};
        fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        if (fd_ < 0) return false;

        sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz_ = p.cq_off.cqes  + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz_ > sq_sz_) sq_sz_ = cq_sz_;
            cq_sz_ = sq_sz_;
        }
        sq_ptr_ = ::mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) { sq_ptr_ = nullptr; close_ring(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = ::mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) { cq_ptr_ = nullptr; close_ring(); return false; }
        }
        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = static_cast<struct io_uring_sqe*>(
            ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) { sqes_ = nullptr; close_ring(); return false; }

        auto* sb = static_cast<uint8_t*>(sq_ptr_);
        auto* cb = static_cast<uint8_t*>(cq_ptr_);
        sq_head_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask_  = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask_  = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes_     = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        if (!bufs.empty()) {
            long rc = ::syscall(__NR_io_uring_register, fd_, IORING_REGISTER_BUFFERS,
                                bufs.data(), static_cast<unsigned int>(bufs.size()));
            if (rc < 0) {
                std::fprintf(stderr, "[tp4_rt] IORING_REGISTER_BUFFERS (%zu slabs) failed: %s\n",
                             bufs.size(), std::strerror(errno));
                close_ring();
                return false;
            }
            registered_bufs_ = true;
        }
        if (fixed_fd >= 0) {
            int fds[1] = {fixed_fd};
            if (::syscall(__NR_io_uring_register, fd_, IORING_REGISTER_FILES, fds, 1) == 0) {
                registered_files_ = true;
                registered_fd_    = fixed_fd;
            }
        }
        return true;
    }

    void close_ring() {
        if (fd_ >= 0 && registered_files_) {
            ::syscall(__NR_io_uring_register, fd_, IORING_UNREGISTER_FILES, nullptr, 0);
            registered_files_ = false;
            registered_fd_    = -1;
        }
        if (fd_ >= 0 && registered_bufs_) {
            ::syscall(__NR_io_uring_register, fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
            registered_bufs_ = false;
        }
        if (sqes_) { ::munmap(sqes_, sqes_sz_); sqes_ = nullptr; }
        if (cq_ptr_ && cq_ptr_ != sq_ptr_) { ::munmap(cq_ptr_, cq_sz_); }
        if (sq_ptr_) { ::munmap(sq_ptr_, sq_sz_); }
        sq_ptr_ = cq_ptr_ = nullptr;
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

    struct ReadReq {
        void*    dst;
        uint32_t len;
        uint64_t file_off;
        uint16_t buf_index;
    };

    bool submit_and_wait(int data_fd, const ReadReq* reqs, uint32_t count, bool spin_cq = true) {
        if (count == 0u) return true;
        if (fd_ < 0 || !sqes_ || !sq_ptr_ || !cq_ptr_) return false;
        const bool use_fixed = registered_files_ && (data_fd == registered_fd_);
        const uint32_t smask = *sq_mask_;
        uint32_t tail = *sq_tail_;
        for (uint32_t i = 0u; i < count; i++) {
            uint32_t idx = tail & smask;
            struct io_uring_sqe& sqe = sqes_[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode    = IORING_OP_READ_FIXED;
            sqe.flags     = use_fixed ? IOSQE_FIXED_FILE : 0;
            sqe.fd        = use_fixed ? 0 : data_fd;
            sqe.off       = reqs[i].file_off;
            sqe.addr      = reinterpret_cast<uint64_t>(reqs[i].dst);
            sqe.len       = reqs[i].len;
            sqe.buf_index = reqs[i].buf_index;
            sqe.user_data = static_cast<uint64_t>(reqs[i].len);
            sq_array_[idx] = idx;
            tail++;
        }
        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

        uint32_t remaining = count;
        uint32_t to_submit = count;
        bool ok = true;

        if (spin_cq) {
            while (to_submit > 0u) {
                long rc = ::syscall(__NR_io_uring_enter, fd_, to_submit, 0, 0, nullptr, 0);
                if (rc < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                to_submit = (static_cast<uint32_t>(rc) >= to_submit) ? 0u : (to_submit - static_cast<uint32_t>(rc));
            }
            const uint64_t spin_t0 = steady_now_ns();
            uint32_t spin_iters = 0u;
            while (remaining > 0u) {
                uint32_t head = *cq_head_;
                const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                const uint32_t cmask = *cq_mask_;
                while (head != ctail && remaining > 0u) {
                    const struct io_uring_cqe& cqe = cqes_[head & cmask];
                    if (cqe.res < 0 || static_cast<uint64_t>(cqe.res) != cqe.user_data) {
                        ok = false;
                    }
                    head++;
                    remaining--;
                }
                __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                if (remaining == 0u) return ok;
                if ((++spin_iters & 63u) == 0u && (steady_now_ns() - spin_t0) >= kCqSpinBudgetNs) break;
                cpu_relax();
            }
        }

        while (remaining > 0u) {
            long rc = ::syscall(__NR_io_uring_enter, fd_, to_submit, remaining,
                                IORING_ENTER_GETEVENTS, nullptr, 0);
            if (rc < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            to_submit = (static_cast<uint32_t>(rc) >= to_submit) ? 0u : (to_submit - static_cast<uint32_t>(rc));

            uint32_t head = *cq_head_;
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            const uint32_t cmask = *cq_mask_;
            while (head != ctail && remaining > 0u) {
                const struct io_uring_cqe& cqe = cqes_[head & cmask];
                if (cqe.res < 0 || static_cast<uint64_t>(cqe.res) != cqe.user_data) {
                    ok = false;
                }
                head++;
                remaining--;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
        return ok;
    }

    // Split-phase async submission for double-buffered prefill NVMe DMA (count <= kRingEntries).
    bool submit_async(int data_fd, const ReadReq* reqs, uint32_t count) {
        if (count == 0u) return true;
        if (fd_ < 0 || !sqes_ || !sq_ptr_) return false;
        const bool use_fixed = registered_files_ && (data_fd == registered_fd_);
        const uint32_t smask = *sq_mask_;
        uint32_t tail = *sq_tail_;
        for (uint32_t i = 0u; i < count; i++) {
            uint32_t idx = tail & smask;
            struct io_uring_sqe& sqe = sqes_[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode    = IORING_OP_READ_FIXED;
            sqe.flags     = use_fixed ? IOSQE_FIXED_FILE : 0;
            sqe.fd        = use_fixed ? 0 : data_fd;
            sqe.off       = reqs[i].file_off;
            sqe.addr      = reinterpret_cast<uint64_t>(reqs[i].dst);
            sqe.len       = reqs[i].len;
            sqe.buf_index = reqs[i].buf_index;
            sqe.user_data = static_cast<uint64_t>(reqs[i].len);
            sq_array_[idx] = idx;
            tail++;
        }
        __atomic_store_n(sq_tail_, tail, __ATOMIC_RELEASE);

        uint32_t to_submit = count;
        while (to_submit > 0u) {
            long rc = ::syscall(__NR_io_uring_enter, fd_, to_submit, 0, 0, nullptr, 0);
            if (rc < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            to_submit = (static_cast<uint32_t>(rc) >= to_submit) ? 0u : (to_submit - static_cast<uint32_t>(rc));
        }
        return true;
    }

    // Reap `count` CQEs previously submitted by submit_async (short bounded spin -> GETEVENTS fallback).
    bool wait_async(uint32_t count, bool spin_cq = true) {
        if (count == 0u) return true;
        if (fd_ < 0 || !cq_ptr_) return false;
        uint32_t remaining = count;
        bool ok = true;
        if (spin_cq) {
            const uint64_t spin_t0 = steady_now_ns();
            uint32_t spin_iters = 0u;
            while (remaining > 0u) {
                uint32_t head = *cq_head_;
                const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                const uint32_t cmask = *cq_mask_;
                while (head != ctail && remaining > 0u) {
                    const struct io_uring_cqe& cqe = cqes_[head & cmask];
                    if (cqe.res < 0 || static_cast<uint64_t>(cqe.res) != cqe.user_data) {
                        ok = false;
                    }
                    head++;
                    remaining--;
                }
                __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
                if (remaining == 0u) return ok;
                if ((++spin_iters & 63u) == 0u && (steady_now_ns() - spin_t0) >= kAsyncCqSpinBudgetNs) break;
                cpu_relax();
            }
        }
        while (remaining > 0u) {
            uint32_t head = *cq_head_;
            const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            const uint32_t cmask = *cq_mask_;
            while (head != ctail && remaining > 0u) {
                const struct io_uring_cqe& cqe = cqes_[head & cmask];
                if (cqe.res < 0 || static_cast<uint64_t>(cqe.res) != cqe.user_data) {
                    ok = false;
                }
                head++;
                remaining--;
            }
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
            if (remaining == 0u) break;
            long rc = ::syscall(__NR_io_uring_enter, fd_, 0, remaining,
                                IORING_ENTER_GETEVENTS, nullptr, 0);
            if (rc < 0) {
                if (errno == EINTR) continue;
                return false;
            }
        }
        return ok;
    }

    bool has_registered_files() const { return registered_files_; }

    // Non-blocking shared-memory CQE reap for background lookahead prefetch (0 syscalls).
    void poll_async(uint32_t& remaining, bool& ok) {
        if (remaining == 0u) return;
        if (fd_ < 0 || !cq_ptr_) { ok = false; remaining = 0u; return; }
        uint32_t head = *cq_head_;
        const uint32_t ctail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
        const uint32_t cmask = *cq_mask_;
        uint32_t reaped = 0u;
        while (head != ctail && remaining > 0u) {
            const struct io_uring_cqe& cqe = cqes_[head & cmask];
            if (cqe.res < 0 || static_cast<uint64_t>(cqe.res) != cqe.user_data) {
                ok = false;
            }
            head++;
            remaining--;
            reaped++;
        }
        if (reaped > 0u) {
            __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
        }
    }

private:
    int      fd_               = -1;
    int      registered_fd_    = -1;
    bool     registered_bufs_  = false;
    bool     registered_files_ = false;
    void*    sq_ptr_          = nullptr;
    void*    cq_ptr_          = nullptr;
    size_t   sq_sz_           = 0;
    size_t   cq_sz_           = 0;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t   sqes_sz_         = 0;
    uint32_t* sq_head_        = nullptr;
    uint32_t* sq_tail_        = nullptr;
    uint32_t* sq_mask_        = nullptr;
    uint32_t* sq_array_       = nullptr;
    uint32_t* cq_head_        = nullptr;
    uint32_t* cq_tail_        = nullptr;
    uint32_t* cq_mask_        = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
};

struct LayerLruDir {
    uint32_t cap = 0u;
    uint32_t pin = 0u;
    uint64_t tick = 1ull;
    std::array<int32_t, kNumExperts> slot_of{};      // eid -> [0..cap-1] or -1
    std::vector<uint16_t>            eid_of_slot;    // slot -> eid (or 0xFFFF)
    std::vector<uint64_t>            last_used;      // slot -> monotonic tick
    std::vector<uint8_t>             in_use;         // slot -> 1 during current step

    void init(uint32_t c, uint32_t p) {
        cap = c;
        pin = std::min(p, c > 32u ? c - 32u : 0u);
        tick = 1ull;
        slot_of.fill(-1);
        eid_of_slot.assign(cap, 0xFFFFu);
        last_used.assign(cap, 0ull);
        in_use.assign(cap, 0u);
    }

    void assign_initial(uint32_t slot, uint16_t eid) {
        slot_of[eid] = static_cast<int32_t>(slot);
        eid_of_slot[slot] = eid;
        last_used[slot] = tick++;
    }

    int32_t pick_victim() const {
        int32_t best = -1;
        uint64_t best_t = UINT64_MAX;
        for (uint32_t s = pin; s < cap; s++) {
            if (in_use[s]) continue;
            if (last_used[s] < best_t) {
                best_t = last_used[s];
                best = static_cast<int32_t>(s);
            }
        }
        if (best >= 0) return best;
        // Fallback if all dynamic slots are in_use simultaneously (should never happen with >=32 dynamic slots)
        for (uint32_t s = 0u; s < pin; s++) {
            if (in_use[s]) continue;
            if (last_used[s] < best_t) {
                best_t = last_used[s];
                best = static_cast<int32_t>(s);
            }
        }
        return best;
    }
};

static bool pread_all_direct(int fd, void* dst, size_t len, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

}  // namespace tp4_rt_detail

class Tp4StreamingRuntime {
public:
    Tp4StreamingRuntime() = default;
    ~Tp4StreamingRuntime() { release(); }
    Tp4StreamingRuntime(const Tp4StreamingRuntime&) = delete;
    Tp4StreamingRuntime& operator=(const Tp4StreamingRuntime&) = delete;

    bool init(const std::string& pack_path,
              const std::array<uint64_t, tp4_rt_detail::kNumMoeLayers>& moe_file_offs,
              uint32_t rank,
              std::vector<LoadedLayer>& layers,
              MoeDecodeWhtTable& wht,
              cudaStream_t stream) {
        using namespace tp4_rt_detail;
        release();
        rank_ = rank;
        moe_file_offs_ = moe_file_offs;

        // 1. Configure resident capacity (default 600; up to 896 via Wave 10A split registered slabs)
        uint32_t cap = 600u;
        if (const char* env_cap = std::getenv("KIMI_TP4_RESIDENT_CAP")) {
            long v = std::strtol(env_cap, nullptr, 10);
            if (v >= 256 && v <= static_cast<long>(kNumExperts)) cap = static_cast<uint32_t>(v);
            else if (v > static_cast<long>(kNumExperts)) {
                std::fprintf(stderr, "[tp4_rt r%u] clamping KIMI_TP4_RESIDENT_CAP=%ld -> %u (max experts)\n",
                             rank_, v, kNumExperts);
                cap = kNumExperts;
            } else if (v > 0 && v < 256) {
                std::fprintf(stderr, "[tp4_rt r%u] raising KIMI_TP4_RESIDENT_CAP=%ld -> 256 (minimum M=16*top16)\n", rank_, v);
                cap = 256u;
            }
        }
        cap_ = cap;

        // Wave 10A: Nonuniform per-layer expert capacity (default 1 ON; 0 = uniform cap_)
        bool nonuniform_caps = true;
        if (const char* env_nu = std::getenv("KIMI_TP4_NONUNIFORM_CAPS")) {
            if (env_nu[0] == '0' && env_nu[1] == '\0') nonuniform_caps = false;
        }
        nonuniform_caps_ = nonuniform_caps;
        compute_layer_caps(cap_, nonuniform_caps_, layer_cap_, min_layer_cap_, max_layer_cap_);

        bool has_explicit_pin = false;
        uint32_t explicit_pin_req = 0u;
        if (const char* env_pin = std::getenv("KIMI_TP4_PIN_HOT")) {
            if (env_pin[0] != '\0') {
                long vp = std::strtol(env_pin, nullptr, 10);
                if (vp >= 0) {
                    has_explicit_pin = true;
                    explicit_pin_req = static_cast<uint32_t>(std::min<long>(vp, static_cast<long>(kNumExperts)));
                }
            }
        }
        compute_layer_pins(layer_cap_, cap_, nonuniform_caps_, has_explicit_pin, explicit_pin_req,
                           layer_pin_, min_layer_pin_, max_layer_pin_);
        pin_ = min_layer_pin_;

        // Wave 6A: Opt-in L -> L+1 router sketch lookahead (default 0 = 0 B RAM overhead!)
        uint32_t la_max = 0u;
        if (const char* env_la = std::getenv("KIMI_TP4_LOOKAHEAD")) {
            long v = std::strtol(env_la, nullptr, 10);
            if (v > 0) la_max = static_cast<uint32_t>(std::min<long>(v, static_cast<long>(kTp4LookaheadMaxK)));
        }
        lookahead_max_ = la_max;

        // 2. Open rank{r}.kimi with O_RDONLY | O_DIRECT (main + dedicated keepalive fd)
        data_fd_ = ::open(pack_path.c_str(), O_RDONLY | O_DIRECT);
        if (data_fd_ < 0) {
            std::fprintf(stderr, "[tp4_rt r%u] open O_DIRECT %s failed: %s\n",
                         rank_, pack_path.c_str(), std::strerror(errno));
            return false;
        }
        keepalive_fd_ = ::open(pack_path.c_str(), O_RDONLY | O_DIRECT);
        if (keepalive_fd_ < 0) {
            std::fprintf(stderr, "[tp4_rt r%u] open keepalive O_DIRECT %s failed: %s\n",
                         rank_, pack_path.c_str(), std::strerror(errno));
            release();
            return false;
        }
        if (::posix_memalign(&keepalive_buf_, 4096u, 4096u) != 0 || !keepalive_buf_) {
            release();
            return false;
        }
        std::memset(keepalive_buf_, 0, 4096u);
        if (::posix_memalign(&uring_reserved_buf_, 4096u, 4096u) != 0 || !uring_reserved_buf_) {
            release();
            return false;
        }
        std::memset(uring_reserved_buf_, 0, 4096u);

        // 3. Load & verify tp4_boot_meta.bin (including 92x 4 KiB on-disk sign-tail check)
        std::string dir = ".";
        auto slash = pack_path.find_last_of("/");
        if (slash != std::string::npos) dir = pack_path.substr(0, slash);
        std::string meta_path = dir + "/tp4_boot_meta.bin";
        if (!load_boot_meta(meta_path, layers, wht, stream)) {
            release();
            return false;
        }

        // 4. Load optional hotset order (KTP4HOT1)
        std::vector<std::array<uint16_t, kNumExperts>> order(kNumMoeLayers);
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
            for (uint32_t e = 0u; e < kNumExperts; e++) order[l][e] = static_cast<uint16_t>(e);
        }
        std::string hotset_used = "identity(0..cap-1)";
        const char* explicit_hot = std::getenv("KIMI_TP4_HOTSET_PATH");
        if (!explicit_hot || !explicit_hot[0]) explicit_hot = std::getenv("KIMI_TP4_HOTSET_FILE");
        if (explicit_hot && explicit_hot[0]) {
            if (!load_hotset_order(explicit_hot, order)) {
                std::fprintf(stderr, "[tp4_rt r%u] FATAL: explicit hotset %s failed to load or validate\n",
                             rank_, explicit_hot);
                release();
                return false;
            }
            hotset_used = explicit_hot;
        } else {
            std::vector<std::string> hot_cands;
            hot_cands.emplace_back(dir + "/tp4_hotset_universal.bin");
            hot_cands.emplace_back(dir + "/tp4_hotset_630.bin");
            for (const auto& hp : hot_cands) {
                if (load_hotset_order(hp, order)) {
                    hotset_used = hp;
                    break;
                }
            }
        }
        residency_digest_ = compute_residency_digest(
            cap_, pin_, nonuniform_caps_, layer_cap_, layer_pin_, boot_meta_xxh64_, order);

        // 5. Allocate 92 per-layer split HOST_NUMA VMM slabs (512 + rem, buf_index = 2*l, 2*l+1)
        //    + 2x64-slot prefill scratch slabs (buf_index = 184, 185) + optional probation slab (186)
        //    + slot_ptrs + prefill_slot_ptrs + proxy doorbell + in-graph device scratch
        const size_t prefill_slab_bytes = size_t(kPrefillScratchSlots) * kExpertBytes;  // 99,614,720 B (~95 MiB)
        auto t0 = std::chrono::steady_clock::now();
        std::vector<struct iovec> iovs;
        iovs.reserve(kLayerSlabBufCount + kPrefillScratchBanks + (lookahead_max_ > 0u ? 1u : 0u));
        uint64_t total_resident_bytes = 0ull;
        uint32_t active_slab1_count   = 0u;
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
            const uint32_t lcap        = layer_cap_[l];
            const uint32_t slab0_slots = std::min<uint32_t>(lcap, kSlabSplitSlots);
            const uint32_t slab1_slots = (lcap > kSlabSplitSlots) ? (lcap - kSlabSplitSlots) : 0u;
            const size_t   slab0_bytes = size_t(slab0_slots) * kExpertBytes;
            if (!layer_slabs0_[l].alloc(slab0_bytes)) {
                std::fprintf(stderr, "[tp4_rt r%u] HOST_NUMA VMM slab0 alloc failed at moe_layer %u (%.1f MiB)\n",
                             rank_, l, double(slab0_bytes) / 1048576.0);
                release();
                return false;
            }
            // buf_index = 2 * l
            iovs.push_back({layer_slabs0_[l].ptr, layer_slabs0_[l].alloc_bytes});
            total_resident_bytes += slab0_bytes;

            // buf_index = 2 * l + 1
            if (slab1_slots > 0u) {
                const size_t slab1_bytes = size_t(slab1_slots) * kExpertBytes;
                if (!layer_slabs1_[l].alloc(slab1_bytes)) {
                    std::fprintf(stderr, "[tp4_rt r%u] HOST_NUMA VMM slab1 alloc failed at moe_layer %u (%.1f MiB)\n",
                                 rank_, l, double(slab1_bytes) / 1048576.0);
                    release();
                    return false;
                }
                iovs.push_back({layer_slabs1_[l].ptr, layer_slabs1_[l].alloc_bytes});
                total_resident_bytes += slab1_bytes;
                active_slab1_count++;
            } else {
                // 0-slot slab1: register 4 KiB dummy iovec so buf_index = 2*l, 2*l+1 stays fixed
                iovs.push_back({uring_reserved_buf_, 4096u});
            }
        }
        split_slab_count_ = kNumMoeLayers + active_slab1_count;

        // buf_index = kPrefillBufIdxBase + 0, + 1 (184, 185): double-buffered 2x64-slot prefill scratch slabs (A/B)
        for (uint32_t b = 0u; b < kPrefillScratchBanks; b++) {
            if (!prefill_scratch_slabs_[b].alloc(prefill_slab_bytes)) {
                std::fprintf(stderr, "[tp4_rt r%u] HOST_NUMA prefill scratch[%u] VMM alloc failed (%.1f MiB)\n",
                             rank_, b, double(prefill_slab_bytes) / 1048576.0);
                release();
                return false;
            }
            iovs.push_back({prefill_scratch_slabs_[b].ptr, prefill_scratch_slabs_[b].alloc_bytes});
        }

        // buf_index = kProbationBufIdx (186): 8-slot (12 MiB) HOST_NUMA probation cache (ONLY when KIMI_TP4_LOOKAHEAD > 0!)
        if (lookahead_max_ > 0u) {
            const size_t prob_bytes = size_t(kProbationSlots) * kExpertBytes;
            if (!probation_slab_.alloc(prob_bytes)) {
                std::fprintf(stderr, "[tp4_rt r%u] WARNING: probation VMM alloc failed (%.1f MiB); disabling lookahead\n",
                             rank_, double(prob_bytes) / 1048576.0);
                lookahead_max_ = 0u;
            } else {
                iovs.push_back({probation_slab_.ptr, probation_slab_.alloc_bytes});
            }
        }

        if (!slot_ptrs_slab_.alloc(size_t(kNumMoeLayers) * kNumExperts * sizeof(const uint8_t*)) ||
            !prefill_slot_ptrs_slab_.alloc(size_t(kPrefillScratchBanks) * kNumExperts * sizeof(const uint8_t*)) ||
            !doorbell_slab_.alloc(sizeof(Tp4ProxyDoorbell)) ||
            !ingraph_scratch_.alloc()) {
            release();
            return false;
        }
        if (cudaHostAlloc(&h_pinned_ng_, sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_pinned_groups_, 1024u * sizeof(ActiveExpertGroup), cudaHostAllocDefault) != cudaSuccess) {
            release();
            return false;
        }
        std::memset(slot_ptrs_slab_.ptr, 0, size_t(kNumMoeLayers) * kNumExperts * sizeof(const uint8_t*));
        std::memset(prefill_slot_ptrs_slab_.ptr, 0, size_t(kPrefillScratchBanks) * kNumExperts * sizeof(const uint8_t*));
        std::memset(doorbell_slab_.ptr, 0, sizeof(Tp4ProxyDoorbell));
        slot_ptrs_ = static_cast<const uint8_t**>(slot_ptrs_slab_.ptr);
        for (uint32_t b = 0u; b < kPrefillScratchBanks; b++) {
            prefill_slot_ptrs_[b] = static_cast<const uint8_t**>(prefill_slot_ptrs_slab_.ptr) +
                                    size_t(b) * kNumExperts;
        }
        doorbell_  = static_cast<Tp4ProxyDoorbell*>(doorbell_slab_.ptr);

        // 6. Initialize RawUring with IORING_REGISTER_BUFFERS + IORING_REGISTER_FILES
        uring_spin_cq_ = true;
        if (const char* es = std::getenv("KIMI_TP4_URING_SPIN")) {
            if (es[0] == '0' && es[1] == '\0') uring_spin_cq_ = false;
        }
        if (!uring_.init(kRingEntries, iovs, data_fd_)) {
            std::fprintf(stderr, "[tp4_rt r%u] RawUring init failed\n", rank_);
            release();
            return false;
        }

        // 6b. Optional zero-overhead online expert-frequency counter & KTP4HOT1 hotset exporter (rank 0)
        dump_hotset_path_.clear();
        dump_hotset_steps_   = 0ull;
        dump_hotset_updates_ = 0ull;
        if (rank_ == 0u) {
            if (const char* dh = std::getenv("KIMI_TP4_DUMP_HOTSET")) {
                if (dh[0]) {
                    dump_hotset_path_ = dh;
                    for (auto& lf : freq_) lf.fill(0ull);
                    std::fprintf(stderr, "[tp4_rt r0] online hotset counter enabled -> %s (dump every 500 steps + release)\n",
                                 dump_hotset_path_.c_str());
                }
            }
        }

        // 7. Parallel 4-thread O_DIRECT preload of initial `layer_cap_[l]` experts per layer
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
            dirs_[l].init(layer_cap_[l], layer_pin_[l]);
        }
        std::atomic<uint32_t> next_layer{0u};
        std::atomic<bool> io_err{false};
        const uint32_t n_threads = 4u;
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (uint32_t t = 0u; t < n_threads; t++) {
            workers.emplace_back([&]() {
                while (!io_err.load(std::memory_order_relaxed)) {
                    uint32_t l = next_layer.fetch_add(1u, std::memory_order_relaxed);
                    if (l >= kNumMoeLayers) break;
                    const uint64_t l_off = moe_file_offs_[l];
                    const uint32_t lcap  = layer_cap_[l];
                    for (uint32_t s = 0u; s < lcap; s++) {
                        uint16_t eid = order[l][s];
                        uint8_t* dst = slot_ptr(l, s);
                        uint64_t foff = l_off + uint64_t(eid) * kExpertBytes;
                        if (!pread_all_direct(data_fd_, dst, kExpertBytes, foff)) {
                            io_err.store(true, std::memory_order_release);
                            return;
                        }
                        dirs_[l].assign_initial(s, eid);
                        slot_ptrs_[uint64_t(l) * kNumExperts + eid] = dst;
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        if (io_err.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "[tp4_rt r%u] O_DIRECT hotset preload failed\n", rank_);
            release();
            return false;
        }

        // 8. Bind LoadedLayer[1..92] pointers and exact resident byte counts for ram_plan
        for (uint32_t l = 0u; l < kNumMoeLayers && (l + 1u) < layers.size(); l++) {
            auto& L = layers[l + 1u];
            L.moe_layout      = MoeLayout::Compact;
            L.moe_slot_ptrs   = slot_ptrs_ + uint64_t(l) * kNumExperts;
            L.moe_sign_tail   = static_cast<const uint8_t*>(sign_tails_dev_) + uint64_t(l) * kSignTailBytes;
            // Non-owning sentinel (is_vmm=false) with true resident bytes so ram_plan & null checks work!
            L.moe_tp6_buf.ptr   = const_cast<void*>(static_cast<const void*>(L.moe_slot_ptrs));
            L.moe_tp6_buf.bytes = size_t(layer_cap_[l]) * kExpertBytes;
        }

        // 9. Start dedicated background APST keepalive thread (7 ms threshold, own O_DIRECT fd)
        last_io_ns_.store(now_ns(), std::memory_order_release);
        keepalive_stop_.store(false, std::memory_order_release);
        keepalive_thread_ = std::thread([this]() { apst_keepalive_loop(); });

        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double gib = double(total_resident_bytes) / (1024.0 * 1024.0 * 1024.0);
        const uint32_t extra_uring_bufs = kPrefillScratchBanks + (probation_slab_.ptr ? 1u : 0u);
        char pin_buf[32];
        if (min_layer_pin_ == max_layer_pin_) {
            std::snprintf(pin_buf, sizeof(pin_buf), "%u", min_layer_pin_);
        } else {
            std::snprintf(pin_buf, sizeof(pin_buf), "%u..%u", min_layer_pin_, max_layer_pin_);
        }
        std::fprintf(stderr,
                     "[tp4_rt r%u] READY: nonunif=%d (caps=%u..%u, avg=%u, pin=%s, split-slabs=%u+%u [%u active]), "
                     "%.2f GiB VMM + 2x95 MiB async pf-scratch preloaded in %.2f s "
                     "(%.2f GB/s), 92/92 Pre+Post-WHT + sign-tails verified, uring(reg_file=%d,spin_cq=%d), bg-APST=7ms, hotset=%s\n",
                     rank_, nonuniform_caps_ ? 1 : 0, min_layer_cap_, max_layer_cap_, cap_, pin_buf,
                     kLayerSlabBufCount, extra_uring_bufs, split_slab_count_,
                     gib, sec,
                     (double(total_resident_bytes) / 1e9) / std::max(sec, 1e-6),
                     uring_.has_registered_files() ? 1 : 0, uring_spin_cq_ ? 1 : 0,
                     hotset_used.c_str());
        return true;
    }

    void release() {
        stop_async_proxy();
        if (!dump_hotset_path_.empty() && dump_hotset_updates_ > 0ull) {
            dump_hotset_file();
        }
        dump_hotset_path_.clear();
        dump_hotset_steps_   = 0ull;
        dump_hotset_updates_ = 0ull;
        keepalive_stop_.store(true, std::memory_order_release);
        if (keepalive_thread_.joinable()) keepalive_thread_.join();

        uring_.close_ring();
        if (uring_reserved_buf_) { std::free(uring_reserved_buf_); uring_reserved_buf_ = nullptr; }
        if (keepalive_fd_ >= 0) { ::close(keepalive_fd_); keepalive_fd_ = -1; }
        if (keepalive_buf_) { std::free(keepalive_buf_); keepalive_buf_ = nullptr; }
        if (data_fd_ >= 0) { ::close(data_fd_); data_fd_ = -1; }

        free_lookahead_sketch();
        ingraph_scratch_.free();
        if (sign_tails_dev_) { cudaFree(sign_tails_dev_); sign_tails_dev_ = nullptr; }
        if (h_pinned_ng_) { cudaFreeHost(h_pinned_ng_); h_pinned_ng_ = nullptr; }
        if (h_pinned_groups_) { cudaFreeHost(h_pinned_groups_); h_pinned_groups_ = nullptr; }

        for (auto& sl : layer_slabs0_) sl.free();
        for (auto& sl : layer_slabs1_) sl.free();
        split_slab_count_ = 0u;
        for (auto& ps : prefill_scratch_slabs_) ps.free();
        probation_slab_.free();
        for (auto& ps : probation_) ps = tp4_rt_detail::ProbationSlot{};
        probation_tick_ = 0ull;
        pf_inflight_sqes_.store(0u, std::memory_order_release);
        pf_inflight_count_ = 0u;
        pf_inflight_ok_ = true;
        prefill_active_.store(0u, std::memory_order_release);
        lookahead_max_ = 0u;
        prefill_slot_ptrs_slab_.free();
        slot_ptrs_slab_.free();
        doorbell_slab_.free();

        slot_ptrs_         = nullptr;
        prefill_slot_ptrs_.fill(nullptr);
        doorbell_          = nullptr;
        ring_faulted_      = false;
        last_prefill_used_scratch_ = false;
    }

    // Accessors for prefill scratch & in-graph async proxy
    const uint8_t* const* prefill_slot_ptrs(uint32_t bank = 0u) const {
        return (bank < tp4_rt_detail::kPrefillScratchBanks) ? prefill_slot_ptrs_[bank] : nullptr;
    }
    const uint8_t* const* layer_slot_ptrs(uint32_t moe_layer_idx) const {
        return (slot_ptrs_ && moe_layer_idx < tp4_rt_detail::kNumMoeLayers)
                   ? (slot_ptrs_ + uint64_t(moe_layer_idx) * tp4_rt_detail::kNumExperts)
                   : nullptr;
    }
    Tp4ProxyDoorbell* doorbell() { return doorbell_; }
    const Tp4ProxyDoorbell* doorbell() const { return doorbell_; }
    Tp4InGraphScratch& ingraph_scratch() { return ingraph_scratch_; }
    const Tp4InGraphScratch& ingraph_scratch() const { return ingraph_scratch_; }

    // Safe lower bound across all 92 layers (guards engine_batch.cu wide-decode B_grid*TOP_K <= resident_cap())
    uint32_t resident_cap() const { return min_layer_cap_; }
    uint32_t min_resident_cap() const { return min_layer_cap_; }
    uint32_t max_resident_cap() const { return max_layer_cap_; }
    uint32_t avg_resident_cap() const { return cap_; }
    uint32_t layer_cap(uint32_t moe_layer_idx) const {
        return (moe_layer_idx < tp4_rt_detail::kNumMoeLayers) ? layer_cap_[moe_layer_idx] : 0u;
    }
    uint32_t layer_pin(uint32_t moe_layer_idx) const {
        return (moe_layer_idx < tp4_rt_detail::kNumMoeLayers) ? layer_pin_[moe_layer_idx] : 0u;
    }
    bool nonuniform_caps() const { return nonuniform_caps_; }
    uint32_t pin_count() const { return pin_; }
    uint64_t residency_digest() const { return residency_digest_; }
    uint8_t* slot_ptr(uint32_t l, uint32_t s) const {
        return tp4_rt_detail::slot_ptr_from_bases(
            static_cast<uint8_t*>(layer_slabs0_[l].ptr),
            static_cast<uint8_t*>(layer_slabs1_[l].ptr), s);
    }
    static constexpr uint32_t slot_buf_index(uint32_t l, uint32_t s) {
        return tp4_rt_detail::slot_buf_index_for(l, s);
    }
    bool is_faulted() const {
        if (ring_faulted_.load(std::memory_order_acquire)) return true;
        if (doorbell_ && __atomic_load_n(&doorbell_->fault, __ATOMIC_ACQUIRE) != 0u) return true;
        return false;
    }
    bool is_proxy_running() const { return proxy_running_.load(std::memory_order_acquire); }
    bool last_prefill_used_scratch() const { return last_prefill_used_scratch_; }
    bool is_expert_resident(uint32_t moe_layer_idx, uint32_t eid) const {
        if (moe_layer_idx >= tp4_rt_detail::kNumMoeLayers || eid >= tp4_rt_detail::kNumExperts) return false;
        return dirs_[moe_layer_idx].slot_of[eid] >= 0;
    }
    uint64_t layer_lru_tick(uint32_t moe_layer_idx) const {
        return (moe_layer_idx < tp4_rt_detail::kNumMoeLayers) ? dirs_[moe_layer_idx].tick : 0ull;
    }

    // Wave 6A: Lookahead sketch accessors & boot-time builder (0 B RAM when KIMI_TP4_LOOKAHEAD=0)
    struct LookaheadCommHooks {
        void*    ctx   = nullptr;
        uint32_t ranks = 1u;
        uint32_t rank  = 0u;
        bool (*agree_u8)(void* ctx, uint8_t local_want, uint8_t& all_want) = nullptr;
        bool (*allgather_bytes)(void* ctx, const void* d_src, void* d_dst,
                                size_t per_rank_bytes, cudaStream_t stream) = nullptr;
    };

    bool is_lookahead_ready() const { return lookahead_ready_.load(std::memory_order_acquire); }
    uint32_t lookahead_max() const { return lookahead_max_; }
    size_t lookahead_ram_bytes() const {
        return lookahead_sketch_bytes_ + (probation_slab_.ptr ? probation_slab_.alloc_bytes : 0u);
    }
    uint64_t lookahead_submitted() const { return total_pf_submitted_.load(std::memory_order_relaxed); }
    uint64_t lookahead_hits() const { return total_pf_hits_.load(std::memory_order_relaxed); }
    const uint16_t* sketch_cols_for_target(uint32_t target_moe_layer) const {
        if (!d_sketch_cols_ || target_moe_layer == 0u || target_moe_layer > kTp4LookaheadLayers) return nullptr;
        return d_sketch_cols_ + size_t(target_moe_layer - 1u) * kTp4SketchK;
    }
    const __nv_bfloat16* sketch_w_for_target(uint32_t target_moe_layer) const {
        if (!d_sketch_w_ || target_moe_layer == 0u || target_moe_layer > kTp4LookaheadLayers) return nullptr;
        return d_sketch_w_ + size_t(target_moe_layer - 1u) * tp4_rt_detail::kNumExperts * kTp4SketchK;
    }
    const float* sketch_bias_for_target(uint32_t target_moe_layer) const {
        if (!d_sketch_bias_ || target_moe_layer == 0u || target_moe_layer > kTp4LookaheadLayers) return nullptr;
        return d_sketch_bias_ + size_t(target_moe_layer - 1u) * tp4_rt_detail::kNumExperts;
    }

    // Boot-time Top-128 Channel Router Sketch builder for MoE target layers 1..91 (layers[2..92]).
    // Supports BOTH TP4 sharded w_router (224 rows/rank gathered via comm_v5 RDMA) and full 896-row single-rank.
    bool init_lookahead_sketch(const std::vector<LoadedLayer>& layers,
                               const LookaheadCommHooks* comm_hooks,
                               cudaStream_t stream) {
        using namespace tp4_rt_detail;
        free_lookahead_sketch();

        const uint8_t local_want = (lookahead_max_ > 0u && probation_slab_.ptr != nullptr) ? 1u : 0u;
        uint8_t all_want = local_want;
        if (comm_hooks && comm_hooks->agree_u8) {
            if (!comm_hooks->agree_u8(comm_hooks->ctx, local_want, all_want)) {
                lookahead_max_ = 0u;
                return false;
            }
            if (!all_want) {
                if (local_want) {
                    std::fprintf(stderr, "[tp4_rt r%u] KIMI_TP4_LOOKAHEAD not enabled on all ranks; disabling lookahead\n",
                                 rank_);
                }
                lookahead_max_ = 0u;
                return true;
            }
        } else if (!local_want) {
            return true;
        }

        auto t0 = std::chrono::steady_clock::now();
        const uint32_t ranks = (comm_hooks && comm_hooks->ranks > 1u) ? comm_hooks->ranks : 1u;
        const bool have_agree = (comm_hooks && comm_hooks->agree_u8 != nullptr);
        auto vote_phase = [&](bool local_ok, bool& all_ok) -> bool {
            all_ok = local_ok;
            if (!have_agree) return true;
            uint8_t l = local_ok ? 1u : 0u;
            uint8_t a = 0u;
            if (!comm_hooks->agree_u8(comm_hooks->ctx, l, a)) return false;
            all_ok = (a != 0u);
            return true;
        };

        bool ok = (layers.size() >= kNumMoeLayers + 1u);
        const bool multi_rank_sharded =
            ok && (comm_hooks && comm_hooks->allgather_bytes && ranks > 1u && layers[2].router_count < kNumExperts);

        uint32_t max_local_rows = 0u;
        for (uint32_t s = 0u; s < kTp4LookaheadLayers && ok; s++) {
            const auto& L = layers[s + 2u];
            if (!L.w_router || !L.router_bias || L.router_count == 0u ||
                L.router_offset + L.router_count > kNumExperts) {
                ok = false;
                break;
            }
            if (!multi_rank_sharded && L.router_count != kNumExperts) {
                ok = false;
                break;
            }
            if (L.router_count > max_local_rows) max_local_rows = L.router_count;
        }

        // 1. Compute local column L2^2 norms on GPU for all 91 target layers
        constexpr size_t kRowAlign = 8192u;
        const size_t raw_norm2_bytes = size_t(kTp4LookaheadLayers) * KIMI_HIDDEN * sizeof(float);
        const size_t norm2_blob_bytes = (raw_norm2_bytes + kRowAlign - 1u) & ~(kRowAlign - 1u);

        float* d_norm2_local = nullptr;
        float* d_norm2_all   = nullptr;
        if (ok && cudaMalloc(&d_norm2_local, norm2_blob_bytes) != cudaSuccess) ok = false;
        if (ok && multi_rank_sharded && cudaMalloc(&d_norm2_all, size_t(ranks) * norm2_blob_bytes) != cudaSuccess) {
            ok = false;
        }
        if (ok) {
            if (cudaMemsetAsync(d_norm2_local, 0, norm2_blob_bytes, stream) != cudaSuccess) {
                ok = false;
            } else {
                for (uint32_t s = 0u; s < kTp4LookaheadLayers; s++) {
                    const auto& L = layers[s + 2u];
                    launch_tp4_router_col_norm2(L.w_router, L.router_count,
                                                d_norm2_local + size_t(s) * KIMI_HIDDEN, stream);
                }
                if (cudaGetLastError() != cudaSuccess) ok = false;
            }
        }

        bool phase1_ok = ok;
        if (!vote_phase(ok, phase1_ok)) {
            if (d_norm2_all) cudaFree(d_norm2_all);
            if (d_norm2_local) cudaFree(d_norm2_local);
            lookahead_max_ = 0u;
            return false;
        }
        if (!phase1_ok) {
            if (d_norm2_all) cudaFree(d_norm2_all);
            if (d_norm2_local) cudaFree(d_norm2_local);
            lookahead_max_ = 0u;
            return true;
        }

        std::vector<float> h_norm2_all(size_t(ranks) * (norm2_blob_bytes / sizeof(float)), 0.0f);
        if (multi_rank_sharded) {
            if (!comm_hooks->allgather_bytes(comm_hooks->ctx, d_norm2_local, d_norm2_all,
                                             norm2_blob_bytes, stream)) {
                ok = false;
            } else if (cudaMemcpyAsync(h_norm2_all.data(), d_norm2_all,
                                       size_t(ranks) * norm2_blob_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                       cudaStreamSynchronize(stream) != cudaSuccess) {
                ok = false;
            }
        } else {
            if (cudaMemcpyAsync(h_norm2_all.data(), d_norm2_local, norm2_blob_bytes,
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                ok = false;
            }
        }
        if (d_norm2_all) cudaFree(d_norm2_all);
        if (d_norm2_local) cudaFree(d_norm2_local);
        bool phase1_post_ok = ok;
        if (!vote_phase(ok, phase1_post_ok)) {
            lookahead_max_ = 0u;
            return false;
        }
        if (!phase1_post_ok) {
            lookahead_max_ = 0u;
            return true;
        }

        // 2. Deterministically select Top-128 channels per layer (identical across all ranks!) + variance scale
        const size_t stride_f32 = norm2_blob_bytes / sizeof(float);
        std::vector<uint16_t> h_cols(size_t(kTp4LookaheadLayers) * kTp4SketchK, 0u);
        std::vector<float>    h_scales(kTp4LookaheadLayers, 1.0f);
        std::vector<uint32_t> col_idx(KIMI_HIDDEN);
        std::vector<float>    col_sum(KIMI_HIDDEN);
        for (uint32_t s = 0u; s < kTp4LookaheadLayers; s++) {
            double total_e = 0.0;
            for (uint32_t c = 0u; c < KIMI_HIDDEN; c++) {
                float acc = 0.0f;
                for (uint32_t r = 0u; r < ranks; r++) {
                    acc += h_norm2_all[size_t(r) * stride_f32 + size_t(s) * KIMI_HIDDEN + c];
                }
                col_sum[c] = acc;
                col_idx[c] = c;
                total_e += double(acc);
            }
            std::partial_sort(col_idx.begin(), col_idx.begin() + kTp4SketchK, col_idx.end(),
                              [&](uint32_t a, uint32_t b) {
                                  if (col_sum[a] != col_sum[b]) return col_sum[a] > col_sum[b];
                                  return a < b;
                              });
            double sketch_e = 0.0;
            for (uint32_t k = 0u; k < kTp4SketchK; k++) sketch_e += double(col_sum[col_idx[k]]);
            // Sort selected columns ascending for better cache locality during h_norm gather
            std::sort(col_idx.begin(), col_idx.begin() + kTp4SketchK);
            for (uint32_t k = 0u; k < kTp4SketchK; k++) {
                h_cols[size_t(s) * kTp4SketchK + k] = static_cast<uint16_t>(col_idx[k]);
            }
            const float rho = (total_e > 1e-12) ? float(sketch_e / total_e) : 1.0f;
            h_scales[s] = std::min(4.0f, 1.0f / std::sqrt(std::max(rho, 1e-4f)));
        }

        // 3. Allocate permanent GPU sketch tables (~20.24 MiB total)
        const size_t w_bytes    = size_t(kTp4LookaheadLayers) * kNumExperts * kTp4SketchK * sizeof(__nv_bfloat16);
        const size_t cols_bytes = size_t(kTp4LookaheadLayers) * kTp4SketchK * sizeof(uint16_t);
        const size_t bias_bytes = size_t(kTp4LookaheadLayers) * kNumExperts * sizeof(float);
        if (cudaMalloc(&d_sketch_w_,    w_bytes) != cudaSuccess ||
            cudaMalloc(&d_sketch_cols_, cols_bytes) != cudaSuccess ||
            cudaMalloc(&d_sketch_bias_, bias_bytes) != cudaSuccess) {
            ok = false;
        }
        if (ok) {
            lookahead_sketch_bytes_ = w_bytes + cols_bytes + bias_bytes;
            if (cudaMemcpyAsync(d_sketch_cols_, h_cols.data(), cols_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                ok = false;
            }
        }

        // 4. Pack local W_sketch + bias and (if sharded) RDMA-AllGather full 896-expert sketch
        if (!multi_rank_sharded) {
            for (uint32_t s = 0u; s < kTp4LookaheadLayers && ok; s++) {
                const auto& L = layers[s + 2u];
                launch_tp4_pack_router_sketch(
                    L.w_router, d_sketch_cols_ + size_t(s) * kTp4SketchK,
                    kNumExperts, h_scales[s],
                    d_sketch_w_ + size_t(s) * kNumExperts * kTp4SketchK, stream);
                if (cudaMemcpyAsync(d_sketch_bias_ + size_t(s) * kNumExperts, L.router_bias,
                                    kNumExperts * sizeof(float), cudaMemcpyDefault, stream) != cudaSuccess) {
                    ok = false;
                    break;
                }
            }
            if (ok && cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        } else {
            const uint32_t rec_rows   = std::max<uint32_t>(max_local_rows, (kNumExperts + ranks - 1u) / ranks);
            const size_t   rec_w_off  = 0u;
            const size_t   rec_w_sz   = size_t(rec_rows) * kTp4SketchK * sizeof(__nv_bfloat16);
            const size_t   rec_b_off  = rec_w_off + rec_w_sz;
            const size_t   rec_b_sz   = size_t(rec_rows) * sizeof(float);
            const size_t   rec_m_off  = rec_b_off + rec_b_sz;
            const size_t   rec_bytes  = (rec_m_off + 16u + 127u) & ~size_t(127u);
            const size_t   pack_bytes = (size_t(kTp4LookaheadLayers) * rec_bytes + kRowAlign - 1u) & ~(kRowAlign - 1u);

            uint8_t* d_pack_src = nullptr;
            uint8_t* d_pack_dst = nullptr;
            if (ok && (cudaMalloc(&d_pack_src, pack_bytes) != cudaSuccess ||
                       cudaMalloc(&d_pack_dst, size_t(ranks) * pack_bytes) != cudaSuccess)) {
                ok = false;
            }
            struct PackMeta { uint32_t off; uint32_t cnt; uint32_t pad[2]; };
            std::vector<PackMeta> h_meta_send(kTp4LookaheadLayers);
            if (ok) {
                if (cudaMemsetAsync(d_pack_src, 0, pack_bytes, stream) != cudaSuccess) {
                    ok = false;
                }
                for (uint32_t s = 0u; s < kTp4LookaheadLayers && ok; s++) {
                    const auto& L = layers[s + 2u];
                    uint8_t* rec = d_pack_src + size_t(s) * rec_bytes;
                    launch_tp4_pack_router_sketch(
                        L.w_router, d_sketch_cols_ + size_t(s) * kTp4SketchK,
                        L.router_count, h_scales[s],
                        reinterpret_cast<__nv_bfloat16*>(rec + rec_w_off), stream);
                    if (cudaMemcpyAsync(rec + rec_b_off, L.router_bias,
                                        size_t(L.router_count) * sizeof(float), cudaMemcpyDefault, stream) != cudaSuccess) {
                        ok = false;
                        break;
                    }
                    h_meta_send[s] = {L.router_offset, L.router_count, {0u, 0u}};
                    if (cudaMemcpyAsync(rec + rec_m_off, &h_meta_send[s], sizeof(PackMeta),
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        ok = false;
                        break;
                    }
                }
                if (ok && cudaGetLastError() != cudaSuccess) ok = false;
            }
            bool phase4_ok = ok;
            if (!vote_phase(ok, phase4_ok)) {
                if (d_pack_dst) cudaFree(d_pack_dst);
                if (d_pack_src) cudaFree(d_pack_src);
                free_lookahead_sketch();
                lookahead_max_ = 0u;
                return false;
            }
            if (!phase4_ok) {
                if (d_pack_dst) cudaFree(d_pack_dst);
                if (d_pack_src) cudaFree(d_pack_src);
                free_lookahead_sketch();
                lookahead_max_ = 0u;
                return true;
            }
            if (ok) {
                if (!comm_hooks->allgather_bytes(comm_hooks->ctx, d_pack_src, d_pack_dst, pack_bytes, stream)) {
                    ok = false;
                }
                if (ok) {
                    std::vector<PackMeta> h_meta_recv(size_t(ranks) * kTp4LookaheadLayers);
                    for (uint32_t r = 0u; r < ranks && ok; r++) {
                        for (uint32_t s = 0u; s < kTp4LookaheadLayers; s++) {
                            const uint8_t* rec = d_pack_dst + size_t(r) * pack_bytes + size_t(s) * rec_bytes;
                            if (cudaMemcpyAsync(&h_meta_recv[size_t(r) * kTp4LookaheadLayers + s],
                                                rec + rec_m_off, sizeof(PackMeta),
                                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (ok && cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
                    // Validate contiguous 896-expert partition and scatter-copy into contiguous [91, 896, 128]
                    for (uint32_t s = 0u; s < kTp4LookaheadLayers && ok; s++) {
                        uint32_t covered = 0u;
                        for (uint32_t r = 0u; r < ranks; r++) {
                            const auto& pm = h_meta_recv[size_t(r) * kTp4LookaheadLayers + s];
                            if (pm.cnt == 0u || pm.cnt > rec_rows || pm.off + pm.cnt > kNumExperts) {
                                ok = false;
                                break;
                            }
                            const uint8_t* rec = d_pack_dst + size_t(r) * pack_bytes + size_t(s) * rec_bytes;
                            if (cudaMemcpyAsync(
                                    d_sketch_w_ + (size_t(s) * kNumExperts + pm.off) * kTp4SketchK,
                                    rec + rec_w_off,
                                    size_t(pm.cnt) * kTp4SketchK * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                                cudaMemcpyAsync(
                                    d_sketch_bias_ + size_t(s) * kNumExperts + pm.off,
                                    rec + rec_b_off,
                                    size_t(pm.cnt) * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                                ok = false;
                                break;
                            }
                            covered += pm.cnt;
                        }
                        if (covered != kNumExperts) ok = false;
                    }
                    if (ok && cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
                }
            }
            if (d_pack_dst) cudaFree(d_pack_dst);
            if (d_pack_src) cudaFree(d_pack_src);
        }

        bool final_ok = ok;
        if (!vote_phase(ok, final_ok)) {
            free_lookahead_sketch();
            lookahead_max_ = 0u;
            return false;
        }
        if (!final_ok) {
            free_lookahead_sketch();
            lookahead_max_ = 0u;
            return true;
        }

        lookahead_ready_.store(true, std::memory_order_release);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (rank_ == 0u) {
            const double sk_mib = double(lookahead_sketch_bytes_) / 1048576.0;
            const double pr_mib = double(probation_slab_.alloc_bytes) / 1048576.0;
            std::fprintf(stderr,
                         "[tp4_rt r0] Wave6A Lookahead Sketch READY: max_k=%u, %u layers x [896, %u] BF16, "
                         "RAM=%.2f MiB (sketch=%.2f MiB + probation=%.2f MiB, %u slots), built in %.1f ms\n",
                         lookahead_max_, kTp4LookaheadLayers, kTp4SketchK,
                         sk_mib + pr_mib, sk_mib, pr_mib, kProbationSlots, ms);
        }
        return true;
    }

    // Stage 5b: Start/stop dedicated CPU async proxy thread for CUDA-Graph-captured decode
    bool start_async_proxy() {
        if (!doorbell_ || ring_faulted_.load(std::memory_order_acquire)) return false;
        if (proxy_running_.load(std::memory_order_acquire)) return true;
        proxy_stop_.store(false, std::memory_order_release);
        proxy_last_seq_.store(__atomic_load_n(&doorbell_->done_seq, __ATOMIC_ACQUIRE), std::memory_order_release);
        proxy_last_pf_seq_.store(__atomic_load_n(&doorbell_->prefetch_seq, __ATOMIC_ACQUIRE), std::memory_order_release);
        proxy_running_.store(true, std::memory_order_release);
        proxy_thread_ = std::thread([this]() { async_proxy_loop(); });
        return true;
    }

    void stop_async_proxy() {
        if (!proxy_running_.load(std::memory_order_acquire)) return;
        proxy_stop_.store(true, std::memory_order_release);
        if (proxy_thread_.joinable()) proxy_thread_.join();
        proxy_running_.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(io_mtx_);
        finish_inflight_prefetch_locked(/*blocking=*/true);
    }

    // Waits until any pending doorbell request from a finished GPU step has been processed by the proxy.
    // Call before mixing eager prefill or synchronous ensure_experts_resident with async proxy decode.
    void wait_proxy_idle() {
        if (!doorbell_ || !proxy_running_.load(std::memory_order_acquire)) return;
        const uint64_t req = __atomic_load_n(&doorbell_->req_seq, __ATOMIC_ACQUIRE);
        while (__atomic_load_n(&doorbell_->done_seq, __ATOMIC_ACQUIRE) < req) {
            if (!proxy_running_.load(std::memory_order_acquire)) break;
            tp4_rt_detail::cpu_relax();
        }
    }

    // Async handle for one in-flight double-buffered prefill NVMe batch (bank 0 or 1).
    struct PrefillBatchHandle {
        uint32_t bank      = 0u;
        uint32_t num_miss  = 0u;
        uint32_t num_sqes  = 0u;
        bool     in_flight = false;
        std::chrono::steady_clock::time_point t0{};
        std::array<uint32_t, tp4_rt_detail::kPrefillScratchSlots> miss_eids{};
    };

    // Wave-2 Double-Buffered Async Prefill Pipeline (Stage A: submit):
    //   - Resident experts map directly to decode VMM split layer slabs WITHOUT touching/evicting decode LRU.
    //   - Missing experts submit IORING_OP_READ_FIXED (buf_index = 184 + bank) into prefill_scratch_slabs_[bank]
    //     asynchronously so NVMe DMA overlaps with GPU MoE Tensor Core compute on the other bank!
    //   - Safe when nm == 0 (in_flight = false, zero io_uring syscalls).
    bool start_prefill_batch_async(uint32_t moe_layer_idx,
                                   uint32_t bank,
                                   const uint32_t* eids,
                                   uint32_t count,
                                   PrefillBatchHandle& h) {
        using namespace tp4_rt_detail;
        h.bank = bank;
        h.num_miss = 0u;
        h.num_sqes = 0u;
        h.in_flight = false;

        wait_proxy_idle();
        std::lock_guard<std::mutex> lk(io_mtx_);
        finish_inflight_prefetch_locked(/*blocking=*/true);
        if (doorbell_) {
            proxy_last_pf_seq_.store(__atomic_load_n(&doorbell_->prefetch_seq, __ATOMIC_ACQUIRE),
                                     std::memory_order_release);
        }

        if (ring_faulted_.load(std::memory_order_acquire)) return false;
        if (moe_layer_idx >= kNumMoeLayers || bank >= kPrefillScratchBanks ||
            !prefill_slot_ptrs_[bank] || !prefill_scratch_slabs_[bank].ptr) return false;
        if (count == 0u) return true;

        // 1. Exact O(count + 896) bitmap deduplication in ascending order
        uint64_t bm[kTp4BitmapWords] = {};
        for (uint32_t i = 0u; i < count; i++) {
            uint32_t e = eids[i];
            if (e < kNumExperts) bm[e >> 6u] |= (1ull << (e & 63u));
        }
        uint32_t uniq[kNumExperts];
        uint32_t nu = 0u;
        for (uint32_t w = 0u; w < kTp4BitmapWords; w++) {
            uint64_t v = bm[w];
            while (v) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(v));
                uniq[nu++] = (w << 6u) | b;
                v &= (v - 1ull);
            }
        }
        if (nu == 0u) return true;

        const auto& dir = dirs_[moe_layer_idx];
        const uint8_t** bank_ptrs = prefill_slot_ptrs_[bank];
        uint32_t nm = 0u;

        // 2. Map hits directly to resident decode VMM WITHOUT touching or evicting decode LRU!
        for (uint32_t i = 0u; i < nu; i++) {
            const uint32_t e = uniq[i];
            const int32_t sl = dir.slot_of[e];
            if (sl >= 0) {
                __atomic_store_n(&bank_ptrs[e],
                                 static_cast<const uint8_t*>(slot_ptr(moe_layer_idx, static_cast<uint32_t>(sl))),
                                 __ATOMIC_RELEASE);
            } else {
                if (nm >= kPrefillScratchSlots) {
                    std::fprintf(stderr, "[tp4_rt r%u] FATAL: prefill batch has >%u misses at layer %u\n",
                                 rank_, kPrefillScratchSlots, moe_layer_idx);
                    return false;
                }
                h.miss_eids[nm++] = e;
            }
        }

        total_calls_++;
        total_lookups_ += nu;
        total_misses_  += nm;

        if (nm == 0u) {
            last_prefill_used_scratch_ = false;
            maybe_log_stats();
            return true;
        }

        // 3. Submit non-blocking READ_FIXED into prefill_scratch_slabs_[bank] (buf_index = 184 + bank)
        h.t0 = std::chrono::steady_clock::now();
        auto* scratch_base = static_cast<uint8_t*>(prefill_scratch_slabs_[bank].ptr);
        const uint64_t l_off = moe_file_offs_[moe_layer_idx];
        const uint16_t bidx  = static_cast<uint16_t>(kPrefillBufIdxBase + bank);

        RawUring::ReadReq sqes[kPrefillScratchSlots];
        uint32_t nsq = 0u;
        if (nm == 1u) {
            const uint64_t foff0 = l_off + uint64_t(h.miss_eids[0]) * kExpertBytes;
            uint64_t rem = kExpertBytes;
            uint64_t rel = 0ull;
            while (rem > 0ull) {
                uint32_t clen = static_cast<uint32_t>(std::min<uint64_t>(kMdtsStripe, rem));
                sqes[nsq++] = {scratch_base + rel, clen, foff0 + rel, bidx};
                rel += clen;
                rem -= clen;
            }
        } else if (nm == 2u) {
            for (uint32_t i = 0u; i < 2u; i++) {
                uint8_t* dst_i = scratch_base + uint64_t(i) * kExpertBytes;
                const uint64_t foff_i = l_off + uint64_t(h.miss_eids[i]) * kExpertBytes;
                uint64_t rem = kExpertBytes;
                uint64_t rel = 0ull;
                while (rem > 0ull) {
                    uint32_t clen = static_cast<uint32_t>(std::min<uint64_t>(kMdtsStripe2, rem));
                    sqes[nsq++] = {dst_i + rel, clen, foff_i + rel, bidx};
                    rel += clen;
                    rem -= clen;
                }
            }
        } else {
            for (uint32_t i = 0u; i < nm; i++) {
                sqes[nsq++] = {scratch_base + uint64_t(i) * kExpertBytes,
                               static_cast<uint32_t>(kExpertBytes),
                               l_off + uint64_t(h.miss_eids[i]) * kExpertBytes,
                               bidx};
            }
        }

        if (!uring_.submit_async(data_fd_, sqes, nsq)) {
            ring_faulted_.store(true, std::memory_order_release);
            uring_.close_ring();
            return false;
        }

        h.num_miss  = nm;
        h.num_sqes  = nsq;
        h.in_flight = true;
        prefill_active_.fetch_add(1u, std::memory_order_release);
        return true;
    }

    // Wave-2 Double-Buffered Async Prefill Pipeline (Stage B: wait + release-publish slot ptrs):
    bool finish_prefill_batch_async(PrefillBatchHandle& h, bool* out_used_scratch = nullptr) {
        using namespace tp4_rt_detail;
        if (out_used_scratch) *out_used_scratch = false;
        if (!h.in_flight) return true;
        h.in_flight = false;

        std::lock_guard<std::mutex> lk(io_mtx_);
        auto dec_pf = [&]() {
            if (prefill_active_.load(std::memory_order_relaxed) > 0u) {
                prefill_active_.fetch_sub(1u, std::memory_order_release);
            }
        };
        if (ring_faulted_.load(std::memory_order_acquire)) { dec_pf(); return false; }

        bool io_ok = uring_.wait_async(h.num_sqes, uring_spin_cq_);
        dec_pf();
        last_io_ns_.store(now_ns(), std::memory_order_release);
        if (!io_ok) {
            ring_faulted_.store(true, std::memory_order_release);
            uring_.close_ring();
            return false;
        }

        auto* scratch_base = static_cast<uint8_t*>(prefill_scratch_slabs_[h.bank].ptr);
        const uint8_t** bank_ptrs = prefill_slot_ptrs_[h.bank];
        for (uint32_t i = 0u; i < h.num_miss; i++) {
            __atomic_store_n(&bank_ptrs[h.miss_eids[i]],
                             static_cast<const uint8_t*>(scratch_base + uint64_t(i) * kExpertBytes),
                             __ATOMIC_RELEASE);
        }

        auto t1 = std::chrono::steady_clock::now();
        total_nvme_us_ += std::chrono::duration<double, std::micro>(t1 - h.t0).count();
        last_prefill_used_scratch_ = true;
        if (out_used_scratch) *out_used_scratch = true;
        maybe_log_stats();
        return true;
    }

    // Synchronous convenience wrapper (100% deterministic, zero decode-LRU eviction, safe for 0 misses).
    bool ensure_prefill_batch_resident(uint32_t moe_layer_idx,
                                       const uint32_t* eids,
                                       uint32_t count,
                                       bool* out_used_scratch = nullptr,
                                       uint32_t bank = 0u) {
        PrefillBatchHandle h{};
        if (!start_prefill_batch_async(moe_layer_idx, bank, eids, count, h)) return false;
        return finish_prefill_batch_async(h, out_used_scratch);
    }

    // Deterministic lockstep ensure (fallback / non-graph path): all 4 ranks pass identical expert IDs -> identical LRU state!
    bool ensure_experts_resident(uint32_t moe_layer_idx, const uint32_t* eids, uint32_t count) {
        using namespace tp4_rt_detail;
        wait_proxy_idle();
        std::lock_guard<std::mutex> lk(io_mtx_);

        if (ring_faulted_.load(std::memory_order_acquire)) return false;
        if (moe_layer_idx >= kNumMoeLayers) return false;
        if (count == 0u) return true;

        // 1. Exact O(count + 896) bitmap deduplication in ascending order (never truncates wide steps!)
        uint64_t bm[kTp4BitmapWords] = {};
        for (uint32_t i = 0u; i < count; i++) {
            uint32_t e = eids[i];
            if (e < kNumExperts) bm[e >> 6u] |= (1ull << (e & 63u));
        }
        uint32_t uniq[kNumExperts];
        uint32_t nu = 0u;
        for (uint32_t w = 0u; w < kTp4BitmapWords; w++) {
            uint64_t v = bm[w];
            while (v) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(v));
                uniq[nu++] = (w << 6u) | b;
                v &= (v - 1ull);
            }
        }
        if (nu == 0u) return true;
        const uint32_t lcap = layer_cap_[moe_layer_idx];
        if (nu > lcap) {
            std::fprintf(stderr, "[tp4_rt r%u] FATAL: %u unique experts > layer_cap=%u at layer %u\n",
                         rank_, nu, lcap, moe_layer_idx);
            return false;
        }

        auto& dir = dirs_[moe_layer_idx];
        uint32_t misses[kNumExperts];
        uint32_t nm = 0u;
        uint32_t touched_slots[kNumExperts];
        uint32_t nt = 0u;

        // 2. Lookup & pin active hits in_use so no eviction in this step touches them
        for (uint32_t i = 0u; i < nu; i++) {
            uint32_t e = uniq[i];
            int32_t sl = dir.slot_of[e];
            if (sl >= 0) {
                dir.in_use[sl] = 1u;
                dir.last_used[sl] = dir.tick++;
                touched_slots[nt++] = static_cast<uint32_t>(sl);
            } else {
                misses[nm++] = e;
            }
        }

        total_calls_++;
        total_lookups_ += nu;
        total_misses_  += nm;
        if (!dump_hotset_path_.empty()) {
            auto& lf = freq_[moe_layer_idx];
            for (uint32_t i = 0u; i < nu; i++) lf[uniq[i]]++;
            dump_hotset_updates_++;
            if (moe_layer_idx == kNumMoeLayers - 1u && ((++dump_hotset_steps_ % 500ull) == 0ull)) {
                dump_hotset_file();
            }
        }

        if (nm == 0u) {
            for (uint32_t i = 0u; i < nt; i++) dir.in_use[touched_slots[i]] = 0u;
            maybe_log_stats();
            return true;
        }

        // 3. Evict victims in deterministic ascending order of missed expert IDs & DMA via io_uring
        return evict_and_fill_locked(moe_layer_idx, misses, nm, touched_slots, nt);
    }

    bool ensure_groups_resident(uint32_t moe_layer_idx,
                                const ActiveExpertGroup* d_groups,
                                const uint32_t* d_num_groups,
                                uint32_t max_groups,
                                cudaStream_t stream) {
        if (ring_faulted_.load(std::memory_order_acquire) || moe_layer_idx >= tp4_rt_detail::kNumMoeLayers) return false;
        if (max_groups == 0u) return true;
        const uint32_t copy_cap = std::min<uint32_t>(max_groups, 1024u);
        if (cudaMemcpyAsync(h_pinned_ng_, d_num_groups, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            return false;
        if (cudaMemcpyAsync(h_pinned_groups_, d_groups, size_t(copy_cap) * sizeof(ActiveExpertGroup), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        uint32_t ng = *h_pinned_ng_;
        if (ng == 0u) return true;
        if (ng > copy_cap) ng = copy_cap;
        uint32_t eids[1024];
        for (uint32_t i = 0u; i < ng; i++) eids[i] = h_pinned_groups_[i].expert_id;
        return ensure_experts_resident(moe_layer_idx, eids, ng);
    }

    void maybe_log_stats() {
        if (rank_ == 0u && total_calls_ > 0u && (total_calls_ % 2300u) == 0u) {
            double hit_pct = 100.0 * double(total_lookups_ - total_misses_) / double(std::max<uint64_t>(total_lookups_, 1u));
            double ms_per_step = (total_nvme_us_ / 1000.0) / std::max(1.0, double(total_calls_) / 92.0);
            if (lookahead_max_ > 0u) {
                const uint64_t pf_sub = total_pf_submitted_.load(std::memory_order_relaxed);
                const uint64_t pf_hit = total_pf_hits_.load(std::memory_order_relaxed);
                const double pf_pct = 100.0 * double(pf_hit) / double(std::max<uint64_t>(pf_sub, 1ull));
                std::fprintf(stderr,
                             "[tp4_rt r0] stats: steps=%llu lookups=%llu misses=%llu hit=%.2f%% avg_nvme=%.2f ms/step "
                             "pf_sub=%llu pf_hit=%llu (%.1f%%)\n",
                             static_cast<unsigned long long>(total_calls_ / 92u),
                             static_cast<unsigned long long>(total_lookups_),
                             static_cast<unsigned long long>(total_misses_),
                             hit_pct, ms_per_step,
                             static_cast<unsigned long long>(pf_sub),
                             static_cast<unsigned long long>(pf_hit), pf_pct);
            } else {
                std::fprintf(stderr,
                             "[tp4_rt r0] stats: steps=%llu lookups=%llu misses=%llu hit=%.2f%% avg_nvme=%.2f ms/step\n",
                             static_cast<unsigned long long>(total_calls_ / 92u),
                             static_cast<unsigned long long>(total_lookups_),
                             static_cast<unsigned long long>(total_misses_),
                             hit_pct, ms_per_step);
            }
        }
    }

private:
    static uint64_t now_ns() { return tp4_rt_detail::steady_now_ns(); }

    // Submits NVMe O_DIRECT READ_FIXED requests for `nm` missed experts into split layer slabs (2*l / 2*l+1).
    bool submit_expert_reads(uint32_t moe_layer_idx,
                             const uint32_t* miss_eids,
                             const uint32_t* slots,
                             uint32_t nm) {
        using namespace tp4_rt_detail;
        if (nm == 0u) return true;
        const uint64_t l_off = moe_file_offs_[moe_layer_idx];
        if (nm == 1u) {
            // Calibrated GB10 MDTS-128K striping for k=1: 11x128 KiB + 1x112 KiB = 1520 KiB (12 SQEs)
            RawUring::ReadReq sqes[12];
            const uint32_t sl0 = slots[0];
            uint8_t* dst0 = slot_ptr(moe_layer_idx, sl0);
            const uint16_t bidx0 = static_cast<uint16_t>(slot_buf_index(moe_layer_idx, sl0));
            const uint64_t foff0 = l_off + uint64_t(miss_eids[0]) * kExpertBytes;
            uint64_t rem = kExpertBytes;
            uint64_t rel = 0ull;
            uint32_t nsq = 0u;
            while (rem > 0ull) {
                uint32_t clen = static_cast<uint32_t>(std::min<uint64_t>(kMdtsStripe, rem));
                sqes[nsq++] = {dst0 + rel, clen, foff0 + rel, bidx0};
                rel += clen;
                rem -= clen;
            }
            return uring_.submit_and_wait(data_fd_, sqes, nsq, uring_spin_cq_);
        }
        if (nm == 2u) {
            // Calibrated GB10 256K striping for k=2: 2 x (5x256 KiB + 1x240 KiB) = 12 SQEs
            RawUring::ReadReq sqes[12];
            uint32_t nsq = 0u;
            for (uint32_t i = 0u; i < 2u; i++) {
                const uint32_t sl_i = slots[i];
                uint8_t* dst_i = slot_ptr(moe_layer_idx, sl_i);
                const uint16_t bidx_i = static_cast<uint16_t>(slot_buf_index(moe_layer_idx, sl_i));
                const uint64_t foff_i = l_off + uint64_t(miss_eids[i]) * kExpertBytes;
                uint64_t rem = kExpertBytes;
                uint64_t rel = 0ull;
                while (rem > 0ull) {
                    uint32_t clen = static_cast<uint32_t>(std::min<uint64_t>(kMdtsStripe2, rem));
                    sqes[nsq++] = {dst_i + rel, clen, foff_i + rel, bidx_i};
                    rel += clen;
                    rem -= clen;
                }
            }
            return uring_.submit_and_wait(data_fd_, sqes, nsq, uring_spin_cq_);
        }
        // k >= 3: 1x1520 KiB READ_FIXED per miss (fits up to 64-slot batches inside kRingEntries=128)
        bool io_ok = true;
        RawUring::ReadReq sqes[64];
        for (uint32_t off = 0u; off < nm && io_ok; off += 64u) {
            uint32_t batch = std::min<uint32_t>(64u, nm - off);
            for (uint32_t i = 0u; i < batch; i++) {
                const uint32_t idx = off + i;
                const uint32_t sl  = slots[idx];
                sqes[i] = {slot_ptr(moe_layer_idx, sl),
                           static_cast<uint32_t>(kExpertBytes),
                           l_off + uint64_t(miss_eids[idx]) * kExpertBytes,
                           static_cast<uint16_t>(slot_buf_index(moe_layer_idx, sl))};
            }
            io_ok = uring_.submit_and_wait(data_fd_, sqes, batch, uring_spin_cq_);
        }
        return io_ok;
    }

    void free_lookahead_sketch() {
        lookahead_ready_.store(false, std::memory_order_release);
        if (d_sketch_w_)    { cudaFree(d_sketch_w_);    d_sketch_w_    = nullptr; }
        if (d_sketch_cols_) { cudaFree(d_sketch_cols_); d_sketch_cols_ = nullptr; }
        if (d_sketch_bias_) { cudaFree(d_sketch_bias_); d_sketch_bias_ = nullptr; }
        lookahead_sketch_bytes_ = 0u;
    }

    int32_t find_probation_slot_locked(uint32_t moe_layer_idx, uint32_t eid) const {
        using namespace tp4_rt_detail;
        if (!probation_slab_.ptr) return -1;
        for (uint32_t s = 0u; s < kProbationSlots; s++) {
            if (probation_[s].valid && probation_[s].layer_idx == moe_layer_idx && probation_[s].eid == eid) {
                return static_cast<int32_t>(s);
            }
        }
        return -1;
    }

    // Drain or non-blocking poll any in-flight lookahead prefetch (caller holds io_mtx_).
    void finish_inflight_prefetch_locked(bool blocking) {
        using namespace tp4_rt_detail;
        uint32_t rem = pf_inflight_sqes_.load(std::memory_order_acquire);
        if (rem == 0u) return;
        if (blocking) {
            if (!uring_.wait_async(rem, uring_spin_cq_)) {
                pf_inflight_ok_ = false;
                ring_faulted_.store(true, std::memory_order_release);
                uring_.close_ring();
            }
            rem = 0u;
        } else {
            uring_.poll_async(rem, pf_inflight_ok_);
        }
        pf_inflight_sqes_.store(rem, std::memory_order_release);
        if (rem == 0u) {
            last_io_ns_.store(now_ns(), std::memory_order_release);
            if (pf_inflight_ok_) {
                for (uint32_t i = 0u; i < pf_inflight_count_; i++) {
                    auto& ps = probation_[pf_inflight_slots_[i]];
                    ps.layer_idx = pf_inflight_layer_;
                    ps.eid       = pf_inflight_eids_[i];
                    ps.tick      = ++probation_tick_;
                    ps.valid     = true;
                }
            }
            pf_inflight_count_ = 0u;
        }
    }

    // Launch non-blocking lookahead prefetch into 12 MiB probation VMM slab (never touches LRU!).
    void start_lookahead_prefetch_locked(uint32_t target_layer, const uint32_t* eids, uint32_t count) {
        using namespace tp4_rt_detail;
        if (!probation_slab_.ptr || ring_faulted_.load(std::memory_order_acquire)) return;
        if (target_layer >= kNumMoeLayers || count == 0u) return;
        if (pf_inflight_sqes_.load(std::memory_order_acquire) > 0u) {
            finish_inflight_prefetch_locked(/*blocking=*/false);
            if (pf_inflight_sqes_.load(std::memory_order_acquire) > 0u ||
                ring_faulted_.load(std::memory_order_acquire)) return;  // Keep ring clean; never pile up speculative I/Os
        }

        const uint32_t max_k = std::min<uint32_t>(count, std::min<uint32_t>(lookahead_max_, kTp4LookaheadMaxK));
        uint32_t to_pf[kTp4LookaheadMaxK];
        uint32_t np = 0u;
        const auto& dir = dirs_[target_layer];
        for (uint32_t i = 0u; i < max_k; i++) {
            const uint32_t e = eids[i];
            if (e >= kNumExperts) continue;
            if (dir.slot_of[e] >= 0) continue;  // Already resident in lockstep LRU
            bool dup = false;
            for (uint32_t j = 0u; j < np; j++) { if (to_pf[j] == e) { dup = true; break; } }
            if (dup) continue;
            int32_t existing = find_probation_slot_locked(target_layer, e);
            if (existing >= 0) {
                probation_[existing].tick = ++probation_tick_;
                continue;  // Already cached in probation RAM!
            }
            to_pf[np++] = e;
        }
        if (np == 0u) return;

        // Pick np LRU probation slots and immediately invalidate them before DMA starts
        uint32_t chosen[kTp4LookaheadMaxK];
        for (uint32_t i = 0u; i < np; i++) {
            uint32_t best = 0u;
            uint64_t best_tick = UINT64_MAX;
            for (uint32_t s = 0u; s < kProbationSlots; s++) {
                bool taken = false;
                for (uint32_t j = 0u; j < i; j++) { if (chosen[j] == s) { taken = true; break; } }
                if (taken) continue;
                const uint64_t key = probation_[s].valid ? probation_[s].tick : 0ull;
                if (key < best_tick) {
                    best_tick = key;
                    best = s;
                }
            }
            probation_[best].valid = false;
            chosen[i] = best;
        }

        auto* prob_base = static_cast<uint8_t*>(probation_slab_.ptr);
        const uint64_t l_off = moe_file_offs_[target_layer];
        RawUring::ReadReq sqes[12];
        uint32_t nsq = 0u;
        if (np == 1u) {
            uint8_t* dst0 = prob_base + uint64_t(chosen[0]) * kExpertBytes;
            const uint64_t foff0 = l_off + uint64_t(to_pf[0]) * kExpertBytes;
            uint64_t rem = kExpertBytes;
            uint64_t rel = 0ull;
            while (rem > 0ull) {
                uint32_t clen = static_cast<uint32_t>(std::min<uint64_t>(kMdtsStripe, rem));
                sqes[nsq++] = {dst0 + rel, clen, foff0 + rel, kProbationBufIdx};
                rel += clen;
                rem -= clen;
            }
        } else {
            for (uint32_t i = 0u; i < np; i++) {
                sqes[nsq++] = {prob_base + uint64_t(chosen[i]) * kExpertBytes,
                               static_cast<uint32_t>(kExpertBytes),
                               l_off + uint64_t(to_pf[i]) * kExpertBytes,
                               kProbationBufIdx};
            }
        }

        if (!uring_.submit_async(data_fd_, sqes, nsq)) {
            lookahead_ready_.store(false, std::memory_order_release);
            ring_faulted_.store(true, std::memory_order_release);
            uring_.close_ring();
            return;
        }
        pf_inflight_layer_ = target_layer;
        pf_inflight_count_ = np;
        pf_inflight_sqes_.store(nsq, std::memory_order_release);
        pf_inflight_ok_    = true;
        for (uint32_t i = 0u; i < np; i++) {
            pf_inflight_eids_[i]  = to_pf[i];
            pf_inflight_slots_[i] = chosen[i];
        }
        total_pf_submitted_.fetch_add(np, std::memory_order_relaxed);
    }

    // Shared eviction + probation-hit RAM copy / NVMe fill + slot_ptrs release commit
    // (caller holds io_mtx_ and has pinned hits in_use). 100% deterministic lockstep LRU!
    bool evict_and_fill_locked(uint32_t moe_layer_idx,
                               const uint32_t* misses,
                               uint32_t nm,
                               uint32_t* touched_slots,
                               uint32_t& nt) {
        using namespace tp4_rt_detail;
        auto t0 = std::chrono::steady_clock::now();
        // Drain any in-flight lookahead prefetch FIRST so newly completed experts become probation hits
        // and the io_uring CQ is 100% empty before submitting demand reads!
        if (pf_inflight_sqes_.load(std::memory_order_acquire) > 0u) {
            finish_inflight_prefetch_locked(/*blocking=*/true);
        }

        auto& dir = dirs_[moe_layer_idx];
        if (ring_faulted_.load(std::memory_order_acquire)) {
            for (uint32_t j = 0u; j < nt; j++) dir.in_use[touched_slots[j]] = 0u;
            return false;
        }
        const uint64_t l_off = moe_file_offs_[moe_layer_idx];

        uint32_t fill_slots[kNumExperts];
        for (uint32_t i = 0u; i < nm; i++) {
            int32_t victim = dir.pick_victim();
            if (victim < 0) {
                for (uint32_t j = 0u; j < nt; j++) dir.in_use[touched_slots[j]] = 0u;
                std::fprintf(stderr, "[tp4_rt r%u] FATAL: no free victim slot at layer %u\n", rank_, moe_layer_idx);
                return false;
            }
            uint32_t vs = static_cast<uint32_t>(victim);
            uint16_t old_eid = dir.eid_of_slot[vs];
            if (old_eid < kNumExperts) {
                dir.slot_of[old_eid] = -1;
                __atomic_store_n(&slot_ptrs_[uint64_t(moe_layer_idx) * kNumExperts + old_eid],
                                 static_cast<const uint8_t*>(nullptr), __ATOMIC_RELEASE);
            }
            dir.in_use[vs] = 1u;
            touched_slots[nt++] = vs;
            fill_slots[i] = vs;
        }

        // Partition demand misses into probation RAM hits (~15-30 us memcpy) vs true NVMe misses
        uint32_t nvme_eids[kNumExperts];
        uint32_t nvme_slots[kNumExperts];
        uint32_t n_nvme = 0u;
        uint32_t prob_dst_slots[kProbationSlots];
        uint32_t prob_src_slots[kProbationSlots];
        uint32_t n_prob = 0u;

        if (probation_slab_.ptr != nullptr) {
            for (uint32_t i = 0u; i < nm; i++) {
                int32_t ps = find_probation_slot_locked(moe_layer_idx, misses[i]);
                if (ps >= 0 && n_prob < kProbationSlots) {
                    prob_dst_slots[n_prob] = fill_slots[i];
                    prob_src_slots[n_prob] = static_cast<uint32_t>(ps);
                    probation_[ps].valid = false;
                    n_prob++;
                } else {
                    nvme_eids[n_nvme]  = misses[i];
                    nvme_slots[n_nvme] = fill_slots[i];
                    n_nvme++;
                }
            }
        } else {
            for (uint32_t i = 0u; i < nm; i++) {
                nvme_eids[i]  = misses[i];
                nvme_slots[i] = fill_slots[i];
            }
            n_nvme = nm;
        }

        auto copy_probation_hits = [&]() {
            if (n_prob == 0u) return;
            const auto* prob_base = static_cast<const uint8_t*>(probation_slab_.ptr);
            for (uint32_t i = 0u; i < n_prob; i++) {
                std::memcpy(slot_ptr(moe_layer_idx, prob_dst_slots[i]),
                            prob_base + uint64_t(prob_src_slots[i]) * kExpertBytes,
                            kExpertBytes);
            }
            total_pf_hits_.fetch_add(n_prob, std::memory_order_relaxed);
        };

        bool io_ok = true;
        if (n_nvme == 0u) {
            copy_probation_hits();
        } else if (n_prob > 0u && n_nvme <= 64u) {
            // Overlap probation RAM memcpy on CPU with NVMe DMA in hardware!
            RawUring::ReadReq sqes[64];
            uint32_t nsq = 0u;
            if (n_nvme == 1u) {
                const uint32_t sl0 = nvme_slots[0];
                uint8_t* dst0 = slot_ptr(moe_layer_idx, sl0);
                const uint16_t bidx0 = static_cast<uint16_t>(slot_buf_index(moe_layer_idx, sl0));
                const uint64_t foff0 = l_off + uint64_t(nvme_eids[0]) * kExpertBytes;
                uint64_t rem = kExpertBytes;
                uint64_t rel = 0ull;
                while (rem > 0ull) {
                    uint32_t clen = static_cast<uint32_t>(std::min<uint64_t>(kMdtsStripe, rem));
                    sqes[nsq++] = {dst0 + rel, clen, foff0 + rel, bidx0};
                    rel += clen;
                    rem -= clen;
                }
            } else {
                for (uint32_t i = 0u; i < n_nvme; i++) {
                    const uint32_t sl = nvme_slots[i];
                    sqes[nsq++] = {slot_ptr(moe_layer_idx, sl),
                                   static_cast<uint32_t>(kExpertBytes),
                                   l_off + uint64_t(nvme_eids[i]) * kExpertBytes,
                                   static_cast<uint16_t>(slot_buf_index(moe_layer_idx, sl))};
                }
            }
            if (!uring_.submit_async(data_fd_, sqes, nsq)) {
                io_ok = false;
            } else {
                copy_probation_hits();
                io_ok = uring_.wait_async(nsq);
            }
        } else {
            copy_probation_hits();
            io_ok = submit_expert_reads(moe_layer_idx, nvme_eids, nvme_slots, n_nvme);
        }

        for (uint32_t i = 0u; i < nm; i++) {
            const uint32_t eid = misses[i];
            const uint32_t sl  = fill_slots[i];
            if (io_ok) {
                dir.slot_of[eid] = static_cast<int32_t>(sl);
                dir.eid_of_slot[sl] = static_cast<uint16_t>(eid);
                dir.last_used[sl] = dir.tick++;
                __atomic_store_n(&slot_ptrs_[uint64_t(moe_layer_idx) * kNumExperts + eid],
                                 static_cast<const uint8_t*>(slot_ptr(moe_layer_idx, sl)),
                                 __ATOMIC_RELEASE);
            } else {
                dir.eid_of_slot[sl] = 0xFFFFu;
                dir.last_used[sl] = 0ull;
            }
        }
        for (uint32_t i = 0u; i < nt; i++) dir.in_use[touched_slots[i]] = 0u;

        if (!io_ok) {
            ring_faulted_.store(true, std::memory_order_release);
            uring_.close_ring();
        }
        auto t1 = std::chrono::steady_clock::now();
        total_nvme_us_ += std::chrono::duration<double, std::micro>(t1 - t0).count();
        last_io_ns_.store(now_ns(), std::memory_order_release);
        maybe_log_stats();
        return io_ok;
    }

    void apst_keepalive_loop() {
        using namespace tp4_rt_detail;
        while (!keepalive_stop_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (keepalive_stop_.load(std::memory_order_acquire)) break;
            const uint64_t now  = now_ns();
            const uint64_t last = last_io_ns_.load(std::memory_order_acquire);
            if (now >= last && (now - last) >= kApstKeepaliveNs) {
                if (keepalive_fd_ >= 0 && keepalive_buf_) {
                    ssize_t n = ::pread(keepalive_fd_, keepalive_buf_, 4096u, 0);
                    (void)n;
                }
                last_io_ns_.store(now_ns(), std::memory_order_release);
            }
        }
    }

    void async_proxy_loop() {
        using namespace tp4_rt_detail;
        uint64_t last_seq = proxy_last_seq_.load(std::memory_order_acquire);
        uint64_t last_active_ns = now_ns();

        while (!proxy_stop_.load(std::memory_order_acquire)) {
            // 1. Real demand requests ALWAYS take absolute priority!
            const uint64_t req = __atomic_load_n(&doorbell_->req_seq, __ATOMIC_ACQUIRE);
            if (req > last_seq) {
                handle_proxy_request(req);
                last_seq = req;
                proxy_last_seq_.store(last_seq, std::memory_order_release);
                last_active_ns = now_ns();
                continue;
            }

            // 2. Non-blocking CQE reap for any in-flight lookahead prefetch (0 syscalls)
            if (pf_inflight_sqes_.load(std::memory_order_acquire) > 0u) {
                std::unique_lock<std::mutex> lk(io_mtx_, std::try_to_lock);
                if (lk.owns_lock()) {
                    finish_inflight_prefetch_locked(/*blocking=*/false);
                    if (pf_inflight_sqes_.load(std::memory_order_acquire) == 0u) last_active_ns = now_ns();
                }
            }

            // 3. Opportunistic non-blocking lookahead prefetch ONLY when idle & no prefill active
            if (lookahead_ready_.load(std::memory_order_acquire) &&
                prefill_active_.load(std::memory_order_acquire) == 0u) {
                const uint64_t last_pf = proxy_last_pf_seq_.load(std::memory_order_acquire);
                const uint64_t s1 = __atomic_load_n(&doorbell_->prefetch_seq, __ATOMIC_ACQUIRE);
                if (s1 > last_pf && (s1 & 1ull) == 0ull) {
                    const uint32_t pl = doorbell_->prefetch_layer;
                    const uint32_t pc = doorbell_->prefetch_count;
                    uint32_t pe[kTp4LookaheadMaxK];
                    for (uint32_t i = 0u; i < kTp4LookaheadMaxK; i++) pe[i] = doorbell_->prefetch_eids[i];
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    const uint64_t s2 = __atomic_load_n(&doorbell_->prefetch_seq, __ATOMIC_ACQUIRE);
                    const uint64_t req_now = __atomic_load_n(&doorbell_->req_seq, __ATOMIC_ACQUIRE);
                    if (s1 == s2 && req_now == last_seq) {
                        proxy_last_pf_seq_.store(s2, std::memory_order_release);
                        if (pl < kNumMoeLayers && pc > 0u && pc <= kTp4LookaheadMaxK) {
                            std::unique_lock<std::mutex> lk(io_mtx_, std::try_to_lock);
                            if (lk.owns_lock() && prefill_active_.load(std::memory_order_acquire) == 0u) {
                                start_lookahead_prefetch_locked(pl, pe, pc);
                                last_active_ns = now_ns();
                            }
                        }
                        continue;
                    }
                }
            }

            if (now_ns() - last_active_ns < kProxySpinBudgetNs) {
                cpu_relax();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

    void handle_proxy_request(uint64_t req_seq) {
        using namespace tp4_rt_detail;
        std::lock_guard<std::mutex> lk(io_mtx_);

        const uint32_t l = doorbell_->layer_idx;
        if (ring_faulted_.load(std::memory_order_acquire) || l >= kNumMoeLayers) {
            __atomic_store_n(&doorbell_->fault, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&doorbell_->done_seq, req_seq, __ATOMIC_RELEASE);
            return;
        }

        uint64_t hot_bm[kTp4BitmapWords];
        uint64_t cold_bm[kTp4BitmapWords];
        std::memcpy(hot_bm,  doorbell_->hot_bm,  sizeof(hot_bm));
        std::memcpy(cold_bm, doorbell_->cold_bm, sizeof(cold_bm));

        uint32_t hot_eids[kNumExperts];
        uint32_t cold_eids[kNumExperts];
        uint32_t nh = 0u;
        uint32_t nc = 0u;
        for (uint32_t w = 0u; w < kTp4BitmapWords; w++) {
            uint64_t hv = hot_bm[w];
            while (hv) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(hv));
                hot_eids[nh++] = (w << 6u) | b;
                hv &= (hv - 1ull);
            }
            uint64_t cv = cold_bm[w];
            while (cv) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(cv));
                cold_eids[nc++] = (w << 6u) | b;
                cv &= (cv - 1ull);
            }
        }

        auto& dir = dirs_[l];
        uint32_t touched_slots[kNumExperts];
        uint32_t nt = 0u;
        uint32_t misses[kNumExperts];
        uint32_t nm = 0u;

        // 1. Pin ALL hot experts in_use BEFORE picking any victims so cold evictions NEVER touch hot GPU work!
        for (uint32_t i = 0u; i < nh; i++) {
            const uint32_t e = hot_eids[i];
            const int32_t sl = dir.slot_of[e];
            if (sl >= 0) {
                if (!dir.in_use[sl]) {
                    dir.in_use[sl] = 1u;
                    touched_slots[nt++] = static_cast<uint32_t>(sl);
                }
                dir.last_used[sl] = dir.tick++;
            } else {
                misses[nm++] = e;
            }
        }

        // 2. Gather cold experts (defensively check dir in case already resident)
        for (uint32_t i = 0u; i < nc; i++) {
            const uint32_t e = cold_eids[i];
            const int32_t sl = dir.slot_of[e];
            if (sl >= 0) {
                if (!dir.in_use[sl]) {
                    dir.in_use[sl] = 1u;
                    touched_slots[nt++] = static_cast<uint32_t>(sl);
                }
                dir.last_used[sl] = dir.tick++;
                const uint8_t* dst = static_cast<const uint8_t*>(slot_ptr(l, static_cast<uint32_t>(sl)));
                __atomic_store_n(&slot_ptrs_[uint64_t(l) * kNumExperts + e], dst, __ATOMIC_RELEASE);
            } else {
                misses[nm++] = e;
            }
        }

        total_calls_++;
        total_lookups_ += (nh + nc);
        total_misses_  += nm;
        if (!dump_hotset_path_.empty()) {
            auto& lf = freq_[l];
            for (uint32_t i = 0u; i < nh; i++) lf[hot_eids[i]]++;
            for (uint32_t i = 0u; i < nc; i++) lf[cold_eids[i]]++;
            dump_hotset_updates_++;
            if (l == kNumMoeLayers - 1u && ((++dump_hotset_steps_ % 500ull) == 0ull)) {
                dump_hotset_file();
            }
        }

        bool ok = true;
        if (nm == 0u) {
            for (uint32_t i = 0u; i < nt; i++) dir.in_use[touched_slots[i]] = 0u;
            maybe_log_stats();
        } else {
            const uint32_t lcap = layer_cap_[l];
            if (nt + nm > lcap) {
                for (uint32_t i = 0u; i < nt; i++) dir.in_use[touched_slots[i]] = 0u;
                std::fprintf(stderr, "[tp4_rt r%u] FATAL proxy: %u experts > layer_cap=%u at layer %u\n",
                             rank_, nt + nm, lcap, l);
                ok = false;
            } else {
                ok = evict_and_fill_locked(l, misses, nm, touched_slots, nt);
            }
        }

        if (!ok) {
            ring_faulted_.store(true, std::memory_order_release);
            __atomic_store_n(&doorbell_->fault, 1u, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&doorbell_->done_seq, req_seq, __ATOMIC_RELEASE);
    }

    bool load_boot_meta(const std::string& path,
                        std::vector<LoadedLayer>& /*layers*/,
                        MoeDecodeWhtTable& wht,
                        cudaStream_t stream) {
        using namespace tp4_rt_detail;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::fprintf(stderr, "[tp4_rt r%u] cannot open %s\n", rank_, path.c_str());
            return false;
        }
        const std::streamoff raw_sz = f.tellg();
        if (raw_sz < static_cast<std::streamoff>(sizeof(kimi_tp4::Tp4BootMetaHeader))) return false;
        const size_t fsz = static_cast<size_t>(raw_sz);
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(fsz);
        if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fsz))) return false;

        kimi_tp4::Tp4BootMetaHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        const size_t expected_mags_bytes  = size_t(kNumMoeLayers) * kNumExperts * MOE_DEC_MAG_STRIDE * sizeof(uint16_t);
        const size_t expected_tails_bytes = size_t(kNumMoeLayers) * kSignTailBytes;
        const uint64_t expected_mags_off  = sizeof(hdr);
        const uint64_t expected_tails_off = expected_mags_off + expected_mags_bytes;
        const uint64_t expected_total_sz  = expected_tails_off + expected_tails_bytes;
        if (hdr.magic != kimi_tp4::kBootMetaMagic ||
            hdr.version != 1u ||
            hdr.num_moe_layers != kNumMoeLayers ||
            hdr.num_experts != kNumExperts ||
            hdr.mags_halves_per_expert != MOE_DEC_MAG_STRIDE ||
            hdr.mags_bytes != expected_mags_bytes ||
            hdr.sign_tails_bytes != expected_tails_bytes ||
            hdr.mags_off != expected_mags_off ||
            hdr.sign_tails_off != expected_tails_off ||
            fsz != expected_total_sz) {
            std::fprintf(stderr, "[tp4_rt r%u] invalid tp4_boot_meta.bin header/bounds\n", rank_);
            return false;
        }
        uint64_t got_hash = kimi_tp4::xxh64(buf.data() + sizeof(hdr), fsz - sizeof(hdr), 0ull);
        if (got_hash != hdr.payload_xxh64) {
            std::fprintf(stderr, "[tp4_rt r%u] tp4_boot_meta.bin XXH64 mismatch\n", rank_);
            return false;
        }
        boot_meta_xxh64_ = got_hash;

        // Fable P1-3: Cross-verify all 92 on-disk 4 KiB KMOECS01 sign tails in rank{r}.kimi against tp4_boot_meta.bin
        void* tail_buf = nullptr;
        if (::posix_memalign(&tail_buf, 4096u, kSignTailBytes) != 0 || !tail_buf) {
            std::fprintf(stderr, "[tp4_rt r%u] posix_memalign failed for sign-tail verification\n", rank_);
            return false;
        }
        const uint8_t* meta_tails = buf.data() + hdr.sign_tails_off;
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
            const uint64_t tail_off = moe_file_offs_[l] + uint64_t(kNumExperts) * kExpertBytes;
            const uint8_t* expected_tail = meta_tails + size_t(l) * kSignTailBytes;
            std::string tail_err;
            if (!kimi_tp4::validate_tp4_sign_tail(expected_tail, &tail_err)) {
                std::fprintf(stderr, "[tp4_rt r%u] invalid boot_meta sign tail at moe_layer %u: %s\n",
                             rank_, l, tail_err.c_str());
                std::free(tail_buf);
                return false;
            }
            if (!pread_all_direct(data_fd_, tail_buf, kSignTailBytes, tail_off)) {
                std::fprintf(stderr, "[tp4_rt r%u] failed to read on-disk sign tail at moe_layer %u (off=%llu)\n",
                             rank_, l, static_cast<unsigned long long>(tail_off));
                std::free(tail_buf);
                return false;
            }
            if (std::memcmp(tail_buf, expected_tail, kSignTailBytes) != 0) {
                std::fprintf(stderr, "[tp4_rt r%u] FATAL: tp4_boot_meta.bin sign tail mismatch vs rank%u.kimi at moe_layer %u\n",
                             rank_, rank_, l);
                std::free(tail_buf);
                return false;
            }
        }
        std::free(tail_buf);

        // Upload SignTails (92 * 4096 B = 368 KiB) to GPU
        if (cudaMalloc(&sign_tails_dev_, hdr.sign_tails_bytes) != cudaSuccess) return false;
        if (cudaMemcpyAsync(sign_tails_dev_, meta_tails, hdr.sign_tails_bytes,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;

        // Populate MoeDecodeWhtTable directly (bypassing KIMI_PREFILL_V7 verifier!)
        wht.release();
        constexpr size_t kMaskBytes  = 112u * sizeof(uint32_t);  // 448 B (3584 bits)
        constexpr size_t kLayerMasks = 2u * 512u;                // 512 B aligned in + 512 B aligned out
        const size_t masks_total     = size_t(kNumMoeLayers) * kLayerMasks;
        const size_t xwht_bytes      = size_t(KIMI_MOE_XWHT_ROWS) * KIMI_ROUTED_HIDDEN * sizeof(float);
        const size_t meta_total      = masks_total + xwht_bytes;

        if (cudaMalloc(&wht.meta_mem, meta_total) != cudaSuccess) return false;
        if (cudaMalloc(&wht.mag_mem, hdr.mags_bytes) != cudaSuccess) { wht.release(); return false; }

        std::vector<uint8_t> h_masks(masks_total, 0u);
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
            const uint8_t* t = meta_tails + size_t(l) * kSignTailBytes;
            // KMOECS01 tail layout: [0..447] = signs.in (112 uint32), [448..895] = signs.out (112 uint32)
            std::memcpy(h_masks.data() + size_t(l) * kLayerMasks + 0u,   t + 0u,          kMaskBytes);
            std::memcpy(h_masks.data() + size_t(l) * kLayerMasks + 512u, t + kMaskBytes,  kMaskBytes);
        }
        if (cudaMemcpyAsync(wht.meta_mem, h_masks.data(), masks_total, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemsetAsync(static_cast<uint8_t*>(wht.meta_mem) + masks_total, 0, xwht_bytes, stream) != cudaSuccess ||
            cudaMemcpyAsync(wht.mag_mem, buf.data() + hdr.mags_off, hdr.mags_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            wht.release();
            return false;
        }

        float* x_wht = reinterpret_cast<float*>(static_cast<uint8_t*>(wht.meta_mem) + masks_total);
        constexpr size_t kLayerMagsBytes = size_t(kNumExperts) * MOE_DEC_MAG_STRIDE * sizeof(__half);
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
            auto& lw = wht.layer[l + 1u];
            lw.x_wht         = x_wht;
            lw.sign_in_mask  = reinterpret_cast<const uint32_t*>(static_cast<uint8_t*>(wht.meta_mem) + size_t(l) * kLayerMasks + 0u);
            lw.sign_out_mask = reinterpret_cast<const uint32_t*>(static_cast<uint8_t*>(wht.meta_mem) + size_t(l) * kLayerMasks + 512u);
            lw.mags          = reinterpret_cast<const __half*>(static_cast<uint8_t*>(wht.mag_mem) + size_t(l) * kLayerMagsBytes);
        }
        wht.bytes    = meta_total + hdr.mags_bytes;
        wht.n_moe    = kNumMoeLayers;
        wht.n_in_ok  = kNumMoeLayers;
        wht.n_out_ok = kNumMoeLayers;
        wht.error    = cudaSuccess;
        return true;
    }

    static bool load_hotset_order(const std::string& path,
                                  std::vector<std::array<uint16_t, tp4_rt_detail::kNumExperts>>& out_order) {
        using namespace tp4_rt_detail;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        size_t fsz = static_cast<size_t>(f.tellg());
        const size_t expected = 32u + size_t(kNumMoeLayers) * 2u + size_t(kNumMoeLayers) * kNumExperts * 2u;
        if (fsz != expected) return false;
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(fsz);
        if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fsz))) return false;
        uint64_t magic = 0;
        uint32_t ver = 0, nl = 0, ne = 0;
        std::memcpy(&magic, buf.data() + 0, 8);
        std::memcpy(&ver,   buf.data() + 8, 4);
        std::memcpy(&nl,    buf.data() + 12, 4);
        std::memcpy(&ne,    buf.data() + 16, 4);
        if (magic != kHotsetMagic || ver != 1u || nl != kNumMoeLayers || ne != kNumExperts) return false;

        std::vector<std::array<uint16_t, kNumExperts>> tmp(kNumMoeLayers);
        const uint16_t* base_u16 = reinterpret_cast<const uint16_t*>(buf.data() + 32u);
        constexpr size_t kLayerRecU16 = 1u + kNumExperts;  // [uint16_t layer_cap, uint16_t eids[896]]
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
            const uint16_t* ranks = base_u16 + size_t(l) * kLayerRecU16 + 1u;
            std::array<uint8_t, kNumExperts> seen{};
            for (uint32_t s = 0u; s < kNumExperts; s++) {
                uint16_t e = ranks[s];
                if (e >= kNumExperts || seen[e]) return false;
                seen[e] = 1u;
                tmp[l][s] = e;
            }
        }
        out_order = std::move(tmp);
        return true;
    }

    bool dump_hotset_file() const {
        using namespace tp4_rt_detail;
        if (dump_hotset_path_.empty()) return false;
        constexpr size_t kLayerRecU16 = 1u + kNumExperts;  // [uint16_t layer_cap, uint16_t eids[896]]
        const size_t total_bytes = 32u + size_t(kNumMoeLayers) * kLayerRecU16 * sizeof(uint16_t);
        std::vector<uint8_t> buf(total_bytes, 0u);

        const uint64_t magic = kHotsetMagic;
        const uint32_t ver   = 1u;
        const uint32_t nl    = kNumMoeLayers;
        const uint32_t ne    = kNumExperts;
        const uint32_t hcap  = cap_;
        const uint32_t hpin  = pin_;
        const uint32_t rsv   = 0u;
        std::memcpy(buf.data() + 0,  &magic, 8);
        std::memcpy(buf.data() + 8,  &ver,   4);
        std::memcpy(buf.data() + 12, &nl,    4);
        std::memcpy(buf.data() + 16, &ne,    4);
        std::memcpy(buf.data() + 20, &hcap,  4);
        std::memcpy(buf.data() + 24, &hpin,  4);
        std::memcpy(buf.data() + 28, &rsv,   4);

        uint16_t* base_u16 = reinterpret_cast<uint16_t*>(buf.data() + 32u);
        std::array<uint16_t, kNumExperts> perm{};
        for (uint32_t l = 0u; l < kNumMoeLayers; l++) {
            const auto& lf = freq_[l];
            for (uint32_t e = 0u; e < kNumExperts; e++) perm[e] = static_cast<uint16_t>(e);
            std::stable_sort(perm.begin(), perm.end(), [&](uint16_t a, uint16_t b) {
                return lf[a] > lf[b];
            });
            uint16_t* rec = base_u16 + size_t(l) * kLayerRecU16;
            rec[0] = static_cast<uint16_t>(layer_cap_[l]);
            std::memcpy(rec + 1u, perm.data(), kNumExperts * sizeof(uint16_t));
        }

        const std::string tmp_path = dump_hotset_path_ + ".tmp";
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f || !f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
            std::fprintf(stderr, "[tp4_rt r%u] WARN: failed writing hotset dump %s\n", rank_, tmp_path.c_str());
            return false;
        }
        f.flush();
        f.close();
        if (::rename(tmp_path.c_str(), dump_hotset_path_.c_str()) != 0) {
            std::fprintf(stderr, "[tp4_rt r%u] WARN: failed renaming %s -> %s: %s\n",
                         rank_, tmp_path.c_str(), dump_hotset_path_.c_str(), std::strerror(errno));
            return false;
        }
        std::fprintf(stderr, "[tp4_rt r%u] dumped KTP4HOT1 hotset -> %s (steps=%llu, updates=%llu, cap=%u, %zu B)\n",
                     rank_, dump_hotset_path_.c_str(),
                     static_cast<unsigned long long>(dump_hotset_steps_),
                     static_cast<unsigned long long>(dump_hotset_updates_),
                     cap_, total_bytes);
        return true;
    }

    uint32_t rank_             = 0u;
    uint32_t cap_              = 600u;
    uint32_t pin_              = 0u;
    bool     nonuniform_caps_  = true;
    uint32_t min_layer_cap_    = 600u;
    uint32_t max_layer_cap_    = 600u;
    uint32_t min_layer_pin_    = 0u;
    uint32_t max_layer_pin_    = 0u;
    uint32_t split_slab_count_ = 0u;
    std::array<uint32_t, tp4_rt_detail::kNumMoeLayers> layer_cap_{};
    std::array<uint32_t, tp4_rt_detail::kNumMoeLayers> layer_pin_{};
    uint64_t boot_meta_xxh64_  = 0ull;
    uint64_t residency_digest_ = 0ull;
    int      data_fd_ = -1;
    int      keepalive_fd_ = -1;
    void*    keepalive_buf_ = nullptr;
    void*    uring_reserved_buf_ = nullptr;
    std::array<uint64_t, tp4_rt_detail::kNumMoeLayers> moe_file_offs_{};
    std::array<tp4_rt_detail::VmmHostSlab, tp4_rt_detail::kNumMoeLayers> layer_slabs0_{};
    std::array<tp4_rt_detail::VmmHostSlab, tp4_rt_detail::kNumMoeLayers> layer_slabs1_{};
    std::array<tp4_rt_detail::VmmHostSlab, tp4_rt_detail::kPrefillScratchBanks> prefill_scratch_slabs_{};
    tp4_rt_detail::VmmHostSlab prefill_slot_ptrs_slab_{};
    tp4_rt_detail::VmmHostSlab slot_ptrs_slab_{};
    tp4_rt_detail::VmmHostSlab doorbell_slab_{};
    const uint8_t** slot_ptrs_ = nullptr;
    std::array<const uint8_t**, tp4_rt_detail::kPrefillScratchBanks> prefill_slot_ptrs_{};
    Tp4ProxyDoorbell* doorbell_ = nullptr;
    Tp4InGraphScratch ingraph_scratch_{};
    void* sign_tails_dev_ = nullptr;
    uint32_t* h_pinned_ng_ = nullptr;
    ActiveExpertGroup* h_pinned_groups_ = nullptr;
    std::atomic<bool> ring_faulted_{false};
    bool last_prefill_used_scratch_ = false;
    tp4_rt_detail::RawUring uring_{};
    std::array<tp4_rt_detail::LayerLruDir, tp4_rt_detail::kNumMoeLayers> dirs_{};
    std::mutex io_mtx_{};

    // Background APST keepalive thread state
    std::atomic<uint64_t> last_io_ns_{0ull};
    std::atomic<bool>     keepalive_stop_{false};
    std::thread           keepalive_thread_{};

    // Stage 5b async NVMe proxy thread state
    std::atomic<bool>     proxy_stop_{false};
    std::atomic<bool>     proxy_running_{false};
    std::atomic<uint64_t> proxy_last_seq_{0ull};
    std::atomic<uint64_t> proxy_last_pf_seq_{0ull};
    std::atomic<uint32_t> prefill_active_{0u};
    std::thread           proxy_thread_{};

    // Low-latency io_uring toggle (default true; set KIMI_TP4_URING_SPIN=0 to disable CQ spin)
    bool uring_spin_cq_ = true;

    // Optional online expert-frequency counter & KTP4HOT1 exporter (enabled only when KIMI_TP4_DUMP_HOTSET is set)
    std::string dump_hotset_path_{};
    uint64_t    dump_hotset_steps_   = 0ull;
    uint64_t    dump_hotset_updates_ = 0ull;
    std::array<std::array<uint64_t, tp4_rt_detail::kNumExperts>, tp4_rt_detail::kNumMoeLayers> freq_{};

    // Wave 6A lookahead router sketch + 12 MiB HOST_NUMA probation cache (0 B when KIMI_TP4_LOOKAHEAD=0)
    uint32_t          lookahead_max_          = 0u;
    std::atomic<bool> lookahead_ready_{false};
    size_t            lookahead_sketch_bytes_ = 0u;
    __nv_bfloat16*    d_sketch_w_             = nullptr;  // [91, 896, 128] BF16 (~19.91 MiB)
    uint16_t*         d_sketch_cols_          = nullptr;  // [91, 128] uint16_t (~23 KiB)
    float*            d_sketch_bias_          = nullptr;  // [91, 896] FP32 (~326 KiB)
    tp4_rt_detail::VmmHostSlab probation_slab_{};         // 8 * 1520 KiB = 12.0 MiB VMM
    std::array<tp4_rt_detail::ProbationSlot, tp4_rt_detail::kProbationSlots> probation_{};
    uint64_t          probation_tick_         = 0ull;
    uint32_t          pf_inflight_layer_      = 0u;
    uint32_t          pf_inflight_count_      = 0u;
    std::atomic<uint32_t> pf_inflight_sqes_{0u};
    bool              pf_inflight_ok_         = true;
    uint32_t          pf_inflight_eids_[kTp4LookaheadMaxK]{};
    uint32_t          pf_inflight_slots_[kTp4LookaheadMaxK]{};

    // Telemetry
    uint64_t total_calls_   = 0ull;
    uint64_t total_lookups_ = 0ull;
    uint64_t total_misses_  = 0ull;
    double   total_nvme_us_ = 0.0;
    std::atomic<uint64_t> total_pf_submitted_{0ull};
    std::atomic<uint64_t> total_pf_hits_{0ull};
};

}  // namespace kimi
