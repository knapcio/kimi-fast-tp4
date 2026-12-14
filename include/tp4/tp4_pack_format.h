#pragma once

#include "tp4_repack_spec.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace kimi_tp4 {

// ============================================================================
// Byte-Exact Mirror of PackV6 Binary Structures (kimi-fast/pack_v6/kimi_pack_v6.h)
// ============================================================================
static constexpr uint64_t kPackV6Magic             = 0x36564B50494D494Bull;  // "KIMIPKV6"
static constexpr uint32_t kPackV6Version           = 6u;
static constexpr uint32_t kPackV6PrecisionContract = 0x4B335031u;            // "K3P1"
static constexpr uint32_t kPackV6HeaderBytes       = 4096u;
static constexpr uint64_t kPackV6DirectAlign       = 4096ull;
static constexpr uint64_t kPackV6HugepageAlign     = 2ull * 1024ull * 1024ull;
static constexpr uint32_t kPackV6TensorAlign       = 256u;

static constexpr uint32_t kPackFlagEcMxfp8        = 1u << 0;
static constexpr uint32_t kPackFlagShardedEmbed   = 1u << 2;
static constexpr uint32_t kPackFlagShardedRouted  = 1u << 3;
static constexpr uint32_t kPackFlagCoalescedWuv   = 1u << 4;
static constexpr uint32_t kPackFlagHasVocab       = 1u << 5;
static constexpr uint32_t kPackFlagHasDspark      = 1u << 6;
static constexpr uint32_t kPackFlagHasMoe         = 1u << 7;
static constexpr uint32_t kPackFlagCompactExpCs   = 1u << 8;
static constexpr uint32_t kPackFlagHasVision      = 1u << 9;
static constexpr uint32_t kPackFlagTp4DiskAligned = 1u << 10;  // 4 KiB aligned TP4 MoE blobs

enum PackSectionKind : uint32_t {
    kSecVocab     = 0u,
    kSecDense     = 1u,
    kSecSharedK2  = 2u,
    kSecMoeK1p5   = 3u,
    kSecDspark    = 4u,
    kSecEmbed     = 5u,
    kSecVision    = 6u,
};

enum PackDtype : uint32_t {
    kDtypeBf16        = 1u,
    kDtypeF16         = 2u,
    kDtypeF32         = 3u,
    kDtypeI8          = 4u,
    kDtypeU8          = 5u,
    kDtypeMxfp8L1W    = 6u,
    kDtypeMxfp8Scale  = 7u,
    kDtypeEcMxfp8     = 8u,
    kDtypeTrellisK1p5 = 9u,
    kDtypeTrellisK2   = 10u,
    kDtypeSignBits    = 11u,
};

enum PackLayout : uint32_t {
    kLayoutRowMajor       = 0u,
    kLayoutL1Tile8x64     = 1u,
    kLayoutEcMxfp8Blob    = 2u,
    kLayoutWuvCoalesced   = 3u,
    kLayoutMoeCompactTp6  = 4u,  // Real on-disk rank{0..5}.kimi full MoE (1,056,768 B/expert, no sign tail)
    kLayoutMoeFullTp6     = 4u,  // Explicit alias for full TP6 layout (24,576 B F16 scales/expert)
    kLayoutSharedK2Tp6    = 5u,
    kLayoutMoeCsTp6       = 6u,  // CompactExpertScales TP6 (1,035,520 B/expert + 4 KiB sign tail)
    kLayoutMoeCsTp4Disk   = 7u,  // [E=896][gate|up|down_T|8192 B CompactExpertScalesDiskTp4] + 4 KiB sign tail
    kLayoutSharedK2Tp4    = 8u,  // [gate(12u)|up(12u)|down_T(12u)|26112 F16 scales + 5120 B 8K-pad]
};

struct PackHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t precision_contract;
    uint32_t rank;
    uint32_t world_size;
    uint32_t start_layer;
    uint32_t num_layers;
    uint32_t total_model_layers;
    uint32_t flags;
    uint32_t num_sections;
    uint32_t num_tensors;
    uint64_t manifest_off;
    uint64_t manifest_bytes;
    uint64_t manifest_xxh64;
    uint64_t total_file_bytes;
    uint32_t expert_stride_bytes;
    uint32_t expert_scales_bytes;
    uint64_t reserved[8];
    uint64_t header_xxh64;
};
static_assert(sizeof(PackHeader) == 160u);

struct PackSectionDesc {
    uint32_t kind;
    uint32_t flags;
    uint64_t file_off;
    uint64_t file_bytes;
    uint64_t logical_bytes;
    uint64_t xxh64;
};
static_assert(sizeof(PackSectionDesc) == 40u);

struct PackLayerMeta {
    uint32_t layer_idx;
    uint32_t is_mla;
    uint32_t is_dense_ffn;
    uint32_t has_moe;
    uint32_t down_row0;
    uint32_t down_rows;
    uint32_t up_row0;
    uint32_t up_rows;
    uint32_t router_row0;
    uint32_t router_rows;
    uint32_t dense_sec;
    uint32_t shared_sec;
    uint32_t moe_sec;
    uint32_t reserved;
    uint64_t dense_off;
    uint64_t dense_bytes;
    uint64_t shared_off;
    uint64_t shared_bytes;
    uint64_t moe_off;
    uint64_t moe_bytes;
};
static_assert(sizeof(PackLayerMeta) == 104u);

struct PackTensorDesc {
    char     name[64];
    uint32_t section_idx;
    uint32_t dtype;
    uint32_t layout;
    uint32_t layer_idx;
    uint64_t offset_in_section;
    uint64_t byte_len;
    uint32_t rank_row0;
    uint32_t rank_rows;
    uint32_t dims[4];
    uint64_t xxh64;
};
static_assert(sizeof(PackTensorDesc) == 128u);

// ============================================================================
// TP4 Boot Metadata Sidecar (`tp4_boot_meta.bin`)
// ============================================================================
// Eliminates the boot-time trap (src/moe_decode_wht.cu:50-120) that scanned all
// 896 DRAM-resident experts to build `mags` (15.09 MiB) and verify `SignTail` (368 KiB).
// Contains exact runtime `mags[L][896][96]` (F16: gate_su[0..55] interleaved, pad[56..63],
// down_sv[64..91], pad[92..95] — matching kimi_kernels.cuh:622-633!) + `sign_tail[L][4096]`.
static constexpr uint64_t kBootMetaMagic   = 0x3450544D42494D4Bull;  // "KIMBMT4\0"
static constexpr uint32_t kBootMetaVersion = 1u;
static constexpr uint32_t kRuntimeMagsHalves = 96u;  // Runtime stride per expert (192 B)
static constexpr uint32_t kSignMaskWords     = 112u; // 3584 bits = 448 B
static constexpr uint32_t kSignTailMagicOff  = 2u * kSignMaskWords * 4u;  // 896 B
static constexpr uint32_t kSignTailBytes     = 4096u;
static constexpr uint64_t kSignTailMagic     = 0x31305343454F4D4Bull;  // "KMOECS01"
static constexpr uint32_t kSignTailVersion   = 1u;

struct Tp4BootMetaHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_moe_layers;
    uint32_t num_experts;
    uint32_t mags_halves_per_expert;  // 96
    uint64_t mags_off;                // Byte offset to uint16_t[L][896][96]
    uint64_t mags_bytes;
    uint64_t sign_tails_off;          // Byte offset to uint8_t[L][4096]
    uint64_t sign_tails_bytes;
    uint64_t payload_xxh64;
};
static_assert(sizeof(Tp4BootMetaHeader) == 64u);

// ============================================================================
// Reference XXH64 (100% Bit-Identical to pack_v6/kimi_packer_v6.cpp)
// ============================================================================
inline uint64_t xxh64_rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

inline uint64_t xxh64_read64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8u);
    return v;
}

inline uint32_t xxh64_read32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4u);
    return v;
}

inline uint64_t xxh64_round(uint64_t acc, uint64_t input) {
    constexpr uint64_t P1 = 11400714785074694791ull;
    constexpr uint64_t P2 = 14029467366897019727ull;
    acc += input * P2;
    acc = xxh64_rotl(acc, 31);
    acc *= P1;
    return acc;
}

inline uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) {
    constexpr uint64_t P1 = 11400714785074694791ull;
    constexpr uint64_t P4 = 9650029242287828579ull;
    val = xxh64_round(0ull, val);
    acc ^= val;
    acc = acc * P1 + P4;
    return acc;
}

inline uint64_t xxh64(const void* data, size_t len, uint64_t seed = 0ull) {
    constexpr uint64_t P1 = 11400714785074694791ull;
    constexpr uint64_t P2 = 14029467366897019727ull;
    constexpr uint64_t P3 = 1609587929392839161ull;
    constexpr uint64_t P4 = 9650029242287828579ull;
    constexpr uint64_t P5 = 2870177450012600261ull;

    const auto* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + len;
    uint64_t h64 = 0ull;

    if (len >= 32u) {
        const uint8_t* const limit = end - 32u;
        uint64_t v1 = seed + P1 + P2;
        uint64_t v2 = seed + P2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - P1;
        do {
            v1 = xxh64_round(v1, xxh64_read64(p)); p += 8u;
            v2 = xxh64_round(v2, xxh64_read64(p)); p += 8u;
            v3 = xxh64_round(v3, xxh64_read64(p)); p += 8u;
            v4 = xxh64_round(v4, xxh64_read64(p)); p += 8u;
        } while (p <= limit);
        h64 = xxh64_rotl(v1, 1) + xxh64_rotl(v2, 7) + xxh64_rotl(v3, 12) + xxh64_rotl(v4, 18);
        h64 = xxh64_merge_round(h64, v1);
        h64 = xxh64_merge_round(h64, v2);
        h64 = xxh64_merge_round(h64, v3);
        h64 = xxh64_merge_round(h64, v4);
    } else {
        h64 = seed + P5;
    }

    h64 += static_cast<uint64_t>(len);
    while (p + 8u <= end) {
        uint64_t k1 = xxh64_round(0ull, xxh64_read64(p));
        h64 ^= k1;
        h64 = xxh64_rotl(h64, 27) * P1 + P4;
        p += 8u;
    }
    if (p + 4u <= end) {
        h64 ^= static_cast<uint64_t>(xxh64_read32(p)) * P1;
        h64 = xxh64_rotl(h64, 23) * P2 + P3;
        p += 4u;
    }
    while (p < end) {
        h64 ^= static_cast<uint64_t>(*p) * P5;
        h64 = xxh64_rotl(h64, 11) * P1;
        ++p;
    }

    h64 ^= h64 >> 33;
    h64 *= P2;
    h64 ^= h64 >> 29;
    h64 *= P3;
    h64 ^= h64 >> 32;
    return h64;
}

// True incremental streaming XXH64 (100% bit-identical to one-shot `xxh64()` across arbitrary chunks!)
struct Xxh64Stream {
    uint64_t total_len = 0ull;
    uint64_t seed      = 0ull;
    uint64_t v1 = 0ull, v2 = 0ull, v3 = 0ull, v4 = 0ull;
    uint8_t  mem[32]{};
    uint32_t memsize   = 0u;

    explicit Xxh64Stream(uint64_t s = 0ull) { reset(s); }

    void reset(uint64_t s = 0ull) {
        constexpr uint64_t P1 = 11400714785074694791ull;
        constexpr uint64_t P2 = 14029467366897019727ull;
        total_len = 0ull;
        seed      = s;
        v1        = s + P1 + P2;
        v2        = s + P2;
        v3        = s;
        v4        = s - P1;
        memsize   = 0u;
    }

    void update(const void* data, size_t len) {
        if (len == 0u) return;
        const auto* p = static_cast<const uint8_t*>(data);
        const uint8_t* const end = p + len;
        total_len += static_cast<uint64_t>(len);

        if (memsize + len < 32u) {
            std::memcpy(mem + memsize, p, len);
            memsize += static_cast<uint32_t>(len);
            return;
        }
        if (memsize > 0u) {
            std::memcpy(mem + memsize, p, 32u - memsize);
            v1 = xxh64_round(v1, xxh64_read64(mem + 0u));
            v2 = xxh64_round(v2, xxh64_read64(mem + 8u));
            v3 = xxh64_round(v3, xxh64_read64(mem + 16u));
            v4 = xxh64_round(v4, xxh64_read64(mem + 24u));
            p += 32u - memsize;
            memsize = 0u;
        }
        if (p + 32u <= end) {
            const uint8_t* const limit = end - 32u;
            uint64_t l1 = v1, l2 = v2, l3 = v3, l4 = v4;
            do {
                l1 = xxh64_round(l1, xxh64_read64(p + 0u));
                l2 = xxh64_round(l2, xxh64_read64(p + 8u));
                l3 = xxh64_round(l3, xxh64_read64(p + 16u));
                l4 = xxh64_round(l4, xxh64_read64(p + 24u));
                p += 32u;
            } while (p <= limit);
            v1 = l1; v2 = l2; v3 = l3; v4 = l4;
        }
        if (p < end) {
            memsize = static_cast<uint32_t>(end - p);
            std::memcpy(mem, p, memsize);
        }
    }

    uint64_t digest() const {
        constexpr uint64_t P1 = 11400714785074694791ull;
        constexpr uint64_t P2 = 14029467366897019727ull;
        constexpr uint64_t P3 = 1609587929392839161ull;
        constexpr uint64_t P4 = 9650029242287828579ull;
        constexpr uint64_t P5 = 2870177450012600261ull;

        uint64_t h64 = 0ull;
        if (total_len >= 32ull) {
            h64 = xxh64_rotl(v1, 1) + xxh64_rotl(v2, 7) +
                  xxh64_rotl(v3, 12) + xxh64_rotl(v4, 18);
            h64 = xxh64_merge_round(h64, v1);
            h64 = xxh64_merge_round(h64, v2);
            h64 = xxh64_merge_round(h64, v3);
            h64 = xxh64_merge_round(h64, v4);
        } else {
            h64 = seed + P5;
        }
        h64 += total_len;

        const uint8_t* p = mem;
        const uint8_t* const end = mem + memsize;
        while (p + 8u <= end) {
            uint64_t k1 = xxh64_round(0ull, xxh64_read64(p));
            h64 ^= k1;
            h64 = xxh64_rotl(h64, 27) * P1 + P4;
            p += 8u;
        }
        if (p + 4u <= end) {
            h64 ^= static_cast<uint64_t>(xxh64_read32(p)) * P1;
            h64 = xxh64_rotl(h64, 23) * P2 + P3;
            p += 4u;
        }
        while (p < end) {
            h64 ^= static_cast<uint64_t>(*p) * P5;
            h64 = xxh64_rotl(h64, 11) * P1;
            ++p;
        }
        h64 ^= h64 >> 33;
        h64 *= P2;
        h64 ^= h64 >> 29;
        h64 *= P3;
        h64 ^= h64 >> 32;
        return h64;
    }
};

// ============================================================================
// Exact Zero-Dequant Re-Sharding Helpers (All 7 pack_v6 Sections!)
// ============================================================================
inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1ull) & ~(a - 1ull); }

// 1. Generic row-sliced tensor re-sharding (works for row-major AND L1 MXFP8 8x64 tiles
//    whenever every src & dst shard row count is a multiple of 8, which holds for ALL
//    Kimi K3.1-Pro + DSpark tensors!).
inline void reshard_row_contiguous(
    const std::array<const uint8_t*, 6>& src_ptrs,
    const std::array<uint32_t, 6>& src_rows,
    uint32_t dst_row0,
    uint32_t dst_rows,
    uint64_t bytes_per_row,
    uint8_t* dst)
{
    uint32_t cur_src_row0 = 0u;
    for (uint32_t r = 0u; r < 6u; ++r) {
        const uint32_t s0 = cur_src_row0;
        const uint32_t s1 = s0 + src_rows[r];
        cur_src_row0 = s1;
        const uint32_t ov0 = std::max(s0, dst_row0);
        const uint32_t ov1 = std::min(s1, dst_row0 + dst_rows);
        if (ov0 < ov1) {
            const uint64_t src_off = uint64_t(ov0 - s0) * bytes_per_row;
            const uint64_t dst_off = uint64_t(ov0 - dst_row0) * bytes_per_row;
            const uint64_t nbytes  = uint64_t(ov1 - ov0) * bytes_per_row;
            std::memcpy(dst + dst_off, src_ptrs[r] + src_off, nbytes);
        }
    }
}

// 2. KDA `qkvg` 4-segment de-interleave & re-pack:
//    Each TP6 rank packs [Q_r(2048) | K_r(2048) | V_r(2048) | G_r(2048)] = 8192 rows.
//    Each TP4 rank needs [Q_4(3072) | K_4(3072) | V_4(3072) | G_4(3072)] = 12288 rows.
//    Works identically for BOTH `.w` (bytes_per_row = 7168) AND `.s` (bytes_per_row = 224)!
inline void reshard_kda_qkvg(
    const std::array<const uint8_t*, 6>& src_ptrs,
    uint32_t tp4_rank,
    uint64_t bytes_per_row,
    uint8_t* dst)
{
    constexpr uint32_t kSegRowsTp6 = 2048u;
    constexpr uint32_t kSegRowsTp4 = 3072u;
    const std::array<uint32_t, 6> seg_rows_6 = {2048u, 2048u, 2048u, 2048u, 2048u, 2048u};
    for (uint32_t seg = 0u; seg < 4u; ++seg) {
        std::array<const uint8_t*, 6> seg_ptrs{};
        for (uint32_t r = 0u; r < 6u; ++r) {
            seg_ptrs[r] = src_ptrs[r] + uint64_t(seg) * kSegRowsTp6 * bytes_per_row;
        }
        reshard_row_contiguous(
            seg_ptrs, seg_rows_6, tp4_rank * kSegRowsTp4, kSegRowsTp4, bytes_per_row,
            dst + uint64_t(seg) * kSegRowsTp4 * bytes_per_row);
    }
}

// 3. Column-sharded L1 MXFP8 2D strided re-tiling (`o_proj`, L0 `mlp_down`, DSpark `o_proj`/`down`):
//    - `.w` layout is [N/8][K_local/64][512 B] (L1 8x64 tile = 512 B)
//    - `.s` layout is [N][K_local/32] (1 UE8M0 byte per 32 K-elements)
//    All TP6 and TP4 local K values are exact multiples of 64!
inline void reshard_col_l1_mxfp8_w(
    const std::array<const uint8_t*, 6>& src_ptrs,
    const std::array<uint32_t, 6>& src_k_cols,
    uint32_t N,
    uint32_t dst_k0,
    uint32_t dst_k_cols,
    uint8_t* dst)
{
    const uint32_t n_tiles = N / 8u;
    const uint32_t dst_kt0 = dst_k0 / 64u;
    const uint32_t dst_kts = dst_k_cols / 64u;
    constexpr uint64_t kTileBytes = 512ull;

    for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
        uint8_t* dst_row = dst + uint64_t(nt) * dst_kts * kTileBytes;
        uint32_t cur_kt0 = 0u;
        for (uint32_t r = 0u; r < 6u; ++r) {
            const uint32_t r_kts = src_k_cols[r] / 64u;
            const uint32_t ov0 = std::max(cur_kt0, dst_kt0);
            const uint32_t ov1 = std::min(cur_kt0 + r_kts, dst_kt0 + dst_kts);
            if (ov0 < ov1) {
                const uint8_t* src_row = src_ptrs[r] + uint64_t(nt) * r_kts * kTileBytes;
                std::memcpy(dst_row + uint64_t(ov0 - dst_kt0) * kTileBytes,
                            src_row + uint64_t(ov0 - cur_kt0) * kTileBytes,
                            uint64_t(ov1 - ov0) * kTileBytes);
            }
            cur_kt0 += r_kts;
        }
    }
}

inline void reshard_col_mxfp8_scales(
    const std::array<const uint8_t*, 6>& src_ptrs,
    const std::array<uint32_t, 6>& src_k_cols,
    uint32_t N,
    uint32_t dst_k0,
    uint32_t dst_k_cols,
    uint8_t* dst)
{
    const uint32_t dst_kb0 = dst_k0 / 32u;
    const uint32_t dst_kbs = dst_k_cols / 32u;

    for (uint32_t n = 0u; n < N; ++n) {
        uint8_t* dst_row = dst + uint64_t(n) * dst_kbs;
        uint32_t cur_kb0 = 0u;
        for (uint32_t r = 0u; r < 6u; ++r) {
            const uint32_t r_kbs = src_k_cols[r] / 32u;
            const uint32_t ov0 = std::max(cur_kb0, dst_kb0);
            const uint32_t ov1 = std::min(cur_kb0 + r_kbs, dst_kb0 + dst_kbs);
            if (ov0 < ov1) {
                const uint8_t* src_row = src_ptrs[r] + uint64_t(n) * r_kbs;
                std::memcpy(dst_row + (ov0 - dst_kb0), src_row + (ov0 - cur_kb0), ov1 - ov0);
            }
            cur_kb0 += r_kbs;
        }
    }
}

// 4. Shared K2 (`8 -> 12` superblocks of 128, K2=4 -> 4096 B/tile-block, 56 in-blocks):
//    TP6 blob = [gate (1,835,008 B) | up (1,835,008 B) | down_T [56][8][4096] | scales (24,576 F16)]
//    TP4 blob = [gate (2,752,512 B) | up (2,752,512 B) | down_T [56][12][4096] | scales (26,112 F16) | 5,120 B 8K-pad]
static constexpr uint32_t kSharedInBlks          = 56u;  // 7168 / 128
static constexpr uint32_t kSharedTileBlkBytes    = 4096u;
static constexpr uint32_t kSharedBlksTp6         = 8u;
static constexpr uint32_t kSharedBlksTp4         = 12u;
static constexpr uint32_t kSharedMatBytesTp6     = kSharedBlksTp6 * kSharedInBlks * kSharedTileBlkBytes;  // 1,835,008 B
static constexpr uint32_t kSharedMatBytesTp4     = kSharedBlksTp4 * kSharedInBlks * kSharedTileBlkBytes;  // 2,752,512 B
static constexpr uint32_t kSharedScalesBytesTp6  = (3u * 7168u + 3u * 1024u) * 2u;  // 49,152 B
static constexpr uint32_t kSharedScalesBytesTp4  = (3u * 7168u + 3u * 1536u) * 2u;  // 52,224 B
static constexpr uint32_t kSharedBlobRawTp4      = 3u * kSharedMatBytesTp4 + kSharedScalesBytesTp4;       // 8,309,760 B
static constexpr uint32_t kSharedBlob8kPadTp4    = 5120u;  // 8,309,760 + 5,120 = 8,314,880 B (exact mult of 8192 B!)
static constexpr uint32_t kSharedBlobBytesTp4    = kSharedBlobRawTp4 + kSharedBlob8kPadTp4;               // 8,314,880 B
static_assert((kSharedBlobBytesTp4 % 8192u) == 0u, "TP4 shared_k2 replica blob must stay 8 KiB aligned");

inline void reshard_shared_k2_tp6_to_tp4(
    const std::array<const uint8_t*, 6>& src_ptrs,
    uint32_t tp4_rank,
    uint8_t* dst_tp4_blob)
{
    // Global superblocks [tp4_rank * 12 .. +12) from TP6 ranks [r * 8 .. +8) -> exact 2 pieces (8+4 or 4+8)!
    const uint32_t g0 = tp4_rank * kSharedBlksTp4;
    const uint32_t r0 = g0 / kSharedBlksTp6;
    const uint32_t off0 = g0 % kSharedBlksTp6;
    const uint32_t n0 = kSharedBlksTp6 - off0;
    const uint32_t n1 = kSharedBlksTp4 - n0;
    const std::array<SuperblockCopyPiece, 2> pieces = {{
        {r0, off0, 0u, n0},
        {r0 + 1u, 0u, n0, n1},
    }};

    constexpr uint32_t kRowStrideGateUp = kSharedInBlks * kSharedTileBlkBytes;  // 229,376 B per out_blk
    for (const auto& pc : pieces) {
        // gate
        std::memcpy(dst_tp4_blob + pc.dst_blk_offset * kRowStrideGateUp,
                    src_ptrs[pc.src_tp6_rank] + pc.src_blk_offset * kRowStrideGateUp,
                    pc.num_blks * kRowStrideGateUp);
        // up
        std::memcpy(dst_tp4_blob + kSharedMatBytesTp4 + pc.dst_blk_offset * kRowStrideGateUp,
                    src_ptrs[pc.src_tp6_rank] + kSharedMatBytesTp6 + pc.src_blk_offset * kRowStrideGateUp,
                    pc.num_blks * kRowStrideGateUp);
    }

    // down_T: [ob=0..55][kb][4096 B]
    uint8_t* dst_down = dst_tp4_blob + 2u * kSharedMatBytesTp4;
    for (uint32_t ob = 0u; ob < kSharedInBlks; ++ob) {
        for (const auto& pc : pieces) {
            const uint8_t* src = src_ptrs[pc.src_tp6_rank] + 2u * kSharedMatBytesTp6 +
                                 ob * (kSharedBlksTp6 * kSharedTileBlkBytes) +
                                 pc.src_blk_offset * kSharedTileBlkBytes;
            uint8_t* dst = dst_down + ob * (kSharedBlksTp4 * kSharedTileBlkBytes) +
                           pc.dst_blk_offset * kSharedTileBlkBytes;
            std::memcpy(dst, src, pc.num_blks * kSharedTileBlkBytes);
        }
    }

    // Scales: [gate_su(7168) | gate_sv(FFN) | up_su(7168) | up_sv(FFN) | down_su(FFN) | down_sv(7168)]
    uint8_t* dst_sc = dst_tp4_blob + 3u * kSharedMatBytesTp4;
    std::memset(dst_sc, 0, kSharedScalesBytesTp4 + kSharedBlob8kPadTp4);
    const uint8_t* src0 = src_ptrs[pieces[0].src_tp6_rank] + 3u * kSharedMatBytesTp6;

    // Copy replicated 7168-half vectors (gate_su, up_su, down_sv)
    std::memcpy(dst_sc + 0u, src0 + 0u, 7168u * 2u);
    std::memcpy(dst_sc + (7168u + 1536u) * 2u, src0 + (7168u + 1024u) * 2u, 7168u * 2u);
    std::memcpy(dst_sc + (7168u + 1536u + 7168u + 1536u + 1536u) * 2u,
                src0 + (7168u + 1024u + 7168u + 1024u + 1024u) * 2u, 7168u * 2u);

    // Stitch sharded 1024 -> 1536 F16 vectors (gate_sv, up_sv, down_su)
    for (const auto& pc : pieces) {
        const uint8_t* sc = src_ptrs[pc.src_tp6_rank] + 3u * kSharedMatBytesTp6;
        const uint32_t src_ch = pc.src_blk_offset * kSuperblockDim;
        const uint32_t dst_ch = pc.dst_blk_offset * kSuperblockDim;
        const uint32_t bytes  = pc.num_blks * kSuperblockDim * 2u;
        std::memcpy(dst_sc + (7168u + dst_ch) * 2u,
                    sc + (7168u + src_ch) * 2u, bytes);
        std::memcpy(dst_sc + (7168u + 1536u + 7168u + dst_ch) * 2u,
                    sc + (7168u + 1024u + 7168u + src_ch) * 2u, bytes);
        std::memcpy(dst_sc + (7168u + 1536u + 7168u + 1536u + dst_ch) * 2u,
                    sc + (7168u + 1024u + 7168u + 1024u + src_ch) * 2u, bytes);
    }
}

// 5. Extract runtime 96-half `mags` record from one TP4 compact expert blob
//    Matches runtime layout (kimi_kernels.cuh:622-633):
//      halves [0..56):  gate_up_su_b0[56]
//      halves [56..64): zero pad
//      halves [64..92): down_sv_b0[28]
//      halves [92..96): zero pad
inline void extract_runtime_mags_from_tp4_expert(const uint8_t* tp4_expert_blob, uint16_t dst_mags_96[96]) {
    std::memset(dst_mags_96, 0, 96u * sizeof(uint16_t));
    const auto* sc = reinterpret_cast<const CompactExpertScalesDiskTp4*>(
        tp4_expert_blob + kExpertCodesBytesTp4);
    std::memcpy(dst_mags_96 + 0u,  sc->gate_up_su_b0, 56u * sizeof(uint16_t));
    std::memcpy(dst_mags_96 + 64u, sc->down_sv_b0,    28u * sizeof(uint16_t));
}

// ============================================================================
// 6. Full TP6 MoE (`layout == 4`, 1,056,768 B/expert) -> Compact TP4 Disk
//    (`layout == 7`, 1,556,480 B/expert + 4 KiB KMOECS01 SignTail)
// ============================================================================
// Exact mirror of kimi-fast/include/kimi_moe_compact_scales.h:
//   Full TP6 expert (1,056,768 B) = 3 x 344,064 B codes + 24,576 B F16 scales:
//     gate_su[3584], gate_sv[512], up_su[3584], up_sv[512], down_su[512], down_sv[3584]
static constexpr uint32_t kExpertCodesBytesTp6      = 3u * kExpertMatrixBytesTp6;                   // 1,032,192 B
static constexpr uint32_t kExpertScalesFullBytesTp6 = 24576u;                                       // 12,288 halves
static constexpr uint32_t kExpertStrideFullTp6      = kExpertCodesBytesTp6 + kExpertScalesFullBytesTp6; // 1,056,768 B
static constexpr uint32_t kExpertScalesCsBytesTp6   = 3328u;                                        // 1,664 halves
static constexpr uint32_t kExpertStrideCsTp6        = kExpertCodesBytesTp6 + kExpertScalesCsBytesTp6;   // 1,035,520 B
static constexpr uint32_t kExpertStrideLegacyCompTp6 = kExpertCodesBytesTp6 + 4096u;                // 1,036,288 B

static constexpr uint32_t kFullScaleGateSuOff = 0u;     // 3584 halves
static constexpr uint32_t kFullScaleGateSvOff = 3584u;  // 512 halves
static constexpr uint32_t kFullScaleUpSuOff   = 4096u;  // 3584 halves
static constexpr uint32_t kFullScaleUpSvOff   = 7680u;  // 512 halves
static constexpr uint32_t kFullScaleDownSuOff = 8192u;  // 512 halves
static constexpr uint32_t kFullScaleDownSvOff = 8704u;  // 3584 halves

static constexpr uint32_t kFullScaleTp4GateSuOff = 0u;     // 3584 halves
static constexpr uint32_t kFullScaleTp4GateSvOff = 3584u;  // 768 halves
static constexpr uint32_t kFullScaleTp4UpSuOff   = 4352u;  // 3584 halves
static constexpr uint32_t kFullScaleTp4UpSvOff   = 7936u;  // 768 halves
static constexpr uint32_t kFullScaleTp4DownSuOff = 8704u;  // 768 halves
static constexpr uint32_t kFullScaleTp4DownSvOff = 9472u;  // 3584 halves
static constexpr uint32_t kFullScaleTp4Halves    = 13056u; // 26,112 B

static_assert(kExpertStrideFullTp6 == 1056768u, "TP6 full MoE expert stride");
static_assert(kExpertStrideCsTp6 == 1035520u, "TP6 compact MoE expert stride");

// Re-shard one expert from 2 overlapping TP6 FULL experts (`layout == 4`, 1,056,768 B)
// directly into one 4 KiB-aligned TP4 disk compact expert (`1,556,480 B`, zero dequantization).
inline void reshard_expert_tp6_full_to_tp4_disk(
    const uint8_t* const tp6_expert_ptrs[6],
    uint32_t tp4_rank,
    uint8_t* dst_tp4_blob)
{
    constexpr uint32_t kTp6StrideGateUp = kInSuperblocks * kK1p5TileBlockBytes;     // 86,016 B per out_blk
    constexpr uint32_t kTp6DownRowBytes = kFfnTp6Superblocks * kK1p5TileBlockBytes; // 12,288 B per out_blk
    constexpr uint32_t kTp4DownRowBytes = kFfnTp4Superblocks * kK1p5TileBlockBytes; // 18,432 B per out_blk

    const auto pieces = tp6_to_tp4_moe_pieces(tp4_rank);

    // 1. gate_k1p5: [out_blk=6][28][3072 B]
    uint8_t* dst_gate = dst_tp4_blob;
    for (const auto& pc : pieces) {
        const uint8_t* src = tp6_expert_ptrs[pc.src_tp6_rank] + pc.src_blk_offset * kTp6StrideGateUp;
        std::memcpy(dst_gate + pc.dst_blk_offset * kTp6StrideGateUp, src, pc.num_blks * kTp6StrideGateUp);
    }

    // 2. up_k1p5: [out_blk=6][28][3072 B]
    uint8_t* dst_up = dst_tp4_blob + kExpertMatrixBytesTp4;
    for (const auto& pc : pieces) {
        const uint8_t* src = tp6_expert_ptrs[pc.src_tp6_rank] + kExpertMatrixBytesTp6 +
                             pc.src_blk_offset * kTp6StrideGateUp;
        std::memcpy(dst_up + pc.dst_blk_offset * kTp6StrideGateUp, src, pc.num_blks * kTp6StrideGateUp);
    }

    // 3. down_k1p5: [out_blk=28][in_blk=6][3072 B]
    uint8_t* dst_down = dst_tp4_blob + 2u * kExpertMatrixBytesTp4;
    for (uint32_t ob = 0u; ob < kInSuperblocks; ++ob) {
        for (const auto& pc : pieces) {
            const uint8_t* src = tp6_expert_ptrs[pc.src_tp6_rank] + 2u * kExpertMatrixBytesTp6 +
                                 ob * kTp6DownRowBytes + pc.src_blk_offset * kK1p5TileBlockBytes;
            uint8_t* dst = dst_down + ob * kTp4DownRowBytes + pc.dst_blk_offset * kK1p5TileBlockBytes;
            std::memcpy(dst, src, pc.num_blks * kK1p5TileBlockBytes);
        }
    }

    // 4. CompactExpertScalesDiskTp4 (extract b0 per 128-col block + stitch 6x512 -> 4x768 sv/su)
    auto* dst_sc = reinterpret_cast<CompactExpertScalesDiskTp4*>(dst_tp4_blob + kExpertCodesBytesTp4);
    std::memset(dst_sc, 0, sizeof(CompactExpertScalesDiskTp4));

    const uint8_t* src_sc0 = tp6_expert_ptrs[pieces[0].src_tp6_rank] + kExpertCodesBytesTp6;
    for (uint32_t b = 0u; b < kInSuperblocks; ++b) {
        uint16_t g0 = 0u, u0 = 0u, d0 = 0u;
        std::memcpy(&g0, src_sc0 + (uint64_t(kFullScaleGateSuOff) + (b << 7u)) * 2u, 2u);
        std::memcpy(&u0, src_sc0 + (uint64_t(kFullScaleUpSuOff)   + (b << 7u)) * 2u, 2u);
        std::memcpy(&d0, src_sc0 + (uint64_t(kFullScaleDownSvOff) + (b << 7u)) * 2u, 2u);
        dst_sc->gate_up_su_b0[2u * b]      = g0;
        dst_sc->gate_up_su_b0[2u * b + 1u] = u0;
        dst_sc->down_sv_b0[b]              = d0;
    }

    for (const auto& pc : pieces) {
        const uint8_t* sc = tp6_expert_ptrs[pc.src_tp6_rank] + kExpertCodesBytesTp6;
        const uint32_t src_ch = pc.src_blk_offset * kSuperblockDim;
        const uint32_t dst_ch = pc.dst_blk_offset * kSuperblockDim;
        const uint32_t bytes  = pc.num_blks * kSuperblockDim * 2u;
        std::memcpy(dst_sc->gate_sv + dst_ch, sc + (uint64_t(kFullScaleGateSvOff) + src_ch) * 2u, bytes);
        std::memcpy(dst_sc->up_sv   + dst_ch, sc + (uint64_t(kFullScaleUpSvOff)   + src_ch) * 2u, bytes);
        std::memcpy(dst_sc->down_su + dst_ch, sc + (uint64_t(kFullScaleDownSuOff) + src_ch) * 2u, bytes);
    }
}

// Streaming, O(1)-RAM, permutation-invariant exact relative-sign factorizer & verifier.
// Mathematically bit-identical to `kimi::moe_cs::verify_layer_signs` across all corner cases
// (signed zeros, subnormals, non-finite values, and canonical all-zero blocks).
class StreamingSignFactorizer {
public:
    void reset() {
        for (uint32_t s = 0u; s < 2u; ++s) {
            for (uint32_t b = 0u; b < kInSuperblocks; ++b) {
                blocks_[s][b] = BlockState{};
            }
        }
        experts_seen_ = 0u;
    }

    // Feed one expert's full 24,576 B TP6 F16 scale vector (can be called in ANY expert order!).
    bool process_expert(uint32_t eid, const uint8_t* full_scales_24576, std::string* err_out = nullptr) {
        if (!check_table(0u, eid, full_scales_24576 + uint64_t(kFullScaleGateSuOff) * 2u, err_out)) return false;
        if (!check_table(0u, eid, full_scales_24576 + uint64_t(kFullScaleUpSuOff)   * 2u, err_out)) return false;
        if (!check_table(1u, eid, full_scales_24576 + uint64_t(kFullScaleDownSvOff) * 2u, err_out)) return false;
        ++experts_seen_;
        return true;
    }

    // Finalize and emit the exact 4,096 B `KMOECS01` sign tail (`sign_in_mask[112] | sign_out_mask[112] | magic | ver | pad`).
    bool finalize_tail(uint8_t tail_4096[kSignTailBytes], std::string* err_out = nullptr) const {
        auto fail = [&](const std::string& msg) -> bool {
            if (err_out) *err_out = msg;
            return false;
        };
        if (experts_seen_ == 0u) return fail("StreamingSignFactorizer: no experts processed");

        std::memset(tail_4096, 0, kSignTailBytes);
        for (uint32_t s = 0u; s < 2u; ++s) {
            for (uint32_t b = 0u; b < kInSuperblocks; ++b) {
                const auto& st = blocks_[s][b];
                if (!st.initialized) return fail("StreamingSignFactorizer: uninitialized block");
                if (!st.has_nonzero) {
                    if ((st.mask[0] | st.mask[1] | st.mask[2] | st.mask[3]) != 0u) {
                        return fail(std::string("all-zero block has nonzero relative sign mask: ") +
                                    (s == 0u ? "signs.in" : "signs.out") + " block " + std::to_string(b));
                    }
                }
                if ((st.mask[0] & 1u) != 0u) {
                    return fail("internal error: block-start sign mask bit is nonzero");
                }
                const uint32_t base_word = s * kSignMaskWords + (b << 2u);
                std::memcpy(tail_4096 + base_word * 4u, st.mask, 4u * sizeof(uint32_t));
            }
        }
        std::memcpy(tail_4096 + kSignTailMagicOff, &kSignTailMagic, sizeof(kSignTailMagic));
        std::memcpy(tail_4096 + kSignTailMagicOff + 8u, &kSignTailVersion, sizeof(kSignTailVersion));
        return true;
    }

private:
    struct BlockState {
        bool     initialized = false;
        bool     has_nonzero = false;
        uint32_t mask[4]     = {};
    };

    static inline uint16_t ld16(const uint8_t* p) {
        uint16_t v = 0u;
        std::memcpy(&v, p, 2u);
        return v;
    }

    bool check_table(uint32_t side, uint32_t eid, const uint8_t* tab_bytes, std::string* err_out) {
        for (uint32_t b = 0u; b < kInSuperblocks; ++b) {
            const uint8_t* bp = tab_bytes + uint64_t(b << 7u) * 2u;
            const uint16_t b0 = ld16(bp);
            const uint16_t b0_mag = static_cast<uint16_t>(b0 & 0x7FFFu);
            if (b0_mag >= 0x7C00u) {
                if (err_out) {
                    *err_out = std::string("non-finite scale b0 in ") +
                               (side == 0u ? "signs.in" : "signs.out") + " block " + std::to_string(b) +
                               ", expert " + std::to_string(eid);
                }
                return false;
            }
            auto& st = blocks_[side][b];
            if (b0_mag > 0u) st.has_nonzero = true;

            uint32_t cur[4] = {};
            for (uint32_t c = 0u; c < 128u; ++c) {
                const uint16_t v = ld16(bp + c * 2u);
                if ((v & 0x7C00u) == 0x7C00u) {
                    if (err_out) {
                        *err_out = std::string("non-finite scale in ") +
                                   (side == 0u ? "signs.in" : "signs.out") + " block " + std::to_string(b) +
                                   ", expert " + std::to_string(eid);
                    }
                    return false;
                }
                const uint16_t diff = static_cast<uint16_t>(v ^ b0);
                if ((diff & 0x7FFFu) != 0u) {
                    if (err_out) {
                        *err_out = std::string("scale magnitude mismatch in ") +
                                   (side == 0u ? "signs.in" : "signs.out") + " block " + std::to_string(b) +
                                   ", expert " + std::to_string(eid);
                    }
                    return false;
                }
                if ((diff & 0x8000u) != 0u) {
                    cur[c >> 5u] |= (1u << (c & 31u));
                }
            }
            if (!st.initialized) {
                std::memcpy(st.mask, cur, sizeof(cur));
                st.initialized = true;
            } else if (std::memcmp(st.mask, cur, sizeof(cur)) != 0) {
                if (err_out) {
                    *err_out = std::string("sign factorization mismatch in ") +
                               (side == 0u ? "signs.in" : "signs.out") + " block " + std::to_string(b) +
                               ", expert " + std::to_string(eid);
                }
                return false;
            }
        }
        return true;
    }

    BlockState blocks_[2][kInSuperblocks]{};
    uint32_t   experts_seen_ = 0u;
};

// Bit-exact inverse: expand one TP4 `CompactExpertScalesDiskTp4` + 4 KiB `KMOECS01` sign tail
// back into full TP4 F16 scale vectors (`13,056` halves = `26,112 B`):
//   [gate_su(3584) | gate_sv(768) | up_su(3584) | up_sv(768) | down_su(768) | down_sv(3584)]
inline void expand_tp4_compact_scales(
    const CompactExpertScalesDiskTp4& sc,
    const uint8_t tail_4096[kSignTailBytes],
    uint16_t dst_full_scales_tp4[kFullScaleTp4Halves])
{
    auto ld32 = [](const uint8_t* p) -> uint32_t {
        uint32_t v = 0u;
        std::memcpy(&v, p, 4u);
        return v;
    };
    const uint8_t* in_m  = tail_4096;
    const uint8_t* out_m = tail_4096 + kSignMaskWords * 4u;

    for (uint32_t col = 0u; col < kRoutedHiddenFull; ++col) {
        const uint32_t b = col >> 7u;
        const uint32_t in_bit  = (ld32(in_m  + (col >> 5u) * 4u) >> (col & 31u)) & 1u;
        const uint32_t out_bit = (ld32(out_m + (col >> 5u) * 4u) >> (col & 31u)) & 1u;
        dst_full_scales_tp4[kFullScaleTp4GateSuOff + col] =
            static_cast<uint16_t>(sc.gate_up_su_b0[2u * b] ^ (in_bit << 15u));
        dst_full_scales_tp4[kFullScaleTp4UpSuOff + col] =
            static_cast<uint16_t>(sc.gate_up_su_b0[2u * b + 1u] ^ (in_bit << 15u));
        dst_full_scales_tp4[kFullScaleTp4DownSvOff + col] =
            static_cast<uint16_t>(sc.down_sv_b0[b] ^ (out_bit << 15u));
    }
    std::memcpy(dst_full_scales_tp4 + kFullScaleTp4GateSvOff, sc.gate_sv, kFfnTp4 * sizeof(uint16_t));
    std::memcpy(dst_full_scales_tp4 + kFullScaleTp4UpSvOff,   sc.up_sv,   kFfnTp4 * sizeof(uint16_t));
    std::memcpy(dst_full_scales_tp4 + kFullScaleTp4DownSuOff, sc.down_su, kFfnTp4 * sizeof(uint16_t));
}

// Structural validation of a 4 KiB `KMOECS01` sign tail (magic, version, zero pad, block-start bits).
inline bool validate_tp4_sign_tail(const uint8_t tail_4096[kSignTailBytes], std::string* err_out = nullptr) {
    auto fail = [&](const char* m) -> bool { if (err_out) *err_out = m; return false; };
    uint64_t magic = 0ull;
    uint32_t ver   = 0u;
    std::memcpy(&magic, tail_4096 + kSignTailMagicOff, 8u);
    std::memcpy(&ver,   tail_4096 + kSignTailMagicOff + 8u, 4u);
    if (magic != kSignTailMagic) return fail("KMOECS01 sign tail magic mismatch");
    if (ver != kSignTailVersion) return fail("KMOECS01 sign tail version mismatch");
    for (uint32_t i = kSignTailMagicOff + 12u; i < kSignTailBytes; ++i) {
        if (tail_4096[i] != 0u) return fail("KMOECS01 sign tail trailing padding is non-zero");
    }
    for (uint32_t w = 0u; w < 2u * kSignMaskWords; w += 4u) {
        uint32_t word = 0u;
        std::memcpy(&word, tail_4096 + w * 4u, 4u);
        if ((word & 1u) != 0u) return fail("KMOECS01 sign mask sets a block-start bit");
    }
    return true;
}

}  // namespace kimi_tp4
