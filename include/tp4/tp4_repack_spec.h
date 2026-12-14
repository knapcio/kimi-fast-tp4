#pragma once

#include "tp4_geometry.h"

#include <array>
#include <cstdint>
#include <cstring>

namespace kimi_tp4 {

// ============================================================================
// Exact Pack v6 TP4 (LAYOUT_MOE_CS_TP4) Specification & Zero-Dequant TP6->TP4
// Superblock Re-Sharding Map
// ============================================================================
// Kimi K3.1-Pro MoE expert geometry:
//   Full routed FFN = 3072 = 24 superblocks of 128 channels.
//   TP6: 4 superblocks/rank (512 channels)  -> 344,064 B per matrix (gate/up/down)
//   TP4: 6 superblocks/rank (768 channels)  -> 516,096 B per matrix (gate/up/down)
//   GCD(4, 6) = 2 superblocks (256 channels): EVERY TP4 rank is an exact
//   concatenation of 2 adjacent TP6 ranks with ZERO dequantization!

static constexpr uint32_t kSuperblockDim         = 128u;
static constexpr uint32_t kInSuperblocks         = 28u;    // 3584 / 128
static constexpr uint32_t kFfnFullSuperblocks    = 24u;    // 3072 / 128
static constexpr uint32_t kFfnTp6Superblocks     = 4u;     // 512 / 128
static constexpr uint32_t kFfnTp4Superblocks     = 6u;     // 768 / 128
static constexpr uint32_t kFfnTp4                = kFfnTp4Superblocks * kSuperblockDim;  // 768
static constexpr uint32_t kSharedFfnFull         = 6144u;  // 48 superblocks
static constexpr uint32_t kSharedFfnTp4          = kSharedFfnFull / kWorldSize;          // 1536 (12 superblocks)
static constexpr uint32_t kDenseFfnFull          = 33792u; // 264 superblocks
static constexpr uint32_t kDenseFfnTp4           = kDenseFfnFull / kWorldSize;           // 8448 (66 superblocks)

// Trellis k1p5 (K2=3): 1 superblock (128x128) = 64 tiles x 48 B = 3,072 B.
static constexpr uint32_t kK1p5TileBlockBytes    = 64u * 48u;  // 3,072 B
static constexpr uint32_t kExpertMatrixBytesTp6  = kFfnTp6Superblocks * kInSuperblocks * kK1p5TileBlockBytes;  // 344,064 B
static constexpr uint32_t kExpertMatrixBytesTp4  = kFfnTp4Superblocks * kInSuperblocks * kK1p5TileBlockBytes;  // 516,096 B
static constexpr uint32_t kExpertCodesBytesTp4   = 3u * kExpertMatrixBytesTp4;                                  // 1,548,288 B

// CompactExpertScales for TP4 (bit-exact mirror of kimi::moe_cs::CompactExpertScales):
//   halves [0..56)     : {gate_su_b0, up_su_b0} pairs for 28 in-blocks (112 B)
//   halves [56..84)    : down_sv_b0 for 28 out-blocks (56 B)
//   halves [84..128)   : zero pad (88 B -> 256 B header)
//   halves [128..896)  : gate_sv[768] (1,536 B)
//   halves [896..1664) : up_sv[768]   (1,536 B)
//   halves [1664..2432): down_su[768] (1,536 B)
// Exact compact payload: 256 + 3 * 1536 = 4,864 B (256-byte aligned).
static constexpr uint32_t kExpertScalesCsBytesTp4 = 256u + 3u * (kFfnTp4 * 2u);  // 4,864 B
static constexpr uint32_t kExpertStrideCsTp4      = kExpertCodesBytesTp4 + kExpertScalesCsBytesTp4;  // 1,553,152 B

// O_DIRECT 4 KiB aligned disk/cache stride (adds 3,328 B zero pad -> 8,192 B scale record):
static constexpr uint32_t kExpertScalesDiskBytesTp4 = 8192u;  // 2 x 4 KiB
static constexpr uint32_t kExpertStrideDiskTp4      = kExpertCodesBytesTp4 + kExpertScalesDiskBytesTp4;  // 1,556,480 B

static_assert(kExpertMatrixBytesTp6 == 344064u);
static_assert(kExpertMatrixBytesTp4 == 516096u && (kExpertMatrixBytesTp4 % 4096u) == 0u);
static_assert(kExpertCodesBytesTp4 == 1548288u && (kExpertCodesBytesTp4 % 4096u) == 0u);
static_assert(kExpertScalesCsBytesTp4 == 4864u && (kExpertScalesCsBytesTp4 % 256u) == 0u);
static_assert(kExpertStrideCsTp4 == 1553152u && (kExpertStrideCsTp4 % 256u) == 0u);
static_assert(kExpertStrideDiskTp4 == 1556480u && (kExpertStrideDiskTp4 % 4096u) == 0u);
static_assert(kExpertStrideDiskTp4 == kExpertAlignedBytesTp4);

struct alignas(64) CompactExpertScalesDiskTp4 {
    uint16_t gate_up_su_b0[56];   // Interleaved {gate_su_b0, up_su_b0} x 28 blocks
    uint16_t down_sv_b0[28];      // down_sv_b0 x 28 blocks
    uint16_t pad0[44];            // Zero pad to 256 B (128 halves)
    uint16_t gate_sv[kFfnTp4];    // 768 x F16
    uint16_t up_sv[kFfnTp4];      // 768 x F16
    uint16_t down_su[kFfnTp4];    // 768 x F16
    uint8_t  pad_4k[3328];        // Zero pad to 8,192 B (4 KiB O_DIRECT aligned)
};
static_assert(sizeof(CompactExpertScalesDiskTp4) == kExpertScalesDiskBytesTp4);

// ============================================================================
// Uniform TP4 Shard Helpers (ZERO ragged shards, unlike TP6!)
// ============================================================================
struct ShardRange {
    uint32_t row0 = 0u;
    uint32_t rows = 0u;
};

inline constexpr ShardRange tp4_vocab_shard(uint32_t rank)      { return {rank * kVocabTp4, kVocabTp4}; }
inline constexpr ShardRange tp4_down_proj_shard(uint32_t rank)  { return {rank * kRoutedHiddenTp4, kRoutedHiddenTp4}; }
inline constexpr ShardRange tp4_up_proj_shard(uint32_t rank)    { return {rank * kHiddenTp4, kHiddenTp4}; }
inline constexpr ShardRange tp4_router_shard(uint32_t rank)     { return {rank * (kNumExperts / kWorldSize), kNumExperts / kWorldSize}; }
inline constexpr ShardRange tp4_ffn_shard(uint32_t rank)        { return {rank * kFfnTp4, kFfnTp4}; }
inline constexpr ShardRange tp4_shared_ffn_shard(uint32_t rank) { return {rank * kSharedFfnTp4, kSharedFfnTp4}; }
inline constexpr ShardRange tp4_dense_ffn_shard(uint32_t rank)  { return {rank * kDenseFfnTp4, kDenseFfnTp4}; }

// ============================================================================
// Exact Zero-Dequant TP6 -> TP4 Superblock Re-Sharding Descriptor
// ============================================================================
struct SuperblockCopyPiece {
    uint32_t src_tp6_rank;    // 0..5
    uint32_t src_blk_offset;  // Within src rank (0..3 for MoE FFN)
    uint32_t dst_blk_offset;  // Within dst TP4 rank (0..5 for MoE FFN)
    uint32_t num_blks;        // 2 or 4 superblocks
};

// Returns the exact 2 copy pieces that assemble one TP4 rank's 6 MoE superblocks
// from the existing 6 TP6 packs without touching BF16 weights or dequantizing.
inline constexpr std::array<SuperblockCopyPiece, 2> tp6_to_tp4_moe_pieces(uint32_t tp4_rank) {
    // Global superblock range [tp4_rank * 6, tp4_rank * 6 + 6)
    // TP6 rank r owns [r * 4, r * 4 + 4):
    //   tp4_rank 0 [0..6)   <- tp6 0 [0..4) + tp6 1 [0..2)
    //   tp4_rank 1 [6..12)  <- tp6 1 [2..4) + tp6 2 [0..4)
    //   tp4_rank 2 [12..18) <- tp6 3 [0..4) + tp6 4 [0..2)
    //   tp4_rank 3 [18..24) <- tp6 4 [2..4) + tp6 5 [0..4)
    const uint32_t g0 = tp4_rank * kFfnTp4Superblocks;
    const uint32_t r0 = g0 / kFfnTp6Superblocks;
    const uint32_t off0 = g0 % kFfnTp6Superblocks;
    const uint32_t n0 = kFfnTp6Superblocks - off0;
    const uint32_t n1 = kFfnTp4Superblocks - n0;
    return {{
        SuperblockCopyPiece{r0, off0, 0u, n0},
        SuperblockCopyPiece{r0 + 1u, 0u, n0, n1},
    }};
}

// Re-shard one expert's [gate | up | down | compact_scales] directly from 6 TP6 compact blobs
// into one 4 KiB-aligned TP4 disk blob (zero dequantization, bit-exact).
inline void reshard_expert_tp6_cs_to_tp4_disk(
    const uint8_t* const tp6_expert_ptrs[6],
    uint32_t tp4_rank,
    uint8_t* dst_tp4_blob)
{
    constexpr uint32_t kTp6StrideGateUp = kInSuperblocks * kK1p5TileBlockBytes;  // 86,016 B per out_blk
    constexpr uint32_t kTp6DownRowBytes = kFfnTp6Superblocks * kK1p5TileBlockBytes;  // 12,288 B per out_blk
    constexpr uint32_t kTp4DownRowBytes = kFfnTp4Superblocks * kK1p5TileBlockBytes;  // 18,432 B per out_blk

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

    // 3. down_k1p5: [out_blk=28][in_blk=6][3072 B] (transpose-interleaved along inner dim)
    uint8_t* dst_down = dst_tp4_blob + 2u * kExpertMatrixBytesTp4;
    for (uint32_t ob = 0u; ob < kInSuperblocks; ++ob) {
        for (const auto& pc : pieces) {
            const uint8_t* src = tp6_expert_ptrs[pc.src_tp6_rank] + 2u * kExpertMatrixBytesTp6 +
                                 ob * kTp6DownRowBytes + pc.src_blk_offset * kK1p5TileBlockBytes;
            uint8_t* dst = dst_down + ob * kTp4DownRowBytes + pc.dst_blk_offset * kK1p5TileBlockBytes;
            std::memcpy(dst, src, pc.num_blks * kK1p5TileBlockBytes);
        }
    }

    // 4. CompactExpertScalesDiskTp4 (copy replicated 256 B block header from first TP6 rank + stitch sv/su)
    auto* dst_sc = reinterpret_cast<CompactExpertScalesDiskTp4*>(dst_tp4_blob + kExpertCodesBytesTp4);
    std::memset(dst_sc, 0, sizeof(CompactExpertScalesDiskTp4));

    const uint8_t* src_sc0 = tp6_expert_ptrs[pieces[0].src_tp6_rank] + 3u * kExpertMatrixBytesTp6;
    std::memcpy(dst_sc, src_sc0, 256u);  // gate_up_su_b0[56] + down_sv_b0[28] + pad0[44]

    constexpr uint32_t kTp6ScGateSvOff = 256u;
    constexpr uint32_t kTp6ScUpSvOff   = 256u + 512u * 2u;
    constexpr uint32_t kTp6ScDownSuOff = 256u + 1024u * 2u;

    for (const auto& pc : pieces) {
        const uint8_t* sc = tp6_expert_ptrs[pc.src_tp6_rank] + 3u * kExpertMatrixBytesTp6;
        const uint32_t src_ch = pc.src_blk_offset * kSuperblockDim;
        const uint32_t dst_ch = pc.dst_blk_offset * kSuperblockDim;
        const uint32_t bytes  = pc.num_blks * kSuperblockDim * 2u;
        std::memcpy(dst_sc->gate_sv + dst_ch, sc + kTp6ScGateSvOff + src_ch * 2u, bytes);
        std::memcpy(dst_sc->up_sv   + dst_ch, sc + kTp6ScUpSvOff   + src_ch * 2u, bytes);
        std::memcpy(dst_sc->down_su + dst_ch, sc + kTp6ScDownSuOff + src_ch * 2u, bytes);
    }
}

}  // namespace kimi_tp4
