#pragma once

#include <cstddef>
#include <cstdint>

namespace kimi_tp4 {

// Exact Kimi K3.1-Pro geometry for 4-way Tensor Parallelism (4 x DGX Spark GB10).
// Every single sharded dimension divides evenly by 4 with 128/256-element alignment!
static constexpr uint32_t kWorldSize            = 4u;
static constexpr uint32_t kNumLayers            = 93u;
static constexpr uint32_t kNumMoeLayers         = 92u;
static constexpr uint32_t kNumKdaLayers         = 69u;
static constexpr uint32_t kNumMlaLayers         = 24u;
static constexpr uint32_t kNumExperts           = 896u;
static constexpr uint32_t kTopK                 = 16u;

static constexpr uint32_t kHiddenFull           = 7168u;
static constexpr uint32_t kHiddenTp4            = kHiddenFull / kWorldSize;          // 1792
static constexpr uint32_t kRoutedHiddenFull     = 3584u;
static constexpr uint32_t kRoutedHiddenTp4      = kRoutedHiddenFull / kWorldSize;    // 896
static constexpr uint32_t kHeadsFull            = 96u;
static constexpr uint32_t kHeadsTp4             = kHeadsFull / kWorldSize;           // 24
static constexpr uint32_t kHeadDim              = 128u;
static constexpr uint32_t kKdaOutTp4            = kHeadsTp4 * kHeadDim;              // 3072
static constexpr uint32_t kVocabFull            = 163840u;
static constexpr uint32_t kVocabTp4             = kVocabFull / kWorldSize;           // 40960
static constexpr uint32_t kKvLatent             = 512u;
static constexpr uint32_t kKvRope               = 64u;

// Exact MoE expert blob sizing (6 superblocks x 28 x 3072 B = 516,096 B per matrix;
// CompactExpertScales = 256 B block header + 3 * 768 * 2 B = 4,864 B -> 1,553,152 B raw;
// 4 KiB O_DIRECT aligned -> 1,556,480 B = 380 x 4 KiB = 1.484375 MiB).
static constexpr uint32_t kExpertRawBytesTp4        = 3u * 516096u + 4864u;  // 1,553,152 B
static constexpr uint32_t kOdirectAlign             = 4096u;
static constexpr uint32_t kExpertAlignedBytesTp4 =
    ((kExpertRawBytesTp4 + kOdirectAlign - 1u) / kOdirectAlign) * kOdirectAlign;  // 1,556,480 B

static_assert(kHiddenFull % kWorldSize == 0u && (kHiddenTp4 % 256u) == 0u);
static_assert(kRoutedHiddenFull % kWorldSize == 0u && (kRoutedHiddenTp4 % 128u) == 0u);
static_assert(kHeadsFull % kWorldSize == 0u && kHeadsTp4 == 24u);
static_assert((kKdaOutTp4 % 256u) == 0u);
static_assert(kVocabFull % kWorldSize == 0u && (kVocabTp4 % 256u) == 0u);
static_assert((kExpertAlignedBytesTp4 % kOdirectAlign) == 0u);

// GPU-to-CPU NVMe proxy limits (Astra 6.3 P0 fix: staging >= max cold batch, covers wide decode!).
// For decode: <= 128 cold experts/layer (128 * 1.484 MiB = 190 MiB if full staging; for tiled
// prefill/wide bursts > 128, caller tiles into sub-batches of kMaxColdPerLayer).
static constexpr uint32_t kMaxColdPerLayer  = 128u;
static constexpr uint32_t kStagingRingSlots = 128u;
static_assert(kStagingRingSlots >= kMaxColdPerLayer,
              "staging ring must hold at least one full cold batch");

}  // namespace kimi_tp4
