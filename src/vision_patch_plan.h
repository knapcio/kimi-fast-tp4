#pragma once
#include "../include/kimi_prefix_images.h"
#include "../include/kimi_fast_batch.h"
#include "../vision_v1/kimi_vision.h"

namespace kimi::vision {

struct PatchImage {
    uint32_t gh, gw;
    uint64_t hash[2];

    kimi_vision::VisionGrid grid() const { return {1, gh, gw}; }
    size_t floats() const { return size_t(grid().num_patches()) * kimi_vision::VisionConfig::kPatchDim; }
    bool set_hash(const float* data, const uint64_t* supplied) {
        kimi_vision::image_content_hash(data, floats(), gh, gw, hash);
        return !supplied || (hash[0] == supplied[0] && hash[1] == supplied[1]);
    }
    bool matches(const float* data) const {
        uint64_t actual[2];
        kimi_vision::image_content_hash(data, floats(), gh, gw, actual);
        return hash[0] == actual[0] && hash[1] == actual[1];
    }
};

// Fixed control record, followed by one length-implied tensor per grid on
// the payload connection. Validate the entire record before forming offsets.
struct PatchPlan {
    uint32_t source, rows, count, reserved;
    PatchImage images[prefix::Images::capacity];

    uint64_t ticket{};

    bool valid(uint32_t tower, uint32_t limit) const {
        if (source != tower || !count || count > prefix::Images::capacity || reserved) return false;
        uint32_t total = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto g = images[i].grid();
            if (!g.valid() || g.num_tokens() > limit - total) return false;
            total += g.num_tokens();
        }
        return total == rows;
    }

    uint32_t first_uncached(const uint32_t* positions, uint32_t hit) const {
        uint32_t end = 0;
        for (uint32_t i = 0; i < count; ++i) {
            end += images[i].grid().num_tokens();
            if (positions[end - 1] >= hit) return i;
        }
        return count;
    }

    uint64_t digest() const {
        uint64_t d = prefix::mix64(uint64_t(source) << 32 | rows);
        d = prefix::mix64(d ^ count);
        d = prefix::mix64(d ^ ticket);
        for (uint32_t i = 0; i < count; ++i) {
            const auto& im = images[i];
            d = prefix::mix64(d ^ (uint64_t(im.gh) << 32 | im.gw));
            d = prefix::mix64(d ^ im.hash[0]);
            d = prefix::mix64(d ^ im.hash[1]);
        }
        return d;
    }
};
}  // namespace kimi::vision
