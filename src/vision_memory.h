#pragma once
#include <cstdint>

namespace kimi::vision {
// All ranks use the same plan-time snapshot. A failed query contributes zero.
constexpr uint32_t preferred_rank(const uint64_t* available, uint32_t world) {
    uint32_t best = UINT32_MAX;
    for (uint32_t r = 0; r < world; ++r) {
        if (available[r] && (best == UINT32_MAX || available[r] > available[best])) best = r;
    }
    return best;
}

// Each rank quotes capacity with and without a local tower.
struct TowerBudget {
    uint64_t room = UINT64_MAX;
    uint64_t upload_room = UINT64_MAX;
    uint32_t text_pages{}, owner_pages{}, cache_tokens{};
};

// Rank zero's pack header supplies the canonical identity when present.
struct PackOffer {
    uint64_t available, reservation, checksum, header_present;
    uint64_t upload_bytes{};
};

constexpr uint32_t tower_rank(const PackOffer* offers, uint32_t world,
                              const TowerBudget* budgets = nullptr, uint64_t remote_staging = 0) {
    uint32_t first = 0, best = UINT32_MAX;
    while (first < world && !offers[first].reservation) ++first;
    if (first == world) return UINT32_MAX;
    const uint64_t checksum = offers[0].header_present ? offers[0].checksum : offers[first].checksum;
    for (uint32_t r = first; r < world; ++r) {
        const auto& offer = offers[r];
        const uint64_t staging = r ? remote_staging : 0;
        if (budgets) {
            const auto& b = budgets[r];
            if (offer.reservation > b.room || staging > b.room - offer.reservation ||
                offer.upload_bytes > b.upload_room || staging > b.upload_room - offer.upload_bytes) continue;
        }
        if (offer.reservation && offer.checksum == checksum && offer.available &&
            (best == UINT32_MAX || offer.available > offers[best].available)) best = r;
    }
    return best;
}

// Keep the discovered offers intact: the first verified pack may define the
// canonical checksum even after its rank failed to load.
inline uint32_t retry_tower(const PackOffer* offers, uint32_t world, TowerBudget* budgets,
                            uint64_t staging, uint32_t failed) {
    budgets[failed].room = 0;
    return tower_rank(offers, world, budgets, staging);
}

constexpr uint64_t final_tower_room(uint64_t ceiling, uint64_t total, uint64_t provisional,
                                    uint32_t owner_pages, uint32_t planned_pages) {
    const auto text = total - provisional;
    return owner_pages >= planned_pages && text < ceiling ? ceiling - text : 0;
}

constexpr uint32_t shared_pages(const TowerBudget* budgets, uint32_t world, uint32_t owner) {
    uint32_t pages = UINT32_MAX;
    for (uint32_t r = 0; r < world; ++r) {
        const auto limit = r == owner ? budgets[r].owner_pages : budgets[r].text_pages;
        if (limit < pages) pages = limit;
    }
    return pages;
}

constexpr uint32_t plan_pages(uint64_t ceiling, uint64_t total, uint64_t fixed, uint64_t per_page,
                              uint32_t world, uint32_t requested, bool automatic) {
    if (total <= ceiling) return requested;
    if (!automatic || fixed >= ceiling || !per_page) return 0;
    const auto fit = (ceiling - fixed) / per_page * world;
    return fit < requested ? uint32_t(fit) : requested;
}

// A fixed pool must fit in full. An automatic pool may shrink to its scheduler
// and mirror floor. An oversized optional pack leaves the text plan available.
constexpr uint64_t reservation_room(uint64_t ceiling, uint64_t total, uint64_t fixed,
                                    uint64_t kv_floor, bool automatic) {
    const uint64_t floor = automatic && fixed + kv_floor < total ? fixed + kv_floor : total;
    return floor <= ceiling ? ceiling - floor : 0;
}
}  // namespace kimi::vision
