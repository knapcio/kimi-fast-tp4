#pragma once

#include "tp4_geometry.h"
#include "tp4_pack_format.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kimi_tp4 {

// ============================================================================
// Idea #1: Prefill Routing Histogram (`[num_layers][num_experts]` uint32 counts)
// ============================================================================
class PrefillHistogram {
public:
    explicit PrefillHistogram(uint32_t num_layers = kNumMoeLayers,
                              uint32_t num_experts = kNumExperts)
        : num_layers_(num_layers),
          num_experts_(num_experts),
          counts_(size_t(num_layers) * size_t(num_experts), 0u) {
        if (num_layers_ == 0u || num_experts_ == 0u) {
            throw std::invalid_argument("PrefillHistogram dimensions must be non-zero");
        }
    }

    void reset() {
        std::fill(counts_.begin(), counts_.end(), 0u);
        total_tokens_ = 0ull;
    }

    void record(uint32_t layer, uint16_t expert_id, uint32_t delta = 1u) {
        if (layer >= num_layers_ || expert_id >= num_experts_) {
            throw std::out_of_range("PrefillHistogram::record index out of range");
        }
        uint32_t& slot = counts_[size_t(layer) * num_experts_ + expert_id];
        if (slot > std::numeric_limits<uint32_t>::max() - delta) {
            slot = std::numeric_limits<uint32_t>::max();
        } else {
            slot += delta;
        }
    }

    void record_batch(uint32_t layer, const std::vector<uint16_t>& experts, uint32_t delta = 1u) {
        if (layer >= num_layers_) {
            throw std::out_of_range("PrefillHistogram::record_batch layer out of range");
        }
        uint32_t* row = counts_.data() + size_t(layer) * num_experts_;
        for (uint16_t e : experts) {
            if (e >= num_experts_) {
                throw std::out_of_range("PrefillHistogram::record_batch expert out of range");
            }
            if (row[e] > std::numeric_limits<uint32_t>::max() - delta) {
                row[e] = std::numeric_limits<uint32_t>::max();
            } else {
                row[e] += delta;
            }
        }
    }

    void add_tokens(uint64_t n) { total_tokens_ += n; }
    uint64_t total_tokens() const { return total_tokens_; }

    void merge_from(const PrefillHistogram& other) {
        if (other.num_layers_ != num_layers_ || other.num_experts_ != num_experts_) {
            throw std::invalid_argument("PrefillHistogram::merge_from shape mismatch");
        }
        for (size_t i = 0; i < counts_.size(); ++i) {
            uint32_t d = other.counts_[i];
            if (counts_[i] > std::numeric_limits<uint32_t>::max() - d) {
                counts_[i] = std::numeric_limits<uint32_t>::max();
            } else {
                counts_[i] += d;
            }
        }
        total_tokens_ += other.total_tokens_;
    }

    uint32_t count(uint32_t layer, uint16_t expert_id) const {
        if (layer >= num_layers_ || expert_id >= num_experts_) {
            throw std::out_of_range("PrefillHistogram::count index out of range");
        }
        return counts_[size_t(layer) * num_experts_ + expert_id];
    }

    uint32_t num_layers() const { return num_layers_; }
    uint32_t num_experts() const { return num_experts_; }
    const std::vector<uint32_t>& raw_counts() const { return counts_; }

    uint64_t digest() const {
        return xxh64(counts_.data(), counts_.size() * sizeof(uint32_t), total_tokens_);
    }

private:
    uint32_t num_layers_;
    uint32_t num_experts_;
    uint64_t total_tokens_ = 0ull;
    std::vector<uint32_t> counts_;
};

// ============================================================================
// Idea #5 + #1 + #4 + #8: Non-Uniform Per-Layer Lockstep Multi-Layer Cache
// ============================================================================
// Uses deterministic LRU per layer (Fable proved LRU == Decaying-LFU at equal
// pin and faster/simpler), with:
//   - Per-layer non-uniform pinned_ids[L] and base dyn_cap[L] (#5)
//   - Two-phase reserve_batch() -> commit_reservation() / abort_reservation()
//     (100% side-effect free on abort, strict in-batch eviction protection)
//   - Prefill routing histogram lockstep admission (#1)
//   - Lockstep emergency shrink/restore of base dynamic slots (#4)
//   - Lockstep KV-pool borrowable dynamic slot grant/reclaim (#8)
//   - Global 64-bit lockstep_digest() covering all layers + valve/loan state

struct EvictedSlot {
    uint32_t layer = 0u;
    int32_t  expert_id = -1;  // -1 if the reclaimed/dropped slot was free
    int32_t  ram_slot = -1;
};

struct PrefillAdmitItem {
    uint32_t layer = 0u;
    uint16_t expert_id = 0u;
    int32_t  ram_slot = -1;
    int32_t  victim_expert_id = -1;  // -1 if admitted into a free slot
    uint32_t prefill_count = 0u;
};

struct PrefillLayerPlan {
    uint32_t                      layer = 0u;
    std::vector<uint16_t>         hot_to_touch;
    std::vector<PrefillAdmitItem> admit_in_lru_order;
};

struct PrefillAdmissionPlan {
    uint64_t                      generation = 0ull;
    bool                          active = false;
    std::vector<PrefillAdmitItem> fetch_plan;   // ordered by (layer ASC, expert_id ASC)
    std::vector<PrefillLayerPlan> layer_plans;  // per-layer commit payloads
};

class Tp4MultiLayerCache;
class ScopedReservation;

class Tp4LayerDirectory {
public:
    static constexpr int32_t kNotResident = -1;

    struct PendingAdmission {
        uint16_t expert_id = 0u;
        int32_t  victim_expert_id = -1;  // -1 if filling a free dynamic/loan slot
        int32_t  ram_slot = kNotResident;  // -1 if staging-only
    };

    struct Reservation {
        uint32_t                      layer = 0u;
        uint64_t                      generation = 0ull;
        std::vector<uint16_t>         hot_experts;
        std::vector<int32_t>          hot_ram_slots;
        std::vector<uint16_t>         cold_experts;
        std::vector<PendingAdmission> pending_admissions;
        bool                          active = false;
    };

    Tp4LayerDirectory(uint32_t layer_idx,
                      uint32_t num_experts,
                      const std::vector<uint16_t>& pinned_experts,
                      uint32_t base_dyn_cap)
        : layer_idx_(layer_idx),
          num_experts_(num_experts),
          slot_of_(num_experts, kNotResident),
          is_pinned_(num_experts, 0u),
          lru_pos_(num_experts, -1) {
        if (num_experts_ == 0u) {
            throw std::invalid_argument("Tp4LayerDirectory num_experts must be > 0");
        }
        int32_t next_slot = 0;
        for (uint16_t e : pinned_experts) {
            if (e >= num_experts_) {
                throw std::out_of_range("pinned expert id out of range");
            }
            if (is_pinned_[e]) continue;
            is_pinned_[e] = 1u;
            pinned_list_.push_back(e);
            slot_of_[e] = next_slot++;
        }
        pinned_count_ = static_cast<uint32_t>(next_slot);
        const uint32_t max_dyn = num_experts_ - pinned_count_;
        base_dyn_cap_ = std::min(base_dyn_cap, max_dyn);
        loan_base_slot_ = static_cast<int32_t>(pinned_count_ + base_dyn_cap_);
        next_loan_slot_id_ = loan_base_slot_;

        free_base_slots_.reserve(base_dyn_cap_);
        for (uint32_t i = 0u; i < base_dyn_cap_; ++i) {
            free_base_slots_.push_back(static_cast<int32_t>(pinned_count_ + i));
        }
        lru_ring_.reserve(base_dyn_cap_);
    }

    uint32_t layer_idx() const { return layer_idx_; }
    uint32_t num_experts() const { return num_experts_; }
    uint32_t pinned_count() const { return pinned_count_; }
    uint32_t base_dyn_cap() const { return base_dyn_cap_; }
    uint32_t dropped_base_count() const { return static_cast<uint32_t>(dropped_base_slots_.size()); }
    uint32_t loaned_slot_count() const { return loaned_active_count_; }
    uint32_t effective_dyn_cap() const {
        return (base_dyn_cap_ - dropped_base_count()) + loaned_active_count_;
    }
    uint32_t total_effective_cap() const { return pinned_count_ + effective_dyn_cap(); }
    uint32_t max_additional_loan_slots() const {
        const uint32_t allocated_cap = pinned_count_ + base_dyn_cap_ + loaned_active_count_;
        return (allocated_cap < num_experts_) ? (num_experts_ - allocated_cap) : 0u;
    }
    uint32_t resident_dynamic_count() const { return static_cast<uint32_t>(lru_ring_.size()); }
    bool     has_pending_reservation() const { return has_pending_; }
    bool     has_prefill_pending() const { return prefill_pending_; }
    uint64_t reservation_generation() const { return reservation_generation_; }
    void     set_prefill_pending(bool pending) { prefill_pending_ = pending; }

    bool is_pinned(uint16_t e) const { return e < num_experts_ && is_pinned_[e] != 0u; }
    bool is_resident(uint16_t e) const { return e < num_experts_ && slot_of_[e] != kNotResident; }
    int32_t ram_slot(uint16_t e) const { return (e < num_experts_) ? slot_of_[e] : kNotResident; }
    bool is_loan_slot(int32_t slot) const { return slot >= loan_base_slot_; }
    bool is_base_dyn_slot(int32_t slot) const {
        return slot >= static_cast<int32_t>(pinned_count_) && slot < loan_base_slot_;
    }

    // Phase 1: classify hot/cold and reserve victim/free slots WITHOUT mutating residency or LRU.
    // Abort is 100% side-effect free.
    Reservation reserve_batch(const std::vector<uint16_t>& experts, bool admit_cold = true) {
        if (has_pending_) {
            throw std::logic_error("previous reservation not committed or aborted");
        }
        if (prefill_pending_) {
            throw std::logic_error("cannot reserve batch while prefill histogram admission is pending");
        }

        // Normalize to deterministic sorted-unique expert IDs
        std::vector<uint16_t> sorted_unique = experts;
        std::sort(sorted_unique.begin(), sorted_unique.end());
        sorted_unique.erase(std::unique(sorted_unique.begin(), sorted_unique.end()),
                            sorted_unique.end());

        Reservation res;
        res.layer = layer_idx_;
        res.hot_experts.reserve(sorted_unique.size());
        res.hot_ram_slots.reserve(sorted_unique.size());

        std::vector<uint8_t> protected_mask(num_experts_, 0u);
        for (uint16_t e : sorted_unique) {
            if (e >= num_experts_) {
                throw std::out_of_range("expert id out of range");
            }
            protected_mask[e] = 1u;
            if (slot_of_[e] != kNotResident) {
                res.hot_experts.push_back(e);
                res.hot_ram_slots.push_back(slot_of_[e]);
            } else {
                res.cold_experts.push_back(e);
            }
        }

        pending_protected_experts_ = sorted_unique;
        pending_reserved_free_slots_.clear();
        pending_victim_experts_.clear();

        if (admit_cold && effective_dyn_cap() > 0u) {
            size_t base_free_idx = 0u;
            size_t loan_free_idx = 0u;
            std::vector<uint8_t> victim_claimed(lru_ring_.size(), 0u);

            for (uint16_t e : res.cold_experts) {
                if (base_free_idx < free_base_slots_.size()) {
                    const int32_t slot = free_base_slots_[base_free_idx++];
                    res.pending_admissions.push_back({e, -1, slot});
                    pending_reserved_free_slots_.push_back(slot);
                } else if (loan_free_idx < free_loan_slots_.size()) {
                    const int32_t slot = free_loan_slots_[loan_free_idx++];
                    res.pending_admissions.push_back({e, -1, slot});
                    pending_reserved_free_slots_.push_back(slot);
                } else {
                    int32_t found_slot = kNotResident;
                    int32_t found_victim = -1;
                    for (size_t i = 0u; i < lru_ring_.size(); ++i) {
                        if (victim_claimed[i]) continue;
                        const uint16_t cand = lru_ring_[i].expert_id;
                        if (protected_mask[cand]) continue;
                        victim_claimed[i] = 1u;
                        found_slot = lru_ring_[i].ram_slot;
                        found_victim = static_cast<int32_t>(cand);
                        pending_victim_experts_.push_back(cand);
                        break;
                    }
                    res.pending_admissions.push_back({e, found_victim, found_slot});
                }
            }
        } else {
            for (uint16_t e : res.cold_experts) {
                res.pending_admissions.push_back({e, -1, kNotResident});
            }
        }

        ++reservation_generation_;
        res.generation = reservation_generation_;
        res.active = true;
        has_pending_ = true;
        pending_generation_ = reservation_generation_;
        return res;
    }

    // Phase 2a: commit after NVMe DMA + copy succeeds (validates monotonic generation token)
    void commit_reservation(Reservation& res) {
        if (!has_pending_ || !res.active || res.layer != layer_idx_ ||
            res.generation == 0ull || res.generation != pending_generation_) {
            throw std::logic_error("no matching active reservation to commit");
        }

        // Touch hot dynamic hits deterministically in sorted order
        for (uint16_t e : res.hot_experts) {
            if (!is_pinned_[e]) {
                touch_lru(e);
            }
        }

        // Apply cold admissions
        for (const auto& adm : res.pending_admissions) {
            if (adm.ram_slot == kNotResident) continue;
            if (adm.victim_expert_id >= 0) {
                erase_from_lru(static_cast<uint16_t>(adm.victim_expert_id));
            } else {
                remove_free_slot(adm.ram_slot);
            }
            push_back_lru(adm.expert_id, adm.ram_slot);
        }

        clear_pending_state();
        res.active = false;
    }

    // Phase 2b: abort if NVMe DMA fails — 100% side-effect free (validates generation token)
    void abort_reservation(Reservation& res) {
        if (!has_pending_ || !res.active || res.layer != layer_idx_ ||
            res.generation == 0ull || res.generation != pending_generation_) {
            throw std::logic_error("no matching active reservation to abort");
        }
        clear_pending_state();
        res.active = false;
    }

    // Phase 2 (Lockstep): finalize after mandatory 4-rank AND-AllReduce DMA status vote.
    // All 4 ranks pass the same reduced `all_ranks_dma_ok` so 1 rank never aborts while 3 commit.
    // Returns true if committed, false if aborted.
    bool finalize_reservation_lockstep(Reservation& res, bool all_ranks_dma_ok) {
        if (all_ranks_dma_ok) {
            commit_reservation(res);
            return true;
        }
        abort_reservation(res);
        return false;
    }

    // Idea #1 (Phase 1 — read-only planning): compute deterministic prefill-histogram
    // victim/slot fetch plan WITHOUT mutating slot_of_, lru_ring_, or free slot pools.
    PrefillLayerPlan plan_histogram_row(const uint32_t* counts_row,
                                        uint32_t max_admit_bps) const {
        if (has_pending_) {
            throw std::logic_error("cannot plan prefill histogram during active reservation");
        }
        if (prefill_pending_) {
            throw std::logic_error("prefill histogram admission already pending on layer");
        }

        PrefillLayerPlan plan;
        plan.layer = layer_idx_;

        const uint32_t eff_cap = effective_dyn_cap();
        if (eff_cap == 0u || max_admit_bps == 0u) return plan;

        const uint32_t bps = std::min(max_admit_bps, 10000u);
        const uint32_t budget = static_cast<uint32_t>((uint64_t(eff_cap) * bps) / 10000ull);
        if (budget == 0u) return plan;

        struct Cand {
            uint16_t expert_id;
            uint32_t count;
        };
        std::vector<Cand> cands;
        cands.reserve(num_experts_ - pinned_count_);
        for (uint32_t e = 0u; e < num_experts_; ++e) {
            if (is_pinned_[e]) continue;
            const uint32_t c = counts_row[e];
            if (c > 0u) {
                cands.push_back({static_cast<uint16_t>(e), c});
            }
        }
        if (cands.empty()) return plan;

        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.count != b.count) return a.count > b.count;
            return a.expert_id < b.expert_id;
        });

        // Protect & schedule LRU refresh for already-resident dynamic experts within top eff_cap.
        std::vector<uint8_t> protected_mask(num_experts_, 0u);
        const size_t protect_limit = std::min<size_t>(cands.size(), eff_cap);
        for (size_t i = 0u; i < protect_limit; ++i) {
            const uint16_t e = cands[i].expert_id;
            if (slot_of_[e] != kNotResident) {
                protected_mask[e] = 1u;
                plan.hot_to_touch.push_back(e);
            }
        }

        // Count slots available without evicting protected top already-resident dynamic experts
        size_t unprotected_lru = 0u;
        for (const auto& entry : lru_ring_) {
            if (!protected_mask[entry.expert_id]) ++unprotected_lru;
        }
        const size_t available_slots =
            free_base_slots_.size() + free_loan_slots_.size() + unprotected_lru;
        const size_t admit_limit = std::min<size_t>(budget, available_slots);
        if (admit_limit == 0u) return plan;

        // Select top `admit_limit` cold (non-resident) experts
        std::vector<Cand> selected_cold;
        selected_cold.reserve(admit_limit);
        for (const auto& c : cands) {
            if (slot_of_[c.expert_id] == kNotResident) {
                selected_cold.push_back(c);
                protected_mask[c.expert_id] = 1u;
                if (selected_cold.size() == admit_limit) break;
            }
        }
        if (selected_cold.empty()) return plan;

        // Assign slots/victims from lowest-ranked selected to highest-ranked selected so #1
        // prefill expert lands at MRU on commit, WITHOUT mutating any directory state yet.
        size_t base_free_idx = 0u;
        size_t loan_free_idx = 0u;
        size_t lru_scan_idx  = 0u;
        plan.admit_in_lru_order.reserve(selected_cold.size());
        for (auto it = selected_cold.rbegin(); it != selected_cold.rend(); ++it) {
            const uint16_t e = it->expert_id;
            int32_t target_slot = kNotResident;
            int32_t victim_id = -1;

            if (base_free_idx < free_base_slots_.size()) {
                target_slot = free_base_slots_[base_free_idx++];
            } else if (loan_free_idx < free_loan_slots_.size()) {
                target_slot = free_loan_slots_[loan_free_idx++];
            } else {
                while (lru_scan_idx < lru_ring_.size()) {
                    const uint16_t cand = lru_ring_[lru_scan_idx].expert_id;
                    const int32_t  slot = lru_ring_[lru_scan_idx].ram_slot;
                    ++lru_scan_idx;
                    if (protected_mask[cand]) continue;
                    victim_id = static_cast<int32_t>(cand);
                    target_slot = slot;
                    break;
                }
            }

            if (target_slot == kNotResident) {
                continue;
            }
            plan.admit_in_lru_order.push_back({layer_idx_, e, target_slot, victim_id, it->count});
        }

        return plan;
    }

    // Idea #1 (Phase 2 — commit): apply planned hot touches and cold admissions after DMA succeeds.
    void commit_histogram_plan(const PrefillLayerPlan& plan) {
        if (has_pending_) {
            throw std::logic_error("cannot commit prefill histogram during active reservation");
        }
        if (!prefill_pending_ || plan.layer != layer_idx_) {
            throw std::logic_error("no matching pending prefill histogram plan to commit");
        }

        // Touch already-resident top dynamic experts from lowest rank to highest rank
        for (auto it = plan.hot_to_touch.rbegin(); it != plan.hot_to_touch.rend(); ++it) {
            touch_lru(*it);
        }

        // Admit from lowest-ranked selected to highest-ranked selected so #1 sits at MRU
        for (const auto& adm : plan.admit_in_lru_order) {
            if (adm.ram_slot == kNotResident) continue;
            if (adm.victim_expert_id >= 0) {
                erase_from_lru(static_cast<uint16_t>(adm.victim_expert_id));
            } else {
                remove_free_slot(adm.ram_slot);
            }
            push_back_lru(adm.expert_id, adm.ram_slot);
        }
    }

    // Idea #4: drop up to `count` base dynamic slots (free base slots first, then LRU base victims).
    // NEVER touches pinned experts, active/pending experts, or KV-loaned slots.
    std::vector<EvictedSlot> shrink_base_slots(uint32_t count) {
        if (prefill_pending_) {
            throw std::logic_error("cannot shrink base slots while prefill histogram admission is pending");
        }
        std::vector<EvictedSlot> dropped;
        if (count == 0u) return dropped;
        dropped.reserve(count);

        // 1. Prefer dropping unreserved free base slots (highest slot ID first)
        for (size_t idx = free_base_slots_.size(); idx > 0u && dropped.size() < count; --idx) {
            const int32_t s = free_base_slots_[idx - 1u];
            if (is_reserved_free_slot(s)) continue;
            free_base_slots_.erase(free_base_slots_.begin() + static_cast<std::ptrdiff_t>(idx - 1u));
            dropped_base_slots_.push_back(s);
            dropped.push_back({layer_idx_, -1, s});
        }

        // 2. Evict LRU non-active base dynamic victims
        while (dropped.size() < count) {
            int32_t found_idx = -1;
            for (size_t i = 0u; i < lru_ring_.size(); ++i) {
                const auto& entry = lru_ring_[i];
                if (!is_base_dyn_slot(entry.ram_slot)) continue;
                if (is_protected_pending_expert(entry.expert_id)) continue;
                found_idx = static_cast<int32_t>(i);
                break;
            }
            if (found_idx < 0) break;
            const auto entry = lru_ring_[static_cast<size_t>(found_idx)];
            erase_from_lru(entry.expert_id);
            dropped_base_slots_.push_back(entry.ram_slot);
            dropped.push_back({layer_idx_, static_cast<int32_t>(entry.expert_id), entry.ram_slot});
        }

        return dropped;
    }

    // Idea #4: restore up to `count` previously dropped base dynamic slots
    uint32_t restore_base_slots(uint32_t count) {
        if (prefill_pending_) {
            throw std::logic_error("cannot restore base slots while prefill histogram admission is pending");
        }
        uint32_t restored = 0u;
        while (restored < count && !dropped_base_slots_.empty()) {
            const int32_t s = dropped_base_slots_.back();
            dropped_base_slots_.pop_back();
            insert_sorted(free_base_slots_, s);
            ++restored;
        }
        return restored;
    }

    // Idea #8: grant up to `count` KV-loaned dynamic slots to this layer
    uint32_t grant_loan_slots(uint32_t count) {
        if (prefill_pending_) {
            throw std::logic_error("cannot grant loan slots while prefill histogram admission is pending");
        }
        const uint32_t allowed = std::min(count, max_additional_loan_slots());
        for (uint32_t i = 0u; i < allowed; ++i) {
            int32_t slot = 0;
            if (!reclaimed_loan_slots_.empty()) {
                slot = reclaimed_loan_slots_.front();
                reclaimed_loan_slots_.erase(reclaimed_loan_slots_.begin());
            } else {
                slot = next_loan_slot_id_++;
            }
            insert_sorted(free_loan_slots_, slot);
            ++loaned_active_count_;
        }
        return allowed;
    }

    // Idea #8: reclaim up to `count` KV-loaned dynamic slots (free loan slots first, then LRU loan
    // victims; NEVER touches pinned, active/pending, or base dynamic slots).
    std::vector<EvictedSlot> reclaim_loan_slots(uint32_t count) {
        if (prefill_pending_) {
            throw std::logic_error("cannot reclaim loan slots while prefill histogram admission is pending");
        }
        std::vector<EvictedSlot> reclaimed;
        if (count == 0u || loaned_active_count_ == 0u) return reclaimed;
        reclaimed.reserve(std::min(count, loaned_active_count_));

        // 1. Reclaim unreserved free loan slots first (highest slot ID first)
        for (size_t idx = free_loan_slots_.size(); idx > 0u && reclaimed.size() < count; --idx) {
            const int32_t s = free_loan_slots_[idx - 1u];
            if (is_reserved_free_slot(s)) continue;
            free_loan_slots_.erase(free_loan_slots_.begin() + static_cast<std::ptrdiff_t>(idx - 1u));
            insert_sorted(reclaimed_loan_slots_, s);
            --loaned_active_count_;
            reclaimed.push_back({layer_idx_, -1, s});
        }

        // 2. Evict LRU non-active experts occupying loaned slots
        while (reclaimed.size() < count && loaned_active_count_ > 0u) {
            int32_t found_idx = -1;
            for (size_t i = 0u; i < lru_ring_.size(); ++i) {
                const auto& entry = lru_ring_[i];
                if (!is_loan_slot(entry.ram_slot)) continue;
                if (is_protected_pending_expert(entry.expert_id)) continue;
                found_idx = static_cast<int32_t>(i);
                break;
            }
            if (found_idx < 0) break;
            const auto entry = lru_ring_[static_cast<size_t>(found_idx)];
            erase_from_lru(entry.expert_id);
            insert_sorted(reclaimed_loan_slots_, entry.ram_slot);
            --loaned_active_count_;
            reclaimed.push_back({layer_idx_, static_cast<int32_t>(entry.expert_id), entry.ram_slot});
        }

        return reclaimed;
    }

    // Deterministic 64-bit FNV-1a digest of this layer's entire state
    uint64_t state_digest() const {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(layer_idx_);
        mix(pinned_count_);
        mix(base_dyn_cap_);
        mix(loaned_active_count_);
        for (uint16_t e : pinned_list_) {
            mix(e);
            mix(static_cast<uint32_t>(slot_of_[e]));
        }
        mix(free_base_slots_.size());
        for (int32_t s : free_base_slots_) mix(static_cast<uint32_t>(s));
        mix(dropped_base_slots_.size());
        for (int32_t s : dropped_base_slots_) mix(static_cast<uint32_t>(s));
        mix(free_loan_slots_.size());
        for (int32_t s : free_loan_slots_) mix(static_cast<uint32_t>(s));
        mix(lru_ring_.size());
        for (const auto& entry : lru_ring_) {
            mix(entry.expert_id);
            mix(static_cast<uint32_t>(entry.ram_slot));
        }
        return h;
    }

    // Self-check for tests & debug assertions
    bool verify_invariants() const {
        if (pinned_count_ != pinned_list_.size()) return false;
        if (pinned_count_ + base_dyn_cap_ + loaned_active_count_ > num_experts_) return false;

        std::vector<int32_t> seen_slots;
        seen_slots.reserve(pinned_count_ + base_dyn_cap_ + loaned_active_count_);

        for (uint16_t e : pinned_list_) {
            if (!is_pinned_[e]) return false;
            if (slot_of_[e] < 0 || slot_of_[e] >= static_cast<int32_t>(pinned_count_)) return false;
            if (lru_pos_[e] != -1) return false;
            seen_slots.push_back(slot_of_[e]);
        }

        uint32_t occ_base = 0u;
        uint32_t occ_loan = 0u;
        for (size_t i = 0u; i < lru_ring_.size(); ++i) {
            const auto& entry = lru_ring_[i];
            if (entry.expert_id >= num_experts_) return false;
            if (is_pinned_[entry.expert_id]) return false;
            if (slot_of_[entry.expert_id] != entry.ram_slot) return false;
            if (lru_pos_[entry.expert_id] != static_cast<int32_t>(i)) return false;
            if (is_base_dyn_slot(entry.ram_slot)) ++occ_base;
            else if (is_loan_slot(entry.ram_slot)) ++occ_loan;
            else return false;
            seen_slots.push_back(entry.ram_slot);
        }

        for (int32_t s : free_base_slots_) {
            if (!is_base_dyn_slot(s)) return false;
            seen_slots.push_back(s);
        }
        for (int32_t s : dropped_base_slots_) {
            if (!is_base_dyn_slot(s)) return false;
            seen_slots.push_back(s);
        }
        for (int32_t s : free_loan_slots_) {
            if (!is_loan_slot(s)) return false;
            seen_slots.push_back(s);
        }

        if (occ_base + free_base_slots_.size() + dropped_base_slots_.size() != base_dyn_cap_) {
            return false;
        }
        if (occ_loan + free_loan_slots_.size() != loaned_active_count_) {
            return false;
        }

        // All active/free/dropped slots must be unique
        std::sort(seen_slots.begin(), seen_slots.end());
        if (std::adjacent_find(seen_slots.begin(), seen_slots.end()) != seen_slots.end()) {
            return false;
        }

        // Every resident expert in slot_of_ must be accounted for
        uint32_t resident_total = 0u;
        for (uint32_t e = 0u; e < num_experts_; ++e) {
            if (slot_of_[e] != kNotResident) {
                ++resident_total;
            } else if (lru_pos_[e] != -1) {
                return false;
            }
        }
        if (resident_total != pinned_count_ + lru_ring_.size()) return false;
        return true;
    }

private:
    struct LruEntry {
        uint16_t expert_id;
        int32_t  ram_slot;
    };

    static void insert_sorted(std::vector<int32_t>& vec, int32_t val) {
        auto it = std::lower_bound(vec.begin(), vec.end(), val);
        vec.insert(it, val);
    }

    void remove_free_slot(int32_t slot) {
        auto& pool = is_loan_slot(slot) ? free_loan_slots_ : free_base_slots_;
        auto it = std::lower_bound(pool.begin(), pool.end(), slot);
        if (it == pool.end() || *it != slot) {
            throw std::logic_error("expected free slot not found during commit");
        }
        pool.erase(it);
    }

    void touch_lru(uint16_t e) {
        const int32_t idx = lru_pos_[e];
        if (idx < 0 || static_cast<size_t>(idx) + 1u == lru_ring_.size()) return;
        const LruEntry item = lru_ring_[static_cast<size_t>(idx)];
        lru_ring_.erase(lru_ring_.begin() + idx);
        lru_ring_.push_back(item);
        for (size_t i = static_cast<size_t>(idx); i < lru_ring_.size(); ++i) {
            lru_pos_[lru_ring_[i].expert_id] = static_cast<int32_t>(i);
        }
    }

    void erase_from_lru(uint16_t e) {
        const int32_t idx = lru_pos_[e];
        if (idx >= 0) {
            lru_ring_.erase(lru_ring_.begin() + idx);
            for (size_t j = static_cast<size_t>(idx); j < lru_ring_.size(); ++j) {
                lru_pos_[lru_ring_[j].expert_id] = static_cast<int32_t>(j);
            }
        }
        slot_of_[e] = kNotResident;
        lru_pos_[e] = -1;
    }

    void push_back_lru(uint16_t e, int32_t slot) {
        lru_pos_[e] = static_cast<int32_t>(lru_ring_.size());
        lru_ring_.push_back({e, slot});
        slot_of_[e] = slot;
    }

    bool is_reserved_free_slot(int32_t slot) const {
        if (!has_pending_) return false;
        return std::find(pending_reserved_free_slots_.begin(),
                         pending_reserved_free_slots_.end(),
                         slot) != pending_reserved_free_slots_.end();
    }

    bool is_protected_pending_expert(uint16_t e) const {
        if (!has_pending_) return false;
        if (std::binary_search(pending_protected_experts_.begin(),
                               pending_protected_experts_.end(), e)) {
            return true;
        }
        return std::find(pending_victim_experts_.begin(),
                         pending_victim_experts_.end(), e) != pending_victim_experts_.end();
    }

    void clear_pending_state() {
        has_pending_ = false;
        pending_generation_ = 0ull;
        pending_protected_experts_.clear();
        pending_reserved_free_slots_.clear();
        pending_victim_experts_.clear();
    }

    uint32_t layer_idx_ = 0u;
    uint32_t num_experts_ = 0u;
    uint32_t pinned_count_ = 0u;
    uint32_t base_dyn_cap_ = 0u;
    int32_t  loan_base_slot_ = 0;
    int32_t  next_loan_slot_id_ = 0;
    uint32_t loaned_active_count_ = 0u;
    bool     has_pending_ = false;
    bool     prefill_pending_ = false;
    uint64_t reservation_generation_ = 0ull;
    uint64_t pending_generation_ = 0ull;

    std::vector<uint16_t> pinned_list_;
    std::vector<int32_t>  slot_of_;
    std::vector<uint8_t>  is_pinned_;
    std::vector<int32_t>  lru_pos_;
    std::vector<LruEntry> lru_ring_;

    std::vector<int32_t>  free_base_slots_;
    std::vector<int32_t>  dropped_base_slots_;
    std::vector<int32_t>  free_loan_slots_;
    std::vector<int32_t>  reclaimed_loan_slots_;

    std::vector<uint16_t> pending_protected_experts_;
    std::vector<int32_t>  pending_reserved_free_slots_;
    std::vector<uint16_t> pending_victim_experts_;
};

// Move-only RAII guard for Tp4LayerDirectory::Reservation.
// Automatically aborts an uncommitted reservation on scope exit / exception so a lost
// reservation can never permanently lock a layer.
class ScopedReservation {
public:
    using Reservation = Tp4LayerDirectory::Reservation;

    ScopedReservation() = default;

    ScopedReservation(Tp4LayerDirectory& dir, Reservation&& res) noexcept
        : dir_(&dir), res_(std::move(res)) {}

    ScopedReservation(Tp4MultiLayerCache& cache, Reservation&& res);

    ScopedReservation(const ScopedReservation&) = delete;
    ScopedReservation& operator=(const ScopedReservation&) = delete;

    ScopedReservation(ScopedReservation&& other) noexcept
        : dir_(other.dir_), res_(std::move(other.res_)) {
        other.dir_ = nullptr;
        other.res_.active = false;
    }

    ScopedReservation& operator=(ScopedReservation&& other) noexcept {
        if (this != &other) {
            auto_abort_if_active();
            dir_ = other.dir_;
            res_ = std::move(other.res_);
            other.dir_ = nullptr;
            other.res_.active = false;
        }
        return *this;
    }

    ~ScopedReservation() noexcept {
        auto_abort_if_active();
    }

    bool active() const noexcept { return dir_ != nullptr && res_.active; }
    const Reservation& reservation() const noexcept { return res_; }
    const Reservation* operator->() const noexcept { return &res_; }

    void commit() {
        if (dir_ == nullptr) {
            throw std::logic_error("ScopedReservation has no bound layer directory");
        }
        dir_->commit_reservation(res_);
    }

    void abort() {
        if (dir_ == nullptr) {
            throw std::logic_error("ScopedReservation has no bound layer directory");
        }
        dir_->abort_reservation(res_);
    }

    bool finalize_lockstep(bool all_ranks_dma_ok) {
        if (dir_ == nullptr) {
            throw std::logic_error("ScopedReservation has no bound layer directory");
        }
        return dir_->finalize_reservation_lockstep(res_, all_ranks_dma_ok);
    }

private:
    void auto_abort_if_active() noexcept {
        if (dir_ != nullptr && res_.active) {
            try {
                dir_->abort_reservation(res_);
            } catch (...) {
                res_.active = false;
            }
        }
    }

    Tp4LayerDirectory* dir_ = nullptr;
    Reservation        res_{};
};

class Tp4MultiLayerCache {
public:
    using Reservation = Tp4LayerDirectory::Reservation;
    static constexpr int32_t kNotResident = Tp4LayerDirectory::kNotResident;

    // Non-uniform per-layer pinned sets and dynamic capacities (Idea #5)
    Tp4MultiLayerCache(const std::vector<std::vector<uint16_t>>& pinned_ids,
                       const std::vector<uint32_t>& dyn_cap,
                       uint32_t num_experts = kNumExperts)
        : num_layers_(static_cast<uint32_t>(pinned_ids.size())),
          num_experts_(num_experts) {
        if (num_layers_ == 0u || dyn_cap.size() != pinned_ids.size()) {
            throw std::invalid_argument("Tp4MultiLayerCache pinned_ids and dyn_cap size mismatch");
        }
        layers_.reserve(num_layers_);
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            layers_.emplace_back(l, num_experts_, pinned_ids[l], dyn_cap[l]);
        }
    }

    uint32_t num_layers() const { return num_layers_; }
    uint32_t num_experts() const { return num_experts_; }

    Tp4LayerDirectory& layer(uint32_t l) {
        if (l >= num_layers_) throw std::out_of_range("layer index out of range");
        return layers_[l];
    }
    const Tp4LayerDirectory& layer(uint32_t l) const {
        if (l >= num_layers_) throw std::out_of_range("layer index out of range");
        return layers_[l];
    }

    Reservation reserve_batch(uint32_t l,
                              const std::vector<uint16_t>& experts,
                              bool admit_cold = true) {
        if (prefill_admission_pending_) {
            throw std::logic_error("cannot reserve batch while prefill histogram admission is pending");
        }
        return layer(l).reserve_batch(experts, admit_cold);
    }

    ScopedReservation reserve_batch_scoped(uint32_t l,
                                           const std::vector<uint16_t>& experts,
                                           bool admit_cold = true) {
        if (prefill_admission_pending_) {
            throw std::logic_error("cannot reserve batch while prefill histogram admission is pending");
        }
        Tp4LayerDirectory& dir = layer(l);
        return ScopedReservation(dir, dir.reserve_batch(experts, admit_cold));
    }

    void commit_reservation(Reservation& res) {
        layer(res.layer).commit_reservation(res);
    }

    void abort_reservation(Reservation& res) {
        layer(res.layer).abort_reservation(res);
    }

    // Lockstep finalization after mandatory 4-rank AND-AllReduce DMA status vote.
    bool finalize_reservation_lockstep(Reservation& res, bool all_ranks_dma_ok) {
        return layer(res.layer).finalize_reservation_lockstep(res, all_ranks_dma_ok);
    }

    // Idea #1 (Two-Phase Prefill Routing Histogram Admission):
    // Phase 1: Atomically checks that ZERO layers have active reservations, computes the exact
    // victim/slot fetch plan WITHOUT mutating any layer's slot_of_ or LRU, and acquires the
    // prefill_admission_pending lock.
    PrefillAdmissionPlan plan_prefill_histogram_admission(const PrefillHistogram& hist,
                                                          double max_admit_fraction = 1.0) {
        const double clamped = std::clamp(max_admit_fraction, 0.0, 1.0);
        const uint32_t bps = static_cast<uint32_t>(std::llround(clamped * 10000.0));
        return plan_prefill_histogram_admission_bps(hist, bps);
    }

    PrefillAdmissionPlan plan_prefill_histogram_admission_bps(const PrefillHistogram& hist,
                                                              uint32_t max_admit_bps) {
        if (hist.num_layers() != num_layers_ || hist.num_experts() != num_experts_) {
            throw std::invalid_argument("PrefillHistogram dimensions mismatch cache");
        }
        if (prefill_admission_pending_) {
            throw std::logic_error("prefill histogram admission already pending");
        }
        // Fail atomically BEFORE planning or locking if ANY layer has a pending reservation.
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            if (layers_[l].has_pending_reservation()) {
                throw std::logic_error(
                    "cannot plan prefill histogram admission while a layer has a pending reservation");
            }
        }

        PrefillAdmissionPlan plan;
        plan.layer_plans.reserve(num_layers_);
        const uint32_t* raw = hist.raw_counts().data();
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            auto lp = layers_[l].plan_histogram_row(
                raw + size_t(l) * num_experts_, max_admit_bps);
            std::vector<PrefillAdmitItem> layer_fetch = lp.admit_in_lru_order;
            std::sort(layer_fetch.begin(), layer_fetch.end(),
                      [](const PrefillAdmitItem& a, const PrefillAdmitItem& b) {
                          return a.expert_id < b.expert_id;
                      });
            plan.fetch_plan.insert(plan.fetch_plan.end(), layer_fetch.begin(), layer_fetch.end());
            plan.layer_plans.push_back(std::move(lp));
        }

        ++prefill_admission_generation_;
        plan.generation = prefill_admission_generation_;
        plan.active = true;
        prefill_admission_pending_ = true;
        for (uint32_t l = 0u; l < num_layers_; ++l) {
            layers_[l].set_prefill_pending(true);
        }
        return plan;
    }

    // Phase 2: Commit or abort across all layers based on 4-rank AND-AllReduce DMA status.
    // If all_ranks_dma_ok == false, releases the pending lock with ZERO directory mutations.
    void commit_prefill_histogram_admission(PrefillAdmissionPlan& plan, bool all_ranks_dma_ok) {
        if (!prefill_admission_pending_ || !plan.active ||
            plan.generation == 0ull || plan.generation != prefill_admission_generation_ ||
            plan.layer_plans.size() != num_layers_) {
            throw std::logic_error("no matching active prefill admission plan");
        }

        if (all_ranks_dma_ok) {
            for (uint32_t l = 0u; l < num_layers_; ++l) {
                layers_[l].commit_histogram_plan(plan.layer_plans[l]);
            }
        }

        for (uint32_t l = 0u; l < num_layers_; ++l) {
            layers_[l].set_prefill_pending(false);
        }
        prefill_admission_pending_ = false;
        plan.active = false;
    }

    bool has_prefill_admission_pending() const { return prefill_admission_pending_; }

    // Guard for Idea #15(b) zero-copy pointer swap: forbids swapping loaned KV slots
    // (whose backing memory may be reclaimed back to the KV pool at a lockstep barrier).
    bool is_kv_loaned_slot(uint32_t layer_idx, int32_t slot) const {
        return layer(layer_idx).is_loan_slot(slot);
    }

    // Aggregate metrics across all layers
    uint64_t total_pinned_slots() const {
        uint64_t s = 0ull;
        for (const auto& l : layers_) s += l.pinned_count();
        return s;
    }
    uint64_t total_base_dyn_slots() const {
        uint64_t s = 0ull;
        for (const auto& l : layers_) s += l.base_dyn_cap();
        return s;
    }
    uint64_t total_dropped_slots() const {
        uint64_t s = 0ull;
        for (const auto& l : layers_) s += l.dropped_base_count();
        return s;
    }
    uint64_t total_loaned_slots() const {
        uint64_t s = 0ull;
        for (const auto& l : layers_) s += l.loaned_slot_count();
        return s;
    }
    uint64_t total_effective_dyn_slots() const {
        uint64_t s = 0ull;
        for (const auto& l : layers_) s += l.effective_dyn_cap();
        return s;
    }

    // Valve & loan state hooks (updated lockstep by EmergencyEvictionValve / KvExpertLoanManager)
    void record_valve_shrink(uint64_t dropped_now) {
        ++valve_shrink_events_;
        valve_cumulative_dropped_ += dropped_now;
    }
    void record_valve_restore(uint64_t restored_now) {
        ++valve_restore_events_;
        valve_cumulative_restored_ += restored_now;
    }
    void sync_kv_loan_state(uint64_t kv_pool_total_bytes,
                            uint64_t lockstep_kv_used_bytes,
                            uint64_t loan_grant_events,
                            uint64_t loan_reclaim_events) {
        kv_pool_total_bytes_ = kv_pool_total_bytes;
        lockstep_kv_used_bytes_ = lockstep_kv_used_bytes;
        loan_grant_events_ = loan_grant_events;
        loan_reclaim_events_ = loan_reclaim_events;
    }

    // Global 64-bit lockstep digest covering ALL layers + emergency valve + KV loan state
    uint64_t lockstep_digest() const {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(num_layers_);
        mix(num_experts_);
        for (const auto& l : layers_) {
            mix(l.state_digest());
        }
        mix(valve_shrink_events_);
        mix(valve_restore_events_);
        mix(valve_cumulative_dropped_);
        mix(valve_cumulative_restored_);
        mix(total_dropped_slots());
        mix(kv_pool_total_bytes_);
        mix(lockstep_kv_used_bytes_);
        mix(total_loaned_slots());
        mix(loan_grant_events_);
        mix(loan_reclaim_events_);
        return h;
    }

    bool verify_invariants() const {
        for (const auto& l : layers_) {
            if (!l.verify_invariants()) return false;
        }
        return true;
    }

private:
    uint32_t num_layers_ = 0u;
    uint32_t num_experts_ = 0u;
    std::vector<Tp4LayerDirectory> layers_;

    bool     prefill_admission_pending_ = false;
    uint64_t prefill_admission_generation_ = 0ull;

    uint64_t valve_shrink_events_ = 0ull;
    uint64_t valve_restore_events_ = 0ull;
    uint64_t valve_cumulative_dropped_ = 0ull;
    uint64_t valve_cumulative_restored_ = 0ull;

    uint64_t kv_pool_total_bytes_ = 0ull;
    uint64_t lockstep_kv_used_bytes_ = 0ull;
    uint64_t loan_grant_events_ = 0ull;
    uint64_t loan_reclaim_events_ = 0ull;
};

inline ScopedReservation::ScopedReservation(Tp4MultiLayerCache& cache, Reservation&& res)
    : dir_(&cache.layer(res.layer)), res_(std::move(res)) {}

// ============================================================================
// Idea #4: Thinner OS Margin + Lockstep Emergency Eviction Valve
// ============================================================================
class EmergencyEvictionValve {
public:
    static constexpr uint64_t kDefaultLowWatermarkBytes     = 2048ull * 1024ull * 1024ull;  // 2.0 GiB (above 1.5 GiB watchdog)
    static constexpr uint64_t kDefaultRestoreWatermarkBytes = 3584ull * 1024ull * 1024ull;  // 3.5 GiB
    static constexpr uint32_t kDefaultCooldownSteps         = 8u;

    explicit EmergencyEvictionValve(
        Tp4MultiLayerCache& cache,
        uint64_t low_watermark_bytes = kDefaultLowWatermarkBytes,
        uint64_t restore_watermark_bytes = kDefaultRestoreWatermarkBytes,
        uint64_t expert_slot_bytes = kExpertAlignedBytesTp4)
        : cache_(cache),
          low_watermark_bytes_(low_watermark_bytes),
          restore_watermark_bytes_(restore_watermark_bytes),
          expert_slot_bytes_(expert_slot_bytes) {
        if (restore_watermark_bytes_ < low_watermark_bytes_) {
            throw std::invalid_argument("restore watermark must be >= low watermark");
        }
        if (expert_slot_bytes_ == 0ull) {
            throw std::invalid_argument("expert_slot_bytes must be > 0");
        }
    }

    EmergencyEvictionValve(const EmergencyEvictionValve&) = delete;
    EmergencyEvictionValve& operator=(const EmergencyEvictionValve&) = delete;

    // Lockstep-drop up to `experts_to_drop_per_layer` base dynamic slots from every layer.
    // Evicts LRU victims without touching pinned or active experts.
    std::vector<EvictedSlot> shrink_lockstep(uint32_t experts_to_drop_per_layer) {
        std::lock_guard<std::mutex> lk(mu_);
        return shrink_lockstep_locked(experts_to_drop_per_layer);
    }

    // Lockstep-restore up to `experts_to_restore_per_layer` dropped slots per layer once
    // MemAvailable recovers above watermark.
    uint32_t restore_lockstep(uint32_t experts_to_restore_per_layer) {
        std::lock_guard<std::mutex> lk(mu_);
        return restore_lockstep_locked(experts_to_restore_per_layer);
    }

    // Evaluate all-reduced min(MemAvailable) across ranks and act lockstep:
    //   - If cooldown_remaining_ > 0, decrement and hold (prevents double-shrink before RAM settles)
    //   - Below low_watermark_bytes -> shrink enough slots/layer to recover deficit (at least step)
    //     and arm cooldown_steps (default 8)
    //   - Above restore_watermark_bytes -> restore `step_experts_per_layer` if any slots are dropped
    //     and arm cooldown_steps (default 8)
    // Returns positive count if restored, negative count if dropped, 0 if hysteresis/cooldown hold.
    int64_t evaluate_mem_available_lockstep(uint64_t min_rank_mem_available_bytes,
                                            uint32_t step_experts_per_layer = 4u,
                                            uint32_t cooldown_steps = kDefaultCooldownSteps) {
        std::lock_guard<std::mutex> lk(mu_);
        if (cooldown_remaining_ > 0u) {
            --cooldown_remaining_;
            return 0;
        }
        if (min_rank_mem_available_bytes < low_watermark_bytes_) {
            const uint64_t deficit = low_watermark_bytes_ - min_rank_mem_available_bytes;
            const uint64_t bytes_per_layer_step = uint64_t(cache_.num_layers()) * expert_slot_bytes_;
            const uint64_t needed_per_layer =
                (deficit + bytes_per_layer_step - 1ull) / bytes_per_layer_step;
            const uint32_t to_drop = static_cast<uint32_t>(
                std::max<uint64_t>(step_experts_per_layer, needed_per_layer));
            const auto dropped = shrink_lockstep_locked(to_drop);
            if (!dropped.empty()) {
                cooldown_remaining_ = cooldown_steps;
            }
            return -static_cast<int64_t>(dropped.size());
        }
        if (min_rank_mem_available_bytes >= restore_watermark_bytes_ &&
            cache_.total_dropped_slots() > 0ull) {
            const uint32_t restored = restore_lockstep_locked(step_experts_per_layer);
            if (restored > 0u) {
                cooldown_remaining_ = cooldown_steps;
            }
            return static_cast<int64_t>(restored);
        }
        return 0;
    }

    uint64_t dropped_slots() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cache_.total_dropped_slots();
    }
    uint32_t dropped_slots_in_layer(uint32_t l) const {
        std::lock_guard<std::mutex> lk(mu_);
        return cache_.layer(l).dropped_base_count();
    }
    uint64_t reclaimed_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cache_.total_dropped_slots() * expert_slot_bytes_;
    }
    uint64_t low_watermark_bytes() const { return low_watermark_bytes_; }
    uint64_t restore_watermark_bytes() const { return restore_watermark_bytes_; }
    uint64_t shrink_events() const {
        std::lock_guard<std::mutex> lk(mu_);
        return shrink_events_;
    }
    uint64_t restore_events() const {
        std::lock_guard<std::mutex> lk(mu_);
        return restore_events_;
    }
    uint32_t cooldown_remaining() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cooldown_remaining_;
    }

private:
    std::vector<EvictedSlot> shrink_lockstep_locked(uint32_t experts_to_drop_per_layer) {
        std::vector<EvictedSlot> dropped;
        if (experts_to_drop_per_layer == 0u) return dropped;
        dropped.reserve(size_t(cache_.num_layers()) * experts_to_drop_per_layer);
        for (uint32_t l = 0u; l < cache_.num_layers(); ++l) {
            auto layer_dropped = cache_.layer(l).shrink_base_slots(experts_to_drop_per_layer);
            dropped.insert(dropped.end(), layer_dropped.begin(), layer_dropped.end());
        }
        if (!dropped.empty()) {
            ++shrink_events_;
            cache_.record_valve_shrink(dropped.size());
        }
        return dropped;
    }

    uint32_t restore_lockstep_locked(uint32_t experts_to_restore_per_layer) {
        if (experts_to_restore_per_layer == 0u) return 0u;
        uint32_t restored = 0u;
        for (uint32_t l = 0u; l < cache_.num_layers(); ++l) {
            restored += cache_.layer(l).restore_base_slots(experts_to_restore_per_layer);
        }
        if (restored > 0u) {
            ++restore_events_;
            cache_.record_valve_restore(restored);
        }
        return restored;
    }

    Tp4MultiLayerCache& cache_;
    const uint64_t low_watermark_bytes_;
    const uint64_t restore_watermark_bytes_;
    const uint64_t expert_slot_bytes_;
    mutable std::mutex mu_;
    uint64_t shrink_events_ = 0ull;
    uint64_t restore_events_ = 0ull;
    uint32_t cooldown_remaining_ = 0u;
};

// ============================================================================
// Idea #6 (+ #16): Byte-Capped Prefix-Cache Async Write Limiter
// ============================================================================
// Replaces the legacy 128-task queue limit (up to 13.7 GiB spike) with a hard
// byte ceiling (default 512 MiB) and decode-step write pause hook (Idea #16).
class PrefixWriteByteLimiter {
public:
    static constexpr uint64_t kDefaultMaxInFlightBytes = 512ull * 1024ull * 1024ull;  // 512 MiB

    explicit PrefixWriteByteLimiter(uint64_t max_bytes = kDefaultMaxInFlightBytes)
        : max_bytes_(max_bytes) {}

    bool try_acquire(uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (decode_paused_) {
            ++rejected_decode_paused_;
            return false;
        }
        if (bytes > max_bytes_ || in_flight_bytes_ > max_bytes_ - bytes) {
            ++rejected_over_cap_;
            return false;
        }
        in_flight_bytes_ += bytes;
        ++in_flight_tasks_;
        if (in_flight_bytes_ > high_water_bytes_) {
            high_water_bytes_ = in_flight_bytes_;
        }
        return true;
    }

    void release(uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (bytes > in_flight_bytes_) {
            throw std::logic_error("PrefixWriteByteLimiter::release underflow");
        }
        in_flight_bytes_ -= bytes;
        if (in_flight_tasks_ > 0ull) {
            --in_flight_tasks_;
        }
    }

    void set_decode_paused(bool paused) {
        std::lock_guard<std::mutex> lk(mu_);
        decode_paused_ = paused;
    }

    bool is_decode_paused() const {
        std::lock_guard<std::mutex> lk(mu_);
        return decode_paused_;
    }

    uint64_t max_bytes() const { return max_bytes_; }

    uint64_t in_flight_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return in_flight_bytes_;
    }

    uint64_t available_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return (decode_paused_ || in_flight_bytes_ >= max_bytes_)
                   ? 0ull
                   : (max_bytes_ - in_flight_bytes_);
    }

    uint64_t in_flight_tasks() const {
        std::lock_guard<std::mutex> lk(mu_);
        return in_flight_tasks_;
    }

    uint64_t high_water_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return high_water_bytes_;
    }

    uint64_t rejected_over_cap() const {
        std::lock_guard<std::mutex> lk(mu_);
        return rejected_over_cap_;
    }

    uint64_t rejected_decode_paused() const {
        std::lock_guard<std::mutex> lk(mu_);
        return rejected_decode_paused_;
    }

private:
    const uint64_t max_bytes_;
    mutable std::mutex mu_;
    uint64_t in_flight_bytes_ = 0ull;
    uint64_t in_flight_tasks_ = 0ull;
    uint64_t high_water_bytes_ = 0ull;
    uint64_t rejected_over_cap_ = 0ull;
    uint64_t rejected_decode_paused_ = 0ull;
    bool     decode_paused_ = false;
};

// ============================================================================
// Idea #8: Borrowable KV-Pool Expert Loaner
// ============================================================================
// Converts unused KV-pool pages into extra borrowable dynamic expert slots across
// layers, and instantly reclaims them lockstep BEFORE KV allocation proceeds!
// NOTE: `lockstep_kv_used_bytes` MUST be globally synchronized across all 4 ranks
// (every rank passes the exact same lockstep KV growth/release deltas).
class KvExpertLoanManager {
public:
    struct ReclaimResult {
        bool                     ok = false;
        uint64_t                 slots_reclaimed = 0ull;
        uint64_t                 bytes_reclaimed = 0ull;
        std::vector<EvictedSlot> evicted;
    };

    KvExpertLoanManager(Tp4MultiLayerCache& cache,
                        uint64_t kv_pool_total_bytes,
                        uint64_t kv_headroom_bytes = 0ull,
                        uint64_t bytes_per_slot = kExpertAlignedBytesTp4)
        : cache_(cache),
          kv_pool_total_bytes_(kv_pool_total_bytes),
          kv_headroom_bytes_(kv_headroom_bytes),
          bytes_per_slot_(bytes_per_slot) {
        if (bytes_per_slot_ == 0ull) {
            throw std::invalid_argument("KvExpertLoanManager bytes_per_slot must be > 0");
        }
        sync_cache_state_locked();
    }

    KvExpertLoanManager(const KvExpertLoanManager&) = delete;
    KvExpertLoanManager& operator=(const KvExpertLoanManager&) = delete;

    uint64_t kv_pool_total_bytes() const { return kv_pool_total_bytes_; }
    uint64_t lockstep_kv_used_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lockstep_kv_used_bytes_;
    }
    uint64_t loaned_slots() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cache_.total_loaned_slots();
    }
    uint64_t loaned_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cache_.total_loaned_slots() * bytes_per_slot_;
    }
    uint64_t bytes_per_slot() const { return bytes_per_slot_; }

    // Guard for Idea #15(b) zero-copy pointer swap: forbids swapping KV-loaned slots.
    bool is_kv_loaned_slot(uint32_t layer, int32_t slot) const {
        std::lock_guard<std::mutex> lk(mu_);
        return cache_.is_kv_loaned_slot(layer, slot);
    }

    // Unloaned free KV bytes currently available without reclaiming any expert slots
    uint64_t free_kv_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return free_kv_bytes_locked();
    }

    // Total unused KV bytes (including pages currently loaned to experts)
    uint64_t unallocated_kv_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return unallocated_kv_bytes_locked();
    }

    // Convert unused KV pages (above kv_headroom_bytes_) into extra borrowable expert slots
    // distributed balanced & lockstep across layers. Returns total newly granted slots.
    uint64_t grant_kv_loan_slots(uint64_t max_slots_to_grant = std::numeric_limits<uint64_t>::max()) {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t avail = free_kv_bytes_locked();
        if (avail <= kv_headroom_bytes_) return 0ull;

        const uint64_t borrowable_bytes = avail - kv_headroom_bytes_;
        uint64_t to_grant = std::min(borrowable_bytes / bytes_per_slot_, max_slots_to_grant);
        if (to_grant == 0ull) return 0ull;

        const uint32_t L = cache_.num_layers();
        uint64_t granted = 0ull;

        // Fast balanced bulk pass: compute minimum floor we can safely add to every layer
        if (to_grant >= L) {
            uint32_t min_room = std::numeric_limits<uint32_t>::max();
            for (uint32_t l = 0u; l < L; ++l) {
                min_room = std::min(min_room, cache_.layer(l).max_additional_loan_slots());
            }
            const uint32_t bulk = static_cast<uint32_t>(
                std::min<uint64_t>(min_room, to_grant / L));
            if (bulk > 0u) {
                for (uint32_t l = 0u; l < L; ++l) {
                    granted += cache_.layer(l).grant_loan_slots(bulk);
                }
                to_grant -= granted;
            }
        }

        // Remaining slots: deterministic lowest-loaned-count layer first (tie-break ascending layer)
        while (to_grant > 0ull) {
            int32_t best_layer = -1;
            uint32_t best_loaned = std::numeric_limits<uint32_t>::max();
            for (uint32_t l = 0u; l < L; ++l) {
                if (cache_.layer(l).max_additional_loan_slots() == 0u) continue;
                const uint32_t cur = cache_.layer(l).loaned_slot_count();
                if (cur < best_loaned) {
                    best_loaned = cur;
                    best_layer = static_cast<int32_t>(l);
                }
            }
            if (best_layer < 0) break;
            const uint32_t g = cache_.layer(static_cast<uint32_t>(best_layer)).grant_loan_slots(1u);
            if (g == 0u) break;
            granted += g;
            --to_grant;
        }

        if (granted > 0ull) {
            ++grant_events_;
            sync_cache_state_locked();
        }
        return granted;
    }

    // Instantly reclaim enough loaned expert slots lockstep BEFORE KV allocation of
    // `lockstep_kv_bytes_needed` proceeds, then commit `lockstep_kv_used_bytes_ += ...`.
    ReclaimResult reclaim_for_kv_growth(uint64_t lockstep_kv_bytes_needed) {
        std::lock_guard<std::mutex> lk(mu_);
        ReclaimResult out;
        if (lockstep_kv_bytes_needed == 0ull) {
            out.ok = true;
            return out;
        }
        if (lockstep_kv_bytes_needed > unallocated_kv_bytes_locked()) {
            // Physically exceeds total KV pool capacity even if all loans were reclaimed
            out.ok = false;
            return out;
        }

        const uint64_t unloaned_free = free_kv_bytes_locked();
        if (lockstep_kv_bytes_needed <= unloaned_free) {
            lockstep_kv_used_bytes_ += lockstep_kv_bytes_needed;
            out.ok = true;
            sync_cache_state_locked();
            return out;
        }

        const uint64_t deficit = lockstep_kv_bytes_needed - unloaned_free;
        const uint64_t slots_needed = (deficit + bytes_per_slot_ - 1ull) / bytes_per_slot_;

        const uint32_t L = cache_.num_layers();
        uint64_t remaining = slots_needed;

        // Reclaim balanced from layers with the highest loaned_slot_count (tie-break descending layer)
        while (remaining > 0ull) {
            int32_t best_layer = -1;
            uint32_t best_loaned = 0u;
            for (uint32_t l = 0u; l < L; ++l) {
                const uint32_t cur = cache_.layer(l).loaned_slot_count();
                if (cur > best_loaned || (cur == best_loaned && cur > 0u)) {
                    best_loaned = cur;
                    best_layer = static_cast<int32_t>(l);
                }
            }
            if (best_layer < 0) break;

            // Try to reclaim 1 slot from best_layer; if pinned/active blocks it, scan other layers
            auto ev = cache_.layer(static_cast<uint32_t>(best_layer)).reclaim_loan_slots(1u);
            if (ev.empty()) {
                bool progressed = false;
                for (uint32_t l = L; l > 0u; --l) {
                    const uint32_t li = l - 1u;
                    if (li == static_cast<uint32_t>(best_layer)) continue;
                    if (cache_.layer(li).loaned_slot_count() == 0u) continue;
                    auto alt = cache_.layer(li).reclaim_loan_slots(1u);
                    if (!alt.empty()) {
                        out.evicted.insert(out.evicted.end(), alt.begin(), alt.end());
                        out.slots_reclaimed += alt.size();
                        remaining -= std::min<uint64_t>(remaining, alt.size());
                        progressed = true;
                        break;
                    }
                }
                if (!progressed) break;
            } else {
                out.evicted.insert(out.evicted.end(), ev.begin(), ev.end());
                out.slots_reclaimed += ev.size();
                remaining -= std::min<uint64_t>(remaining, ev.size());
            }
        }

        out.bytes_reclaimed = out.slots_reclaimed * bytes_per_slot_;
        if (out.slots_reclaimed > 0ull) {
            ++reclaim_events_;
        }

        if (free_kv_bytes_locked() >= lockstep_kv_bytes_needed) {
            lockstep_kv_used_bytes_ += lockstep_kv_bytes_needed;
            out.ok = true;
        } else {
            out.ok = false;
        }
        sync_cache_state_locked();
        return out;
    }

    // Called when a sequence completes and returns lockstep KV pages to the free pool
    void release_kv_bytes(uint64_t lockstep_kv_bytes_freed) {
        std::lock_guard<std::mutex> lk(mu_);
        if (lockstep_kv_bytes_freed > lockstep_kv_used_bytes_) {
            throw std::logic_error("KvExpertLoanManager::release_kv_bytes underflow");
        }
        lockstep_kv_used_bytes_ -= lockstep_kv_bytes_freed;
        sync_cache_state_locked();
    }

    uint64_t grant_events() const {
        std::lock_guard<std::mutex> lk(mu_);
        return grant_events_;
    }
    uint64_t reclaim_events() const {
        std::lock_guard<std::mutex> lk(mu_);
        return reclaim_events_;
    }

private:
    uint64_t free_kv_bytes_locked() const {
        const uint64_t committed = lockstep_kv_used_bytes_ + cache_.total_loaned_slots() * bytes_per_slot_;
        return (kv_pool_total_bytes_ > committed) ? (kv_pool_total_bytes_ - committed) : 0ull;
    }

    uint64_t unallocated_kv_bytes_locked() const {
        return (kv_pool_total_bytes_ > lockstep_kv_used_bytes_)
                   ? (kv_pool_total_bytes_ - lockstep_kv_used_bytes_)
                   : 0ull;
    }

    void sync_cache_state_locked() {
        cache_.sync_kv_loan_state(kv_pool_total_bytes_, lockstep_kv_used_bytes_,
                                  grant_events_, reclaim_events_);
    }

    Tp4MultiLayerCache& cache_;
    const uint64_t kv_pool_total_bytes_;
    const uint64_t kv_headroom_bytes_;
    const uint64_t bytes_per_slot_;
    mutable std::mutex mu_;
    uint64_t lockstep_kv_used_bytes_ = 0ull;
    uint64_t grant_events_ = 0ull;
    uint64_t reclaim_events_ = 0ull;
};

// ============================================================================
// Idea #9: Production Routing Counter Dumper (`KTP4CNT1` + XXH64)
// ============================================================================
static constexpr uint64_t kRoutingCounterMagic   = 0x31544E433450544Bull;  // "KTP4CNT1"
static constexpr uint32_t kRoutingCounterVersion = 1u;

struct RoutingCounterHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t reserved0;
    uint64_t total_steps;
    uint64_t total_activations;
    uint64_t payload_bytes;
    uint64_t payload_xxh64;
    uint64_t header_xxh64;  // xxh64 over bytes [0..56)
};
static_assert(sizeof(RoutingCounterHeader) == 64u);

class RoutingCounterDump {
public:
    explicit RoutingCounterDump(uint32_t num_layers = kNumMoeLayers,
                                uint32_t num_experts = kNumExperts)
        : num_layers_(num_layers),
          num_experts_(num_experts),
          counts_(size_t(num_layers) * size_t(num_experts), 0ull) {
        if (num_layers_ == 0u || num_experts_ == 0u) {
            throw std::invalid_argument("RoutingCounterDump dimensions must be non-zero");
        }
    }

    void reset() {
        std::fill(counts_.begin(), counts_.end(), 0ull);
        total_steps_ = 0ull;
        total_activations_ = 0ull;
    }

    void record(uint32_t layer, uint16_t expert_id, uint64_t delta = 1ull) {
        if (layer >= num_layers_ || expert_id >= num_experts_) {
            throw std::out_of_range("RoutingCounterDump::record index out of range");
        }
        counts_[size_t(layer) * num_experts_ + expert_id] += delta;
        total_activations_ += delta;
    }

    void record_batch(uint32_t layer, const std::vector<uint16_t>& experts, uint64_t delta = 1ull) {
        if (layer >= num_layers_) {
            throw std::out_of_range("RoutingCounterDump::record_batch layer out of range");
        }
        uint64_t* row = counts_.data() + size_t(layer) * num_experts_;
        for (uint16_t e : experts) {
            if (e >= num_experts_) {
                throw std::out_of_range("RoutingCounterDump::record_batch expert out of range");
            }
            row[e] += delta;
            total_activations_ += delta;
        }
    }

    void record_step(uint64_t steps = 1ull) { total_steps_ += steps; }

    void accumulate_from(const PrefillHistogram& hist) {
        if (hist.num_layers() != num_layers_ || hist.num_experts() != num_experts_) {
            throw std::invalid_argument("RoutingCounterDump::accumulate_from shape mismatch");
        }
        const auto& src = hist.raw_counts();
        for (size_t i = 0u; i < counts_.size(); ++i) {
            counts_[i] += src[i];
            total_activations_ += src[i];
        }
    }

    uint64_t count(uint32_t layer, uint16_t expert_id) const {
        if (layer >= num_layers_ || expert_id >= num_experts_) {
            throw std::out_of_range("RoutingCounterDump::count index out of range");
        }
        return counts_[size_t(layer) * num_experts_ + expert_id];
    }

    uint32_t num_layers() const { return num_layers_; }
    uint32_t num_experts() const { return num_experts_; }
    uint64_t total_steps() const { return total_steps_; }
    uint64_t total_activations() const { return total_activations_; }
    const std::vector<uint64_t>& raw_counts() const { return counts_; }

    uint64_t payload_xxh64() const {
        return xxh64(counts_.data(), counts_.size() * sizeof(uint64_t), 0ull);
    }

    bool save_file(const std::string& path, std::string* err_out = nullptr) const {
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) {
            if (err_out) *err_out = "failed to open counter dump for writing: " + path;
            return false;
        }

        RoutingCounterHeader hdr{};
        hdr.magic             = kRoutingCounterMagic;
        hdr.version           = kRoutingCounterVersion;
        hdr.num_layers        = num_layers_;
        hdr.num_experts       = num_experts_;
        hdr.reserved0         = 0u;
        hdr.total_steps       = total_steps_;
        hdr.total_activations = total_activations_;
        hdr.payload_bytes     = static_cast<uint64_t>(counts_.size()) * sizeof(uint64_t);
        hdr.payload_xxh64     = payload_xxh64();
        hdr.header_xxh64      = xxh64(&hdr, offsetof(RoutingCounterHeader, header_xxh64), 0ull);

        os.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        os.write(reinterpret_cast<const char*>(counts_.data()),
                 static_cast<std::streamsize>(hdr.payload_bytes));
        os.flush();
        if (!os.good()) {
            if (err_out) *err_out = "failed writing counter dump: " + path;
            return false;
        }
        return true;
    }

    bool load_file(const std::string& path, std::string* err_out = nullptr) {
        std::ifstream is(path, std::ios::binary);
        if (!is) {
            if (err_out) *err_out = "failed to open counter dump for reading: " + path;
            return false;
        }

        RoutingCounterHeader hdr{};
        is.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (static_cast<size_t>(is.gcount()) != sizeof(hdr)) {
            if (err_out) *err_out = "truncated RoutingCounterHeader";
            return false;
        }
        if (hdr.magic != kRoutingCounterMagic) {
            if (err_out) *err_out = "invalid RoutingCounterHeader magic (expected KTP4CNT1)";
            return false;
        }
        if (hdr.version != kRoutingCounterVersion) {
            if (err_out) *err_out = "unsupported RoutingCounterHeader version";
            return false;
        }
        const uint64_t expected_hdr_hash =
            xxh64(&hdr, offsetof(RoutingCounterHeader, header_xxh64), 0ull);
        if (hdr.header_xxh64 != expected_hdr_hash) {
            if (err_out) *err_out = "RoutingCounterHeader XXH64 mismatch";
            return false;
        }
        if (hdr.num_layers == 0u || hdr.num_experts == 0u) {
            if (err_out) *err_out = "invalid zero dimensions in RoutingCounterHeader";
            return false;
        }

        const uint64_t total_elems = uint64_t(hdr.num_layers) * uint64_t(hdr.num_experts);
        if (total_elems > (1ull << 28) || total_elems * sizeof(uint64_t) != hdr.payload_bytes) {
            if (err_out) *err_out = "payload_bytes mismatch in RoutingCounterHeader";
            return false;
        }

        std::vector<uint64_t> buf(static_cast<size_t>(total_elems));
        is.read(reinterpret_cast<char*>(buf.data()),
                static_cast<std::streamsize>(hdr.payload_bytes));
        if (static_cast<uint64_t>(is.gcount()) != hdr.payload_bytes) {
            if (err_out) *err_out = "truncated RoutingCounterDump payload";
            return false;
        }

        const uint64_t actual_hash = xxh64(buf.data(), static_cast<size_t>(hdr.payload_bytes), 0ull);
        if (actual_hash != hdr.payload_xxh64) {
            if (err_out) *err_out = "RoutingCounterDump payload XXH64 checksum mismatch";
            return false;
        }

        num_layers_        = hdr.num_layers;
        num_experts_       = hdr.num_experts;
        total_steps_       = hdr.total_steps;
        total_activations_ = hdr.total_activations;
        counts_            = std::move(buf);
        return true;
    }

private:
    uint32_t num_layers_;
    uint32_t num_experts_;
    uint64_t total_steps_ = 0ull;
    uint64_t total_activations_ = 0ull;
    std::vector<uint64_t> counts_;
};

}  // namespace kimi_tp4
