#pragma once
#include "../comm_v5/kimi_comm_v5.h"

namespace kimi_prefill_v7 {

inline uint32_t collect_prefill_slots(uint32_t pf_slot_cur, uint32_t forbid_mask, uint32_t want,
                                      uint32_t* out_slots) {
    uint32_t got = 0u;
    for (uint32_t off = 0u; off < COMM_V5_PREFILL_SLOTS && got < want; off++) {
        uint32_t cand = (pf_slot_cur + off) & (COMM_V5_PREFILL_SLOTS - 1u);
        if ((forbid_mask & (1u << cand)) == 0u) {
            out_slots[got++] = cand;
        }
    }
    return got;
}

template<class SendsReady>
inline void retire_prefill_slots(const CommV5DevMem* mem, float* scratch, uint32_t& cursor,
                                uint32_t& scatter_mask, uint32_t& gather_mask, cudaStream_t stream,
                                SendsReady sends_ready) {
    uint32_t slot = 0;
    collect_prefill_slots(cursor, scatter_mask, 1, &slot);
    kimi_comm_v5_prefill_scatter_send_f32(mem, scratch, 1, 1, slot, stream);
    sends_ready(stream);
    kimi_comm_v5_prefill_owner_reduce_only_f32(mem, mem->rank == 0 ? scratch : nullptr, 1, 1, slot, stream);
    scatter_mask = 1u << slot;
    gather_mask = 0;
    cursor = (slot + 1) & (COMM_V5_PREFILL_SLOTS - 1);
}
}  // namespace kimi_prefill_v7
