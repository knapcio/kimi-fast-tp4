#pragma once
#include "prefill_slots.h"
#include "../include/kimi_vision_inject.h"

namespace kimi_prefill_v7 {

// Broadcast each wave from the owner into the receivers' mapped bank rows.
template<class SendsReady>
inline void bcast_vision_inject_rows(const CommV5DevMem* mem, const kimi::vision::InjectDesc& image,
                                     const kimi::vision::ChunkInjectPlan& plan, comm_v5_bf16_t* bank,
                                     const int32_t* destinations, uint32_t hidden, float* barrier_scratch,
                                     uint32_t& cursor, uint32_t& scatter_mask, uint32_t& gather_mask,
                                     cudaStream_t stream, SendsReady ready) {
    const uint32_t cap = std::max(1u, uint32_t(mem->prefill_peer_bytes / (hidden * sizeof(comm_v5_bf16_t))));
    for (uint32_t off = 0; off < plan.chunk_count; off += cap) {
        uint32_t slot{};
        if (!collect_prefill_slots(cursor, gather_mask, 1, &slot)) {
            retire_prefill_slots(mem, barrier_scratch, cursor, scatter_mask, gather_mask, stream, ready);
            collect_prefill_slots(cursor, gather_mask, 1, &slot);
        }
        const auto count = std::min(cap, plan.chunk_count - off);
        const auto* src = mem->rank == image.source_rank
            ? static_cast<const comm_v5_bf16_t*>(image.d_embeds_r0) + uint64_t(plan.first_embed_idx + off) * hidden
            : nullptr;
        kimi_comm_v5_prefill_bcast_bf16_rows_send(mem, src, count, hidden, image.source_rank, slot, stream);
        ready(stream);
        kimi_comm_v5_prefill_bcast_bf16_rows_wait(mem, bank, destinations + off, count, hidden,
                                                  image.source_rank, slot, stream);
        gather_mask |= 1u << slot;
        cursor = (slot + 1) & (COMM_V5_PREFILL_SLOTS - 1);
    }
}
}  // namespace kimi_prefill_v7
