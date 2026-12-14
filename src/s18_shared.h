#pragma once
#include <cstdint>

// 0 stock, 1 early compute, 2 suppress K2 prefetch, 3 both.
#ifndef KIMI_S18_SHARED
#define KIMI_S18_SHARED 0
#endif
static_assert(KIMI_S18_SHARED >= 0 && KIMI_S18_SHARED <= 3);

namespace kimi::s18 {
struct Plan {
    bool early;
    bool skip_prefetch;
};

constexpr uint32_t vote(unsigned mode) {
    return ((mode & 1u) << 31u) | ((mode & 2u) << 6u);
}

// Only record_pass's short greedy verify graph may opt in. In particular,
// the sharded long-context path also uses the tail, but has no early fork.
template<class Engine, class Layer>
inline Plan plan(const Engine& e, const Layer& l, uint32_t m, bool short_greedy) {
    if (!short_greedy || (m != 4u && m != 6u && m != 8u) || e.cfg.world_size != 6u ||
        !e.tp6_sharded_moe_dense || !e.rdma_enabled || e.opt_decode_split_shared < 0 ||
        e.turbo || e.cms_bf16 || e.weights_v7_repacked || !e.d_state ||
        !e.stream_side || e.stream_side == e.stream_main || !e.ev_split || !e.ev_join ||
        !e.norm_bf16 || !e.shared_part || !e.shared_bt || !e.shared_out || !e.ms_pack_in_f32 ||
        !l.shared_gate_k2 || !l.shared_down_k2 || !l.shared_up_k2 || !l.shared_scales) return {};
    return {bool(KIMI_S18_SHARED & 1), bool(KIMI_S18_SHARED & 2)};
}
}  // namespace kimi::s18
