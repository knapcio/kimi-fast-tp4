#pragma once
// Included after the engine and scheduler declarations. Diagnostic only.
// The normal rollback restores the original KDA root and page reservation.
// Compare each re-executed chunk to the *unpublished* merged snapshot.
namespace kimi::tm18 {
static bool frame(KimiEngine& e, unsigned sid, Probe::Frame& f, unsigned slot, bool capture) {
    constexpr size_t st = SCHED_KDA_STATE_FLOATS * sizeof(float);
    constexpr size_t cv = SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16);
    constexpr unsigned page = SCHED_PAGE_TOKENS;
    const auto nk = e.kda_states.size(), nm = e.ctx_pools.size();
    SchedPhysicalPlan plan{};
    sched_v7_get_physical_plan(e.sched, &plan);
    const auto* mla = sched_v7_get_mla_kv_slab(e.sched);
    const auto* dsa = sched_v7_get_dsa_kv_slab(e.sched);
    const auto* states = sched_v7_get_kda_state_slab(e.sched);
    const auto* hist = sched_v7_get_kda_conv_slab(e.sched);
    if (!mla || !dsa || !states || !hist || nk != KIMI_NUM_KDA_LAYERS || nm != KIMI_NUM_MLA_LAYERS ||
        e.conv_hist.size() != nk || f.begin >= f.end || f.begin % page || f.end - f.begin > 1536u ||
        plan.world_size != 6u || plan.kda_slot_bytes != (st + cv) * nk ||
        plan.local_mla_page_bytes != nm * page * 576u * sizeof(*mla) ||
        plan.local_dsa_page_bytes != nm * page * KIMI_IDX_DIM * sizeof(*dsa)) return false;
    const unsigned np = (f.end - 1u) / page + 1u;
    std::vector<uint32_t> pages(np);
    unsigned n = 0;
    if (sched_v7_get_seq_pages_host(e.sched, sid, pages.data(), np, &n) != SCHED_OK || n != np) return false;
    if (capture) f.data.reserve(plan.kda_slot_bytes + plan.local_mla_page_bytes + plan.local_dsa_page_bytes);
    std::vector<uint8_t> scratch;
    size_t off = 0;
    auto visit = [&](const void* src, size_t count) {
        if (!src || !count) return false;
        if (capture) f.data.resize(off + count);
        else if (off + count > f.data.size()) return false;
        else scratch.resize(count);
        auto* dst = capture ? f.data.data() + off : scratch.data();
        if (cudaMemcpy(dst, src, count, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (!capture && std::memcmp(dst, f.data.data() + off, count) != 0) {
            std::fprintf(stderr, "[tm18 mismatch] r%u pos=%u end=%u offset=%zu size=%zu\n",
                         e.cfg.rank, f.begin, f.end, off, count);
            return false;
        }
        off += count;
        return true;
    };
    // Interior checkpoints live in scheduler slots. The last state is
    // resident in the engine until the pass is committed.
    if (slot != SCHED_INVALID_SLOT && (!capture || (size_t(slot)+1u)*plan.kda_slot_bytes > plan.kda_slab_bytes))
        return false;
    for (size_t i = 0; i < nk; ++i) {
        const auto* s = slot == SCHED_INVALID_SLOT ? e.kda_states[i] :
            states + (size_t(slot) * nk + i) * SCHED_KDA_STATE_FLOATS;
        const auto* c = slot == SCHED_INVALID_SLOT ? e.conv_hist[i] :
            hist + (size_t(slot) * nk + i) * SCHED_KDA_CONV_ELEMS;
        if (!visit(s, st) || !visit(c, cv)) return false;
    }
    // Compare fresh rows only. A partial page has undefined padding and
    // rollback may reallocate a different physical page for the same key.
    for (unsigned b = f.begin / page; b < np; ++b) {
        if (pages[b] == SCHED_INVALID_SLOT || sched_page_owner(pages[b], b, 6u) != b % 6u) return false;
        if (b % 6u != e.cfg.rank) continue;
        unsigned lp = 0;
        if (!sched_page_decode_local(pages[b], b, e.cfg.rank, 6u, false, &lp) ||
            lp >= plan.gpu_kv_pages_allocated) return false;
        const auto rows = std::min(page, f.end - b*page);
        for (size_t i = 0; i < nm; ++i) {
            const size_t base = (size_t(lp)*nm + i)*page;
            if (!visit(mla + base*576u, rows*576u*sizeof(*mla)) ||
                !visit(dsa + base*KIMI_IDX_DIM, rows*KIMI_IDX_DIM*sizeof(*dsa))) return false;
        }
    }
    return off == f.data.size();
}

static bool remember(KimiEngine& e, BatchSeqMeta& m, const PrefillKdaCkpts& ck, unsigned len, const unsigned& token) {
    auto& p = m.tm18_probe;
    if (p.active() || !ck.n || ck.n > 2u) return false;
    try {
        p.frames.resize(ck.n + 1u);
        p.next = 0u;
        p.token = token;
        for (unsigned i = 0; i <= ck.n; ++i) {
            auto& f = p.frames[i];
            f.begin = m.prefill_pos + (i ? ck.rows[i-1] : 0u);
            f.end = m.prefill_pos + (i == ck.n ? len : ck.rows[i]);
            if (i < ck.n && ck.slots[i] == SCHED_INVALID_SLOT) return false;
            if (!frame(e, m.seq_id, f, i < ck.n ? ck.slots[i] : SCHED_INVALID_SLOT, true)) return false;
        }
    } catch (const std::bad_alloc&) { return false; }
    return true;
}

static bool verify(KimiEngine& e, BatchSeqMeta& m, unsigned len, const unsigned& token) {
    auto& p = m.tm18_probe;
    if (!p.active() || cudaStreamSynchronize(e.stream_main) != cudaSuccess) return false;
    auto& f = p.frames[p.next];
    if (m.prefill_pos != f.begin || m.prefill_pos + len != f.end) return false;
    try {
        if (!frame(e, m.seq_id, f, SCHED_INVALID_SLOT, false)) return false;
    } catch (const std::bad_alloc&) { return false; }
    e.tm18_stats.bytes += f.data.size();
    if (++p.next == p.frames.size()) {
        if (p.token != token) return false;
        p = {};
        ++e.tm18_stats.checked;
        e.tm18_stats.report(e.cfg.rank);
    }
    return true;
}
}  // namespace kimi::tm18
