#pragma once
// moe_prefill_full.cuh — Complete Production-Ready bm=64 Trellis k1p5 MoE Prefill Pipeline
//
// Hybrid Reused-WHT + Dual-OB Down + Active-Token Batch-Invariant Scatter (~63 MiB Scratch):
//   1. Deterministic 8-warp token->expert grouping + hot-expert (>64 rows) multi-tile overflow
//      (skips invalid expert IDs >= 896).
//   2. Separate exact gate_su & up_su expert-scale WHT128 prep computed ONCE per tile and
//      reused 4x across all 4 FC1 output blocks (no redundant WHT128!).
//   3. Complete bm=64 double-buffered FC1 Gate + Fused Up/WHT/SiTU/down_su/WHT -> down_pre_btab.
//   4. DUAL-OB Complete bm=64 Down GEMM (256 cols/CTA -> halves down_pre_btab reads!).
//   5. Active-token bitmask + Batch-Invariant Deterministic FP32 Scatter-Reduce:
//      sums each token's active experts in strict ascending expert_id order (100% deterministic
//      and invariant to MOE_PF_BATCH_TILES!).
//
// Alignment & Lifetime Contract:
//   - x_latent: 8-byte aligned; moe_blobs: 16-byte aligned; out_f32: 16-byte aligned.
//   - MoePrefillScratch is stream-exclusive until the stream completes.

#include "../include/kimi_fast.h"
#include "../include/kimi_moe_compact_scales.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace kimi_v5 {

static constexpr uint32_t MOE_PF_BM          = 64u;
static constexpr uint32_t MOE_PF_MAX_M       = 4096u;
static constexpr uint32_t MOE_PF_MAX_PAIRS   = MOE_PF_MAX_M * KIMI_TOP_K;              // 65,536
static constexpr uint32_t MOE_PF_MAX_TILES   = KIMI_EXPERTS + MOE_PF_MAX_PAIRS / 64u + 16u;  // 1,936
static constexpr uint32_t MOE_PF_BATCH_TILES = 64u;  // 64 tiles -> 124.8 MiB bounded scratch, max SM wave fill!

struct MoePrefillTile {
    uint32_t expert_id;
    uint32_t start_off;
    uint32_t nr;
};

struct MoePrefillScratch {
    uint32_t*       sorted_tok    = nullptr;
    float*          sorted_gate   = nullptr;
    uint32_t*       pair_loc      = nullptr;
    MoePrefillTile* tiles         = nullptr;
    uint32_t*       d_num_tiles   = nullptr;
    uint32_t*       batch_toks    = nullptr;
    uint32_t*       d_n_active    = nullptr;
    uint32_t*       xpre_gate     = nullptr;  // [32, 28, 4096]  (14.00 MiB)
    uint32_t*       xpre_up       = nullptr;  // [32, 28, 4096]  (14.00 MiB)
    float*          gate_raw      = nullptr;  // [32, 64, 512]   ( 4.00 MiB)
    uint32_t*       down_pre_btab = nullptr;  // [32,  4, 4096]  ( 2.00 MiB)
    float*          tile_out      = nullptr;  // [32, 64, 3584]  (29.36 MiB)
    uint32_t*       tile_remap    = nullptr;  // [MOE_PF_MAX_TILES] orig_tile_idx -> reordered tile_idx (7.6 KiB)
    MoePrefillTile* h_tiles_in    = nullptr;  // Pinned D2H tile metadata (23.2 KiB)
    MoePrefillTile* h_tiles_out   = nullptr;  // Pinned H2D reordered [hot|cold] tiles (23.2 KiB)
    uint32_t*       h_tile_remap  = nullptr;  // Pinned H2D orig->new tile map (7.6 KiB)
    cudaEvent_t     batch_done_ev[2] = {nullptr, nullptr};  // Per-bank double-buffered NVMe reuse events

    static size_t total_bytes();
    bool alloc();
    void free();
};

using MoePrefillEnsureFn      = bool (*)(void* ctx, const uint32_t* eids, uint32_t count);
using MoePrefillStartAsyncFn  = bool (*)(void* ctx, uint32_t bank, const uint32_t* eids, uint32_t count);
using MoePrefillFinishAsyncFn = bool (*)(void* ctx, uint32_t bank);
using MoePrefillIsResidentFn  = bool (*)(void* ctx, uint32_t eid);

struct MoePrefillSuperBatch {
    uint32_t t_lo;
    uint32_t t_hi;
};

// Partition expert-sorted tiles [0..num_tiles) on expert-ID boundaries so each superbatch
// contains at most `cold_cap` unique non-resident experts (0 straddling cold-expert double reads!).
// `out_sbs` must hold at least `KIMI_EXPERTS + 1u` entries.
inline uint32_t plan_moe_prefill_superbatches(
    const MoePrefillTile* tiles,
    uint32_t num_tiles,
    MoePrefillIsResidentFn is_resident_cb,
    void* ctx,
    uint32_t cold_cap,
    MoePrefillSuperBatch* out_sbs)
{
    if (!tiles || num_tiles == 0u || !out_sbs) return 0u;
    const uint32_t cap = (cold_cap > 0u) ? cold_cap : MOE_PF_BATCH_TILES;
    uint32_t num_sbs = 0u;
    uint32_t cur = 0u;
    while (cur < num_tiles) {
        const uint32_t sb_lo = cur;
        uint32_t cold_cnt = 0u;
        while (cur < num_tiles) {
            const uint32_t eid = tiles[cur].expert_id;
            uint32_t run_end = cur + 1u;
            while (run_end < num_tiles && tiles[run_end].expert_id == eid) run_end++;
            const bool is_cold = is_resident_cb ? !is_resident_cb(ctx, eid) : true;
            if (is_cold) {
                if (cold_cnt >= cap && cur > sb_lo) break;
                cold_cnt++;
            }
            cur = run_end;
        }
        out_sbs[num_sbs++] = MoePrefillSuperBatch{sb_lo, cur};
    }
    return num_sbs;
}

struct MoePrefillHotColdPlan {
    uint32_t n_hot       = 0u;  // out_reordered[0 .. n_hot) are resident (hot) tiles, ascending expert_id
    uint32_t n_cold      = 0u;  // out_reordered[n_hot .. num_tiles) are cold tiles, ascending expert_id
    uint32_t num_cold_sb = 0u;  // number of cold-only superbatches covering [n_hot .. num_tiles)
};

// Hot-First Cold-Overlap planner: partition expert-sorted tiles [0..num_tiles) into:
//   - out_reordered[0 .. plan.n_hot): all resident (hot) tiles (preserving ascending expert_id order)
//   - out_reordered[plan.n_hot .. num_tiles): all cold tiles (preserving ascending expert_id order)
//   - out_tile_remap[orig_t] = new_t (bijection [0..num_tiles) -> [0..num_tiles))
//   - out_cold_sbs[0 .. plan.num_cold_sb): cold-only superbatches on exact expert-ID boundaries,
//     each containing at most `cold_cap` unique cold experts (0 straddles), indexing `out_reordered`
//     inside [plan.n_hot .. num_tiles).
// `out_cold_sbs` must hold at least `KIMI_EXPERTS + 1u` entries.
inline MoePrefillHotColdPlan plan_moe_prefill_hot_first(
    const MoePrefillTile* tiles,
    uint32_t num_tiles,
    MoePrefillIsResidentFn is_resident_cb,
    void* ctx,
    uint32_t cold_cap,
    MoePrefillTile* out_reordered,
    uint32_t* out_tile_remap,
    MoePrefillSuperBatch* out_cold_sbs)
{
    MoePrefillHotColdPlan plan{};
    if (!tiles || num_tiles == 0u || !out_reordered || !out_tile_remap || !out_cold_sbs) return plan;

    // Pass 1: query residency once per unique expert_id and count total hot tiles.
    uint8_t hot_cache[KIMI_EXPERTS] = {};
    uint32_t n_hot = 0u;
    uint32_t cur = 0u;
    while (cur < num_tiles) {
        const uint32_t eid = tiles[cur].expert_id;
        uint32_t run_end = cur + 1u;
        while (run_end < num_tiles && tiles[run_end].expert_id == eid) run_end++;
        const bool is_hot = (eid < KIMI_EXPERTS && is_resident_cb != nullptr) && is_resident_cb(ctx, eid);
        if (eid < KIMI_EXPERTS) hot_cache[eid] = is_hot ? 1u : 0u;
        if (is_hot) n_hot += (run_end - cur);
        cur = run_end;
    }

    // Pass 2: scatter into [hot | cold], build orig->new tile permutation, and partition the cold
    // suffix on exact expert-ID boundaries into <= `cap` cold-expert superbatches.
    const uint32_t cap = (cold_cap > 0u) ? cold_cap : MOE_PF_BATCH_TILES;
    uint32_t hot_w       = 0u;
    uint32_t cold_w      = n_hot;
    uint32_t sb_lo       = n_hot;
    uint32_t sb_cold_cnt = 0u;
    uint32_t num_cold_sb = 0u;

    cur = 0u;
    while (cur < num_tiles) {
        const uint32_t eid = tiles[cur].expert_id;
        uint32_t run_end = cur + 1u;
        while (run_end < num_tiles && tiles[run_end].expert_id == eid) run_end++;
        const bool is_hot = (eid < KIMI_EXPERTS) && (hot_cache[eid] != 0u);
        if (is_hot) {
            for (uint32_t i = cur; i < run_end; ++i) {
                out_reordered[hot_w] = tiles[i];
                out_tile_remap[i]    = hot_w;
                hot_w++;
            }
        } else {
            if (sb_cold_cnt >= cap && cold_w > sb_lo) {
                out_cold_sbs[num_cold_sb++] = MoePrefillSuperBatch{sb_lo, cold_w};
                sb_lo = cold_w;
                sb_cold_cnt = 0u;
            }
            for (uint32_t i = cur; i < run_end; ++i) {
                out_reordered[cold_w] = tiles[i];
                out_tile_remap[i]     = cold_w;
                cold_w++;
            }
            sb_cold_cnt++;
        }
        cur = run_end;
    }
    if (cold_w > sb_lo) {
        out_cold_sbs[num_cold_sb++] = MoePrefillSuperBatch{sb_lo, cold_w};
    }

    plan.n_hot       = hot_w;
    plan.n_cold      = cold_w - n_hot;
    plan.num_cold_sb = num_cold_sb;
    return plan;
}

bool launch_moe_prefill_full(
    const __nv_bfloat16* x_latent,
    const uint32_t* topk_ids,
    const float* topk_gates,
    const uint8_t* moe_blobs,
    float* out_f32,
    uint32_t M,
    MoePrefillScratch& sc,
    cudaStream_t stream = nullptr,
    uint32_t* out_num_tiles = nullptr,
    kimi::MoeLayout layout = kimi::MoeLayout::Full,
    cudaEvent_t grouped = nullptr,   // optional timing boundary after expert grouping
    const uint8_t* const* slot_ptrs = nullptr,
    const uint8_t* sign_tail = nullptr,
    MoePrefillEnsureFn ensure_cb = nullptr,
    void* ensure_ctx = nullptr,
    bool* ensure_used_scratch = nullptr,
    const uint8_t* const* slot_ptrs_b = nullptr,
    MoePrefillStartAsyncFn start_async_cb = nullptr,
    MoePrefillFinishAsyncFn finish_async_cb = nullptr,
    MoePrefillIsResidentFn is_resident_cb = nullptr,
    uint32_t max_cold_per_bank = MOE_PF_BATCH_TILES,
    const uint8_t* const* hot_slot_ptrs = nullptr);

}  // namespace kimi_v5
