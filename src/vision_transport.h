#pragma once
#include "engine_ctrl.h"
#include "engine_state.h"

namespace kimi::vision {

// A failed image vote is request-local. Only failure of the command channel
// itself prevents the followers from returning to their command loop.
inline int agree_image(KimiEngine& e, int status, uint64_t digest = 0, bool check_cancel = false) {
    const auto cancel = check_cancel ? e.vision.cancel : nullptr;
    if (e.has_ctrl) return kimi_comm_v5_vision_vote(e.comm, status, digest, cancel, e.vision.cancel_context);
    return !status && cancel && cancel(e.vision.cancel_context) ? KIMI_BATCH_ERR_VISION_TRANSFER : status;
}

inline int agree_plan(KimiEngine& e) {
    auto& v = e.vision;
    const auto& p = v.patch_plan;
    const bool valid = v.enabled && p.valid(v.rank, v.max_rows) && !v.single_active && v.lease.owner == UINT32_MAX;
    return agree_image(e, valid ? KIMI_BATCH_OK : KIMI_BATCH_ERR_VISION_TRANSFER, valid ? p.digest() : 0);
}

// The front uploads before admission. Synchronous ABI clients can use the
// same payload protocol directly and hold the descriptor through projection.
inline int upload(KimiEngine& e, const KimiVisionImage* images, uint32_t count,
                  uint64_t& ticket, CancelCheck stop) {
    auto& v = e.vision;
    const auto deadline = SocketClock::now() + std::chrono::seconds(30);
    const int fd = kimi_comm_v5_open_upload(e.comm, v.rank, stop.check, stop.context);
    if (fd < 0) return -1;
    if (send_upload(fd, v.upload_cookie, images, count, ticket, deadline, stop))
        return fd;
    ::close(fd);
    return -1;
}

struct LocalUpload {
    int fd = -1;
    ~LocalUpload() { if (fd >= 0) ::close(fd); }
};

inline int send_plan(KimiEngine& e, const KimiVisionImage* input, uint32_t count,
                        uint32_t rows, const uint64_t (*hashes)[2], LocalUpload& lease) {
    auto& p = e.vision.patch_plan;
    p = {e.vision.rank, rows, count, 0, {}};
    for (uint32_t i = 0; i < count; ++i) {
        auto& im = p.images[i];
        im.gh = input[i].gh;
        im.gw = input[i].gw;
        if (!im.set_hash(input[i].patches, hashes ? hashes[i] : nullptr)) return KIMI_BATCH_ERR_VISION_TRANSFER;
    }
    if (e.vision.rank) {
        p.ticket = e.vision.upload_ticket;
        if (!p.ticket) {
            lease.fd = upload(e, input, count, p.ticket, {e.vision.cancel, e.vision.cancel_context});
            if (lease.fd < 0) return KIMI_BATCH_ERR_VISION_TRANSFER;
        }
    }
    ctrl::CtrlCmd cmd{ctrl::CTRL_VISION_PLAN, 0, 0, 0};
    if (e.has_ctrl && (!kimi_comm_v5_bcast_ctrl(e.comm, &cmd, sizeof(cmd)) ||
                       !kimi_comm_v5_bcast_ctrl(e.comm, &p, sizeof(p)))) return KIMI_BATCH_ERR_RDMA;
    return agree_plan(e);
}

// Caller holds the workspace lock until projection and its status vote finish.
inline int project_staged(KimiEngine& e, uint32_t hit, const KimiVisionImage* input) {
    auto& v = e.vision;
    const auto& p = v.patch_plan;
    int status = KIMI_BATCH_OK;
    if (e.cfg.rank == v.rank) {
        std::unique_lock<std::mutex> pin;
        if (v.rank) {
            pin = std::unique_lock<std::mutex>(v.upload_slot.mutex);
            if (!p.ticket || v.upload_slot.ticket != p.ticket) status = KIMI_BATCH_ERR_VISION_TRANSFER;
        }
        const auto first = p.first_uncached(v.positions, hit);
        size_t offset = 0;
        for (uint32_t i = 0; !status && i < p.count; ++i) {
            const auto& im = p.images[i];
            const float* data = v.rank ? v.received.get() + offset : input[i].patches;
            offset += im.floats();
            if (v.rank && (offset * sizeof(float) > v.upload_slot.bytes || (i >= first && !im.matches(data))))
                status = KIMI_BATCH_ERR_VISION_TRANSFER;
            v.staged[i] = {data, im.floats(), im.gh, im.gw};
        }
        if (v.rank && offset * sizeof(float) != v.upload_slot.bytes) status = KIMI_BATCH_ERR_VISION_TRANSFER;
        if (!status) {
            try {
                status = v.ensure_workspace(e.stream_main);
                if (!status) status = v.project(v.staged, p.count, e.stream_main, hit);
            } catch (const std::exception&) {
                status = v.projection_failure(e.stream_main);
            }
        }
    }
    return agree_image(e, status, 0, true);
}

inline bool projection_needs_release(int rc) {
    return rc == KIMI_BATCH_ERR_VISION_WORKSPACE || rc == KIMI_BATCH_ERR_VISION_TRANSFER ||
           rc == KIMI_BATCH_ERR_VISION_PROJECTION || rc == KIMI_BATCH_ERR_CUDA;
}

inline int project_batch(KimiEngine& e, uint32_t sid, uint32_t hit, const KimiVisionImage* input) {
    auto& v = e.vision;
    if (v.lease.owner != sid) return KIMI_BATCH_OK;
    std::lock_guard<std::mutex> lock(v.workspace_mutex);
    const int rc = project_staged(e, hit, input);
    if (!rc) v.lease.rows = v.descriptor(v.patch_plan.rows);
    return rc;
}

inline int install_single(KimiEngine& e, uint32_t rows, const KimiVisionImage* input) {
    auto& v = e.vision;
    std::lock_guard<std::mutex> lock(v.workspace_mutex);
    if (rows) {
        const int rc = project_staged(e, 0, input);
        if (rc) return rc;
        e.pending_vision_inject = v.descriptor(rows);
    } else {
        e.clear_prefill_vision_inject();
    }
    v.set_single_active(rows != 0);
    return KIMI_BATCH_OK;
}

inline int receive_vision(KimiEngine& e, const ctrl::CtrlCmd& cmd) {
    auto& v = e.vision;
    if (cmd.op == ctrl::CTRL_VISION_PLAN) {
        if (!kimi_comm_v5_recv_ctrl(e.comm, &v.patch_plan, sizeof(v.patch_plan))) return KIMI_BATCH_ERR_RDMA;
        return agree_plan(e);
    }
    if (!v.enabled || cmd.count > v.max_rows || (cmd.count && cmd.count != v.patch_plan.rows))
        return KIMI_BATCH_ERR_STATE;
    if (cmd.count && !kimi_comm_v5_recv_ctrl(e.comm, v.positions, size_t(cmd.count) * sizeof(uint32_t)))
        return KIMI_BATCH_ERR_RDMA;
    return install_single(e, cmd.count, nullptr);
}
}  // namespace kimi::vision
