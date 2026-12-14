#pragma once
#include "vision_frame.h"
#include "../include/kimi_fast_batch.h"
#include <cerrno>
#include <chrono>
#include <poll.h>
#include <type_traits>
#include <sys/socket.h>
#include <unistd.h>

namespace kimi::vision {
using SocketClock = std::chrono::steady_clock;

struct CancelCheck {
    int (*check)(const void*){};
    const void* context{};
    bool operator()() const { return check && check(context); }
};

inline bool socket_ready(int fd, short events, SocketClock::time_point deadline, CancelCheck stop = {}) {
    while (!stop()) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - SocketClock::now()).count();
        if (ms <= 0) break;
        pollfd pfd{fd, events, 0};
        const int rc = ::poll(&pfd, 1, int(std::min<int64_t>(ms, 50)));
        if (rc > 0) return (pfd.revents & events) != 0;
        if (rc < 0 && errno != EINTR) break;
    }
    return false;
}

template<class Byte>
bool socket_frame(int fd, Byte* data, size_t size, SocketClock::time_point deadline, CancelCheck stop = {}) {
    constexpr bool sending = std::is_const_v<Byte>;
    return transfer_frame(data, size, [&](Byte* p, size_t n) -> ssize_t {
        while (socket_ready(fd, sending ? POLLOUT : POLLIN, deadline, stop)) {
            ssize_t done;
            if constexpr (sending) done = ::send(fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT);
            else done = ::recv(fd, p, n, MSG_DONTWAIT);
            if (done >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) return done;
        }
        return -1;
    });
}

template<class Receive, class Send, class Finalize>
bool gather_records(uint32_t rank, uint32_t world, const int* ctrl, uint8_t* records, size_t bytes,
                    Receive receive, Send send, Finalize finalize) {
    if (rank) return send(ctrl[0], records + rank * bytes, bytes) && receive(ctrl[0], records, world * bytes);
    for (uint32_t r = 1; r < world; ++r)
        if (!receive(ctrl[r - 1], records + r * bytes, bytes)) return false;
    finalize();
    for (uint32_t r = 1; r < world; ++r)
        if (!send(ctrl[r - 1], records, world * bytes)) return false;
    return true;
}

template<class Finalize>
inline bool request_gather(uint32_t rank, uint32_t world, const int* ctrl, void* records, size_t bytes,
                           SocketClock::time_point deadline, CancelCheck fault, Finalize finalize) {
    return gather_records(rank, world, ctrl, static_cast<uint8_t*>(records), bytes,
        [&](int fd, uint8_t* p, size_t n) { return socket_frame(fd, p, n, deadline, fault); },
        [&](int fd, const uint8_t* p, size_t n) { return socket_frame(fd, p, n, deadline, fault); }, finalize);
}

struct ImageVote { int64_t status; uint64_t digest; };

inline int request_vote(uint32_t rank, uint32_t world, const int* ctrl, ImageVote* votes,
                        SocketClock::time_point deadline, CancelCheck fault, CancelCheck cancel) {
    // Sample client liveness after every receiver has finished hashing its payload.
    auto finalize = [&] {
        if (cancel() && std::all_of(votes, votes + world, [](ImageVote v) { return !v.status; }))
            votes[0].status = KIMI_BATCH_ERR_VISION_TRANSFER;
    };
    if (!request_gather(rank, world, ctrl, votes, sizeof(ImageVote), deadline, fault, finalize))
        return KIMI_BATCH_ERR_RDMA;
    for (uint32_t r = 0; r < world; ++r) {
        if (votes[r].status) return int(votes[r].status);
        if (votes[r].digest != votes[0].digest) return KIMI_BATCH_ERR_VISION_TRANSFER;
    }
    return KIMI_BATCH_OK;
}
}  // namespace kimi::vision
