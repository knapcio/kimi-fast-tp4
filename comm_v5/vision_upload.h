#pragma once
#include "vision_socket.h"
#include <mutex>
#include <netinet/in.h>

namespace kimi::vision {

inline int accept_upload(int listener, uint32_t peer_address, SocketClock::time_point deadline, CancelCheck stop) {
    while (socket_ready(listener, POLLIN, deadline, stop)) {
        sockaddr_in peer{};
        socklen_t len = sizeof(peer);
        const int fd = ::accept(listener, reinterpret_cast<sockaddr*>(&peer), &len);
        if (fd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            break;
        }
        if (peer.sin_addr.s_addr == peer_address) return fd;
        ::close(fd);
    }
    return -1;
}

// The receiver offers its one slab on a fresh payload connection. The sender
// keeps the socket open through admission retries and projection.
struct UploadHello { uint64_t cookie, ticket; };

inline bool send_upload(int fd, uint64_t cookie, const KimiVisionImage* images, uint32_t count,
                        uint64_t& ticket, SocketClock::time_point deadline, CancelCheck stop) {
    UploadHello hello{};
    if (!socket_frame(fd, reinterpret_cast<uint8_t*>(&hello), sizeof(hello), deadline, stop) ||
        hello.cookie != cookie || !hello.ticket) return false;
    uint64_t size = 0;
    for (uint32_t i = 0; i < count; ++i) size += images[i].num_floats * sizeof(float);
    if (!socket_frame(fd, reinterpret_cast<const uint8_t*>(&size), sizeof(size), deadline, stop)) return false;
    for (uint32_t i = 0; i < count; ++i)
        if (!socket_frame(fd, reinterpret_cast<const uint8_t*>(images[i].patches),
                          images[i].num_floats * sizeof(float), deadline, stop)) return false;
    uint8_t ready{};
    if (!socket_frame(fd, &ready, 1, deadline, stop) || ready != 1) return false;
    ticket = hello.ticket;
    return true;
}

struct UploadSlot {
    std::mutex mutex;
    uint64_t ticket{}, bytes{};

    void receive(int fd, UploadHello hello, float* slab, size_t capacity, CancelCheck stop) {
        const auto idle = SocketClock::time_point::max();
        const auto timeout = std::chrono::seconds(30);
        if (!socket_frame(fd, reinterpret_cast<const uint8_t*>(&hello), sizeof(hello), SocketClock::now() + timeout, stop) ||
            !socket_ready(fd, POLLIN, idle, stop)) return;
        const auto deadline = SocketClock::now() + timeout;
        uint64_t size{};
        if (!socket_frame(fd, reinterpret_cast<uint8_t*>(&size), sizeof(size), deadline, stop) ||
            !size || size > capacity || !socket_frame(fd, reinterpret_cast<uint8_t*>(slab), size, deadline, stop)) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            ticket = hello.ticket;
            bytes = size;
        }
        const uint8_t ready = 1;
        if (socket_frame(fd, &ready, 1, deadline, stop))
            socket_ready(fd, POLLIN, idle, stop);  // EOF releases the sender's lease.
        std::lock_guard<std::mutex> lock(mutex);
        ticket = bytes = 0;
    }
};
}  // namespace kimi::vision
