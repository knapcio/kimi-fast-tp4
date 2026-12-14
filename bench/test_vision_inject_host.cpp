// bench/test_vision_inject_host.cpp — Host unit test for KIMI_VISION chunk injection planner.
#include "../include/kimi_vision_inject.h"
#include "../src/vision_memory.h"
#if KIMI_VISION
#include "../src/vision_patch_plan.h"
#include "../comm_v5/vision_upload.h"
#include <atomic>
#include <thread>
#include <cstring>
#endif

constexpr uint64_t mixed_free[] = {57, 65, 71, 68, 71, 60};
constexpr uint64_t missing_free[] = {0, 0};
static_assert(kimi::vision::preferred_rank(mixed_free, 6) == 2);
static_assert(kimi::vision::preferred_rank(mixed_free, 1) == 0);
static_assert(kimi::vision::preferred_rank(missing_free, 2) == UINT32_MAX);

static_assert(kimi::vision::reservation_room(116, 121, 106, 5, true) == 5);
static_assert(kimi::vision::reservation_room(116, 121, 106, 5, false) == 0);
static_assert(kimi::vision::reservation_room(116, 111, 106, 5, false) == 5);

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                           \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

uint32_t owner_rows(uint32_t rank, uint32_t total, uint32_t ranks) {
    return (total / ranks) + ((rank < (total % ranks)) ? 1u : 0u);
}
uint32_t owner_begin(uint32_t rank, uint32_t total, uint32_t ranks) {
    const uint32_t q = total / ranks;
    const uint32_t rem = total % ranks;
    return rank * q + (rank < rem ? rank : rem);
}

#if KIMI_VISION
void test_tower_placement() {
    using namespace kimi::vision;
    PackOffer offers[6]{{50, 0, 0, 0}, {68, 0, 0, 0}, {71, 0, 0, 0}, {71, 0, 0, 0}, {66, 0, 0, 0}, {62, 0, 0, 0}};
    CHECK(tower_rank(offers, 6) == UINT32_MAX, "absent packs");
    offers[0] = {50, 20, 123, 1};
    CHECK(tower_rank(offers, 6) == 0, "rank-zero-only pack");
    offers[2] = {71, 20, 124, 1};
    offers[4] = {66, 20, 123, 1};
    CHECK(tower_rank(offers, 6) == 4, "skip higher-memory mismatching pack");
    TowerBudget budgets[6]{};
    for (auto& b : budgets) b.room = 20;
    CHECK(tower_rank(offers, 6, budgets, 1) == 0, "fixed plan fits rank zero only");
    budgets[0].room = 19;
    CHECK(tower_rank(offers, 6, budgets, 1) == UINT32_MAX, "no feasible tower");
    offers[2].checksum = 123;
    offers[3] = offers[2];
    CHECK(tower_rank(offers, 6) == 2, "lowest matching tied rank");
    offers[0].reservation = 0;
    offers[0].checksum = 777;
    CHECK(tower_rank(offers, 6) == UINT32_MAX, "rank zero too small, conflicting remote weights");
    offers[0].header_present = 0;
    CHECK(tower_rank(offers, 6) == 2, "remote-only verified pack");
    offers[2].available = 0;
    CHECK(tower_rank(offers, 6) == 3, "missing memory sample");
    offers[0] = {50, 20, 123, 1, 40};
    offers[4] = {60, 20, 123, 1, 40};
    for (auto& b : budgets) b = {0, 0, 96, 0};
    budgets[4] = {21, 41, 96, 80};
    CHECK(tower_rank(offers, 6, budgets, 1) == 4, "only rank four has plan room");
    CHECK(shared_pages(budgets, 6, 4) == 80, "owner clips the shared pool");
    budgets[1].text_pages = 64;
    CHECK(shared_pages(budgets, 6, 4) == 64, "text-only rank clips the shared pool");
    budgets[0] = {20, 40, 96, 96};
    budgets[4].upload_room = 40;
    CHECK(tower_rank(offers, 6, budgets, 1) == 0, "remote receive slab exceeds upload room");
    // A provisional charge of 21 hid six bytes of late scheduler/NVMe growth.
    budgets[4].room = final_tower_room(100, 106, 21, 96, 96);
    CHECK(budgets[4].room == 15, "late charges disqualify the provisional owner");
    CHECK(final_tower_room(100, 80, 0, 95, 96) == 0, "fixed KV pool must still fit");
    offers[0].header_present = offers[0].reservation = 0;
    budgets[2] = budgets[3] = {40, 100, 96, 96};
    offers[2] = {71, 20, 123, 1};
    offers[3] = {70, 20, 999, 1};
    budgets[4] = {40, 100, 96, 96};
    CHECK(tower_rank(offers, 6, budgets, 1) == 2, "first load");
    CHECK(retry_tower(offers, 6, budgets, 1, 2) == 4, "failed load keeps canonical checksum");
    CHECK(retry_tower(offers, 6, budgets, 1, 4) == UINT32_MAX, "all matching candidates exhausted");
    CHECK(plan_pages(116, 117, 80, 2, 6, 120, true) == 108, "automatic clipped pages");
    CHECK(plan_pages(116, 117, 80, 2, 6, 120, false) == 0, "fixed pages must fit");
}

void test_upload_setup_recovery() {
    using namespace kimi::vision;
    int ctrl[2], upload[2];
    CHECK(!socketpair(AF_UNIX, SOCK_STREAM, 0, ctrl), "mesh");
    CHECK(!socketpair(AF_UNIX, SOCK_STREAM, 0, upload), "silent payload peer");
    // A non-readable descriptor exercises the same poll used by the bootstrap listener.
    CHECK(accept_upload(upload[0], 0, SocketClock::now() + std::chrono::milliseconds(30), {}) < 0,
          "tower missed the connection deadline");
    float patch = 42.f, received{};
    KimiVisionImage image{&patch, 1, 2, 2};
    uint64_t ticket = 0;
    CHECK(!send_upload(upload[0], 91, &image, 1, ticket, SocketClock::now() + std::chrono::milliseconds(30), {}),
          "silent payload hello rejects one upload");
    ::close(upload[0]);
    ::close(upload[1]);

    // The following control command and upload must both work on the same engine.
    const auto deadline = SocketClock::now() + std::chrono::seconds(2);
    const uint8_t command = 17;
    uint8_t got{};
    CHECK(socket_frame(ctrl[0], &command, 1, deadline) && socket_frame(ctrl[1], &got, 1, deadline) && got == command,
          "text command follows failed image setup");
    CHECK(!socketpair(AF_UNIX, SOCK_STREAM, 0, upload), "next payload");
    UploadSlot slot;
    std::thread tower([&] {
        slot.receive(upload[1], {91, 2}, &received, sizeof(received), {});
        ::close(upload[1]);
    });
    CHECK(send_upload(upload[0], 91, &image, 1, ticket, deadline, {}), "next upload succeeds");
    {
        std::lock_guard<std::mutex> pin(slot.mutex);
        CHECK(ticket == 2 && slot.ticket == ticket && received == patch, "ack pins the completed upload");
    }
    ::close(upload[0]);
    tower.join();
    CHECK(!slot.ticket, "closing the client releases the slab");
    ::close(ctrl[0]);
    ::close(ctrl[1]);
}

void test_socket_recovery() {
    using namespace kimi::vision;
    constexpr uint32_t world = 6;
    int controls[world - 1][2], root[world - 1];
    for (unsigned r = 1; r < world; ++r) {
        CHECK(!socketpair(AF_UNIX, SOCK_STREAM, 0, controls[r - 1]), "control socketpair");
        root[r - 1] = controls[r - 1][0];
    }
    std::vector<float> pixels(1024 * 1024, 42.f), received(pixels.size());
    const KimiVisionImage images[] = {{pixels.data(), 2048, 0, 0},
        {pixels.data() + 2048, pixels.size() - 2048, 0, 0}};
    UploadSlot slot;
    for (bool interrupt : {true, false}) {
        int upload[2];
        CHECK(!socketpair(AF_UNIX, SOCK_STREAM, 0, upload), "payload socketpair");
        const int small = 8192;
        CHECK(!setsockopt(upload[0], SOL_SOCKET, SO_SNDBUF, &small, sizeof(small)), "limit sender");
        std::atomic<bool> cancelled{false};
        const auto deadline = SocketClock::now() + std::chrono::seconds(5);
        std::thread receiver([&] {
            if (interrupt) {
                const UploadHello hello{123, 1};
                CHECK(socket_frame(upload[1], reinterpret_cast<const uint8_t*>(&hello), sizeof(hello), deadline),
                      "payload hello");
                std::vector<uint8_t> prefix(sizeof(uint64_t) + 2048 * sizeof(float) + 512);
                CHECK(socket_frame(upload[1], prefix.data(), prefix.size(), deadline), "read into second tensor");
                cancelled.store(true);
                uint8_t discard[8192];
                size_t bytes = prefix.size();
                ssize_t n;
                while ((n = ::recv(upload[1], discard, sizeof(discard), 0)) > 0) bytes += size_t(n);
                CHECK(bytes < pixels.size() * sizeof(float), "cancel interrupted the second tensor");
            } else {
                slot.receive(upload[1], {123, 2}, received.data(), received.size() * sizeof(float), {});
            }
            ::close(upload[1]);
        });
        uint64_t ticket{};
        CancelCheck stop{[](const void* ctx) -> int {
            return static_cast<const std::atomic<bool>*>(ctx)->load();
        }, &cancelled};
        const bool ok = send_upload(upload[0], 123, images, 2, ticket, deadline, stop);
        ::close(upload[0]);
        receiver.join();
        CHECK(ok != interrupt, "request-local upload result");
        if (ok) CHECK(received == pixels, "next upload completed");
        std::thread peers[world];
        for (unsigned r = 0; r < world; ++r) peers[r] = std::thread([&, r] {
            auto* ctrl = r ? &controls[r-1][1] : root;
            ImageVote votes[world]{};
            votes[r] = {0, 123};
            CHECK(!request_vote(r, world, ctrl, votes, deadline, {}, {}), "rank %u next command", r);
        });
        for (auto& peer : peers) peer.join();
    }
    for (auto& pair : controls) { ::close(pair[0]); ::close(pair[1]); }
}

void test_patch_transfer() {
    using namespace kimi::vision;
    PatchPlan p{4, 4096, 2, 0, {{128, 126, {}}, {2, 128, {}}}};
    CHECK(p.valid(4, 4096), "full patch budget with two frames");
    CHECK(!p.valid(0, 4096) && !p.valid(4, 4095), "source and aggregate row checks");
    auto bad = p;
    bad.images[0].gh = UINT32_MAX;
    CHECK(!bad.valid(4, 4096), "unbounded grid");
    bad = p;
    bad.count = UINT32_MAX;
    CHECK(!bad.valid(4, 4096), "unbounded frame count");
    std::vector<float> input(size_t(p.rows) * 4 * 588), got(input.size());
    for (size_t j = 0; j < input.size(); ++j) input[j] = float(int(j % 199) - 99);
    PatchImage cached{2, 2, {}};
    CHECK(cached.set_hash(input.data(), nullptr), "derive rank-zero hash");
    uint64_t stale[2]{cached.hash[0], cached.hash[1]};
    input[0] += 1;
    CHECK(!cached.set_hash(input.data(), stale), "reject stale key even on a full prefix hit");
    size_t off = 0;
    for (auto i = 0u; i < p.count; ++i) {
        auto& im = p.images[i];
        const size_t bytes = im.floats() * sizeof(float);
        kimi_vision::image_content_hash(input.data() + off, im.floats(), im.gh, im.gw, im.hash);
        const auto* source = reinterpret_cast<const uint8_t*>(input.data() + off);
        auto* dest = reinterpret_cast<uint8_t*>(got.data() + off);
        auto receive = [&](size_t available) {
            size_t cursor = 0;
            return transfer_frame(dest, bytes, [&](uint8_t* out, size_t want) {
                const size_t n = std::min({want, available - cursor, size_t(65521)});
                std::memcpy(out, source + cursor, n);
                cursor += n;
                return n;
            });
        };
        CHECK(!receive(bytes / 2), "cancel mid-transfer");
        CHECK(receive(bytes), "reassemble on next stream");
        CHECK(im.matches(got.data() + off), "received frame digest");
        dest[bytes - 1] ^= 1;
        CHECK(!im.matches(got.data() + off), "rejected corrupt payload");
        dest[bytes - 1] ^= 1;
        off += im.floats();
    }
    CHECK(input == got, "ordered reassembly");
    bad = p;
    ++bad.images[1].hash[1];
    CHECK(p.digest() != bad.digest(), "plan covers every frame hash");
    bad = p;
    std::swap(bad.images[0].gh, bad.images[0].gw);
    CHECK(p.digest() != bad.digest(), "plan covers grid geometry");
    const uint32_t positions[] = {7, 8, 21, 22};
    PatchPlan pair{4, 4, 2, 0, {{2, 4, {}}, {2, 4, {}}}};
    CHECK(pair.valid(4, 4) && pair.first_uncached(positions, 8) == 0, "partial first image needs both tensors");
    CHECK(pair.first_uncached(positions, 9) == 1 && pair.first_uncached(positions, 22) == 1,
          "only second tensor remains");
    CHECK(pair.first_uncached(positions, 23) == pair.count, "warm hit needs no payload");
    PatchPlan maximum{4, 4096, 1, 0, {{128, 128, {}}}};
    CHECK(maximum.valid(4, 4096) && maximum.images[0].floats() * sizeof(float) == 38535168,
          "maximum image extent");
}
#endif

void test_text_only_noop() {
    std::vector<uint32_t> toks(128u, 42u);
    kimi::vision::InjectDesc desc{};
    kimi::vision::ChunkInjectLayout lay{};
    kimi::vision::ChunkInjectPlan plan{};
    CHECK(kimi::vision::plan_chunk_injection(toks.data(), 128u, 0u, desc, lay, true, plan), "text-only ok");
    CHECK(plan.chunk_count == 0u && plan.dst_bank_rows.empty(), "text-only must plan 0 rows");
}

// The 700x1400 capture has 25x50 merged rows and a 7-token text tail at 1280.
void test_captured_prefill_tail() {
    constexpr uint32_t tail = 1280, rows = 1287 - tail;
    kimi::vision::InjectDesc text{};
    std::vector<uint32_t> positions(25 * 50);
    kimi::vision::InjectDesc image{nullptr, positions.data(), uint32_t(positions.size())};
    // The path must agree for every possible placement of the image before that tail.
    for (uint32_t begin = 0; begin + positions.size() <= tail; ++begin) {
        for (uint32_t i = 0; i < positions.size(); ++i) positions[i] = begin + i;
        CHECK(kimi::vision::chunk_needs_injection(image, begin, rows), "short image chunk needs v7");
        CHECK(!kimi::vision::chunk_needs_injection(image, begin, 0), "empty chunk");
        CHECK(kimi::vision::chunk_needs_injection(image, tail, rows) ==
              kimi::vision::chunk_needs_injection(text, tail, rows), "text tail must use text dispatch");
    }
    positions.back() = tail;
    CHECK(kimi::vision::chunk_needs_injection(image, tail, rows), "image at first row of tail");
    CHECK(!kimi::vision::chunk_needs_injection(image, tail + 1, rows - 1), "tail after image");
}

void test_three_layouts_exact_partition() {
    constexpr uint32_t kRanks = 6u;
    constexpr uint32_t M = 3820u;
    constexpr uint32_t pp_M0 = 1920u;
    constexpr uint32_t kPh = kimi::vision::kPlaceholderTokenId;

    // Prompt with 2 images + 1 4-frame clip (total 350 placeholder tokens spread across H0 & H1)
    std::vector<uint32_t> toks(M, 100u);
    std::vector<uint32_t> pos;
    for (uint32_t p = 10u; p < 110u; p++) { toks[p] = kPh; pos.push_back(p); }          // image 0 in H0
    for (uint32_t p = 1870u; p < 1970u; p++) { toks[p] = kPh; pos.push_back(p); }       // image 1 crosses pp_M0
    for (uint32_t p = 3500u; p < 3650u; p++) { toks[p] = kPh; pos.push_back(p); }       // 4-frame clip in H1

    int dummy_embed = 0;
    kimi::vision::InjectDesc desc{};
    desc.d_embeds_r0    = &dummy_embed;
    desc.h_positions    = pos.data();
    desc.num_embeds     = static_cast<uint32_t>(pos.size());
    desc.placeholder_id = kPh;

    // 1) Replicated (!seq_sp)
    {
        kimi::vision::ChunkInjectLayout lay{};
        kimi::vision::ChunkInjectPlan plan{};
        CHECK(kimi::vision::plan_chunk_injection(toks.data(), M, 0u, desc, lay, true, plan), "repl plan");
        CHECK(plan.first_embed_idx == 0u && plan.chunk_count == pos.size(), "repl count");
        for (size_t i = 0; i < pos.size(); i++) {
            CHECK(plan.dst_bank_rows[i] == int32_t(pos[i]), "repl dst_row mismatch");
        }
    }

    // 2) seq_sp (!pingpong): every placeholder assigned to exactly 1 rank
    {
        std::vector<int> hits(pos.size(), 0);
        for (uint32_t r = 0u; r < kRanks; r++) {
            kimi::vision::ChunkInjectLayout lay{};
            lay.seq_sp  = true;
            lay.my_r0   = owner_begin(r, M, kRanks);
            lay.my_rows = owner_rows(r, M, kRanks);
            kimi::vision::ChunkInjectPlan plan{};
            kimi::vision::InjectDesc rdesc = desc;
            if (r > 0u) rdesc.d_embeds_r0 = nullptr;  // followers do not hold d_embeds_r0!
            CHECK(kimi::vision::plan_chunk_injection(toks.data(), M, 0u, rdesc, lay, r == 0u, plan), "sp plan r%u", r);
            CHECK(plan.chunk_count == pos.size(), "sp count");
            for (size_t i = 0; i < pos.size(); i++) {
                if (plan.dst_bank_rows[i] >= 0) {
                    CHECK(uint32_t(plan.dst_bank_rows[i]) < lay.my_rows, "sp row bounds");
                    CHECK(lay.my_r0 + uint32_t(plan.dst_bank_rows[i]) == pos[i], "sp inverse map");
                    hits[i]++;
                }
            }
        }
        for (size_t i = 0; i < hits.size(); i++) CHECK(hits[i] == 1, "sp hit[%zu]=%d", i, hits[i]);
    }

    // 3) pingpong_active (H0 + H1): every placeholder assigned to exactly 1 rank in [0..my_h0+my_h1)
    {
        std::vector<int> hits(pos.size(), 0);
        for (uint32_t r = 0u; r < kRanks; r++) {
            kimi::vision::ChunkInjectLayout lay{};
            lay.pingpong_active = true;
            lay.seq_sp          = true;
            lay.pp_M0           = pp_M0;
            lay.h0_r0           = owner_begin(r, pp_M0, kRanks);
            lay.my_h0           = owner_rows(r, pp_M0, kRanks);
            lay.h1_r0           = owner_begin(r, M - pp_M0, kRanks);
            lay.my_h1           = owner_rows(r, M - pp_M0, kRanks);
            kimi::vision::ChunkInjectPlan plan{};
            kimi::vision::InjectDesc rdesc = desc;
            if (r > 0u) rdesc.d_embeds_r0 = nullptr;
            CHECK(kimi::vision::plan_chunk_injection(toks.data(), M, 0u, rdesc, lay, r == 0u, plan), "pp plan r%u", r);
            for (size_t i = 0; i < pos.size(); i++) {
                const int32_t br = plan.dst_bank_rows[i];
                if (br >= 0) {
                    const uint32_t gpos = (uint32_t(br) < lay.my_h0)
                        ? (lay.h0_r0 + uint32_t(br))
                        : (pp_M0 + lay.h1_r0 + (uint32_t(br) - lay.my_h0));
                    CHECK(gpos == pos[i], "pp inverse map r%u i=%zu", r, i);
                    hits[i]++;
                }
            }
        }
        for (size_t i = 0; i < hits.size(); i++) CHECK(hits[i] == 1, "pp hit[%zu]=%d", i, hits[i]);
    }
}

void test_multichunk_and_validation() {
    constexpr uint32_t kPh = kimi::vision::kPlaceholderTokenId;
    int dummy_embed = 0;
#if KIMI_VISION
    const uint32_t prompt[] = {7, kPh, 9, kPh};
    uint32_t positions[] = {0, 0, UINT32_MAX};
    CHECK(kimi::vision::collect_positions(prompt, 4, positions, 2), "ordered media positions");
    CHECK(positions[0] == 1 && positions[1] == 3, "absolute positions");
    CHECK(!kimi::vision::collect_positions(prompt, 4, positions, 1), "excess media tokens");
    CHECK(!kimi::vision::collect_positions(prompt, 4, positions, 3), "missing media token");
    CHECK(positions[2] == UINT32_MAX, "position canary overwritten");
#endif

    // Prompt of 6000 tokens split at 3820: image spans [3700..3999] across chunk boundary, text-only chunk [4500..5999]
    std::vector<uint32_t> full_toks(6000u, 7u);
    std::vector<uint32_t> pos;
    for (uint32_t p = 3700u; p < 4000u; p++) { full_toks[p] = kPh; pos.push_back(p); }
    kimi::vision::InjectDesc desc{&dummy_embed, pos.data(), uint32_t(pos.size()), kPh};
    kimi::vision::ChunkInjectLayout lay{};
    kimi::vision::ChunkInjectPlan p0{}, p1{}, p2{};

    CHECK(kimi::vision::plan_chunk_injection(full_toks.data(), 3820u, 0u, desc, lay, true, p0), "chunk 0");
    CHECK(p0.first_embed_idx == 0u && p0.chunk_count == 120u, "chunk 0 count=%u", p0.chunk_count);
    CHECK(kimi::vision::plan_chunk_injection(full_toks.data() + 3820u, 680u, 3820u, desc, lay, true, p1), "chunk 1");
    CHECK(p1.first_embed_idx == 120u && p1.chunk_count == 180u, "chunk 1 count=%u", p1.chunk_count);
    CHECK(p1.dst_bank_rows[0] == 0 && p1.dst_bank_rows[179] == 179, "chunk 1 local offsets");
    CHECK(kimi::vision::plan_chunk_injection(full_toks.data() + 4500u, 1500u, 4500u, desc, lay, true, p2), "chunk 2");
    CHECK(p2.chunk_count == 0u, "text-only trailing chunk must plan 0 rows");

    // Validation rejections: unsorted positions, wrong token ID at placeholder position, null d_embeds_r0 on rank 0
    uint32_t bad_pos[2] = {10u, 10u};
    kimi::vision::InjectDesc bad1{&dummy_embed, bad_pos, 2u, kPh};
    CHECK(!kimi::vision::plan_chunk_injection(full_toks.data(), 100u, 0u, bad1, lay, true, p0), "must reject duplicate pos");

    uint32_t mismatch_pos[1] = {5u};  // token is 7, not 163605
    kimi::vision::InjectDesc bad2{&dummy_embed, mismatch_pos, 1u, kPh};
    CHECK(!kimi::vision::plan_chunk_injection(full_toks.data(), 100u, 0u, bad2, lay, true, p0), "must reject wrong token id");

    kimi::vision::InjectDesc bad3{nullptr, pos.data(), uint32_t(pos.size()), kPh};
    CHECK(!kimi::vision::plan_chunk_injection(full_toks.data(), 3820u, 0u, bad3, lay, true, p0), "must reject null r0 embeds");

    // Scan fallback when h_positions == nullptr at start_pos == 0
    std::vector<uint32_t> small(64u, 9u);
    small[3] = kPh; small[17] = kPh; small[63] = kPh;
    kimi::vision::InjectDesc scan_d{&dummy_embed, nullptr, 3u, kPh};
    CHECK(kimi::vision::plan_chunk_injection(small.data(), 64u, 0u, scan_d, lay, true, p0), "scan fallback");
    CHECK(p0.chunk_count == 3u && p0.dst_bank_rows[0] == 3 && p0.dst_bank_rows[1] == 17 && p0.dst_bank_rows[2] == 63,
          "scan positions");
}

}  // namespace

int main() {
#if KIMI_VISION
    test_tower_placement();
    test_patch_transfer();
    test_socket_recovery();
    test_upload_setup_recovery();
#endif
    test_text_only_noop();
    test_captured_prefill_tail();
    test_three_layouts_exact_partition();
    test_multichunk_and_validation();
    std::printf("PASS: test_vision_inject_host\n");
    return 0;
}
