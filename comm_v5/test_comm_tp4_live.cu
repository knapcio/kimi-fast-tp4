#include "kimi_comm_v5.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { auto _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA err %d at %d\n", (int)_e, __LINE__); exit(1); } } while(0)

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <rank 0..3> <peers_csv>\n", argv[0]); return 2; }
    uint32_t rank = (uint32_t)atoi(argv[1]);
    CommV5Config cfg{};
    cfg.rank = rank;
    cfg.world_size = 4;
    cfg.dev0 = "rocep1s0f0";
    cfg.dev1 = "roceP2p1s0f0";
    cfg.gid_idx = 3;
    cfg.peers_csv = argv[2];
    cfg.max_send_wr = 64;
    cfg.signal_interval = 1;
    cfg.prefill_peer_bytes = 4 * 1024 * 1024;
    cfg.timeout_ms = 10000;
    cfg.proxy_cores[0] = -1;
    cfg.proxy_cores[1] = -1;

    CommV5Handle* h = nullptr;
    int rc = kimi_comm_v5_init(&cfg, &h);
    if (rc != COMM_V5_OK || !h) { fprintf(stderr, "[r%u] init failed rc=%d\n", rank, rc); return 1; }
    CommV5DevMem mem = kimi_comm_v5_dev_mem(h);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    const size_t max_floats = 200000;
    float *d_in = nullptr, *d_out = nullptr;
    CK(cudaMalloc(&d_in, max_floats * sizeof(float)));
    CK(cudaMalloc(&d_out, max_floats * sizeof(float)));

    auto verify_err = [&](const char* tag) {
        CK(cudaStreamSynchronize(st));
        int e = kimi_comm_v5_get_error(h);
        if (e != 0) { fprintf(stderr, "[r%u] %s comm err=%d\n", rank, tag, e); exit(1); }
    };

    // 1. AllReduce FP32 M=1 (7168) and M=16 MLA partial-LSE (197376 floats = 789,504 B <= 800 KiB!)
    for (uint32_t elems : {7168u, 197376u}) {
        std::vector<float> hin(elems), hout(elems);
        for (uint32_t i = 0; i < elems; ++i) hin[i] = float(rank + 1) * 0.25f + float(i % 17) * 0.01f;
        CK(cudaMemcpy(d_in, hin.data(), elems * 4, cudaMemcpyHostToDevice));
        kimi_comm_v5_ar_f32_plain_fused(&mem, d_in, d_out, elems, 0, nullptr, 0, st);
        verify_err("ar_f32");
        CK(cudaMemcpy(hout.data(), d_out, elems * 4, cudaMemcpyDeviceToHost));
        float max_d = 0.f;
        for (uint32_t i = 0; i < elems; ++i) {
            float exp = 10.0f * 0.25f + 4.0f * float(i % 17) * 0.01f;
            max_d = fmaxf(max_d, fabsf(hout[i] - exp));
        }
        if (max_d > 1e-4f) { fprintf(stderr, "[r%u] AR %u mismatch max_d=%g\n", rank, elems, max_d); exit(1); }
    }

    // 2. DECODE_MS_OWNER M=8 (routed 3584 + uniform shared 1792 per rank)
    {
        const uint32_t M = 8, elems = M * 10752;
        std::vector<float> hin(elems), hout(elems, -999.f);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < 10752; ++c)
                hin[r * 10752 + c] = float(rank + 1) + float((r * 13 + c) % 31) * 0.1f;
        CK(cudaMemcpy(d_in, hin.data(), elems * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_out, hout.data(), elems * 4, cudaMemcpyHostToDevice));
        kimi_comm_v5_ar_f32_owner_fused(&mem, d_in, d_out, elems, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0, st);
        verify_err("ms_owner");
        CK(cudaMemcpy(hout.data(), d_out, elems * 4, cudaMemcpyDeviceToHost));
        uint32_t uoff = rank * 1792u;
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < 3584; ++c) {
                float exp = 10.0f + 4.0f * float((r * 13 + c) % 31) * 0.1f;
                if (fabsf(hout[r * 10752 + c] - exp) > 1e-3f) { fprintf(stderr, "[r%u] MS routed fail\n", rank); exit(1); }
            }
            for (uint32_t c = 0; c < 1792; ++c) {
                uint32_t gc = 3584 + uoff + c;
                float exp = 10.0f + 4.0f * float((r * 13 + gc) % 31) * 0.1f;
                if (fabsf(hout[r * 10752 + gc] - exp) > 1e-3f) { fprintf(stderr, "[r%u] MS shared fail\n", rank); exit(1); }
            }
        }
    }

    // 3. shared_col_reduce_f32 M=8 (uniform 1792 per rank)
    {
        const uint32_t M = 8;
        std::vector<float> hin(M * 7168), hout(M * 1792, -999.f);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < 7168; ++c)
                hin[r * 7168 + c] = float(rank + 1) * 0.5f + float(c % 23) * 0.05f;
        CK(cudaMemcpy(d_in, hin.data(), M * 7168 * 4, cudaMemcpyHostToDevice));
        kimi_comm_v5_shared_col_reduce_f32(&mem, d_in, d_out, M, 2, st);
        verify_err("shared_col");
        CK(cudaMemcpy(hout.data(), d_out, M * 1792 * 4, cudaMemcpyDeviceToHost));
        uint32_t uoff = rank * 1792u;
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < 1792; ++c) {
                float exp = 5.0f + 4.0f * float((uoff + c) % 23) * 0.05f;
                if (fabsf(hout[r * 1792 + c] - exp) > 1e-3f) { fprintf(stderr, "[r%u] shared_col fail\n", rank); exit(1); }
            }
    }

    // 4. Latency benchmark: 200 x M=1 AllReduce FP32 (7168 = 28.7 KiB)
    for (int i = 0; i < 20; ++i) kimi_comm_v5_ar_f32_plain_fused(&mem, d_in, d_out, 7168, 0, nullptr, 0, st);
    CK(cudaStreamSynchronize(st));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) kimi_comm_v5_ar_f32_plain_fused(&mem, d_in, d_out, 7168, 0, nullptr, 0, st);
    CK(cudaStreamSynchronize(st));
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200.0;
    printf("[r%u] PASS TP4 live RoCE (AR 7168 + MLA-789KiB + MS_OWNER-1792 + shared_col-1792)! M=1 AR=%.2f us\n", rank, us);

    CK(cudaFree(d_in)); CK(cudaFree(d_out));
    CK(cudaStreamDestroy(st));
    kimi_comm_v5_shutdown(h);
    return 0;
}
