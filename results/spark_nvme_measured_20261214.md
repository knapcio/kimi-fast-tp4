# GB10 NVMe Hardware Calibration Report — `Spark_01..Spark_04` (2026-12-14)

Real hardware measurements collected across all 4 NVIDIA DGX Spark (GB10 ARM64) nodes using a raw Linux `io_uring` + `O_DIRECT` + `FIEMAP` microbenchmark (see also [spark_nvme_bench.sh](../tools/spark_nvme_bench.sh)) on the live `rank*.kimi` pack files.

---

## 1. Hardware & Sysfs Profile (Identical Across All 4 Sparks)

| Parameter | Measured Value (`Spark_01..Spark_04`) | Engineering Consequence |
| :--- | :--- | :--- |
| NVMe Drive | SAMSUNG `MZALC4T0HBL1-00B07` | Gen5-class sequential & high-QD random performance |
| Kernel | `6.17.0-1032-nvidia` (stock DGX OS) | Raw `<linux/io_uring.h>` works with **zero** `liburing-dev` package |
| `queue/scheduler` | `[none]` | Direct blk-mq submission, zero I/O scheduler overhead |
| `queue/max_hw_sectors_kb` | **`128`** | **128 KiB hardware MDTS limit** — root cause of striping behavior |
| `queue/max_sectors_kb` | **`128`** | Matches hardware MDTS; cannot be raised past 128 KiB |
| `queue/max_segments` | **`33`** | Max `33 x 4 KiB` SG segments (`128 KiB = 32 pages <= 33`) |
| `queue/io_poll` | `0` | Stock kernel IOPOLL disabled |
| `nvme.poll_queues` | `0` | Stock kernel has no NVMe poll queues; `IORING_SETUP_IOPOLL` guarded off |
| `queue/nr_requests` | `1023` | Ample controller queue depth for multi-expert batching |
| `ulimit -l` | `unlimited` | `IORING_REGISTER_BUFFERS` (`1 GiB` slabs) works out-of-the-box |
| `power/control` | `auto` | APST active — triggers two-stage idle wakeup cliff (see §4) |
| `FIEMAP` (`92.37 GiB` `rank*.kimi`) | `103–219` physical discontinuities | Acceptable for `1520 KiB` reads; pack creation still benefits from `fallocate` |

---

## 2. Complete 4-Spark `O_DIRECT` Random Read Table (`1520 KiB` TP4 Expert Blob)

All measurements use `O_DIRECT` random reads of `1520 KiB` (`1,556,480 B`, 4 KiB-aligned TP4 `k1p5` expert blob).

| Workload (`O_DIRECT` randread) | `Spark_01` mean (us) | `Spark_02` mean (us) | `Spark_03` mean (us) | `Spark_04` mean (us) | Worst-Rank (us) | Measured BW (GB/s) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `pread 1 exp (1520K)` | 412.3 | 544.6 | 583.6 | 620.3 | 620.3 | 2.5–3.8 | Sync baseline |
| **`io_uring READ_FIXED 1 exp x 12x128K`** | **348.9** *(p50 300.1)* | **474.2** *(p50 531.0)* | **331.4** *(p50 300.3)* | **322.9** *(p50 300.0)* | **474.2** | **3.3–4.8** | **MDTS-aligned winner at `k=1`** (`-63 to -297 us` vs `pread`!) |
| `io_uring READ_FIXED 1 exp x 4x380K` | 434.4 | — | — | — | — | 3.6 | **KILLED**: slower than `12x128K` (`597 us` at `k=2`, `868 us` at `k=4`) |
| **`io_uring READ_FIXED 2 exp (1520K)`** | **423.8** | **481.9** | **446.1** | **395.5** | **481.9** | **6.5–7.9** | `1x1520K READ_FIXED` per expert wins at `k >= 2` |
| **`io_uring READ_FIXED 3 exp (1520K)`** | **631.1** | **684.6** | **713.1** | **709.1** | **713.1** | **6.6–7.4** | |
| **`io_uring READ_FIXED 4 exp (1520K)`** | **697.8** | **834.1** | **793.1** | **712.7** | **834.1** | **7.5–8.9** | Beats unfixed `READ` by **`-100 to -200 us`** |
| **`io_uring READ_FIXED 6 exp (1520K)`** | **1001.0** | **1125.7** | **1099.6** | **1024.9** | **1125.7** | **8.3–9.3** | |
| **`io_uring READ_FIXED 8 exp (1520K)`** | **1311.9** | **1389.3** | **1372.3** | **1289.2** | **1389.3** | **9.0–9.7** | Beats unfixed `READ` by **`-100 to -165 us`** |

### Key Discovery: Hardware MDTS = 128 KiB (`max_hw_sectors_kb=128`, `max_segments=33`)

1. **Why `12 x 128 KiB` wins at `k = 1` (`11 x 128 KiB + 1 x 112 KiB = 1520 KiB`):**
   - Each SQE is `<= 128 KiB` (`<= 32` 4 KiB pages `<= 33 max_segments`), so the Linux block layer submits all 12 SQEs directly to the NVMe controller in parallel with **zero** internal bio-splitting and zero ragged sub-MDTS fragments.
   - Delivers **`300.0–300.3 us` p50** on 3 of 4 Sparks (`322.9–474.2 us` mean across all 4), beating `pread` by **`-63 to -297 us`** (`-146.1 us` on worst-rank).
2. **Why `4 x 380 KiB` is killed:**
   - `380 KiB = 2 x 128 KiB + 124 KiB` is **not** a multiple of the `128 KiB` MDTS. Every `380 KiB` SQE is still split by the kernel into `2 x 128 KiB + 1 x 124 KiB` ragged chunks, multiplying split overhead by 4x without aligning to MDTS.
   - Measured slower across all depths: `434.4 us` at `k=1` (vs `348.9 us` for `12x128K`), `597 us` at `k=2` (vs `423.8 us` for `1x1520K`), `868 us` at `k=4` (vs `697.8 us` for `1x1520K`).
   - Dropped from the production streaming runtime ([`src/tp4_streaming_runtime.hpp`](../src/tp4_streaming_runtime.hpp)), which uses MDTS-aligned `12 x 128 KiB` at `k=1` and `1 x 1520 KiB` `READ_FIXED` at `k >= 2`.
3. **Why `1 x 1520 KiB READ_FIXED` wins at `k >= 2`:**
   - At `k >= 2`, submitting `k` registered `1520 KiB` `IORING_OP_READ_FIXED` SQEs already saturates controller parallelism (`12 * k` internal MDTS transfers) without inflating SQE/CQE ring traffic by 12x.
   - `IORING_REGISTER_BUFFERS` + `IORING_OP_READ_FIXED` eliminates per-I/O page pinning and beats unfixed `IORING_OP_READ` by **`-100 to -200 us`** at `k = 4..8`, reaching **`9.0–9.7 GB/s`** random read bandwidth!
4. **Implemented Default Strategy (`NvmeReadStrategy` / `ExpertReadMode::kAutoMdts`):**
   - `n_experts == 1` and `max_hw_sectors_kb <= 128` -> **`12 x 128 KiB`** (`kMdtsStripeBytes = 128 * 1024`) `IORING_OP_READ_FIXED`
   - `n_experts >= 2` (or `max_hw_sectors_kb > 128`) -> **`1 x 1520 KiB`** `IORING_OP_READ_FIXED` per expert
   - Backed by zero-dependency raw Linux `io_uring` (`<linux/io_uring.h>` + `syscall(__NR_io_uring_*)`) with ARM64 acquire/release barriers (`__atomic_load_n` / `__atomic_store_n`), full CQE draining, and unique monotonic `user_data` — no `liburing-dev` installation needed.

---

## 3. Sequential Prefill Superchunk Streaming (`13.0–13.3 GB/s`)

| Metric (`32 experts = 47.5 MiB`, `QD16`, `O_DIRECT` `READ_FIXED`) | `Spark_01` | `Spark_02` | `Spark_03` | `Spark_04` | Worst-Rank |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Sequential Bandwidth (GB/s) | **13.12** | **13.00** | **13.22** | **13.31** | **13.00** |
| Latency per 32-expert superchunk (`47.5 MiB`) | 3.80 ms | 3.83 ms | 3.77 ms | 3.74 ms | **3.83 ms** |

- Streaming all `186` cold experts/layer across all `92` MoE layers (`cap=710`, `26.63 GB` total) takes only **`2.05 s`** at the `13.00 GB/s` worst-rank sequential rate — validating rank-ordered contiguous superchunk prefill streaming.

---

## 4. Dual-Stage APST Idle-Wakeup Cliff (Idea `#16`)

Measured first `1520 KiB` `O_DIRECT` read latency after controlled idle gaps (`power/control = auto`):

| Idle Gap | Measured Wakeup Read Latency | Penalty vs Active (`~350–474 us`) | Regime |
| ---: | ---: | ---: | :--- |
| `5 ms` | `557 us` | minimal | Active / PS0 |
| **`25 ms`** | **`875–1,284 us`** (~1,069 us midpoint) | **`+500 to +950 us`** | **Stage-1 APST transition** |
| **`120 ms`** | **`10,033–10,414 us`** | **`+10.0 ms` cliff** | **Stage-2 deep APST sleep** |

- **Action taken:** The original `25 ms` keepalive interval was **already inside Stage-1 APST** (`+500–950 us` latency penalty!). The production keepalive in [`src/tp4_streaming_runtime.hpp`](../src/tp4_streaming_runtime.hpp) runs at **`7 ms`** (`KIMI_TP4_NVME_KEEPALIVE_MS=7`), safely below the Stage-1 APST boundary.

---

## 5. Real-Hardware-Calibrated TP4 Decode Throughput (`fable_backlog_sim.py`)

Using the exact worst-rank piecewise-linear lookup across `Spark_01..Spark_04` (`k=1: 474.2 us`, `k=2: 481.9 us`, `k=3: 713.1 us`, `k=4: 834.1 us`, `k=6: 1125.7 us`, `k=8: 1389.3 us`) on deduplicated held-out KRC / KRCT traces (`train 0..4 / test 5..7`, warmed dynamic pool, `pin=85%`, without double-counting `#11/#13` since `READ_FIXED + 12x128K` is already in the measured base and `io_poll=0` on stock DGX OS):

| Configuration | Default KRC (Synthetic -> **Measured Worst-Rank**) | Default KRC `Spark_01` Ref | Turbo KRCT (Synthetic -> **Measured Worst-Rank**) | Turbo KRCT `Spark_01` Ref |
| :--- | :---: | :---: | :---: | :---: |
| `630 bring-up` (warmed, `pin=85%`) | 21.76 -> **24.13 tok/s** *(90.3% Oracle)* | 25.00 tok/s | 28.37 -> **31.16 tok/s** *(85.7% Oracle)* | 32.80 tok/s |
| `710` (`#2–#8` RAM wins) | 24.04 -> **25.38 tok/s** *(95.0% Oracle)* | — | 31.57 -> **33.29 tok/s** *(91.5% Oracle)* | — |
| `710 + non-unif + I/O (#14,#15)` *(100% lossless)* | 24.73 -> **25.86 tok/s** *(96.8% Oracle)* | **26.31 tok/s** | 32.46 -> **33.98 tok/s** *(93.4% Oracle)* | **35.13 tok/s** |
| `+ Prefill Hist Admit (50% ov, ceiling)` (`#1`) | 25.22 -> **26.08 tok/s** *(97.6% Oracle)* | 26.44 tok/s | 33.69 -> **34.74 tok/s** *(95.5% Oracle)* | — |
| `+ Draft-only ROD (no prefill, ceiling)` (`#19*`) | — | — | 33.36 -> **34.52 tok/s** *(94.9% Oracle)* | — |
| `+ Draft-only ROD (50% prefill, ceiling)` (`#19`) | — | — | 34.58 -> **35.25 tok/s** *(96.9% Oracle)* | **35.87 tok/s** |
| `+ Shadow Cold-Router (65% rec, ceiling)` (`#20`) | 25.72 -> **26.08 tok/s** *(97.6% Oracle)* | — | 35.09 -> **35.39 tok/s** *(97.3% Oracle)* | — |
| **All-RAM Oracle (`896/896` ceiling)** | **26.72 tok/s** | 26.72 tok/s | **36.37 tok/s** | 36.37 tok/s |

Live end-to-end 4× Spark `speedbench quick` measurements from the released engine are in [kimi_fast_tp4_default_quick.json](./kimi_fast_tp4_default_quick.json) and [kimi_fast_tp4_turbo_quick.json](./kimi_fast_tp4_turbo_quick.json).
