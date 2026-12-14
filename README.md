# kimi-fast-tp4 ⚡

**Run Kimi-K3.1-Pro, a 2.8-trillion-parameter MoE model, on four NVIDIA DGX Sparks (512 GB total RAM) — up to 1M context.
Verified live on 4× GB10 with native TP4 + in-graph NVMe `io_uring` expert streaming: `22.6 tok/s` geomean lossless
(up to `29.9 tok/s`, `30/30` quality guard, `2/2` identical sentinels) and `32.3 tok/s` geomean with `--turbo`
(up to `45.7 tok/s`, `30/30` quality guard, `49.3 tok/s` at `C=8`).**

`kimi-fast-tp4` brings [`kimi-fast`](https://github.com/knapcio/kimi-fast) from 6 Sparks down to **4× NVIDIA DGX Spark** linked by
200G ConnectX-7 RoCE. Because the full 92-layer MoE footprint (`477 GiB`, `119.3 GiB/rank`) exceeds a single 128 GB
GB10 node's unified memory ceiling, the engine holds a calibrated nonuniform working set (`512..850` experts/layer,
average `665–675 / 896` at `512K` KV or `635–645 / 896` at `1M` KV) in split `HOST_NUMA` VMM slabs and streams the
cold tail directly from each node's local NVMe drive over raw Linux `io_uring` `O_DIRECT` **inside the monolithic
`cudaGraph`** — overlapping cold I/O with Hot MoE and shared-expert compute.

[Architecture](docs/architecture.md) · [Running it](docs/running.md) · [Quality](docs/quality.md) ·
[Weightless GLP](docs/glp.md) · [NVMe Calibration](results/spark_nvme_measured_20261214.md)

---

## ✨ What you get

- **100% uniform native TP4 geometry** — `24` attention heads, `6`-block MoE (`768` FFN), `12`-block `shared_k2`
  (`1,536` FFN), uniform `40,960` vocab, and uniform `24 Q / 4 KV / 3,584 inter` DSpark TP4 (zero ragged shard asymmetry)
- **Two context presets (`512K` default & `1M` full context)** — 4-way sharded MLA KV (`8.25 KiB/token/Spark`) runs
  **`524,288` context/KV** with `3.0–4.1 GiB` free RAM per Spark, or **`1,048,576` (1M) context/KV** (`--preset 1m`)
  with **`4.80–4.96 GiB`** verified free RAM per Spark
- **Direct Hugging Face packing (`kimi_pack_v6 --world-size 4`) + TP6 re-sharder** — pack directly from
  `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` safetensors in one streaming pass (`~855 MiB` peak RAM) emitting
  `rank{0..3}.kimi` (`134.64 GiB/rank`) + `tp4_boot_meta.bin` (`16.06 MiB`, `92/92` Pre+Post-WHT sign factoring),
  or re-shard zero-dequant from existing TP6 packs with `build/tp6_to_tp4_packer` (`< 64 MiB` peak RAM)
- **Nonuniform per-layer expert cache + split registered `io_uring` slabs (`512 + rem`)** — redistributes the exact
  same RAM slot budget across layers (`512..850` experts/layer, `0 B` extra RAM) to cut cold NVMe misses by `37–45%`
  while keeping every `IORING_REGISTER_BUFFERS` iovec `< 1 GiB`; paired with `IORING_REGISTER_FILES`, bounded userspace
  CQ polling, MDTS-aligned `k=1`/`k=2` striping, `bg-APST=7 ms` keepalive, and universal 64-prompt international hotset
  ([hotsets/tp4_hotset_universal.bin](hotsets/tp4_hotset_universal.bin))
- **Blackwell GB10 kernels at hardware ceiling (`0 B` register spills)** — `fc1_6c` (`225.7 GB/s`), specialized `nr<=2`
  1-OB `down_6k` (`234.0 GB/s` codes-only = `~98%` of GB10 stream peak), Direct-to-Wire RDMA staging epilogues for both
  lossless `Z2B` and `--turbo` `W4A8/W6A8` across 185 collective boundaries/step, native 24-head `AST_TIDE`/`AST_JET`/
  `AST_WEFT`/`TURBO_MLA_TC`, single-pass register-cached AttnRes (`M=7..48`), and row-sharded `SEC_EMBED` (`-1.64 GiB/rank`)
- **Fast cold & warm prefill** — `2×108` double-buffered async NVMe prefill scratch, hot-first cold-overlap
  superbatching, `256×128` 3-stage XOR-swizzled Blackwell GEMM, zero-alloc chunkwise WY KDA, 64-row `shared_k2`, and
  replicated prefill KV up to `16K` (`KIMI_TP4_LEGACY_CTX_CAP=16384`, configurable up to `36K`) delivering
  **`292.8 tok/s` cold 8K prefill** (`3.27×` over Stage 7b baseline) and **`3,288 tok/s` warm prefix-cache TTFT**
- **Opt-in `--turbo` mode (Profile 3 `HYBRID_TP4`)** — `281` `W4A8` + `188` `W6A8` dense decode tensors (`+798 MiB` RAM
  over Profile 2), BF16-wire `c_ms`, Residency-Aware Foveated-EDV (`C=1` + parallel `dim3(n_seg)` cross-stream union
  batched EDV for `C>=2`, exact root + 256 control-token guard), and adaptive Decode DynK
- **Full `v1.8.0` server stack** — standalone OpenAI-compatible `kimi-serve` strictly bound to `127.0.0.1:8199` on rank 0
  with streaming, reasoning, tool calls, continuous batching (`C=1..16`), opt-in L2 NVMe prefix cache
  (`--nvme-cache-dir`), and opt-in Weightless GLP runtime projection (`--glp`, [docs/glp.md](docs/glp.md))

---

## 🎛️ Modes & Context Presets

| | Default (Lossless) | `--turbo` (Opt-In) |
|---|---|---|
| **Precision & verification** | Full target verification, lossless `Z2B-MXFP8` dense decode (`+3.01 GiB/rank`), exact FP32 MoE AllReduce, native DSpark TP4 (`W6A8` draft-only) | Profile 3 `HYBRID_TP4` dense (`281` `W4A8` + `188` `W6A8`), BF16-wire `c_ms`, Residency-Aware Foveated-EDV (`U_max=28`, exact root + 256-token guard), parallel `C>=2` union EDV, adaptive DynK (`85–60%`) |
| **Exactness contract** | **100% lossless (`0`-ULP GPU `cudaGraph` parity, `2/2` identical `T=0` sentinels)** | Opt-in lossy approximations; see [docs/quality.md](docs/quality.md) |
| **`512K` Preset (default)** | `cap=665`, `pin=200`, `nonunif=1`, `524,288` KV/ctx (`3.20–4.09 GiB` free/Spark) | `cap=675`, `pin=200`, `nonunif=1`, `524,288` KV/ctx (`3.03–3.88 GiB` free/Spark) |
| **`1M` Preset (`--preset 1m`)** | `cap=635`, `pin=200`, `nonunif=1`, `1,048,576` KV/ctx | `cap=645`, `pin=200`, `nonunif=1`, `1,048,576` KV/ctx (`4.80–4.96 GiB` free/Spark) |
| **Verified `speedbench quick`** | **`22.6 tok/s` geomean** (`22.50` med, peak **`29.9`**), **`30/30` guard** | **`32.3 tok/s` geomean** (`32.21` med, peak **`45.7`**), **`30/30` guard** |

---

## 📊 Verified 4× DGX Spark Benchmarks (`b14fa90`)

Measured live on **4× NVIDIA DGX Spark** (`GB10 sm_121a`, Linux `6.17.0-1032-nvidia`, dual-rail 200G ConnectX-7 RoCE,
Samsung `MZALC4T0HBL1-00B07` NVMe, `524,288` KV/context, `tp4_hotset_universal.bin`, `T = 0`):

### Official `speedbench quick` (30 broad international prompts + 30-item quality guard + 2 sentinels)

| Metric | Default (Lossless) | `--turbo` (Profile 3) |
|---|---:|---:|
| **All categories (geomean [95% CI])** | **`22.6 tok/s`** `[21.4, 23.8]` | **`32.3 tok/s`** `[30.7, 34.1]` |
| **All categories (median)** | **`22.50 tok/s`** | **`32.21 tok/s`** |
| **Structured (geomean / peak)** | `25.5` / `29.0 tok/s` | **`38.0`** / **`40.5 tok/s`** |
| **Agentic (geomean / peak)** | **`26.5`** / **`29.9 tok/s`** | **`36.0`** / **`45.7 tok/s`** |
| **Code (geomean / peak)** | `22.7` / `24.3 tok/s` | **`33.7`** / **`38.8 tok/s`** |
| **Prose (geomean / peak)** | `21.8` / `26.2 tok/s` | **`30.7`** / **`34.4 tok/s`** |
| **Multilingual (geomean)** | `21.0 tok/s` | `29.2 tok/s` |
| **Longctx (geomean)** | `19.3 tok/s` | `28.4 tok/s` |
| **Median short TTFT** | **`1,768 ms`** | **`1,350 ms`** |
| **Median step time / tok/step** | `122.4 ms` / `2.765` | **`86.19 ms`** / `2.765` |
| **30-item quality guard** | **`30/30 PASS`** (`0` failed) | **`30/30 PASS`** (`0` failed) |
| **Sentinel determinism (`T=0`)** | **`2/2` identical text** | `0/2` (lossy draft/EDV) |
| **Boot to `/health_generate`** | **`28 s`** (`3.20–4.09 GiB` free/Spark) | **`25 s`** (`3.03–3.88 GiB` free/Spark) |

### Long-Context Prefill, Prefix Cache & Continuous Batching (`b14fa90`)

| Benchmark | Default (Lossless) | `--turbo` (Profile 3) |
|---|---:|---:|
| **8K Cold Prefill (`7.1K` tok)** | **`32.23 s` (`221.4 tok/s`)**, NIAH **PASS** | **`24.37 s` (`292.8 tok/s`)**, NIAH **PASS** (`3.27×` vs baseline) |
| **8K Warm Prefix-Cache (`7.1K` tok)** | **`2.78 s` (`2,570 tok/s`)**, NIAH **PASS** | **`2.17 s` (`3,288 tok/s`)**, NIAH **PASS** |
| **`C = 4` Concurrent Batching (aggregate)** | **`30.39 tok/s`** (`512` tok in `16.85 s`) | **`42.35 tok/s`** (`512` tok in `12.09 s`) |
| **`C = 8` Concurrent Batching (aggregate)** | — | **`49.31 tok/s`** (`1,024` tok in `20.77 s`) |
| **`1M` Context Preset (`--preset 1m`)** | Supported (`cap=635`, `1,048,576` KV/ctx) | Verified live (`22 s` boot, `4.80–4.96 GiB` free/Spark + `--nvme-cache-dir`) |

### Optimization Progression on 4× DGX Spark

| Milestone | Default Lossless (median) | `--turbo` (median) | Short TTFT (`--turbo`) | Cold 8K Prefill (`--turbo`) |
|---|---:|---:|---:|---:|
| Stage 4 — Eager target-only (`cap=630`) | `~8.9 tok/s` | — | `2,640 ms` | — |
| Stage 7a/7b — Initial `cudaGraph` + DSpark TP4 | `18.99 tok/s` | `25.48 tok/s` | `2,134 ms` | `89.5 tok/s` |
| Waves 2–6B (`136ddb1`, Profile 3 + R-EDV + `M=4096`) | — | `32.07 tok/s` | `1,621 ms` | `211.2 tok/s` |
| **Release `b14fa90` (Waves 7–10E + Astra 6.3 High fixes)** | **`22.50 tok/s` (`22.6` gm)** | **`32.21 tok/s` (`32.3` gm)** | **`1,350 ms`** | **`292.8 tok/s`** |

---

## 🚀 Quick Start

You need **4× NVIDIA DGX Spark** on an isolated dual-rail 200G ConnectX-7 RoCE fabric, Linux kernel **`6.17.0-*-nvidia`**
(held — avoid kernel `7.0.0-1019-nvidia` RoCE regression), `~140 GiB` free NVMe per node, CUDA `>= 13.0` (`sm_121a`),
`libibverbs-dev`, `ulimit -l unlimited`, and Rust `>= 1.88` on one build node. Full reproducible node setup:
[docs/running.md](docs/running.md).

### 1. Pack TP4 weights directly from Hugging Face (or re-shard from TP6)

```bash
# Path A (recommended): pack directly from HF safetensors (~855 MiB peak RAM)
./build/kimi_pack_v6 \
  --world-size 4 \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --out ~/models/kimi-pack-v6-tp4 \
  --boot-meta ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin

# Path B: zero-dequant bit-exact re-shard from existing TP6 packs (< 64 MiB peak RAM)
make packer
./build/tp6_to_tp4_packer \
  --in-prefix /path/to/tp6-packs/rank \
  --out-prefix ~/models/kimi-pack-v6-tp4/rank \
  --boot-meta ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin \
  --rank all
```

### 2. Build & deploy (`0` errors, `0 B` spills)

Follow [docs/running.md#3-build](docs/running.md#3-build) for the exact verified `KIMI_PREFILL_V7=0` + `EXTRA_CXXFLAGS`
command, then copy `libkimi_fast.so`, `kimi-serve`, and `hotsets/tp4_hotset_universal.bin` to `~/kimi-tp4-run/` on all
4 Sparks.

### 3. Launch and stop the 4-Spark cluster

Configure your 4 SSH hosts and isolated RoCE peer IPs in `~/kimi-tp4-cluster.conf` (defaults use RFC 5737 placeholders):

```bash
# Preview exact remote commands without touching any node
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --dry-run

# Default lossless mode + DSpark TP4 (512K context/KV, cap=665, pin=200)
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf

# Opt-in --turbo mode (512K context/KV, Profile 3 HYBRID_TP4, cap=675, pin=200)
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --turbo

# Full 1M context preset (1,048,576 KV/ctx) + optional L2 NVMe prefix cache
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --turbo --preset 1m --nvme-cache-dir ~/.cache/kimi-nvme

# Clean stop across all 4 Sparks
scripts/tp4_cluster_stop.sh --config ~/kimi-tp4-cluster.conf
```

Rank 0 binds strictly to `127.0.0.1:8199` (ranks `1..3` bind no HTTP port). Connect from a workstation over SSH port
forwarding (`ssh -L 8199:127.0.0.1:8199 node-0`) or private Tailscale.

---

## 📁 Repository Layout

- [`hotsets/tp4_hotset_universal.bin`](hotsets/tp4_hotset_universal.bin) — calibrated 64-prompt international hot-set (`165 KiB`)
- [`scripts/tp4_cluster_start.sh`](scripts/tp4_cluster_start.sh) / [`scripts/tp4_cluster_stop.sh`](scripts/tp4_cluster_stop.sh) — 4-node pre-flight, launch, watchdog, and clean stop (`512k`/`1m` presets, `--turbo`, `--nvme-cache-dir`)
- [`scripts/build_tp4_boot_meta.py`](scripts/build_tp4_boot_meta.py) — standalone bit-exact `tp4_boot_meta.bin` builder/verifier
- [`tools/tp6_to_tp4_packer.cpp`](tools/tp6_to_tp4_packer.cpp) — standalone C++20 zero-dequant TP6 → TP4 pack re-sharder
- [`tools/spark_nvme_bench.sh`](tools/spark_nvme_bench.sh) — read-only NVMe latency/bandwidth/APST diagnostic
- [`src/`](src/), [`kernels_v5/`](kernels_v5/), [`comm_v5/`](comm_v5/), [`pack_v6/`](pack_v6/), [`front/`](front/) — TP4 CUDA (`sm_121a`), `io_uring`, RDMA, packer, and Rust `kimi-serve` source
- [`docs/`](docs/) — [architecture](docs/architecture.md), [running](docs/running.md), [quality](docs/quality.md), [glp](docs/glp.md), and [CREDITS.md](CREDITS.md)
