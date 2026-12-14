# kimi-fast-tp4 ⚡

**Run Kimi-K3.1-Pro, a 2.8-trillion-parameter MoE model, on four NVIDIA DGX Sparks.
One stream reaches 22.6 tok/s lossless and 32.3 tok/s with `--turbo` on the 30-prompt quick benchmark.**

`kimi-fast-tp4` brings [`kimi-fast`](https://github.com/knapcio/kimi-fast) from six Sparks down to four, linked by 200G ConnectX-7 RoCE.
The model needs 477 GiB, which does not fit in four nodes' memory. So each Spark keeps its hot experts in RAM and streams the rest from local NVMe, inside the CUDA graph.

[Architecture](docs/architecture.md) · [Running it](docs/running.md) · [Quality](docs/quality.md) ·
[Weightless GLP](docs/glp.md) · [Credits](CREDITS.md)

## ✨ What you get

- **22.6 tok/s** geomean lossless, **32.3 tok/s** with `--turbo` (peaks of 29.9 and 45.7)
- **512K context** by default, **1M** with `--preset 1m`
- **49.3 tok/s** combined across 8 concurrent streams with `--turbo`
- Cold 8K prompts read at **292.8 tok/s**; cached prefixes at **3,288 tok/s** (`--turbo`)
- Hot experts stay in RAM; cold experts stream from NVMe while the GPU keeps computing
- Pack straight from Hugging Face in one pass, or re-shard existing TP6 packs
- Text-only OpenAI-compatible API: streaming, reasoning, tool calls, batching and optional Weightless GLP (`--glp`)

## 🎛️ Two modes

| | Default | `--turbo` |
|---|---|---|
| **What it does** | Runs the model as is | Stores dense weights in 4 and 6 bits, uses a BF16 all-reduce, adds expert and drafting shortcuts |
| **Verification** | Full target model | Opt-in approximations can change the output |
| **Speed, one stream** | 22.6 tok/s | 32.3 tok/s |

**Default** is lossless. The full model checks every draft token, and greedy output is identical from run to run.

**`--turbo`** is opt-in and lossy. Both modes passed the 30-question quality guard. See the [precision contract](docs/quality.md).

## 📊 Numbers

Measured on four DGX Sparks with [speedbench](https://github.com/knapcio/speedbench) `quick`, using 512K context and `T = 0`.

| | Default | `--turbo` |
|---|---:|---:|
| 30 short prompts, geomean tok/s | 22.6 | 32.3 |
| First token, median ms | 1,768 | 1,350 |
| 8K prompt, cold | 32.23 s | 24.37 s |
| 8K prompt, prefix cached | 2.78 s | 2.17 s |
| 4 streams, combined tok/s | 30.39 | 42.35 |
| 8 streams, combined tok/s | Unmeasured | 49.31 |
| Boot to ready, 512K preset | 28 s | 25 s |
| 1M preset | Supported, unmeasured | Verified, 22 s boot |
| 30-question quality guard | 30/30 | 30/30 |
| Identical `T = 0` sentinels | 2/2 | 0/2 |

Both 8K tests also passed a needle-in-a-haystack check.
Free memory per Spark at 512K was 3.0–4.1 GiB in both modes. With the 1M preset it was 4.8–5.0 GiB.

## 🚀 Quick start

You need 4× DGX Spark on an isolated dual-rail 200G RoCE network, and about 140 GiB of free NVMe per node.
Stay on Linux kernel `6.17.0-*-nvidia`, because `7.0.0-1019-nvidia` has a RoCE regression. You also need CUDA 13 (`sm_121a`), `libibverbs-dev` and Rust 1.88 or newer.
Full node setup is in [docs/running.md](docs/running.md).

**1. Pack the weights.** Pack them directly from Hugging Face:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5

./build/kimi_pack_v6 --world-size 4 \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --out ~/models/kimi-pack-v6-tp4 \
  --boot-meta ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin
```

If you already have TP6 packs, you can re-shard them instead:

```bash
make packer
./build/tp6_to_tp4_packer --rank all \
  --in-prefix /path/to/tp6-packs/rank \
  --out-prefix ~/models/kimi-pack-v6-tp4/rank \
  --boot-meta ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin
```

**2. Build.** Use the exact command in [docs/running.md](docs/running.md#3-build).
Then copy `libkimi_fast.so`, `kimi-serve` and `hotsets/tp4_hotset_universal.bin` to `~/kimi-tp4-run/` on all four Sparks.

**3. Launch.** Put your four SSH hosts and RoCE peer IPs in `~/kimi-tp4-cluster.conf`:

```bash
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --dry-run     # preview only
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf               # 512K, lossless
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --turbo       # 512K, turbo
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 1m   # 1M context
scripts/tp4_cluster_stop.sh  --config ~/kimi-tp4-cluster.conf               # stop all four
```

The API answers on `http://127.0.0.1:8199/v1/chat/completions` on rank 0 only. It has no built-in authentication.
Reach it through an SSH tunnel (`ssh -L 8199:127.0.0.1:8199 node-0`) or a private Tailscale network.

## 📁 Repo layout

- [`scripts/tp4_cluster_start.sh`](scripts/tp4_cluster_start.sh) / [`stop`](scripts/tp4_cluster_stop.sh) — preflight checks, launch, watchdog and clean stop
- [`tools/tp6_to_tp4_packer.cpp`](tools/tp6_to_tp4_packer.cpp) — re-shards TP6 packs to TP4 without dequantizing
- [`scripts/build_tp4_boot_meta.py`](scripts/build_tp4_boot_meta.py) — builds and verifies `tp4_boot_meta.bin`
- [`hotsets/tp4_hotset_universal.bin`](hotsets/tp4_hotset_universal.bin) — the calibrated set of hot experts
- [`tools/spark_nvme_bench.sh`](tools/spark_nvme_bench.sh) — read-only NVMe latency and bandwidth check
- [`src/`](src/), [`kernels_v5/`](kernels_v5/), [`comm_v5/`](comm_v5/), [`pack_v6/`](pack_v6/), [`front/`](front/) — engine, CUDA kernels, RDMA, packer and Rust server

## 🙏 Credits

This engine is a four-node port of [`kimi-fast`](https://github.com/knapcio/kimi-fast). It builds on **Kimi-K3.1-Pro** by Moonshot AI, the **`exlr8-k1p5`** checkpoint by Kindling AI & Tessera, the **DSpark** drafter by Inferact / Red Hat AI & **firecrab-io** (`@nakotobuse`), and the **Weightless** GLP format by Matt Suiche (`@msuiche`).
No model weights are distributed here. The full list is in [CREDITS.md](CREDITS.md).
