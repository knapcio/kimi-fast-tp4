# Running `kimi-fast-tp4` on 4× NVIDIA DGX Spark

The short version: **pack the weights to TP4, build the engine with the verified TP4 flags, start four ranks, and check `/health_generate`.** Sections 1 to 4 walk through that end-to-end. Everything from Section 5 onward is operational reference: GB10 memory budgeting, presets, runtime knobs, NVMe caching and tuning, network fabric verification, and troubleshooting.

1. [What you need](#1-what-you-need)
2. [Pack TP4 weights and metadata](#2-pack-tp4-weights-and-metadata)
3. [Build](#3-build)
4. [Launch](#4-launch)
5. [Memory budgeting on GB10](#5-memory-budgeting-on-gb10)
6. [Modes: default and `--turbo`](#6-modes-default-and---turbo)
7. [Optional: L2 NVMe prefix cache](#7-optional-l2-nvme-prefix-cache)
8. [Check and benchmark](#8-check-and-benchmark)
9. [NVMe hardware profile and tuning](#9-nvme-hardware-profile-and-tuning)
10. [Runtime environment variables](#10-runtime-environment-variables)
11. [Reference environment and network fabric](#11-reference-environment-and-network-fabric)
12. [Security, system settings, and troubleshooting](#12-security-system-settings-and-troubleshooting)

For how TP4 NVMe streaming, split slabs, native 24-head kernels, and `--turbo` work under the hood, see [architecture.md](architecture.md). For the lossless numerical contract and verification gates, see [quality.md](quality.md).

---

## 1. What you need

| Component | Requirement |
|---|---|
| **Hardware** | 4× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`, 128 GB unified LPDDR5x per node = 512 GB total) |
| **Network** | Dedicated, isolated dual-rail 200G ConnectX-7 RoCE fabric (`rocep1s0f0:3,roceP2p1s0f0:3`) over a RoCE switch (e.g. MikroTik CRS812 with 400G→2×200G breakout DACs), plus a separate management LAN or Tailscale |
| **Local NVMe** | `~140 GiB` free per node for runtime files (`rank{r}.kimi` `134.64 GiB` + `tp4_boot_meta.bin` `16.06 MiB` + `tp4_hotset_universal.bin` `165 KiB`). Add space on your packing node if downloading the source checkpoint (`~605 GB` model + `~5 GB` drafter), plus optional space if enabling `--nvme-cache-dir` |
| **Software (all 4 nodes)** | Linux kernel `6.17.0-*-nvidia` (verified `6.17.0-1032-nvidia`), CUDA Toolkit `>= 13.0` (`nvcc` with `sm_121a` support, cuBLAS), `g++` (C++17/C++20), `libibverbs-dev`, `rdma-core`, `ibverbs-utils`, `curl`, `setsid` (`util-linux`). **No `liburing-dev` package is required** — the engine calls raw `<linux/io_uring.h>` directly |
| **Build node only** | Rust `>= 1.88` (`cargo`, pinned in `front/Cargo.toml` for `kimi-serve`) |

You build on one ARM64 DGX Spark and copy `build/libkimi_fast.so`, `front/target/release/kimi-serve`, and `hotsets/tp4_hotset_universal.bin` to the other three nodes.

> **Do not upgrade to Linux kernel `7.0` yet.** DGX OS OTA `7.6.0` upgrades to kernel `7.0.0-1019-nvidia`, which severely regresses ConnectX-7 RoCE bandwidth (measured drop from `~185 Gb/s` to `~27 Gb/s` on two-rail `ib_write_bw`). Stay on **`6.17.0-*-nvidia`** (verified on `6.17.0-1032-nvidia`) and hold the kernel and NVIDIA open-module packages with `apt-mark hold` on all 4 nodes.

### Install system packages

Run on all 4 nodes. DGX OS installs CUDA under `/usr/local/cuda`, but `nvcc` is not on `PATH` by default:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git curl python3-venv \
  libibverbs-dev rdma-core ibverbs-utils perftest
export PATH=/usr/local/cuda/bin:$PATH   # add to ~/.bashrc
nvcc --version                          # release 13.0 or newer
```

On the **build node only**, install Rust `>= 1.88` per user via `rustup`:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
  sh -s -- -y --profile minimal --default-toolchain 1.100.0
. "$HOME/.cargo/env"
rustc --version && cargo --version
```

### Verify locked-memory and real-time limits

`kimi-fast-tp4` registers `~84–91 GiB` of `HOST_NUMA` VMM slabs via `IORING_REGISTER_BUFFERS` alongside `comm_v5` RDMA memory regions. **`ulimit -l` must be `unlimited`** on every node:

```bash
ulimit -l   # must report: unlimited
```

If your user account reports a finite limit (for example `64` or `8192`), add a limits file on all 4 nodes and start a new login session:

```bash
sudo tee /etc/security/limits.d/99-kimi-tp4.conf >/dev/null <<'EOF'
# Required for io_uring fixed-buffer and RDMA memory registration
* soft memlock unlimited
* hard memlock unlimited
# Optional: lets the comm_v5 proxy use SCHED_FIFO priority 50
* soft rtprio 99
* hard rtprio 99
EOF
```

*(You can also place the same lines in `/etc/security/limits.conf` and replace `*` with `<user>`.)*

---

## 2. Pack TP4 weights and metadata

`kimi-fast-tp4` boots exclusively from pre-packed TP4 rank shards (`rank{0..3}.kimi`, `134.64 GiB` each) paired with:

- **`tp4_boot_meta.bin` (`16.06 MiB`):** carries all `92/92` Pre+Post-WHT scale magnitudes and `4 KiB`/layer `KMOECS01` `SignTail` tables required for cold-streamed experts.
- **`tp4_hotset_universal.bin` (`165 KiB`):** calibrated cross-domain expert hot-set included in [`hotsets/tp4_hotset_universal.bin`](../hotsets/tp4_hotset_universal.bin).

Choose **Path A** if you are starting fresh from Hugging Face, or **Path B** if you already have TP6 `pack_v6` packs on disk.

### Path A: Pack directly from Hugging Face (recommended for new users)

Both upstream checkpoints are public and require no token. Install the Hugging Face CLI in a virtual environment:

```bash
python3 -m venv ~/.venvs/hf
~/.venvs/hf/bin/pip install "huggingface_hub==2.6.0"
export PATH="$HOME/.venvs/hf/bin:$PATH"
```

Download the target model and (optionally, recommended for speculative decoding) the DSpark drafter:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 \
  --revision 84b2e312cd722750104c1730ec89d468ef56760b \
  --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5

# Optional (recommended): DSpark drafter for lossless speculative decoding
hf download kindlingai/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --local-dir ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5
```

Verify the downloaded target checkpoint with `O_DIRECT` (avoids filling GB10 unified page cache):

```bash
cd ~/models/Kimi-K3.1-Pro-exlr8-k1p5 &&
[ "$(grep -c . SHA256SUMS)" -eq 753 ] &&
awk '{print $1, $2}' SHA256SUMS | xargs -P 6 -n 2 bash -o pipefail -c \
  'h=$(dd if="$1" iflag=direct bs=16M status=none | sha256sum | cut -c1-64) && [ "$h" = "$0" ] || { echo "FAIL $1"; exit 1; }' &&
echo "OK: all 753 SHA256SUMS entries match"
```

Build `build/kimi_pack_v6` in your engine checkout (see [Section 3](#3-build)) and pack all 4 TP4 ranks plus `tp4_boot_meta.bin` in a **single streaming pass** (`~855 MiB` peak RAM, bit-exact):

```bash
mkdir -p ~/models/kimi-pack-v6-tp4

build/kimi_pack_v6 \
  --world-size 4 \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --out ~/models/kimi-pack-v6-tp4 \
  --boot-meta ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin
```

If you also downloaded the DSpark drafter and want it bundled inside the pack files, add `--dspark ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`.

**Regenerating or verifying `tp4_boot_meta.bin` standalone:** if you ever need to rebuild or verify `tp4_boot_meta.bin` from an existing TP4 `rank{r}.kimi` without re-packing, use the zero-dependency Python helper [`scripts/build_tp4_boot_meta.py`](../scripts/build_tp4_boot_meta.py) (`~1–3 s`, `< 32 MiB` RAM):

```bash
python3 scripts/build_tp4_boot_meta.py \
  --pack ~/models/kimi-pack-v6-tp4/rank0.kimi \
  --out  ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin

python3 scripts/build_tp4_boot_meta.py \
  --pack   ~/models/kimi-pack-v6-tp4/rank0.kimi \
  --verify ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin
```

### Path B: Zero-dequant re-shard from existing TP6 packs

If you already have 6 TP6 `pack_v6` files (`rank0.kimi`..`rank5.kimi`, either full `layout=4` or `CompactExpertScales` `layout=6`), build the standalone C++20 re-sharder in this repository:

```bash
make packer   # builds build/tp6_to_tp4_packer
```

Validate all 6 source manifests in `< 1 s` before writing any output:

```bash
./build/tp6_to_tp4_packer \
  --in-prefix /path/to/tp6-packs/rank \
  --dry-run-manifest
```

Stream-reshard bit-exact to 4 uniform TP4 packs (`134.639 GiB` each) and emit `tp4_boot_meta.bin` with `< 64 MiB` peak RAM and incremental XXH64 verification:

```bash
mkdir -p ~/models/kimi-pack-v6-tp4

./build/tp6_to_tp4_packer \
  --in-prefix /path/to/tp6-packs/rank \
  --out-prefix ~/models/kimi-pack-v6-tp4/rank \
  --boot-meta ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin \
  --rank all
```

### Node file layout

Place each rank's files in the same paths across all 4 Sparks (`node-0`..`node-3`):

| File / Directory | Required on | Purpose |
|---|---|---|
| `~/models/kimi-pack-v6-tp4/rank${r}.kimi` | Node `r` (`0..3`) | Rank `r`'s `134.64 GiB` TP4 weight shard (`O_DIRECT` + `io_uring`) |
| `~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin` | All 4 nodes | `16.06 MiB` Pre+Post-WHT scale magnitudes + `92/92` `SignTail` tables |
| `~/kimi-tp4-run/tp4_hotset_universal.bin` | All 4 nodes | `165 KiB` calibrated cross-domain expert hot-set (from `hotsets/tp4_hotset_universal.bin`) |
| `~/models/Kimi-K3.1-Pro-exlr8-k1p5` | All 4 nodes | Tokenizer and `config.json` required by `kimi-serve` (weights need not stay on disk once packed) |
| `~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5` | All 4 nodes | DSpark TP4 draft checkpoint (omit only when launching with `--no-draft`) |

> The C++ engine does **not** expand `~` inside environment variables such as `KIMI_FAST_PACK_DIR` or `KIMI_TP4_HOTSET_PATH`. Always pass absolute paths (`/home/<user>/...`) when launching manually. `scripts/tp4_cluster_start.sh` expands `~/` automatically on every remote node.

---

## 3. Build

### Offline packer, simulator, and unit test suite (macOS or Linux)

In the `kimi-fast-tp4` repository:

```bash
make all                         # builds build/tp6_to_tp4_packer + runs Python & C++20 ASan/UBSan tests
make USE_LIBURING=1 test-cpp     # optional on Linux if liburing-dev is installed
```

### Live TP4 CUDA engine (`libkimi_fast.so`), packer (`kimi_pack_v6`), and server (`kimi-serve`)

On one ARM64 DGX Spark inside the TP4 engine source checkout, clean any stale objects from a previous TP6 build and compile `build/libkimi_fast.so` with `KIMI_PREFILL_V7=0` and the exact verified final TP4 `EXTRA_CXXFLAGS` profile (`0` errors, `0` warnings, `0 B` register spills on `sm_121a`):

```bash
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH

make -j"$(nproc)" KIMI_PREFILL_V7=0 \
  EXTRA_CXXFLAGS="-DKIMI_TP4=1 -DKIMI_VISION=0 -DKIMI_WEIGHTLESS=0 \
  -DKIMI_MOE_DOWN_PIPELINED=0 -DKIMI_MOE_DOWN_Q1417=0 \
  -DKIMI_TURBO_MLA_TC=1 -DKIMI_TURBO_FC1_BTAB=0 \
  -DKIMI_TURBO_PREFILL_DYNK=0 -DKIMI_TURBO_PREFILL_FP8=0 \
  -DKIMI_TURBO_KDA_FP16=0 -DKIMI_AST_GLINT=0 -DKIMI_AST_DEC_SLAB=0 \
  -DKIMI_B18_SLAB=0 -DKIMI_B18_PREFILL=0 -DKIMI_PREFILL_SUPERCHUNK=0 \
  -DKIMI_L2_PF_WIDE=1 -DKIMI_MLA_RANK_PARTIAL_LSE=1 \
  -DKIMI_AST_TIDE=1 -DKIMI_AST_JET=1 -DKIMI_AST_WEFT=1 \
  -DKIMI_TURBO_PROFILE=2 -DKIMI_TURBO_CMS_WIDE=1 \
  -DKIMI_TURBO_DSA_TC=1 -DKIMI_TURBO_BATCH_EDV=1 \
  -DKIMI_TURBO_DECODE_DYNK=1 -DKIMI_TURBO_EDV_SPECIAL_GUARD=1 \
  -DKIMI_MLA_SMEM_PITCH17=1 -DKIMI_MLA_KEY_TILES=1 \
  -DKIMI_DSA_KEY_REGS=1 -DKIMI_DSA_SCORE_TREE=1 \
  -DKIMI_KDA_DECODE_OPT=1 -DKIMI_C1_RESIDUAL_FUSED=1 \
  -DKIMI_C1_SHORT_UNFUSED=1 -DKIMI_STATIC_ROW_FUSE=1 \
  -DKIMI_WIDE_DECODE_FAST=1 -DKIMI_ROOT_MARKOV=1 \
  -DKIMI_AST_SIFT=1 -DKIMI_AST_ALIAS_CAP=2048 \
  -DKIMI_B18_POLICY=3 -DKIMI_B18_C4=1 \
  -DKIMI_DSPARK_CTX_WITH_TIP=1 -DKIMI_HORIZON_CONF_FLOOR=1 \
  -DKIMI_BATCH_DRAFT_TRIM=1 -DKIMI_LONE_DECODER_FAST_PATH=1 \
  -DKIMI_BATCH_SAM_SKELETON_FLOOR=1" \
  build/libkimi_fast.so
```

Build the direct Hugging Face TP4 packer (`build/kimi_pack_v6`) and the standalone Rust OpenAI frontend (`front/target/release/kimi-serve`):

```bash
# Direct Hugging Face TP4 packer (used in Section 2 Path A)
make -j"$(nproc)" build/kimi_pack_v6

# Standalone Rust OpenAI HTTP/SSE server (requires Rust >= 1.88)
(cd front && cargo build --release --locked)

# Optional: Rust unit and mock-FFI integration tests
(cd front && cargo test --locked)
```

Key notes on the verified TP4 build profile:
- `KIMI_PREFILL_V7=0`, `KIMI_MOE_DOWN_PIPELINED=0`, `KIMI_MOE_DOWN_Q1417=0`: TP4 runs its native 6-block MoE prefill (`2×108` double-buffered async scratch, `256×128` 3-stage Blackwell GEMM, zero-alloc Chunkwise WY KDA) and `fc1_6c` / `nr<=2` Down decode kernels rather than TP6's 4-block pipelines.
- `KIMI_TURBO_MLA_TC=1`, `KIMI_AST_TIDE=1`, `KIMI_AST_JET=1`, `KIMI_AST_WEFT=1`, `KIMI_L2_PF_WIDE=1`, `KIMI_MLA_RANK_PARTIAL_LSE=1`: native 24-head TP4 attention, dense GEMV, and partial-LSE staging (`-435 MiB/Spark`).
- `KIMI_TURBO_PROFILE=2` sets the compile-time fallback default; at runtime, `KIMI_TP4_TURBO_PROFILE=3` selects TP4's Profile 3 `HYBRID_TP4` when `--turbo` is passed. All `--turbo` switches remain dormant in Default (lossless) mode.

### Distribute identical binaries to all 4 nodes

Every rank must run the exact same `libkimi_fast.so`, `kimi-serve`, and hot-set file; `scripts/tp4_cluster_start.sh` and the startup digest reject any mismatch:

```bash
for h in node-0 node-1 node-2 node-3; do
  ssh "$h" mkdir -p ~/kimi-tp4-run
  scp build/libkimi_fast.so front/target/release/kimi-serve hotsets/tp4_hotset_universal.bin "$h":~/kimi-tp4-run/
done

for h in node-0 node-1 node-2 node-3; do
  ssh "$h" 'sha256sum ~/kimi-tp4-run/libkimi_fast.so ~/kimi-tp4-run/kimi-serve ~/kimi-tp4-run/tp4_hotset_universal.bin'
done
```

---

## 4. Launch

Before launching, confirm every node is idle (`MemAvailable >= 100 GiB`, no active large file downloads or copies). See [Section 5](#5-memory-budgeting-on-gb10).

### Scripted start and stop (recommended)

[`scripts/tp4_cluster_start.sh`](../scripts/tp4_cluster_start.sh) and [`scripts/tp4_cluster_stop.sh`](../scripts/tp4_cluster_stop.sh) pre-flight all 4 nodes (SHA-256 parity across `kimi-serve` and `libkimi_fast.so`, presence of `rank{0..3}.kimi`, `tp4_boot_meta.bin`, and `tp4_hotset_universal.bin`, `MemAvailable >= 100 GiB`), launch all 4 ranks detached with a per-node `1,500 MiB` `MemAvailable` watchdog, bind rank 0 strictly to `127.0.0.1:8199`, and wait for `/health_generate` to return HTTP `200`.

Create a cluster config file (the built-in defaults use RFC 5737 documentation placeholders):

```bash
cat > ~/kimi-tp4-cluster.conf <<'CONF'
TP4_HOSTS="node-0 node-1 node-2 node-3"
TP4_PEERS="198.51.100.1:29500,198.51.100.2:29500,198.51.100.3:29500,198.51.100.4:29500"
TP4_VERBS="rocep1s0f0:3,roceP2p1s0f0:3"
TP4_SERVE_BIN="~/kimi-tp4-run/kimi-serve"
TP4_LIB="~/kimi-tp4-run/libkimi_fast.so"
TP4_MODEL_DIR="~/models/Kimi-K3.1-Pro-exlr8-k1p5"
TP4_DRAFT_DIR="~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5"
TP4_PACK_DIR="~/models/kimi-pack-v6-tp4"
TP4_HOTSET="~/kimi-tp4-run/tp4_hotset_universal.bin"
# Optional: enable L2 NVMe prefix cache on all 4 nodes
# TP4_NVME_CACHE_DIR="/var/cache/kimi-nvme"
# TP4_NVME_CACHE_MAX_GIB=200
# Optional: pass extra runtime environment variables (array syntax, --config only)
# TP4_ENV=(KIMI_FAST_TIMING=1)
CONF
```

Launch with either context preset (`--preset 512k` default or `--preset 1m`) and either precision mode (Default Lossless or opt-in `--turbo` Profile 3 `HYBRID_TP4`):

```bash
# 1. Dry-run preview: validate settings and print all 4 remote commands without running SSH
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --dry-run

# 2. Default Lossless + DSpark TP4 — 512K preset (default: cap=665, pin=200, kv=524288, ctx=524288)
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 512k

# 3. Opt-in --turbo (Profile 3 HYBRID_TP4) + DSpark TP4 — 512K preset (cap=675, pin=200, kv=524288, ctx=524288)
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 512k --turbo

# 4. Default Lossless + DSpark TP4 — 1M context preset (cap=635, pin=200, kv=1048576, ctx=1048576)
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 1m

# 5. Opt-in --turbo (Profile 3 HYBRID_TP4) + DSpark TP4 — 1M context preset (cap=645, pin=200, kv=1048576, ctx=1048576)
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 1m --turbo

# 6. Enable opt-in L2 NVMe prefix cache alongside any preset/mode
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 512k \
  --nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200

# 7. Target-only lossless (--no-draft: disables DSpark TP4)
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 512k --no-draft

# 8. Clean stop across all 4 nodes (SIGTERM -> 10 s grace -> SIGKILL, PID-verified)
scripts/tp4_cluster_stop.sh --config ~/kimi-tp4-cluster.conf
```

### Capturing a custom workload hot-set (`KIMI_TP4_DUMP_HOTSET`)

[`hotsets/tp4_hotset_universal.bin`](../hotsets/tp4_hotset_universal.bin) is calibrated across mixed prose, code, math, and tool-use workloads. To capture a hot-set tuned to your own workload, set `KIMI_TP4_DUMP_HOTSET` in `TP4_ENV` on a calibration run, then copy the resulting file to **all 4 nodes** (so every rank shares the exact same startup digest) and point `TP4_HOTSET` at it:

```bash
# In ~/kimi-tp4-cluster.conf during a calibration session:
# TP4_ENV=(KIMI_TP4_DUMP_HOTSET=/home/<user>/kimi-tp4-run/tp4_hotset_custom.bin)

# After running representative traffic and stopping the cluster, sync rank 0's dump to all 4 nodes:
scp node-0:~/kimi-tp4-run/tp4_hotset_custom.bin /tmp/tp4_hotset_custom.bin
for h in node-0 node-1 node-2 node-3; do
  scp /tmp/tp4_hotset_custom.bin "$h":~/kimi-tp4-run/tp4_hotset_custom.bin
done
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --hotset ~/kimi-tp4-run/tp4_hotset_custom.bin
```

### Manual launch (all 4 ranks)

Ranks `1..3` are followers and bind **no HTTP port**. Rank `0` serves the HTTP/SSE API strictly on `127.0.0.1:8199`. Pass absolute paths (do not use `~` inside `KIMI_*` environment variables).

**Default Lossless + DSpark TP4 (`512K` preset: `cap=665`, `pin=200`):**

```bash
PEERS="198.51.100.1:29500,198.51.100.2:29500,198.51.100.3:29500,198.51.100.4:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"
RANK=0   # 0..3; pass --host 127.0.0.1 --port 8199 on rank 0 ONLY

LD_LIBRARY_PATH="/home/<user>/kimi-tp4-run:/usr/local/cuda/lib64" \
KIMI_FAST_PACK_DIR="/home/<user>/models/kimi-pack-v6-tp4" \
KIMI_TP4_RESIDENT_CAP=665 \
KIMI_TP4_PIN_HOT=200 \
KIMI_TP4_NONUNIFORM_CAPS=1 \
KIMI_TP4_HOTSET_PATH="/home/<user>/kimi-tp4-run/tp4_hotset_universal.bin" \
KIMI_FAST_PF_V5_CHUNK_M=4096 \
KIMI_FAST_Z2B_DENSE=1 \
KIMI_FAST_Z2B_DENSE_MIN_FREE_MIB=1024 \
/home/<user>/kimi-tp4-run/kimi-serve \
  --model /home/<user>/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft /home/<user>/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --tree-budget 10 --spec-len 6 \
  --lib /home/<user>/kimi-tp4-run/libkimi_fast.so \
  --rank "$RANK" --peers "$PEERS" --verbs "$VERBS" \
  --kv-cache-tokens 524288 --max-model-len 524288 \
  --host 127.0.0.1 --port 8199
```

**Opt-in `--turbo` (Profile 3 `HYBRID_TP4`) + DSpark TP4 (`512K` preset: `cap=675`, `pin=200`):**

```bash
PEERS="198.51.100.1:29500,198.51.100.2:29500,198.51.100.3:29500,198.51.100.4:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"
RANK=0   # 0..3; pass --host 127.0.0.1 --port 8199 on rank 0 ONLY

LD_LIBRARY_PATH="/home/<user>/kimi-tp4-run:/usr/local/cuda/lib64" \
KIMI_FAST_PACK_DIR="/home/<user>/models/kimi-pack-v6-tp4" \
KIMI_TP4_RESIDENT_CAP=675 \
KIMI_TP4_PIN_HOT=200 \
KIMI_TP4_NONUNIFORM_CAPS=1 \
KIMI_TP4_TURBO_PROFILE=3 \
KIMI_TP4_HOTSET_PATH="/home/<user>/kimi-tp4-run/tp4_hotset_universal.bin" \
KIMI_FAST_PF_V5_CHUNK_M=4096 \
/home/<user>/kimi-tp4-run/kimi-serve \
  --model /home/<user>/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft /home/<user>/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --tree-budget 10 --spec-len 6 \
  --lib /home/<user>/kimi-tp4-run/libkimi_fast.so \
  --rank "$RANK" --peers "$PEERS" --verbs "$VERBS" \
  --kv-cache-tokens 524288 --max-model-len 524288 \
  --turbo \
  --host 127.0.0.1 --port 8199
```

For the **`1M` preset** in manual launches, change `--kv-cache-tokens 1048576 --max-model-len 1048576` and adjust `KIMI_TP4_RESIDENT_CAP` / `KIMI_TP4_PIN_HOT` to `635 / 200` (Default Lossless) or `645 / 200` (`--turbo`). Omit `--draft --tree-budget 10 --spec-len 6` to run target-only (`--no-draft`), add `--nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200` on all 4 ranks for L2 NVMe prefix caching, or pass `--glp <file> --glp-base <org/name> --glp-alpha <float>` on all 4 ranks for opt-in Weightless GLP projection ([docs/glp.md](glp.md)).

---

## 5. Memory budgeting on GB10

On NVIDIA GB10 (`121.69 GiB` usable `MemTotal`), the Linux page cache and GPU allocations share one unified LPDDR5x memory pool. Never start the cluster while large downloads, `scp`, or `rsync` jobs are running, and keep the per-node `1,500 MiB` `MemAvailable` watchdog enabled.

### Exact KV and reclamation math

- **4-way sharded exact BF16 KV pool:** **`8.25 KiB/token/Spark`** (MLA KV + DSA keys + certified bounds across 4 uniform ranks):
  - **`512K` (`524,288` tokens):** **`4.13 GiB/Spark`**
  - **`1M` (`1,048,576` tokens):** **`8.25 GiB/Spark`**
- **Lossless memory reclamations built into TP4:**
  - Row-sharded `SEC_EMBED`: **`-1.64 GiB/Spark`**
  - Uniform sharded DSpark `w_fc` head compaction + MXFP8 layer release: **`-512 MiB/Spark`**
  - `MLA_RANK_PARTIAL_LSE`: **`-435 MiB/Spark`**
  - Lossless Z2B-MXFP8 dense decode weights (Default mode): **`~3.0 GiB/Spark`** reclaimed at boot
- **Opt-in `--turbo` Profile 3 (`HYBRID_TP4`):** saves an additional **`+798 MiB/Spark`** over Profile 2 `HYBRID`, allowing `+10` higher average resident experts per layer at the same context preset.
- **Split Registered Slabs (`512 + rem`):** each MoE layer's VMM buffer is split into a `512`-expert primary slab (`760 MiB`) plus a remainder slab so every `IORING_REGISTER_BUFFERS` iovec stays strictly `< 1 GiB`. This removes the legacy `689`-expert single-slab ceiling (allowing per-layer caps all the way up to `896`) and enables calibrated 92-layer nonuniform capacities (`KIMI_TP4_NONUNIFORM_CAPS=1`).

### Verified presets

| Preset & Mode | `KV Pool / Max Context` | `KV RAM / Spark` | Avg `CAP / PIN` | Nonuniform Caps | Dense Weights | Verified Headroom |
|---|---|---:|---:|---|---|---|
| **`--preset 512k` Default (Lossless)** | `524,288` / `524,288` | `4.13 GiB` | `665 / 200` | On (`1`) | Lossless Z2B-MXFP8 | **`3.20–4.09 GiB`** free `MemAvailable` verified |
| **`--preset 512k` `--turbo` (Profile 3)** | `524,288` / `524,288` | `4.13 GiB` | `675 / 200` | On (`1`) | Profile 3 `HYBRID_TP4` | **`3.03–3.88 GiB`** free `MemAvailable` verified |
| **`--preset 1m` Default (Lossless)** | `1,048,576` / `1,048,576` | `8.25 GiB` | `635 / 200` | On (`1`) | Lossless Z2B-MXFP8 | Headroom for `1M` KV + `16K` prefill |
| **`--preset 1m` `--turbo` (Profile 3)** | `1,048,576` / `1,048,576` | `8.25 GiB` | `645 / 200` | On (`1`) | Profile 3 `HYBRID_TP4` | **`4.80–4.96 GiB`** free `MemAvailable` verified |

**Why both modes default to `pin = 200` with `KIMI_TP4_NONUNIFORM_CAPS=1`:**
- Calibrated 92-layer nonuniform capacities (`512..850` experts/layer) paired with `pin = 200` keep the top-200 universal backbone experts pinned per layer while leaving `312–650` dynamic LRU slots per layer to adapt to each prompt domain, codebase, and language. Always keep `pin <= min_layer_cap - 32` so active batches retain dynamic LRU headroom.

---

## 6. Modes: default and `--turbo`

| Feature | Default (Lossless) | `--turbo` (Opt-In, Profile 3 `HYBRID_TP4`) |
|---|---|---|
| **Precision contract** | Lossless (`0`-ULP vs MXFP8, `0`-ULP in-graph NVMe streaming vs all-RAM TP4, exact `T=0` DSpark parity) | Lossy dense decode weights, BF16-wire `c_ms`, Residency-Aware Foveated-EDV + adaptive Decode DynK on draft rows |
| **Dense decode weights** | Z2B-MXFP8 (lossless, re-encoded at boot) | Profile 3 `HYBRID_TP4` (`W4A8` / `W6A8`, `+798 MiB` free RAM over Profile 2) |
| **MoE AllReduce (`c_ms`)** | Exact FP32 on wire, rank `0..3` order | BF16 on wire, FP32 summed in rank `0..3` order (`KIMI_TURBO_CMS_WIDE=1`) |
| **MoE in speculative verify** | Full top-16 per row | Residency-Aware Foveated-EDV (`C=1` + parallel `dim3(n_seg)` union batched EDV for `C>=2`) + adaptive Decode DynK (`85–60%`), exact root row `0` + `256`-token control guard |
| **Attention** | Exact native 24-head kernels (`AST_TIDE`) | BF16 tensor-core MLA (`TURBO_MLA_TC=1`) + tensor-core DSA scoring (`TURBO_DSA_TC=1`) |
| **Pack files** | Same `rank{0..3}.kimi` + `tp4_boot_meta.bin` | Same `rank{0..3}.kimi` + `tp4_boot_meta.bin` (converted on GPU at boot, no repack) |

**All-or-none cluster rule:** pass `--turbo` (and the exact same `KIMI_TP4_TURBO_PROFILE`, `KIMI_TP4_RESIDENT_CAP`, `KIMI_TP4_PIN_HOT`, `KIMI_TP4_NONUNIFORM_CAPS`, and `KIMI_TP4_HOTSET_PATH`) on **all 4 ranks**. The startup digest fails closed on any cross-rank mismatch. Run your own domain quality gate before deploying `--turbo` in production.

---

## 7. Optional: L2 NVMe prefix cache

The per-node L2 NVMe prefix cache (`nvme_cache_v8`) persists 256-token prefix blocks across restarts and KV evictions. It is **disabled by default** — zero directories or files are created unless you pass `--nvme-cache-dir` (or set `KIMI_FAST_NVME_CACHE_DIR` on all 4 ranks).

```bash
# Via scripts/tp4_cluster_start.sh:
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf \
  --nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200

# Or on all 4 manual kimi-serve commands:
#   --nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200
```

**Privacy and permissions:**
- Directories are created with mode `0700` and block files with mode `0600`.
- **Block headers store raw prompt token IDs** alongside BF16 MLA KV pages and FP32 KDA recurrent checkpoints in a shared per-node namespace. Restrict OS user access and do not share a cache directory across untrusted tenants.

**Retention defaults:**

| Setting | Default | Override |
|---|---|---|
| Per-node disk budget | `200 GiB` | `--nvme-cache-max-gib` / `KIMI_FAST_NVME_CACHE_MAX_GIB` |
| Minimum free disk left | `150 GiB` | `KIMI_FAST_NVME_MIN_FREE_GIB` |
| Idle lifetime | `72 h` | `KIMI_FAST_NVME_TTL_HOURS` |
| Hard maximum age | `30 d` | `KIMI_FAST_NVME_MAX_AGE_DAYS` |

**Purging:** cache keys include the runtime fingerprint, rank, and model path. **Always purge the directory (`rm -rf /var/cache/kimi-nvme/*`)** if you replace weights in place at the same path or want to wipe stored prompt history.

---

## 8. Check and benchmark

### Verify the live cluster

Run on `node-0` (or locally through `ssh -L 8199:127.0.0.1:8199 node-0`):

```bash
curl -s http://127.0.0.1:8199/health
curl -s "http://127.0.0.1:8199/health_generate?timeout_ms=10000"
curl -s http://127.0.0.1:8199/v1/models
curl -s http://127.0.0.1:8199/metrics | grep -E 'spec_decode|prefix_cache|kv_cache'
```

- `/health` confirms the engine handle initialized and is not latched unhealthy.
- `/health_generate` executes a real 1-token greedy generation across all 4 ranks and returns HTTP `200` (`{"status":"ok",...}`) or `503` on failure or stall.

### Benchmarks with `speedbench`

Use [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `0.3.0` (Python 3 standard library only, pinned to commit `e95a638`):

```bash
git clone https://github.com/knapcio/speedbench.git ~/speedbench
git -C ~/speedbench checkout e95a638b5f92d26cc0724e7941abb8053cde3e20

# Quick 30-prompt screen + 2 sentinels + 30-item quality guard:
PYTHONPATH=~/speedbench python3 -m speedbench run --url http://127.0.0.1:8199 --mode quick --metrics --quality-guard

# Full 73-prompt evaluation:
PYTHONPATH=~/speedbench python3 -m speedbench run --url http://127.0.0.1:8199 --mode full --metrics

# Continuous batching concurrency sweep (C = 1, 2, 4, 8):
PYTHONPATH=~/speedbench python3 -m speedbench load --url http://127.0.0.1:8199 --conc 1,2,4,8 --metrics

# Long-context cold & prefix-cached evaluation (4K -> 128K):
PYTHONPATH=~/speedbench python3 -m speedbench longctx --url http://127.0.0.1:8199 --contexts 4k,8k,16k,32k,64k,128k --reps 1 --metrics
```

---

## 9. NVMe hardware profile and tuning

Measure each Spark's local NVMe latency and queue settings with the read-only raw `io_uring` benchmark before your first run:

```bash
./tools/spark_nvme_bench.sh ~/models/kimi-pack-v6-tp4/rank0.kimi 15
```

Verified stock DGX OS (`6.17.0-1032-nvidia`) parameters on Samsung `MZALC4T0HBL1-00B07`:

- `queue/scheduler = [none]`, `queue/nr_requests = 1023`, `ulimit -l = unlimited`.
- `queue/max_hw_sectors_kb = 128`, `queue/max_segments = 33` — the `RawUring` engine automatically registers fixed files (`IORING_REGISTER_FILES`) and split fixed buffers (`IORING_REGISTER_BUFFERS`), uses MDTS-aligned `12 × 128 KiB` `READ_FIXED` stripes for low-cardinality misses (`k = 1, 2`, measuring `323–474 µs` for `k = 1`) and `1 × 1,520 KiB` `READ_FIXED` for larger batches (`9.0–9.7 GB/s` random at `k = 8`; `13.0–13.3 GB/s` sequential).
- `power/control = auto` — stock drives drop into Stage-1 (`875–1,284 µs` after `25 ms` idle) and Stage-2 (`10.0–10.4 ms` after `120 ms` idle) APST sleep. The engine's built-in **`bg-APST = 7 ms`** keepalive thread holds every drive in active state PS0 automatically with no kernel boot-arg changes required.

Full per-node calibration data: [results/spark_nvme_measured_20261214.md](../results/spark_nvme_measured_20261214.md).

---

## 10. Runtime environment variables

Set engine environment variables identically across all 4 ranks (all cluster-wide numerical and residency settings are verified by the startup digest).

| Variable | Default | Effect |
|---|---|---|
| `KIMI_TP4_RESIDENT_CAP` | Preset (`665`/`675` @ `512K`, `635`/`645` @ `1M`) | Average resident MoE experts per layer (`256..896`) across split registered VMM slabs (`512 + rem`). |
| `KIMI_TP4_PIN_HOT` | `200` (lossless) / `~85%` (`--turbo`) | Number of pinned hot-set experts per layer (`0..cap - 32`); remaining slots form the dynamic lockstep LRU pool. |
| `KIMI_TP4_NONUNIFORM_CAPS` | `1` | Enables calibrated 92-layer nonuniform expert capacities (backed by `512 + rem` split slabs). Set `0` for uniform per-layer caps. |
| `KIMI_TP4_HOTSET_PATH` | Unset (script sets `tp4_hotset_universal.bin`) | Absolute path to a `KTP4HOT1` expert hot-set file (all 4 ranks must use identical contents). |
| `KIMI_TP4_TURBO_PROFILE` | `3` (script) / compile default `2` | Dense weight profile under `--turbo`: `0` = all W4, `1` = all W6, `2` = Profile 2 HYBRID, **`3` = Profile 3 `HYBRID_TP4`** (`+798 MiB` free RAM over Profile 2). |
| `KIMI_TP4_EDV_MAX_U` | Engine default (`--turbo` only) | Target unique-expert cap per MoE layer for Residency-Aware Foveated-EDV on draft rows (root row `0` and guarded control tokens remain exact top-16). |
| `KIMI_TP4_EDV_DRAFT_HOT_ONLY` | `0` (`--turbo` only) | Set to `1` to restrict non-guarded `--turbo` draft rows exclusively to RAM-resident experts (eliminates draft-induced cold NVMe misses at the cost of stronger draft filtering). |
| `KIMI_TP4_LEGACY_CTX_CAP` | `0` | Opt-in fallback (`1`) to legacy shorter context-length clamping if validating against older TP4 configs; leave `0` for full `512K` / `1M` presets. |
| `KIMI_FAST_PF_V5_CHUNK_M` | `4096` (script) | Prefill chunk size in rows (`256..4096`) for the TP4 prefill pipeline. |
| `KIMI_TP4_DUMP_HOTSET` | Unset (off) | Absolute output path to periodically dump observed expert frequency rankings into a `KTP4HOT1` file for custom workload calibration. |
| `KIMI_TP4_LOOKAHEAD` | `0` (off) | Experimental cross-layer speculative NVMe prefetch depth into probation slots (`0` disables). |
| `KIMI_FAST_NVME_MIN_FREE_GIB` | `150` | Minimum free disk space (`GiB`) the opt-in L2 NVMe prefix cache (`--nvme-cache-dir`) preserves on each node before evicting/skipping writes. |
| `KIMI_FAST_PACK_DIR` | Required on TP4 | Absolute path to the directory holding `rank{r}.kimi` and `tp4_boot_meta.bin`. |
| `KIMI_FAST_Z2B_DENSE` | `1` (lossless script) | Enables boot-time lossless Z2B-MXFP8 dense decode re-encoding (`~3.0 GiB/Spark` reclaimed). Ignored under `--turbo`. |

---

## 11. Reference environment and network fabric

### Reference software stack

| Component | Verified version (all 4 nodes) | Check with |
|---|---|---|
| **DGX OS / Ubuntu** | DGX OS `7.5.0` / Ubuntu `24.04` LTS | `cat /etc/dgx-release /etc/os-release` |
| **Linux kernel** | `6.17.0-1032-nvidia` (held via `apt-mark hold`) | `uname -r`, `apt-mark showhold` |
| **NVIDIA driver** | `595.91.07` open kernel modules (held) | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| **CUDA Toolkit** | `13.0.88` (`sm_121a`) | `/usr/local/cuda/bin/nvcc --version` |
| **GCC / Make** | `13.3.0` / GNU Make `4.3` | `g++ --version`, `make --version` |
| **RDMA userspace** | `rdma-core` / `libibverbs` `50.0-2ubuntu0.2` | `dpkg -l \| grep -iE 'rdma\|ibverbs'` |
| **ConnectX-7 firmware** | `28.45.4028` | `cat /sys/class/infiniband/rocep1s0f0/fw_ver` |
| **Rust (build node)** | `1.100.0` stable (`>= 1.88` required) | `rustc --version` |

### Linux kernel `7.0` RoCE regression

DGX OS OTA `7.6.0` upgrades nodes to `7.0.0-1019-nvidia`. Measured two-rail `ib_write_bw` on the exact same DGX Spark pair:

| Kernel | Two-rail `ib_write_bw` |
|---|---|
| `7.0.0-1019-nvidia` | `13.48 + 13.34 = ~27 Gb/s` (NVIDIA Sync network test timed out) |
| `6.17.0-1032-nvidia` | `92.56 + 92.56 = 185.1 Gb/s` |

Hold your `6.17.0-*-nvidia` kernel and matching `linux-modules-nvidia-*-open-6.17.0-*-nvidia` packages, and re-run `ib_write_bw` after any OS update.

### Isolated dual-rail 200G RoCE fabric

| Setting | Reference 4-Spark fabric |
|---|---|
| **Switch & cabling** | MikroTik CRS812 (RouterOS / `switch-marvell` `7.26beta3`), one 200G ConnectX-7 QSFP port per Spark via two 400G→2×200G breakout DACs, forced 200G full duplex with RS-FEC (`FEC91`), hardware-offloaded L2 bridge, PFC off |
| **Rails** | One cable exposes two netdevs / RDMA devices: rail 0 `enp1s0f0np0` / `rocep1s0f0`, rail 1 `enP2p1s0f0np0` / `roceP2p1s0f0` |
| **Subnets (RFC 5737 examples)** | Rail 0 `198.51.100.1..4/24`, rail 1 `203.0.113.1..4/24` (no gateway; SSH/management stays on separate LAN or Tailscale) |
| **MTU & GID** | Netdev MTU `1500` (`comm_v5` sets `IBV_MTU_1024`); RoCE v2 IPv4-mapped GID index `3` on both devices (`--verbs rocep1s0f0:3,roceP2p1s0f0:3`) |
| **Bootstrap** | TCP `29500` bound strictly to rank 0's rail-0 `--peers` IPv4 |

Verify RoCE GID indices and two-rail bandwidth between every pair of nodes before first launch (example `node-0` → `node-1`):

```bash
# Confirm RoCE v2 IPv4-mapped GID index (expect 3 on both devices)
show_gids
rdma link show

# Latency check (~2.5–2.8 us typical)
ib_write_lat -d rocep1s0f0 -x 3                  # on node-1
ib_write_lat -d rocep1s0f0 -x 3 198.51.100.2     # on node-0

# Dual-rail write bandwidth (~92.5 Gb/s per rail, ~185 Gb/s combined)
# node-1 (servers):
ib_write_bw -d rocep1s0f0   -x 3 -q 4 -s 65536 -D 10 -p 18515 --report_gbits &
ib_write_bw -d roceP2p1s0f0 -x 3 -q 4 -s 65536 -D 10 -p 18516 --report_gbits &
wait

# node-0 (clients):
ib_write_bw -d rocep1s0f0   -x 3 -q 4 -s 65536 -D 10 -p 18515 --report_gbits 198.51.100.2 &
ib_write_bw -d roceP2p1s0f0 -x 3 -q 4 -s 65536 -D 10 -p 18516 --report_gbits 203.0.113.2 &
wait
```

---

## 12. Security, system settings, and troubleshooting

### Security

- **HTTP API (`kimi-serve`):** has **no built-in authentication**. Keep rank 0 bound to `127.0.0.1:8199` and connect from a workstation via SSH tunnel (`ssh -L 8199:127.0.0.1:8199 node-0`), private Tailscale, or an authenticating reverse proxy. Never expose `--host 0.0.0.0` on an untrusted network.
- **RoCE bootstrap (TCP `29500`):** rank 0 binds strictly to its configured `--peers` IPv4, verifies peer IPv4 membership and `StartupDigest`, and exchanges RDMA queue-pair metadata and memory keys (`rkey`) in plaintext. Deploy the 4-node cluster **only on an isolated, trusted L2/L3 RoCE fabric**.

### Recommended system settings (all 4 nodes)

- **Headless boot:** `sudo systemctl set-default multi-user.target` (avoids desktop GPU/RAM contention on the 128 GB unified pool).
- **Persistence mode:** keep `nvidia-persistenced` enabled.
- **Locked memory & RT priority:** `ulimit -l` = `unlimited`, `ulimit -r` = `99` (Section 1).
- **CPU governor:** `performance` on all 20 cores.
- **No reserved hugepages:** leave transparent hugepages at `madvise` with `0` reserved `hugetlbfs` pages so `MemAvailable` is not reduced.
- **Consistent GPU clock cap (optional, for repeatable benchmarks):** `sudo nvidia-smi -lgc 0,2200` on all 4 nodes (undo with `sudo nvidia-smi -rgc`).

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `IORING_REGISTER_BUFFERS` fails with `ENOMEM` or `EPERM` | `ulimit -l` is not `unlimited` | Configure `memlock unlimited` in `/etc/security/limits.d/99-kimi-tp4.conf`, re-login, and confirm `ulimit -l` prints `unlimited` |
| Rank fails startup with `tp4_boot_meta.bin` or `sign_tail` error | Missing or mismatched `tp4_boot_meta.bin` beside `rank{r}.kimi` | Regenerate/verify with `python3 scripts/build_tp4_boot_meta.py --pack ~/models/kimi-pack-v6-tp4/rank0.kimi --out ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin` and copy to all 4 ranks |
| `Startup config digest MISMATCH vs rank 0` | Differing `--turbo`, `KIMI_TP4_TURBO_PROFILE`, `cap`/`pin`, nonuniform flag, hot-set file, or binaries across ranks | Deploy identical `libkimi_fast.so`, `kimi-serve`, and `tp4_hotset_universal.bin` SHA-256 digests and identical launch flags on all 4 nodes |
| `WATCHDOG_KILL` or kernel OOM under prefill / batching | Page cache dirty from recent copies, or `cap` too aggressive for the chosen KV pool | Stop background transfers, run `sync && echo 1 \| sudo tee /proc/sys/vm/drop_caches`, and use the verified `--preset 512k` (`cap=665/675`) or `--preset 1m` (`cap=635/645`) budgets |
| Very slow RoCE collectives or handshake timeouts | Node upgraded to Linux kernel `7.0.0-1019-nvidia` or wrong `--verbs` GID index | Boot back into `6.17.0-*-nvidia` (held), verify `show_gids`, and confirm `~185 Gb/s` with `ib_write_bw` |
| `KIMI_FAST_PACK_DIR=~/...` or `KIMI_TP4_HOTSET_PATH=~/...` not found | `libkimi_fast.so` does not expand `~` | Use absolute paths (`/home/<user>/...`) or launch via `scripts/tp4_cluster_start.sh` |
| NVMe fault reported during decode (`KIMI_FAST_ERR_IO` / `/health` unhealthy) | Local NVMe read error or over-cap step faulted the proxy fail-closed | Inspect `dmesg` / `smartctl` and rank logs in `~/.cache/kimi-fast-tp4-cluster/rank*.log`, verify pack integrity, and restart all 4 ranks together |
