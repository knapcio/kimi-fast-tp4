# Running `kimi-fast-tp4` on 4× NVIDIA DGX Spark

The short version: **pack the weights to TP4, build, start four ranks, and check that it answers.** Sections 1 to 5 walk through that. Everything after is reference.

1. [What you need](#1-what-you-need)
2. [Pack the weights](#2-pack-the-weights)
3. [Build](#3-build)
4. [Launch](#4-launch)
5. [Check and benchmark](#5-check-and-benchmark)
6. [Modes: default and `--turbo`](#6-modes-default-and---turbo)
7. [Optional: NVMe prefix cache](#7-optional-nvme-prefix-cache)
8. [Memory rules on GB10](#8-memory-rules-on-gb10)
9. [NVMe profile and tuning](#9-nvme-profile-and-tuning)
10. [Security](#10-security)
11. [Runtime environment variables](#11-runtime-environment-variables)
12. [Reference environment](#12-reference-environment)
13. [Network fabric](#13-network-fabric)
14. [System settings](#14-system-settings)
15. [Troubleshooting](#15-troubleshooting)

For how NVMe expert streaming, split slabs, the native 24-head kernels and `--turbo` work, see [architecture.md](architecture.md). For the lossless contract and the verification gates, see [quality.md](quality.md).

---

## 1. What you need

| | |
|---|---|
| **Hardware** | 4× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`, 128 GB unified LPDDR5x per node, 512 GB total) |
| **Network** | A dedicated, isolated dual-rail 200G ConnectX-7 RoCE fabric (`rocep1s0f0:3,roceP2p1s0f0:3`) through a RoCE switch (e.g. MikroTik CRS812 with 400G→2×200G breakout DACs), plus a separate LAN or Tailscale for management. See [section 13](#13-network-fabric) |
| **Disk** | `~140 GiB` free per node for the runtime files: `rank{r}.kimi` (`134.64 GiB`), `tp4_boot_meta.bin` (`16.06 MiB`), `tp4_hotset_universal.bin` (`165 KiB`). The packing node also needs room for the source checkpoint (`~605 GB` model + `~5 GB` drafter). Add more if you enable `--nvme-cache-dir` |
| **Software** | Linux kernel `6.17.0-*-nvidia` (verified `6.17.0-1032-nvidia`), CUDA Toolkit `>= 13.0` (`nvcc` with `sm_121a`, cuBLAS), `g++` (C++17/C++20), `libibverbs-dev`, `rdma-core`, `ibverbs-utils`, `curl`, `setsid` (`util-linux`) |
| **Build node only** | Rust `>= 1.88` (`cargo`; pinned in `front/Cargo.toml` for `kimi-serve`) |

You do not need `liburing-dev`. The engine calls the raw `<linux/io_uring.h>` interface directly.

You build on one ARM64 Spark and copy `build/libkimi_fast.so`, `front/target/release/kimi-serve` and `hotsets/tp4_hotset_universal.bin` to the other three.

> **Do not use Linux kernel `7.0` yet.** DGX OS OTA `7.6.0` moves you to kernel `7.0.0-1019-nvidia`, and two-rail
> `ib_write_bw` drops from `~185 Gb/s` to `~27 Gb/s` on it. Stay on `6.17.0-*-nvidia` (verified `6.17.0-1032-nvidia`)
> and hold the kernel and NVIDIA open-module packages with `apt-mark hold` on all 4 nodes. Details in
> [section 12](#linux-kernel-70-breaks-roce-bandwidth).

### Install the packages

On every node. DGX OS ships CUDA under `/usr/local/cuda`, but `nvcc` is not on `PATH` by default:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git curl python3-venv \
  libibverbs-dev rdma-core ibverbs-utils perftest
export PATH=/usr/local/cuda/bin:$PATH   # add to ~/.bashrc
nvcc --version                          # release 13.0 or newer
```

On the build node only. DGX OS has no Rust; install it per user with `rustup` (we built with `1.100.0`):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
  sh -s -- -y --profile minimal --default-toolchain 1.100.0
. "$HOME/.cargo/env"
rustc --version && cargo --version
```

### Set the locked-memory limit

Each rank registers `~84–91 GiB` of `HOST_NUMA` VMM slabs with `IORING_REGISTER_BUFFERS`, on top of the `comm_v5` RDMA memory regions. That needs `ulimit -l` set to `unlimited` on every node:

```bash
ulimit -l   # must print: unlimited
```

If it prints a number (for example `64` or `8192`), add this file on all 4 nodes and log in again:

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

You can put the same lines in `/etc/security/limits.conf` instead, with `<user>` in place of `*`.

---

## 2. Pack the weights

The engine boots only from pre-packed TP4 shards, `rank0.kimi` to `rank3.kimi` (`134.64 GiB` each). Two small files go with them:

| File | Size | What it holds |
|---|---|---|
| `tp4_boot_meta.bin` | `16.06 MiB` | All `92/92` Pre+Post-WHT scale magnitudes and the `4 KiB`/layer `KMOECS01` `SignTail` tables that cold-streamed experts need |
| `tp4_hotset_universal.bin` | `165 KiB` | A calibrated cross-domain expert hot-set, shipped in [`hotsets/`](../hotsets/tp4_hotset_universal.bin) |

Starting fresh? Use **Path A**. Already have TP6 `pack_v6` packs on disk? Use **Path B**.

### Path A: pack straight from Hugging Face

Both checkpoints are public, so you need no token. Install the Hugging Face CLI in a virtual environment (Ubuntu 24.04 refuses a system-wide `pip install`):

```bash
python3 -m venv ~/.venvs/hf
~/.venvs/hf/bin/pip install "huggingface_hub==2.6.0"
export PATH="$HOME/.venvs/hf/bin:$PATH"
```

Download the target model and the DSpark drafter. The drafter is optional, but you want it for lossless speculative decoding:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 \
  --revision 84b2e312cd722750104c1730ec89d468ef56760b \
  --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5

# Optional (recommended): DSpark drafter
hf download firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --revision bc80f50e01b19c61a1d625f1ebdaaadeab2e5920 \
  --local-dir ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5
```

Check the target checkpoint before packing. This reads every file with `O_DIRECT`, so it does not fill the unified page cache:

```bash
cd ~/models/Kimi-K3.1-Pro-exlr8-k1p5 &&
[ "$(grep -c . SHA256SUMS)" -eq 753 ] &&
awk '{print $1, $2}' SHA256SUMS | xargs -P 6 -n 2 bash -o pipefail -c \
  'h=$(dd if="$1" iflag=direct bs=16M status=none | sha256sum | cut -c1-64) && [ "$h" = "$0" ] || { echo "FAIL $1"; exit 1; }' &&
echo "OK: all 753 SHA256SUMS entries match" || { echo "target checkpoint check FAILED"; false; }
```

Build `build/kimi_pack_v6` ([section 3](#3-build)), then pack all 4 ranks and `tp4_boot_meta.bin` in one streaming pass. It is bit-exact and peaks at `~855 MiB` RAM:

```bash
mkdir -p ~/models/kimi-pack-v6-tp4

build/kimi_pack_v6 \
  --world-size 4 \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --out ~/models/kimi-pack-v6-tp4 \
  --boot-meta ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin
```

To bundle the drafter inside the pack files, add `--dspark ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`.

#### Rebuild or verify `tp4_boot_meta.bin` on its own

[`scripts/build_tp4_boot_meta.py`](../scripts/build_tp4_boot_meta.py) regenerates or checks the file from an existing `rank{r}.kimi`, with no repack. It has no dependencies, takes `~1–3 s` and uses `< 32 MiB` RAM:

```bash
python3 scripts/build_tp4_boot_meta.py \
  --pack ~/models/kimi-pack-v6-tp4/rank0.kimi \
  --out  ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin

python3 scripts/build_tp4_boot_meta.py \
  --pack   ~/models/kimi-pack-v6-tp4/rank0.kimi \
  --verify ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin
```

### Path B: re-shard existing TP6 packs

This needs all 6 TP6 `pack_v6` files (`rank0.kimi` to `rank5.kimi`), either full `layout=4` or `CompactExpertScales` `layout=6`. Nothing is dequantized. Build the standalone C++20 re-sharder in this repository:

```bash
make packer   # builds build/tp6_to_tp4_packer
```

Check all 6 source manifests first. It takes under a second and writes nothing:

```bash
./build/tp6_to_tp4_packer \
  --in-prefix /path/to/tp6-packs/rank \
  --dry-run-manifest
```

Then re-shard. You get 4 uniform TP4 packs (`134.639 GiB` each) and `tp4_boot_meta.bin`, bit-exact, with incremental XXH64 checks and `< 64 MiB` peak RAM:

```bash
mkdir -p ~/models/kimi-pack-v6-tp4

./build/tp6_to_tp4_packer \
  --in-prefix /path/to/tp6-packs/rank \
  --out-prefix ~/models/kimi-pack-v6-tp4/rank \
  --boot-meta ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin \
  --rank all
```

### Where the files go

Use the same paths on all 4 Sparks (`node-0` to `node-3`):

| Path | Needed on | Purpose |
|---|---|---|
| `~/models/kimi-pack-v6-tp4/rank${r}.kimi` | Node `r` (`0..3`) | That rank's `134.64 GiB` weight shard (read with `O_DIRECT` + `io_uring`) |
| `~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin` | All 4 | `16.06 MiB` scale magnitudes and `92/92` `SignTail` tables |
| `~/kimi-tp4-run/tp4_hotset_universal.bin` | All 4 | `165 KiB` expert hot-set (copied from `hotsets/`) |
| `~/models/Kimi-K3.1-Pro-exlr8-k1p5` | All 4 | Tokenizer and `config.json` for `kimi-serve`. The weight files can go once packed |
| `~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5` | All 4 | DSpark drafter. Skip it only if you launch with `--no-draft` |

> The engine does **not** expand `~` inside environment variables such as `KIMI_FAST_PACK_DIR` or
> `KIMI_TP4_HOTSET_PATH`. Use absolute paths (`/home/<user>/...`) when you launch by hand.
> `scripts/tp4_cluster_start.sh` expands `~/` for you on every node.

---

## 3. Build

### Packer and tests (macOS or Linux)

In this repository:

```bash
make all                         # builds build/tp6_to_tp4_packer + runs Python & C++20 ASan/UBSan tests
make USE_LIBURING=1 test-cpp     # optional on Linux if liburing-dev is installed
```

### Engine, HF packer and server (on one DGX Spark)

In the TP4 engine source checkout, clear any stale objects from an earlier TP6 build first. Then build `build/libkimi_fast.so` with exactly these flags. This profile builds with `0` errors, `0` warnings and `0 B` register spills on `sm_121a`:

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

Then the Hugging Face packer and the Rust OpenAI server:

```bash
# Direct Hugging Face TP4 packer (section 2, Path A)
make -j"$(nproc)" build/kimi_pack_v6

# Rust OpenAI HTTP/SSE server (Rust >= 1.88)
(cd front && cargo build --release --locked)

# Optional: Rust unit and mock-FFI integration tests
(cd front && cargo test --locked)
```

What the key flags do:

| Flags | Why |
|---|---|
| `KIMI_PREFILL_V7=0`, `KIMI_MOE_DOWN_PIPELINED=0`, `KIMI_MOE_DOWN_Q1417=0` | TP4 uses its own 6-block MoE prefill (`2×108` double-buffered async scratch, `256×128` 3-stage Blackwell GEMM, zero-alloc chunkwise WY KDA) and the `fc1_6c` / `nr<=2` Down decode kernels, not TP6's 4-block pipelines |
| `KIMI_TURBO_MLA_TC=1`, `KIMI_AST_TIDE=1`, `KIMI_AST_JET=1`, `KIMI_AST_WEFT=1`, `KIMI_L2_PF_WIDE=1`, `KIMI_MLA_RANK_PARTIAL_LSE=1` | Native 24-head TP4 attention, dense GEMV, and partial-LSE staging (`-435 MiB/Spark`) |
| `KIMI_TURBO_PROFILE=2` | Compile-time fallback only. At run time, `KIMI_TP4_TURBO_PROFILE=3` picks Profile 3 `HYBRID_TP4` when you pass `--turbo` |

None of the `--turbo` switches do anything in default (lossless) mode.

### Copy the binaries to all 4 nodes

Every rank must run the same `libkimi_fast.so`, `kimi-serve` and hot-set. The start script and the startup digest both reject a mismatch:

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

First make sure every node is idle: `MemAvailable >= 100 GiB`, with no large download or copy running. See [section 8](#8-memory-rules-on-gb10).

### With the scripts (recommended)

[`scripts/tp4_cluster_start.sh`](../scripts/tp4_cluster_start.sh) checks all 4 nodes before it starts anything:

- the same SHA-256 for `kimi-serve` and `libkimi_fast.so` everywhere;
- `rank{0..3}.kimi`, `tp4_boot_meta.bin` and `tp4_hotset_universal.bin` present;
- `MemAvailable >= 100 GiB`.

It then starts all 4 ranks detached, each with a `1,500 MiB` `MemAvailable` watchdog. Rank 0 binds only to `127.0.0.1:8199`, and the script waits until `/health_generate` returns HTTP `200`. [`scripts/tp4_cluster_stop.sh`](../scripts/tp4_cluster_stop.sh) stops them.

Write a cluster config. The built-in defaults use RFC 5737 documentation addresses, so replace them with your own:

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

Pick a context preset (`512k`, the default, or `1m`) and a mode (default lossless, or `--turbo`):

| Preset | Mode | `cap` | `pin` | KV pool / max context |
|---|---|---:|---:|---|
| `512k` | Default | `665` | `200` | `524288` / `524288` |
| `512k` | `--turbo` | `675` | `200` | `524288` / `524288` |
| `1m` | Default | `635` | `200` | `1048576` / `1048576` |
| `1m` | `--turbo` | `645` | `200` | `1048576` / `1048576` |

```bash
# Dry run: check settings and print the 4 remote commands, no SSH
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --dry-run

# Default (lossless) + DSpark, 512K
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 512k

# --turbo (Profile 3 HYBRID_TP4) + DSpark, 512K
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 512k --turbo

# Default (lossless) + DSpark, 1M
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 1m

# --turbo (Profile 3 HYBRID_TP4) + DSpark, 1M
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 1m --turbo

# Add the NVMe prefix cache to any preset or mode
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 512k \
  --nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200

# Target only, no drafter (lossless)
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf --preset 512k --no-draft

# Stop all 4 nodes (SIGTERM, 10 s grace, then SIGKILL; PID-checked)
scripts/tp4_cluster_stop.sh --config ~/kimi-tp4-cluster.conf
```

### Capture your own hot-set

The shipped hot-set is calibrated on mixed prose, code, math and tool use. To tune one for your own traffic, set `KIMI_TP4_DUMP_HOTSET` for a calibration run.

Then copy rank 0's file to **all 4 nodes**, so every rank has the same startup digest, and start with `--hotset`:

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

### By hand

Run one command per node with `RANK` set to `0`..`3`. Ranks 1 to 3 are followers and open no HTTP port; pass `--host 127.0.0.1 --port 8199` on rank 0 only. Use absolute paths in every `KIMI_*` variable.

**Default (lossless) + DSpark, 512K (`cap=665`, `pin=200`):**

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

**`--turbo` (Profile 3 `HYBRID_TP4`) + DSpark, 512K (`cap=675`, `pin=200`):**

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

Variations, applied identically on all 4 ranks:

| To get | Change |
|---|---|
| **1M preset** | `--kv-cache-tokens 1048576 --max-model-len 1048576`, and `KIMI_TP4_RESIDENT_CAP` / `KIMI_TP4_PIN_HOT` = `635 / 200` (default) or `645 / 200` (`--turbo`) |
| **Target only** | Drop `--draft ... --tree-budget 10 --spec-len 6` |
| **NVMe prefix cache** | Add `--nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200` |
| **Weightless GLP projection** (opt-in) | Add `--glp <file> --glp-base <org/name> --glp-alpha <float>`. See [glp.md](glp.md) |

---

## 5. Check and benchmark

### Check that it answers

On `node-0`, or from your workstation through `ssh -L 8199:127.0.0.1:8199 node-0`:

```bash
curl -s http://127.0.0.1:8199/health
curl -s "http://127.0.0.1:8199/health_generate?timeout_ms=10000"
curl -s http://127.0.0.1:8199/v1/models
curl -s http://127.0.0.1:8199/metrics | grep -E 'spec_decode|prefix_cache|kv_cache'
```

`/health` says the engine started and is not latched unhealthy. `/health_generate` runs a real 1-token greedy generation across all 4 ranks: HTTP `200` (`{"status":"ok",...}`) means it works, `503` means it failed or stalled.

### Benchmark with `speedbench`

We use [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `0.3.0`, pinned to commit `e95a638`. It needs only the Python 3 standard library:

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

## 6. Modes: default and `--turbo`

Default is lossless. `--turbo` trades exactness in dense decode and draft verification for speed and RAM.

| | Default (lossless) | `--turbo` (opt-in, Profile 3 `HYBRID_TP4`) |
|---|---|---|
| **Precision** | `0` ULP vs MXFP8; `0` ULP for in-graph NVMe streaming vs all-RAM TP4; exact `T=0` DSpark parity | Lossy dense decode weights, BF16 wire for `c_ms`, residency-aware foveated EDV and adaptive decode DynK on draft rows |
| **Dense decode weights** | Z2B-MXFP8 (lossless, re-encoded at boot) | `W4A8` / `W6A8` (Profile 3, `+798 MiB` free RAM over Profile 2) |
| **MoE AllReduce (`c_ms`)** | FP32 on the wire, summed in rank `0..3` order | BF16 on the wire, FP32 sum in rank `0..3` order (`KIMI_TURBO_CMS_WIDE=1`) |
| **MoE in speculative verify** | Full top-16 on every row | Residency-aware foveated EDV (`C=1`, plus parallel `dim3(n_seg)` union batched EDV for `C>=2`) and adaptive decode DynK (`85–60%`). Root row `0` stays exact, with a `256`-token control guard |
| **Attention** | Exact native 24-head kernels (`AST_TIDE`) | BF16 tensor-core MLA (`TURBO_MLA_TC=1`) and tensor-core DSA scoring (`TURBO_DSA_TC=1`) |
| **Pack files** | `rank{0..3}.kimi` + `tp4_boot_meta.bin` | The same files, converted on the GPU at boot. No repack |

**All four ranks or none.** Pass `--turbo` on every rank, with the same `KIMI_TP4_TURBO_PROFILE`, `KIMI_TP4_RESIDENT_CAP`, `KIMI_TP4_PIN_HOT`, `KIMI_TP4_NONUNIFORM_CAPS` and `KIMI_TP4_HOTSET_PATH`. The startup digest refuses to start on any mismatch.

Run your own quality gate on your own domain before you serve `--turbo` in production.

---

## 7. Optional: NVMe prefix cache

The per-node NVMe prefix cache (`nvme_cache_v8`) keeps 256-token prefix blocks across restarts and KV evictions. It is **off by default**: nothing is created on disk unless you pass `--nvme-cache-dir` (or set `KIMI_FAST_NVME_CACHE_DIR` on all 4 ranks).

```bash
# With the start script:
scripts/tp4_cluster_start.sh --config ~/kimi-tp4-cluster.conf \
  --nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200

# Or on all 4 manual kimi-serve commands:
#   --nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200
```

### Privacy

Directories are created with mode `0700` and block files with mode `0600`.

Block headers store **raw prompt token IDs**, next to BF16 MLA KV pages and FP32 KDA recurrent checkpoints, in one shared namespace per node. Restrict OS user access, and never share a cache directory between tenants who do not trust each other.

### Retention

| Setting | Default | Change with |
|---|---|---|
| Disk budget per node | `200 GiB` | `--nvme-cache-max-gib` / `KIMI_FAST_NVME_CACHE_MAX_GIB` |
| Free disk to leave | `150 GiB` | `KIMI_FAST_NVME_MIN_FREE_GIB` |
| Idle lifetime | `72 h` | `KIMI_FAST_NVME_TTL_HOURS` |
| Hard maximum age | `30 d` | `KIMI_FAST_NVME_MAX_AGE_DAYS` |

### Purging

Cache keys include the runtime fingerprint, the rank and the model path. If you replace weights in place at the same path, or want to wipe stored prompt history, purge the directory: `rm -rf /var/cache/kimi-nvme/*`.

---

## 8. Memory rules on GB10

GB10 has `121.69 GiB` of usable `MemTotal`, and the page cache and GPU allocations share that one pool. Two rules follow:

- Never start the cluster while large downloads, `scp` or `rsync` jobs are running.
- Keep the per-node `1,500 MiB` `MemAvailable` watchdog on.

### KV cache

The exact BF16 KV pool (MLA KV, DSA keys and certified bounds) is split evenly over the 4 ranks at **`8.25 KiB` per token per Spark**:

| Context | Tokens | KV per Spark |
|---|---:|---:|
| `512K` | `524,288` | `4.13 GiB` |
| `1M` | `1,048,576` | `8.25 GiB` |

### Where the memory comes back from

These savings are lossless and always on:

| Change | Saved per Spark |
|---|---:|
| Row-sharded `SEC_EMBED` | `1.64 GiB` |
| Sharded DSpark `w_fc` head compaction + MXFP8 layer release | `512 MiB` |
| `MLA_RANK_PARTIAL_LSE` | `435 MiB` |
| Z2B-MXFP8 dense decode weights (default mode, at boot) | `~3.0 GiB` |

`--turbo` Profile 3 (`HYBRID_TP4`) frees another **`798 MiB/Spark`** over Profile 2 `HYBRID`. That buys `+10` resident experts per layer on average at the same context.

### Split registered slabs

Each MoE layer's VMM buffer is split into a `512`-expert primary slab (`760 MiB`) plus a remainder slab. This keeps every `IORING_REGISTER_BUFFERS` iovec under `1 GiB`.

It removes the old `689`-expert single-slab ceiling, so per-layer caps can go up to `896`. It also makes the calibrated 92-layer nonuniform caps possible (`KIMI_TP4_NONUNIFORM_CAPS=1`).

### Verified presets

| Preset and mode | KV pool / max context | KV per Spark | Avg `cap / pin` | Nonuniform caps | Dense weights | Measured free `MemAvailable` |
|---|---|---:|---:|---|---|---|
| `512k` default | `524,288` / `524,288` | `4.13 GiB` | `665 / 200` | On | Z2B-MXFP8 (lossless) | `3.20–4.09 GiB` |
| `512k` `--turbo` | `524,288` / `524,288` | `4.13 GiB` | `675 / 200` | On | Profile 3 `HYBRID_TP4` | `3.03–3.88 GiB` |
| `1m` default | `1,048,576` / `1,048,576` | `8.25 GiB` | `635 / 200` | On | Z2B-MXFP8 (lossless) | Room for `1M` KV + `16K` prefill |
| `1m` `--turbo` | `1,048,576` / `1,048,576` | `8.25 GiB` | `645 / 200` | On | Profile 3 `HYBRID_TP4` | `4.80–4.96 GiB` |

### Why `pin = 200` in every preset

The calibrated per-layer caps range from `512` to `850` experts. With `pin = 200`, the top 200 backbone experts stay pinned in every layer, and the remaining `312–650` slots per layer form an LRU pool that adapts to each prompt's domain, codebase and language.

Always keep `pin <= min_layer_cap - 32`, so busy batches still have LRU room.

---

## 9. NVMe profile and tuning

Before the first run, measure each Spark's NVMe latency and queue settings with the read-only raw `io_uring` benchmark:

```bash
./tools/spark_nvme_bench.sh ~/models/kimi-pack-v6-tp4/rank0.kimi 15
```

On stock DGX OS (`6.17.0-1032-nvidia`) with a Samsung `MZALC4T0HBL1-00B07`, we measured:

| Setting | Value | What the engine does with it |
|---|---|---|
| `queue/scheduler`, `queue/nr_requests` | `[none]`, `1023` | Nothing to change |
| `queue/max_hw_sectors_kb`, `queue/max_segments` | `128`, `33` | Registers fixed files (`IORING_REGISTER_FILES`) and split fixed buffers (`IORING_REGISTER_BUFFERS`). Small misses (`k = 1, 2`) use MDTS-aligned `12 × 128 KiB` `READ_FIXED` stripes (`323–474 µs` at `k = 1`). Larger batches use `1 × 1,520 KiB` `READ_FIXED` (`9.0–9.7 GB/s` random at `k = 8`; `13.0–13.3 GB/s` sequential) |
| `power/control` | `auto` | Stock drives enter APST sleep: `875–1,284 µs` wake after `25 ms` idle, `10.0–10.4 ms` after `120 ms` idle. A built-in `7 ms` keepalive thread holds every drive in PS0. No kernel boot arguments needed |
| `ulimit -l` | `unlimited` | Required ([section 1](#set-the-locked-memory-limit)) |

Full per-node data: [results/spark_nvme_measured_20261214.md](../results/spark_nvme_measured_20261214.md).

---

## 10. Security

**The HTTP API has no authentication.** Keep rank 0 on `127.0.0.1:8199` and reach it through an SSH tunnel (`ssh -L 8199:127.0.0.1:8199 node-0`), a private Tailscale network, or a reverse proxy that authenticates. Never use `--host 0.0.0.0` on a network you do not trust.

**The RoCE bootstrap (TCP `29500`) is plaintext.** Rank 0 binds only to its own `--peers` IPv4, checks that each peer's IPv4 is in the list and that its `StartupDigest` matches, then exchanges RDMA queue-pair metadata and memory keys (`rkey`) in the clear. Run the cluster **only on an isolated, trusted RoCE fabric**.

---

## 11. Runtime environment variables

Set these the same way on all 4 ranks. The startup digest checks every cluster-wide numerical and residency setting.

| Variable | Default | Effect |
|---|---|---|
| `KIMI_FAST_PACK_DIR` | Required | Absolute path to the directory with `rank{r}.kimi` and `tp4_boot_meta.bin` |
| `KIMI_TP4_RESIDENT_CAP` | From preset: `665`/`675` at `512K`, `635`/`645` at `1M` | Average resident MoE experts per layer (`256..896`), across the split `512 + rem` slabs |
| `KIMI_TP4_PIN_HOT` | `200` in every preset. Engine default if unset: `200` (lossless), `~85%` of cap (`--turbo`) | Pinned hot-set experts per layer (`0..cap - 32`). The rest form the lockstep LRU pool |
| `KIMI_TP4_NONUNIFORM_CAPS` | `1` | Calibrated 92-layer nonuniform caps (needs the `512 + rem` split slabs). `0` = the same cap in every layer |
| `KIMI_TP4_HOTSET_PATH` | Unset (the script sets `tp4_hotset_universal.bin`) | Absolute path to a `KTP4HOT1` hot-set file. Identical contents on all 4 ranks |
| `KIMI_TP4_TURBO_PROFILE` | `3` (script); compile default `2` | Dense weights under `--turbo`: `0` = all W4, `1` = all W6, `2` = Profile 2 `HYBRID`, **`3` = Profile 3 `HYBRID_TP4`** (`+798 MiB` free over Profile 2) |
| `KIMI_TP4_EDV_MAX_U` | Engine default (`--turbo` only) | Unique-expert cap per MoE layer for foveated EDV on draft rows. Root row `0` and guarded control tokens stay exact top-16 |
| `KIMI_TP4_EDV_DRAFT_HOT_ONLY` | `0` (`--turbo` only) | `1` = unguarded `--turbo` draft rows use only RAM-resident experts. No draft-induced NVMe misses, but stronger draft filtering |
| `KIMI_TP4_LEGACY_CTX_CAP` | `0` | `1` = the old, shorter context clamp, for checking against older TP4 configs. Leave `0` for the full `512K` / `1M` presets |
| `KIMI_FAST_PF_V5_CHUNK_M` | `4096` (script) | Prefill chunk size in rows (`256..4096`) |
| `KIMI_FAST_Z2B_DENSE` | `1` (lossless script) | Lossless Z2B-MXFP8 dense decode re-encode at boot (`~3.0 GiB/Spark` freed). Ignored under `--turbo` |
| `KIMI_TP4_DUMP_HOTSET` | Unset | Absolute output path. Periodically dumps observed expert frequencies to a `KTP4HOT1` file for custom calibration |
| `KIMI_TP4_LOOKAHEAD` | `0` | Experimental cross-layer speculative NVMe prefetch depth into probation slots. `0` = off |
| `KIMI_FAST_NVME_MIN_FREE_GIB` | `150` | Free disk (`GiB`) the NVMe prefix cache leaves on each node before it evicts or skips writes |

---

## 12. Reference environment

All numbers in this repository were measured on this stack, the same on all 4 nodes:

| Component | Version | Check with |
|---|---|---|
| DGX OS / Ubuntu | DGX OS `7.5.0` / Ubuntu `24.04` LTS | `cat /etc/dgx-release /etc/os-release` |
| Linux kernel | `6.17.0-1032-nvidia` (held with `apt-mark hold`) | `uname -r`, `apt-mark showhold` |
| NVIDIA driver | `595.91.07` open kernel modules (held) | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| CUDA Toolkit | `13.0.88` (`sm_121a`) | `/usr/local/cuda/bin/nvcc --version` |
| GCC / Make | `13.3.0` / GNU Make `4.3` | `g++ --version`, `make --version` |
| RDMA userspace | `rdma-core` / `libibverbs` `50.0-2ubuntu0.2` | `dpkg -l \| grep -iE 'rdma\|ibverbs'` |
| ConnectX-7 firmware | `28.45.4028` | `cat /sys/class/infiniband/rocep1s0f0/fw_ver` |
| Rust (build node) | `1.100.0` stable (`>= 1.88` required) | `rustc --version` |

### Linux kernel 7.0 breaks RoCE bandwidth

DGX OS OTA `7.6.0` moves nodes to `7.0.0-1019-nvidia`. Two-rail `ib_write_bw` on the same pair of Sparks:

| Kernel | Two-rail `ib_write_bw` |
|---|---|
| `7.0.0-1019-nvidia` | `13.48 + 13.34 = ~27 Gb/s` (the NVIDIA Sync network test timed out) |
| `6.17.0-1032-nvidia` | `92.56 + 92.56 = 185.1 Gb/s` |

Hold the `6.17.0-*-nvidia` kernel and the matching `linux-modules-nvidia-*-open-6.17.0-*-nvidia` packages. Re-run `ib_write_bw` after any OS update.

---

## 13. Network fabric

The 4 Sparks talk over an isolated dual-rail 200G RoCE fabric:

| Setting | Reference fabric |
|---|---|
| **Switch and cabling** | MikroTik CRS812 (RouterOS / `switch-marvell` `7.26beta3`). One 200G ConnectX-7 QSFP port per Spark, through two 400G→2×200G breakout DACs. Forced 200G full duplex with RS-FEC (`FEC91`), hardware-offloaded L2 bridge, PFC off |
| **Rails** | One cable gives two netdevs / RDMA devices: rail 0 `enp1s0f0np0` / `rocep1s0f0`, rail 1 `enP2p1s0f0np0` / `roceP2p1s0f0` |
| **Subnets (RFC 5737 examples)** | Rail 0 `198.51.100.1..4/24`, rail 1 `203.0.113.1..4/24`. No gateway; SSH and management stay on a separate LAN or Tailscale |
| **MTU and GID** | Netdev MTU `1500` (`comm_v5` sets `IBV_MTU_1024`). RoCE v2 IPv4-mapped GID index `3` on both devices (`--verbs rocep1s0f0:3,roceP2p1s0f0:3`) |
| **Bootstrap** | TCP `29500`, bound only to rank 0's rail-0 `--peers` address |

Before the first launch, check the GID index and two-rail bandwidth between every pair of nodes. Example for `node-0` → `node-1`:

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

## 14. System settings

On all 4 nodes:

| Setting | Value |
|---|---|
| **Headless boot** | `sudo systemctl set-default multi-user.target`. A desktop competes for GPU and RAM in the 128 GB unified pool |
| **Persistence mode** | Keep `nvidia-persistenced` enabled |
| **Limits** | `ulimit -l` = `unlimited`, `ulimit -r` = `99` ([section 1](#set-the-locked-memory-limit)) |
| **CPU governor** | `performance` on all 20 cores |
| **Hugepages** | Transparent hugepages at `madvise`, `0` reserved `hugetlbfs` pages, so `MemAvailable` is not reduced |
| **GPU clock cap** (optional, for repeatable benchmarks) | `sudo nvidia-smi -lgc 0,2200`; undo with `sudo nvidia-smi -rgc` |

---

## 15. Troubleshooting

Rank logs are in `~/.cache/kimi-fast-tp4-cluster/rank*.log`.

| Symptom | Cause | Fix |
|---|---|---|
| `IORING_REGISTER_BUFFERS` fails with `ENOMEM` or `EPERM` | `ulimit -l` is not `unlimited` | Set `memlock unlimited` in `/etc/security/limits.d/99-kimi-tp4.conf`, log in again, confirm `ulimit -l` prints `unlimited` |
| A rank fails at startup with a `tp4_boot_meta.bin` or `sign_tail` error | `tp4_boot_meta.bin` missing or not matching `rank{r}.kimi` | Rebuild or verify it with `python3 scripts/build_tp4_boot_meta.py --pack ~/models/kimi-pack-v6-tp4/rank0.kimi --out ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin`, then copy it to all 4 nodes |
| `Startup config digest MISMATCH vs rank 0` | Ranks differ in `--turbo`, `KIMI_TP4_TURBO_PROFILE`, `cap`/`pin`, the nonuniform flag, the hot-set file or the binaries | Deploy `libkimi_fast.so`, `kimi-serve` and `tp4_hotset_universal.bin` with identical SHA-256, and identical launch flags, on all 4 nodes |
| `WATCHDOG_KILL` or kernel OOM during prefill or batching | Page cache full of recent copies, or `cap` too high for the KV pool | Stop background transfers, run `sync && echo 1 \| sudo tee /proc/sys/vm/drop_caches`, and use the verified budgets: `--preset 512k` (`cap=665/675`) or `--preset 1m` (`cap=635/645`) |
| Very slow RoCE collectives or handshake timeouts | Node on kernel `7.0.0-1019-nvidia`, or wrong GID index in `--verbs` | Boot back into the held `6.17.0-*-nvidia`, check `show_gids`, confirm `~185 Gb/s` with `ib_write_bw` |
| `KIMI_FAST_PACK_DIR=~/...` or `KIMI_TP4_HOTSET_PATH=~/...` not found | `libkimi_fast.so` does not expand `~` | Use absolute paths (`/home/<user>/...`), or launch with `scripts/tp4_cluster_start.sh` |
| NVMe fault during decode (`KIMI_FAST_ERR_IO`, `/health` unhealthy) | Local NVMe read error, or an over-cap step made the proxy fail closed | Check `dmesg`, `smartctl` and the rank logs, verify pack integrity, then restart all 4 ranks together |
