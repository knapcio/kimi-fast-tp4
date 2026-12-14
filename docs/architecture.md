# Architecture

`kimi-fast-tp4` adapts the standalone `kimi-fast` C++/CUDA engine to serve **Kimi-K3.1-Pro (2.8T, `exlr8-k1p5`) + DSpark** on **4× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`)**. The four nodes are connected over a dual-rail 200G ConnectX-7 RoCE fabric.

| Component | Value |
|---|---|
| Model | Kimi-K3.1-Pro, 93 layers = 69 KDA + 24 NoPE MLA/DSA, 896 experts, top-16 |
| Nodes | 4× DGX Spark, 128 GB unified LPDDR5x each (`512 GB` total) |
| MoE footprint | `477 GiB` in `CompactExpertScales` across 4 ranks (`119.3 GiB/rank`) |
| Resident experts | Nonuniform per layer, averaging `635–680 / 896` |
| Cold experts | Streamed from local NVMe via raw `io_uring` `O_DIRECT`, inside the `cudaGraph` |

The 92 MoE layers don't fit in a single 128 GB node once dense weights, sharded KV cache (`512K` or `1M`), prefill/decode workspaces and OS headroom are budgeted. So each rank keeps a calibrated fraction of experts resident in split `HOST_NUMA` VMM slabs. The rest stream from that node's NVMe drive **inside the monolithic `cudaGraph`**.

```text
                       ┌────────────────────────────────────────────────┐
   HTTP / SSE (OpenAI) │  front/ — kimi-serve (Standalone Rust)         │
  ◄───────────────────►│  Loopback 127.0.0.1:8199 · XTML · StopFilter   │
                       │  C=1..16 Continuous Batching · /metrics        │
                       └───────────────────────┬────────────────────────┘
                                               │ dlopen (kimi_fast.h + kimi_fast_batch.h)
                                               ▼
                       ┌────────────────────────────────────────────────┐
                       │  libkimi_fast.so (-DKIMI_TP4=1, sm_121a)       │
                       │  93-layer native TP4 engine (69 KDA + 24 MLA)  │
                       └──┬───────┬───────┬───────┬───────┬───────┬─────┘
                          │       │       │       │       │       │
        ┌─────────────────┘       │       │       │       │       └─────────────────┐
        ▼                         ▼       │       │       ▼                         ▼
┌───────────────┐ ┌───────────────┐       │       │ ┌───────────────┐ ┌───────────────┐
│ pack_v6 TP4   │ │ tp4_streaming │       │       │ │ ctx_v6 +      │ │ dspark_tree   │
│ Direct HF or  │ │ Split Slabs   │       │       │ │ nvme_cache_v8 │ │ Native TP4    │
│ TP6->TP4 Pack │ │ 512+rem · Raw │       │       │ │ 4-Way 512K/1M │ │ Sharded w_fc  │
│ boot_meta.bin │ │ io_uring+APST │       │       │ │ Repl 16K PF   │ │ W6A8 + SAM    │
└───────────────┘ └───────────────┘       │       │ └───────────────┘ └───────────────┘
                                          │       │
                          ┌───────────────┘       └───────────────┐
                          ▼                                       ▼
                ┌───────────────────┐                   ┌───────────────────┐
                │ comm_v5 (TP4)     │                   │ --turbo (Opt-In)  │
                │ Dual-Rail CX-7    │                   │ Profile 3 HYBRID  │
                │ Direct-to-Wire    │                   │ R-EDV (C=1 & C>=2)│
                │ Rank-0..3 Order   │                   │ BF16-wire c_ms    │
                └───────────────────┘                   └───────────────────┘
```

For verified end-to-end throughput, see [README.md](../README.md). For the lossless numerical contract and verification gates, see [quality.md](quality.md).

---

## Subsystem Breakdown

### 1. Uniform TP4 Geometry & Sharded Weights

Every sharded dimension of Kimi-K3.1-Pro and DSpark divides evenly by 4 with `128`/`256`-element alignment. That removes all the asymmetric rank splits TP6 needed.

| Tensor / Dimension | Full Model | TP6 (per rank) | TP4 (per rank) | Alignment |
|---|---:|---|---|---|
| Attention heads (`KDA` / `MLA`) | `96` | `16` | **`24`** | Native 24-head (`16 + 8` TC MLA) |
| `KDA` output (`H × 128`) | `12,288` | `2,048` | **`3,072`** | `12 × 256` |
| Hidden / `up_proj` / `w_fc` | `7,168` | `1,216×2 + 1,184×4` | **`1,792`** | `7 × 256` |
| Routed hidden / `down_proj` | `3,584` | `608×4 + 576×2` | **`896`** | `7 × 128` |
| Routed MoE FFN (`exlr8-k1p5`) | `3,072` | `512` (`4 × 128`) | **`768` (`6 × 128`)** | Exact 6-block MoE (`fc1_6c`) |
| Shared MLP FFN (`shared_k2`) | `6,144` | `1,024` (`8 × 128`) | **`1,536` (`12 × 128`)** | Exact 12-block K2 |
| Layer-0 Dense FFN | `33,792` | `5,632` (`44 × 128`) | **`8,448` (`66 × 128`)** | Exact `1.5×` |
| Router local experts | `896` | `150×4 + 148×2` | **`224`** | `7 × 32` |
| Vocab / `lm_head` | `163,840` | `27,312×4 + 27,296×2` | **`40,960`** | `160 × 256` uniform |
| DSpark `Q / KV / inter` | `96 / 16 / 14,336` | `18/12, 3/2, 2432/2304` | **`24 / 4 / 3,584`** | Exact `6:1` GQA |
| Compact MoE expert stride | `6,213,120 B` | `1,035,520 B` | **`1,553,152 B` raw / `1,556,480 B` 4K** | `380 × 4 KiB` (`O_DIRECT`) |

#### Lossless memory reclamations

TP4 removes replicated non-MoE storage wherever it can. Every byte saved goes to resident MoE capacity while still fitting `512K` and `1M` exact BF16 KV pools.

| Reclamation | Saved | How |
|---|---:|---|
| Sharded `SEC_EMBED` | `-1.64 GiB/Spark` | Token embeddings (`[163,840 × 7,168]` BF16) are sharded across 4 ranks. Lookups gather each row from its owning rank on the decode, batch, prefill and DSpark paths. No effect on quality. |
| Sharded DSpark `w_fc` | `-512 MiB/Spark` | Each rank compacts its `1,792`-column `w_fc` / `s_fc` slice with the norms, confidence head and Markov tables. It requantizes the 5 DSpark layers to draft-only `W6A8` and releases the source `SEC_DSPARK` MXFP8 slabs. |
| `MLA_RANK_PARTIAL_LSE` | `-435 MiB/Spark` | Compact rank-local partial-LSE reductions across all 24 local heads replace the monolithic attention gather staging. |
| Z2B-MXFP8 dense decode (Default mode) | `~3.0 GiB/Spark` | Large dense decode tensors are re-encoded at boot, `0`-ULP vs MXFP8. |

#### Packing paths & `tp4_boot_meta.bin`

There are two bit-exact ways to produce TP4 rank packs:

1. **Directly from Hugging Face:** `build/kimi_pack_v6 --world-size 4` streams the upstream `exlr8-k1p5` checkpoint in one pass (`~855 MiB` peak RAM). It writes all four aligned rank packs (`rank{0..3}.kimi`, `134.64 GiB` each) and `tp4_boot_meta.bin`.
2. **Re-shard TP6 → TP4 without dequantizing:** `tools/tp6_to_tp4_packer.cpp` converts existing TP6 `.kimi` packs (`layout=4` or `layout=6`) bit-exact, with `< 64 MiB` peak RAM and incremental XXH64 verification. This works because `GCD(4, 6) = 2` superblocks (`256` FFN channels) and all MXFP8 / WHT shards align to L1 tile boundaries.

Cold experts aren't in RAM at boot, so sign factoring needs its own metadata. `tp4_boot_meta.bin` (`16.06 MiB`) carries the scale magnitudes and the `4 KiB`/layer `KMOECS01` `SignTail` tables for all 92 MoE layers (pre- and post-WHT).

You can regenerate or verify it in `~1–3 s` with `scripts/build_tp4_boot_meta.py`. Before serving, every rank validates all `92/92` sign tails against its local `rank{r}.kimi`.

#### Why TP4 beats EP4 on 4× GB10

EP4 has the same `119.3 GiB/rank` MoE floor, so it doesn't fit in unified RAM either. TP4 handles cold misses better:

| | TP4 | EP4 |
|---|---|---|
| Read per cold miss | `4 × 1.484 MiB`, striped across all 4 NVMe drives in parallel | `5.93 MiB` from one drive |
| Compute balance | Uniform | Max-rank straggler imbalance |
| Collectives | Reuses the `comm_v5` fabric directly | — |

---

### 2. Expert Streaming: Split Slabs, Nonuniform Caps & `RawUring`

#### Split registered slabs (`512 + rem`)

Linux `IORING_REGISTER_BUFFERS` rejects any single iovec above `1 GiB` (`EFAULT`). A single slab per layer therefore capped capacity at `689` experts (`689 × 1,556,480 B = 1.000 GiB`).

TP4 splits each MoE layer's `HOST_NUMA` VMM allocation into two fixed buffers:

| Slab | Experts | Size |
|---|---|---|
| Primary | `min(cap_l, 512)` | `<= 760 MiB` |
| Remainder | `max(0, cap_l - 512)` | `<= 570 MiB`, even at `cap_l = 896` |

Every iovec stays below `1 GiB`, so a layer can now hold all **`896`** experts.

#### Nonuniform per-layer capacity

With `KIMI_TP4_NONUNIFORM_CAPS=1`, the same total RAM budget (same average `cap`) is spread unevenly. Layers with flatter, higher-entropy routing get larger slabs (up to `896`), while highly concentrated layers get tighter ones. This lowers cold NVMe misses without using more RAM.

#### `RawUring` backend

The streaming runtime calls the kernel directly through `<linux/io_uring.h>`, with no `liburing` dependency.

- **Fixed buffers and files.** All split VMM slabs (`IORING_REGISTER_BUFFERS`) and the `O_DIRECT` pack file descriptor (`IORING_REGISTER_FILES`) are registered up front. This removes the per-SQE fd lookup and refcount overhead on every cold miss.
- **Bounded userspace CQ polling.** CQEs are harvested with ARM64 acquire/release barriers and bounded spinning (`KIMI_TP4_URING_SPIN`). After that it falls back to `io_uring_enter(IORING_ENTER_GETEVENTS)`.

#### Striping matched to drive MDTS

Stock DGX Spark NVMe drives (Samsung `MZALC4T0HBL1-00B07`) expose `max_hw_sectors_kb = 128` (`max_segments = 33`). The runtime chooses its read shape from the miss count:

| Misses | Read shape | Measured on all 4 Sparks |
|---|---|---|
| `k = 1`, `k = 2` | **`12 × 128 KiB`** (`11 × 128 KiB + 1 × 112 KiB`) registered `READ_FIXED` stripes per expert | `323–474 µs` at `k = 1` |
| Larger bursts | `1 × 1,520 KiB` `READ_FIXED` | `9.0–9.7 GB/s` random at `k = 8`; `13.0–13.3 GB/s` sequential |

#### NVMe APST keepalive (`bg-APST = 7 ms`)

With stock drives under `power/control = auto`, APST power-state transitions add large read latencies:

| Idle time | Read latency after waking |
|---|---|
| `25 ms` | `875–1,284 µs` (first cliff) |
| `120 ms` | `10.0–10.4 ms` (second cliff) |

A dedicated `bg-APST = 7 ms` keepalive thread keeps every NVMe controller in active state PS0 through decode, prefill and idle gaps. It needs no kernel boot-arg changes.

#### In-graph hot/cold async proxy (`cudaGraph`)

Synchronizing on the host would cost 92 `cudaStreamSynchronize` stalls per step. Instead, cold streaming runs through a lock-free GPU↔CPU doorbell, so the 93-layer `cudaGraph` stays intact.

`Tp4ProxyDoorbell` holds cache-line-separated `req_seq` / `done_seq` counters plus 896-bit `hot_bm[14]` and `cold_bm[14]` bitmaps. Each MoE layer runs in five steps:

1. **Split and ring.** `tp4_split_hot_cold_and_ring_kernel` (`1` CTA, `256` threads, `0 B` spills) checks residency with `ld.relaxed.sys` on `slot_ptrs_l[eid]`. It splits active groups into Hot and Cold queues, issues `__threadfence_system()` and rings `doorbell->req_seq` with `st.release.sys`.
2. **Overlap.** The pinned CPU proxy fills cold misses into victim VMM slots via `RawUring` `READ_FIXED` and publishes `slot_ptrs_l`. Meanwhile the GPU runs `shared_k2` and the **Hot MoE pass** into `(row, k_slot)` partials.
3. **Wait.** `tp4_wait_cold_kernel` (`1` CTA, `32` threads, `0 B` spills) exits immediately when `*d_num_cold == 0`. Otherwise it spins on `ld.acquire.sys` (`done_seq >= seq`) with `__nanosleep(64)` and issues `fence.acq_rel.sys`.
4. **Cold pass and single fold.** Cold experts write into the **same** `(row, k_slot)` buffer (no clearing between passes), followed by **one** final FP32 reduction. Results are **0-ULP bit-identical** to all-RAM TP4.
5. **Lockstep cache and fail-closed errors.** Each layer's `cap_l` slots are split between pinned universal hot-set slots (`hotsets/tp4_hotset_universal.bin`) and dynamic LRU slots with in-batch active-set protection.

All 4 ranks see identical sorted expert IDs after the `c_dr` AllGather. LRU admission and eviction therefore stay in exact lockstep with no extra network traffic. Any NVMe read error or over-cap fault latches fail-closed across the cluster (`KIMI_FAST_ERR_IO`) and marks `/health` unhealthy.

---

### 3. Prefill Pipeline

A prefill chunk touches nearly all 896 experts per layer. Routing it through decode's VMM slabs would thrash the LRU pool, so prefill streams cold experts through its own buffers.

| Stage | What it does |
|---|---|
| **`2 × 108` double-buffered scratch** | Two alternating `108`-expert banks, separate from the 92 decode VMM slabs. Prefill never evicts a decode expert. NVMe reads into bank `B` overlap with MoE compute on bank `A`, and each bank is synchronized with `cudaEventSynchronize` before reuse. |
| **Hot-first cold overlap** | Resident experts run first while `RawUring` streams the first cold bank in offset-sorted superbatches at sequential speed (`13.0–13.3 GB/s`). Banks alternate until all active experts finish. |
| **`256 × 128` 3-stage dense GEMM** | High-occupancy pipelined `sm_121a` GEMM for both lossless Z2B-MXFP8 materialization and Turbo weight layouts. |
| **Chunkwise WY KDA** | All 69 KDA layers run in 256-row slabs with fused intra/inter-chunk WY recurrence kernels (`M >= 64`). They alias the pre-allocated phase-aliased prefill arena with zero dynamic device allocations. Errors propagate strictly, so partial state updates are never replayed. |
| **64-row `shared_k2`** | Tiles the 12-block (`1,536` FFN) shared expert in 64-row passes with exact boundary predication. Scratch is sized for TP4: `1,376,256` floats / `49,152` words. |

#### KV layout (`ctx_v6`)

Contexts up to `16K` tokens keep their KV replicated locally during prefill attention, which removes cross-rank KV gather traffic. Beyond that, KV is 4-way token-page sharded exact BF16 (`8.25 KiB/token/Spark`) with certified lossless DSA sub-page pruning.

| KV pool | Per Spark | Free RAM per Spark |
|---|---:|---|
| `512K` | `4.13 GiB` | — |
| `1M` | `8.25 GiB` | `4.80–4.96 GiB` (verified) |

---

### 4. Decode Kernels, Direct-to-Wire Collectives & DSpark

#### Native 24-head and 6-block decode kernels (`sm_121a`, `0 B` spills)

- **24-head attention and dense GEMV.** `AST_TIDE`, `AST_JET`, `AST_WEFT`, `L2_PF_WIDE` and `TURBO_MLA_TC` are ported to TP4's `24`-head / `3,072`-KDA / `1,792`-hidden geometry, alongside `MLA_RANK_PARTIAL_LSE`. `TURBO_MLA_TC` uses two-pass `16 + 8` tensor-core MLA tiling across the 24 local heads.
- **`fc1_6c` MoE FC1.** Maps the `768 = 6 × 128` FFN width onto `num_groups × 6` output chunks (`28` input blocks per chunk). It sustains **`225.7 GB/s`**, **`92.8%`** of measured GB10 peak memory bandwidth.
- **`nr <= 2` MoE Down.** A dedicated kernel for the sparse `nr = 1..2` active-row regime typical of speculative decode and low concurrency (`14` tasks per group, `2` output blocks per task).

#### `comm_v5` on 4 ranks

The transport is a dual-rail 200G ConnectX-7 RoCE mesh over `libibverbs` with fixed `IBV_MTU_1024`. Collectives are unrolled for 3 peers and always sum in rank `0..3` order.

**Direct-to-wire RDMA epilogues** fuse the final projection and reduction straight into registered RDMA send slots. Intermediate global-memory round trips before RoCE dispatch disappear.

| Buffer | Size |
|---|---|
| Decode slots | `800 KiB` (covers 24-head `M = 16` MLA partial-LSE and `32`-row DSA AllGathers with headroom) |
| `up_ag` chunks | `<= 228` rows/slot (`1,792` BF16 cols) |
| Prefill FP32 AllReduce chunks | `320` rows (`<= 4 MiB` slot cap) |

#### DSpark speculative decoding on TP4

The 5-layer GPU drafter uses uniform TP4 dimensions (`24 Q / 4 KV / 3,584 inter / 40,960 local vocab`). It runs with sharded `w_fc` head compaction (`-512 MiB/Spark`) and draft-only lossless `W6A8` layers.

| Feature | Setting |
|---|---|
| GPU Best-First `SpecTree` | `--tree-budget 10 --spec-len 6` |
| Root Markov shortlists | `KIMI_ROOT_MARKOV=1` |
| SAM + Skeleton SAM copy drafting | `KIMI_BATCH_SAM_SKELETON_FLOOR=1` |
| Tip-aware context drafting | `KIMI_DSPARK_CTX_WITH_TIP=1` |
| Confidence-floor verify horizons | `KIMI_HORIZON_CONF_FLOOR=1` |
| Adaptive batched draft trimming | `KIMI_BATCH_DRAFT_TRIM=1` |
| Lone-decoder fast path | `KIMI_LONE_DECODER_FAST_PATH=1` |

In Default mode, the full target model verifies every draft token losslessly: greedy at `T = 0`, and coupled FP64 `Philox4x32` Gumbel-Max at `T > 0`.

---

### 5. Opt-In `--turbo` Mode (Profile 3 `HYBRID_TP4` & R-EDV)

`--turbo` is off by default. It gives up numerical exactness for lower memory traffic, `+10` resident experts/layer over Default at the same preset, and far fewer draft-row NVMe misses.

#### Profile 3 `HYBRID_TP4` (`KIMI_TP4_TURBO_PROFILE=3`)

Dense decode weights use a TP4-tuned hybrid `W4A8`/`W6A8` quantization. It is converted on the GPU at boot from the same `rank{r}.kimi` packs, so no repack is needed.

Compared with Profile 2 `HYBRID`, it frees **`+798 MiB/Spark`**, which goes straight into larger MoE slabs:

| KV pool | Turbo `cap` |
|---|---:|
| `512K` | `680` |
| `1M` | `645` |

#### BF16-wire MoE AllReduce (`c_ms`)

With `KIMI_TURBO_CMS_WIDE=1`, routed MoE partials cross RoCE in BF16 and are summed in FP32 in rank `0..3` order.

#### Residency-aware EDV (R-EDV) + adaptive decode DynK (`85–60%`)

| Piece | Behavior |
|---|---|
| **Exact anchors** | Root row `0` and `256` guarded control-token IDs (`KIMI_TURBO_EDV_SPECIAL_GUARD=1`) always run exact full top-16 routing outside the cap. |
| **`C = 1`** | Draft rows read `slot_ptrs_l` residency (`ld.relaxed.sys`) and prefer RAM-resident experts under the per-layer unique-expert target (`KIMI_TP4_EDV_MAX_U`). `KIMI_TP4_EDV_DRAFT_HOT_ONLY=1` optionally filters further. Speculative cold misses drop sharply. |
| **`C >= 2`** | One CTA per active batch segment (`dim3(n_seg)`) filters each stream's drafts by residency in parallel. The kept experts are unioned into the layer dispatch mask, so multi-stream draft batches don't multiply cold NVMe traffic. |

#### Cross-rank agreement

In turbo mode, residency changes which draft experts are pruned, so all ranks must agree on residency inputs. At boot, `StartupDigest` checks these across all 4 ranks and fails closed on any mismatch:

- `cap`, `pin` and nonuniform caps
- `tp4_hotset_*.bin` digest
- `tp4_boot_meta.bin` digest
- EDV and profile settings

---

### 6. Opt-In L2 NVMe Prefix Cache (`nvme_cache_v8`)

The cache is disabled by default. No directories or files are created unless `--nvme-cache-dir` is passed or `KIMI_FAST_NVME_CACHE_DIR` is set on all 4 ranks in lockstep.

When enabled, it stores 256-token prefix blocks on each node's local NVMe SSD. Each block holds raw token ID headers, BF16 MLA KV pages and FP32 KDA recurrent checkpoints.

| Setting | Value |
|---|---|
| Permissions | `0700` / `0600` |
| Disk budget | `200 GiB` default |
| Min-free floor | `150 GiB` (`KIMI_FAST_NVME_MIN_FREE_GIB`) |
| Idle TTL | `72 h` |
| Hard max age | `30 d` |

See [running.md](running.md#7-optional-l2-nvme-prefix-cache) for privacy, retention and purge rules.

---

### 7. Deep-Dive Documents

| Document | Contents |
|---|---|
| [TP4-ARCHITECTURE.md](TP4-ARCHITECTURE.md) | Offline memory-budget derivation, simulator envelope, and EP4 vs TP4 analysis |
| [DISK-STREAMING-ARCHITECTURE.md](DISK-STREAMING-ARCHITECTURE.md) | Survey of NVMe MoE streaming literature and GB10 streaming trade-offs |
| [TP4-STREAMING-BACKLOG.md](TP4-STREAMING-BACKLOG.md) | Top 20 vetted streaming and capacity optimizations, plus rejected ideas |
| [TP6-TO-TP4-DEEP-AUDIT.md](TP6-TO-TP4-DEEP-AUDIT.md) | Subsystem-by-subsystem `kimi-fast` TP6 → TP4 migration map |
| [spark_nvme_measured_20261214.md](../results/spark_nvme_measured_20261214.md) | Live 4-Spark measurements: NVMe MDTS, `READ_FIXED`, sequential bandwidth and APST latency cliffs |
