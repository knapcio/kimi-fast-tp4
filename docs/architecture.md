# Architecture

`kimi-fast-tp4` adapts the standalone `kimi-fast` C++/CUDA engine to serve **Kimi-K3.1-Pro (2.8T, `exlr8-k1p5`, 93 layers = 69 KDA + 24 NoPE MLA/DSA, 896 experts, top-16) + DSpark** on **4× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`, 128 GB unified LPDDR5x per node = 512 GB total)** connected over a dual-rail 200G ConnectX-7 RoCE fabric.

Because the full 92-layer MoE weight footprint (`477 GiB` in `CompactExpertScales` across 4 ranks, or `119.3 GiB/rank`) exceeds a single 128 GB GB10 node's unified memory ceiling once dense weights, sharded KV cache (`512K` or `1M`), prefill/decode workspaces, and OS headroom are budgeted, `kimi-fast-tp4` keeps a calibrated nonuniform fraction of experts resident in split `HOST_NUMA` VMM slabs (averaging `635–680 / 896` per layer) and streams cold experts directly from each node's local NVMe drive over raw Linux `io_uring` `O_DIRECT` **inside the monolithic `cudaGraph`**.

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

For verified end-to-end throughput numbers across workloads, see [README.md](../README.md). For the lossless numerical contract and verification gates, see [quality.md](quality.md).

---

## 1. Uniform Native TP4 Geometry & Sharded Weights

Every sharded dimension of Kimi-K3.1-Pro and DSpark divides evenly by 4 with `128`/`256`-element alignment, eliminating all asymmetric rank splits from TP6:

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

### Lossless Memory Reclamations Across TP4

To maximize resident MoE capacity while supporting `512K` and `1M` exact BF16 KV pools on 128 GB nodes, TP4 eliminates replicated non-MoE storage:

- **Sharded `SEC_EMBED` (`-1.64 GiB/Spark`):** Token embeddings (`[163,840 × 7,168]` BF16) are sharded across all 4 ranks instead of replicated; embedding lookups gather each token's row from its owning rank across decode, batch, prefill, and DSpark paths with zero quality impact.
- **Sharded DSpark `w_fc` (`-512 MiB/Spark`):** Each rank compacts its uniform `1,792`-column `w_fc` / `s_fc` slice alongside norms, confidence head, and Markov tables, requantizes DSpark's 5 layers to draft-only `W6A8`, and releases the source `SEC_DSPARK` MXFP8 slabs.
- **`MLA_RANK_PARTIAL_LSE` (`-435 MiB/Spark`):** Replaces monolithic attention gather staging with compact rank-local partial-LSE reductions across all 24 local heads.
- **Lossless Z2B-MXFP8 dense decode (Default mode):** Re-encodes large dense decode tensors at boot (`~3.0 GiB/Spark` reclaimed, `0`-ULP vs MXFP8).

### Dual Bit-Exact Packing Paths & `tp4_boot_meta.bin`

1. **Direct from Hugging Face (`build/kimi_pack_v6 --world-size 4`):** Streams the upstream `exlr8-k1p5` checkpoint in a single pass (`~855 MiB` peak RAM), writing all 4 aligned TP4 rank packs (`rank{0..3}.kimi`, `134.64 GiB` each) and `tp4_boot_meta.bin` directly.
2. **Zero-dequant `TP6 -> TP4` re-sharding (`tools/tp6_to_tp4_packer.cpp`):** Because `GCD(4, 6) = 2` superblocks (`256` FFN channels) and all MXFP8 / WHT shards align to L1 tile boundaries, existing TP6 `.kimi` packs (`layout=4` or `layout=6`) re-shard bit-exact to TP4 with `< 64 MiB` peak RAM and incremental XXH64 verification.
3. **`92/92` Pre+Post-WHT sign factoring (`tp4_boot_meta.bin`, `16.06 MiB`):** Because cold experts are not in RAM at boot, `tp4_boot_meta.bin` carries scale magnitudes and `4 KiB`/layer `KMOECS01` `SignTail` tables for all 92 MoE layers (also regenerable/verifiable in `~1–3 s` via `scripts/build_tp4_boot_meta.py`). Every rank validates all `92/92` sign tails against its local `rank{r}.kimi` at boot before serving.

### Why TP4 Beats EP4 on 4× GB10

Both TP4 and EP4 share the same `119.3 GiB/rank` MoE floor — EP4 does not fit in unified RAM either. On every cold miss, TP4 stripes `4 × 1.484 MiB` across all 4 NVMe drives in parallel (`4×` smaller single-drive read than EP4's `5.93 MiB`), removes EP4's max-rank straggler compute imbalance, and reuses the `comm_v5` collective fabric directly.

---

## 2. Split Registered Slabs, Nonuniform Capacities & Low-Latency `RawUring`

### Split Registered Slabs (`512 + rem`) & Nonuniform Per-Layer Capacity

Linux's `IORING_REGISTER_BUFFERS` rejects any single iovec exceeding `1 GiB` (`EFAULT`), which previously capped single-slab per-layer capacity at `689` experts (`689 × 1,556,480 B = 1.000 GiB`). `kimi-fast-tp4` splits each MoE layer's `HOST_NUMA` VMM allocation into:

- **Primary slab:** `min(cap_l, 512)` experts (`<= 760 MiB`), registered as one fixed buffer.
- **Remainder slab:** `max(0, cap_l - 512)` experts (`<= 570 MiB` even at `cap_l = 896`), registered as a second fixed buffer.

Every iovec stays strictly below `1 GiB`, lifting the per-layer ceiling all the way to **`896`** experts. This unlocks **Nonuniform Per-Layer Capacity** (`KIMI_TP4_NONUNIFORM_CAPS=1`): for the same total cluster RAM budget (same average `cap`), layers with flatter, higher-entropy routing distributions receive larger resident slabs (up to `896`) while highly concentrated layers receive tighter slabs — lowering cold NVMe misses without spending extra RAM.

### Low-Latency `RawUring` Backend

The NVMe streaming runtime talks directly to the Linux kernel via `<linux/io_uring.h>` with **zero external `liburing` dependency**:

- **Fixed buffers & fixed files:** Registers all split VMM slabs (`IORING_REGISTER_BUFFERS`) and the `O_DIRECT` pack file descriptor (`IORING_REGISTER_FILES`), removing per-SQE kernel fd lookup and refcount overhead on every cold miss.
- **Bounded userspace CQ polling:** Tightens CQE harvest latency with ARM64 acquire/release barriers and bounded userspace spinning (`KIMI_TP4_URING_SPIN`) before falling back to `io_uring_enter(IORING_ENTER_GETEVENTS)`.
- **Hardware-MDTS-calibrated striping (`k = 1, 2`):** Stock DGX Spark NVMe drives (Samsung `MZALC4T0HBL1-00B07`) expose `max_hw_sectors_kb = 128` (`max_segments = 33`). For low-cardinality misses (`k = 1` and `k = 2`), the runtime submits **`12 × 128 KiB`** (`11 × 128 KiB + 1 × 112 KiB`) registered `READ_FIXED` stripes per expert (`323–474 µs` measured across all 4 Sparks for `k = 1`), and switches to `1 × 1,520 KiB` `READ_FIXED` for larger bursts (`9.0–9.7 GB/s` random at `k = 8`, `13.0–13.3 GB/s` sequential).
- **Background NVMe APST keepalive (`bg-APST = 7 ms`):** Stock drives under `power/control = auto` hit Stage-1 (`875–1,284 µs` after `25 ms` idle) and Stage-2 (`10.0–10.4 ms` after `120 ms` idle) APST sleep cliffs. A dedicated `bg-APST = 7 ms` keepalive thread holds every NVMe controller continuously in active state PS0 across decode, prefill, and idle gaps with no kernel boot-arg changes.

### In-Graph Two-Pass Hot/Cold Async Proxy (`cudaGraph`)

To preserve the monolithic 93-layer `cudaGraph` without 92 host `cudaStreamSynchronize` stalls per step, cold streaming runs through a lock-free GPU↔CPU doorbell (`Tp4ProxyDoorbell`, cache-line-separated `req_seq` / `done_seq` + 896-bit `hot_bm[14]` and `cold_bm[14]` bitmaps):

1. **`tp4_split_hot_cold_and_ring_kernel`** (`1` CTA, `256` threads, `0 B` spills): checks residency via `ld.relaxed.sys` on `slot_ptrs_l[eid]`, splits active groups into Hot and Cold queues, issues `__threadfence_system()`, and rings `st.release.sys` on `doorbell->req_seq`.
2. **Concurrent execution:** While the pinned CPU proxy fills cold misses directly into victim VMM slots via `RawUring` `READ_FIXED` and publishes `slot_ptrs_l`, the GPU immediately executes `shared_k2` and the **Hot MoE pass** into `(row, k_slot)` partials.
3. **`tp4_wait_cold_kernel`** (`1` CTA, `32` threads, `0 B` spills): exits immediately when `*d_num_cold == 0`; otherwise spins on `ld.acquire.sys` (`done_seq >= seq`) with `__nanosleep(64)` and issues `fence.acq_rel.sys`.
4. **Cold MoE pass & single fold:** Executes Cold experts into the **same** `(row, k_slot)` partial buffer (zero clearing between passes) followed by **one** final FP32 reduction — guaranteeing **0-ULP bit-identical** results vs all-RAM TP4.
5. **Deterministic 4-rank lockstep hybrid cache & fail-closed safety:** Each layer partitions its `cap_l` slots into pinned universal hot-set slots (`hotsets/tp4_hotset_universal.bin`) plus dynamic LRU slots with in-batch active-set protection. Because all 4 ranks observe identical sorted expert IDs post-`c_dr` AllGather, LRU admission/eviction stays in exact lockstep with zero extra network traffic. Any NVMe read error or over-cap fault latches fail-closed across the cluster (`KIMI_FAST_ERR_IO`) and marks `/health` unhealthy.

---

## 3. High-Throughput TP4 Prefill Pipeline

Prefill chunks sweep nearly all 896 experts per layer and would thrash decode's LRU pool if routed through decode VMM slabs. The TP4 prefill path isolates cold streaming and aligns every stage to Blackwell GB10 (`sm_121a`) compute and NVMe bandwidth:

- **`2 × 108` double-buffered async prefill scratch:** Allocates two alternating `108`-expert scratch banks completely separate from the 92 decode VMM slabs. Prefill never evicts a single decode expert, and bank `B` NVMe reads overlap asynchronously with GPU MoE compute on bank `A` (synchronized per bank via `cudaEventSynchronize` before reuse).
- **Hot-first cold-overlap superbatching:** Within each prefill MoE layer, resident hot experts execute first while the `RawUring` engine streams the first bank of cold experts in offset-sorted superbatches at sequential NVMe speed (`13.0–13.3 GB/s`), hiding cold I/O behind hot compute and alternating banks until all active experts finish.
- **`256 × 128` 3-stage Blackwell (`sm_121a`) dense GEMM:** High-occupancy 3-stage pipelined dense prefill GEMM supporting both lossless Z2B-MXFP8 materialization and Turbo weight layouts.
- **Zero-alloc Chunkwise WY KDA prefill:** Processes 69 KDA layers in 256-row slabs using fused intra/inter-chunk WY recurrence kernels that alias the pre-allocated phase-aliased prefill arena with zero dynamic device allocations (`M >= 64`, with strict error propagation so partial state updates are never replayed).
- **64-row `shared_k2` prefill:** Tiles the 12-block (`1,536` FFN) TP4 shared expert in 64-row passes with exact boundary predication and TP4-sized wide partial/btab scratch (`1,376,256` floats / `49,152` words).
- **Replicated 16K prefill KV + 4-way sharded `512K` / `1M` KV (`ctx_v6`):** Keeps short-to-medium prefill contexts (`<= 16K` tokens) locally replicated during prefill attention to eliminate cross-rank KV gather traffic, while scaling seamlessly to `512K` (`4.13 GiB/Spark`) and `1M` (`8.25 GiB/Spark`, verified `4.80–4.96 GiB` free RAM per Spark) 4-way token-page sharded exact BF16 KV (`8.25 KiB/token/Spark`) with certified lossless DSA sub-page pruning.

---

## 4. Native 24-Head Decode Kernels, Direct-to-Wire Collectives & DSpark TP4

### Native 24-Head & 6-Block Decode Kernels (`sm_121a`, `0 B` spills)

- **Native 24-head attention & dense GEMV:** Ports `AST_TIDE`, `AST_JET`, `AST_WEFT`, `L2_PF_WIDE`, and `TURBO_MLA_TC` (two-pass `16 + 8` tensor-core MLA tiling across 24 local heads) natively to TP4's `24`-head / `3,072`-KDA / `1,792`-hidden geometry alongside `MLA_RANK_PARTIAL_LSE`.
- **`fc1_6c` six-chunk MoE FC1 kernel:** Maps TP4's `768 = 6 × 128` FFN width onto `num_groups × 6` output chunks (`28` input blocks per chunk), sustaining **`225.7 GB/s`** on GB10 (**`92.8%`** of measured GB10 peak memory bandwidth).
- **`nr <= 2` Down kernel:** Dedicated low-token-per-expert MoE Down kernel targeting the sparse `nr = 1..2` active-row regime common in speculative decode and low-concurrency serving (`14` tasks per group, `2` output blocks per task).

### Direct-to-Wire RDMA Epilogues & 4-Rank `comm_v5`

- Dual-rail 200G ConnectX-7 RoCE mesh (`libibverbs`, fixed `IBV_MTU_1024`, unrolled 3-peer TP4 collectives with deterministic rank `0..3` summation order).
- **Direct-to-Wire RDMA epilogues:** Fuses final projection and reduction epilogues directly into registered RDMA send staging slots, eliminating intermediate global-memory write/read round-trips before RoCE dispatch.
- Decode slots sized to `800 KiB` (covers 24-head `M = 16` MLA partial-LSE and `32`-row DSA AllGathers with headroom), `up_ag` chunked at `<= 228` rows/slot (`1,792` BF16 cols), and prefill FP32 AllReduce chunked at `320` rows (`<= 4 MiB` slot cap).

### Native Uniform DSpark TP4 Speculative Decoding

- 5-layer GPU drafter with uniform TP4 dimensions (`24 Q / 4 KV / 3,584 inter / 40,960 local vocab`), sharded `w_fc` head compaction (`-512 MiB/Spark`), and draft-only lossless `W6A8` layer requantization.
- Combines GPU Best-First `SpecTree` (`--tree-budget 10 --spec-len 6`), root Markov shortlists (`KIMI_ROOT_MARKOV=1`), Suffix-Automaton (`SAM`) + Skeleton SAM copy drafting (`KIMI_BATCH_SAM_SKELETON_FLOOR=1`), tip-aware context drafting (`KIMI_DSPARK_CTX_WITH_TIP=1`), confidence-floor verify horizons (`KIMI_HORIZON_CONF_FLOOR=1`), adaptive batched draft trimming (`KIMI_BATCH_DRAFT_TRIM=1`), and `KIMI_LONE_DECODER_FAST_PATH=1` — all verified losslessly by the full target model in Default mode (greedy and coupled FP64 `Philox4x32` Gumbel-Max at `T > 0`).

---

## 5. Opt-In `--turbo` Mode (Profile 3 `HYBRID_TP4` & R-EDV)

`--turbo` is disabled by default and trades numerical exactness for lower memory traffic, higher resident MoE capacity (`+10` experts/layer over Default at the same preset), and sharply reduced draft-row NVMe misses:

- **Profile 3 `HYBRID_TP4` (`KIMI_TP4_TURBO_PROFILE=3`):** TP4-tuned hybrid `W4A8`/`W6A8` dense decode weight quantization converted on GPU at boot from the same `rank{r}.kimi` packs (no repack required). Frees an additional **`+798 MiB/Spark`** compared to Profile 2 `HYBRID`, directly funding larger MoE slabs (`cap = 680` at `512K`, `cap = 645` at `1M`).
- **BF16-wire MoE AllReduce (`c_ms`):** Transfers routed MoE partials over RoCE in BF16 and sums in FP32 in deterministic rank `0..3` order (`KIMI_TURBO_CMS_WIDE=1`).
- **Residency-Aware Foveated-EDV (`R-EDV`) + Adaptive Decode DynK (`85–60%`):**
  - **Exact anchors:** Root row `0` and `256` guarded control-token IDs (`KIMI_TURBO_EDV_SPECIAL_GUARD=1`) always run exact full top-16 routing outside the cap.
  - **`C = 1` Residency-Aware EDV:** Reads `slot_ptrs_l` residency (`ld.relaxed.sys`) so draft rows prioritize RAM-resident experts under the per-layer unique-expert target (`KIMI_TP4_EDV_MAX_U`) and optional `KIMI_TP4_EDV_DRAFT_HOT_ONLY=1` filter, cutting speculative NVMe cold misses dramatically.
  - **`C >= 2` Parallel `dim3(n_seg)` Union Batched EDV:** Launches one CTA per active batch segment (`dim3(n_seg)`) to evaluate per-stream residency-aware draft filtering in parallel and union the kept experts into the layer dispatch mask, preventing multi-stream draft batches from multiplying cold NVMe traffic.
  - **Cross-rank agreement:** Because residency influences `--turbo` draft pruning, `cap`, `pin`, nonuniform caps, `tp4_hotset_*.bin` digest, `tp4_boot_meta.bin` digest, and EDV/profile settings are verified across all 4 ranks in `StartupDigest` at boot (fail-closed on any mismatch).

---

## 6. Opt-In L2 NVMe Prefix Cache (`nvme_cache_v8`)

- Disabled by default (`0` directories or files created unless `--nvme-cache-dir` is passed or `KIMI_FAST_NVME_CACHE_DIR` is set on all 4 ranks in lockstep).
- Persists 256-token prefix blocks (raw token ID headers + BF16 MLA KV pages + FP32 KDA recurrent checkpoints) on each node's local NVMe SSD with `0700`/`0600` permissions, `200 GiB` default budget, `150 GiB` min-free floor (`KIMI_FAST_NVME_MIN_FREE_GIB`), `72 h` idle TTL, and `30 d` hard max age. See [running.md](running.md#7-optional-l2-nvme-prefix-cache) for privacy, retention, and purge rules.

---

## 7. Deep-Dive Engineering & Audit Documents

| Document | Contents |
|---|---|
| [TP4-ARCHITECTURE.md](TP4-ARCHITECTURE.md) | Offline memory-budget derivation, simulator envelope, and EP4 vs TP4 analysis |
| [DISK-STREAMING-ARCHITECTURE.md](DISK-STREAMING-ARCHITECTURE.md) | External NVMe MoE literature survey and GB10 streaming trade-offs |
| [TP4-STREAMING-BACKLOG.md](TP4-STREAMING-BACKLOG.md) | Vetted Top 20 streaming & capacity optimizations (and rejected ideas) |
| [TP6-TO-TP4-DEEP-AUDIT.md](TP6-TO-TP4-DEEP-AUDIT.md) | Subsystem-by-subsystem `kimi-fast` TP6 → TP4 migration map |
| [FABLE-TP4-ENGINE-REVIEW-20261214.md](FABLE-TP4-ENGINE-REVIEW-20261214.md) | Initial static engine code review |
| [FABLE-TP4-FINAL-REVIEW-20261214.md](FABLE-TP4-FINAL-REVIEW-20261214.md) | Release-gate static audit and remediation record |
| [ASTRA-63-CODEREVIEW-20261214.md](ASTRA-63-CODEREVIEW-20261214.md) | Waves 7–9 static release-gate review |
| [spark_nvme_measured_20261214.md](../results/spark_nvme_measured_20261214.md) | Live 4-Spark NVMe MDTS, `READ_FIXED`, sequential bandwidth, and APST cliff measurements |
