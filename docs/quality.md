# Quality, Precision & Verification

This document defines the numerical precision contract for `kimi-fast-tp4` on **Kimi-K3.1-Pro (`exlr8-k1p5`)**, what is guaranteed lossless in the default mode (including DSpark TP4 and NVMe streaming), and what changes when you opt in to `--turbo`.

---

## 1. Precision Contract (Default Mode)

Relative to the published `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` checkpoint, `kimi-fast-tp4` preserves the exact TP6 `kimi-fast` default precision contract across 4 ranks:

| Component | Precision in `kimi-fast-tp4` (Default) | Notes |
|---|---|---|
| **MoE routed experts** (`hot` in VMM & `cold` streamed via NVMe) | `exlr8-k1p5` (1.5-bit Trellis, CompactExpertScales) | Identical bit-exact weights whether resident or streamed from `rank{r}.kimi`; FP32 accumulation; `92/92` Pre+Post-WHT sign factoring verified from `tp4_boot_meta.bin` |
| **Dense weights** (`KDA`, `MLA`, `o_proj`, dense FFN, `shared_k2`, `lm_head`) | **BF16 → MXFP8**, re-encoded to **Z2B-MXFP8** at boot | Lossless (`0`-ULP vs plain MXFP8); reclaims `~3.0 GiB/rank` |
| **Dense activations** | **FP8 (E4M3)** | Identical to TP6 `kimi-fast` |
| **Attention & dense-FFN partial sums** | **BF16 on the wire**, summed in **FP32** | Deterministic rank order `rank 0..3` |
| **MoE & shared-expert partial sums** | **FP32 on the wire**, summed in **FP32** | Deterministic rank order `rank 0..3` |
| **MLA KV cache & DSA index keys** | **BF16**, 4-way token-page sharded | Exact certified DSA bounds |
| **KDA recurrent state & `AttnRes` mixing** | **FP32** | Exact causal decay ordering; FP32 router top-16 with deterministic expert-ID tie-breaking |

> Note on TP4 vs TP6 floating-point reduction order: TP4 sums partial results across `4` uniform ranks instead of `6` asymmetric ranks. Just like chunked prefill vs sequential decode, 1-ULP rounding differences across 93 layers can flip near-tied logits on long free generations, while preserving the same precision contract and model distribution.

---

## 2. Lossless Invariants (Default + DSpark TP4)

Within the precision contract above, every TP4 streaming and speculative optimization in Default mode is exact relative to target-only all-RAM TP4:

1. **0-ULP GPU `cudaGraph` Async NVMe Streaming Parity:**
   - Inside the monolithic `cudaGraph`, `tp4_split_hot_cold_and_ring_kernel` splits active MoE groups into Hot and Cold passes and overlaps `io_uring` `O_DIRECT` reads with `shared_k2` + Hot MoE execution; `tp4_wait_cold_kernel` synchronizes with `fence.acq_rel.sys` before executing Cold MoE into the **same** `(row, k_slot)` partial buffer (with zero intermediate accumulator clearing) followed by **one** final FP32 fold.
   - Verified **0-ULP bit-identical** on GPU against the synchronous eager reference (and verified bit-exact in the C++20 Q14.17 / FP32 two-pass reference oracle `tests/test_tp4_kernels_and_backend.cpp`).
2. **Bit-Exact Greedy (`T = 0`) Parity with DSpark TP4:**
   - The native uniform TP4 DSpark drafter (`24 Q / 4 KV / 3,584 inter / 40,960 vocab`) uses draft-only `W6A8` layer weights (`440.0 MiB` freed per rank) to propose candidate trees, while the full target model verifies every draft token.
   - **Live 4-Spark verification (Stage 7a vs Stage 5b):** Default + DSpark TP4 (`KIMI_FAST_DSPARK=1`) matched target-only (`KIMI_FAST_DSPARK=0`, `--no-draft`) **100% character-for-character** at `T = 0` across all verified prompts (math, Python, English prose, multilingual) while accelerating decode by `1.50×–2.53×`.
3. **Zero-Dequant Bit-Exact `TP6 -> TP4` Re-Sharding & Boot Integrity:**
   - `tools/tp6_to_tp4_packer.cpp` re-shards all 7 `pack_v6` sections without dequantization and checks incremental XXH64 digests across every section.
   - At startup, every rank validates all `92/92` `SignTail` tables in `tp4_boot_meta.bin` against its local `rank{r}.kimi` pack before opening `/health`.
4. **Deterministic 4-Rank Lockstep Cache & Prefill Isolation:**
   - All 4 ranks observe identical sorted active expert IDs post-`c_dr` AllGather and apply identical LRU admission/eviction decisions in lockstep with in-batch active-set protection.
   - The dedicated `95 MiB` prefill scratch slab guarantees prefill sweeps of all 896 experts never evict decode-resident experts or alter decode LRU state.
5. **Fail-Closed Error Handling:**
   - On any `io_uring` read error, `tp4_wait_cold_kernel` latches `d_fault_out` and zeroes `*d_num_cold` so no kernel ever dereferences `nullptr`; the engine aborts the step and latches `/health` unhealthy.

### Verified Offline & Live Gates

| Gate | Scope | Verified Result |
|---|---|---|
| **Offline Python & C++20 ASan/UBSan Suite (`make test`)** | Geometry, zero-dequant `TP6 -> TP4` round-trip, 4-rank lockstep LRU/LFU (`500` steps), two-phase NVMe proxy (`472` batches / `1,464` experts), MLA `16+8` (`max_err = 1.49e-8`), MoE 2-pass 0-ULP oracle, `comm_v5` 4-rank `c_dr`/`c_up`, SM121a SMEM bounds | **PASS (`16/16` Python + `7/7` C++20 ASan/UBSan, `0` warnings under `-Wall -Wextra -Werror`)** |
| **CUDA Kernel Compile & Sanitizer (`sm_121a`, `b14fa90`)** | Full TP4 `build/libkimi_fast.so` + `build/kimi_pack_v6` including Waves 2–10E (`fc1_6c`, 1-OB `down_6k`, Direct-to-Wire RDMA `Z2B`/`W4A8`/`W6A8`, parallel `dim3(n_seg)` EDV, 1-pass AttnRes, `24H` `AST_TIDE`/`TURBO_MLA_TC`) | **`0` errors, `0 B` register spills; `z2b-spill-check` PASS (`37` entry functions); `compute-sanitizer memcheck + synccheck` 0 errors on Wave 10B/10D; 621/621 GPU RDMA staging tests + 3/3 CUDA Graph replay PASS** |
| **Independent Code Audits (Fable 5.2 + Codex Astra 6.3 High)** | Full diff audit across Waves 2–9 + packer + fail-closed invariants | **All 10 Astra P0 blockers + P1 fixes + Fable P0/P1 fixes landed in `731fc92..b14fa90`** |
| **Live 4-Spark Stage 7a vs Stage 5b (`T = 0`)** | Default + DSpark TP4 vs target-only on `Spark_01..Spark_04` | **100% character-exact match** across all verified prompts |
| **Full `speedbench quick` + 30-item quality guard (Default `b14fa90`)** | 30 broad international prompts + 30 deterministic arithmetic, fact, format, code & multilingual checks + 2 sentinels (`cap=665`, `pin=200`, `nonunif=1`, `512K` KV) | **`30/30 PASS` (`0` failed), `2/2` identical `T = 0` sentinels, `22.6 tok/s` geomean (`22.50` median)** |
| **8K Context Needle-in-a-Haystack (Default `b14fa90`)** | Exact retrieval at `7,137` tokens across cold prefill (`32.23 s`, `221.4 tok/s`) and warm prefix-cache reuse (`2.78 s`, `2,570 tok/s`) | **PASS (Cold & Warm exact retrieval verified)** |

---

## 3. Reproducibility

Matches the `kimi-fast` default-mode reproducibility contract:

- **Guaranteed:** A `T = 0` request running alone from admission to completion on the same build, `cap`/`pin`/hot-set configuration, and prefix-cache state produces the same output tokens across runs.
- **Not guaranteed:**
  - **Concurrent batching (`C > 1`):** Batched kernels can round differently depending on batch composition and arrival timing.
  - **Prefix-cache chunk boundaries:** Restoring a prefix cached under a different chunk layout can shift 1-ULP rounding across 93 layers.
  - **Different builds or `T > 0` without a fixed `seed`.**

---

## 4. Opt-In `--turbo` Quality Contract

`--turbo` is **opt-in and lossy by design**. Nothing in Section 2's exactness guarantee applies when `--turbo` is enabled:

- **Profile 3 `HYBRID_TP4` dense decode weights (`KIMI_TP4_TURBO_PROFILE=3`, default for `--turbo`):** `281` `W4A8` (`4.66 GiB`) + `188` `W6A8` (`0.93 GiB`) dense tensors plus `W6A8` `lm_head` (`218.8 MiB`), releasing `10.91 GiB` of `SEC_DENSE` (`+798 MiB` additional headroom over Profile 2).
- **BF16-wire MoE AllReduce (`c_ms`):** Routed MoE partials cross RoCE in BF16 before FP32 rank-ordered summation (`KIMI_TURBO_CMS_WIDE=1`).
- **Residency-Aware Foveated-EDV (`U_max = 28` for `C = 1`, parallel `dim3(n_seg)` cross-stream union EDV for `C >= 2`) + Adaptive Decode DynK (`85–60%`, layers `9..84`):** Row `0` (root) and guarded control-token windows (`256` control token IDs, `KIMI_TURBO_EDV_SPECIAL_GUARD=1`) keep full exact top-16 routing outside the cap; non-guarded draft rows prioritize resident experts within the cap (or strict hot-only via opt-in `KIMI_TP4_EDV_DRAFT_HOT_ONLY=1`), which can alter accepted draft tokens and bonus tokens relative to Default mode.

**Live `--turbo` verification on 4× DGX Spark (`b14fa90`, `cap=675`, `pin=200`, `nonunif=1`, `512K` KV):**
- **`speedbench quick` (30 broad international prompts):** **`32.3 tok/s` geomean** (`32.21` median, peak **`45.7 tok/s`**), `0` failed requests, **`1,350 ms`** median short TTFT.
- **30-item quality guard:** **`30/30 PASS`** (`arith-01..11`, `fact-01..08`, `format-01..07`, `code-01..03`, `lang-01`).
- **Long-context & concurrency:** `7,137`-token cold prefill at **`292.8 tok/s`** (`24.37 s`), warm prefix cache at **`3,288 tok/s`** (`2.17 s`), `C = 4` **`42.35 tok/s`** aggregate, `C = 8` **`49.31 tok/s`** aggregate, and `1M` context preset (`1,048,576` KV/ctx, `cap=645`) + `--nvme-cache-dir` verified live (`4.80–4.96 GiB` free/Spark).
- Run your own domain quality gate before relying on `--turbo` in production.
