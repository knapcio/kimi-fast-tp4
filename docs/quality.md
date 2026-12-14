# Quality, Precision & Verification

This document defines the numerical precision contract of `kimi-fast-tp4` on **Kimi-K3.1-Pro** (`exlr8-k1p5`). It covers what is exact in the default mode, including DSpark TP4 and NVMe expert streaming, and what changes when you opt in to `--turbo`.

In short, **Default is lossless** and **`--turbo` is faster but lossy by design**.

---

## 1. Precision Contract (Default)

Relative to the published `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` checkpoint, `kimi-fast-tp4` keeps the default precision contract of the TP6 `kimi-fast` engine, spread across 4 ranks.

| Component | Precision (Default) | Notes |
|---|---|---|
| **MoE routed experts** (`hot` in VMM, `cold` streamed from NVMe) | `exlr8-k1p5` (1.5-bit Trellis, CompactExpertScales) | Bit-identical weights whether resident or streamed from `rank{r}.kimi`. FP32 accumulation. `92/92` Pre+Post-WHT sign factoring verified from `tp4_boot_meta.bin` |
| **Dense weights** (`KDA`, `MLA`, `o_proj`, dense FFN, `shared_k2`, `lm_head`) | **BF16 → MXFP8**, re-encoded to **Z2B-MXFP8** at boot | Lossless (`0`-ULP vs. plain MXFP8). Reclaims `~3.0 GiB` per rank |
| **Dense activations** | **FP8 (E4M3)** | Same as TP6 `kimi-fast` |
| **Attention & dense-FFN partial sums** | **BF16 on the wire**, summed in **FP32** | Deterministic rank order `rank 0..3` |
| **MoE & shared-expert partial sums** | **FP32 on the wire**, summed in **FP32** | Deterministic rank order `rank 0..3` |
| **MLA KV cache & DSA index keys** | **BF16**, 4-way token-page sharded | Exact certified DSA bounds |
| **KDA recurrent state & `AttnRes` mixing** | **FP32** | Exact causal decay ordering. FP32 router top-16 with deterministic expert-ID tie-breaking |

### TP4 vs. TP6 reduction order

TP4 sums partial results across `4` uniform ranks instead of `6` asymmetric ranks. The precision contract and the model distribution stay the same.

Chunked prefill and sequential decode behave the same way: 1-ULP rounding differences can compound across 93 layers and flip near-tied logits. On long free generations, TP4 output can therefore diverge from TP6 output.

---

## 2. Lossless Invariants (Default + DSpark TP4)

Every streaming and speculative optimization in default mode is exact relative to target-only, all-RAM TP4.

### NVMe streaming: 0-ULP parity inside the CUDA graph

Cold experts are read from NVMe inside the monolithic `cudaGraph`, overlapped with compute:

1. `tp4_split_hot_cold_and_ring_kernel` splits the active MoE groups into a Hot pass and a Cold pass.
2. `io_uring` `O_DIRECT` reads overlap with `shared_k2` and Hot MoE execution.
3. `tp4_wait_cold_kernel` synchronizes with `fence.acq_rel.sys`. Cold MoE then writes into the **same** `(row, k_slot)` partial buffer, with no intermediate accumulator clearing.
4. **One** final FP32 fold produces the result.

On the GPU, the output is **0-ULP bit-identical** to the synchronous eager reference. It is also bit-exact against the C++20 Q14.17 / FP32 two-pass reference oracle in `tests/test_tp4_kernels_and_backend.cpp`.

### DSpark TP4: bit-exact greedy decode

The native uniform TP4 DSpark drafter (`24 Q / 4 KV / 3,584 inter / 40,960 vocab`) proposes candidate trees with draft-only `W6A8` layer weights, which frees `440.0 MiB` per rank. The full target model verifies every draft token.

The check ran on 4 live Sparks at `T = 0`. Default + DSpark TP4 (`KIMI_FAST_DSPARK=1`) matched target-only decode (`KIMI_FAST_DSPARK=0`, `--no-draft`) **100% character-for-character** on every verified prompt: math, Python, English prose and multilingual. Decode was `1.50×–2.53×` faster.

### Zero-dequant re-sharding and boot integrity

- `tools/tp6_to_tp4_packer.cpp` re-shards all 7 `pack_v6` sections without dequantization and checks incremental XXH64 digests across every section.
- At startup, every rank validates all `92/92` `SignTail` tables in `tp4_boot_meta.bin` against its local `rank{r}.kimi` pack before opening `/health`.

### Deterministic lockstep expert cache

- After the `c_dr` AllGather, all 4 ranks see the same sorted active expert IDs. They make identical LRU admission and eviction decisions in lockstep, with in-batch active-set protection.
- Prefill sweeps all 896 experts through a dedicated `95 MiB` scratch slab. These sweeps never evict decode-resident experts and never change decode LRU state.

### Fail-closed I/O

On any `io_uring` read error, `tp4_wait_cold_kernel` latches `d_fault_out` and zeroes `*d_num_cold`, so no kernel ever dereferences `nullptr`. The engine aborts the step and latches `/health` unhealthy.

---

## 3. Verification Gates

### Offline and build gates

| Gate | Scope | Result |
|---|---|---|
| **Python & C++20 ASan/UBSan suite** (`make test`) | Geometry, zero-dequant `TP6 -> TP4` round trip, 4-rank lockstep LRU/LFU (`500` steps), two-phase NVMe proxy (`472` batches / `1,464` experts), MLA `16+8` (`max_err = 1.49e-8`), MoE 2-pass 0-ULP oracle, `comm_v5` 4-rank `c_dr`/`c_up`, SM121a SMEM bounds | **PASS**: `16/16` Python + `7/7` C++20 ASan/UBSan, `0` warnings under `-Wall -Wextra -Werror` |
| **CUDA compile & sanitizer** (`sm_121a`) | Full TP4 `build/libkimi_fast.so` + `build/kimi_pack_v6`, including `fc1_6c`, 1-OB `down_6k`, Direct-to-Wire RDMA (`Z2B`/`W4A8`/`W6A8`), parallel `dim3(n_seg)` EDV, 1-pass AttnRes, `24H` `AST_TIDE`/`TURBO_MLA_TC` | **`0` errors, `0 B` register spills**. `z2b-spill-check` PASS (`37` entry functions). `compute-sanitizer` `memcheck` + `synccheck`: `0` errors on the newest kernels. `621/621` GPU RDMA staging tests and `3/3` CUDA Graph replay PASS |
| **Independent code audits** | Two full-diff audits of the TP4 kernels, the packer and the fail-closed invariants | **All fixes landed**: `10` P0 blockers and the P1 findings from one audit, plus the P0/P1 findings from the other |

### Live gates (Default, 4× DGX Spark)

| Gate | Scope | Result |
|---|---|---|
| **DSpark TP4 vs. target-only** (`T = 0`) | Default + DSpark TP4 vs. `--no-draft` on all 4 Sparks | **100% character-exact** on every verified prompt |
| **`speedbench quick` + quality guard** | 30 broad international prompts + 30 deterministic arithmetic, fact, format, code and multilingual checks + 2 sentinels (`cap=665`, `pin=200`, `nonunif=1`, `512K` KV) | **`30/30` PASS** (`0` failed), **`2/2` identical `T = 0` sentinels**, `22.6 tok/s` geomean (`22.50` median) |
| **8K needle-in-a-haystack** | Exact retrieval at `7,137` tokens: cold prefill (`32.23 s`, `221.4 tok/s`) and warm prefix-cache reuse (`2.78 s`, `2,570 tok/s`) | **PASS** on both cold and warm |

---

## 4. Reproducibility

Default mode follows the `kimi-fast` reproducibility contract.

**Guaranteed.** A `T = 0` request that runs alone from admission to completion gives the same output tokens across runs when these all match:

- the build
- the `cap` / `pin` / hot-set configuration
- the prefix-cache state

**Not guaranteed.**

- **Concurrent batching (`C > 1`).** Batched kernels can round differently depending on batch composition and arrival timing.
- **Prefix-cache chunk boundaries.** A prefix cached under a different chunk layout can shift 1-ULP rounding across 93 layers.
- **Different builds**, or **`T > 0` without a fixed `seed`**.

---

## 5. Opt-In `--turbo` Quality Contract

`--turbo` is **opt-in and lossy by design**. None of the exactness guarantees in Section 2 apply when it is enabled.

| Change | What it does |
|---|---|
| **Profile 3 `HYBRID_TP4` dense decode weights** (`KIMI_TP4_TURBO_PROFILE=3`, the `--turbo` default) | `281` `W4A8` tensors (`4.66 GiB`) + `188` `W6A8` tensors (`0.93 GiB`) + `W6A8` `lm_head` (`218.8 MiB`). Releases `10.91 GiB` of `SEC_DENSE`, which is `+798 MiB` more headroom than Profile 2 |
| **BF16-wire MoE AllReduce** (`c_ms`, `KIMI_TURBO_CMS_WIDE=1`) | Routed MoE partials cross RoCE in BF16, then go through FP32 rank-ordered summation |
| **Residency-Aware Foveated EDV (R-EDV)** | `U_max = 28` at `C = 1`. At `C >= 2`, a parallel `dim3(n_seg)` EDV takes the union of experts across streams |
| **Adaptive Decode DynK** | `85–60%`, layers `9..84` |

**How routing changes.** Row `0` (the root) keeps full exact top-16 routing outside the cap. Guarded control-token windows do too (`256` control token IDs, `KIMI_TURBO_EDV_SPECIAL_GUARD=1`).

Within the cap, non-guarded draft rows prefer resident experts. With the opt-in `KIMI_TP4_EDV_DRAFT_HOT_ONLY=1`, they use hot experts only. Either way, accepted draft tokens and bonus tokens can differ from Default mode.

### Live `--turbo` verification

All checks ran on 4× DGX Spark with `cap=675`, `pin=200`, `nonunif=1` and `512K` KV.

| Check | Result |
|---|---|
| **`speedbench quick`** (30 broad international prompts) | **`32.3 tok/s` geomean** (`32.21` median, peak **`45.7 tok/s`**), `0` failed requests, **`1,350 ms`** median short TTFT |
| **30-item quality guard** | **`30/30` PASS** (`arith-01..11`, `fact-01..08`, `format-01..07`, `code-01..03`, `lang-01`) |
| **8K needle-in-a-haystack** (`7,137` tokens) | **PASS**. Cold prefill **`292.8 tok/s`** (`24.37 s`), warm prefix cache **`3,288 tok/s`** (`2.17 s`) |
| **Concurrency** | `C = 4`: **`42.35 tok/s`** aggregate. `C = 8`: **`49.31 tok/s`** aggregate |
| **`1M` context preset** | `1,048,576` KV/ctx, `cap=645`, with `--nvme-cache-dir`, verified live (`4.80–4.96 GiB` free per Spark) |

Run your own domain quality gate before you rely on `--turbo` in production.
