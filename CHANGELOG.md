# Changelog

All notable releases of `kimi-fast-tp4` (4× NVIDIA DGX Spark, native TP4 + in-graph NVMe `io_uring` expert streaming) are recorded here.

For the 6-node upstream history (`v0.1.0-alpha` through `v1.8.0`), see the upstream [`kimi-fast` changelog](https://github.com/knapcio/kimi-fast/blob/main/CHANGELOG.md).

## v1.0.0 (2026-12-14)

Initial public release bringing Kimi-K3.1-Pro (`2.8T`, `exlr8-k1p5` 1.5-bit Trellis MoE) + DSpark from 6× down to **4× NVIDIA DGX Spark** (`512 GB` total unified RAM) with in-graph NVMe `io_uring` expert streaming, up to `1M` context, vision support, and opt-in Weightless GLP.

### Verified 4× DGX Spark Performance (`512K` default preset, `T=0`, thinking ON)

| Metric | Default (lossless) | `--turbo` (opt-in) |
|---|---:|---:|
| `speedbench quick` geomean / median | **`22.6` / `22.5` tok/s** | **`32.3` / `32.2` tok/s** |
| Peak single prompt | `29.9` tok/s | `45.7` tok/s |
| Agentic / Structured / Code / Prose | `26.5` / `25.5` / `22.7` / `21.8` tok/s | `36.0` / `38.0` / `33.7` / `30.7` tok/s |
| Median TTFT (`speedbench quick`) | `1,768` ms | `1,350` ms |
| Cold `8K` prefill (NIAH PASS) | `221.4` tok/s (`32.23 s`) | `292.8` tok/s (`24.37 s`) |
| Cold `16K` prefill | — | `293.7` tok/s (`54.62 s`) |
| Warm `8K` prefix-cache TTFT (NIAH PASS) | `2,570` tok/s (`2.78 s`) | `3,288` tok/s (`2.17 s`) |
| Multi-stream decode (`C=4` / `C=8`) | `30.4` tok/s / — | `42.4` / `49.3` tok/s |
| Quality guard (`speedbench-guard-v1`) | **`30/30`** (`2/2` identical `T=0` sentinels) | **`30/30`** |
| Cluster cold boot / free RAM per Spark | `28 s` / `3.20–4.09 GiB` | `25 s` / `3.03–3.88 GiB` |
| `1M` context preset (`--preset 1m`) | `22 s` boot / `4.80–4.96 GiB` free RAM | supported |

Raw `speedbench quick` JSON outputs: [`results/kimi_fast_tp4_default_quick.json`](results/kimi_fast_tp4_default_quick.json), [`results/kimi_fast_tp4_turbo_quick.json`](results/kimi_fast_tp4_turbo_quick.json). Hardware NVMe measurements: [`results/spark_nvme_measured_20261214.md`](results/spark_nvme_measured_20261214.md).

### Highlights

- **Native 100% uniform TP4 geometry:** 24 attention heads/rank, 6-block MoE (`768` FFN), 12-block `shared_k2` (`1,536` FFN), uniform `40,960` vocab, and uniform DSpark TP4 (`24 Q / 4 KV / 3,584` inter) with zero ragged shard asymmetry. See [docs/architecture.md](docs/architecture.md).
- **In-graph NVMe `io_uring` expert streaming:** Split registered `HOST_NUMA` VMM slabs (`512 + rem`, every `IORING_REGISTER_BUFFERS` iovec `< 1 GiB`), nonuniform per-layer expert capacities (`512..850` experts/layer, `0 B` extra RAM, cutting held-out misses by `37–45%`), MDTS-aligned `12 × 128 KiB` (`k=1`) / `1 × 1520 KiB` (`k >= 2`) `READ_FIXED` reads, `7 ms` APST keepalive, and universal 64-prompt international hotset ([`hotsets/tp4_hotset_universal.bin`](hotsets/tp4_hotset_universal.bin)).
- **Packing tools:** Direct single-pass Hugging Face packer (`kimi_pack_v6 --world-size 4`, `~855 MiB` peak RAM) and zero-dequant TP6 → TP4 re-sharder ([`tools/tp6_to_tp4_packer.cpp`](tools/tp6_to_tp4_packer.cpp), `< 64 MiB` peak RAM) plus [`scripts/build_tp4_boot_meta.py`](scripts/build_tp4_boot_meta.py). See [docs/running.md](docs/running.md).
- **GB10 `sm_121a` kernels (`0 B` register spills):** `fc1_6c` (`225.7 GB/s`), specialized `nr<=2` 1-OB `down_6k` (`234.0 GB/s` codes-only), Direct-to-Wire RDMA staging epilogues for `Z2B` and `W4A8`/`W6A8`, native 24-head `AST_TIDE` / `AST_JET` / `AST_WEFT` / `TURBO_MLA_TC`, single-pass register-cached AttnRes (`M=7..48`), and row-sharded `SEC_EMBED`.
- **Fast prefill & concurrency:** `2×108` double-buffered async NVMe prefill scratch, hot-first cold-overlap superbatching, `256×128` 3-stage Blackwell GEMM, zero-alloc chunkwise WY KDA, replicated prefill KV up to `16K` (`KIMI_TP4_LEGACY_CTX_CAP=16384`), and parallel `dim3(n_seg)` cross-stream union batched EDV (`C >= 2`).
- **Full `v1.8.0` serving stack:** OpenAI-compatible `kimi-serve` bound to `127.0.0.1:8199` on rank 0, `512K` default & `1M` context presets, continuous batching (`C=1..16`), opt-in L2 NVMe prefix cache (`--nvme-cache-dir`), and opt-in Weightless GLP (`--glp`, [docs/glp.md](docs/glp.md)).
