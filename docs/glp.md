# Weightless GLP for Kimi K3.1 Pro (TP4)

`kimi-fast-tp4` inherits full Weightless GLP (GGUF Layer Projection) runtime support from `kimi-fast v1.8.0` in both **Default (Lossless)** and **`--turbo`** modes, parameterized by `KIMI_TP_RANKS=4` across prefill, decode, continuous batching, and `--nvme-cache-dir` namespacing.

> **TP4 note:** External `.glp` files without a `glp.manifests` field work directly on TP4 (`--glp`, `--glp-base`, `--glp-alpha`). Files carrying a 6-rank TP6 `glp.manifests` list should either be collected natively on TP4 (`kimi_fast_init_collector`) or have `glp.manifests` cleared before use on 4 ranks.

GLP (GGUF Layer Projection) is the steering-vector format of [Weightless](https://github.com/msuiche/weightless)
by Matt Suiche. The format, the reader rules and the projection come from that project.
The reader in `src/kimi_glp.cpp` is written from its specification.
No Weightless code is included.

- **Opt-in.** GLP is off by default. Without the GLP flags no projection runs.
- **No direction files ship.** This repository contains no GLP vectors. You supply the file.
- **The vector is your responsibility.** A direction is specific to a model and checkpoint. Choosing,
  deriving and evaluating a vector for your model is up to the operator.
- **The published K3 vector was made for Kimi-K3**, not for Kimi-K3.1-Pro. We ran it on K3.1-Pro
  only to measure speed and task results (below).
- **No claim about refusals.** We did not measure how a vector changes refusals. Check that yourself.

The checkpoint, packed weights and drafter files stay unchanged.

## Release measurements

With alpha zero in default mode, all 32 quick outputs and 30 guard answers matched GLP off,
and the tool-call checks passed. `--turbo` was not checked at alpha zero.

With the published Kimi-K3 vector
[`GLP-92-L1-92-a1.0`](https://huggingface.co/msuiche/Kimi-K3-abliterated-cyber-GLP-92-L1-92-a1.0)
at alpha 1, one run each, against the same build without GLP:

| | Default, off | Default, GLP | `--turbo`, off | `--turbo`, GLP |
|---|---:|---:|---:|---:|
| Quality guard | 30/30 | 30/30 | 30/30 | 30/30 |
| Tool calls, HTTP and streaming | 8/8, 8/8 | 8/8, 8/8 | 8/8, 8/8 | 8/8, 8/8 |
| Quick, median tok/s | 38.50 | 38.82 | 46.63 | 45.54 |
| Short prose, median tok/s | 38.67 | 37.27 | 44.56 | 43.51 |
| RealMark lane 1, exact tasks | 15/16 | 15/16 | 15/16 | 15/16 |
| RealMark lane 1, wall time, s | 455.7 | 461.4 | 419.0 | 454.7 |

GLP costs about 2 to 4% of decode speed, mostly because DSpark drafts are accepted a little less often.
With `--turbo`, GLP also turns off the merged prefill for follow-up turns, so long agentic sessions
lose more: RealMark took 454.7 s instead of 419.0 s.
The answers differ from GLP off, as expected.

## Offline checks

Run from the repository root. The reader and CPU reference use C++17.
The optional lab test uses Python, NumPy and safetensors, and compiles a mock collector with the public C header.

```sh
make test-glp-host
python3 bench/test_glp_lab.py
```

With a copy of the published K3 vector, set `GLP_FILE` for the additional pinned fixture test.
Use `build/test_glp_reader_host --inspect FILE [--alpha A]` for other vectors.
The reader accepts project mode, rank one, post-layer residuals, GGUF v3 with GLP v1 or v2 metadata
and a verified content hash. See [the precise reader profile](../include/kimi_glp.h).
The lab test checks exact directions from synthetic data, invalid records, and alpha-dependent cache identity.

## Server configuration

Build the library (with `KIMI_VISION=0`, since GLP is text-only) and Rust front from the same checkout.
GLP is off by default. Stage the same `.gguf` vector at an identical absolute path on all 4 ranks and pass
the three flags to `kimi-serve` on every rank (or via `EXTRA_ARGS` in `scripts/tp4_cluster_start.sh`).
The path, revision and example name below are placeholders:

```sh
./build/kimi-serve \
  --model-dir /path/to/model \
  --pack-dir /path/to/tp4-pack \
  --rank "$RANK" --world-size 4 \
  --glp /vectors/example.gguf \
  --glp-base kindlingai/Kimi-K3.1-Pro-exlr8-k1p5@REVISION \
  --glp-alpha 0
```

- The front accepts the same three flags. The launcher checks the whole-file SHA-256 on all ranks before launch.
  The library checks tensor bytes and exchanges the effective projection digest on startup.
- `--glp-base` acknowledges the GGUF metadata. Use the complete revision when known. External files can
  declare any model, so this alone cannot establish compatibility. Files made by this lab also pin the
  ordered pack manifest XXH64 values. Each rank checks its own. Zero means no pack fingerprint was available.
  A repack may change this identifier. No automatic transfer from K3 to K3.1 has been validated.
- Without an override, the file supplies alpha. A value of zero includes a no-op kernel in the graph for
  every selected layer. Change the vector or alpha by restarting all ranks. Omit all GLP flags to return to stock.
- Add `--turbo` to the same command for turbo with GLP. Both modes can use the same file.
  You can set a different alpha at each boot. Evaluate the strength separately for each mode.
  The combined mode requires `kimi_fast_init_glp_turbo` and passes the same special token IDs as
  regular turbo. A missing symbol fails startup. Legacy, turbo-only and GLP-only launches retain their ABI.
- The RAM cache is process-local. GLP uses a separate NVMe directory under
  `glp-v1-<full stack SHA-256>/<local pack manifest>/` and a nonzero namespace in block keys and headers.
  Turbo with GLP uses the separate prefix `glp-turbo-v1-` even for identical vectors and strengths.
  Each namespace has a separate disk budget. Watch free space during sweeps.

## Capture and export

Use a **dedicated** lab boot only during a separate test window. The collector has no HTTP listener.
It runs a fresh v7 single-stream prefill at position zero for each example, outside scheduler lookup and
publication. DSpark and steering are off. Each sample records the last prompt token after each of 93 layers.
The collector does not collect mean activations or images.

Prepare a private JSONL file on rank zero. Each line contains a unique `id` (letters, digits, underscore
or hyphen), a `label` of `positive` or `negative`, and `tokens`, a list of token IDs from the exact chat
template including its generation prefix. Use the same template, language and reasoning mode across groups.
Keep a separate set of evaluation prompts. For a plumbing check, contrast two benign response styles.
An unrelated difference in topic, length or language can dominate the result.

Run `python3 scripts/glp_lab.py capture --help` for arguments. Each of the six processes needs
`--rank`, the same ordered `--peers`, `--verbs`, `--model` directory and `--lib` path.
Rank zero also takes `--input` for JSONL, a new private `--out` directory, and `--revision` for the
40-character commit of the quantized checkpoint. The revision is operator-supplied.
Use 9 to 8192 tokens per prompt with default settings. A sharded KV configuration limits the standalone
prefill pool to 4096 tokens. The native call rejects prompts above its actual capacity.
The collector requires a complete six-rank control channel and checks unique row ownership for every layer.
The saved activations may reveal prompt content. Keep them private.

After capture, derive a candidate locally with the same Python dependencies as the lab test.

```sh
python3 scripts/glp_lab.py derive --input ./private-rows --out ./candidate.gguf \
  --first 1 --last 92 --contrast "brief vs detailed response style"
build/test_glp_reader_host --inspect ./candidate.gguf
```

The example range is inclusive and zero-based. The exporter computes group means in FP64, normalizes
the difference separately for each layer and writes FP32 directions. It refuses incomplete captures,
mixed binary or checkpoint identities, duplicate token hashes, empty groups and zero differences.
The example range and file alpha are starting values, not tuned settings.

## Selecting individual layers

K3.1 updates the active AttnRes block over 12 layers. The collector and projection both see the
current block buffer. To compare the last layer of each complete block with the default range,
reuse the same captures and export a second file.

```sh
python3 scripts/glp_lab.py derive --input ./private-rows --out ./blocks.gguf \
  --layers 11,23,35,47,59,71,83 --contrast "brief vs detailed response style"
build/test_glp_reader_host --inspect ./blocks.gguf --alpha 0.5
```

Indices are zero-based. The exporter sorts the list, rejects duplicate or out-of-range layers,
and forbids mixing a list with `--first` or `--last`. Layer 92 ends the final partial block.
Add it explicitly to include that block. The example is a comparison arm and has no measured
quality advantage. The file still defaults to alpha 1. Inspection leaves the file unchanged.

## Paired checks on saved results

Use the same server build, tokenizer, checkpoint, batch flags and runtime mode for each pair.
Keep the launch logs to confirm the modes and the GLP stack hash. Obtain two independent
speedbench quick runs with greedy C=1, tools, the 30-item guard and `--keep-text`.
Protect these files because they contain model responses. Compare each mode separately.

```sh
python3 -B scripts/glp_compare.py standard.json standard-alpha0.json
python3 -B scripts/glp_compare.py turbo.json turbo-alpha0.json
python3 -B scripts/glp_compare.py standard.json standard-candidate.json --report-only
```

Exit 0 means matching recorded outputs, or a completed comparison when report-only is
explicitly selected. Exit 1 indicates an output mismatch. Exit 2 indicates missing or
incompatible evidence, including a failed guard, and applies even to report-only.
Check `recorded_outputs_equal` in the report. It covers reasoning, final text, tool calls,
completion counts, stop reasons and hashes, including sentinel and quality responses.
The script checks matched input settings and reported cache counts. It cannot verify
launch flags, prompts beyond the recorded identifiers, or raw token identity. Run the
dedicated tool-call, streaming, cache and token-level comparisons separately.

Performance summaries exclude sentinels. DSpark acceptance is total accepted drafts
divided by total proposed drafts. Tokens per step use the summed decode tokens and engine
steps. A nonzero steering vector intentionally changes the model computation. Evaluate
such runs separately from the alpha-zero identity control.

## Runtime and checks before use

The CUDA kernel operates on a complete 7168-element BF16 AttnRes row after its FFN write. It subtracts
`alpha * dot(row, d) * d` using an FP32 reduction before DSpark taps or the next normalization.
Ping-pong halves run on the side stream before the next layer consumes them. The fallback handles both
packed halves on the main stream. Padded graph rows use the device active count.

1. Build and run `build/test_glp_gpu` on an available GB10. It compares 192 graph replays to the CPU tree.
2. Compare default to default + alpha zero and turbo to turbo + alpha zero separately.
   Use a fixed greedy corpus with cold and warm prefixes across single, batched,
   mixed and tree decode. Include 511, 512 and 513 token prefills and chunk boundaries. Test a synthetic
   nonzero basis vector separately. Identity alone cannot expose a missing projection.
3. Check rejection of inconsistent files and alpha across ranks, and cache isolation after restart.
4. Evaluate a K3.1-specific candidate against stock, alpha zero and random directions. Measure unwanted refusals
   on benign prompts, held-out accuracy, tool-call syntax and task completion, DSpark accepted tokens per step,
   time to first token, generation throughput and total elapsed time. Treat any effect as unknown until you measure it.
