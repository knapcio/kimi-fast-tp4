# Run-time policy file and step trace

Three host-side build switches, all default `0` (a build without them is the plain `stack/v160` library; with them on,
the device code is unchanged too: `cuobjdump -sass` of `build/libkimi_fast.so` is identical once the
`_GLOBAL__N__<hash>_` names are normalised).

| Switch | Run time | Agreement |
|---|---|---|
| `KIMI_POLICY_FILE` | `KIMI_FAST_POLICY=<path>` or `kimi-serve --policy-file <path>`, on every rank | the policy-file revision of the decision-policy version (+20; bit 31 is the `v1.6.1` turbo control policy), then the `KIMIPL01` record, last of the records after the digest |
| `KIMI_STEP_TRACE` | `KIMI_FAST_TRACE=<path>` or `kimi-serve --step-trace <path>`, rank 0 only | none (no decision reads it) |
| `KIMI_HORIZON_CTX_BANDS` (needs `KIMI_POLICY_FILE`) | the `horizon.band*`, `horizon.j_only`, `horizon.extend_margin` keys | the policy record (its `compiled` word and the band table) |

```
make -j14 build/libkimi_fast.so 'EXTRA_CXXFLAGS=-DKIMI_POLICY_FILE=1 -DKIMI_STEP_TRACE=1'
make -j14 build/libkimi_fast.so 'EXTRA_CXXFLAGS=-DKIMI_POLICY_FILE=1 -DKIMI_STEP_TRACE=1 -DKIMI_HORIZON_CTX_BANDS=1'
```

## Policy file (`src/kimi_policy.h`)

One `key=value` per line, `#` starts a comment. Keys not given keep their compiled value, which is today's constant,
so a `KIMI_POLICY_FILE` build without a file (or with an empty one) takes exactly the decisions of the build without
the switch. Unknown or repeated keys, malformed numbers, values out of range and the cross-field rules (cost pairs
must keep the step positive at one row, `min_rows`, `low_conf_rows` <= `default_rows` <= `max_rows` <= 16, dynamic K
breakpoints increasing by more than twice the hysteresis) fail the boot with the line and the reason.

| Key | Default | Meaning |
|---|---|---|
| `horizon.step_ms`, `horizon.row_ms` | 94.6, 7.0 | C=1 verify cost at `default_rows` launched rows, and per launched row (`KIMI_HORIZON_STEP_MS` / `_ROW_MS`) |
| `horizon.turbo_step_ms`, `horizon.turbo_row_ms` | 75.3, 4.05 | the same under `--turbo` Foveated-EDV |
| `horizon.default_rows`, `low_conf_rows`, `min_rows`, `max_rows` | 6, 4, 3, 12 | rows without decisive evidence, with a weak confidence head, the early-exit floor, the extension ceiling (<= 16) |
| `horizon.low_conf`, `horizon.deep_conf` | 0.35, 0.80 | confidence-head gates (depth 1; product of depths 1..3) |
| `horizon.exit_ref_p`, `entry_ref_p`, `floor_ref_p` | 0.12, 0.35, 0.22 | survival gates at the 7.0 / 94.6 reference ratio; each cost pair scales them by its own ratio |
| `dynk.start_level` | 2 (75 %) | `--turbo` adaptive dynamic K: level of a new sequence (fixed-level builds refuse another value) |
| `dynk.initial_ema` | 200 | starting EMA, hundredths of accepted draft tokens |
| `dynk.half_life` | 8 | EMA half-life in committed steps |
| `dynk.break.0` .. `dynk.break.4` | 145 180 218 257 295 | level breakpoints, hundredths of accepted drafts |
| `dynk.hysteresis` | 8 | dead band around each breakpoint |
| `wide.*` | reserved | the wide-copy bet section (survey brief 1); this build refuses the keys |

With `KIMI_HORIZON_CTX_BANDS` (survey AD-3 + AD-4; without the switch these keys are refused and the band words of the
record keep their defaults):

| Key | Default | Meaning |
|---|---|---|
| `horizon.bands` | 1 | price C=1 verifies by context band (0 = the single pair above, the `stack/v160` decisions) |
| `horizon.band_edge.0..2` | 2048, 8192, 32768 | band b covers context positions `[edge[b-1], edge[b])` |
| `horizon.band.B.step_ms`, `.row_ms` | 83.96 / 4.51, 108.42 / 6.17, 116.46 / 7.085, 124.5 / 8.0 | per band, like the single pair: cost at `default_rows` launched rows and per launched row; the survival gates scale with each band's ratio |
| `horizon.band.B.ms.R` | band 0: 8..16 rows 95.1 .. 131.18; band 3: 146.6 .. 210.6; else 0 | measured cost of R launched rows (1..16), 0 = the linear model; the resolved cost may not fall as R grows |
| `horizon.j_only` | 0 | 1 = no fixed gates: verify the row count with the highest modelled tokens per ms, `tok(m) / T(m)` |
| `horizon.extend_margin` | 0.02 | with `j_only`, a count above `default_rows` must beat the best J at or below it by this fraction |

The band defaults are the fit of survey section 2 (v1.5.0 logs, `ms = a + b * rows`: `< 2K` 56.9 + 4.51 r, `2-8K`
71.4 + 6.17 r, `8-32K` midway 73.95 + 7.085 r, `>= 32K` 76.5 + 8.0 r) with the measured 8-row cells (95.1 and 146.6 ms)
and their excess over the line carried to 9..16 rows. Every band prices a row lower relative to the step than the
single pair (row / step 0.054 .. 0.064 against 0.074), so H1 verifies more rows than H0 in every band; the survey's
offline gain (+0.4..+0.6 %) came from the opposite move, a dearer long-context row (`docs/policy/h1s-long-row12.kv`).
`--turbo` keeps its single pair (no bands; `j_only` applies). With `j_only=1`, `max_rows=16` and
`KIMI_FAST_SPEC_BUDGET=16` the horizon may verify the 13th..16th candidate (`docs/policy/h2-j-only.kv`).

Example files in `docs/policy/`: `h0-single-cost.kv` (bands off), `h1-bands-fit.kv` (the defaults written out),
`h1s-long-row12.kv` (the kimi-sim setting), `h2-j-only.kv` (AD-4 extension). `build/host/test_policy_bands` checks
that every band at 94.6 / 7.0 reproduces the single-pair decisions on the spec_horizon corpus and on 900 recorded
trees (`bench/data/horizon_recorded_trees.txt`) at their recorded context lengths, and that the example files load.

Rank 0 prints every value (`[kimi_fast r0]   horizon.row_ms=7`) and `policy hash=0x...`; the other ranks print the
hash. The record (magic `KIMIPL01`, version, size, then the values, little endian, no padding) is compared byte for
byte after the startup digest; a follower that differs logs `Startup config policy MISMATCH` and one line per
differing knob, and the mesh does not start. The record stays out of the NVMe prefix-cache key: the horizon changes
only verify shape, and dynamic K acts only under `--turbo`, whose cache entries are already separate.

Example (`bench/test_policy_host.cpp` pins the default hashes: `0x9c6cddf1f10348e6` without bands,
`0xbdfa53715596a221` with `KIMI_HORIZON_CTX_BANDS`):

```
horizon.step_ms=94.6
horizon.row_ms=7
dynk.break.2=218
```

## Step trace (`src/kimi_trace.h`)

Rank 0 writes one binary record per sequence per `kimi_fast_batch_step` call, plus a request record at every acquire
and release. The engine thread assembles records into a 256 KiB buffer; a writer thread does the I/O (a buffer is
handed over when full or two seconds old; more than 64 MiB waiting for the disk drops buffers and the close line
counts them). At shutdown rank 0 logs `step trace closed: <records>, <bytes>, <dropped>, <steps>, <us> per step
assembling records`. `scripts/step_trace_dump.py` reads the format (table, aggregates, `--jsonl`, `--check`).

Header (64 bytes): `KIMITRC1`, version 1, header size, policy hash (0 without `KIMI_POLICY_FILE`), build id (FNV-1a
of this rank's startup digest), wall-clock start, switch bits (policy file, horizon bands, `--turbo`, policy loaded
from a file), world size, drafter B / W / D. Records start with `{u16 type, u16 bytes}`.

STEP (type 1, 72 bytes + 16 per candidate + 4 per token): step counter, steady-clock end time and wall time of the
step call (us), sequence slot, context position before the step, path (plain, narrow, SAM bypass, wide copy,
batched, prefill), sequences in the step, verify rows, accepted drafts, the rows the horizon chose and its band,
dynamic K level, flags (static buckets, confidence head, finished, `--turbo` pricing, deep chain, error), recycled and
SAM-added rows, SAM row mask, the modelled tokens per ms of the chosen and of the default horizon, the confidence head
at depths 1..3, the wide-copy proposal (source, held, match, rows); then the candidates and the committed tokens.
C=1 narrow steps carry the drafter's tree before the horizon trim (token, parent, depth, verified-prefix bit, path
probability, drafter probability, top-2 margin, calibrated acceptance; f16), SAM-bypass steps the SAM tree before the
trim, batched decode steps the verified per-sequence tree. With the committed tokens a replay decides, at T=0 in the
default mode, which candidate path any narrower or (within the candidates) wider verify would have accepted.

REQ (type 2, 48 bytes): slot, time, acquire or release, prompt tokens, prefix-cache hit, generated tokens, budget,
temperature, FNV-1a of the prompt ids.

Not recorded: queue depth and arrival times (not visible to the engine; needs the `CTRL_BATCH_STEP` word), per-level
dynamic K keep counts (device side), IRLS refits (reproducible from the trace by `irls_replay`).

Cost: assembling a C=1 step (12-candidate capture, record, hand-off) takes about 0.1 us on the host test
(`build/host/test_step_trace`); with the horizon's J evaluation and the per-sequence bookkeeping the estimate is under
2 us per step, against 75-125 ms steps. About 270 bytes per C=1 step (~3 MB per RealMark lane).

```
KIMI_FAST_TRACE=/tmp/arm.ktrace ...            # or kimi-serve --step-trace /tmp/arm.ktrace (rank 0)
python3 scripts/step_trace_dump.py /tmp/arm.ktrace --limit 20
python3 scripts/step_trace_dump.py /tmp/arm.ktrace --jsonl /tmp/arm.jsonl
```

## Cluster runs

Policy files and `KIMI_FAST_SPEC_BUDGET` must be the same on every rank (copy the file to each node, same path); the
trace path matters on rank 0 only. Through `scripts/cluster_6x.sh`, put them in the config's `CLUSTER_ENV` array, e.g.
`CLUSTER_ENV=(KIMI_FAST_POLICY=/opt/kimi/h1.kv KIMI_FAST_TRACE=/tmp/h1.ktrace)`, or pass `--policy-file` /
`--step-trace` to `kimi-serve`. Check the boot log: rank 0 lists every knob and `policy hash=0x...`, the other ranks
print the same hash, and `step trace -> <path>` confirms the trace (a library without the switch ignores both
variables silently, so a missing line means the wrong library).

Lossless check (T=0 outputs byte-identical): record the 20-prompt golden on the `stack/v160` library, then verify each
arm against it, and compare the speedbench quality-guard answers (30/30):

```
python3 scripts/check_invariants.py --url http://127.0.0.1:8199 --golden /tmp/golden_v160.json --record   # base
python3 scripts/check_invariants.py --url http://127.0.0.1:8199 --golden /tmp/golden_v160.json --require-golden
```

The horizon changes only which draft rows are verified, so every policy file (H0, H1, H1s, H2) must pass check 5;
`dynk.*` acts only under `--turbo` (lossy by design: quality guard, not identity).
