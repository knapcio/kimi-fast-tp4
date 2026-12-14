#!/usr/bin/env python3
"""Read a kimi-fast step trace (KIMI_FAST_TRACE, src/kimi_trace.h): table, aggregates, JSONL export, format check.

The trace is written on rank 0 by builds with -DKIMI_STEP_TRACE=1: a 64-byte header, then records framed as
{u16 type, u16 bytes}. Type 1 (STEP): one per sequence per batch step, a 72-byte fixed part, n_cand 16-byte candidates
(the drafter's tree before the horizon trim on C=1 steps, the verified tree on batched steps) and n_out committed token
ids. Type 2 (REQ): acquire / release of a sequence slot. Unknown record types are skipped.

  step_trace_dump.py TRACE                     table of the first --limit STEP records, then the aggregates
  step_trace_dump.py TRACE --seq 3 --limit 0   aggregates only, one sequence slot
  step_trace_dump.py TRACE --jsonl OUT.jsonl   one JSON object per record (input for offline replay tools)
  step_trace_dump.py TRACE --check [--expect-steps N]   validate framing only; exit 1 on any error
  step_trace_dump.py --self-test               acceptance bookkeeping on a hand-made trace

Aggregates: per depth, verified candidates and how many the committed stream accepted, unverified candidates the
stream would have accepted (the counterfactual a wider verify could have gained; exact at T=0 in default mode), and
step time by path, context band and verify rows. Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import defaultdict
from typing import Dict, Iterator, List, Optional, Tuple

HEADER = struct.Struct("<8sIIQQQIIIIII")  # 64 bytes
STEP = struct.Struct("<HHIQIII12BIff3HBBHH8x")  # 72 bytes
CAND = struct.Struct("<IbBBBHHHH")  # 16 bytes
REQ = struct.Struct("<HHIQB3xIIIIfI4x")  # 48 bytes
assert HEADER.size == 64 and STEP.size == 72 and CAND.size == 16 and REQ.size == 48

TYPE_STEP, TYPE_REQ = 1, 2
PATHS = {0: "plain", 1: "narrow", 2: "sam", 3: "wide", 4: "batched", 5: "prefill"}
SWITCHES = {1: "policy-file", 2: "horizon-bands", 4: "turbo", 8: "policy-from-file"}
FLAGS = {1: "static", 2: "conf", 4: "finished", 8: "turbo-edv", 16: "deep-chain", 32: "error"}
BANDS = ((2048, "<2K"), (8192, "2-8K"), (32768, "8-32K"), (1 << 62, ">=32K"))


def f16(h: int) -> Optional[float]:
    if h == 0xFFFF:
        return None
    return struct.unpack("<e", struct.pack("<H", h))[0]


def band_of(kv: int) -> str:
    for edge, name in BANDS:
        if kv < edge:
            return name
    return BANDS[-1][1]


class TraceError(Exception):
    pass


def read_header(data: bytes) -> dict:
    if len(data) < HEADER.size:
        raise TraceError("file shorter than the 64-byte header")
    (magic, version, header_bytes, policy_hash, build_id, start_unix_us, switches, world, b, w, d,
     _reserved) = HEADER.unpack_from(data, 0)
    if magic != b"KIMITRC1":
        raise TraceError(f"bad magic {magic!r}")
    if version != 1:
        raise TraceError(f"unsupported version {version}")
    return {
        "version": version, "header_bytes": header_bytes, "policy_hash": f"0x{policy_hash:016x}",
        "build_id": f"0x{build_id:016x}", "start_unix_us": start_unix_us, "switches": switches,
        "switch_names": [n for bit, n in SWITCHES.items() if switches & bit], "world_size": world,
        "spec_budget_B": b, "spec_width_W": w, "spec_depth_D": d,
    }


def records(data: bytes, start: int) -> Iterator[dict]:
    pos = start
    while pos < len(data):
        if pos + 4 > len(data):
            raise TraceError(f"truncated record frame at byte {pos}")
        rtype, nbytes = struct.unpack_from("<HH", data, pos)
        if nbytes < 4 or pos + nbytes > len(data):
            raise TraceError(f"record at byte {pos}: length {nbytes} runs past the end ({len(data)})")
        if rtype == TYPE_STEP:
            yield parse_step(data, pos, nbytes)
        elif rtype == TYPE_REQ:
            if nbytes != REQ.size:
                raise TraceError(f"REQ record at byte {pos}: {nbytes} bytes")
            (_t, _b, seq, t_us, event, prompt, cached, generated, max_tokens, temp, phash) = REQ.unpack_from(data, pos)
            yield {"type": "req", "seq": seq, "t_us": t_us, "event": "acquire" if event == 0 else "release",
                   "prompt_tokens": prompt, "cached_tokens": cached, "generated": generated,
                   "max_tokens": max_tokens, "temperature": temp, "prompt_hash": f"0x{phash:08x}"}
        pos += nbytes


def parse_step(data: bytes, pos: int, nbytes: int) -> dict:
    v = STEP.unpack_from(data, pos)
    (_t, _b, step, t_us, step_us, seq, kv) = v[:7]
    (path, n_seqs, rows, n_cand, n_out, n_acc, horizon_rows, band, dynk, flags, recycled, sam_nodes) = v[7:19]
    (sam_mask, j_chosen, j_default, c0, c1, c2, wide_src, wide_held, wide_match, wide_bet) = v[19:29]
    want = STEP.size + CAND.size * n_cand + 4 * n_out
    if nbytes != want:
        raise TraceError(f"STEP record at byte {pos}: {nbytes} bytes, fields say {want}")
    cands = []
    off = pos + STEP.size
    for _ in range(n_cand):
        token, parent, depth, cflags, _r, pp, dp, margin, cal = CAND.unpack_from(data, off)
        cands.append({"token": token, "parent": parent, "depth": depth, "verified": bool(cflags & 1),
                      "path_prob": f16(pp), "draft_prob": f16(dp), "parent_margin": f16(margin),
                      "cal_prob": f16(cal)})
        off += CAND.size
    tokens = list(struct.unpack_from(f"<{n_out}I", data, off)) if n_out else []
    return {
        "type": "step", "step": step, "t_us": t_us, "step_us": step_us, "seq": seq, "kv": kv,
        "path": PATHS.get(path, str(path)), "n_seqs": n_seqs, "rows": rows, "n_acc": n_acc,
        "horizon_rows": horizon_rows, "band": None if band == 0xFF else band,
        "dynk_level": None if dynk == 0xFF else dynk, "flags": [n for bit, n in FLAGS.items() if flags & bit],
        "recycled": recycled, "sam_nodes": sam_nodes, "sam_mask": sam_mask, "j_chosen": j_chosen,
        "j_default": j_default, "step_conf": [f16(c0), f16(c1), f16(c2)],
        "wide": {"src": wide_src, "held": bool(wide_held), "match": wide_match, "bet": wide_bet},
        "candidates": cands, "tokens": tokens,
    }


def load(path: str) -> Tuple[dict, List[dict]]:
    with open(path, "rb") as f:
        data = f.read()
    header = read_header(data)
    return header, list(records(data, header["header_bytes"]))


def node_paths(cands: List[dict]) -> List[List[int]]:
    """Token path root..node (root excluded) of every candidate; [] for the root."""
    out: List[List[int]] = []
    for i, c in enumerate(cands):
        p = c["parent"]
        if i == 0 or p < 0 or p >= i:
            out.append([])
        else:
            out.append(out[p] + [c["token"]])
    return out


def aggregates(recs: List[dict], seq: Optional[int]) -> None:
    steps = [r for r in recs if r["type"] == "step" and (seq is None or r["seq"] == seq)]
    # Committed stream per request: position -> token. A REQ acquire starts a new request on its slot.
    stream: Dict[Tuple[int, int], Dict[int, int]] = defaultdict(dict)
    epoch: Dict[int, int] = defaultdict(int)
    step_epoch = []
    for r in recs:
        if r["type"] == "req" and r["event"] == "acquire":
            epoch[r["seq"]] += 1
        elif r["type"] == "step":
            key = (r["seq"], epoch[r["seq"]])
            for i, t in enumerate(r["tokens"]):
                stream[key][r["kv"] + 1 + i] = t
            step_epoch.append(key)
    key_of = {id(r): k for r, k in zip((x for x in recs if x["type"] == "step"), step_epoch)}

    depth = defaultdict(lambda: [0, 0, 0, 0, 0])  # verified, accepted, unverified, would-accept, unknown
    for r in steps:
        if r["path"] not in ("narrow", "sam", "batched") or not r["candidates"]:
            continue
        s = stream[key_of[id(r)]]
        for c, toks in zip(r["candidates"], node_paths(r["candidates"])):
            if not toks:
                continue
            d = len(toks)
            known = all((r["kv"] + j + 1) in s for j in range(d))
            hit = known and all(s[r["kv"] + j + 1] == toks[j] for j in range(d))
            row = depth[d]
            if c["verified"]:
                row[0] += 1
                row[1] += hit
            elif known:
                row[2] += 1
                row[3] += hit
            else:
                row[4] += 1
    print("\n== candidates by depth (accepted = the committed stream follows the node's path) ==")
    print(f"{'depth':>5} {'verified':>9} {'accepted':>9} {'rate':>6} {'unverified':>11} {'would_acc':>10} "
          f"{'rate':>6} {'unknown':>8}")
    for d in sorted(depth):
        v, a, u, w, k = depth[d]
        print(f"{d:>5} {v:>9} {a:>9} {a / v if v else 0:>6.3f} {u:>11} {w:>10} {w / u if u else 0:>6.3f} {k:>8}")

    by_path = defaultdict(lambda: [0, 0, 0, 0])  # steps, tokens, accepted drafts, verify rows
    for r in steps:
        e = by_path[r["path"]]
        e[0] += 1
        e[1] += len(r["tokens"])
        e[2] += r["n_acc"]
        e[3] += r["rows"]
    print("\n== per path ==")
    print(f"{'path':>8} {'steps':>8} {'tokens':>9} {'tok/step':>9} {'acc/step':>9} {'rows/step':>10}")
    for p, (n, t, a, rows) in sorted(by_path.items()):
        print(f"{p:>8} {n:>8} {t:>9} {t / n:>9.3f} {a / n:>9.3f} {rows / n:>10.2f}")

    # C=1 horizon by context band: rows chosen, extension past 6 rows, modelled J against the default, accepted
    # length, and the censored share (every verified depth accepted: the step could have gone deeper).
    hz = defaultdict(lambda: [0, 0, 0, 0.0, 0, 0, 0])  # steps, horizon rows, >6, J ratio sum, J n, accepted, censored
    for r in steps:
        if r["path"] not in ("narrow", "sam") or not r["horizon_rows"]:
            continue
        e = hz[band_of(r["kv"])]
        e[0] += 1
        e[1] += r["horizon_rows"]
        e[2] += r["horizon_rows"] > 6
        if r["j_chosen"] > 0 and r["j_default"] > 0:
            e[3] += r["j_chosen"] / r["j_default"]
            e[4] += 1
        e[5] += r["n_acc"]
        deepest = max((c["depth"] for c in r["candidates"] if c["verified"]), default=0)
        e[6] += deepest > 0 and r["n_acc"] >= deepest
    if hz:
        print("\n== C=1 horizon by context band ==")
        print(f"{'band':>6} {'steps':>7} {'rows':>6} {'>6 rows':>8} {'J/Jdef':>7} {'acc':>6} {'censored':>9}")
        order = {name: i for i, (_, name) in enumerate(BANDS)}
        for b, (n, rows, ext, jr, jn, acc, cen) in sorted(hz.items(), key=lambda kv: order[kv[0]]):
            print(f"{b:>6} {n:>7} {rows / n:>6.2f} {ext / n:>8.3f} {jr / jn if jn else 0:>7.3f} {acc / n:>6.2f} "
                  f"{cen / n:>9.3f}")

    # Step time: the C=1 steps (one sequence in the batch step) by path, context band and verify rows.
    cells = defaultdict(list)
    for r in steps:
        if r["n_seqs"] == 1 and r["path"] not in ("prefill",) and "error" not in r["flags"]:
            cells[(r["path"], band_of(r["kv"]), r["rows"])].append(r["step_us"] / 1000.0)
    print("\n== C=1 step time by path, context band and verify rows (rank-0 wall time of the step call) ==")
    print(f"{'path':>8} {'band':>6} {'rows':>5} {'steps':>7} {'mean_ms':>8} {'p50_ms':>8}")
    order = {name: i for i, (_, name) in enumerate(BANDS)}
    for (p, b, rows), ms in sorted(cells.items(), key=lambda kv: (kv[0][0], order[kv[0][1]], kv[0][2])):
        ms_sorted = sorted(ms)
        print(f"{p:>8} {b:>6} {rows:>5} {len(ms):>7} {sum(ms) / len(ms):>8.2f} {ms_sorted[len(ms) // 2]:>8.2f}")
    batched = defaultdict(list)
    seen_steps = set()
    for r in steps:
        if r["n_seqs"] > 1 and r["step"] not in seen_steps:
            seen_steps.add(r["step"])
            batched[r["n_seqs"]].append(r["step_us"] / 1000.0)
    if batched:
        print("\n== batched step time by sequences per step ==")
        for c, ms in sorted(batched.items()):
            print(f"  C={c:<3} steps={len(ms):<7} mean_ms={sum(ms) / len(ms):.2f}")


def print_table(recs: List[dict], seq: Optional[int], limit: int) -> None:
    print(f"{'step':>7} {'seq':>4} {'path':>8} {'kv':>7} {'C':>2} {'rows':>4} {'hz':>3} {'cand':>4} {'acc':>3} "
          f"{'out':>3} {'ms':>7} {'J':>7} {'Jdef':>7}  tokens")
    shown = 0
    for r in recs:
        if limit and shown >= limit:
            break
        if seq is not None and r["seq"] != seq:
            continue
        if r["type"] == "req":
            print(f"{'REQ':>7} {r['seq']:>4} {r['event']:>8} prompt={r['prompt_tokens']} cached={r['cached_tokens']} "
                  f"generated={r['generated']} max={r['max_tokens']} T={r['temperature']:g} hash={r['prompt_hash']}")
        else:
            toks = ",".join(str(t) for t in r["tokens"][:6]) + ("..." if len(r["tokens"]) > 6 else "")
            print(f"{r['step']:>7} {r['seq']:>4} {r['path']:>8} {r['kv']:>7} {r['n_seqs']:>2} {r['rows']:>4} "
                  f"{r['horizon_rows']:>3} {len(r['candidates']):>4} {r['n_acc']:>3} {len(r['tokens']):>3} "
                  f"{r['step_us'] / 1000.0:>7.2f} {r['j_chosen'] * 1000:>7.2f} {r['j_default'] * 1000:>7.2f}  {toks}")
        shown += 1


def pack_step(step: int, seq: int, kv: int, path: int, cands: List[Tuple[int, int, int, bool]],
              tokens: List[int], step_us: int = 90000, n_seqs: int = 1, rows: int = 0, n_acc: int = 0) -> bytes:
    """One STEP record (used by --self-test; the layout is src/kimi_trace.h's)."""
    nbytes = STEP.size + CAND.size * len(cands) + 4 * len(tokens)
    out = STEP.pack(TYPE_STEP, nbytes, step, 1000 + step, step_us, seq, kv, path, n_seqs, rows, len(cands),
                    len(tokens), n_acc, rows, 0xFF, 0xFF, 0, 0, 0, 0, 0.0, 0.0, 0xFFFF, 0xFFFF, 0xFFFF, 0, 0, 0, 0)
    for token, parent, depth, verified in cands:
        out += CAND.pack(token, parent, depth, 1 if verified else 0, 0, 0x3C00, 0x3C00, 0xFFFF, 0xFFFF)
    return out + struct.pack(f"<{len(tokens)}I", *tokens)


def self_test() -> int:
    """Acceptance bookkeeping on a hand-made trace: verified / accepted, the counterfactual, the stream joins."""
    import io
    import tempfile
    import contextlib
    head = HEADER.pack(b"KIMITRC1", 1, 64, 0, 0, 0, 0, 1, 12, 4, 7, 0)
    req = REQ.pack(TYPE_REQ, REQ.size, 0, 5, 0, 100, 0, 0, 64, 0.0, 0)
    # Step at kv=100: root 1, depth-1 nodes 10 (verified, accepted) and 11 (verified, rejected), depth-2 node 20 under
    # 10 (not verified; the stream continues with 20, so a wider verify would have accepted it), depth-3 node 30
    # (not verified; its position is decided by the next step: 31, so it would not have been accepted).
    s1 = pack_step(0, 0, 100, 1, [(1, -1, 0, True), (10, 0, 1, True), (11, 0, 1, True), (20, 1, 2, False),
                                   (30, 3, 3, False)], [10, 20], rows=3, n_acc=1)
    s2 = pack_step(1, 0, 102, 1, [(20, -1, 0, True), (31, 0, 1, True)], [31, 40], rows=2, n_acc=1)
    with tempfile.NamedTemporaryFile(suffix=".ktrace") as f:
        f.write(head + req + s1 + s2)
        f.flush()
        _, recs = load(f.name)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            aggregates(recs, None)
    text = buf.getvalue()
    want = ["    1         3         2  0.667           0          0  0.000        0",
            "    2         0         0  0.000           1          1  1.000        0",
            "    3         0         0  0.000           1          0  0.000        0"]
    bad = [w for w in want if w not in text]
    if bad or len(recs) != 3 or recs[1]["candidates"][3]["parent"] != 1:
        print("[FAIL] step_trace_dump --self-test\n" + text + "\nmissing:\n" + "\n".join(bad))
        return 1
    print("[PASS] step_trace_dump --self-test")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv == ["--self-test"]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--seq", type=int, default=None, help="only this sequence slot")
    ap.add_argument("--limit", type=int, default=40, help="table rows (0 = no table)")
    ap.add_argument("--jsonl", help="write every record as one JSON object per line to this file")
    ap.add_argument("--check", action="store_true", help="validate the framing and exit")
    ap.add_argument("--expect-steps", type=int, default=None, help="with --check: the STEP record count")
    args = ap.parse_args(argv)
    try:
        header, recs = load(args.trace)
    except (OSError, TraceError, struct.error) as e:
        print(f"step_trace_dump: {args.trace}: {e}", file=sys.stderr)
        return 1
    n_steps = sum(1 for r in recs if r["type"] == "step")
    n_req = sum(1 for r in recs if r["type"] == "req")
    if args.check:
        if args.expect_steps is not None and n_steps != args.expect_steps:
            print(f"step_trace_dump: {n_steps} STEP records, expected {args.expect_steps}", file=sys.stderr)
            return 1
        print(f"[PASS] step_trace_dump --check {args.trace}: {n_steps} STEP, {n_req} REQ records")
        return 0
    if args.jsonl:
        with open(args.jsonl, "w") as out:
            out.write(json.dumps({"type": "header", **header}) + "\n")
            for r in recs:
                out.write(json.dumps(r) + "\n")
        print(f"wrote {len(recs) + 1} JSON lines to {args.jsonl}")
        return 0
    print(f"trace {args.trace}: policy {header['policy_hash']} build {header['build_id']} "
          f"switches {','.join(header['switch_names']) or '-'} world {header['world_size']} "
          f"B/W/D {header['spec_budget_B']}/{header['spec_width_W']}/{header['spec_depth_D']}; "
          f"{n_steps} STEP, {n_req} REQ records")
    if args.limit:
        print_table(recs, args.seq, args.limit)
    aggregates(recs, args.seq)
    return 0


if __name__ == "__main__":
    sys.exit(main())
