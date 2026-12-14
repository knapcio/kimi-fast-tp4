"""Pair two local, single-stream speedbench quick reports with --keep-text.

Identity is a comparison of recorded outputs. It cannot certify token IDs,
hardware identity, or which flags the server was actually launched with.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys

from check_gate_result import Invalid, validate


def require(condition, message):
    if not condition:
        raise Invalid(message)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def read(path):
    validate("quick", str(path), 30)
    doc = json.loads(path.read_bytes())
    cfg = doc["settings"]
    require(cfg["mode"] == "quick" and cfg["temperature"] == 0 and cfg["conc"] == 1
            and not cfg["skip_tools"] and cfg["expected_jobs"] == 30, "expected greedy C1 quick with tools")
    require(isinstance(doc["run_id"], str) and doc["run_id"], "missing run identity")
    require(digest(doc["prompt_set"]["sha256"]), "missing prompt set hash")
    guards = doc["guard"]["items"]
    require(len({g["id"] for g in guards}) == 30 and all(digest(g["sha256"]) for g in guards),
            "missing or duplicated guard evidence")
    rows = doc["requests"]
    measured = [r for r in rows if r["kind"] == "measure"]
    require(len(rows) == 30 + cfg["sentinels"] and len(measured) == 30 and
            len({r["key"] for r in measured}) == 30, "missing or duplicate measured prompts")
    for pos, r in enumerate(rows):
        require(r["pos"] == pos and r["kind"] in ("sentinel", "measure"), "invalid request order")
        require(r["done_marker"] is True and r["valid_decode"] is True and digest(r["sha256"]),
                f"incomplete output at position {pos}")
        require(isinstance(r["text"], dict) and isinstance(r["text"]["content"], str)
                and isinstance(r["text"]["reasoning"], str) and isinstance(r["text"]["tool_calls"], list)
                and len(r["text"]["tool_calls"]) == r["tool_calls"],
                "capture both quick reports with --keep-text")
        require(all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] > 0
                    for k in ("ttft_s", "decode_s", "decode_tokens")), "invalid timing or token count")
        s = r["spec_request"]
        require(s["source"] == "response" and all(type(s[k]) is int for k in ("spec_steps", "accepted", "draft_tokens"))
                and s["spec_steps"] > 0 and 0 <= s["accepted"] <= s["draft_tokens"],
                "incomplete DSpark counters")
    return doc


def metrics(doc):
    rows = [r for r in doc["requests"] if r["kind"] == "measure"]
    total = sum(r["decode_tokens"] for r in rows)
    spec = [r["spec_request"] for r in rows]
    drafted = sum(s["draft_tokens"] for s in spec)
    require(drafted > 0, "missing draft work")
    return dict(tokens_per_step=total/sum(s["spec_steps"] for s in spec),
                acceptance=sum(s["accepted"] for s in spec)/drafted,
                pooled_decode_tok_s=total/sum(r["decode_s"] for r in rows),
                median_ttft_ms=1000*statistics.median(r["ttft_s"] for r in rows),
                tool_calls=sum(r["tool_calls"] for r in rows))


def compare(control, candidate):
    for k in ("schema", "tool_version", "prompt_set", "settings", "request_template"):
        require(control[k] == candidate[k], f"unpaired {k}")
    require(control["run_id"] != candidate["run_id"], "expected two distinct runs")
    changed, tools = [], []
    require(len(control["requests"]) == len(candidate["requests"]), "unpaired request counts")
    for a, b in zip(control["requests"], candidate["requests"]):
        key = f"{a['kind']}/{a['key']}"
        require(all(a[k] == b[k] for k in ("kind","key","id","seed","variant","repeat","pos",
                                           "prompt_tokens","cached_tokens")), f"unpaired inputs or cache for {key}")
        if a["tool_calls"] != b["tool_calls"] or a["text"]["tool_calls"] != b["text"]["tool_calls"]:
            tools.append(key)
        if any(a[k] != b[k] for k in ("sha256","text","finish_reason","completion_tokens","tool_calls")):
            changed.append(key)
    guards = {r["id"]: r for r in control["guard"]["items"]}
    other = {r["id"]: r for r in candidate["guard"]["items"]}
    require(guards.keys() == other.keys(), "unpaired quality guard")
    differences = [i for i in guards if any(guards[i][k] != other[i][k]
                   for k in ("sha256","answer","content","finish_reason","completion_tokens"))]
    return dict(control=metrics(control), candidate=metrics(candidate),
                changed_outputs=changed, changed_tools=tools, changed_guard_outputs=differences,
                recorded_outputs_equal=not (changed or tools or differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report-only", action="store_true", help="allow output differences for nonzero steering")
    args = parser.parse_args()
    try:
        result = compare(read(args.control), read(args.candidate))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if args.report_only or result["recorded_outputs_equal"] else 1
    except (Invalid, OSError, TypeError, KeyError, ValueError) as e:
        print(f"Invalid comparison: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
