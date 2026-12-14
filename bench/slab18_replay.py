"""Replay B18_SLAB's fork and join on the six original TRC1 traces.

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../kimi-sim-v2 python3 bench/slab18_replay.py
The result is a sensitivity analysis, not a TP6 end-to-end timing prediction.
"""
from collections import defaultdict
from hashlib import sha256
import json
from statistics import mean, median
from sim2.critical import _graphs
from sim2.data import DEFAULT, require
from sim2.timeline import cupti


def chains(graph):
    selected = {family: [e for e in graph if family in e[3]] for family in (
        "ast_slab_kernel", "kimi_moe_reduce_topk16_f32_kernel", "ar_f32_fused_kernel",
        "shared_col_reduce_f32_kernel")}
    require(all(len(items) == 92 for items in selected.values()), "expected 92 complete chains")
    for slab, fold, ar, aux in zip(*selected.values()):
        rows, rem = divmod(slab[4], 16 * 28)
        require(not rem and rows in (4, 6, 8), "unknown SLAB2 grid")
        require(slab[2] == fold[2] == ar[2] != aux[2] and
                slab[0] < fold[0] < ar[0] < ar[1] and slab[1] <= ar[0],
                "unexpected stream or launch order")
        # Assign overlapping SLAB/fold time to SLAB. Retain the remainder once.
        # Extra fold, event, contention and prefetch losses go in 'extra_us'.
        yield (rows, (ar[0] - slab[0]) / 1000, (ar[1] - ar[0]) / 1000,
               (aux[1] - slab[0]) / 1000, (slab[1] - slab[0]) / 1000)


def saved(rows, producer, ar, aux, slab, fixed, extra_us):
    # Compute each local interval relative to the original SLAB start.
    # Both ARs use the same slot. First starts only after AUX and fold A.
    # The second starts after both the first AR and fold B complete.
    half_ar = ar * (1 + fixed) / 2
    first_ready = producer - slab / 2
    end_a = max(first_ready, aux) + half_ar
    end_b = max(end_a, producer) + half_ar + extra_us
    return producer + ar - end_b


def replay():
    meta = json.loads((DEFAULT / "observe_TRC1.json").read_bytes())
    require(cupti(meta)["arm"] == "OBTC", "wrong trace")
    require(len(set(meta["probes"])) == len(meta["probes"]) == 6, "invalid rank set")
    windows, keys, by_rows = [], [], defaultdict(list)
    for rank, digest in enumerate(meta["probes"]):
        raw = (DEFAULT.parent / ".work/runs" / f"rank{rank}_TRC1.log.gz").read_bytes()
        require(sha256(raw).hexdigest() == digest, "trace hash mismatch")
        for i, (step, kv, graph) in enumerate(_graphs(raw, rank, meta)):
            runs = list(chains(graph))
            rows = runs[0][0]
            key = (step, kv, rows)
            if rank == 0:
                keys.append(key)
            require(key == keys[i] and all(x[0] == rows for x in runs), "inconsistent geometry")
            windows.append(runs)
            by_rows[rows].extend(runs)
    require(len(windows) == 216 and len(keys) == 36, "incomplete windows")
    stats = {r: dict(layers=len(data), mean_ar_us=mean(x[2] for x in data),
                     median_ar_us=median(x[2] for x in data), mean_slab_us=mean(x[4] for x in data),
                     late_aux=sum(x[3] > x[1] - x[4]/2 for x in data))
             for r, data in by_rows.items()}
    cases = []
    for fixed in (0, .25, .50, .75, 1):
        for extra in (0, 3, 6):
            def delta(x):
                return saved(*x, fixed, extra)
            sums = [sum(map(delta, runs)) / 1000 for runs in windows]
            cases.append(dict(fixed_fraction=fixed, extra_us=extra,
                              local_saved_ms=mean(sums), local_positive=sum(x > 0 for x in sums),
                              by_rows_ms={r: mean(map(delta, data)) * .092 for r, data in by_rows.items()}))
    # Each chain is monotone in fixed fraction, so find where the average
    # crosses zero. The same number of layers is present in every window.
    thresholds = {}
    for extra in (0, 3, 6):
        lo, hi = 0., 1.
        for _ in range(20):
            fixed = (lo + hi) / 2
            if sum(saved(*x, fixed, extra) for runs in windows for x in runs) > 0:
                lo = fixed
            else:
                hi = fixed
        thresholds[extra] = (lo + hi) / 2
    return dict(control="TRC1/OBTC", windows=len(windows), stats=stats, cases=cases,
                break_even_fraction_by_extra_us=thresholds)


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2))
