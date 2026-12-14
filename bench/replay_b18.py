"""From the patched root, run python3 -B bench/replay_b18.py [path/to/kimi-sim-v2]."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile


def panel(label):
    from sim2 import data, replay
    seqs, provenance = replay.read_asr(data.DEFAULT, label)
    if len(seqs) != 8 or any(len(seq) != 159 for seq in seqs):
        raise ValueError("unexpected panel geometry")
    print(label, provenance, flush=True)
    return "".join(f"{len(s.forecast.mass)} {s.mask} {' '.join(map(str, s.forecast.mass))}\n"
                   for seq in seqs for s in seq)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim", type=Path, nargs="?")
    args = parser.parse_args()
    traces = {}
    if args.sim:
        sys.path.insert(0, str(args.sim.resolve()))
        traces = {label: panel(label) for label in ("YSF", "ASR")}
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        for policy in range(1, 7):
            binary = dest / f"policy-{policy}"
            sp.run([os.environ.get("CXX", "clang++"), "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1",
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-Ispec_boost_v7/host_stubs",
                    "-Iinclude", "-Isrc", "-Idspark_tree", "-Ispec_boost_v7", f"-DKIMI_B18_POLICY={policy}",
                    "bench/test_b18_policy.cpp", "dspark_tree/dspark_verify_host.cpp", "-o", binary], check=True)
            sp.run([binary], check=True)
            for label, rows in traces.items():
                print(label, flush=True)
                sp.run([binary, "--replay"], check=True, text=True, input=rows)


if __name__ == "__main__":
    main()
