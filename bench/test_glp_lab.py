"""CPU integration test for GLP collector ABI, safetensors, export and native reader."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import tempfile

import numpy as np
from safetensors import safe_open

root = Path(__file__).resolve().parents[1]
lab = root / "scripts" / "glp_lab.py"

# Deterministic rows. The difference in means has just one nonzero coordinate per layer.
stub = r"""
#include "kimi_fast.h"
KimiFastStatus kimi_fast_init_collector(const KimiFastConfig* cfg, KimiFastHandle** h, uint64_t* manifests) {
    for (int i = 0; i < 6; ++i) manifests[i] = i + 1;
    if (cfg->rank || cfg->world_size != 6 || cfg->enable_dspark || cfg->max_context != 8192 ||
        !cfg->peers || !cfg->rdma_devs || !cfg->pack_path) return KIMI_FAST_ERR_INVALID_ARG;
    *h = (KimiFastHandle*) cfg;
    return KIMI_FAST_OK;
}
void kimi_fast_free(KimiFastHandle* h) {}
KimiFastStatus kimi_fast_run_follower(KimiFastHandle* h) { return KIMI_FAST_ERR_INVALID_ARG; }
KimiFastStatus kimi_fast_capture_last(KimiFastHandle* h, const uint32_t* ids, uint32_t n,
                                       uint16_t* out, uint64_t count) {
    if (!h || n != 10 || count != KIMI_NUM_LAYERS * KIMI_HIDDEN) return KIMI_FAST_ERR_INVALID_ARG;
    for (uint64_t i = 0; i < count; ++i) out[i] = 0x3f80;
    for (int l = 0; l < KIMI_NUM_LAYERS; ++l)
        out[l * KIMI_HIDDEN + l] = ids[n - 1] ? 0x4000 : 0x3f80;
    return KIMI_FAST_OK;
}
"""


def run(cmd, ok=True):
    p = subprocess.run(cmd, text=True, capture_output=True)
    if (p.returncode == 0) != ok:
        raise AssertionError((cmd, p.stdout, p.stderr))
    return p.stdout


def test(d, reader):
    (d / "mock.cpp").write_text(stub)
    lib = d / "mock.so"
    run(["c++", "-shared", "-fPIC", "-I", root / "include", d / "mock.cpp", "-o", lib])
    inputs = d / "tokens.jsonl"
    samples = [dict(id=str(n), tokens=list(range(n, n+9)) + [n % 2],
                    label="positive" if n % 2 else "negative") for n in range(4)]
    captures = d / "rows"
    capture = [sys.executable, lab, "capture", "--rank", "0", "--model", "mock", "--lib", lib,
               "--peers", "a,b,c,d,e,f", "--verbs", "mock", "--revision", "1" * 40,
               "--input", inputs, "--out", captures]
    inputs.write_text("\n".join(map(json.dumps, samples + [samples[0]])))
    run(capture, ok=False)
    assert not captures.exists()
    inputs.write_text("\n".join(map(json.dumps, samples)))
    run(capture)
    with safe_open(captures / "1.safetensors", framework="numpy") as f:
        assert f.metadata()["manifests"] == "".join(f"{i:016x}" for i in range(1, 7))
        assert f.get_tensor("act_last")[92, 92] == 2 and f.metadata()["label"] == "positive"
    vector = d / "test.gguf"
    derive = [sys.executable, lab, "derive", "--input", captures, "--contrast", "synthetic", "--out", vector]
    run(derive)
    run(derive, ok=False)  # refuses overwrite
    buf = vector.read_bytes()
    actual = np.frombuffer(buf[-92*7168*4:], "<f4").reshape((92, 7168))
    assert np.array_equal(actual, np.eye(93, 7168, dtype=np.float32)[1:])
    report = run([reader, "--inspect", vector])
    assert "Kimi-K3.1-Pro-exlr8-k1p5" in report and "1-92" in report
    zero = run([reader, "--inspect", vector, "--alpha", "0"])
    assert report.split("stack_sha256 ")[1] != zero.split("stack_sha256 ")[1]
    blocks = list(range(11, 92, 12))
    sparse = d / "blocks.gguf"
    run(derive[:-1] + [sparse, "--layers", ",".join(map(str, reversed(blocks)))])
    expected = np.eye(93, 7168, dtype=np.float32)[blocks]
    actual = np.frombuffer(sparse.read_bytes()[-expected.nbytes:], "<f4").reshape(expected.shape)
    assert np.array_equal(actual, expected)
    summary = run([reader, "--inspect", sparse, "--alpha", "0.5"])
    assert "11,23,35,47,59,71,83" in summary and "effective alpha [0.5, 0.5]" in summary
    explicit = d / "range.gguf"
    run(derive[:-1] + [explicit, "--first", "1", "--last", "92"])
    assert explicit.read_bytes() == buf
    single = d / "single.gguf"
    run(derive[:-1] + [single, "--layers", "92"])
    assert "steered 1 engine layers (zero-based): 92," in run([reader, "--inspect", single])
    for opts in (["--layers", "11,11"], ["--layers", "11,93"], ["--layers", ""],
                 ["--layers", "1,,2"], ["--layers", "23", "--first", "1"],
                 ["--last", "92", "--layers", "23"], ["--last", "0"]):
        run(derive[:-1] + [d / "bad.gguf", *opts], ok=False)
        assert not (d / "bad.gguf").exists()
    (captures / "COMPLETE").write_text("5")
    run(derive[:-1] + [d / "bad.gguf"], ok=False)
    assert not (d / "bad.gguf").exists()
    print("[PASS] mock collector, BF16 rows, contiguous and sparse directions, native reader, identity, negative cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", type=Path, default=root / "build" / "test_glp_reader_host")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        test(Path(work), args.reader.resolve())
