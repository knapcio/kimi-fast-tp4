"""Private, local GLP lab. Capture uses a dedicated engine, derive reads only saved tensors."""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import re
import struct

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save

LAYERS, WIDTH = 93, 7168
HOOK = "residual_stream_post_layer"
SOURCE = "kindlingai/Kimi-K3.1-Pro-exlr8-k1p5"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def publish(path, data):
    # No overwrite and no partially written record under its final name.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def records(path):
    ids, digests = set(), set()
    for line in path.read_text().splitlines():
        obj = json.loads(line)
        name, label, tokens = obj["id"], obj["label"], obj["tokens"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name) or name in ids:
            raise ValueError("invalid or duplicate sample id")
        if label not in ("positive", "negative") or not isinstance(tokens, list) or not 9 <= len(tokens) <= 262144:
            raise ValueError(f"{name}: require a binary label and 9..262144 prompt tokens")
        if any(type(x) is not int or not 0 <= x < 163840 for x in tokens):
            raise ValueError(f"{name}: token outside vocabulary")
        data = np.asarray(tokens, dtype="<u4")
        digest = sha(data.tobytes())
        if digest in digests:
            raise ValueError(f"{name}: duplicate prompt")
        ids.add(name)
        digests.add(digest)
        yield name, label, data, digest


class Config(c.Structure):
    _fields_ = [(k, c.c_uint32) for k in ("rank", "world", "context", "rows", "ec", "draft", "l2")]
    _fields_ += [(k, c.c_char_p) for k in ("model", "verbs", "peers")]


def capture(args):
    """Run separately per rank with identical library and pack revision. No HTTP or SSH."""
    if not 2048 <= args.context <= 32768:
        raise ValueError("use a 2048..32768 context for standalone prefill")
    if len(args.peers.split(",")) != 6 or not 0 <= args.rank < 6:
        raise ValueError("expected six peers and rank 0..5")
    if args.rank == 0:
        if not args.input or not args.out or not args.revision or not re.fullmatch("[0-9a-f]{40}", args.revision):
            raise ValueError("rank 0 requires --input, --out and full --revision of the quantized model")
        samples = list(records(args.input))
        if not samples or max(len(t) for _, _, t, _ in samples) > args.context:
            raise ValueError("empty input or prompt exceeds configured context")
        args.out.mkdir(mode=0o700, exist_ok=False)
        library_hash = sha(args.lib.read_bytes())
    lib = c.CDLL(str(args.lib.resolve()))
    cfg = Config(args.rank, 6, args.context, 1536, 0, 0, 1, os.fsencode(args.model),
                 args.verbs.encode(), args.peers.encode())
    h = c.c_void_p()
    manifests = (c.c_uint64 * 6)()
    lib.kimi_fast_init_collector.argtypes = [c.POINTER(Config), c.POINTER(c.c_void_p), c.POINTER(c.c_uint64)]
    lib.kimi_fast_run_follower.argtypes = [c.c_void_p]
    lib.kimi_fast_capture_last.argtypes = [c.c_void_p, c.c_void_p, c.c_uint32, c.c_void_p, c.c_uint64]
    lib.kimi_fast_free.argtypes = [c.c_void_p]
    lib.kimi_fast_free.restype = None

    def check(rc):
        if rc:
            raise RuntimeError(f"collector failed on rank {args.rank}, status {rc}")

    check(lib.kimi_fast_init_collector(c.byref(cfg), c.byref(h), manifests))
    try:
        if args.rank:
            check(lib.kimi_fast_run_follower(h))
            return
        words = np.empty((LAYERS, WIDTH), dtype="<u2")
        for name, label, tokens, digest in samples:
            check(lib.kimi_fast_capture_last(h, tokens.ctypes.data, len(tokens), words.ctypes.data, words.size))
            act = (words.astype("<u4") << 16).view("<f4")
            if not np.isfinite(act).all():
                raise ValueError(f"nonfinite row for {name}")
            metadata = dict(hook=HOOK, label=label, n_tokens=str(len(tokens)), token_sha256=digest,
                            source=SOURCE, revision=args.revision, library_sha256=library_hash,
                            manifests="".join(f"{m:016x}" for m in manifests))
            publish(args.out / (name + ".safetensors"), save({"act_last": act}, metadata))
        publish(args.out / "COMPLETE", str(len(samples)).encode())
    finally:
        lib.kimi_fast_free(h)


def gguf(dirs, layers, revision, contrast, provenance, manifests):
    # Contiguous f32 rows of width 7168 are individually 32-byte aligned.
    raw = np.ascontiguousarray(dirs, dtype="<f4").tobytes()
    org, name = SOURCE.split("/")
    meta = {
        "general.architecture": "controlvector", "general.name": "Kimi-K3.1-Pro GLP lab",
        "controlvector.model_hint": "kimi_k31", "controlvector.layer_count": len(dirs),
        "general.base_model.count": 1, "general.base_model.0.organization": org,
        "general.base_model.0.name": name, "general.base_model.0.version": revision,
        "general.base_model.0.repo_url": "https://huggingface.co/" + SOURCE,
        "glp.spec_version": 1, "glp.mode": "project", "glp.rank": 1, "glp.alpha_default": 1.0,
        "glp.hook_point": HOOK, "glp.derived_at": HOOK, "glp.method": "difference_of_means",
        "kimi.pack_manifests": manifests,
        "glp.contrast": contrast, "glp.content_sha256": sha(raw), "kimi.capture_sha256": provenance,
        "glp.layer_ids_zero_based": ",".join(map(str, layers)),
    }

    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(dirs), len(meta)))
    for key, value in meta.items():
        buf += string(key)
        if isinstance(value, str):
            buf += struct.pack("<I", 8) + string(value)
        elif isinstance(value, float):
            buf += struct.pack("<If", 6, value)
        else:
            buf += struct.pack("<II", 4, value)
    for i, layer in enumerate(layers):
        buf += string(f"direction.{layer}") + struct.pack("<IQIQ", 1, WIDTH, 0, i * WIDTH * 4)
    return bytes(buf) + bytes(-len(buf) % 32) + raw


def layer_selection(args):
    if args.layers is not None:
        if args.first is not None or args.last is not None:
            raise ValueError("--layers cannot be combined with --first or --last")
        if not re.fullmatch(r"[0-9]{1,2}(,[0-9]{1,2})*", args.layers):
            raise ValueError("expected comma-separated layer indices")
        layers = [int(x) for x in args.layers.split(",")]
        if max(layers) >= LAYERS or len(set(layers)) != len(layers):
            raise ValueError("layer indices must be distinct and in 0..92")
        return sorted(layers)
    first = 1 if args.first is None else args.first
    last = LAYERS - 1 if args.last is None else args.last
    if not 0 <= first <= last < LAYERS:
        raise ValueError("invalid inclusive layer range")
    return list(range(first, last + 1))


def derive(args):
    layers = layer_selection(args)
    if not args.contrast.strip():
        raise ValueError("empty contrast description")
    files = sorted(args.input.glob("*.safetensors"))
    if not files or int((args.input / "COMPLETE").read_text()) != len(files):
        raise ValueError("incomplete capture set")
    sums = {k: np.zeros((len(layers), WIDTH), np.float64) for k in ("positive", "negative")}
    counts = dict.fromkeys(sums, 0)
    identity, seen, hashes = None, set(), []
    for path in files:
        with safe_open(path, framework="numpy") as f:
            m = f.metadata()
            key = m["source"], m["revision"], m["library_sha256"], m["manifests"]
            if key[0] != SOURCE or not re.fullmatch("[0-9a-f]{40}", key[1]) or not re.fullmatch("[0-9a-f]{64}", key[2]):
                raise ValueError(f"bad provenance in {path}")
            if not re.fullmatch("[0-9a-f]{96}", key[3]):
                raise ValueError(f"invalid manifest list in {path}")
            if identity is not None and key != identity:
                raise ValueError("mixed checkpoint or engine revisions")
            identity = key
            if (m["hook"] != HOOK or m["label"] not in sums or m["token_sha256"] in seen or
                    not re.fullmatch("[0-9a-f]{64}", m["token_sha256"]) or not 9 <= int(m["n_tokens"]) <= 262144):
                raise ValueError(f"wrong hook, label, token metadata or repeated prompt in {path}")
            seen.add(m["token_sha256"])
            if f.get_slice("act_last").get_shape() != [LAYERS, WIDTH]:
                raise ValueError(f"wrong shape in {path}")
            x = f.get_tensor("act_last")
            if x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"invalid values in {path}")
            sums[m["label"]] += x[layers]
            counts[m["label"]] += 1
            hashes.append(sha(path.read_bytes()))
    if min(counts.values()) == 0:
        raise ValueError("both groups are required")
    diff = sums["positive"] / counts["positive"] - sums["negative"] / counts["negative"]
    norm = np.linalg.norm(diff, axis=1)
    if np.any(norm == 0):
        raise ValueError("degenerate mean difference, narrow the layer range or review captures")
    data = gguf(diff / norm[:, None], layers, identity[1], args.contrast, sha("".join(hashes).encode()), identity[3])
    publish(args.out, data)
    selection = ",".join(map(str, layers)) if args.layers is not None else f"{layers[0]}..{layers[-1]}"
    print(f"{counts} layers {selection} file sha256 {sha(data)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    p = modes.add_parser("capture")
    p.set_defaults(run=capture)
    for flag in ("lib", "model", "input", "out"):
        p.add_argument("--" + flag, type=Path, required=flag in ("lib", "model"))
    p.add_argument("--revision")
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--context", type=int, default=8192, metavar="N")
    p.add_argument("--peers", required=True)
    p.add_argument("--verbs", required=True)
    p = modes.add_parser("derive")
    p.set_defaults(run=derive)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first", type=int, help="first layer inclusive (default 1)")
    p.add_argument("--last", type=int, help="last layer inclusive (default 92)")
    p.add_argument("--layers", help="distinct zero-based layer IDs, e.g. 11,23,35,47,59,71,83")
    p.add_argument("--contrast", required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
