#!/usr/bin/env python3
"""Build (or verify) `tp4_boot_meta.bin` directly from a TP4 `rank{r}.kimi` pack.

Zero external dependencies (Python 3 stdlib only). Reads only the 168-byte scale
magnitude headers of each expert + 4 KiB KMOECS01 sign tail per MoE layer (~14 MiB
total sparse pread across 92 layers), completing in ~1-3 seconds with <32 MiB RAM.

Usage:
  python3 scripts/build_tp4_boot_meta.py \
      --pack ~/models/kimi-pack-v6-tp4/rank0.kimi \
      --out  ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin

  python3 scripts/build_tp4_boot_meta.py \
      --pack   ~/models/kimi-pack-v6-tp4/rank0.kimi \
      --verify ~/models/kimi-pack-v6-tp4/tp4_boot_meta.bin
"""

import argparse
import os
import struct
import sys
import tempfile
import time

PACK_V6_MAGIC = 0x36564B50494D494B  # "KIMIPKV6"
PACK_V6_VERSION = 6
PACK_V6_PRECISION = 0x4B335031  # "K3P1"
LAYOUT_MOE_CS_TP4_DISK = 7

BOOT_META_MAGIC = 0x3450544D42494D4B  # "KIMBMT4\0"
BOOT_META_VERSION = 1
RUNTIME_MAGS_HALVES = 96

EXPERT_CODES_BYTES = 3 * 516096  # 1,548,288 B
EXPERT_SCALES_BYTES = 8192
EXPERT_STRIDE_BYTES = EXPERT_CODES_BYTES + EXPERT_SCALES_BYTES  # 1,556,480 B
SIGN_TAIL_BYTES = 4096
SIGN_TAIL_MAGIC_OFF = 2 * 112 * 4  # 896
SIGN_TAIL_MAGIC = 0x31305343454F4D4B  # "KMOECS01"
SIGN_TAIL_VERSION = 1

_MASK64 = 0xFFFFFFFFFFFFFFFF
_P1 = 11400714785074694791
_P2 = 14029467366897019727
_P3 = 1609587929392839161
_P4 = 9650029242287828579
_P5 = 2870177450012600261


def xxh64(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Bit-exact XXH64 matching pack_v6/kimi_packer_v6.cpp & tp4_pack_format.h."""
    mv = memoryview(data)
    n = len(mv)
    mask = _MASK64
    p1, p2, p3, p4, p5 = _P1, _P2, _P3, _P4, _P5

    pos = 0
    if n >= 32:
        v1 = (seed + p1 + p2) & mask
        v2 = (seed + p2) & mask
        v3 = seed & mask
        v4 = (seed - p1) & mask
        n32 = n & ~31
        for k1, k2, k3, k4 in struct.iter_unpack("<QQQQ", mv[:n32]):
            v1 = (v1 + k1 * p2) & mask
            v1 = (((v1 << 31) | (v1 >> 33)) & mask) * p1 & mask
            v2 = (v2 + k2 * p2) & mask
            v2 = (((v2 << 31) | (v2 >> 33)) & mask) * p1 & mask
            v3 = (v3 + k3 * p2) & mask
            v3 = (((v3 << 31) | (v3 >> 33)) & mask) * p1 & mask
            v4 = (v4 + k4 * p2) & mask
            v4 = (((v4 << 31) | (v4 >> 33)) & mask) * p1 & mask
        pos = n32

        h64 = (
            (((v1 << 1) | (v1 >> 63)) & mask)
            + (((v2 << 7) | (v2 >> 57)) & mask)
            + (((v3 << 12) | (v3 >> 52)) & mask)
            + (((v4 << 18) | (v4 >> 46)) & mask)
        ) & mask

        for v in (v1, v2, v3, v4):
            t = (v * p2) & mask
            t = (((t << 31) | (t >> 33)) & mask) * p1 & mask
            h64 = ((h64 ^ t) * p1 + p4) & mask
    else:
        h64 = (seed + p5) & mask

    h64 = (h64 + n) & mask

    while pos + 8 <= n:
        (k1,) = struct.unpack_from("<Q", mv, pos)
        k1 = (k1 * p2) & mask
        k1 = (((k1 << 31) | (k1 >> 33)) & mask) * p1 & mask
        h64 ^= k1
        h64 = ((((h64 << 27) | (h64 >> 37)) & mask) * p1 + p4) & mask
        pos += 8

    if pos + 4 <= n:
        (k1,) = struct.unpack_from("<I", mv, pos)
        h64 ^= (k1 * p1) & mask
        h64 = ((((h64 << 23) | (h64 >> 41)) & mask) * p2 + p3) & mask
        pos += 4

    while pos < n:
        h64 ^= (mv[pos] * p5) & mask
        h64 = ((((h64 << 11) | (h64 >> 53)) & mask) * p1) & mask
        pos += 1

    h64 ^= h64 >> 33
    h64 = (h64 * p2) & mask
    h64 ^= h64 >> 29
    h64 = (h64 * p3) & mask
    h64 ^= h64 >> 32
    return h64


def pread_exact(fd: int, size: int, offset: int) -> bytes:
    out = bytearray()
    while len(out) < size:
        chunk = os.pread(fd, size - len(out), offset + len(out))
        if not chunk:
            raise EOFError(f"Short pread at offset {offset + len(out)} (needed {size} B)")
        out.extend(chunk)
    return bytes(out)


def validate_sign_tail(tail: bytes, layer_idx: int) -> None:
    if len(tail) != SIGN_TAIL_BYTES:
        raise ValueError(f"L{layer_idx:02d}: bad sign tail length {len(tail)}")
    magic, ver = struct.unpack_from("<QI", tail, SIGN_TAIL_MAGIC_OFF)
    if magic != SIGN_TAIL_MAGIC or ver != SIGN_TAIL_VERSION:
        raise ValueError(f"L{layer_idx:02d}: bad KMOECS01 magic/version ({hex(magic)}, {ver})")
    if any(tail[SIGN_TAIL_MAGIC_OFF + 12 :]):
        raise ValueError(f"L{layer_idx:02d}: non-zero sign tail trailing padding")
    for w in range(0, 224, 4):
        (word,) = struct.unpack_from("<I", tail, w * 4)
        if word & 1:
            raise ValueError(f"L{layer_idx:02d}: sign tail sets block-start bit at word {w}")


def extract_boot_meta(pack_path: str) -> bytes:
    fd = os.open(pack_path, os.O_RDONLY)
    try:
        hdr = pread_exact(fd, 160, 0)
        (
            magic,
            version,
            precision,
            rank,
            world_size,
            start_layer,
            num_layers,
            total_model_layers,
            flags,
            num_sections,
            num_tensors,
            manifest_off,
            manifest_bytes,
            manifest_xxh64,
            total_file_bytes,
            expert_stride,
            expert_scales,
        ) = struct.unpack("<QIIIIIIIIIIQQQQII", hdr[:88])
        (header_xxh64,) = struct.unpack("<Q", hdr[152:160])

        if magic != PACK_V6_MAGIC or version != PACK_V6_VERSION or precision != PACK_V6_PRECISION:
            raise ValueError(f"Not a valid PackV6 file: {pack_path}")
        if xxh64(hdr[:152]) != header_xxh64:
            raise ValueError(f"PackV6 header XXH64 mismatch in {pack_path}")
        if world_size != 4:
            raise ValueError(f"Expected world_size==4 TP4 pack, got world_size={world_size}")
        if expert_stride != EXPERT_STRIDE_BYTES or expert_scales != EXPERT_SCALES_BYTES:
            raise ValueError(
                f"Expected TP4 disk stride/scales ({EXPERT_STRIDE_BYTES}/{EXPERT_SCALES_BYTES}), "
                f"got ({expert_stride}/{expert_scales})"
            )

        mbuf = pread_exact(fd, manifest_bytes, manifest_off)
        if xxh64(mbuf) != manifest_xxh64:
            raise ValueError(f"PackV6 manifest XXH64 mismatch in {pack_path}")

        sec_offs = []
        off = 0
        for _ in range(num_sections):
            kind, sflags, foff, fbytes, lbytes, shash = struct.unpack_from("<IIQQQQ", mbuf, off)
            sec_offs.append((kind, foff, lbytes))
            off += 40
        off += num_layers * 104

        moe_tensors = []
        for _ in range(num_tensors):
            raw = mbuf[off : off + 128]
            off += 128
            name = raw[:64].split(b"\0", 1)[0].decode("ascii", errors="replace")
            sidx, dtype, layout, lidx, ois, blen, r0, rr, d0, d1, d2, d3, thash = struct.unpack(
                "<IIIIQQIIIIIIQ", raw[64:]
            )
            if layout == LAYOUT_MOE_CS_TP4_DISK:
                moe_tensors.append((lidx, name, sidx, ois, blen, d0))

        if not moe_tensors:
            raise ValueError(f"No LAYOUT_MOE_CS_TP4_DISK tensors found in {pack_path}")
        moe_tensors.sort(key=lambda x: x[0])

        num_moe_layers = len(moe_tensors)
        num_experts = moe_tensors[0][5]
        mags_bytes = num_moe_layers * num_experts * RUNTIME_MAGS_HALVES * 2
        tails_bytes = num_moe_layers * SIGN_TAIL_BYTES
        mags_buf = bytearray(mags_bytes)
        tails_buf = bytearray(tails_bytes)

        for seq, (lidx, name, sidx, ois, blen, n_exp) in enumerate(moe_tensors):
            if n_exp != num_experts:
                raise ValueError(f"{name}: expert count mismatch ({n_exp} != {num_experts})")
            expected_blen = n_exp * EXPERT_STRIDE_BYTES + SIGN_TAIL_BYTES
            if blen != expected_blen:
                raise ValueError(f"{name}: byte_len {blen} != expected {expected_blen}")
            sec_base = sec_offs[sidx][1] + ois

            layer_mags_off = seq * num_experts * RUNTIME_MAGS_HALVES * 2
            for e in range(num_experts):
                sc_off = sec_base + e * EXPERT_STRIDE_BYTES + EXPERT_CODES_BYTES
                # gate_up_su_b0[56] (112 B) + down_sv_b0[28] (56 B) = 168 B
                rec = pread_exact(fd, 168, sc_off)
                dst_off = layer_mags_off + e * 192
                mags_buf[dst_off : dst_off + 112] = rec[0:112]
                mags_buf[dst_off + 128 : dst_off + 184] = rec[112:168]

            tail = pread_exact(fd, SIGN_TAIL_BYTES, sec_base + n_exp * EXPERT_STRIDE_BYTES)
            validate_sign_tail(tail, lidx)
            tails_buf[seq * SIGN_TAIL_BYTES : (seq + 1) * SIGN_TAIL_BYTES] = tail

        payload = bytes(mags_buf) + bytes(tails_buf)
        payload_hash = xxh64(payload)

        hdr_out = struct.pack(
            "<QIIIIQQQQQ",
            BOOT_META_MAGIC,
            BOOT_META_VERSION,
            num_moe_layers,
            num_experts,
            RUNTIME_MAGS_HALVES,
            64,
            mags_bytes,
            64 + mags_bytes,
            tails_bytes,
            payload_hash,
        )
        assert len(hdr_out) == 64
        return hdr_out + payload
    finally:
        os.close(fd)


def atomic_write(path: str, data: bytes) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tp4_boot_meta.", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build or verify tp4_boot_meta.bin directly from a TP4 rank{r}.kimi pack."
    )
    ap.add_argument("--pack", required=True, help="Path to TP4 rank0.kimi (or any rank{r}.kimi)")
    ap.add_argument("--out", help="Output path for tp4_boot_meta.bin")
    ap.add_argument("--verify", help="Existing tp4_boot_meta.bin to verify bit-for-bit against --pack")
    args = ap.parse_args()

    if not args.out and not args.verify:
        ap.error("Specify --out <path> and/or --verify <path>")

    t0 = time.monotonic()
    blob = extract_boot_meta(args.pack)
    dt = time.monotonic() - t0
    _, ver, nml, ne, mhpe, moff, mbytes, soff, sbytes, phash = struct.unpack("<QIIIIQQQQQ", blob[:64])

    if args.verify:
        with open(args.verify, "rb") as f:
            existing = f.read()
        if existing != blob:
            print(
                f"[build_tp4_boot_meta] FAIL: {args.verify} does not match {args.pack} "
                f"(got {len(existing)} B vs expected {len(blob)} B)",
                file=sys.stderr,
            )
            return 1
        print(
            f"[build_tp4_boot_meta] VERIFY PASS: {args.verify} is 100% bit-identical to {args.pack} "
            f"({nml} MoE layers, {ne} experts, {len(blob)} B, xxh64={hex(phash)}, {dt:.2f}s)"
        )

    if args.out:
        atomic_write(args.out, blob)
        print(
            f"[build_tp4_boot_meta] DONE: wrote {args.out} "
            f"({nml} MoE layers, {ne} experts, {len(blob) / (1024 * 1024):.2f} MiB, "
            f"xxh64={hex(phash)}, {dt:.2f}s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
