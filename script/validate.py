#!/usr/bin/env python3
"""Validate the suite: corpus integrity against the expectations manifest,
and the manifest facts re-derived from the committed PNG bytes."""
import hashlib
import json
import pathlib
import struct
import sys
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
MANIFEST = ROOT / "expectations" / "manifest.json"
SUITE = "eikopixel-png-testsuite"
SIGNATURE = b"\x89PNG\r\n\x1a\n"

SAMPLES_PER_PIXEL = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
VALID_DEPTHS = {
    0: (1, 2, 4, 8, 16),
    2: (8, 16),
    3: (1, 2, 4, 8),
    4: (8, 16),
    6: (8, 16),
}
ADAM7 = [
    (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
    (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2),
]

ERROR_KINDS = {
    "bad_signature", "bad_crc", "bad_chunk_type", "chunk_length_limit",
    "truncated_chunk_header", "truncated_chunk_data", "truncated_chunk_crc",
    "missing_ihdr", "ihdr_not_first", "invalid_ihdr", "missing_idat",
    "missing_iend", "invalid_iend", "trailing_data", "noncontiguous_idat",
    "missing_plte", "unexpected_plte", "bad_zlib",
    "apng_missing_actl", "apng_actl_after_idat", "apng_sequence_order",
    "apng_frame_count_mismatch",
}


def scanline_rows(width, height, bit_depth, color_type, interlace):
    """Byte length of every scanline row (filter octet excluded), in stream order."""
    samples_per_pixel = SAMPLES_PER_PIXEL[color_type]
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]
    rows = []
    for x0, y0, dx, dy in passes:
        if width <= x0 or height <= y0:
            continue
        pass_width = (width - x0 + dx - 1) // dx
        pass_height = (height - y0 + dy - 1) // dy
        row_bytes = (pass_width * samples_per_pixel * bit_depth + 7) // 8
        rows.extend([row_bytes] * pass_height)
    return rows


def walk_chunks(data: bytes):
    """Split a PNG into (kind, payload) chunks. Returns (chunks, problem)."""
    if data[:8] != SIGNATURE:
        return None, "bad signature"
    position = 8
    chunks = []
    while position < len(data):
        if position + 12 > len(data):
            return None, f"truncated chunk header at {position}"
        length = struct.unpack(">I", data[position:position + 4])[0]
        kind = data[position + 4:position + 8]
        end = position + 12 + length
        if end > len(data):
            return None, f"chunk at {position} overruns the stream"
        if not all(65 <= byte <= 90 or 97 <= byte <= 122 for byte in kind):
            return None, f"chunk type {kind!r} is not ASCII letters"
        payload = data[position + 8:position + 8 + length]
        stored = struct.unpack(">I", data[end - 4:end])[0]
        if stored != zlib.crc32(kind + payload) & 0xFFFFFFFF:
            return None, f"chunk {kind.decode('latin-1')} CRC mismatch"
        chunks.append((kind.decode("ascii"), payload))
        position = end
    return chunks, None


def check_ok(relative, data, entry, fail):
    """Re-derive the manifest facts from a valid fixture's bytes."""
    chunks, problem = walk_chunks(data)
    if problem:
        fail(relative, problem)
        return
    kinds = [kind for kind, _ in chunks]
    if kinds[0] != "IHDR" or kinds[-1] != "IEND":
        fail(relative, "IHDR must be first and IEND last")
        return
    if kinds.count("IHDR") != 1 or kinds.count("IEND") != 1:
        fail(relative, "exactly one IHDR and one IEND are required")
        return
    idat = [payload for kind, payload in chunks if kind == "IDAT"]
    if not idat:
        fail(relative, "no IDAT chunk")
        return
    seen_other = False
    for kind in kinds[kinds.index("IDAT"):]:
        if kind == "IDAT" and seen_other:
            fail(relative, "IDAT chunks are not consecutive")
            return
        if kind != "IDAT":
            seen_other = True

    ihdr = chunks[0][1]
    if len(ihdr) != 13:
        fail(relative, f"IHDR payload is {len(ihdr)} bytes, not 13")
        return
    (width, height, bit_depth, color_type, compression, filter_method,
     interlace) = struct.unpack(">IIBBBBB", ihdr)
    if width == 0 or height == 0:
        fail(relative, "zero image dimension")
    if color_type not in VALID_DEPTHS or bit_depth not in VALID_DEPTHS[color_type]:
        fail(relative, f"bit depth {bit_depth} invalid for colour type {color_type}")
        return
    if compression != 0 or filter_method != 0 or interlace not in (0, 1):
        fail(relative, "invalid IHDR compression, filter or interlace method")
        return

    plte_lengths = [len(p) for k, p in chunks if k == "PLTE"]
    if color_type == 3 and not plte_lengths:
        fail(relative, "indexed-colour image without PLTE")
    if color_type in (0, 4) and plte_lengths:
        fail(relative, "PLTE on greyscale colour type")
    for length in plte_lengths:
        if length % 3 or not 1 <= length // 3 <= 256:
            fail(relative, "PLTE length is not 1-256 RGB triples")
        elif color_type == 3 and length // 3 > 1 << bit_depth:
            fail(relative, "PLTE has more entries than the bit depth allows")

    rows = scanline_rows(width, height, bit_depth, color_type, interlace)
    try:
        inflated = zlib.decompress(b"".join(idat))
    except zlib.error as error:
        fail(relative, f"IDAT does not inflate: {error}")
        return
    if len(inflated) != sum(1 + row for row in rows):
        fail(relative, "inflated IDAT size does not match the image geometry")
        return
    position = 0
    for row in rows:
        if inflated[position] > 4:
            fail(relative, f"invalid scanline filter type {inflated[position]}")
            return
        position += 1 + row

    facts = {
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "interlace": interlace,
        "chunks": kinds,
        "frames": 1,
    }
    actl = [payload for kind, payload in chunks if kind == "acTL"]
    if actl:
        if len(actl[0]) != 8:
            fail(relative, "acTL payload is not 8 bytes")
            return
        frames, plays = struct.unpack(">II", actl[0])
        facts["frames"] = frames
        facts["plays"] = plays
        if kinds.count("fcTL") != frames:
            fail(relative, f"acTL declares {frames} frames but {kinds.count('fcTL')} fcTL chunks exist")
    for key, value in facts.items():
        if entry.get(key) != value:
            fail(relative, f"manifest {key}={entry.get(key)!r} but fixture has {value!r}")
    if "plays" in facts and "plays" not in entry:
        fail(relative, "manifest is missing plays")
    if "plays" not in facts and "plays" in entry:
        fail(relative, "manifest carries plays for a non-animated PNG")


def main() -> int:
    if not MANIFEST.exists():
        print("FAIL: expectations/manifest.json is missing")
        return 1
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("schema") != 1:
        print("FAIL: manifest schema must be 1")
        return 1
    if manifest.get("suite") != SUITE:
        print(f"FAIL: manifest suite must be {SUITE}")
        return 1

    actual = sorted(p.relative_to(CORPUS).as_posix()
                    for p in CORPUS.rglob("*.png"))
    expected = sorted(manifest["fixtures"])
    if actual != expected:
        missing = sorted(set(actual) - set(expected))
        extra = sorted(set(expected) - set(actual))
        print(f"FAIL: corpus and manifest disagree; missing={missing} extra={extra}")
        return 1

    failures = []

    def fail(relative, message):
        failures.append(f"{relative}: {message}")

    for relative, entry in sorted(manifest["fixtures"].items()):
        data = (CORPUS / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            fail(relative, "sha256 mismatch")
        if len(data) != entry.get("size"):
            fail(relative, f"size {len(data)} != manifest {entry.get('size')}")
        status = entry.get("status")
        if status == "ok":
            check_ok(relative, data, entry, fail)
        elif status == "error":
            if entry.get("error") not in ERROR_KINDS:
                fail(relative, f"unknown error kind {entry.get('error')!r}")
        else:
            fail(relative, f"unknown status {status!r}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    ok = sum(1 for e in manifest["fixtures"].values() if e["status"] == "ok")
    error = len(manifest["fixtures"]) - ok
    print(f"ok: {len(actual)} fixtures validated against the manifest "
          f"({ok} valid, {error} error)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
