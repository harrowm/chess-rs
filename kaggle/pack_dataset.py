#!/usr/bin/env python3
"""Pack `chess-rs datagen` text/gzip shards (`FEN | score_cp | wdl`) into compact 32-byte binary
records for high-throughput GPU NNUE training on Kaggle Notebooks.

32-byte little-endian record layout (`chess-rs` packed NNUE sample):
    [0..8]   uint64  occ          Occupied bitboard (bit 0 = a1 .. bit 63 = h8)
    [8..24]  uint8   pieces[16]   4-bit piece code per set bit of `occ` in LSB order:
                                    bits 0..2 = piece (0=P, 1=N, 2=B, 3=R, 4=Q, 5=K)
                                    bit 3     = color (0=White, 1=Black)
                                    low nibble = even piece index, high nibble = odd index
    [24..26] int16   score_cp     White-perspective search score (clamped to [-32000, 32000])
    [26]     uint8   wdl          White outcome: 0=Black win (0.0), 1=Draw (0.5), 2=White win (1.0)
    [27]     uint8   stm          Side to move: 0=White, 1=Black
    [28]     uint8   w_king       White king square (0..63)
    [29]     uint8   b_king       Black king square (0..63)
    [30]     uint8   piece_count  Number of pieces on board (2..32)
    [31]     uint8   flags        Reserved (0)

Usage:
    python3 kaggle/pack_dataset.py --out testdata/gen6.bin testdata/shard_*.txt.gz
"""

from __future__ import annotations

import argparse
import glob
import gzip
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable

RECORD_STRUCT = struct.Struct("<Q16shBBBBBB")
assert RECORD_STRUCT.size == 32

PIECE_CODES = {
    "P": 0,
    "N": 1,
    "B": 2,
    "R": 3,
    "Q": 4,
    "K": 5,
    "p": 8,
    "n": 9,
    "b": 10,
    "r": 11,
    "q": 12,
    "k": 13,
}


def pack_line(line: str) -> bytes | None:
    """Parse a single `FEN | score_cp | wdl` line into a 32-byte record."""
    parts = line.split("|")
    if len(parts) < 3:
        return None
    fen_fields = parts[0].strip().split()
    if len(fen_fields) < 2:
        return None

    board_str = fen_fields[0]
    stm_char = fen_fields[1]
    if stm_char == "w":
        stm = 0
    elif stm_char == "b":
        stm = 1
    else:
        return None

    try:
        score_cp = int(parts[1].strip())
        wdl_f = float(parts[2].strip())
    except ValueError:
        return None

    if not (0.0 <= wdl_f <= 1.0):
        return None

    score_cp = max(-32000, min(32000, score_cp))
    wdl = 2 if wdl_f >= 0.75 else (1 if wdl_f >= 0.25 else 0)

    # Collect pieces in square index order (a1=0 .. h8=63) so LSB order matches bitboard iteration.
    sq_pieces: list[tuple[int, int]] = []
    w_king = 255
    b_king = 255
    rank = 7
    file_idx = 0
    for ch in board_str:
        if ch == "/":
            rank -= 1
            file_idx = 0
            continue
        if "1" <= ch <= "8":
            file_idx += ord(ch) - ord("0")
            continue
        code = PIECE_CODES.get(ch)
        if code is None or rank < 0 or file_idx >= 8:
            return None
        sq = (rank << 3) | file_idx
        if code == 5:
            w_king = sq
        elif code == 13:
            b_king = sq
        sq_pieces.append((sq, code))
        file_idx += 1

    count = len(sq_pieces)
    if count < 2 or count > 32 or w_king > 63 or b_king > 63:
        return None

    sq_pieces.sort(key=lambda pair: pair[0])
    occ = 0
    packed = bytearray(16)
    for idx, (sq, code) in enumerate(sq_pieces):
        occ |= 1 << sq
        if idx & 1:
            packed[idx >> 1] |= code << 4
        else:
            packed[idx >> 1] = code

    return RECORD_STRUCT.pack(occ, bytes(packed), score_cp, wdl, stm, w_king, b_king, count, 0)


def _pack_file_worker(args: tuple[str, str]) -> tuple[str, int, int]:
    src_path, tmp_out = args
    opener = gzip.open if src_path.endswith(".gz") else open
    kept = 0
    skipped = 0
    buf = bytearray()
    flush_threshold = 32 * 65536  # 2 MiB chunks

    with opener(src_path, "rt", encoding="utf-8", errors="ignore") as fin, open(
        tmp_out, "wb"
    ) as fout:
        for line in fin:
            rec = pack_line(line)
            if rec is None:
                skipped += 1
                continue
            buf.extend(rec)
            kept += 1
            if len(buf) >= flush_threshold:
                fout.write(buf)
                buf.clear()
        if buf:
            fout.write(buf)

    return tmp_out, kept, skipped


def expand_inputs(patterns: Iterable[str]) -> list[str]:
    files: list[str] = []
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            files.extend(matches)
        elif os.path.exists(pat):
            files.append(pat)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pack chess-rs datagen .txt/.txt.gz shards into 32-byte GPU training records."
    )
    parser.add_argument("inputs", nargs="+", help="Input .txt or .txt.gz shard paths/globs.")
    parser.add_argument("--out", required=True, help="Output .bin file path.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Parallel worker processes (default: CPU count - 1).",
    )
    args = parser.parse_args()

    files = expand_inputs(args.inputs)
    if not files:
        print("error: no input files matched", file=sys.stderr)
        return 2

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    print(f"Packing {len(files)} shard(s) -> {out_path} with {args.workers} worker(s)...")
    jobs = [(f, f"{out_path}.part{i}") for i, f in enumerate(files)]

    total_kept = 0
    total_skipped = 0
    part_paths: list[str] = []

    if len(jobs) == 1 or args.workers <= 1:
        for job in jobs:
            part, kept, skipped = _pack_file_worker(job)
            part_paths.append(part)
            total_kept += kept
            total_skipped += skipped
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for part, kept, skipped in pool.map(_pack_file_worker, jobs):
                part_paths.append(part)
                total_kept += kept
                total_skipped += skipped

    with open(out_path, "wb") as fout:
        for part in part_paths:
            with open(part, "rb") as fin:
                while chunk := fin.read(8 * 1024 * 1024):
                    fout.write(chunk)
            os.remove(part)

    elapsed = max(1e-6, time.monotonic() - t0)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Done in {elapsed:.1f}s: {total_kept:,} samples ({total_skipped:,} skipped) -> "
        f"{out_path} ({size_mb:.1f} MiB, {total_kept / elapsed:,.0f} pos/s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
