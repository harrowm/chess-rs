#!/usr/bin/env python3
"""Pack `chess-rs datagen` text/gzip shards (`FEN | score_cp | wdl`) into native 32-byte
`bulletformat::ChessBoard` binary records (`.data`) for ultra-fast CUDA training with `bullet`.

Native `bulletformat::ChessBoard` layout (32 bytes, little-endian, STM-oriented):
    [0..8]   uint64  occ       Occupied bitboard oriented to side-to-move (`sq ^ 56` if Black)
    [8..24]  uint8   pcs[16]   4-bit piece nibbles in ascending bit order of `occ`:
                                 bits 0..2 = piece (0=P, 1=N, 2=B, 3=R, 4=Q, 5=K)
                                 bit 3     = color relative to STM (0=friendly, 1=opponent)
    [24..26] int16   score     Side-to-move centipawn score (clamped to [-32000, 32000])
    [26]     uint8   result    Side-to-move outcome: 0=loss, 1=draw, 2=win
    [27]     uint8   ksq       STM king square (STM-oriented, 0..63)
    [28]     uint8   opp_ksq   NTM king square (NTM-oriented, i.e. `opp_stm_sq ^ 56`, 0..63)
    [29..32] uint8   extra[3]  Zero padding

Usage:
    python3 kaggle/pack_bullet.py --out testdata/gen6.data testdata/shard_*.txt.gz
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

# (piece_kind 0..5, is_black 0..1)
PIECE_INFO = {
    "P": (0, 0),
    "N": (1, 0),
    "B": (2, 0),
    "R": (3, 0),
    "Q": (4, 0),
    "K": (5, 0),
    "p": (0, 1),
    "n": (1, 1),
    "b": (2, 1),
    "r": (3, 1),
    "q": (4, 1),
    "k": (5, 1),
}


def pack_bullet_line(line: str) -> bytes | None:
    """Parse one `FEN | white_cp | white_wdl` line into a 32-byte `bulletformat::ChessBoard`."""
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
        white_cp = int(parts[1].strip())
        white_wdl = float(parts[2].strip())
    except ValueError:
        return None

    if not (0.0 <= white_wdl <= 1.0):
        return None

    stm_cp = white_cp if stm == 0 else -white_cp
    stm_cp = max(-32000, min(32000, stm_cp))
    stm_wdl = white_wdl if stm == 0 else (1.0 - white_wdl)
    result = 2 if stm_wdl >= 0.75 else (1 if stm_wdl >= 0.25 else 0)

    flip = 56 if stm == 1 else 0
    sq_pieces: list[tuple[int, int]] = []
    our_ksq = 255
    opp_ksq = 255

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
        info = PIECE_INFO.get(ch)
        if info is None or rank < 0 or file_idx >= 8:
            return None
        kind, is_black = info
        raw_sq = (rank << 3) | file_idx
        stm_sq = raw_sq ^ flip
        is_opp = 0 if is_black == stm else 1
        code = (is_opp << 3) | kind
        if kind == 5:
            if is_opp == 0:
                our_ksq = stm_sq
            else:
                # `bulletformat` stores opp_ksq in opponent's perspective (flipped vertically).
                opp_ksq = stm_sq ^ 56
        sq_pieces.append((stm_sq, code))
        file_idx += 1

    count = len(sq_pieces)
    if count < 2 or count > 32 or our_ksq > 63 or opp_ksq > 63:
        return None

    sq_pieces.sort(key=lambda pair: pair[0])
    occ = 0
    pcs = bytearray(16)
    for idx, (sq, code) in enumerate(sq_pieces):
        occ |= 1 << sq
        if idx & 1:
            pcs[idx >> 1] |= code << 4
        else:
            pcs[idx >> 1] = code

    return RECORD_STRUCT.pack(occ, bytes(pcs), stm_cp, result, our_ksq, opp_ksq, 0, 0, 0)


def _pack_worker(args: tuple[str, str]) -> tuple[str, int, int]:
    src_path, tmp_out = args
    opener = gzip.open if src_path.endswith(".gz") else open
    kept = 0
    skipped = 0
    buf = bytearray()
    flush_bytes = 32 * 65536  # 2 MiB

    with opener(src_path, "rt", encoding="utf-8", errors="ignore") as fin, open(
        tmp_out, "wb"
    ) as fout:
        for line in fin:
            rec = pack_bullet_line(line)
            if rec is None:
                skipped += 1
                continue
            buf.extend(rec)
            kept += 1
            if len(buf) >= flush_bytes:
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
        description="Pack chess-rs datagen shards into native 32-byte bulletformat .data records."
    )
    parser.add_argument("inputs", nargs="+", help="Input .txt or .txt.gz shard paths/globs.")
    parser.add_argument("--out", required=True, help="Output .data file path.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Parallel worker processes.",
    )
    args = parser.parse_args()

    files = expand_inputs(args.inputs)
    if not files:
        print("error: no input files matched", file=sys.stderr)
        return 2

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    print(f"Packing {len(files)} shard(s) -> {out_path} (bulletformat ChessBoard)...")
    jobs = [(f, f"{out_path}.part{i}") for i, f in enumerate(files)]

    total_kept = 0
    total_skipped = 0
    part_paths: list[str] = []

    if len(jobs) == 1 or args.workers <= 1:
        for job in jobs:
            part, kept, skipped = _pack_worker(job)
            part_paths.append(part)
            total_kept += kept
            total_skipped += skipped
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for part, kept, skipped in pool.map(_pack_worker, jobs):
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
        f"Done in {elapsed:.1f}s: {total_kept:,} bulletformat samples ({total_skipped:,} skipped) -> "
        f"{out_path} ({size_mb:.1f} MiB, {total_kept / elapsed:,.0f} pos/s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
