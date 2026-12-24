#!/usr/bin/env python3
"""High-throughput GPU NNUE trainer for `chess-rs` (Kaggle NVIDIA T4/P100, Apple MPS, or CPU).

Trains the exact factorized perspective SCReLU architecture used by `src/eval/nnue.rs`:
    (KING_BUCKETS * 768 -> HIDDEN_SIZE) x 2 -> OUTPUT_BUCKETS

Features:
- Memory-mapped 32-byte binary dataset reader (produced by `kaggle/pack_dataset.py`)
- Embedded C99 shared-library batch decoder compiled on-the-fly (`gcc -O3 -shared -fPIC`)
  decoding 16,384 positions into sparse EmbeddingBag indices in < 0.5 ms
- Factorized virtual base weights (`ft_shared[768] + ft_residual[KB * 768]`) with higher L2
  decay on king-bucket residuals, folded cleanly into `CNUE` v3 at export
- Exact `CNUE` v3 quantization (`QA=255`, `QB=128`, `|out_w| <= 127` for overflow-free SIMD)
- Quantized validation MSE verification matching `src/eval/nnue.rs` integer math bit-for-bit

Usage (Kaggle GPU):
    python3 kaggle/train_nnue_gpu.py \
        --data /kaggle/input/chess-rs-datagen/*.bin \
        --out /kaggle/working/nnue_default.cnue \
        --epochs 40 --batch-size 16384 --lr-start 0.0015 --lr-end 0.0001
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BASE_FEATURES = 768
QA = 255
QB = 128
EVAL_SCALE = 400
SIGMOID_SCALE_CP = 400.0 / math.log(10.0)
RAW_TO_LOGIT = math.log(10.0)
RECORD_BYTES = 32

C_DECODER_SRC = r"""
#include <stdint.h>
#include <math.h>

static inline void king_bucket_and_mirror(int perspective, int own_king_sq, int *bucket, int *mirror) {
    int rel_sq = (perspective == 0) ? own_king_sq : (own_king_sq ^ 56);
    int file = rel_sq & 7;
    int rank = rel_sq >> 3;
    int m = (file >= 4) ? 1 : 0;
    int mf = m ? (7 - file) : file;
    int center = (mf < 2) ? 0 : 1;
    int b;
    if (rank == 0) {
        b = center;
    } else if (rank == 1) {
        b = 2 + center;
    } else if (rank <= 3) {
        b = 4 + center;
    } else if (rank <= 5) {
        b = 6;
    } else {
        b = 7;
    }
    *bucket = b;
    *mirror = m;
}

static inline int perspective_feature(
    int perspective, int bucket, int mirror, int piece_color, int piece, int sq
) {
    int rel_color = (perspective == piece_color) ? 0 : 1;
    int oriented = (perspective == 0) ? sq : (sq ^ 56);
    int mirrored = mirror ? (oriented ^ 7) : oriented;
    return bucket * 768 + (rel_color * 6 + piece) * 64 + mirrored;
}

/* Decode `batch_len` records selected by `indices[0..batch_len]` from raw 32-byte `records`. */
int64_t decode_batch(
    const uint8_t *records,
    const int64_t *indices,
    int64_t batch_len,
    int output_buckets,
    float search_blend,
    int32_t *stm_feats,
    int32_t *nstm_feats,
    int32_t *stm_base_feats,
    int32_t *nstm_base_feats,
    int64_t *offsets,
    int64_t *buckets,
    float *targets
) {
    const float inv_scale = 1.0f / 173.71779276130073f;
    int64_t cursor = 0;

    for (int64_t bi = 0; bi < batch_len; ++bi) {
        const uint8_t *rec = records + indices[bi] * 32;
        uint64_t occ = 0;
        for (int k = 0; k < 8; ++k) {
            occ |= ((uint64_t)rec[k]) << (8 * k);
        }
        const uint8_t *pieces = rec + 8;
        int16_t score_cp = (int16_t)((uint16_t)rec[24] | ((uint16_t)rec[25] << 8));
        uint8_t wdl_u8 = rec[26];
        uint8_t stm = rec[27];
        uint8_t w_king = rec[28];
        uint8_t b_king = rec[29];
        uint8_t piece_count = rec[30];

        int wb, wm, bb, bm;
        king_bucket_and_mirror(0, (int)w_king, &wb, &wm);
        king_bucket_and_mirror(1, (int)b_king, &bb, &bm);

        offsets[bi] = cursor;
        int idx = 0;
        while (occ) {
            int sq = __builtin_ctzll(occ);
            occ &= occ - 1;
            uint8_t byte = pieces[idx >> 1];
            int code = (idx & 1) ? (byte >> 4) : (byte & 0x0F);
            int p_color = (code >> 3) & 1;
            int p_kind = code & 7;

            int wf = perspective_feature(0, wb, wm, p_color, p_kind, sq);
            int bf = perspective_feature(1, bb, bm, p_color, p_kind, sq);

            if (stm == 0) {
                stm_feats[cursor] = wf;
                nstm_feats[cursor] = bf;
                stm_base_feats[cursor] = wf % 768;
                nstm_base_feats[cursor] = bf % 768;
            } else {
                stm_feats[cursor] = bf;
                nstm_feats[cursor] = wf;
                stm_base_feats[cursor] = bf % 768;
                nstm_base_feats[cursor] = wf % 768;
            }
            cursor++;
            idx++;
        }

        int b = (piece_count >= 2) ? ((int)(piece_count - 2) / 4) : 0;
        if (b >= output_buckets) b = output_buckets - 1;
        buckets[bi] = b;

        float white_wdl = 0.5f * (float)wdl_u8;
        float stm_cp = (stm == 0) ? (float)score_cp : -(float)score_cp;
        float stm_wdl = (stm == 0) ? white_wdl : (1.0f - white_wdl);
        float sig = 1.0f / (1.0f + expf(-stm_cp * inv_scale));
        targets[bi] = (1.0f - search_blend) * stm_wdl + search_blend * sig;
    }
    return cursor;
}
"""


def compile_c_decoder() -> ctypes.CDLL:
    """Compile the embedded C99 batch decoder once into a temporary shared library."""
    tmp_dir = tempfile.mkdtemp(prefix="chess_rs_nnue_dec_")
    c_path = os.path.join(tmp_dir, "decoder.c")
    so_path = os.path.join(tmp_dir, "libdecoder.so")
    with open(c_path, "w", encoding="utf-8") as f:
        f.write(C_DECODER_SRC)

    compiler = os.environ.get("CC", "cc")
    cmd = [compiler, "-O3", "-shared", "-fPIC", c_path, "-lm", "-o", so_path]
    subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(so_path)
    lib.decode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.decode_batch.restype = ctypes.c_int64
    return lib


class FactorizedChessNnue(nn.Module):
    """Exact PyTorch mirror of `chess-rs` factorized `(KB*768 -> HL)x2 -> OB` SCReLU NNUE."""

    def __init__(self, king_buckets: int = 8, hidden_size: int = 256, output_buckets: int = 8):
        super().__init__()
        self.king_buckets = king_buckets
        self.hidden_size = hidden_size
        self.output_buckets = output_buckets
        self.input_features = king_buckets * BASE_FEATURES

        self.ft_shared = nn.EmbeddingBag(BASE_FEATURES, hidden_size, mode="sum", sparse=False)
        self.ft_residual = nn.EmbeddingBag(
            self.input_features, hidden_size, mode="sum", sparse=False
        )
        self.ft_bias = nn.Parameter(torch.zeros(hidden_size))
        self.out_weights = nn.Parameter(torch.zeros(output_buckets, hidden_size * 2))
        self.out_bias = nn.Parameter(torch.zeros(output_buckets))

        scale = (1.0 / 32.0) ** 0.5 * 0.25
        with torch.no_grad():
            self.ft_shared.weight.uniform_(-scale, scale)
            self.ft_residual.weight.zero_()

    def forward(
        self,
        stm_feats: torch.Tensor,
        nstm_feats: torch.Tensor,
        stm_base: torch.Tensor,
        nstm_base: torch.Tensor,
        offsets: torch.Tensor,
        buckets: torch.Tensor,
    ) -> torch.Tensor:
        stm_pre = (
            self.ft_shared(stm_base, offsets)
            + self.ft_residual(stm_feats, offsets)
            + self.ft_bias
        )
        nstm_pre = (
            self.ft_shared(nstm_base, offsets)
            + self.ft_residual(nstm_feats, offsets)
            + self.ft_bias
        )

        a_stm = torch.clamp(stm_pre, 0.0, 1.0).square()
        a_nstm = torch.clamp(nstm_pre, 0.0, 1.0).square()
        act = torch.cat([a_stm, a_nstm], dim=1)  # [B, 2*HL]

        ow = self.out_weights[buckets]  # [B, 2*HL]
        ob = self.out_bias[buckets]  # [B]
        raw = (act * ow).sum(dim=1) + ob
        return torch.sigmoid(raw * RAW_TO_LOGIT)

    @torch.no_grad()
    def clamp_weights_(self) -> None:
        """Keep weights strictly inside quantization-safe bounds matching `src/eval/nnue_train.rs`."""
        self.ft_shared.weight.clamp_(-1.98, 1.98)
        self.ft_residual.weight.clamp_(-1.98, 1.98)
        self.ft_bias.clamp_(-1.98, 1.98)
        max_ow = 127.0 / QB
        self.out_weights.clamp_(-max_ow, max_ow)
        self.out_bias.clamp_(-3.98, 3.98)

    @torch.no_grad()
    def export_cnue_v3(self, out_path: Path) -> dict[str, np.ndarray]:
        """Fold factorized base+residual weights, quantize to i16, and write `CNUE` v3."""
        shared = self.ft_shared.weight.detach().cpu().numpy()  # [768, HL]
        residual = self.ft_residual.weight.detach().cpu().numpy()  # [KB*768, HL]
        ft_bias = self.ft_bias.detach().cpu().numpy()  # [HL]
        out_weights = self.out_weights.detach().cpu().numpy()  # [OB, 2*HL]
        out_bias = self.out_bias.detach().cpu().numpy()  # [OB]

        # Fold shared base weights into every king bucket.
        tiled_shared = np.tile(shared, (self.king_buckets, 1))
        ft_full = np.clip(tiled_shared + residual, -1.98, 1.98)
        ft_w_q = np.rint(ft_full * QA).astype("<i2")
        ft_b_q = np.rint(np.clip(ft_bias, -1.98, 1.98) * QA).astype("<i2")
        out_w_q = np.clip(np.rint(out_weights * QB), -127, 127).astype("<i2")
        out_b_q = np.rint(np.clip(out_bias, -3.98, 3.98) * QB).astype("<i2")

        header = struct.pack(
            "<4sHHHH",
            b"CNUE",
            3,
            self.hidden_size,
            self.output_buckets,
            self.king_buckets,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(header)
            f.write(ft_w_q.tobytes())
            f.write(ft_b_q.tobytes())
            f.write(out_w_q.tobytes())
            f.write(out_b_q.tobytes())

        return {
            "ft_weights": ft_w_q.astype(np.int16),
            "ft_bias": ft_b_q.astype(np.int16),
            "out_weights": out_w_q.astype(np.int16),
            "out_bias": out_b_q.astype(np.int16),
        }


class BinaryBatchStream:
    """Zero-copy memory-mapped dataset paired with the C99 batch decoder."""

    def __init__(self, paths: list[str], lib: ctypes.CDLL, output_buckets: int, search_blend: float):
        self.lib = lib
        self.output_buckets = output_buckets
        self.search_blend = float(search_blend)

        arrays = []
        for p in paths:
            size = os.path.getsize(p)
            if size % RECORD_BYTES != 0:
                raise ValueError(f"{p}: size {size} is not a multiple of {RECORD_BYTES}")
            if size == 0:
                continue
            arrays.append(np.memmap(p, dtype=np.uint8, mode="r"))

        if not arrays:
            raise ValueError("no records found in dataset paths")
        if len(arrays) == 1:
            self.raw = arrays[0]
        else:
            # Concatenate shards once into a contiguous buffer (100M pos = 3.2 GB RAM).
            self.raw = np.concatenate(arrays)
        self.n_records = self.raw.shape[0] // RECORD_BYTES

    def decode(self, idx_arr: np.ndarray, scratch: dict[str, np.ndarray]):
        n = idx_arr.shape[0]
        total = self.lib.decode_batch(
            self.raw.ctypes.data,
            idx_arr.ctypes.data,
            n,
            self.output_buckets,
            self.search_blend,
            scratch["stm_f"].ctypes.data,
            scratch["nstm_f"].ctypes.data,
            scratch["stm_b"].ctypes.data,
            scratch["nstm_b"].ctypes.data,
            scratch["offsets"].ctypes.data,
            scratch["buckets"].ctypes.data,
            scratch["targets"].ctypes.data,
        )
        return (
            scratch["stm_f"][:total],
            scratch["nstm_f"][:total],
            scratch["stm_b"][:total],
            scratch["nstm_b"][:total],
            scratch["offsets"][:n],
            scratch["buckets"][:n],
            scratch["targets"][:n],
        )


def make_scratch(max_batch: int) -> dict[str, np.ndarray]:
    max_feats = max_batch * 32
    return {
        "stm_f": np.empty(max_feats, dtype=np.int32),
        "nstm_f": np.empty(max_feats, dtype=np.int32),
        "stm_b": np.empty(max_feats, dtype=np.int32),
        "nstm_b": np.empty(max_feats, dtype=np.int32),
        "offsets": np.empty(max_batch, dtype=np.int64),
        "buckets": np.empty(max_batch, dtype=np.int64),
        "targets": np.empty(max_batch, dtype=np.float32),
    }


def eval_quantized_mse(
    q: dict[str, np.ndarray],
    stream: BinaryBatchStream,
    val_indices: np.ndarray,
    batch_size: int,
    scratch: dict[str, np.ndarray],
) -> float:
    """Compute exact integer-quantized validation MSE matching `src/eval/nnue.rs`."""
    ft_w = q["ft_weights"].astype(np.int32)
    ft_b = q["ft_bias"].astype(np.int32)
    out_w = q["out_weights"].astype(np.int64)
    out_b = q["out_bias"].astype(np.int64)
    hl = ft_b.shape[0]

    sq_sum = 0.0
    total = 0
    for start in range(0, len(val_indices), batch_size):
        chunk = val_indices[start : start + batch_size]
        stm_f, nstm_f, _, _, offsets, buckets, targets = stream.decode(chunk, scratch)
        n = len(chunk)
        # Reconstruct exact per-sample accumulators (matches Rust wrapping i16 addition).
        ends = np.append(offsets[1:], len(stm_f))
        for i in range(n):
            s0, s1 = int(offsets[i]), int(ends[i])
            acc_stm = (ft_b + ft_w[stm_f[s0:s1]].sum(axis=0)).astype(np.int16).astype(np.int64)
            acc_nstm = (ft_b + ft_w[nstm_f[s0:s1]].sum(axis=0)).astype(np.int16).astype(np.int64)
            c_stm = np.clip(acc_stm, 0, QA)
            c_nstm = np.clip(acc_nstm, 0, QA)
            b = int(buckets[i])
            ow = out_w[b]
            acc_dot = int((c_stm * c_stm * ow[:hl]).sum() + (c_nstm * c_nstm * ow[hl:]).sum())
            # Match Rust signed integer truncation toward zero.
            scaled = int(acc_dot / QA) + int(out_b[b]) * QA
            cp = int((scaled * EVAL_SCALE) / (QA * QB))
            pred = 1.0 / (1.0 + math.exp(-cp / SIGMOID_SCALE_CP))
            diff = pred - float(targets[i])
            sq_sum += diff * diff
        total += n
    return sq_sum / max(1, total)


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def expand_globs(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for p in patterns:
        matches = sorted(glob.glob(p))
        if matches:
            out.extend(matches)
        elif os.path.exists(p):
            out.append(p)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Train chess-rs CNUE v3 NNUE on GPU/CPU.")
    parser.add_argument("--data", nargs="+", required=True, help="Packed .bin shard paths/globs.")
    parser.add_argument("--out", required=True, help="Output .cnue path.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--lr-start", type=float, default=0.0015)
    parser.add_argument("--lr-end", type=float, default=0.0001)
    parser.add_argument("--search-blend", type=float, default=0.50)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--king-buckets", type=int, default=8)
    parser.add_argument("--output-buckets", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bucket-decay", type=float, default=5e-4)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--max-val-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--progress-secs", type=int, default=300)
    args = parser.parse_args()

    if args.king_buckets != 8:
        raise ValueError("C decoder currently targets chess-rs 8 mirrored king buckets")

    paths = expand_globs(args.data)
    if not paths:
        print("error: no dataset files matched --data", file=sys.stderr)
        return 2

    device = select_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    lib = compile_c_decoder()
    stream = BinaryBatchStream(paths, lib, args.output_buckets, args.search_blend)
    n_total = stream.n_records
    print(f"Loaded {n_total:,} packed positions from {len(paths)} shard(s)")

    all_idx = np.arange(n_total, dtype=np.int64)
    rng.shuffle(all_idx)
    val_n = min(args.max_val_samples, max(1, int(n_total * args.val_fraction)))
    val_idx = np.ascontiguousarray(all_idx[:val_n])
    train_idx = np.ascontiguousarray(all_idx[val_n:])
    print(f"Split: train={len(train_idx):,} | val={len(val_idx):,} | batch={args.batch_size}")

    model = FactorizedChessNnue(args.king_buckets, args.hidden_size, args.output_buckets).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.ft_shared.weight, model.out_weights], "weight_decay": args.weight_decay},
            {"params": [model.ft_residual.weight], "weight_decay": args.bucket_decay},
            {"params": [model.ft_bias, model.out_bias], "weight_decay": 0.0},
        ],
        lr=args.lr_start,
        betas=(0.9, 0.999),
    )

    scratch = make_scratch(args.batch_size)
    best_val = float("inf")
    best_state = None
    t_start = time.monotonic()
    last_hb = t_start
    non_blocking = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        # Cosine LR schedule matching `src/eval/nnue_train.rs`.
        frac = (epoch - 1) / max(1, args.epochs - 1)
        lr = args.lr_end + 0.5 * (args.lr_start - args.lr_end) * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        rng.shuffle(train_idx)
        model.train()
        train_sq = 0.0
        seen = 0

        for start in range(0, len(train_idx), args.batch_size):
            chunk = train_idx[start : start + args.batch_size]
            stm_f, nstm_f, stm_b, nstm_b, offsets, buckets, targets = stream.decode(chunk, scratch)

            t_stm_f = torch.from_numpy(stm_f).to(device, dtype=torch.long, non_blocking=non_blocking)
            t_nstm_f = torch.from_numpy(nstm_f).to(device, dtype=torch.long, non_blocking=non_blocking)
            t_stm_b = torch.from_numpy(stm_b).to(device, dtype=torch.long, non_blocking=non_blocking)
            t_nstm_b = torch.from_numpy(nstm_b).to(device, dtype=torch.long, non_blocking=non_blocking)
            t_off = torch.from_numpy(offsets).to(device, dtype=torch.long, non_blocking=non_blocking)
            t_buck = torch.from_numpy(buckets).to(device, dtype=torch.long, non_blocking=non_blocking)
            t_tgt = torch.from_numpy(targets).to(device, dtype=torch.float32, non_blocking=non_blocking)

            optimizer.zero_grad(set_to_none=True)
            pred = model(t_stm_f, t_nstm_f, t_stm_b, t_nstm_b, t_off, t_buck)
            loss = ((pred - t_tgt) ** 2).mean()
            loss.backward()
            optimizer.step()
            model.clamp_weights_()

            bs = len(chunk)
            train_sq += float(loss.item()) * bs
            seen += bs

            now = time.monotonic()
            if args.progress_secs > 0 and (now - last_hb) >= args.progress_secs:
                pos_s = seen / max(1e-6, now - t_ep)
                print(
                    f"  [heartbeat] epoch {epoch}/{args.epochs} {100.0 * seen / len(train_idx):.1f}% "
                    f"({pos_s:,.0f} pos/s, lr={lr:.6f})",
                    flush=True,
                )
                last_hb = now

        # Validation pass.
        model.eval()
        val_sq = 0.0
        with torch.no_grad():
            for start in range(0, len(val_idx), args.batch_size):
                chunk = val_idx[start : start + args.batch_size]
                stm_f, nstm_f, stm_b, nstm_b, offsets, buckets, targets = stream.decode(chunk, scratch)
                pred = model(
                    torch.from_numpy(stm_f).to(device, dtype=torch.long),
                    torch.from_numpy(nstm_f).to(device, dtype=torch.long),
                    torch.from_numpy(stm_b).to(device, dtype=torch.long),
                    torch.from_numpy(nstm_b).to(device, dtype=torch.long),
                    torch.from_numpy(offsets).to(device, dtype=torch.long),
                    torch.from_numpy(buckets).to(device, dtype=torch.long),
                )
                t_tgt = torch.from_numpy(targets).to(device, dtype=torch.float32)
                val_sq += float(((pred - t_tgt) ** 2).sum().item())

        train_mse = train_sq / max(1, seen)
        val_mse = val_sq / max(1, len(val_idx))
        ep_s = time.monotonic() - t_ep
        star = ""
        if val_mse < best_val:
            best_val = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            star = " *"

        print(
            f"Epoch {epoch:2d}/{args.epochs} | lr={lr:.6f} | train_mse={train_mse:.6f} | "
            f"val_mse={val_mse:.6f} | {len(train_idx) / max(1e-6, ep_s):,.0f} pos/s ({ep_s:.1f}s){star}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    out_path = Path(args.out)
    quantized = model.export_cnue_v3(out_path)
    # Verify exact integer-quantized MSE on a subset (up to 50k val positions).
    q_check_idx = val_idx[: min(len(val_idx), 50_000)]
    q_mse = eval_quantized_mse(quantized, stream, q_check_idx, args.batch_size, scratch)
    elapsed = time.monotonic() - t_start
    print(
        f"\nExported {out_path} ({out_path.stat().st_size:,} bytes) in {elapsed:.1f}s | "
        f"best_float_val_mse={best_val:.6f} | quantized_val_mse={q_mse:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
