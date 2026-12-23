//! Quantized perspective `(768 -> HL)x2 -> 1` SCReLU NNUE evaluator with incremental accumulators.
//!
//! Architecture:
//! - Input features: `768 = 2 (relative color) * 6 (piece) * 64 (relative square)`.
//! - Perspective hidden layer: two `i16` accumulators (`white` and `black`) of width `HL = 256`
//!   so LLVM auto-vectorizes updates and inference cleanly with `#![forbid(unsafe_code)]`.
//! - Activation: Squared Clipped ReLU (`SCReLU(x) = clamp(x, 0, QA)^2`).
//! - Binary format (`CNUE` v1): portable little-endian weight serialization. A self-play-trained
//!   default network is embedded via `include_bytes!("nnue_default.cnue")`, and external weights
//!   can be loaded at runtime via UCI `EvalFile`.

use std::fs;
use std::path::Path;

use crate::ChessError;
use crate::board::Position;
use crate::board::moves::Move;
use crate::board::types::{Color, Piece, Square};
use crate::eval::Evaluator;
use crate::eval::pesto::piece_square_score;

/// Total binary input features per perspective (`2 * 6 * 64`).
pub const INPUT_FEATURES: usize = 768;

/// Hidden layer width per perspective (power-of-two for NEON/AVX2 auto-vectorization).
pub const HIDDEN_SIZE: usize = 256;

/// Number of material-count output buckets (`0` = deep endgame 2..=5 pieces .. `7` = opening 30..=32).
pub const OUTPUT_BUCKETS: usize = 8;

/// Activation quantization factor (`QA`) and output weight quantization (`QB`).
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const EVAL_SCALE: i32 = 400;

/// Binary file header magic and versions (`v1` = single output head, `v2` = 8 output buckets).
const MAGIC: &[u8; 4] = b"CNUE";
const FORMAT_VERSION_V1: u16 = 1;
const FORMAT_VERSION: u16 = 2;

/// Maps total piece count (`2..=32`) into one of `OUTPUT_BUCKETS` material-phase buckets.
#[inline]
#[must_use]
pub const fn output_bucket(piece_count: u32) -> usize {
    let idx = (piece_count.saturating_sub(2) / 4) as usize;
    if idx < OUTPUT_BUCKETS {
        idx
    } else {
        OUTPUT_BUCKETS - 1
    }
}

/// Embedded self-play-trained default `(768 -> 256)x2 -> 1` SCReLU network (`CNUE` v1).
const DEFAULT_CNUE_BYTES: &[u8] = include_bytes!("nnue_default.cnue");

/// Smooth 50-move urgency decay applied once `halfmove_clock > 20` (matching HCE),
/// encouraging conversion in quiet endgames rather than shuffling toward a 50-move draw.
#[inline]
#[must_use]
pub(crate) fn apply_fifty_move_decay(score: i32, halfmove_clock: u16) -> i32 {
    let hmc = i32::from(halfmove_clock).min(100);
    if hmc > 20 {
        (score * (220 - hmc)) / 200
    } else {
        score
    }
}

/// Returns the `(white_perspective_idx, black_perspective_idx)` feature indices in `0..768`.
#[inline]
#[must_use]
pub const fn feature_indices(color: Color, piece: Piece, sq: Square) -> (usize, usize) {
    let w_rel_color = color.index();
    let b_rel_color = color.flip().index();
    let w_idx = (w_rel_color * 6 + piece.index()) * 64 + sq.index();
    let b_idx = (b_rel_color * 6 + piece.index()) * 64 + sq.flip_rank().index();
    (w_idx, b_idx)
}

/// Quantized NNUE weights (`(768 -> HIDDEN_SIZE)x2 -> OUTPUT_BUCKETS`), 64-byte aligned for SIMD.
#[repr(align(64))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NnueNetwork {
    /// Output weights `[OUTPUT_BUCKETS][2 * HIDDEN_SIZE]` (`[0..HL]` = stm, `[HL..2*HL]` = nstm).
    pub out_weights: [[i16; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS],
    /// Feature transformer bias `[HIDDEN_SIZE]`.
    pub ft_bias: [i16; HIDDEN_SIZE],
    /// Feature transformer weights `[INPUT_FEATURES][HIDDEN_SIZE]`.
    pub ft_weights: Vec<[i16; HIDDEN_SIZE]>,
    /// Output biases `[OUTPUT_BUCKETS]`.
    pub out_bias: [i16; OUTPUT_BUCKETS],
    /// True when every output weight satisfies `|w| <= 127`, guaranteeing `c * w` fits in `i16`
    /// (`255 * 127 = 32,385 < i16::MAX`) and a 256-wide SCReLU dot product fits in `i32`
    /// (`256 * 255^2 * 127 = 2,114,092,800 < i32::MAX`) for portable NEON/AVX2 auto-vectorization.
    fast_screlu: bool,
}

impl Default for NnueNetwork {
    fn default() -> Self {
        Self::from_bytes(DEFAULT_CNUE_BYTES).expect("embedded default CNUE must be valid")
    }
}

impl NnueNetwork {
    /// Constructs a network from raw quantized arrays, detecting whether the `i16 -> i32`
    /// auto-vectorized SCReLU fast path is provably overflow-free.
    #[must_use]
    pub fn from_parts(
        ft_weights: Vec<[i16; HIDDEN_SIZE]>,
        ft_bias: [i16; HIDDEN_SIZE],
        out_weights: [[i16; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS],
        out_bias: [i16; OUTPUT_BUCKETS],
    ) -> Self {
        let fast_screlu = out_weights
            .iter()
            .flatten()
            .all(|&w| (-127..=127).contains(&w));
        Self {
            out_weights,
            ft_bias,
            ft_weights,
            out_bias,
            fast_screlu,
        }
    }
    /// Constructs a deterministic, clean-room quantized network aligned with PeSTO piece-square
    /// values (positive and negative linear channels so inference produces calibrated centipawn
    /// evaluations immediately without requiring an external file).
    #[must_use]
    pub fn from_pesto_distilled() -> Self {
        let mut ft_weights = vec![[0i16; HIDDEN_SIZE]; INPUT_FEATURES];
        let mut ft_bias = [0i16; HIDDEN_SIZE];
        let mut single_out = [0i16; HIDDEN_SIZE * 2];

        // Channels 0..8 encode positive perspective score, channels 8..16 encode negative score
        // around a centered bias so SCReLU remains strictly monotonic across typical centipawns.
        let center_bias: i16 = 128;
        ft_bias[..16].fill(center_bias);
        for c in 0..8 {
            single_out[c] = 8;
            single_out[HIDDEN_SIZE + c] = -8;
        }
        for c in 8..16 {
            single_out[c] = -8;
            single_out[HIDDEN_SIZE + c] = 8;
        }

        // Populate feature weights symmetrically for White and Black relative pieces.
        for piece in Piece::ALL {
            for sq_raw in 0..64u8 {
                let sq = Square::new(sq_raw);
                let psq = piece_square_score(Color::White, piece, sq);
                let avg_cp = (i32::from(psq.mg()) + i32::from(psq.eg())) / 2;
                let w_val = (avg_cp / 24).clamp(-60, 60) as i16;

                // Relative-friendly feature (rel_color = 0):
                let friendly_feat = piece.index() * 64 + sq.index();
                // Relative-enemy feature (rel_color = 1):
                let enemy_feat = (6 + piece.index()) * 64 + sq.index();

                for c in 0..8 {
                    ft_weights[friendly_feat][c] = w_val;
                    ft_weights[enemy_feat][c] = -w_val;
                }
                for c in 8..16 {
                    ft_weights[friendly_feat][c] = -w_val;
                    ft_weights[enemy_feat][c] = w_val;
                }
            }
        }

        Self::from_parts(
            ft_weights,
            ft_bias,
            [single_out; OUTPUT_BUCKETS],
            [0; OUTPUT_BUCKETS],
        )
    }

    /// Serializes network weights into the portable `CNUE` v2 binary format (8 output buckets).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let total = 4
            + 2
            + 2
            + 2
            + (INPUT_FEATURES * HIDDEN_SIZE + HIDDEN_SIZE + OUTPUT_BUCKETS * (HIDDEN_SIZE * 2 + 1))
                * 2;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(HIDDEN_SIZE as u16).to_le_bytes());
        out.extend_from_slice(&(OUTPUT_BUCKETS as u16).to_le_bytes());
        for row in &self.ft_weights {
            for &w in row {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &b in &self.ft_bias {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for bucket in &self.out_weights {
            for &w in bucket {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &b in &self.out_bias {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    /// Deserializes network weights from either `CNUE` v2 (8 output buckets) or legacy `CNUE` v1
    /// (single output head broadcast across all 8 buckets).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ChessError> {
        if bytes.len() < 8 {
            return Err(ChessError::InvalidUci(format!(
                "invalid NNUE file size: {} bytes is too short",
                bytes.len()
            )));
        }
        if &bytes[0..4] != MAGIC {
            return Err(ChessError::InvalidUci("invalid NNUE magic header".into()));
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        let hl = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        if hl != HIDDEN_SIZE {
            return Err(ChessError::InvalidUci(format!(
                "NNUE hidden size mismatch: expected {HIDDEN_SIZE}, got {hl}"
            )));
        }

        let (buckets, header_len) = match ver {
            FORMAT_VERSION_V1 => (1usize, 8usize),
            FORMAT_VERSION => {
                if bytes.len() < 10 {
                    return Err(ChessError::InvalidUci("truncated CNUE v2 header".into()));
                }
                let b = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
                if b != OUTPUT_BUCKETS {
                    return Err(ChessError::InvalidUci(format!(
                        "NNUE bucket count mismatch: expected {OUTPUT_BUCKETS}, got {b}"
                    )));
                }
                (b, 10usize)
            }
            _ => {
                return Err(ChessError::InvalidUci(format!(
                    "unsupported NNUE version {ver}"
                )));
            }
        };

        let expected_len = header_len
            + (INPUT_FEATURES * HIDDEN_SIZE + HIDDEN_SIZE + buckets * (HIDDEN_SIZE * 2 + 1)) * 2;
        if bytes.len() != expected_len {
            return Err(ChessError::InvalidUci(format!(
                "invalid NNUE file size: expected {expected_len}, got {}",
                bytes.len()
            )));
        }

        let mut cursor = header_len;
        let mut next_i16 = || {
            let v = i16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
            cursor += 2;
            v
        };

        let mut ft_weights = vec![[0i16; HIDDEN_SIZE]; INPUT_FEATURES];
        for row in &mut ft_weights {
            for w in row.iter_mut() {
                *w = next_i16();
            }
        }
        let mut ft_bias = [0i16; HIDDEN_SIZE];
        for b in &mut ft_bias {
            *b = next_i16();
        }

        if buckets == 1 {
            let mut single_w = [0i16; HIDDEN_SIZE * 2];
            for w in &mut single_w {
                *w = next_i16();
            }
            let single_b = next_i16();
            Ok(Self::from_parts(
                ft_weights,
                ft_bias,
                [single_w; OUTPUT_BUCKETS],
                [single_b; OUTPUT_BUCKETS],
            ))
        } else {
            let mut out_weights = [[0i16; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS];
            for bucket in &mut out_weights {
                for w in bucket.iter_mut() {
                    *w = next_i16();
                }
            }
            let mut out_bias = [0i16; OUTPUT_BUCKETS];
            for b in &mut out_bias {
                *b = next_i16();
            }
            Ok(Self::from_parts(ft_weights, ft_bias, out_weights, out_bias))
        }
    }

    /// Loads network weights from disk.
    pub fn from_file(path: &Path) -> Result<Self, ChessError> {
        let data = fs::read(path)
            .map_err(|e| ChessError::InvalidUci(format!("failed to read NNUE file: {e}")))?;
        Self::from_bytes(&data)
    }
}

/// Dual-perspective hidden-layer accumulator updated incrementally on moves (64-byte aligned).
#[repr(align(64))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Accumulator {
    pub white: [i16; HIDDEN_SIZE],
    pub black: [i16; HIDDEN_SIZE],
}

/// Compact pre-move feature delta recorded before `make_move` so `Searcher` can defer
/// accumulator updates until `eval_pos` is actually reached (skipping TT/prune cutoffs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NnueMoveDelta {
    /// Null move (child inherits parent accumulator unchanged).
    #[default]
    Null,
    /// Quiet move or non-capturing promotion (1 remove + 1 add per perspective).
    Sub1Add1 {
        sub_w: u16,
        sub_b: u16,
        add_w: u16,
        add_b: u16,
    },
    /// Capture or en passant (2 removes + 1 add per perspective).
    Sub2Add1 {
        sub1_w: u16,
        sub1_b: u16,
        sub2_w: u16,
        sub2_b: u16,
        add_w: u16,
        add_b: u16,
    },
    /// Castling (2 removes + 2 adds per perspective).
    Sub2Add2 {
        sub1_w: u16,
        sub1_b: u16,
        sub2_w: u16,
        sub2_b: u16,
        add1_w: u16,
        add1_b: u16,
        add2_w: u16,
        add2_b: u16,
    },
}

impl NnueMoveDelta {
    /// Extracts the feature indices changed by legal move `mv` about to be played on `pos`.
    #[inline]
    #[must_use]
    pub fn from_move(pos: &Position, mv: Move) -> Self {
        let us = pos.side_to_move();
        let (_, moved_piece) = pos.piece_on(mv.from()).expect("piece on source square");
        let cap_piece = if mv.is_capture() && !mv.is_en_passant() {
            pos.piece_on(mv.to()).map(|(_, p)| p)
        } else {
            None
        };
        Self::from_parts(us, moved_piece, mv, cap_piece)
    }

    /// Extracts the feature indices changed by legal move `mv` given pre-extracted pieces.
    #[inline]
    #[must_use]
    pub fn from_parts(us: Color, moved_piece: Piece, mv: Move, cap_piece: Option<Piece>) -> Self {
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let placed = mv.promotion().unwrap_or(moved_piece);
        let (sub_w, sub_b) = feature_indices(us, moved_piece, from);
        let (add_w, add_b) = feature_indices(us, placed, to);

        if mv.is_castle() {
            let (rf, rt) = match (us, to.file()) {
                (Color::White, 6) => (Square::H1, Square::F1),
                (Color::White, _) => (Square::A1, Square::D1),
                (Color::Black, 6) => (Square::H8, Square::F8),
                (Color::Black, _) => (Square::A8, Square::D8),
            };
            let (rsub_w, rsub_b) = feature_indices(us, Piece::Rook, rf);
            let (radd_w, radd_b) = feature_indices(us, Piece::Rook, rt);
            Self::Sub2Add2 {
                sub1_w: sub_w as u16,
                sub1_b: sub_b as u16,
                sub2_w: rsub_w as u16,
                sub2_b: rsub_b as u16,
                add1_w: add_w as u16,
                add1_b: add_b as u16,
                add2_w: radd_w as u16,
                add2_b: radd_b as u16,
            }
        } else if mv.is_en_passant() {
            let cap_sq = match us {
                Color::White => Square::new(to.raw() - 8),
                Color::Black => Square::new(to.raw() + 8),
            };
            let (cap_w, cap_b) = feature_indices(them, Piece::Pawn, cap_sq);
            Self::Sub2Add1 {
                sub1_w: sub_w as u16,
                sub1_b: sub_b as u16,
                sub2_w: cap_w as u16,
                sub2_b: cap_b as u16,
                add_w: add_w as u16,
                add_b: add_b as u16,
            }
        } else if let Some(cap) = cap_piece {
            let (cap_w, cap_b) = feature_indices(them, cap, to);
            Self::Sub2Add1 {
                sub1_w: sub_w as u16,
                sub1_b: sub_b as u16,
                sub2_w: cap_w as u16,
                sub2_b: cap_b as u16,
                add_w: add_w as u16,
                add_b: add_b as u16,
            }
        } else {
            Self::Sub1Add1 {
                sub_w: sub_w as u16,
                sub_b: sub_b as u16,
                add_w: add_w as u16,
                add_b: add_b as u16,
            }
        }
    }
}

/// Single-pass fused accumulator kernels (`dst = src - sub + add` etc.) replacing copy + add/sub.
/// Keeping these as plain fixed-length `0..HIDDEN_SIZE` loops lets LLVM auto-vectorize to NEON
/// `ldp`/`sub.8h`/`add.8h`/`stp` on ARM64 and AVX2 `vpaddw`/`vpsubw` on x86-64 with zero `unsafe`.
#[inline]
fn sub1_add1(
    dst: &mut [i16; HIDDEN_SIZE],
    src: &[i16; HIDDEN_SIZE],
    sub: &[i16; HIDDEN_SIZE],
    add: &[i16; HIDDEN_SIZE],
) {
    for i in 0..HIDDEN_SIZE {
        dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline]
fn sub2_add1(
    dst: &mut [i16; HIDDEN_SIZE],
    src: &[i16; HIDDEN_SIZE],
    sub1: &[i16; HIDDEN_SIZE],
    sub2: &[i16; HIDDEN_SIZE],
    add: &[i16; HIDDEN_SIZE],
) {
    for i in 0..HIDDEN_SIZE {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
    }
}

#[inline]
fn sub2_add2(
    dst: &mut [i16; HIDDEN_SIZE],
    src: &[i16; HIDDEN_SIZE],
    sub1: &[i16; HIDDEN_SIZE],
    sub2: &[i16; HIDDEN_SIZE],
    add1: &[i16; HIDDEN_SIZE],
    add2: &[i16; HIDDEN_SIZE],
) {
    for i in 0..HIDDEN_SIZE {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add1[i])
            .wrapping_add(add2[i]);
    }
}

/// Portable `i16 -> i32` SCReLU dot product (`sum(clamp(x, 0, QA)^2 * w)`).
///
/// When `|w| <= 127`, `c * w` fits in `i16` (`255 * 127 = 32,385 <= i16::MAX`), and a 256-wide
/// sum fits in `i32` (`256 * 255^2 * 127 = 2,114,092,800 < i32::MAX`). This lets LLVM
/// auto-vectorize directly to 4x-unrolled NEON `smax.8h`/`smin.8h`/`mul.8h`/`smlal.4s`/`smlal2.4s`
/// on ARM64 and AVX2 `vpmullw`/`vpmaddwd` on x86-64 (pass `RUSTFLAGS="-C target-cpu=native"` or
/// `-C target-feature=+avx2` on x86-64) without any `unsafe` or CPU-specific intrinsics.
#[inline]
fn screlu_dot_i16(acc: &[i16; HIDDEN_SIZE], weights: &[i16]) -> i32 {
    let mut sum = 0i32;
    for (&x, &w) in acc.iter().zip(&weights[..HIDDEN_SIZE]) {
        // Clamp to [0, QA] in i16 so c * w stays in i16 before widening into i32 MACs.
        let c = x.clamp(0, QA as i16);
        let cw = c.wrapping_mul(w);
        sum += i32::from(c) * i32::from(cw);
    }
    sum
}

/// Exact `i64` fallback for external `.cnue` files whose output weights exceed `±127`.
#[inline]
fn screlu_dot_i64(acc: &[i16; HIDDEN_SIZE], weights: &[i16]) -> i64 {
    let mut sum = 0i64;
    for (&x, &w) in acc.iter().zip(&weights[..HIDDEN_SIZE]) {
        let c = i32::from(x).clamp(0, QA);
        sum += i64::from(c * c) * i64::from(w);
    }
    sum
}

impl Accumulator {
    /// Returns an all-zero accumulator (used to pre-allocate the per-ply search stack).
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            white: [0; HIDDEN_SIZE],
            black: [0; HIDDEN_SIZE],
        }
    }

    /// Computes both perspective accumulators from scratch for `pos`.
    #[must_use]
    pub fn refresh(pos: &Position, net: &NnueNetwork) -> Self {
        let mut acc = Self {
            white: net.ft_bias,
            black: net.ft_bias,
        };
        for color in Color::ALL {
            for piece in Piece::ALL {
                for sq in pos.piece_bb(color, piece) {
                    acc.add_feature(net, color, piece, sq);
                }
            }
        }
        acc
    }

    /// Incrementally adds `(color, piece, sq)` to both perspective accumulators.
    #[inline]
    pub fn add_feature(&mut self, net: &NnueNetwork, color: Color, piece: Piece, sq: Square) {
        let (wi, bi) = feature_indices(color, piece, sq);
        let ww = &net.ft_weights[wi];
        let bw = &net.ft_weights[bi];
        for i in 0..HIDDEN_SIZE {
            self.white[i] = self.white[i].wrapping_add(ww[i]);
            self.black[i] = self.black[i].wrapping_add(bw[i]);
        }
    }

    /// Incrementally removes `(color, piece, sq)` from both perspective accumulators.
    #[inline]
    pub fn remove_feature(&mut self, net: &NnueNetwork, color: Color, piece: Piece, sq: Square) {
        let (wi, bi) = feature_indices(color, piece, sq);
        let ww = &net.ft_weights[wi];
        let bw = &net.ft_weights[bi];
        for i in 0..HIDDEN_SIZE {
            self.white[i] = self.white[i].wrapping_sub(ww[i]);
            self.black[i] = self.black[i].wrapping_sub(bw[i]);
        }
    }

    /// Materializes `self` from `src` by applying a previously recorded `NnueMoveDelta` in a
    /// single fused pass (called lazily by `Searcher::eval_pos` only when a node actually evaluates).
    #[inline]
    pub fn apply_delta_from(&mut self, src: &Self, delta: &NnueMoveDelta, net: &NnueNetwork) {
        match *delta {
            NnueMoveDelta::Null => {
                self.white = src.white;
                self.black = src.black;
            }
            NnueMoveDelta::Sub1Add1 {
                sub_w,
                sub_b,
                add_w,
                add_b,
            } => {
                sub1_add1(
                    &mut self.white,
                    &src.white,
                    &net.ft_weights[usize::from(sub_w)],
                    &net.ft_weights[usize::from(add_w)],
                );
                sub1_add1(
                    &mut self.black,
                    &src.black,
                    &net.ft_weights[usize::from(sub_b)],
                    &net.ft_weights[usize::from(add_b)],
                );
            }
            NnueMoveDelta::Sub2Add1 {
                sub1_w,
                sub1_b,
                sub2_w,
                sub2_b,
                add_w,
                add_b,
            } => {
                sub2_add1(
                    &mut self.white,
                    &src.white,
                    &net.ft_weights[usize::from(sub1_w)],
                    &net.ft_weights[usize::from(sub2_w)],
                    &net.ft_weights[usize::from(add_w)],
                );
                sub2_add1(
                    &mut self.black,
                    &src.black,
                    &net.ft_weights[usize::from(sub1_b)],
                    &net.ft_weights[usize::from(sub2_b)],
                    &net.ft_weights[usize::from(add_b)],
                );
            }
            NnueMoveDelta::Sub2Add2 {
                sub1_w,
                sub1_b,
                sub2_w,
                sub2_b,
                add1_w,
                add1_b,
                add2_w,
                add2_b,
            } => {
                sub2_add2(
                    &mut self.white,
                    &src.white,
                    &net.ft_weights[usize::from(sub1_w)],
                    &net.ft_weights[usize::from(sub2_w)],
                    &net.ft_weights[usize::from(add1_w)],
                    &net.ft_weights[usize::from(add2_w)],
                );
                sub2_add2(
                    &mut self.black,
                    &src.black,
                    &net.ft_weights[usize::from(sub1_b)],
                    &net.ft_weights[usize::from(sub2_b)],
                    &net.ft_weights[usize::from(add1_b)],
                    &net.ft_weights[usize::from(add2_b)],
                );
            }
        }
    }

    /// Computes `self` directly from `src` in a single fused pass for legal move `mv` about to be
    /// played on `pos` (zero allocations and 3-4x lower memory bandwidth than copy + add/sub).
    #[inline]
    pub fn apply_move_from(&mut self, src: &Self, pos: &Position, mv: Move, net: &NnueNetwork) {
        let delta = NnueMoveDelta::from_move(pos, mv);
        self.apply_delta_from(src, &delta, net);
    }

    /// Incrementally updates the accumulator for a legal move `mv` about to be played on `pos`.
    pub fn apply_move(&mut self, pos: &Position, mv: Move, net: &NnueNetwork) {
        let us = pos.side_to_move();
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let (_, moved_piece) = pos.piece_on(from).expect("piece on source square");

        // Remove captured piece if any.
        if mv.is_en_passant() {
            let cap_sq = match us {
                Color::White => Square::new(to.raw() - 8),
                Color::Black => Square::new(to.raw() + 8),
            };
            self.remove_feature(net, them, Piece::Pawn, cap_sq);
        } else if mv.is_capture()
            && let Some((_, cap_piece)) = pos.piece_on(to)
        {
            self.remove_feature(net, them, cap_piece, to);
        }

        // Move (and possibly promote) piece.
        self.remove_feature(net, us, moved_piece, from);
        let placed = mv.promotion().unwrap_or(moved_piece);
        self.add_feature(net, us, placed, to);

        // Handle castling rook movement.
        if mv.is_castle() {
            let (rf, rt) = match (us, to.file()) {
                (Color::White, 6) => (Square::H1, Square::F1),
                (Color::White, _) => (Square::A1, Square::D1),
                (Color::Black, 6) => (Square::H8, Square::F8),
                (Color::Black, _) => (Square::A8, Square::D8),
            };
            self.remove_feature(net, us, Piece::Rook, rf);
            self.add_feature(net, us, Piece::Rook, rt);
        }
    }

    /// Evaluates the SCReLU output head for material `bucket` (`0..OUTPUT_BUCKETS`) from
    /// `side_to_move`'s perspective (centipawns).
    #[must_use]
    pub fn evaluate_bucket(&self, side: Color, bucket: usize, net: &NnueNetwork) -> i32 {
        let (stm, nstm) = match side {
            Color::White => (&self.white, &self.black),
            Color::Black => (&self.black, &self.white),
        };
        let b = bucket.min(OUTPUT_BUCKETS - 1);
        let ow = &net.out_weights[b];

        let acc_sum: i64 = if net.fast_screlu {
            let s1 = screlu_dot_i16(stm, &ow[..HIDDEN_SIZE]);
            let s2 = screlu_dot_i16(nstm, &ow[HIDDEN_SIZE..]);
            i64::from(s1) + i64::from(s2)
        } else {
            screlu_dot_i64(stm, &ow[..HIDDEN_SIZE]) + screlu_dot_i64(nstm, &ow[HIDDEN_SIZE..])
        };

        let scaled = acc_sum / i64::from(QA) + i64::from(net.out_bias[b]) * i64::from(QA);
        ((scaled * i64::from(EVAL_SCALE)) / (i64::from(QA) * i64::from(QB))) as i32
    }

    /// Evaluates the SCReLU output head using bucket `0` (convenience wrapper).
    #[must_use]
    pub fn evaluate(&self, side: Color, net: &NnueNetwork) -> i32 {
        self.evaluate_bucket(side, 0, net)
    }
}

/// `Evaluator` wrapper around an `NnueNetwork`.
#[derive(Debug, Clone, Default)]
pub struct NnueEvaluator {
    network: NnueNetwork,
}

impl NnueEvaluator {
    /// Wraps a loaded or constructed `NnueNetwork`.
    #[must_use]
    pub fn new(network: NnueNetwork) -> Self {
        Self { network }
    }

    /// Loads an `NnueEvaluator` from a `.cnue` file on disk.
    pub fn from_file(path: &Path) -> Result<Self, ChessError> {
        Ok(Self::new(NnueNetwork::from_file(path)?))
    }

    /// Exposes underlying network weights.
    #[must_use]
    pub fn network(&self) -> &NnueNetwork {
        &self.network
    }
}

impl Evaluator for NnueEvaluator {
    #[inline]
    fn evaluate(&self, pos: &Position) -> i32 {
        let acc = Accumulator::refresh(pos, &self.network);
        let bucket = output_bucket(pos.occupied().count());
        apply_fifty_move_decay(
            acc.evaluate_bucket(pos.side_to_move(), bucket, &self.network),
            pos.halfmove_clock(),
        )
    }

    #[inline]
    fn as_nnue(&self) -> Option<&NnueNetwork> {
        Some(&self.network)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_serialization_and_error_checks() {
        let net = NnueNetwork::default();
        let bytes = net.to_bytes();
        let decoded = NnueNetwork::from_bytes(&bytes).expect("valid CNUE bytes");
        assert_eq!(net, decoded);

        assert!(NnueNetwork::from_bytes(&bytes[..6]).is_err());
        assert!(NnueNetwork::from_bytes(&bytes[..9]).is_err());
        assert!(NnueNetwork::from_bytes(&bytes[..12]).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(NnueNetwork::from_bytes(&bad_magic).is_err());

        let mut bad_ver = bytes.clone();
        bad_ver[4] = 99;
        assert!(NnueNetwork::from_bytes(&bad_ver).is_err());

        let mut bad_hl = bytes.clone();
        bad_hl[6] = 16;
        assert!(NnueNetwork::from_bytes(&bad_hl).is_err());

        let mut bad_buckets = bytes.clone();
        bad_buckets[8] = 3;
        assert!(NnueNetwork::from_bytes(&bad_buckets).is_err());

        assert_eq!(output_bucket(2), 0);
        assert_eq!(output_bucket(5), 0);
        assert_eq!(output_bucket(6), 1);
        assert_eq!(output_bucket(32), OUTPUT_BUCKETS - 1);
        assert_eq!(output_bucket(40), OUTPUT_BUCKETS - 1);

        // Verify backward-compatible loading of legacy CNUE v1 (single output head).
        let mut v1 = Vec::with_capacity(
            8 + (INPUT_FEATURES * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2 + 1) * 2,
        );
        v1.extend_from_slice(MAGIC);
        v1.extend_from_slice(&FORMAT_VERSION_V1.to_le_bytes());
        v1.extend_from_slice(&(HIDDEN_SIZE as u16).to_le_bytes());
        v1.extend_from_slice(&bytes[10..10 + (INPUT_FEATURES * HIDDEN_SIZE + HIDDEN_SIZE) * 2]);
        for &w in &net.out_weights[0] {
            v1.extend_from_slice(&w.to_le_bytes());
        }
        v1.extend_from_slice(&net.out_bias[0].to_le_bytes());
        let decoded_v1 = NnueNetwork::from_bytes(&v1).expect("legacy CNUE v1 should load");
        assert_eq!(decoded_v1.out_weights[0], decoded_v1.out_weights[7]);
        assert_eq!(decoded_v1.out_bias[0], decoded_v1.out_bias[7]);

        assert!(NnueEvaluator::from_file(Path::new("/nonexistent/model.cnue")).is_err());

        // File write + load round-trip.
        let tmp = std::env::temp_dir().join("chess_rs_test_model.cnue");
        fs::write(&tmp, &bytes).unwrap();
        let loaded = NnueEvaluator::from_file(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.network(), &net);
    }

    #[test]
    fn incremental_accumulator_handles_castling_and_en_passant() {
        let net = NnueNetwork::default();
        let cases = [
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
            ("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", "d4e3"),
        ];
        for (fen, uci) in cases {
            let mut pos = Position::from_fen(fen).unwrap();
            let mv = pos.parse_uci_move(uci).unwrap();
            let src = Accumulator::refresh(&pos, &net);
            let mut acc = src.clone();
            acc.apply_move(&pos, mv, &net);
            let mut fused = Accumulator::zeroed();
            fused.apply_move_from(&src, &pos, mv, &net);
            let _ = pos.make_move(mv);
            let expected = Accumulator::refresh(&pos, &net);
            assert_eq!(acc, expected);
            assert_eq!(fused, expected);
        }
    }

    #[test]
    fn fast_screlu_matches_i64_and_fallback_handles_large_weights() {
        let net = NnueNetwork::default();
        assert!(net.fast_screlu);
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let acc = Accumulator::refresh(&pos, &net);
        assert_eq!(
            i64::from(screlu_dot_i16(
                &acc.white,
                &net.out_weights[0][..HIDDEN_SIZE]
            )),
            screlu_dot_i64(&acc.white, &net.out_weights[0][..HIDDEN_SIZE])
        );

        let mut wide = net.clone();
        wide.out_weights[0][0] = 200;
        let wide = NnueNetwork::from_parts(
            wide.ft_weights,
            wide.ft_bias,
            wide.out_weights,
            wide.out_bias,
        );
        assert!(!wide.fast_screlu);
        let _ = acc.evaluate(Color::White, &wide);
    }

    #[test]
    fn startpos_nnue_evaluates_zero_and_material_lead_is_positive() {
        let distilled = NnueEvaluator::new(NnueNetwork::from_pesto_distilled());
        assert_eq!(distilled.evaluate(&Position::startpos()), 0);
        let q_up = Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1").unwrap();
        assert!(distilled.evaluate(&q_up) > 200);

        let trained = NnueEvaluator::default();
        let start_cp = trained.evaluate(&Position::startpos());
        assert!(
            (-80..=80).contains(&start_cp),
            "startpos NNUE eval out of reasonable range: {start_cp}"
        );
        let q_up_cp = trained.evaluate(&q_up);
        assert!(q_up_cp > 500, "queen-up NNUE eval too low: {q_up_cp}");

        let q_up_late = Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 70 60").unwrap();
        let decayed_cp = trained.evaluate(&q_up_late);
        assert!(decayed_cp > 0 && decayed_cp < q_up_cp);
        let _ = trained.network();
    }
}
