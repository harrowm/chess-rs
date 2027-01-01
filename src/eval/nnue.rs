//! Quantized perspective `(8x768 -> 512)x2 -> 8` SCReLU NNUE evaluator with mirrored king buckets,
//! material-phase output buckets, and per-perspective lazy incremental accumulators.
//!
//! Architecture:
//! - Input features: `8 (mirrored king buckets) * 768 (2 relative colors * 6 pieces * 64 squares)
//!   = 6,144` binary features per perspective. Whenever a perspective's own king sits on files
//!   `e..=h`, all piece files for that perspective are mirrored horizontally (`sq ^ 7`) so
//!   kingside and queenside structures share weights cleanly.
//! - Perspective hidden layer: two 64-byte-aligned `i16` accumulators (`white` and `black`) of
//!   width `HL = 512`, auto-vectorizing cleanly to ARM64 NEON (`smlal`) and x86-64 AVX2
//!   (`vpmaddwd`) under `#![forbid(unsafe_code)]`.
//! - Activation: Squared Clipped ReLU (`SCReLU(x) = clamp(x, 0, QA)^2`), evaluated in 256-wide
//!   `i16 -> i32` chunks summed into `i64` so overflow is mathematically impossible for `|w| <= 127`.
//! - Output head: `8` material-count output buckets (`2..=5` pieces .. `30..=32` pieces).
//! - Binary format (`CNUE` v3): portable little-endian serialization embedded via
//!   `include_bytes!("nnue_default.cnue")` and runtime-loadable via UCI `EvalFile`.

use std::fs;
use std::path::Path;

use crate::ChessError;
use crate::board::Position;
use crate::board::bitboard::Bitboard;
use crate::board::moves::Move;
use crate::board::types::{Color, Piece, Square};
use crate::eval::Evaluator;
use crate::eval::pesto::piece_square_score;

/// Base piece-square features per king bucket (`2 * 6 * 64`).
pub const BASE_FEATURES: usize = 768;

/// Number of mirrored king buckets per perspective (`a..=d` after mirroring `e..=h`):
/// - `0`: castled back-rank wing (`a1..b1`, mirrored `g1..h1`)
/// - `1`: home back-rank center (`c1..d1`, mirrored `e1..f1`)
/// - `2`: castled 2nd-rank wing (`a2..b2`, mirrored `g2..h2`)
/// - `3`: home 2nd-rank center (`c2..d2`, mirrored `e2..f2`)
/// - `4`: active wing middlegame/endgame (`a3..b4`, mirrored `g3..h4`)
/// - `5`: active central middlegame/endgame (`c3..d4`, mirrored `e3..f4`)
/// - `6`: invading king 5th–6th rank (`a5..d6`, mirrored `e5..h6`)
/// - `7`: deep invading king 7th–8th rank (`a7..d8`, mirrored `e7..h8`)
pub const KING_BUCKETS: usize = 8;

/// Total binary input features per perspective (`KING_BUCKETS * BASE_FEATURES = 6144`).
pub const INPUT_FEATURES: usize = KING_BUCKETS * BASE_FEATURES;

/// Hidden layer width per perspective (multiple of 256 for overflow-free chunked NEON/AVX2 SCReLU).
pub const HIDDEN_SIZE: usize = 1024;

/// Small-net hidden layer width per perspective for Stockfish-style Dual-Net evaluation.
pub const SMALL_HIDDEN_SIZE: usize = 128;

/// Default centipawn threshold above which the fast Small Net returns directly without invoking
/// the wider Big Net (`|small_raw| >= threshold`).
pub const DEFAULT_DUAL_NET_THRESHOLD: i32 = 240;

/// Number of material-count output buckets (`0` = deep endgame 2..=5 pieces .. `7` = opening 30..=32).
pub const OUTPUT_BUCKETS: usize = 8;

/// Activation quantization factor (`QA`) and output weight quantization (`QB`).
pub const QA: i32 = 255;
pub const QB: i32 = 128;
pub const EVAL_SCALE: i32 = 400;

/// Binary file header magic and format version (`CNUE` v3: king buckets + output buckets).
const MAGIC: &[u8; 4] = b"CNUE";
const FORMAT_VERSION: u16 = 3;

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

/// Maps `perspective`'s own king square into `(king_bucket in 0..KING_BUCKETS, horizontal_mirror)`.
/// Precomputed king-bucket lookup table indexed by perspective-oriented square (`0..64`).
/// Eliminates the 8-way rank jump table in `king_bucket_and_mirror` / `pending_delta`.
const KING_BUCKET_LUT: [u8; 64] = [
    0, 0, 1, 1, 1, 1, 0, 0, // rank 0
    2, 2, 3, 3, 3, 3, 2, 2, // rank 1
    4, 4, 5, 5, 5, 5, 4, 4, // rank 2
    4, 4, 5, 5, 5, 5, 4, 4, // rank 3
    6, 6, 6, 6, 6, 6, 6, 6, // rank 4
    6, 6, 6, 6, 6, 6, 6, 6, // rank 5
    7, 7, 7, 7, 7, 7, 7, 7, // rank 6
    7, 7, 7, 7, 7, 7, 7, 7, // rank 7
];

#[inline]
#[must_use]
pub const fn king_bucket_and_mirror(perspective: Color, own_king_sq: Square) -> (usize, bool) {
    let rel_sq = match perspective {
        Color::White => own_king_sq.raw(),
        Color::Black => own_king_sq.raw() ^ 56,
    };
    let mirror = (rel_sq & 4) != 0;
    let bucket = KING_BUCKET_LUT[rel_sq as usize] as usize;
    (bucket, mirror)
}

/// Returns the feature index in `0..INPUT_FEATURES` for a single piece under `perspective`
/// given that perspective's `(king_bucket, mirror)`.
#[inline]
#[must_use]
pub const fn perspective_feature(
    perspective: Color,
    bucket: usize,
    mirror: bool,
    piece_color: Color,
    piece: Piece,
    sq: Square,
) -> usize {
    let rel_color = match (perspective, piece_color) {
        (Color::White, Color::White) | (Color::Black, Color::Black) => 0,
        _ => 1,
    };
    let oriented = match perspective {
        Color::White => sq.index(),
        Color::Black => sq.flip_rank().index(),
    };
    let mirrored = if mirror { oriented ^ 7 } else { oriented };
    bucket * BASE_FEATURES + (rel_color * 6 + piece.index()) * 64 + mirrored
}

/// Returns `(white_feature_idx, black_feature_idx)` in `0..INPUT_FEATURES` for `(color, piece, sq)`
/// given both kings' current squares.
#[inline]
#[must_use]
pub const fn feature_indices_for_kings(
    w_king: Square,
    b_king: Square,
    color: Color,
    piece: Piece,
    sq: Square,
) -> (usize, usize) {
    let (wb, wm) = king_bucket_and_mirror(Color::White, w_king);
    let (bb, bm) = king_bucket_and_mirror(Color::Black, b_king);
    (
        perspective_feature(Color::White, wb, wm, color, piece, sq),
        perspective_feature(Color::Black, bb, bm, color, piece, sq),
    )
}

/// Embedded self-play-trained default `(8x768 -> 1024)x2 -> 8` SCReLU Big Net (`CNUE` v3).
const DEFAULT_CNUE_BYTES: &[u8] = include_bytes!("nnue_default.cnue");

/// Embedded self-play-trained default `(8x768 -> 128)x2 -> 8` SCReLU Small Net (`CNUE` v3).
const DEFAULT_SMALL_CNUE_BYTES: &[u8] = include_bytes!("nnue_small.cnue");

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

/// Material-phase + 50-move scaling applied to raw NNUE output.
///
/// Scales up slightly in complex middlegames (`mat <= 62` -> up to `1.117x`) and down in
/// low-material endgames (`mat = 0` -> `0.875x`), centered at `1.0x` around `mat = 32`.
/// Discourages premature liquidation when ahead and damps drawish endgame noise.
#[inline]
#[must_use]
pub(crate) fn scale_eval(score: i32, pos: &Position) -> i32 {
    let mat = 3 * (pos.kind_bb(Piece::Knight).count() + pos.kind_bb(Piece::Bishop).count())
        + 5 * pos.kind_bb(Piece::Rook).count()
        + 9 * pos.kind_bb(Piece::Queen).count();
    let scaled = (score * (224 + mat as i32)) / 256;
    apply_fifty_move_decay(scaled, pos.halfmove_clock())
}

/// Quantized NNUE weights (`(8x768 -> HL)x2 -> 8`), 64-byte aligned for SIMD loads.
#[repr(C, align(64))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NnueNet<const HL: usize> {
    /// Output weights `[OUTPUT_BUCKETS][2][HL]` (`[0]` = stm, `[1]` = nstm).
    pub out_weights: [[[i16; HL]; 2]; OUTPUT_BUCKETS],
    /// Feature transformer bias `[HL]`.
    pub ft_bias: [i16; HL],
    /// Output biases `[OUTPUT_BUCKETS]`.
    pub out_bias: [i16; OUTPUT_BUCKETS],
    /// Feature transformer weights `[INPUT_FEATURES][HL]`.
    pub ft_weights: Vec<[i16; HL]>,
    /// True when every output weight satisfies `|w| <= 127`, guaranteeing `c * w` fits in `i16`
    /// (`255 * 127 = 32,385 < i16::MAX`) and each <=256-wide SCReLU chunk fits in `i32`
    /// (`256 * 255^2 * 127 = 2,114,092,800 < i32::MAX`) for portable NEON/AVX2 auto-vectorization.
    fast_screlu: bool,
}

/// Primary (Big) quantized NNUE network type.
pub type NnueNetwork = NnueNet<HIDDEN_SIZE>;

/// Fast Small quantized NNUE network type (`HL = 128`) for Dual-Net evaluation.
pub type SmallNnueNetwork = NnueNet<SMALL_HIDDEN_SIZE>;

impl Default for NnueNetwork {
    fn default() -> Self {
        Self::from_bytes(DEFAULT_CNUE_BYTES).expect("embedded default CNUE must be valid")
    }
}

impl Default for SmallNnueNetwork {
    fn default() -> Self {
        Self::from_bytes(DEFAULT_SMALL_CNUE_BYTES)
            .expect("embedded default small CNUE must be valid")
    }
}

impl<const HL: usize> NnueNet<HL> {
    /// Constructs a network from raw quantized arrays, detecting whether the `i16 -> i32`
    /// auto-vectorized SCReLU fast path is provably overflow-free.
    #[must_use]
    pub fn from_parts(
        ft_weights: Vec<[i16; HL]>,
        ft_bias: [i16; HL],
        out_weights: [[[i16; HL]; 2]; OUTPUT_BUCKETS],
        out_bias: [i16; OUTPUT_BUCKETS],
    ) -> Self {
        let fast_screlu = out_weights
            .iter()
            .flatten()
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
    /// values across all king and output buckets (strictly color-symmetric fallback).
    #[must_use]
    pub fn from_pesto_distilled() -> Self {
        let mut ft_weights = vec![[0i16; HL]; INPUT_FEATURES];
        let mut ft_bias = [0i16; HL];
        let mut single_out = [[0i16; HL]; 2];

        let center_bias: i16 = 128;
        ft_bias[..16].fill(center_bias);
        for c in 0..8 {
            single_out[0][c] = 16;
            single_out[1][c] = -16;
        }
        for c in 8..16 {
            single_out[0][c] = -16;
            single_out[1][c] = 16;
        }

        for kb in 0..KING_BUCKETS {
            for piece in Piece::ALL {
                for sq_raw in 0..64u8 {
                    let sq = Square::new(sq_raw);
                    // Average square and its horizontal mirror so mirroring preserves exact parity.
                    let sq_m = Square::new(sq_raw ^ 7);
                    let psq1 = piece_square_score(Color::White, piece, sq);
                    let psq2 = piece_square_score(Color::White, piece, sq_m);
                    let avg_cp = (i32::from(psq1.mg())
                        + i32::from(psq1.eg())
                        + i32::from(psq2.mg())
                        + i32::from(psq2.eg()))
                        / 4;
                    let w_val = (avg_cp / 24).clamp(-60, 60) as i16;

                    let friendly_feat = kb * BASE_FEATURES + piece.index() * 64 + sq.index();
                    let enemy_feat = kb * BASE_FEATURES + (6 + piece.index()) * 64 + sq.index();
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
        }

        Self::from_parts(
            ft_weights,
            ft_bias,
            [single_out; OUTPUT_BUCKETS],
            [0; OUTPUT_BUCKETS],
        )
    }

    /// Serializes network weights into the portable `CNUE` v3 binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let total = 12 + (INPUT_FEATURES * HL + HL + OUTPUT_BUCKETS * (HL * 2 + 1)) * 2;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(HL as u16).to_le_bytes());
        out.extend_from_slice(&(OUTPUT_BUCKETS as u16).to_le_bytes());
        out.extend_from_slice(&(KING_BUCKETS as u16).to_le_bytes());
        for row in &self.ft_weights {
            for &w in row {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for &b in &self.ft_bias {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for bucket in &self.out_weights {
            for half in bucket {
                for &w in half {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        for &b in &self.out_bias {
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }

    /// Deserializes network weights from the `CNUE` v3 binary format.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ChessError> {
        if bytes.len() < 12 {
            return Err(ChessError::InvalidUci(format!(
                "invalid NNUE file size: {} bytes is too short",
                bytes.len()
            )));
        }
        if &bytes[0..4] != MAGIC {
            return Err(ChessError::InvalidUci("invalid NNUE magic header".into()));
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != FORMAT_VERSION {
            return Err(ChessError::InvalidUci(format!(
                "unsupported NNUE version {ver} (expected {FORMAT_VERSION})"
            )));
        }
        let hl = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        if hl != HL {
            return Err(ChessError::InvalidUci(format!(
                "NNUE hidden size mismatch: expected {HL}, got {hl}"
            )));
        }
        let ob = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        if ob != OUTPUT_BUCKETS {
            return Err(ChessError::InvalidUci(format!(
                "NNUE output bucket count mismatch: expected {OUTPUT_BUCKETS}, got {ob}"
            )));
        }
        let kb = u16::from_le_bytes([bytes[10], bytes[11]]) as usize;
        if kb != KING_BUCKETS {
            return Err(ChessError::InvalidUci(format!(
                "NNUE king bucket count mismatch: expected {KING_BUCKETS}, got {kb}"
            )));
        }

        let expected_len = 12 + (INPUT_FEATURES * HL + HL + OUTPUT_BUCKETS * (HL * 2 + 1)) * 2;
        if bytes.len() != expected_len {
            return Err(ChessError::InvalidUci(format!(
                "invalid NNUE file size: expected {expected_len}, got {}",
                bytes.len()
            )));
        }

        let mut cursor = 12usize;
        let mut next_i16 = || {
            let v = i16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
            cursor += 2;
            v
        };

        let mut ft_weights = vec![[0i16; HL]; INPUT_FEATURES];
        for row in &mut ft_weights {
            for w in row.iter_mut() {
                *w = next_i16();
            }
        }
        let mut ft_bias = [0i16; HL];
        for b in &mut ft_bias {
            *b = next_i16();
        }
        let mut out_weights = [[[0i16; HL]; 2]; OUTPUT_BUCKETS];
        for bucket in &mut out_weights {
            for half in bucket.iter_mut() {
                for w in half.iter_mut() {
                    *w = next_i16();
                }
            }
        }
        let mut out_bias = [0i16; OUTPUT_BUCKETS];
        for b in &mut out_bias {
            *b = next_i16();
        }

        Ok(Self::from_parts(ft_weights, ft_bias, out_weights, out_bias))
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
pub struct Acc<const HL: usize> {
    pub white: [i16; HL],
    pub black: [i16; HL],
}

/// Primary (Big) accumulator type.
pub type Accumulator = Acc<HIDDEN_SIZE>;

/// Small-net accumulator type (`HL = 128`).
pub type SmallAccumulator = Acc<SMALL_HIDDEN_SIZE>;

/// Compact single-perspective feature delta recorded before `make_move` so `Searcher` can defer
/// accumulator updates per perspective until `eval_pos` is actually reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SideDelta {
    /// Null move (perspective accumulator inherited unchanged).
    #[default]
    Null,
    /// Quiet move or non-capturing promotion (1 remove + 1 add).
    Sub1Add1 { sub: u16, add: u16 },
    /// Capture or en passant (2 removes + 1 add).
    Sub2Add1 { sub1: u16, sub2: u16, add: u16 },
    /// Castling (2 removes + 2 adds).
    Sub2Add2 {
        sub1: u16,
        sub2: u16,
        add1: u16,
        add2: u16,
    },
}

/// Per-ply dual-perspective delta recorded for lazy accumulator evaluation in `Searcher`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NnueMoveDelta {
    pub white: SideDelta,
    pub black: SideDelta,
    /// True when White's king crossed a `(king_bucket, mirror)` boundary and requires refresh.
    pub refresh_white: bool,
    /// True when Black's king crossed a `(king_bucket, mirror)` boundary and requires refresh.
    pub refresh_black: bool,
}

impl NnueMoveDelta {
    /// Null-move delta (both perspectives unchanged).
    pub const NULL: Self = Self {
        white: SideDelta::Null,
        black: SideDelta::Null,
        refresh_white: false,
        refresh_black: false,
    };

    /// Extracts the per-perspective feature deltas for legal move `mv` about to be played on `pos`.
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
        Self::from_parts(
            pos.king_square(Color::White),
            pos.king_square(Color::Black),
            us,
            moved_piece,
            mv,
            cap_piece,
        )
    }

    /// Extracts per-perspective deltas given pre-extracted king squares and moved/captured pieces.
    #[inline]
    #[must_use]
    pub fn from_parts(
        w_king: Square,
        b_king: Square,
        us: Color,
        moved_piece: Piece,
        mv: Move,
        cap_piece: Option<Piece>,
    ) -> Self {
        let to = mv.to();
        let (wb, wm) = king_bucket_and_mirror(Color::White, w_king);
        let (bb, bm) = king_bucket_and_mirror(Color::Black, b_king);

        let refresh_white = moved_piece == Piece::King
            && us == Color::White
            && king_bucket_and_mirror(Color::White, to) != (wb, wm);
        let refresh_black = moved_piece == Piece::King
            && us == Color::Black
            && king_bucket_and_mirror(Color::Black, to) != (bb, bm);

        let white = if refresh_white {
            SideDelta::Null
        } else {
            build_side_delta(Color::White, wb, wm, us, moved_piece, mv, cap_piece)
        };
        let black = if refresh_black {
            SideDelta::Null
        } else {
            build_side_delta(Color::Black, bb, bm, us, moved_piece, mv, cap_piece)
        };

        Self {
            white,
            black,
            refresh_white,
            refresh_black,
        }
    }
}

/// Computes a single-perspective `SideDelta` on demand (used by deferred lazy NNUE updates).
#[inline]
#[must_use]
pub fn side_delta_from_parts(
    perspective: Color,
    own_king: Square,
    us: Color,
    moved_piece: Piece,
    mv: Move,
    cap_piece: Option<Piece>,
) -> SideDelta {
    let (bucket, mirror) = king_bucket_and_mirror(perspective, own_king);
    build_side_delta(perspective, bucket, mirror, us, moved_piece, mv, cap_piece)
}

#[inline]
fn build_side_delta(
    perspective: Color,
    bucket: usize,
    mirror: bool,
    us: Color,
    moved_piece: Piece,
    mv: Move,
    cap_piece: Option<Piece>,
) -> SideDelta {
    let them = us.flip();
    let from = mv.from();
    let to = mv.to();
    let placed = mv.promotion().unwrap_or(moved_piece);
    let sub = perspective_feature(perspective, bucket, mirror, us, moved_piece, from) as u16;
    let add = perspective_feature(perspective, bucket, mirror, us, placed, to) as u16;

    if mv.is_castle() {
        let (rf, rt) = match (us, to.file()) {
            (Color::White, 6) => (Square::H1, Square::F1),
            (Color::White, _) => (Square::A1, Square::D1),
            (Color::Black, 6) => (Square::H8, Square::F8),
            (Color::Black, _) => (Square::A8, Square::D8),
        };
        let rsub = perspective_feature(perspective, bucket, mirror, us, Piece::Rook, rf) as u16;
        let radd = perspective_feature(perspective, bucket, mirror, us, Piece::Rook, rt) as u16;
        SideDelta::Sub2Add2 {
            sub1: sub,
            sub2: rsub,
            add1: add,
            add2: radd,
        }
    } else if mv.is_en_passant() {
        let cap_sq = match us {
            Color::White => Square::new(to.raw() - 8),
            Color::Black => Square::new(to.raw() + 8),
        };
        let cap =
            perspective_feature(perspective, bucket, mirror, them, Piece::Pawn, cap_sq) as u16;
        SideDelta::Sub2Add1 {
            sub1: sub,
            sub2: cap,
            add,
        }
    } else if let Some(cap_p) = cap_piece {
        let cap = perspective_feature(perspective, bucket, mirror, them, cap_p, to) as u16;
        SideDelta::Sub2Add1 {
            sub1: sub,
            sub2: cap,
            add,
        }
    } else {
        SideDelta::Sub1Add1 { sub, add }
    }
}

/// Single-pass fused accumulator kernels (`dst = src - sub + add` etc.) replacing copy + add/sub.
/// Keeping these as plain fixed-length `0..HIDDEN_SIZE` loops lets LLVM auto-vectorize to NEON
/// `ldp`/`sub.8h`/`add.8h`/`stp` on ARM64 and AVX2 `vpaddw`/`vpsubw` on x86-64 with zero `unsafe`.
#[inline]
fn sub1_add1<const HL: usize>(
    dst: &mut [i16; HL],
    src: &[i16; HL],
    sub: &[i16; HL],
    add: &[i16; HL],
) {
    for i in 0..HL {
        dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline]
fn sub2_add1<const HL: usize>(
    dst: &mut [i16; HL],
    src: &[i16; HL],
    sub1: &[i16; HL],
    sub2: &[i16; HL],
    add: &[i16; HL],
) {
    for i in 0..HL {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
    }
}

#[inline]
fn sub2_add2<const HL: usize>(
    dst: &mut [i16; HL],
    src: &[i16; HL],
    sub1: &[i16; HL],
    sub2: &[i16; HL],
    add1: &[i16; HL],
    add2: &[i16; HL],
) {
    for i in 0..HL {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add1[i])
            .wrapping_add(add2[i]);
    }
}

/// Portable `N`-wide (`N <= 256`) `i16 -> i32` SCReLU dot product (`sum(clamp(x, 0, QA)^2 * w)`).
///
/// Using chunks `N <= 256` guarantees each `i32` accumulator cannot overflow
/// (`256 * 255^2 * 127 = 2,114,092,800 < i32::MAX`) while letting LLVM auto-vectorize directly
/// to NEON `smax.8h`/`smin.8h`/`mul.8h`/`smlal.4s` on ARM64 and AVX2 `vpmullw`/`vpmaddwd` on
/// x86-64 without any `unsafe` or CPU-specific intrinsics.
#[inline]
fn screlu_dot_chunk<const N: usize>(acc: &[i16], weights: &[i16]) -> i32 {
    let mut sum = 0i32;
    for (&x, &w) in acc[..N].iter().zip(&weights[..N]) {
        let c = x.clamp(0, QA as i16);
        let cw = c.wrapping_mul(w);
        sum += i32::from(c) * i32::from(cw);
    }
    sum
}

/// Evaluates a full `HL` SCReLU dot product by summing provably overflow-free `i32` chunks into `i64`.
#[inline]
fn screlu_dot_fast<const HL: usize>(acc: &[i16; HL], weights: &[i16; HL]) -> i64 {
    if HL == 128 {
        return i64::from(screlu_dot_chunk::<128>(acc, weights));
    }
    let mut sum = 0i64;
    let mut offset = 0;
    while offset < HL {
        sum += i64::from(screlu_dot_chunk::<256>(
            &acc[offset..offset + 256],
            &weights[offset..offset + 256],
        ));
        offset += 256;
    }
    sum
}

/// Exact `i64` fallback for external `.cnue` files whose output weights exceed `±127`.
#[inline]
fn screlu_dot_i64<const HL: usize>(acc: &[i16; HL], weights: &[i16; HL]) -> i64 {
    let mut sum = 0i64;
    for (&x, &w) in acc.iter().zip(weights.iter()) {
        let c = i32::from(x).clamp(0, QA);
        sum += i64::from(c * c) * i64::from(w);
    }
    sum
}

#[inline]
fn sub1_add1_screlu_chunk<const N: usize>(
    dst: &mut [i16],
    src: &[i16],
    sub: &[i16],
    add: &[i16],
    weights: &[i16],
) -> i32 {
    let dst = &mut dst[..N];
    let src = &src[..N];
    let sub = &sub[..N];
    let add = &add[..N];
    let weights = &weights[..N];
    let mut sum = 0i32;
    for i in 0..N {
        let v = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
        dst[i] = v;
        let c = v.clamp(0, QA as i16);
        let cw = c.wrapping_mul(weights[i]);
        sum += i32::from(c) * i32::from(cw);
    }
    sum
}

#[inline]
fn sub2_add1_screlu_chunk<const N: usize>(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    weights: &[i16],
) -> i32 {
    let dst = &mut dst[..N];
    let src = &src[..N];
    let sub1 = &sub1[..N];
    let sub2 = &sub2[..N];
    let add = &add[..N];
    let weights = &weights[..N];
    let mut sum = 0i32;
    for i in 0..N {
        let v = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
        dst[i] = v;
        let c = v.clamp(0, QA as i16);
        let cw = c.wrapping_mul(weights[i]);
        sum += i32::from(c) * i32::from(cw);
    }
    sum
}

/// Write-free fused `Sub1Add1` + SCReLU dot product for leaf (QSearch) evaluations where `dst`
/// is not written back to `nnue_stack`, avoiding L1D store traffic per perspective.
#[inline]
fn sub1_add1_screlu_ro_chunk<const N: usize>(
    src: &[i16],
    sub: &[i16],
    add: &[i16],
    weights: &[i16],
) -> i32 {
    let src = &src[..N];
    let sub = &sub[..N];
    let add = &add[..N];
    let weights = &weights[..N];
    let mut sum = 0i32;
    for i in 0..N {
        let v = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
        let c = v.clamp(0, QA as i16);
        let cw = c.wrapping_mul(weights[i]);
        sum += i32::from(c) * i32::from(cw);
    }
    sum
}

/// Write-free fused `Sub2Add1` + SCReLU dot product for leaf (QSearch) capture evaluations.
#[inline]
fn sub2_add1_screlu_ro_chunk<const N: usize>(
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add: &[i16],
    weights: &[i16],
) -> i32 {
    let src = &src[..N];
    let sub1 = &sub1[..N];
    let sub2 = &sub2[..N];
    let add = &add[..N];
    let weights = &weights[..N];
    let mut sum = 0i32;
    for i in 0..N {
        let v = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
        let c = v.clamp(0, QA as i16);
        let cw = c.wrapping_mul(weights[i]);
        sum += i32::from(c) * i32::from(cw);
    }
    sum
}

impl<const HL: usize> Acc<HL> {
    /// Returns an all-zero accumulator (used to pre-allocate the per-ply search stack).
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            white: [0; HL],
            black: [0; HL],
        }
    }

    /// Computes a single perspective accumulator (`White` or `Black`) from scratch for `pos`.
    pub fn refresh_side(&mut self, pos: &Position, perspective: Color, net: &NnueNet<HL>) {
        let (bucket, mirror) = king_bucket_and_mirror(perspective, pos.king_square(perspective));
        let dst = match perspective {
            Color::White => &mut self.white,
            Color::Black => &mut self.black,
        };
        *dst = net.ft_bias;
        for color in Color::ALL {
            for piece in Piece::ALL {
                for sq in pos.piece_bb(color, piece) {
                    let idx = perspective_feature(perspective, bucket, mirror, color, piece, sq);
                    let row = &net.ft_weights[idx];
                    for i in 0..HL {
                        dst[i] = dst[i].wrapping_add(row[i]);
                    }
                }
            }
        }
    }

    /// Computes both perspective accumulators from scratch for `pos`.
    #[must_use]
    pub fn refresh(pos: &Position, net: &NnueNet<HL>) -> Self {
        let mut acc = Self::zeroed();
        acc.refresh_side(pos, Color::White, net);
        acc.refresh_side(pos, Color::Black, net);
        acc
    }

    /// Materializes one perspective (`dst`) from `src` by applying a `SideDelta` in a single pass.
    #[inline(never)]
    pub fn apply_side_delta(
        dst: &mut [i16; HL],
        src: &[i16; HL],
        delta: SideDelta,
        net: &NnueNet<HL>,
    ) {
        if let SideDelta::Sub1Add1 { sub, add } = delta {
            sub1_add1(
                dst,
                src,
                &net.ft_weights[usize::from(sub)],
                &net.ft_weights[usize::from(add)],
            );
        } else if let SideDelta::Sub2Add1 { sub1, sub2, add } = delta {
            sub2_add1(
                dst,
                src,
                &net.ft_weights[usize::from(sub1)],
                &net.ft_weights[usize::from(sub2)],
                &net.ft_weights[usize::from(add)],
            );
        } else if let SideDelta::Sub2Add2 {
            sub1,
            sub2,
            add1,
            add2,
        } = delta
        {
            sub2_add2(
                dst,
                src,
                &net.ft_weights[usize::from(sub1)],
                &net.ft_weights[usize::from(sub2)],
                &net.ft_weights[usize::from(add1)],
                &net.ft_weights[usize::from(add2)],
            );
        } else {
            *dst = *src;
        }
    }

    /// Computes `self` directly from `src` for legal move `mv` about to be played on `pos`.
    pub fn apply_move_from(&mut self, src: &Self, pos: &Position, mv: Move, net: &NnueNet<HL>) {
        let delta = NnueMoveDelta::from_move(pos, mv);
        if delta.refresh_white || delta.refresh_black {
            let mut next_pos = pos.clone();
            let _ = next_pos.make_move(mv);
            if delta.refresh_white {
                self.refresh_side(&next_pos, Color::White, net);
            } else {
                Self::apply_side_delta(&mut self.white, &src.white, delta.white, net);
            }
            if delta.refresh_black {
                self.refresh_side(&next_pos, Color::Black, net);
            } else {
                Self::apply_side_delta(&mut self.black, &src.black, delta.black, net);
            }
        } else {
            Self::apply_side_delta(&mut self.white, &src.white, delta.white, net);
            Self::apply_side_delta(&mut self.black, &src.black, delta.black, net);
        }
    }

    /// Incrementally updates `self` in place for legal move `mv` about to be played on `pos`.
    pub fn apply_move(&mut self, pos: &Position, mv: Move, net: &NnueNet<HL>) {
        let prev = self.clone();
        self.apply_move_from(&prev, pos, mv, net);
    }

    /// Evaluates the SCReLU output head for material `bucket` (`0..OUTPUT_BUCKETS`) from
    /// `side_to_move`'s perspective (centipawns).
    #[inline]
    #[must_use]
    pub fn evaluate_bucket(&self, side: Color, bucket: usize, net: &NnueNet<HL>) -> i32 {
        Self::evaluate_sides(&self.white, &self.black, side, bucket, net)
    }

    /// Evaluates the SCReLU output head from independent `white` and `black` accumulators.
    #[must_use]
    pub fn evaluate_sides(
        white: &[i16; HL],
        black: &[i16; HL],
        side: Color,
        bucket: usize,
        net: &NnueNet<HL>,
    ) -> i32 {
        let (stm, nstm) = match side {
            Color::White => (white, black),
            Color::Black => (black, white),
        };
        let b = bucket.min(OUTPUT_BUCKETS - 1);
        let ow = &net.out_weights[b];

        let acc_sum: i64 = if net.fast_screlu {
            screlu_dot_fast(stm, &ow[0]) + screlu_dot_fast(nstm, &ow[1])
        } else {
            screlu_dot_i64(stm, &ow[0]) + screlu_dot_i64(nstm, &ow[1])
        };

        let scaled = acc_sum / i64::from(QA) + i64::from(net.out_bias[b]) * i64::from(QA);
        ((scaled * i64::from(EVAL_SCALE)) / (i64::from(QA) * i64::from(QB))) as i32
    }

    /// Evaluates one perspective dot product against `out_weights[bucket]` (`stm` or `nstm`).
    #[inline]
    #[must_use]
    pub fn dot_side(acc: &[i16; HL], is_stm: bool, bucket: usize, net: &NnueNet<HL>) -> i64 {
        let b = bucket.min(OUTPUT_BUCKETS - 1);
        let w = &net.out_weights[b][usize::from(!is_stm)];
        if net.fast_screlu {
            screlu_dot_fast(acc, w)
        } else {
            screlu_dot_i64(acc, w)
        }
    }

    /// Fuses a single-ply `SideDelta` materialization (`dst = src + delta`) with its SCReLU dot
    /// product in one pass so `dst` values stay hot in SIMD registers without a second read pass.
    #[inline(never)]
    #[must_use]
    pub fn apply_side_delta_and_dot(
        dst: &mut [i16; HL],
        src: &[i16; HL],
        delta: SideDelta,
        is_stm: bool,
        bucket: usize,
        net: &NnueNet<HL>,
    ) -> i64 {
        if !net.fast_screlu {
            Self::apply_side_delta(dst, src, delta, net);
            return Self::dot_side(dst, is_stm, bucket, net);
        }
        let b = bucket.min(OUTPUT_BUCKETS - 1);
        let w = &net.out_weights[b][usize::from(!is_stm)];
        match delta {
            SideDelta::Sub1Add1 { sub, add } => {
                let s = &net.ft_weights[usize::from(sub)];
                let a = &net.ft_weights[usize::from(add)];
                if HL == 128 {
                    return i64::from(sub1_add1_screlu_chunk::<128>(dst, src, s, a, w));
                }
                let mut sum = 0i64;
                let mut offset = 0;
                while offset < HL {
                    sum += i64::from(sub1_add1_screlu_chunk::<256>(
                        &mut dst[offset..offset + 256],
                        &src[offset..offset + 256],
                        &s[offset..offset + 256],
                        &a[offset..offset + 256],
                        &w[offset..offset + 256],
                    ));
                    offset += 256;
                }
                sum
            }
            SideDelta::Sub2Add1 { sub1, sub2, add } => {
                let s1 = &net.ft_weights[usize::from(sub1)];
                let s2 = &net.ft_weights[usize::from(sub2)];
                let a = &net.ft_weights[usize::from(add)];
                if HL == 128 {
                    return i64::from(sub2_add1_screlu_chunk::<128>(dst, src, s1, s2, a, w));
                }
                let mut sum = 0i64;
                let mut offset = 0;
                while offset < HL {
                    sum += i64::from(sub2_add1_screlu_chunk::<256>(
                        &mut dst[offset..offset + 256],
                        &src[offset..offset + 256],
                        &s1[offset..offset + 256],
                        &s2[offset..offset + 256],
                        &a[offset..offset + 256],
                        &w[offset..offset + 256],
                    ));
                    offset += 256;
                }
                sum
            }
            _ => {
                Self::apply_side_delta(dst, src, delta, net);
                screlu_dot_fast(dst, w)
            }
        }
    }

    /// Evaluates a single-ply `SideDelta` + SCReLU dot product without writing `dst` back to
    /// memory (used at QSearch leaves where most nodes stand-pat cut off without child moves).
    #[inline(never)]
    #[must_use]
    pub fn delta_and_dot_readonly(
        src: &[i16; HL],
        delta: SideDelta,
        is_stm: bool,
        bucket: usize,
        net: &NnueNet<HL>,
    ) -> Option<i64> {
        if !net.fast_screlu {
            return None;
        }
        let b = bucket.min(OUTPUT_BUCKETS - 1);
        let w = &net.out_weights[b][usize::from(!is_stm)];
        if let SideDelta::Sub1Add1 { sub, add } = delta {
            let s = &net.ft_weights[usize::from(sub)];
            let a = &net.ft_weights[usize::from(add)];
            if HL == 128 {
                return Some(i64::from(sub1_add1_screlu_ro_chunk::<128>(src, s, a, w)));
            }
            let mut sum = 0i64;
            let mut offset = 0;
            while offset < HL {
                sum += i64::from(sub1_add1_screlu_ro_chunk::<256>(
                    &src[offset..offset + 256],
                    &s[offset..offset + 256],
                    &a[offset..offset + 256],
                    &w[offset..offset + 256],
                ));
                offset += 256;
            }
            Some(sum)
        } else if let SideDelta::Sub2Add1 { sub1, sub2, add } = delta {
            let s1 = &net.ft_weights[usize::from(sub1)];
            let s2 = &net.ft_weights[usize::from(sub2)];
            let a = &net.ft_weights[usize::from(add)];
            if HL == 128 {
                return Some(i64::from(sub2_add1_screlu_ro_chunk::<128>(
                    src, s1, s2, a, w,
                )));
            }
            let mut sum = 0i64;
            let mut offset = 0;
            while offset < HL {
                sum += i64::from(sub2_add1_screlu_ro_chunk::<256>(
                    &src[offset..offset + 256],
                    &s1[offset..offset + 256],
                    &s2[offset..offset + 256],
                    &a[offset..offset + 256],
                    &w[offset..offset + 256],
                ));
                offset += 256;
            }
            Some(sum)
        } else if matches!(delta, SideDelta::Null) {
            Some(screlu_dot_fast(src, w))
        } else {
            None
        }
    }

    /// Converts summed `(white_dot + black_dot)` into centipawns for `bucket`.
    #[inline]
    #[must_use]
    pub fn finalize_dots(acc_sum: i64, bucket: usize, net: &NnueNet<HL>) -> i32 {
        let b = bucket.min(OUTPUT_BUCKETS - 1);
        let scaled = acc_sum / i64::from(QA) + i64::from(net.out_bias[b]) * i64::from(QA);
        ((scaled * i64::from(EVAL_SCALE)) / (i64::from(QA) * i64::from(QB))) as i32
    }

    /// Evaluates the SCReLU output head using bucket `0` (convenience wrapper).
    #[must_use]
    pub fn evaluate(&self, side: Color, net: &NnueNet<HL>) -> i32 {
        self.evaluate_bucket(side, 0, net)
    }
}

/// Single cached `(perspective, mirror, king_bucket)` accumulator state for Finny Table refreshes.
#[repr(align(64))]
#[derive(Clone)]
struct FinnyEntry<const HL: usize> {
    acc: [i16; HL],
    pieces: [Bitboard; 6],
    colors: [Bitboard; 2],
}

/// Per-searcher Finny Table (`[perspective][mirror][king_bucket]` = 32 cached accumulators).
///
/// On king-bucket or horizontal-mirror transitions, computes only the symmetric-difference
/// pieces against the last cached position in that bucket instead of rebuilding all 20–32 pieces
/// from `ft_bias`. Bit-for-bit identical to [`Acc::refresh_side`].
pub struct Finny<const HL: usize> {
    entries: Box<[[[FinnyEntry<HL>; KING_BUCKETS]; 2]; 2]>,
}

/// Primary (Big) Finny Table type.
pub type FinnyTable = Finny<HIDDEN_SIZE>;

/// Small-net Finny Table type (`HL = 128`).
pub type SmallFinnyTable = Finny<SMALL_HIDDEN_SIZE>;

impl<const HL: usize> Finny<HL> {
    /// Initializes all 32 bucket entries to an empty board with `net.ft_bias`.
    #[must_use]
    pub fn new(net: &NnueNet<HL>) -> Self {
        let empty = FinnyEntry {
            acc: net.ft_bias,
            pieces: [Bitboard::EMPTY; 6],
            colors: [Bitboard::EMPTY; 2],
        };
        Self {
            entries: Box::new(std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| empty.clone()))
            })),
        }
    }

    /// Refreshes `dst` for `perspective` at `pos` via differential update against the cached
    /// `(perspective, mirror, king_bucket)` accumulator, updating the cache entry in place.
    #[inline(never)]
    pub fn refresh_side(
        &mut self,
        dst: &mut [i16; HL],
        pos: &Position,
        perspective: Color,
        net: &NnueNet<HL>,
    ) {
        let (bucket, mirror) = king_bucket_and_mirror(perspective, pos.king_square(perspective));
        let entry = &mut self.entries[perspective.index()][usize::from(mirror)][bucket];

        let mut adds = [0u16; 32];
        let mut n_add = 0usize;
        let mut subs = [0u16; 32];
        let mut n_sub = 0usize;

        for color in Color::ALL {
            let old_c = entry.colors[color.index()];
            for piece in Piece::ALL {
                let new_bb = pos.piece_bb(color, piece);
                let old_bb = entry.pieces[piece.index()] & old_c;
                for sq in new_bb & !old_bb {
                    adds[n_add] =
                        perspective_feature(perspective, bucket, mirror, color, piece, sq) as u16;
                    n_add += 1;
                }
                for sq in old_bb & !new_bb {
                    subs[n_sub] =
                        perspective_feature(perspective, bucket, mirror, color, piece, sq) as u16;
                    n_sub += 1;
                }
            }
        }

        let acc = &mut entry.acc;
        let mut a = 0usize;
        let mut s = 0usize;
        // Fuse up to 4 adds + 4 subs per pass over `acc[0..HL]` to cut memory traffic.
        while a + 4 <= n_add && s + 4 <= n_sub {
            let a0 = &net.ft_weights[usize::from(adds[a])];
            let a1 = &net.ft_weights[usize::from(adds[a + 1])];
            let a2 = &net.ft_weights[usize::from(adds[a + 2])];
            let a3 = &net.ft_weights[usize::from(adds[a + 3])];
            let s0 = &net.ft_weights[usize::from(subs[s])];
            let s1 = &net.ft_weights[usize::from(subs[s + 1])];
            let s2 = &net.ft_weights[usize::from(subs[s + 2])];
            let s3 = &net.ft_weights[usize::from(subs[s + 3])];
            for i in 0..HL {
                acc[i] = acc[i]
                    .wrapping_add(a0[i])
                    .wrapping_add(a1[i])
                    .wrapping_add(a2[i])
                    .wrapping_add(a3[i])
                    .wrapping_sub(s0[i])
                    .wrapping_sub(s1[i])
                    .wrapping_sub(s2[i])
                    .wrapping_sub(s3[i]);
            }
            a += 4;
            s += 4;
        }
        while a + 2 <= n_add && s + 2 <= n_sub {
            let a0 = &net.ft_weights[usize::from(adds[a])];
            let a1 = &net.ft_weights[usize::from(adds[a + 1])];
            let s0 = &net.ft_weights[usize::from(subs[s])];
            let s1 = &net.ft_weights[usize::from(subs[s + 1])];
            for i in 0..HL {
                acc[i] = acc[i]
                    .wrapping_add(a0[i])
                    .wrapping_add(a1[i])
                    .wrapping_sub(s0[i])
                    .wrapping_sub(s1[i]);
            }
            a += 2;
            s += 2;
        }
        while a < n_add && s < n_sub {
            let add_row = &net.ft_weights[usize::from(adds[a])];
            let sub_row = &net.ft_weights[usize::from(subs[s])];
            for i in 0..HL {
                acc[i] = acc[i].wrapping_sub(sub_row[i]).wrapping_add(add_row[i]);
            }
            a += 1;
            s += 1;
        }
        while a + 4 <= n_add {
            let a0 = &net.ft_weights[usize::from(adds[a])];
            let a1 = &net.ft_weights[usize::from(adds[a + 1])];
            let a2 = &net.ft_weights[usize::from(adds[a + 2])];
            let a3 = &net.ft_weights[usize::from(adds[a + 3])];
            for i in 0..HL {
                acc[i] = acc[i]
                    .wrapping_add(a0[i])
                    .wrapping_add(a1[i])
                    .wrapping_add(a2[i])
                    .wrapping_add(a3[i]);
            }
            a += 4;
        }
        while a < n_add {
            let add_row = &net.ft_weights[usize::from(adds[a])];
            for i in 0..HL {
                acc[i] = acc[i].wrapping_add(add_row[i]);
            }
            a += 1;
        }
        while s + 4 <= n_sub {
            let s0 = &net.ft_weights[usize::from(subs[s])];
            let s1 = &net.ft_weights[usize::from(subs[s + 1])];
            let s2 = &net.ft_weights[usize::from(subs[s + 2])];
            let s3 = &net.ft_weights[usize::from(subs[s + 3])];
            for i in 0..HL {
                acc[i] = acc[i]
                    .wrapping_sub(s0[i])
                    .wrapping_sub(s1[i])
                    .wrapping_sub(s2[i])
                    .wrapping_sub(s3[i]);
            }
            s += 4;
        }
        while s < n_sub {
            let sub_row = &net.ft_weights[usize::from(subs[s])];
            for i in 0..HL {
                acc[i] = acc[i].wrapping_sub(sub_row[i]);
            }
            s += 1;
        }

        entry.colors = [pos.color_bb(Color::White), pos.color_bb(Color::Black)];
        for piece in Piece::ALL {
            entry.pieces[piece.index()] =
                pos.piece_bb(Color::White, piece) | pos.piece_bb(Color::Black, piece);
        }
        *dst = *acc;
    }
}

/// `Evaluator` wrapper around a primary (Big) `NnueNetwork`, with optional Dual-Net Small Net.
#[derive(Debug, Clone)]
pub struct NnueEvaluator {
    network: NnueNetwork,
    small: Option<SmallNnueNetwork>,
    dual_threshold: i32,
}

impl Default for NnueEvaluator {
    fn default() -> Self {
        Self::with_small(
            NnueNetwork::default(),
            SmallNnueNetwork::default(),
            DEFAULT_DUAL_NET_THRESHOLD,
        )
    }
}

impl NnueEvaluator {
    /// Wraps a loaded or constructed primary `NnueNetwork` (single-net mode).
    #[must_use]
    pub fn new(network: NnueNetwork) -> Self {
        Self {
            network,
            small: None,
            dual_threshold: DEFAULT_DUAL_NET_THRESHOLD,
        }
    }

    /// Constructs a Stockfish-style Dual-Net evaluator pairing a fast Small Net (`HL = 128`)
    /// with a wide Big Net (`HL = HIDDEN_SIZE`). Positions with `|small_raw| >= threshold`
    /// return the Small Net score directly without touching the Big Net.
    #[must_use]
    pub fn with_small(network: NnueNetwork, small: SmallNnueNetwork, dual_threshold: i32) -> Self {
        Self {
            network,
            small: Some(small),
            dual_threshold,
        }
    }

    /// Loads a primary `NnueEvaluator` from a `.cnue` file on disk.
    pub fn from_file(path: &Path) -> Result<Self, ChessError> {
        Ok(Self::new(NnueNetwork::from_file(path)?))
    }

    /// Exposes underlying primary network weights.
    #[must_use]
    pub fn network(&self) -> &NnueNetwork {
        &self.network
    }

    /// Replaces the primary (Big) network while preserving any attached Small Net & threshold.
    pub fn set_network(&mut self, network: NnueNetwork) {
        self.network = network;
    }

    /// Attaches or clears the optional Dual-Net Small Net (`HL = 128`).
    pub fn set_small(&mut self, small: Option<SmallNnueNetwork>) {
        self.small = small;
    }

    /// Sets the Dual-Net routing threshold in raw centipawns (`|small_raw| >= threshold` skips
    /// the Big Net).
    pub fn set_dual_net_threshold(&mut self, threshold: i32) {
        self.dual_threshold = threshold.max(0);
    }

    /// Exposes optional Small Net and routing threshold when Dual-Net mode is active.
    #[must_use]
    pub fn small_network(&self) -> Option<(&SmallNnueNetwork, i32)> {
        self.small.as_ref().map(|s| (s, self.dual_threshold))
    }
}

impl Evaluator for NnueEvaluator {
    #[inline]
    fn evaluate(&self, pos: &Position) -> i32 {
        let bucket = output_bucket(pos.occupied().count());
        if let Some(small) = &self.small {
            let sacc = SmallAccumulator::refresh(pos, small);
            let sraw = sacc.evaluate_bucket(pos.side_to_move(), bucket, small);
            if sraw.abs() >= self.dual_threshold {
                return scale_eval(sraw, pos);
            }
        }
        let acc = Accumulator::refresh(pos, &self.network);
        scale_eval(
            acc.evaluate_bucket(pos.side_to_move(), bucket, &self.network),
            pos,
        )
    }

    #[inline]
    fn as_nnue(&self) -> Option<&NnueNetwork> {
        Some(&self.network)
    }

    #[inline]
    fn as_small_nnue(&self) -> Option<(&SmallNnueNetwork, i32)> {
        self.small.as_ref().map(|s| (s, self.dual_threshold))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn network_serialization_and_error_checks() {
        let net = NnueNetwork::default();
        let bytes = net.to_bytes();
        let decoded = NnueNetwork::from_bytes(&bytes).expect("valid CNUE v3 bytes");
        assert_eq!(net, decoded);

        assert!(NnueNetwork::from_bytes(&bytes[..8]).is_err());
        assert!(NnueNetwork::from_bytes(&bytes[..16]).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(NnueNetwork::from_bytes(&bad_magic).is_err());

        let mut bad_ver = bytes.clone();
        bad_ver[4] = 99;
        assert!(NnueNetwork::from_bytes(&bad_ver).is_err());

        let mut bad_hl = bytes.clone();
        bad_hl[6] = 16;
        assert!(NnueNetwork::from_bytes(&bad_hl).is_err());

        let mut bad_ob = bytes.clone();
        bad_ob[8] = 3;
        assert!(NnueNetwork::from_bytes(&bad_ob).is_err());

        let mut bad_kb = bytes.clone();
        bad_kb[10] = 9;
        assert!(NnueNetwork::from_bytes(&bad_kb).is_err());

        assert_eq!(output_bucket(2), 0);
        assert_eq!(output_bucket(5), 0);
        assert_eq!(output_bucket(6), 1);
        assert_eq!(output_bucket(32), OUTPUT_BUCKETS - 1);
        assert_eq!(output_bucket(40), OUTPUT_BUCKETS - 1);

        assert_eq!(king_bucket_and_mirror(Color::White, Square::G1), (0, true));
        assert_eq!(king_bucket_and_mirror(Color::White, Square::B1), (0, false));
        assert_eq!(king_bucket_and_mirror(Color::White, Square::E1), (1, true));
        assert_eq!(king_bucket_and_mirror(Color::White, Square::G2), (2, true));
        assert_eq!(king_bucket_and_mirror(Color::White, Square::D2), (3, false));
        assert_eq!(king_bucket_and_mirror(Color::White, Square::B3), (4, false));
        assert_eq!(king_bucket_and_mirror(Color::White, Square::D3), (5, false));
        assert_eq!(king_bucket_and_mirror(Color::White, Square::E6), (6, true));
        assert_eq!(king_bucket_and_mirror(Color::White, Square::C7), (7, false));
        assert_eq!(king_bucket_and_mirror(Color::Black, Square::G8), (0, true));

        assert!(NnueEvaluator::from_file(Path::new("/nonexistent/model.cnue")).is_err());

        let tmp = std::env::temp_dir().join("chess_rs_test_model_v3.cnue");
        fs::write(&tmp, &bytes).unwrap();
        let loaded = NnueEvaluator::from_file(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.network(), &net);
    }

    #[test]
    fn incremental_accumulator_handles_castling_king_buckets_and_en_passant() {
        let net = NnueNetwork::default();
        let cases = [
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8"),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
            ("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", "d4e3"),
            ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "e1d1"),
            ("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1", "e8d8"),
            ("4k3/8/8/8/8/8/3PK3/8 w - - 0 1", "e2e3"),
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
            assert_eq!(acc, expected, "in-place diverged on {fen} {uci}");
            assert_eq!(fused, expected, "fused diverged on {fen} {uci}");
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
        let fast = screlu_dot_fast(&acc.white, &net.out_weights[0][0]);
        assert_eq!(fast, screlu_dot_i64(&acc.white, &net.out_weights[0][0]));

        let mut wide = net.clone();
        wide.out_weights[0][0][0] = 200;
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
        assert!(q_up_cp > 200, "queen-up NNUE eval too low: {q_up_cp}");

        let q_up_late = Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 70 60").unwrap();
        let decayed_cp = trained.evaluate(&q_up_late);
        assert!(decayed_cp > 0 && decayed_cp < q_up_cp);
        let _ = trained.network();
    }

    #[test]
    fn finny_table_matches_full_refresh_across_buckets_and_captures() {
        let net = NnueNetwork::default();
        let mut finny = FinnyTable::new(&net);
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R4RK1 b kq - 1 1",
            "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/3Q4/3K4 b - - 1 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let expected = Accumulator::refresh(&pos, &net);
            let mut w = [0i16; HIDDEN_SIZE];
            let mut b = [0i16; HIDDEN_SIZE];
            finny.refresh_side(&mut w, &pos, Color::White, &net);
            finny.refresh_side(&mut b, &pos, Color::Black, &net);
            assert_eq!(w, expected.white, "white Finny mismatch on {fen}");
            assert_eq!(b, expected.black, "black Finny mismatch on {fen}");
        }
    }

    #[test]
    fn fused_delta_and_dot_matches_separate_delta_and_evaluate() {
        let fast_net = NnueNetwork::default();
        let mut slow_out = fast_net.out_weights;
        slow_out[0][0][0] = 200; // forces `fast_screlu = false` fallback path
        let slow_net = NnueNetwork::from_parts(
            fast_net.ft_weights.clone(),
            fast_net.ft_bias,
            slow_out,
            fast_net.out_bias,
        );

        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let moves = ["e2a6", "e1g1", "d5e6", "g2h3", "c3b1"];
        for uci in moves {
            let mv = pos.parse_uci_move(uci).unwrap();
            let us = pos.side_to_move();
            let (_, attacker) = pos.piece_on(mv.from()).unwrap();
            let victim = if mv.is_capture() && !mv.is_en_passant() {
                pos.piece_on(mv.to()).map(|(_, p)| p)
            } else {
                None
            };
            let w_king = pos.king_square(Color::White);
            let b_king = pos.king_square(Color::Black);
            let mut next = pos.clone();
            let _ = next.make_move(mv);
            let bucket = output_bucket(next.occupied().count());

            for net in [&fast_net, &slow_net] {
                let src = Accumulator::refresh(&pos, net);
                let mut dst_w = [0i16; HIDDEN_SIZE];
                let mut dst_b = [0i16; HIDDEN_SIZE];
                let dw = side_delta_from_parts(Color::White, w_king, us, attacker, mv, victim);
                let db = side_delta_from_parts(Color::Black, b_king, us, attacker, mv, victim);
                let w_dot = Accumulator::apply_side_delta_and_dot(
                    &mut dst_w, &src.white, dw, false, bucket, net,
                );
                let b_dot = Accumulator::apply_side_delta_and_dot(
                    &mut dst_b, &src.black, db, true, bucket, net,
                );
                let fused_cp = Accumulator::finalize_dots(w_dot + b_dot, bucket, net);

                let mut ref_w = [0i16; HIDDEN_SIZE];
                let mut ref_b = [0i16; HIDDEN_SIZE];
                Accumulator::apply_side_delta(&mut ref_w, &src.white, dw, net);
                Accumulator::apply_side_delta(&mut ref_b, &src.black, db, net);
                let sep_cp = Accumulator::evaluate_sides(&ref_w, &ref_b, Color::Black, bucket, net);
                assert_eq!(dst_w, ref_w);
                assert_eq!(dst_b, ref_b);
                assert_eq!(fused_cp, sep_cp, "fused mismatch on {uci}");

                if let Some(ro_w) =
                    Accumulator::delta_and_dot_readonly(&src.white, dw, false, bucket, net)
                {
                    assert_eq!(ro_w, w_dot, "readonly white mismatch on {uci}");
                }
                if let Some(ro_b) =
                    Accumulator::delta_and_dot_readonly(&src.black, db, true, bucket, net)
                {
                    assert_eq!(ro_b, b_dot, "readonly black mismatch on {uci}");
                }
            }
        }
        let src = Accumulator::refresh(&pos, &fast_net);
        assert_eq!(
            Accumulator::delta_and_dot_readonly(&src.white, SideDelta::Null, true, 0, &fast_net),
            Some(Accumulator::dot_side(&src.white, true, 0, &fast_net))
        );
    }

    #[test]
    fn small_nnue_and_dual_net_routing_parity() {
        // Construct a non-trivial HL=128 SmallNnueNetwork whose outputs scale linearly with material.
        let mut ft_weights = vec![[0i16; SMALL_HIDDEN_SIZE]; INPUT_FEATURES];
        let mut ft_bias = [0i16; SMALL_HIDDEN_SIZE];
        for (i, b) in ft_bias.iter_mut().enumerate() {
            *b = ((i % 7) as i16) * 2;
        }
        for (idx, row) in ft_weights.iter_mut().enumerate() {
            let local = idx % BASE_FEATURES;
            let rel_color = local / 384;
            let piece_idx = (local % 384) / 64;
            let mag = match piece_idx {
                0 => 10,
                1 => 30,
                2 => 32,
                3 => 50,
                4 => 90,
                _ => 5,
            };
            let val = if rel_color == 0 { mag } else { 0 };
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = if j % 2 == 0 { val } else { val / 2 };
            }
        }
        let mut out_weights = [[[0i16; SMALL_HIDDEN_SIZE]; 2]; OUTPUT_BUCKETS];
        for ow in &mut out_weights {
            for j in 0..SMALL_HIDDEN_SIZE {
                ow[0][j] = 12;
                ow[1][j] = -12;
            }
        }
        let out_bias = [0i16; OUTPUT_BUCKETS];
        let small = SmallNnueNetwork::from_parts(ft_weights, ft_bias, out_weights, out_bias);
        assert!(small.fast_screlu);

        // Round-trip serialization for HL=128.
        let bytes = small.to_bytes();
        let decoded = SmallNnueNetwork::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.ft_bias, small.ft_bias);
        assert_eq!(decoded.out_weights, small.out_weights);

        // Verify HL=128 FinnyTable, fused delta+dot, and readonly delta+dot parity.
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let mut finny = SmallFinnyTable::new(&small);
        let expected = SmallAccumulator::refresh(&pos, &small);
        let mut fw = [0i16; SMALL_HIDDEN_SIZE];
        let mut fb = [0i16; SMALL_HIDDEN_SIZE];
        finny.refresh_side(&mut fw, &pos, Color::White, &small);
        finny.refresh_side(&mut fb, &pos, Color::Black, &small);
        assert_eq!(fw, expected.white);
        assert_eq!(fb, expected.black);

        for uci in ["e2a6", "e1g1", "c3b1"] {
            let mv = pos.parse_uci_move(uci).unwrap();
            let us = pos.side_to_move();
            let (_, attacker) = pos.piece_on(mv.from()).unwrap();
            let victim = if mv.is_capture() && !mv.is_en_passant() {
                pos.piece_on(mv.to()).map(|(_, p)| p)
            } else {
                None
            };
            let dw = side_delta_from_parts(
                Color::White,
                pos.king_square(Color::White),
                us,
                attacker,
                mv,
                victim,
            );
            let mut next = pos.clone();
            let _ = next.make_move(mv);
            let bucket = output_bucket(next.occupied().count());
            let mut dst_w = [0i16; SMALL_HIDDEN_SIZE];
            let fused = SmallAccumulator::apply_side_delta_and_dot(
                &mut dst_w,
                &expected.white,
                dw,
                false,
                bucket,
                &small,
            );
            let mut ref_w = [0i16; SMALL_HIDDEN_SIZE];
            SmallAccumulator::apply_side_delta(&mut ref_w, &expected.white, dw, &small);
            assert_eq!(dst_w, ref_w);
            assert_eq!(
                fused,
                SmallAccumulator::dot_side(&ref_w, false, bucket, &small)
            );
            if let Some(ro) =
                SmallAccumulator::delta_and_dot_readonly(&expected.white, dw, false, bucket, &small)
            {
                assert_eq!(ro, fused);
            }
        }

        // Verify Dual-Net routing thresholds and setters on NnueEvaluator.
        let big = NnueNetwork::default();
        let big_only = NnueEvaluator::new(big.clone());
        let mut dual = NnueEvaluator::with_small(big.clone(), small.clone(), 0);
        assert!(dual.small_network().is_some());
        let start = Position::startpos();
        let queen_up = Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1").unwrap();
        let small_only_start = scale_eval(
            SmallAccumulator::refresh(&start, &small).evaluate_bucket(
                Color::White,
                output_bucket(start.occupied().count()),
                &small,
            ),
            &start,
        );
        let small_only_q = scale_eval(
            SmallAccumulator::refresh(&queen_up, &small).evaluate_bucket(
                Color::White,
                output_bucket(queen_up.occupied().count()),
                &small,
            ),
            &queen_up,
        );
        // threshold = 0 -> always small net.
        assert_eq!(dual.evaluate(&start), small_only_start);
        assert_eq!(dual.evaluate(&queen_up), small_only_q);
        // threshold = 10_000 -> always big net.
        dual.set_dual_net_threshold(10_000);
        assert_eq!(dual.evaluate(&start), big_only.evaluate(&start));
        assert_eq!(dual.evaluate(&queen_up), big_only.evaluate(&queen_up));
        // Mid threshold -> startpos (~0 cp) uses Big Net, queen_up (large cp) uses Small Net.
        dual.set_dual_net_threshold(100);
        assert_eq!(dual.evaluate(&start), big_only.evaluate(&start));
        assert_eq!(dual.evaluate(&queen_up), small_only_q);
        dual.set_network(big);
        dual.set_small(None);
        assert!(dual.small_network().is_none());
    }
}
