//! PeSTO tapered material and piece-square table evaluation.
//!
//! Uses Ronald Friederich's widely-known public-domain PeSTO tapered tables (separate middlegame
//! and endgame piece values and 64-square bonus tables), giving a strong, ultra-fast baseline
//! evaluator with zero dynamic allocations.

use crate::board::Position;
use crate::board::types::{Color, Piece, Square};
use crate::eval::{Evaluator, Score, game_phase};

/// Tapered material values `[P, N, B, R, Q, K]`.
pub const MATERIAL: [Score; 6] = [
    Score::new(82, 94),
    Score::new(337, 281),
    Score::new(365, 297),
    Score::new(477, 512),
    Score::new(1025, 936),
    Score::new(0, 0),
];

/// Tempo bonus awarded to the side to move (centipawns).
pub const TEMPO_BONUS: i32 = 10;

// Tables are written from White's perspective with row 0 = rank 8 (A8..H8) and row 7 = rank 1.
#[rustfmt::skip]
const MG_PAWN: [i16; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
     98, 134,  61,  95,  68, 126,  34, -11,
     -6,   7,  26,  31,  65,  56,  25, -20,
    -14,  13,   6,  21,  23,  12,  17, -23,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -35,  -1, -20, -23, -15,  24,  38, -22,
      0,   0,   0,   0,   0,   0,   0,   0,
];

#[rustfmt::skip]
const EG_PAWN: [i16; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
];

#[rustfmt::skip]
const MG_KNIGHT: [i16; 64] = [
   -167, -89, -34, -49,  61, -97, -15,-107,
    -73, -41,  72,  36,  23,  62,   7, -17,
    -47,  60,  37,  65,  84, 129,  73,  44,
     -9,  17,  19,  53,  37,  69,  18,  22,
    -13,   4,  16,  13,  28,  19,  21,  -8,
    -23,  -9,  12,  10,  19,  17,  25, -16,
    -29, -53, -12,  -3,  -1,  18, -14, -19,
   -105, -21, -58, -33, -17, -28, -19, -23,
];

#[rustfmt::skip]
const EG_KNIGHT: [i16; 64] = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
];

#[rustfmt::skip]
const MG_BISHOP: [i16; 64] = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
];

#[rustfmt::skip]
const EG_BISHOP: [i16; 64] = [
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -3,   9,  12,   9,  14,  10,   3,   2,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
];

#[rustfmt::skip]
const MG_ROOK: [i16; 64] = [
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -19, -13,   1,  17,  16,   7, -37, -26,
];

#[rustfmt::skip]
const EG_ROOK: [i16; 64] = [
     13,  10,  18,  15,  12,  12,   8,   5,
     11,  13,  13,  11,  -3,   3,   8,   3,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
      4,   3,  13,   1,   2,   1,  -1,   2,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -9,   2,   3,  -1,  -5, -13,   4, -20,
];

#[rustfmt::skip]
const MG_QUEEN: [i16; 64] = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
];

#[rustfmt::skip]
const EG_QUEEN: [i16; 64] = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
];

#[rustfmt::skip]
const MG_KING: [i16; 64] = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
];

#[rustfmt::skip]
const EG_KING: [i16; 64] = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
];

const fn build_pst(mg: &[i16; 64], eg: &[i16; 64], base: Score) -> [Score; 64] {
    let mut out = [Score::ZERO; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = Score::new(base.mg() + mg[i], base.eg() + eg[i]);
        i += 1;
    }
    out
}

/// Precomputed `[piece][table_index]` packed scores (`table_index = sq.flip_rank()` for White,
/// `sq` for Black).
pub static PST: [[Score; 64]; 6] = [
    build_pst(&MG_PAWN, &EG_PAWN, MATERIAL[0]),
    build_pst(&MG_KNIGHT, &EG_KNIGHT, MATERIAL[1]),
    build_pst(&MG_BISHOP, &EG_BISHOP, MATERIAL[2]),
    build_pst(&MG_ROOK, &EG_ROOK, MATERIAL[3]),
    build_pst(&MG_QUEEN, &EG_QUEEN, MATERIAL[4]),
    build_pst(&MG_KING, &EG_KING, MATERIAL[5]),
];

/// Returns the combined material + piece-square `Score` for `(color, piece)` on `sq`.
#[inline]
#[must_use]
pub fn piece_square_score(color: Color, piece: Piece, sq: Square) -> Score {
    let idx = match color {
        Color::White => sq.flip_rank().index(),
        Color::Black => sq.index(),
    };
    PST[piece.index()][idx]
}

/// Pure PeSTO tapered evaluator.
#[derive(Debug, Clone, Copy, Default)]
pub struct PestoEvaluator;

impl PestoEvaluator {
    /// Computes the raw tapered score from White's perspective (without tempo).
    #[must_use]
    pub fn evaluate_white_raw(pos: &Position) -> i32 {
        let mut score = Score::ZERO;
        for piece in Piece::ALL {
            for sq in pos.piece_bb(Color::White, piece) {
                score += piece_square_score(Color::White, piece, sq);
            }
            for sq in pos.piece_bb(Color::Black, piece) {
                score -= piece_square_score(Color::Black, piece, sq);
            }
        }
        score.taper(game_phase(pos))
    }
}

impl Evaluator for PestoEvaluator {
    #[inline]
    fn evaluate(&self, pos: &Position) -> i32 {
        let white_score = Self::evaluate_white_raw(pos);
        let side_score = match pos.side_to_move() {
            Color::White => white_score,
            Color::Black => -white_score,
        };
        side_score + TEMPO_BONUS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vertically mirrors a FEN (flips ranks 1..8 and swaps piece colors & side to move).
    fn mirror_fen(fen: &str) -> String {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        let mirrored_board: String = parts[0]
            .split('/')
            .rev()
            .map(|rank| {
                rank.chars()
                    .map(|ch| {
                        if ch.is_ascii_uppercase() {
                            ch.to_ascii_lowercase()
                        } else if ch.is_ascii_lowercase() {
                            ch.to_ascii_uppercase()
                        } else {
                            ch
                        }
                    })
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("/");
        let side = if parts[1] == "w" { "b" } else { "w" };
        format!("{mirrored_board} {side} - - 0 1")
    }

    #[test]
    fn startpos_is_symmetric() {
        assert_eq!(build_pst(&MG_PAWN, &EG_PAWN, MATERIAL[0])[0], PST[0][0]);
        let pos = Position::startpos();
        assert_eq!(PestoEvaluator::evaluate_white_raw(&pos), 0);
        assert_eq!(PestoEvaluator.evaluate(&pos), TEMPO_BONUS);
    }

    #[test]
    fn color_mirror_preserves_side_to_move_evaluation() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/3Q4/8/8/4P3/4K3 w - - 0 1",
        ];
        for fen in fens {
            let p1 = Position::from_fen(fen).unwrap();
            let p2 = Position::from_fen(&mirror_fen(fen)).unwrap();
            assert_eq!(PestoEvaluator.evaluate(&p1), PestoEvaluator.evaluate(&p2));
        }
    }

    #[test]
    fn material_advantage_scores_strongly_positive() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1").unwrap();
        assert!(PestoEvaluator.evaluate(&pos) > 800);
    }
}
