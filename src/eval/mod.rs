//! Static position evaluation framework and packed tapered `(middlegame, endgame)` scores.
//!
//! `Score` packs `(mg: i16, eg: i16)` into a single `i32` using SWAR encoding so middlegame and
//! endgame terms add/subtract in one integer instruction before interpolating by game phase.

pub mod hce;
pub mod hce_tables;
pub mod nnue;
pub mod nnue_train;
pub mod pawn_table;
pub mod pesto;
pub mod texel;

use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use crate::board::Position;
use crate::board::types::Piece;

/// Maximum game phase (`4*N + 4*B + 4*R*2 + 2*Q*4 = 24`).
pub const MAX_PHASE: i32 = 24;

/// Phase contribution per piece kind (`[P, N, B, R, Q, K]`).
pub const PIECE_PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];

/// SWAR-packed middlegame and endgame evaluation score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Score(pub i32);

impl Score {
    /// Zero score.
    pub const ZERO: Self = Self(0);

    /// Packs `(mg, eg)` into a single `i32`.
    #[inline]
    #[must_use]
    pub const fn new(mg: i16, eg: i16) -> Self {
        Self(((eg as i32) << 16).wrapping_add(mg as i32))
    }

    /// Unpacks the middlegame component.
    #[inline]
    #[must_use]
    pub const fn mg(self) -> i16 {
        self.0 as i16
    }

    /// Unpacks the endgame component (compensating for lower-half sign extension).
    #[inline]
    #[must_use]
    pub const fn eg(self) -> i16 {
        (self.0.wrapping_add(0x8000) >> 16) as i16
    }

    /// Linearly interpolates between middlegame (`phase == MAX_PHASE`) and endgame (`phase == 0`).
    #[inline]
    #[must_use]
    pub const fn taper(self, phase: i32) -> i32 {
        let clamped = if phase > MAX_PHASE {
            MAX_PHASE
        } else if phase < 0 {
            0
        } else {
            phase
        };
        let mg = self.mg() as i32;
        let eg = self.eg() as i32;
        (mg * clamped + eg * (MAX_PHASE - clamped)) / MAX_PHASE
    }
}

impl Add for Score {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(self.0.wrapping_add(rhs.0))
    }
}

impl AddAssign for Score {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = self.0.wrapping_add(rhs.0);
    }
}

impl Sub for Score {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0.wrapping_sub(rhs.0))
    }
}

impl SubAssign for Score {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = self.0.wrapping_sub(rhs.0);
    }
}

impl Neg for Score {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self(self.0.wrapping_neg())
    }
}

impl Mul<i32> for Score {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: i32) -> Self {
        Self::new(
            (self.mg() as i32 * rhs) as i16,
            (self.eg() as i32 * rhs) as i16,
        )
    }
}

/// Computes the total tapered game phase (`0..=MAX_PHASE`) for `pos`.
#[inline]
#[must_use]
pub fn game_phase(pos: &Position) -> i32 {
    let mut phase = 0i32;
    for piece in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
        phase += pos.kind_bb(piece).count() as i32 * PIECE_PHASE[piece.index()];
    }
    phase.min(MAX_PHASE)
}

/// Common interface implemented by all static evaluators (PeSTO, tapered HCE, NNUE).
pub trait Evaluator: Send + Sync {
    /// Returns the static evaluation of `pos` in centipawns from the side-to-move's perspective.
    fn evaluate(&self, pos: &Position) -> i32;

    /// Returns the underlying `NnueNetwork` when this evaluator supports incremental accumulator
    /// updates inside alpha-beta search.
    #[inline]
    fn as_nnue(&self) -> Option<&crate::eval::nnue::NnueNetwork> {
        None
    }

    /// Returns the optional Small NNUE network (`HL = 128`) and centipawn routing threshold when
    /// Dual-Net evaluation is enabled.
    #[inline]
    fn as_small_nnue(&self) -> Option<(&crate::eval::nnue::SmallNnueNetwork, i32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_score_arithmetic_and_taper() {
        let a = Score::new(120, -45);
        let b = Score::new(-30, 80);
        let sum = a + b;
        assert_eq!(sum.mg(), 90);
        assert_eq!(sum.eg(), 35);
        let diff = a - b;
        assert_eq!(diff.mg(), 150);
        assert_eq!(diff.eg(), -125);
        let neg = -a;
        assert_eq!(neg.mg(), -120);
        assert_eq!(neg.eg(), 45);
        let scaled = a * 2;
        assert_eq!(scaled.mg(), 240);
        assert_eq!(scaled.eg(), -90);

        let mut acc = Score::ZERO;
        acc += a;
        acc -= b;
        assert_eq!(acc, diff);

        assert_eq!(a.taper(MAX_PHASE), 120);
        assert_eq!(a.taper(0), -45);
        assert_eq!(a.taper(MAX_PHASE / 2), (120 - 45) / 2);
        assert_eq!(a.taper(99), 120);
        assert_eq!(a.taper(-5), -45);
    }

    #[test]
    fn startpos_has_full_phase() {
        let pos = Position::startpos();
        assert_eq!(game_phase(&pos), MAX_PHASE);
    }
}
