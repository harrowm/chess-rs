//! 64-bit bitboard representation and fast bitwise set operations.
//!
//! Bit `i` corresponds to `Square::new(i)` (bit 0 = A1, bit 7 = H1, bit 63 = H8).

use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::board::types::Square;

/// A set of board squares encoded as a 64-bit integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Bitboard(pub u64);

impl Bitboard {
    pub const EMPTY: Self = Self(0);
    pub const FULL: Self = Self(u64::MAX);

    pub const FILE_A: Self = Self(0x0101_0101_0101_0101);
    pub const FILE_B: Self = Self(0x0202_0202_0202_0202);
    pub const FILE_C: Self = Self(0x0404_0404_0404_0404);
    pub const FILE_D: Self = Self(0x0808_0808_0808_0808);
    pub const FILE_E: Self = Self(0x1010_1010_1010_1010);
    pub const FILE_F: Self = Self(0x2020_2020_2020_2020);
    pub const FILE_G: Self = Self(0x4040_4040_4040_4040);
    pub const FILE_H: Self = Self(0x8080_8080_8080_8080);

    pub const NOT_FILE_A: Self = Self(!Self::FILE_A.0);
    pub const NOT_FILE_H: Self = Self(!Self::FILE_H.0);
    pub const NOT_FILE_AB: Self = Self(!(Self::FILE_A.0 | Self::FILE_B.0));
    pub const NOT_FILE_GH: Self = Self(!(Self::FILE_G.0 | Self::FILE_H.0));

    pub const RANK_1: Self = Self(0x0000_0000_0000_00FF);
    pub const RANK_2: Self = Self(0x0000_0000_0000_FF00);
    pub const RANK_3: Self = Self(0x0000_0000_00FF_0000);
    pub const RANK_4: Self = Self(0x0000_0000_FF00_0000);
    pub const RANK_5: Self = Self(0x0000_00FF_0000_0000);
    pub const RANK_6: Self = Self(0x0000_FF00_0000_0000);
    pub const RANK_7: Self = Self(0x00FF_0000_0000_0000);
    pub const RANK_8: Self = Self(0xFF00_0000_0000_0000);

    /// File masks indexed by file `0..8`.
    pub const FILES: [Self; 8] = [
        Self::FILE_A,
        Self::FILE_B,
        Self::FILE_C,
        Self::FILE_D,
        Self::FILE_E,
        Self::FILE_F,
        Self::FILE_G,
        Self::FILE_H,
    ];

    /// Rank masks indexed by rank `0..8`.
    pub const RANKS: [Self; 8] = [
        Self::RANK_1,
        Self::RANK_2,
        Self::RANK_3,
        Self::RANK_4,
        Self::RANK_5,
        Self::RANK_6,
        Self::RANK_7,
        Self::RANK_8,
    ];

    /// Number of occupied squares.
    #[inline]
    #[must_use]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// True when no bits are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True when at least one bit is set.
    #[inline]
    #[must_use]
    pub const fn is_non_empty(self) -> bool {
        self.0 != 0
    }

    /// True when `sq` is set in this bitboard.
    #[inline]
    #[must_use]
    pub const fn contains(self, sq: Square) -> bool {
        (self.0 & (1u64 << sq.raw())) != 0
    }

    /// Sets `sq` in place.
    #[inline]
    pub fn set(&mut self, sq: Square) {
        self.0 |= 1u64 << sq.raw();
    }

    /// Clears `sq` in place.
    #[inline]
    pub fn clear(&mut self, sq: Square) {
        self.0 &= !(1u64 << sq.raw());
    }

    /// Toggles `sq` in place.
    #[inline]
    pub fn toggle(&mut self, sq: Square) {
        self.0 ^= 1u64 << sq.raw();
    }

    /// Lowest set square, or `None` if empty.
    #[inline]
    #[must_use]
    pub const fn lsb(self) -> Option<Square> {
        if self.0 == 0 {
            None
        } else {
            Some(Square::new(self.0.trailing_zeros() as u8))
        }
    }

    /// Removes and returns the lowest set square.
    #[inline]
    pub fn pop_lsb(&mut self) -> Option<Square> {
        let sq = self.lsb()?;
        self.0 &= self.0 - 1;
        Some(sq)
    }

    /// Shifts all bits one rank north (towards rank 8).
    #[inline]
    #[must_use]
    pub const fn north(self) -> Self {
        Self(self.0 << 8)
    }

    /// Shifts all bits one rank south (towards rank 1).
    #[inline]
    #[must_use]
    pub const fn south(self) -> Self {
        Self(self.0 >> 8)
    }

    /// Shifts all bits one file east without wrapping across the H/A edge.
    #[inline]
    #[must_use]
    pub const fn east(self) -> Self {
        Self((self.0 & Self::NOT_FILE_H.0) << 1)
    }

    /// Shifts all bits one file west without wrapping across the A/H edge.
    #[inline]
    #[must_use]
    pub const fn west(self) -> Self {
        Self((self.0 & Self::NOT_FILE_A.0) >> 1)
    }

    /// Shifts north-east without wrapping.
    #[inline]
    #[must_use]
    pub const fn north_east(self) -> Self {
        Self((self.0 & Self::NOT_FILE_H.0) << 9)
    }

    /// Shifts north-west without wrapping.
    #[inline]
    #[must_use]
    pub const fn north_west(self) -> Self {
        Self((self.0 & Self::NOT_FILE_A.0) << 7)
    }

    /// Shifts south-east without wrapping.
    #[inline]
    #[must_use]
    pub const fn south_east(self) -> Self {
        Self((self.0 & Self::NOT_FILE_H.0) >> 7)
    }

    /// Shifts south-west without wrapping.
    #[inline]
    #[must_use]
    pub const fn south_west(self) -> Self {
        Self((self.0 & Self::NOT_FILE_A.0) >> 9)
    }
}

impl Iterator for Bitboard {
    type Item = Square;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.pop_lsb()
    }
}

impl BitOr for Bitboard {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Bitboard {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for Bitboard {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for Bitboard {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for Bitboard {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for Bitboard {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for Bitboard {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self(!self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_manipulation_and_iteration() {
        let mut bb = Bitboard::EMPTY;
        assert!(bb.is_empty());
        assert!(!bb.is_non_empty());
        assert_eq!(bb.lsb(), None);

        bb.set(Square::A1);
        bb.set(Square::E4);
        bb.set(Square::H8);
        assert_eq!(bb.count(), 3);
        assert!(bb.contains(Square::E4));
        bb.clear(Square::E4);
        assert!(!bb.contains(Square::E4));
        bb.toggle(Square::E4);
        assert!(bb.contains(Square::E4));

        let squares: Vec<Square> = bb.collect();
        assert_eq!(squares, vec![Square::A1, Square::E4, Square::H8]);
    }

    #[test]
    fn directional_shifts_do_not_wrap() {
        assert_eq!(Square::A1.bitboard().west(), Bitboard::EMPTY);
        assert_eq!(Square::H1.bitboard().east(), Bitboard::EMPTY);
        assert_eq!(Square::A1.bitboard().north_west(), Bitboard::EMPTY);
        assert_eq!(Square::H1.bitboard().north_east(), Bitboard::EMPTY);
        assert_eq!(Square::A8.bitboard().south_west(), Bitboard::EMPTY);
        assert_eq!(Square::H8.bitboard().south_east(), Bitboard::EMPTY);
        assert_eq!(Square::E4.bitboard().north().south(), Square::E4.bitboard());
        assert_eq!(
            Square::E4.bitboard().north_east().south_west(),
            Square::E4.bitboard()
        );
        assert_eq!(
            Square::E4.bitboard().north_west().south_east(),
            Square::E4.bitboard()
        );
        assert_eq!(Square::E4.bitboard().east().west(), Square::E4.bitboard());
    }

    #[test]
    fn bitwise_operators() {
        let mut a = Square::A1.bitboard() | Square::B1.bitboard();
        a &= Square::B1.bitboard();
        assert_eq!(a, Square::B1.bitboard());
        a |= Square::C1.bitboard();
        a ^= Square::B1.bitboard();
        assert_eq!(a, Square::C1.bitboard());
        assert_eq!((!Bitboard::EMPTY) & Bitboard::RANK_1, Bitboard::RANK_1);
    }
}
