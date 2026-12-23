//! Core primitive chess types: `Color`, `Piece`, `Square`, `File`, `Rank`, and `CastlingRights`.
//!
//! All types are small `Copy` values with compact `u8` representations so board tables and moves
//! stay cache-friendly and zero-allocation.

use std::fmt;

use crate::ChessError;
use crate::board::bitboard::Bitboard;

/// Side to move or piece owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    /// Both colors in index order.
    pub const ALL: [Self; 2] = [Self::White, Self::Black];

    /// Returns the opposite side.
    #[inline]
    #[must_use]
    pub const fn flip(self) -> Self {
        match self {
            Self::White => Self::Black,
            Self::Black => Self::White,
        }
    }

    /// Array index (`0` for White, `1` for Black).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Chess piece kind (without color).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl Piece {
    /// All six piece kinds in index order.
    pub const ALL: [Self; 6] = [
        Self::Pawn,
        Self::Knight,
        Self::Bishop,
        Self::Rook,
        Self::Queen,
        Self::King,
    ];

    /// Promotion targets in encoding order (`0..=3`).
    pub const PROMOTIONS: [Self; 4] = [Self::Knight, Self::Bishop, Self::Rook, Self::Queen];

    /// Array index (`0..=5`).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Parses a FEN piece letter into `(Color, Piece)`.
    #[must_use]
    pub const fn from_fen_char(ch: char) -> Option<(Color, Self)> {
        match ch {
            'P' => Some((Color::White, Self::Pawn)),
            'N' => Some((Color::White, Self::Knight)),
            'B' => Some((Color::White, Self::Bishop)),
            'R' => Some((Color::White, Self::Rook)),
            'Q' => Some((Color::White, Self::Queen)),
            'K' => Some((Color::White, Self::King)),
            'p' => Some((Color::Black, Self::Pawn)),
            'n' => Some((Color::Black, Self::Knight)),
            'b' => Some((Color::Black, Self::Bishop)),
            'r' => Some((Color::Black, Self::Rook)),
            'q' => Some((Color::Black, Self::Queen)),
            'k' => Some((Color::Black, Self::King)),
            _ => None,
        }
    }

    /// Returns the FEN character for this piece and color.
    #[must_use]
    pub const fn to_fen_char(self, color: Color) -> char {
        match (color, self) {
            (Color::White, Self::Pawn) => 'P',
            (Color::White, Self::Knight) => 'N',
            (Color::White, Self::Bishop) => 'B',
            (Color::White, Self::Rook) => 'R',
            (Color::White, Self::Queen) => 'Q',
            (Color::White, Self::King) => 'K',
            (Color::Black, Self::Pawn) => 'p',
            (Color::Black, Self::Knight) => 'n',
            (Color::Black, Self::Bishop) => 'b',
            (Color::Black, Self::Rook) => 'r',
            (Color::Black, Self::Queen) => 'q',
            (Color::Black, Self::King) => 'k',
        }
    }

    /// Lowercase UCI promotion character (`n`, `b`, `r`, `q`).
    #[must_use]
    pub const fn uci_promo_char(self) -> Option<char> {
        match self {
            Self::Knight => Some('n'),
            Self::Bishop => Some('b'),
            Self::Rook => Some('r'),
            Self::Queen => Some('q'),
            Self::Pawn | Self::King => None,
        }
    }
}

/// Board square (`0..64`, LERF mapping: `A1 = 0`, `B1 = 1`, ..., `H8 = 63`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Square(u8);

impl Square {
    pub const A1: Self = Self(0);
    pub const B1: Self = Self(1);
    pub const C1: Self = Self(2);
    pub const D1: Self = Self(3);
    pub const E1: Self = Self(4);
    pub const F1: Self = Self(5);
    pub const G1: Self = Self(6);
    pub const H1: Self = Self(7);
    pub const A2: Self = Self(8);
    pub const B2: Self = Self(9);
    pub const C2: Self = Self(10);
    pub const D2: Self = Self(11);
    pub const E2: Self = Self(12);
    pub const F2: Self = Self(13);
    pub const G2: Self = Self(14);
    pub const H2: Self = Self(15);
    pub const A3: Self = Self(16);
    pub const B3: Self = Self(17);
    pub const C3: Self = Self(18);
    pub const D3: Self = Self(19);
    pub const E3: Self = Self(20);
    pub const F3: Self = Self(21);
    pub const G3: Self = Self(22);
    pub const H3: Self = Self(23);
    pub const A4: Self = Self(24);
    pub const B4: Self = Self(25);
    pub const C4: Self = Self(26);
    pub const D4: Self = Self(27);
    pub const E4: Self = Self(28);
    pub const F4: Self = Self(29);
    pub const G4: Self = Self(30);
    pub const H4: Self = Self(31);
    pub const A5: Self = Self(32);
    pub const B5: Self = Self(33);
    pub const C5: Self = Self(34);
    pub const D5: Self = Self(35);
    pub const E5: Self = Self(36);
    pub const F5: Self = Self(37);
    pub const G5: Self = Self(38);
    pub const H5: Self = Self(39);
    pub const A6: Self = Self(40);
    pub const B6: Self = Self(41);
    pub const C6: Self = Self(42);
    pub const D6: Self = Self(43);
    pub const E6: Self = Self(44);
    pub const F6: Self = Self(45);
    pub const G6: Self = Self(46);
    pub const H6: Self = Self(47);
    pub const A7: Self = Self(48);
    pub const B7: Self = Self(49);
    pub const C7: Self = Self(50);
    pub const D7: Self = Self(51);
    pub const E7: Self = Self(52);
    pub const F7: Self = Self(53);
    pub const G7: Self = Self(54);
    pub const H7: Self = Self(55);
    pub const A8: Self = Self(56);
    pub const B8: Self = Self(57);
    pub const C8: Self = Self(58);
    pub const D8: Self = Self(59);
    pub const E8: Self = Self(60);
    pub const F8: Self = Self(61);
    pub const G8: Self = Self(62);
    pub const H8: Self = Self(63);

    /// Creates a square from raw index `0..64`.
    #[inline]
    #[must_use]
    pub const fn new(idx: u8) -> Self {
        debug_assert!(idx < 64);
        Self(idx)
    }

    /// Creates a square from checked index `0..64`.
    #[inline]
    #[must_use]
    pub const fn from_u8(idx: u8) -> Option<Self> {
        if idx < 64 { Some(Self(idx)) } else { None }
    }

    /// Creates a square from file (`0..8`, A..H) and rank (`0..8`, 1..8).
    #[inline]
    #[must_use]
    pub const fn from_file_rank(file: u8, rank: u8) -> Self {
        debug_assert!(file < 8 && rank < 8);
        Self(rank * 8 + file)
    }

    /// Raw square index `0..64`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Raw square index as `u8`.
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }

    /// File index `0..8` (`0` = A, `7` = H).
    #[inline]
    #[must_use]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    /// Rank index `0..8` (`0` = rank 1, `7` = rank 8).
    #[inline]
    #[must_use]
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    /// Mirrors the square vertically across the board (`A1 <-> A8`).
    #[inline]
    #[must_use]
    pub const fn flip_rank(self) -> Self {
        Self(self.0 ^ 56)
    }

    /// Returns a bitboard with only this square set.
    #[inline]
    #[must_use]
    pub const fn bitboard(self) -> Bitboard {
        Bitboard(1u64 << self.0)
    }

    /// Parses algebraic square notation such as `"e4"`.
    pub fn from_algebraic(s: &str) -> Result<Self, ChessError> {
        let bytes = s.as_bytes();
        if bytes.len() != 2 {
            return Err(ChessError::InvalidFen(format!("invalid square '{s}'")));
        }
        let file = bytes[0];
        let rank = bytes[1];
        if !(b'a'..=b'h').contains(&file) || !(b'1'..=b'8').contains(&rank) {
            return Err(ChessError::InvalidFen(format!("invalid square '{s}'")));
        }
        Ok(Self::from_file_rank(file - b'a', rank - b'1'))
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let file = (b'a' + self.file()) as char;
        let rank = (b'1' + self.rank()) as char;
        write!(f, "{file}{rank}")
    }
}

/// 4-bit castling availability mask (`WK = 1`, `WQ = 2`, `BK = 4`, `BQ = 8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CastlingRights(u8);

impl CastlingRights {
    pub const NONE: Self = Self(0);
    pub const WK: u8 = 0b0001;
    pub const WQ: u8 = 0b0010;
    pub const BK: u8 = 0b0100;
    pub const BQ: u8 = 0b1000;
    pub const ALL: Self = Self(0b1111);

    /// Per-square mask ANDed into castling rights whenever a piece leaves or enters a square.
    pub const SQUARE_MASK: [u8; 64] = {
        let mut mask = [0b1111u8; 64];
        mask[Square::A1.0 as usize] &= !Self::WQ;
        mask[Square::E1.0 as usize] &= !(Self::WK | Self::WQ);
        mask[Square::H1.0 as usize] &= !Self::WK;
        mask[Square::A8.0 as usize] &= !Self::BQ;
        mask[Square::E8.0 as usize] &= !(Self::BK | Self::BQ);
        mask[Square::H8.0 as usize] &= !Self::BK;
        mask
    };

    /// Creates castling rights from a raw 4-bit mask.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & 0b1111)
    }

    /// Raw 4-bit value (`0..16`), used for Zobrist indexing.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Checks whether a specific castling bit is set.
    #[inline]
    #[must_use]
    pub const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    /// Clears castling rights affected by a move from `from` to `to`.
    #[inline]
    #[must_use]
    pub const fn update(self, from: Square, to: Square) -> Self {
        Self(self.0 & Self::SQUARE_MASK[from.0 as usize] & Self::SQUARE_MASK[to.0 as usize])
    }
}

impl fmt::Display for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 0 {
            return f.write_str("-");
        }
        if self.has(Self::WK) {
            f.write_str("K")?;
        }
        if self.has(Self::WQ) {
            f.write_str("Q")?;
        }
        if self.has(Self::BK) {
            f.write_str("k")?;
        }
        if self.has(Self::BQ) {
            f.write_str("q")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_flip_and_index() {
        assert_eq!(Color::White.flip(), Color::Black);
        assert_eq!(Color::Black.flip(), Color::White);
        assert_eq!(Color::White.index(), 0);
        assert_eq!(Color::Black.index(), 1);
    }

    #[test]
    fn piece_fen_and_promo_chars() {
        for color in Color::ALL {
            for piece in Piece::ALL {
                let ch = piece.to_fen_char(color);
                assert_eq!(Piece::from_fen_char(ch), Some((color, piece)));
            }
        }
        assert_eq!(Piece::from_fen_char('x'), None);
        assert_eq!(Piece::Queen.uci_promo_char(), Some('q'));
        assert_eq!(Piece::Rook.uci_promo_char(), Some('r'));
        assert_eq!(Piece::Bishop.uci_promo_char(), Some('b'));
        assert_eq!(Piece::Knight.uci_promo_char(), Some('n'));
        assert_eq!(Piece::Pawn.uci_promo_char(), None);
        assert_eq!(Piece::King.uci_promo_char(), None);
    }

    #[test]
    fn square_round_trip_and_flip() {
        for idx in 0..64u8 {
            let sq = Square::from_u8(idx).expect("valid square");
            let text = sq.to_string();
            assert_eq!(Square::from_algebraic(&text).unwrap(), sq);
            assert_eq!(sq.flip_rank().flip_rank(), sq);
            assert_eq!(sq.flip_rank().file(), sq.file());
            assert_eq!(sq.flip_rank().rank(), 7 - sq.rank());
        }
        assert_eq!(Square::from_u8(64), None);
        assert!(Square::from_algebraic("i1").is_err());
        assert!(Square::from_algebraic("a9").is_err());
        assert!(Square::from_algebraic("e44").is_err());
    }

    #[test]
    fn castling_rights_updates_and_display() {
        assert_eq!(CastlingRights::ALL.to_string(), "KQkq");
        assert_eq!(CastlingRights::NONE.to_string(), "-");
        let after_wk_move = CastlingRights::ALL.update(Square::E1, Square::F1);
        assert_eq!(after_wk_move.to_string(), "kq");
        let after_rook_cap = after_wk_move.update(Square::A1, Square::H8);
        assert_eq!(after_rook_cap.to_string(), "q");
    }
}
