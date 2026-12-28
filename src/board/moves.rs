//! Compact 16-bit move encoding and stack-allocated `MoveList`.
//!
//! Layout of `Move(u16)`:
//! - bits `0..6`: source square (`0..64`)
//! - bits `6..12`: destination square (`0..64`)
//! - bits `12..16`: move flags (quiet, double push, castle, capture, en passant, promotions)

use std::fmt;

use crate::board::types::{Piece, Square};

/// Maximum number of legal moves in any reachable chess position is 218; 256 leaves ample margin.
pub const MAX_MOVES: usize = 256;

/// 4-bit move flag constants.
pub mod flag {
    pub const QUIET: u16 = 0;
    pub const DOUBLE_PUSH: u16 = 1;
    pub const KING_CASTLE: u16 = 2;
    pub const QUEEN_CASTLE: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EN_PASSANT: u16 = 5;
    pub const PROMO_KNIGHT: u16 = 8;
    pub const PROMO_BISHOP: u16 = 9;
    pub const PROMO_ROOK: u16 = 10;
    pub const PROMO_QUEEN: u16 = 11;
    pub const PROMO_CAP_KNIGHT: u16 = 12;
    pub const PROMO_CAP_BISHOP: u16 = 13;
    pub const PROMO_CAP_ROOK: u16 = 14;
    pub const PROMO_CAP_QUEEN: u16 = 15;
}

/// A compact 16-bit chess move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Move(u16);

impl Move {
    /// Sentinel empty/null move (`from == A1`, `to == A1`, `flag == 0`).
    pub const NONE: Self = Self(0);

    /// Encodes a move from source square, destination square, and 4-bit flag.
    #[inline]
    #[must_use]
    pub const fn new(from: Square, to: Square, flags: u16) -> Self {
        Self((from.raw() as u16) | ((to.raw() as u16) << 6) | (flags << 12))
    }

    /// Creates a move from raw 16-bit storage (used by the transposition table).
    #[inline]
    #[must_use]
    pub const fn from_raw(raw: u16) -> Self {
        Self(raw)
    }

    /// Raw 16-bit encoding.
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// True if this is the sentinel `Move::NONE`.
    #[inline]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    /// Source square.
    #[inline]
    #[must_use]
    pub const fn from(self) -> Square {
        Square::new((self.0 & 0x3F) as u8)
    }

    /// Destination square.
    #[inline]
    #[must_use]
    pub const fn to(self) -> Square {
        Square::new(((self.0 >> 6) & 0x3F) as u8)
    }

    /// 4-bit flag field.
    #[inline]
    #[must_use]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }

    /// True for normal captures, en passant captures, and promotion-captures.
    #[inline]
    #[must_use]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 0b0100) != 0
    }

    /// True for any promotion (quiet or capture).
    #[inline]
    #[must_use]
    pub const fn is_promotion(self) -> bool {
        (self.flags() & 0b1000) != 0
    }

    /// True for double pawn pushes.
    #[inline]
    #[must_use]
    pub const fn is_double_push(self) -> bool {
        self.flags() == flag::DOUBLE_PUSH
    }

    /// True for en passant captures.
    #[inline]
    #[must_use]
    pub const fn is_en_passant(self) -> bool {
        self.flags() == flag::EN_PASSANT
    }

    /// True for kingside or queenside castling.
    #[inline]
    #[must_use]
    pub const fn is_castle(self) -> bool {
        let f = self.flags();
        f == flag::KING_CASTLE || f == flag::QUEEN_CASTLE
    }

    /// Promoted piece if this move is a promotion.
    #[inline]
    #[must_use]
    pub const fn promotion(self) -> Option<Piece> {
        if !self.is_promotion() {
            return None;
        }
        Some(match self.flags() & 0b11 {
            0 => Piece::Knight,
            1 => Piece::Bishop,
            2 => Piece::Rook,
            _ => Piece::Queen,
        })
    }

    /// Formats the move in UCI long algebraic notation (e.g. `"e2e4"`, `"e7e8q"`).
    #[must_use]
    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        match self.promotion().and_then(Piece::uci_promo_char) {
            Some(p) => format!("{}{}{p}", self.from(), self.to()),
            None => format!("{}{}", self.from(), self.to()),
        }
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uci())
    }
}

/// Zero-allocation stack buffer holding moves generated for a single position.
#[derive(Debug, Clone)]
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl Default for MoveList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    /// Creates an empty move list on the stack.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            moves: [Move::NONE; MAX_MOVES],
            len: 0,
        }
    }

    /// Appends a move to the list.
    #[inline]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < MAX_MOVES);
        self.moves[self.len] = mv;
        self.len += 1;
    }

    /// Number of stored moves.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// True if no moves are stored.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Clears the list in O(1).
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Truncates the list to `new_len` moves (clamped to current length).
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    /// Returns the populated slice of moves.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    /// Returns a mutable slice of the populated moves.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }

    /// Iterates over stored moves by value.
    #[inline]
    pub fn iter(&self) -> std::iter::Copied<std::slice::Iter<'_, Move>> {
        self.as_slice().iter().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_encoding_and_flags() {
        assert!(Move::NONE.is_none());
        assert_eq!(Move::NONE.to_uci(), "0000");

        let quiet = Move::new(Square::E1, Square::E1.flip_rank(), flag::QUIET);
        assert_eq!(quiet.from(), Square::E1);
        assert_eq!(quiet.to(), Square::E8);
        assert!(!quiet.is_capture());
        assert!(!quiet.is_promotion());
        assert!(!quiet.is_double_push());
        assert!(!quiet.is_castle());
        assert_eq!(quiet.promotion(), None);
        assert_eq!(Move::from_raw(quiet.raw()), quiet);

        let dbl = Move::new(Square::E2, Square::E4, flag::DOUBLE_PUSH);
        assert!(dbl.is_double_push());
        assert!(!dbl.is_castle());

        let ep = Move::new(
            Square::from_file_rank(4, 4),
            Square::from_file_rank(3, 5),
            flag::EN_PASSANT,
        );
        assert!(ep.is_capture());
        assert!(ep.is_en_passant());

        let castle_k = Move::new(Square::E1, Square::G1, flag::KING_CASTLE);
        let castle_q = Move::new(Square::E1, Square::C1, flag::QUEEN_CASTLE);
        assert!(castle_k.is_castle());
        assert!(castle_q.is_castle());
        assert!(!castle_k.is_capture());

        let promo_n = Move::new(Square::E7, Square::E8, flag::PROMO_KNIGHT);
        let promo_b = Move::new(Square::E7, Square::E8, flag::PROMO_BISHOP);
        let promo_r = Move::new(Square::E7, Square::E8, flag::PROMO_ROOK);
        let promo_q = Move::new(Square::E7, Square::E8, flag::PROMO_QUEEN);
        assert_eq!(promo_n.promotion(), Some(Piece::Knight));
        assert_eq!(promo_b.promotion(), Some(Piece::Bishop));
        assert_eq!(promo_r.promotion(), Some(Piece::Rook));
        assert_eq!(promo_q.promotion(), Some(Piece::Queen));

        let promo = Move::new(
            Square::from_file_rank(4, 6),
            Square::from_file_rank(3, 7),
            flag::PROMO_CAP_QUEEN,
        );
        assert!(promo.is_capture());
        assert!(promo.is_promotion());
        assert_eq!(promo.promotion(), Some(Piece::Queen));
        assert_eq!(promo.to_string(), "e7d8q");
    }

    #[test]
    fn move_list_basic_ops() {
        let mut list = MoveList::default();
        assert!(list.is_empty());
        let m1 = Move::new(Square::A1, Square::A2, flag::QUIET);
        let m2 = Move::new(Square::B1, Square::C3, flag::QUIET);
        list.push(m1);
        list.push(m2);
        assert_eq!(list.len(), 2);
        assert_eq!(list.as_slice(), &[m1, m2]);
        list.as_mut_slice().swap(0, 1);
        assert_eq!(list.iter().collect::<Vec<_>>(), vec![m2, m1]);
        list.clear();
        assert!(list.is_empty());
    }
}
