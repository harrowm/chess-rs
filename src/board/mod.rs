//! Core chess board state (`Position`), incremental Zobrist hashing, make/unmake, and Perft.
//!
//! `Position` combines piece-centric bitboards with a 64-entry mailbox for O(1) piece queries,
//! incrementally maintains 64-bit full and pawn Zobrist hashes, and stores irreversible state in
//! a stack-allocated `Undo` record returned by `make_move`.

pub mod attacks;
pub mod bitboard;
pub mod fen;
pub mod movegen;
pub mod moves;
pub mod types;
pub mod zobrist;

use std::fmt;

use crate::ChessError;
use crate::board::attacks::{
    between, bishop_attacks, bishop_empty_rays, king_attacks, knight_attacks, pawn_attacks,
    rook_attacks, rook_empty_rays,
};
use crate::board::bitboard::Bitboard;
use crate::board::fen::STARTPOS_FEN;
use crate::board::moves::{Move, MoveList, flag};
use crate::board::types::{CastlingRights, Color, Piece, Square};
use crate::board::zobrist::{castling_key, ep_key, piece_key, side_key};

/// Irreversible board state saved on the stack by `Position::make_move`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Undo {
    captured: Option<Piece>,
    castling: CastlingRights,
    ep_square: Option<Square>,
    ep_hashed: bool,
    halfmove_clock: u16,
    hash: u64,
    pawn_hash: u64,
    non_pawn_hash: [u64; 2],
    minor_hash: u64,
    major_hash: u64,
    checkers: Bitboard,
}

/// Irreversible state saved by `Position::make_null_move` (used by Null Move Pruning).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NullUndo {
    ep_square: Option<Square>,
    ep_hashed: bool,
    halfmove_clock: u16,
    hash: u64,
    checkers: Bitboard,
}

/// Precomputed per-node check squares and discovered-check blockers against the opponent king.
#[derive(Debug, Clone, Copy)]
pub struct CheckInfo {
    enemy_ksq: Square,
    check_sq: [Bitboard; 6],
    dc_candidates: Bitboard,
}

/// Complete mutable chess position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Position {
    pieces: [Bitboard; 6],
    colors: [Bitboard; 2],
    mailbox: [Option<(Color, Piece)>; 64],
    pub(crate) side: Color,
    pub(crate) castling: CastlingRights,
    pub(crate) ep_square: Option<Square>,
    ep_hashed: bool,
    pub(crate) halfmove_clock: u16,
    pub(crate) fullmove_number: u16,
    hash: u64,
    pawn_hash: u64,
    non_pawn_hash: [u64; 2],
    minor_hash: u64,
    major_hash: u64,
    pub(crate) checkers: Bitboard,
}

impl Default for Position {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Position {
    /// Creates an empty board (internal helper for FEN parsing).
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self {
            pieces: [Bitboard::EMPTY; 6],
            colors: [Bitboard::EMPTY; 2],
            mailbox: [None; 64],
            side: Color::White,
            castling: CastlingRights::NONE,
            ep_square: None,
            ep_hashed: false,
            halfmove_clock: 0,
            fullmove_number: 1,
            hash: 0,
            pawn_hash: 0,
            non_pawn_hash: [0; 2],
            minor_hash: 0,
            major_hash: 0,
            checkers: Bitboard::EMPTY,
        }
    }

    /// Standard chess starting position.
    #[must_use]
    pub fn startpos() -> Self {
        Self::from_fen(STARTPOS_FEN).expect("STARTPOS_FEN is always valid")
    }

    /// Side to move.
    #[inline]
    #[must_use]
    pub const fn side_to_move(&self) -> Color {
        self.side
    }

    /// Current castling rights.
    #[inline]
    #[must_use]
    pub const fn castling_rights(&self) -> CastlingRights {
        self.castling
    }

    /// Current en passant target square, if any.
    #[inline]
    #[must_use]
    pub const fn ep_square(&self) -> Option<Square> {
        self.ep_square
    }

    /// Halfmove clock for the 50-move draw rule.
    #[inline]
    #[must_use]
    pub const fn halfmove_clock(&self) -> u16 {
        self.halfmove_clock
    }

    /// Fullmove counter (starts at 1, increments after Black moves).
    #[inline]
    #[must_use]
    pub const fn fullmove_number(&self) -> u16 {
        self.fullmove_number
    }

    /// Incrementally maintained 64-bit Zobrist hash.
    #[inline]
    #[must_use]
    pub const fn hash(&self) -> u64 {
        self.hash
    }

    /// Incrementally maintained 64-bit pawn-only Zobrist hash.
    #[inline]
    #[must_use]
    pub const fn pawn_hash(&self) -> u64 {
        self.pawn_hash
    }

    /// Incrementally maintained 64-bit non-pawn Zobrist hash for `color` (knights, bishops,
    /// rooks, queens, and king), used by multi-factor static-eval correction history.
    #[inline]
    #[must_use]
    pub const fn non_pawn_hash(&self, color: Color) -> u64 {
        self.non_pawn_hash[color.index()]
    }

    /// Incrementally maintained 64-bit minor-piece Zobrist hash (knights, bishops, and kings).
    #[inline]
    #[must_use]
    pub const fn minor_hash(&self) -> u64 {
        self.minor_hash
    }

    /// Incrementally maintained 64-bit major-piece Zobrist hash (rooks, queens, and kings).
    #[inline]
    #[must_use]
    pub const fn major_hash(&self) -> u64 {
        self.major_hash
    }

    /// Bitboard of enemy pieces currently giving check to the side to move.
    #[inline]
    #[must_use]
    pub const fn checkers(&self) -> Bitboard {
        self.checkers
    }

    /// True if the side to move is currently in check.
    #[inline]
    #[must_use]
    pub const fn in_check(&self) -> bool {
        self.checkers.is_non_empty()
    }

    /// Bitboard of friendly pieces pinned to the friendly king (computed lazily on demand).
    #[inline]
    #[must_use]
    pub fn pinned(&self) -> Bitboard {
        let us = self.side;
        let them = us.flip();
        let ksq = self.king_square(us);
        let enemy = self.colors[them.index()];
        let own = self.colors[us.index()];
        let queens = self.pieces[Piece::Queen.index()];
        let diag_enemy = (self.pieces[Piece::Bishop.index()] | queens) & enemy;
        let ortho_enemy = (self.pieces[Piece::Rook.index()] | queens) & enemy;

        let mut snipers = Bitboard::EMPTY;
        if (bishop_empty_rays(ksq) & diag_enemy).is_non_empty() {
            snipers |= bishop_attacks(ksq, enemy) & diag_enemy;
        }
        if (rook_empty_rays(ksq) & ortho_enemy).is_non_empty() {
            snipers |= rook_attacks(ksq, enemy) & ortho_enemy;
        }

        let mut pinned = Bitboard::EMPTY;
        for sniper in snipers {
            let blockers = between(ksq, sniper) & own;
            if blockers.count() == 1 {
                pinned |= blockers;
            }
        }
        pinned
    }

    /// Fast single-square pin test for `is_legal`: skips magic lookups unless `from` lies on a
    /// king ray containing an enemy slider.
    #[inline]
    #[must_use]
    pub(crate) fn is_pinned_piece(&self, ksq: Square, from: Square) -> bool {
        let from_bb = from.bitboard();
        let on_diag = (bishop_empty_rays(ksq) & from_bb).is_non_empty();
        let on_ortho = !on_diag && (rook_empty_rays(ksq) & from_bb).is_non_empty();
        if !on_diag && !on_ortho {
            return false;
        }
        let us = self.side;
        let enemy = self.colors[us.flip().index()];
        let queens = self.pieces[Piece::Queen.index()];
        let ray = crate::board::attacks::line(ksq, from);
        if on_diag {
            let diag_enemy =
                (self.pieces[Piece::Bishop.index()] | queens) & enemy & ray & !self.checkers;
            diag_enemy.is_non_empty()
                && (bishop_attacks(ksq, self.occupied() ^ from_bb) & diag_enemy).is_non_empty()
        } else {
            let ortho_enemy =
                (self.pieces[Piece::Rook.index()] | queens) & enemy & ray & !self.checkers;
            ortho_enemy.is_non_empty()
                && (rook_attacks(ksq, self.occupied() ^ from_bb) & ortho_enemy).is_non_empty()
        }
    }

    /// Bitboard of all pieces of `color`.
    #[inline]
    #[must_use]
    pub const fn color_bb(&self, color: Color) -> Bitboard {
        self.colors[color.index()]
    }

    /// Bitboard of all pieces of kind `piece` (both colors).
    #[inline]
    #[must_use]
    pub const fn kind_bb(&self, piece: Piece) -> Bitboard {
        self.pieces[piece.index()]
    }

    /// Bitboard of `piece` belonging to `color`.
    #[inline]
    #[must_use]
    pub fn piece_bb(&self, color: Color, piece: Piece) -> Bitboard {
        self.pieces[piece.index()] & self.colors[color.index()]
    }

    /// Bitboard of all occupied squares.
    #[inline]
    #[must_use]
    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    /// Piece and color on `sq`, if occupied.
    #[inline]
    #[must_use]
    pub const fn piece_on(&self, sq: Square) -> Option<(Color, Piece)> {
        self.mailbox[sq.index()]
    }

    /// Square of `color`'s king.
    #[inline]
    #[must_use]
    pub fn king_square(&self, color: Color) -> Square {
        self.piece_bb(color, Piece::King)
            .lsb()
            .expect("king must always be on the board")
    }

    /// True if `color` has any non-pawn, non-king material (used as zugzwang guard in NMP).
    #[inline]
    #[must_use]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let non_pawn = self.pieces[Piece::Knight.index()]
            | self.pieces[Piece::Bishop.index()]
            | self.pieces[Piece::Rook.index()]
            | self.pieces[Piece::Queen.index()];
        (self.colors[color.index()] & non_pawn).is_non_empty()
    }

    /// True if the 50-move rule threshold (100 halfmoves) has been reached.
    #[inline]
    #[must_use]
    pub const fn is_fifty_move_draw(&self) -> bool {
        self.halfmove_clock >= 100
    }

    /// True for basic FIDE insufficient-material draws (`K vs K`, `KN vs K`, `KB vs K`, `KB vs KB`
    /// with same-colored bishops).
    #[must_use]
    pub fn is_insufficient_material(&self) -> bool {
        let heavy_or_pawns = self.pieces[Piece::Pawn.index()]
            | self.pieces[Piece::Rook.index()]
            | self.pieces[Piece::Queen.index()];
        if heavy_or_pawns.is_non_empty() {
            return false;
        }
        let minors = self.pieces[Piece::Knight.index()] | self.pieces[Piece::Bishop.index()];
        let minor_count = minors.count();
        if minor_count <= 1 {
            return true;
        }
        if minor_count == 2 && self.pieces[Piece::Knight.index()].is_empty() {
            let wb = self.piece_bb(Color::White, Piece::Bishop);
            let bb = self.piece_bb(Color::Black, Piece::Bishop);
            if wb.count() == 1 && bb.count() == 1 {
                const LIGHT_SQUARES: Bitboard = Bitboard(0x55AA_55AA_55AA_55AA);
                let w_light = (wb & LIGHT_SQUARES).is_non_empty();
                let b_light = (bb & LIGHT_SQUARES).is_non_empty();
                return w_light == b_light;
            }
        }
        false
    }

    #[inline]
    pub(crate) fn put_piece(&mut self, color: Color, piece: Piece, sq: Square) {
        let bb = sq.bitboard();
        self.pieces[piece.index()] |= bb;
        self.colors[color.index()] |= bb;
        self.mailbox[sq.index()] = Some((color, piece));
    }

    #[inline]
    fn remove_piece(&mut self, color: Color, piece: Piece, sq: Square) {
        let bb = sq.bitboard();
        self.pieces[piece.index()] ^= bb;
        self.colors[color.index()] ^= bb;
        self.mailbox[sq.index()] = None;
    }

    #[inline]
    fn move_piece(&mut self, color: Color, piece: Piece, from: Square, to: Square) {
        let mask = from.bitboard() | to.bitboard();
        self.pieces[piece.index()] ^= mask;
        self.colors[color.index()] ^= mask;
        self.mailbox[from.index()] = None;
        self.mailbox[to.index()] = Some((color, piece));
    }

    /// Returns true if the side to move has at least one strictly legal en passant capture onto
    /// `ep`. Under FIDE rules, two positions differing only by an uncapturable en passant square
    /// are identical for threefold repetition and transposition table lookups.
    #[inline]
    pub(crate) fn has_legal_ep_capture(&self, ep: Square) -> bool {
        let us = self.side;
        let them = us.flip();
        let candidates = pawn_attacks(them, ep) & self.piece_bb(us, Piece::Pawn);
        if candidates.is_empty() {
            return false;
        }
        let occ = self.occupied();
        let ksq = self.king_square(us);
        let cap_sq = match us {
            Color::White => Square::new(ep.raw() - 8),
            Color::Black => Square::new(ep.raw() + 8),
        };
        for from in candidates {
            let occ_after = (occ ^ from.bitboard() ^ cap_sq.bitboard()) | ep.bitboard();
            if !self.is_king_attacked_after_ep(ksq, them, occ_after, cap_sq) {
                return true;
            }
        }
        false
    }

    /// Recomputes Zobrist hashes, checkers, and pinned bitboards from scratch.
    pub(crate) fn recompute_derived(&mut self) {
        self.ep_hashed = self
            .ep_square
            .is_some_and(|ep| self.has_legal_ep_capture(ep));
        self.hash = self.compute_hash_from_scratch();
        self.pawn_hash = self.compute_pawn_hash_from_scratch();
        self.non_pawn_hash = [
            self.compute_non_pawn_hash_from_scratch(Color::White),
            self.compute_non_pawn_hash_from_scratch(Color::Black),
        ];
        self.minor_hash = self.compute_minor_hash_from_scratch();
        self.major_hash = self.compute_major_hash_from_scratch();
        self.update_checkers();
    }

    /// Computes full 64-bit Zobrist hash from scratch (useful for invariant checks).
    #[must_use]
    pub fn compute_hash_from_scratch(&self) -> u64 {
        let mut h = 0u64;
        for c in Color::ALL {
            for p in Piece::ALL {
                for sq in self.piece_bb(c, p) {
                    h ^= piece_key(c, p, sq);
                }
            }
        }
        h ^= castling_key(self.castling);
        if let Some(ep) = self.ep_square
            && self.has_legal_ep_capture(ep)
        {
            h ^= ep_key(ep);
        }
        if self.side == Color::Black {
            h ^= side_key();
        }
        h
    }

    /// Computes pawn-only 64-bit Zobrist hash from scratch.
    #[must_use]
    pub fn compute_pawn_hash_from_scratch(&self) -> u64 {
        let mut h = 0u64;
        for c in Color::ALL {
            for sq in self.piece_bb(c, Piece::Pawn) {
                h ^= piece_key(c, Piece::Pawn, sq);
            }
        }
        h
    }

    /// Computes non-pawn 64-bit Zobrist hash for `color` from scratch.
    #[must_use]
    pub fn compute_non_pawn_hash_from_scratch(&self, color: Color) -> u64 {
        let mut h = 0u64;
        for p in [
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
            Piece::King,
        ] {
            for sq in self.piece_bb(color, p) {
                h ^= piece_key(color, p, sq);
            }
        }
        h
    }

    /// Computes minor-piece 64-bit Zobrist hash (knights, bishops, and kings) from scratch.
    #[must_use]
    pub fn compute_minor_hash_from_scratch(&self) -> u64 {
        let mut h = 0u64;
        for c in Color::ALL {
            for p in [Piece::Knight, Piece::Bishop, Piece::King] {
                for sq in self.piece_bb(c, p) {
                    h ^= piece_key(c, p, sq);
                }
            }
        }
        h
    }

    /// Computes major-piece 64-bit Zobrist hash (rooks, queens, and kings) from scratch.
    #[must_use]
    pub fn compute_major_hash_from_scratch(&self) -> u64 {
        let mut h = 0u64;
        for c in Color::ALL {
            for p in [Piece::Rook, Piece::Queen, Piece::King] {
                for sq in self.piece_bb(c, p) {
                    h ^= piece_key(c, p, sq);
                }
            }
        }
        h
    }

    #[inline]
    fn xor_piece_hashes(&mut self, color: Color, piece: Piece, delta: u64) {
        // Branchless masks indexed by Piece::index() (Pawn=0, Knight=1, Bishop=2, Rook=3, Queen=4, King=5).
        // Avoids a 6-way jump table in `make_move` (which previously accounted for ~45% of all Bim).
        const PAWN_MASK: [u64; 6] = [!0, 0, 0, 0, 0, 0];
        const MINOR_MASK: [u64; 6] = [0, !0, !0, 0, 0, !0];
        const MAJOR_MASK: [u64; 6] = [0, 0, 0, !0, !0, !0];
        let p = piece.index();
        let pm = PAWN_MASK[p];
        self.pawn_hash ^= delta & pm;
        self.non_pawn_hash[color.index()] ^= delta & !pm;
        self.minor_hash ^= delta & MINOR_MASK[p];
        self.major_hash ^= delta & MAJOR_MASK[p];
    }

    /// Bitboard of all pieces of `attacker_color` attacking `sq` under occupancy `occ`.
    #[inline]
    #[must_use]
    pub fn attackers_to(&self, sq: Square, attacker_color: Color, occ: Bitboard) -> Bitboard {
        let enemy = self.colors[attacker_color.index()];
        let pawns = self.pieces[Piece::Pawn.index()] & enemy;
        let knights = self.pieces[Piece::Knight.index()] & enemy;
        let kings = self.pieces[Piece::King.index()] & enemy;
        let diag = (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()]) & enemy;
        let ortho = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()]) & enemy;

        (pawn_attacks(attacker_color.flip(), sq) & pawns)
            | (knight_attacks(sq) & knights)
            | (king_attacks(sq) & kings)
            | (bishop_attacks(sq, occ) & diag)
            | (rook_attacks(sq, occ) & ortho)
    }

    /// True if `sq` is attacked by `attacker_color` under current board occupancy.
    #[inline]
    #[must_use]
    pub fn is_attacked(&self, sq: Square, attacker_color: Color) -> bool {
        self.is_attacked_with_occ(sq, attacker_color, self.occupied())
    }

    /// True if `sq` is attacked by `attacker_color` under custom occupancy `occ`.
    #[inline]
    #[must_use]
    pub fn is_attacked_with_occ(&self, sq: Square, attacker_color: Color, occ: Bitboard) -> bool {
        let enemy = self.colors[attacker_color.index()];
        if (pawn_attacks(attacker_color.flip(), sq) & self.pieces[Piece::Pawn.index()] & enemy)
            .is_non_empty()
            || (knight_attacks(sq) & self.pieces[Piece::Knight.index()] & enemy).is_non_empty()
            || (king_attacks(sq) & self.pieces[Piece::King.index()] & enemy).is_non_empty()
        {
            return true;
        }
        let queens = self.pieces[Piece::Queen.index()];
        let diag = (self.pieces[Piece::Bishop.index()] | queens) & enemy;
        if (bishop_empty_rays(sq) & diag).is_non_empty()
            && (bishop_attacks(sq, occ) & diag).is_non_empty()
        {
            return true;
        }
        let ortho = (self.pieces[Piece::Rook.index()] | queens) & enemy;
        (rook_empty_rays(sq) & ortho).is_non_empty()
            && (rook_attacks(sq, occ) & ortho).is_non_empty()
    }

    /// Returns the bitboard of all squares attacked by `attacker_color`.
    #[inline]
    #[must_use]
    pub fn attacked_by(&self, attacker_color: Color) -> Bitboard {
        let occ = self.occupied();
        let enemy = self.colors[attacker_color.index()];
        let pawns = self.pieces[Piece::Pawn.index()] & enemy;
        let mut att = match attacker_color {
            Color::White => pawns.north_east() | pawns.north_west(),
            Color::Black => pawns.south_east() | pawns.south_west(),
        };
        for sq in self.pieces[Piece::Knight.index()] & enemy {
            att |= knight_attacks(sq);
        }
        let diag = (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()]) & enemy;
        for sq in diag {
            att |= bishop_attacks(sq, occ);
        }
        let ortho = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()]) & enemy;
        for sq in ortho {
            att |= rook_attacks(sq, occ);
        }
        if let Some(ksq) = (self.pieces[Piece::King.index()] & enemy).lsb() {
            att |= king_attacks(ksq);
        }
        att
    }

    /// Checks king safety after a hypothetical en passant capture removing `captured_pawn_sq`.
    #[inline]
    pub(crate) fn is_king_attacked_after_ep(
        &self,
        ksq: Square,
        attacker_color: Color,
        occ_after: Bitboard,
        captured_pawn_sq: Square,
    ) -> bool {
        let enemy = self.colors[attacker_color.index()] & !captured_pawn_sq.bitboard();
        let pawns = self.pieces[Piece::Pawn.index()] & enemy;
        let knights = self.pieces[Piece::Knight.index()] & enemy;
        let kings = self.pieces[Piece::King.index()] & enemy;
        let diag = (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()]) & enemy;
        let ortho = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()]) & enemy;

        ((pawn_attacks(attacker_color.flip(), ksq) & pawns)
            | (knight_attacks(ksq) & knights)
            | (king_attacks(ksq) & kings)
            | (bishop_attacks(ksq, occ_after) & diag)
            | (rook_attacks(ksq, occ_after) & ortho))
            .is_non_empty()
    }

    /// Updates `self.checkers` for `self.side` (pins are computed lazily only during movegen).
    #[inline]
    fn update_checkers(&mut self) {
        let us = self.side;
        let them = us.flip();
        let ksq = self.king_square(us);
        let enemy = self.colors[them.index()];
        let occ = self.occupied();

        let pawns = self.pieces[Piece::Pawn.index()] & enemy;
        let knights = self.pieces[Piece::Knight.index()] & enemy;
        let mut checkers = (pawn_attacks(us, ksq) & pawns) | (knight_attacks(ksq) & knights);

        let queens = self.pieces[Piece::Queen.index()];
        let diag_enemy = (self.pieces[Piece::Bishop.index()] | queens) & enemy;
        if (bishop_empty_rays(ksq) & diag_enemy).is_non_empty() {
            checkers |= bishop_attacks(ksq, occ) & diag_enemy;
        }
        let ortho_enemy = (self.pieces[Piece::Rook.index()] | queens) & enemy;
        if (rook_empty_rays(ksq) & ortho_enemy).is_non_empty() {
            checkers |= rook_attacks(ksq, occ) & ortho_enemy;
        }
        self.checkers = checkers;
    }

    /// Returns `true` if legal move `mv` gives check to the opponent king, without mutating
    /// board state or updating Zobrist hashes / pins.
    #[inline]
    #[must_use]
    pub fn gives_check(&self, mv: Move) -> bool {
        let us = self.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let enemy_ksq = self.king_square(them);
        let (_, moved_piece) = self.mailbox[from.index()].expect("source square has piece");
        let placed = mv.promotion().unwrap_or(moved_piece);

        let from_bb = from.bitboard();
        let to_bb = to.bitboard();

        // 1. Fast non-sliding direct checks (pawn / knight) need no occupancy computation.
        match placed {
            Piece::Pawn if (pawn_attacks(them, enemy_ksq) & to_bb).is_non_empty() => {
                return true;
            }
            Piece::Knight if (knight_attacks(enemy_ksq) & to_bb).is_non_empty() => {
                return true;
            }
            _ => {}
        }

        let mut occ_after = (self.occupied() ^ from_bb) | to_bb;
        let is_ep = mv.is_en_passant();
        if is_ep {
            let cap_sq = match us {
                Color::White => Square::new(to.raw() - 8),
                Color::Black => Square::new(to.raw() + 8),
            };
            occ_after ^= cap_sq.bitboard();
        }

        // 2. Direct sliding checks from `to`.
        match placed {
            Piece::Bishop
                if (bishop_empty_rays(enemy_ksq) & to_bb).is_non_empty()
                    && (bishop_attacks(enemy_ksq, occ_after) & to_bb).is_non_empty() =>
            {
                return true;
            }
            Piece::Rook
                if (rook_empty_rays(enemy_ksq) & to_bb).is_non_empty()
                    && (rook_attacks(enemy_ksq, occ_after) & to_bb).is_non_empty() =>
            {
                return true;
            }
            Piece::Queen
                if ((bishop_empty_rays(enemy_ksq) & to_bb).is_non_empty()
                    && (bishop_attacks(enemy_ksq, occ_after) & to_bb).is_non_empty())
                    || ((rook_empty_rays(enemy_ksq) & to_bb).is_non_empty()
                        && (rook_attacks(enemy_ksq, occ_after) & to_bb).is_non_empty()) =>
            {
                return true;
            }
            _ => {}
        }

        // 3. Castling rook check.
        if mv.is_castle() {
            let (rf, rt) = match (us, to.file()) {
                (Color::White, 6) => (Square::H1, Square::F1),
                (Color::White, _) => (Square::A1, Square::D1),
                (Color::Black, 6) => (Square::H8, Square::F8),
                (Color::Black, _) => (Square::A8, Square::D8),
            };
            let rt_bb = rt.bitboard();
            if (rook_empty_rays(enemy_ksq) & rt_bb).is_non_empty() {
                let occ_castle = (occ_after ^ rf.bitboard()) | rt_bb;
                if (rook_attacks(enemy_ksq, occ_castle) & rt_bb).is_non_empty() {
                    return true;
                }
            }
            return false;
        }

        // 4. Discovered checks from vacating `from` (and `cap_sq` on en passant).
        let vacated = if is_ep {
            let cap_sq = match us {
                Color::White => Square::new(to.raw() - 8),
                Color::Black => Square::new(to.raw() + 8),
            };
            from_bb | cap_sq.bitboard()
        } else {
            from_bb
        };
        let own = self.colors[us.index()] & !from_bb;
        let queens = self.pieces[Piece::Queen.index()];
        if (bishop_empty_rays(enemy_ksq) & vacated).is_non_empty() {
            let diag_us = (self.pieces[Piece::Bishop.index()] | queens) & own;
            if (bishop_empty_rays(enemy_ksq) & diag_us).is_non_empty()
                && (bishop_attacks(enemy_ksq, occ_after) & diag_us).is_non_empty()
            {
                return true;
            }
        }
        if (rook_empty_rays(enemy_ksq) & vacated).is_non_empty() {
            let ortho_us = (self.pieces[Piece::Rook.index()] | queens) & own;
            if (rook_empty_rays(enemy_ksq) & ortho_us).is_non_empty()
                && (rook_attacks(enemy_ksq, occ_after) & ortho_us).is_non_empty()
            {
                return true;
            }
        }

        false
    }

    /// Precomputes direct check target squares and discovered-check candidate blockers against
    /// the opponent king once per search node so pruning checks cost ~4 instructions per move.
    #[inline]
    #[must_use]
    pub fn check_info(&self) -> CheckInfo {
        let us = self.side;
        let them = us.flip();
        let enemy_ksq = self.king_square(them);
        let occ = self.occupied();
        let own = self.colors[us.index()];

        let b_chk = bishop_attacks(enemy_ksq, occ);
        let r_chk = rook_attacks(enemy_ksq, occ);
        let check_sq = [
            pawn_attacks(them, enemy_ksq),
            knight_attacks(enemy_ksq),
            b_chk,
            r_chk,
            b_chk | r_chk,
            Bitboard::EMPTY,
        ];

        let queens = self.pieces[Piece::Queen.index()];
        let diag_us = (self.pieces[Piece::Bishop.index()] | queens) & own;
        let ortho_us = (self.pieces[Piece::Rook.index()] | queens) & own;
        let mut snipers = Bitboard::EMPTY;
        if (bishop_empty_rays(enemy_ksq) & diag_us).is_non_empty() {
            snipers |= bishop_attacks(enemy_ksq, diag_us) & diag_us;
        }
        if (rook_empty_rays(enemy_ksq) & ortho_us).is_non_empty() {
            snipers |= rook_attacks(enemy_ksq, ortho_us) & ortho_us;
        }

        let mut dc_candidates = Bitboard::EMPTY;
        for sniper in snipers {
            let blockers = between(enemy_ksq, sniper) & occ;
            if blockers.count() == 1 {
                dc_candidates |= blockers & own;
            }
        }

        CheckInfo {
            enemy_ksq,
            check_sq,
            dc_candidates,
        }
    }

    /// Ultra-fast exact check test using precomputed [`CheckInfo`] for `attacker` playing `mv`.
    #[inline]
    #[must_use]
    pub fn gives_check_fast(&self, mv: Move, attacker: Piece, ci: &CheckInfo) -> bool {
        if mv.is_promotion() || mv.is_castle() || mv.is_en_passant() {
            return self.gives_check(mv);
        }
        if (ci.check_sq[attacker.index()] & mv.to().bitboard()).is_non_empty() {
            return true;
        }
        let from = mv.from();
        ci.dc_candidates.contains(from)
            && !crate::board::attacks::line(ci.enemy_ksq, from).contains(mv.to())
    }

    /// Executes a legal move in place, updating bitboards, mailbox, hashes, checkers, and pins.
    pub fn make_move(&mut self, mv: Move) -> Undo {
        let us = self.side;
        let them = us.flip();
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();

        let (moved_color, moved_piece) =
            self.mailbox[from.index()].expect("source square must contain a piece");
        debug_assert_eq!(moved_color, us);

        let mut undo = Undo {
            captured: None,
            castling: self.castling,
            ep_square: self.ep_square,
            ep_hashed: self.ep_hashed,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
            pawn_hash: self.pawn_hash,
            non_pawn_hash: self.non_pawn_hash,
            minor_hash: self.minor_hash,
            major_hash: self.major_hash,
            checkers: self.checkers,
        };

        // Remove old en passant & castling contributions from hash.
        if let Some(ep) = self.ep_square {
            if self.ep_hashed {
                self.hash ^= ep_key(ep);
                self.ep_hashed = false;
            }
            self.ep_square = None;
        }
        self.hash ^= castling_key(self.castling);

        // Halfmove clock resets on pawn move or capture.
        if moved_piece == Piece::Pawn || mv.is_capture() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }

        // Handle capture (normal or en passant).
        if flags == flag::EN_PASSANT {
            let cap_sq = match us {
                Color::White => Square::new(to.raw() - 8),
                Color::Black => Square::new(to.raw() + 8),
            };
            self.remove_piece(them, Piece::Pawn, cap_sq);
            let k = piece_key(them, Piece::Pawn, cap_sq);
            self.hash ^= k;
            self.pawn_hash ^= k;
            undo.captured = Some(Piece::Pawn);
        } else if mv.is_capture() {
            let (cap_color, cap_piece) =
                self.mailbox[to.index()].expect("capture destination must contain enemy piece");
            debug_assert_eq!(cap_color, them);
            self.remove_piece(them, cap_piece, to);
            let k = piece_key(them, cap_piece, to);
            self.hash ^= k;
            self.xor_piece_hashes(them, cap_piece, k);
            undo.captured = Some(cap_piece);
        }

        // Move the piece (handling promotions and castling rooks).
        if let Some(promo) = mv.promotion() {
            self.remove_piece(us, Piece::Pawn, from);
            self.put_piece(us, promo, to);
            let from_k = piece_key(us, Piece::Pawn, from);
            let promo_k = piece_key(us, promo, to);
            self.hash ^= from_k ^ promo_k;
            self.pawn_hash ^= from_k;
            self.xor_piece_hashes(us, promo, promo_k);
        } else {
            self.move_piece(us, moved_piece, from, to);
            let delta = piece_key(us, moved_piece, from) ^ piece_key(us, moved_piece, to);
            self.hash ^= delta;
            self.xor_piece_hashes(us, moved_piece, delta);

            if flags == flag::DOUBLE_PUSH {
                let ep = match us {
                    Color::White => Square::new(from.raw() + 8),
                    Color::Black => Square::new(from.raw() - 8),
                };
                self.ep_square = Some(ep);
            } else if flags == flag::KING_CASTLE {
                let (rf, rt) = match us {
                    Color::White => (Square::H1, Square::F1),
                    Color::Black => (Square::H8, Square::F8),
                };
                self.move_piece(us, Piece::Rook, rf, rt);
                let rook_delta = piece_key(us, Piece::Rook, rf) ^ piece_key(us, Piece::Rook, rt);
                self.hash ^= rook_delta;
                self.non_pawn_hash[us.index()] ^= rook_delta;
                self.major_hash ^= rook_delta;
            } else if flags == flag::QUEEN_CASTLE {
                let (rf, rt) = match us {
                    Color::White => (Square::A1, Square::D1),
                    Color::Black => (Square::A8, Square::D8),
                };
                self.move_piece(us, Piece::Rook, rf, rt);
                let rook_delta = piece_key(us, Piece::Rook, rf) ^ piece_key(us, Piece::Rook, rt);
                self.hash ^= rook_delta;
                self.non_pawn_hash[us.index()] ^= rook_delta;
                self.major_hash ^= rook_delta;
            }
        }

        // Update castling rights, side, fullmove number, and Zobrist hash.
        self.castling = self.castling.update(from, to);
        self.hash ^= castling_key(self.castling);
        self.side = them;
        self.hash ^= side_key();
        if let Some(ep) = self.ep_square
            && self.has_legal_ep_capture(ep)
        {
            self.ep_hashed = true;
            self.hash ^= ep_key(ep);
        }
        if us == Color::Black {
            self.fullmove_number += 1;
        }

        self.update_checkers();
        undo
    }

    /// Reverses a move previously applied with `make_move`.
    pub fn unmake_move(&mut self, mv: Move, undo: Undo) {
        let them = self.side;
        let us = them.flip();
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();

        self.side = us;
        if us == Color::Black {
            self.fullmove_number -= 1;
        }
        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.ep_hashed = undo.ep_hashed;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
        self.pawn_hash = undo.pawn_hash;
        self.non_pawn_hash = undo.non_pawn_hash;
        self.minor_hash = undo.minor_hash;
        self.major_hash = undo.major_hash;
        self.checkers = undo.checkers;

        if let Some(promo) = mv.promotion() {
            self.remove_piece(us, promo, to);
            self.put_piece(us, Piece::Pawn, from);
        } else {
            let (_, moved_piece) =
                self.mailbox[to.index()].expect("destination square must contain moved piece");
            self.move_piece(us, moved_piece, to, from);

            if flags == flag::KING_CASTLE {
                let (rf, rt) = match us {
                    Color::White => (Square::H1, Square::F1),
                    Color::Black => (Square::H8, Square::F8),
                };
                self.move_piece(us, Piece::Rook, rt, rf);
            } else if flags == flag::QUEEN_CASTLE {
                let (rf, rt) = match us {
                    Color::White => (Square::A1, Square::D1),
                    Color::Black => (Square::A8, Square::D8),
                };
                self.move_piece(us, Piece::Rook, rt, rf);
            }
        }

        if flags == flag::EN_PASSANT {
            let cap_sq = match us {
                Color::White => Square::new(to.raw() - 8),
                Color::Black => Square::new(to.raw() + 8),
            };
            self.put_piece(them, Piece::Pawn, cap_sq);
        } else if let Some(cap_piece) = undo.captured {
            self.put_piece(them, cap_piece, to);
        }
    }

    /// Passes the turn (for Null Move Pruning). Must only be called when not in check.
    pub fn make_null_move(&mut self) -> NullUndo {
        debug_assert!(!self.in_check());
        let undo = NullUndo {
            ep_square: self.ep_square,
            ep_hashed: self.ep_hashed,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
            checkers: self.checkers,
        };
        if let Some(ep) = self.ep_square {
            if self.ep_hashed {
                self.hash ^= ep_key(ep);
                self.ep_hashed = false;
            }
            self.ep_square = None;
        }
        self.side = self.side.flip();
        self.hash ^= side_key();
        self.halfmove_clock += 1;
        self.checkers = Bitboard::EMPTY;
        undo
    }

    /// Reverses `make_null_move`.
    pub fn unmake_null_move(&mut self, undo: NullUndo) {
        self.side = self.side.flip();
        self.ep_square = undo.ep_square;
        self.ep_hashed = undo.ep_hashed;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
        self.checkers = undo.checkers;
    }

    /// Parses a UCI move string (e.g. `"e2e4"`, `"e7e8q"`) and validates legality in this position.
    pub fn parse_uci_move(&self, s: &str) -> Result<Move, ChessError> {
        let mut list = MoveList::new();
        self.generate_legal(&mut list);
        list.iter()
            .find(|mv| mv.to_uci() == s)
            .ok_or_else(|| ChessError::InvalidMove(s.to_string()))
    }

    /// Counts legal leaf nodes at `depth` plies (uses bulk-counting at depth 1).
    pub fn perft(&mut self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut list = MoveList::new();
        self.generate_legal(&mut list);
        if depth == 1 {
            return list.len() as u64;
        }
        let mut nodes = 0u64;
        for mv in list.iter() {
            let undo = self.make_move(mv);
            nodes += self.perft(depth - 1);
            self.unmake_move(mv, undo);
        }
        nodes
    }

    /// Returns per-root-move Perft breakdown (useful for debugging and CLI `perft` output).
    pub fn perft_divide(&mut self, depth: u32) -> Vec<(Move, u64)> {
        let mut list = MoveList::new();
        self.generate_legal(&mut list);
        let mut out = Vec::with_capacity(list.len());
        for mv in list.iter() {
            let nodes = if depth <= 1 {
                1
            } else {
                let undo = self.make_move(mv);
                let n = self.perft(depth - 1);
                self.unmake_move(mv, undo);
                n
            };
            out.push((mv, nodes));
        }
        out
    }

    /// Verifies internal bitboard, mailbox, and hash invariants (used in tests).
    #[cfg(test)]
    pub fn assert_invariants(&self) {
        assert_eq!(self.colors[0] & self.colors[1], Bitboard::EMPTY);
        let mut piece_union = Bitboard::EMPTY;
        for p in Piece::ALL {
            assert_eq!(piece_union & self.pieces[p.index()], Bitboard::EMPTY);
            piece_union |= self.pieces[p.index()];
        }
        assert_eq!(piece_union, self.occupied());
        for idx in 0..64u8 {
            let sq = Square::new(idx);
            match self.mailbox[sq.index()] {
                Some((c, p)) => {
                    assert!(self.colors[c.index()].contains(sq));
                    assert!(self.pieces[p.index()].contains(sq));
                }
                None => {
                    assert!(!self.occupied().contains(sq));
                }
            }
        }
        assert_eq!(self.hash, self.compute_hash_from_scratch());
        assert_eq!(self.pawn_hash, self.compute_pawn_hash_from_scratch());
        assert_eq!(
            self.non_pawn_hash[0],
            self.compute_non_pawn_hash_from_scratch(Color::White)
        );
        assert_eq!(
            self.non_pawn_hash[1],
            self.compute_non_pawn_hash_from_scratch(Color::Black)
        );
        assert_eq!(self.minor_hash, self.compute_minor_hash_from_scratch());
        assert_eq!(self.major_hash, self.compute_major_hash_from_scratch());
    }
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8u8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8u8 {
                let sq = Square::from_file_rank(file, rank);
                let ch = match self.piece_on(sq) {
                    Some((c, p)) => p.to_fen_char(c),
                    None => '.',
                };
                write!(f, "{ch} ")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  a b c d e f g h")?;
        write!(f, "FEN: {}", self.to_fen())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_basics_and_display() {
        let pos = Position::default();
        pos.assert_invariants();
        assert_eq!(pos.side_to_move(), Color::White);
        assert_eq!(pos.castling_rights(), CastlingRights::ALL);
        assert_eq!(pos.ep_square(), None);
        assert_eq!(pos.halfmove_clock(), 0);
        assert_eq!(pos.fullmove_number(), 1);
        assert!(!pos.in_check());
        assert!(pos.has_non_pawn_material(Color::White));
        assert!(!pos.is_fifty_move_draw());
        assert!(!pos.is_insufficient_material());
        assert!(pos.to_string().contains("FEN: rnbqkbnr/"));
    }

    #[test]
    fn null_move_round_trip() {
        let mut pos =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
                .unwrap();
        let before = pos.clone();
        let undo = pos.make_null_move();
        pos.assert_invariants();
        assert_eq!(pos.side_to_move(), Color::White);
        assert_eq!(pos.ep_square(), None);
        pos.unmake_null_move(undo);
        assert_eq!(pos, before);
    }

    #[test]
    fn insufficient_material_cases() {
        assert!(
            Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
                .unwrap()
                .is_insufficient_material()
        );
        assert!(
            Position::from_fen("4k3/8/8/8/8/2N5/8/4K3 w - - 0 1")
                .unwrap()
                .is_insufficient_material()
        );
        assert!(
            Position::from_fen("4k3/8/8/8/8/2B5/8/4K3 w - - 0 1")
                .unwrap()
                .is_insufficient_material()
        );
        // Same-colored bishops (c1 dark, f8 dark).
        assert!(
            Position::from_fen("4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1")
                .unwrap()
                .is_insufficient_material()
        );
        // Opposite-colored bishops (c1 dark, c8 light).
        assert!(
            !Position::from_fen("2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1")
                .unwrap()
                .is_insufficient_material()
        );
        // Pawn present -> sufficient.
        assert!(
            !Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
                .unwrap()
                .is_insufficient_material()
        );
    }

    #[test]
    fn parse_uci_move_valid_and_invalid() {
        let pos = Position::startpos();
        let mv = pos.parse_uci_move("e2e4").unwrap();
        assert_eq!(mv.to_uci(), "e2e4");
        assert!(pos.parse_uci_move("e2e5").is_err());
    }

    #[test]
    fn perft_divide_sums_to_perft() {
        let mut pos = Position::startpos();
        let divide = pos.perft_divide(2);
        let sum: u64 = divide.iter().map(|&(_, n)| n).sum();
        assert_eq!(sum, 400);
        assert_eq!(pos.perft(0), 1);
        assert_eq!(pos.perft_divide(1).len(), 20);
    }

    #[test]
    fn captures_only_subset_of_legal() {
        let pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let mut all = MoveList::new();
        let mut caps = MoveList::new();
        pos.generate_legal(&mut all);
        pos.generate_captures(&mut caps);
        assert!(!caps.is_empty());
        for mv in caps.iter() {
            assert!(all.as_slice().contains(&mv));
            assert!(mv.is_capture() || mv.promotion() == Some(Piece::Queen));
        }
    }

    #[test]
    fn fide_en_passant_zobrist_hashing_matches_legal_captures() {
        // 1. Uncapturable EP square (`e3` after `1. e4`) must NOT alter Zobrist hash.
        let with_ep =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
                .unwrap();
        let no_ep =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
                .unwrap();
        assert_eq!(with_ep.ep_square(), Some(Square::E3));
        assert_eq!(with_ep.hash(), no_ep.hash());

        // 2. Legal EP capture (`d4xe3`) MUST alter Zobrist hash and round-trip across null move.
        let mut legal_ep = Position::from_fen("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1").unwrap();
        let mv = legal_ep.parse_uci_move("e2e4").unwrap();
        let u = legal_ep.make_move(mv);
        legal_ep.assert_invariants();
        let without_ep = Position::from_fen("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1").unwrap();
        assert_ne!(legal_ep.hash(), without_ep.hash());
        let nu = legal_ep.make_null_move();
        legal_ep.assert_invariants();
        legal_ep.unmake_null_move(nu);
        legal_ep.assert_invariants();
        legal_ep.unmake_move(mv, u);
        legal_ep.assert_invariants();

        // 3. Horizontally pinned EP capture (White pawn on e5 pinned by Black rook on a5 to Kh5)
        // must NOT alter Zobrist hash after `d7d5`.
        let mut w_pinned = Position::from_fen("8/3p4/8/r3P2K/8/8/8/4k3 b - - 0 1").unwrap();
        let mv2 = w_pinned.parse_uci_move("d7d5").unwrap();
        let _ = w_pinned.make_move(mv2);
        w_pinned.assert_invariants();
        let w_pinned_no_ep = Position::from_fen("8/8/8/r2pP2K/8/8/8/4k3 w - - 0 1").unwrap();
        assert_eq!(w_pinned.hash(), w_pinned_no_ep.hash());
    }

    #[test]
    fn gives_check_and_fast_check_info_match_make_move_exhaustively() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "4k3/2P5/8/3pP3/8/8/8/R3K2R w KQ d6 0 1",
            "r3k2r/8/8/8/3pP3/8/2p5/4K3 b kq e3 0 1",
            "3k4/8/3N4/3R4/8/8/8/3K4 w - - 0 1",
            "4k3/3N4/2B5/3PP3/8/4R3/8/4K3 w - - 0 1",
            "4k3/8/8/1b6/8/8/3N1N2/4K3 w - - 0 1",
            "4k3/8/8/8/4q3/8/4R3/4K3 w - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
            "5k2/8/8/8/8/8/8/R3K2R w KQ - 0 1",
            "3k4/8/8/8/8/8/8/R3K2R w KQ - 0 1",
            "r3k2r/8/8/8/8/8/8/5K2 b kq - 0 1",
            "r3k2r/8/8/8/8/8/8/3K4 b kq - 0 1",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let ci = pos.check_info();
            let mut moves = MoveList::new();
            pos.generate_legal(&mut moves);
            for mv in moves.iter() {
                let (_, attacker) = pos.piece_on(mv.from()).unwrap();
                let gc = pos.gives_check(mv);
                let gcf = pos.gives_check_fast(mv, attacker, &ci);
                let undo = pos.make_move(mv);
                let actual = pos.in_check();
                pos.unmake_move(mv, undo);
                assert_eq!(
                    gc,
                    actual,
                    "gives_check mismatch on {fen} mv={}",
                    mv.to_uci()
                );
                assert_eq!(
                    gcf,
                    actual,
                    "gives_check_fast mismatch on {fen} mv={}",
                    mv.to_uci()
                );
            }
            // Exercise `is_pinned_piece` directly on every friendly piece square.
            let ksq = pos.king_square(pos.side_to_move());
            let pinned_bb = pos.pinned();
            for sq in pos.color_bb(pos.side_to_move()) {
                if sq != ksq {
                    assert_eq!(
                        pos.is_pinned_piece(ksq, sq),
                        pinned_bb.contains(sq),
                        "is_pinned_piece mismatch on {fen} sq={sq:?}"
                    );
                }
            }
        }
    }
}
