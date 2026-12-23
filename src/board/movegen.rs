//! Strictly legal move generator (full move list and captures-only for quiescence).
//!
//! Uses precomputed `checkers`, `pinned`, `between`, and `line` bitboards so legal moves are
//! generated directly without trial make/unmake. En passant legality is verified explicitly
//! against horizontal discovered checks.

use crate::board::Position;
use crate::board::attacks::{
    between, bishop_attacks, king_attacks, knight_attacks, line, pawn_attacks, rook_attacks,
};
use crate::board::bitboard::Bitboard;
use crate::board::moves::{Move, MoveList, flag};
use crate::board::types::{CastlingRights, Color, Piece, Square};

impl Position {
    /// Generates all strictly legal moves into `list` (clears `list` first).
    pub fn generate_legal(&self, list: &mut MoveList) {
        list.clear();
        self.generate_moves_inner::<false>(list);
    }

    /// Generates strictly legal tactical moves (captures, en passant, and queen promotions)
    /// into `list` for quiescence search (clears `list` first).
    pub fn generate_captures(&self, list: &mut MoveList) {
        list.clear();
        self.generate_moves_inner::<true>(list);
    }

    fn generate_moves_inner<const CAPTURES_ONLY: bool>(&self, list: &mut MoveList) {
        let us = self.side;
        let them = us.flip();
        let own = self.color_bb(us);
        let enemy = self.color_bb(them);
        let occ = own | enemy;
        let ksq = self.king_square(us);

        // 1. King moves (always allowed; remove king from occupancy so slider rays pierce it).
        let occ_no_king = occ ^ ksq.bitboard();
        let mut king_targets = king_attacks(ksq) & !own;
        if CAPTURES_ONLY {
            king_targets &= enemy;
        }
        for to in king_targets {
            if !self.is_attacked_with_occ(to, them, occ_no_king) {
                let f = if enemy.contains(to) {
                    flag::CAPTURE
                } else {
                    flag::QUIET
                };
                list.push(Move::new(ksq, to, f));
            }
        }

        // 2. Double check: only king moves are legal.
        let num_checkers = self.checkers.count();
        if num_checkers >= 2 {
            return;
        }

        // 3. Check mask: all squares if not in check, else checker + blocking squares.
        let check_mask = if num_checkers == 1 {
            let checker = self.checkers.lsb().expect("single checker");
            self.checkers | between(ksq, checker)
        } else {
            Bitboard::FULL
        };

        // 4. Castling (never in check, skipped for captures-only).
        if !CAPTURES_ONLY && num_checkers == 0 {
            self.generate_castling(occ, list);
        }

        // 5. Pawns.
        self.generate_pawns::<CAPTURES_ONLY>(us, ksq, occ, enemy, check_mask, list);

        let target_mask = if CAPTURES_ONLY {
            enemy & check_mask
        } else {
            !own & check_mask
        };

        // 6. Knights (a pinned knight can never move).
        let knights = self.piece_bb(us, Piece::Knight) & !self.pinned;
        for from in knights {
            let targets = knight_attacks(from) & target_mask;
            for to in targets {
                let f = if enemy.contains(to) {
                    flag::CAPTURE
                } else {
                    flag::QUIET
                };
                list.push(Move::new(from, to, f));
            }
        }

        // 7. Diagonal sliders (bishops + queens).
        let diag_sliders = self.piece_bb(us, Piece::Bishop) | self.piece_bb(us, Piece::Queen);
        for from in diag_sliders {
            let mut targets = bishop_attacks(from, occ) & target_mask;
            if self.pinned.contains(from) {
                targets &= line(ksq, from);
            }
            for to in targets {
                let f = if enemy.contains(to) {
                    flag::CAPTURE
                } else {
                    flag::QUIET
                };
                list.push(Move::new(from, to, f));
            }
        }

        // 8. Orthogonal sliders (rooks + queens).
        let ortho_sliders = self.piece_bb(us, Piece::Rook) | self.piece_bb(us, Piece::Queen);
        for from in ortho_sliders {
            let mut targets = rook_attacks(from, occ) & target_mask;
            if self.pinned.contains(from) {
                targets &= line(ksq, from);
            }
            for to in targets {
                let f = if enemy.contains(to) {
                    flag::CAPTURE
                } else {
                    flag::QUIET
                };
                list.push(Move::new(from, to, f));
            }
        }
    }

    fn generate_castling(&self, occ: Bitboard, list: &mut MoveList) {
        match self.side {
            Color::White => {
                if self.castling.has(CastlingRights::WK) {
                    let empty_mask = Square::F1.bitboard() | Square::G1.bitboard();
                    if (occ & empty_mask).is_empty()
                        && !self.is_attacked(Square::F1, Color::Black)
                        && !self.is_attacked(Square::G1, Color::Black)
                    {
                        list.push(Move::new(Square::E1, Square::G1, flag::KING_CASTLE));
                    }
                }
                if self.castling.has(CastlingRights::WQ) {
                    let empty_mask =
                        Square::B1.bitboard() | Square::C1.bitboard() | Square::D1.bitboard();
                    if (occ & empty_mask).is_empty()
                        && !self.is_attacked(Square::D1, Color::Black)
                        && !self.is_attacked(Square::C1, Color::Black)
                    {
                        list.push(Move::new(Square::E1, Square::C1, flag::QUEEN_CASTLE));
                    }
                }
            }
            Color::Black => {
                if self.castling.has(CastlingRights::BK) {
                    let empty_mask = Square::F8.bitboard() | Square::G8.bitboard();
                    if (occ & empty_mask).is_empty()
                        && !self.is_attacked(Square::F8, Color::White)
                        && !self.is_attacked(Square::G8, Color::White)
                    {
                        list.push(Move::new(Square::E8, Square::G8, flag::KING_CASTLE));
                    }
                }
                if self.castling.has(CastlingRights::BQ) {
                    let empty_mask =
                        Square::B8.bitboard() | Square::C8.bitboard() | Square::D8.bitboard();
                    if (occ & empty_mask).is_empty()
                        && !self.is_attacked(Square::D8, Color::White)
                        && !self.is_attacked(Square::C8, Color::White)
                    {
                        list.push(Move::new(Square::E8, Square::C8, flag::QUEEN_CASTLE));
                    }
                }
            }
        }
    }

    fn generate_pawns<const CAPTURES_ONLY: bool>(
        &self,
        us: Color,
        ksq: Square,
        occ: Bitboard,
        enemy: Bitboard,
        check_mask: Bitboard,
        list: &mut MoveList,
    ) {
        let pawns = self.piece_bb(us, Piece::Pawn);
        let empty = !occ;
        let (promo_rank, start_rank, push_delta): (Bitboard, Bitboard, i8) = match us {
            Color::White => (Bitboard::RANK_7, Bitboard::RANK_2, 8),
            Color::Black => (Bitboard::RANK_2, Bitboard::RANK_7, -8),
        };

        for from in pawns {
            let pin_mask = if self.pinned.contains(from) {
                line(ksq, from)
            } else {
                Bitboard::FULL
            };
            let is_promo = promo_rank.contains(from);

            // Captures (including promotion-captures).
            let cap_targets = pawn_attacks(us, from) & enemy & check_mask & pin_mask;
            for to in cap_targets {
                if is_promo {
                    list.push(Move::new(from, to, flag::PROMO_CAP_QUEEN));
                    if !CAPTURES_ONLY {
                        list.push(Move::new(from, to, flag::PROMO_CAP_ROOK));
                        list.push(Move::new(from, to, flag::PROMO_CAP_BISHOP));
                        list.push(Move::new(from, to, flag::PROMO_CAP_KNIGHT));
                    }
                } else {
                    list.push(Move::new(from, to, flag::CAPTURE));
                }
            }

            // Quiet pushes (in CAPTURES_ONLY mode, still include quiet queen promotions).
            let step1 = Square::new((from.raw() as i8 + push_delta) as u8);
            if empty.contains(step1) {
                if is_promo {
                    if (check_mask & pin_mask).contains(step1) {
                        list.push(Move::new(from, step1, flag::PROMO_QUEEN));
                        if !CAPTURES_ONLY {
                            list.push(Move::new(from, step1, flag::PROMO_ROOK));
                            list.push(Move::new(from, step1, flag::PROMO_BISHOP));
                            list.push(Move::new(from, step1, flag::PROMO_KNIGHT));
                        }
                    }
                } else if !CAPTURES_ONLY {
                    if (check_mask & pin_mask).contains(step1) {
                        list.push(Move::new(from, step1, flag::QUIET));
                    }
                    if start_rank.contains(from) {
                        let step2 = Square::new((from.raw() as i8 + push_delta * 2) as u8);
                        if empty.contains(step2) && (check_mask & pin_mask).contains(step2) {
                            list.push(Move::new(from, step2, flag::DOUBLE_PUSH));
                        }
                    }
                }
            }
        }

        // En passant capture: verify exact post-move king safety to catch horizontal pins.
        if let Some(ep_sq) = self.ep_square {
            let cap_sq = Square::new((ep_sq.raw() as i8 - push_delta) as u8);
            let candidates = pawn_attacks(us.flip(), ep_sq) & pawns;
            for from in candidates {
                let occ_after = (occ ^ from.bitboard() ^ cap_sq.bitboard()) | ep_sq.bitboard();
                if !self.is_king_attacked_after_ep(ksq, us.flip(), occ_after, cap_sq) {
                    list.push(Move::new(from, ep_sq, flag::EN_PASSANT));
                }
            }
        }
    }
}
