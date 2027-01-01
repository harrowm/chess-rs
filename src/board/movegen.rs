//! Strictly legal move generator (full move list and captures-only for quiescence).
//!
//! Uses precomputed `checkers`, `pinned`, `between`, and `line` bitboards so legal moves are
//! generated directly without trial make/unmake. En passant legality is verified explicitly
//! against horizontal discovered checks.

use crate::board::Position;
use crate::board::attacks::{
    between, bishop_attacks, bishop_empty_rays, king_attacks, knight_attacks, line, pawn_attacks,
    rook_attacks, rook_empty_rays,
};
use crate::board::bitboard::Bitboard;
use crate::board::moves::{Move, MoveList, flag};
use crate::board::types::{CastlingRights, Color, Piece, Square};

const GEN_ALL: u8 = 0;
const GEN_CAPTURES: u8 = 1;
const GEN_QUIETS: u8 = 2;

#[inline]
const fn active_pawns_for_mode(
    mode: u8,
    us: Color,
    pawns: Bitboard,
    empty: Bitboard,
    promo_rank: Bitboard,
    cap_mask: Bitboard,
    check_mask: Bitboard,
) -> Bitboard {
    if mode == GEN_CAPTURES {
        match us {
            Color::White => Bitboard(
                (pawns.0 & (cap_mask.south_east().0 | cap_mask.south_west().0))
                    | (pawns.0 & promo_rank.0 & Bitboard(empty.0 & check_mask.0).south().0),
            ),
            Color::Black => Bitboard(
                (pawns.0 & (cap_mask.north_east().0 | cap_mask.north_west().0))
                    | (pawns.0 & promo_rank.0 & Bitboard(empty.0 & check_mask.0).north().0),
            ),
        }
    } else if mode == GEN_QUIETS {
        match us {
            Color::White => Bitboard(
                (pawns.0 & empty.south().0)
                    | (pawns.0
                        & promo_rank.0
                        & (cap_mask.south_east().0 | cap_mask.south_west().0)),
            ),
            Color::Black => Bitboard(
                (pawns.0 & empty.north().0)
                    | (pawns.0
                        & promo_rank.0
                        & (cap_mask.north_east().0 | cap_mask.north_west().0)),
            ),
        }
    } else {
        pawns
    }
}

#[inline]
const fn move_flag<const MODE: u8>(enemy: Bitboard, to: Square) -> u16 {
    if MODE == GEN_CAPTURES {
        flag::CAPTURE
    } else if MODE == GEN_QUIETS {
        flag::QUIET
    } else if enemy.contains(to) {
        flag::CAPTURE
    } else {
        flag::QUIET
    }
}

impl Position {
    /// Generates all strictly legal moves into `list` (clears `list` first).
    pub fn generate_legal(&self, list: &mut MoveList) {
        list.clear();
        self.generate_moves_inner::<GEN_ALL>(list, None);
    }

    /// Generates strictly legal tactical moves (captures, en passant, and queen promotions)
    /// into `list` for quiescence search and staged move picking (clears `list` first).
    pub fn generate_captures(&self, list: &mut MoveList) {
        list.clear();
        self.generate_moves_inner::<GEN_CAPTURES>(list, None);
    }

    /// Generates strictly legal tactical moves reusing a precomputed `pinned` bitboard.
    pub fn generate_captures_with_pinned(&self, pinned: Bitboard, list: &mut MoveList) {
        list.clear();
        self.generate_moves_inner::<GEN_CAPTURES>(list, Some(pinned));
    }

    /// Generates the exact disjoint complement of `generate_captures` (quiet moves, castling,
    /// and non-queen underpromotions) into `list` (clears `list` first).
    pub fn generate_quiets(&self, list: &mut MoveList) {
        list.clear();
        self.generate_moves_inner::<GEN_QUIETS>(list, None);
    }

    /// Generates strictly legal quiet moves reusing a precomputed `pinned` bitboard.
    pub fn generate_quiets_with_pinned(&self, pinned: Bitboard, list: &mut MoveList) {
        list.clear();
        self.generate_moves_inner::<GEN_QUIETS>(list, Some(pinned));
    }

    /// Returns `true` iff `mv` is a strictly legal move in the current position, without
    /// generating the full move list (used for staged TT / killer / countermove picking).
    #[inline(never)]
    #[must_use]
    pub fn is_legal(&self, mv: Move) -> bool {
        if mv.is_none() {
            return false;
        }
        let from = mv.from();
        let to = mv.to();
        let f = mv.flags();
        let us = self.side;
        let them = us.flip();
        let Some((color, piece)) = self.piece_on(from) else {
            return false;
        };
        if color != us {
            return false;
        }

        let own = self.color_bb(us);
        let enemy = self.color_bb(them);
        let occ = own | enemy;
        let ksq = self.king_square(us);

        match f {
            flag::EN_PASSANT => {
                if piece != Piece::Pawn || self.ep_square != Some(to) {
                    return false;
                }
                if !pawn_attacks(us, from).contains(to) {
                    return false;
                }
                let push_delta: i8 = match us {
                    Color::White => 8,
                    Color::Black => -8,
                };
                let cap_sq = Square::new((to.raw() as i8 - push_delta) as u8);
                let occ_after = (occ ^ from.bitboard() ^ cap_sq.bitboard()) | to.bitboard();
                !self.is_king_attacked_after_ep(ksq, them, occ_after, cap_sq)
            }
            flag::KING_CASTLE => {
                if piece != Piece::King || !self.checkers.is_empty() {
                    return false;
                }
                match us {
                    Color::White => {
                        from == Square::E1
                            && to == Square::G1
                            && self.castling.has(CastlingRights::WK)
                            && (occ & (Square::F1.bitboard() | Square::G1.bitboard())).is_empty()
                            && !self.is_attacked(Square::F1, Color::Black)
                            && !self.is_attacked(Square::G1, Color::Black)
                    }
                    Color::Black => {
                        from == Square::E8
                            && to == Square::G8
                            && self.castling.has(CastlingRights::BK)
                            && (occ & (Square::F8.bitboard() | Square::G8.bitboard())).is_empty()
                            && !self.is_attacked(Square::F8, Color::White)
                            && !self.is_attacked(Square::G8, Color::White)
                    }
                }
            }
            flag::QUEEN_CASTLE => {
                if piece != Piece::King || !self.checkers.is_empty() {
                    return false;
                }
                match us {
                    Color::White => {
                        from == Square::E1
                            && to == Square::C1
                            && self.castling.has(CastlingRights::WQ)
                            && (occ
                                & (Square::B1.bitboard()
                                    | Square::C1.bitboard()
                                    | Square::D1.bitboard()))
                            .is_empty()
                            && !self.is_attacked(Square::D1, Color::Black)
                            && !self.is_attacked(Square::C1, Color::Black)
                    }
                    Color::Black => {
                        from == Square::E8
                            && to == Square::C8
                            && self.castling.has(CastlingRights::BQ)
                            && (occ
                                & (Square::B8.bitboard()
                                    | Square::C8.bitboard()
                                    | Square::D8.bitboard()))
                            .is_empty()
                            && !self.is_attacked(Square::D8, Color::White)
                            && !self.is_attacked(Square::C8, Color::White)
                    }
                }
            }
            flag::QUIET
            | flag::DOUBLE_PUSH
            | flag::CAPTURE
            | flag::PROMO_KNIGHT..=flag::PROMO_CAP_QUEEN => {
                if mv.is_capture() {
                    if !enemy.contains(to) {
                        return false;
                    }
                } else if occ.contains(to) {
                    return false;
                }

                if piece == Piece::King {
                    if f != flag::QUIET && f != flag::CAPTURE {
                        return false;
                    }
                    return king_attacks(ksq).contains(to)
                        && !self.is_attacked_with_occ(to, them, occ ^ ksq.bitboard());
                }

                let num_checkers = self.checkers.count();
                if num_checkers >= 2 {
                    return false;
                }
                if num_checkers == 1 {
                    let checker = self.checkers.lsb().expect("single checker");
                    if !(self.checkers | between(ksq, checker)).contains(to) {
                        return false;
                    }
                }
                if !line(ksq, from).contains(to) && self.is_pinned_piece(ksq, from) {
                    return false;
                }

                match piece {
                    Piece::Pawn => {
                        let (promo_rank, start_rank, push_delta): (Bitboard, Bitboard, i8) =
                            match us {
                                Color::White => (Bitboard::RANK_7, Bitboard::RANK_2, 8),
                                Color::Black => (Bitboard::RANK_2, Bitboard::RANK_7, -8),
                            };
                        let is_promo_rank = promo_rank.contains(from);
                        if mv.is_promotion() != is_promo_rank {
                            return false;
                        }
                        if mv.is_capture() {
                            pawn_attacks(us, from).contains(to)
                        } else if f == flag::DOUBLE_PUSH {
                            if !start_rank.contains(from) {
                                return false;
                            }
                            let step1 = Square::new((from.raw() as i8 + push_delta) as u8);
                            let step2 = Square::new((from.raw() as i8 + push_delta * 2) as u8);
                            !occ.contains(step1) && to == step2
                        } else {
                            let step1 = Square::new((from.raw() as i8 + push_delta) as u8);
                            to == step1
                        }
                    }
                    Piece::Knight => {
                        (f == flag::QUIET || f == flag::CAPTURE)
                            && knight_attacks(from).contains(to)
                    }
                    Piece::Bishop => {
                        (f == flag::QUIET || f == flag::CAPTURE)
                            && bishop_attacks(from, occ).contains(to)
                    }
                    Piece::Rook => {
                        (f == flag::QUIET || f == flag::CAPTURE)
                            && rook_attacks(from, occ).contains(to)
                    }
                    Piece::Queen => {
                        (f == flag::QUIET || f == flag::CAPTURE)
                            && (bishop_attacks(from, occ) | rook_attacks(from, occ)).contains(to)
                    }
                    Piece::King => unreachable!(),
                }
            }
            _ => false,
        }
    }

    fn generate_moves_inner<const MODE: u8>(
        &self,
        list: &mut MoveList,
        pinned_opt: Option<Bitboard>,
    ) {
        let us = self.side;
        let them = us.flip();
        let own = self.color_bb(us);
        let enemy = self.color_bb(them);
        let occ = own | enemy;
        let ksq = self.king_square(us);

        // 1. King moves (always allowed; remove king from occupancy so slider rays pierce it).
        let occ_no_king = occ ^ ksq.bitboard();
        let king_targets = match MODE {
            GEN_CAPTURES => king_attacks(ksq) & enemy,
            GEN_QUIETS => king_attacks(ksq) & !occ,
            _ => king_attacks(ksq) & !own,
        };
        for to in king_targets {
            if !self.is_attacked_with_occ(to, them, occ_no_king) {
                list.push(Move::new(ksq, to, move_flag::<MODE>(enemy, to)));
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
        if MODE != GEN_CAPTURES && num_checkers == 0 {
            self.generate_castling(occ, list);
        }

        let pinned = pinned_opt.unwrap_or_else(|| self.pinned());

        // 5. Pawns.
        self.generate_pawns::<MODE>(us, ksq, occ, enemy, check_mask, pinned, list);

        let target_mask = match MODE {
            GEN_CAPTURES => enemy & check_mask,
            GEN_QUIETS => !occ & check_mask,
            _ => !own & check_mask,
        };

        // 6. Knights (a pinned knight can never move).
        let knights = self.piece_bb(us, Piece::Knight) & !pinned;
        for from in knights {
            let targets = knight_attacks(from) & target_mask;
            for to in targets {
                list.push(Move::new(from, to, move_flag::<MODE>(enemy, to)));
            }
        }

        // 7. Diagonal sliders (bishops + queens).
        let diag_sliders = self.piece_bb(us, Piece::Bishop) | self.piece_bb(us, Piece::Queen);
        for from in diag_sliders {
            if MODE == GEN_CAPTURES && (bishop_empty_rays(from) & target_mask).is_empty() {
                continue;
            }
            let mut targets = bishop_attacks(from, occ) & target_mask;
            if pinned.contains(from) {
                targets &= line(ksq, from);
            }
            for to in targets {
                list.push(Move::new(from, to, move_flag::<MODE>(enemy, to)));
            }
        }

        // 8. Orthogonal sliders (rooks + queens).
        let ortho_sliders = self.piece_bb(us, Piece::Rook) | self.piece_bb(us, Piece::Queen);
        for from in ortho_sliders {
            if MODE == GEN_CAPTURES && (rook_empty_rays(from) & target_mask).is_empty() {
                continue;
            }
            let mut targets = rook_attacks(from, occ) & target_mask;
            if pinned.contains(from) {
                targets &= line(ksq, from);
            }
            for to in targets {
                list.push(Move::new(from, to, move_flag::<MODE>(enemy, to)));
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

    #[allow(clippy::too_many_arguments)]
    fn generate_pawns<const MODE: u8>(
        &self,
        us: Color,
        ksq: Square,
        occ: Bitboard,
        enemy: Bitboard,
        check_mask: Bitboard,
        pinned: Bitboard,
        list: &mut MoveList,
    ) {
        let pawns = self.piece_bb(us, Piece::Pawn);
        let empty = !occ;
        let (promo_rank, start_rank, push_delta): (Bitboard, Bitboard, i8) = match us {
            Color::White => (Bitboard::RANK_7, Bitboard::RANK_2, 8),
            Color::Black => (Bitboard::RANK_2, Bitboard::RANK_7, -8),
        };
        let cap_mask = enemy & check_mask;
        let active_pawns =
            active_pawns_for_mode(MODE, us, pawns, empty, promo_rank, cap_mask, check_mask);

        for from in active_pawns {
            let pin_mask = if pinned.contains(from) {
                line(ksq, from)
            } else {
                Bitboard::FULL
            };
            let is_promo = promo_rank.contains(from);

            // Captures (including promotion-captures).
            let cap_targets = pawn_attacks(us, from) & enemy & check_mask & pin_mask;
            for to in cap_targets {
                if is_promo {
                    if MODE != GEN_QUIETS {
                        list.push(Move::new(from, to, flag::PROMO_CAP_QUEEN));
                    }
                    if MODE != GEN_CAPTURES {
                        list.push(Move::new(from, to, flag::PROMO_CAP_ROOK));
                        list.push(Move::new(from, to, flag::PROMO_CAP_BISHOP));
                        list.push(Move::new(from, to, flag::PROMO_CAP_KNIGHT));
                    }
                } else if MODE != GEN_QUIETS {
                    list.push(Move::new(from, to, flag::CAPTURE));
                }
            }

            // Quiet pushes (in GEN_CAPTURES mode, still include quiet queen promotions).
            let step1 = Square::new((from.raw() as i8 + push_delta) as u8);
            if empty.contains(step1) {
                if is_promo {
                    if (check_mask & pin_mask).contains(step1) {
                        if MODE != GEN_QUIETS {
                            list.push(Move::new(from, step1, flag::PROMO_QUEEN));
                        }
                        if MODE != GEN_CAPTURES {
                            list.push(Move::new(from, step1, flag::PROMO_ROOK));
                            list.push(Move::new(from, step1, flag::PROMO_BISHOP));
                            list.push(Move::new(from, step1, flag::PROMO_KNIGHT));
                        }
                    }
                } else if MODE != GEN_CAPTURES {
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
        if MODE != GEN_QUIETS
            && let Some(ep_sq) = self.ep_square
        {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_legal_and_split_movegen_match_generate_legal_exhaustively() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "8/8/8/r2pP2K/8/8/8/4k3 w - d6 0 1",
            "r3k2r/8/8/8/3pP3/8/8/R3K2R b KQkq e3 0 1",
            "4k3/4r3/8/1b6/8/8/4R3/4K3 w - - 0 1",
            "4k3/8/3n4/8/8/8/4r3/4K3 w - - 0 1",
        ];

        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut all = MoveList::new();
            let mut caps = MoveList::new();
            let mut quiets = MoveList::new();
            pos.generate_legal(&mut all);
            pos.generate_captures(&mut caps);
            pos.generate_quiets(&mut quiets);

            // Disjoint union check: caps U quiets == all.
            assert_eq!(
                caps.len() + quiets.len(),
                all.len(),
                "count mismatch on {fen}"
            );
            for mv in caps.iter() {
                assert!(all.as_slice().contains(&mv));
                assert!(!quiets.as_slice().contains(&mv));
            }
            for mv in quiets.iter() {
                assert!(all.as_slice().contains(&mv));
            }

            // Exhaustive 65,536-move check of is_legal against generate_legal!
            let mut legal_count = 0usize;
            for raw in 0u16..=u16::MAX {
                let mv = Move::from_raw(raw);
                let expected = all.as_slice().contains(&mv);
                assert_eq!(
                    pos.is_legal(mv),
                    expected,
                    "is_legal mismatch on {fen} for raw={raw:#06x} ({mv}, flags={})",
                    mv.flags()
                );
                if expected {
                    legal_count += 1;
                }
            }
            assert_eq!(legal_count, all.len());
        }
    }
}
