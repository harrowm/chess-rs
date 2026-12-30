//! Static Exchange Evaluation (SEE) on bitboards, including x-ray sliding batteries.
//!
//! Used both in staged move ordering (separating winning/equal captures from losing captures)
//! and in quiescence search (pruning captures that lose material).

use crate::board::Position;
use crate::board::attacks::{
    bishop_attacks, bishop_empty_rays, king_attacks, knight_attacks, pawn_attacks, rook_attacks,
    rook_empty_rays,
};
use crate::board::moves::Move;
use crate::board::types::{Color, Piece, Square};

/// Piece values used for SEE exchange evaluation `[P, N, B, R, Q, K]`.
pub const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

/// Returns `true` if the static exchange outcome of `mv` is at least `threshold` centipawns.
///
/// Uses Stockfish-style early-exit swap-off: trivial wins/losses return immediately without
/// computing bitboard attackers, and deeper exchanges terminate as soon as one side cannot
/// recover the threshold margin.
#[must_use]
pub fn see_ge(pos: &Position, mv: Move, threshold: i32) -> bool {
    let from = mv.from();
    let to = mv.to();

    let Some((us, attacker_piece)) = pos.piece_on(from) else {
        return 0 >= threshold;
    };

    let initial_gain = if mv.is_en_passant() {
        SEE_VALUE[Piece::Pawn.index()]
    } else if mv.is_capture() {
        pos.piece_on(to)
            .map_or(0, |(_, victim)| SEE_VALUE[victim.index()])
    } else {
        0
    };

    let next_victim = mv.promotion().unwrap_or(attacker_piece);
    let promo_bonus = mv
        .promotion()
        .map_or(0, |p| SEE_VALUE[p.index()] - SEE_VALUE[Piece::Pawn.index()]);

    // Even if the opponent does not recapture, we already fail to meet `threshold`.
    let mut swap = initial_gain + promo_bonus - threshold;
    if swap < 0 {
        return false;
    }

    // Even if the opponent captures our moved piece for free, we still meet `threshold`.
    swap = SEE_VALUE[next_victim.index()] - swap;
    if swap <= 0 {
        return true;
    }

    let mut occ = (pos.occupied() ^ from.bitboard()) & !to.bitboard();
    if mv.is_en_passant() {
        let cap_sq = match us {
            Color::White => Square::new(to.raw() - 8),
            Color::Black => Square::new(to.raw() + 8),
        };
        occ ^= cap_sq.bitboard();
    }

    let queens = pos.kind_bb(Piece::Queen);
    let diag_sliders = pos.kind_bb(Piece::Bishop) | queens;
    let ortho_sliders = pos.kind_bb(Piece::Rook) | queens;

    let mut attackers = ((pawn_attacks(Color::Black, to)
        & pos.piece_bb(Color::White, Piece::Pawn))
        | (pawn_attacks(Color::White, to) & pos.piece_bb(Color::Black, Piece::Pawn))
        | (knight_attacks(to) & pos.kind_bb(Piece::Knight))
        | (king_attacks(to) & pos.kind_bb(Piece::King)))
        & occ;
    if (bishop_empty_rays(to) & diag_sliders & occ).is_non_empty() {
        attackers |= bishop_attacks(to, occ) & diag_sliders & occ;
    }
    if (rook_empty_rays(to) & ortho_sliders & occ).is_non_empty() {
        attackers |= rook_attacks(to, occ) & ortho_sliders & occ;
    }

    let mut side = us.flip();
    let mut res = 1u8;

    loop {
        attackers &= occ;
        let side_attackers = attackers & pos.color_bb(side);
        if side_attackers.is_empty() {
            break;
        }

        // Flip ownership of the exchange; `side` holds the threshold unless `side.flip()`
        // can profitably continue.
        res ^= 1;

        let mut picked_piece = Piece::King;
        let mut picked_sq = Square::A1;
        for piece in Piece::ALL {
            let subset = side_attackers & pos.kind_bb(piece);
            if let Some(sq) = subset.lsb() {
                picked_piece = piece;
                picked_sq = sq;
                break;
            }
        }

        if picked_piece == Piece::King {
            // King cannot legally capture into a defended square; revert ownership flip.
            if (attackers & pos.color_bb(side.flip())).is_non_empty() {
                res ^= 1;
            }
            break;
        }

        swap = SEE_VALUE[picked_piece.index()] - swap;
        if swap < i32::from(res) {
            break;
        }

        occ ^= picked_sq.bitboard();
        if matches!(picked_piece, Piece::Pawn | Piece::Bishop | Piece::Queen) {
            attackers |= bishop_attacks(to, occ) & diag_sliders;
        }
        if matches!(picked_piece, Piece::Rook | Piece::Queen) {
            attackers |= rook_attacks(to, occ) & ortho_sliders;
        }

        side = side.flip();
    }

    res != 0
}

/// Computes the exact static exchange score (centipawns) of `mv` from the moving side's view.
#[must_use]
pub fn see(pos: &Position, mv: Move) -> i32 {
    let from = mv.from();
    let to = mv.to();

    let Some((us, attacker_piece)) = pos.piece_on(from) else {
        return 0;
    };

    let initial_gain = if mv.is_en_passant() {
        SEE_VALUE[Piece::Pawn.index()]
    } else if mv.is_capture() {
        pos.piece_on(to)
            .map_or(0, |(_, victim)| SEE_VALUE[victim.index()])
    } else {
        0
    };

    let mut next_victim = mv.promotion().unwrap_or(attacker_piece);
    let promo_bonus = mv
        .promotion()
        .map_or(0, |p| SEE_VALUE[p.index()] - SEE_VALUE[Piece::Pawn.index()]);

    let mut gain = [0i32; 32];
    gain[0] = initial_gain + promo_bonus;

    let mut occ = pos.occupied() ^ from.bitboard();
    if mv.is_en_passant() {
        let cap_sq = match us {
            Color::White => Square::new(to.raw() - 8),
            Color::Black => Square::new(to.raw() + 8),
        };
        occ ^= cap_sq.bitboard();
    }

    let diag_sliders = pos.kind_bb(Piece::Bishop) | pos.kind_bb(Piece::Queen);
    let ortho_sliders = pos.kind_bb(Piece::Rook) | pos.kind_bb(Piece::Queen);

    let mut attackers =
        (pos.attackers_to(to, Color::White, occ) | pos.attackers_to(to, Color::Black, occ)) & occ;

    let mut side = us.flip();
    let mut depth = 0usize;

    while depth + 1 < gain.len() {
        let side_attackers = attackers & pos.color_bb(side);
        if side_attackers.is_empty() {
            break;
        }

        // Pick the least valuable attacker for `side`.
        let mut picked_piece = Piece::King;
        let mut picked_sq = Square::A1;
        for piece in Piece::ALL {
            let subset = side_attackers & pos.kind_bb(piece);
            if let Some(sq) = subset.lsb() {
                picked_piece = piece;
                picked_sq = sq;
                break;
            }
        }

        // If the only remaining attacker for `side` is the king and the opponent still attacks
        // `to`, capturing with the king would be illegal, so terminate before playing it.
        if picked_piece == Piece::King && (attackers & pos.color_bb(side.flip())).is_non_empty() {
            break;
        }

        depth += 1;
        gain[depth] = SEE_VALUE[next_victim.index()] - gain[depth - 1];

        if picked_piece == Piece::King {
            break;
        }

        occ ^= picked_sq.bitboard();
        // Reveal any x-ray sliders along diagonal or orthogonal rays through the removed piece.
        if matches!(picked_piece, Piece::Pawn | Piece::Bishop | Piece::Queen) {
            attackers |= bishop_attacks(to, occ) & diag_sliders;
        }
        if matches!(picked_piece, Piece::Rook | Piece::Queen) {
            attackers |= rook_attacks(to, occ) & ortho_sliders;
        }
        attackers &= occ;

        next_victim = picked_piece;
        side = side.flip();
    }

    // Negamax back-propagation of stand-pat vs continuing the exchange.
    while depth > 0 {
        gain[depth - 1] = -(-gain[depth - 1]).max(gain[depth]);
        depth -= 1;
    }

    gain[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn see_handles_winning_losing_equal_and_xray_captures() {
        // Winning: RxQ undefended -> +900.
        let pos = Position::from_fen("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1").unwrap();
        let mv = pos.parse_uci_move("d2d5").unwrap();
        assert_eq!(see(&pos, mv), 900);
        assert!(see_ge(&pos, mv, 900));

        // Losing: QxP defended by pawn -> 100 - 900 = -800.
        let pos2 = Position::from_fen("4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1").unwrap();
        let mv2 = pos2.parse_uci_move("d2d5").unwrap();
        assert_eq!(see(&pos2, mv2), -800);
        assert!(!see_ge(&pos2, mv2, 0));

        // X-ray battery: White Rd2 + Qd1 vs Black pd5 defended by Rd8 -> Rxd5 Rxd5 Qxd5 = +100.
        let pos3 = Position::from_fen("3rk3/8/8/3p4/8/8/3R4/3QK3 w - - 0 1").unwrap();
        let mv3 = pos3.parse_uci_move("d2d5").unwrap();
        assert_eq!(see(&pos3, mv3), 100);

        // Promotion capture into king-defended rook: +500 + (900 - 100) - 900 (Kxd8) = +400.
        let pos4 = Position::from_fen("3rk3/2P5/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mv4 = pos4.parse_uci_move("c7d8q").unwrap();
        assert_eq!(see(&pos4, mv4), 400);

        // En passant capture.
        let pos5 = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let mv5 = pos5.parse_uci_move("e5d6").unwrap();
        assert_eq!(see(&pos5, mv5), 100);
        assert!(see_ge(&pos5, mv5, 100));
        assert!(!see_ge(&pos5, mv5, 101));

        // King cannot legally recapture onto a defended square: Rxf4 wins a free pawn (+100)
        // because Black's king on g3 cannot take f4 while White's e3 pawn defends it.
        let pos6 = Position::from_fen("8/2p5/3p4/KP5r/1R3p2/4P1k1/6P1/8 w - - 1 2").unwrap();
        let mv6 = pos6.parse_uci_move("b4f4").unwrap();
        assert_eq!(see(&pos6, mv6), 100);
        assert!(see_ge(&pos6, mv6, 100));
        assert!(!see_ge(&pos6, mv6, 101));
    }

    #[test]
    fn see_ge_matches_exact_see_across_positions_and_thresholds() {
        use crate::board::moves::MoveList;

        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "3rk3/2P5/8/8/8/8/8/4K3 w - - 0 1",
            "3rk3/8/8/3p4/8/8/3R4/3QK3 w - - 0 1",
            "4k3/8/2b1r3/3pP3/2B1Q3/8/8/4K3 w - d6 0 1",
            "4k3/8/8/3pP3/4K3/8/8/8 w - - 0 1",
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
            "2r2rk1/1p1bqppp/p2p1n2/4p3/4P3/1NN1BP2/PPP1Q1PP/2KR3R w - - 0 13",
            "4k3/3p4/4p3/3P4/2B5/8/4Q3/4K3 w - - 0 1",
            "4k3/4p3/8/3p4/4K3/8/8/8 w - - 0 1",
            "8/8/8/3k4/4p3/3P4/8/4K3 b - - 0 1",
        ];

        let thresholds = [
            -1000, -900, -801, -800, -799, -500, -400, -330, -320, -200, -101, -100, -99, -50, -1,
            0, 1, 50, 99, 100, 101, 200, 320, 330, 400, 500, 800, 900, 1000,
        ];

        for fen in fens {
            let pos = Position::from_fen(fen).unwrap();
            let mut moves = MoveList::new();
            pos.generate_legal(&mut moves);
            for mv in moves.iter() {
                let exact = see(&pos, mv);
                for &t in &thresholds {
                    assert_eq!(
                        see_ge(&pos, mv, t),
                        exact >= t,
                        "mismatch for fen={fen} mv={} exact={exact} threshold={t}",
                        mv.to_uci()
                    );
                }
                // Check exact boundary around `exact`.
                assert!(see_ge(&pos, mv, exact));
                assert!(!see_ge(&pos, mv, exact + 1));
                assert!(see_ge(&pos, mv, exact - 1));
            }
        }

        // Empty source square fallback.
        let empty_mv = Move::new(Square::A4, Square::A5, crate::board::moves::flag::QUIET);
        let start = Position::startpos();
        assert!(see_ge(&start, empty_mv, 0));
        assert!(!see_ge(&start, empty_mv, 1));
    }
}
