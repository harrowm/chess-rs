//! Static Exchange Evaluation (SEE) on bitboards, including x-ray sliding batteries.
//!
//! Used both in staged move ordering (separating winning/equal captures from losing captures)
//! and in quiescence search (pruning captures that lose material).

use crate::board::Position;
use crate::board::attacks::{bishop_attacks, rook_attacks};
use crate::board::moves::Move;
use crate::board::types::{Color, Piece, Square};

/// Piece values used for SEE exchange evaluation `[P, N, B, R, Q, K]`.
pub const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

/// Returns `true` if the static exchange outcome of `mv` is at least `threshold` centipawns.
#[must_use]
pub fn see_ge(pos: &Position, mv: Move, threshold: i32) -> bool {
    see(pos, mv) >= threshold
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

        depth += 1;
        gain[depth] = SEE_VALUE[next_victim.index()] - gain[depth - 1];

        // If the previous side was a king and the opponent still has an attacker, king capture is
        // illegal, so terminate exchange before allowing king to be captured.
        if next_victim == Piece::King {
            depth -= 1;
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
    }
}
