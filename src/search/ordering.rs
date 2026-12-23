//! Staged move scoring and lazy selection picking for alpha-beta and quiescence search.
//!
//! Priority hierarchy in main search:
//! 1. Transposition-table / PV move (`10_000_000`)
//! 2. Good & equal captures (`SEE >= 0`) ordered by MVV-LVA + capture history (`2_000_000+`)
//! 3. Quiet queen promotions (`1_900_000`)
//! 4. Killer moves (`1_000_000` / `900_000`)
//! 5. Countermove (`800_000`)
//! 6. Quiet moves ordered by butterfly history (`-16_384..=16_384`)
//! 7. Losing captures (`SEE < 0`, `-1_000_000+`)

use crate::board::Position;
use crate::board::moves::{MAX_MOVES, Move, MoveList};
use crate::board::types::Piece;
use crate::search::history::{ContKey, HistoryTables};
use crate::search::see::{SEE_VALUE, see_ge};

const TT_SCORE: i32 = 10_000_000;
const GOOD_CAPTURE_BASE: i32 = 2_000_000;
const QUEEN_PROMO_SCORE: i32 = 1_900_000;
const KILLER_1_SCORE: i32 = 1_000_000;
const KILLER_2_SCORE: i32 = 900_000;
const COUNTERMOVE_SCORE: i32 = 800_000;
const BAD_CAPTURE_BASE: i32 = -1_000_000;

/// Scores all moves in `moves` into `scores[..moves.len()]` for main search ordering.
#[allow(clippy::too_many_arguments)]
pub fn score_main_moves(
    pos: &Position,
    moves: &MoveList,
    scores: &mut [i32; MAX_MOVES],
    tt_move: Move,
    ply: usize,
    prev_move: Move,
    prev1: ContKey,
    prev2: ContKey,
    history: &HistoryTables,
) {
    let us = pos.side_to_move();
    let killers = history.killers(ply);
    let counter = history.countermove(prev_move);

    for (i, mv) in moves.iter().enumerate() {
        if mv == tt_move && !tt_move.is_none() {
            scores[i] = TT_SCORE;
            continue;
        }

        let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
        if mv.is_capture() {
            let victim = if mv.is_en_passant() {
                Piece::Pawn
            } else {
                pos.piece_on(mv.to()).map_or(Piece::Pawn, |(_, p)| p)
            };
            let mvv_lva = SEE_VALUE[victim.index()] * 16 - SEE_VALUE[attacker.index()];
            let cap_hist = history.capture_score(attacker, mv.to(), victim);
            if see_ge(pos, mv, 0) {
                scores[i] = GOOD_CAPTURE_BASE + mvv_lva + cap_hist;
            } else {
                scores[i] = BAD_CAPTURE_BASE + mvv_lva + cap_hist;
            }
        } else if mv.promotion() == Some(Piece::Queen) {
            scores[i] = QUEEN_PROMO_SCORE;
        } else if mv == killers[0] {
            scores[i] = KILLER_1_SCORE;
        } else if mv == killers[1] {
            scores[i] = KILLER_2_SCORE;
        } else if mv == counter && !counter.is_none() {
            scores[i] = COUNTERMOVE_SCORE;
        } else {
            scores[i] = history.combined_quiet_score(us, mv, attacker, prev1, prev2);
        }
    }
}

/// Scores tactical moves for quiescence search (MVV-LVA + promotion bonus).
pub fn score_qsearch_moves(
    pos: &Position,
    moves: &MoveList,
    scores: &mut [i32; MAX_MOVES],
    tt_move: Move,
) {
    for (i, mv) in moves.iter().enumerate() {
        if mv == tt_move && !tt_move.is_none() {
            scores[i] = TT_SCORE;
            continue;
        }
        let mut s = 0;
        if mv.is_capture() {
            let victim = if mv.is_en_passant() {
                Piece::Pawn
            } else {
                pos.piece_on(mv.to()).map_or(Piece::Pawn, |(_, p)| p)
            };
            let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
            s += GOOD_CAPTURE_BASE + SEE_VALUE[victim.index()] * 16 - SEE_VALUE[attacker.index()];
        }
        if let Some(p) = mv.promotion() {
            s += QUEEN_PROMO_SCORE / 2 + SEE_VALUE[p.index()];
        }
        scores[i] = s;
    }
}

/// Partial selection sort: swaps the highest-scoring remaining move into index `start`.
#[inline]
pub fn pick_next(moves: &mut [Move], scores: &mut [i32], start: usize) -> (Move, i32) {
    let mut best_idx = start;
    let mut best_score = scores[start];
    for (i, &sc) in scores.iter().enumerate().take(moves.len()).skip(start + 1) {
        if sc > best_score {
            best_score = sc;
            best_idx = i;
        }
    }
    if best_idx != start {
        moves.swap(start, best_idx);
        scores.swap(start, best_idx);
    }
    (moves[start], best_score)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_tt_good_capture_killer_quiet_bad_capture() {
        // White Q on d2, R on e2; Black p on d5 defended by p on e6, undefended r on e5.
        let pos = Position::from_fen("4k3/8/4p3/3pr3/8/8/3QR3/4K3 w - - 0 1").unwrap();
        let mut list = MoveList::new();
        pos.generate_legal(&mut list);

        let tt_mv = pos.parse_uci_move("e1f1").unwrap();
        let good_cap = pos.parse_uci_move("e2e5").unwrap();
        let bad_cap = pos.parse_uci_move("d2d5").unwrap();
        let killer = pos.parse_uci_move("d2c3").unwrap();

        let mut hist = HistoryTables::new();
        hist.record_killer(1, killer);

        let mut scores = [0i32; MAX_MOVES];
        score_main_moves(
            &pos,
            &list,
            &mut scores,
            tt_mv,
            1,
            Move::NONE,
            ContKey::NONE,
            ContKey::NONE,
            &hist,
        );

        let (m0, _) = pick_next(list.as_mut_slice(), &mut scores, 0);
        let (m1, _) = pick_next(list.as_mut_slice(), &mut scores, 1);
        let (m2, _) = pick_next(list.as_mut_slice(), &mut scores, 2);
        assert_eq!(m0, tt_mv);
        assert_eq!(m1, good_cap);
        assert_eq!(m2, killer);

        // Bad capture should rank below all quiet moves.
        let bad_idx = list.iter().position(|m| m == bad_cap).unwrap();
        assert!(scores[bad_idx] < -500_000);
    }
}
