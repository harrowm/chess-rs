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
use crate::board::bitboard::Bitboard;
use crate::board::moves::{MAX_MOVES, Move, MoveList};
use crate::board::types::{Piece, Square};
use crate::search::history::{ContKey, HistoryTables};
use crate::search::see::{SEE_VALUE, see_ge};

const TT_SCORE: i32 = 10_000_000;
const GOOD_CAPTURE_BASE: i32 = 2_000_000;
const QUEEN_PROMO_SCORE: i32 = 1_900_000;
const KILLER_1_SCORE: i32 = 1_000_000;
const KILLER_2_SCORE: i32 = 900_000;
const COUNTERMOVE_SCORE: i32 = 800_000;
const UNDERPROMO_SCORE: i32 = -500_000;
const BAD_CAPTURE_BASE: i32 = -1_000_000;

/// Maximum deferred losing captures held across staged picking.
const MAX_BAD_CAPTURES: usize = 96;

/// Reusable per-node scratch buffers for move generation, scoring, and history updates.
///
/// Pooled LIFO inside `Searcher` to eliminate kilobytes of stack zero-initialization per node.
pub struct PlyScratch {
    pub moves: MoveList,
    pub scores: [i32; MAX_MOVES],
    pub bad_captures: [Move; MAX_BAD_CAPTURES],
    pub quiets_tried: [(Move, Piece); MAX_MOVES],
    pub captures_tried: [(Piece, Square, Piece); MAX_MOVES],
}

impl Default for PlyScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl PlyScratch {
    /// Allocates one reusable scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            moves: MoveList::new(),
            scores: [0; MAX_MOVES],
            bad_captures: [Move::NONE; MAX_BAD_CAPTURES],
            quiets_tried: [(Move::NONE, Piece::Pawn); MAX_MOVES],
            captures_tried: [(Piece::Pawn, Square::A1, Piece::Pawn); MAX_MOVES],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickerStage {
    TtMove,
    GenerateCaptures,
    GoodCaptures,
    Killer1,
    Killer2,
    Countermove,
    GenerateQuiets,
    Quiets,
    BadCaptures,
    Done,
}

/// Move yielded by [`MovePicker`], optionally carrying its precomputed quiet history score.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PickedMove {
    pub mv: Move,
    pub quiet_hist: Option<i32>,
}

/// Staged lazy move generator and selector for main PVS search.
///
/// Order: TT move -> good captures (`SEE >= 0`) & queen promotions -> killers -> countermove ->
/// quiet moves (ordered by combined butterfly + continuation history) -> losing captures (`SEE < 0`).
/// Avoids generating and scoring quiet moves whenever an earlier stage causes a beta cutoff.
pub struct MovePicker {
    stage: PickerStage,
    tt_move: Move,
    excluded: Move,
    killers: [Move; 2],
    counter: Move,
    cont: [ContKey; 3],
    threats: Option<Bitboard>,
    pinned: Option<Bitboard>,
    idx: usize,
    bad_len: usize,
    bad_idx: usize,
}

impl MovePicker {
    /// Creates a staged move picker for the current node without generating any moves yet.
    #[inline]
    #[must_use]
    pub const fn new(
        tt_move: Move,
        excluded: Move,
        killers: [Move; 2],
        counter: Move,
        cont: [ContKey; 3],
    ) -> Self {
        Self {
            stage: PickerStage::TtMove,
            tt_move,
            excluded,
            killers,
            counter,
            cont,
            threats: None,
            pinned: None,
            idx: 0,
            bad_len: 0,
            bad_idx: 0,
        }
    }

    /// Skips remaining quiet move stages (killers, countermove, generated quiets) and
    /// jumps straight to deferred losing captures (used once Late Move Pruning triggers).
    #[inline]
    pub fn skip_quiets(&mut self) {
        if matches!(
            self.stage,
            PickerStage::Killer1
                | PickerStage::Killer2
                | PickerStage::Countermove
                | PickerStage::GenerateQuiets
                | PickerStage::Quiets
        ) {
            self.bad_idx = 0;
            self.stage = PickerStage::BadCaptures;
        }
    }

    /// Lazily computes and caches enemy-attacked squares for this node.
    #[inline]
    pub fn threats(&mut self, pos: &Position) -> Bitboard {
        *self
            .threats
            .get_or_insert_with(|| pos.attacked_by(pos.side_to_move().flip()))
    }

    /// Returns the next highest-priority legal move (never yielding `excluded` or duplicates).
    #[inline]
    pub fn next(
        &mut self,
        pos: &Position,
        history: &HistoryTables,
        scratch: &mut PlyScratch,
    ) -> Option<PickedMove> {
        loop {
            match self.stage {
                PickerStage::TtMove => {
                    self.stage = PickerStage::GenerateCaptures;
                    if !self.tt_move.is_none()
                        && self.tt_move != self.excluded
                        && pos.is_legal(self.tt_move)
                    {
                        return Some(PickedMove {
                            mv: self.tt_move,
                            quiet_hist: None,
                        });
                    }
                }
                PickerStage::GenerateCaptures => {
                    let pinned = *self.pinned.get_or_insert_with(|| pos.pinned());
                    pos.generate_captures_with_pinned(pinned, &mut scratch.moves);
                    let mut write = 0usize;
                    let total = scratch.moves.len();
                    for read in 0..total {
                        let mv = scratch.moves.as_slice()[read];
                        if mv == self.tt_move || mv == self.excluded {
                            continue;
                        }
                        let score = if mv.is_capture() {
                            let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
                            let victim = if mv.is_en_passant() {
                                Piece::Pawn
                            } else {
                                pos.piece_on(mv.to()).map_or(Piece::Pawn, |(_, p)| p)
                            };
                            let mvv_lva =
                                SEE_VALUE[victim.index()] * 16 - SEE_VALUE[attacker.index()];
                            let promo_bonus = if mv.promotion() == Some(Piece::Queen) {
                                SEE_VALUE[Piece::Queen.index()] * 16
                            } else {
                                0
                            };
                            let cap_hist = history.capture_score(attacker, mv.to(), victim);
                            GOOD_CAPTURE_BASE + mvv_lva + promo_bonus + cap_hist
                        } else {
                            QUEEN_PROMO_SCORE
                        };
                        scratch.moves.as_mut_slice()[write] = mv;
                        scratch.scores[write] = score;
                        write += 1;
                    }
                    scratch.moves.truncate(write);
                    self.idx = 0;
                    self.stage = PickerStage::GoodCaptures;
                }
                PickerStage::GoodCaptures => {
                    while self.idx < scratch.moves.len() {
                        let (mv, _score) =
                            pick_next(scratch.moves.as_mut_slice(), &mut scratch.scores, self.idx);
                        self.idx += 1;
                        if mv.is_capture() && !mv.is_promotion() {
                            let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
                            let victim = if mv.is_en_passant() {
                                Piece::Pawn
                            } else {
                                pos.piece_on(mv.to()).map_or(Piece::Pawn, |(_, p)| p)
                            };
                            let cap_hist = history.capture_score(attacker, mv.to(), victim);
                            let see_thresh = -(cap_hist / 64).clamp(-100, 100);
                            if !see_ge(pos, mv, see_thresh) {
                                if self.bad_len < MAX_BAD_CAPTURES {
                                    scratch.bad_captures[self.bad_len] = mv;
                                    self.bad_len += 1;
                                }
                                continue;
                            }
                        }
                        return Some(PickedMove {
                            mv,
                            quiet_hist: None,
                        });
                    }
                    self.stage = PickerStage::Killer1;
                }
                PickerStage::Killer1 => {
                    self.stage = PickerStage::Killer2;
                    let mv = self.killers[0];
                    if !mv.is_none()
                        && mv != self.tt_move
                        && mv != self.excluded
                        && !mv.is_capture()
                        && !mv.is_promotion()
                        && pos.is_legal(mv)
                    {
                        return Some(PickedMove {
                            mv,
                            quiet_hist: None,
                        });
                    }
                }
                PickerStage::Killer2 => {
                    self.stage = PickerStage::Countermove;
                    let mv = self.killers[1];
                    if !mv.is_none()
                        && mv != self.tt_move
                        && mv != self.excluded
                        && mv != self.killers[0]
                        && !mv.is_capture()
                        && !mv.is_promotion()
                        && pos.is_legal(mv)
                    {
                        return Some(PickedMove {
                            mv,
                            quiet_hist: None,
                        });
                    }
                }
                PickerStage::Countermove => {
                    self.stage = PickerStage::GenerateQuiets;
                    let mv = self.counter;
                    if !mv.is_none()
                        && mv != self.tt_move
                        && mv != self.excluded
                        && mv != self.killers[0]
                        && mv != self.killers[1]
                        && !mv.is_capture()
                        && !mv.is_promotion()
                        && pos.is_legal(mv)
                    {
                        return Some(PickedMove {
                            mv,
                            quiet_hist: None,
                        });
                    }
                }
                PickerStage::GenerateQuiets => {
                    let pinned = *self.pinned.get_or_insert_with(|| pos.pinned());
                    pos.generate_quiets_with_pinned(pinned, &mut scratch.moves);
                    let us = pos.side_to_move();
                    let threats = self.threats(pos);
                    let mut write = 0usize;
                    let total = scratch.moves.len();
                    for read in 0..total {
                        let mv = scratch.moves.as_slice()[read];
                        if mv == self.tt_move
                            || mv == self.excluded
                            || mv == self.killers[0]
                            || mv == self.killers[1]
                            || mv == self.counter
                        {
                            continue;
                        }
                        let score = if mv.is_capture() || mv.is_promotion() {
                            UNDERPROMO_SCORE
                        } else {
                            let attacker = pos.piece_on(mv.from()).map_or(Piece::Pawn, |(_, p)| p);
                            history.combined_quiet_score(
                                us,
                                pos.pawn_hash(),
                                mv,
                                attacker,
                                threats,
                                self.cont,
                            )
                        };
                        scratch.moves.as_mut_slice()[write] = mv;
                        scratch.scores[write] = score;
                        write += 1;
                    }
                    scratch.moves.truncate(write);
                    self.idx = 0;
                    self.stage = PickerStage::Quiets;
                }
                PickerStage::Quiets => {
                    if self.idx < scratch.moves.len() {
                        let (mv, score) =
                            pick_next(scratch.moves.as_mut_slice(), &mut scratch.scores, self.idx);
                        self.idx += 1;
                        let quiet_hist = if !mv.is_capture() && !mv.is_promotion() {
                            Some(score)
                        } else {
                            None
                        };
                        return Some(PickedMove { mv, quiet_hist });
                    }
                    self.bad_idx = 0;
                    self.stage = PickerStage::BadCaptures;
                }
                PickerStage::BadCaptures => {
                    if self.bad_idx < self.bad_len {
                        let mv = scratch.bad_captures[self.bad_idx];
                        self.bad_idx += 1;
                        return Some(PickedMove {
                            mv,
                            quiet_hist: None,
                        });
                    }
                    self.stage = PickerStage::Done;
                    return None;
                }
                PickerStage::Done => return None,
            }
        }
    }
}

/// Scores all moves in `moves` into `scores[..moves.len()]` for main search ordering.
#[allow(clippy::too_many_arguments)]
pub fn score_main_moves(
    pos: &Position,
    moves: &MoveList,
    scores: &mut [i32; MAX_MOVES],
    tt_move: Move,
    ply: usize,
    prev_move: Move,
    cont: [ContKey; 3],
    history: &HistoryTables,
) {
    let us = pos.side_to_move();
    let threats = pos.attacked_by(us.flip());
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
            scores[i] =
                history.combined_quiet_score(us, pos.pawn_hash(), mv, attacker, threats, cont);
        }
    }
}

/// Scores tactical moves for quiescence search (MVV-LVA + promotion bonus).
pub fn score_qsearch_moves(
    pos: &Position,
    moves: &MoveList,
    scores: &mut [i32; MAX_MOVES],
    tt_move: Move,
    history: &HistoryTables,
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
            let cap_hist = history.capture_score(attacker, mv.to(), victim);
            s += GOOD_CAPTURE_BASE + SEE_VALUE[victim.index()] * 16 - SEE_VALUE[attacker.index()]
                + cap_hist;
        }
        if let Some(p) = mv.promotion() {
            s += QUEEN_PROMO_SCORE / 2 + SEE_VALUE[p.index()];
        }
        scores[i] = s;
    }
}

/// Scores legal check evasions for quiescence search (TT -> captures/promos -> history quiets).
pub fn score_qsearch_evasions(
    pos: &Position,
    moves: &MoveList,
    scores: &mut [i32; MAX_MOVES],
    tt_move: Move,
    prev1: ContKey,
    history: &HistoryTables,
) {
    let us = pos.side_to_move();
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
            scores[i] =
                GOOD_CAPTURE_BASE + SEE_VALUE[victim.index()] * 16 - SEE_VALUE[attacker.index()];
            if let Some(p) = mv.promotion() {
                scores[i] += QUEEN_PROMO_SCORE / 2 + SEE_VALUE[p.index()];
            }
        } else if let Some(p) = mv.promotion() {
            scores[i] = QUEEN_PROMO_SCORE / 2 + SEE_VALUE[p.index()];
        } else {
            scores[i] = history.quiet_score(us, mv, Bitboard::EMPTY)
                + history.continuation_score(prev1, attacker, mv.to());
        }
    }
}

/// Partial selection sort: swaps the highest-scoring remaining move into index `start`.
#[inline]
pub fn pick_next(moves: &mut [Move], scores: &mut [i32], start: usize) -> (Move, i32) {
    let len = moves.len().min(scores.len());
    let mut best_idx = start;
    let mut best_score = scores[start];
    let tail = &scores[start + 1..len];
    for (offset, &sc) in tail.iter().enumerate() {
        if sc > best_score {
            best_score = sc;
            best_idx = start + 1 + offset;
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
            [ContKey::NONE; 3],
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

        // Staged MovePicker must yield the exact same priority hierarchy and full legal move set.
        let mut scratch = PlyScratch::default();
        let mut picker = MovePicker::new(
            tt_mv,
            Move::NONE,
            hist.killers(1),
            Move::NONE,
            [ContKey::NONE; 3],
        );
        let mut picked = Vec::new();
        while let Some(pm) = picker.next(&pos, &hist, &mut scratch) {
            picked.push(pm.mv);
        }
        assert!(picker.next(&pos, &hist, &mut scratch).is_none());
        assert_eq!(picked.len(), list.len());
        assert_eq!(picked[0], tt_mv);
        assert_eq!(picked[1], good_cap);
        assert_eq!(picked[2], killer);
        assert_eq!(*picked.last().unwrap(), bad_cap);
        for mv in list.iter() {
            assert_eq!(picked.iter().filter(|&&m| m == mv).count(), 1);
        }

        // Excluding tt_move omits only that move.
        let mut picker_ex = MovePicker::new(
            tt_mv,
            tt_mv,
            hist.killers(1),
            Move::NONE,
            [ContKey::NONE; 3],
        );
        let mut picked_ex = Vec::new();
        while let Some(pm) = picker_ex.next(&pos, &hist, &mut scratch) {
            picked_ex.push(pm.mv);
        }
        assert_eq!(picked_ex.len(), list.len() - 1);
        assert!(!picked_ex.contains(&tt_mv));
        assert_eq!(picked_ex[0], good_cap);

        // Exercise en-passant, queen promotion, second killer, and countermove scoring branches.
        let ep_pos = Position::from_fen("7k/1P6/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        let mut ep_list = MoveList::new();
        ep_pos.generate_legal(&mut ep_list);
        let k1 = ep_pos.parse_uci_move("e1d1").unwrap();
        let k2 = ep_pos.parse_uci_move("e1f1").unwrap();
        let cm = ep_pos.parse_uci_move("e1d2").unwrap();
        let prev = ep_pos.parse_uci_move("e1e2").unwrap();
        hist.record_killer(2, k2);
        hist.record_killer(2, k1);
        hist.record_countermove(prev, cm);
        let mut ep_scores = [0i32; MAX_MOVES];
        score_main_moves(
            &ep_pos,
            &ep_list,
            &mut ep_scores,
            Move::NONE,
            2,
            prev,
            [ContKey::NONE; 3],
            &hist,
        );
        let promo_idx = ep_list.iter().position(|m| m.to_uci() == "b7b8q").unwrap();
        assert_eq!(ep_scores[promo_idx], QUEEN_PROMO_SCORE);
        let k2_idx = ep_list.iter().position(|m| m == k2).unwrap();
        assert_eq!(ep_scores[k2_idx], KILLER_2_SCORE);
        let cm_idx = ep_list.iter().position(|m| m == cm).unwrap();
        assert_eq!(ep_scores[cm_idx], COUNTERMOVE_SCORE);

        // Exercise MovePicker::skip_quiets (jumps straight to BadCaptures) and score_qsearch_evasions.
        let mut picker_skip = MovePicker::new(
            tt_mv,
            Move::NONE,
            hist.killers(1),
            Move::NONE,
            [ContKey::NONE; 3],
        );
        let first = picker_skip.next(&pos, &hist, &mut scratch).unwrap().mv;
        assert_eq!(first, tt_mv);
        let second = picker_skip.next(&pos, &hist, &mut scratch).unwrap().mv;
        assert_eq!(second, good_cap);
        // After good captures, stage is Killer1 -> skip_quiets jumps straight to bad_cap.
        let third = picker_skip.next(&pos, &hist, &mut scratch).unwrap().mv;
        assert_eq!(third, killer);
        picker_skip.skip_quiets();
        let tail = picker_skip.next(&pos, &hist, &mut scratch).unwrap().mv;
        assert_eq!(tail, bad_cap);
        assert!(picker_skip.next(&pos, &hist, &mut scratch).is_none());

        let mut ev_scores = [0i32; MAX_MOVES];
        score_qsearch_evasions(&ep_pos, &ep_list, &mut ev_scores, k1, ContKey::NONE, &hist);
        let k1_idx = ep_list.iter().position(|m| m == k1).unwrap();
        assert_eq!(ev_scores[k1_idx], TT_SCORE);
        assert!(ev_scores[promo_idx] > 0);
    }
}
