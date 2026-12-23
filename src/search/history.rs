//! Move ordering heuristic tables: killer moves, countermoves, butterfly history, and capture
//! history with gravity dampening.

use crate::board::moves::Move;
use crate::board::types::{Color, Piece, Square};
use crate::search::MAX_PLY;

/// Maximum magnitude for gravity-dampened history scores.
pub const MAX_HISTORY: i32 = 16_384;

/// Per-worker move ordering heuristic tables.
pub struct HistoryTables {
    /// Two killer quiet moves per ply.
    killers: [[Move; 2]; MAX_PLY],
    /// Countermove indexed by `[prev_from][prev_to]`.
    countermoves: Box<[[Move; 64]; 64]>,
    /// Butterfly quiet history indexed by `[color][from][to]`.
    butterfly: Box<[[[i16; 64]; 64]; 2]>,
    /// Capture history indexed by `[attacker_piece][to][victim_piece]`.
    capture: Box<[[[i16; 6]; 64]; 6]>,
}

impl Default for HistoryTables {
    fn default() -> Self {
        Self::new()
    }
}

impl HistoryTables {
    /// Allocates zeroed heuristic tables.
    #[must_use]
    pub fn new() -> Self {
        Self {
            killers: [[Move::NONE; 2]; MAX_PLY],
            countermoves: Box::new([[Move::NONE; 64]; 64]),
            butterfly: Box::new([[[0i16; 64]; 64]; 2]),
            capture: Box::new([[[0i16; 6]; 64]; 6]),
        }
    }

    /// Clears all tables between games or searches.
    pub fn clear(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        for row in self.countermoves.iter_mut() {
            *row = [Move::NONE; 64];
        }
        for side in self.butterfly.iter_mut() {
            for row in side.iter_mut() {
                *row = [0; 64];
            }
        }
        for p in self.capture.iter_mut() {
            for sq in p.iter_mut() {
                *sq = [0; 6];
            }
        }
    }

    /// Halves history values to gently age prior search knowledge.
    pub fn age(&mut self) {
        for side in self.butterfly.iter_mut() {
            for row in side.iter_mut() {
                for v in row.iter_mut() {
                    *v /= 2;
                }
            }
        }
        for p in self.capture.iter_mut() {
            for sq in p.iter_mut() {
                for v in sq.iter_mut() {
                    *v /= 2;
                }
            }
        }
    }

    /// Records a quiet killer move at `ply`.
    #[inline]
    pub fn record_killer(&mut self, ply: usize, mv: Move) {
        if ply < MAX_PLY && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
    }

    /// Returns the two killer moves at `ply`.
    #[inline]
    #[must_use]
    pub fn killers(&self, ply: usize) -> [Move; 2] {
        if ply < MAX_PLY {
            self.killers[ply]
        } else {
            [Move::NONE; 2]
        }
    }

    /// Records `mv` as the countermove refuting `prev_mv`.
    #[inline]
    pub fn record_countermove(&mut self, prev_mv: Move, mv: Move) {
        if !prev_mv.is_none() {
            self.countermoves[prev_mv.from().index()][prev_mv.to().index()] = mv;
        }
    }

    /// Looks up the stored countermove for `prev_mv`.
    #[inline]
    #[must_use]
    pub fn countermove(&self, prev_mv: Move) -> Move {
        if prev_mv.is_none() {
            Move::NONE
        } else {
            self.countermoves[prev_mv.from().index()][prev_mv.to().index()]
        }
    }

    /// Updates quiet butterfly history with gravity dampening.
    #[inline]
    pub fn update_quiet(&mut self, color: Color, mv: Move, bonus: i32) {
        let entry = &mut self.butterfly[color.index()][mv.from().index()][mv.to().index()];
        apply_gravity(entry, bonus);
    }

    /// Returns the butterfly history score for a quiet move.
    #[inline]
    #[must_use]
    pub fn quiet_score(&self, color: Color, mv: Move) -> i32 {
        i32::from(self.butterfly[color.index()][mv.from().index()][mv.to().index()])
    }

    /// Updates capture history with gravity dampening.
    #[inline]
    pub fn update_capture(&mut self, attacker: Piece, to: Square, victim: Piece, bonus: i32) {
        let entry = &mut self.capture[attacker.index()][to.index()][victim.index()];
        apply_gravity(entry, bonus);
    }

    /// Returns the capture history score.
    #[inline]
    #[must_use]
    pub fn capture_score(&self, attacker: Piece, to: Square, victim: Piece) -> i32 {
        i32::from(self.capture[attacker.index()][to.index()][victim.index()])
    }
}

/// Gravity-dampened history update formula (keeps entries bounded within `[-MAX_HISTORY, MAX_HISTORY]`).
#[inline]
fn apply_gravity(entry: &mut i16, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    let current = i32::from(*entry);
    let next = current + clamped - (current * clamped.abs()) / MAX_HISTORY;
    *entry = next.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
}

/// Standard depth-based history bonus (`min(depth * depth * 16, 2000)`).
#[inline]
#[must_use]
pub const fn history_bonus(depth: u8) -> i32 {
    let d = depth as i32;
    let raw = d * d * 16;
    if raw > 2000 { 2000 } else { raw }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::moves::flag;

    #[test]
    fn killers_countermoves_and_gravity_history() {
        let mut h = HistoryTables::default();
        let m1 = Move::new(Square::G1, Square::F3, flag::QUIET);
        let m2 = Move::new(Square::B1, Square::C3, flag::QUIET);
        let prev = Move::new(Square::E7, Square::E5, flag::DOUBLE_PUSH);

        h.record_killer(3, m1);
        h.record_killer(3, m2);
        assert_eq!(h.killers(3), [m2, m1]);
        assert_eq!(h.killers(MAX_PLY + 5), [Move::NONE; 2]);

        h.record_countermove(prev, m1);
        assert_eq!(h.countermove(prev), m1);
        assert_eq!(h.countermove(Move::NONE), Move::NONE);

        for _ in 0..50 {
            h.update_quiet(Color::White, m1, history_bonus(8));
        }
        let s = h.quiet_score(Color::White, m1);
        assert!(s > 0 && s <= MAX_HISTORY);

        h.update_capture(Piece::Knight, Square::E5, Piece::Pawn, history_bonus(6));
        assert!(h.capture_score(Piece::Knight, Square::E5, Piece::Pawn) > 0);

        let before_age = h.quiet_score(Color::White, m1);
        h.age();
        assert_eq!(h.quiet_score(Color::White, m1), before_age / 2);

        h.clear();
        assert_eq!(h.quiet_score(Color::White, m1), 0);
        assert_eq!(h.killers(3), [Move::NONE; 2]);
    }
}
