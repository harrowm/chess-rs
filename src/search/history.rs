//! Move ordering heuristic tables: killer moves, countermoves, butterfly history, and capture
//! history with gravity dampening.

use crate::board::bitboard::Bitboard;
use crate::board::moves::Move;
use crate::board::types::{Color, Piece, Square};
use crate::search::MAX_PLY;

/// Maximum magnitude for gravity-dampened history scores.
pub const MAX_HISTORY: i32 = 16_384;

/// Number of `(color, piece, to)` slots for continuation history keys (`2 * 6 * 64 = 768`).
const CONT_PREV_SLOTS: usize = 768;
/// Number of `(piece, to)` slots for continuation history replies (`6 * 64 = 384`).
const CONT_CURR_SLOTS: usize = 384;
/// Total entries in the continuation history table (`768 * 384 = 294_912`, ~576 KB).
const CONT_TABLE_LEN: usize = CONT_PREV_SLOTS * CONT_CURR_SLOTS;
/// Entries per side in the pawn-structure static-eval correction history table (power of two).
const CORR_SIZE: usize = 16_384;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_LIMIT: i32 = 4096;

/// Number of pawn-hash buckets in the pawn-structure quiet move history table (`256 * 12 * 64 * 2B = 384 KB`).
const PAWN_HIST_BUCKETS: usize = 256;
const PAWN_HIST_MASK: usize = PAWN_HIST_BUCKETS - 1;
const PAWN_HIST_SLOTS: usize = 2 * 6 * 64;
const PAWN_HIST_LEN: usize = PAWN_HIST_BUCKETS * PAWN_HIST_SLOTS;

/// Number of shallow plies tracked by dedicated low-ply quiet history (`4 * 64 * 64 * 2B = 32 KB`).
const LOW_PLY_MAX: usize = 4;

/// Compact key `(color, piece, to)` identifying a prior move for 1-ply / 2-ply continuation history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContKey(u16);

impl ContKey {
    /// Sentinel representing no prior move (root or after a null move).
    pub const NONE: Self = Self(u16::MAX);

    /// Encodes `(color, piece, to)` into a `0..768` continuation index.
    #[inline]
    #[must_use]
    pub const fn new(color: Color, piece: Piece, to: Square) -> Self {
        Self(((color.index() * 6 + piece.index()) * 64 + to.index()) as u16)
    }

    /// True if this key is `ContKey::NONE`.
    #[inline]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.0 == u16::MAX
    }
}

/// Position and move-history keys used for multi-table static-eval correction history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CorrKeys {
    pub pawn: u64,
    pub non_pawn: [u64; 2],
    pub minor: u64,
    pub major: u64,
    pub prev1: ContKey,
    pub prev2: ContKey,
}

/// Pre-sliced per-node quiet-history table views hoisted out of `MovePicker::GenerateQuiets`.
pub struct QuietHistoryCtx<'a> {
    butterfly: &'a [[[i16; 4]; 64]; 64],
    pawn: &'a [i16],
    cont0: Option<&'a [i16]>,
    cont1: Option<&'a [i16]>,
    cont2: Option<&'a [i16]>,
    low_ply: Option<&'a [[i16; 64]; 64]>,
}

impl QuietHistoryCtx<'_> {
    /// Scores a single quiet move `(mv, piece)` using hoisted per-node history table slices.
    #[inline]
    #[must_use]
    pub fn score(&self, mv: Move, piece: Piece, threats: Bitboard) -> i32 {
        let from = mv.from().index();
        let to = mv.to().index();
        let th = (usize::from(threats.contains(mv.from())) << 1)
            | usize::from(threats.contains(mv.to()));
        let pt = piece.index() * 64 + to;
        let mut s = i32::from(self.butterfly[from][to][th]) + i32::from(self.pawn[pt]);
        if let Some(c) = self.cont0 {
            s += i32::from(c[pt]);
        }
        if let Some(c) = self.cont1 {
            s += i32::from(c[pt]);
        }
        if let Some(c) = self.cont2 {
            s += i32::from(c[pt]) / 2;
        }
        if let Some(lp) = self.low_ply {
            s += i32::from(lp[from][to]) * 2;
        }
        s
    }
}

/// Per-worker move ordering heuristic tables.
pub struct HistoryTables {
    /// Two killer quiet moves per ply.
    killers: [[Move; 2]; MAX_PLY],
    /// Countermove indexed by `[prev_from][prev_to]`.
    countermoves: Box<[[Move; 64]; 64]>,
    /// Threat-aware butterfly quiet history indexed by
    /// `[color][from][to][(from_threat << 1) | to_threat]` (64 KB).
    butterfly: Box<[[[[i16; 4]; 64]; 64]; 2]>,
    /// Capture history indexed by `[attacker_piece][to][victim_piece]`.
    capture: Box<[[[i16; 6]; 64]; 6]>,
    /// Continuation history (1-ply countermove & 2-ply followup) indexed by
    /// `[prev_color_piece_to][curr_piece_to]`.
    continuation: Box<[i16]>,
    /// Pawn-structure quiet move history indexed by `[pawn_hash & 255][color][piece][to]` (384 KB).
    pawn_hist: Box<[i16]>,
    /// Pawn-structure static-eval correction history indexed by `[color][pawn_hash & CORR_MASK]`.
    pawn_corr: Box<[[i16; CORR_SIZE]; 2]>,
    /// Non-pawn piece-configuration correction history indexed by `[us][piece_color][hash & CORR_MASK]`.
    non_pawn_corr: Box<[[[i16; CORR_SIZE]; 2]; 2]>,
    /// Minor-piece (knights, bishops, kings) correction history indexed by `[us][minor_hash & CORR_MASK]`.
    minor_corr: Box<[[i16; CORR_SIZE]; 2]>,
    /// Major-piece (rooks, queens, kings) correction history indexed by `[us][major_hash & CORR_MASK]`.
    major_corr: Box<[[i16; CORR_SIZE]; 2]>,
    /// Previous-move continuation correction history indexed by `[us][prev1_color_piece_to]`.
    cont_corr: Box<[[i16; CONT_PREV_SLOTS]; 2]>,
    /// Two-ply followup continuation correction history indexed by `[us][prev2_color_piece_to]`.
    cont2_corr: Box<[[i16; CONT_PREV_SLOTS]; 2]>,
    /// Shallow-ply quiet history indexed by `[ply < 4][from][to]` (32 KB).
    low_ply_hist: Box<[[[i16; 64]; 64]; LOW_PLY_MAX]>,
}

impl std::fmt::Debug for HistoryTables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistoryTables")
            .field("continuation_len", &self.continuation.len())
            .finish()
    }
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
            butterfly: Box::new([[[[0i16; 4]; 64]; 64]; 2]),
            capture: Box::new([[[0i16; 6]; 64]; 6]),
            continuation: vec![0i16; CONT_TABLE_LEN].into_boxed_slice(),
            pawn_hist: vec![0i16; PAWN_HIST_LEN].into_boxed_slice(),
            pawn_corr: Box::new([[0i16; CORR_SIZE]; 2]),
            non_pawn_corr: Box::new([[[0i16; CORR_SIZE]; 2]; 2]),
            minor_corr: Box::new([[0i16; CORR_SIZE]; 2]),
            major_corr: Box::new([[0i16; CORR_SIZE]; 2]),
            cont_corr: Box::new([[0i16; CONT_PREV_SLOTS]; 2]),
            cont2_corr: Box::new([[0i16; CONT_PREV_SLOTS]; 2]),
            low_ply_hist: Box::new([[[0i16; 64]; 64]; LOW_PLY_MAX]),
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
                *row = [[0; 4]; 64];
            }
        }
        for p in self.capture.iter_mut() {
            for sq in p.iter_mut() {
                *sq = [0; 6];
            }
        }
        self.continuation.fill(0);
        self.pawn_hist.fill(0);
        for side in self.pawn_corr.iter_mut() {
            side.fill(0);
        }
        for side in self.non_pawn_corr.iter_mut() {
            for color in side.iter_mut() {
                color.fill(0);
            }
        }
        for side in self.minor_corr.iter_mut() {
            side.fill(0);
        }
        for side in self.major_corr.iter_mut() {
            side.fill(0);
        }
        for side in self.cont_corr.iter_mut() {
            side.fill(0);
        }
        for side in self.cont2_corr.iter_mut() {
            side.fill(0);
        }
        for ply_tbl in self.low_ply_hist.iter_mut() {
            for row in ply_tbl.iter_mut() {
                row.fill(0);
            }
        }
    }

    /// Halves history values and resets ply-indexed killers between moves in a game.
    pub fn age(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        for side in self.butterfly.iter_mut() {
            for row in side.iter_mut() {
                for cell in row.iter_mut() {
                    for v in cell.iter_mut() {
                        *v /= 2;
                    }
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
        for v in self.continuation.iter_mut() {
            *v /= 2;
        }
        for v in self.pawn_hist.iter_mut() {
            *v /= 2;
        }
        for side in self.pawn_corr.iter_mut() {
            for v in side.iter_mut() {
                *v /= 2;
            }
        }
        for side in self.non_pawn_corr.iter_mut() {
            for color in side.iter_mut() {
                for v in color.iter_mut() {
                    *v /= 2;
                }
            }
        }
        for side in self.minor_corr.iter_mut() {
            for v in side.iter_mut() {
                *v /= 2;
            }
        }
        for side in self.major_corr.iter_mut() {
            for v in side.iter_mut() {
                *v /= 2;
            }
        }
        for side in self.cont_corr.iter_mut() {
            for v in side.iter_mut() {
                *v /= 2;
            }
        }
        for side in self.cont2_corr.iter_mut() {
            for v in side.iter_mut() {
                *v /= 2;
            }
        }
        for ply_tbl in self.low_ply_hist.iter_mut() {
            for row in ply_tbl.iter_mut() {
                row.fill(0);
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

    /// Updates threat-aware quiet butterfly history with gravity dampening.
    #[inline]
    pub fn update_quiet(&mut self, color: Color, mv: Move, threats: Bitboard, bonus: i32) {
        let th = (usize::from(threats.contains(mv.from())) << 1)
            | usize::from(threats.contains(mv.to()));
        let entry = &mut self.butterfly[color.index()][mv.from().index()][mv.to().index()][th];
        apply_gravity(entry, bonus);
    }

    /// Returns the threat-aware butterfly history score for a quiet move.
    #[inline]
    #[must_use]
    pub fn quiet_score(&self, color: Color, mv: Move, threats: Bitboard) -> i32 {
        let th = (usize::from(threats.contains(mv.from())) << 1)
            | usize::from(threats.contains(mv.to()));
        i32::from(self.butterfly[color.index()][mv.from().index()][mv.to().index()][th])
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

    /// Updates continuation history for a quiet reply `(piece, to)` following `prev`.
    #[inline]
    pub fn update_continuation(&mut self, prev: ContKey, piece: Piece, to: Square, bonus: i32) {
        if !prev.is_none() {
            let idx = usize::from(prev.0) * CONT_CURR_SLOTS + piece.index() * 64 + to.index();
            apply_gravity(&mut self.continuation[idx], bonus);
        }
    }

    /// Returns the continuation history score for `(piece, to)` following `prev`.
    #[inline]
    #[must_use]
    pub fn continuation_score(&self, prev: ContKey, piece: Piece, to: Square) -> i32 {
        if prev.is_none() {
            0
        } else {
            let idx = usize::from(prev.0) * CONT_CURR_SLOTS + piece.index() * 64 + to.index();
            i32::from(self.continuation[idx])
        }
    }

    /// Updates pawn-structure quiet history for `(color, piece, to)` under `pawn_hash`.
    #[inline]
    pub fn update_pawn_history(
        &mut self,
        color: Color,
        pawn_hash: u64,
        piece: Piece,
        to: Square,
        bonus: i32,
    ) {
        let bucket = (pawn_hash as usize) & PAWN_HIST_MASK;
        let idx = bucket * PAWN_HIST_SLOTS + (color.index() * 6 + piece.index()) * 64 + to.index();
        apply_gravity(&mut self.pawn_hist[idx], bonus);
    }

    /// Returns the pawn-structure quiet history score for `(color, piece, to)` under `pawn_hash`.
    #[inline]
    #[must_use]
    pub fn pawn_history_score(
        &self,
        color: Color,
        pawn_hash: u64,
        piece: Piece,
        to: Square,
    ) -> i32 {
        let bucket = (pawn_hash as usize) & PAWN_HIST_MASK;
        let idx = bucket * PAWN_HIST_SLOTS + (color.index() * 6 + piece.index()) * 64 + to.index();
        i32::from(self.pawn_hist[idx])
    }

    /// Updates threat-aware butterfly + pawn history + 1/2/4-ply continuation history together.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn update_quiet_all(
        &mut self,
        color: Color,
        pawn_hash: u64,
        mv: Move,
        piece: Piece,
        threats: Bitboard,
        cont: [ContKey; 3],
        bonus: i32,
    ) {
        self.update_quiet(color, mv, threats, bonus);
        self.update_pawn_history(color, pawn_hash, piece, mv.to(), bonus);
        self.update_continuation(cont[0], piece, mv.to(), bonus);
        self.update_continuation(cont[1], piece, mv.to(), bonus);
        self.update_continuation(cont[2], piece, mv.to(), bonus / 2);
    }

    /// Updates shallow-ply quiet history (`ply < 4`) with gravity dampening.
    #[inline]
    pub fn update_low_ply(&mut self, ply: usize, mv: Move, bonus: i32) {
        if ply < LOW_PLY_MAX {
            apply_gravity(
                &mut self.low_ply_hist[ply][mv.from().index()][mv.to().index()],
                bonus,
            );
        }
    }

    /// Pre-slices butterfly, pawn, 1/2/4-ply continuation, and low-ply tables once per node for
    /// fast batch quiet-move scoring in `MovePicker::GenerateQuiets`.
    #[inline]
    #[must_use]
    pub fn quiet_ctx(
        &self,
        color: Color,
        pawn_hash: u64,
        cont: [ContKey; 3],
        ply: usize,
    ) -> QuietHistoryCtx<'_> {
        let bucket = (pawn_hash as usize) & PAWN_HIST_MASK;
        let pawn_base = bucket * PAWN_HIST_SLOTS + color.index() * CONT_CURR_SLOTS;
        let cont_slice = |k: ContKey| -> Option<&[i16]> {
            if k.is_none() {
                None
            } else {
                let start = usize::from(k.0) * CONT_CURR_SLOTS;
                Some(&self.continuation[start..start + CONT_CURR_SLOTS])
            }
        };
        QuietHistoryCtx {
            butterfly: &self.butterfly[color.index()],
            pawn: &self.pawn_hist[pawn_base..pawn_base + CONT_CURR_SLOTS],
            cont0: cont_slice(cont[0]),
            cont1: cont_slice(cont[1]),
            cont2: cont_slice(cont[2]),
            low_ply: (ply < LOW_PLY_MAX).then(|| &self.low_ply_hist[ply]),
        }
    }

    /// Combined quiet history score (threat-aware butterfly + pawn history + 1/2/4-ply continuation).
    #[inline]
    #[must_use]
    pub fn combined_quiet_score(
        &self,
        color: Color,
        pawn_hash: u64,
        mv: Move,
        piece: Piece,
        threats: Bitboard,
        cont: [ContKey; 3],
    ) -> i32 {
        self.quiet_score(color, mv, threats)
            + self.pawn_history_score(color, pawn_hash, piece, mv.to())
            + self.continuation_score(cont[0], piece, mv.to())
            + self.continuation_score(cont[1], piece, mv.to())
            + self.continuation_score(cont[2], piece, mv.to()) / 2
    }

    /// Returns the learned static-eval correction (in centipawns) for `(color, pawn_hash)`.
    #[inline]
    #[must_use]
    pub fn pawn_correction(&self, color: Color, pawn_hash: u64) -> i32 {
        let idx = (pawn_hash as usize) & CORR_MASK;
        i32::from(self.pawn_corr[color.index()][idx]) / 32
    }

    /// Updates the pawn-structure static-eval correction using a depth-weighted moving average.
    #[inline]
    pub fn update_pawn_correction(&mut self, color: Color, pawn_hash: u64, depth: u8, diff: i32) {
        let idx = (pawn_hash as usize) & CORR_MASK;
        update_corr_entry(&mut self.pawn_corr[color.index()][idx], depth, diff);
    }

    /// Combined multi-factor static-eval correction (pawn + White/Black non-pawn + minor + major
    /// + 1-ply and 2-ply continuation).
    #[inline]
    #[must_use]
    pub fn eval_correction(&self, us: Color, keys: CorrKeys) -> i32 {
        let c = us.index();
        let pawn = i32::from(self.pawn_corr[c][(keys.pawn as usize) & CORR_MASK]);
        let w_np = i32::from(self.non_pawn_corr[c][0][(keys.non_pawn[0] as usize) & CORR_MASK]);
        let b_np = i32::from(self.non_pawn_corr[c][1][(keys.non_pawn[1] as usize) & CORR_MASK]);
        let minor = i32::from(self.minor_corr[c][(keys.minor as usize) & CORR_MASK]);
        let major = i32::from(self.major_corr[c][(keys.major as usize) & CORR_MASK]);
        let cont1 = if keys.prev1.is_none() {
            0
        } else {
            i32::from(self.cont_corr[c][usize::from(keys.prev1.0)])
        };
        let cont2 = if keys.prev2.is_none() {
            0
        } else {
            i32::from(self.cont2_corr[c][usize::from(keys.prev2.0)])
        };
        ((pawn * 4 + w_np * 3 + b_np * 3 + minor * 3 + major * 2 + cont1 * 2 + cont2) / (32 * 9))
            .clamp(-256, 256)
    }

    /// Updates all multi-factor static-eval correction history tables together.
    #[inline]
    pub fn update_correction(&mut self, us: Color, keys: CorrKeys, depth: u8, diff: i32) {
        let c = us.index();
        update_corr_entry(
            &mut self.pawn_corr[c][(keys.pawn as usize) & CORR_MASK],
            depth,
            diff,
        );
        update_corr_entry(
            &mut self.non_pawn_corr[c][0][(keys.non_pawn[0] as usize) & CORR_MASK],
            depth,
            diff,
        );
        update_corr_entry(
            &mut self.non_pawn_corr[c][1][(keys.non_pawn[1] as usize) & CORR_MASK],
            depth,
            diff,
        );
        update_corr_entry(
            &mut self.minor_corr[c][(keys.minor as usize) & CORR_MASK],
            depth,
            diff,
        );
        update_corr_entry(
            &mut self.major_corr[c][(keys.major as usize) & CORR_MASK],
            depth,
            diff,
        );
        if !keys.prev1.is_none() {
            update_corr_entry(
                &mut self.cont_corr[c][usize::from(keys.prev1.0)],
                depth,
                diff,
            );
        }
        if !keys.prev2.is_none() {
            update_corr_entry(
                &mut self.cont2_corr[c][usize::from(keys.prev2.0)],
                depth,
                diff,
            );
        }
    }
}

/// Residual gravity-dampened update for a single static-eval correction history entry.
#[inline]
fn update_corr_entry(entry: &mut i16, depth: u8, diff: i32) {
    let weight = (i32::from(depth) + 1).min(16);
    let bonus = ((diff * weight) / 8).clamp(-CORR_LIMIT / 4, CORR_LIMIT / 4);
    let curr = i32::from(*entry);
    let next = curr + bonus - (curr * bonus.abs()) / CORR_LIMIT;
    *entry = next.clamp(-CORR_LIMIT, CORR_LIMIT) as i16;
}

/// Gravity-dampened history update formula (keeps entries bounded within `[-MAX_HISTORY, MAX_HISTORY]`).
#[inline]
fn apply_gravity(entry: &mut i16, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    let current = i32::from(*entry);
    let next = current + clamped - (current * clamped.abs()) / MAX_HISTORY;
    *entry = next.clamp(-MAX_HISTORY, MAX_HISTORY) as i16;
}

/// Linear depth-based history bonus (`(300 * depth - 250).clamp(50, 2400)`).
#[inline]
#[must_use]
pub const fn history_bonus(depth: u8) -> i32 {
    let raw = (depth as i32) * 300 - 250;
    if raw < 50 {
        50
    } else if raw > 2400 {
        2400
    } else {
        raw
    }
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

        let thr = Square::G1.bitboard();
        for _ in 0..50 {
            h.update_quiet(Color::White, m1, thr, history_bonus(8));
        }
        let s = h.quiet_score(Color::White, m1, thr);
        assert!(s > 0 && s <= MAX_HISTORY);
        assert_eq!(h.quiet_score(Color::White, m1, Bitboard::EMPTY), 0);

        h.update_capture(Piece::Knight, Square::E5, Piece::Pawn, history_bonus(6));
        assert!(h.capture_score(Piece::Knight, Square::E5, Piece::Pawn) > 0);

        let p1 = ContKey::new(Color::Black, Piece::Pawn, Square::E5);
        let p2 = ContKey::new(Color::White, Piece::Pawn, Square::E4);
        let p4 = ContKey::new(Color::White, Piece::Pawn, Square::D4);
        assert_eq!(
            h.continuation_score(ContKey::NONE, Piece::Knight, Square::F3),
            0
        );
        let ph = 0xDEAD_BEEF_CAFE_BABEu64;
        h.update_quiet_all(
            Color::White,
            ph,
            m1,
            Piece::Knight,
            thr,
            [p1, p2, p4],
            history_bonus(5),
        );
        assert!(h.pawn_history_score(Color::White, ph, Piece::Knight, Square::F3) > 0);
        assert!(h.continuation_score(p1, Piece::Knight, Square::F3) > 0);
        assert!(h.continuation_score(p2, Piece::Knight, Square::F3) > 0);
        assert!(h.continuation_score(p4, Piece::Knight, Square::F3) > 0);
        assert!(
            h.combined_quiet_score(Color::White, ph, m1, Piece::Knight, thr, [p1, p2, p4])
                > h.quiet_score(Color::White, m1, thr)
        );

        let before_age = h.quiet_score(Color::White, m1, thr);
        let before_cont = h.continuation_score(p1, Piece::Knight, Square::F3);
        let before_phist = h.pawn_history_score(Color::White, ph, Piece::Knight, Square::F3);
        h.age();
        assert_eq!(h.quiet_score(Color::White, m1, thr), before_age / 2);
        assert_eq!(
            h.continuation_score(p1, Piece::Knight, Square::F3),
            before_cont / 2
        );
        assert_eq!(
            h.pawn_history_score(Color::White, ph, Piece::Knight, Square::F3),
            before_phist / 2
        );
        assert_eq!(h.killers(3), [Move::NONE; 2]);
        assert!(format!("{h:?}").contains("HistoryTables"));

        let np = [0x1234_5678_9ABC_DEF0u64, 0x0FED_CBA9_8765_4321u64];
        let empty_keys = CorrKeys {
            pawn: ph,
            non_pawn: np,
            minor: 0xAAAA_5555_1111_2222u64,
            major: 0x3333_4444_5555_6666u64,
            prev1: ContKey::NONE,
            prev2: ContKey::NONE,
        };
        let keys = CorrKeys {
            prev1: p1,
            prev2: p2,
            ..empty_keys
        };
        assert_eq!(h.pawn_correction(Color::White, ph), 0);
        assert_eq!(h.eval_correction(Color::White, empty_keys), 0);
        for _ in 0..16 {
            h.update_pawn_correction(Color::White, ph, 8, 80);
            h.update_correction(Color::White, keys, 8, 80);
        }
        assert!(h.pawn_correction(Color::White, ph) > 10);
        assert!(h.eval_correction(Color::White, keys) > 20);
        h.age();
        assert!(h.pawn_correction(Color::White, ph) > 0);
        assert!(h.eval_correction(Color::White, keys) > 0);
        h.clear();
        assert_eq!(h.pawn_correction(Color::White, ph), 0);
        assert_eq!(h.eval_correction(Color::White, keys), 0);

        h.clear();
        assert_eq!(h.quiet_score(Color::White, m1, thr), 0);
        assert_eq!(h.continuation_score(p1, Piece::Knight, Square::F3), 0);
        assert_eq!(h.killers(3), [Move::NONE; 2]);
    }
}
