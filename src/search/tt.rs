//! Lockless 16-byte transposition table using XOR key verification.
//!
//! Each entry consists of two `AtomicU64` words (`key ^ data` and `data`), providing safe,
//! lock-free reads and writes across Lazy SMP threads with `#![forbid(unsafe_code)]`.
//! Mate scores are normalized relative to root ply on store and restored on probe.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::board::moves::Move;
use crate::search::MATE_BOUND;

/// Sentinel static-eval value meaning "not stored".
pub const NO_EVAL: i16 = i16::MIN;

/// Score bound stored in a transposition table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    Exact = 1,
    Lower = 2,
    Upper = 3,
}

impl Bound {
    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v & 0b11 {
            1 => Self::Exact,
            2 => Self::Lower,
            3 => Self::Upper,
            _ => Self::None,
        }
    }
}

/// Decoded transposition table probe result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtHit {
    pub best_move: Move,
    pub score: i32,
    pub static_eval: Option<i32>,
    pub depth: u8,
    pub bound: Bound,
    pub tt_pv: bool,
}

/// Single 16-byte lockless atomic entry.
struct AtomicEntry {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}

impl AtomicEntry {
    fn new() -> Self {
        Self {
            key_xor_data: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

/// Fixed-size power-of-two lockless transposition table.
pub struct TranspositionTable {
    entries: Vec<AtomicEntry>,
    mask: usize,
    generation: AtomicU8,
}

impl std::fmt::Debug for TranspositionTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TranspositionTable")
            .field("entries", &self.entries.len())
            .field("generation", &self.generation.load(Ordering::Relaxed))
            .finish()
    }
}

impl TranspositionTable {
    /// Allocates a table sized to fit within `mb` megabytes (minimum 1024 entries).
    #[must_use]
    pub fn with_mb(mb: usize) -> Self {
        let bytes = mb.max(1) * 1024 * 1024;
        let raw_entries = (bytes / 16).max(1024);
        let count = if raw_entries.is_power_of_two() {
            raw_entries
        } else {
            raw_entries.next_power_of_two() >> 1
        }
        .max(1024);
        Self::with_entries(count)
    }

    /// Allocates a table with an exact power-of-two entry count (minimum 16).
    #[must_use]
    pub fn with_entries(count: usize) -> Self {
        let n = count.max(16).next_power_of_two();
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            entries.push(AtomicEntry::new());
        }
        Self {
            entries,
            mask: n - 1,
            generation: AtomicU8::new(0),
        }
    }

    /// Number of 16-byte slots in the table.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Always false (minimum table size is 16 entries).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Advances the 5-bit search generation counter (called once per root search).
    #[inline]
    pub fn new_search(&self) {
        let prev = self.generation.load(Ordering::Relaxed);
        self.generation
            .store(prev.wrapping_add(1) & 0x1F, Ordering::Relaxed);
    }

    /// Zeroes all entries and resets the generation counter.
    pub fn clear(&self) {
        for slot in &self.entries {
            slot.key_xor_data.store(0, Ordering::Relaxed);
            slot.data.store(0, Ordering::Relaxed);
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    /// Probes the table for `hash`, adjusting mate scores for `ply`.
    #[inline]
    #[must_use]
    pub fn probe(&self, hash: u64, ply: usize) -> Option<TtHit> {
        let slot = &self.entries[(hash as usize) & self.mask];
        let data = slot.data.load(Ordering::Relaxed);
        if data == 0 {
            return None;
        }
        let key = slot.key_xor_data.load(Ordering::Relaxed) ^ data;
        if key != hash {
            return None;
        }
        let (mv, raw_score, raw_eval, depth, bound, tt_pv, _age) = unpack(data);
        if bound == Bound::None {
            return None;
        }
        let score = score_from_tt(i32::from(raw_score), ply);
        let static_eval = if raw_eval == NO_EVAL {
            None
        } else {
            Some(i32::from(raw_eval))
        };
        Some(TtHit {
            best_move: mv,
            score,
            static_eval,
            depth,
            bound,
            tt_pv,
        })
    }

    /// Stores a search result using depth + generation + exact-bound replacement.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        hash: u64,
        ply: usize,
        best_move: Move,
        score: i32,
        static_eval: Option<i32>,
        depth: u8,
        bound: Bound,
        tt_pv: bool,
    ) {
        let slot = &self.entries[(hash as usize) & self.mask];
        let curr_age = self.generation.load(Ordering::Relaxed) & 0x1F;

        let existing_data = slot.data.load(Ordering::Relaxed);
        let mut mv_to_store = best_move;
        let mut pv_to_store = tt_pv;
        if existing_data != 0 {
            let existing_key = slot.key_xor_data.load(Ordering::Relaxed) ^ existing_data;
            let (old_mv, _, _, old_depth, _, old_pv, old_age) = unpack(existing_data);
            if depth == 0 && old_age == curr_age && old_depth >= 1 {
                return;
            }
            if existing_key == hash {
                // Preserve an existing move and PV flag on same-position updates.
                if mv_to_store.is_none() {
                    mv_to_store = old_mv;
                }
                pv_to_store |= old_pv;
                if bound != Bound::Exact && depth + 2 < old_depth && old_age == curr_age {
                    return;
                }
            } else if old_age == curr_age && old_depth > depth + 1 && bound != Bound::Exact {
                return;
            }
        }

        let tt_score =
            score_to_tt(score, ply).clamp(i32::from(i16::MIN) + 1, i32::from(i16::MAX)) as i16;
        let eval_i16 = match static_eval {
            Some(e) => e.clamp(i32::from(i16::MIN) + 1, i32::from(i16::MAX)) as i16,
            None => NO_EVAL,
        };
        let packed = pack(
            mv_to_store,
            tt_score,
            eval_i16,
            depth,
            bound,
            pv_to_store,
            curr_age,
        );
        slot.data.store(packed, Ordering::Relaxed);
        slot.key_xor_data.store(hash ^ packed, Ordering::Relaxed);
    }

    /// Estimates table occupancy in permille (`0..=1000`) for UCI `info hashfull`.
    #[must_use]
    pub fn hashfull(&self) -> u32 {
        let curr_age = self.generation.load(Ordering::Relaxed) & 0x1F;
        let sample = self.entries.len().min(1000);
        let mut used = 0u32;
        for slot in &self.entries[..sample] {
            let data = slot.data.load(Ordering::Relaxed);
            if data != 0 {
                let (_, _, _, _, bound, _, age) = unpack(data);
                if bound != Bound::None && age == curr_age {
                    used += 1;
                }
            }
        }
        (used * 1000) / sample as u32
    }
}

#[inline]
const fn pack(
    mv: Move,
    score: i16,
    static_eval: i16,
    depth: u8,
    bound: Bound,
    tt_pv: bool,
    age: u8,
) -> u64 {
    let b0 = mv.raw() as u64;
    let b1 = ((score as u16) as u64) << 16;
    let b2 = ((static_eval as u16) as u64) << 32;
    let b3 = (depth as u64) << 48;
    let b4 = ((bound as u8) as u64) << 56;
    let b5 = (tt_pv as u64) << 58;
    let b6 = ((age & 0x1F) as u64) << 59;
    b0 | b1 | b2 | b3 | b4 | b5 | b6
}

#[inline]
const fn unpack(data: u64) -> (Move, i16, i16, u8, Bound, bool, u8) {
    let mv = Move::from_raw((data & 0xFFFF) as u16);
    let score = ((data >> 16) & 0xFFFF) as u16 as i16;
    let static_eval = ((data >> 32) & 0xFFFF) as u16 as i16;
    let depth = ((data >> 48) & 0xFF) as u8;
    let bound = Bound::from_u8(((data >> 56) & 0b11) as u8);
    let tt_pv = ((data >> 58) & 1) != 0;
    let age = ((data >> 59) & 0x1F) as u8;
    (mv, score, static_eval, depth, bound, tt_pv, age)
}

#[inline]
const fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

#[inline]
const fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::moves::flag;
    use crate::board::types::Square;
    use crate::search::MATE_SCORE;

    #[test]
    fn store_probe_and_mate_ply_adjustment() {
        let tt = TranspositionTable::with_entries(64);
        assert_eq!(tt.len(), 64);
        assert!(!tt.is_empty());
        assert_eq!(tt.probe(0x1234, 0), None);

        let mv = Move::new(Square::E2, Square::E4, flag::DOUBLE_PUSH);
        tt.store(0xABCD_EF01, 2, mv, 145, Some(120), 6, Bound::Exact, true);
        let hit = tt.probe(0xABCD_EF01, 2).expect("TT hit");
        assert_eq!(hit.best_move, mv);
        assert_eq!(hit.score, 145);
        assert_eq!(hit.static_eval, Some(120));
        assert_eq!(hit.depth, 6);
        assert_eq!(hit.bound, Bound::Exact);
        assert!(hit.tt_pv);
        assert!(tt.hashfull() > 0);

        // Mate-in-3 from ply 4 stored -> probed at ply 2 returns mate adjusted to ply 2.
        let mate_at_4 = MATE_SCORE - 5;
        tt.store(0x9999, 4, mv, mate_at_4, None, 4, Bound::Lower, false);
        let mhit = tt.probe(0x9999, 2).expect("mate hit");
        assert_eq!(mhit.score, MATE_SCORE - 3);
        assert_eq!(mhit.static_eval, None);
        assert!(!mhit.tt_pv);

        // Getting mated at ply 4 stored -> probed at ply 6 adjusts properly.
        tt.store(
            0x8888,
            4,
            mv,
            -(MATE_SCORE - 5),
            None,
            4,
            Bound::Upper,
            false,
        );
        let mhit2 = tt.probe(0x8888, 6).expect("mated hit");
        assert_eq!(mhit2.score, -(MATE_SCORE - 7));

        tt.clear();
        assert_eq!(tt.probe(0xABCD_EF01, 2), None);
        assert_eq!(tt.hashfull(), 0);
    }

    #[test]
    fn replacement_and_sizing() {
        let tt = TranspositionTable::with_mb(1);
        assert_eq!(tt.len(), 65_536);

        let mv1 = Move::new(Square::E2, Square::E4, flag::QUIET);
        let mv2 = Move::new(Square::D2, Square::D4, flag::QUIET);
        // Deep entry should not be overwritten by much shallower non-exact entry of same age.
        tt.store(0x1111, 0, mv1, 50, Some(40), 8, Bound::Lower, true);
        tt.store(0x1111, 0, Move::NONE, 10, Some(10), 2, Bound::Upper, false);
        let hit = tt.probe(0x1111, 0).unwrap();
        assert_eq!(hit.depth, 8);
        assert_eq!(hit.best_move, mv1);
        assert!(hit.tt_pv);

        // Advancing generation allows shallower entry to replace stale entry, preserving move.
        tt.new_search();
        tt.store(0x1111, 0, Move::NONE, 25, Some(20), 3, Bound::Upper, false);
        let hit2 = tt.probe(0x1111, 0).unwrap();
        assert_eq!(hit2.depth, 3);
        assert_eq!(hit2.best_move, mv1);
        assert!(!hit2.tt_pv);

        // Exact bound always replaces.
        tt.store(0x1111, 0, mv2, 75, Some(70), 2, Bound::Exact, false);
        let hit3 = tt.probe(0x1111, 0).unwrap();
        assert_eq!(hit3.best_move, mv2);
        assert_eq!(hit3.bound, Bound::Exact);
    }
}
