//! Lockless pawn-structure hash table keyed by `Position::pawn_hash()`.
//!
//! Pawn structure changes rarely across a search subtree, so caching pawn-only evaluation terms
//! yields >95% hit rates while staying lock-free and `Send + Sync` for Lazy SMP.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::eval::Score;

struct PawnSlot {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}

impl PawnSlot {
    fn new() -> Self {
        Self {
            key_xor_data: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

/// Fixed-size power-of-two lockless pawn hash table.
pub struct PawnTable {
    entries: Vec<PawnSlot>,
    mask: usize,
}

impl std::fmt::Debug for PawnTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PawnTable")
            .field("entries", &self.entries.len())
            .finish()
    }
}

impl Default for PawnTable {
    fn default() -> Self {
        Self::with_entries(16_384)
    }
}

impl PawnTable {
    /// Allocates a pawn table with `count` rounded up to a power of two (minimum 64).
    #[must_use]
    pub fn with_entries(count: usize) -> Self {
        let n = count.max(64).next_power_of_two();
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            entries.push(PawnSlot::new());
        }
        Self {
            entries,
            mask: n - 1,
        }
    }

    /// Probes the cached pawn structure `Score` (from White's perspective).
    #[inline]
    #[must_use]
    pub fn probe(&self, pawn_hash: u64) -> Option<Score> {
        let slot = &self.entries[(pawn_hash as usize) & self.mask];
        let data = slot.data.load(Ordering::Relaxed);
        if data == 0 {
            return None;
        }
        let key = slot.key_xor_data.load(Ordering::Relaxed) ^ data;
        if key != pawn_hash {
            return None;
        }
        Some(Score((data & 0xFFFF_FFFF) as u32 as i32))
    }

    /// Stores a pawn structure `Score` (setting a non-zero valid bit in upper 32 bits).
    #[inline]
    pub fn store(&self, pawn_hash: u64, score: Score) {
        let slot = &self.entries[(pawn_hash as usize) & self.mask];
        let data = (1u64 << 32) | (score.0 as u32 as u64);
        slot.data.store(data, Ordering::Relaxed);
        slot.key_xor_data.store(pawn_hash ^ data, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_and_probes_pawn_scores() {
        let pt = PawnTable::with_entries(64);
        assert_eq!(pt.probe(0xCAFE), None);
        let s = Score::new(-25, 42);
        pt.store(0xCAFE, s);
        assert_eq!(pt.probe(0xCAFE), Some(s));
        assert_eq!(pt.probe(0xBEEF), None);
        // Zero score still hits because bit 32 marks slot populated.
        pt.store(0x1234, Score::ZERO);
        assert_eq!(pt.probe(0x1234), Some(Score::ZERO));
        assert!(format!("{pt:?}").contains("PawnTable"));
    }
}
