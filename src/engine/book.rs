//! Standard Polyglot (`.bin`) opening book reader with O(log N) lookup and weighted selection.
//!
//! Reads standard 16-byte big-endian Polyglot records `(key: u64, raw_move: u16, weight: u16,
//! learn: u32)` indexed by `polyglot::polyglot_hash`, supporting both deterministic highest-weight
//! probing and weighted random selection for opening variety.

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::ChessError;
use crate::board::Position;
use crate::board::moves::Move;
use crate::engine::polyglot::{decode_polyglot_move, encode_polyglot_move, polyglot_hash};

/// A single 16-byte Polyglot book entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BookEntry {
    pub key: u64,
    pub raw_move: u16,
    pub weight: u16,
    pub learn: u32,
}

impl BookEntry {
    /// Constructs a standard Polyglot entry from a position, legal move, weight, and learn field.
    #[must_use]
    pub fn for_position(pos: &Position, mv: Move, weight: u16, learn: u32) -> Self {
        Self {
            key: polyglot_hash(pos),
            raw_move: encode_polyglot_move(mv),
            weight,
            learn,
        }
    }
}

/// In-memory sorted Polyglot opening book.
#[derive(Debug, Clone, Default)]
pub struct OpeningBook {
    entries: Vec<BookEntry>,
}

impl OpeningBook {
    /// Creates an opening book from entries (sorted by ascending key, then descending weight).
    #[must_use]
    pub fn from_entries(mut entries: Vec<BookEntry>) -> Self {
        entries.sort_by(|a, b| a.key.cmp(&b.key).then_with(|| b.weight.cmp(&a.weight)));
        Self { entries }
    }

    /// Loads a standard Polyglot `.bin` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, ChessError> {
        let bytes = fs::read(path)
            .map_err(|e| ChessError::InvalidUci(format!("failed to read book file: {e}")))?;
        Self::from_bytes(&bytes)
    }

    /// Parses a binary Polyglot buffer (multiple of 16 bytes, big-endian entries).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ChessError> {
        if !bytes.len().is_multiple_of(16) {
            return Err(ChessError::InvalidUci(
                "opening book length must be a multiple of 16 bytes".into(),
            ));
        }
        let mut entries = Vec::with_capacity(bytes.len() / 16);
        let (chunks, _) = bytes.as_chunks::<16>();
        for chunk in chunks {
            let key = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let raw_move = u16::from_be_bytes([chunk[8], chunk[9]]);
            let weight = u16::from_be_bytes([chunk[10], chunk[11]]);
            let learn = u32::from_be_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
            entries.push(BookEntry {
                key,
                raw_move,
                weight,
                learn,
            });
        }
        Ok(Self::from_entries(entries))
    }

    /// Serializes the book into standard big-endian 16-byte Polyglot records.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.entries.len() * 16);
        for e in &self.entries {
            out.extend_from_slice(&e.key.to_be_bytes());
            out.extend_from_slice(&e.raw_move.to_be_bytes());
            out.extend_from_slice(&e.weight.to_be_bytes());
            out.extend_from_slice(&e.learn.to_be_bytes());
        }
        out
    }

    /// Number of entries in the book.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if the book contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns all legal `(Move, weight)` candidates for `pos` in descending weight order.
    #[must_use]
    pub fn probe_all(&self, pos: &Position) -> Vec<(Move, u16)> {
        let target = polyglot_hash(pos);
        let idx = self.entries.partition_point(|e| e.key < target);
        let mut out = Vec::new();
        for entry in &self.entries[idx..] {
            if entry.key != target {
                break;
            }
            if let Some(mv) = decode_polyglot_move(pos, entry.raw_move) {
                out.push((mv, entry.weight));
            }
        }
        out
    }

    /// Probes the highest-weight legal book move for `pos`.
    #[must_use]
    pub fn probe_best(&self, pos: &Position) -> Option<Move> {
        self.probe_all(pos).first().map(|&(mv, _)| mv)
    }

    /// Selects a legal book move randomly with probability proportional to `weight`, seeded by
    /// `seed` (deterministic for tests).
    #[must_use]
    pub fn probe_weighted_with_seed(&self, pos: &Position, seed: u64) -> Option<Move> {
        let candidates = self.probe_all(pos);
        if candidates.is_empty() {
            return None;
        }
        let total_weight: u64 = candidates.iter().map(|&(_, w)| u64::from(w.max(1))).sum();
        let mut pick = mix64(seed ^ pos.hash()) % total_weight;
        for (mv, w) in candidates {
            let weight = u64::from(w.max(1));
            if pick < weight {
                return Some(mv);
            }
            pick -= weight;
        }
        None
    }

    /// Selects a weighted random legal book move seeded by the current system clock.
    #[must_use]
    pub fn probe_weighted(&self, pos: &Position) -> Option<Move> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        self.probe_weighted_with_seed(pos, nanos)
    }
}

/// SplitMix64 avalanche mix for uniform weighted selection.
#[inline]
const fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polyglot_book_round_trip_file_and_weighted_probe() {
        let pos = Position::startpos();
        let e4 = pos.parse_uci_move("e2e4").unwrap();
        let d4 = pos.parse_uci_move("d2d4").unwrap();

        let book = OpeningBook::from_entries(vec![
            BookEntry::for_position(&pos, d4, 50, 0),
            BookEntry::for_position(&pos, e4, 150, 1),
        ]);
        assert_eq!(book.len(), 2);
        assert!(!book.is_empty());

        let bytes = book.to_bytes();
        let reloaded = OpeningBook::from_bytes(&bytes).unwrap();
        assert_eq!(reloaded.probe_best(&pos), Some(e4));
        assert_eq!(reloaded.probe_all(&pos), vec![(e4, 150), (d4, 50)]);

        // Weighted selection returns both e4 and d4 over multiple seeds, weighted toward e4.
        let mut e4_count = 0usize;
        let mut d4_count = 0usize;
        for seed in 0..100u64 {
            match reloaded.probe_weighted_with_seed(&pos, seed) {
                Some(m) if m == e4 => e4_count += 1,
                Some(m) if m == d4 => d4_count += 1,
                other => panic!("unexpected book move {other:?}"),
            }
        }
        assert!(e4_count > d4_count && d4_count > 0);
        assert!(reloaded.probe_weighted(&pos).is_some());

        // File I/O round-trip + missing file error.
        let tmp = std::env::temp_dir().join("chess_rs_test_book.bin");
        fs::write(&tmp, &bytes).unwrap();
        let from_disk = OpeningBook::from_file(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(from_disk.probe_best(&pos), Some(e4));
        assert!(OpeningBook::from_file(Path::new("/nonexistent/book.bin")).is_err());

        // Missing position & corrupt buffer.
        let other = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(reloaded.probe_best(&other), None);
        assert_eq!(reloaded.probe_weighted_with_seed(&other, 0), None);
        assert!(OpeningBook::from_bytes(&[0u8; 7]).is_err());
    }
}
