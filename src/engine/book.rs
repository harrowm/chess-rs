//! Compact binary opening book reader (Polyglot-style 16-byte sorted entries).
//!
//! Each entry stores `(key: u64, uci_move_raw: u16, weight: u16, learn: u32)` in big-endian
//! order sorted by `key`, enabling O(log N) binary search with zero heap churn during probing.

use crate::ChessError;
use crate::board::Position;
use crate::board::moves::Move;

/// A single 16-byte book entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BookEntry {
    pub key: u64,
    pub mv: Move,
    pub weight: u16,
    pub learn: u32,
}

/// In-memory sorted opening book.
#[derive(Debug, Clone, Default)]
pub struct OpeningBook {
    entries: Vec<BookEntry>,
}

impl OpeningBook {
    /// Creates an opening book from entries (automatically sorted by key, then descending weight).
    #[must_use]
    pub fn from_entries(mut entries: Vec<BookEntry>) -> Self {
        entries.sort_by(|a, b| a.key.cmp(&b.key).then_with(|| b.weight.cmp(&a.weight)));
        Self { entries }
    }

    /// Parses a binary opening book buffer (multiple of 16 bytes, big-endian entries).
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
            let raw_mv = u16::from_be_bytes([chunk[8], chunk[9]]);
            let weight = u16::from_be_bytes([chunk[10], chunk[11]]);
            let learn = u32::from_be_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
            entries.push(BookEntry {
                key,
                mv: Move::from_raw(raw_mv),
                weight,
                learn,
            });
        }
        Ok(Self::from_entries(entries))
    }

    /// Serializes the book into big-endian 16-byte records.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.entries.len() * 16);
        for e in &self.entries {
            out.extend_from_slice(&e.key.to_be_bytes());
            out.extend_from_slice(&e.mv.raw().to_be_bytes());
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

    /// Probes the highest-weight legal book move for `pos`.
    #[must_use]
    pub fn probe_best(&self, pos: &Position) -> Option<Move> {
        let target = pos.hash();
        let idx = self.entries.partition_point(|e| e.key < target);
        let mut legal = crate::board::moves::MoveList::new();
        pos.generate_legal(&mut legal);

        for entry in &self.entries[idx..] {
            if entry.key != target {
                break;
            }
            if legal.as_slice().contains(&entry.mv) {
                return Some(entry.mv);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_book_round_trip_and_probe() {
        let pos = Position::startpos();
        let e4 = pos.parse_uci_move("e2e4").unwrap();
        let d4 = pos.parse_uci_move("d2d4").unwrap();

        let book = OpeningBook::from_entries(vec![
            BookEntry {
                key: pos.hash(),
                mv: d4,
                weight: 50,
                learn: 0,
            },
            BookEntry {
                key: pos.hash(),
                mv: e4,
                weight: 100,
                learn: 1,
            },
        ]);
        assert_eq!(book.len(), 2);
        assert!(!book.is_empty());

        let bytes = book.to_bytes();
        let reloaded = OpeningBook::from_bytes(&bytes).unwrap();
        assert_eq!(reloaded.probe_best(&pos), Some(e4));

        // Different position misses cleanly.
        let other = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(reloaded.probe_best(&other), None);

        // Corrupt length rejected.
        assert!(OpeningBook::from_bytes(&[0u8; 7]).is_err());
    }
}
