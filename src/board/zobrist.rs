//! Compile-time deterministic Zobrist hashing keys for transposition tables and pawn caching.
//!
//! Keys are generated with a fixed-seed SplitMix64 PRNG in `const` evaluation, avoiding runtime
//! RNG dependencies and guaranteeing identical hashes across every platform and build.

use crate::board::types::{CastlingRights, Color, Piece, Square};

/// Compile-time SplitMix64 step returning `(next_state, output)`.
const fn splitmix64(mut state: u64) -> (u64, u64) {
    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (state, z ^ (z >> 31))
}

/// All Zobrist hash tables precomputed at compile time.
pub struct ZobristKeys {
    /// `[color][piece][square]`
    pub piece: [[[u64; 64]; 6]; 2],
    /// Indexed by 4-bit `CastlingRights::bits()`.
    pub castling: [u64; 16],
    /// Indexed by en passant file `0..8`.
    pub ep_file: [u64; 8],
    /// XORed in when Black is to move.
    pub side: u64,
}

impl ZobristKeys {
    const fn generate() -> Self {
        let mut state = 0x2026_C4E5_5A5E_ED01u64;
        let mut piece = [[[0u64; 64]; 6]; 2];
        let mut c = 0;
        while c < 2 {
            let mut p = 0;
            while p < 6 {
                let mut sq = 0;
                while sq < 64 {
                    let (ns, val) = splitmix64(state);
                    state = ns;
                    piece[c][p][sq] = val;
                    sq += 1;
                }
                p += 1;
            }
            c += 1;
        }

        let mut castling = [0u64; 16];
        let mut i = 0;
        while i < 16 {
            let (ns, val) = splitmix64(state);
            state = ns;
            castling[i] = val;
            i += 1;
        }

        let mut ep_file = [0u64; 8];
        let mut f = 0;
        while f < 8 {
            let (ns, val) = splitmix64(state);
            state = ns;
            ep_file[f] = val;
            f += 1;
        }

        let (_, side) = splitmix64(state);
        Self {
            piece,
            castling,
            ep_file,
            side,
        }
    }
}

/// Global compile-time Zobrist key table.
pub static ZOBRIST: ZobristKeys = ZobristKeys::generate();

/// Zobrist key for a piece on a square.
#[inline]
#[must_use]
pub fn piece_key(color: Color, piece: Piece, sq: Square) -> u64 {
    ZOBRIST.piece[color.index()][piece.index()][sq.index()]
}

/// Zobrist key for castling rights.
#[inline]
#[must_use]
pub fn castling_key(rights: CastlingRights) -> u64 {
    ZOBRIST.castling[rights.bits() as usize]
}

/// Zobrist key for an en passant square (hashed by file).
#[inline]
#[must_use]
pub fn ep_key(sq: Square) -> u64 {
    ZOBRIST.ep_file[sq.file() as usize]
}

/// Zobrist key for side to move (Black).
#[inline]
#[must_use]
pub fn side_key() -> u64 {
    ZOBRIST.side
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn all_zobrist_keys_are_nonzero_and_distinct() {
        let runtime = ZobristKeys::generate();
        assert_eq!(runtime.side, ZOBRIST.side);
        let mut seen = HashSet::new();
        for c in Color::ALL {
            for p in Piece::ALL {
                for sq in 0..64u8 {
                    let k = piece_key(c, p, Square::new(sq));
                    assert_ne!(k, 0);
                    assert!(seen.insert(k));
                }
            }
        }
        for bits in 0..16u8 {
            let k = castling_key(CastlingRights::from_bits(bits));
            assert_ne!(k, 0);
            assert!(seen.insert(k));
        }
        for file in 0..8u8 {
            let k = ep_key(Square::from_file_rank(file, 2));
            assert_ne!(k, 0);
            assert!(seen.insert(k));
        }
        assert_ne!(side_key(), 0);
        assert!(seen.insert(side_key()));
    }
}
