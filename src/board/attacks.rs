//! Precomputed attack tables and plain Magic Bitboards for sliding pieces.
//!
//! Leaper attacks (pawns, knights, kings) and geometric ray tables (`between`, `line`) are
//! precomputed once. Rook and bishop sliding attacks use plain Magic Bitboards initialized
//! deterministically via `LazyLock` for O(1) lookup (`(occ & mask).wrapping_mul(magic) >> shift`).

use std::sync::LazyLock;

use crate::board::bitboard::Bitboard;
use crate::board::types::{Color, Square};

/// Magic descriptor for a single square.
#[derive(Debug, Clone, Copy)]
struct MagicEntry {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

/// Complete precomputed attack tables.
struct AttackTables {
    pawn: [[Bitboard; 64]; 2],
    knight: [Bitboard; 64],
    king: [Bitboard; 64],
    between: [[Bitboard; 64]; 64],
    line: [[Bitboard; 64]; 64],
    rook_empty: [Bitboard; 64],
    bishop_empty: [Bitboard; 64],
    rook_magics: [MagicEntry; 64],
    rook_attacks: Vec<Bitboard>,
    bishop_magics: [MagicEntry; 64],
    bishop_attacks: Vec<Bitboard>,
}

static TABLES: LazyLock<AttackTables> = LazyLock::new(AttackTables::init);

/// Deterministic SplitMix64 generator used to find collision-free magic multipliers.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn sparse_magic(&mut self) -> u64 {
        self.next_u64() & self.next_u64() & self.next_u64()
    }
}

/// Reference ray-walk sliding attacks (used to populate and verify Magic Bitboard tables).
fn sliding_attacks_slow(sq: Square, occ: Bitboard, dirs: &[(i8, i8)]) -> Bitboard {
    let mut attacks = 0u64;
    let f0 = sq.file() as i8;
    let r0 = sq.rank() as i8;
    for &(df, dr) in dirs {
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let bit = 1u64 << ((r as u8) * 8 + (f as u8));
            attacks |= bit;
            if (occ.0 & bit) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    Bitboard(attacks)
}

/// Relevant blocker mask for a rook on `sq` (excludes outer board edges along each ray).
fn rook_mask(sq: Square) -> u64 {
    let mut mask = 0u64;
    let f0 = sq.file();
    let r0 = sq.rank();
    for r in (r0 + 1)..7 {
        mask |= 1u64 << (r * 8 + f0);
    }
    for r in 1..r0 {
        mask |= 1u64 << (r * 8 + f0);
    }
    for f in (f0 + 1)..7 {
        mask |= 1u64 << (r0 * 8 + f);
    }
    for f in 1..f0 {
        mask |= 1u64 << (r0 * 8 + f);
    }
    mask
}

/// Relevant blocker mask for a bishop on `sq` (excludes board edges).
fn bishop_mask(sq: Square) -> u64 {
    let mut mask = 0u64;
    let f0 = sq.file() as i8;
    let r0 = sq.rank() as i8;
    for &(df, dr) in &[(1i8, 1i8), (1, -1), (-1, 1), (-1, -1)] {
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while (1..7).contains(&f) && (1..7).contains(&r) {
            mask |= 1u64 << ((r as u8) * 8 + (f as u8));
            f += df;
            r += dr;
        }
    }
    mask
}

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// Builds plain magic table for either rooks or bishops across all 64 squares.
fn build_magic_table(is_rook: bool, rng: &mut Rng) -> ([MagicEntry; 64], Vec<Bitboard>) {
    let mut entries = [MagicEntry {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    }; 64];
    let mut table = Vec::with_capacity(if is_rook { 102_400 } else { 5_248 });
    let dirs = if is_rook { &ROOK_DIRS } else { &BISHOP_DIRS };

    let mut occupancies = Vec::with_capacity(4096);
    let mut attacks = Vec::with_capacity(4096);
    let mut used = vec![Bitboard::EMPTY; 4096];
    let mut seen = vec![0u32; 4096];
    let mut epoch = 0u32;

    for idx in 0..64u8 {
        let sq = Square::new(idx);
        let mask = if is_rook {
            rook_mask(sq)
        } else {
            bishop_mask(sq)
        };
        let bits = mask.count_ones();
        let size = 1usize << bits;
        let shift = 64 - bits;

        occupancies.clear();
        attacks.clear();
        let mut sub = 0u64;
        loop {
            occupancies.push(sub);
            attacks.push(sliding_attacks_slow(sq, Bitboard(sub), dirs));
            sub = sub.wrapping_sub(mask) & mask;
            if sub == 0 {
                break;
            }
        }

        let magic = loop {
            let candidate = rng.sparse_magic();
            // Quick filter: top byte should be dense enough to distribute high bits well.
            if mask.wrapping_mul(candidate).count_ones() < 6 {
                continue;
            }
            epoch = epoch.wrapping_add(1);
            let mut collision = false;
            for i in 0..size {
                let slot = (occupancies[i].wrapping_mul(candidate) >> shift) as usize;
                if seen[slot] != epoch {
                    seen[slot] = epoch;
                    used[slot] = attacks[i];
                } else if used[slot] != attacks[i] {
                    collision = true;
                    break;
                }
            }
            if !collision {
                break candidate;
            }
        };

        let offset = table.len();
        table.extend_from_slice(&used[..size]);
        entries[idx as usize] = MagicEntry {
            mask,
            magic,
            shift,
            offset,
        };
    }

    (entries, table)
}

impl AttackTables {
    fn init() -> Self {
        let mut pawn = [[Bitboard::EMPTY; 64]; 2];
        let mut knight = [Bitboard::EMPTY; 64];
        let mut king = [Bitboard::EMPTY; 64];

        for idx in 0..64u8 {
            let sq = Square::new(idx);
            let bb = sq.bitboard();
            pawn[Color::White.index()][sq.index()] = bb.north_west() | bb.north_east();
            pawn[Color::Black.index()][sq.index()] = bb.south_west() | bb.south_east();

            let f0 = sq.file() as i8;
            let r0 = sq.rank() as i8;
            let mut k_bb = 0u64;
            for &(df, dr) in &[
                (1, 2),
                (2, 1),
                (2, -1),
                (1, -2),
                (-1, -2),
                (-2, -1),
                (-2, 1),
                (-1, 2),
            ] {
                let f = f0 + df;
                let r = r0 + dr;
                if (0..8).contains(&f) && (0..8).contains(&r) {
                    k_bb |= 1u64 << ((r as u8) * 8 + (f as u8));
                }
            }
            knight[sq.index()] = Bitboard(k_bb);

            let mut king_bb = 0u64;
            for df in -1i8..=1 {
                for dr in -1i8..=1 {
                    if df == 0 && dr == 0 {
                        continue;
                    }
                    let f = f0 + df;
                    let r = r0 + dr;
                    if (0..8).contains(&f) && (0..8).contains(&r) {
                        king_bb |= 1u64 << ((r as u8) * 8 + (f as u8));
                    }
                }
            }
            king[sq.index()] = Bitboard(king_bb);
        }

        let mut rng = Rng(0x5A17_F00D_CAFE_BEEFu64);
        let (rook_magics, rook_attacks) = build_magic_table(true, &mut rng);
        let (bishop_magics, bishop_attacks) = build_magic_table(false, &mut rng);

        let mut between = [[Bitboard::EMPTY; 64]; 64];
        let mut line = [[Bitboard::EMPTY; 64]; 64];
        let mut rook_empty = [Bitboard::EMPTY; 64];
        let mut bishop_empty = [Bitboard::EMPTY; 64];
        for i in 0..64u8 {
            let s1 = Square::new(i);
            let s1_bb = s1.bitboard();
            let r1 = sliding_attacks_slow(s1, Bitboard::EMPTY, &ROOK_DIRS);
            let b1 = sliding_attacks_slow(s1, Bitboard::EMPTY, &BISHOP_DIRS);
            rook_empty[s1.index()] = r1;
            bishop_empty[s1.index()] = b1;
            for j in 0..64u8 {
                if i == j {
                    continue;
                }
                let s2 = Square::new(j);
                let s2_bb = s2.bitboard();
                if r1.contains(s2) {
                    let r2 = sliding_attacks_slow(s2, Bitboard::EMPTY, &ROOK_DIRS);
                    line[s1.index()][s2.index()] = (r1 & r2) | s1_bb | s2_bb;
                    let a1 = sliding_attacks_slow(s1, s2_bb, &ROOK_DIRS);
                    let a2 = sliding_attacks_slow(s2, s1_bb, &ROOK_DIRS);
                    between[s1.index()][s2.index()] = a1 & a2;
                } else if b1.contains(s2) {
                    let b2 = sliding_attacks_slow(s2, Bitboard::EMPTY, &BISHOP_DIRS);
                    line[s1.index()][s2.index()] = (b1 & b2) | s1_bb | s2_bb;
                    let a1 = sliding_attacks_slow(s1, s2_bb, &BISHOP_DIRS);
                    let a2 = sliding_attacks_slow(s2, s1_bb, &BISHOP_DIRS);
                    between[s1.index()][s2.index()] = a1 & a2;
                }
            }
        }

        Self {
            pawn,
            knight,
            king,
            between,
            line,
            rook_empty,
            bishop_empty,
            rook_magics,
            rook_attacks,
            bishop_magics,
            bishop_attacks,
        }
    }
}

/// Empty-board rook ray bitboard from `sq` (L1-resident fast pre-filter for sliders).
#[inline]
#[must_use]
pub fn rook_empty_rays(sq: Square) -> Bitboard {
    TABLES.rook_empty[sq.index()]
}

/// Empty-board bishop ray bitboard from `sq` (L1-resident fast pre-filter for sliders).
#[inline]
#[must_use]
pub fn bishop_empty_rays(sq: Square) -> Bitboard {
    TABLES.bishop_empty[sq.index()]
}

/// Squares attacked by a pawn of `color` standing on `sq`.
#[inline]
#[must_use]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    TABLES.pawn[color.index()][sq.index()]
}

/// Squares attacked by a knight on `sq`.
#[inline]
#[must_use]
pub fn knight_attacks(sq: Square) -> Bitboard {
    TABLES.knight[sq.index()]
}

/// Squares attacked by a king on `sq`.
#[inline]
#[must_use]
pub fn king_attacks(sq: Square) -> Bitboard {
    TABLES.king[sq.index()]
}

/// Squares attacked by a rook on `sq` given board occupancy `occ`.
#[inline]
#[must_use]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let e = &TABLES.rook_magics[sq.index()];
    let idx = ((occ.0 & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
    TABLES.rook_attacks[e.offset + idx]
}

/// Squares attacked by a bishop on `sq` given board occupancy `occ`.
#[inline]
#[must_use]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let e = &TABLES.bishop_magics[sq.index()];
    let idx = ((occ.0 & e.mask).wrapping_mul(e.magic) >> e.shift) as usize;
    TABLES.bishop_attacks[e.offset + idx]
}

/// Squares attacked by a queen on `sq` given board occupancy `occ`.
#[inline]
#[must_use]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

/// Squares strictly between `s1` and `s2` along a rank, file, or diagonal (empty if unaligned).
#[inline]
#[must_use]
pub fn between(s1: Square, s2: Square) -> Bitboard {
    TABLES.between[s1.index()][s2.index()]
}

/// Full ray through `s1` and `s2` (empty if unaligned).
#[inline]
#[must_use]
pub fn line(s1: Square, s2: Square) -> Bitboard {
    TABLES.line[s1.index()][s2.index()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaper_attacks_match_expected_counts() {
        assert_eq!(knight_attacks(Square::A1).count(), 2);
        assert_eq!(knight_attacks(Square::E4).count(), 8);
        assert_eq!(king_attacks(Square::A1).count(), 3);
        assert_eq!(king_attacks(Square::E4).count(), 8);
        assert_eq!(
            pawn_attacks(Color::White, Square::E4),
            Square::D5.bitboard() | Square::F5.bitboard()
        );
        assert_eq!(
            pawn_attacks(Color::Black, Square::E4),
            Square::D3.bitboard() | Square::F3.bitboard()
        );
        assert_eq!(
            pawn_attacks(Color::White, Square::A2),
            Square::B3.bitboard()
        );
    }

    #[test]
    fn magic_sliders_match_reference_ray_walk() {
        let mut rng = Rng(0xDEAD_BEEF_1234_5678);
        for idx in 0..64u8 {
            let sq = Square::new(idx);
            for _ in 0..32 {
                let occ = Bitboard(rng.next_u64() & rng.next_u64());
                assert_eq!(
                    rook_attacks(sq, occ),
                    sliding_attacks_slow(sq, occ, &ROOK_DIRS)
                );
                assert_eq!(
                    bishop_attacks(sq, occ),
                    sliding_attacks_slow(sq, occ, &BISHOP_DIRS)
                );
                assert_eq!(
                    queen_attacks(sq, occ),
                    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
                );
            }
        }
    }

    #[test]
    fn between_and_line_geometry() {
        assert_eq!(
            between(Square::A1, Square::E1),
            Square::B1.bitboard() | Square::C1.bitboard() | Square::D1.bitboard()
        );
        assert_eq!(
            between(Square::A1, Square::D4),
            Square::B2.bitboard() | Square::C3.bitboard()
        );
        assert_eq!(between(Square::A1, Square::B3), Bitboard::EMPTY);
        assert_eq!(line(Square::A1, Square::E1), Bitboard::RANK_1);
        assert_eq!(line(Square::A1, Square::B3), Bitboard::EMPTY);
    }
}
