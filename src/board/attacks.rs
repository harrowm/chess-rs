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

/// Precomputed clean-room collision-free magic multipliers (generated deterministically from
/// SplitMix64 seed `0x5A17_F00D_CAFE_BEEF`), eliminating ~200ms runtime search on startup.
const ROOK_MAGICS: [u64; 64] = [
    0x9080001040002180,
    0x0040002001403000,
    0x1880088030012000,
    0x4080080004900080,
    0x2200100408120060,
    0x0200020001081014,
    0x0600120004208308,
    0xA2000A0400408221,
    0xC010800324814001,
    0x4004806000400081,
    0x0181801008812000,
    0x8805000920100302,
    0x6000803400804800,
    0x00020004092E0010,
    0x0001000500440A00,
    0x2024800080004700,
    0x01C0158000482180,
    0xA0200C4000403000,
    0x5080410015002000,
    0x0080090021100300,
    0x2108828008001C01,
    0x0400808006002400,
    0x09000B0100020004,
    0x2290220000609401,
    0x2310400080208000,
    0x00C0028500410021,
    0x0018200100104101,
    0x008020C200120008,
    0x000B008500100800,
    0x0042000A00141008,
    0x0004052C00104208,
    0x0680209200140641,
    0x04004000808000A1,
    0x082A004112002081,
    0x4000441101002000,
    0x9040820800801000,
    0x0123000801000432,
    0x2001808200800400,
    0x1001102104000208,
    0x1080999042000401,
    0x0040006E80408000,
    0x0880824102020022,
    0x0100A00010008080,
    0x0450001008008080,
    0x1088918801010004,
    0x4028960004008080,
    0x1905122108040010,
    0x0001806181060004,
    0x0400210040800100,
    0x20A000C001842580,
    0x200102A004104500,
    0x4150041028008080,
    0x100800808C000880,
    0x8980440080920080,
    0x0008802700020080,
    0x0601000460860100,
    0x4400800010250241,
    0x0002002011008042,
    0x0014200010410209,
    0x0000449001002009,
    0x0202000C30200902,
    0x9041008400020841,
    0x00000108008A5004,
    0x1200810880A64402,
];

const BISHOP_MAGICS: [u64; 64] = [
    0x9010021004012242,
    0x2020280204802000,
    0x0026280200800028,
    0x0411040080000008,
    0x0404042282080031,
    0x0001044240000440,
    0x000202303C0C2808,
    0x200840A088084000,
    0x8C52411411040D04,
    0x0320300108008482,
    0x0000908410404100,
    0x0202140410801000,
    0x0902045040042242,
    0x400001040AC00400,
    0x4001060109201220,
    0x0002008201108200,
    0x02201AC022025202,
    0x0020020208010100,
    0x1008044488011080,
    0x010C001124008000,
    0x0021004820080130,
    0x0C01004201008200,
    0x020440020806082A,
    0x0000A20100821000,
    0x6410040340092A18,
    0x8030260034142C00,
    0xA104100421010222,
    0x0004040001401180,
    0x0000808010082000,
    0x0109090006008082,
    0x00040A8000C82400,
    0xC024009000420480,
    0x00041A0918202000,
    0x1101480208200404,
    0x0044008252080200,
    0x4108060080080080,
    0x4801060400AA0102,
    0x0C03C3020089008A,
    0x0481A40C00008202,
    0x02A0840040618A08,
    0x0038021144209010,
    0x0100440420020519,
    0x0000108410001100,
    0x0010844200800801,
    0x00400C10B2000400,
    0x0808300A82000888,
    0x002028808C800500,
    0xA008410100210605,
    0x1802021004064000,
    0x001A020101080200,
    0x000006010A88011A,
    0x0010810842021082,
    0x0020814005050820,
    0x4084081011220100,
    0x0004200424028004,
    0x2182821226020000,
    0x0008A08050101100,
    0x84600E01040A0204,
    0x1800024100C51018,
    0x0021004032050400,
    0x0004400008210100,
    0x000A000802284200,
    0x1000094808281044,
    0x0040280815042020,
];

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

/// Builds plain magic table for either rooks or bishops across all 64 squares in one pass.
fn build_magic_table(is_rook: bool) -> ([MagicEntry; 64], Vec<Bitboard>) {
    let mut entries = [MagicEntry {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    }; 64];
    let mut table = Vec::with_capacity(if is_rook { 102_400 } else { 5_248 });
    let dirs = if is_rook { &ROOK_DIRS } else { &BISHOP_DIRS };
    let magics = if is_rook {
        &ROOK_MAGICS
    } else {
        &BISHOP_MAGICS
    };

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
        let magic = magics[idx as usize];
        let offset = table.len();
        table.resize(offset + size, Bitboard::EMPTY);

        let mut sub = 0u64;
        loop {
            let slot = (sub.wrapping_mul(magic) >> shift) as usize;
            table[offset + slot] = sliding_attacks_slow(sq, Bitboard(sub), dirs);
            sub = sub.wrapping_sub(mask) & mask;
            if sub == 0 {
                break;
            }
        }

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

        let (rook_magics, rook_attacks) = build_magic_table(true);
        let (bishop_magics, bishop_attacks) = build_magic_table(false);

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
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
        }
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
