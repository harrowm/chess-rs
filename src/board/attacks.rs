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

const ROOK_TABLE_SIZE: usize = 131_072; // 1 << 17 (>= 102,400)
const ROOK_TABLE_MASK: usize = ROOK_TABLE_SIZE - 1;
const BISHOP_TABLE_SIZE: usize = 8_192; // 1 << 13 (>= 5,248)
const BISHOP_TABLE_MASK: usize = BISHOP_TABLE_SIZE - 1;

/// Compile-time precomputed leaper, ray, geometry, and magic-metadata tables (zero `LazyLock`).
struct ConstAttackTables {
    pawn: [[Bitboard; 64]; 2],
    knight: [Bitboard; 64],
    king: [Bitboard; 64],
    between: [[Bitboard; 64]; 64],
    line: [[Bitboard; 64]; 64],
    rook_empty: [Bitboard; 64],
    bishop_empty: [Bitboard; 64],
    rook_magics: [MagicEntry; 64],
    bishop_magics: [MagicEntry; 64],
}

/// Heap-allocated power-of-two magic slider lookup tables (masked indexing eliminates bounds checks).
struct MagicSliderTables {
    rook_attacks: Box<[Bitboard; ROOK_TABLE_SIZE]>,
    bishop_attacks: Box<[Bitboard; BISHOP_TABLE_SIZE]>,
}

static CONST_TABLES: ConstAttackTables = ConstAttackTables::init();
static MAGIC_TABLES: LazyLock<MagicSliderTables> = LazyLock::new(MagicSliderTables::init);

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
const fn sliding_attacks_slow(sq: Square, occ: Bitboard, dirs: &[(i8, i8); 4]) -> Bitboard {
    let mut attacks = 0u64;
    let f0 = (sq.raw() & 7) as i8;
    let r0 = (sq.raw() >> 3) as i8;
    let mut d = 0;
    while d < 4 {
        let (df, dr) = dirs[d];
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while f >= 0 && f < 8 && r >= 0 && r < 8 {
            let bit = 1u64 << ((r as u8) * 8 + (f as u8));
            attacks |= bit;
            if (occ.0 & bit) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
        d += 1;
    }
    Bitboard(attacks)
}

/// Relevant blocker mask for a rook on `sq` (excludes outer board edges along each ray).
const fn rook_mask(sq: Square) -> u64 {
    let mut mask = 0u64;
    let f0 = sq.raw() & 7;
    let r0 = sq.raw() >> 3;
    let mut r = r0 + 1;
    while r < 7 {
        mask |= 1u64 << (r * 8 + f0);
        r += 1;
    }
    let mut r = 1;
    while r < r0 {
        mask |= 1u64 << (r * 8 + f0);
        r += 1;
    }
    let mut f = f0 + 1;
    while f < 7 {
        mask |= 1u64 << (r0 * 8 + f);
        f += 1;
    }
    let mut f = 1;
    while f < f0 {
        mask |= 1u64 << (r0 * 8 + f);
        f += 1;
    }
    mask
}

/// Relevant blocker mask for a bishop on `sq` (excludes board edges).
const fn bishop_mask(sq: Square) -> u64 {
    let mut mask = 0u64;
    let f0 = (sq.raw() & 7) as i8;
    let r0 = (sq.raw() >> 3) as i8;
    let mut d = 0;
    while d < 4 {
        let (df, dr) = BISHOP_DIRS[d];
        let mut f = f0 + df;
        let mut r = r0 + dr;
        while f >= 1 && f < 7 && r >= 1 && r < 7 {
            mask |= 1u64 << ((r as u8) * 8 + (f as u8));
            f += df;
            r += dr;
        }
        d += 1;
    }
    mask
}

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

const fn build_magic_entries(is_rook: bool) -> [MagicEntry; 64] {
    let mut entries = [MagicEntry {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    }; 64];
    let magics = if is_rook {
        &ROOK_MAGICS
    } else {
        &BISHOP_MAGICS
    };
    let mut offset = 0usize;
    let mut idx = 0u8;
    while idx < 64 {
        let sq = Square::new(idx);
        let mask = if is_rook {
            rook_mask(sq)
        } else {
            bishop_mask(sq)
        };
        let bits = mask.count_ones();
        let size = 1usize << bits;
        let shift = 64 - bits;
        entries[idx as usize] = MagicEntry {
            mask,
            magic: magics[idx as usize],
            shift,
            offset,
        };
        offset += size;
        idx += 1;
    }
    entries
}

impl ConstAttackTables {
    const fn init() -> Self {
        let mut pawn = [[Bitboard::EMPTY; 64]; 2];
        let mut knight = [Bitboard::EMPTY; 64];
        let mut king = [Bitboard::EMPTY; 64];
        const KNIGHT_DIRS: [(i8, i8); 8] = [
            (1, 2),
            (2, 1),
            (2, -1),
            (1, -2),
            (-1, -2),
            (-2, -1),
            (-2, 1),
            (-1, 2),
        ];

        let mut idx = 0u8;
        while idx < 64 {
            let bit = 1u64 << idx;
            let not_a = Bitboard::NOT_FILE_A.0;
            let not_h = Bitboard::NOT_FILE_H.0;
            pawn[0][idx as usize] = Bitboard(((bit & not_a) << 7) | ((bit & not_h) << 9));
            pawn[1][idx as usize] = Bitboard(((bit & not_a) >> 9) | ((bit & not_h) >> 7));

            let f0 = (idx & 7) as i8;
            let r0 = (idx >> 3) as i8;
            let mut k_bb = 0u64;
            let mut d = 0;
            while d < 8 {
                let f = f0 + KNIGHT_DIRS[d].0;
                let r = r0 + KNIGHT_DIRS[d].1;
                if f >= 0 && f < 8 && r >= 0 && r < 8 {
                    k_bb |= 1u64 << ((r as u8) * 8 + (f as u8));
                }
                d += 1;
            }
            knight[idx as usize] = Bitboard(k_bb);

            let mut king_bb = 0u64;
            let mut df = -1i8;
            while df <= 1 {
                let mut dr = -1i8;
                while dr <= 1 {
                    if df != 0 || dr != 0 {
                        let f = f0 + df;
                        let r = r0 + dr;
                        if f >= 0 && f < 8 && r >= 0 && r < 8 {
                            king_bb |= 1u64 << ((r as u8) * 8 + (f as u8));
                        }
                    }
                    dr += 1;
                }
                df += 1;
            }
            king[idx as usize] = Bitboard(king_bb);
            idx += 1;
        }

        let mut between = [[Bitboard::EMPTY; 64]; 64];
        let mut line = [[Bitboard::EMPTY; 64]; 64];
        let mut rook_empty = [Bitboard::EMPTY; 64];
        let mut bishop_empty = [Bitboard::EMPTY; 64];
        let mut i = 0u8;
        while i < 64 {
            let s1 = Square::new(i);
            let s1_bb = 1u64 << i;
            let r1 = sliding_attacks_slow(s1, Bitboard::EMPTY, &ROOK_DIRS);
            let b1 = sliding_attacks_slow(s1, Bitboard::EMPTY, &BISHOP_DIRS);
            rook_empty[i as usize] = r1;
            bishop_empty[i as usize] = b1;
            let mut j = 0u8;
            while j < 64 {
                if i != j {
                    let s2 = Square::new(j);
                    let s2_bb = 1u64 << j;
                    if (r1.0 & s2_bb) != 0 {
                        let r2 = sliding_attacks_slow(s2, Bitboard::EMPTY, &ROOK_DIRS);
                        line[i as usize][j as usize] = Bitboard((r1.0 & r2.0) | s1_bb | s2_bb);
                        let a1 = sliding_attacks_slow(s1, Bitboard(s2_bb), &ROOK_DIRS);
                        let a2 = sliding_attacks_slow(s2, Bitboard(s1_bb), &ROOK_DIRS);
                        between[i as usize][j as usize] = Bitboard(a1.0 & a2.0);
                    } else if (b1.0 & s2_bb) != 0 {
                        let b2 = sliding_attacks_slow(s2, Bitboard::EMPTY, &BISHOP_DIRS);
                        line[i as usize][j as usize] = Bitboard((b1.0 & b2.0) | s1_bb | s2_bb);
                        let a1 = sliding_attacks_slow(s1, Bitboard(s2_bb), &BISHOP_DIRS);
                        let a2 = sliding_attacks_slow(s2, Bitboard(s1_bb), &BISHOP_DIRS);
                        between[i as usize][j as usize] = Bitboard(a1.0 & a2.0);
                    }
                }
                j += 1;
            }
            i += 1;
        }

        Self {
            pawn,
            knight,
            king,
            between,
            line,
            rook_empty,
            bishop_empty,
            rook_magics: build_magic_entries(true),
            bishop_magics: build_magic_entries(false),
        }
    }
}

fn fill_magic_table(table: &mut [Bitboard], entries: &[MagicEntry; 64], dirs: &[(i8, i8); 4]) {
    for (idx, e) in entries.iter().enumerate() {
        let sq = Square::new(idx as u8);
        let mut sub = 0u64;
        loop {
            let slot = (sub.wrapping_mul(e.magic) >> e.shift) as usize;
            table[e.offset + slot] = sliding_attacks_slow(sq, Bitboard(sub), dirs);
            sub = sub.wrapping_sub(e.mask) & e.mask;
            if sub == 0 {
                break;
            }
        }
    }
}

impl MagicSliderTables {
    fn init() -> Self {
        let mut rook_attacks: Box<[Bitboard; ROOK_TABLE_SIZE]> =
            vec![Bitboard::EMPTY; ROOK_TABLE_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("rook table size");
        let mut bishop_attacks: Box<[Bitboard; BISHOP_TABLE_SIZE]> =
            vec![Bitboard::EMPTY; BISHOP_TABLE_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("bishop table size");
        fill_magic_table(&mut rook_attacks[..], &CONST_TABLES.rook_magics, &ROOK_DIRS);
        fill_magic_table(
            &mut bishop_attacks[..],
            &CONST_TABLES.bishop_magics,
            &BISHOP_DIRS,
        );
        Self {
            rook_attacks,
            bishop_attacks,
        }
    }
}

/// Empty-board rook ray bitboard from `sq` (L1-resident fast pre-filter for sliders).
#[inline]
#[must_use]
pub fn rook_empty_rays(sq: Square) -> Bitboard {
    CONST_TABLES.rook_empty[sq.index()]
}

/// Empty-board bishop ray bitboard from `sq` (L1-resident fast pre-filter for sliders).
#[inline]
#[must_use]
pub fn bishop_empty_rays(sq: Square) -> Bitboard {
    CONST_TABLES.bishop_empty[sq.index()]
}

/// Squares attacked by a pawn of `color` standing on `sq`.
#[inline]
#[must_use]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    CONST_TABLES.pawn[color.index()][sq.index()]
}

/// Squares attacked by a knight on `sq`.
#[inline]
#[must_use]
pub fn knight_attacks(sq: Square) -> Bitboard {
    CONST_TABLES.knight[sq.index()]
}

/// Squares attacked by a king on `sq`.
#[inline]
#[must_use]
pub fn king_attacks(sq: Square) -> Bitboard {
    CONST_TABLES.king[sq.index()]
}

/// Squares attacked by a rook on `sq` given board occupancy `occ`.
#[inline]
#[must_use]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let e = &CONST_TABLES.rook_magics[sq.index()];
    let idx =
        (e.offset + ((occ.0 & e.mask).wrapping_mul(e.magic) >> e.shift) as usize) & ROOK_TABLE_MASK;
    MAGIC_TABLES.rook_attacks[idx]
}

/// Squares attacked by a bishop on `sq` given board occupancy `occ`.
#[inline]
#[must_use]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    let e = &CONST_TABLES.bishop_magics[sq.index()];
    let idx = (e.offset + ((occ.0 & e.mask).wrapping_mul(e.magic) >> e.shift) as usize)
        & BISHOP_TABLE_MASK;
    MAGIC_TABLES.bishop_attacks[idx]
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
    CONST_TABLES.between[s1.index()][s2.index()]
}

/// Full ray through `s1` and `s2` (empty if unaligned).
#[inline]
#[must_use]
pub fn line(s1: Square, s2: Square) -> Bitboard {
    CONST_TABLES.line[s1.index()][s2.index()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaper_attacks_match_expected_counts() {
        let runtime = ConstAttackTables::init();
        assert_eq!(
            runtime.knight[Square::E4.index()],
            knight_attacks(Square::E4)
        );
        assert_eq!(runtime.king[Square::A1.index()], king_attacks(Square::A1));
        assert_eq!(
            runtime.between[Square::A1.index()][Square::D4.index()],
            between(Square::A1, Square::D4)
        );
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
